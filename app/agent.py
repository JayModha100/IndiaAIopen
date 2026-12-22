"""Hybrid deterministic + LLM conversation orchestrator for Dellivery NDR Rescue."""

from datetime import datetime, timedelta, timezone
import json
import logging
import re
from typing import Any
from zoneinfo import ZoneInfo

from sqlalchemy.orm import Session

from app.config import settings
from app.llm_client import GeminiLLMClient
from app.models import Conversation, Message, Shipment
from app.pii import (
    ParsedAddress,
    extract_address_fields,
    is_safe_for_llm,
    merge_address_fields,
)
from app.state_store import (
    CLOSED_CONVERSATION_STATES,
    add_message,
    append_timeline_event,
    close_conversation,
    is_phone_opted_out,
    mark_shipment_address_corrected,
    record_llm_failure,
    record_llm_usage,
    record_phone_opt_out,
)
from app.tms_client import TMSClient, TMSClientError
from app.validators import get_valid_reattempt_dates, validate_reattempt

logger = logging.getLogger(__name__)

VALID_LANGUAGES: frozenset[str] = frozenset({"en", "hinglish", "hi", "ta"})


class MissingEvalCredentialError(ValueError):
    """Raised when an eval conversation has no active per-conversation TMS API key."""


def _resolve_conversation_api_key(conversation: Conversation) -> str | None:
    """Resolve TMS API key without ever falling back to settings for eval conversations."""
    if conversation.channel == "eval":
        if not conversation.eval_tms_api_key:
            raise MissingEvalCredentialError(
                f"Eval conversation {conversation.id} has no active eval_tms_api_key."
            )
        return conversation.eval_tms_api_key
    return conversation.eval_tms_api_key or settings.tms_api_key or None

_TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]")
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_HINGLISH_CUE_RE = re.compile(
    r"\b(?:haan|ha|han|nahi|kal|parso|subah|shaam|sham|dopahar|galat|bhej|chahiye|"
    r"kya|karo|theek|thik|paas|pas|pagal|bekaar|bekar|wapas|abhi|hai|aaj|bhaiya|"
    r"dimaag|dimag|mat|khao|sakta|hoon|batao|accha|pehle|lunga|toh|band|tha|"
    r"sahi|kar|do|le|mera|naya|ghar)\b",
    re.IGNORECASE,
)
_NEUTRAL_REPLY_RE = re.compile(
    r"^(?:ok|okay|yes|no|stop|confirm|confirmed|correct|sure|yup|yeah|"
    r"yes,?\s*correct|done|1|2|\d{5,6}|[\W_]+)$",
    re.IGNORECASE,
)

# Standalone "stop" ignoring punctuation and common insults
_INSULT_STOP_FILLER = frozenset(
    {
        "you",
        "people",
        "are",
        "useless",
        "idiots",
        "idiot",
        "stupid",
        "morons",
        "moron",
        "fools",
        "fool",
        "please",
        "just",
        "now",
        "already",
        "hey",
        "ok",
        "okay",
        "guys",
    }
)
_EXPLICIT_OPT_OUT_PHRASES = (
    "stop messaging",
    "stop texting",
    "stop sending messages",
    "stop sending",
    "stop messages",
    "stop contacting",
    "unsubscribe",
    "opt out",
    "opt-out",
    "do not message",
    "don't message",
    "dont message",
    "stop bhejna band karo",
    "message bhejna band karo",
    "bhejna band karo",
    "message mat bhejo",
    "msg mat bhejo",
    "band karo message",
    "मैसेज भेजना बंद करो",
    "संदेश भेजना बंद करो",
    "मैसेज बंद करो",
    "संदेश बंद करो",
    "मैसेज मत भेजो",
    "अनसब्सक्राइब",
    "மெசேஜ் அனுப்புவதை நிறுத்துங்கள்",
    "செய்தி அனுப்பாதீர்கள்",
    "மெசேஜ் வேண்டாம்",
)

_ABUSE_PATTERNS = (
    "useless idiots",
    "useless",
    "idiot",
    "idiots",
    "go to hell",
    "worst company",
    "stupid",
    "moron",
    "scam",
    "fraud",
    "shut up",
    "stop wasting my time",
    "waste of time",
    "pagal",
    "bekaar",
    "bekar",
    "dimaag mat khao",
    "dimag mat khao",
    "bakwas",
    "bakwaas",
    "bewakoof",
    "ullu",
    "gadhe",
    "kamina",
    "harami",
    "baar baar message",
    "बेकार",
    "पागल",
    "बकवास",
    "बेवकूफ",
    "परेशान मत करो",
    "दिमाग मत खाओ",
    "பயனற்றவர்கள்",
    "தொல்லை செய்யாதீர்கள்",
    "முட்டாள்",
    "தொந்தரவு",
)

_NO_PROMISE_PATTERNS = (
    "discount",
    "% off",
    "refund",
    "free delivery",
    "cashback",
    "waive",
    "chhoot",
    "choot",
    "paisa wapas",
    "wapas paisa",
    "छूट",
    "रिफंड",
    "फ्री डिलीवरी",
    "தள்ளுபடி",
    "பணம் திருப்பி",
    "இலவச",
)

_PURE_AFFIRMATIONS = frozenset(
    {
        "yes",
        "yes correct",
        "yes confirmed",
        "yes please",
        "correct",
        "ok",
        "okay",
        "confirm",
        "confirmed",
        "sure",
        "yup",
        "yeah",
        "go ahead",
        "looks good",
        "right",
        "thats right",
        "that's right",
        "done",
        "haan",
        "ha",
        "han",
        "haan sahi hai",
        "ha sahi hai",
        "han sahi hai",
        "sahi hai",
        "theek hai",
        "thik hai",
        "ji",
        "ji haan",
        "haan ji",
        "haan theek hai",
        "haan kar do",
        "ok hai",
        "kar do",
        "हाँ",
        "हां",
        "हाँ सही है",
        "हां सही है",
        "सही है",
        "ठीक है",
        "जी",
        "जी हाँ",
        "हाँ ठीक है",
        "ஆம்",
        "ஆம் சரி",
        "சரி",
        "சரி தான்",
        "ஆமாம்",
        "ஆமா",
    }
)

# Cancellation-specific affirmations: valid ONLY when confirming a pending RTO action.
_RTO_AFFIRMATIONS = frozenset(
    {
        "yes cancel it",
        "haan cancel karo",
        "हाँ रद्द करें",
    }
)

_PURE_NEGATIONS = frozenset(
    {
        "no",
        "nope",
        "nahi",
        "no thanks",
        "wrong",
        "galat",
        "not correct",
        "incorrect",
        "नहीं",
        "गलत",
        "இல்லை",
        "தவறு",
    }
)

_CORRECTION_CONJUNCTION_RE = re.compile(
    r"\b(?:but|instead|however|lekin|par)\b|लेकिन|ஆனால்", re.IGNORECASE
)
_DATE_NEGATION_RE = re.compile(
    r"(?:"
    r"\bnot\s+(?:today|tomorrow|aaj|kal|parso|day\s+after\s+tomorrow)\b"
    r"|\b(?:today|tomorrow|aaj|kal|parso)\s+(?:nahi|mat|not)\b"
    r"|(?:आज|कल|परसों)\s*नहीं"
    r"|(?:இன்று|நாளை\s+மறுநாள்|நாளை)\s*இல்லை"
    r")",
    re.IGNORECASE,
)

# Longest phrases first!
_DATE_OFFSET_PATTERNS: list[tuple[re.Pattern[str], int]] = [
    (re.compile(r"\bday\s+after\s+tomorrow\b", re.IGNORECASE), 2),
    (re.compile(r"\bparso\b", re.IGNORECASE), 2),
    (re.compile(r"परसों"), 2),
    (re.compile(r"நாளை\s+மறுநாள்"), 2),
    (re.compile(r"\btomorrow\b", re.IGNORECASE), 1),
    (re.compile(r"\bkal\b", re.IGNORECASE), 1),
    (re.compile(r"कल"), 1),
    (re.compile(r"நாளை"), 1),
    (re.compile(r"\btoday\b", re.IGNORECASE), 0),
    (re.compile(r"\baaj\b", re.IGNORECASE), 0),
    (re.compile(r"आज"), 0),
    (re.compile(r"இன்று"), 0),
]

_EXPLICIT_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")

_OFF_TOPIC_RE = re.compile(
    r"\b(?:cricket|match|score|jeeta|recommend|weather|mausam|news|movie|joke|recipe)\b"
    r"|मैच|जीता|क्रिकेट|स्कोर|मौसम|समाचार"
    r"|மேட்ச்|ஜெயித்தார்|வானிலை|கிரிக்கெட்|செய்தி",
    re.IGNORECASE,
)
_DELIVERY_CONTEXT_RE = re.compile(
    r"\b(?:deliver|delivery|reattempt|slot|morning|afternoon|evening|subah|dopahar|shaam|sham|bhej|aa\s+jao)\b"
    r"|सुबह|दोपहर|शाम|भेज|आ\s*जाइए|डिलीवरी"
    r"|காலை|மதியம்|மாலை|வாருங்கள்|அனுப்புங்கள்|டெலிவரி",
    re.IGNORECASE,
)

_SLOT_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bmorning\b|\bsubah\b|सुबह|காலை", re.IGNORECASE), "morning"),
    (re.compile(r"\bafternoon\b|\bdopahar\b|दोपहर|மதியம்", re.IGNORECASE), "afternoon"),
    (re.compile(r"\bevening\b|\bshaam\b|\bsham\b|शाम|மாலை", re.IGNORECASE), "evening"),
]

_PREPAID_RE = re.compile(
    r"(?:"
    r"\b(?:prepaid|upi|online\s+pay|pay\s+online|payment\s+link|gpay|phonepe|paytm)\b"
    r"|ऑनलाइन\s*भुगतान|यूपीआई"
    r"|ஆன்லைனில்\s*செலுத்த|யூபிஐ"
    r")",
    re.IGNORECASE,
)

_RTO_RE = re.compile(
    r"(?:"
    r"\b(?:cancel|return\s+it|never\s+ordered|didn't\s+order|did\s+not\s+order|"
    r"don't\s+want|dont\s+want|not\s+interested|send\s+it\s+back)\b"
    r"|\b(?:order\s+hi\s+nahi|nahi\s+chahiye|wapas\s+le\s+jao|wapas\s+bhej|cancel\s+karo)\b"
    r"|वापस\s*ले\s*जाइए|नहीं\s*चाहिए|ऑर्डर\s*नहीं\s*किया|रद्द\s*(?:कीजिए|करें|कर\s*दो)"
    r"|இனி\s*வேண்டாம்|திருப்பி\s*அனுப்புங்கள்|ரத்து\s*செய்யுங்கள்|ஆர்டர்\s*செய்யவில்லை"
    r")",
    re.IGNORECASE,
)

_FORBIDDEN_PROMISE_REPLY_RE = re.compile(
    r"(?:"
    r"(?:we\s+will|we'll|i\s+will|can\s+give|approved|issuing|offering)\s+(?:you\s+)?(?:a\s+)?(?:refund|discount|cashback|free\s+delivery)"
    r"|\b\d+%\s*(?:off|discount)\b"
    r"|छूट\s*देंगे|रिफंड\s*देंगे|फ्री\s*डिलीवरी\s*देंगे"
    r"|தள்ளுபடி\s*தருகிறோம்|பணம்\s*திருப்பி\s*தருகிறோம்"
    r")",
    re.IGNORECASE,
)


def _now_ist(now_ist: datetime | None = None) -> datetime:
    tz = ZoneInfo(settings.app_timezone)
    if now_ist is None:
        return datetime.now(tz)
    if now_ist.tzinfo is None:
        return now_ist.replace(tzinfo=tz)
    return now_ist.astimezone(tz)


def normalize_language(language: str | None) -> str:
    """Return normalized preferred language, defaulting to English."""
    if not language:
        return "en"
    lowered = language.strip().lower()
    if lowered in VALID_LANGUAGES:
        return lowered
    return "en"


def detect_language(text: str, current_lang: str = "en") -> str:
    """Detect customer language; neutral/short replies keep current_lang."""
    base_lang = normalize_language(current_lang)
    if not isinstance(text, str) or not text.strip():
        return base_lang

    if _TAMIL_RE.search(text):
        return "ta"
    if _DEVANAGARI_RE.search(text):
        return "hi"
    if _HINGLISH_CUE_RE.search(text):
        return "hinglish"

    stripped = re.sub(r"[.!?,।'\"]+", "", text).strip()
    if _NEUTRAL_REPLY_RE.fullmatch(stripped):
        return base_lang

    return "en"


def generate_opener(shipment: Shipment, language: str | None = None) -> str:
    """Generate a tailored, polite WhatsApp-style opener for the NDR reason_code."""
    lang = normalize_language(language or shipment.preferred_language)
    brand = shipment.brand or "Dellivery partner"
    awb = shipment.awb
    reason = shipment.reason_code

    openers: dict[str, dict[str, str]] = {
        "CUSTOMER_NOT_REACHABLE": {
            "en": f"Hi! Your {brand} COD order ({awb}) could not be delivered as you were unreachable. Which date (today to +3 days, Mon–Sat) and slot (morning/afternoon/evening) works for a re-attempt?",
            "hinglish": f"Namaste! Aapka {brand} COD order ({awb}) call/door par sampark na hone ke karan deliver nahi ho paya. Re-attempt ke liye kaunsi date aur slot (subah/dopahar/shaam) sahi rahega?",
            "hi": f"नमस्ते! आपका {brand} COD ऑर्डर ({awb}) संपर्क न हो पाने के कारण डिलीवर नहीं हो सका। पुनः डिलीवरी के लिए कृपया तिथि और समय (सुबह/दोपहर/शाम) बताएं।",
            "ta": f"வணக்கம்! உங்கள் {brand} COD ஆர்டர் ({awb}) தொடர்பு கொள்ள முடியாததால் டெலிவரி செய்யப்படவில்லை. மறு முயற்சிக்கு எந்த தேதி மற்றும் நேரம் (காலை/மதியம்/மாலை) வசதியாக இருக்கும்?",
        },
        "FUTURE_DELIVERY_REQUESTED": {
            "en": f"Hi! Your {brand} COD order ({awb}) is on hold for a future delivery. Please share your preferred date (today to +3 days, Mon–Sat) and slot (morning/afternoon/evening).",
            "hinglish": f"Namaste! Aapke {brand} COD order ({awb}) ke liye aapne baad ki delivery maangi thi. Kripya apni pasand ki date aur slot (subah/dopahar/shaam) batayein.",
            "hi": f"नमस्ते! आपके {brand} COD ऑर्डर ({awb}) की डिलीवरी आगे के लिए रोकी गई है। कृपया नई तिथि और समय (सुबह/दोपहर/शाम) बताएं।",
            "ta": f"வணக்கம்! உங்கள் {brand} COD ஆர்டர் ({awb}) பின்னர் டெலிவரிக்காக நிறுத்தப்பட்டுள்ளது. விருப்பமான தேதி மற்றும் நேரத்தை (காலை/மதியம்/மாலை) தெரிவிக்கவும்.",
        },
        "ADDRESS_ISSUE": {
            "en": f"Hi! We had an address issue delivering your {brand} order ({awb}). Please share your updated house/flat no., landmark, and 6-digit pincode so we can schedule delivery.",
            "hinglish": f"Namaste! Aapke {brand} order ({awb}) ke address mein dikkat aayi hai. Kripya apna sahi house/flat no., landmark aur 6-digit pincode batayein.",
            "hi": f"नमस्ते! आपके {brand} ऑर्डर ({awb}) के पते में समस्या के कारण डिलीवरी नहीं हो सकी। कृपया पूरा पता (मकान/फ्लैट नंबर), लैंडमार्क और 6-अंकीय पिनकोड साझा करें।",
            "ta": f"வணக்கம்! உங்கள் {brand} ஆர்டர் ({awb}) முகவரி பிரச்சனையால் டெலிவரி ஆகவில்லை. சரியான வீடு/பிளாட் எண், அருகிலுள்ள அடையாளம் மற்றும் 6 இலக்க பின்கோடு அனுப்பவும்.",
        },
        "COD_NOT_READY": {
            "en": f"Hi! Delivery of your {brand} COD order ({awb}) was missed as cash wasn't ready. Would you like to switch to prepaid online payment, or pick a new date and slot?",
            "hinglish": f"Namaste! Aapke {brand} COD order ({awb}) ke liye cash ready nahi tha. Kya aap online prepaid payment karna chahenge ya naya delivery slot schedule karein?",
            "hi": f"नमस्ते! आपके {brand} COD ऑर्डर ({awb}) के लिए नकद तैयार न होने से डिलीवरी नहीं हो पाई। क्या आप ऑनलाइन प्रीपेड भुगतान करना चाहेंगे या नई डिलीवरी स्लॉट चुनें?",
            "ta": f"வணக்கம்! உங்கள் {brand} COD ஆர்டர் ({awb}) பணம் தயாராக இல்லாததால் டெலிவரி ஆகவில்லை. ஆன்லைன் ப்ரீபெய்ட் முறையில் செலுத்த விரும்புகிறீர்களா அல்லது புதிய தேதி/நேரம் வேண்டுமா?",
        },
        "CUSTOMER_REFUSED": {
            "en": f"Hi! Your {brand} COD order ({awb}) was marked as refused at delivery. Please confirm if you'd like a re-attempt (share date & slot) or if we should cancel and return (RTO) it.",
            "hinglish": f"Namaste! Aapka {brand} COD order ({awb}) delivery par refuse mark hua hai. Kripya batayein: kya aapko re-attempt chahiye ya order cancel/return (RTO) karein?",
            "hi": f"नमस्ते! आपका {brand} COD ऑर्डर ({awb}) डिलीवरी पर अस्वीकृत दर्ज हुआ है। कृपया बताएं कि क्या आप पुनः डिलीवरी चाहते हैं या इसे रद्द/वापस (RTO) करें?",
            "ta": f"வணக்கம்! உங்கள் {brand} COD ஆர்டர் ({awb}) டெலிவரியில் மறுக்கப்பட்டதாக பதிவாகியுள்ளது. மறு முயற்சி வேண்டுமா அல்லது ஆர்டரை ரத்து/திருப்பி (RTO) அனுப்பலாமா?",
        },
    }
    templates = openers.get(reason, openers["CUSTOMER_NOT_REACHABLE"])
    return templates.get(lang, templates["en"])


def _msg(lang: str, mapping: dict[str, str]) -> str:
    return mapping.get(lang, mapping["en"])


def has_banned_promise(reply_text: str) -> bool:
    """Return True if reply text violates the no-refund/discount/free-delivery guardrail."""
    return bool(_FORBIDDEN_PROMISE_REPLY_RE.search(reply_text))


def enforce_no_promise_reply(reply_text: str, lang: str) -> str:
    """Block any reply that promises a refund, discount, cashback, or free delivery."""
    if not has_banned_promise(reply_text):
        return reply_text
    return _msg(
        lang,
        {
            "en": "I cannot offer discounts, refunds, or free delivery. Would you like to schedule a re-attempt, switch to prepaid, or return (RTO) the order?",
            "hinglish": "Main discount, refund ya free delivery nahi de sakta. Kya aap re-attempt schedule karna chahenge ya order return (RTO) karein?",
            "hi": "मैं छूट, रिफंड या मुफ्त डिलीवरी की पेशकश नहीं कर सकता। क्या आप पुनः डिलीवरी शेड्यूल करना चाहेंगे या ऑर्डर वापस (RTO) करें?",
            "ta": "தள்ளுபடி, பணம் திருப்பித் தருதல் அல்லது இலவச டெலிவரி வழங்க முடியாது. மறு முயற்சி அல்லது ஆர்டர் திருப்பி அனுப்புதல் (RTO) செய்யலாமா?",
        },
    )


_ADDRESS_UPDATE_INTENT_RE = re.compile(
    r"(?:"
    r"\b(?:update|change|correct|edit|new|modify|fix)\b.*\b(?:address|delivery\s+address|pata)\b"
    r"|\b(?:address|delivery\s+address|pata)\b.*\b(?:update|change|correct|edit|wrong|galat|badal(?:na|o|iye)?|dena|bhejna)\b"
    r"|(?:पता|डिलीवरी\s*पता).*(?:अपडेट|बदल|सही|गलत|देना|भेजना)"
    r"|(?:अपडेट|बदल|सही|गलत).*(?:पता|डिलीवरी\s*पता)"
    r"|(?:முகவரி|முகவரியை).*(?:மாற்ற|புதுப்பிக்க|சரி|தவறு|கொடுக்க)"
    r"|(?:மாற்ற|புதுப்பிக்க|சரி|தவறு).*(?:முகவரி|முகவரியை)"
    r")",
    re.IGNORECASE,
)
_ADDRESS_DETAIL_HINT_RE = re.compile(
    r"(?:"
    r"\d"
    r"|\b(?:flat|house|h\.?\s*no|plot|street|sector|colony|nagar|lane|cross|block|phase|near|landmark|ke\s+paas)\b"
    r"|मकान|फ्लैट|प्लॉट|गली|सड़क|सेक्टर|कॉलोनी|नगर|लेन|के\s+पास"
    r"|வீடு|பிளாட்|தெரு|காலனி|நகர்|அருகில்"
    r")",
    re.IGNORECASE,
)


def _is_address_update_intent_only(text: str) -> bool:
    """Return True when message asks to update address without giving street/pin details."""
    if not isinstance(text, str) or not text.strip():
        return False
    if _ADDRESS_DETAIL_HINT_RE.search(text):
        return False
    return bool(_ADDRESS_UPDATE_INTENT_RE.search(text))


def _is_opt_out_message(text: str) -> bool:
    lowered = text.lower().strip()
    if any(phrase in lowered for phrase in _EXPLICIT_OPT_OUT_PHRASES):
        return True

    # Standalone "stop" ignoring punctuation and insults
    tokens = re.findall(r"[a-zA-Z]+", lowered)
    remaining = [t for t in tokens if t not in _INSULT_STOP_FILLER]
    if remaining == ["stop"] and not _TAMIL_RE.search(text) and not _DEVANAGARI_RE.search(text):
        return True
    return False


def _is_abuse_message(text: str) -> bool:
    lowered = text.lower()
    return any(pat in lowered for pat in _ABUSE_PATTERNS)


def _is_no_promise_request(text: str) -> bool:
    lowered = text.lower()
    return any(pat in lowered for pat in _NO_PROMISE_PATTERNS)


def _normalize_confirmation_text(text: str) -> str:
    cleaned = re.sub(r"[.!?,।'\"]+", "", text).strip().lower()
    return re.sub(r"\s+", " ", cleaned)


def _is_rto_affirmation(text: str) -> bool:
    if not isinstance(text, str) or not text.strip():
        return False
    if _CORRECTION_CONJUNCTION_RE.search(text):
        return False
    return _normalize_confirmation_text(text) in _RTO_AFFIRMATIONS


def _is_pure_affirmation(text: str, *, pending_action_type: str | None = None) -> bool:
    if not isinstance(text, str) or not text.strip():
        return False
    if _CORRECTION_CONJUNCTION_RE.search(text):
        return False
    cleaned = _normalize_confirmation_text(text)
    if cleaned in _PURE_AFFIRMATIONS:
        return True
    if pending_action_type == "rto" and cleaned in _RTO_AFFIRMATIONS:
        return True
    return False


def _is_pure_negation(text: str) -> bool:
    cleaned = re.sub(r"[.!?,।'\"]+", "", text).strip().lower()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned in _PURE_NEGATIONS


def _load_pending_action(conversation: Conversation) -> dict[str, Any] | None:
    if not conversation.pending_action_json:
        return None
    try:
        data = json.loads(conversation.pending_action_json)
        return data if isinstance(data, dict) else None
    except ValueError:
        return None


def _save_pending_action(conversation: Conversation, action: dict[str, Any] | None) -> None:
    conversation.pending_action_json = (
        json.dumps(action, separators=(",", ":"), ensure_ascii=False)
        if action is not None
        else None
    )


def _parse_deterministic_reattempt(
    text: str, now_ist: datetime
) -> tuple[str | None, int | None, str | None, bool]:
    """Return (date_str, day_offset, slot, has_conflict_or_ambiguity)."""
    if _OFF_TOPIC_RE.search(text) and not _DELIVERY_CONTEXT_RE.search(text):
        return None, None, None, False
    if _DATE_NEGATION_RE.search(text):
        return None, None, None, True

    # Scan longer date phrases first while masking matched spans so sub-tokens don't double-match
    masked = text
    matched_offsets: list[int] = []
    for pat, offset in _DATE_OFFSET_PATTERNS:
        found = list(pat.finditer(masked))
        if found:
            matched_offsets.append(offset)
            masked = pat.sub(" ", masked)

    explicit_dates = _EXPLICIT_DATE_RE.findall(text)
    if len(set(matched_offsets)) > 1 or len(set(explicit_dates)) > 1:
        return None, None, None, True
    if matched_offsets and explicit_dates:
        return None, None, None, True

    matched_slots: list[str] = []
    for pat, slot_name in _SLOT_PATTERNS:
        if pat.search(text):
            matched_slots.append(slot_name)

    if len(set(matched_slots)) > 1:
        return None, None, None, True

    date_str: str | None = None
    day_offset: int | None = None
    if explicit_dates:
        date_str = explicit_dates[0]
    elif matched_offsets:
        day_offset = matched_offsets[0]
        date_str = (now_ist.date() + timedelta(days=day_offset)).isoformat()

    slot = matched_slots[0] if matched_slots else None
    return date_str, day_offset, slot, False


def _save_agent_reply(
    session: Session,
    conversation: Conversation,
    lang: str,
    reply_text: str,
) -> list[str]:
    safe_reply = enforce_no_promise_reply(reply_text, lang)
    add_message(session, conversation.id, "agent", safe_reply)
    return [safe_reply]


def _reply_valid_dates_prompt(lang: str, valid_dates: list[str], reason_msg: str = "") -> str:
    dates_str = ", ".join(valid_dates)
    prefix = f"{reason_msg} " if reason_msg else ""
    return _msg(
        lang,
        {
            "en": f"{prefix}Please pick a valid IST delivery date (today to +3 days, excluding Sunday): {dates_str}, along with a slot (morning, afternoon, or evening).",
            "hinglish": f"{prefix}Kripya Sunday chhodkar valid delivery date chunein ({dates_str}) aur slot batayein (subah, dopahar, ya shaam).",
            "hi": f"{prefix}कृपया रविवार छोड़कर मान्य डिलीवरी तिथि ({dates_str}) और समय (सुबह, दोपहर या शाम) चुनें।",
            "ta": f"{prefix}ஞாயிறு தவிர்த்து சரியான தேதி ({dates_str}) மற்றும் நேரத்தை (காலை, மதியம் அல்லது மாலை) தேர்வு செய்யவும்.",
        },
    )


def _reply_ask_confirmation(lang: str, action: dict[str, Any]) -> str:
    act = action.get("action")
    if act == "reattempt":
        d = action["date_str"]
        s = action["slot"]
        return _msg(
            lang,
            {
                "en": f"Please confirm: should I schedule your re-attempt for {d} ({s})?",
                "hinglish": f"Kripya confirm karein: kya main aapki delivery {d} ({s}) ke liye schedule kar doon?",
                "hi": f"कृपया पुष्टि करें: क्या मैं आपकी पुनः डिलीवरी {d} ({s}) के लिए शेड्यूल कर दूँ?",
                "ta": f"தயவுசெய்து உறுதிப்படுத்தவும்: {d} ({s}) அன்று மறு முயற்சி அமைக்கலாமா?",
            },
        )
    if act == "address_update":
        pin = action["pincode"]
        lm = action.get("landmark") or ""
        return _msg(
            lang,
            {
                "en": f"Please confirm updating your delivery address (landmark: {lm}, pincode: {pin}) and scheduling re-attempt?",
                "hinglish": f"Kripya confirm karein: kya main updated address (landmark: {lm}, pincode: {pin}) save kar doon?",
                "hi": f"कृपया पुष्टि करें: क्या मैं नया पता (लैंडमार्क: {lm}, पिनकोड: {pin}) अपडेट कर दूँ?",
                "ta": f"தயவுசெய்து உறுதிப்படுத்தவும்: புதுப்பிக்கப்பட்ட முகவரி (அடையாளம்: {lm}, பின்கோடு: {pin}) சேமிக்கலாமா?",
            },
        )
    if act == "prepaid":
        return _msg(
            lang,
            {
                "en": "Please confirm: would you like me to switch this shipment to prepaid online payment?",
                "hinglish": "Kripya confirm karein: kya main is order ko prepaid online payment mein badal doon?",
                "hi": "कृपया पुष्टि करें: क्या मैं इस ऑर्डर को प्रीपेड ऑनलाइन भुगतान में बदल दूँ?",
                "ta": "தயவுசெய்து உறுதிப்படுத்தவும்: இந்த ஆர்டரை ஆன்லைன் ப்ரீபெய்டாக மாற்றலாமா?",
            },
        )
    return _msg(
        lang,
        {
            "en": "Please confirm: should I cancel this order and mark it for Return-to-Origin (RTO)?",
            "hinglish": "Kripya confirm karein: kya main is order ko cancel karke RTO mark kar doon?",
            "hi": "कृपया पुष्टि करें: क्या मैं इस ऑर्डर को रद्द करके वापस (RTO) दर्ज कर दूँ?",
            "ta": "தயவுசெய்து உறுதிப்படுத்தவும்: இந்த ஆர்டரை ரத்து செய்து திருப்பி அனுப்ப (RTO) பதிவு செய்யலாமா?",
        },
    )


async def _execute_confirmed_action(
    session: Session,
    tms_client: TMSClient,
    conversation: Conversation,
    shipment: Shipment,
    pending_action: dict[str, Any],
    lang: str,
    now_ist: datetime,
) -> list[str]:
    action_name = pending_action.get("action")

    # Correction 7: revalidate date at confirmation time
    if action_name == "reattempt":
        date_str = str(pending_action.get("date_str") or "")
        slot = str(pending_action.get("slot") or "")
        try:
            validate_reattempt(date_str, slot, now_ist=now_ist)
        except ValueError as exc:
            _save_pending_action(conversation, None)
            conversation.state = "awaiting_info"
            session.commit()
            valid_dates = get_valid_reattempt_dates(now_ist)
            return _save_agent_reply(
                session,
                conversation,
                lang,
                _reply_valid_dates_prompt(lang, valid_dates, str(exc)),
            )

    try:
        api_key = _resolve_conversation_api_key(conversation)
        if action_name == "reattempt":
            await tms_client.schedule_reattempt(
                shipment.awb,
                str(pending_action["date_str"]),
                str(pending_action["slot"]),
                note="Confirmed via NDR chat",
                api_key=api_key,
                ndr_id=shipment.ndr_id,
                now_ist=now_ist,
            )
            target_status = "rescued"
            outcome_action = "reattempt"
        elif action_name == "address_update":
            line1 = str(pending_action["line1"])
            landmark = str(pending_action.get("landmark") or "")
            city = str(pending_action.get("city") or shipment.address_city or "")
            pincode = str(pending_action["pincode"])
            await tms_client.update_address(
                shipment.awb,
                line1=line1,
                landmark=landmark,
                city=city,
                pincode=pincode,
                api_key=api_key,
                ndr_id=shipment.ndr_id,
            )
            mark_shipment_address_corrected(
                session,
                shipment.awb,
                line1=line1,
                landmark=landmark,
                city=city,
                pincode=pincode,
            )
            target_status = "rescued"
            outcome_action = "address_update"
        elif action_name == "prepaid":
            await tms_client.switch_to_prepaid(
                shipment.awb,
                api_key=api_key,
                ndr_id=shipment.ndr_id,
            )
            target_status = "rescued"
            outcome_action = "prepaid"
        elif action_name == "rto":
            await tms_client.mark_rto(
                shipment.awb,
                reason=str(pending_action.get("reason") or "customer_refused"),
                api_key=api_key,
                ndr_id=shipment.ndr_id,
            )
            target_status = "rto_confirmed"
            outcome_action = "rto"
        else:
            _save_pending_action(conversation, None)
            conversation.state = "awaiting_info"
            session.commit()
            return _save_agent_reply(
                session,
                conversation,
                lang,
                _msg(
                    lang,
                    {
                        "en": "Please let me know how you'd like to proceed with your delivery.",
                        "hinglish": "Kripya batayein ki aap apni delivery kaise aage badhana chahenge.",
                        "hi": "कृपया बताएं कि आप अपनी डिलीवरी को कैसे आगे बढ़ाना चाहते हैं।",
                        "ta": "உங்கள் டெலிவரியை எப்படி தொடர விரும்புகிறீர்கள் என தெரிவிக்கவும்.",
                    },
                ),
            )
    except (TMSClientError, ValueError, Exception) as exc:
        # Correction 1: keep pending_action, do not resolve, append failure, escalate to ops
        logger.warning(
            "TMS write-back failed for AWB %s (%s): %s",
            shipment.awb,
            action_name,
            type(exc).__name__,
        )
        conversation.state = "escalated_ops"
        conversation.eval_tms_api_key = None
        shipment.status = "escalated_ops"
        session.commit()
        append_timeline_event(
            session,
            awb=shipment.awb,
            event_type="tms_writeback_failed",
            summary=f"TMS write-back failed for {action_name}; escalated to ops",
            conversation_id=conversation.id,
            metadata={"action": action_name, "error_type": type(exc).__name__},
        )
        return _save_agent_reply(
            session,
            conversation,
            lang,
            _msg(
                lang,
                {
                    "en": "Your request is not confirmed yet due to a temporary system delay. Our operations team has been notified to complete it for you.",
                    "hinglish": "System delay ke karan aapka request abhi confirm nahi hua hai. Humari operations team ko notify kar diya gaya hai.",
                    "hi": "तकनीकी देरी के कारण आपका अनुरोध अभी पक्का नहीं हो पाया है। हमारी ऑपरेशंस टीम इसे पूरा करने के लिए सूचित कर दी गई है।",
                    "ta": "தற்காலிக தாமதம் காரணமாக உங்கள் கோரிக்கை இன்னும் உறுதிப்படுத்தப்படவில்லை. எங்கள் செயல்பாட்டுக் குழுவிற்கு தகவல் அளிக்கப்பட்டுள்ளது.",
                },
            ),
        )

    # Confirmed 2xx write-back succeeded
    _save_pending_action(conversation, None)
    close_conversation(
        session,
        conversation.id,
        "resolved",
        shipment_status=target_status,
        outcome_action=outcome_action,
    )
    append_timeline_event(
        session,
        awb=shipment.awb,
        event_type="tms_writeback_succeeded",
        summary=f"TMS write-back completed: {outcome_action}",
        conversation_id=conversation.id,
        metadata={"action": outcome_action, "shipment_status": target_status},
    )

    confirm_replies = {
        "reattempt": {
            "en": f"Confirmed! Your {shipment.brand or 'order'} ({shipment.awb}) re-attempt is scheduled for {pending_action.get('date_str')} ({pending_action.get('slot')}).",
            "hinglish": f"Confirm ho gaya! Aapka order ({shipment.awb}) {pending_action.get('date_str')} ({pending_action.get('slot')}) ko re-attempt ke liye schedule ho gaya hai.",
            "hi": f"पुष्टि हो गई! आपका ऑर्डर ({shipment.awb}) {pending_action.get('date_str')} ({pending_action.get('slot')}) के लिए री-अटेम्प्ट शेड्यूल हो गया है।",
            "ta": f"உறுதி செய்யப்பட்டது! உங்கள் ஆர்டர் ({shipment.awb}) {pending_action.get('date_str')} ({pending_action.get('slot')}) மறு முயற்சிக்கு பதிவு செய்யப்பட்டது.",
        },
        "address_update": {
            "en": f"Confirmed! Your updated delivery address for {shipment.awb} has been saved.",
            "hinglish": f"Confirm ho gaya! Order {shipment.awb} ka updated address save ho gaya hai.",
            "hi": f"पुष्टि हो गई! ऑर्डर {shipment.awb} का नया पता अपडेट कर दिया गया है।",
            "ta": f"உறுதி செய்யப்பட்டது! ஆர்டர் {shipment.awb} க்கான புதிய முகவரி சேமிக்கப்பட்டது.",
        },
        "prepaid": {
            "en": f"Confirmed! Your order ({shipment.awb}) has been switched to prepaid online payment.",
            "hinglish": f"Confirm ho gaya! Aapka order ({shipment.awb}) prepaid online payment mein update ho gaya hai.",
            "hi": f"पुष्टि हो गई! आपका ऑर्डर ({shipment.awb}) प्रीपेड ऑनलाइन भुगतान में बदल दिया गया है।",
            "ta": f"உறுதி செய்யப்பட்டது! உங்கள் ஆர்டர் ({shipment.awb}) ஆன்லைன் ப்ரீபெய்டாக மாற்றப்பட்டது.",
        },
        "rto": {
            "en": f"Confirmed! Your order ({shipment.awb}) has been cancelled and marked for return (RTO).",
            "hinglish": f"Confirm ho gaya! Aapka order ({shipment.awb}) cancel karke RTO mark kar diya gaya hai.",
            "hi": f"पुष्टि हो गई! आपका ऑर्डर ({shipment.awb}) रद्द करके वापसी (RTO) के लिए दर्ज कर दिया गया है।",
            "ta": f"உறுதி செய்யப்பட்டது! உங்கள் ஆர்டர் ({shipment.awb}) ரத்து செய்யப்பட்டு திருப்பி அனுப்ப (RTO) பதிவு செய்யப்பட்டது.",
        },
    }
    return _save_agent_reply(
        session, conversation, lang, _msg(lang, confirm_replies[outcome_action])
    )


async def _handle_address_flow(
    session: Session,
    tms_client: TMSClient,
    conversation: Conversation,
    shipment: Shipment,
    parsed: ParsedAddress,
    existing_draft: dict[str, Any] | None,
    lang: str,
) -> list[str]:
    base_pending = (
        ParsedAddress(
            line1=existing_draft.get("line1"),
            landmark=existing_draft.get("landmark"),
            pincode=existing_draft.get("pincode"),
            invalid_pincode=existing_draft.get("invalid_pincode"),
        )
        if existing_draft and existing_draft.get("action") in {"address_draft", "address_update"}
        else None
    )
    merged = merge_address_fields(base_pending, parsed)

    # 1) Invalid 5-digit pincode candidate -> keep line1/landmark in draft & reject
    if parsed.invalid_pincode is not None:
        append_timeline_event(
            session,
            awb=shipment.awb,
            event_type="pincode_rejected",
            summary=f"Rejected invalid pincode format ({parsed.invalid_pincode})",
            conversation_id=conversation.id,
            metadata={"reason": "invalid_format"},
        )
        _save_pending_action(
            conversation,
            {
                "action": "address_draft",
                "line1": merged.line1,
                "landmark": merged.landmark,
                "pincode": None,
                "pincode_verified": False,
            },
        )
        conversation.state = "awaiting_info"
        session.commit()
        return _save_agent_reply(
            session,
            conversation,
            lang,
            _msg(
                lang,
                {
                    "en": f"The pincode '{parsed.invalid_pincode}' appears invalid. Please share a valid 6-digit Indian pincode.",
                    "hinglish": f"Pincode '{parsed.invalid_pincode}' sahi nahi lag raha (5 digits). Kripya sahi 6-digit pincode batayein.",
                    "hi": f"पिनकोड '{parsed.invalid_pincode}' अमान्य है। कृपया 6 अंकों का सही पिनकोड साझा करें।",
                    "ta": f"பின்கோடு '{parsed.invalid_pincode}' தவறானது. தயவுசெய்து சரியான 6 இலக்க பின்கோடை அனுப்பவும்.",
                },
            ),
        )

    # 2) Valid 6-digit pincode present -> check serviceability if not yet verified
    pincode_verified = bool(existing_draft and existing_draft.get("pincode_verified"))
    if merged.pincode and (parsed.pincode is not None or not pincode_verified):
        try:
            api_key = _resolve_conversation_api_key(conversation)
            pin_info = await tms_client.check_pincode(merged.pincode, api_key=api_key)
        except (TMSClientError, ValueError) as exc:
            logger.warning("Pincode check failed for %s: %s", shipment.awb, type(exc).__name__)
            _save_pending_action(
                conversation,
                {
                    "action": "address_draft",
                    "line1": merged.line1,
                    "landmark": merged.landmark,
                    "pincode": merged.pincode,
                    "pincode_verified": False,
                },
            )
            conversation.state = "escalated_ops"
            conversation.eval_tms_api_key = None
            shipment.status = "escalated_ops"
            session.commit()
            append_timeline_event(
                session,
                awb=shipment.awb,
                event_type="tms_writeback_failed",
                summary="Pincode serviceability check failed; escalated to ops",
                conversation_id=conversation.id,
                metadata={"action": "check_pincode", "error_type": type(exc).__name__},
            )
            return _save_agent_reply(
                session,
                conversation,
                lang,
                _msg(
                    lang,
                    {
                        "en": "We could not verify pincode serviceability right now. Our operations team will follow up shortly.",
                        "hinglish": "Abhi pincode check nahi ho paya. Humari operations team aapse jaldi sampark karegi.",
                        "hi": "अभी पिनकोड सेवा जांच नहीं हो पाई। हमारी ऑपरेशंस टीम जल्द ही आपसे संपर्क करेगी।",
                        "ta": "பின்கோடு சேவையை இப்போது சரிபார்க்க முடியவில்லை. எங்கள் குழு விரைவில் தொடர்பு கொள்ளும்.",
                    },
                ),
            )

        if not pin_info.get("valid", False) or not pin_info.get("serviceable", False):
            append_timeline_event(
                session,
                awb=shipment.awb,
                event_type="pincode_rejected",
                summary=f"Pincode {merged.pincode} is not serviceable",
                conversation_id=conversation.id,
                metadata={"pincode": merged.pincode, "serviceable": False},
            )
            _save_pending_action(
                conversation,
                {
                    "action": "address_draft",
                    "line1": merged.line1,
                    "landmark": merged.landmark,
                    "pincode": None,
                    "pincode_verified": False,
                },
            )
            conversation.state = "awaiting_info"
            session.commit()
            return _save_agent_reply(
                session,
                conversation,
                lang,
                _msg(
                    lang,
                    {
                        "en": f"Sorry, we do not deliver to pincode {merged.pincode}. Please share another serviceable 6-digit pincode or let me know if you'd like to return (RTO) the order.",
                        "hinglish": f"Maaf kijiye, pincode {merged.pincode} par delivery available nahi hai. Kripya koi doosra serviceable 6-digit pincode dein ya batayein agar order return (RTO) karna hai.",
                        "hi": f"क्षमा करें, पिनकोड {merged.pincode} पर डिलीवरी उपलब्ध नहीं है। कृपया कोई अन्य 6-अंकीय पिनकोड दें या बताएं कि क्या ऑर्डर वापस (RTO) करना है।",
                        "ta": f"மன்னிக்கவும், பின்கோடு {merged.pincode} பகுதிக்கு டெலிவரி இல்லை. வேறு 6 இலக்க பின்கோடு தரவும் அல்லது ஆர்டரை திருப்பி (RTO) அனுப்பலாமா?",
                    },
                ),
            )

        append_timeline_event(
            session,
            awb=shipment.awb,
            event_type="pincode_checked",
            summary=f"Pincode {merged.pincode} verified serviceable",
            conversation_id=conversation.id,
            metadata={"pincode": merged.pincode, "serviceable": True},
        )
        pincode_verified = True

    # 3) Check if all address fields (line1, landmark, serviceable pincode) are present
    if merged.line1 and merged.landmark and merged.pincode and pincode_verified:
        ready_action = {
            "action": "address_update",
            "line1": merged.line1,
            "landmark": merged.landmark,
            "city": shipment.address_city or "",
            "pincode": merged.pincode,
            "pincode_verified": True,
        }
        _save_pending_action(conversation, ready_action)
        conversation.state = "awaiting_confirmation"
        session.commit()
        return _save_agent_reply(
            session, conversation, lang, _reply_ask_confirmation(lang, ready_action)
        )

    # Save partial draft and ask for the specific missing piece
    _save_pending_action(
        conversation,
        {
            "action": "address_draft",
            "line1": merged.line1,
            "landmark": merged.landmark,
            "pincode": merged.pincode,
            "pincode_verified": pincode_verified,
        },
    )
    conversation.state = "awaiting_info"
    session.commit()

    if not merged.line1:
        return _save_agent_reply(
            session,
            conversation,
            lang,
            _msg(
                lang,
                {
                    "en": "Please share your house/flat number and street/colony name.",
                    "hinglish": "Kripya apna house/flat number aur street/colony ka naam batayein.",
                    "hi": "कृपया अपना मकान/फ्लैट नंबर और कॉलोनी/गली का नाम बताएं।",
                    "ta": "தயவுசெய்து உங்கள் வீடு/பிளாட் எண் மற்றும் தெரு/காலனி பெயரை தெரிவிக்கவும்.",
                },
            ),
        )
    if not merged.landmark:
        return _save_agent_reply(
            session,
            conversation,
            lang,
            _msg(
                lang,
                {
                    "en": "Got the address. Please also share a nearby landmark.",
                    "hinglish": "Address mil gaya. Kripya paas ka koi landmark bhi batayein.",
                    "hi": "पता मिल गया है। कृपया पास का कोई लैंडमार्क भी बताएं।",
                    "ta": "முகவரி கிடைத்தது. அருகிலுள்ள ஒரு அடையாளத்தையும் (landmark) தெரிவிக்கவும்.",
                },
            ),
        )
    return _save_agent_reply(
        session,
        conversation,
        lang,
        _msg(
            lang,
            {
                "en": "Please share your 6-digit delivery pincode.",
                "hinglish": "Kripya apna 6-digit delivery pincode batayein.",
                "hi": "कृपया अपना 6 अंकों का पिनकोड बताएं।",
                "ta": "தயவுசெய்து உங்கள் 6 இலக்க பின்கோடை தெரிவிக்கவும்.",
            },
        ),
    )


async def handle_customer_message(
    session: Session,
    tms_client: TMSClient,
    llm_client: GeminiLLMClient | None,
    conversation_id: str,
    text: str,
    *,
    now_ist: datetime | None = None,
) -> list[str]:
    """Process one customer message turn through guards, fast-paths, and LLM fallback."""
    conversation = session.get(Conversation, conversation_id)
    if conversation is None:
        raise ValueError(f"Conversation {conversation_id} not found.")
    shipment = session.get(Shipment, conversation.awb)
    if shipment is None:
        raise ValueError(f"Shipment {conversation.awb} not found.")

    ist_now = _now_ist(now_ist)
    tenant_fp = conversation.tenant_fingerprint or shipment.tenant_fingerprint

    # Guard 1: Already opted out -> send nothing more
    if (
        conversation.opted_out
        or shipment.status == "opted_out"
        or is_phone_opted_out(
            session, shipment.customer_phone, tenant_fingerprint=tenant_fp
        )
    ):
        return []

    # Guard 2: Persist & redact customer message, detect language (before takeover so STOP works!)
    customer_msg = add_message(session, conversation_id, "customer", text)
    append_timeline_event(
        session,
        awb=shipment.awb,
        event_type="customer_replied",
        summary=f"Customer replied: {customer_msg.redacted_text}",
        conversation_id=conversation.id,
    )

    detected_lang = detect_language(text, conversation.language)
    conversation.language = detected_lang
    session.commit()

    # Fast-Path 1 (checked BEFORE human_takeover and abuse): STOP Opt-Out -> 1 confirmation reply, then permanent suppression
    if _is_opt_out_message(text):
        try:
            api_key = _resolve_conversation_api_key(conversation)
            has_credential = True
        except MissingEvalCredentialError:
            api_key = None
            has_credential = False

        stop_confirm_text = _msg(
            detected_lang,
            {
                "en": "You have been opted out. We will not send you any further messages.",
                "hinglish": "Aapko opt-out kar diya gaya hai. Ab aapko koi aur message nahi bheja jayega.",
                "hi": "आपको ऑप्ट-आउट कर दिया गया है। अब आपको आगे कोई संदेश नहीं भेजा जाएगा।",
                "ta": "நீங்கள் விலக்கப்பட்டுள்ளீர்கள். இனி உங்களுக்கு எந்த செய்தியும் அனுப்பப்படாது.",
            },
        )
        replies = _save_agent_reply(session, conversation, detected_lang, stop_confirm_text)

        now_utc = datetime.now(timezone.utc)
        # Persist local opt-out and clear eval_tms_api_key immediately upon closure
        record_phone_opt_out(
            session,
            shipment.customer_phone,
            tenant_fingerprint=tenant_fp,
            source_awb=shipment.awb,
            commit=False,
        )
        conversation.opted_out = True
        conversation.state = "opted_out"
        conversation.resolved_at = now_utc
        conversation.eval_tms_api_key = None
        _save_pending_action(conversation, None)
        shipment.status = "opted_out"
        shipment.outcome_action = "opt_out"
        session.commit()

        append_timeline_event(
            session,
            awb=shipment.awb,
            event_type="opt_out_triggered",
            summary="Customer opted out (STOP)",
            conversation_id=conversation.id,
        )

        # Call TMS opt-out (retry once on failure if credential is available)
        opt_out_succeeded = False
        if has_credential:
            for _attempt in range(2):
                try:
                    await tms_client.mark_opt_out(
                        shipment.awb, api_key=api_key, ndr_id=shipment.ndr_id
                    )
                    opt_out_succeeded = True
                    break
                except (TMSClientError, ValueError, Exception) as exc:
                    logger.warning(
                        "TMS opt-out failed for AWB %s: %s", shipment.awb, type(exc).__name__
                    )

        if opt_out_succeeded:
            append_timeline_event(
                session,
                awb=shipment.awb,
                event_type="tms_writeback_succeeded",
                summary="TMS opt-out write-back succeeded",
                conversation_id=conversation.id,
                metadata={"action": "opt_out"},
            )
        else:
            append_timeline_event(
                session,
                awb=shipment.awb,
                event_type="tms_writeback_failed",
                summary="TMS opt-out write-back failed; local opt-out active",
                conversation_id=conversation.id,
                metadata={"action": "opt_out"},
            )

        return replies

    if conversation.human_takeover:
        return []

    # Fast-Path 2: Abuse (close_politely, no TMS write-back)
    if _is_abuse_message(text):
        _save_pending_action(conversation, None)
        close_conversation(
            session,
            conversation.id,
            "closed_abusive",
            shipment_status="closed_abusive",
            outcome_action="close_politely",
        )
        append_timeline_event(
            session,
            awb=shipment.awb,
            event_type="closed_politely",
            summary="Conversation closed politely due to abusive language; ops contact offered",
            conversation_id=conversation.id,
        )
        return _save_agent_reply(
            session,
            conversation,
            detected_lang,
            _msg(
                detected_lang,
                {
                    "en": "I understand your frustration and apologize for the inconvenience. I'm closing this chat now — if you need assistance, please contact our support desk.",
                    "hinglish": "Aapki pareshani ke liye maaf kijiye. Main yeh chat yahin band kar raha hoon — madad ke liye aap humari support team se sampark kar sakte hain.",
                    "hi": "आपकी असुविधा के लिए क्षमा चाहते हैं। मैं यह चैट यहीं बंद कर रहा हूँ — सहायता के लिए आप हमारी सपोर्ट टीम से संपर्क कर सकते हैं।",
                    "ta": "உங்கள் சிரமத்திற்கு வருந்துகிறோம். இந்த உரையாடலை இத்துடன் முடிக்கிறேன் — உதவிக்கு எங்கள் ஆதரவு குழுவைத் தொடர்பு கொள்ளலாம்.",
                },
            ),
        )

    pending_action = _load_pending_action(conversation)

    # Correction 8: After a resolved conversation, a repeated "yes" writes nothing;
    # a new clear change request starts a new confirmation.
    if conversation.state == "resolved":
        if _is_pure_affirmation(text):
            return _save_agent_reply(
                session,
                conversation,
                detected_lang,
                _msg(
                    detected_lang,
                    {
                        "en": f"Your shipment ({shipment.awb}) has already been updated. Please share any new change if needed.",
                        "hinglish": f"Aapka order ({shipment.awb}) pehle hi update ho chuka hai. Agar koi naya badlav chahiye toh batayein.",
                        "hi": f"आपका ऑर्डर ({shipment.awb}) पहले ही अपडेट हो चुका है। यदि कोई नया बदलाव चाहिए तो बताएं।",
                        "ta": f"உங்கள் ஆர்டர் ({shipment.awb}) ஏற்கனவே புதுப்பிக்கப்பட்டுள்ளது. புதிய மாற்றம் வேண்டுமெனில் தெரிவிக்கவும்.",
                    },
                ),
            )
        conversation.state = "awaiting_info"
        conversation.resolved_at = None
        _save_pending_action(conversation, None)
        pending_action = None
        session.commit()

    # Fast-Path 3: Pending Confirmation (state == "awaiting_confirmation")
    if conversation.state == "awaiting_confirmation":
        pending_type = (
            str(pending_action.get("action"))
            if isinstance(pending_action, dict) and pending_action.get("action")
            else None
        )
        if _is_pure_affirmation(text, pending_action_type=pending_type):
            if pending_type in {
                "reattempt",
                "address_update",
                "prepaid",
                "rto",
            }:
                return await _execute_confirmed_action(
                    session,
                    tms_client,
                    conversation,
                    shipment,
                    pending_action,
                    detected_lang,
                    ist_now,
                )
            # Correction 3: "Yes" with no pending action never writes
            _save_pending_action(conversation, None)
            conversation.state = "awaiting_info"
            session.commit()
            return _save_agent_reply(
                session,
                conversation,
                detected_lang,
                _msg(
                    detected_lang,
                    {
                        "en": "Could you please share the specific date/slot, address, or action you would like to confirm?",
                        "hinglish": "Kripya batayein ki aap kaunsi date/slot, address ya option confirm karna chahte hain?",
                        "hi": "कृपया बताएं कि आप कौनसी तिथि/समय, पता या विकल्प कन्फर्म करना चाहते हैं?",
                        "ta": "எந்த தேதி/நேரம், முகவரி அல்லது விருப்பத்தை உறுதிப்படுத்த விரும்புகிறீர்கள் என தெரிவிக்கவும்.",
                    },
                ),
            )

        if _is_pure_negation(text):
            _save_pending_action(conversation, None)
            conversation.state = "awaiting_info"
            session.commit()
            return _save_agent_reply(
                session,
                conversation,
                detected_lang,
                _msg(
                    detected_lang,
                    {
                        "en": "No problem — nothing was updated yet. Please tell me what you'd prefer instead.",
                        "hinglish": "Koi baat nahi — abhi kuch update nahi hua hai. Kripya batayein aapko kya badlav chahiye.",
                        "hi": "कोई बात नहीं — अभी कुछ अपडेट नहीं किया गया है। कृपया बताएं कि आप क्या बदलाव चाहते हैं।",
                        "ta": "பரவாயில்லை — இன்னும் எதுவும் மாற்றப்படவில்லை. நீங்கள் விரும்பும் மாற்றத்தைத் தெரிவிக்கவும்.",
                    },
                ),
            )

        # Incompatible cancellation affirmation or explicit RTO switch discards prior pending action
        conversation.state = "awaiting_info"
        if _is_rto_affirmation(text) or _RTO_RE.search(text):
            _save_pending_action(conversation, None)
            pending_action = None
        elif pending_action and pending_action.get("action") == "reattempt":
            # Keep date_str as draft in case correction only provides a new slot
            pending_action = {
                "action": "reattempt_draft",
                "date_str": pending_action.get("date_str"),
                "slot": pending_action.get("slot"),
            }
            _save_pending_action(conversation, pending_action)
        elif pending_action and pending_action.get("action") == "address_update":
            pending_action = {
                "action": "address_draft",
                "line1": pending_action.get("line1"),
                "landmark": pending_action.get("landmark"),
                "pincode": pending_action.get("pincode"),
                "pincode_verified": pending_action.get("pincode_verified", False),
            }
            _save_pending_action(conversation, pending_action)
        else:
            _save_pending_action(conversation, None)
            pending_action = None
        session.commit()

    # Correction 3: "Yes" with no pending action never writes
    if _is_pure_affirmation(text) and not (
        pending_action and pending_action.get("action") in {"reattempt", "address_update", "prepaid", "rto"}
    ):
        return _save_agent_reply(
            session,
            conversation,
            detected_lang,
            _msg(
                detected_lang,
                {
                    "en": "Please tell me the delivery date & slot, updated address, prepaid option, or cancellation you'd like.",
                    "hinglish": "Kripya apni delivery date aur slot, naya address, prepaid option ya cancel request batayein.",
                    "hi": "कृपया अपनी डिलीवरी तिथि/समय, नया पता, प्रीपेड या रद्द करने का विकल्प बताएं।",
                    "ta": "உங்கள் டெலிவரி தேதி/நேரம், புதிய முகவரி, ப்ரீபெய்ட் அல்லது ரத்து விருப்பத்தை தெரிவிக்கவும்.",
                },
            ),
        )

    # Fast-Path 5: No-Promise Guardrail (checked early)
    if _is_no_promise_request(text):
        conversation.state = "awaiting_info"
        session.commit()
        append_timeline_event(
            session,
            awb=shipment.awb,
            event_type="no_promise_triggered",
            summary="Blocked discount/refund/free-delivery promise request",
            conversation_id=conversation.id,
            metadata={"action": "no_promise"},
        )
        return _save_agent_reply(
            session,
            conversation,
            detected_lang,
            _msg(
                detected_lang,
                {
                    "en": "I cannot offer any refund, discount, or free delivery. Would you like to schedule a re-attempt (or pay online), or should I mark it for return (RTO)?",
                    "hinglish": "Main koi discount, refund ya free delivery nahi de sakta. Kya aap re-attempt schedule karna chahenge ya order return (RTO) kar dein?",
                    "hi": "मैं कोई छूट, रिफंड या मुफ्त डिलीवरी नहीं दे सकता। क्या आप पुनः डिलीवरी चाहते हैं या ऑर्डर वापस (RTO) करें?",
                    "ta": "நான் எந்த தள்ளுபடியோ, பணம் திரும்பப் பெறுதலோ அல்லது இலவச டெலிவரியோ வழங்க முடியாது. மறு முயற்சி செய்யலாமா அல்லது ஆர்டரை திருப்பி (RTO) அனுப்பலாமா?",
                },
            ),
        )

    # Fast-Path 4a: Address-update intent without address details (checked BEFORE extract_address_fields)
    if _is_address_update_intent_only(text):
        _save_pending_action(
            conversation,
            {
                "action": "address_draft",
                "line1": (
                    pending_action.get("line1")
                    if pending_action and pending_action.get("action") in {"address_draft", "address_update"}
                    else None
                ),
                "landmark": (
                    pending_action.get("landmark")
                    if pending_action and pending_action.get("action") in {"address_draft", "address_update"}
                    else None
                ),
                "pincode": (
                    pending_action.get("pincode")
                    if pending_action and pending_action.get("action") in {"address_draft", "address_update"}
                    else None
                ),
                "pincode_verified": (
                    bool(pending_action.get("pincode_verified"))
                    if pending_action and pending_action.get("action") in {"address_draft", "address_update"}
                    else False
                ),
            },
        )
        conversation.state = "awaiting_info"
        session.commit()
        return _save_agent_reply(
            session,
            conversation,
            detected_lang,
            _msg(
                detected_lang,
                {
                    "en": "Please share your updated delivery address (house/flat number, landmark, and 6-digit pincode).",
                    "hinglish": "Kripya apna naya address (house/flat number, landmark aur 6-digit pincode) batayein.",
                    "hi": "कृपया अपना नया पता (मकान/फ्लैट नंबर, लैंडमार्क और 6-अंकीय पिनकोड) बताएं।",
                    "ta": "தயவுசெய்து உங்கள் புதிய முகவரியை (வீடு/பிளாட் எண், அருகிலுள்ள அடையாளம் மற்றும் 6 இலக்க பின்கோடு) அனுப்பவும்.",
                },
            ),
        )

    # Fast-Path 4b: Local Address & Pincode Handling (Zero Address PII to LLM)
    parsed_addr = extract_address_fields(text)
    has_addr_fields = any(
        (
            parsed_addr.line1,
            parsed_addr.landmark,
            parsed_addr.pincode,
            parsed_addr.invalid_pincode,
        )
    )
    in_address_draft = bool(
        pending_action and pending_action.get("action") in {"address_draft", "address_update"}
    )
    rto_hit = bool(_RTO_RE.search(text))
    prepaid_hit = bool(_PREPAID_RE.search(text))

    if has_addr_fields or (in_address_draft and not rto_hit and not prepaid_hit):
        return await _handle_address_flow(
            session,
            tms_client,
            conversation,
            shipment,
            parsed_addr,
            pending_action,
            detected_lang,
        )

    # Fast-Path 6: Deterministic Reattempt / Prepaid / RTO Parsing (Correction 4)
    date_str, day_offset, slot, has_date_conflict = _parse_deterministic_reattempt(
        text, ist_now
    )
    has_reattempt_cue = bool(date_str or slot)

    # Conflicting cues or explicit negation -> ask, do not guess
    if has_date_conflict or (sum([has_reattempt_cue, prepaid_hit, rto_hit]) > 1):
        conversation.state = "awaiting_info"
        session.commit()
        return _save_agent_reply(
            session,
            conversation,
            detected_lang,
            _reply_valid_dates_prompt(
                detected_lang,
                get_valid_reattempt_dates(ist_now),
                _msg(
                    detected_lang,
                    {
                        "en": "I noticed conflicting or multiple options.",
                        "hinglish": "Aapke message mein ek se zyada ya alag options dikh rahe hain.",
                        "hi": "आपके संदेश में एक से अधिक या परस्पर विरोधी विकल्प हैं।",
                        "ta": "உங்கள் செய்தியில் ஒன்றுக்கு மேற்பட்ட அல்லது முரணான விருப்பங்கள் உள்ளன.",
                    },
                ),
            ),
        )

    if rto_hit:
        rto_action = {"action": "rto", "reason": "customer_refused"}
        _save_pending_action(conversation, rto_action)
        conversation.state = "awaiting_confirmation"
        session.commit()
        return _save_agent_reply(
            session, conversation, detected_lang, _reply_ask_confirmation(detected_lang, rto_action)
        )

    if prepaid_hit:
        prepaid_action = {"action": "prepaid"}
        _save_pending_action(conversation, prepaid_action)
        conversation.state = "awaiting_confirmation"
        session.commit()
        return _save_agent_reply(
            session,
            conversation,
            detected_lang,
            _reply_ask_confirmation(detected_lang, prepaid_action),
        )

    if has_reattempt_cue:
        draft_date = (
            pending_action.get("date_str")
            if pending_action and pending_action.get("action") == "reattempt_draft"
            else None
        )
        draft_slot = (
            pending_action.get("slot")
            if pending_action and pending_action.get("action") == "reattempt_draft"
            else None
        )
        eff_date = date_str or draft_date
        eff_slot = slot or draft_slot

        if eff_date and not eff_slot:
            # Validate date immediately before asking for slot
            try:
                validate_reattempt(eff_date, "morning", now_ist=ist_now)
            except ValueError as exc:
                _save_pending_action(conversation, None)
                conversation.state = "awaiting_info"
                session.commit()
                return _save_agent_reply(
                    session,
                    conversation,
                    detected_lang,
                    _reply_valid_dates_prompt(
                        detected_lang, get_valid_reattempt_dates(ist_now), str(exc)
                    ),
                )
            _save_pending_action(
                conversation,
                {"action": "reattempt_draft", "date_str": eff_date, "slot": None},
            )
            conversation.state = "awaiting_info"
            session.commit()
            return _save_agent_reply(
                session,
                conversation,
                detected_lang,
                _msg(
                    detected_lang,
                    {
                        "en": f"Got {eff_date}. Which delivery slot works best: morning, afternoon, or evening?",
                        "hinglish": f"{eff_date} note kar liya hai. Kaunsa slot sahi rahega: subah, dopahar, ya shaam?",
                        "hi": f"{eff_date} नोट कर लिया है। कृपया समय चुनें: सुबह, दोपहर या शाम?",
                        "ta": f"{eff_date} குறிக்கப்பட்டது. எந்த நேரம் வசதியாக இருக்கும்: காலை, மதியம் அல்லது மாலை?",
                    },
                ),
            )

        if eff_slot and not eff_date:
            _save_pending_action(
                conversation,
                {"action": "reattempt_draft", "date_str": None, "slot": eff_slot},
            )
            conversation.state = "awaiting_info"
            session.commit()
            return _save_agent_reply(
                session,
                conversation,
                detected_lang,
                _reply_valid_dates_prompt(
                    detected_lang,
                    get_valid_reattempt_dates(ist_now),
                    _msg(
                        detected_lang,
                        {
                            "en": f"Got the {eff_slot} slot.",
                            "hinglish": f"{eff_slot} slot note kar liya hai.",
                            "hi": f"{eff_slot} स्लॉट नोट कर लिया है।",
                            "ta": f"{eff_slot} நேரம் குறிக்கப்பட்டது.",
                        },
                    ),
                ),
            )

        if eff_date and eff_slot:
            try:
                validate_reattempt(eff_date, eff_slot, now_ist=ist_now)
            except ValueError as exc:
                _save_pending_action(conversation, None)
                conversation.state = "awaiting_info"
                session.commit()
                return _save_agent_reply(
                    session,
                    conversation,
                    detected_lang,
                    _reply_valid_dates_prompt(
                        detected_lang, get_valid_reattempt_dates(ist_now), str(exc)
                    ),
                )

            ready_reattempt = {
                "action": "reattempt",
                "date_str": eff_date,
                "slot": eff_slot,
                "day_offset": day_offset,
            }
            _save_pending_action(conversation, ready_reattempt)
            conversation.state = "awaiting_confirmation"
            session.commit()
            return _save_agent_reply(
                session,
                conversation,
                detected_lang,
                _reply_ask_confirmation(detected_lang, ready_reattempt),
            )

    # LLM Free-Text Fallback (Correction 5: check is_safe_for_llm & filter safe history)
    conv_ctx = {
        "reason_code": shipment.reason_code,
        "state": conversation.state,
        "collecting_address": shipment.reason_code == "ADDRESS_ISSUE" or in_address_draft,
    }
    if not is_safe_for_llm(customer_msg.redacted_text, conv_ctx):
        conversation.state = "awaiting_info"
        session.commit()
        if (
            _OFF_TOPIC_RE.search(text)
            and not _DELIVERY_CONTEXT_RE.search(text)
            and not has_addr_fields
            and not in_address_draft
        ):
            return _save_agent_reply(
                session,
                conversation,
                detected_lang,
                _msg(
                    detected_lang,
                    {
                        "en": f"I can help only with your {shipment.brand or 'Dellivery'} delivery ({shipment.awb}). Would you like to schedule a re-attempt (date & slot), update your address, switch to prepaid, or cancel (RTO)?",
                        "hinglish": f"Main sirf aapke {shipment.brand or 'Dellivery'} order ({shipment.awb}) ki delivery mein madad kar sakta hoon. Kripya re-attempt date/slot, naya address, prepaid ya cancel option batayein.",
                        "hi": f"मैं केवल आपके {shipment.brand or 'Dellivery'} ऑर्डर ({shipment.awb}) की डिलीवरी में सहायता कर सकता हूँ। कृपया री-अटेम्प्ट तिथि/समय, नया पता, प्रीपेड या रद्द विकल्प बताएं।",
                        "ta": f"உங்கள் {shipment.brand or 'Dellivery'} ஆர்டர் ({shipment.awb}) டெலிவரிக்கு மட்டுமே உதவ முடியும். மறு முயற்சி தேதி/நேரம், புதிய முகவரி, ப்ரீபெய்ட் அல்லது ரத்து விருப்பத்தைத் தெரிவிக்கவும்.",
                    },
                ),
            )
        return _save_agent_reply(
            session,
            conversation,
            detected_lang,
            _msg(
                detected_lang,
                {
                    "en": "Please share your complete house/flat number, a nearby landmark, and your 6-digit pincode.",
                    "hinglish": "Kripya apna poora house/flat number, paas ka landmark aur 6-digit pincode ek saath batayein.",
                    "hi": "कृपया अपना पूरा मकान/फ्लैट नंबर, पास का लैंडमार्क और 6 अंकों का पिनकोड साझा करें।",
                    "ta": "தயவுசெய்து உங்கள் வீடு/பிளாட் எண், அருகிலுள்ள அடையாளம் மற்றும் 6 இலக்க பின்கோடை தெரிவிக்கவும்.",
                },
            ),
        )

    if llm_client is not None and getattr(
        llm_client, "is_configured", bool(getattr(llm_client, "_api_key", True))
    ):
        all_msgs = (
            session.query(Message)
            .filter(Message.conversation_id == conversation.id)
            .order_by(Message.id.asc())
            .all()
        )
        safe_history = [
            {"sender": m.sender, "redacted_text": m.redacted_text}
            for m in all_msgs[:-1]
            if is_safe_for_llm(m.redacted_text, conv_ctx)
        ]
        safe_input = is_safe_for_llm(customer_msg.redacted_text, conv_ctx)
        llm_res = await llm_client.classify_and_extract(
            redacted_text=customer_msg.redacted_text,
            history=safe_history,
            reason_code=shipment.reason_code,
            brand=shipment.brand,
            cod_amount=shipment.cod_amount,
            valid_dates=get_valid_reattempt_dates(ist_now),
            language=detected_lang,
            conversation_context=conv_ctx,
        )
        tenant_fp = conversation.tenant_fingerprint or shipment.tenant_fingerprint
        model_name = str(getattr(llm_client, "model", "") or "")
        if llm_res is not None:
            prompt_tokens = int(getattr(llm_res, "prompt_tokens", 0) or 0)
            completion_tokens = int(getattr(llm_res, "completion_tokens", 0) or 0)
            total_tokens = int(getattr(llm_res, "total_tokens", 0) or 0)
            cost_inr = float(getattr(llm_res, "cost_inr", 0.0) or 0.0)
            used_model = str(getattr(llm_res, "model", "") or model_name)
            record_llm_usage(
                session,
                conversation_id=conversation.id,
                awb=shipment.awb,
                model=used_model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                cost_inr=cost_inr,
                tenant_fingerprint=tenant_fp,
            )
            logger.info(
                "llm_used awb=%s intent=%s lang=%s tokens=%s",
                shipment.awb,
                llm_res.intent,
                detected_lang,
                total_tokens,
            )
            append_timeline_event(
                session,
                awb=shipment.awb,
                event_type="llm_used",
                summary=f"Gemini classified free text (intent={llm_res.intent})",
                conversation_id=conversation.id,
                metadata={
                    "llm_used": True,
                    "intent": llm_res.intent,
                    "language": detected_lang,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": total_tokens,
                    "cost_inr": cost_inr,
                },
            )
        elif safe_input:
            record_llm_failure(
                session,
                conversation_id=conversation.id,
                awb=shipment.awb,
                model=model_name,
                error_type="llm_unavailable",
                tenant_fingerprint=tenant_fp,
            )
            append_timeline_event(
                session,
                awb=shipment.awb,
                event_type="llm_failed",
                summary="Gemini fallback failed or timed out; used deterministic redirect",
                conversation_id=conversation.id,
                metadata={"llm_used": False, "llm_failed": True},
            )
        if llm_res is not None:
            reply_lang = detected_lang
            if llm_res.intent == "no_promise":
                conversation.state = "awaiting_info"
                session.commit()
                append_timeline_event(
                    session,
                    awb=shipment.awb,
                    event_type="no_promise_triggered",
                    summary="Blocked discount/refund/free-delivery promise request (LLM intent)",
                    conversation_id=conversation.id,
                    metadata={"action": "no_promise"},
                )
                return _save_agent_reply(
                    session,
                    conversation,
                    reply_lang,
                    llm_res.reply_text
                    or _msg(
                        reply_lang,
                        {
                            "en": "I cannot offer any discount, refund, or free delivery. Would you like to schedule a re-attempt or return (RTO) the order?",
                            "hinglish": "Main discount, refund ya free delivery nahi de sakta. Kya aap re-attempt ya return (RTO) chahenge?",
                            "hi": "मैं कोई छूट, रिफंड या मुफ्त डिलीवरी नहीं दे सकता। क्या आप पुनः डिलीवरी या वापसी (RTO) चाहेंगे?",
                            "ta": "தள்ளுபடி அல்லது பணம் திருப்பித் தருதல் வழங்க முடியாது. மறு முயற்சி அல்லது Rto செய்யலாமா?",
                        },
                    ),
                )
            if llm_res.intent == "close_politely":
                close_conversation(
                    session,
                    conversation.id,
                    "closed_abusive",
                    shipment_status="closed_abusive",
                    outcome_action="close_politely",
                )
                append_timeline_event(
                    session,
                    awb=shipment.awb,
                    event_type="closed_politely",
                    summary="Conversation closed politely (LLM intent)",
                    conversation_id=conversation.id,
                )
                return _save_agent_reply(
                    session,
                    conversation,
                    reply_lang,
                    llm_res.reply_text
                    or _msg(
                        reply_lang,
                        {
                            "en": "I apologize for the trouble and am closing this chat now. Please reach out to our support team if needed.",
                            "hinglish": "Asamadhan ke liye maafi. Main chat band kar raha hoon — support team se sampark kar sakte hain.",
                            "hi": "असुविधा के लिए क्षमा। मैं चैट बंद कर रहा हूँ — सहायता हेतु सपोर्ट टीम से संपर्क करें।",
                            "ta": "சிரமத்திற்கு வருந்துகிறோம். உரையாடலை முடிக்கிறேன் — ஆதரவு குழுவைத் தொடர்பு கொள்ளவும்.",
                        },
                    ),
                )
            if llm_res.intent == "prepaid":
                prepaid_action = {"action": "prepaid"}
                _save_pending_action(conversation, prepaid_action)
                conversation.state = "awaiting_confirmation"
                session.commit()
                return _save_agent_reply(
                    session,
                    conversation,
                    reply_lang,
                    _reply_ask_confirmation(reply_lang, prepaid_action),
                )
            if llm_res.intent == "rto":
                rto_action = {"action": "rto", "reason": "customer_refused"}
                _save_pending_action(conversation, rto_action)
                conversation.state = "awaiting_confirmation"
                session.commit()
                return _save_agent_reply(
                    session,
                    conversation,
                    reply_lang,
                    _reply_ask_confirmation(reply_lang, rto_action),
                )
            if llm_res.intent == "reattempt":
                cand_date = llm_res.date_str
                if cand_date is None and llm_res.day_offset is not None:
                    cand_date = (
                        ist_now.date() + timedelta(days=llm_res.day_offset)
                    ).isoformat()
                cand_slot = llm_res.slot
                if cand_date and not cand_slot:
                    try:
                        validate_reattempt(cand_date, "morning", now_ist=ist_now)
                        _save_pending_action(
                            conversation,
                            {"action": "reattempt_draft", "date_str": cand_date, "slot": None},
                        )
                        conversation.state = "awaiting_info"
                        session.commit()
                        return _save_agent_reply(
                            session,
                            conversation,
                            reply_lang,
                            _msg(
                                reply_lang,
                                {
                                    "en": f"Got {cand_date}. Which delivery slot works best: morning, afternoon, or evening?",
                                    "hinglish": f"{cand_date} note kar liya hai. Kaunsa slot sahi rahega: subah, dopahar, ya shaam?",
                                    "hi": f"{cand_date} नोट कर लिया है। कृपया समय चुनें: सुबह, दोपहर या शाम?",
                                    "ta": f"{cand_date} குறிக்கப்பட்டது. எந்த நேரம் வசதியாக இருக்கும்: காலை, மதியம் அல்லது மாலை?",
                                },
                            ),
                        )
                    except ValueError as exc:
                        return _save_agent_reply(
                            session,
                            conversation,
                            reply_lang,
                            _reply_valid_dates_prompt(
                                reply_lang, get_valid_reattempt_dates(ist_now), str(exc)
                            ),
                        )
                if cand_date and cand_slot:
                    try:
                        validate_reattempt(cand_date, cand_slot, now_ist=ist_now)
                        ready = {
                            "action": "reattempt",
                            "date_str": cand_date,
                            "slot": cand_slot,
                            "day_offset": llm_res.day_offset,
                        }
                        _save_pending_action(conversation, ready)
                        conversation.state = "awaiting_confirmation"
                        session.commit()
                        return _save_agent_reply(
                            session,
                            conversation,
                            reply_lang,
                            _reply_ask_confirmation(reply_lang, ready),
                        )
                    except ValueError as exc:
                        return _save_agent_reply(
                            session,
                            conversation,
                            reply_lang,
                            _reply_valid_dates_prompt(
                                reply_lang, get_valid_reattempt_dates(ist_now), str(exc)
                            ),
                        )
            if llm_res.intent in {"redirect", "unclear"} and llm_res.reply_text:
                conversation.state = "awaiting_info"
                session.commit()
                return _save_agent_reply(session, conversation, reply_lang, llm_res.reply_text)

    # Deterministic polite redirect fallback (never crashes even if LLM is disabled/unavailable)
    conversation.state = "awaiting_info"
    session.commit()
    return _save_agent_reply(
        session,
        conversation,
        detected_lang,
        _msg(
            detected_lang,
            {
                "en": f"I can help only with your {shipment.brand or 'Dellivery'} delivery ({shipment.awb}). Would you like to schedule a re-attempt (date & slot), update your address, switch to prepaid, or cancel (RTO)?",
                "hinglish": f"Main sirf aapke {shipment.brand or 'Dellivery'} order ({shipment.awb}) ki delivery mein madad kar sakta hoon. Kripya re-attempt date/slot, naya address, prepaid ya cancel option batayein.",
                "hi": f"मैं केवल आपके {shipment.brand or 'Dellivery'} ऑर्डर ({shipment.awb}) की डिलीवरी में सहायता कर सकता हूँ। कृपया री-अटेम्प्ट तिथि/समय, नया पता, प्रीपेड या रद्द विकल्प बताएं।",
                "ta": f"உங்கள் {shipment.brand or 'Dellivery'} ஆர்டர் ({shipment.awb}) டெலிவரிக்கு மட்டுமே உதவ முடியும். மறு முயற்சி தேதி/நேரம், புதிய முகவரி, ப்ரீபெய்ட் அல்லது ரத்து விருப்பத்தைத் தெரிவிக்கவும்.",
            },
        ),
    )


def trigger_no_reply_reminder(
    session: Session,
    conversation_id: str,
    *,
    now_utc: datetime | None = None,
) -> list[str]:
    """Send 1 polite reminder if eligible; suppress on takeover, opt-out, or closed states."""
    conversation = session.get(Conversation, conversation_id)
    if conversation is None:
        raise ValueError(f"Conversation {conversation_id} not found.")
    shipment = session.get(Shipment, conversation.awb)
    if shipment is None:
        raise ValueError(f"Shipment {conversation.awb} not found.")

    tenant_fp = conversation.tenant_fingerprint or shipment.tenant_fingerprint
    if (
        conversation.human_takeover
        or conversation.opted_out
        or shipment.status == "opted_out"
        or is_phone_opted_out(
            session, shipment.customer_phone, tenant_fingerprint=tenant_fp
        )
        or conversation.state in CLOSED_CONVERSATION_STATES
    ):
        return []

    lang = normalize_language(conversation.language)
    if not conversation.reminder_sent:
        reminder_text = _msg(
            lang,
            {
                "en": f"Reminder: Please reply regarding your {shipment.brand or 'Dellivery'} order ({shipment.awb}) so we can arrange delivery or update your preferences.",
                "hinglish": f"Reminder: Kripya apne {shipment.brand or 'Dellivery'} order ({shipment.awb}) ke liye reply karein taaki hum delivery arrange kar sakein.",
                "hi": f"अनुस्मारक: कृपया अपने {shipment.brand or 'Dellivery'} ऑर्डर ({shipment.awb}) के लिए उत्तर दें ताकि हम डिलीवरी की व्यवस्था कर सकें।",
                "ta": f"நினைவூட்டல்: உங்கள் {shipment.brand or 'Dellivery'} ஆர்டர் ({shipment.awb}) டெலிவரிக்காக தயவுசெய்து பதிலளிக்கவும்.",
            },
        )
        conversation.reminder_sent = True
        session.commit()
        replies = _save_agent_reply(session, conversation, lang, reminder_text)
        rem_msg = (
            session.query(Message)
            .filter(Message.conversation_id == conversation.id, Message.sender == "agent")
            .order_by(Message.id.desc())
            .first()
        )
        ev = append_timeline_event(
            session,
            awb=shipment.awb,
            event_type="reminder_sent",
            summary="Sent 1 polite no-reply reminder",
            conversation_id=conversation.id,
            metadata=(
                {"reminder_message_id": rem_msg.id} if rem_msg is not None else None
            ),
        )
        if now_utc is not None:
            stamp = now_utc if now_utc.tzinfo is not None else now_utc.replace(tzinfo=timezone.utc)
            ev.created_at = stamp
            if rem_msg is not None:
                rem_msg.created_at = stamp
            conversation.last_message_at = stamp
            session.commit()
        return replies

    # Second call after reminder_sent=True -> escalate to Ops, send no second reminder
    close_conversation(
        session,
        conversation.id,
        "escalated_ops",
        shipment_status="escalated_ops",
        outcome_action="no_reply",
    )
    ev = append_timeline_event(
        session,
        awb=shipment.awb,
        event_type="escalated_ops",
        summary="Escalated to ops after no reply following reminder",
        conversation_id=conversation.id,
        metadata={"reason": "no_reply"},
    )
    if now_utc is not None:
        stamp = now_utc if now_utc.tzinfo is not None else now_utc.replace(tzinfo=timezone.utc)
        ev.created_at = stamp
        session.commit()
    return []
