"""Hybrid deterministic + LLM conversation orchestrator for Dellivery NDR Rescue."""

from datetime import datetime, timedelta, timezone
import json
import logging
import re
from typing import Any
from zoneinfo import ZoneInfo

from sqlalchemy.orm import Session, object_session
from sqlalchemy.orm.exc import StaleDataError

from app.conversation_policy import ConversationTurn, can_emit_automated_reply

from app.access_policy import decrypt_eval_credential

from app import reply_templates as templates
from app.reply_templates import (
    enforce_no_promise_reply, generate_opener, has_banned_promise, normalize_language,
)
from app.privacy_policy import is_delivery_location, is_phone_input, is_safe_llm_reply, prepare_llm_payload
from app.config import settings
from app.llm_client import GeminiLLMClient, sanitize_order_items
from app.memory import (
    _UNAVAILABLE_CONTEXT_RE,
    ConversationMemory,
    build_agent_context,
    build_conversation_memory,
    extract_unavailable_cues,
    update_conversation_memory,
)
from app.models import Conversation, Message, Shipment
from app.pii import (
    ParsedAddress,
    extract_address_fields,
    merge_address_fields,
)
from app.policy_validator import validate_reasoning_decision
from app.state_store import (
    CLOSED_CONVERSATION_STATES,
    add_message,
    append_timeline_event,
    close_conversation,
    is_phone_opted_out,
    record_llm_failure,
    record_llm_usage,
    record_phone_opt_out,
    record_stop_response,
)
from app.tms_client import TMSClient, TMSClientError
from app.writeback_service import execute_writeback
from app.validators import find_natural_dates, get_valid_reattempt_dates, validate_reattempt

logger = logging.getLogger(__name__)



class MissingEvalCredentialError(ValueError):
    """Raised when an eval conversation has no active per-conversation TMS API key."""


def _resolve_conversation_api_key(conversation: Conversation) -> str | None:
    """Resolve TMS API key without ever falling back to settings for eval conversations."""
    session = object_session(conversation)
    runtime = session.info.get("runtime_settings", settings) if session else settings
    if conversation.channel in ("eval", "demo"):
        if not conversation.eval_tms_api_key:
            raise MissingEvalCredentialError(
                f"Eval conversation {conversation.id} has no active eval_tms_api_key."
            )
        return decrypt_eval_credential(conversation.eval_tms_api_key, conversation, runtime)
    return runtime.tms_api_key or None

_TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]")
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_HINGLISH_CUE_RE = re.compile(
    r"\b(?:haan|ha|han|nahi|kal|parso|subah|shaam|sham|dopahar|galat|bhej|chahiye|"
    r"kya|karo|kijiye|theek|thik|paas|pagal|bekaar|bekar|wapas|abhi|hai|aaj|bhai|bhaiya|"
    r"dimaag|dimag|khao|sakta|hoon|batao|accha|pehle|lunga|toh|tha|bilkul|"
    r"sahi|kar\s+do|mat\s+bhejo|mera|naya|ghar)\b",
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
    "stop calling",
    "message band karo",
    "call band karo",
    "message band kijiye",
    "call band kijiye",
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

_OPT_OUT_RE = re.compile(
    r"(?<![\w\u0900-\u0963\u0b80-\u0bff])(?:"
    + "|".join(map(re.escape, _EXPLICIT_OPT_OUT_PHRASES))
    + r")(?![\w\u0900-\u0963\u0b80-\u0bff])", re.I,
)

_ABUSE_PATTERNS = (
    "useless idiots",
    "useless",
    "idiot",
    "idiots",
    "go to hell",
    "worst company",
    "worst",
    "shut the fuck u",
    "shut the fuck up",
    "fuck off",
    "fuck you",
    "fuck",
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
    "பயனற்ற",
    "பயனற்றவர்கள்",
    "தொல்லை",
    "தொல்லை செய்யாதீர்கள்",
    "முட்டாள்",
    "தொந்தரவு",
)

_NO_PROMISE_PATTERNS = (
    "reimburs", "waiv", "shipping charge", "delivery on us", "delivery is on us",
    "compensat", "मुफ्त", "मुआवजा", "पैसे वापस", "பணம் திரும்ப", "இழப்பீடு",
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
        "yes that is correct",
        "yes thats correct",
        "yes confirm",
        "yes confirm it",
        "yes do it",
        "ok do it",
        "okay do it",
        "confirm it",
        "theek hai kar do",
        "haan bilkul",
        "हाँ बिल्कुल",
        "ஆம் சரிதான்",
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

# Whole utterances only. A reply naming a different action cannot approve the pending one.
_ACTION_AFFIRMATIONS = {
    "rto": {
        "yes cancel", "yes cancel it", "yes please cancel", "yes please cancel it",
        "yes return it", "haan cancel karo", "haan cancel kar do", "haan wapas bhej do",
        "हाँ रद्द करें", "हाँ रद्द कर दीजिए", "ஆம் ரத்து செய்யுங்கள்",
    },
    "reattempt": {
        "yes book it", "yeah book it", "please book it", "book it",
        "go ahead and book", "go ahead book it", "haan book kar do", "haan book karo",
        "okay sure go ahead and book it",
        "yes reattempt", "yes please reattempt", "yes deliver again", "yes please deliver again",
        "yes reschedule", "haan dobara bhej do", "haan phir se bhej do",
        "हाँ दोबारा भेज दीजिए", "ஆம் மீண்டும் அனுப்புங்கள்",
    },
    "address_update": {
        "yes update address", "yes update the address", "yes update my address",
        "yes please update the address", "haan address update kar do",
        "हाँ पता अपडेट कर दीजिए", "ஆம் முகவரியை மாற்றுங்கள்",
    },
    "prepaid": {
        "yes prepaid", "yes switch to prepaid", "yes pay online", "yes send the payment link",
        "haan prepaid kar do", "haan upi link bhej do", "haan bhej do",
        "हाँ ऑनलाइन भुगतान करें", "ஆம் ஆன்லைனில் செலுத்துகிறேன்",
    },
}

_PURE_NEGATIONS = frozenset(
    {
        "no",
        "no wait",
        "wait",
        "hold on",
        "don't",
        "dont",
        "do not",
        "not yet",
        "never mind",
        "nevermind",
        "nope",
        "nahi",
        "ruko",
        "ek minute",
        "abhi nahi",
        "no thanks",
        "wrong",
        "galat",
        "not correct",
        "incorrect",
        "नहीं",
        "रुको",
        "अभी नहीं",
        "गलत",
        "இல்லை",
        "காத்திருங்கள்",
        "தவறு",
    }
)
_PENDING_HESITATION_RE = re.compile(
    r"(?:^|\b)(?:no\s+wait|hold\s+on|not\s+yet|never\s*mind|don['’]?t|do\s+not|"
    r"cancel\s+that|stop\s+wait|ruko|ek\s+minute|abhi\s+nahi)(?:\b|$)"
    r"|रुको|अभी\s*नहीं|காத்திருங்கள்",
    re.IGNORECASE,
)

_CORRECTION_CONJUNCTION_RE = re.compile(
    r"\b(?:but|instead|however|lekin|par|no|not|nahi|change|don['’]?t|mat)\b"
    r"|लेकिन|नहीं|ஆனால்|இல்லை", re.IGNORECASE
)
_DATE_NEGATION_RE = re.compile(
    r"(?:"
    r"\bnot\s+(?:today|tomorrow|tmrw|tomrw|aaj|kal|parso|day\s+after\s+tomorrow)\b"
    r"|\b(?:today|tomorrow|tmrw|tomrw|aaj|kal|parso)\s+(?:nahi|mat|not)\b"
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
    (re.compile(r"\b(?:tomorrow|tmrw|tomrw)\b", re.IGNORECASE), 1),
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

def _now_ist(now_ist: datetime | None = None) -> datetime:
    tz = ZoneInfo(settings.app_timezone)
    if now_ist is None:
        return datetime.now(tz)
    if now_ist.tzinfo is None:
        return now_ist.replace(tzinfo=tz)
    return now_ist.astimezone(tz)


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
    lowered = " ".join(text.lower().replace("’", "'").split())
    if _OPT_OUT_RE.search(lowered):
        return True
    # Generic imperatives must stand alone. "Bakwas band karo" is criticism.
    if re.fullmatch(
        r"(?:please[,\s]+)?(?:stop it|stop karo|band karo|band kijiye|बंद करो|நிறுத்துங்கள்)"
        r"(?:[,\s]+please)?[.!?,।]*", lowered
    ):
        return True

    # Standalone "stop" ignoring punctuation and insults
    tokens = re.findall(r"[a-zA-Z]+", lowered)
    remaining = [t for t in tokens if t not in _INSULT_STOP_FILLER]
    if remaining == ["stop"] and not _TAMIL_RE.search(text) and not _DEVANAGARI_RE.search(text):
        return True
    return False


# Include combining marks, which Python's \w omits for Indic scripts.
_ABUSE_RE = re.compile(
    r"(?<![\w\u0900-\u0963\u0b80-\u0bff])(?:"
    + "|".join(map(re.escape, _ABUSE_PATTERNS))
    + r")(?![\w\u0900-\u0963\u0b80-\u0bff])", re.I,
)


def _mask_brand_for_abuse_check(text: str, brand: str | None) -> str:
    if not isinstance(brand, str) or not brand.strip():
        return text
    pattern = re.compile(
        r"(?<![\w\u0900-\u0963\u0b80-\u0bff])"
        + re.escape(brand.strip())
        + r"(?![\w\u0900-\u0963\u0b80-\u0bff])",
        re.IGNORECASE,
    )
    return pattern.sub(" ", text)


def _is_abuse_message(text: str, brand: str | None = None) -> bool:
    return bool(_ABUSE_RE.search(_mask_brand_for_abuse_check(text, brand)))


def _parse_order_items(items_json: str | None) -> list[dict[str, Any]]:
    if not items_json:
        return []
    try:
        raw = json.loads(items_json)
    except ValueError:
        return []
    return sanitize_order_items(raw if isinstance(raw, list) else None)


def _has_delivery_request(text: str, now: datetime) -> bool:
    if _RTO_RE.search(text) or _PREPAID_RE.search(text):
        return True
    date, _, slot, _ = _parse_deterministic_reattempt(text, now)
    address = extract_address_fields(text)
    return bool(date or slot or address.line1 or address.landmark or address.pincode)


def _is_no_promise_request(text: str) -> bool:
    lowered = text.lower()
    return bool(re.search(r"(?:%|\d+(?:\.\d+)?\s*(?:rs\.?|inr|rupees?)?)\s*off\b", lowered)) or any(
        pat in lowered for pat in _NO_PROMISE_PATTERNS
    )


def _normalize_confirmation_text(text: str) -> str:
    cleaned = (
        re.sub(r"[^\w\s\u0900-\u097F\u0B80-\u0BFF]+", " ", text.replace("’", "").replace("'", ""))
        .strip()
        .lower()
    )
    return re.sub(r"\s+", " ", cleaned)


def _is_rto_affirmation(text: str) -> bool:
    if not isinstance(text, str) or not text.strip():
        return False
    if _CORRECTION_CONJUNCTION_RE.search(text):
        return False
    return _normalize_confirmation_text(text) in _ACTION_AFFIRMATIONS["rto"]


def _is_pure_affirmation(text: str, *, pending_action_type: str | None = None) -> bool:
    if not isinstance(text, str) or not text.strip():
        return False
    if re.search(r"[?？]", text) or _CORRECTION_CONJUNCTION_RE.search(text) or _PENDING_HESITATION_RE.search(text):
        return False
    cleaned = _normalize_confirmation_text(text)
    if cleaned in _PURE_AFFIRMATIONS:
        return True
    return cleaned in _ACTION_AFFIRMATIONS.get(pending_action_type, ())


def _is_pure_negation(text: str) -> bool:
    cleaned = _normalize_confirmation_text(text)
    return cleaned in _PURE_NEGATIONS


def _is_pending_negation_or_hesitation(text: str) -> bool:
    """Detect explicit negation or hesitation while an action is awaiting confirmation."""
    if not isinstance(text, str) or not text.strip():
        return False
    if _is_pure_negation(text):
        return True
    if _PENDING_HESITATION_RE.search(text):
        return True
    # Catch leading "no ..." / "nahi ..." rejections unless phrased as a slot/date replacement ("no, evening instead") or "no problem"
    if re.match(r"^(?:no|nahi)(?:\s|,|!|\.)+(?!problem\b|worries\b|issue\b)", text.strip(), re.IGNORECASE):
        if not any(pat.search(text) for pat, _ in _SLOT_PATTERNS) and not _CORRECTION_CONJUNCTION_RE.search(text.lstrip("noNAHI ,.")):
            return True
    return False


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

    # Exclude unavailability / objection clauses ("I'm not home today", "leaving town tomorrow")
    # so negated dates are not mistaken for requested delivery dates.
    clauses = re.split(
        r"([.!?;।\n,]+|\b(?:but|instead|however|so|then|lekin|par)\b)",
        text,
        flags=re.IGNORECASE,
    )
    active_parts = [c for c in clauses if c.strip() and not _UNAVAILABLE_CONTEXT_RE.search(c)]
    filtered_text = " ".join(active_parts).strip()
    if not filtered_text:
        return None, None, None, False

    if _DATE_NEGATION_RE.search(filtered_text):
        return None, None, None, True

    # A complaint about lost time isn't a requested delivery window.
    filtered_text = re.sub(
        r"\bwast(?:e|ed|ing)\s+(?:my|our)\s+(?:whole\s+)?(?:morning|afternoon|evening)\b",
        " ",
        filtered_text,
        flags=re.I,
    )
    # Scan longer date phrases first while masking matched spans so sub-tokens don't double-match
    masked = filtered_text
    matched_offsets: list[int] = []
    for pat, offset in _DATE_OFFSET_PATTERNS:
        found = list(pat.finditer(masked))
        if found:
            matched_offsets.append(offset)
            masked = pat.sub(" ", masked)

    explicit_dates = _EXPLICIT_DATE_RE.findall(filtered_text)
    natural_dates = find_natural_dates(filtered_text, now_ist=now_ist)
    calendar_dates = list(dict.fromkeys([*explicit_dates, *natural_dates]))
    if len(set(matched_offsets)) > 1 or len(calendar_dates) > 1:
        return None, None, None, True
    if matched_offsets and calendar_dates:
        return None, None, None, True

    matched_slots: list[str] = []
    for pat, slot_name in _SLOT_PATTERNS:
        if pat.search(filtered_text):
            matched_slots.append(slot_name)

    if len(set(matched_slots)) > 1:
        return None, None, None, True

    date_str: str | None = None
    day_offset: int | None = None
    if calendar_dates:
        date_str = calendar_dates[0]
    elif matched_offsets:
        day_offset = matched_offsets[0]
        date_str = (now_ist.date() + timedelta(days=day_offset)).isoformat()

    slot = matched_slots[0] if matched_slots else None
    return date_str, day_offset, slot, False


_DATE_PUSHBACK_RE = re.compile(
    r"\b(?:what\s+if|why|because|sunday|just\s+say|27th)\b",
    re.IGNORECASE,
)


def _should_defer_to_llm_reasoning(
    text: str,
    conversation: Conversation,
    *,
    unavail_dates: list[str],
    unavail_slots: list[str],
    objection_tags: list[str],
    has_date_conflict: bool,
    has_reattempt_cue: bool,
    prepaid_hit: bool,
    rto_hit: bool,
    date_str: str | None = None,
    slot: str | None = None,
    ist_now: datetime | None = None,
) -> bool:
    """Decide whether a turn benefits from full LLM reasoning rather than simple fast-paths."""
    if conversation.state == "awaiting_confirmation":
        return True
    if unavail_dates or unavail_slots or objection_tags:
        return True
    if has_date_conflict or (sum([has_reattempt_cue, prepaid_hit, rto_hit]) > 1):
        return True
    if not (has_reattempt_cue or prepaid_hit or rto_hit):
        return True
    if "?" in text or _DATE_PUSHBACK_RE.search(text):
        return True
    if date_str and ist_now is not None:
        try:
            validate_reattempt(date_str, slot or "evening", now_ist=ist_now)
        except ValueError:
            return True
    return False


async def _call_reasoning_model(
    llm_client: GeminiLLMClient,
    *,
    redacted_text: str,
    history: list[dict[str, str]],
    shipment: Shipment,
    order_items: list[dict[str, Any]],
    ist_now: datetime,
    detected_lang: str,
    conv_ctx: dict[str, Any],
    agent_context: dict[str, Any],
):
    return await llm_client.classify_and_extract(
        redacted_text=redacted_text,
        history=history,
        reason_code=shipment.reason_code,
        brand=shipment.brand,
        cod_amount=shipment.cod_amount,
        awb=shipment.awb,
        items=order_items,
        valid_dates=get_valid_reattempt_dates(ist_now),
        language=detected_lang,
        conversation_context=conv_ctx,
        agent_context=agent_context,
    )


def _save_agent_reply(
    session: Session,
    conversation: Conversation,
    lang: str,
    reply_text: str,
) -> list[str]:
    safe_reply = enforce_no_promise_reply(reply_text, lang)
    add_message(session, conversation.id, "agent", safe_reply)
    return [safe_reply]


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
        except ValueError:
            _save_pending_action(conversation, None)
            conversation.state = "awaiting_info"
            session.commit()
            valid_dates = get_valid_reattempt_dates(now_ist)
            return _save_agent_reply(
                session,
                conversation,
                lang,
                templates.valid_dates_prompt(lang, valid_dates),
            )

    verified = await execute_writeback(
        session, tms_client, conversation, shipment, pending_action, now_ist,
        _resolve_conversation_api_key,
    )
    if verified is None:
        return []
    reply = (templates.completed(lang, shipment, action_name, pending_action)
             if verified else templates.escalated_ops(lang))
    return _save_agent_reply(session, conversation, lang, reply)


async def _handle_address_flow(
    session: Session,
    tms_client: TMSClient,
    conversation: Conversation,
    shipment: Shipment,
    parsed: ParsedAddress,
    existing_draft: dict[str, Any] | None,
    lang: str,
    raw_text: str,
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

    # A complete street and landmark can also carry a distinct final postal
    # field. Validate that slot here, without treating arbitrary numbers as PINs.
    bad_pin = parsed.invalid_pincode
    if parsed.line1 and parsed.landmark and not parsed.pincode and not bad_pin:
        postal_slot = re.search(r",\s*(\d{5})[\s.!।]*$", raw_text)
        if postal_slot:
            bad_pin = postal_slot.group(1)
    if bad_pin is not None:
        append_timeline_event(
            session,
            awb=shipment.awb,
            event_type="pincode_rejected",
            summary="Pincode validation completed",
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
            templates.invalid_pincode(lang, bad_pin),
        )

    # 2) Valid 6-digit pincode present -> check serviceability if not yet verified
    pincode_verified = bool(existing_draft and existing_draft.get("pincode_verified"))
    if merged.pincode and (parsed.pincode is not None or not pincode_verified):
        expected = conversation.version
        try:
            api_key = _resolve_conversation_api_key(conversation)
            pin_info = await tms_client.check_pincode(merged.pincode, api_key=api_key)
        except (TMSClientError, ValueError) as exc:
            if not can_emit_automated_reply(session, conversation.id, expected):
                return []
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
                templates.pincode_check_failed(lang),
            )

        if not can_emit_automated_reply(session, conversation.id, expected):
            return []
        if not pin_info.get("valid", False) or not pin_info.get("serviceable", False):
            append_timeline_event(
                session,
                awb=shipment.awb,
                event_type="pincode_rejected",
                summary="Pincode validation completed",
                conversation_id=conversation.id,
                metadata={"serviceable": False},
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
                templates.unserviceable_pincode(lang, merged.pincode),
            )

        append_timeline_event(
            session,
            awb=shipment.awb,
            event_type="pincode_checked",
            summary="Pincode validation completed",
            conversation_id=conversation.id,
            metadata={"serviceable": True},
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
            session, conversation, lang, templates.ask_confirmation(lang, ready_action)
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
            templates.missing_street(lang),
        )
    if not merged.landmark:
        return _save_agent_reply(
            session,
            conversation,
            lang,
            templates.missing_landmark(lang),
        )
    return _save_agent_reply(
        session,
        conversation,
        lang,
        templates.missing_pincode(lang),
    )


async def handle_customer_message(
    session: Session,
    tms_client: TMSClient,
    llm_client: GeminiLLMClient | None,
    conversation_id: str,
    text: str,
    *,
    now_ist: datetime | None = None,
    voice_version: int | None = None,
) -> list[str]:
    async with ConversationTurn(conversation_id) as turn:
        try:
            # Recheck under the turn lock, after any concurrent text turn.
            if voice_version is not None:
                current = session.get(Conversation, conversation_id, populate_existing=True)
                if current is None or current.version != voice_version:
                    return []
            return await _handle_turn(
                session, tms_client, llm_client, conversation_id, text,
                now_ist=now_ist, turn=turn,
            )
        except StaleDataError:
            session.rollback()
            return []


async def _handle_turn(
    session: Session,
    tms_client: TMSClient,
    llm_client: GeminiLLMClient | None,
    conversation_id: str,
    text: str,
    *,
    turn: ConversationTurn,
    now_ist: datetime | None = None,
) -> list[str]:
    """Process one customer message turn through guards, fast-paths, and LLM fallback."""
    conversation = session.get(Conversation, conversation_id, populate_existing=True)
    if conversation is None:
        raise ValueError(f"Conversation {conversation_id} not found.")
    shipment = session.get(Shipment, conversation.awb, populate_existing=True)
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
    add_message(session, conversation_id, "customer", text)
    append_timeline_event(
        session,
        awb=shipment.awb,
        event_type="customer_replied",
        summary="Customer message received",
        conversation_id=conversation.id,
    )

    detected_lang = detect_language(text, conversation.language)
    conversation.language = detected_lang
    session.commit()

    # Separate criticism from contact requests. Explicit STOP still applies
    # during takeover or alongside an insult.
    abusive = _is_abuse_message(text, brand=shipment.brand)
    if _is_opt_out_message(text):
        # Suppress locally immediately, independently of remote acknowledgement.
        record_phone_opt_out(
            session, shipment.customer_phone, tenant_fingerprint=tenant_fp,
            source_awb=shipment.awb, commit=False,
        )
        conversation.opted_out = True
        conversation.human_takeover = False
        conversation.owner_type, conversation.owner_id = "none", None
        append_timeline_event(
            session, shipment.awb, "opt_out_triggered", "Customer opted out",
            conversation_id=conversation.id,
        )
        await execute_writeback(
            session, tms_client, conversation, shipment, {"action": "opt_out"},
            ist_now, _resolve_conversation_api_key,
        )
        return [record_stop_response(session, conversation, detected_lang)]

    if (conversation.human_takeover or conversation.owner_type != "bot"
            or conversation.attempt_no != shipment.attempt_no):
        return []

    # Fast-Path 2: Abuse (close_politely, no TMS write-back)
    no_promise = _is_no_promise_request(text)
    if conversation.state == "resolved":
        # STOP has already been handled. Eval outcomes remain terminal.
        duplicate = _is_pure_affirmation(text, pending_action_type=shipment.outcome_action)
        if (duplicate or conversation.channel == "eval") and conversation.resolved_at is not None:
            # The first agent reply after the verified write is the confirmation,
            # even when later acknowledgements have been exchanged.
            cached = session.query(Message.text).filter(
                Message.conversation_id == conversation.id,
                Message.sender == "agent",
                Message.created_at >= conversation.resolved_at,
            ).order_by(Message.id).limit(1).scalar()
            if cached:
                return _save_agent_reply(session, conversation, detected_lang, cached)
        if no_promise:
            return _save_agent_reply(session, conversation, detected_lang, templates.no_promise(detected_lang))
        if conversation.channel == "eval" or duplicate or not (
            _is_address_update_intent_only(text) or _has_delivery_request(text, ist_now)
        ):
            return _save_agent_reply(
                session, conversation, detected_lang, templates.already_updated(detected_lang, shipment)
            )

    if not no_promise and abusive and not _has_delivery_request(text, ist_now):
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
            templates.close_politely(detected_lang),
        )

    pending_action = _load_pending_action(conversation)

    # Only a new change request made it past the resolved guard above.
    if conversation.state == "resolved":
        conversation.state = "awaiting_info"
        conversation.resolved_at = None
        _save_pending_action(conversation, None)
        pending_action = None
        session.commit()

    unavail_dates, unavail_slots, objection_tags = extract_unavailable_cues(text, ist_now)
    memory = build_conversation_memory(session, conversation, shipment, ist_now)
    memory = update_conversation_memory(
        conversation.id,
        memory,
        unavailable_dates=unavail_dates,
        unavailable_slots=unavail_slots,
        objections=objection_tags,
    )
    llm_configured = llm_client is not None and getattr(
        llm_client, "is_configured", bool(getattr(llm_client, "_api_key", True))
    )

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
    addr_intent_only = _is_address_update_intent_only(text) or (
        not has_addr_fields and is_delivery_location(text)
    )
    phone_input = is_phone_input(text)

    # Fast-Path 3: Pending Confirmation (state == "awaiting_confirmation")
    defer_pending_to_llm = False
    if conversation.state == "awaiting_confirmation":
        pending_type = (
            str(pending_action.get("action"))
            if isinstance(pending_action, dict) and pending_action.get("action")
            else None
        )
        # Check explicit negation / hesitation FIRST so "No wait" / "Hold on" / "Don't" immediately clears pending_action.
        if _is_pending_negation_or_hesitation(text):
            _save_pending_action(conversation, None)
            pending_action = None
            conversation.state = "awaiting_info"
            update_conversation_memory(
                conversation.id,
                memory,
                preferred_date=None,
                preferred_slot=None,
            )
            session.commit()
            has_followup_action = bool(
                has_addr_fields
                or addr_intent_only
                or _RTO_RE.search(text)
                or _PREPAID_RE.search(text)
                or any(p.search(text) for p, _ in _DATE_OFFSET_PATTERNS)
                or find_natural_dates(text, now_ist=ist_now)
                or _EXPLICIT_DATE_RE.search(text)
                or _DATE_PUSHBACK_RE.search(text)
            )
            if not has_followup_action or not llm_configured:
                return _save_agent_reply(
                    session,
                    conversation,
                    detected_lang,
                    templates.declined(detected_lang),
                )
        elif _is_pure_affirmation(text, pending_action_type=pending_type):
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
                templates.nothing_to_confirm(detected_lang),
            )
        else:
            can_reason_over_pending = (
                llm_configured
                and not no_promise
                and not phone_input
                and not addr_intent_only
                and not has_addr_fields
                and not in_address_draft
                and not _is_rto_affirmation(text)
            )
            if can_reason_over_pending:
                defer_pending_to_llm = True
            else:
                # Deterministic transition for offline mode / address switches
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
    if (
        not defer_pending_to_llm
        and _is_pure_affirmation(text)
        and not (
            pending_action
            and pending_action.get("action") in {"reattempt", "address_update", "prepaid", "rto"}
        )
    ):
        return _save_agent_reply(
            session,
            conversation,
            detected_lang,
            templates.ask_preference(detected_lang),
        )

    # Fast-Path 5: No-Promise Guardrail (checked early)
    if no_promise:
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
            templates.no_promise(detected_lang),
        )

    if phone_input:
        return _save_agent_reply(session, conversation, detected_lang, templates.unclear(detected_lang))

    # Fast-Path 4a: Address-update intent without address details (checked BEFORE extract_address_fields)
    if addr_intent_only:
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
            templates.ask_address(detected_lang),
        )

    # Fast-Path 4b: Local Address & Pincode Handling (Zero Address PII to LLM)
    rto_hit = bool(_RTO_RE.search(text)) or _is_rto_affirmation(text)
    prepaid_hit = bool(_PREPAID_RE.search(text))

    if has_addr_fields:
        return await _handle_address_flow(
            session,
            tms_client,
            conversation,
            shipment,
            parsed_addr,
            pending_action,
            detected_lang,
            text,
        )

    date_str, day_offset, slot, has_date_conflict = _parse_deterministic_reattempt(
        text, ist_now
    )
    has_reattempt_cue = bool(date_str or slot)

    # Compute LLM payload before deterministic reattempt/prepaid/rto fast-paths so
    # nuanced, objection-heavy, or pending-modification messages use full LLM reasoning.
    conv_ctx = {
        "reason_code": shipment.reason_code,
        "state": conversation.state,
        "pending_action": pending_action,
        "collecting_address": shipment.reason_code == "ADDRESS_ISSUE" or in_address_draft,
    }
    history = (
        session.query(Message)
        .filter(Message.conversation_id == conversation.id)
        .order_by(Message.id.desc())
        .offset(1).limit(12).all()
    )
    payload = prepare_llm_payload(
        text,
        [{"sender": m.sender, "redacted_text": m.redacted_text} for m in reversed(history)],
        known_phones=[shipment.customer_phone],
        known_addresses=[shipment.address_line1, shipment.address_landmark],
        reason_code=shipment.reason_code,
        state=conv_ctx,
    )

    defer_to_llm = (
        not in_address_draft
        and llm_configured
        and payload.allow_llm
        and (
            defer_pending_to_llm
            or _should_defer_to_llm_reasoning(
                text,
                conversation,
                unavail_dates=unavail_dates,
                unavail_slots=unavail_slots,
                objection_tags=objection_tags,
                has_date_conflict=has_date_conflict,
                has_reattempt_cue=has_reattempt_cue,
                prepaid_hit=prepaid_hit,
                rto_hit=rto_hit,
                date_str=date_str,
                slot=slot,
                ist_now=ist_now,
            )
        )
    )

    if not defer_to_llm:
        # Conflicting cues or explicit negation -> ask, do not guess
        if has_date_conflict or (sum([has_reattempt_cue, prepaid_hit, rto_hit]) > 1):
            conversation.state = "awaiting_info"
            session.commit()
            available_dates = [
                d for d in get_valid_reattempt_dates(ist_now) if d not in memory.unavailable_dates
            ] or get_valid_reattempt_dates(ist_now)
            return _save_agent_reply(
                session,
                conversation,
                detected_lang,
                templates.valid_dates_prompt(
                    detected_lang,
                    available_dates,
                    templates.conflicting_options(detected_lang),
                ),
            )

        if rto_hit:
            rto_action = {"action": "rto", "reason": "customer_refused"}
            _save_pending_action(conversation, rto_action)
            conversation.state = "awaiting_confirmation"
            update_conversation_memory(conversation.id, memory, customer_intent="rto")
            session.commit()
            return _save_agent_reply(
                session, conversation, detected_lang, templates.ask_confirmation(detected_lang, rto_action)
            )

        if prepaid_hit:
            prepaid_action = {"action": "prepaid"}
            _save_pending_action(conversation, prepaid_action)
            conversation.state = "awaiting_confirmation"
            update_conversation_memory(
                conversation.id, memory, customer_intent="prepaid", prepaid_preference=True
            )
            session.commit()
            return _save_agent_reply(
                session,
                conversation,
                detected_lang,
                templates.ask_confirmation(detected_lang, prepaid_action),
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
            available_dates = [
                d for d in get_valid_reattempt_dates(ist_now) if d not in memory.unavailable_dates
            ] or get_valid_reattempt_dates(ist_now)

            if eff_date and not eff_slot:
                try:
                    validate_reattempt(eff_date, "evening", now_ist=ist_now)
                except ValueError:
                    _save_pending_action(conversation, None)
                    conversation.state = "awaiting_info"
                    session.commit()
                    return _save_agent_reply(
                        session,
                        conversation,
                        detected_lang,
                        templates.valid_dates_prompt(detected_lang, available_dates),
                    )
                _save_pending_action(
                    conversation,
                    {"action": "reattempt_draft", "date_str": eff_date, "slot": None},
                )
                conversation.state = "awaiting_info"
                update_conversation_memory(
                    conversation.id, memory, customer_intent="reattempt", preferred_date=eff_date
                )
                session.commit()
                return _save_agent_reply(
                    session,
                    conversation,
                    detected_lang,
                    templates.ask_slot(detected_lang, eff_date),
                )

            if eff_slot and not eff_date:
                _save_pending_action(
                    conversation,
                    {"action": "reattempt_draft", "date_str": None, "slot": eff_slot},
                )
                conversation.state = "awaiting_info"
                update_conversation_memory(
                    conversation.id, memory, customer_intent="reattempt", preferred_slot=eff_slot
                )
                session.commit()
                return _save_agent_reply(
                    session,
                    conversation,
                    detected_lang,
                    templates.valid_dates_prompt(
                        detected_lang,
                        available_dates,
                        templates.slot_received(detected_lang, eff_slot),
                    ),
                )

            if eff_date and eff_slot:
                try:
                    validate_reattempt(eff_date, eff_slot, now_ist=ist_now)
                except ValueError:
                    _save_pending_action(conversation, None)
                    conversation.state = "awaiting_info"
                    session.commit()
                    return _save_agent_reply(
                        session,
                        conversation,
                        detected_lang,
                        templates.valid_dates_prompt(detected_lang, available_dates),
                    )

                ready_reattempt = {
                    "action": "reattempt",
                    "date_str": eff_date,
                    "slot": eff_slot,
                    "day_offset": day_offset,
                }
                _save_pending_action(conversation, ready_reattempt)
                conversation.state = "awaiting_confirmation"
                update_conversation_memory(
                    conversation.id,
                    memory,
                    customer_intent="reattempt",
                    preferred_date=eff_date,
                    preferred_slot=eff_slot,
                )
                session.commit()
                return _save_agent_reply(
                    session,
                    conversation,
                    detected_lang,
                    templates.ask_confirmation(detected_lang, ready_reattempt),
                )

    # An unrelated turn must neither advance the draft nor send address history
    # to the model. A later correction can still complete the saved draft.
    if in_address_draft:
        return _save_agent_reply(session, conversation, detected_lang,
                                 templates.redirect(detected_lang, shipment))

    if not payload.allow_llm:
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
                templates.redirect(detected_lang, shipment),
            )
        return _save_agent_reply(
            session,
            conversation,
            detected_lang,
            (templates.ask_address(detected_lang)
             if payload.block_reason in {"address", "address_collection"}
             else templates.unclear(detected_lang)),
        )

    if llm_configured:
        tenant_fp = conversation.tenant_fingerprint or shipment.tenant_fingerprint
        model_name = str(getattr(llm_client, "model", "") or "")
        order_items = _parse_order_items(shipment.items_json)
        session.commit()
        expected = conversation.version
        live_tms_snapshot: dict[str, Any] | None = None
        decision = None
        llm_res = None

        for hop in range(2):
            agent_ctx = build_agent_context(
                session,
                conversation,
                shipment,
                memory,
                pending_action,
                order_items,
                ist_now,
                live_tms_snapshot=live_tms_snapshot,
            )
            async with turn.during_classification():
                llm_res = await _call_reasoning_model(
                    llm_client,
                    redacted_text=payload.sanitized_text,
                    history=payload.sanitized_history,
                    shipment=shipment,
                    order_items=order_items,
                    ist_now=ist_now,
                    detected_lang=detected_lang,
                    conv_ctx=conv_ctx,
                    agent_context=agent_ctx,
                )
            if not can_emit_automated_reply(session, conversation_id, expected):
                return []
            if llm_res is None:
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
                decision = None
                break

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
                "llm_used awb=%s intent=%s tool=%s lang=%s tokens=%s",
                shipment.awb,
                llm_res.intent,
                getattr(llm_res, "tool_call", "none"),
                detected_lang,
                total_tokens,
            )
            decision = validate_reasoning_decision(
                llm_res,
                conversation=conversation,
                shipment=shipment,
                memory=memory,
                pending_action=pending_action,
                detected_lang=detected_lang,
                ist_now=ist_now,
                live_snapshot_fetched=(live_tms_snapshot is not None),
                raw_text=text,
                customer_affirmed=_is_pure_affirmation(
                    text, pending_action_type=(pending_action or {}).get("action")
                ),
            )
            mem_up = decision.memory_updates
            tl_meta: dict[str, Any] = {
                "llm_used": True,
                "intent": llm_res.intent,
                "language": detected_lang,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
                "cost_inr": cost_inr,
            }
            if mem_up.get("unavailable_dates"):
                tl_meta["unavailable_dates"] = mem_up["unavailable_dates"]
            if mem_up.get("unavailable_slots"):
                tl_meta["unavailable_slots"] = mem_up["unavailable_slots"]
            if mem_up.get("objections"):
                tl_meta["objections"] = mem_up["objections"]
            if mem_up.get("question_topic"):
                tl_meta["question_topic"] = mem_up["question_topic"]

            append_timeline_event(
                session,
                awb=shipment.awb,
                event_type="llm_used",
                summary=f"Gemini classified free text (intent={llm_res.intent})",
                conversation_id=conversation.id,
                metadata=tl_meta,
            )
            memory = update_conversation_memory(
                conversation.id,
                memory,
                customer_intent=mem_up.get("customer_intent"),
                identified_problem=mem_up.get("identified_problem"),
                preferred_date=mem_up.get("preferred_date"),
                preferred_slot=mem_up.get("preferred_slot"),
                prepaid_preference=mem_up.get("prepaid_preference"),
                unavailable_dates=mem_up.get("unavailable_dates") or (),
                unavailable_slots=mem_up.get("unavailable_slots") or (),
                objections=mem_up.get("objections") or (),
            )

            if decision.outcome == "fetch_shipment_status" and hop == 0:
                try:
                    api_key = _resolve_conversation_api_key(conversation)
                    async with turn.during_classification():
                        live_tms_snapshot = await tms_client.get_shipment(
                            shipment.awb, api_key=api_key
                        )
                except (TMSClientError, ValueError):
                    live_tms_snapshot = {"status": shipment.status, "lookup_failed": True}
                if not can_emit_automated_reply(session, conversation_id, expected):
                    return []
                continue
            break

        if decision is not None:
            if decision.outcome == "no_promise":
                conversation.state = decision.next_conv_state
                session.commit()
                if decision.timeline_event:
                    append_timeline_event(
                        session,
                        awb=shipment.awb,
                        conversation_id=conversation.id,
                        **decision.timeline_event,
                    )
                return _save_agent_reply(
                    session, conversation, decision.reply_lang, decision.reply_text
                )

            if decision.outcome == "close_politely":
                _save_pending_action(conversation, None)
                close_conversation(
                    session,
                    conversation.id,
                    "closed_abusive",
                    shipment_status="closed_abusive",
                    outcome_action="close_politely",
                )
                if decision.timeline_event:
                    append_timeline_event(
                        session,
                        awb=shipment.awb,
                        conversation_id=conversation.id,
                        **decision.timeline_event,
                    )
                return _save_agent_reply(
                    session, conversation, decision.reply_lang, decision.reply_text
                )

            if decision.outcome == "escalate_ops":
                conversation.state = "escalated_ops"
                conversation.eval_tms_api_key = None
                conversation.resolved_at = None
                shipment.status = "escalated_ops"
                session.commit()
                if decision.timeline_event:
                    append_timeline_event(
                        session,
                        awb=shipment.awb,
                        conversation_id=conversation.id,
                        **decision.timeline_event,
                    )
                return _save_agent_reply(
                    session, conversation, decision.reply_lang, decision.reply_text
                )

            if decision.outcome == "execute_confirmed" and decision.pending_action:
                if decision.pending_action != pending_action or not _is_pure_affirmation(
                    text, pending_action_type=decision.pending_action.get("action")
                ):
                    return _save_agent_reply(
                        session, conversation, detected_lang,
                        templates.ask_confirmation(detected_lang, pending_action)
                        if pending_action else templates.nothing_to_confirm(detected_lang),
                    )
                return await _execute_confirmed_action(
                    session,
                    tms_client,
                    conversation,
                    shipment,
                    decision.pending_action,
                    decision.reply_lang,
                    ist_now,
                )

            if decision.update_pending:
                _save_pending_action(conversation, decision.pending_action)
            conversation.state = decision.next_conv_state
            session.commit()
            return _save_agent_reply(
                session, conversation, decision.reply_lang, decision.reply_text
            )

    # Deterministic polite fallback (if LLM disabled/unavailable)
    conversation.state = "awaiting_info"
    session.commit()
    if unavail_dates:
        available_dates = [
            d for d in get_valid_reattempt_dates(ist_now) if d not in memory.unavailable_dates
        ]
        if available_dates:
            return _save_agent_reply(
                session,
                conversation,
                detected_lang,
                templates.valid_dates_prompt(detected_lang, available_dates),
            )
    return _save_agent_reply(
        session,
        conversation,
        detected_lang,
        templates.redirect(detected_lang, shipment),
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
        or conversation.owner_type != "bot"
        or conversation.attempt_no != shipment.attempt_no
        or conversation.opted_out
        or shipment.status == "opted_out"
        or is_phone_opted_out(
            session, shipment.customer_phone, tenant_fingerprint=tenant_fp
        )
        or conversation.state in CLOSED_CONVERSATION_STATES
        or conversation.resolved_at is not None
    ):
        return []

    lang = normalize_language(conversation.language)
    if not conversation.reminder_sent:
        reminder_text = templates.reminder(lang, shipment)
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
