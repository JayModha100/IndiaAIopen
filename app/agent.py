"""Hybrid deterministic + LLM conversation orchestrator for Dellivery NDR Rescue."""

from datetime import datetime, timedelta, timezone
import json
import logging
import re
from typing import Any
from zoneinfo import ZoneInfo

from sqlalchemy.orm import Session

from app import reply_templates as templates
from app.reply_templates import (
    enforce_no_promise_reply, generate_opener, has_banned_promise, normalize_language,
)
from app.privacy_policy import is_phone_input, prepare_llm_payload
from app.config import settings
from app.llm_client import GeminiLLMClient
from app.models import Conversation, Message, Shipment
from app.pii import (
    ParsedAddress,
    extract_address_fields,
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
    return bool(re.search(r"%\s*off\b", lowered)) or any(pat in lowered for pat in _NO_PROMISE_PATTERNS)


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
                templates.clarify_delivery(lang),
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
            templates.escalated_ops(lang),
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

    return _save_agent_reply(
        session, conversation, lang, templates.completed(lang, shipment, outcome_action, pending_action)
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
            templates.invalid_pincode(lang, parsed.invalid_pincode),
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
                templates.pincode_check_failed(lang),
            )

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

    # Fast-Path 1 (checked BEFORE human_takeover and abuse): STOP Opt-Out -> 1 confirmation reply, then permanent suppression
    if _is_opt_out_message(text):
        try:
            api_key = _resolve_conversation_api_key(conversation)
            has_credential = True
        except MissingEvalCredentialError:
            api_key = None
            has_credential = False

        stop_confirm_text = templates.opt_out(detected_lang)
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
            templates.close_politely(detected_lang),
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
                templates.already_updated(detected_lang, shipment),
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
                templates.nothing_to_confirm(detected_lang),
            )

        if _is_pure_negation(text):
            _save_pending_action(conversation, None)
            conversation.state = "awaiting_info"
            session.commit()
            return _save_agent_reply(
                session,
                conversation,
                detected_lang,
                templates.declined(detected_lang),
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
            templates.ask_preference(detected_lang),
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
            templates.no_promise(detected_lang),
        )

    if is_phone_input(text):
        return _save_agent_reply(session, conversation, detected_lang, templates.unclear(detected_lang))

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
            templates.ask_address(detected_lang),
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
            templates.valid_dates_prompt(
                detected_lang,
                get_valid_reattempt_dates(ist_now),
                templates.conflicting_options(detected_lang),
            ),
        )

    if rto_hit:
        rto_action = {"action": "rto", "reason": "customer_refused"}
        _save_pending_action(conversation, rto_action)
        conversation.state = "awaiting_confirmation"
        session.commit()
        return _save_agent_reply(
            session, conversation, detected_lang, templates.ask_confirmation(detected_lang, rto_action)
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

        if eff_date and not eff_slot:
            # Validate date immediately before asking for slot
            try:
                validate_reattempt(eff_date, "morning", now_ist=ist_now)
            except ValueError:
                _save_pending_action(conversation, None)
                conversation.state = "awaiting_info"
                session.commit()
                return _save_agent_reply(
                    session,
                    conversation,
                    detected_lang,
                    templates.valid_dates_prompt(
                        detected_lang, get_valid_reattempt_dates(ist_now)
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
                templates.ask_slot(detected_lang, eff_date),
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
                templates.valid_dates_prompt(
                    detected_lang,
                    get_valid_reattempt_dates(ist_now),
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
                    templates.valid_dates_prompt(
                        detected_lang, get_valid_reattempt_dates(ist_now)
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
                templates.ask_confirmation(detected_lang, ready_reattempt),
            )

    # LLM Free-Text Fallback (Correction 5: check is_safe_for_llm & filter safe history)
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
        .offset(1).limit(6).all()
    )
    payload = prepare_llm_payload(
        text,
        [{"sender": m.sender, "redacted_text": m.redacted_text} for m in reversed(history)],
        known_phones=[shipment.customer_phone],
        known_addresses=[shipment.address_line1, shipment.address_landmark],
        reason_code=shipment.reason_code,
        state=conv_ctx,
    )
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

    if llm_client is not None and getattr(
        llm_client, "is_configured", bool(getattr(llm_client, "_api_key", True))
    ):
        tenant_fp = conversation.tenant_fingerprint or shipment.tenant_fingerprint
        model_name = str(getattr(llm_client, "model", "") or "")
        llm_res = await llm_client.classify_and_extract(
            redacted_text=payload.sanitized_text,
            history=payload.sanitized_history,
            reason_code=shipment.reason_code,
            brand=None,
            cod_amount=None,
            valid_dates=get_valid_reattempt_dates(ist_now),
            language=detected_lang,
            conversation_context=conv_ctx,
        )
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
        else:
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
                    templates.no_promise(reply_lang),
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
                    templates.close_politely(reply_lang),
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
                    templates.ask_confirmation(reply_lang, prepaid_action),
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
                    templates.ask_confirmation(reply_lang, rto_action),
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
                            templates.ask_slot(reply_lang, cand_date),
                        )
                    except ValueError:
                        return _save_agent_reply(
                            session,
                            conversation,
                            reply_lang,
                            templates.valid_dates_prompt(
                                reply_lang, get_valid_reattempt_dates(ist_now)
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
                            templates.ask_confirmation(reply_lang, ready),
                        )
                    except ValueError:
                        return _save_agent_reply(
                            session,
                            conversation,
                            reply_lang,
                            templates.valid_dates_prompt(
                                reply_lang, get_valid_reattempt_dates(ist_now)
                            ),
                        )
            if llm_res.intent == "unclear":
                conversation.state = "awaiting_info"
                session.commit()
                return _save_agent_reply(session, conversation, reply_lang, templates.unclear(reply_lang))
            if llm_res.intent == "address_update":
                _save_pending_action(conversation, {"action": "address_draft"})
                conversation.state = "awaiting_info"
                session.commit()
                return _save_agent_reply(session, conversation, reply_lang, templates.ask_address(reply_lang))

    # Deterministic polite redirect fallback (never crashes even if LLM is disabled/unavailable)
    conversation.state = "awaiting_info"
    session.commit()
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
