"""Single privacy boundary for model input, redacted message copies and audit events."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import re
from typing import Any
import unicodedata

import phonenumbers


@dataclass(frozen=True)
class LLMPayload:
    allow_llm: bool
    block_reason: str | None
    sanitized_text: str
    sanitized_history: list[dict[str, str]]


# Match formatted or locally invalid numbers too. The matcher alone validates only
# real numbering plans, while a redactor must also hide test and mistyped numbers.
_PHONE = re.compile(r"(?<!\d)\+?(?:[\s()./-]*\d){7,}(?!\d)")
_LOCATION = re.compile(
    r"\b(?:street|gate|hospital|school|temple|bank|market|bazar|park|chawl|mohalla|pillar|"
    r"front\s+door|back\s+door|main\s+entrance|side\s+entrance|"
    r"metro|bakery|cottage|villa|residency|heights|palace|complex|plaza|square|"
    r"junction|avenue|boulevard|station|mandir|masjid|church|bridge|chowk|"
    r"basement|office|bungalow|enclave|corner|adjacent|across from|turn left|"
    r"turn right|where i live|located|reside|land mark|my place|i(?:'m| am) at|"
    r"landmark|location|building|tower|floor|block|society|colony|lane|road|"
    r"sector|nagar|marg|gali|pass|paas|peeche|samne|opposite|behind|near|beside|"
    r"next\s+to|deliver(?:y)?\s+(?:to|at)|drop\s+(?:it\s+)?(?:at|off|near)|"
    r"send\s+(?:it\s+)?to|live\s+(?:at|in)|meet\s+me|find\s+me|postal|zip|pin)\b"
    r"|के\s*पास|पीछे|सामने|गली|मंदिर|गेट|अस्पताल|बाजार|स्कूल|पास में|के बगल"
    r"|அருகில்|எதிரில்|தெரு|நகர்|பின்னால்|கோவில்|வாசல்|பள்ளி|மருத்துவமனை",
    re.I,
)
_DELIVERY_LOCATION = re.compile(
    r"\b(?:(?:leave|drop)\s+(?:it\s+)?at|deliver\s+to|send\s+(?:it\s+)?to|"
    r"staying\s+at|my\s+place\s+is)\s+\S"
    r"|\b(?:manor|villa|residency|apartments?|heights|enclave|colony|nagar|"
    r"bazaar|bazar|marg|road|lane|street|chowk|sector)\b",
    re.I,
)
_PLACE_CITY = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+,\s*[A-Z][a-z]+\b")


def is_delivery_location(text: str) -> bool:
    clean = _normalize(text)
    return bool(_DELIVERY_LOCATION.search(clean) or _PLACE_CITY.search(clean))


_CONTACT = re.compile(
    r"@|://|www\.|[+]\s*\d|\b(?:call|contact|reach me|phone|mobile|whatsapp|"
    r"email|e-mail|number|telephone|digits?|maps?|coordinate[s]?|gps|lat(?:itude)?|"
    r"longitude|dial|mera no|num(?:ber)?|sampark)\b|फोन|नंबर|नम्बर|संपर्क|कॉल|"
    r"தொலைபேசி|எண்|அழைக்க", re.I,
)
_DIGITS = frozenset("""
    zero oh o one two three four five six seven eight nine
    shunya sunya ek do teen tin chaar char paanch panch chhe che chhah chah
    saat sat aath ath nau nou
    शून्य जीरो ज़ीरो एक दो तीन चार पांच पाँच छह छः सात आठ नौ
    பூஜ்யம் ஒன்று இரண்டு மூன்று நான்கு ஐந்து ஆறு ஏழு எட்டு ஒன்பது
""".split())
_REPEAT = {"double": 2, "triple": 3, "डबल": 2, "ट्रिपल": 3}

# Keep combining marks attached to their letters in Hindi and Tamil.
_SPOKEN_TOKEN = re.compile(r"[a-z]+|[\u0900-\u0963\u0b80-\u0be5]+|\d+", re.I)
_PLACEHOLDER = re.compile(r"\[(?:PHONE|ADDRESS|CONTACT|REDACTED)\]", re.I)


def _spoken_phone(text: str) -> bool:
    count, multiplier, spoken = 0, 1, False
    for match in _SPOKEN_TOKEN.finditer(text.casefold()):
        token = match.group()
        if token in _REPEAT:
            multiplier = _REPEAT[token]
            continue
        if token in _DIGITS or token.isdecimal():
            count += multiplier * (len(token) if token.isdecimal() else 1)
            spoken |= token in _DIGITS
            if spoken and count >= 6:
                return True
        else:
            count, spoken = 0, False
        multiplier = 1
    return False


def is_phone_input(text: str) -> bool:
    """Prevent phone fragments from becoming a local pincode lookup."""
    text = _normalize(text)
    return _spoken_phone(text) or any(
        sum(c.isdecimal() for c in match.group()) >= 10 for match in _PHONE.finditer(text)
    )


def _normalize(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", text)
                   if unicodedata.category(c) != "Cf")


def _contains_known(text: str, values: Iterable[str]) -> bool:
    folded = text.casefold()
    return any(_normalize(v).strip().casefold() in folded
               for v in values if isinstance(v, str) and v.strip())


_ISO_CALENDAR_DATE_RE = re.compile(
    r"\b(?:19|20)\d{2}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])\b"
)


def _inspect(text: str, phones: tuple[str, ...], addresses: tuple[str, ...]) -> tuple[str, str | None]:
    # The parser is local only. Never pass the parser's extracted fields to Gemini.
    from app.pii import _passes_parser_checks

    if not isinstance(text, str) or not text.strip():
        return "", "empty"
    if len(text) > 2048:
        return "[REDACTED]", "oversized"
    text = _normalize(text)
    no_iso_date = _ISO_CALENDAR_DATE_RE.sub(" ", text)
    digits = re.sub(r"\D", "", no_iso_date)
    phone = (
        "[PHONE]" in text or _contains_known(text, phones)
        or any(re.sub(r"\D", "", p)[-10:] in digits for p in phones
               if isinstance(p, str) and len(re.sub(r"\D", "", p)) >= 7)
        or (len(digits) >= 6 and next(iter(phonenumbers.PhoneNumberMatcher(no_iso_date, "IN")), None) is not None)
        or bool(_PHONE.search(no_iso_date))
        or _spoken_phone(text)
    )
    location = is_delivery_location(text)
    address = (
        location or "[REDACTED_ADDRESS]" in text
        or "[ADDRESS]" in text or _contains_known(text, addresses)
        or bool(_LOCATION.search(text)) or not _passes_parser_checks(_PHONE.sub(" ", no_iso_date).strip() or "ok")
    )
    # Redact the complete utterance instead of retaining unknown fragments of a
    # compound street address or spoken phone. Preserve both markers when needed.
    if phone or address:
        marker = "[REDACTED_ADDRESS]" if location or "[REDACTED_ADDRESS]" in text else "[ADDRESS]"
        if phone and location:
            marker = "[ADDRESS] " + marker
        return " ".join(m for m, found in (("[PHONE]", phone), (marker, address)) if found), (
            "address" if address else "phone"
        )
    if _CONTACT.search(text) or _PLACEHOLDER.search(text) or len(digits) >= 5:
        return "[CONTACT]", "uncertain"
    return text, None


def redact_pii(text: str, known_phones: Iterable[str] = (), known_addresses: Iterable[str] = ()) -> str:
    return _inspect(text, tuple(known_phones), tuple(known_addresses))[0]


def _address_context(value: Any) -> bool:
    if isinstance(value, str):
        return any(word in value.casefold() for word in ("address", "pincode", "landmark"))
    if isinstance(value, Mapping):
        return bool(value.get("collecting_address")) or any(
            _address_context(value.get(k)) for k in (
                "reason_code", "state", "action", "intent", "pending_action",
                "pending_action_json", "collecting", "expected_field",
            )
        )
    return False


def prepare_llm_payload(
    text: str, history: Iterable[Mapping[str, str]] = (),
    known_phones: Iterable[str] = (), known_addresses: Iterable[str] = (),
    reason_code: str = "", state: Any = None,
) -> LLMPayload:
    phones, addresses = tuple(known_phones), tuple(known_addresses)
    if _address_context(reason_code) or _address_context(state):
        return LLMPayload(False, "address_collection", "[ADDRESS]", [])
    current, reason = _inspect(text, phones, addresses)
    if reason:
        return LLMPayload(False, reason, current, [])
    safe = []
    for entry in history:
        if not isinstance(entry, Mapping) or entry.get("sender") not in ("agent", "customer", "human_ops"):
            continue
        if any(isinstance(entry.get(k), str) and is_delivery_location(entry[k])
               for k in ("text", "redacted_text")):
            return LLMPayload(False, "address", "[REDACTED_ADDRESS]", [])
        cleaned, risk = _inspect(entry.get("redacted_text", entry.get("text", "")), phones, addresses)
        if risk is None:
            safe.append({"sender": entry["sender"], "redacted_text": cleaned})
    return LLMPayload(True, None, current, safe[-6:])


_UNCONDITIONAL_PROMISE_RE = re.compile(
    r"(?:"
    r"\bon\s+us\b"
    r"|\b\d+\s*%\s*(?:off|discount)\b"
    r"|\b(?:rs\.?|inr|₹)\s*\d+\s*(?:off|discount|cashback|refund|credit)\b"
    r"|\b(?:guarantee\w*|promise[sd]?|promising|approve[sd]?|approving|grant(?:ed|ing|s)?)\b"
    r"|\b(?:we|i)(?:'ll|\s+will|\s+can|\s+shall)\s+(?:offer|give|provide|approve|grant|waive|reimburse|credit|refund|compensate|cover)\b"
    r"|\b(?:issuing|offering|giving|providing|approving|granting|waiving|reimbursing|crediting)\s+"
    r"(?:you\s+)?(?:a\s+)?(?:refund|discount|cashback|waiver|reimbursement|credit(?!\s+card\b)|compensation|free\s+(?:delivery|shipping))\b"
    r"|\b(?:you(?:'ll|\s+will)\s+get|enjoy)\s+(?:a\s+)?(?:\d+%|free|discount|refund|cashback|waiver|credit(?!\s+card\b))\b"
    r"|छूट\s*देंगे|रिफंड\s*देंगे|फ्री\s*डिलीवरी\s*देंगे|पैसे\s*वापस\s*देंगे"
    r"|தள்ளுபடி\s*தருகிறோம்|பணம்\s*திருப்பி\s*தருகிறோம்|இலவச\s*டெலிவரி"
    r")",
    re.I,
)
_PROMISE_TERM_RE = re.compile(
    r"(?:"
    r"\b(?:waive\w*|reimburs\w*|compensat\w*|discount\w*|refund\w*|cashback|voucher|coupon|credit(?!\s+card\b)\w*)\b"
    r"|\bfree\s+(?:delivery|shipping)\b"
    r"|छूट|रिफंड|मुफ्त|फ्री\s*डिलीवरी|पैसे\s*वापस|मुआवजा"
    r"|தள்ளுபடி|பணம்\s*திருப்ப\w*|இலவச|இழப்பீடு"
    r")",
    re.I,
)
_NEGATED_PROMISE_PREFIX_RE = re.compile(
    r"\b(?:cannot|can't|can\s+not|unable\s+to|not\s+able\s+to|do\s+not|don't|will\s+not|won't|never|no)\s+"
    r"(?:be\s+able\s+to\s+)?(?:offer|give|provide|approve|grant|waive|reimburse|credit|issue|refund|discount|guarantee|promise)\b",
    re.I,
)
_CLAUSE_SPLIT_RE = re.compile(r"[.!?;।\n,]+|\b(?:but|however|though|although)\b", re.I)


_PREMATURE_COMPLETION_RE = re.compile(
    r"(?:"
    r"\b(?:your|the)\s+(?:order|re-?attempt|delivery|address|payment|return|cancellation|rto)\s+(?:has\s+been|is\s+now|was)\s+"
    r"(?:successfully\s+)?(?:scheduled|confirmed|updated|rescheduled|cancelled|canceled|switched|booked)\b"
    r"|\bwe\s+have\s+(?:scheduled|updated|confirmed|cancelled|canceled|switched|booked)\s+(?:your|the)\b"
    r"|\bsuccessfully\s+(?:scheduled|updated|confirmed|cancelled|canceled|switched|booked)\b"
    r")",
    re.I,
)


def _has_unsafe_pii_text(
    clean: str,
    *,
    known_phones: Iterable[str] = (),
    known_addresses: Iterable[str] = (),
    awb: str | None = None,
) -> bool:
    if _PLACEHOLDER.search(clean) or _contains_known(clean, known_addresses):
        return True

    # Strip known AWB and valid ISO calendar dates (YYYY-MM-DD) before digit/phone
    # inspection so AWBs and delivery dates are not misclassified as phone numbers.
    no_awb = clean
    if isinstance(awb, str) and awb.strip():
        no_awb = re.sub(re.escape(awb.strip()), " [AWB] ", no_awb, flags=re.I)
    no_dates = _ISO_CALENDAR_DATE_RE.sub(" ", no_awb)

    phones = tuple(known_phones)
    digits = re.sub(r"\D", "", no_dates)
    return (
        _contains_known(no_dates, phones)
        or any(
            re.sub(r"\D", "", p)[-10:] in digits
            for p in phones
            if isinstance(p, str) and len(re.sub(r"\D", "", p)) >= 7
        )
        or (len(digits) >= 6 and next(iter(phonenumbers.PhoneNumberMatcher(no_dates, "IN")), None) is not None)
        or bool(_PHONE.search(no_dates))
        or _spoken_phone(no_dates)
    )


def _has_unauthorized_promise(clean: str) -> bool:
    for raw_clause in _CLAUSE_SPLIT_RE.split(clean):
        clause = raw_clause.strip()
        if not clause:
            continue
        if _UNCONDITIONAL_PROMISE_RE.search(clause):
            return True
        term_match = _PROMISE_TERM_RE.search(clause)
        if term_match:
            neg_match = _NEGATED_PROMISE_PREFIX_RE.search(clause)
            if neg_match is None or neg_match.start() > term_match.start():
                return True
    return False


def is_safe_voice_prompt(
    text: str | None,
    *,
    known_phones: Iterable[str] = (),
    known_addresses: Iterable[str] = (),
    awb: str | None = None,
    max_chars: int = 600,
) -> bool:
    """Return True when spoken IVR text is concise, free of PII, and promise-free."""
    if not isinstance(text, str):
        return False
    clean = _normalize(text).strip()
    if not clean or len(clean) > max_chars:
        return False
    if _has_unsafe_pii_text(
        clean,
        known_phones=known_phones,
        known_addresses=known_addresses,
        awb=awb,
    ):
        return False
    return not _has_unauthorized_promise(clean)


_FINANCIAL_LANGUAGE = re.compile(
    r"\b(?:free|complimentary|gratis|charges?|fees?|money|prices?|pricing|costs?|"
    r"waiv\w*|reimburs\w*|refund\w*|discount\w*|cash[\s-]*back|credits?|"
    r"compensat\w*|rebat\w*|vouchers?|coupons?|savings?|cheaper|rupees?|"
    r"pay\s+(?:less|nothing|zero)|no\s+payment|amount\s+back|rs|inr|usd|"
    r"costless|markdown|payable|concession\w*|muft|paisa|paise|rupaye)\b"
    r"|[₹$€£%]|छूट|मुफ्त|फ्री|रिफंड|पैसे|कीमत|शुल्क|रुपये|இலவச|தள்ளுபடி|பணம்|கட்டணம்|விலை",
    re.I,
)
_COD_AMOUNT = re.compile(
    r"(?:₹|\b(?:rs\.?|inr)|\bCOD(?:\s+amount)?(?:\s+is)?\s*:?)\s*(\d+(?:\.\d{1,2})?)(?!\d|[,.]\d)",
    re.I,
)


def is_safe_llm_reply(
    reply_text: str | None,
    *,
    intent: str | None = None,
    known_phones: Iterable[str] = (),
    known_addresses: Iterable[str] = (),
    awb: str | None = None,
    max_chars: int = 400,
    allow_completion_claims: bool = True,
    cod_amount: int | float | None = None,
) -> bool:
    """Return True only when an LLM-authored reply is concise, PII-free, and policy-safe."""
    if not isinstance(reply_text, str):
        return False
    clean = _normalize(reply_text).strip()
    if not clean or len(clean) > max_chars:
        return False
    if intent in {"no_promise", "close_politely", "opt_out"}:
        return False
    if not allow_completion_claims and _PREMATURE_COMPLETION_RE.search(clean):
        return False
    if _has_unsafe_pii_text(
        clean,
        known_phones=known_phones,
        known_addresses=known_addresses,
        awb=awb,
    ):
        return False

    no_awb = clean
    if isinstance(awb, str) and awb.strip():
        no_awb = re.sub(re.escape(awb.strip()), " [AWB] ", no_awb, flags=re.I)

    from app.pii import extract_address_fields

    parsed = extract_address_fields(no_awb)
    if parsed.line1 or parsed.pincode:
        return False

    # Permit only a single statement of the actual COD amount, never a model price.
    amounts = _COD_AMOUNT.findall(clean)
    if amounts and (len(amounts) != 1 or cod_amount is None
                    or float(amounts[0]) != float(cod_amount)):
        return False
    return not _FINANCIAL_LANGUAGE.search(_COD_AMOUNT.sub("", clean)) and not _has_unauthorized_promise(clean)


# Only application-defined audit fields can enter the timeline. No caller-supplied
# prose, nested objects, exception strings, or arbitrary keys are persisted.
_SUMMARIES = {
    "ndr_ingested": "NDR ingested",
    "conversation_started": "Conversation started",
    "customer_replied": "Customer message received",
    "address_parsed": "Address details captured locally",
    "pincode_rejected": "Pincode rejected",
    "pincode_checked": "Pincode serviceability verified",
    "opt_out_triggered": "Customer opted out",
    "no_promise_triggered": "Unauthorized offer declined",
    "closed_politely": "Conversation closed politely",
    "tms_writeback_failed": "TMS operation failed",
    "tms_writeback_succeeded": "TMS write-back succeeded",
    "human_takeover_enabled": "Human takeover enabled",
    "human_takeover_released": "Human takeover released",
    "human_ops_replied": "Manual reply sent by Ops",
    "llm_used": "Gemini classification received",
    "llm_failed": "Gemini unavailable, local fallback used",
    "reminder_sent": "No-reply reminder sent",
    "escalated_ops": "Escalated to Ops",
    "voice_call_queued": "Outbound voice call queued",
    "voice_call_started": "Outbound voice call started",
    "voice_dtmf_received": "Voice IVR keypad input received",
    "voice_speech_received": "Voice speech input received",
    "voice_call_completed": "Outbound voice call completed",
}
ALLOWED_OBJECTION_TAGS = frozenset({
    "not_home", "out_of_town", "busy_slot", "wrong_address", "cash_not_ready",
    "refused_delivery", "never_ordered", "price_dispute", "late_delivery",
    "need_human", "unclear_reason",
})
ALLOWED_QUESTION_TOPICS = frozenset({
    "date", "slot", "date_and_slot", "address", "pincode", "landmark",
    "prepaid_or_reattempt", "reattempt_or_rto", "confirm_action",
    "general_intent", "alternative_option", "none",
})
_DATE_STR_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
_SLOTS_SET = frozenset({"morning", "afternoon", "evening"})

REASON_CODES = frozenset({"ADDRESS_ISSUE", "CUSTOMER_NOT_REACHABLE", "CUSTOMER_REFUSED",
                          "COD_NOT_READY", "FUTURE_DELIVERY_REQUESTED"})
_ACTIONS = {"reattempt", "address_update", "prepaid", "rto", "opt_out", "no_promise",
            "close_politely", "check_pincode", "no_reply", "redirect", "order_inquiry",
            "clarify", "escalate_ops", "unclear", "confirm_yes", "confirm_no"}
_ENUMS = {
    "language": {"en", "hi", "ta", "hinglish"},
    "channel": {"web_chat", "eval"},
    "reason_code": REASON_CODES,
    "action": _ACTIONS,
    "intent": _ACTIONS,
    "reason": {"invalid_format", "no_reply"},
    "payment_mode": {"COD", "prepaid", "PREPAID"},
    "shipment_status": {"rescued", "rto_confirmed", "opted_out", "escalated_ops"},
    "question_topic": ALLOWED_QUESTION_TOPICS,
    "bcp47_lang": {"en-IN", "hi-IN", "ta-IN"},
    "dtmf": {"1", "2", "3", "9"},
    "voice_stage": {"main", "slot_menu", "confirming", "completed", "refused"},
}


def sanitize_timeline(event_type: str, metadata: Mapping[str, Any] | None) -> tuple[str, dict | None]:
    summary = _SUMMARIES.get(event_type, "Shipment event recorded")
    if metadata is None:
        return summary, None
    safe = {}
    for key, val in metadata.items():
        if key in _ENUMS and isinstance(val, str) and val in _ENUMS[key]:
            safe[key] = val
        elif key == "unavailable_dates" and isinstance(val, (list, tuple)):
            dates = [d for d in val if isinstance(d, str) and _DATE_STR_RE.fullmatch(d)]
            if dates:
                safe[key] = dates[:4]
        elif key == "unavailable_slots" and isinstance(val, (list, tuple)):
            slots = [s for s in val if isinstance(s, str) and s in _SLOTS_SET]
            if slots:
                safe[key] = slots[:3]
        elif key == "objections" and isinstance(val, (list, tuple)):
            tags = [t for t in val if isinstance(t, str) and t in ALLOWED_OBJECTION_TAGS]
            if tags:
                safe[key] = tags[:5]
        elif (key == "operator_id" and event_type in {"human_takeover_enabled", "human_takeover_released"}
              and isinstance(val, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]{0,127}", val)
              and not re.search(r"\d{6}", val)):
            safe[key] = val
        elif key in {"enabled", "llm_used", "llm_failed", "serviceable"} and type(val) is bool:
            safe[key] = val
        elif key in {"attempt_no", "prompt_tokens", "completion_tokens", "total_tokens",
                     "reminder_message_id"} and type(val) is int and val >= 0:
            safe[key] = val
        elif key == "cost_inr" and type(val) in (float, int) and 0 <= val < float("inf"):
            safe[key] = val
    return summary, safe
