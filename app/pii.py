"""Deterministic local PII redactor, LLM safety gate, and multilingual address parser."""

from collections.abc import Iterable
from dataclasses import dataclass
import re
from typing import Any

from app.privacy_policy import prepare_llm_payload, redact_pii

# Indian phone patterns: optional +91/91/0 prefix, 10 digits starting 6-9 with optional spaces/dashes
_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?91[\s\-]?|0)?[6-9]\d{4}[\s\-]?\d{5}(?!\d)"
)

# Pincode keyword patterns across English, Hinglish, Hindi, Tamil
_PINCODE_KW_RE = re.compile(
    r"(?<!\w)(?:pin\s*code|pin|postal(?:\s*code)?|zip(?:\s*code)?|पिन(?:\s*कोड)?|பின்\s*கோடு)"
    r"\s*[:=\-]?\s*(\d{4,})(?!\d)",
    re.IGNORECASE,
)
_VALID_PINCODE_RE = re.compile(r"(?<!\d)([1-9]\d{5})(?!\d)")
_STANDALONE_PIN_RE = re.compile(
    r"^(?:sorry[\s,!]*|it\s+is[\s,]*|माफ़\s+कीजिए[\s,!]*|माफ\s+कीजिए[\s,!]*|மன்னிக்கவும்[\s,!]*)*"
    r"(\d{4,})(?:\s*(?:hai|है|ஆகும்))?[\s.!।]*$",
    re.IGNORECASE,
)
_PRICE_RE = re.compile(r"₹|\b(?:discount|refund|cashback|inr|rs|rupees?|off|upi)\b|\d\s*(?:rs|inr|%)", re.I)
_REFERENCE_RE = re.compile(
    r"(?:\b(?:order|awb|id|ref(?:erence)?|rs|inr)(?:\s*(?:no|number|id))?|[#₹])[\s.:#-]*\d+",
    re.I,
)
_SCHEDULE_RE = re.compile(
    r"(?<![a-z])(?:[ap]\.?m\.?|january|february|march|april|may|june|july|august|"
    r"september|october|november|december|morning|afternoon|evening|subah|dopahar|"
    r"shaam|sham|today|tomorrow|kal|parso|aaj|slot)(?![a-z])"
    r"|\b(?:after|before)\s+\d{1,2}\b"
    r"|बजे|तारीख|कल|आज|सुबह|शाम|ம்\s*தேதி|நாளை|காலை|மாலை|மணி|\d{1,2}:\d{2}",
    re.I,
)

# Lead-in sentences / phrases to strip before extracting line1
_LEADIN_PATTERNS = [
    re.compile(
        r"^(?:sorry|actually|please\s+(?:update|change|correct)\s+(?:my\s+)?address(?:\s+to)?|please\s+update|please\s+note|hi|hello)[\s,!।.:-]*",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:the\s+address\s+is\s+wrong|address\s+is\s+wrong|wrong\s+address|"
        r"house\s+no\.?\s+is\s+missing|house\s+number\s+is\s+missing|"
        r"flat\s+no\.?\s+is\s+missing|address\s+galat\s+(?:hai|tha)|galat\s+address\s+(?:hai|tha)|"
        r"naya\s+address\s+hai|ghar\s+ka\s+number\s+missing\s+tha|house\s+number\s+missing\s+tha|"
        r"पता\s+गलत\s+है|गलत\s+पता\s+है|முகவரி\s+தவறு)[\s.!।,:;-]*",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:full\s+address|new\s+address|updated\s+address|correct\s+address|my\s+address|"
        r"naya\s+address|mera\s+address|सही\s+पता|मेरा\s+पता|नया\s+पता|"
        r"சரியான\s+முகவரி|புதிய\s+முகவரி|என்\s+முகவரி|address)[\s:;\-]+",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:it\s+is|it's|this\s+is|yeh\s+hai|यह\s+है)[\s,:-]+",
        re.IGNORECASE,
    ),
]

_FILLER_ONLY_RE = re.compile(
    r"^(?:sorry|it\s+is|it's|this\s+is|hai|है|ஆகும்|ok|okay|yes|no|please|thanks|thank\s+you|"
    r"address|pincode|pin|पिनकोड|பின்கோடு|माफ़\s+कीजिए|माफ\s+कीजिए|மன்னிக்கவும்|[\s,.;:!\-।])+$",
    re.IGNORECASE,
)

# Address structure cues for line1 certainty & fail-closed LLM safety
_ADDR_STRUCT_RE = re.compile(
    r"(?:"
    r"\b(?:flat|house|h\.?\s*no|plot|street|st\.?|sector|colony|nagar|lane|cross|block|phase|"
    r"floor|apt|apartment|apartments|building|tower|society|enclave|vihar|road|rd\.?|marg|"
    r"gali|chowk|layout|extension|extn|park|residency|heights|villa|kunj|bagh|door\s+(?:no|\d+)|bazar|mohalla)\b"
    r"|\b\d+(?:st|nd|rd|th)?\s+main\b"
    r"|\b[a-zA-Z]-\d+\b"
    r"|\b\d{1,4}/[a-zA-Z0-9]+\b"
    r"|मकान|फ्लैट|प्लॉट|गली|सड़क|सेक्टर|कॉलोनी|नगर|लेन"
    r"|வீடு|பிளாட்|தெரு|காலனி|நகர்"
    r")",
    re.IGNORECASE,
)

_LLM_UNSAFE_NUMBER_RE = re.compile(r"(?<!\d)\d{5,}(?!\d)")
_LLM_UNSAFE_CUE_RE = re.compile(
    r"(?:"
    r"\b(?:flat|house|h\.?\s*no|plot|street|sector|colony|nagar|lane|cross|block|phase|"
    r"floor|apt|apartment|apartments|building|tower|society|enclave|vihar|road|marg|gali|"
    r"chowk|landmark|pincode|pin\s*code|address|ghar|pata|ke\s+paas|near|opp|opposite|"
    r"behind|beside)\b"
    r"|\b[a-zA-Z]-\d+\b"
    r"|पता|मकान|फ्लैट|प्लॉट|गली|सड़क|सेक्टर|कॉलोनी|नगर|लेन|पिनकोड|पिन|के\s+पास|सामने"
    r"|முகவரி|வீடு|பிளாட்|தெரு|பிரிவு|காலனி|நகர்|பின்கோடு|அருகில்|பக்கத்தில்"
    r")",
    re.IGNORECASE,
)

# Landmark extraction patterns
_LM_PREFIX_RE = re.compile(
    r"(?:^|[,;\s])(?:landmark\s*[:\-]?\s*|near\s+|opp(?:osite)?\.?\s+|behind\s+|beside\s+)"
    r"([^,.;।]+?)(?=(?:[,.;।]|$|\s+(?:pin\s*code|pincode|pin|पिन\s*कोड|पिनकोड|பின்\s*கோடு|பின்கோடு)\b|\s+[1-9]\d{5}\b|\s+\d{5}\s*$))",
    re.IGNORECASE,
)
_LM_POSTFIX_RE = re.compile(
    r"(?:^|[,;।]\s*)([^,;।]+?)\s+(?:ke\s+paas|ke\s+pas|के\s+पास|அருகில்)(?=(?:[,.;।]|$|\s))",
    re.IGNORECASE,
)

# Address boundary keywords to split un-comma'd landmark phrases in postfix cues
_ADDR_UNIT_BOUNDARY_RE = re.compile(
    r".*\b(?:sector\s+\d+|lane\s+\d+|cross\s+\d*|block\s+[a-z0-9]+|phase\s+\d+|"
    r"apartments?|colony|nagar|extension|extn|park|society|enclave|vihar|road|marg|street|gali)\b\s+",
    re.IGNORECASE,
)

_SENSITIVE_KEY_TOKENS = (
    "phone",
    "mobile",
    "tel",
    "address",
    "line1",
    "line2",
    "landmark",
    "api_key",
    "token",
    "authorization",
    "secret",
    "password",
)


@dataclass(frozen=True)
class ParsedAddress:
    """Structured address fields parsed locally without LLM calls."""

    line1: str | None = None
    landmark: str | None = None
    pincode: str | None = None
    invalid_pincode: str | None = None


def _clean_segment(value: str) -> str:
    cleaned = re.sub(r"\s+", " ", value).strip(" ,.;:।-")
    return cleaned


def _strip_leadins(text: str) -> str:
    current = text.strip()
    changed = True
    while changed and current:
        changed = False
        for pat in _LEADIN_PATTERNS:
            updated = pat.sub("", current, count=1).strip()
            if updated != current:
                current = updated
                changed = True
    return current


def _extract_pincode(text: str) -> tuple[str | None, str | None, str]:
    """Extract (valid_pincode, invalid_pincode, text_without_pincode_tokens)."""
    # Mask phone numbers first so phone digits are never mistaken for pincodes
    scrubbed_for_pin = _REFERENCE_RE.sub(" [REF] ", _PHONE_RE.sub(" [PHONE_MASK] ", text))

    # 1) Explicit pincode keyword match
    kw_match = _PINCODE_KW_RE.search(scrubbed_for_pin)
    if kw_match:
        digits = kw_match.group(1)
        remaining = (
            scrubbed_for_pin[: kw_match.start()] + " " + scrubbed_for_pin[kw_match.end() :]
        )
        remaining = remaining.replace(" [PHONE_MASK] ", "")
        if re.fullmatch(r"[1-9]\d{5}", digits):
            return digits, None, remaining
        return None, digits if len(digits) != 6 else None, remaining

    # 2) Shape-based 6-digit Indian pincode without keyword
    six_match = _VALID_PINCODE_RE.search(scrubbed_for_pin)
    if six_match:
        digits = six_match.group(1)
        remaining = (
            scrubbed_for_pin[: six_match.start()] + " " + scrubbed_for_pin[six_match.end() :]
        )
        remaining = remaining.replace(" [PHONE_MASK] ", "")
        return digits, None, remaining

    # A bare correction may include an apology or trailing copula.
    correction = _STANDALONE_PIN_RE.fullmatch(scrubbed_for_pin.strip())
    if correction:
        digits = correction.group(1)
        return None, digits if len(digits) != 6 else None, ""

    return None, None, text


def _extract_landmark(text: str) -> tuple[str | None, str]:
    """Extract (landmark, text_without_landmark_phrase)."""
    # Check postfix cues (<X> ke paas / के पास / அருகில்)
    post_match = _LM_POSTFIX_RE.search(text)
    if post_match:
        raw_span = post_match.group(1).strip()
        # If there were no commas, split off leading address structure (e.g. "... Sector 21 Reliance Fresh")
        boundary = _ADDR_UNIT_BOUNDARY_RE.match(raw_span)
        if boundary:
            landmark_val = _clean_segment(raw_span[boundary.end() :])
            prefix_kept = raw_span[: boundary.end()]
            span_start = post_match.start()
            # Keep comma/delimiter if matched at start
            leading_delim = text[post_match.start() : post_match.start(1)]
            remaining = (
                text[:span_start]
                + leading_delim
                + prefix_kept
                + " "
                + text[post_match.end() :]
            )
        else:
            landmark_val = _clean_segment(raw_span)
            remaining = text[: post_match.start()] + " " + text[post_match.end() :]
        if landmark_val:
            return landmark_val, remaining

    # Check prefix cues (near <X> / landmark <X>)
    pre_match = _LM_PREFIX_RE.search(text)
    if pre_match:
        landmark_val = _clean_segment(pre_match.group(1))
        # Guard against capturing an address unit when landmark is followed by address without comma
        if landmark_val:
            remaining = text[: pre_match.start()] + " " + text[pre_match.end() :]
            return landmark_val, remaining

    return None, text


def _is_confident_line1(candidate: str, *, pin_context: bool = False) -> bool:
    """Return True only when candidate looks like an actual street/house address line."""
    if not candidate or _FILLER_ONLY_RE.fullmatch(candidate):
        return False
    if len(candidate) < 5:
        return False
    if _ADDR_STRUCT_RE.search(candidate):
        return True
    if _REFERENCE_RE.search(candidate) or (
        not pin_context and (_SCHEDULE_RE.search(candidate) or _PRICE_RE.search(candidate))
    ):
        return False
    # Numeric street/house number (excluding ISO dates and percentages) without delivery-slot prose
    scrubbed = re.sub(r"\b\d{4}-\d{2}-\d{2}\b|\b\d+%", "", candidate)
    has_house_num = bool(re.search(r"\b\d{1,4}[a-zA-Z]?\b", scrubbed))
    words = [w for w in re.split(r"[\s,]+", candidate) if w]
    return has_house_num and len(words) >= 2


def extract_address_fields(text: str) -> ParsedAddress:
    """Deterministically extract line1, landmark, pincode, and invalid_pincode."""
    if not isinstance(text, str) or not text.strip():
        return ParsedAddress()

    pincode, invalid_pincode, remainder = _extract_pincode(text)
    remainder = _strip_leadins(remainder)
    landmark, remainder = _extract_landmark(remainder)
    # Do not include a detached numeric suffix in the street or infer a PIN from it.
    if landmark and _ADDR_STRUCT_RE.search(remainder):
        remainder = re.sub(r"[\s,;]+\d{5}[\s.!।]*$", "", remainder)
    remainder = _strip_leadins(remainder)

    # Remove trailing copula / punctuation leftover after stripping pincode/landmark
    remainder = re.sub(r"(?:^|\s)(?:hai|है|ஆகும்)[\s.!।]*$", "", remainder, flags=re.IGNORECASE)
    candidate_line1 = _clean_segment(remainder)

    # If lead-ins were chained with commas (e.g., "Sorry, it is ..."), strip again
    stripped_again = _clean_segment(_strip_leadins(candidate_line1))
    pin_context = bool(_PINCODE_KW_RE.search(text) or (pincode and "," in text))
    line1 = stripped_again if _is_confident_line1(stripped_again, pin_context=pin_context) else None

    return ParsedAddress(
        line1=line1,
        landmark=landmark,
        pincode=pincode,
        invalid_pincode=invalid_pincode,
    )


def merge_address_fields(
    pending: ParsedAddress | dict[str, Any] | None,
    update: ParsedAddress,
) -> ParsedAddress:
    """Merge only newly provided fields from a follow-up into a pending address."""
    if pending is None:
        return update
    if isinstance(pending, dict):
        base = ParsedAddress(
            line1=pending.get("line1"),
            landmark=pending.get("landmark"),
            pincode=pending.get("pincode"),
            invalid_pincode=pending.get("invalid_pincode"),
        )
    else:
        base = pending

    new_pincode = update.pincode if update.pincode is not None else base.pincode
    new_invalid = (
        None
        if update.pincode is not None
        else (update.invalid_pincode if update.invalid_pincode is not None else base.invalid_pincode)
    )
    return ParsedAddress(
        line1=update.line1 if update.line1 is not None else base.line1,
        landmark=update.landmark if update.landmark is not None else base.landmark,
        pincode=new_pincode,
        invalid_pincode=new_invalid,
    )


def _passes_parser_checks(text: str) -> bool:
    """Additional local structural checks used by the privacy policy."""
    if _PHONE_RE.search(text):
        return False
    if _LLM_UNSAFE_NUMBER_RE.search(text):
        return False
    if _LLM_UNSAFE_CUE_RE.search(text):
        return False

    parsed = extract_address_fields(text)
    if any((parsed.line1, parsed.landmark, parsed.pincode, parsed.invalid_pincode)):
        return False

    return True


def is_safe_for_llm(
    text: str, conversation_context: dict[str, Any] | str | None = None
) -> bool:
    return prepare_llm_payload(text, state=conversation_context).allow_llm


def _is_sensitive_key(key: str) -> bool:
    lowered = key.lower()
    return any(tok in lowered for tok in _SENSITIVE_KEY_TOKENS)


def sanitize_metadata(
    data: dict[str, Any] | list[Any] | str | None,
    known_phones: Iterable[str] = (),
    known_addresses: Iterable[str] = (),
) -> Any:
    """Recursively redact sensitive keys and apply redact_pii to string values."""
    if data is None:
        return None
    if isinstance(data, str):
        return redact_pii(data, known_phones=known_phones, known_addresses=known_addresses)
    if isinstance(data, dict):
        sanitized: dict[str, Any] = {}
        for k, v in data.items():
            key_str = str(k)
            if _is_sensitive_key(key_str):
                sanitized[key_str] = "[REDACTED]"
            else:
                sanitized[key_str] = sanitize_metadata(
                    v, known_phones=known_phones, known_addresses=known_addresses
                )
        return sanitized
    if isinstance(data, (list, tuple)):
        return [
            sanitize_metadata(
                item, known_phones=known_phones, known_addresses=known_addresses
            )
            for item in data
        ]
    return data
