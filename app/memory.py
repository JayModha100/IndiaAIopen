"""Structured PII-safe conversation memory and 4-part agent context builder."""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
import json
import re
from typing import Any

from sqlalchemy.orm import Session

from app.ledger import WritebackEntry
from app.models import Conversation, DeliveryAttempt, Message, Shipment, TimelineEvent
from app.privacy_policy import ALLOWED_OBJECTION_TAGS, ALLOWED_QUESTION_TOPICS, _inspect
from app.validators import get_valid_reattempt_dates

_MAX_MEMORY_CACHE = 500
_MEMORY_STORE: dict[str, dict[str, Any]] = {}

_UNAVAILABLE_CONTEXT_RE = re.compile(
    r"(?:"
    r"\b(?:not\s+(?:at\s+)?home|won['’]?t\s+be\s+(?:at\s+)?home|will\s+not\s+be\s+(?:at\s+)?home|"
    r"not\s+available|unavailable|out\s+of\s+(?:town|station|city)|leaving\s+(?:town|city)|"
    r"travel(?:l)?ing|away|busy|won['’]?t\s+work|can['’]?t\s+do|cannot\s+do|doesn['’]?t\s+work|"
    r"not\s+(?:possible|free))\b"
    r"|\b(?:ghar\s+(?:par|pe)\s+nahi|bahar\s+(?:hoon|hu|ja)|available\s+nahi|nahi\s+(?:milega|rahunga|rahoonga|ho\s+payega))\b"
    r"|घर\s+पर\s+नहीं|बाहर\s+(?:हूँ|हूं|जा)|उपलब्ध\s+नहीं|नहीं\s+मिल"
    r"|வீட்டில்\s+இல்லை|ஊரில்\s+இல்லை|கிடைக்காது"
    r")",
    re.IGNORECASE,
)
_OUT_OF_TOWN_RE = re.compile(
    r"\b(?:out\s+of\s+(?:town|station|city)|leaving\s+(?:town|city)|travel(?:l)?ing)\b"
    r"|\bbahar\s+(?:hoon|hu|ja)\b|बाहर\s+(?:हूँ|हूं|जा)|ஊரில்\s+இல்லை",
    re.IGNORECASE,
)
_NOT_HOME_RE = re.compile(
    r"\b(?:not\s+(?:at\s+)?home|won['’]?t\s+be\s+(?:at\s+)?home|away)\b"
    r"|\bghar\s+(?:par|pe)\s+nahi\b|घर\s+पर\s+नहीं|வீட்டில்\s+இல்லை",
    re.IGNORECASE,
)
_DATE_TOKEN_OFFSETS: list[tuple[re.Pattern[str], int]] = [
    (re.compile(r"\bday\s+after\s+tomorrow\b|\bparso\b|परसों|நாளை\s+மறுநாள்", re.I), 2),
    (re.compile(r"\btomorrow\b|\bkal\b|कल|நாளை", re.I), 1),
    (re.compile(r"\btoday\b|\baaj\b|आज|இன்று", re.I), 0),
]
_EXPLICIT_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_NEGATED_DATE_PHRASE_RE = re.compile(
    r"(?:"
    r"\bnot\s+(?:on\s+)?(today|tomorrow|aaj|kal|parso|day\s+after\s+tomorrow|\d{4}-\d{2}-\d{2})\b"
    r"|\b(today|tomorrow|aaj|kal|parso|\d{4}-\d{2}-\d{2})\s+(?:nahi|mat|not|won['’]?t\s+work)\b"
    r"|(आज|कल|परसों)\s*नहीं|(இன்று|நாளை\s+மறுநாள்|நாளை)\s*இல்லை"
    r")",
    re.IGNORECASE,
)
_NEGATED_SLOT_RE = re.compile(
    r"(?:"
    r"\b(?:not|no|can['’]?t\s+do|won['’]?t\s+work|busy)\b.{0,15}\b(morning|afternoon|evening|subah|dopahar|shaam|sham)\b"
    r"|\b(morning|afternoon|evening|subah|dopahar|shaam|sham)\s+(?:nahi|mat|not|won['’]?t\s+work)\b"
    r")",
    re.IGNORECASE,
)
_SLOT_CANON = {
    "morning": "morning", "subah": "morning",
    "afternoon": "afternoon", "dopahar": "afternoon",
    "evening": "evening", "shaam": "evening", "sham": "evening",
}


def reset_conversation_memory() -> None:
    """Clear in-process memory cache (intended for unit test isolation)."""
    _MEMORY_STORE.clear()


def _dedupe_keep_order(values: list[str], limit: int = 8) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for val in values:
        if val and val not in seen:
            seen.add(val)
            out.append(val)
    return out[-limit:]


def extract_unavailable_cues(text: str, now_ist: datetime) -> tuple[list[str], list[str], list[str]]:
    """Extract (unavailable_dates, unavailable_slots, objection_tags) from customer text."""
    if not isinstance(text, str) or not text.strip():
        return [], [], []

    unavail_dates: list[str] = []
    unavail_slots: list[str] = []
    objections: list[str] = []

    if _OUT_OF_TOWN_RE.search(text):
        objections.append("out_of_town")
    elif _NOT_HOME_RE.search(text):
        objections.append("not_home")

    # 1) Explicit negated date phrases ("not tomorrow", "today won't work", "kal nahi")
    for m in _NEGATED_DATE_PHRASE_RE.finditer(text):
        span = m.group(0)
        for dm in _EXPLICIT_DATE_RE.finditer(span):
            unavail_dates.append(dm.group(1))
        for pat, offset in _DATE_TOKEN_OFFSETS:
            if pat.search(span):
                unavail_dates.append((now_ist.date() + timedelta(days=offset)).isoformat())

    # 2) Clause-level unavailability ("I'm not home today", "Actually I'm leaving town tomorrow")
    for clause in re.split(r"[.!?;।\n,]+|\b(?:but|instead|however|so|then|lekin|par)\b", text, flags=re.I):
        if not clause.strip() or not _UNAVAILABLE_CONTEXT_RE.search(clause):
            continue
        for dm in _EXPLICIT_DATE_RE.finditer(clause):
            unavail_dates.append(dm.group(1))
        for pat, offset in _DATE_TOKEN_OFFSETS:
            if pat.search(clause):
                unavail_dates.append((now_ist.date() + timedelta(days=offset)).isoformat())
        for slot_pat, slot_name in (
            (re.compile(r"\bmorning\b|\bsubah\b|सुबह|காலை", re.I), "morning"),
            (re.compile(r"\bafternoon\b|\bdopahar\b|दोपहर|மதியம்", re.I), "afternoon"),
            (re.compile(r"\bevening\b|\bshaam\b|\bsham\b|शाम|மாலை", re.I), "evening"),
        ):
            if slot_pat.search(clause):
                unavail_slots.append(slot_name)

    for sm in _NEGATED_SLOT_RE.finditer(text):
        for grp in sm.groups():
            if grp and grp.lower() in _SLOT_CANON:
                unavail_slots.append(_SLOT_CANON[grp.lower()])

    if unavail_slots and "busy_slot" not in objections:
        objections.append("busy_slot")

    return (
        _dedupe_keep_order(unavail_dates, 6),
        _dedupe_keep_order(unavail_slots, 3),
        _dedupe_keep_order([t for t in objections if t in ALLOWED_OBJECTION_TAGS], 6),
    )


@dataclass
class ConversationMemory:
    """Structured PII-safe representation of everything known in the conversation."""

    customer_intent: str | None = None
    identified_problem: str = ""
    preferred_date: str | None = None
    preferred_slot: str | None = None
    address_status: dict[str, bool] = field(
        default_factory=lambda: {"has_line1": False, "has_landmark": False, "pincode_verified": False}
    )
    prepaid_preference: bool | None = None
    unavailable_dates: list[str] = field(default_factory=list)
    unavailable_slots: list[str] = field(default_factory=list)
    customer_objections: list[str] = field(default_factory=list)
    questions_asked: list[str] = field(default_factory=list)
    missing_information: list[str] = field(default_factory=list)
    executed_tools: list[dict[str, Any]] = field(default_factory=list)
    failed_operations: list[str] = field(default_factory=list)
    resolution_status: str = "opened"

    def to_safe_dict(self) -> dict[str, Any]:
        return {
            "customer_intent": self.customer_intent,
            "identified_problem": self.identified_problem,
            "preferred_date": self.preferred_date,
            "preferred_slot": self.preferred_slot,
            "address_status": dict(self.address_status),
            "prepaid_preference": self.prepaid_preference,
            "unavailable_dates": list(self.unavailable_dates),
            "unavailable_slots": list(self.unavailable_slots),
            "customer_objections": list(self.customer_objections),
            "questions_asked": list(self.questions_asked),
            "missing_information": list(self.missing_information),
            "executed_tools": list(self.executed_tools),
            "failed_operations": list(self.failed_operations),
            "resolution_status": self.resolution_status,
        }


def _infer_questions_asked(messages: list[Message], timeline_events: list[TimelineEvent]) -> list[str]:
    asked: list[str] = []
    for m in messages:
        if m.sender != "agent":
            continue
        low = (m.redacted_text or "").lower()
        if any(k in low for k in ("confirm", "पुष्टि", "உறுதி", "confirm karein")):
            asked.append("confirm_action")
        if any(k in low for k in ("date", "तिथि", "தேதி", "tomorrow", "calendar")):
            asked.append("date")
        if any(k in low for k in ("slot", "morning", "afternoon", "evening", "subah", "समय", "நேரம்")):
            asked.append("slot")
        if any(k in low for k in ("house", "flat", "landmark", "pincode", "पता", "முகவரி")):
            asked.append("address")
        if any(k in low for k in ("prepaid", "online", "प्रीपेड", "ஆன்லைன்")):
            asked.append("prepaid_or_reattempt")
        if any(k in low for k in ("cancel", "rto", "रद्द", "ரத்து")):
            asked.append("reattempt_or_rto")
    for ev in timeline_events:
        if ev.event_type == "llm_used" and ev.metadata_json:
            try:
                meta = json.loads(ev.metadata_json)
            except ValueError:
                meta = {}
            topic = meta.get("question_topic")
            if isinstance(topic, str) and topic in ALLOWED_QUESTION_TOPICS and topic != "none":
                asked.append(topic)
    return _dedupe_keep_order(asked, 8)


def _compute_missing_info(mem: ConversationMemory, shipment: Shipment) -> list[str]:
    if mem.resolution_status in {"resolved", "opted_out", "closed_abusive"}:
        return []
    intent = mem.customer_intent
    if intent == "reattempt" or (not intent and shipment.reason_code in {"CUSTOMER_NOT_REACHABLE", "FUTURE_DELIVERY_REQUESTED"}):
        missing: list[str] = []
        if not mem.preferred_date:
            missing.append("preferred_date")
        if not mem.preferred_slot:
            missing.append("preferred_slot")
        return missing or ["customer_confirmation"]
    if intent == "address_update" or (not intent and shipment.reason_code == "ADDRESS_ISSUE"):
        missing = []
        if not mem.address_status.get("has_line1"):
            missing.append("address_line1")
        if not mem.address_status.get("has_landmark"):
            missing.append("address_landmark")
        if not mem.address_status.get("pincode_verified"):
            missing.append("serviceable_pincode")
        return missing or ["customer_confirmation"]
    if intent == "prepaid":
        return ["customer_confirmation"]
    if intent == "rto":
        return ["customer_confirmation"]
    if shipment.reason_code == "COD_NOT_READY":
        return ["prepaid_or_reattempt_choice"]
    if shipment.reason_code == "CUSTOMER_REFUSED":
        return ["reattempt_or_rto_confirmation"]
    return ["resolution_preference"]


def build_conversation_memory(
    session: Session,
    conversation: Conversation,
    shipment: Shipment,
    now_ist: datetime,
) -> ConversationMemory:
    """Reconstruct and hydrate structured ConversationMemory from DB records + session cache."""
    cached = _MEMORY_STORE.get(conversation.id)
    pending: dict[str, Any] | None = None
    if conversation.pending_action_json:
        try:
            loaded = json.loads(conversation.pending_action_json)
            if isinstance(loaded, dict):
                pending = loaded
        except ValueError:
            pending = None

    messages = (
        session.query(Message)
        .filter(Message.conversation_id == conversation.id)
        .order_by(Message.id.asc())
        .all()
    )
    timeline_events = (
        session.query(TimelineEvent)
        .filter(TimelineEvent.awb == shipment.awb)
        .order_by(TimelineEvent.id.asc())
        .all()
    )
    tenant_fp = conversation.tenant_fingerprint or shipment.tenant_fingerprint
    ledger_rows = (
        session.query(WritebackEntry)
        .filter(
            WritebackEntry.awb == shipment.awb,
            WritebackEntry.tenant_fingerprint == tenant_fp,
        )
        .order_by(WritebackEntry.id.asc())
        .all()
    )

    mem = ConversationMemory(
        identified_problem=shipment.reason_code,
        resolution_status=conversation.state,
        prepaid_preference=(True if str(shipment.payment_mode or "").upper() == "PREPAID" else None),
    )

    # Restore from timeline & customer history (restart-safe)
    unavail_dates: list[str] = []
    unavail_slots: list[str] = []
    objections: list[str] = []
    failed_ops: list[str] = []
    for ev in timeline_events:
        if ev.event_type == "llm_used" and ev.metadata_json:
            try:
                meta = json.loads(ev.metadata_json)
            except ValueError:
                meta = {}
            intent_val = meta.get("intent")
            if isinstance(intent_val, str) and intent_val not in {"unclear", "redirect", "clarify"}:
                mem.customer_intent = intent_val
            for d in meta.get("unavailable_dates") or []:
                if isinstance(d, str):
                    unavail_dates.append(d)
            for s_val in meta.get("unavailable_slots") or []:
                if isinstance(s_val, str):
                    unavail_slots.append(s_val)
            for obj in meta.get("objections") or []:
                if isinstance(obj, str) and obj in ALLOWED_OBJECTION_TAGS:
                    objections.append(obj)
        elif ev.event_type == "tms_writeback_failed":
            failed_ops.append(ev.summary)

    for m in messages:
        if m.sender == "customer":
            ud, us, ob = extract_unavailable_cues(m.redacted_text or "", now_ist)
            unavail_dates.extend(ud)
            unavail_slots.extend(us)
            objections.extend(ob)

    # Overlay cached session updates (lost only on process restart)
    if isinstance(cached, dict):
        if cached.get("customer_intent"):
            mem.customer_intent = cached["customer_intent"]
        if cached.get("identified_problem"):
            mem.identified_problem = str(cached["identified_problem"])
        if cached.get("preferred_date"):
            mem.preferred_date = str(cached["preferred_date"])
        if cached.get("preferred_slot"):
            mem.preferred_slot = str(cached["preferred_slot"])
        if cached.get("prepaid_preference") is not None:
            mem.prepaid_preference = bool(cached["prepaid_preference"])
        unavail_dates.extend(cached.get("unavailable_dates") or [])
        unavail_slots.extend(cached.get("unavailable_slots") or [])
        objections.extend(cached.get("customer_objections") or [])

    # Pending action is authoritative for staged draft/confirmation parameters
    if pending:
        act = pending.get("action")
        if act in {"reattempt", "reattempt_draft"}:
            mem.customer_intent = "reattempt"
            if pending.get("date_str"):
                mem.preferred_date = str(pending["date_str"])
            if pending.get("slot"):
                mem.preferred_slot = str(pending["slot"])
        elif act in {"address_update", "address_draft"}:
            mem.customer_intent = "address_update"
            mem.address_status = {
                "has_line1": bool(pending.get("line1")),
                "has_landmark": bool(pending.get("landmark")),
                "pincode_verified": bool(pending.get("pincode_verified")),
            }
        elif act == "prepaid":
            mem.customer_intent = "prepaid"
            mem.prepaid_preference = True
        elif act == "rto":
            mem.customer_intent = "rto"
    elif shipment.outcome_action:
        mem.customer_intent = shipment.outcome_action

    # Remove date from preferred_date if later marked unavailable
    mem.unavailable_dates = _dedupe_keep_order(unavail_dates, 6)
    mem.unavailable_slots = _dedupe_keep_order(unavail_slots, 3)
    if mem.preferred_date and mem.preferred_date in mem.unavailable_dates:
        mem.preferred_date = None
    if mem.preferred_slot and mem.preferred_slot in mem.unavailable_slots:
        mem.preferred_slot = None

    mem.customer_objections = _dedupe_keep_order(objections, 6)
    mem.questions_asked = _infer_questions_asked(messages, timeline_events)
    mem.failed_operations = _dedupe_keep_order(failed_ops, 5)
    mem.executed_tools = [
        {
            "tool": entry.intent_type,
            "status": entry.status,
            "attempts": entry.attempts,
            "response_status": entry.response_status,
        }
        for entry in ledger_rows[-5:]
    ]
    mem.missing_information = _compute_missing_info(mem, shipment)
    return mem


def update_conversation_memory(
    conversation_id: str,
    memory: ConversationMemory,
    *,
    customer_intent: str | None = None,
    identified_problem: str | None = None,
    preferred_date: str | None = None,
    preferred_slot: str | None = None,
    prepaid_preference: bool | None = None,
    unavailable_dates: list[str] | tuple[str, ...] = (),
    unavailable_slots: list[str] | tuple[str, ...] = (),
    objections: list[str] | tuple[str, ...] = (),
) -> ConversationMemory:
    """Incrementally update memory and store it in the bounded in-process cache."""
    if customer_intent and customer_intent not in {"unclear", "redirect", "clarify"}:
        memory.customer_intent = customer_intent
    if identified_problem:
        memory.identified_problem = identified_problem
    if preferred_date is not None:
        memory.preferred_date = preferred_date
    if preferred_slot is not None:
        memory.preferred_slot = preferred_slot
    if prepaid_preference is not None:
        memory.prepaid_preference = prepaid_preference
    memory.unavailable_dates = _dedupe_keep_order(
        [*memory.unavailable_dates, *[d for d in unavailable_dates if d]], 6
    )
    memory.unavailable_slots = _dedupe_keep_order(
        [*memory.unavailable_slots, *[s for s in unavailable_slots if s]], 3
    )
    memory.customer_objections = _dedupe_keep_order(
        [*memory.customer_objections, *[o for o in objections if o in ALLOWED_OBJECTION_TAGS]], 6
    )
    if memory.preferred_date and memory.preferred_date in memory.unavailable_dates:
        memory.preferred_date = None
    if memory.preferred_slot and memory.preferred_slot in memory.unavailable_slots:
        memory.preferred_slot = None

    if len(_MEMORY_STORE) >= _MAX_MEMORY_CACHE:
        _MEMORY_STORE.pop(next(iter(_MEMORY_STORE)))
    _MEMORY_STORE[conversation_id] = memory.to_safe_dict()
    return memory


def _sanitize_courier_remark(remark: str | None, phones: list[str], addrs: list[str]) -> str | None:
    if not remark or not isinstance(remark, str):
        return None
    cleaned, reason = _inspect(remark.strip(), tuple(phones), tuple(addrs))
    return cleaned if reason is None else None


def _describe_ndr_status(reason_code: str, shipment_status: str | None) -> str:
    reasons = {
        "CUSTOMER_NOT_REACHABLE": "Delivery attempt failed because customer was unreachable — NOT currently out for delivery",
        "ADDRESS_ISSUE": "Delivery attempt failed due to an address issue — NOT currently out for delivery",
        "FUTURE_DELIVERY_REQUESTED": "Delivery is on hold for a customer-requested future date — NOT currently out for delivery",
        "COD_NOT_READY": "Delivery attempt failed because COD cash was not ready — NOT currently out for delivery",
        "CUSTOMER_REFUSED": "Delivery attempt was marked as refused at delivery — NOT currently out for delivery",
    }
    if shipment_status == "rescued":
        return "Shipment has already been updated for rescue/resolution"
    if shipment_status == "rto_confirmed":
        return "Return to origin (RTO) has been confirmed"
    return reasons.get(
        reason_code,
        "Previous delivery attempt failed — NOT currently out for delivery",
    )


def build_agent_context(
    session: Session,
    conversation: Conversation,
    shipment: Shipment,
    memory: ConversationMemory,
    pending_action: dict[str, Any] | None,
    items: list[dict[str, Any]],
    now_ist: datetime,
    live_tms_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the 4-part PII-free context dictionary passed to LLM reasoning."""
    tenant_fp = conversation.tenant_fingerprint or shipment.tenant_fingerprint
    attempts = (
        session.query(DeliveryAttempt)
        .filter(
            DeliveryAttempt.awb == shipment.awb,
            DeliveryAttempt.tenant_key_hash == tenant_fp,
        )
        .order_by(DeliveryAttempt.attempt_no.asc())
        .all()
    )
    known_phones = [p for p in [shipment.customer_phone] if p]
    known_addrs = [a for a in [shipment.address_line1, shipment.address_landmark] if a]
    safe_remark = _sanitize_courier_remark(shipment.courier_remark, known_phones, known_addrs)

    valid_dates = get_valid_reattempt_dates(now_ist)
    available_dates = [d for d in valid_dates if d not in set(memory.unavailable_dates)]
    today_date = now_ist.date()
    tomorrow_date = today_date + timedelta(days=1)
    today_ist = today_date.strftime("%A, %Y-%m-%d")
    tomorrow_ist = (
        f"{tomorrow_date.strftime('%A, %Y-%m-%d')} (Sunday — no deliveries allowed)"
        if tomorrow_date.weekday() == 6
        else tomorrow_date.strftime("%A, %Y-%m-%d")
    )
    valid_dates_readable = [
        datetime.strptime(d, "%Y-%m-%d").strftime("%A, %Y-%m-%d") for d in valid_dates
    ]

    permitted_ops = ["reattempt", "address_update", "rto", "opt_out", "escalate_ops"]
    if str(shipment.payment_mode or "COD").upper() == "COD":
        permitted_ops.append("prepaid")

    safe_pending: dict[str, Any] | None = None
    if isinstance(pending_action, dict):
        act = pending_action.get("action")
        if act in {"address_draft", "address_update"}:
            safe_pending = {
                "action": act,
                "has_line1": bool(pending_action.get("line1")),
                "has_landmark": bool(pending_action.get("landmark")),
                "pincode_verified": bool(pending_action.get("pincode_verified")),
            }
        else:
            safe_pending = {
                k: v for k, v in pending_action.items()
                if k in {"action", "date_str", "slot", "day_offset", "reason"}
            }

    shipment_ctx: dict[str, Any] = {
        "awb": shipment.awb,
        "brand": shipment.brand,
        "reason_code": shipment.reason_code,
        "attempt_no": shipment.attempt_no,
        "previous_attempts": [
            {"attempt_no": a.attempt_no, "reason_code": a.reason_code, "status": a.status}
            for a in attempts[-4:]
        ],
        "payment_mode": shipment.payment_mode,
        "cod_amount_inr": shipment.cod_amount,
        "items": items,
        "shipment_status": shipment.status,
        "ndr_status_summary": _describe_ndr_status(shipment.reason_code, shipment.status),
        "outcome_action": shipment.outcome_action,
        "address_corrected": bool(shipment.address_corrected),
        "permitted_operations": permitted_ops,
    }
    if safe_remark:
        shipment_ctx["courier_remark"] = safe_remark
    if isinstance(live_tms_snapshot, dict):
        safe_snap: dict[str, Any] = {}
        for k in ("status", "attempt_no", "payment_mode", "opted_out"):
            if k in live_tms_snapshot:
                safe_snap[k] = live_tms_snapshot[k]
        na = live_tms_snapshot.get("next_attempt")
        if isinstance(na, dict):
            safe_snap["next_attempt"] = {
                k: na.get(k) for k in ("date", "slot") if na.get(k) is not None
            }
        if safe_snap:
            shipment_ctx["live_tms_snapshot"] = safe_snap

    return {
        "shipment_context": shipment_ctx,
        "conversation_context": {
            "current_language": conversation.language,
            "questions_already_asked": memory.questions_asked,
            "reminder_sent": bool(conversation.reminder_sent),
        },
        "business_context": {
            "supported_languages": ["en", "hinglish", "hi", "ta"],
            "today_ist": today_ist,
            "tomorrow_ist": tomorrow_ist,
            "valid_ist_dates": valid_dates,
            "valid_dates_readable": valid_dates_readable,
            "suggested_available_dates": available_dates,
            "valid_slots": ["morning", "afternoon", "evening"],
            "same_day_slot_cutoffs_ist": {"morning": "12:00", "afternoon": "17:00", "evening": "20:00"},
            "no_sunday_deliveries": True,
            "communication_rules": [
                "Be concise (1-2 sentences), natural, polite, and helpful.",
                "Never repeat questions already asked unless clarifying an ambiguity.",
                "Never suggest dates listed in unavailable_dates or slots in unavailable_slots.",
                "Never promise refunds, discounts, cashback, fee waivers, reimbursements, or free delivery.",
                "Never claim an action succeeded before TMS confirms it; ask confirmation before TMS writes.",
                "Never mention contact numbers or customer addresses.",
            ],
        },
        "execution_context": {
            "resolution_status": conversation.state,
            "pending_action": safe_pending,
            "executed_tools": memory.executed_tools,
            "failed_operations": memory.failed_operations,
            "structured_memory": memory.to_safe_dict(),
        },
    }
