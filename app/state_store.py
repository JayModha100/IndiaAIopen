"""Repository helpers, PII-sanitized timeline logging, opt-out gates, and Ops metrics."""

from datetime import datetime, timezone
import json
from statistics import median
from typing import Any

from sqlalchemy.orm import Session

import app.config as config_module
from app.ledger import WritebackEntry, compute_api_key_fingerprint
from app.models import Conversation, Message, PhoneOptOut, Shipment, TimelineEvent
from app.pii import redact_pii, sanitize_metadata

RESOLVED_SHIPMENT_STATUSES: frozenset[str] = frozenset(
    {"rescued", "rto_confirmed", "opted_out"}
)
TERMINAL_CONVERSATION_STATES: frozenset[str] = frozenset(
    {"resolved", "opted_out", "closed_abusive"}
)
CLOSED_CONVERSATION_STATES: frozenset[str] = frozenset(
    {"resolved", "opted_out", "escalated_ops", "closed_abusive"}
)


class CustomerOptedOutError(RuntimeError):
    """Raised when attempting to converse with or message an opted-out phone."""


class TenantMismatchError(ValueError):
    """Raised when a different tenant attempts to access or mutate an existing AWB."""


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _normalize_phone(phone: str | None) -> str:
    if not phone:
        return ""
    digits = "".join(ch for ch in str(phone) if ch.isdigit())
    if len(digits) >= 10:
        return digits[-10:]
    return digits


def _parse_iso_dt(value: str | None) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    raw = value.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _known_pii_for_shipment(shipment: Shipment | None) -> tuple[list[str], list[str]]:
    if shipment is None:
        return [], []
    phones = [shipment.customer_phone] if shipment.customer_phone else []
    addresses = [
        addr
        for addr in (shipment.address_line1, shipment.address_landmark)
        if addr
    ]
    return phones, addresses


def record_phone_opt_out(
    session: Session,
    phone: str | None,
    tenant_api_key: str = "",
    *,
    tenant_fingerprint: str | None = None,
    source_awb: str | None = None,
    commit: bool = True,
) -> PhoneOptOut | None:
    """Persist normalized opted-out phone permanently, scoped by tenant."""
    norm = _normalize_phone(phone)
    if not norm:
        return None

    tenant_fp = (
        tenant_fingerprint
        if tenant_fingerprint is not None
        else (compute_api_key_fingerprint(tenant_api_key) if tenant_api_key else "")
    )
    existing = (
        session.query(PhoneOptOut)
        .filter(
            PhoneOptOut.tenant_fingerprint == tenant_fp,
            PhoneOptOut.normalized_phone == norm,
        )
        .first()
    )
    if existing is not None:
        return existing

    record = PhoneOptOut(
        tenant_fingerprint=tenant_fp,
        normalized_phone=norm,
        source_awb=source_awb,
        opted_out_at=_utcnow(),
    )
    session.add(record)
    if commit:
        session.commit()
        session.refresh(record)
    return record


def is_phone_opted_out(
    session: Session,
    phone: str | None,
    tenant_api_key: str = "",
    *,
    tenant_fingerprint: str | None = None,
) -> bool:
    """Return True if phone is durably opted out within the same tenant."""
    norm = _normalize_phone(phone)
    if not norm:
        return False

    tenant_fp = (
        tenant_fingerprint
        if tenant_fingerprint is not None
        else (compute_api_key_fingerprint(tenant_api_key) if tenant_api_key else "")
    )

    durable = (
        session.query(PhoneOptOut)
        .filter(
            PhoneOptOut.tenant_fingerprint == tenant_fp,
            PhoneOptOut.normalized_phone == norm,
        )
        .first()
    )
    return durable is not None


def append_timeline_event(
    session: Session,
    awb: str,
    event_type: str,
    summary: str,
    conversation_id: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> TimelineEvent:
    """Persist a PII-sanitized timeline event for a shipment."""
    shipment = session.get(Shipment, awb)
    phones, addresses = _known_pii_for_shipment(shipment)

    safe_summary = redact_pii(summary, known_phones=phones, known_addresses=addresses)
    safe_metadata = sanitize_metadata(
        metadata, known_phones=phones, known_addresses=addresses
    )
    metadata_json = (
        json.dumps(safe_metadata, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        if safe_metadata is not None
        else None
    )

    event = TimelineEvent(
        awb=awb,
        conversation_id=conversation_id,
        event_type=event_type,
        summary=safe_summary,
        metadata_json=metadata_json,
        created_at=_utcnow(),
    )
    session.add(event)
    session.commit()
    session.refresh(event)
    return event


def upsert_shipment_from_ndr(
    session: Session,
    ndr_payload: dict[str, Any],
    tenant_api_key: str = "",
) -> Shipment:
    """Idempotently insert or update a shipment from TMS NDR JSON.

    Never overwrites status, outcome_action, or a corrected address. Reopens
    the shipment on a higher attempt_no unless the customer opted out.
    """
    awb = str(ndr_payload["awb"])
    tenant_fp = compute_api_key_fingerprint(tenant_api_key) if tenant_api_key else ""

    customer = ndr_payload.get("customer") or {}
    address = ndr_payload.get("address") or {}
    items = ndr_payload.get("items")
    items_json = (
        json.dumps(items, separators=(",", ":"), ensure_ascii=False)
        if items is not None
        else None
    )

    customer_phone = customer.get("phone") or ndr_payload.get("customer_phone")
    attempt_no = int(ndr_payload.get("attempt_no") or 1)
    phone_opted_out = is_phone_opted_out(
        session, customer_phone, tenant_fingerprint=tenant_fp
    )

    existing = session.get(Shipment, awb)
    now = _utcnow()

    if existing is None:
        initial_status = "opted_out" if phone_opted_out else "open"
        shipment = Shipment(
            awb=awb,
            tenant_fingerprint=tenant_fp,
            ndr_id=ndr_payload.get("ndr_id"),
            brand=ndr_payload.get("brand"),
            reason_code=str(ndr_payload.get("reason_code") or "UNKNOWN"),
            courier_remark=ndr_payload.get("courier_remark"),
            attempt_no=attempt_no,
            attempted_at=ndr_payload.get("attempted_at"),
            payment_mode=str(ndr_payload.get("payment_mode") or "COD"),
            cod_amount=ndr_payload.get("cod_amount"),
            customer_name=customer.get("name") or ndr_payload.get("customer_name"),
            customer_phone=customer_phone,
            preferred_language=(
                customer.get("preferred_language")
                or ndr_payload.get("preferred_language")
            ),
            address_line1=address.get("line1") or ndr_payload.get("address_line1"),
            address_landmark=address.get("landmark") or ndr_payload.get("address_landmark"),
            address_city=address.get("city") or ndr_payload.get("address_city"),
            address_pincode=address.get("pincode") or ndr_payload.get("address_pincode"),
            address_corrected=False,
            items_json=items_json,
            status=initial_status,
            outcome_action=None,
            created_at=now,
            updated_at=now,
        )
        session.add(shipment)
        session.commit()
        session.refresh(shipment)

        append_timeline_event(
            session,
            awb=awb,
            event_type="ndr_ingested",
            summary=f"NDR ingested ({shipment.reason_code}, attempt {shipment.attempt_no})",
            metadata={
                "ndr_id": shipment.ndr_id,
                "reason_code": shipment.reason_code,
                "attempt_no": shipment.attempt_no,
                "payment_mode": shipment.payment_mode,
            },
        )
        return shipment

    # Existing shipment: enforce tenant ownership and ignore stale attempts
    if existing.tenant_fingerprint != tenant_fp:
        raise TenantMismatchError(
            f"Shipment AWB {awb} belongs to a different tenant."
        )

    if attempt_no < existing.attempt_no:
        return existing

    prior_attempt_no = existing.attempt_no
    existing.ndr_id = ndr_payload.get("ndr_id") or existing.ndr_id
    existing.brand = ndr_payload.get("brand") or existing.brand
    if ndr_payload.get("reason_code"):
        existing.reason_code = str(ndr_payload["reason_code"])
    if "courier_remark" in ndr_payload:
        existing.courier_remark = ndr_payload.get("courier_remark")
    existing.attempted_at = ndr_payload.get("attempted_at") or existing.attempted_at
    if ndr_payload.get("payment_mode"):
        existing.payment_mode = str(ndr_payload["payment_mode"])
    if "cod_amount" in ndr_payload:
        existing.cod_amount = ndr_payload.get("cod_amount")
    if customer.get("name") or ndr_payload.get("customer_name"):
        existing.customer_name = customer.get("name") or ndr_payload.get("customer_name")
    if customer_phone:
        existing.customer_phone = customer_phone
    if customer.get("preferred_language") or ndr_payload.get("preferred_language"):
        existing.preferred_language = (
            customer.get("preferred_language") or ndr_payload.get("preferred_language")
        )
    if items_json is not None:
        existing.items_json = items_json

    if not existing.address_corrected:
        if address.get("line1") or ndr_payload.get("address_line1"):
            existing.address_line1 = address.get("line1") or ndr_payload.get("address_line1")
        if address.get("landmark") or ndr_payload.get("address_landmark"):
            existing.address_landmark = (
                address.get("landmark") or ndr_payload.get("address_landmark")
            )
        if address.get("city") or ndr_payload.get("address_city"):
            existing.address_city = address.get("city") or ndr_payload.get("address_city")
        if address.get("pincode") or ndr_payload.get("address_pincode"):
            existing.address_pincode = (
                address.get("pincode") or ndr_payload.get("address_pincode")
            )

    if attempt_no > prior_attempt_no:
        existing.attempt_no = attempt_no
        if existing.status != "opted_out" and not phone_opted_out:
            existing.status = "open"

    existing.updated_at = now
    session.commit()
    session.refresh(existing)
    return existing


def mark_shipment_address_corrected(
    session: Session,
    awb: str,
    *,
    line1: str,
    landmark: str | None = None,
    city: str | None = None,
    pincode: str | None = None,
) -> Shipment:
    """Persist a customer-corrected address so future NDR polls never overwrite it."""
    shipment = session.get(Shipment, awb)
    if shipment is None:
        raise ValueError(f"Shipment {awb} not found.")
    shipment.address_line1 = line1
    if landmark is not None:
        shipment.address_landmark = landmark
    if city is not None:
        shipment.address_city = city
    if pincode is not None:
        shipment.address_pincode = pincode
    shipment.address_corrected = True
    shipment.updated_at = _utcnow()
    session.commit()
    session.refresh(shipment)
    return shipment


def create_conversation(
    session: Session,
    awb: str,
    channel: str = "web_chat",
    language: str = "en",
    eval_tms_api_key: str | None = None,
) -> Conversation:
    """Create a conversation unless the shipment/customer phone has opted out."""
    shipment = session.get(Shipment, awb)
    if shipment is None:
        raise ValueError(f"Shipment {awb} not found.")

    if (
        eval_tms_api_key
        and shipment.tenant_fingerprint
        and compute_api_key_fingerprint(eval_tms_api_key) != shipment.tenant_fingerprint
    ):
        raise TenantMismatchError(
            f"Shipment AWB {awb} belongs to a different tenant."
        )

    tenant_fp = shipment.tenant_fingerprint or (
        compute_api_key_fingerprint(eval_tms_api_key) if eval_tms_api_key else ""
    )
    if shipment.status == "opted_out" or is_phone_opted_out(
        session, shipment.customer_phone, tenant_fingerprint=tenant_fp
    ):
        raise CustomerOptedOutError(
            f"Customer for AWB {awb} has opted out; cannot start conversation."
        )

    now = _utcnow()
    conversation = Conversation(
        awb=awb,
        tenant_fingerprint=tenant_fp,
        channel=channel,
        language=language,
        state="opened",
        eval_tms_api_key=eval_tms_api_key,
        started_at=now,
        updated_at=now,
    )
    session.add(conversation)

    if shipment.status == "open":
        shipment.status = "in_progress"
        shipment.updated_at = now

    session.commit()
    session.refresh(conversation)

    append_timeline_event(
        session,
        awb=awb,
        event_type="conversation_started",
        summary=f"Conversation started on {channel} ({language})",
        conversation_id=conversation.id,
        metadata={"channel": channel, "language": language},
    )
    return conversation


def add_message(
    session: Session,
    conversation_id: str,
    sender: str,
    text: str,
) -> Message:
    """Add a message with redacted_text, enforcing per-phone opt-out checks first."""
    conversation = session.get(Conversation, conversation_id)
    if conversation is None:
        raise ValueError(f"Conversation {conversation_id} not found.")

    shipment = session.get(Shipment, conversation.awb)
    if shipment is None:
        raise ValueError(f"Shipment {conversation.awb} not found.")

    tenant_fp = conversation.tenant_fingerprint or shipment.tenant_fingerprint
    if (
        conversation.opted_out
        or shipment.status == "opted_out"
        or is_phone_opted_out(
            session, shipment.customer_phone, tenant_fingerprint=tenant_fp
        )
    ):
        raise CustomerOptedOutError(
            f"Customer for conversation {conversation_id} has opted out; cannot add message."
        )

    phones, addresses = _known_pii_for_shipment(shipment)
    redacted = redact_pii(text, known_phones=phones, known_addresses=addresses)
    now = _utcnow()

    message = Message(
        conversation_id=conversation_id,
        sender=sender,
        text=text,
        redacted_text=redacted,
        created_at=now,
    )
    session.add(message)
    conversation.last_message_at = now
    conversation.updated_at = now
    session.commit()
    session.refresh(message)
    return message


def close_conversation(
    session: Session,
    conversation_id: str,
    state: str,
    *,
    shipment_status: str | None = None,
    outcome_action: str | None = None,
    resolved_at: datetime | None = None,
) -> Conversation:
    """Close a conversation, clearing eval_tms_api_key to NULL."""
    if state not in CLOSED_CONVERSATION_STATES:
        allowed = ", ".join(sorted(CLOSED_CONVERSATION_STATES))
        raise ValueError(f"Invalid closing state {state!r}. Must be one of: {allowed}.")

    conversation = session.get(Conversation, conversation_id)
    if conversation is None:
        raise ValueError(f"Conversation {conversation_id} not found.")
    shipment = session.get(Shipment, conversation.awb)

    now = _utcnow()
    conversation.state = state
    conversation.eval_tms_api_key = None
    conversation.resolved_at = resolved_at or now
    conversation.updated_at = now

    if state == "opted_out" or shipment_status == "opted_out":
        if state == "opted_out":
            conversation.opted_out = True
        if shipment is not None:
            shipment.status = "opted_out"
            tenant_fp = shipment.tenant_fingerprint or conversation.tenant_fingerprint
            record_phone_opt_out(
                session,
                shipment.customer_phone,
                tenant_fingerprint=tenant_fp,
                source_awb=shipment.awb,
                commit=False,
            )
    elif shipment is not None and shipment_status is not None:
        shipment.status = shipment_status

    if shipment is not None:
        if outcome_action is not None:
            shipment.outcome_action = outcome_action
        shipment.updated_at = now

    session.commit()
    session.refresh(conversation)
    return conversation


def get_shipment_timeline(session: Session, awb: str) -> list[TimelineEvent]:
    """Return all timeline events for a shipment ordered by (created_at, id) ascending."""
    return (
        session.query(TimelineEvent)
        .filter(TimelineEvent.awb == awb)
        .order_by(TimelineEvent.created_at.asc(), TimelineEvent.id.asc())
        .all()
    )


def serialize_conversation(conversation: Conversation) -> dict[str, Any]:
    """Serialize conversation safely, explicitly excluding eval_tms_api_key."""
    return {
        "id": conversation.id,
        "awb": conversation.awb,
        "channel": conversation.channel,
        "language": conversation.language,
        "state": conversation.state,
        "pending_action_json": conversation.pending_action_json,
        "reminder_sent": conversation.reminder_sent,
        "human_takeover": conversation.human_takeover,
        "opted_out": conversation.opted_out,
        "started_at": conversation.started_at.isoformat() if conversation.started_at else None,
        "resolved_at": (
            conversation.resolved_at.isoformat() if conversation.resolved_at else None
        ),
        "last_message_at": (
            conversation.last_message_at.isoformat()
            if conversation.last_message_at
            else None
        ),
        "updated_at": conversation.updated_at.isoformat() if conversation.updated_at else None,
    }


def get_ops_metrics(session: Session) -> dict[str, Any]:
    """Compute M5 Ops Console metrics.

    - contacted: shipments with at least one agent message
    - resolved: rescued + rto_confirmed + opted_out (rescued = recovery action written to TMS)
    - median_time_to_resolve_seconds: median (resolved_at - shipment.attempted_at)
    """
    shipments = session.query(Shipment).all()
    total_shipments = len(shipments)

    contacted_awbs = {
        row[0]
        for row in (
            session.query(Conversation.awb)
            .join(Message, Message.conversation_id == Conversation.id)
            .filter(Message.sender == "agent")
            .distinct()
            .all()
        )
    }
    contacted = len(contacted_awbs)

    rescued = sum(1 for s in shipments if s.status == "rescued")
    rto_confirmed = sum(1 for s in shipments if s.status == "rto_confirmed")
    opted_out = sum(1 for s in shipments if s.status == "opted_out")
    escalated_ops = sum(1 for s in shipments if s.status == "escalated_ops")
    closed_abusive = sum(1 for s in shipments if s.status == "closed_abusive")
    resolved = rescued + rto_confirmed + opted_out
    rescued_pct = round((rescued / contacted) * 100.0, 1) if contacted > 0 else 0.0

    # Compute median time to resolve from shipment attempted_at -> conversation resolved_at
    resolved_awbs = {
        s.awb: s for s in shipments if s.status in RESOLVED_SHIPMENT_STATUSES
    }
    durations: list[float] = []
    if resolved_awbs:
        resolved_convs = (
            session.query(Conversation)
            .filter(
                Conversation.awb.in_(list(resolved_awbs.keys())),
                Conversation.resolved_at.is_not(None),
            )
            .order_by(Conversation.resolved_at.desc())
            .all()
        )
        seen_awbs: set[str] = set()
        for conv in resolved_convs:
            if conv.awb in seen_awbs:
                continue
            seen_awbs.add(conv.awb)
            shipment = resolved_awbs[conv.awb]
            attempted_dt = _parse_iso_dt(shipment.attempted_at)
            resolved_dt = conv.resolved_at
            if attempted_dt is None or resolved_dt is None:
                continue
            if resolved_dt.tzinfo is None:
                resolved_dt = resolved_dt.replace(tzinfo=timezone.utc)
            durations.append((resolved_dt - attempted_dt).total_seconds())

    median_resolve = float(median(durations)) if durations else None

    return {
        "total_shipments": total_shipments,
        "contacted": contacted,
        "resolved": resolved,
        "rescued": rescued,
        "rescued_pct": rescued_pct,
        "rto_confirmed": rto_confirmed,
        "opted_out": opted_out,
        "escalated_ops": escalated_ops,
        "closed_abusive": closed_abusive,
        "median_time_to_resolve_seconds": median_resolve,
    }


_HIGH_PRIORITY_REASONS: frozenset[str] = frozenset({"CUSTOMER_REFUSED", "ADDRESS_ISSUE"})
_MEDIUM_PRIORITY_REASONS: frozenset[str] = frozenset(
    {"CUSTOMER_REFUSED", "COD_NOT_READY", "ADDRESS_ISSUE"}
)


def compute_rto_risk(
    shipment: Shipment,
    *,
    runtime_settings: config_module.Settings | None = None,
) -> tuple[str, str]:
    """Compute transparent rule-based priority tier ('high'|'medium'|'low') and rule reason."""
    cfg = runtime_settings or config_module.settings
    attempt_no = shipment.attempt_no or 1
    reason = str(shipment.reason_code or "UNKNOWN")
    cod_amount = shipment.cod_amount

    if attempt_no >= cfg.risk_high_min_attempt and reason in _HIGH_PRIORITY_REASONS:
        return (
            "high",
            f"Rule: attempt {attempt_no} >= {cfg.risk_high_min_attempt} with {reason}",
        )
    if (
        cod_amount is not None
        and cod_amount >= cfg.risk_high_cod_amount
        and attempt_no >= cfg.risk_high_min_attempt
    ):
        return (
            "high",
            f"Rule: COD Rs {cod_amount} >= {cfg.risk_high_cod_amount} on attempt {attempt_no}",
        )
    if attempt_no >= cfg.risk_medium_min_attempt:
        return (
            "medium",
            f"Rule: repeat delivery attempt {attempt_no} >= {cfg.risk_medium_min_attempt}",
        )
    if reason in _MEDIUM_PRIORITY_REASONS:
        return ("medium", f"Rule: elevated reason code ({reason})")
    return ("low", f"Rule: attempt {attempt_no} ({reason})")


def get_resolution_source(
    session: Session,
    conversation: Conversation,
    shipment: Shipment | None = None,
) -> str:
    """Return 'human_ops' if any human_ops message exists, else 'ai_agent' if resolved, else 'pending'."""
    has_human_ops = (
        session.query(Message.id)
        .filter(
            Message.conversation_id == conversation.id,
            Message.sender == "human_ops",
        )
        .first()
        is not None
    )
    if has_human_ops:
        return "human_ops"
    if conversation.state == "resolved":
        return "ai_agent"
    if shipment is not None and shipment.status in {"rescued", "rto_confirmed"}:
        return "ai_agent"
    return "pending"


def get_sanitized_writebacks(
    session: Session,
    awb: str,
    *,
    tenant_fingerprint: str | None = None,
) -> list[dict[str, Any]]:
    """Return sanitized writeback_ledger records for an AWB without PII or secrets."""
    query = session.query(WritebackEntry).filter(WritebackEntry.awb == awb)
    if tenant_fingerprint:
        query = query.filter(WritebackEntry.tenant_fingerprint == tenant_fingerprint)
    entries = query.order_by(WritebackEntry.id.asc()).all()
    return [
        {
            "intent_type": entry.intent_type,
            "idempotency_key": entry.idempotency_key,
            "status": entry.status,
            "response_status": entry.response_status,
            "attempts": entry.attempts,
            "updated_at": entry.updated_at.isoformat() if entry.updated_at else None,
        }
        for entry in entries
    ]


def get_ops_breakdowns(session: Session) -> dict[str, Any]:
    """Compute live reason-code and language breakdowns from persisted shipments/conversations."""
    reason_counts: dict[str, dict[str, int]] = {}
    shipments = session.query(Shipment).all()
    for s in shipments:
        bucket = reason_counts.setdefault(
            s.reason_code or "UNKNOWN",
            {"total": 0, "rescued": 0, "rto_confirmed": 0, "opted_out": 0, "open_or_active": 0},
        )
        bucket["total"] += 1
        if s.status == "rescued":
            bucket["rescued"] += 1
        elif s.status == "rto_confirmed":
            bucket["rto_confirmed"] += 1
        elif s.status == "opted_out":
            bucket["opted_out"] += 1
        else:
            bucket["open_or_active"] += 1

    lang_counts: dict[str, dict[str, int]] = {}
    conv_rows = (
        session.query(Conversation, Shipment)
        .join(Shipment, Conversation.awb == Shipment.awb)
        .all()
    )
    for conv, ship in conv_rows:
        lang = conv.language or "en"
        lb = lang_counts.setdefault(
            lang, {"conversations": 0, "rescued": 0, "human_takeover": 0}
        )
        lb["conversations"] += 1
        if ship.status == "rescued":
            lb["rescued"] += 1
        if conv.human_takeover:
            lb["human_takeover"] += 1

    return {
        "by_reason_code": reason_counts,
        "by_language": lang_counts,
    }
