"""Repository helpers, PII-sanitized timeline logging, opt-out gates, and Ops metrics."""

from datetime import datetime, timezone
import json
from statistics import median
from typing import Any

from sqlalchemy import and_, case, exists, func, or_, select
from sqlalchemy.orm import Session, aliased

import app.config as config_module
from app.access_policy import encrypt_eval_credential
from app.ledger import WritebackEntry, compute_api_key_fingerprint
from app.models import (
    Conversation,
    DeliveryAttempt,
    LlmFailureEvent,
    LlmUsageEvent,
    Message,
    PhoneOptOut,
    Shipment,
    TimelineEvent,
)
from app.privacy_policy import redact_pii, sanitize_timeline

OPS_DATA_SCOPE = "web_chat_only"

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
    *,
    commit: bool = True,
) -> TimelineEvent:
    """Persist a PII-sanitized timeline event for a shipment."""
    # The legacy summary parameter is deliberately ignored. Only event codes
    # select display text, even when an upstream caller supplies customer prose.
    safe_summary, safe_metadata = sanitize_timeline(event_type, metadata)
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
    if commit:
        session.commit()
        session.refresh(event)
    return event


def active_attempt(session: Session, shipment: Shipment) -> DeliveryAttempt:
    """Get or stage the current attempt without committing the caller's transaction."""
    attempt = session.query(DeliveryAttempt).filter_by(
        tenant_key_hash=shipment.tenant_fingerprint, awb=shipment.awb,
        attempt_no=shipment.attempt_no,
    ).one_or_none()
    if attempt is None:
        attempt = DeliveryAttempt(
            tenant_key_hash=shipment.tenant_fingerprint, awb=shipment.awb,
            attempt_no=shipment.attempt_no, status=shipment.status,
            outcome_action=shipment.outcome_action,
        )
        session.add(attempt)
    attempt.ndr_id = shipment.ndr_id
    attempt.reason_code = shipment.reason_code
    attempt.courier_remark = shipment.courier_remark
    attempt.attempted_at = shipment.attempted_at
    return attempt


def upsert_shipment_from_ndr(
    session: Session,
    ndr_payload: dict[str, Any],
    tenant_api_key: str = "",
) -> Shipment:
    """Idempotently insert or update a shipment from TMS NDR JSON.

    A higher attempt clears the active outcome unless the customer opted out.
    Historical attempts and customer-corrected addresses remain intact.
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
        session.flush()
        active_attempt(session, shipment)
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
            existing.outcome_action = None

    existing.updated_at = now
    active_attempt(session, existing)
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
    runtime_settings: config_module.Settings | None = None,
    *,
    commit: bool = True,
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
        attempt_no=shipment.attempt_no,
        owner_type="bot",
        version=1,
        language=language,
        state="opened",
        eval_tms_api_key=(
            encrypt_eval_credential(eval_tms_api_key, runtime_settings or config_module.settings)
            if channel in ("eval", "demo") and eval_tms_api_key else None
        ),
        started_at=now,
        updated_at=now,
    )
    session.add(conversation)

    if shipment.status == "open":
        shipment.status = "in_progress"
        shipment.updated_at = now

    session.flush()
    append_timeline_event(
        session,
        awb=awb,
        event_type="conversation_started",
        summary=f"Conversation started on {channel} ({language})",
        conversation_id=conversation.id,
        metadata={"channel": channel, "language": language},
        commit=commit,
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

    return _store_message(session, conversation, shipment, sender, text)


def record_stop_response(session: Session, conversation: Conversation, language: str) -> str:
    """Record only the single controlled response to the triggering STOP turn."""
    from app import reply_templates

    last = (session.query(Message).filter_by(conversation_id=conversation.id)
            .order_by(Message.id.desc()).first())
    if not conversation.opted_out or not last or last.sender != "customer":
        raise CustomerOptedOutError("Cannot respond after opt-out")
    shipment = session.get(Shipment, conversation.awb)
    reply = (reply_templates.opt_out(language) if conversation.state == "opted_out"
             else reply_templates.escalated_ops(language))
    _store_message(session, conversation, shipment, "agent", reply)
    return reply


def _store_message(session: Session, conversation: Conversation, shipment: Shipment,
                   sender: str, text: str) -> Message:
    conversation_id = conversation.id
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
        "attempt_no": conversation.attempt_no,
        "version": conversation.version,
        "owner_type": conversation.owner_type,
        "language": conversation.language,
        "state": conversation.state,
        "pending_action_json": conversation.pending_action_json if conversation.channel == "web_chat" else None,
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


def record_llm_usage(
    session: Session,
    *,
    conversation_id: str,
    awb: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    total_tokens: int,
    cost_inr: float,
    tenant_fingerprint: str = "",
) -> LlmUsageEvent:
    """Persist token usage and INR list-price cost for a successful LLM call (zero PII)."""
    row = LlmUsageEvent(
        tenant_key_hash=tenant_fingerprint or "",
        conversation_id=conversation_id,
        awb=awb,
        model=model or "",
        prompt_tokens=max(0, int(prompt_tokens)),
        completion_tokens=max(0, int(completion_tokens)),
        total_tokens=max(0, int(total_tokens)),
        cost_inr=float(cost_inr),
    )
    session.add(row)
    session.commit()
    session.refresh(row)
    return row


def record_llm_failure(
    session: Session,
    *,
    conversation_id: str,
    awb: str,
    model: str = "",
    error_type: str = "llm_unavailable",
    tenant_fingerprint: str = "",
) -> LlmFailureEvent:
    """Persist a failed LLM attempt counter row without tokens or PII."""
    row = LlmFailureEvent(
        tenant_key_hash=tenant_fingerprint or "",
        conversation_id=conversation_id,
        awb=awb,
        model=model or "",
        error_type=error_type or "llm_unavailable",
    )
    session.add(row)
    session.commit()
    session.refresh(row)
    return row


def _eligible_ops_shipment_filters(tenant_fingerprint: str | None = None) -> list[Any]:
    """Scope Ops shipment metrics/analytics to non-eval shipments (web_chat or uncontacted)."""
    has_web_chat = exists().where(
        Conversation.awb == Shipment.awb,
        Conversation.channel == "web_chat",
    )
    has_non_web_chat = exists().where(
        Conversation.awb == Shipment.awb,
        Conversation.channel != "web_chat",
    )
    filters: list[Any] = [or_(has_web_chat, ~has_non_web_chat)]
    if tenant_fingerprint is not None:
        filters.append(Shipment.tenant_fingerprint == tenant_fingerprint)
    return filters


def _eligible_ops_conversation_filters(
    tenant_fingerprint: str | None = None,
) -> list[Any]:
    """Scope Ops conversation queries strictly to channel='web_chat' (excludes eval)."""
    filters: list[Any] = [Conversation.channel == "web_chat"]
    if tenant_fingerprint is not None:
        filters.append(Conversation.tenant_fingerprint == tenant_fingerprint)
    return filters


def _web_conv_outcome_predicates(conv_model=Conversation) -> dict[str, Any]:
    """SQL predicates attributing mutually exclusive outcomes from the latest write-back."""
    wb_event = aliased(TimelineEvent)
    latest_wb_id = (
        select(func.max(wb_event.id))
        .where(
            wb_event.conversation_id == conv_model.id,
            wb_event.event_type == "tms_writeback_succeeded",
        )
        .correlate(conv_model)
        .scalar_subquery()
    )
    has_writeback = latest_wb_id.is_not(None)
    latest_wb_check = aliased(TimelineEvent)
    meta_text = func.coalesce(latest_wb_check.metadata_json, "")
    is_rto_meta = or_(
        meta_text.contains('"action":"rto"'),
        meta_text.contains('"action": "rto"'),
        meta_text.contains("rto_marked"),
    )
    has_rescued_writeback = exists().where(
        latest_wb_check.id == latest_wb_id,
        ~is_rto_meta,
    )
    has_rto_writeback = exists().where(
        latest_wb_check.id == latest_wb_id,
        is_rto_meta,
    )
    not_opted_out = and_(conv_model.state != "opted_out", conv_model.opted_out.is_(False))
    return {
        "rescued": and_(
            conv_model.channel == "web_chat",
            not_opted_out,
            conv_model.state == "resolved",
            or_(
                has_rescued_writeback,
                and_(~has_writeback, Shipment.status == "rescued"),
            ),
        ),
        "rto_confirmed": and_(
            conv_model.channel == "web_chat",
            not_opted_out,
            conv_model.state == "resolved",
            or_(
                has_rto_writeback,
                and_(~has_writeback, Shipment.status == "rto_confirmed"),
            ),
        ),
        "opted_out": and_(
            conv_model.channel == "web_chat",
            or_(conv_model.state == "opted_out", conv_model.opted_out.is_(True)),
        ),
        "escalated_ops": and_(
            conv_model.channel == "web_chat",
            not_opted_out,
            conv_model.state == "escalated_ops",
        ),
        "closed_abusive": and_(
            conv_model.channel == "web_chat",
            not_opted_out,
            conv_model.state == "closed_abusive",
        ),
    }


def _shipment_outcome_predicates() -> dict[str, Any]:
    """Attribute mutually exclusive shipment outcomes to the latest web_chat conversation.

    If an AWB has no eval conversation, Shipment.status is authoritative.
    If an AWB has both web_chat and eval conversations, attribute outcomes strictly
    from the latest web_chat conversation's state and latest write-back event.
    """
    eval_conv = aliased(Conversation)
    has_non_web_chat = exists().where(
        eval_conv.awb == Shipment.awb,
        eval_conv.channel != "web_chat",
    )
    inner_web = aliased(Conversation)
    latest_web_conv_id = (
        select(inner_web.id)
        .where(
            inner_web.awb == Shipment.awb,
            inner_web.channel == "web_chat",
        )
        .order_by(
            inner_web.started_at.desc(),
            inner_web.updated_at.desc(),
            inner_web.id.desc(),
        )
        .limit(1)
        .correlate(Shipment)
        .scalar_subquery()
    )
    web_conv = aliased(Conversation)
    conv_preds = _web_conv_outcome_predicates(web_conv)
    return {
        key: or_(
            and_(~has_non_web_chat, Shipment.status == key),
            and_(
                has_non_web_chat,
                exists().where(web_conv.id == latest_web_conv_id, conv_pred),
            ),
        )
        for key, conv_pred in conv_preds.items()
    }


def get_ops_metrics(
    session: Session,
    *,
    tenant_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Compute M5 Ops Console metrics strictly in SQL over non-eval (web_chat) scope.

    - contacted: web_chat shipments with at least one agent message
    - resolved: rescued + rto_confirmed + opted_out (attributed to web_chat only)
    - median_time_to_resolve_seconds: median (resolved_at - shipment.attempted_at)
    """
    ship_filters = _eligible_ops_shipment_filters(tenant_fingerprint)
    conv_filters = _eligible_ops_conversation_filters(tenant_fingerprint)
    out_preds = _shipment_outcome_predicates()

    counts_row = session.execute(
        select(
            func.count(Shipment.awb),
            func.coalesce(
                func.sum(case((out_preds["rescued"], 1), else_=0)), 0
            ),
            func.coalesce(
                func.sum(case((out_preds["rto_confirmed"], 1), else_=0)), 0
            ),
            func.coalesce(
                func.sum(case((out_preds["opted_out"], 1), else_=0)), 0
            ),
            func.coalesce(
                func.sum(case((out_preds["escalated_ops"], 1), else_=0)), 0
            ),
            func.coalesce(
                func.sum(case((out_preds["closed_abusive"], 1), else_=0)), 0
            ),
        ).where(*ship_filters)
    ).one()

    total_shipments = int(counts_row[0] or 0)
    rescued = int(counts_row[1] or 0)
    rto_confirmed = int(counts_row[2] or 0)
    opted_out = int(counts_row[3] or 0)
    escalated_ops = int(counts_row[4] or 0)
    closed_abusive = int(counts_row[5] or 0)
    resolved = rescued + rto_confirmed + opted_out

    contacted = int(
        session.execute(
            select(func.count(func.distinct(Conversation.awb)))
            .select_from(Conversation)
            .join(Message, Message.conversation_id == Conversation.id)
            .where(*conv_filters, Message.sender == "agent")
        ).scalar_one()
        or 0
    )
    rescued_pct = round((rescued / contacted) * 100.0, 1) if contacted > 0 else 0.0

    # Fetch only scalar timestamps for resolved web_chat conversations (never eval states)
    resolved_rows = session.execute(
        select(
            Conversation.awb,
            Shipment.attempted_at,
            Conversation.resolved_at,
        )
        .select_from(Conversation)
        .join(Shipment, Conversation.awb == Shipment.awb)
        .where(
            *conv_filters,
            Conversation.state.in_(("resolved", "opted_out")),
            Conversation.resolved_at.is_not(None),
        )
        .order_by(Conversation.resolved_at.desc())
    ).all()

    durations: list[float] = []
    seen_awbs: set[str] = set()
    for awb, attempted_at_str, resolved_dt in resolved_rows:
        if awb in seen_awbs:
            continue
        seen_awbs.add(awb)
        attempted_dt = _parse_iso_dt(attempted_at_str)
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
    *,
    has_human_ops: bool | None = None,
) -> str:
    """Return 'human_ops' if any human_ops message exists, else 'ai_agent' if resolved, else 'pending'."""
    if has_human_ops is None:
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
    if tenant_fingerprint is not None:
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


def get_ops_breakdowns(
    session: Session,
    *,
    tenant_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Compute live reason-code and language breakdowns in SQL (web_chat scope only)."""
    ship_filters = _eligible_ops_shipment_filters(tenant_fingerprint)
    conv_filters = _eligible_ops_conversation_filters(tenant_fingerprint)
    out_preds = _shipment_outcome_predicates()
    web_conv_preds = _web_conv_outcome_predicates(Conversation)

    # Precompute per-shipment flags in a derived subquery before GROUP BY so PostgreSQL
    # never sees ungrouped columns inside correlated subqueries within SUM(CASE ...).
    reason_subq = (
        select(
            Shipment.awb.label("awb"),
            func.coalesce(Shipment.reason_code, "UNKNOWN").label("reason_code"),
            case((out_preds["rescued"], 1), else_=0).label("rescued"),
            case((out_preds["rto_confirmed"], 1), else_=0).label("rto_confirmed"),
            case((out_preds["opted_out"], 1), else_=0).label("opted_out"),
            case((out_preds["escalated_ops"], 1), else_=0).label("escalated_ops"),
        )
        .where(*ship_filters)
        .subquery()
    )
    reason_rows = session.execute(
        select(
            reason_subq.c.reason_code,
            func.count(reason_subq.c.awb),
            func.coalesce(func.sum(reason_subq.c.rescued), 0),
            func.coalesce(func.sum(reason_subq.c.rto_confirmed), 0),
            func.coalesce(func.sum(reason_subq.c.opted_out), 0),
            func.coalesce(func.sum(reason_subq.c.escalated_ops), 0),
        ).group_by(reason_subq.c.reason_code)
    ).all()

    contacted_reason_subq = (
        select(
            Shipment.awb.label("awb"),
            func.coalesce(Shipment.reason_code, "UNKNOWN").label("reason_code"),
        )
        .select_from(Shipment)
        .where(
            *ship_filters,
            exists().where(
                Conversation.awb == Shipment.awb,
                Conversation.channel == "web_chat",
                Message.conversation_id == Conversation.id,
                Message.sender == "agent",
            ),
        )
        .subquery()
    )
    contacted_reason_rows = session.execute(
        select(
            contacted_reason_subq.c.reason_code,
            func.count(func.distinct(contacted_reason_subq.c.awb)),
        ).group_by(contacted_reason_subq.c.reason_code)
    ).all()
    contacted_by_reason = {str(r[0]): int(r[1] or 0) for r in contacted_reason_rows}

    by_reason: list[dict[str, Any]] = []
    reason_counts: dict[str, dict[str, int]] = {}
    for reason_code, total_cnt, rescued_cnt, rto_cnt, opt_cnt, esc_cnt in sorted(
        reason_rows, key=lambda x: str(x[0])
    ):
        rc = str(reason_code)
        tot = int(total_cnt or 0)
        res = int(rescued_cnt or 0)
        rto = int(rto_cnt or 0)
        opt = int(opt_cnt or 0)
        esc = int(esc_cnt or 0)
        cont = contacted_by_reason.get(rc, 0)
        by_reason.append(
            {
                "reason_code": rc,
                "total": tot,
                "contacted": cont,
                "rescued": res,
                "rto_confirmed": rto,
                "escalated_ops": esc,
                "opted_out": opt,
                "rescued_pct": round((res / cont) * 100.0, 1) if cont > 0 else 0.0,
            }
        )
        reason_counts[rc] = {
            "total": tot,
            "rescued": res,
            "rto_confirmed": rto,
            "opted_out": opt,
            "open_or_active": max(0, tot - (res + rto + opt)),
        }

    lang_subq = (
        select(
            Conversation.id.label("conv_id"),
            func.coalesce(Conversation.language, "en").label("language"),
            case((web_conv_preds["rescued"], 1), else_=0).label("rescued"),
            case((Conversation.human_takeover.is_(True), 1), else_=0).label("human_takeover"),
        )
        .select_from(Conversation)
        .join(Shipment, Conversation.awb == Shipment.awb)
        .where(*conv_filters)
        .subquery()
    )
    lang_rows = session.execute(
        select(
            lang_subq.c.language,
            func.count(lang_subq.c.conv_id),
            func.coalesce(func.sum(lang_subq.c.rescued), 0),
            func.coalesce(func.sum(lang_subq.c.human_takeover), 0),
        ).group_by(lang_subq.c.language)
    ).all()

    by_language: list[dict[str, Any]] = []
    lang_counts: dict[str, dict[str, int]] = {}
    for lang, conv_cnt, rescued_cnt, takeover_cnt in sorted(
        lang_rows, key=lambda x: str(x[0])
    ):
        lc = str(lang)
        tot = int(conv_cnt or 0)
        res = int(rescued_cnt or 0)
        to = int(takeover_cnt or 0)
        by_language.append(
            {
                "language": lc,
                "total": tot,
                "rescued": res,
                "human_takeover": to,
                "rescued_pct": round((res / tot) * 100.0, 1) if tot > 0 else 0.0,
            }
        )
        lang_counts[lc] = {
            "conversations": tot,
            "rescued": res,
            "human_takeover": to,
        }

    return {
        "by_reason": by_reason,
        "by_language": by_language,
        "by_reason_code": reason_counts,
        "by_language_map": lang_counts,
    }


def get_ops_analytics(
    session: Session,
    *,
    tenant_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Compute tenant-scoped G1 analytics strictly in SQL over channel='web_chat'."""
    metrics = get_ops_metrics(session, tenant_fingerprint=tenant_fingerprint)
    breakdowns = get_ops_breakdowns(session, tenant_fingerprint=tenant_fingerprint)
    conv_filters = _eligible_ops_conversation_filters(tenant_fingerprint)

    replied = int(
        session.execute(
            select(func.count(func.distinct(Conversation.id)))
            .select_from(Conversation)
            .join(Message, Message.conversation_id == Conversation.id)
            .where(*conv_filters, Message.sender == "customer")
        ).scalar_one()
        or 0
    )

    usage_row = session.execute(
        select(
            func.count(LlmUsageEvent.id),
            func.coalesce(func.sum(LlmUsageEvent.prompt_tokens), 0),
            func.coalesce(func.sum(LlmUsageEvent.completion_tokens), 0),
            func.coalesce(func.sum(LlmUsageEvent.total_tokens), 0),
            func.coalesce(func.sum(LlmUsageEvent.cost_inr), 0.0),
        )
        .select_from(LlmUsageEvent)
        .join(Conversation, LlmUsageEvent.conversation_id == Conversation.id)
        .where(*conv_filters)
    ).one()

    total_llm_calls = int(usage_row[0] or 0)
    total_prompt_tokens = int(usage_row[1] or 0)
    total_completion_tokens = int(usage_row[2] or 0)
    total_tokens = int(usage_row[3] or 0)
    raw_cost_inr = float(usage_row[4] or 0.0)

    llm_failures = int(
        session.execute(
            select(func.count(LlmFailureEvent.id))
            .select_from(LlmFailureEvent)
            .join(Conversation, LlmFailureEvent.conversation_id == Conversation.id)
            .where(*conv_filters)
        ).scalar_one()
        or 0
    )

    has_usage_event = exists().where(LlmUsageEvent.conversation_id == Conversation.id)
    det_row = session.execute(
        select(
            func.count(Conversation.id),
            func.coalesce(
                func.sum(case((~has_usage_event, 1), else_=0)),
                0,
            ),
        ).where(
            *conv_filters,
            Conversation.state.in_(("resolved", "opted_out")),
        )
    ).one()

    resolved_convs = int(det_row[0] or 0)
    deterministic_resolved_convs = int(det_row[1] or 0)
    deterministic_resolution_pct = (
        round((deterministic_resolved_convs / resolved_convs) * 100.0, 1)
        if resolved_convs > 0
        else 0.0
    )

    rescued = int(metrics["rescued"])
    total_cost_inr = round(raw_cost_inr, 4)
    cost_per_rescued_inr = round(raw_cost_inr / rescued, 4) if rescued > 0 else 0.0

    funnel = {
        **metrics,
        "replied": replied,
    }

    return {
        "data_scope": OPS_DATA_SCOPE,
        "metrics": metrics,
        "funnel": funnel,
        "by_reason": breakdowns["by_reason"],
        "by_language": breakdowns["by_language"],
        "unit_economics": {
            "total_llm_calls": total_llm_calls,
            "llm_failures": llm_failures,
            "total_prompt_tokens": total_prompt_tokens,
            "total_completion_tokens": total_completion_tokens,
            "total_tokens": total_tokens,
            "llm_list_price_cost_inr": total_cost_inr,
            "free_tier_billed_inr": 0.0,
            "total_cost_inr": total_cost_inr,
            "cost_per_rescued_inr": cost_per_rescued_inr,
            "free_tier_cost_per_rescued_inr": 0.0,
            "target_cost_per_rescued_inr": 10.0,
            "cost_per_rescued_note": "LLM only; excludes hosting and messaging (INR 10 target is all-in)",
            "deterministic_resolution_pct": deterministic_resolution_pct,
            "resolved_conversations": resolved_convs,
            "deterministic_resolved_conversations": deterministic_resolved_convs,
            "potential_rto_cost_avoided_inr": round(rescued * 175.0, 2),
            "potential_rto_cost_avoided_note": "unverified: counts write-backs, not confirmed deliveries (INR 175 midpoint of INR 150-200/RTO; non-eval web_chat only)",
        },
    }
