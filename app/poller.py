"""Background LOW-priority NDR poller and no-reply reminder/escalation sweep."""

import asyncio
from datetime import datetime, timedelta, timezone
import json
import logging
from weakref import WeakValueDictionary

from sqlalchemy import DateTime, case, cast, exists, func, or_, update
from sqlalchemy.orm import Session, sessionmaker

from app.access_policy import purge_expired_eval_credentials
from app.agent import trigger_no_reply_reminder
from app.reply_templates import generate_opener, normalize_language
import app.config as config_module
from app.ledger import compute_api_key_fingerprint
from app.models import Conversation, DeliveryAttempt, Message, PhoneOptOut, Shipment, TimelineEvent
from app.state_store import (
    CLOSED_CONVERSATION_STATES,
    RESOLVED_SHIPMENT_STATUSES,
    CustomerOptedOutError,
    TenantMismatchError,
    _normalize_phone,
    add_message,
    append_timeline_event,
    create_conversation,
    is_phone_opted_out,
    upsert_shipment_from_ndr,
)
from app.tms_client import TMSClient

logger = logging.getLogger(__name__)


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _extract_reminder_message_id(event: TimelineEvent | None) -> int | None:
    if event is None or not event.metadata_json:
        return None
    try:
        meta = json.loads(event.metadata_json)
    except ValueError:
        return None
    if not isinstance(meta, dict):
        return None
    raw_id = meta.get("reminder_message_id")
    if isinstance(raw_id, int):
        return raw_id
    return None


def _customer_replied_after_reminder(
    messages: list[Message], reminder_event: TimelineEvent | None
) -> bool:
    if reminder_event is None:
        return False
    rem_msg_id = _extract_reminder_message_id(reminder_event)
    rem_dt = _ensure_utc(reminder_event.created_at)
    for msg in messages:
        if msg.sender != "customer":
            continue
        if rem_msg_id is not None and msg.id > rem_msg_id:
            return True
        if _ensure_utc(msg.created_at) > rem_dt:
            return True
    return False


_poll_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
_next_poll_page: dict[str, int] = {}


def reset_poll_cursors() -> None:
    """Clear per-tenant in-process polling page cursors (for test isolation)."""
    _next_poll_page.clear()


async def _worker(fn, *args):
    # A cancelled worker thread must finish before we release the tenant lock.
    task = asyncio.create_task(asyncio.to_thread(fn, *args))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await task
        raise


async def ingest_ndr_pages(
    session_factory: sessionmaker[Session], tms_client: TMSClient,
    api_key: str, max_pages: int | None = None,
) -> dict[str, int | None]:
    """Persist LOW-priority pages independently of outreach, advancing per-tenant cursor."""
    tenant_key_hash = compute_api_key_fingerprint(api_key) if api_key else ""
    supports_cursor = isinstance(tms_client, TMSClient) or (
        "list_ndr_pages_with_cursor" in getattr(tms_client, "__dict__", {})
    )
    if supports_cursor and max_pages is not None:
        start_page = _next_poll_page.get(tenant_key_hash, 1)
        records, next_page = await tms_client.list_ndr_pages_with_cursor(
            status="open",
            per_page=50,
            start_page=start_page,
            max_pages=max_pages,
            api_key=api_key,
        )
        _next_poll_page[tenant_key_hash] = next_page if next_page is not None else 1
        summary = await _worker(_ingest_records, session_factory, records, api_key)
        return {**summary, "start_page": start_page, "next_page": next_page}

    if supports_cursor:
        records, _ = await tms_client.list_ndr_pages_with_cursor(
            status="open",
            per_page=50,
            start_page=1,
            max_pages=None,
            api_key=api_key,
        )
        _next_poll_page[tenant_key_hash] = 1
        return await _worker(_ingest_records, session_factory, records, api_key)

    records = await tms_client.list_ndr_pages(
        status="open", per_page=50, max_pages=max_pages, api_key=api_key,
    )
    return await _worker(_ingest_records, session_factory, records, api_key)


def _ingest_records(session_factory, records, api_key):
    ingested = 0
    with session_factory() as session:
        for record in records:
            if not isinstance(record, dict) or not str(record.get("awb") or "").strip():
                continue
            awb = str(record["awb"])
            existed = session.get(Shipment, awb) is not None
            try:
                upsert_shipment_from_ndr(session, record, tenant_api_key=api_key)
            except (TenantMismatchError, ValueError) as exc:
                session.rollback()
                logger.warning("Skipping NDR poll record for AWB %s: %s", awb, type(exc).__name__)
                continue
            if not existed:
                ingested += 1
    return {"fetched": len(records), "ingested": ingested}


def _outreach_candidates(session: Session, tenant: str):
    """Select only current attempts, excluding even closed chats on that attempt."""
    attempt = DeliveryAttempt
    contacted = exists().where(
        Conversation.tenant_fingerprint == attempt.tenant_key_hash,
        Conversation.awb == attempt.awb,
        Conversation.attempt_no == attempt.attempt_no,
        Conversation.channel == "web_chat",
    )
    dialect = session.connection().dialect
    if dialect.name == "sqlite":
        session.connection().connection.driver_connection.create_function(
            "ndr_phone", 1, _normalize_phone, deterministic=True
        )
        phone = func.ndr_phone(Shipment.customer_phone)
        oldest = func.coalesce(func.julianday(attempt.attempted_at), func.julianday(attempt.created_at))
    else:
        phone = func.right(func.regexp_replace(Shipment.customer_phone, "[^0-9]", "", "g"), 10)
        stamp = func.nullif(attempt.attempted_at, "")
        if dialect.server_version_info >= (16,):
            stamp = case((func.pg_input_is_valid(stamp, "timestamptz"), stamp))
        oldest = func.coalesce(cast(stamp, DateTime(timezone=True)), attempt.created_at)

    suppressed = or_(
        Shipment.status == "opted_out", attempt.status == "opted_out",
        exists().where(PhoneOptOut.tenant_fingerprint == tenant, PhoneOptOut.normalized_phone == phone),
    )
    candidates = (
        session.query(attempt, Shipment)
        .join(Shipment, Shipment.awb == attempt.awb)
        .filter(
            attempt.tenant_key_hash == tenant, Shipment.tenant_fingerprint == tenant,
            attempt.attempt_no == Shipment.attempt_no,
            attempt.status.in_(("open", "opted_out")), ~contacted,
        )
    )
    return candidates, suppressed, oldest


def initiate_eligible_outreach(
    session: Session, tenant_key_hash: str, batch_size: int | None = None,
) -> dict[str, int]:
    """Drain one bounded batch from the entire persisted tenant backlog."""
    limit = config_module.settings.outreach_batch_size if batch_size is None else max(0, batch_size)
    candidates, suppressed, oldest = _outreach_candidates(session, tenant_key_hash)
    total, skipped = candidates.with_entities(func.count(), func.count().filter(suppressed)).one()
    rows = (
        candidates.filter(~suppressed, DeliveryAttempt.status == "open")
        .order_by(oldest.asc(), DeliveryAttempt.id.asc()).limit(limit).all()
    )
    started = 0
    for attempt, shipment in rows:
        language = normalize_language(shipment.preferred_language)
        try:
            # The claim, thread and audit event commit with the opener.
            claimed = session.execute(
                update(DeliveryAttempt)
                .where(DeliveryAttempt.id == attempt.id, DeliveryAttempt.status == "open")
                .values(status="in_progress")
            )
            if not claimed.rowcount:
                session.rollback()
                continue
            conv = create_conversation(
                session, shipment.awb, channel="web_chat", language=language, commit=False,
            )
            add_message(session, conv.id, "agent", generate_opener(shipment, language))
        except CustomerOptedOutError:
            session.rollback()
            skipped += 1
            continue
        except Exception:
            session.rollback()
            raise
        started += 1
    return {"eligible_found": total - skipped, "conversations_started": started,
            "skipped_opted_out": skipped}


def _start_batch(session_factory, tenant, batch_size):
    with session_factory() as session:
        return initiate_eligible_outreach(session, tenant, batch_size)


async def poll_open_ndrs(
    session_factory: sessionmaker[Session],
    tms_client: TMSClient,
    api_key: str | None = None,
    max_pages: int | None = None,
    max_new_conversations: int | None = None,
) -> dict[str, int]:
    """Serialize ingestion and outreach. Reminders run separately."""
    key = api_key if api_key is not None else (
        getattr(tms_client, "_default_api_key", "") or config_module.settings.tms_api_key
    )
    tenant = compute_api_key_fingerprint(key) if key else ""
    async with _poll_locks.setdefault(tenant, asyncio.Lock()):
        ingestion = await ingest_ndr_pages(session_factory, tms_client, key, max_pages)
        outreach = await _worker(_start_batch, session_factory, tenant, max_new_conversations)
        return {**ingestion, "conversations_started": outreach["conversations_started"]}


def sweep_no_reply_reminders(
    session: Session,
    now_utc: datetime | None = None,
    reminder_after_minutes: int | None = None,
    escalate_after_minutes: int | None = None,
    *,
    tenant_api_key: str | None = None,
    runtime_settings: config_module.Settings | None = None,
) -> dict[str, int]:
    """Sweep eligible active web_chat conversations for the active tenant."""
    now = _ensure_utc(now_utc) if now_utc is not None else datetime.now(timezone.utc)
    purge_expired_eval_credentials(session, runtime_settings or config_module.settings, now)
    rem_minutes = (
        config_module.settings.reminder_after_minutes
        if reminder_after_minutes is None
        else reminder_after_minutes
    )
    esc_minutes = (
        config_module.settings.escalate_after_minutes
        if escalate_after_minutes is None
        else escalate_after_minutes
    )
    effective_key = (
        config_module.settings.tms_api_key
        if tenant_api_key is None
        else tenant_api_key
    )
    expected_fp = compute_api_key_fingerprint(effective_key) if effective_key else ""

    candidates = (
        session.query(Conversation)
        .filter(
            Conversation.channel == "web_chat",
            Conversation.tenant_fingerprint == expected_fp,
            Conversation.state.notin_(list(CLOSED_CONVERSATION_STATES)),
            Conversation.resolved_at.is_(None),
            Conversation.human_takeover.is_(False),
            Conversation.opted_out.is_(False),
        )
        .order_by(Conversation.started_at.asc())
        .all()
    )

    reminded = 0
    escalated = 0

    for conv in candidates:
        shipment = session.get(Shipment, conv.awb)
        if (shipment is None or shipment.status == "opted_out"
                or conv.attempt_no != shipment.attempt_no or conv.owner_type != "bot"):
            continue

        tenant_fp = conv.tenant_fingerprint or shipment.tenant_fingerprint
        if tenant_fp != expected_fp:
            continue

        if is_phone_opted_out(
            session, shipment.customer_phone, tenant_fingerprint=tenant_fp
        ):
            continue

        messages = (
            session.query(Message)
            .filter(Message.conversation_id == conv.id)
            .order_by(Message.id.asc())
            .all()
        )
        if not messages:
            continue

        last_msg = messages[-1]
        if last_msg.sender != "agent":
            continue

        if not conv.reminder_sent:
            elapsed = now - _ensure_utc(last_msg.created_at)
            if elapsed >= timedelta(minutes=rem_minutes):
                replies = trigger_no_reply_reminder(session, conv.id, now_utc=now)
                if replies:
                    reminded += 1
        else:
            reminder_event = (
                session.query(TimelineEvent)
                .filter(
                    TimelineEvent.conversation_id == conv.id,
                    TimelineEvent.event_type == "reminder_sent",
                )
                .order_by(TimelineEvent.created_at.desc(), TimelineEvent.id.desc())
                .first()
            )
            if _customer_replied_after_reminder(messages, reminder_event):
                # Customer responded after reminder, invalidating the old reminder deadline.
                # Preserve one-reminder policy and measure escalation from the fresh agent message.
                ref_dt = _ensure_utc(last_msg.created_at)
            elif reminder_event is not None:
                ref_dt = _ensure_utc(reminder_event.created_at)
            else:
                ref_dt = _ensure_utc(last_msg.created_at)

            if (now - ref_dt) >= timedelta(minutes=esc_minutes):
                trigger_no_reply_reminder(session, conv.id, now_utc=now)
                session.refresh(conv)
                if conv.state == "escalated_ops":
                    escalated += 1
                    ship = session.get(Shipment, conv.awb)
                    already_queued = (
                        session.query(TimelineEvent.id)
                        .filter(
                            TimelineEvent.conversation_id == conv.id,
                            TimelineEvent.event_type == "voice_call_queued",
                        )
                        .first()
                    )
                    if (
                        already_queued is None
                        and not conv.opted_out
                        and ship is not None
                        and ship.status not in RESOLVED_SHIPMENT_STATUSES
                        and not is_phone_opted_out(
                            session,
                            ship.customer_phone,
                            tenant_fingerprint=conv.tenant_fingerprint,
                        )
                    ):
                        append_timeline_event(
                            session,
                            awb=conv.awb,
                            event_type="voice_call_queued",
                            summary="Outbound voice call queued",
                            conversation_id=conv.id,
                            metadata={"reason": "no_reply"},
                        )

    return {"reminded": reminded, "escalated": escalated}
