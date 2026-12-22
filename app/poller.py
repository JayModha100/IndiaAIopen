"""Background LOW-priority NDR poller and no-reply reminder/escalation sweep."""

import asyncio
from datetime import datetime, timedelta, timezone
import json
import logging
from weakref import WeakValueDictionary

from sqlalchemy.orm import Session, sessionmaker

from app.access_policy import purge_expired_eval_credentials
from app.agent import generate_opener, normalize_language, trigger_no_reply_reminder
import app.config as config_module
from app.ledger import compute_api_key_fingerprint
from app.models import Conversation, Message, Shipment, TimelineEvent
from app.state_store import (
    CLOSED_CONVERSATION_STATES,
    CustomerOptedOutError,
    TenantMismatchError,
    add_message,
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


async def poll_open_ndrs(
    session_factory: sessionmaker[Session],
    tms_client: TMSClient,
    api_key: str | None = None,
    max_pages: int | None = None,
    max_new_conversations: int | None = None,
) -> dict[str, int]:
    """Poll open NDRs across all pages (LOW priority) and start capped outreach."""
    effective_key = (
        api_key
        if api_key is not None
        else (getattr(tms_client, "_default_api_key", "") or config_module.settings.tms_api_key)
    )
    tenant = compute_api_key_fingerprint(effective_key)
    async with _poll_locks.setdefault(tenant, asyncio.Lock()):
        records = await tms_client.list_ndr_pages(
            status="open",
            per_page=50,
            max_pages=max_pages,
            api_key=api_key,
        )
        conversation_cap = (
            config_module.settings.max_new_conversations_per_poll
            if max_new_conversations is None
            else max(0, int(max_new_conversations))
        )

        fetched = len(records)
        ingestion = asyncio.create_task(asyncio.to_thread(
            _ingest_polled_ndrs_sync,
            session_factory,
            records,
            effective_key,
            conversation_cap,
            fetched,
        ))
        try:
            return await asyncio.shield(ingestion)
        except asyncio.CancelledError:
            # A worker thread keeps running after task cancellation.
            await ingestion
            raise


def _ingest_polled_ndrs_sync(
    session_factory: sessionmaker[Session],
    records: list[dict],
    effective_key: str,
    conversation_cap: int,
    fetched: int,
) -> dict[str, int]:
    """Run synchronous DB ingestion and opener creation outside the event loop."""
    ingested = 0
    conversations_started = 0

    with session_factory() as session:
        for record in records:
            if not isinstance(record, dict):
                continue
            awb = str(record.get("awb") or "").strip()
            if not awb:
                continue

            existed = session.get(Shipment, awb) is not None
            try:
                shipment = upsert_shipment_from_ndr(
                    session, record, tenant_api_key=effective_key
                )
            except (TenantMismatchError, ValueError) as exc:
                logger.warning(
                    "Skipping NDR poll record for AWB %s: %s",
                    awb,
                    type(exc).__name__,
                )
                continue

            if not existed:
                ingested += 1

            if conversations_started >= conversation_cap:
                continue

            if shipment.status != "open":
                continue

            if is_phone_opted_out(
                session,
                shipment.customer_phone,
                tenant_fingerprint=shipment.tenant_fingerprint,
            ):
                continue

            active_conv = (
                session.query(Conversation)
                .filter(
                    Conversation.awb == shipment.awb,
                    Conversation.attempt_no == shipment.attempt_no,
                    Conversation.channel == "web_chat",
                    Conversation.state.notin_(list(CLOSED_CONVERSATION_STATES)),
                )
                .first()
            )
            if active_conv is not None:
                continue

            lang = normalize_language(shipment.preferred_language)
            try:
                conv = create_conversation(
                    session,
                    shipment.awb,
                    channel="web_chat",
                    language=lang,
                )
            except CustomerOptedOutError:
                continue

            opener_text = generate_opener(shipment, language=lang)
            add_message(session, conv.id, "agent", opener_text)
            conversations_started += 1

    return {
        "fetched": fetched,
        "ingested": ingested,
        "conversations_started": conversations_started,
    }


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

    return {"reminded": reminded, "escalated": escalated}
