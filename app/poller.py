"""Background LOW-priority NDR poller and no-reply reminder/escalation sweep."""

from datetime import datetime, timedelta, timezone
import logging

from sqlalchemy.orm import Session, sessionmaker

from app.agent import generate_opener, normalize_language, trigger_no_reply_reminder
from app.config import settings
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


async def poll_open_ndrs(
    session_factory: sessionmaker[Session],
    tms_client: TMSClient,
    api_key: str | None = None,
    max_pages: int | None = None,
    max_new_conversations: int | None = None,
) -> dict[str, int]:
    """Poll open NDRs across all pages (LOW priority) and start capped outreach."""
    records = await tms_client.list_ndr_pages(
        status="open",
        per_page=50,
        max_pages=max_pages,
        api_key=api_key,
    )
    effective_key = (
        api_key
        if api_key is not None
        else (getattr(tms_client, "_default_api_key", "") or settings.tms_api_key)
    )
    conversation_cap = (
        settings.max_new_conversations_per_poll
        if max_new_conversations is None
        else max(0, int(max_new_conversations))
    )

    fetched = len(records)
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
) -> dict[str, int]:
    """Send 1 reminder or escalate open conversations whose last agent message is unanswered."""
    now = _ensure_utc(now_utc) if now_utc is not None else datetime.now(timezone.utc)
    rem_minutes = (
        settings.reminder_after_minutes
        if reminder_after_minutes is None
        else reminder_after_minutes
    )
    esc_minutes = (
        settings.escalate_after_minutes
        if escalate_after_minutes is None
        else escalate_after_minutes
    )

    candidates = (
        session.query(Conversation)
        .filter(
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
        if shipment is None or shipment.status == "opted_out":
            continue

        tenant_fp = conv.tenant_fingerprint or shipment.tenant_fingerprint
        if is_phone_opted_out(
            session, shipment.customer_phone, tenant_fingerprint=tenant_fp
        ):
            continue

        last_msg = (
            session.query(Message)
            .filter(Message.conversation_id == conv.id)
            .order_by(Message.created_at.desc(), Message.id.desc())
            .first()
        )
        if last_msg is None or last_msg.sender != "agent":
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
            ref_dt = (
                _ensure_utc(reminder_event.created_at)
                if reminder_event is not None
                else _ensure_utc(last_msg.created_at)
            )
            if (now - ref_dt) >= timedelta(minutes=esc_minutes):
                trigger_no_reply_reminder(session, conv.id, now_utc=now)
                session.refresh(conv)
                if conv.state == "escalated_ops":
                    escalated += 1

    return {"reminded": reminded, "escalated": escalated}
