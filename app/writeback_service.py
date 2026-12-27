"""Reconcile uncertain writes under the client's per-tenant AWB lock."""

from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from sqlalchemy.orm import Session

from app.conversation_policy import can_emit_automated_reply
from app.models import Conversation, Shipment
from app.state_store import active_attempt, append_timeline_event, record_phone_opt_out
from app.tms_contracts import verify_write_outcome

if TYPE_CHECKING:
    from app.tms_client import TMSClient


async def verify_or_reconcile(
    intent: str, awb: str, payload: dict, body: Any,
    read_snapshot: Callable[[], Awaitable[dict]],
) -> tuple[dict | None, bool]:
    if verify_write_outcome(intent, awb, payload, body):
        return body, False
    try:
        snapshot = await read_snapshot()
    except Exception:
        # No read error can establish remote success. Never expose response text.
        return None, True
    if verify_write_outcome(intent, awb, payload, snapshot, snapshot=True):
        return snapshot, True
    return None, True


def _project(db: Session, conversation_id: str, awb: str, action: str, payload: dict) -> None:
    """Stage changes in the ledger session. mark_succeeded commits them together."""
    shipment = db.get(Shipment, awb)
    conv = db.get(Conversation, conversation_id)
    if shipment is None or conv is None or conv.awb != awb:
        raise ValueError("Missing write-back target")
    now = datetime.now(timezone.utc)
    if action == "prepaid":
        # Local payment method, not settlement. TMS may still be awaiting payment.
        shipment.payment_mode = "PREPAID"
    elif action == "address_update":
        shipment.address_line1 = payload["line1"]
        shipment.address_landmark = payload["landmark"]
        shipment.address_city = payload["city"]
        shipment.address_pincode = payload["pincode"]
        shipment.address_corrected = True
    elif action == "opt_out":
        conv.opted_out = True
        record_phone_opt_out(
            db, shipment.customer_phone, source_awb=awb, commit=False,
            tenant_fingerprint=conv.tenant_fingerprint or shipment.tenant_fingerprint,
        )
    shipment.status = {"rto": "rto_confirmed", "opt_out": "opted_out"}.get(action, "rescued")
    shipment.outcome_action = action
    shipment.updated_at = now
    attempt = active_attempt(db, shipment)
    attempt.status = shipment.status
    attempt.outcome_action = action
    attempt.resolved_at = attempt.updated_at = now
    conv.state = "opted_out" if action == "opt_out" else "resolved"
    conv.resolved_at = conv.updated_at = now
    conv.pending_action_json = None
    # A resolved evaluator can still opt out under the same encrypted tenant TTL.
    if conv.channel != "eval" or action == "opt_out":
        conv.eval_tms_api_key = None


class StaleTurn(Exception):
    """Ownership changed while a write was queued."""


async def execute_writeback(
    session: Session, client: "TMSClient", conversation: Conversation, shipment: Shipment,
    pending: dict, now_ist: datetime, resolve_key: Callable[[Conversation], str | None],
) -> bool | None:
    """Return None if another owner or turn superseded the automation."""
    action = pending["action"]
    awb, conv_id = shipment.awb, conversation.id

    expected = conversation.version
    stop = action == "opt_out"
    projected = False

    def before_send(db: Session) -> None:
        # Runs after pincode checks, rate limiting and retry delays, before POST.
        if not can_emit_automated_reply(db, conv_id, expected):
            raise StaleTurn()

    def project(db: Session, payload: dict) -> None:
        nonlocal projected
        if not stop and not can_emit_automated_reply(db, conv_id, expected):
            return
        _project(db, conv_id, awb, action, payload)
        projected = True

    try:
        if not stop:
            before_send(session)
        kwargs = dict(api_key=resolve_key(conversation), ndr_id=shipment.ndr_id, project=project)
        if not stop:
            kwargs["before_send"] = before_send
        if action == "reattempt":
            await client.schedule_reattempt(
                awb, pending["date_str"], pending["slot"], note="Confirmed via NDR chat",
                now_ist=now_ist, **kwargs,
            )
        elif action == "address_update":
            await client.update_address(
                awb, line1=pending["line1"], landmark=pending.get("landmark") or "",
                city=pending.get("city") or shipment.address_city or "",
                pincode=pending["pincode"], **kwargs,
            )
        elif action == "prepaid":
            await client.switch_to_prepaid(awb, **kwargs)
        elif action == "rto":
            await client.mark_rto(awb, reason=pending.get("reason") or "customer_refused", **kwargs)
        elif action == "opt_out":
            await client.mark_opt_out(awb, **kwargs)
        else:
            raise ValueError("Unknown write-back action")
        session.refresh(conversation)
        session.refresh(shipment)
        if not stop and (not projected or not can_emit_automated_reply(session, conv_id, expected + 1)):
            return None
        if shipment.outcome_action != action or conversation.state not in {"resolved", "opted_out"}:
            raise ValueError("Write-back was not projected")
    except StaleTurn:
        session.rollback()
        return None
    except Exception:
        session.rollback()
        if not stop and not can_emit_automated_reply(session, conv_id, expected):
            return None
        conversation.state = shipment.status = "escalated_ops"
        conversation.eval_tms_api_key = conversation.resolved_at = None
        shipment.outcome_action = None
        append_timeline_event(
            session, awb, "tms_writeback_failed", "Unverified write-back",
            conversation_id=conv_id, metadata={"action": action},
        )
        return False
    append_timeline_event(
        session, awb, "tms_writeback_succeeded", "Verified write-back",
        conversation_id=conv_id, metadata={"action": action, "shipment_status": shipment.status},
    )
    return True
