"""Single-worker turn coordination and database-backed optimistic ownership."""

import asyncio
from contextlib import asynccontextmanager
import json
from weakref import WeakValueDictionary

from sqlalchemy.orm import Session

from app.models import Conversation, Shipment
from app.state_store import append_timeline_event, is_phone_opted_out

_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()


def get_conversation_lock(conversation_id: str) -> asyncio.Lock:
    # Strong references are held by active turns and waiters only.
    return _locks.setdefault(conversation_id, asyncio.Lock())


class ConversationTurn:
    """Keep mutations serialized, yielding ownership only for classification."""

    def __init__(self, conversation_id: str):
        self.lock = get_conversation_lock(conversation_id)
        self.held = False

    async def __aenter__(self):
        self.held = await self.lock.acquire()
        return self

    async def __aexit__(self, *_):
        if self.held:
            self.lock.release()
            self.held = False

    @asynccontextmanager
    async def during_classification(self):
        self.lock.release()
        self.held = False
        try:
            yield
        finally:
            self.held = await self.lock.acquire()


def can_emit_automated_reply(session: Session, conversation_id: str, expected_version: int) -> bool:
    """Re-read persisted state even if this session cached it before an await."""
    conv = session.get(Conversation, conversation_id, populate_existing=True)
    if (not conv or conv.version != expected_version or conv.human_takeover
            or conv.owner_type != "bot" or conv.opted_out):
        return False
    shipment = session.get(Shipment, conv.awb, populate_existing=True)
    if not shipment or shipment.status == "opted_out" or conv.attempt_no != shipment.attempt_no:
        return False
    return not is_phone_opted_out(
        session, shipment.customer_phone,
        tenant_fingerprint=conv.tenant_fingerprint or shipment.tenant_fingerprint,
    )


def set_conversation_ownership(
    session: Session, conversation: Conversation, enabled: bool, operator_id: str | None,
) -> Conversation:
    """Commit the version-checked ownership update and audit event together."""
    conversation.human_takeover = enabled
    conversation.owner_type = "human" if enabled else "bot"
    conversation.owner_id = operator_id if enabled else None
    conversation.version += 1
    if enabled:
        conversation.state = "human_takeover"
    elif conversation.state == "human_takeover":
        try:
            pending = json.loads(conversation.pending_action_json or "null")
        except ValueError:
            pending = None
        ready = isinstance(pending, dict) and pending.get("action") in (
            "reattempt", "address_update", "prepaid", "rto",
        )
        conversation.state = "awaiting_confirmation" if ready else "awaiting_info"
    append_timeline_event(
        session, conversation.awb,
        "human_takeover_enabled" if enabled else "human_takeover_released",
        "Ownership changed", conversation_id=conversation.id,
        metadata={"enabled": enabled, "operator_id": operator_id},
    )
    return conversation
