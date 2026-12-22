"""Deterministic interleavings using separate sessions and offline transports."""

import asyncio
from datetime import datetime
import json
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import httpx
import pytest
from sqlalchemy.orm.exc import StaleDataError

from app.agent import handle_customer_message
from app.conversation_policy import can_emit_automated_reply, set_conversation_ownership
from app.db import create_db_engine, create_session_factory, init_db
from app.ledger import WritebackEntry
from app.llm_client import LLMClassification
from app.models import Conversation, DeliveryAttempt, Message, Shipment, TimelineEvent
from app.poller import poll_open_ndrs
from app.state_store import create_conversation, record_phone_opt_out, upsert_shipment_from_ndr
from app.tms_client import TMSClient

NOW = datetime(2026, 12, 21, 10, tzinfo=ZoneInfo("Asia/Kolkata"))
TENANT = "offline"
NDR = {"awb": "A1", "ndr_id": "N1", "attempt_no": 1, "reason_code": "COD_NOT_READY",
       "customer": {"phone": "9000000001"}}


@pytest.fixture
def factory(tmp_path):
    engine = create_db_engine(f"sqlite:///{tmp_path / 'turns.db'}")
    init_db(engine)
    try:
        yield create_session_factory(engine)
    finally:
        engine.dispose()


def start(factory, pending=None):
    with factory() as db:
        upsert_shipment_from_ndr(db, NDR, tenant_api_key=TENANT)
        conv = create_conversation(db, "A1")
        assert (conv.attempt_no, conv.owner_type, conv.version) == (1, "bot", 1)
        if pending:
            conv.state = "awaiting_confirmation"
            conv.pending_action_json = json.dumps(pending)
            db.commit()
        return conv.id


async def turn(factory, cid, tms, text, llm=None):
    with factory() as db:
        # A request may already have loaded the old state while waiting its turn.
        cached = db.get(Conversation, cid)
        return await handle_customer_message(db, tms, llm, cached.id, text, now_ist=NOW)


def client(factory, handler):
    return TMSClient(api_key=TENANT, session_factory=factory,
                     transport=httpx.MockTransport(handler), max_retries=0)


@pytest.mark.parametrize("interrupt", ["takeover", "stop", "phone", "takeover_release"])
def test_interrupted_classification_never_replies(factory, interrupt):
    cid = start(factory)
    posts = []

    async def run():
        entered, release = asyncio.Event(), asyncio.Event()

        async def classify(**kwargs):
            entered.set()
            await release.wait()
            return LLMClassification(intent="prepaid", language="en")

        def handler(request):
            posts.append(request.url.path)
            return httpx.Response(200, json={"opted_out": True})

        async with client(factory, handler) as tms:
            llm = SimpleNamespace(is_configured=True, classify_and_extract=classify)
            stale = asyncio.create_task(turn(factory, cid, tms, "When will my parcel arrive?", llm))
            await asyncio.wait_for(entered.wait(), 5)
            with factory() as db:
                conv = db.get(Conversation, cid)
                version = conv.version
                if interrupt == "stop":
                    response = await asyncio.wait_for(turn(factory, cid, tms, "STOP"), 5)
                    assert len(response) == 1
                elif interrupt == "phone":
                    record_phone_opt_out(db, "9000000001", tenant_api_key=TENANT)
                else:
                    set_conversation_ownership(db, conv, True, "operator.alpha")
                    assert conv.owner_id == "operator.alpha" and conv.version == version + 1
                    audit = db.query(TimelineEvent).filter_by(event_type="human_takeover_enabled").one()
                    assert json.loads(audit.metadata_json) == {"enabled": True, "operator_id": "operator.alpha"}
                    if interrupt == "takeover_release":
                        set_conversation_ownership(db, conv, False, "operator.alpha")
                        assert (conv.owner_type, conv.owner_id, conv.version) == ("bot", None, version + 2)
                assert not can_emit_automated_reply(db, cid, version)
            release.set()
            assert await asyncio.wait_for(stale, 5) == []

    asyncio.run(run())
    with factory() as db:
        conv = db.get(Conversation, cid)
        assert conv.pending_action_json is None
        replies = db.query(Message).filter_by(sender="agent").all()
        if interrupt == "stop":
            assert conv.opted_out and conv.state == "opted_out" and conv.owner_type == "none"
            assert len(replies) == 1 and posts == ["/v1/shipments/A1/opt-out"]
        else:
            assert not replies and not posts


def test_stale_operator_update_rolls_back_audit(factory):
    cid = start(factory)
    with factory() as first, factory() as second:
        old = second.get(Conversation, cid)
        set_conversation_ownership(first, first.get(Conversation, cid), True, "first")
        with pytest.raises(StaleDataError):
            set_conversation_ownership(second, old, True, "second")
        second.rollback()
        assert old.owner_id == "first"
        assert second.query(TimelineEvent).filter_by(event_type="human_takeover_enabled").count() == 1


def test_owner_change_while_validating_pincode_prevents_post(factory):
    cid = start(factory, {"action": "address_update", "line1": "Unit 3",
                          "landmark": "Library", "city": "Mumbai", "pincode": "400013"})
    methods = []

    def handler(request):
        methods.append(request.method)
        with factory() as other:
            set_conversation_ownership(other, other.get(Conversation, cid), True, "operator")
        return httpx.Response(200, json={"valid": True, "serviceable": True})

    async def run():
        async with client(factory, handler) as tms:
            assert await turn(factory, cid, tms, "Yes") == []

    asyncio.run(run())
    assert methods == ["GET"]
    with factory() as db:
        conv = db.get(Conversation, cid)
        assert conv.owner_type == "human" and conv.state == "human_takeover"
        assert conv.pending_action_json
        assert not db.query(Message).filter_by(sender="agent").count()
        assert not db.query(WritebackEntry).count()


@pytest.mark.parametrize("followup", ["Yes", "Deliver tomorrow evening"])
def test_two_confirmations_or_correction_during_write(factory, followup):
    cid = start(factory, {"action": "reattempt", "date_str": "2026-12-22", "slot": "morning"})
    writes = []

    async def run():
        entered, release = asyncio.Event(), asyncio.Event()

        async def handler(request):
            writes.append(json.loads(request.content))
            entered.set()
            await release.wait()
            return httpx.Response(200, json={"next_attempt": writes[0]})

        async with client(factory, handler) as tms:
            first = asyncio.create_task(turn(factory, cid, tms, "Yes"))
            await asyncio.wait_for(entered.wait(), 5)
            second = asyncio.create_task(turn(factory, cid, tms, followup))
            await asyncio.sleep(0)
            assert not second.done()
            with factory() as db:
                assert db.query(Message).filter_by(sender="customer").count() == 1
            release.set()
            assert await asyncio.wait_for(first, 5)
            assert await asyncio.wait_for(second, 5)

    asyncio.run(run())
    assert len(writes) == 1 and writes[0]["slot"] == "morning"
    with factory() as db:
        assert db.query(WritebackEntry).one().attempts == 1
        assert db.query(TimelineEvent).filter_by(event_type="tms_writeback_succeeded").count() == 1
        conv = db.get(Conversation, cid)
        if followup == "Yes":
            assert conv.state == "resolved" and conv.pending_action_json is None
        else:
            assert conv.state == "awaiting_confirmation"
            assert json.loads(conv.pending_action_json)["slot"] == "evening"


def test_verified_attempt_retained_after_reopen(factory):
    cid = start(factory, {"action": "prepaid"})

    async def run():
        async with client(factory, lambda req: httpx.Response(200, json={"mode": "PREPAID"})) as tms:
            assert await turn(factory, cid, tms, "Yes")

    asyncio.run(run())
    with factory() as db:
        old = db.query(DeliveryAttempt).one()
        stamp = db.get(Conversation, cid).resolved_at
        assert stamp and old.resolved_at == stamp
        assert (old.status, old.outcome_action) == ("rescued", "prepaid")
        shipment = db.get(Shipment, "A1")
        assert (shipment.status, shipment.outcome_action, shipment.payment_mode) == ("rescued", "prepaid", "PREPAID")
        higher = dict(NDR, ndr_id="N2", attempt_no=2)
        for record in (higher, higher, NDR):
            upsert_shipment_from_ndr(db, record, tenant_api_key=TENANT)
        db.expire_all()
        old, new = db.query(DeliveryAttempt).order_by(DeliveryAttempt.attempt_no).all()
        assert (old.ndr_id, old.status, old.outcome_action, old.resolved_at) == ("N1", "rescued", "prepaid", stamp)
        assert (new.ndr_id, new.status, new.outcome_action, new.resolved_at) == ("N2", "open", None, None)
        assert (shipment.attempt_no, shipment.status, shipment.outcome_action) == (2, "open", None)
        assert create_conversation(db, shipment.awb).attempt_no == 2


def test_manual_and_scheduled_polls_share_tenant_lock(factory):
    async def run():
        first, release = asyncio.Event(), asyncio.Event()
        starts = []

        async def pages(**kwargs):
            starts.append(kwargs["max_pages"])
            first.set()
            await release.wait()
            return [NDR, NDR]

        scheduled = asyncio.create_task(poll_open_ndrs(
            factory, SimpleNamespace(list_ndr_pages=pages), api_key=TENANT
        ))
        await asyncio.wait_for(first.wait(), 5)
        manual = asyncio.create_task(poll_open_ndrs(
            factory, SimpleNamespace(list_ndr_pages=pages), api_key=TENANT, max_pages=2
        ))
        await asyncio.sleep(0)
        assert starts == [None]
        release.set()
        stats = await asyncio.gather(scheduled, manual)
        assert starts == [None, 2]
        assert [item["conversations_started"] for item in stats] == [1, 0]

    asyncio.run(run())
    with factory() as db:
        assert db.query(Conversation).count() == db.query(DeliveryAttempt).count() == 1
        assert db.query(Message).filter_by(sender="agent").count() == 1
