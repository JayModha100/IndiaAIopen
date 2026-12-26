"""Offline unit tests for app/poller.py (pagination, cap, opt-out, reminder/escalation timing)."""

from datetime import datetime, timedelta, timezone
import json

import httpx
import pytest

from app.agent import handle_customer_message
from app.db import create_db_engine, create_session_factory, init_db
from app.models import Conversation, Message, Shipment, TimelineEvent
from app.poller import poll_open_ndrs, sweep_no_reply_reminders
from app.state_store import (
    add_message,
    create_conversation,
    get_ops_metrics,
    record_phone_opt_out,
    upsert_shipment_from_ndr,
)
from app.tms_client import TMSClient


@pytest.mark.parametrize("enabled,key", [(True, "offline-key"), (False, "offline-key"), (True, "")])
def test_independent_reminder_lifespan(tmp_path, monkeypatch, enabled, key):
    import asyncio
    from fastapi import FastAPI
    from app import config, main

    monkeypatch.setattr(config, "load_dotenv", lambda: None)
    monkeypatch.setenv("ENABLE_POLLER", "false")
    monkeypatch.setenv("ENABLE_REMINDER_SWEEP", str(enabled))
    monkeypatch.setenv("TMS_API_KEY", key)
    monkeypatch.setenv("REMINDER_SWEEP_INTERVAL_SECONDS", "1800")
    runtime = config.load_settings()
    assert not runtime.enable_poller
    engine = create_db_engine(f"sqlite:///{tmp_path / 'background.db'}")
    init_db(engine)
    factory = create_session_factory(engine)
    monkeypatch.setattr(main, "init_db", lambda: None)
    app = FastAPI()
    app.state.settings_override = runtime
    app.state.session_factory = factory
    calls = []

    async def unexpected_http(self, request, **kwargs):
        calls.append(request.method)
        raise AssertionError("No network calls expected")

    monkeypatch.setattr(httpx.AsyncClient, "send", unexpected_http)
    old = datetime.now(timezone.utc) - timedelta(days=1)
    with factory() as s:
        for idx, tenant in ((51, "offline-key"), (52, "other-key")):
            ship = upsert_shipment_from_ndr(s, _make_ndr(idx), tenant_api_key=tenant)
            conv = create_conversation(s, ship.awb, channel="web_chat")
            add_message(s, conv.id, "agent", "Opener").created_at = old
            s.commit()
        ev = upsert_shipment_from_ndr(s, _make_ndr(53), tenant_api_key="eval-test")
        expired = create_conversation(s, ev.awb, channel="eval", eval_tms_api_key="eval-test")
        expired.started_at = expired.last_message_at = old
        s.commit()

    async def run():
        loop = asyncio.get_running_loop()
        swept = asyncio.Event()
        sweeps = []

        def observe(session, **kwargs):
            result = sweep_no_reply_reminders(session, **kwargs)
            sweeps.append(result)
            loop.call_soon_threadsafe(swept.set)
            return result

        monkeypatch.setattr(main, "sweep_no_reply_reminders", observe)
        before = asyncio.all_tasks()
        async with main.lifespan(app):
            await asyncio.sleep(0)
            tasks = asyncio.all_tasks() - before
            if enabled and key:
                assert tasks, "Poller disabled and no independent reminder task started"
                await asyncio.wait_for(swept.wait(), timeout=5)
                assert sweeps == [{"reminded": 1, "escalated": 0}]
            else:
                assert not tasks and not sweeps
        assert all(task.done() for task in tasks)
        assert not calls
        with factory() as s:
            assert s.query(Conversation).filter_by(reminder_sent=True).count() == int(bool(enabled and key))
            assert not s.query(Conversation).filter_by(awb="POLLAWB052").one().reminder_sent
            assert bool(s.query(Conversation).filter_by(channel="eval").one().eval_tms_api_key) == (not (enabled and key))
    try:
        asyncio.run(run())
    finally:
        engine.dispose()


def _make_ndr(idx: int, *, phone: str | None = None, reason: str = "CUSTOMER_NOT_REACHABLE") -> dict:
    return {
        "awb": f"POLLAWB{idx:03d}",
        "ndr_id": f"ndr-poll-{idx:03d}",
        "brand": "UrbanCraft",
        "reason_code": reason,
        "attempt_no": 1,
        "attempted_at": "2026-12-21T08:00:00Z",
        "payment_mode": "COD",
        "cod_amount": 999,
        "customer": {
            "name": f"Customer {idx}",
            "phone": phone or f"+919876540{idx:03d}",
            "preferred_language": "en",
        },
        "address": {
            "line1": f"Plot {idx}, MG Road",
            "landmark": "Near Metro",
            "city": "Bengaluru",
            "pincode": "560038",
        },
    }


def test_poll_open_ndrs_walks_all_pages_and_respects_conversation_cap(tmp_path) -> None:
    import asyncio

    db_url = f"sqlite:///{tmp_path / 'poller_cap.db'}"
    engine = create_db_engine(db_url)
    init_db(engine)
    session_factory = create_session_factory(engine)

    # 3 pages of open NDRs (3 + 3 + 1 = 7 total)
    pages = {
        "1": {"data": [_make_ndr(1), _make_ndr(2), _make_ndr(3)], "next_page": 2},
        "2": {"data": [_make_ndr(4), _make_ndr(5), _make_ndr(6)], "next_page": 3},
        "3": {"data": [_make_ndr(7)], "next_page": None},
    }
    seen_pages: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/ndr" and "page" in request.url.params:
            p = request.url.params["page"]
            seen_pages.append(p)
            return httpx.Response(200, json=pages[p])
        return httpx.Response(404, json={"error": "not_found"})

    async def run() -> tuple[dict[str, int], dict[str, int], dict[str, int]]:
        client = TMSClient(
            api_key="tenant-poll-key",
            session_factory=session_factory,
            transport=httpx.MockTransport(handler),
            sleep_fn=lambda _: asyncio.sleep(0),
        )
        try:
            r1 = await poll_open_ndrs(
                session_factory,
                client,
                api_key="tenant-poll-key",
                max_new_conversations=5,
            )
            r2 = await poll_open_ndrs(
                session_factory,
                client,
                api_key="tenant-poll-key",
                max_new_conversations=5,
            )
            r3 = await poll_open_ndrs(
                session_factory,
                client,
                api_key="tenant-poll-key",
                max_new_conversations=5,
            )
            return r1, r2, r3
        finally:
            await client.aclose()

    first, second, third = asyncio.run(run())

    # Full pagination verified on each poll (3 pages * 3 calls)
    assert seen_pages[:3] == ["1", "2", "3"]
    assert len(seen_pages) == 9

    # Poll 1 ingests all 7, starts at most 5 conversations
    assert first == {"fetched": 7, "ingested": 7, "conversations_started": 5}

    # Verify DB state between Poll 1 and Poll 2? Wait: verify end metrics after Poll 2 & 3 too
    with session_factory() as session:
        metrics = get_ops_metrics(session)
        assert metrics["total_shipments"] == 7
        assert metrics["contacted"] == 7

    # Poll 2 picks up the remaining 2 shipments; Poll 3 is idempotent (0 new)
    assert second == {"fetched": 7, "ingested": 0, "conversations_started": 2}
    assert third == {"fetched": 7, "ingested": 0, "conversations_started": 0}


def test_poll_cap_does_not_count_uncontacted_shipments_as_contacted(tmp_path) -> None:
    import asyncio

    db_url = f"sqlite:///{tmp_path / 'poller_uncontacted.db'}"
    engine = create_db_engine(db_url)
    init_db(engine)
    session_factory = create_session_factory(engine)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/ndr":
            return httpx.Response(
                200,
                json={
                    "data": [_make_ndr(i) for i in range(1, 8)],
                    "next_page": None,
                },
            )
        return httpx.Response(404, json={})

    async def run() -> dict[str, int]:
        client = TMSClient(
            api_key="tenant-cap-key",
            session_factory=session_factory,
            transport=httpx.MockTransport(handler),
            sleep_fn=lambda _: asyncio.sleep(0),
        )
        try:
            return await poll_open_ndrs(
                session_factory,
                client,
                api_key="tenant-cap-key",
                max_new_conversations=5,
            )
        finally:
            await client.aclose()

    stats = asyncio.run(run())
    assert stats == {"fetched": 7, "ingested": 7, "conversations_started": 5}

    with session_factory() as session:
        metrics = get_ops_metrics(session)
        assert metrics["total_shipments"] == 7
        assert metrics["contacted"] == 5
        assert session.query(Conversation).count() == 5
        open_count = session.query(Shipment).filter(Shipment.status == "open").count()
        assert open_count == 2


def test_poll_open_ndrs_skips_opted_out_phones(tmp_path) -> None:
    import asyncio

    db_url = f"sqlite:///{tmp_path / 'poller_optout.db'}"
    engine = create_db_engine(db_url)
    init_db(engine)
    session_factory = create_session_factory(engine)

    opted_phone = "+919800001111"
    with session_factory() as session:
        record_phone_opt_out(session, opted_phone, tenant_api_key="tenant-opt")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    _make_ndr(1, phone=opted_phone),
                    _make_ndr(2, phone="+919800002222"),
                ],
                "next_page": None,
            },
        )

    async def run() -> dict[str, int]:
        client = TMSClient(
            api_key="tenant-opt",
            session_factory=session_factory,
            transport=httpx.MockTransport(handler),
            sleep_fn=lambda _: asyncio.sleep(0),
        )
        try:
            return await poll_open_ndrs(
                session_factory,
                client,
                api_key="tenant-opt",
            )
        finally:
            await client.aclose()

    stats = asyncio.run(run())
    assert stats == {"fetched": 2, "ingested": 2, "conversations_started": 1}

    with session_factory() as session:
        s1 = session.get(Shipment, "POLLAWB001")
        s2 = session.get(Shipment, "POLLAWB002")
        assert s1 is not None and s1.status == "opted_out"
        assert s2 is not None and s2.status == "in_progress"
        assert session.query(Conversation).filter(Conversation.awb == "POLLAWB001").count() == 0
        assert session.query(Conversation).filter(Conversation.awb == "POLLAWB002").count() == 1


def test_sweep_no_reply_reminders_tracks_last_agent_msg_and_reminder_escalation_timing(
    tmp_path,
) -> None:
    db_url = f"sqlite:///{tmp_path / 'sweep_timing.db'}"
    engine = create_db_engine(db_url)
    init_db(engine)
    session_factory = create_session_factory(engine)

    t0 = datetime(2026, 12, 21, 9, 0, tzinfo=timezone.utc)
    t_customer = t0 + timedelta(minutes=5)
    t_last_agent = t0 + timedelta(minutes=10)

    with session_factory() as session:
        upsert_shipment_from_ndr(session, _make_ndr(10), tenant_api_key="t-key")
        conv = create_conversation(session, "POLLAWB010", channel="web_chat", language="en")
        conv.started_at = t0
        m1 = add_message(session, conv.id, "agent", "Initial opener")
        m1.created_at = t0
        m2 = add_message(session, conv.id, "customer", "Wait please")
        m2.created_at = t_customer
        m3 = add_message(session, conv.id, "agent", "Which day works for delivery?")
        m3.created_at = t_last_agent
        conv.last_message_at = t_last_agent
        session.commit()

        # At t0 + 35m: only 25m elapsed since last agent message (10m) -> do NOT remind yet
        res_early = sweep_no_reply_reminders(
            session,
            now_utc=t0 + timedelta(minutes=35),
            reminder_after_minutes=30,
            escalate_after_minutes=60,
            tenant_api_key="t-key",
        )
        assert res_early == {"reminded": 0, "escalated": 0}

        # At t0 + 40m: exactly 30m elapsed since last agent message -> send 1 reminder
        res_rem = sweep_no_reply_reminders(
            session,
            now_utc=t0 + timedelta(minutes=40),
            reminder_after_minutes=30,
            escalate_after_minutes=60,
            tenant_api_key="t-key",
        )
        assert res_rem == {"reminded": 1, "escalated": 0}

        # At t0 + 75m: 65m since last agent message, only 35m since reminder (t0+40m) -> NO escalation yet!
        res_mid = sweep_no_reply_reminders(
            session,
            now_utc=t0 + timedelta(minutes=75),
            reminder_after_minutes=30,
            escalate_after_minutes=60,
            tenant_api_key="t-key",
        )
        assert res_mid == {"reminded": 0, "escalated": 0}

        # At t0 + 100m: 60m since reminder -> escalate to ops with 0 extra messages
        msg_count_before = session.query(Message).filter(Message.conversation_id == conv.id).count()
        res_esc = sweep_no_reply_reminders(
            session,
            now_utc=t0 + timedelta(minutes=100),
            reminder_after_minutes=30,
            escalate_after_minutes=60,
            tenant_api_key="t-key",
        )
        assert res_esc == {"reminded": 0, "escalated": 1}

        session.refresh(conv)
        ship = session.get(Shipment, "POLLAWB010")
        assert conv.state == "escalated_ops"
        assert ship is not None and ship.status == "escalated_ops"
        assert ship.outcome_action == "no_reply"
        msg_count_after = session.query(Message).filter(Message.conversation_id == conv.id).count()
        assert msg_count_after == msg_count_before


def test_sweep_skips_resolution_timestamp_even_with_stale_state(tmp_path):
    engine = create_db_engine(f"sqlite:///{tmp_path / 'resolved.db'}")
    init_db(engine)
    t0 = datetime(2026, 12, 21, 9, tzinfo=timezone.utc)
    try:
        with create_session_factory(engine)() as s:
            for idx, state, stamp, reminded in (
                (41, "resolved", None, False),
                (42, "awaiting_info", t0, False),
                (43, "awaiting_info", t0, True),
            ):
                ship = upsert_shipment_from_ndr(s, _make_ndr(idx), tenant_api_key="t-key")
                c = create_conversation(s, ship.awb, channel="web_chat")
                msg = add_message(s, c.id, "agent", "Already handled")
                msg.created_at = t0
                c.state, c.resolved_at, c.reminder_sent = state, stamp, reminded
                s.commit()
            assert sweep_no_reply_reminders(s, t0 + timedelta(days=1), tenant_api_key="t-key") == {
                "reminded": 0, "escalated": 0
            }
            assert s.query(Message).count() == 3
    finally:
        engine.dispose()


def test_sweep_skips_takeover_opted_out_and_customer_last_message(tmp_path) -> None:
    db_url = f"sqlite:///{tmp_path / 'sweep_guards.db'}"
    engine = create_db_engine(db_url)
    init_db(engine)
    session_factory = create_session_factory(engine)

    t0 = datetime(2026, 12, 21, 9, 0, tzinfo=timezone.utc)
    with session_factory() as session:
        # 1. Human takeover conversation
        upsert_shipment_from_ndr(session, _make_ndr(20), tenant_api_key="t-key")
        c_takeover = create_conversation(session, "POLLAWB020", channel="web_chat", language="en")
        c_takeover.human_takeover = True
        c_takeover.state = "human_takeover"
        m_take = add_message(session, c_takeover.id, "agent", "Opener")
        m_take.created_at = t0

        # 2. Last message from customer (not awaiting customer reply)
        upsert_shipment_from_ndr(session, _make_ndr(21), tenant_api_key="t-key")
        c_cust = create_conversation(session, "POLLAWB021", channel="web_chat", language="en")
        m_c1 = add_message(session, c_cust.id, "agent", "Opener")
        m_c1.created_at = t0
        m_c2 = add_message(session, c_cust.id, "customer", "Hello?")
        m_c2.created_at = t0 + timedelta(minutes=1)

        # 3. Durable phone opt-out
        upsert_shipment_from_ndr(session, _make_ndr(22, phone="+919911112222"), tenant_api_key="t-key")
        c_opt = create_conversation(session, "POLLAWB022", channel="web_chat", language="en")
        m_opt = add_message(session, c_opt.id, "agent", "Opener")
        m_opt.created_at = t0
        record_phone_opt_out(session, "+919911112222", tenant_api_key="t-key")
        session.commit()

        stats = sweep_no_reply_reminders(
            session,
            now_utc=t0 + timedelta(minutes=120),
            reminder_after_minutes=30,
            escalate_after_minutes=60,
            tenant_api_key="t-key",
        )
        assert stats == {"reminded": 0, "escalated": 0}
        assert session.query(TimelineEvent).filter(TimelineEvent.event_type == "reminder_sent").count() == 0


def test_sweep_excludes_eval_and_other_tenant_conversations(tmp_path) -> None:
    db_url = f"sqlite:///{tmp_path / 'sweep_isolation.db'}"
    engine = create_db_engine(db_url)
    init_db(engine)
    session_factory = create_session_factory(engine)

    t0 = datetime(2026, 12, 21, 9, 0, tzinfo=timezone.utc)
    with session_factory() as session:
        # 1. Active tenant web_chat (eligible)
        upsert_shipment_from_ndr(session, _make_ndr(30), tenant_api_key="tenant-alpha")
        c_web = create_conversation(session, "POLLAWB030", channel="web_chat", language="en")
        add_message(session, c_web.id, "agent", "Opener web").created_at = t0

        # 2. Active tenant eval conversation (must NEVER be swept)
        upsert_shipment_from_ndr(session, _make_ndr(31), tenant_api_key="tenant-alpha")
        c_eval = create_conversation(
            session,
            "POLLAWB031",
            channel="eval",
            language="en",
            eval_tms_api_key="tenant-alpha",
        )
        add_message(session, c_eval.id, "agent", "Opener eval").created_at = t0

        # 3. Other tenant web_chat (must NEVER be swept by tenant-alpha)
        upsert_shipment_from_ndr(session, _make_ndr(32), tenant_api_key="tenant-beta")
        c_other = create_conversation(session, "POLLAWB032", channel="web_chat", language="en")
        add_message(session, c_other.id, "agent", "Opener beta").created_at = t0
        session.commit()

        s1 = sweep_no_reply_reminders(
            session,
            now_utc=t0 + timedelta(minutes=35),
            reminder_after_minutes=30,
            escalate_after_minutes=60,
            tenant_api_key="tenant-alpha",
        )
        assert s1 == {"reminded": 1, "escalated": 0}

        s2 = sweep_no_reply_reminders(
            session,
            now_utc=t0 + timedelta(minutes=100),
            reminder_after_minutes=30,
            escalate_after_minutes=60,
            tenant_api_key="tenant-alpha",
        )
        assert s2 == {"reminded": 0, "escalated": 1}

        for conv in (c_web, c_eval, c_other):
            session.refresh(conv)
        assert c_web.reminder_sent is True and c_web.state == "escalated_ops"
        assert c_eval.reminder_sent is False and c_eval.state == "opened"
        assert c_other.reminder_sent is False and c_other.state == "opened"


def test_sweep_customer_reply_invalidates_prior_reminder_and_prevents_premature_escalation(
    tmp_path,
) -> None:
    db_url = f"sqlite:///{tmp_path / 'sweep_replied.db'}"
    engine = create_db_engine(db_url)
    init_db(engine)
    session_factory = create_session_factory(engine)

    t0 = datetime(2026, 12, 21, 9, 0, tzinfo=timezone.utc)
    with session_factory() as session:
        upsert_shipment_from_ndr(session, _make_ndr(40), tenant_api_key="tenant-alpha")
        conv = create_conversation(session, "POLLAWB040", channel="web_chat", language="en")
        add_message(session, conv.id, "agent", "Opener").created_at = t0
        session.commit()

        # T+35m -> 1st reminder sent
        r1 = sweep_no_reply_reminders(
            session,
            now_utc=t0 + timedelta(minutes=35),
            reminder_after_minutes=30,
            escalate_after_minutes=60,
            tenant_api_key="tenant-alpha",
        )
        assert r1 == {"reminded": 1, "escalated": 0}

        # Customer responds at T+95m (60m after reminder) and agent replies at T+95m
        m_cust = add_message(session, conv.id, "customer", "Can we do tomorrow?")
        m_cust.created_at = t0 + timedelta(minutes=95)
        m_agent = add_message(session, conv.id, "agent", "Please choose morning, afternoon, or evening.")
        m_agent.created_at = t0 + timedelta(minutes=95)
        conv.last_message_at = t0 + timedelta(minutes=95)
        session.commit()

        # T+96m (1 min after fresh agent reply, 61 min after historical reminder!):
        # MUST NOT escalate prematurely and MUST NOT send a second reminder!
        r2 = sweep_no_reply_reminders(
            session,
            now_utc=t0 + timedelta(minutes=96),
            reminder_after_minutes=30,
            escalate_after_minutes=60,
            tenant_api_key="tenant-alpha",
        )
        assert r2 == {"reminded": 0, "escalated": 0}
        session.refresh(conv)
        assert conv.state != "escalated_ops"
        assert conv.reminder_sent is True

        # T+130m (35 min after fresh agent reply): still no 2nd reminder, no escalation
        r3 = sweep_no_reply_reminders(
            session,
            now_utc=t0 + timedelta(minutes=130),
            reminder_after_minutes=30,
            escalate_after_minutes=60,
            tenant_api_key="tenant-alpha",
        )
        assert r3 == {"reminded": 0, "escalated": 0}
        assert session.query(TimelineEvent).filter(TimelineEvent.event_type == "reminder_sent").count() == 1

        # T+155m (full 60 min silence after fresh agent reply): escalates without 2nd reminder
        r4 = sweep_no_reply_reminders(
            session,
            now_utc=t0 + timedelta(minutes=155),
            reminder_after_minutes=30,
            escalate_after_minutes=60,
            tenant_api_key="tenant-alpha",
        )
        assert r4 == {"reminded": 0, "escalated": 1}
        session.refresh(conv)
        assert conv.state == "escalated_ops"
        assert session.query(TimelineEvent).filter(TimelineEvent.event_type == "reminder_sent").count() == 1
