"""Offline tests of staged polling, backlog recovery and server-side queue pages."""

import asyncio
from dataclasses import replace
from datetime import datetime, timezone
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient
import httpx
import pytest
from sqlalchemy import event

from app import config, poller
from app.db import create_db_engine, create_session_factory, init_db
from app.ledger import compute_api_key_fingerprint
from app.main import app
from app.tms_client import TMSClient
from app.models import Conversation, DeliveryAttempt, Message, Shipment, TimelineEvent
from app.state_store import (
    add_message, create_conversation, record_phone_opt_out, upsert_shipment_from_ndr,
)

KEY = "offline-queue"
TENANT = compute_api_key_fingerprint(KEY)
AUTH = ("ops", "offline-only")


def ndr(i, attempt=1):
    return {
        "awb": f"A{i:03d}", "ndr_id": f"ndr-{i}-{attempt}", "attempt_no": attempt,
        "attempted_at": f"2026-12-01T00:{i:02d}:00Z", "reason_code": "COD_NOT_READY",
        "brand": "Acme" if i % 2 else "Other",
        "customer": {"phone": f"+91 90000-{i:05d}", "name": f"Person {i}"},
    }


@pytest.fixture
def factory(tmp_path):
    engine = create_db_engine(f"sqlite:///{tmp_path / 'recovery.db'}")
    init_db(engine)
    try:
        yield create_session_factory(engine)
    finally:
        engine.dispose()


def test_bounded_cursor_advances_and_wraps_per_tenant(factory):
    seen = {KEY: [], "second": []}

    def feed(request):
        key = request.headers["authorization"].split()[-1]
        page = int(request.url.params["page"])
        seen[key].append(page)
        return httpx.Response(200, json={
            "data": [ndr(page if key == KEY else page + 10)],
            "next_page": page + 1 if page < 5 else None,
        })

    async def run():
        async with TMSClient(api_key=KEY, session_factory=factory,
                             transport=httpx.MockTransport(feed)) as client:
            results = []
            for key in (KEY, "second", KEY, KEY, "second", KEY):
                results.append(await poller.poll_open_ndrs(factory, client, key, max_pages=2))
            assert seen[KEY] == [1, 2, 3, 4, 5, 1, 2], seen
            assert seen["second"] == [1, 2, 3, 4]
            assert [(r["start_page"], r["next_page"]) for r in results] == [
                (1, 3), (1, 3), (3, 5), (5, None), (3, 5), (1, 3),
            ]
            with factory() as db:
                assert {row.awb for row in db.query(Shipment).filter_by(tenant_fingerprint=TENANT)} == {
                    ndr(i)["awb"] for i in range(1, 6)
                }
            assert await client.list_ndr_pages("open", 50, 1, KEY, start_page=4) == [ndr(4)]

    asyncio.run(run())


def test_ingestion_and_oldest_first_batches(factory):
    tms = AsyncMock()
    tms.list_ndr_pages.return_value = [ndr(i) for i in reversed(range(10))]
    stats = asyncio.run(poller.ingest_ndr_pages(factory, tms, KEY, 2))
    assert stats == {"fetched": 10, "ingested": 10}
    tms.list_ndr_pages.assert_awaited_once_with(status="open", per_page=50, max_pages=2, api_key=KEY)
    with factory() as db:
        assert db.query(DeliveryAttempt).count() == 10
        assert db.query(Conversation).count() == db.query(Message).count() == 0
        for remaining, size in [(10, 4), (6, 4), (2, 2), (0, 0)]:
            result = poller.initiate_eligible_outreach(db, TENANT, batch_size=4)
            assert result == {"eligible_found": remaining, "conversations_started": size,
                              "skipped_opted_out": 0}
            contacted = 10 - remaining + size
            order = (db.query(Conversation.awb).join(Message, Message.conversation_id == Conversation.id)
                     .order_by(Message.id).all())
            assert [awb for awb, in order] == [f"A{i:03d}" for i in range(contacted)]
            assert db.query(DeliveryAttempt).filter_by(status="in_progress").count() == contacted


def test_empty_fetch_recovers_backlog_and_configuration(factory, monkeypatch):
    monkeypatch.delenv("OUTREACH_BATCH_SIZE", raising=False)
    monkeypatch.setattr(config, "load_dotenv", lambda: None)
    assert config.load_settings().outreach_batch_size == 25
    monkeypatch.setenv("OUTREACH_BATCH_SIZE", "1")
    monkeypatch.setattr(config, "settings", config.load_settings())
    tms = AsyncMock()
    tms.list_ndr_pages.side_effect = [[ndr(2), ndr(1)], [], []]
    for expected in (1, 1, 0):
        stats = asyncio.run(poller.poll_open_ndrs(factory, tms, KEY, max_pages=1))
        assert stats["conversations_started"] == expected
    assert all(call.kwargs["max_pages"] == 1 for call in tms.list_ndr_pages.await_args_list)


def test_closed_thread_dedup_and_reopening(factory):
    tms = AsyncMock()
    tms.list_ndr_pages.side_effect = [[ndr(1)], [ndr(1)], [ndr(1, 2), ndr(1, 2)], [ndr(1)]]
    assert asyncio.run(poller.poll_open_ndrs(factory, tms, KEY))["conversations_started"] == 1
    with factory() as db:
        db.query(Conversation).one().state = "resolved"
        # Even a stale open flag must not restart outreach for this attempt.
        db.query(DeliveryAttempt).one().status = "open"
        db.get(Shipment, "A001").status = "open"
        db.commit()
    for expected in (0, 1, 0):
        assert asyncio.run(poller.poll_open_ndrs(factory, tms, KEY))["conversations_started"] == expected
    with factory() as db:
        assert sorted(c.attempt_no for c in db.query(Conversation)) == [1, 2]
        assert db.query(DeliveryAttempt).count() == db.query(Message).count() == 2


def test_suppressed_phones_do_not_consume_batch_or_leak_tenants(factory):
    with factory() as db:
        record_phone_opt_out(db, "9000000001", tenant_api_key=KEY)
        record_phone_opt_out(db, "9000000003", tenant_api_key="foreign")
        for i in range(1, 4):
            upsert_shipment_from_ndr(db, ndr(i), tenant_api_key=KEY)
        record_phone_opt_out(db, "9000000002", tenant_api_key=KEY)
        upsert_shipment_from_ndr(db, ndr(0), tenant_api_key="foreign")
        assert poller.initiate_eligible_outreach(db, TENANT, 1) == {
            "conversations_started": 1, "eligible_found": 1, "skipped_opted_out": 2,
        }
        assert db.query(Conversation).one().awb == "A003"
        result = poller.initiate_eligible_outreach(db, TENANT, 1)
        assert result["conversations_started"] == 0 and result["skipped_opted_out"] == 2


def test_opener_failure_is_recoverable(factory, monkeypatch):
    with factory() as db:
        upsert_shipment_from_ndr(db, ndr(1), tenant_api_key=KEY)
        with monkeypatch.context() as patch:
            def fail(*args):
                raise RuntimeError("offline failure")
            patch.setattr(poller, "add_message", fail)
            with pytest.raises(RuntimeError, match="offline failure"):
                poller.initiate_eligible_outreach(db, TENANT)
        assert db.query(Conversation).count() == 0
        assert db.query(TimelineEvent).filter_by(event_type="conversation_started").count() == 0
        assert db.query(DeliveryAttempt).one().status == db.query(Shipment).one().status == "open"
        assert poller.initiate_eligible_outreach(db, TENANT)["conversations_started"] == 1


@pytest.fixture
def client(factory, monkeypatch):
    cfg = replace(config.settings, tms_api_key=KEY, ops_username=AUTH[0], ops_password=AUTH[1],
                  enable_poller=False)
    monkeypatch.setattr(app.state, "session_factory", factory, raising=False)
    monkeypatch.setattr(app.state, "settings_override", cfg, raising=False)
    monkeypatch.setattr("app.main.init_db", lambda: None)
    with TestClient(app) as http:
        yield http


def test_server_pages_are_filtered_stable_and_browsable(client, factory):
    ids = []
    with factory() as db:
        for i in range(9):
            upsert_shipment_from_ndr(db, ndr(i), tenant_api_key="foreign" if i == 8 else KEY)
            conv = create_conversation(db, f"A{i:03d}", channel="eval" if i == 7 else "web_chat")
            if i < 7:
                ids.append(conv.id)
            add_message(db, conv.id, "human_ops", "Manual reply")
            add_message(db, conv.id, "customer", "Latest")
            conv.last_message_at = datetime(2026, 12, 1, tzinfo=timezone.utc)
            db.commit()
        engine = db.get_bind()
    expected = sorted(ids, reverse=True)
    url = "/api/ops/conversations"
    statements = []
    def count_query(*args):
        statements.append(args[2])
    event.listen(engine, "before_cursor_execute", count_query)
    try:
        seen = []
        for offset in (0, 2, 4, 6, 8):
            statements.clear()
            response = client.get(url, params={"limit": 2, "offset": offset, "bucket": "action"}, auth=AUTH)
            assert response.status_code == 200 and len(statements) == 2
            page = response.json()
            assert (page["total"], page["limit"], page["offset"]) == (7, 2, offset)
            assert page["has_more"] is (offset < 6)
            rows = page["conversations"]
            assert [row["id"] for row in rows] == expected[offset:offset + 2]
            for row in rows:
                assert row["latest_message"]["text"] == "Latest"
                assert row["resolution_source"] == "human_ops"
                seen.append(row["id"])
        assert seen == expected
    finally:
        event.remove(engine, "before_cursor_execute", count_query)
    filters = {"brand": "Acme", "q": "Person", "language": "en", "reason_code": "COD_NOT_READY",
               "status": "in_progress", "bucket": "all"}
    page = client.get(url, params=filters, auth=AUTH).json()
    assert (page["total"], page["limit"], page["offset"], page["has_more"]) == (3, 50, 0, False)
    assert client.get(url + "?bucket=closed", auth=AUTH).json()["total"] == 0
    assert client.get(url + "?limit=201", auth=AUTH).status_code == 422


def test_pagination_controls_and_assets(client):
    html = client.get("/", auth=AUTH)
    js = client.get("/static/js/ops.js")
    assert html.status_code == js.status_code == 200
    assert html.text.index("queue-table-body") < html.text.index("queue-range") < html.text.index("detail-empty")
    for control in ("queue-range", "queue-page-size", "queue-prev", "queue-next"):
        assert control in html.text and control in js.text
    for size in (20, 50, 100):
        assert f'value="{size}"' in html.text
    assert "Showing 0 of 0" in html.text and "data.has_more" in js.text
    assert 'params.set("limit"' in js.text and 'params.set("offset"' in js.text
