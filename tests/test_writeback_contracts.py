"""Offline semantic write checks against the real agent, client, and database."""

import asyncio
from datetime import datetime
import json
from zoneinfo import ZoneInfo

import httpx
import pytest

from app import reply_templates
from app.agent import handle_customer_message
from app.db import create_db_engine, create_session_factory, init_db
from app.ledger import WritebackEntry
from app.models import Conversation, TimelineEvent
from app.state_store import create_conversation, is_phone_opted_out, upsert_shipment_from_ndr
from app.tms_client import TMSClient
from app.tms_contracts import verify_write_outcome

NOW = datetime(2026, 12, 21, 10, tzinfo=ZoneInfo("Asia/Kolkata"))
NDR = {"awb": "A1", "ndr_id": "N1", "attempt_no": 1, "payment_mode": "COD",
       "reason_code": "COD_NOT_READY", "customer": {"phone": "9000000001"}}
ATTEMPT = {"date": "2026-12-22", "slot": "morning"}
ADDRESS = {"line1": "Unit 2", "landmark": "Library", "city": "Mumbai", "pincode": "400013"}

# Captured 2026-12-23. Substitute the fixture AWB and one inert URL for
# the sensitive link in all three positions, including timeline.detail.
LINK = "https://pay.example.invalid/synthetic"
PREPAID_POST = {
    "awb": "A1", "status": "NDR", "next_attempt": None,
    "address": {"line1": "[redacted]", "city": "[redacted]", "pincode": "[redacted]"},
    "payment_mode": "PREPAID_PENDING", "payment_link": LINK, "opted_out": False,
}
PREPAID_GET = {
    **PREPAID_POST, "brand": "Wakefit", "cod_amount": 399,
    "timeline": [
        {"at": "2026-12-23T16:58:17.838Z", "event": "DELIVERY_FAILED", "detail": "COD_NOT_READY"},
        {"at": "2026-12-23T16:58:18.113Z", "event": "PAYMENT_LINK_SENT", "detail": LINK},
    ],
}


@pytest.fixture
def store(tmp_path):
    engine = create_db_engine(f"sqlite:///{tmp_path / 'contracts.db'}")
    init_db(engine)
    factory = create_session_factory(engine)
    try:
        with factory() as db:
            shipment = upsert_shipment_from_ndr(db, NDR, tenant_api_key="fixture")
            conv = create_conversation(db, "A1", channel="eval", eval_tms_api_key="fixture")
            yield factory, db, shipment, conv
    finally:
        engine.dispose()


def exercise(store, action, post, snapshot=None, duplicate=False):
    factory, db, shipment, conv = store
    pending = {"action": action}
    if action == "reattempt":
        pending.update(date_str=ATTEMPT["date"], slot=ATTEMPT["slot"])
    if action == "address_update":
        pending.update(ADDRESS)
    conv.state = "awaiting_confirmation"
    conv.pending_action_json = json.dumps(pending)
    db.commit()
    calls = []

    def handler(request):
        assert request.headers["Authorization"] == "Bearer fixture"
        if request.url.path.startswith("/v1/pincodes/"):
            return httpx.Response(200, json={"valid": True, "serviceable": True})
        calls.append(request)
        if request.method == "GET":
            assert request.url.path == "/v1/shipments/A1"
            assert snapshot is not None
            return snapshot
        assert request.method == "POST"
        if action == "prepaid":
            assert request.url.path == "/v1/shipments/A1/payment-mode"
            assert json.loads(request.content) == {"mode": "prepaid"}
        if post is None:
            raise httpx.ReadTimeout("dropped", request=request)
        return post

    async def run():
        async with TMSClient(base_url="https://tms.example", api_key="other",
                             session_factory=factory, transport=httpx.MockTransport(handler)) as client:
            replies = await handle_customer_message(
                db, client, None, conv.id, "STOP" if action == "opt_out" else "Yes", now_ist=NOW
            )
            if duplicate:
                assert await handle_customer_message(db, client, None, conv.id, "Yes", now_ist=NOW)
                assert await client.switch_to_prepaid("A1", api_key="fixture", ndr_id="N1") == post.json()
            return replies

    replies = asyncio.run(run())
    db.expire_all()
    row = db.query(WritebackEntry).one()
    assert calls[0].headers["Idempotency-Key"] == row.idempotency_key
    assert row.attempts == 1
    if row.status == "succeeded" and action != "opt_out":
        assert conv.eval_tms_api_key.startswith("enc:v1:")
    else:
        assert conv.eval_tms_api_key is None
    if row.status == "ambiguous":
        assert conv.pending_action_json == json.dumps(pending)
        assert conv.state == shipment.status == "escalated_ops"
        assert shipment.outcome_action is None and conv.resolved_at is None
        assert replies == [reply_templates.escalated_ops("en")]
        event = db.query(TimelineEvent).filter_by(event_type="tms_writeback_failed").one()
        assert json.loads(event.metadata_json) == {"action": action}
        assert not db.query(TimelineEvent).filter_by(event_type="tms_writeback_succeeded").count()
    else:
        assert row.status == "succeeded"
        assert conv.pending_action_json is None and conv.resolved_at
        assert shipment.outcome_action == action
        assert conv.state == ("opted_out" if action == "opt_out" else "resolved")
    return row, [req.method for req in calls]


@pytest.mark.parametrize("raw", [b"", b"<html>bad gateway</html>", b"{", b"[]", b"null", b"true",
                                 b'{"ok":true}', b'{"awb":"B2","mode":"prepaid"}'])
def test_inconclusive_200_never_rescues(store, raw):
    row, methods = exercise(store, "prepaid", httpx.Response(200, content=raw),
                            httpx.Response(200, json={"awb": "B2", "mode": "prepaid"}))
    assert methods == ["POST", "GET"] and row.status == "ambiguous"
    assert store[2].payment_mode == "COD"


@pytest.mark.parametrize("lost", [True, False])
def test_reconcile_once_without_duplicate_write(store, lost):
    snapshot = {"awb": "A1", "next_attempt": ATTEMPT}
    row, methods = exercise(store, "reattempt", None if lost else httpx.Response(200, json={"ok": True}),
                            httpx.Response(200, json=snapshot))
    assert methods == ["POST", "GET"]
    assert row.status == "succeeded" and json.loads(row.response_body_json) == snapshot
    assert store[2].status == "rescued"


def test_snapshot_failure_is_ambiguous(store):
    row, methods = exercise(store, "rto", httpx.Response(200, json={}), httpx.Response(404))
    assert row.status == "ambiguous" and methods == ["POST", "GET"]


def test_dropped_write_and_malformed_snapshot_never_resolve(store):
    row, methods = exercise(store, "reattempt", None, httpx.Response(200, text="not JSON"))
    assert row.status == "ambiguous" and methods == ["POST", "GET"]


def test_rto_projection_requires_confirmed_state(store):
    row, methods = exercise(store, "rto", httpx.Response(200, json={"status": "RTO_INITIATED"}))
    assert row.status == "succeeded" and methods == ["POST"]
    assert store[2].status == "rto_confirmed"


def test_prepaid_duplicate_and_reopen_preserve_history(store):
    _, db, shipment, conv = store
    row, methods = exercise(store, "prepaid", httpx.Response(200, json={"mode": "PREPAID"}),
                            duplicate=True)
    assert methods == ["POST"] and shipment.payment_mode == "PREPAID"
    assert shipment.status == "rescued" and shipment.outcome_action == "prepaid"
    before = {event.id for event in db.query(TimelineEvent)}
    reopened = upsert_shipment_from_ndr(db, dict(NDR, attempt_no=2, ndr_id="N2"), tenant_api_key="fixture")
    assert reopened.status == "open" and reopened.outcome_action is None
    assert db.get(Conversation, conv.id).state == "resolved"
    assert db.query(WritebackEntry).one().id == row.id
    assert before and before <= {event.id for event in db.query(TimelineEvent)}


@pytest.mark.parametrize("direct", [True, False])
def test_live_payment_link_evidence_projects_switch_once(store, direct):
    post = httpx.Response(200, json=PREPAID_POST) if direct else None
    row, methods = exercise(store, "prepaid", post, httpx.Response(200, json=PREPAID_GET),
                            duplicate=direct)
    assert methods == (["POST"] if direct else ["POST", "GET"])
    assert row.status == "succeeded"
    assert store[2].payment_mode == "PREPAID" and store[2].status == "rescued"
    assert store[3].state == "resolved"


@pytest.mark.parametrize("change", [
    {"payment_mode": "COD"}, {"mode": "COD"}, {"payment_mode": None},
    {"payment_link": ""}, {"payment_link": None}, {"payment_link": "not a URL"},
    {"payment_link": "http://pay.example.invalid/link"}, {"awb": "B2"},
    {"awb": None}, {"opted_out": True}, {"status": "failed"}, {"ok": False},
])
def test_unverified_pending_switch_never_rescues(store, change):
    row, methods = exercise(store, "prepaid", httpx.Response(200, json={**PREPAID_POST, **change}),
                            httpx.Response(200, json={**PREPAID_GET, **change}))
    assert methods == ["POST", "GET"] and row.status == "ambiguous"
    assert store[2].payment_mode == "COD"


@pytest.mark.parametrize("body", [
    PREPAID_POST, dict(PREPAID_GET, timeline=[]), dict(PREPAID_GET, timeline=[None]),
    dict(PREPAID_GET, timeline=[{"event": "PAYMENT_LINK_SENT", "detail": "different"}]),
    dict(PREPAID_GET, timeline=[*PREPAID_GET["timeline"], {"event": "PAYMENT_LINK_FAILED"}]),
    dict(PREPAID_GET, payment_mode="COD"), {"payment_mode": "PREPAID_PENDING"},
    {"payment_link": LINK}, {"timeline": PREPAID_GET["timeline"]},
])
def test_malformed_prepaid_post_needs_corroborated_snapshot(store, body):
    row, methods = exercise(store, "prepaid", httpx.Response(200, text="<html>"),
                            httpx.Response(200, json=body))
    assert methods == ["POST", "GET"] and row.status == "ambiguous"
    assert store[2].payment_mode == "COD"


def test_verified_address_projection(store):
    row, methods = exercise(store, "address_update", httpx.Response(200, json={
        "address": {"pincode": 400013, "line1": " UNIT   2 "},
    }))
    assert methods == ["POST"] and row.status == "succeeded"
    shipment = store[2]
    assert shipment.status == "rescued" and shipment.address_corrected
    assert {key: getattr(shipment, "address_" + key) for key in ADDRESS} == ADDRESS


@pytest.mark.parametrize("body", [{"opted_out": "true"}, {"opted_out": 1}, {}, {"opted_out": True}])
def test_stop_requires_boolean_and_always_suppresses_locally(store, body):
    _, db, shipment, conv = store
    row, methods = exercise(store, "opt_out", httpx.Response(200, json=body),
                            httpx.Response(200, json={"status": "opted_out", **body}))
    if body.get("opted_out") is True:
        assert row.status == "succeeded" and methods == ["POST"]
        assert shipment.status == "opted_out"
    else:
        assert row.status == "ambiguous" and methods == ["POST", "GET"]
    assert conv.opted_out and is_phone_opted_out(db, shipment.customer_phone, tenant_api_key="fixture")
    assert not is_phone_opted_out(db, shipment.customer_phone, tenant_api_key="other")


@pytest.mark.parametrize("intent,payload,event", [
    ("reattempt", ATTEMPT, {"event": "reattempt_scheduled", "data": ATTEMPT}),
    ("address", ADDRESS, {"event": "address_updated", "details": ADDRESS}),
    ("payment_mode", {}, {"event": "payment_mode", "mode": "prepaid"}),
    ("rto", {}, {"event": "rto_initiated"}),
    ("opt_out", {}, {"event": "opt_out", "opted_out": True}),
])
def test_timeline_evidence(intent, payload, event):
    assert verify_write_outcome(intent, "A1", payload, {"timeline": [event]})
    assert not verify_write_outcome(intent, "A1", payload, {"timeline": [dict(event, awb="B2")]})
    assert not verify_write_outcome(intent, "A1", payload, {"timeline": [dict(event, status="failed")]})
    assert not verify_write_outcome(intent, "A1", payload, {"ok": True})


def test_mismatched_fields_cannot_be_rescued_by_stale_history():
    assert not verify_write_outcome("reattempt", "A1", ATTEMPT, {
        "next_attempt": dict(ATTEMPT, slot="evening"), "timeline": [{"event": "reattempt", **ATTEMPT}],
    })
    assert not verify_write_outcome("address", "A1", ADDRESS, dict(ADDRESS, line1="Unit 3"))
    assert not verify_write_outcome("address", "A1", ADDRESS, dict(ADDRESS, pincode="40001"))
    assert not verify_write_outcome("prepaid", "A1", {}, {"mode": "COD", "timeline": [{"event": "prepaid"}]})
    assert not verify_write_outcome("rto", "A1", {}, {"rto": 1})
