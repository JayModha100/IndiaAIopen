"""Offline tests for Bonus #3 Outbound Voice Call Fallback (IVR, poller queue, API, UI)."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient
import httpx

import app.agent as agent_module
from app.config import settings
from app.db import create_db_engine, create_session_factory, init_db
from app.main import app
from app.models import Conversation, Shipment, TimelineEvent
from app.poller import sweep_no_reply_reminders
from app.state_store import (
    add_message,
    create_conversation,
    is_phone_opted_out,
    record_phone_opt_out,
    upsert_shipment_from_ndr,
)
from app.tms_client import TMSClient
from app.voice_fallback import reset_voice_sessions


def _ndr_payload(
    awb: str = "VOICEAWB001",
    *,
    reason_code: str = "CUSTOMER_NOT_REACHABLE",
    brand: str = "Bewakoof",
    phone: str = "+919876543210",
    language: str = "en",
) -> dict:
    return {
        "awb": awb,
        "ndr_id": f"ndr-{awb}",
        "brand": brand,
        "reason_code": reason_code,
        "attempt_no": 1,
        "attempted_at": "2026-12-26T07:00:00Z",
        "payment_mode": "COD",
        "cod_amount": 799,
        "customer": {
            "name": "Ravi Kumar",
            "phone": phone,
            "preferred_language": language,
        },
        "address": {
            "line1": "Flat 302, Shanti Apartments",
            "landmark": "Near SBI ATM",
            "city": "Bengaluru",
            "pincode": "560038",
        },
    }


def _configure_app(tmp_path, monkeypatch, handler):
    reset_voice_sessions()
    engine = create_db_engine(f"sqlite:///{tmp_path / 'voice.db'}")
    init_db(engine)
    session_factory = create_session_factory(engine)
    tms_client = TMSClient(
        api_key="tenant-voice-key",
        session_factory=session_factory,
        transport=httpx.MockTransport(handler),
    )
    test_settings = replace(
        settings,
        tms_api_key="tenant-voice-key",
        llm_api_key="",
        enable_eval_hooks=True,
        enable_poller=False,
        ops_username="ops",
        ops_password="ops-voice-password",
    )
    monkeypatch.setattr(agent_module, "settings", test_settings)
    app.state.session_factory = session_factory
    app.state.tms_client = tms_client
    app.state.llm_client = None
    app.state.settings_override = test_settings
    app.state.demo_rate_buckets = {}
    return session_factory


def _cleanup_app_state() -> None:
    reset_voice_sessions()
    for attr in (
        "session_factory",
        "tms_client",
        "owned_tms_client",
        "llm_client",
        "settings_override",
        "demo_rate_buckets",
    ):
        if hasattr(app.state, attr):
            delattr(app.state, attr)


def test_poller_queues_voice_call_once_for_non_responders_and_skips_opted_out_resolved(
    tmp_path,
):
    engine = create_db_engine(f"sqlite:///{tmp_path / 'poller_voice.db'}")
    init_db(engine)
    factory = create_session_factory(engine)
    t0 = datetime(2026, 12, 26, 8, 0, tzinfo=timezone.utc)

    with factory() as session:
        # 1. Non-responder eligible shipment
        upsert_shipment_from_ndr(
            session,
            _ndr_payload("VOICEQ001", phone="+919800000001"),
            tenant_api_key="tenant-voice-key",
        )
        c_open = create_conversation(session, "VOICEQ001", channel="web_chat", language="en")
        msg_open = add_message(session, c_open.id, "agent", "Opener")
        msg_open.created_at = t0
        c_open.last_message_at = t0

        # 2. Resolved shipment
        ship_res = upsert_shipment_from_ndr(
            session,
            _ndr_payload("VOICEQ002", phone="+919800000002"),
            tenant_api_key="tenant-voice-key",
        )
        c_res = create_conversation(session, "VOICEQ002", channel="web_chat", language="en")
        msg_res = add_message(session, c_res.id, "agent", "Opener")
        msg_res.created_at = t0
        c_res.last_message_at = t0
        c_res.state = "resolved"
        c_res.resolved_at = t0 + timedelta(minutes=5)
        ship_res.status = "rescued"

        # 3. Opted-out phone shipment
        upsert_shipment_from_ndr(
            session,
            _ndr_payload("VOICEQ003", phone="+919800000003"),
            tenant_api_key="tenant-voice-key",
        )
        c_opt = create_conversation(session, "VOICEQ003", channel="web_chat", language="en")
        msg_opt = add_message(session, c_opt.id, "agent", "Opener")
        msg_opt.created_at = t0
        c_opt.last_message_at = t0
        c_opt.opted_out = True
        c_opt.state = "opted_out"
        session.commit()

        # First sweep (+35m): sends reminder only, zero voice calls queued yet
        r1 = sweep_no_reply_reminders(
            session,
            now_utc=t0 + timedelta(minutes=35),
            reminder_after_minutes=30,
            escalate_after_minutes=60,
            tenant_api_key="tenant-voice-key",
        )
        assert r1 == {"reminded": 1, "escalated": 0}
        assert (
            session.query(TimelineEvent)
            .filter(TimelineEvent.event_type == "voice_call_queued")
            .count()
            == 0
        )

        # Second sweep (+100m): escalates non-responder and queues 1 voice call
        r2 = sweep_no_reply_reminders(
            session,
            now_utc=t0 + timedelta(minutes=100),
            reminder_after_minutes=30,
            escalate_after_minutes=60,
            tenant_api_key="tenant-voice-key",
        )
        assert r2 == {"reminded": 0, "escalated": 1}

        # Third sweep (+150m): never duplicates voice_call_queued
        r3 = sweep_no_reply_reminders(
            session,
            now_utc=t0 + timedelta(minutes=150),
            reminder_after_minutes=30,
            escalate_after_minutes=60,
            tenant_api_key="tenant-voice-key",
        )
        assert r3 == {"reminded": 0, "escalated": 0}

        queued = (
            session.query(TimelineEvent)
            .filter(TimelineEvent.event_type == "voice_call_queued")
            .all()
        )
        assert len(queued) == 1
        assert queued[0].conversation_id == c_open.id


def test_voice_start_multilingual_prompts_and_blocks_opted_out_and_resolved(
    tmp_path, monkeypatch
):
    def handler(request):
        return httpx.Response(200, json={"ok": True})

    try:
        factory = _configure_app(tmp_path, monkeypatch, handler)
        with factory() as session:
            cids = {}
            for lang, suffix in (("en", "EN"), ("hi", "HI"), ("ta", "TA")):
                awb = f"VOICELANG{suffix}"
                upsert_shipment_from_ndr(
                    session,
                    _ndr_payload(awb, phone=f"+91981111110{suffix[0]}", language=lang),
                    tenant_api_key="tenant-voice-key",
                )
                conv = create_conversation(session, awb, channel="web_chat", language=lang)
                cids[lang] = conv.id

            # Resolved conversation
            ship_res = upsert_shipment_from_ndr(
                session,
                _ndr_payload("VOICERES01", phone="+919811111199", language="en"),
                tenant_api_key="tenant-voice-key",
            )
            c_res = create_conversation(session, "VOICERES01", channel="web_chat", language="en")
            c_res.state = "resolved"
            ship_res.status = "rescued"
            session.commit()

            # Opted-out phone (via PhoneOptOut even if new AWB)
            upsert_shipment_from_ndr(
                session,
                _ndr_payload("VOICEOPT01", phone="+919822222299", language="en"),
                tenant_api_key="tenant-voice-key",
            )
            c_opt = create_conversation(session, "VOICEOPT01", channel="web_chat", language="en")
            record_phone_opt_out(session, "+919822222299", tenant_api_key="tenant-voice-key")

            res_id, opt_id = c_res.id, c_opt.id

        with TestClient(app) as client:
            for lang, expected_bcp in (("en", "en-IN"), ("hi", "hi-IN"), ("ta", "ta-IN")):
                resp = client.post(f"/api/chat/{cids[lang]}/voice/start")
                assert resp.status_code == 200
                body = resp.json()
                assert body["call_status"] == "in_progress"
                assert body["bcp47_lang"] == expected_bcp
                assert body["stage"] == "main"
                assert "Bewakoof" in body["spoken_text"]
                assert f"VOICELANG{lang.upper()}" in body["spoken_text"]
                assert "98111" not in body["spoken_text"]
                assert "Shanti Apartments" not in body["spoken_text"]
                assert [o["dtmf"] for o in body["menu_options"]] == ["1", "2", "3", "9"]

            # Resolved and opted-out blocked with 409
            assert client.post(f"/api/chat/{res_id}/voice/start").status_code == 409
            assert client.post(f"/api/chat/{opt_id}/voice/start").status_code == 409
    finally:
        _cleanup_app_state()


def test_voice_pending_text_cancel_and_stale_menu(tmp_path, monkeypatch):
    from scripts.eval_harness import offline_write_ack
    writes = []

    def handler(request):
        writes.append(request.url.path)
        return offline_write_ack(request)

    try:
        factory = _configure_app(tmp_path, monkeypatch, handler)
        with factory() as db:
            upsert_shipment_from_ndr(db, _ndr_payload(), tenant_api_key="tenant-voice-key")
            cid = create_conversation(db, "VOICEAWB001", channel="web_chat").id
        with TestClient(app) as client:
            base = f"/api/chat/{cid}"

            def post(path, **body):
                resp = client.post(base + path, json=body)
                assert resp.status_code == 200
                return resp.json()

            post("/messages", text="Cancel my order")
            pending = post("/voice/start")
            assert pending["stage"] == "confirm_pending"
            assert "cancel" in pending["spoken_text"].lower()
            main = post("/voice/input", dtmf="2")
            assert main["menu_options"][0]["label"] == "Reschedule delivery"
            with factory() as db:
                assert not db.get(Conversation, cid).pending_action_json
            post("/messages", text="Cancel my order")
            assert post("/voice/input", dtmf="1")["stage"] == "slot_menu"
            with factory() as db:
                assert not db.get(Conversation, cid).pending_action_json
            # Changing an action after the prompt must invalidate the old digit.
            post("/messages", text="Cancel my order")
            assert post("/voice/start")["stage"] == "confirm_pending"
            with factory() as db:
                conv = db.get(Conversation, cid)
                conv.pending_action_json = '{"action":"prepaid"}'
                db.commit()
            replacement = post("/voice/input", dtmf="1")
            assert "prepaid" in replacement["spoken_text"].lower()
            assert writes == []
    finally:
        _cleanup_app_state()


def test_voice_dtmf_1_3_1_books_single_reattempt_and_resolves(tmp_path, monkeypatch):
    import json
    writes = []
    booked = {}

    def handler(request):
        if request.method == "POST":
            writes.append((request.method, request.url.path))
            booked.update(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"awb": "VOICERE01", "status": "rescheduled"})
        if request.method == "GET" and request.url.path == "/v1/shipments/VOICERE01":
            return httpx.Response(
                200,
                json={
                    "awb": "VOICERE01",
                    "status": "rescheduled",
                    "next_attempt": {
                        "date": booked.get("date"),
                        "slot": booked.get("slot"),
                    },
                },
            )
        return httpx.Response(404, json={"error": "not found"})

    try:
        factory = _configure_app(tmp_path, monkeypatch, handler)
        with factory() as session:
            upsert_shipment_from_ndr(
                session,
                _ndr_payload("VOICERE01", phone="+919833333301", language="en"),
                tenant_api_key="tenant-voice-key",
            )
            conv = create_conversation(session, "VOICERE01", channel="web_chat", language="en")
            cid = conv.id

        with TestClient(app) as client:
            r0 = client.post(f"/api/chat/{cid}/voice/start")
            assert r0.status_code == 200

            # Press 1 -> Slot menu
            r1 = client.post(f"/api/chat/{cid}/voice/input", json={"dtmf": "1"})
            assert r1.status_code == 200
            assert r1.json()["stage"] == "slot_menu"
            assert len(writes) == 0

            # Press 3 -> Evening slot -> awaiting_confirmation (0 TMS writes yet)
            r2 = client.post(f"/api/chat/{cid}/voice/input", json={"dtmf": "3"})
            assert r2.status_code == 200
            assert r2.json()["stage"] == "confirming"
            assert r2.json()["state"] == "awaiting_confirmation"
            assert len(writes) == 0

            # Press 1 -> Confirm -> exactly 1 TMS reattempt write, conversation resolved
            r3 = client.post(f"/api/chat/{cid}/voice/input", json={"dtmf": "1"})
            assert r3.status_code == 200
            assert r3.json()["call_status"] == "completed"
            assert r3.json()["stage"] == "completed"
            assert r3.json()["state"] == "resolved"
            assert writes == [("POST", "/v1/shipments/VOICERE01/reattempt")]

        with factory() as session:
            conv_db = session.get(Conversation, cid)
            ship_db = session.get(Shipment, "VOICERE01")
            assert conv_db.state == "resolved"
            assert ship_db.status == "rescued"
            events = [
                e.event_type
                for e in session.query(TimelineEvent)
                .filter(TimelineEvent.conversation_id == cid)
                .order_by(TimelineEvent.id.asc())
                .all()
            ]
            assert "voice_call_started" in events
            assert events.count("voice_dtmf_received") == 3
            assert "voice_call_completed" in events
    finally:
        _cleanup_app_state()


def test_voice_dtmf_3_then_2_cancels_rto_with_zero_writes(tmp_path, monkeypatch):
    writes = []

    def handler(request):
        writes.append(request.url.path)
        return httpx.Response(200, json={"ok": True})

    try:
        factory = _configure_app(tmp_path, monkeypatch, handler)
        with factory() as session:
            upsert_shipment_from_ndr(
                session,
                _ndr_payload("VOICERTO01", phone="+919844444401", language="en"),
                tenant_api_key="tenant-voice-key",
            )
            conv = create_conversation(session, "VOICERTO01", channel="web_chat", language="en")
            cid = conv.id

        with TestClient(app) as client:
            assert client.post(f"/api/chat/{cid}/voice/start").status_code == 200
            r_rto = client.post(f"/api/chat/{cid}/voice/input", json={"dtmf": "3"})
            assert r_rto.status_code == 200
            assert r_rto.json()["stage"] == "confirming"
            assert r_rto.json()["state"] == "awaiting_confirmation"

            r_cancel = client.post(f"/api/chat/{cid}/voice/input", json={"dtmf": "2"})
            assert r_cancel.status_code == 200
            assert r_cancel.json()["call_status"] == "in_progress"
            assert r_cancel.json()["stage"] == "main"
            assert r_cancel.json()["state"] == "awaiting_info"
            assert writes == []

        with factory() as session:
            conv_db = session.get(Conversation, cid)
            assert conv_db.pending_action_json is None
            assert conv_db.state == "awaiting_info"
    finally:
        _cleanup_app_state()


def test_voice_dtmf_9_creates_permanent_phone_opt_out(tmp_path, monkeypatch):
    writes = []

    def handler(request):
        if request.method == "POST":
            writes.append(request.url.path)
            return httpx.Response(200, json={"awb": "VOICEOPT9", "opted_out": True})
        return httpx.Response(
            200,
            json={"awb": "VOICEOPT9", "status": "opted_out", "opted_out": True},
        )

    try:
        factory = _configure_app(tmp_path, monkeypatch, handler)
        with factory() as session:
            upsert_shipment_from_ndr(
                session,
                _ndr_payload("VOICEOPT9", phone="+919855555501", language="en"),
                tenant_api_key="tenant-voice-key",
            )
            conv = create_conversation(session, "VOICEOPT9", channel="web_chat", language="en")
            cid = conv.id

        with TestClient(app) as client:
            assert client.post(f"/api/chat/{cid}/voice/start").status_code == 200
            r_stop = client.post(f"/api/chat/{cid}/voice/input", json={"dtmf": "9"})
            assert r_stop.status_code == 200
            assert r_stop.json()["call_status"] == "completed"
            assert r_stop.json()["state"] == "opted_out"
            assert writes == ["/v1/shipments/VOICEOPT9/opt-out"]
            # Subsequent voice call refused
            assert client.post(f"/api/chat/{cid}/voice/start").status_code == 409

        with factory() as session:
            assert is_phone_opted_out(
                session, "+919855555501", tenant_api_key="tenant-voice-key"
            )
    finally:
        _cleanup_app_state()


def test_voice_speech_text_routes_through_agent_and_logs_timeline(tmp_path, monkeypatch):
    writes = []

    def handler(request):
        if request.method == "POST":
            writes.append(request.url.path)
            return httpx.Response(200, json={"awb": "VOICESP01", "payment_mode": "PREPAID"})
        return httpx.Response(
            200,
            json={"awb": "VOICESP01", "status": "prepaid_requested", "payment_mode": "PREPAID"},
        )

    try:
        factory = _configure_app(tmp_path, monkeypatch, handler)
        with factory() as session:
            upsert_shipment_from_ndr(
                session,
                _ndr_payload(
                    "VOICESP01",
                    reason_code="COD_NOT_READY",
                    phone="+919866666601",
                    language="en",
                ),
                tenant_api_key="tenant-voice-key",
            )
            conv = create_conversation(session, "VOICESP01", channel="web_chat", language="en")
            cid = conv.id

        with TestClient(app) as client:
            assert client.post(f"/api/chat/{cid}/voice/start").status_code == 200
            r1 = client.post(
                f"/api/chat/{cid}/voice/input",
                json={"speech_text": "I want to pay online via UPI"},
            )
            assert r1.status_code == 200
            assert r1.json()["stage"] == "confirming"
            assert len(writes) == 0

            r2 = client.post(
                f"/api/chat/{cid}/voice/input",
                json={"speech_text": "Yes"},
            )
            assert r2.status_code == 200
            assert r2.json()["call_status"] == "completed"
            assert r2.json()["state"] == "resolved"
            assert writes == ["/v1/shipments/VOICESP01/payment-mode"]

        with factory() as session:
            speech_events = (
                session.query(TimelineEvent)
                .filter(
                    TimelineEvent.conversation_id == cid,
                    TimelineEvent.event_type == "voice_speech_received",
                )
                .all()
            )
            assert len(speech_events) == 2
            for ev in speech_events:
                assert "UPI" not in (ev.metadata_json or "")
                assert "9866666601" not in (ev.metadata_json or "")
    finally:
        _cleanup_app_state()


def test_ops_voice_call_endpoint_enforces_basic_auth_and_logs_call(tmp_path, monkeypatch):
    def handler(request):
        return httpx.Response(200, json={"ok": True})

    try:
        factory = _configure_app(tmp_path, monkeypatch, handler)
        with factory() as session:
            upsert_shipment_from_ndr(
                session,
                _ndr_payload("VOICEOPS01", phone="+919877777701", language="hi"),
                tenant_api_key="tenant-voice-key",
            )
            c_web = create_conversation(session, "VOICEOPS01", channel="web_chat", language="hi")
            c_web.state = "escalated_ops"
            c_eval = create_conversation(session, "VOICEOPS01", channel="eval", language="en")
            session.commit()
            web_id, eval_id = c_web.id, c_eval.id

        with TestClient(app) as client:
            # Unauthorized rejected with 401
            assert client.post(f"/api/ops/conversations/{web_id}/voice-call").status_code == 401

            # Wrong channel (eval) rejected with 403
            resp_eval = client.post(
                f"/api/ops/conversations/{eval_id}/voice-call",
                auth=("ops", "ops-voice-password"),
            )
            assert resp_eval.status_code == 403

            # Authorized Ops call on escalated no-reply web_chat succeeds
            resp = client.post(
                f"/api/ops/conversations/{web_id}/voice-call",
                auth=("ops", "ops-voice-password"),
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["call_status"] == "in_progress"
            assert data["bcp47_lang"] == "hi-IN"
            assert "VOICEOPS01" in data["spoken_text"]
            assert data["conversation"]["id"] == web_id

            # Verify UI assets serve voice hooks cleanly
            chat_html = client.get("/chat").text
            assert "Outbound Voice Call" in chat_html
            assert "voice-modal" in chat_html
            ops_html = client.get("/", auth=("ops", "ops-voice-password")).text
            assert "Place Outbound Voice Call" in ops_html
            assert "voice-call-btn" in ops_html
    finally:
        _cleanup_app_state()
