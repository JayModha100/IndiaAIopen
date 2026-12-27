"""Offline API tests for Ops Console, Customer Web Chat, Auth, Webhooks, and XSS safety."""

from dataclasses import replace
from datetime import datetime
from pathlib import Path
import re
import time
from zoneinfo import ZoneInfo

from fastapi.testclient import TestClient
import httpx

import app.agent as agent_module
from app.config import settings
from app.db import create_db_engine, create_session_factory, init_db
from app.ledger import get_or_create_intent, mark_succeeded
from app.main import app
from app.models import Conversation, Message, Shipment
from app.ops_routes import build_quick_reply_chips
from app.state_store import (
    add_message,
    compute_rto_risk,
    create_conversation,
    get_resolution_source,
    upsert_shipment_from_ndr,
)
from app.tms_client import TMSClient


def test_judge_demo_preserves_stop_and_isolates_reused_phone(tmp_path, monkeypatch):
    from app.state_store import record_phone_opt_out

    keys = iter(["trial-one", "trial-two", "trial-two", "tenant-ops-key", ""])
    writes = []

    def handler(request):
        if request.url.path == "/v1/sandbox/tenants":
            return httpx.Response(201, json={"api_key": next(keys)})
        auth = request.headers.get("authorization", "")
        if request.url.path == "/v1/sandbox/ndr":
            awb = {"Bearer trial-one": "FIRST", "Bearer trial-two": "SECOND",
                   "Bearer tenant-ops-key": "DEFAULT"}[auth]
            return httpx.Response(200, json=_sample_ndr(awb))
        writes.append((request.url.path, auth))
        return httpx.Response(200, json={"awb": "FIRST", "opted_out": True})

    try:
        factory, _ = _configure_app(tmp_path, monkeypatch, handler, demo_rate_limit_max=6)
        with factory() as session:
            record_phone_opt_out(session, "+919876501521", tenant_api_key="tenant-ops-key")
        with TestClient(app) as client:
            start = "/api/chat/start"
            assert client.post(start, json={}).status_code == 409
            for awb in ("FIRST", "SECOND"):
                result = client.post(start, json={"isolated_demo": True})
                assert result.status_code == 200 and result.json()["awb"] == awb
                cid = result.json()["conversation_id"]
                url = "/api/chat/" + cid
                detail = client.get(url)
                assert detail.status_code == 200 and "trial-" not in result.text + detail.text
                assert client.get("/api/ops/conversations/" + cid,
                                  auth=("ops", "super-secret-ops-pass")).status_code in (403, 404)
                with factory() as session:
                    conv = session.get(Conversation, cid)
                    assert conv.channel == "demo" and conv.eval_tms_api_key.startswith("enc:v1:")
                    if awb == "SECOND":
                        conv.eval_tms_api_key = None
                        session.commit()
                if awb == "FIRST":
                    stop = client.post(url + "/messages", json={"text": "STOP"}).json()
                    assert stop["opted_out"] is True and len(stop["messages"]) == 1
                    assert client.post(url + "/messages", json={"text": "hello"}).json()["messages"] == []
                    assert len(writes) == 1 and writes[0][1] == "Bearer trial-one"
                else:
                    assert client.post(url + "/messages", json={"text": "hello"}).status_code == 410
            for code in (502, 502, 502, 429):
                assert client.post(start, json={"isolated_demo": True}).status_code == code
    finally:
        _cleanup_app_state()


def _sample_ndr(
    awb: str = "OPSAWB001",
    *,
    reason_code: str = "CUSTOMER_NOT_REACHABLE",
    brand: str = "KayaHerb",
    customer_name: str = "Asha Nair",
    phone: str = "+919876501521",
    language: str = "en",
) -> dict:
    return {
        "awb": awb,
        "ndr_id": f"ndr-{awb}",
        "brand": brand,
        "reason_code": reason_code,
        "attempt_no": 1,
        "attempted_at": "2026-12-21T07:00:00Z",
        "payment_mode": "COD",
        "cod_amount": 850,
        "customer": {
            "name": customer_name,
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


def _configure_app(
    tmp_path,
    monkeypatch,
    handler,
    *,
    ops_auth_enabled: bool = True,
    ops_username: str = "ops",
    ops_password: str = "super-secret-ops-pass",
    webhook_secret: str = "whsec-test-123",
    tms_api_key: str = "tenant-ops-key",
    enable_eval_hooks: bool = True,
    demo_rate_limit_max: int = 5,
):
    db_url = f"sqlite:///{tmp_path / 'ops_api.db'}"
    engine = create_db_engine(db_url)
    init_db(engine)
    session_factory = create_session_factory(engine)
    tms_client = TMSClient(
        api_key=tms_api_key,
        session_factory=session_factory,
        transport=httpx.MockTransport(handler),
    )

    test_settings = replace(
        settings,
        tms_api_key=tms_api_key,
        llm_api_key="",
        enable_eval_hooks=enable_eval_hooks,
        enable_poller=False,
        ops_auth_enabled=ops_auth_enabled,
        ops_username=ops_username,
        ops_password=ops_password,
        webhook_secret=webhook_secret,
    )
    monkeypatch.setattr(agent_module, "settings", test_settings)

    app.state.session_factory = session_factory
    app.state.tms_client = tms_client
    app.state.llm_client = None
    app.state.eval_hooks_enabled = enable_eval_hooks
    app.state.settings_override = test_settings
    app.state.demo_rate_buckets = {}
    app.state.demo_rate_limit_max = demo_rate_limit_max
    return session_factory, test_settings


def _cleanup_app_state() -> None:
    poll_task = getattr(app.state, "ops_poll_task", None)
    if poll_task is not None and not poll_task.done():
        poll_task.cancel()
    for attr in (
        "session_factory",
        "tms_client",
        "owned_tms_client",
        "llm_client",
        "eval_hooks_enabled",
        "settings_override",
        "demo_rate_buckets",
        "demo_rate_limit_max",
        "ops_poll_task",
        "ops_poll_state",
    ):
        if hasattr(app.state, attr):
            delattr(app.state, attr)


def test_ops_auth_requires_credentials_and_refuses_unset_password(tmp_path, monkeypatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [], "next_page": None})

    try:
        # 1. With OPS_PASSWORD configured: unauthenticated and wrong creds get 401
        _configure_app(tmp_path, monkeypatch, handler, ops_password="ops-pass-1")
        with TestClient(app) as client:
            assert client.get("/").status_code == 401
            assert client.get("/api/ops/metrics").status_code == 401
            assert client.get("/api/ops/conversations").status_code == 401
            assert client.post("/api/ops/poll").status_code == 401
            assert client.get("/api/ops/metrics", auth=("ops", "wrong")).status_code == 401

            # Valid credentials work
            root_resp = client.get("/", auth=("ops", "ops-pass-1"))
            assert root_resp.status_code == 200
            assert "Dellivery NDR Rescue" in root_resp.text
            assert client.get("/api/ops/metrics", auth=("ops", "ops-pass-1")).status_code == 200

            # /chat and /api/eval/* are not blocked by Ops Basic auth
            assert client.get("/chat").status_code == 200

        # 2. When OPS_PASSWORD is unset (empty): access MUST be refused (401)
        _configure_app(tmp_path, monkeypatch, handler, ops_password="")
        with TestClient(app) as client:
            assert client.get("/", auth=("ops", "")).status_code == 401
            assert client.get("/api/ops/metrics", auth=("ops", "")).status_code == 401
            assert client.post("/api/ops/poll", auth=("ops", "")).status_code == 401
    finally:
        _cleanup_app_state()


def test_ops_auth_enabled_flag_toggles_basic_auth_while_preserving_eval_isolation(
    tmp_path, monkeypatch
) -> None:
    from app.config import load_settings

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("app.config.load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.delenv("OPS_AUTH_ENABLED", raising=False)
    assert load_settings().ops_auth_enabled is True

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [], "next_page": None})

    try:
        # Public demo mode: OPS_AUTH_ENABLED=false bypasses Basic Auth on / and /api/ops/*
        session_factory, _ = _configure_app(
            tmp_path, monkeypatch, handler, ops_auth_enabled=False
        )
        with session_factory() as session:
            upsert_shipment_from_ndr(
                session,
                _sample_ndr("EVALISO999"),
                tenant_api_key="eval-other-tenant",
            )
            eval_conv = create_conversation(
                session,
                "EVALISO999",
                channel="eval",
                language="en",
                eval_tms_api_key="eval-other-tenant",
            )
            eval_id = eval_conv.id

        with TestClient(app) as client:
            assert client.get("/").status_code == 200
            assert client.get("/api/ops/analytics").status_code == 200
            # Tenant/eval isolation remains enforced even without Basic Auth
            assert (
                client.post(
                    f"/api/ops/conversations/{eval_id}/takeover",
                    json={"enabled": True},
                ).status_code
                == 403
            )

        # Default enforced mode: OPS_AUTH_ENABLED=true requires Basic Auth (401)
        _configure_app(tmp_path, monkeypatch, handler, ops_auth_enabled=True)
        with TestClient(app) as client:
            assert client.get("/").status_code == 401
            assert client.get("/api/ops/analytics").status_code == 401
    finally:
        _cleanup_app_state()


def test_ops_conversations_filters_masking_secret_hygiene_and_takeover(tmp_path, monkeypatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/ndr" and "page" in request.url.params:
            return httpx.Response(200, json={"data": [_sample_ndr("OPSAWB010")], "next_page": None})
        return httpx.Response(404, json={})

    try:
        session_factory, _ = _configure_app(tmp_path, monkeypatch, handler)
        auth = ("ops", "super-secret-ops-pass")

        with session_factory() as session:
            upsert_shipment_from_ndr(session, _sample_ndr("OPSAWB001", brand="KayaHerb", language="en", reason_code="CUSTOMER_NOT_REACHABLE"), tenant_api_key="SECRET-EVAL-KEY-999")
            c1 = create_conversation(session, "OPSAWB001", channel="eval", language="en", eval_tms_api_key="SECRET-EVAL-KEY-999")
            add_message(session, c1.id, "agent", "Opener for OPSAWB001")

            upsert_shipment_from_ndr(session, _sample_ndr("OPSAWB002", brand="VedaGlow", language="hinglish", reason_code="ADDRESS_ISSUE", customer_name="Rohit Verma", phone="+919900112233"), tenant_api_key="tenant-ops-key")
            c2 = create_conversation(session, "OPSAWB002", channel="web_chat", language="hinglish")
            add_message(session, c2.id, "agent", "Opener for OPSAWB002")

        with TestClient(app) as client:
            # Filters: brand, language, reason_code, q
            resp = client.get("/api/ops/conversations?brand=VedaGlow&language=hinglish&q=Rohit", auth=auth)
            assert resp.status_code == 200
            data = resp.json()
            assert len(data["conversations"]) == 1
            item = data["conversations"][0]
            assert item["awb"] == "OPSAWB002"
            assert item["shipment"]["customer_phone"] == "******2233"

            # Ensure secret keys are never leaked in list or detail
            all_resp = client.get("/api/ops/conversations", auth=auth)
            assert "SECRET-EVAL-KEY-999" not in all_resp.text
            assert "tenant-ops-key" not in all_resp.text
            assert "super-secret-ops-pass" not in all_resp.text

            detail_resp = client.get(f"/api/ops/conversations/{c1.id}", auth=auth)
            assert detail_resp.status_code == 200
            assert "SECRET-EVAL-KEY-999" not in detail_resp.text
            assert detail_resp.json()["shipment"]["customer_phone"] == "******1521"
            assert len(detail_resp.json()["timeline"]) >= 2

            # Reply without takeover -> 409
            no_take_reply = client.post(
                f"/api/ops/conversations/{c2.id}/reply",
                json={"text": "Manual hello"},
                auth=auth,
            )
            assert no_take_reply.status_code == 409

            # Enable takeover -> customer msg gets 0 AI replies; ops reply succeeds as human_ops
            take_on = client.post(
                f"/api/ops/conversations/{c2.id}/takeover",
                json={"enabled": True},
                auth=auth,
            )
            assert take_on.status_code == 200
            assert take_on.json()["conversation"]["human_takeover"] is True

            cust_msg = client.post(
                f"/api/chat/{c2.id}/messages",
                json={"text": "Hello is anyone there?"},
            )
            assert cust_msg.status_code == 200
            assert cust_msg.json()["messages"] == []

            ops_reply = client.post(
                f"/api/ops/conversations/{c2.id}/reply",
                json={"text": "Hi Rohit, Fatima here from Dellivery Ops."},
                auth=auth,
            )
            assert ops_reply.status_code == 200
            assert ops_reply.json()["message"]["sender"] == "human_ops"

            # Release takeover -> AI resumes
            take_off = client.post(
                f"/api/ops/conversations/{c2.id}/takeover",
                json={"enabled": False},
                auth=auth,
            )
            assert take_off.status_code == 200
            assert take_off.json()["conversation"]["human_takeover"] is False

            resumed = client.post(
                f"/api/chat/{c2.id}/messages",
                json={"text": "Flat 101, Rose Villa, near Metro, 560038"},
            )
            assert resumed.status_code == 200
            assert len(resumed.json()["messages"]) == 1

            # On-demand poll endpoint starts background job (202) and finishes via /status
            poll_resp = client.post("/api/ops/poll", auth=auth)
            assert poll_resp.status_code == 202
            assert poll_resp.json()["status"] == "running"
            status_body = None
            for _ in range(30):
                st_resp = client.get("/api/ops/poll/status", auth=auth)
                assert st_resp.status_code == 200
                status_body = st_resp.json()
                if status_body["status"] != "running":
                    break
                time.sleep(0.05)
            assert status_body is not None and status_body["status"] == "completed"
            assert status_body["poll"]["ingested"] == 1
    finally:
        _cleanup_app_state()


def test_ops_reply_and_reminder_return_409_when_opted_out(tmp_path, monkeypatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/opt-out"):
            return httpx.Response(200, json={"status": "opted_out", "opted_out": True})
        return httpx.Response(404, json={})

    try:
        session_factory, _ = _configure_app(tmp_path, monkeypatch, handler)
        auth = ("ops", "super-secret-ops-pass")

        with session_factory() as session:
            upsert_shipment_from_ndr(session, _sample_ndr("OPTOUT01"), tenant_api_key="tenant-ops-key")
            conv = create_conversation(session, "OPTOUT01", channel="web_chat", language="en")
            add_message(session, conv.id, "agent", "Opener")

        with TestClient(app) as client:
            # Enable takeover first, then customer sends STOP
            client.post(f"/api/ops/conversations/{conv.id}/takeover", json={"enabled": True}, auth=auth)
            stop_resp = client.post(f"/api/chat/{conv.id}/messages", json={"text": "STOP"})
            assert stop_resp.status_code == 200
            assert stop_resp.json()["opted_out"] is True
            assert len(stop_resp.json()["messages"]) == 1
            follow_resp = client.post(f"/api/chat/{conv.id}/messages", json={"text": "hello?"})
            assert follow_resp.status_code == 200
            assert follow_resp.json()["messages"] == []

            # Both manual ops reply AND manual reminder MUST return 409
            r_reply = client.post(
                f"/api/ops/conversations/{conv.id}/reply",
                json={"text": "Wait why did you stop?"},
                auth=auth,
            )
            assert r_reply.status_code == 409

            r_rem = client.post(
                f"/api/ops/conversations/{conv.id}/reminder",
                auth=auth,
            )
            assert r_rem.status_code == 409
    finally:
        _cleanup_app_state()


def test_public_chat_restrictions_uuid_gate_rate_limit_and_e2e_flow(tmp_path, monkeypatch) -> None:
    tms_calls: list[tuple[str, str]] = []
    counter = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        tms_calls.append((request.method, request.url.path))
        if request.method == "POST" and request.url.path == "/v1/sandbox/ndr":
            counter["n"] += 1
            awb = f"DEMOAWB{counter['n']:03d}"
            return httpx.Response(200, json=_sample_ndr(awb, reason_code="COD_NOT_READY", customer_name="Meera"))
        if request.method == "GET" and request.url.path == "/v1/ndr":
            awb = request.url.params.get("awb", "")
            return httpx.Response(200, json={"data": [_sample_ndr(awb)]})
        if request.method == "POST" and request.url.path.endswith("/payment-mode"):
            return httpx.Response(200, json={"status": "updated", "mode": "prepaid"})
        return httpx.Response(404, json={})

    try:
        _configure_app(tmp_path, monkeypatch, handler, demo_rate_limit_max=2)
        auth = ("ops", "super-secret-ops-pass")

        with TestClient(app) as client:
            # 1. Starting by arbitrary AWB without Ops auth -> 401
            unauth_awb = client.post("/api/chat/start", json={"awb": "SECRET-AWB-1"})
            assert unauth_awb.status_code == 401

            # 2. Starting by arbitrary AWB WITH Ops auth -> 200
            auth_awb = client.post("/api/chat/start", json={"awb": "SECRET-AWB-1"}, auth=auth)
            assert auth_awb.status_code == 200
            assert auth_awb.json()["awb"] == "SECRET-AWB-1"

            # 3. Invalid non-UUID conversation ID -> 404
            assert client.get("/api/chat/not-a-uuid").status_code == 404
            assert client.post("/api/chat/12345/messages", json={"text": "hi"}).status_code == 404

            # 4. Public demo creation succeeds end-to-end (2 turns -> prepaid TMS write-back + metrics update)
            d1 = client.post("/api/chat/start", json={"reason_code": "COD_NOT_READY", "language": "en", "customer_name": "Meera"})
            assert d1.status_code == 200
            conv_id = d1.json()["conversation_id"]
            assert d1.json()["awb"] == "DEMOAWB001"

            t1 = client.post(f"/api/chat/{conv_id}/messages", json={"text": "I can pay online via UPI"})
            assert t1.status_code == 200
            t2 = client.post(f"/api/chat/{conv_id}/messages", json={"text": "Yes"})
            assert t2.status_code == 200

            chat_state = client.get(f"/api/chat/{conv_id}")
            assert chat_state.status_code == 200
            assert chat_state.json()["conversation"]["state"] == "resolved"
            assert ("POST", "/v1/shipments/DEMOAWB001/payment-mode") in tms_calls

            metrics = client.get("/api/ops/metrics", auth=auth).json()
            assert metrics["rescued"] == 1
            assert metrics["contacted"] == 2
            assert metrics["rescued_pct"] == 50.0

            # 5. Demo rate limit triggers 429 on 3rd public demo start
            d2 = client.post("/api/chat/start", json={"reason_code": "CUSTOMER_NOT_REACHABLE"})
            assert d2.status_code == 200
            d3 = client.post("/api/chat/start", json={"reason_code": "CUSTOMER_NOT_REACHABLE"})
            assert d3.status_code == 429
    finally:
        _cleanup_app_state()


def test_webhook_requires_secret_fetches_tms_by_awb_only_and_ignores_unknown_awbs(
    tmp_path, monkeypatch
) -> None:
    fetched_awbs: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/v1/ndr":
            awb = request.url.params.get("awb", "")
            fetched_awbs.append(awb)
            if awb == "KNOWN-WH-01":
                return httpx.Response(
                    200,
                    json={"data": [_sample_ndr("KNOWN-WH-01", brand="TrueBrand", phone="+919999888877")]},
                )
            return httpx.Response(200, json={"data": []})
        return httpx.Response(404, json={})

    try:
        session_factory, _ = _configure_app(tmp_path, monkeypatch, handler, webhook_secret="whsec-real-secret")

        with TestClient(app) as client:
            # Forged webhooks without token or wrong token -> 401
            assert client.post("/api/webhooks/ndr", json={"awb": "KNOWN-WH-01"}).status_code == 401
            assert client.post("/api/webhooks/ndr?token=forged", json={"awb": "KNOWN-WH-01"}).status_code == 401
            assert client.post("/api/webhooks/ndr/forged-path", json={"awb": "KNOWN-WH-01"}).status_code == 404
            assert fetched_awbs == []

            # Valid webhook with spoofed extra fields in body: ignores spoofed fields, uses TMS ?awb= data
            ok_resp = client.post(
                "/api/webhooks/ndr", headers={"X-Webhook-Secret": "whsec-real-secret"},
                json={
                    "awb": "KNOWN-WH-01",
                    "brand": "FORGED-BRAND",
                    "customer": {"phone": "+911111111111"},
                    "status": "rescued",
                },
            )
            assert ok_resp.status_code == 200
            assert ok_resp.json() == {"status": "accepted", "awb": "KNOWN-WH-01"}

            # Unknown AWB -> ignored with 0 shipments written
            unknown_resp = client.post(
                "/api/webhooks/ndr", headers={"X-Webhook-Secret": "whsec-real-secret"},
                json={"awb": "GHOST-AWB-999"},
            )
            assert unknown_resp.status_code == 200
            assert unknown_resp.json() == {"status": "ignored", "awb": "GHOST-AWB-999"}

        with session_factory() as session:
            ship = session.get(Shipment, "KNOWN-WH-01")
            assert ship is not None
            assert ship.brand == "TrueBrand"
            assert ship.customer_phone == "+919999888877"
            assert ship.status == "open"
            assert session.get(Shipment, "GHOST-AWB-999") is None
    finally:
        _cleanup_app_state()


def test_xss_script_payload_and_static_textcontent_only(tmp_path, monkeypatch) -> None:
    static_dir = Path(__file__).resolve().parent.parent / "app" / "static"
    for relpath in ("index.html", "chat.html", "js/ops.js", "js/chat.js", "css/ops.css"):
        content = (static_dir / relpath).read_text(encoding="utf-8")
        assert re.search(r"\b(innerHTML|outerHTML|insertAdjacentHTML|document\.write)\b", content) is None
        assert "smartndr" not in content.lower()
        assert "shiprocket" not in content.lower()
        assert "step 8" not in content.lower()
        assert "token/cost funnel" not in content.lower()
    for jspath in ("js/ops.js", "js/chat.js"):
        assert "textContent" in (static_dir / jspath).read_text(encoding="utf-8")

    xss_payload = "<script>alert('xss')</script>"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/v1/pincodes/"):
            return httpx.Response(200, json={"serviceable": True, "city": "Bengaluru"})
        return httpx.Response(404, json={})

    try:
        session_factory, _ = _configure_app(tmp_path, monkeypatch, handler)
        auth = ("ops", "super-secret-ops-pass")

        with session_factory() as session:
            upsert_shipment_from_ndr(
                session,
                _sample_ndr("XSSAWB01", customer_name=xss_payload),
                tenant_api_key="tenant-ops-key",
            )
            conv = create_conversation(session, "XSSAWB01", channel="web_chat", language="en")
            add_message(session, conv.id, "agent", "Please confirm your delivery details.")

        with TestClient(app) as client:
            msg_resp = client.post(
                f"/api/chat/{conv.id}/messages",
                json={"text": f"Note {xss_payload}"},
            )
            assert msg_resp.status_code == 200

            ops_detail = client.get(f"/api/ops/conversations/{conv.id}", auth=auth)
            assert ops_detail.status_code == 200
            data = ops_detail.json()
            assert data["shipment"]["customer_name"] == xss_payload
            assert any(xss_payload in m["text"] for m in data["messages"])

            # Static HTML itself does not interpolate server state into raw HTML
            ops_html = client.get("/", auth=auth).text
            chat_html = client.get("/chat").text
            assert xss_payload not in ops_html
            assert xss_payload not in chat_html
    finally:
        _cleanup_app_state()


def test_channel_isolation_between_public_chat_and_eval_endpoints(
    tmp_path, monkeypatch
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/v1/ndr":
            awb = request.url.params.get("awb", "")
            return httpx.Response(200, json={"data": [_sample_ndr(awb)]})
        return httpx.Response(404, json={})

    try:
        session_factory, _ = _configure_app(tmp_path, monkeypatch, handler)
        auth = ("ops", "super-secret-ops-pass")

        with session_factory() as session:
            upsert_shipment_from_ndr(
                session, _sample_ndr("CHISO001"), tenant_api_key="tenant-ops-key"
            )
            eval_conv = create_conversation(
                session,
                "CHISO001",
                channel="eval",
                language="en",
                eval_tms_api_key="tenant-ops-key",
            )
            add_message(session, eval_conv.id, "agent", "Eval opener")

            upsert_shipment_from_ndr(
                session, _sample_ndr("CHISO002"), tenant_api_key="tenant-ops-key"
            )
            web_conv = create_conversation(
                session, "CHISO002", channel="web_chat", language="en"
            )
            add_message(session, web_conv.id, "agent", "Web opener")

        with TestClient(app) as client:
            # Public chat MUST reject eval conversation UUID with 404
            assert client.get(f"/api/chat/{eval_conv.id}").status_code == 404
            assert (
                client.post(
                    f"/api/chat/{eval_conv.id}/messages", json={"text": "hello"}
                ).status_code
                == 404
            )

            # Eval endpoint MUST reject web_chat conversation UUID with 404
            assert (
                client.post(
                    f"/api/eval/conversations/{web_conv.id}/messages",
                    json={"text": "hello"},
                ).status_code
                == 404
            )

            # Ops starting web_chat by AWB that already has an eval conv MUST create a separate web_chat conv
            started = client.post(
                "/api/chat/start", json={"awb": "CHISO001"}, auth=auth
            )
            assert started.status_code == 200
            new_web_id = started.json()["conversation_id"]
            assert new_web_id != eval_conv.id
            assert client.get(f"/api/chat/{new_web_id}").status_code == 200

            # Manual reminder on eval conversation is rejected (403)
            rem_eval = client.post(
                f"/api/ops/conversations/{eval_conv.id}/reminder", auth=auth
            )
            assert rem_eval.status_code == 403
    finally:
        _cleanup_app_state()


def test_ops_takeover_and_reply_allowed_on_escalated_ops_but_blocked_on_terminal_and_optout(
    tmp_path, monkeypatch
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={})

    try:
        session_factory, _ = _configure_app(tmp_path, monkeypatch, handler)
        auth = ("ops", "super-secret-ops-pass")

        with session_factory() as session:
            # 1. Escalated conversation (Ops must be able to take over & reply)
            s_esc = upsert_shipment_from_ndr(
                session, _sample_ndr("ESCAWB01"), tenant_api_key="tenant-ops-key"
            )
            s_esc.status = "escalated_ops"
            c_esc = create_conversation(
                session, "ESCAWB01", channel="web_chat", language="en"
            )
            c_esc.state = "escalated_ops"
            add_message(session, c_esc.id, "agent", "Opener")

            # 2. Resolved conversation (terminal -> takeover & reply must stay 409)
            s_res = upsert_shipment_from_ndr(
                session, _sample_ndr("RESAWB01"), tenant_api_key="tenant-ops-key"
            )
            s_res.status = "rescued"
            c_res = create_conversation(
                session, "RESAWB01", channel="web_chat", language="en"
            )
            c_res.state = "resolved"

            # 3. Closed abusive conversation (terminal -> takeover & reply must stay 409)
            s_abs = upsert_shipment_from_ndr(
                session, _sample_ndr("ABSAWB01"), tenant_api_key="tenant-ops-key"
            )
            s_abs.status = "closed_abusive"
            c_abs = create_conversation(
                session, "ABSAWB01", channel="web_chat", language="en"
            )
            c_abs.state = "closed_abusive"
            session.commit()

        with TestClient(app) as client:
            # Escalated conversation takeover succeeds and transitions to human_takeover
            tk_esc = client.post(
                f"/api/ops/conversations/{c_esc.id}/takeover",
                json={"enabled": True},
                auth=auth,
            )
            assert tk_esc.status_code == 200
            assert tk_esc.json()["conversation"]["human_takeover"] is True
            assert tk_esc.json()["conversation"]["state"] == "human_takeover"

            # Manual reply succeeds on escalated conversation after takeover
            rep_esc = client.post(
                f"/api/ops/conversations/{c_esc.id}/reply",
                json={"text": "Hi, Fatima from Dellivery Ops stepping in."},
                auth=auth,
            )
            assert rep_esc.status_code == 200
            assert rep_esc.json()["message"]["sender"] == "human_ops"

            # Automated reminder remains blocked (409) during takeover / escalation
            assert (
                client.post(
                    f"/api/ops/conversations/{c_esc.id}/reminder", auth=auth
                ).status_code
                == 409
            )

            # Terminal states stay blocked with 409
            assert (
                client.post(
                    f"/api/ops/conversations/{c_res.id}/takeover",
                    json={"enabled": True},
                    auth=auth,
                ).status_code
                == 409
            )
            assert (
                client.post(
                    f"/api/ops/conversations/{c_abs.id}/takeover",
                    json={"enabled": True},
                    auth=auth,
                ).status_code
                == 409
            )
    finally:
        _cleanup_app_state()


def test_compute_rto_risk_rules_configurable_and_resolution_source(tmp_path) -> None:
    db_url = f"sqlite:///{tmp_path / 'risk.db'}"
    engine = create_db_engine(db_url)
    init_db(engine)
    sf = create_session_factory(engine)
    try:
        with sf() as s:
            # High: attempt >= 2 + CUSTOMER_REFUSED / ADDRESS_ISSUE
            s_hi1 = upsert_shipment_from_ndr(
                s, {**_sample_ndr("R_HI1"), "attempt_no": 2, "reason_code": "CUSTOMER_REFUSED", "cod_amount": 400}
            )
            assert compute_rto_risk(s_hi1)[0] == "high"

            # High: attempt >= 2 + cod_amount >= 1000
            s_hi2 = upsert_shipment_from_ndr(
                s, {**_sample_ndr("R_HI2"), "attempt_no": 2, "reason_code": "CUSTOMER_NOT_REACHABLE", "cod_amount": 1200}
            )
            assert compute_rto_risk(s_hi2)[0] == "high"

            # Medium: attempt >= 2 (low cod + reachable)
            s_med1 = upsert_shipment_from_ndr(
                s, {**_sample_ndr("R_MED1"), "attempt_no": 2, "reason_code": "CUSTOMER_NOT_REACHABLE", "cod_amount": 500}
            )
            assert compute_rto_risk(s_med1)[0] == "medium"

            # Medium: reason in {CUSTOMER_REFUSED, COD_NOT_READY, ADDRESS_ISSUE}
            s_med2 = upsert_shipment_from_ndr(
                s, {**_sample_ndr("R_MED2"), "attempt_no": 1, "reason_code": "COD_NOT_READY", "cod_amount": 500}
            )
            assert compute_rto_risk(s_med2)[0] == "medium"

            # Low: all other cases
            s_low = upsert_shipment_from_ndr(
                s, {**_sample_ndr("R_LOW"), "attempt_no": 1, "reason_code": "CUSTOMER_NOT_REACHABLE", "cod_amount": 500}
            )
            assert compute_rto_risk(s_low)[0] == "low"

            # Config threshold respected (e.g. cod threshold lowered to 400 promotes R_MED1 to high)
            custom_cfg = replace(settings, risk_high_cod_amount=400)
            assert compute_rto_risk(s_med1, runtime_settings=custom_cfg)[0] == "high"

            # resolution_source: human_ops > resolved(ai_agent) > pending
            c_ops = create_conversation(s, "R_HI1")
            assert get_resolution_source(s, c_ops, s_hi1) == "pending"
            add_message(s, c_ops.id, "human_ops", "Handled by ops")
            assert get_resolution_source(s, c_ops, s_hi1) == "human_ops"

            c_ai = create_conversation(s, "R_LOW")
            c_ai.state = "resolved"
            s.commit()
            assert get_resolution_source(s, c_ai, s_low) == "ai_agent"
    finally:
        engine.dispose()


def test_ops_detail_returns_sanitized_writebacks_without_pii_or_secrets(
    tmp_path, monkeypatch
) -> None:
    try:
        sf, _ = _configure_app(tmp_path, monkeypatch, lambda r: httpx.Response(404, json={}))
        auth = ("ops", "super-secret-ops-pass")
        with sf() as s:
            upsert_shipment_from_ndr(
                s,
                _sample_ndr("WBAWB01", phone="+919876543210"),
                tenant_api_key="tenant-ops-key",
            )
            conv = create_conversation(s, "WBAWB01", channel="web_chat")
            entry, _ = get_or_create_intent(
                s,
                awb="WBAWB01",
                intent_type="address",
                payload={"line1": "Secret Street 99", "phone": "+919876543210", "pincode": "560038"},
                api_key="tenant-ops-key",
            )
            mark_succeeded(
                s,
                entry.id,
                response_status=200,
                response_body={"status": "updated", "phone": "+919876543210"},
            )

        with TestClient(app) as client:
            resp = client.get(f"/api/ops/conversations/{conv.id}", auth=auth)
            assert resp.status_code == 200
            body = resp.json()
            assert "writebacks" in body
            assert len(body["writebacks"]) == 1
            wb = body["writebacks"][0]
            assert set(wb.keys()) == {
                "intent_type",
                "idempotency_key",
                "status",
                "response_status",
                "attempts",
                "updated_at",
            }
            assert wb["intent_type"] == "address"
            assert wb["status"] == "succeeded"
            assert wb["response_status"] == 200
            assert "+919876543210" not in resp.text
            assert "Secret Street 99" not in resp.text
            assert "tenant-ops-key" not in resp.text
    finally:
        _cleanup_app_state()


def test_drawer_uses_only_confirmed_current_ndr_fields(tmp_path, monkeypatch):
    try:
        sf, _ = _configure_app(tmp_path, monkeypatch, lambda _: httpx.Response(404))
        key, awb = "tenant-ops-key", "DRAWER01"
        with sf() as s:
            upsert_shipment_from_ndr(s, _sample_ndr(awb), tenant_api_key=key)
            conv = create_conversation(s, awb, channel="web_chat")
            ship = s.get(Shipment, awb)
            path = f"/api/ops/conversations/{conv.id}"

            def schedule(day, tenant=key, ndr=ship.ndr_id, confirmed=True):
                payload = {"date": day, "slot": "morning", "note": "private-note"}
                entry, _ = get_or_create_intent(s, awb, "reattempt", payload, tenant, ndr)
                if confirmed:
                    mark_succeeded(s, entry.id, 200, {"next_attempt": payload})

            schedule("2026-12-21")
            schedule("2026-12-22")
            schedule("2026-12-23", tenant="other-tenant")
            schedule("2026-12-24", ndr="older-ndr")
            schedule("2026-12-25", confirmed=False)
            ship.outcome_action = "reattempt"
            s.commit()

        with TestClient(app) as client:
            auth = ("ops", "super-secret-ops-pass")
            result = client.get(path, auth=auth)
            assert "private-note" not in result.text
            shipment = result.json()["shipment"]
            assert shipment["next_attempt_date"] == "2026-12-22"
            assert shipment["next_attempt_slot"] == "morning"
            assert shipment["action_taken"] == "reattempt"
            assert shipment["payment_mode"] == "COD" and shipment["payment_link"] is None

            link = "https://pay.example.invalid/demo"
            with sf() as s:
                ship = s.get(Shipment, awb)
                ship.payment_mode, ship.outcome_action = "PREPAID", "prepaid"
                entry, _ = get_or_create_intent(s, awb, "payment_mode", {"mode": "prepaid"}, key, ship.ndr_id)
                mark_succeeded(s, entry.id, 200, {
                    "awb": awb, "payment_mode": "PREPAID_PENDING", "payment_link": link,
                    "status": "NDR", "opted_out": False, "note": "private-note",
                })
            result = client.get(path, auth=auth)
            assert "private-note" not in result.text
            shipment = result.json()["shipment"]
            assert shipment["payment_link"] == link
            assert shipment["payment_mode"] == "PREPAID"
            assert shipment["action_taken"] == "prepaid"
    finally:
        _cleanup_app_state()


def test_ops_system_health_auth_select1_and_secret_hygiene(tmp_path, monkeypatch) -> None:
    try:
        _configure_app(tmp_path, monkeypatch, lambda r: httpx.Response(404, json={}))
        auth = ("ops", "super-secret-ops-pass")

        with TestClient(app) as client:
            # 401 without credentials
            assert client.get("/api/ops/system-health").status_code == 401

            # 200 with credentials, real SELECT 1 connected=True, no secrets exposed
            resp = client.get("/api/ops/system-health", auth=auth)
            assert resp.status_code == 200
            data = resp.json()
            assert data["database"] == {"backend": "sqlite", "connected": True}
            assert data["tms"]["api_key_configured"] is True
            assert data["webhook_path"] == "/api/webhooks/ndr"
            assert data["openapi_docs_path"] == "/docs"
            assert "tenant-ops-key" not in resp.text
            assert "super-secret-ops-pass" not in resp.text
            assert "sqlite:///" not in resp.text

            # Simulate broken DB -> system-health reports connected=False while /health stays 200 ok
            class _BrokenSessionFactory:
                def __call__(self):
                    raise RuntimeError("DB down")

            app.state.session_factory = _BrokenSessionFactory()
            broken_resp = client.get("/api/ops/system-health", auth=auth)
            assert broken_resp.status_code == 200
            assert broken_resp.json()["database"]["connected"] is False
            assert client.get("/health").status_code == 200
    finally:
        _cleanup_app_state()


def test_ops_poll_202_bounded_max_pages_and_409_concurrent(tmp_path, monkeypatch) -> None:
    import asyncio

    seen_pages: list[str] = []
    release_first = asyncio.Event()
    entered_first = asyncio.Event()

    async def slow_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/ndr" and "page" in request.url.params:
            page = request.url.params["page"]
            seen_pages.append(page)
            entered_first.set()
            await release_first.wait()
            next_p = int(page) + 1
            return httpx.Response(
                200,
                json={"data": [_sample_ndr(f"PAGEAWB{page}")], "next_page": next_p},
            )
        return httpx.Response(404, json={})

    try:
        sf, _ = _configure_app(tmp_path, monkeypatch, lambda r: httpx.Response(404, json={}))
        app.state.tms_client = TMSClient(
            api_key="tenant-ops-key",
            session_factory=sf,
            transport=httpx.MockTransport(slow_handler),
        )
        auth = ("ops", "super-secret-ops-pass")

        with TestClient(app) as client:
            assert client.get("/api/ops/poll/status").status_code == 401
            # Reject max_pages > 5 cleanly
            assert client.post("/api/ops/poll?max_pages=6", auth=auth).status_code == 422

            # Launch first background poll (202 Accepted)
            r1 = client.post("/api/ops/poll", auth=auth)
            assert r1.status_code == 202
            body1 = r1.json()
            assert body1["status"] == "running"
            assert body1["max_pages"] == 2
            run_id = body1["run_id"]

            # Concurrent second poll MUST return 409 Conflict
            r2 = client.post("/api/ops/poll", auth=auth)
            assert r2.status_code == 409

            # Release slow mock TMS and wait for completion
            release_first.set()
            final_st = None
            for _ in range(40):
                st = client.get("/api/ops/poll/status", auth=auth).json()
                if st["status"] != "running":
                    final_st = st
                    break
                time.sleep(0.05)

            assert final_st is not None
            assert final_st["status"] == "completed"
            assert final_st["run_id"] == run_id
            # Default max_pages=2 bounded the endless next_page chain to 2 pages!
            assert seen_pages == ["1", "2"]
    finally:
        release_first.set()
        _cleanup_app_state()


def test_quick_reply_chips_saturday_date_language_and_conditional_upi(tmp_path) -> None:
    ist = ZoneInfo("Asia/Kolkata")
    friday_ist = datetime(2026, 12, 25, 14, 0, tzinfo=ist)
    saturday_ist = datetime(2026, 12, 26, 14, 0, tzinfo=ist)

    ship_reachable = Shipment(
        awb="CHIPA1",
        reason_code="CUSTOMER_NOT_REACHABLE",
        preferred_language="en",
    )
    ship_cod = Shipment(
        awb="CHIPA2",
        reason_code="COD_NOT_READY",
        preferred_language="hi",
    )

    # On Friday, nearest valid IST date is Saturday (2026-12-26)
    fri_chips = build_quick_reply_chips(ship_reachable, "en", now_ist=friday_ist)
    assert fri_chips[0]["label"] == "Saturday evening"
    assert "2026-12-26" in fri_chips[0]["text"]
    assert "tomorrow" not in fri_chips[0]["text"].lower()
    # Pay online hidden when not COD_NOT_READY
    assert not any("upi" in c["label"].lower() or "pay online" in c["label"].lower() for c in fri_chips)
    assert fri_chips[-1] == {"label": "STOP", "text": "STOP", "kind": "stop"}

    # On Saturday, Sunday (2026-12-27) is skipped -> picks Monday (2026-12-28)
    sat_chips = build_quick_reply_chips(ship_reachable, "en", now_ist=saturday_ist)
    assert sat_chips[0]["label"] == "Monday evening"
    assert "2026-12-28" in sat_chips[0]["text"]
    assert "2026-12-27" not in sat_chips[0]["text"]
    assert "tomorrow" not in sat_chips[0]["text"].lower()

    # On COD_NOT_READY in Hindi -> localized Hindi chips + Pay online shown
    hi_cod_chips = build_quick_reply_chips(ship_cod, "hi", now_ist=saturday_ist)
    assert "2026-12-28" in hi_cod_chips[0]["text"]
    assert "शाम" in hi_cod_chips[0]["text"]
    assert any("UPI" in c["label"] for c in hi_cod_chips)
    assert hi_cod_chips[-1]["kind"] == "stop"


def test_ops_chat_links_and_cache_policy(tmp_path, monkeypatch):
    try:
        _configure_app(tmp_path, monkeypatch, lambda _: httpx.Response(404))
        with TestClient(app) as client:
            ops = client.get("/", auth=("ops", "super-secret-ops-pass"))
            demo = re.search(r'href="(/chat\?v=\d+)"', ops.text).group(1)
            version = demo.split("?")[1]
            script = client.get("/static/js/ops.js?" + version).text
            assert f'/static/js/ops.js?{version}' in ops.text
            assert f'"/chat?conversation_id=" + encodeURIComponent(conv.id) + "&{version}"' in script
            for page in (ops, client.get(demo), client.get("/chat?conversation_id=invalid")):
                assert page.status_code == 200 and "no-store" in page.headers["cache-control"]
                if page is not ops:
                    assert '<section id="start-panel" hidden>' in page.text
                    assert f'/static/js/chat.js?{version}' in page.text
                    assert f'/static/css/chat.css?{version}' in page.text
    finally:
        _cleanup_app_state()


def test_static_assets_and_script_xss_inert_on_both_pages(tmp_path, monkeypatch) -> None:
    try:
        sf, _ = _configure_app(tmp_path, monkeypatch, lambda r: httpx.Response(404, json={}))
        auth = ("ops", "super-secret-ops-pass")
        xss_msg = "<script>alert('both-pages')</script>"

        with sf() as s:
            upsert_shipment_from_ndr(
                s, _sample_ndr("XSSBOTH1", customer_name=xss_msg), tenant_api_key="tenant-ops-key"
            )
            conv = create_conversation(s, "XSSBOTH1", channel="web_chat", language="en")
            add_message(s, conv.id, "customer", xss_msg)

        with TestClient(app) as client:
            for asset in ("/static/css/ops.css", "/static/js/ops.js", "/static/js/chat.js"):
                assert client.get(asset).status_code == 200

            # Path traversal outside app/static must never succeed
            assert client.get("/static/../main.py").status_code in {404, 400}

            ops_page = client.get("/", auth=auth).text
            chat_page = client.get("/chat").text
            assert "/static/js/ops.js" in ops_page
            assert "/static/js/chat.js" in chat_page
            assert xss_msg not in ops_page
            assert xss_msg not in chat_page

            chat_json = client.get(f"/api/chat/{conv.id}").json()
            assert chat_json["messages"][0]["text"] == xss_msg
            ops_json = client.get(f"/api/ops/conversations/{conv.id}", auth=auth).json()
            assert ops_json["messages"][0]["text"] == xss_msg
    finally:
        _cleanup_app_state()


def test_address_update_quick_replies_all_four_languages_and_subsequent_submission(
    tmp_path, monkeypatch
) -> None:
    import json as _json
    from app.pii import extract_address_fields

    addr_posts: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/v1/pincodes/"):
            pin = request.url.path.rsplit("/", 1)[-1]
            return httpx.Response(
                200,
                json={"pincode": pin, "valid": True, "serviceable": True, "city": "Mumbai"},
            )
        if request.url.path.endswith("/address"):
            addr_posts.append(_json.loads(request.content))
            return httpx.Response(200, json={"address": addr_posts[-1]})
        return httpx.Response(404, json={})

    cases = [
        (
            "en",
            "Flat 302, Shanti Apartments, near SBI ATM, 400013",
            "Yes",
            "Flat 302, Shanti Apartments",
        ),
        (
            "hinglish",
            "Flat 302, Shanti Apartments, Reliance Fresh ke paas, pincode 400013",
            "Haan",
            "Flat 302, Shanti Apartments",
        ),
        (
            "hi",
            "Plot 9, Lane 4, Shivaji Colony, Reliance Fresh के पास, पिनकोड 400013",
            "हाँ",
            "Plot 9, Lane 4, Shivaji Colony",
        ),
        (
            "ta",
            "B-17, Green Park Extension, Hanuman temple அருகில், பின்கோடு 400013",
            "ஆம்",
            "B-17, Green Park Extension",
        ),
    ]

    try:
        sf, _ = _configure_app(tmp_path, monkeypatch, handler)
        with TestClient(app) as client:
            for idx, (lang, full_addr, yes_word, expected_line1) in enumerate(cases, start=1):
                awb = f"ADDRLANG{idx}"
                with sf() as s:
                    ship = upsert_shipment_from_ndr(
                        s,
                        _sample_ndr(awb, reason_code="ADDRESS_ISSUE", language=lang, phone=f"+9198000000{idx:02d}"),
                        tenant_api_key="tenant-ops-key",
                    )
                    conv = create_conversation(s, awb, channel="web_chat", language=lang)
                    add_message(s, conv.id, "agent", "Opener")
                    chips = build_quick_reply_chips(ship, lang)

                addr_chip = chips[1]
                # Standalone chip text MUST NOT extract a bogus line1
                assert extract_address_fields(addr_chip["text"]).line1 is None

                # Turn 1: send quick-reply chip text -> must ask for address/landmark/pincode, NOT store chip as line1
                r1 = client.post(
                    f"/api/chat/{conv.id}/messages",
                    json={"text": addr_chip["text"]},
                )
                assert r1.status_code == 200
                assert r1.json()["state"] == "awaiting_info"
                assert len(r1.json()["messages"]) == 1

                with sf() as s:
                    c_after = s.get(Conversation, conv.id)
                    pending = _json.loads(c_after.pending_action_json or "{}")
                    assert pending.get("line1") is None

                # Turn 2: submit actual full address in the same language -> asks confirmation
                r2 = client.post(f"/api/chat/{conv.id}/messages", json={"text": full_addr})
                assert r2.status_code == 200
                assert r2.json()["state"] == "awaiting_confirmation"

                # Turn 3: confirm -> resolves and writes expected_line1 to TMS
                r3 = client.post(f"/api/chat/{conv.id}/messages", json={"text": yes_word})
                assert r3.status_code == 200
                assert r3.json()["state"] == "resolved"

            assert len(addr_posts) == 4
            assert [p["line1"] for p in addr_posts] == [c[3] for c in cases]
    finally:
        _cleanup_app_state()


def test_chat_js_keeps_polling_during_escalated_ops() -> None:
    chat_js = (
        Path(__file__).resolve().parent.parent / "app" / "static" / "js" / "chat.js"
    ).read_text(encoding="utf-8")
    # Terminal set stops polling ONLY for truly terminal states, NOT escalated_ops
    assert 'TERMINAL_STATES = new Set(["resolved", "opted_out", "closed_abusive"])' in chat_js
    assert "awaitingOpsEscalation" in chat_js
    assert "Escalated to our operations team" in chat_js
