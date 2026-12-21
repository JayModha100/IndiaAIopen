"""Offline API tests for Ops Console, Customer Web Chat, Auth, Webhooks, and XSS safety."""

from dataclasses import replace
from pathlib import Path
import re

from fastapi.testclient import TestClient
import httpx

import app.agent as agent_module
from app.config import settings
from app.db import create_db_engine, create_session_factory, init_db
from app.main import app
from app.models import Conversation, Message, Shipment
from app.state_store import add_message, create_conversation, upsert_shipment_from_ndr
from app.tms_client import TMSClient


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
    for attr in (
        "session_factory",
        "tms_client",
        "owned_tms_client",
        "llm_client",
        "eval_hooks_enabled",
        "settings_override",
        "demo_rate_buckets",
        "demo_rate_limit_max",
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

            # On-demand poll endpoint works with Basic auth
            poll_resp = client.post("/api/ops/poll", auth=auth)
            assert poll_resp.status_code == 200
            assert poll_resp.json()["poll"]["ingested"] == 1
    finally:
        _cleanup_app_state()


def test_ops_reply_and_reminder_return_409_when_opted_out(tmp_path, monkeypatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/opt-out"):
            return httpx.Response(200, json={"status": "opted_out"})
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
            assert client.post("/api/webhooks/ndr/forged-path", json={"awb": "KNOWN-WH-01"}).status_code == 401
            assert fetched_awbs == []

            # Valid webhook with spoofed extra fields in body: ignores spoofed fields, uses TMS ?awb= data
            ok_resp = client.post(
                "/api/webhooks/ndr?token=whsec-real-secret",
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
                "/api/webhooks/ndr/whsec-real-secret",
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
    for filename in ("index.html", "chat.html"):
        html = (static_dir / filename).read_text(encoding="utf-8")
        assert re.search(r"\b(innerHTML|outerHTML|insertAdjacentHTML|document\.write)\b", html) is None
        assert "textContent" in html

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

            # Manual reminder on eval conversation is rejected (409)
            rem_eval = client.post(
                f"/api/ops/conversations/{eval_conv.id}/reminder", auth=auth
            )
            assert rem_eval.status_code == 409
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
