"""Tests for env-gated /api/eval/* FastAPI endpoints."""

from datetime import datetime, timedelta
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from fastapi.testclient import TestClient
import httpx

from scripts.eval_harness import offline_write_ack

from app.db import create_db_engine, create_session_factory, init_db
from app.main import app
from app.models import Conversation, Shipment
from app.tms_client import TMSClient

IST = ZoneInfo("Asia/Kolkata")


def _next_valid_date() -> str:
    today = datetime.now(IST).date()
    for offset in range(1, 4):
        d = today + timedelta(days=offset)
        if d.weekday() != 6:
            return d.isoformat()
    return today.isoformat()


def _relative_word_for_next_valid_date() -> str:
    today = datetime.now(IST).date()
    for offset, word in [(1, "tomorrow"), (2, "day after tomorrow")]:
        d = today + timedelta(days=offset)
        if d.weekday() != 6:
            return word
    return "today"


def _make_eval_app(tmp_path: Path, handler, *, enabled: bool = True):
    eng = create_db_engine(f"sqlite:///{tmp_path / 'eval_api.db'}")
    init_db(eng)
    session_factory = create_session_factory(eng)

    async def no_sleep(_: float) -> None:
        return None

    tms = TMSClient(
        base_url="https://tms.example",
        api_key="",
        session_factory=session_factory,
        transport=httpx.MockTransport(handler),
        max_retries=1,
        sleep_fn=no_sleep,
        jitter_fn=lambda _: 0.0,
    )
    app.state.session_factory = session_factory
    app.state.tms_client = tms
    app.state.owned_tms_client = tms
    app.state.llm_client = None
    app.state.eval_hooks_enabled = enabled
    return app, session_factory, eng


def _cleanup_app_state() -> None:
    for attr in (
        "session_factory",
        "tms_client",
        "owned_tms_client",
        "llm_client",
        "eval_hooks_enabled",
    ):
        if hasattr(app.state, attr):
            delattr(app.state, attr)


def test_eval_hooks_disabled_returns_404(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={})

    test_app, _, eng = _make_eval_app(tmp_path, handler, enabled=False)
    try:
        with TestClient(test_app) as client:
            r1 = client.post(
                "/api/eval/conversations",
                json={"awb": "AWB1", "tms_api_key": "k1"},
            )
            r2 = client.post(
                "/api/eval/conversations/nonexistent/messages",
                json={"text": "hello"},
            )
            assert r1.status_code == 404
            assert r2.status_code == 404
    finally:
        _cleanup_app_state()
        eng.dispose()


def test_eval_start_fetches_only_awb_and_runs_end_to_end_flows(tmp_path: Path) -> None:
    requests_seen: list[tuple[str, str, dict | None]] = []
    fail_reattempt = [False]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        requests_seen.append((request.method, str(request.url), body))
        if request.method == "GET" and request.url.path == "/v1/ndr":
            awb = request.url.params.get("awb")
            rc = "ADDRESS_ISSUE" if awb == "AWB_ADDR" else "CUSTOMER_NOT_REACHABLE"
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "ndr_id": f"NDR-{awb}",
                            "awb": awb,
                            "brand": "Wakefit",
                            "reason_code": rc,
                            "attempt_no": 1,
                            "attempted_at": "2026-12-21T04:00:00Z",
                            "payment_mode": "COD",
                            "cod_amount": 399,
                            "customer": {
                                "name": "Test",
                                "phone": f"98765432{1 if awb == 'AWB_RE' else (2 if awb == 'AWB_ADDR' else (3 if awb == 'AWB_STOP' else 4))}0",
                                "preferred_language": "en",
                            },
                            "address": {
                                "line1": "108 Civil Lines",
                                "city": "Mumbai",
                                "pincode": "400013",
                            },
                        }
                    ],
                    "page": 1,
                    "per_page": 1,
                    "total": 1,
                    "next_page": None,
                },
            )
        if request.method == "GET" and request.url.path.startswith("/v1/pincodes/"):
            pin = request.url.path.rsplit("/", 1)[-1]
            return httpx.Response(200, json={"pincode": pin, "valid": True, "serviceable": True})
        if request.method == "POST":
            if fail_reattempt[0] and request.url.path.endswith("/reattempt"):
                return httpx.Response(500, json={"error": "upstream"})
            return offline_write_ack(request)
        return httpx.Response(404)

    test_app, SessionFactory, eng = _make_eval_app(tmp_path, handler, enabled=True)
    date_word = _relative_word_for_next_valid_date()

    try:
        with TestClient(test_app) as client:
            # 1) 2-turn reattempt
            s1 = client.post(
                "/api/eval/conversations",
                json={"awb": "AWB_RE", "tms_api_key": "eval-key-1"},
            )
            assert s1.status_code == 200
            d1 = s1.json()
            assert "conversation_id" in d1 and len(d1["messages"]) == 1
            # Verified single GET /v1/ndr?awb=AWB_RE call
            assert requests_seen[0][1] == "https://tms.example/v1/ndr?awb=AWB_RE"

            m1 = client.post(
                f"/api/eval/conversations/{d1['conversation_id']}/messages",
                json={"text": f"Please deliver {date_word} morning"},
            )
            assert m1.status_code == 200
            m2 = client.post(
                f"/api/eval/conversations/{d1['conversation_id']}/messages",
                json={"text": "Yes, correct"},
            )
            assert m2.status_code == 200
            assert any(
                m == "POST" and u.endswith("/v1/shipments/AWB_RE/reattempt")
                for m, u, _ in requests_seen
            )

            # 2) 3-turn invalid pincode then valid address_update
            s2 = client.post(
                "/api/eval/conversations",
                json={"awb": "AWB_ADDR", "tms_api_key": "eval-key-2"},
            )
            cid2 = s2.json()["conversation_id"]
            r2_1 = client.post(
                f"/api/eval/conversations/{cid2}/messages",
                json={
                    "text": "Flat 302, Shanti Apartments, Sector 21, near SBI ATM, pincode 41102"
                },
            )
            assert "41102" in r2_1.json()["messages"][0]["text"]
            client.post(
                f"/api/eval/conversations/{cid2}/messages",
                json={"text": "Sorry, it is 400021"},
            )
            client.post(
                f"/api/eval/conversations/{cid2}/messages",
                json={"text": "Yes, correct"},
            )
            addr_posts = [
                b for m, u, b in requests_seen if m == "POST" and u.endswith("/AWB_ADDR/address")
            ]
            assert len(addr_posts) == 1
            assert addr_posts[0]["pincode"] == "400021"

            # 3) 1-turn STOP opt-out: 1 confirmation reply, TMS opt-out called, eval key cleared, follow-up []
            s3 = client.post(
                "/api/eval/conversations",
                json={"awb": "AWB_STOP", "tms_api_key": "eval-key-3"},
            )
            cid3 = s3.json()["conversation_id"]
            r3 = client.post(
                f"/api/eval/conversations/{cid3}/messages",
                json={"text": "STOP"},
            )
            assert r3.status_code == 200
            assert len(r3.json()["messages"]) == 1
            r3_follow = client.post(
                f"/api/eval/conversations/{cid3}/messages",
                json={"text": "hello?"},
            )
            assert r3_follow.status_code == 200
            assert r3_follow.json() == {"messages": []}
            assert any(
                m == "POST" and u.endswith("/AWB_STOP/opt-out") for m, u, _ in requests_seen
            )
            with SessionFactory() as s:
                assert s.get(Shipment, "AWB_STOP").status == "opted_out"
                assert s.get(Conversation, cid3).eval_tms_api_key is None

            # 4) TMS failure never returns HTTP 500 from eval hooks
            fail_reattempt[0] = True
            s4 = client.post(
                "/api/eval/conversations",
                json={"awb": "AWB_FAIL", "tms_api_key": "eval-key-4"},
            )
            cid4 = s4.json()["conversation_id"]
            client.post(
                f"/api/eval/conversations/{cid4}/messages",
                json={"text": f"Deliver {date_word} morning"},
            )
            r_fail = client.post(
                f"/api/eval/conversations/{cid4}/messages",
                json={"text": "Yes"},
            )
            assert r_fail.status_code == 200
            assert "not confirmed yet" in r_fail.json()["messages"][0]["text"].lower()
    finally:
        _cleanup_app_state()
        eng.dispose()
