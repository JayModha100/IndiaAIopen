"""Offline regression tests for scripts/smoke_live.py safety, Retry-After, and false positives."""

import json
import sys

import httpx
import pytest
from sqlalchemy import create_engine

from scripts import smoke_live as smoke

from scripts.smoke_live import (
    _is_explicit_tms_opted_out,
    _is_positive_confirmation,
    _next_valid_non_sunday_date,
    _tms_request_with_retry,
    format_smoke_report,
    run_smoke_suite,
)


@pytest.fixture(autouse=True)
def local_ops(monkeypatch):
    monkeypatch.setenv("OPS_USERNAME", "ops")
    monkeypatch.setenv("OPS_PASSWORD", "secret-ops")
    monkeypatch.setenv("DATABASE_URL", "sqlite://")


def test_smoke_tms_retry_honors_full_90s_retry_after() -> None:
    calls = {"n": 0}
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "90"}, json={"error": "rate_limit"})
        return httpx.Response(200, json={"api_key": "ephemeral-secret"})

    with httpx.Client(
        base_url="https://tms.example", transport=httpx.MockTransport(handler)
    ) as client:
        resp = _tms_request_with_retry(
            client,
            "POST",
            "/v1/sandbox/tenants",
            json_body={"name": "test"},
            sleep_fn=sleeps.append,
        )

    assert resp.status_code == 200
    assert calls["n"] == 2
    assert sleeps == [90.0]


def test_is_positive_confirmation_covers_all_four_languages_and_rejects_failures() -> None:
    # Exact agent confirmation phrases across en, hinglish, hi, ta
    assert _is_positive_confirmation("Confirmed! Your order (AWB1) re-attempt is scheduled.") is True
    assert _is_positive_confirmation("Confirm ho gaya! Aapka order (AWB1) schedule ho gaya hai.") is True
    assert _is_positive_confirmation("पुष्टि हो गई! आपका ऑर्डर (AWB1) शेड्यूल हो गया है।") is True
    assert _is_positive_confirmation("உறுதி செய்யப்பட்டது! உங்கள் ஆர்டர் (AWB1) பதிவு செய்யப்பட்டது.") is True

    # Failure / system-delay replies across all 4 languages MUST return False
    for failure_reply in (
        "Your request is not confirmed yet due to a temporary system delay.",
        "System delay ke karan aapka request abhi confirm nahi hua hai.",
        "तकनीकी देरी के कारण आपका अनुरोध अभी पक्का नहीं हो पाया है।",
        "தற்காலிக தாமதம் காரணமாக உங்கள் கோரிக்கை இன்னும் உறுதிப்படுத்தப்படவில்லை.",
    ):
        assert _is_positive_confirmation(failure_reply) is False


def test_stop_verification_rejects_missing_messages_truthy_strings_and_ambiguous_events() -> None:
    assert _is_explicit_tms_opted_out({"opted_out": True}) is True
    assert _is_explicit_tms_opted_out({"opted_out": False}) is False
    assert _is_explicit_tms_opted_out({"opted_out": "true"}) is False
    assert _is_explicit_tms_opted_out({"opted_out": "false"}) is False
    assert _is_explicit_tms_opted_out({"opted_out": 1}) is False
    assert _is_explicit_tms_opted_out({"status": "opted_out", "timeline": [{"event": "opted_out"}]}) is False

    # End-to-end Scenario 4 must FAIL when messages key is missing or opted_out is a truthy string
    def tms_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/sandbox/tenants":
            key = "k-stop" if "smoke-stop-" in json.loads(request.content)["name"] else "k-test"
            return httpx.Response(200, json={"api_key": key})
        if request.url.path == "/v1/sandbox/ndr":
            return httpx.Response(200, json={"awb": "SMKSTOP1"})
        if request.url.path.startswith("/v1/shipments/"):
            return httpx.Response(
                200,
                json={
                    "awb": "SMKSTOP1",
                    "opted_out": "false",
                    "status": "opted_out",
                    "timeline": [{"event": "opt_out_ambiguous"}],
                },
            )
        return httpx.Response(404, json={})

    def app_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/health":
            return httpx.Response(200, json={"status": "ok", "eval_hooks_enabled": True})
        if path == "/chat":
            return httpx.Response(200, headers={"content-type": "text/html"}, text="<html></html>")
        if path == "/":
            return httpx.Response(200 if "authorization" in request.headers else 401, json={})
        if path == "/api/eval/conversations":
            return httpx.Response(200, json={"conversation_id": "conv-stop", "messages": [{"text": "Hi"}]})
        if path == "/api/eval/conversations/conv-stop/messages":
            # Missing "messages" field (must NOT be accepted as [])
            return httpx.Response(200, json={})
        return httpx.Response(404, json={})

    with (
        httpx.Client(base_url="https://app.example", transport=httpx.MockTransport(app_handler)) as app_c,
        httpx.Client(base_url="https://tms.example", transport=httpx.MockTransport(tms_handler)) as tms_c,
    ):
        results = run_smoke_suite(
            "https://app.example",
            tms_base_url="https://tms.example",
            app_client=app_c,
            tms_client=tms_c,
            sleep_fn=lambda _: None,
        )

    stop_res = next(r for r in results if r.name == "Scenario 4 (STOP opt-out)")
    assert stop_res.passed is False

    # Also verify Scenario 4 fails if first STOP returns [] instead of 1 confirmation message
    stop_turns = {"n": 0}

    def zero_stop_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/eval/conversations/conv-stop/messages":
            stop_turns["n"] += 1
            return httpx.Response(200, json={"messages": []})
        return app_handler(request)

    with (
        httpx.Client(base_url="https://app.example", transport=httpx.MockTransport(zero_stop_handler)) as app_c2,
        httpx.Client(base_url="https://tms.example", transport=httpx.MockTransport(
            lambda r: tms_handler(r) if r.method == "POST" else httpx.Response(
                200, json={"awb": "SMKSTOP1", "opted_out": True}
            ))) as tms_c2,
    ):
        res_zero = run_smoke_suite(
            "https://app.example",
            tms_base_url="https://tms.example",
            app_client=app_c2,
            tms_client=tms_c2,
            sleep_fn=lambda _: None,
        )
    assert next(r for r in res_zero if r.name == "Scenario 4 (STOP opt-out)").passed is False


@pytest.mark.parametrize("reused_key", [False, True])
def test_smoke_suite_rejects_false_positive_confirmation_and_sanitizes_output(capsys, reused_key) -> None:
    secret_key = "dk_live_supersecret_tenant_key_987654"
    secret_phone = "+919988776655"
    secret_note = "INTERNAL_SECRET_DETAIL_DO_NOT_PRINT"

    awb_counter = {"n": 0}
    stop_key = secret_key if reused_key else "sandbox-stop-only"
    ndr_keys, start_keys, stop_reads, stop_turns = {}, {}, [], []
    valid_date = _next_valid_non_sunday_date()

    def tms_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/sandbox/tenants":
            name = json.loads(request.content)["name"]
            return httpx.Response(200, json={"api_key": stop_key if name.startswith("smoke-stop-") else secret_key})
        if request.url.path == "/v1/sandbox/ndr":
            awb_counter["n"] += 1
            ndr_keys[f"SMK{awb_counter['n']:03d}"] = request.headers["Authorization"]
            return httpx.Response(200, json={"awb": f"SMK{awb_counter['n']:03d}"})
        if request.url.path.startswith("/v1/shipments/"):
            awb = request.url.path.rsplit("/", 1)[-1]
            if awb == "SMK001":
                return httpx.Response(
                    200,
                    json={
                        "awb": awb,
                        "timeline": [{"at": "2026-12-21T10:00:00Z", "event": "reattempt_scheduled"}],
                        "next_attempt": {
                            "date": valid_date,
                            "slot": "afternoon",
                            "driver_phone": secret_phone,
                            "secret_note": secret_note,
                        },
                    },
                )
            if awb == "SMK002":
                return httpx.Response(
                    200,
                    json={
                        "awb": awb,
                        "timeline": [{"at": "2026-12-21T10:00:00Z", "event": "address_updated"}],
                        "address": {"pincode": "400013"},
                    },
                )
            if awb == "SMK004":
                stop_reads.append(request.headers["Authorization"])
                return httpx.Response(200, json={"awb": awb, "opted_out": True})
        return httpx.Response(404, json={})

    turn_counts: dict[str, int] = {}

    def app_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/health":
            return httpx.Response(200, json={"status": "ok", "eval_hooks_enabled": True})
        if path == "/chat":
            return httpx.Response(200, headers={"content-type": "text/html"}, text="<html></html>")
        if path == "/":
            if "authorization" in request.headers:
                return httpx.Response(200, text="<html>ops</html>")
            return httpx.Response(401, json={"detail": "Ops authentication required."})
        if path == "/api/eval/conversations":
            import json as _json

            awb = _json.loads(request.content)["awb"]
            start_keys[awb] = _json.loads(request.content)["tms_api_key"]
            return httpx.Response(200, json={"conversation_id": f"conv-{awb}", "messages": [{"text": "Hi"}]})
        if path.startswith("/api/eval/conversations/") and path.endswith("/messages"):
            conv_id = path.split("/")[4]
            if json.loads(request.content)["text"] == "STOP":
                stop_turns.append(conv_id)
            turn_counts[conv_id] = turn_counts.get(conv_id, 0) + 1
            n = turn_counts[conv_id]
            if conv_id == "conv-SMK001":
                if n == 1:
                    return httpx.Response(200, json={"messages": [{"text": "Please confirm"}]})
                if n == 2:
                    # Subtle false-positive reply containing "confirmed"!
                    return httpx.Response(
                        200,
                        json={
                            "messages": [
                                {
                                    "text": "Your request is not confirmed yet due to a temporary system delay."
                                }
                            ]
                        },
                    )
                return httpx.Response(200, json={"messages": [{"text": "Escalated"}]})
            if conv_id == "conv-SMK002":
                if n == 1:
                    return httpx.Response(200, json={"messages": [{"text": "Send 6-digit pincode"}]})
                if n == 2:
                    return httpx.Response(200, json={"messages": [{"text": "Confirm address?"}]})
                return httpx.Response(200, json={"messages": [{"text": "Confirmed! Updated."}]})
            if conv_id == "conv-SMK003":
                # Simulate unexpected malformed non-JSON error whose raw exception string must not print
                raise httpx.ConnectError(f"Connection failed with key={secret_key}")
            if conv_id == "conv-SMK004":
                if n == 1:
                    return httpx.Response(200, json={"messages": [{"text": "You have been opted out."}]})
                return httpx.Response(200, json={"messages": []})
        if path.startswith("/api/ops/conversations/"):
            conv_id = path.split("/")[-1]
            if conv_id == "conv-SMK001":
                # Conversation is NOT resolved (escalated_ops due to failed writeback)
                return httpx.Response(
                    200,
                    json={"conversation": {"state": "escalated_ops"}, "shipment": {"status": "escalated_ops"}},
                )
            if conv_id == "conv-SMK002":
                return httpx.Response(
                    200,
                    json={"conversation": {"state": "resolved"}, "shipment": {"status": "rescued"}},
                )
        return httpx.Response(404, json={})

    with (
        httpx.Client(base_url="https://app.example", transport=httpx.MockTransport(app_handler)) as app_c,
        httpx.Client(base_url="https://tms.example", transport=httpx.MockTransport(tms_handler)) as tms_c,
    ):
        results = run_smoke_suite(
            "https://app.example",
            tms_base_url="https://tms.example",
            app_client=app_c,
            tms_client=tms_c,
            sleep_fn=lambda _: None,
        )

    captured = capsys.readouterr().out
    report = format_smoke_report(results)
    combined_output = captured + "\n" + report

    # Scenario 1 MUST FAIL on "Your request is not confirmed yet..." + unresolved state
    by_name = {r.name: r for r in results}
    assert by_name["Scenario 1 (EN reattempt + repeat yes)"].passed is False
    assert by_name["Scenario 2 (Hinglish address_update)"].passed is True
    assert by_name["Scenario 3 (Hindi free-text Gemini llm_used)"].passed is False
    if reused_key:
        assert not by_name["Scenario 4 (STOP opt-out)"].passed
        assert not stop_turns and len(ndr_keys) == 6
        assert secret_key not in combined_output
        return
    assert by_name["Scenario 4 (STOP opt-out)"].passed is True
    expected = {f"SMK{i:03d}": stop_key if i == 4 else secret_key for i in range(1, 8)}
    assert start_keys == expected
    assert ndr_keys == {awb: f"Bearer {key}" for awb, key in expected.items()}
    assert stop_reads == [f"Bearer {stop_key}"]
    assert stop_turns == ["conv-SMK004"]
    assert stop_key not in combined_output

    # No partial tenant key, raw exception text, or extra nested next_attempt fields leaked
    assert secret_key not in combined_output
    assert secret_key[:6] not in combined_output
    assert secret_key[-4:] not in combined_output
    assert secret_phone not in combined_output
    assert secret_note not in combined_output


@pytest.mark.parametrize("fault", ["", "early", "no_write", "stale_ops", "wrong_awb"])
def test_rto_confirmation_and_projection(fault):
    confirmed = False

    def handler(req):
        nonlocal confirmed
        path = req.url.path
        if path == "/v1/sandbox/ndr":
            data = {"awb": "RTO-1"}
        elif path == "/api/eval/conversations":
            data = {"conversation_id": "cid"}
        elif path.endswith("/messages"):
            confirmed = b"Yes, cancel it" in req.content
            data = {"messages": [{"text": "Confirmed!" if confirmed else "Cancel?"}]}
        elif path == "/v1/shipments/RTO-1":
            done = fault == "early" or (confirmed and fault != "no_write")
            data = {"awb": "wrong" if fault == "wrong_awb" else "RTO-1",
                    "status": "rto_initiated" if done else "open"}
        else:
            assert req.headers.get("authorization") and path == "/api/ops/conversations/cid"
            data = {"conversation": {"id": "cid", "state": "resolved"},
                    "shipment": {"awb": "RTO-1", "outcome_action": "rto",
                                 "status": "open" if fault == "stale_ops" else "rto_confirmed"}}
        return httpx.Response(200, json=data)

    with httpx.Client(base_url="https://mock.invalid", transport=httpx.MockTransport(handler)) as client:
        result = smoke._rto_check(client, client, {}, "test", smoke._ops_auth(), lambda _: None)
    assert result.passed == (not fault)
    if fault == "early":
        assert not confirmed


@pytest.mark.parametrize("fault", ["", "prompt_tokens", "completion_tokens", "cost_inr",
                                  "missing_row", "wrong_tenant", "wrong_cost", "lost_event", "wrong_id"])
def test_read_only_restart_and_persisted_usage(monkeypatch, fault):
    engine = create_engine("sqlite://")
    with engine.begin() as db:
        db.exec_driver_sql("CREATE TABLE conversations(id, awb, channel, tenant_fingerprint)")
        db.exec_driver_sql("INSERT INTO conversations VALUES ('cid', 'A1', 'eval', 'tenant')")
        db.exec_driver_sql("CREATE TABLE timeline_events(id, conversation_id, awb, event_type)")
        db.exec_driver_sql("INSERT INTO timeline_events VALUES (8, 'cid', 'A1', 'llm_used')")
        db.exec_driver_sql("CREATE TABLE llm_usage_events(conversation_id, awb, tenant_key_hash, "
                           "prompt_tokens, completion_tokens, total_tokens, cost_inr)")
        if fault != "missing_row":
            db.exec_driver_sql("INSERT INTO llm_usage_events VALUES ('cid', 'A1', ?, 10, 5, 15, 0.05)",
                               ("other" if fault == "wrong_tenant" else "tenant",))

    def read(awb):
        with engine.connect() as conn:
            conn.exec_driver_sql("PRAGMA query_only=ON")
            return smoke._usage_row(conn, awb)

    meta = dict(llm_used=True, prompt_tokens=10, completion_tokens=5, total_tokens=15, cost_inr=0.05)
    if fault in meta:
        meta[fault] = 0
    if fault == "wrong_cost":
        meta["cost_inr"] = 0.06
    calls = []

    def handler(req):
        calls.append((req.method, req.url.path))
        assert req.headers["authorization"].startswith("Basic ")
        return httpx.Response(200, json={
            "conversation": dict(id="other" if fault == "wrong_id" else "cid", awb="A1", channel="eval"),
            "shipment": {"awb": "A1"},
            "timeline": [] if fault == "lost_event" else [
                dict(id=8, conversation_id="cid", awb="A1", event_type="llm_used", metadata=meta)],
        })

    client = httpx.Client(base_url="https://mock.invalid", transport=httpx.MockTransport(handler))
    monkeypatch.setattr(httpx, "Client", lambda **kw: client)
    monkeypatch.setattr(smoke, "_read_usage", read)
    monkeypatch.setenv("DATABASE_URL", "postgresql://mock.invalid/test")
    monkeypatch.setattr(sys, "argv", ["smoke", "--base-url", "https://mock.invalid", "--verify-awb", "A1"])
    assert smoke.main() == int(bool(fault))
    assert calls == ([] if fault in {"missing_row", "wrong_tenant"} else [("GET", "/api/ops/conversations/cid")])
    engine.dispose()


@pytest.mark.parametrize("flag", ["--ops-user", "--ops-pass"])
def test_ops_cli_flags_rejected(monkeypatch, flag):
    monkeypatch.setenv("DATABASE_URL", "postgresql://mock.invalid/test")
    monkeypatch.setattr(sys, "argv", ["smoke", "--base-url", "https://mock.invalid", flag, "invalid"])
    monkeypatch.setattr(smoke, "run_smoke_suite", lambda *a, **kw: pytest.fail("Unexpected smoke run"))
    with pytest.raises(SystemExit) as exc:
        smoke.main()
    assert exc.value.code == 2
