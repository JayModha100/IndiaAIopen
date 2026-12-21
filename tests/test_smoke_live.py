"""Offline regression tests for scripts/smoke_live.py safety, Retry-After, and false positives."""

import httpx

from scripts.smoke_live import (
    _is_explicit_tms_opted_out,
    _is_positive_confirmation,
    _next_valid_non_sunday_date,
    _tms_request_with_retry,
    format_smoke_report,
    run_smoke_suite,
)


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
            return httpx.Response(200, json={"api_key": "k-test"})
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
            ops_user="ops",
            ops_pass="secret-ops",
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
        httpx.Client(base_url="https://tms.example", transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"awb": "SMKSTOP1", "opted_out": True, "api_key": "k-test"}))) as tms_c2,
    ):
        res_zero = run_smoke_suite(
            "https://app.example",
            tms_base_url="https://tms.example",
            ops_user="ops",
            ops_pass="secret-ops",
            app_client=app_c2,
            tms_client=tms_c2,
            sleep_fn=lambda _: None,
        )
    assert next(r for r in res_zero if r.name == "Scenario 4 (STOP opt-out)").passed is False


def test_smoke_suite_rejects_false_positive_confirmation_and_sanitizes_output(capsys) -> None:
    secret_key = "dk_live_supersecret_tenant_key_987654"
    secret_phone = "+919988776655"
    secret_note = "INTERNAL_SECRET_DETAIL_DO_NOT_PRINT"

    awb_counter = {"n": 0}
    valid_date = _next_valid_non_sunday_date()

    def tms_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/sandbox/tenants":
            return httpx.Response(200, json={"api_key": secret_key})
        if request.url.path == "/v1/sandbox/ndr":
            awb_counter["n"] += 1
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
            return httpx.Response(200, json={"conversation_id": f"conv-{awb}", "messages": [{"text": "Hi"}]})
        if path.startswith("/api/eval/conversations/") and path.endswith("/messages"):
            conv_id = path.split("/")[4]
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
            ops_user="ops",
            ops_pass="secret-ops",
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
    assert by_name["Scenario 4 (STOP opt-out)"].passed is True

    # No partial tenant key, raw exception text, or extra nested next_attempt fields leaked
    assert secret_key not in combined_output
    assert secret_key[:6] not in combined_output
    assert secret_key[-4:] not in combined_output
    assert secret_phone not in combined_output
    assert secret_note not in combined_output
