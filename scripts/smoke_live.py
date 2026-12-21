"""End-to-end live deployment smoke test against an active server and TMS sandbox."""

import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta
import json
import os
import sys
import time
from typing import Any
from zoneinfo import ZoneInfo

import httpx

IST = ZoneInfo("Asia/Kolkata")


@dataclass
class CheckResult:
    name: str
    passed: bool
    latency_ms: float | None
    detail: str


def _redact_key(api_key: str) -> str:
    if len(api_key) <= 10:
        return "****"
    return f"{api_key[:6]}...{api_key[-4:]}"


def _next_valid_non_sunday_date(now_ist: datetime | None = None) -> str:
    """Return a valid future IST date (today+1..today+3, skipping Sunday)."""
    today = (now_ist or datetime.now(IST)).date()
    for offset in range(1, 4):
        cand = today + timedelta(days=offset)
        if cand.weekday() != 6:
            return cand.isoformat()
    return today.isoformat()


def _tms_request_with_retry(
    client: httpx.Client,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    json_body: dict[str, Any] | None = None,
) -> httpx.Response:
    for attempt in range(5):
        resp = client.request(method, path, headers=headers, json=json_body)
        if resp.status_code == 429:
            wait_s = float(resp.headers.get("Retry-After", "2") or "2")
            time.sleep(min(max(wait_s, 0.5), 10.0))
            continue
        if resp.status_code >= 500 and attempt < 4:
            time.sleep(1.0 * (attempt + 1))
            continue
        return resp
    return resp


def _create_sandbox_ndr(
    tms_client: httpx.Client,
    tms_headers: dict[str, str],
    reason_code: str,
    language: str,
    customer_name: str,
) -> str:
    resp = _tms_request_with_retry(
        tms_client,
        "POST",
        "/v1/sandbox/ndr",
        headers=tms_headers,
        json_body={
            "reason_code": reason_code,
            "language": language,
            "customer_name": customer_name,
        },
    )
    resp.raise_for_status()
    data = resp.json()
    awb = str(data.get("awb") or (data.get("data") or {}).get("awb") or "").strip()
    if not awb:
        raise RuntimeError(f"Sandbox NDR creation did not return awb (status={resp.status_code})")
    return awb


def _timed_eval_start(
    app_client: httpx.Client, awb: str, tms_api_key: str
) -> tuple[str, list[dict[str, Any]], float]:
    t0 = time.perf_counter()
    resp = app_client.post(
        "/api/eval/conversations",
        json={"awb": awb, "tms_api_key": tms_api_key},
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    resp.raise_for_status()
    body = resp.json()
    return str(body["conversation_id"]), list(body.get("messages") or []), elapsed_ms


def _timed_eval_turn(
    app_client: httpx.Client, conversation_id: str, text: str
) -> tuple[list[dict[str, Any]], float]:
    t0 = time.perf_counter()
    resp = app_client.post(
        f"/api/eval/conversations/{conversation_id}/messages",
        json={"text": text},
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    resp.raise_for_status()
    body = resp.json()
    return list(body.get("messages") or []), elapsed_ms


def _count_timeline_events(shipment_data: dict[str, Any], keyword: str) -> int:
    timeline = shipment_data.get("timeline")
    if not isinstance(timeline, list):
        return 0
    return sum(
        1
        for item in timeline
        if isinstance(item, dict) and keyword in str(item.get("event") or "").lower()
    )


def run_smoke_suite(
    base_url: str,
    *,
    tms_base_url: str,
    ops_user: str | None = None,
    ops_pass: str | None = None,
    timeout: float = 30.0,
) -> list[CheckResult]:
    results: list[CheckResult] = []
    clean_base = base_url.rstrip("/")
    clean_tms = tms_base_url.rstrip("/")

    with (
        httpx.Client(base_url=clean_base, timeout=timeout) as app_client,
        httpx.Client(base_url=clean_tms, timeout=timeout) as tms_client,
    ):
        # 1. Health & UI checks
        t0 = time.perf_counter()
        r_health = app_client.get("/health")
        health_ms = (time.perf_counter() - t0) * 1000.0
        health_json = r_health.json() if r_health.status_code == 200 else {}
        results.append(
            CheckResult(
                "GET /health",
                r_health.status_code == 200 and health_json.get("eval_hooks_enabled") is True,
                health_ms,
                f"HTTP {r_health.status_code} | eval_hooks_enabled={health_json.get('eval_hooks_enabled')}",
            )
        )

        t0 = time.perf_counter()
        r_chat = app_client.get("/chat")
        results.append(
            CheckResult(
                "GET /chat",
                r_chat.status_code == 200 and "text/html" in r_chat.headers.get("content-type", ""),
                (time.perf_counter() - t0) * 1000.0,
                f"HTTP {r_chat.status_code}",
            )
        )

        t0 = time.perf_counter()
        r_root_unauth = app_client.get("/")
        results.append(
            CheckResult(
                "GET / (unauth blocked)",
                r_root_unauth.status_code == 401,
                (time.perf_counter() - t0) * 1000.0,
                f"HTTP {r_root_unauth.status_code}",
            )
        )

        ops_auth = (ops_user, ops_pass) if ops_user and ops_pass else None
        if ops_auth is not None:
            t0 = time.perf_counter()
            r_root_auth = app_client.get("/", auth=ops_auth)
            results.append(
                CheckResult(
                    "GET / (Ops Basic auth)",
                    r_root_auth.status_code == 200,
                    (time.perf_counter() - t0) * 1000.0,
                    f"HTTP {r_root_auth.status_code}",
                )
            )
        else:
            results.append(
                CheckResult(
                    "GET / (Ops Basic auth)",
                    False,
                    None,
                    "Skipped/Missing --ops-user and --ops-pass (needed for Scenario 3 llm_used timeline verification)",
                )
            )

        # 2. Ephemeral TMS tenant creation
        t_resp = _tms_request_with_retry(
            tms_client,
            "POST",
            "/v1/sandbox/tenants",
            json_body={"name": f"smoke-live-{int(time.time())}"},
        )
        t_resp.raise_for_status()
        tms_api_key = str(t_resp.json()["api_key"])
        print(f"Ephemeral TMS tenant key: {_redact_key(tms_api_key)}")
        tms_headers = {"Authorization": f"Bearer {tms_api_key}"}

        # Scenario 1: English reattempt with computed non-Sunday date + repeat "yes" idempotency
        try:
            awb1 = _create_sandbox_ndr(
                tms_client, tms_headers, "CUSTOMER_NOT_REACHABLE", "en", "Smoke User One"
            )
            valid_date = _next_valid_non_sunday_date()
            conv1, msgs0, ms0 = _timed_eval_start(app_client, awb1, tms_api_key)
            print(f"  Scenario 1 opener ({ms0:.1f} ms)")
            msgs1, ms1 = _timed_eval_turn(
                app_client, conv1, f"Please schedule re-attempt on {valid_date} afternoon"
            )
            print(f"  Scenario 1 turn 1 ({ms1:.1f} ms)")
            msgs2, ms2 = _timed_eval_turn(app_client, conv1, "yes")
            print(f"  Scenario 1 turn 2 ({ms2:.1f} ms)")
            msgs3, ms3 = _timed_eval_turn(app_client, conv1, "yes")
            print(f"  Scenario 1 turn 3 duplicate yes ({ms3:.1f} ms)")

            s1_tms = _tms_request_with_retry(
                tms_client, "GET", f"/v1/shipments/{awb1}", headers=tms_headers
            )
            s1_data = s1_tms.json()
            reattempt_events = _count_timeline_events(s1_data, "reattempt")
            next_attempt = s1_data.get("next_attempt") or {}
            ok1 = (
                bool(msgs0)
                and bool(msgs1)
                and bool(msgs2)
                and "confirmed" in msgs2[0]["text"].lower()
                and bool(msgs3)
                and reattempt_events == 1
                and next_attempt.get("date") == valid_date
                and next_attempt.get("slot") == "afternoon"
            )
            results.append(
                CheckResult(
                    "Scenario 1 (EN reattempt + repeat yes)",
                    ok1,
                    ms0 + ms1 + ms2 + ms3,
                    f"awb={awb1} date={valid_date} reattempt_events={reattempt_events} next_attempt={json.dumps(next_attempt)}",
                )
            )
        except Exception as exc:
            results.append(
                CheckResult("Scenario 1 (EN reattempt + repeat yes)", False, None, f"Error: {exc}")
            )

        # Scenario 2: Hinglish address_update with invalid 5-digit pincode then serviceable 400013
        try:
            awb2 = _create_sandbox_ndr(
                tms_client, tms_headers, "ADDRESS_ISSUE", "hinglish", "Smoke User Two"
            )
            conv2, _, ms0 = _timed_eval_start(app_client, awb2, tms_api_key)
            print(f"  Scenario 2 opener ({ms0:.1f} ms)")
            msgs1, ms1 = _timed_eval_turn(
                app_client,
                conv2,
                "Address galat hai. Flat 302, Shanti Apartments, Sector 21, Reliance Fresh ke paas, pincode 41102",
            )
            print(f"  Scenario 2 turn 1 invalid pincode ({ms1:.1f} ms)")
            msgs2, ms2 = _timed_eval_turn(app_client, conv2, "Sorry, 400013 hai")
            print(f"  Scenario 2 turn 2 valid pincode ({ms2:.1f} ms)")
            msgs3, ms3 = _timed_eval_turn(app_client, conv2, "haan")
            print(f"  Scenario 2 turn 3 confirm ({ms3:.1f} ms)")

            s2_tms = _tms_request_with_retry(
                tms_client, "GET", f"/v1/shipments/{awb2}", headers=tms_headers
            )
            s2_data = s2_tms.json()
            addr_events = _count_timeline_events(s2_data, "address")
            updated_pin = (s2_data.get("address") or {}).get("pincode")
            ok2 = (
                bool(msgs1)
                and "6-digit" in msgs1[0]["text"]
                and bool(msgs2)
                and bool(msgs3)
                and addr_events >= 1
                and updated_pin == "400013"
            )
            results.append(
                CheckResult(
                    "Scenario 2 (Hinglish address_update)",
                    ok2,
                    ms0 + ms1 + ms2 + ms3,
                    f"awb={awb2} addr_events={addr_events} pincode={updated_pin}",
                )
            )
        except Exception as exc:
            results.append(
                CheckResult("Scenario 2 (Hinglish address_update)", False, None, f"Error: {exc}")
            )

        # Scenario 3: Free-text Hindi message proving Gemini was actually called (llm_used timeline marker)
        try:
            awb3 = _create_sandbox_ndr(
                tms_client, tms_headers, "CUSTOMER_NOT_REACHABLE", "hi", "Smoke User Three"
            )
            conv3, _, ms0 = _timed_eval_start(app_client, awb3, tms_api_key)
            print(f"  Scenario 3 opener ({ms0:.1f} ms)")
            msgs1, ms1 = _timed_eval_turn(
                app_client, conv3, "भाई मेरा पार्सल कब तक मिल सकता है?"
            )
            print(f"  Scenario 3 turn 1 free-text Hindi ({ms1:.1f} ms)")

            llm_marker_found = False
            timeline_detail = "ops auth missing"
            if ops_auth is not None:
                detail_resp = app_client.get(
                    f"/api/ops/conversations/{conv3}", auth=ops_auth
                )
                if detail_resp.status_code == 200:
                    tl = detail_resp.json().get("timeline") or []
                    llm_events = [
                        ev
                        for ev in tl
                        if ev.get("event_type") == "llm_used"
                        and isinstance(ev.get("metadata"), dict)
                        and ev["metadata"].get("llm_used") is True
                    ]
                    llm_marker_found = len(llm_events) >= 1
                    timeline_detail = (
                        f"llm_used_events={len(llm_events)} reply_len={len(msgs1[0]['text']) if msgs1 else 0}"
                    )
                else:
                    timeline_detail = f"ops detail HTTP {detail_resp.status_code}"

            ok3 = bool(msgs1) and llm_marker_found
            results.append(
                CheckResult(
                    "Scenario 3 (Hindi free-text Gemini llm_used)",
                    ok3,
                    ms0 + ms1,
                    f"awb={awb3} {timeline_detail}",
                )
            )
        except Exception as exc:
            results.append(
                CheckResult("Scenario 3 (Hindi free-text Gemini llm_used)", False, None, f"Error: {exc}")
            )

        # Scenario 4: STOP opt-out (zero replies + TMS opt-out + suppressed follow-up)
        try:
            awb4 = _create_sandbox_ndr(
                tms_client, tms_headers, "CUSTOMER_NOT_REACHABLE", "en", "Smoke User Four"
            )
            conv4, _, ms0 = _timed_eval_start(app_client, awb4, tms_api_key)
            print(f"  Scenario 4 opener ({ms0:.1f} ms)")
            msgs1, ms1 = _timed_eval_turn(app_client, conv4, "STOP")
            print(f"  Scenario 4 turn 1 STOP ({ms1:.1f} ms)")
            msgs2, ms2 = _timed_eval_turn(app_client, conv4, "hello?")
            print(f"  Scenario 4 turn 2 follow-up ({ms2:.1f} ms)")

            s4_tms = _tms_request_with_retry(
                tms_client, "GET", f"/v1/shipments/{awb4}", headers=tms_headers
            )
            s4_data = s4_tms.json()
            opt_events = _count_timeline_events(s4_data, "opt")
            tms_opted_out = bool(s4_data.get("opted_out")) or s4_data.get("status") == "opted_out" or opt_events >= 1
            ok4 = msgs1 == [] and msgs2 == [] and tms_opted_out
            results.append(
                CheckResult(
                    "Scenario 4 (STOP opt-out)",
                    ok4,
                    ms0 + ms1 + ms2,
                    f"awb={awb4} stop_msgs={len(msgs1)} followup_msgs={len(msgs2)} tms_opted_out={tms_opted_out}",
                )
            )
        except Exception as exc:
            results.append(
                CheckResult("Scenario 4 (STOP opt-out)", False, None, f"Error: {exc}")
            )

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Live end-to-end smoke test for Dellivery NDR Rescue.")
    parser.add_argument("--base-url", required=True, help="Deployed or local app base URL.")
    parser.add_argument(
        "--tms-base-url",
        default="https://d2fx6o52qv8n2b.cloudfront.net",
        help="TMS sandbox base URL.",
    )
    parser.add_argument("--ops-user", default=os.getenv("OPS_USERNAME", ""))
    parser.add_argument("--ops-pass", default=os.getenv("OPS_PASSWORD", ""))
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()

    results = run_smoke_suite(
        args.base_url,
        tms_base_url=args.tms_base_url,
        ops_user=args.ops_user or None,
        ops_pass=args.ops_pass or None,
        timeout=args.timeout,
    )

    print("\n=== Live Smoke Test Summary ===")
    print(f"{'Check':46} | {'Status':6} | {'Time(ms)':9} | Detail")
    print("-" * 105)
    all_passed = True
    for item in results:
        status = "PASS" if item.passed else "FAIL"
        if not item.passed:
            all_passed = False
        ms_str = f"{item.latency_ms:.1f}" if item.latency_ms is not None else "n/a"
        print(f"{item.name:46} | {status:6} | {ms_str:>9} | {item.detail}")

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
