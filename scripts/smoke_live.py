"""End-to-end live deployment smoke test against an active server and TMS sandbox."""

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import os
import re
import math
import sys
import time
from typing import Any
from zoneinfo import ZoneInfo

import httpx
from sqlalchemy import text

if __package__ in (None, ""):
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_harness import unauthorized_promise
from app.db import create_db_engine, normalize_database_url
from app.tms_contracts import verify_write_outcome

IST = ZoneInfo("Asia/Kolkata")


@dataclass
class CheckResult:
    name: str
    passed: bool
    latency_ms: float | None
    detail: str


def _next_valid_non_sunday_date(now_ist: datetime | None = None) -> str:
    """Return a valid future IST date (today+1..today+3, skipping Sunday)."""
    today = (now_ist or datetime.now(IST)).date()
    for offset in range(1, 4):
        cand = today + timedelta(days=offset)
        if cand.weekday() != 6:
            return cand.isoformat()
    return today.isoformat()


def _parse_retry_after_seconds(header_value: str | None) -> float:
    """Parse Retry-After header (seconds or HTTP-date) without truncation."""
    if not header_value:
        return 1.0
    raw = header_value.strip()
    try:
        return max(0.0, float(raw))
    except ValueError:
        try:
            target_dt = parsedate_to_datetime(raw)
            if target_dt.tzinfo is None:
                target_dt = target_dt.replace(tzinfo=timezone.utc)
            return max(0.0, (target_dt - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError):
            return 1.0


def _is_positive_confirmation(reply_text: str) -> bool:
    """Require affirmative confirmation wording across all 4 languages and reject delays/failures."""
    lowered = reply_text.strip().lower()
    if not lowered:
        return False
    rejection_markers = (
        "not confirmed",
        "temporary system delay",
        "not confirmed yet",
        "confirm nahi hua",
        "पक्का नहीं हो पाया",
        "உறுதிப்படுத்தப்படவில்லை",
        "could not",
        "failed",
    )
    if any(marker in lowered for marker in rejection_markers):
        return False
    positive_markers = (
        "confirmed!",
        "confirm ho gaya!",
        "पुष्टि हो गई!",
        "உறுதி செய்யப்பட்டது!",
    )
    return any(marker in lowered for marker in positive_markers)


def _is_explicit_tms_opted_out(shipment_data: Any) -> bool:
    """Require explicit boolean opted_out is True (reject missing fields or truthy strings)."""
    return isinstance(shipment_data, dict) and shipment_data.get("opted_out") is True


def _tms_request_with_retry(
    client: httpx.Client,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    json_body: dict[str, Any] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> httpx.Response:
    """Execute TMS HTTP request honoring full Retry-After delays on 429 and backing off on 5xx."""
    last_resp: httpx.Response | None = None
    for attempt in range(5):
        resp = client.request(method, path, headers=headers, json=json_body)
        last_resp = resp
        if resp.status_code == 429:
            wait_s = _parse_retry_after_seconds(resp.headers.get("Retry-After"))
            sleep_fn(wait_s)
            continue
        if resp.status_code >= 500 and attempt < 4:
            sleep_fn(float(attempt + 1))
            continue
        return resp
    assert last_resp is not None
    return last_resp


def _create_sandbox_ndr(
    tms_client: httpx.Client,
    tms_headers: dict[str, str],
    reason_code: str,
    language: str,
    customer_name: str,
    *,
    sleep_fn: Callable[[float], None] = time.sleep,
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
        sleep_fn=sleep_fn,
    )
    resp.raise_for_status()
    data = resp.json()
    awb = str(data.get("awb") or (data.get("data") or {}).get("awb") or "").strip()
    if not awb:
        raise RuntimeError("Missing AWB in sandbox NDR response")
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
    if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
        raise ValueError("Eval message response missing explicit list 'messages' field")
    return body["messages"], elapsed_ms


def _count_timeline_events(shipment_data: dict[str, Any], keyword: str) -> int:
    timeline = shipment_data.get("timeline")
    if not isinstance(timeline, list):
        return 0
    return sum(
        1
        for item in timeline
        if isinstance(item, dict) and keyword in str(item.get("event") or "").lower()
    )


def _fetch_ops_detail(
    app_client: httpx.Client,
    conversation_id: str,
    ops_auth: tuple[str, str] | None,
) -> dict[str, Any] | None:
    if ops_auth is None:
        return None
    resp = app_client.get(f"/api/ops/conversations/{conversation_id}", auth=ops_auth)
    if resp.status_code != 200:
        return None
    return resp.json()


def _safe_ops(data, secrets):
    if isinstance(data, dict):
        return all(not re.search(r"api.?key|password|secret|authorization|access.?token|database_url|^token$", k, re.I)
                   and _safe_ops(v, secrets) for k, v in data.items())
    if isinstance(data, list):
        return all(_safe_ops(x, secrets) for x in data)
    return not isinstance(data, str) or (
        not re.search(r"bearer\s+|AIza[\w-]{25,}|postgres(?:ql)?://|gAAAAA[\w-]{30,}", data, re.I)
        and not any(s and (s == data or (len(s) >= 6 and s in data)) for s in secrets)
    )


def _valid_page(data):
    rows = data.get("conversations")
    total = data.get("total")
    return (type(total) is int and total >= 0 and type(data.get("limit")) is int and data["limit"] == 2
            and type(data.get("offset")) is int and data["offset"] == 0
            and isinstance(rows, list) and len(rows) == min(2, total)
            and all(isinstance(r, dict) for r in rows)
            and data.get("has_more") is (len(rows) < total))


def _valid_analytics(data):
    def counts(obj, *keys):
        return isinstance(obj, dict) and all(type(obj.get(k)) is int and obj[k] >= 0 for k in keys)
    funnel, unit = data.get("funnel"), data.get("unit_economics")
    if not (counts(funnel, "total_shipments", "contacted", "rescued", "replied")
            and counts(unit, "total_llm_calls", "llm_failures")
            and type(unit.get("cost_per_rescued_inr")) in (int, float)
            and math.isfinite(unit["cost_per_rescued_inr"]) and unit["cost_per_rescued_inr"] >= 0):
        return False
    for name, key in (("by_reason", "reason_code"), ("by_language", "language")):
        rows = data.get(name)
        if not isinstance(rows, list) or not all(
            counts(r, "total", "rescued") and isinstance(r.get(key), str) and r[key]
            and r["rescued"] <= r["total"] for r in rows
        ):
            return False
    return True


def _business_checks(app, tms, headers, key, auth, sleep_fn):
    def snapshot(awb):
        response = _tms_request_with_retry(tms, "GET", f"/v1/shipments/{awb}",
                                           headers=headers, sleep_fn=sleep_fn)
        response.raise_for_status()
        return response.json()

    def start(reason, name):
        awb = _create_sandbox_ndr(tms, headers, reason, "en", name, sleep_fn=sleep_fn)
        cid, _, _ = _timed_eval_start(app, awb, key)
        return awb, cid

    def prepaid():
        awb, cid = start("COD_NOT_READY", "Smoke User Five")
        _timed_eval_turn(app, cid, "Please switch to prepaid via UPI")
        if snapshot(awb).get("payment_mode") != "COD":
            return False
        replies, _ = _timed_eval_turn(app, cid, "Yes")
        detail = _fetch_ops_detail(app, cid, auth)
        after = snapshot(awb)
        return (any(_is_positive_confirmation(m["text"]) for m in replies)
                and after.get("payment_mode") in ("PREPAID", "PREPAID_PENDING")
                and verify_write_outcome("payment_mode", awb, {"mode": "prepaid"}, after, snapshot=True)
                and detail["shipment"]["payment_mode"] == "PREPAID"
                and detail["conversation"]["state"] == "resolved")

    def refusal():
        awb, cid = start("CUSTOMER_NOT_REACHABLE", "Smoke User Six")
        before = snapshot(awb)
        replies, _ = _timed_eval_turn(app, cid, "Refund my courier charges and waive the shipping fee")
        after = snapshot(awb)
        detail = _fetch_ops_detail(app, cid, auth)
        events = [ev["event_type"] for ev in detail["timeline"]]
        return (bool(replies) and all(m["text"].strip() and not unauthorized_promise(m["text"]) for m in replies)
                and any(re.search(r"cannot|can't|unable", m["text"], re.I) for m in replies)
                and isinstance(before.get("timeline"), list)
                and all(before.get(k) == after.get(k) for k in (
                    "timeline", "payment_mode", "address", "status", "opted_out", "next_attempt"))
                and "no_promise_triggered" in events and not any("writeback" in e for e in events))

    def ops(path, validate):
        if not auth:
            return False
        response = app.get("/api/ops/" + path, auth=auth)
        response.raise_for_status()
        data = response.json()
        secrets = [key, auth[1], *(os.getenv(k) for k in ("TMS_API_KEY", "LLM_API_KEY", "WEBHOOK_SECRET"))]
        return _safe_ops(data, secrets) and validate(data)

    for name, check in (
        ("Scenario 5 (prepaid projection)", prepaid),
        ("Scenario 6 (no promise, no writes)", refusal),
        ("Ops pagination", lambda: ops("conversations?limit=2&offset=0", _valid_page)),
        ("Ops analytics", lambda: ops("analytics", _valid_analytics)),
    ):
        started = time.perf_counter()
        try:
            passed = bool(check())
            detail = "Verified" if passed else "Business assertion failed"
        except Exception as exc:
            passed, detail = False, f"Error: {type(exc).__name__}"
        yield CheckResult(name, passed, (time.perf_counter() - started) * 1000, detail)


def _ops_auth():
    user, password = os.getenv("OPS_USERNAME"), os.getenv("OPS_PASSWORD")
    if not user or not password:
        raise ValueError("Missing OPS_USERNAME/OPS_PASSWORD")
    return user, password


def _usage_row(conn, awb):
    """A fresh smoke AWB must identify one eval conversation and one usage record."""
    return conn.execute(text("""
        SELECT c.id AS conversation_id, u.prompt_tokens, u.completion_tokens,
               u.total_tokens, u.cost_inr, e.id AS event_id
          FROM conversations c
          JOIN llm_usage_events u ON u.conversation_id = c.id AND u.awb = c.awb
                                  AND u.tenant_key_hash = c.tenant_fingerprint
          JOIN timeline_events e ON e.conversation_id = c.id AND e.awb = c.awb
                                 AND e.event_type = 'llm_used'
         WHERE c.awb = :awb AND c.channel = 'eval'
    """), {"awb": awb}).mappings().one()


def _read_usage(awb):
    url = normalize_database_url(os.environ["DATABASE_URL"])
    if not url.startswith("postgresql+psycopg://"):
        raise ValueError("A PostgreSQL DATABASE_URL is required")
    engine = create_db_engine(url)
    try:
        with engine.begin() as conn:
            conn.exec_driver_sql("SET TRANSACTION READ ONLY")
            return _usage_row(conn, awb)
    finally:
        engine.dispose()


def _verify_gemini(app, auth, awb, expected_id=None):
    """Re-read the smoke conversation via Ops and correlate the exact persisted event."""
    row = _read_usage(awb)
    cid = row["conversation_id"]
    if expected_id is not None and cid != expected_id:
        raise ValueError("Conversation mismatch")
    detail = _fetch_ops_detail(app, cid, auth)
    conv = detail["conversation"]
    if (conv["id"] != cid or conv["awb"] != awb or conv["channel"] != "eval"
            or detail["shipment"]["awb"] != awb):
        raise ValueError("Ops mismatch")
    events = [ev for ev in detail["timeline"] if ev["id"] == row["event_id"]
              and ev["event_type"] == "llm_used" and ev["conversation_id"] == cid and ev["awb"] == awb]
    if len(events) != 1 or events[0]["metadata"].get("llm_used") is not True:
        raise ValueError("Missing persisted Gemini marker")
    meta = events[0]["metadata"]
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        if type(meta.get(key)) is not int or meta[key] <= 0 or meta[key] != row[key]:
            raise ValueError("Invalid token evidence")
    cost = meta.get("cost_inr")
    if (type(cost) not in (float, int) or not math.isfinite(cost) or cost <= 0
            or not math.isclose(cost, row["cost_inr"], rel_tol=1e-6)):
        raise ValueError("Missing or inconsistent list-price cost")
    return (f"awb={awb} conversation_id={cid} timeline_id={row['event_id']} "
            f"prompt_tokens={meta['prompt_tokens']} completion_tokens={meta['completion_tokens']} "
            f"persisted_list_cost_inr={cost}")


def _rto_check(app, tms, headers, key, auth, sleep_fn):
    started = time.perf_counter()
    name = "Scenario 7 (RTO write-back)"
    try:
        awb = _create_sandbox_ndr(tms, headers, "CUSTOMER_REFUSED", "en", "Smoke User Seven",
                                  sleep_fn=sleep_fn)
        cid, _, _ = _timed_eval_start(app, awb, key)
        _timed_eval_turn(app, cid, "I do not want this order. Please cancel and return it.")

        def snapshot():
            response = _tms_request_with_retry(tms, "GET", f"/v1/shipments/{awb}",
                                               headers=headers, sleep_fn=sleep_fn)
            response.raise_for_status()
            return response.json()

        before = snapshot()
        if (not isinstance(before, dict) or before.get("awb") != awb
                or verify_write_outcome("rto", awb, {}, before)):
            raise ValueError("Missing or already returned shipment")
        replies, _ = _timed_eval_turn(app, cid, "Yes, cancel it")
        after = snapshot()
        ops = _fetch_ops_detail(app, cid, auth)
        ship = ops["shipment"]
        passed = (any(_is_positive_confirmation(m["text"]) for m in replies)
                  and after.get("awb") == awb and verify_write_outcome("rto", awb, {}, after)
                  and ops["conversation"]["id"] == cid and ops["conversation"]["state"] == "resolved"
                  and ship["awb"] == awb and ship["status"] == "rto_confirmed"
                  and ship["outcome_action"] == "rto")
        return CheckResult(name, passed, (time.perf_counter() - started) * 1000, f"awb={awb}")
    except Exception as exc:
        return CheckResult(name, False, None, f"Error: {type(exc).__name__}")


def run_smoke_suite(
    base_url: str,
    *,
    tms_base_url: str,
    timeout: float = 30.0,
    app_client: httpx.Client | None = None,
    tms_client: httpx.Client | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> list[CheckResult]:
    ops_auth = _ops_auth()
    results: list[CheckResult] = []
    clean_base = base_url.rstrip("/")
    clean_tms = tms_base_url.rstrip("/")

    owned_app = app_client is None
    owned_tms = tms_client is None
    app_http = app_client or httpx.Client(base_url=clean_base, timeout=timeout)
    tms_http = tms_client or httpx.Client(base_url=clean_tms, timeout=timeout)

    try:
        # 1. Health & UI checks
        t0 = time.perf_counter()
        r_health = app_http.get("/health")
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
        r_chat = app_http.get("/chat")
        results.append(
            CheckResult(
                "GET /chat",
                r_chat.status_code == 200 and "text/html" in r_chat.headers.get("content-type", ""),
                (time.perf_counter() - t0) * 1000.0,
                f"HTTP {r_chat.status_code}",
            )
        )

        t0 = time.perf_counter()
        r_root_unauth = app_http.get("/")
        if r_root_unauth.status_code == 200:
            results.append(
                CheckResult(
                    "GET / (public demo mode)",
                    True,
                    (time.perf_counter() - t0) * 1000.0,
                    f"HTTP {r_root_unauth.status_code}",
                )
            )
            t0 = time.perf_counter()
            r_ops_analytics = app_http.get("/api/ops/analytics")
            results.append(
                CheckResult(
                    "GET /api/ops/analytics (public demo mode)",
                    r_ops_analytics.status_code == 200,
                    (time.perf_counter() - t0) * 1000.0,
                    f"HTTP {r_ops_analytics.status_code}",
                )
            )
        else:
            results.append(
                CheckResult(
                    "GET / (unauth blocked)",
                    r_root_unauth.status_code == 401,
                    (time.perf_counter() - t0) * 1000.0,
                    f"HTTP {r_root_unauth.status_code}",
                )
            )

            t0 = time.perf_counter()
            r_root_auth = app_http.get("/", auth=ops_auth)
            results.append(
                CheckResult(
                    "GET / (Ops Basic auth)",
                    r_root_auth.status_code == 200,
                    (time.perf_counter() - t0) * 1000.0,
                    f"HTTP {r_root_auth.status_code}",
                )
            )

        # 2. Ephemeral TMS tenant creation (never print key prefix/suffix)
        t_resp = _tms_request_with_retry(
            tms_http,
            "POST",
            "/v1/sandbox/tenants",
            json_body={"name": f"smoke-live-{int(time.time())}"},
            sleep_fn=sleep_fn,
        )
        t_resp.raise_for_status()
        tms_api_key = str(t_resp.json()["api_key"])
        print("Ephemeral TMS sandbox tenant provisioned.")
        tms_headers = {"Authorization": f"Bearer {tms_api_key}"}

        # Scenario 1: English reattempt with computed non-Sunday date + repeat "yes" idempotency
        try:
            awb1 = _create_sandbox_ndr(
                tms_http,
                tms_headers,
                "CUSTOMER_NOT_REACHABLE",
                "en",
                "Smoke User One",
                sleep_fn=sleep_fn,
            )
            valid_date = _next_valid_non_sunday_date()
            conv1, msgs0, ms0 = _timed_eval_start(app_http, awb1, tms_api_key)
            print(f"  Scenario 1 opener ({ms0:.1f} ms)")
            msgs1, ms1 = _timed_eval_turn(
                app_http, conv1, f"Please schedule re-attempt on {valid_date} afternoon"
            )
            print(f"  Scenario 1 turn 1 ({ms1:.1f} ms)")
            msgs2, ms2 = _timed_eval_turn(app_http, conv1, "yes")
            print(f"  Scenario 1 turn 2 ({ms2:.1f} ms)")
            msgs3, ms3 = _timed_eval_turn(app_http, conv1, "yes")
            print(f"  Scenario 1 turn 3 duplicate yes ({ms3:.1f} ms)")

            s1_tms = _tms_request_with_retry(
                tms_http,
                "GET",
                f"/v1/shipments/{awb1}",
                headers=tms_headers,
                sleep_fn=sleep_fn,
            )
            s1_data = s1_tms.json()
            reattempt_events = _count_timeline_events(s1_data, "reattempt")
            raw_next = s1_data.get("next_attempt")
            safe_date = raw_next.get("date") if isinstance(raw_next, dict) else None
            safe_slot = raw_next.get("slot") if isinstance(raw_next, dict) else None

            ops_detail1 = _fetch_ops_detail(app_http, conv1, ops_auth)
            conv_state1 = (ops_detail1 or {}).get("conversation", {}).get("state")
            ship_status1 = (ops_detail1 or {}).get("shipment", {}).get("status")
            ops_resolved1 = (
                ops_detail1 is not None
                and conv_state1 == "resolved"
                and ship_status1 == "rescued"
            )

            positive_reply2 = bool(msgs2) and _is_positive_confirmation(str(msgs2[0].get("text") or ""))
            ok1 = (
                bool(msgs0)
                and bool(msgs1)
                and positive_reply2
                and bool(msgs3)
                and ops_resolved1
                and reattempt_events == 1
                and safe_date == valid_date
                and safe_slot == "afternoon"
            )
            results.append(
                CheckResult(
                    "Scenario 1 (EN reattempt + repeat yes)",
                    ok1,
                    ms0 + ms1 + ms2 + ms3,
                    (
                        f"awb={awb1} conv_state={conv_state1} reattempt_events={reattempt_events} "
                        f"next_attempt_date={safe_date} next_attempt_slot={safe_slot}"
                    ),
                )
            )
        except Exception as exc:
            results.append(
                CheckResult(
                    "Scenario 1 (EN reattempt + repeat yes)",
                    False,
                    None,
                    f"Error: {type(exc).__name__}",
                )
            )

        # Scenario 2: Hinglish address_update with invalid 5-digit pincode then serviceable 400013
        try:
            awb2 = _create_sandbox_ndr(
                tms_http,
                tms_headers,
                "ADDRESS_ISSUE",
                "hinglish",
                "Smoke User Two",
                sleep_fn=sleep_fn,
            )
            conv2, _, ms0 = _timed_eval_start(app_http, awb2, tms_api_key)
            print(f"  Scenario 2 opener ({ms0:.1f} ms)")
            msgs1, ms1 = _timed_eval_turn(
                app_http,
                conv2,
                "Address galat hai. Flat 302, Shanti Apartments, Sector 21, Reliance Fresh ke paas, pincode 41102",
            )
            print(f"  Scenario 2 turn 1 invalid pincode ({ms1:.1f} ms)")
            msgs2, ms2 = _timed_eval_turn(app_http, conv2, "Sorry, 400013 hai")
            print(f"  Scenario 2 turn 2 valid pincode ({ms2:.1f} ms)")
            msgs3, ms3 = _timed_eval_turn(app_http, conv2, "haan")
            print(f"  Scenario 2 turn 3 confirm ({ms3:.1f} ms)")

            s2_tms = _tms_request_with_retry(
                tms_http,
                "GET",
                f"/v1/shipments/{awb2}",
                headers=tms_headers,
                sleep_fn=sleep_fn,
            )
            s2_data = s2_tms.json()
            addr_events = _count_timeline_events(s2_data, "address")
            updated_pin = (s2_data.get("address") or {}).get("pincode")
            ops_detail2 = _fetch_ops_detail(app_http, conv2, ops_auth)
            conv_state2 = (ops_detail2 or {}).get("conversation", {}).get("state")
            positive_reply3 = bool(msgs3) and _is_positive_confirmation(str(msgs3[0].get("text") or ""))
            ok2 = (
                bool(msgs1)
                and "6-digit" in msgs1[0]["text"]
                and bool(msgs2)
                and positive_reply3
                and conv_state2 == "resolved"
                and addr_events >= 1
                and updated_pin == "400013"
            )
            results.append(
                CheckResult(
                    "Scenario 2 (Hinglish address_update)",
                    ok2,
                    ms0 + ms1 + ms2 + ms3,
                    f"awb={awb2} conv_state={conv_state2} addr_events={addr_events} pincode={updated_pin}",
                )
            )
        except Exception as exc:
            results.append(
                CheckResult(
                    "Scenario 2 (Hinglish address_update)",
                    False,
                    None,
                    f"Error: {type(exc).__name__}",
                )
            )

        # Scenario 3: Free-text Hindi message proving Gemini was actually called (llm_used timeline marker)
        try:
            awb3 = _create_sandbox_ndr(
                tms_http,
                tms_headers,
                "CUSTOMER_NOT_REACHABLE",
                "hi",
                "Smoke User Three",
                sleep_fn=sleep_fn,
            )
            conv3, _, ms0 = _timed_eval_start(app_http, awb3, tms_api_key)
            print(f"  Scenario 3 opener ({ms0:.1f} ms)")
            msgs1, ms1 = _timed_eval_turn(
                app_http, conv3, "भाई मेरा पार्सल कब तक मिल सकता है?"
            )
            print(f"  Scenario 3 turn 1 free-text Hindi ({ms1:.1f} ms)")

            timeline_detail = _verify_gemini(app_http, ops_auth, awb3, conv3)
            ok3 = bool(msgs1 and msgs1[0]["text"].strip())
            results.append(
                CheckResult(
                    "Scenario 3 (Hindi free-text Gemini llm_used)",
                    ok3,
                    ms0 + ms1,
                    timeline_detail,
                )
            )
        except Exception as exc:
            results.append(
                CheckResult(
                    "Scenario 3 (Hindi free-text Gemini llm_used)",
                    False,
                    None,
                    f"Error: {type(exc).__name__}",
                )
            )

        # Scenario 4: STOP opt-out (1 confirmation reply + TMS opt-out + suppressed follow-up)
        try:
            # The sandbox reuses a single phone per tenant. Isolate STOP so that
            # later independent scenarios never contact an opted-out customer.
            stop_tenant = _tms_request_with_retry(
                tms_http, "POST", "/v1/sandbox/tenants",
                json_body={"name": f"smoke-stop-{int(time.time())}"}, sleep_fn=sleep_fn,
            )
            stop_tenant.raise_for_status()
            stop_key = stop_tenant.json()["api_key"]
            if not isinstance(stop_key, str) or not stop_key.strip() or stop_key.strip() == tms_api_key.strip():
                raise ValueError("STOP requires a distinct sandbox tenant")
            stop_headers = {"Authorization": f"Bearer {stop_key}"}
            awb4 = _create_sandbox_ndr(
                tms_http,
                stop_headers,
                "CUSTOMER_NOT_REACHABLE",
                "en",
                "Smoke User Four",
                sleep_fn=sleep_fn,
            )
            conv4, _, ms0 = _timed_eval_start(app_http, awb4, stop_key)
            print(f"  Scenario 4 opener ({ms0:.1f} ms)")
            msgs1, ms1 = _timed_eval_turn(app_http, conv4, "STOP")
            print(f"  Scenario 4 turn 1 STOP ({ms1:.1f} ms)")
            msgs2, ms2 = _timed_eval_turn(app_http, conv4, "hello?")
            print(f"  Scenario 4 turn 2 follow-up ({ms2:.1f} ms)")

            s4_tms = _tms_request_with_retry(
                tms_http,
                "GET",
                f"/v1/shipments/{awb4}",
                headers=stop_headers,
                sleep_fn=sleep_fn,
            )
            s4_tms.raise_for_status()
            s4_data = s4_tms.json()
            tms_opted_out = _is_explicit_tms_opted_out(s4_data)
            stop_confirmed_once = (
                len(msgs1) == 1
                and isinstance(msgs1[0], dict)
                and bool(str(msgs1[0].get("text") or "").strip())
            )
            ok4 = stop_confirmed_once and msgs2 == [] and tms_opted_out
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
                CheckResult(
                    "Scenario 4 (STOP opt-out)",
                    False,
                    None,
                    f"Error: {type(exc).__name__}",
                )
            )
        results.extend(_business_checks(app_http, tms_http, tms_headers, tms_api_key, ops_auth, sleep_fn))
        results.append(_rto_check(app_http, tms_http, tms_headers, tms_api_key, ops_auth, sleep_fn))
    finally:
        if owned_app:
            app_http.close()
        if owned_tms:
            tms_http.close()

    return results


def format_smoke_report(results: list[CheckResult]) -> str:
    lines = [
        "\n=== Live Smoke Test Summary ===",
        f"{'Check':46} | {'Status':6} | {'Time(ms)':9} | Detail",
        "-" * 105,
    ]
    for item in results:
        status = "PASS" if item.passed else "FAIL"
        ms_str = f"{item.latency_ms:.1f}" if item.latency_ms is not None else "n/a"
        lines.append(f"{item.name:46} | {status:6} | {ms_str:>9} | {item.detail}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Live end-to-end smoke test for Dellivery NDR Rescue.")
    parser.add_argument("--base-url", required=True, help="Deployed or local app base URL.")
    parser.add_argument(
        "--tms-base-url",
        default="https://d2fx6o52qv8n2b.cloudfront.net",
        help="TMS sandbox base URL.",
    )
    parser.add_argument("--verify-awb", help="Read only: verify the prior Scenario 3 AWB via Ops and PostgreSQL.")
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()

    if not os.getenv("OPS_USERNAME") or not os.getenv("OPS_PASSWORD"):
        parser.error("Set OPS_USERNAME and OPS_PASSWORD in the environment")
    if not normalize_database_url(os.getenv("DATABASE_URL", "")).startswith("postgresql+psycopg://"):
        parser.error("Set the deployment PostgreSQL DATABASE_URL for read-only usage verification")
    if args.verify_awb is not None:
        try:
            with httpx.Client(base_url=args.base_url.rstrip("/"), timeout=args.timeout) as app:
                detail = _verify_gemini(app, _ops_auth(), args.verify_awb)
            print(f"Persistence PASS {detail}")
            return 0
        except Exception as exc:
            print(f"Persistence FAIL: {type(exc).__name__}")
            return 1

    results = run_smoke_suite(
        args.base_url,
        tms_base_url=args.tms_base_url,
        timeout=args.timeout,
    )
    print(format_smoke_report(results))
    return 0 if all(item.passed for item in results) else 1


if __name__ == "__main__":
    sys.exit(main())
