"""Live sandbox probe script using raw httpx (without tms_client or ledger)."""

from datetime import datetime, timedelta
import json
import time
import uuid
from zoneinfo import ZoneInfo

import httpx

from app.config import settings

IST = ZoneInfo("Asia/Kolkata")

_SAFE_MUTATION_FIELDS = ("awb", "status", "next_attempt", "payment_mode", "opted_out", "error")
_SAFE_TIMELINE_DETAIL_EVENTS = frozenset({"DELIVERY_FAILED", "REATTEMPT_SCHEDULED"})
_SAFE_PINCODE_FIELDS = ("pincode", "valid", "serviceable", "error")


def _next_valid_ist_date() -> str:
    """Return tomorrow (or next non-Sunday within +3 days) in IST as YYYY-MM-DD."""
    today = datetime.now(IST).date()
    for offset in range(1, 4):
        candidate = today + timedelta(days=offset)
        if candidate.weekday() != 6:
            return candidate.isoformat()
    return today.isoformat()


def _past_slot_for_today(now_ist: datetime) -> tuple[str, str]:
    """Return (today_ist_YYYY-MM-DD, a slot that has already passed or morning note)."""
    today_str = now_ist.date().isoformat()
    if now_ist.hour >= 16:
        return today_str, "afternoon"
    return today_str, "morning"


def _sanitize_mutation_response(resp: httpx.Response) -> str:
    """Allowlist only non-PII fields from a mutation response."""
    try:
        data = resp.json()
    except ValueError:
        return json.dumps({"non_json_status": resp.status_code})
    if not isinstance(data, dict):
        return json.dumps({"unexpected_type": type(data).__name__})
    sanitized = {k: data[k] for k in _SAFE_MUTATION_FIELDS if k in data}
    return json.dumps(sanitized, separators=(",", ":"))


def _sanitize_timeline(timeline: object) -> list[dict]:
    """Allowlist only non-PII timeline fields (no customer address/phone)."""
    if not isinstance(timeline, list):
        return []
    sanitized: list[dict] = []
    for item in timeline:
        if not isinstance(item, dict):
            continue
        event_name = item.get("event")
        entry = {"at": item.get("at"), "event": event_name}
        if event_name in _SAFE_TIMELINE_DETAIL_EVENTS and "detail" in item:
            entry["detail"] = item["detail"]
        sanitized.append(entry)
    return sanitized


def _sanitize_pincode_response(resp: httpx.Response) -> str:
    """Allowlist only non-PII fields from a pincode serviceability response."""
    try:
        data = resp.json()
    except ValueError:
        return json.dumps({"non_json_status": resp.status_code})
    if not isinstance(data, dict):
        return json.dumps({"unexpected_type": type(data).__name__})
    sanitized = {k: data[k] for k in _SAFE_PINCODE_FIELDS if k in data}
    return json.dumps(sanitized, separators=(",", ":"))


def _request_setup_with_retry(
    client: httpx.Client,
    method: str,
    path: str,
    headers: dict[str, str] | None = None,
    json_body: dict | None = None,
) -> httpx.Response:
    """Minimal retry wrapper ONLY for setup/inspection calls if sandbox injects 5xx."""
    for attempt in range(5):
        resp = client.request(method, path, headers=headers, json=json_body)
        if resp.status_code < 500:
            return resp
        time.sleep(0.5 * (2**attempt))
    return resp


def _create_fresh_ndr(client: httpx.Client, auth_headers: dict[str, str], label: str) -> str:
    resp = _request_setup_with_retry(
        client,
        "POST",
        "/v1/sandbox/ndr",
        headers=auth_headers,
        json_body={
            "reason_code": "FUTURE_DELIVERY_REQUESTED",
            "language": "en",
            "customer_name": f"Probe {label}",
        },
    )
    resp.raise_for_status()
    return resp.json()["awb"]


def _get_sanitized_timeline(
    client: httpx.Client, auth_headers: dict[str, str], awb: str
) -> tuple[int, int, list[dict]]:
    resp = _request_setup_with_retry(
        client, "GET", f"/v1/shipments/{awb}", headers=auth_headers
    )
    data = resp.json()
    timeline = _sanitize_timeline(data.get("timeline", []))
    return resp.status_code, len(timeline), timeline


def main() -> None:
    base_url = settings.tms_base_url
    now_ist = datetime.now(IST)
    valid_date = _next_valid_ist_date()

    print(f"Sandbox Base URL: {base_url}")
    print(f"Current IST Time: {now_ist.isoformat()}")

    with httpx.Client(base_url=base_url, timeout=20.0) as client:
        tenant_resp = _request_setup_with_retry(
            client, "POST", "/v1/sandbox/tenants", json_body={"name": "step2-probe"}
        )
        tenant_resp.raise_for_status()
        tenant_data = tenant_resp.json()
        api_key = tenant_data["api_key"]
        auth_headers = {"Authorization": f"Bearer {api_key}"}
        print(
            "Ephemeral Tenant:",
            json.dumps(
                {
                    "tenant_id": tenant_data.get("tenant_id"),
                    "api_key": "<redacted>",
                    "ndr_events": tenant_data.get("ndr_events"),
                }
            ),
        )

        # Probe A: Same Idempotency-Key + same body on a fresh NDR
        awb_a = _create_fresh_ndr(client, auth_headers, "A")
        key_a = str(uuid.uuid4())
        body_a = {"date": valid_date, "slot": "morning", "note": "probe-a"}
        print(f"\n=== Probe A (Same Key, Same Body) | AWB={awb_a} | Key={key_a} ===")
        r_a1 = client.post(
            f"/v1/shipments/{awb_a}/reattempt",
            headers={**auth_headers, "Idempotency-Key": key_a},
            json=body_a,
        )
        print(f"Call 1: HTTP {r_a1.status_code} | {_sanitize_mutation_response(r_a1)}")
        r_a2 = client.post(
            f"/v1/shipments/{awb_a}/reattempt",
            headers={**auth_headers, "Idempotency-Key": key_a},
            json=body_a,
        )
        print(f"Call 2: HTTP {r_a2.status_code} | {_sanitize_mutation_response(r_a2)}")
        s_a, cnt_a, tl_a = _get_sanitized_timeline(client, auth_headers, awb_a)
        print(
            f"GET /v1/shipments/{awb_a}: HTTP {s_a} | timeline_count={cnt_a} | timeline={json.dumps(tl_a)}"
        )

        # Probe B: Same Idempotency-Key + different body on a fresh NDR
        awb_b = _create_fresh_ndr(client, auth_headers, "B")
        key_b = str(uuid.uuid4())
        body_b1 = {"date": valid_date, "slot": "morning", "note": "probe-b1"}
        body_b2 = {"date": valid_date, "slot": "evening", "note": "probe-b2"}
        print(f"\n=== Probe B (Same Key, Different Body) | AWB={awb_b} | Key={key_b} ===")
        r_b1 = client.post(
            f"/v1/shipments/{awb_b}/reattempt",
            headers={**auth_headers, "Idempotency-Key": key_b},
            json=body_b1,
        )
        print(
            f"Call 1 (slot=morning): HTTP {r_b1.status_code} | {_sanitize_mutation_response(r_b1)}"
        )
        r_b2 = client.post(
            f"/v1/shipments/{awb_b}/reattempt",
            headers={**auth_headers, "Idempotency-Key": key_b},
            json=body_b2,
        )
        print(
            f"Call 2 (slot=evening): HTTP {r_b2.status_code} | {_sanitize_mutation_response(r_b2)}"
        )
        s_b, cnt_b, tl_b = _get_sanitized_timeline(client, auth_headers, awb_b)
        print(
            f"GET /v1/shipments/{awb_b}: HTTP {s_b} | timeline_count={cnt_b} | timeline={json.dumps(tl_b)}"
        )

        # Probe C: Re-attempt for IST today with a slot that has already passed
        awb_c = _create_fresh_ndr(client, auth_headers, "C")
        today_str, past_slot = _past_slot_for_today(now_ist)
        key_c = str(uuid.uuid4())
        body_c = {"date": today_str, "slot": past_slot, "note": "probe-c-past-slot"}
        print(
            f"\n=== Probe C (Today IST + Passed Slot) | AWB={awb_c} | date={today_str} | slot={past_slot} ==="
        )
        r_c = client.post(
            f"/v1/shipments/{awb_c}/reattempt",
            headers={**auth_headers, "Idempotency-Key": key_c},
            json=body_c,
        )
        print(f"Call 1: HTTP {r_c.status_code} | {_sanitize_mutation_response(r_c)}")

        # Probe D: Pincode responses for serviceable, non-serviceable, and unknown pincodes
        print("\n=== Probe D (Pincode Serviceability Responses) ===")
        for label, pin in [
            ("serviceable (400013)", "400013"),
            ("non-serviceable (110001)", "110001"),
            ("unknown (999999)", "999999"),
        ]:
            r_pin = _request_setup_with_retry(
                client, "GET", f"/v1/pincodes/{pin}", headers=auth_headers
            )
            print(f"{label}: HTTP {r_pin.status_code} | {_sanitize_pincode_response(r_pin)}")


if __name__ == "__main__":
    main()
