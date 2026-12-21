"""Regression tests ensuring scripts.probe_tms never leaks PII or free-text details."""

import json

import httpx

from scripts.probe_tms import (
    _sanitize_mutation_response,
    _sanitize_pincode_response,
    _sanitize_timeline,
)

_SYNTHETIC_PHONE = "9876543210"
_SYNTHETIC_ADDRESS = "221B Baker Street, Indiranagar"
_SYNTHETIC_NAME = "Aarav Sharma"


def test_sanitize_mutation_response_strips_pii_and_nested_free_text() -> None:
    payload = {
        "awb": "DLVS1234",
        "status": "REATTEMPT_SCHEDULED",
        "payment_mode": "COD",
        "opted_out": False,
        "payment_link": "https://pay.example/secret",
        "customer": {"name": _SYNTHETIC_NAME, "phone": _SYNTHETIC_PHONE},
        "address": {"line1": _SYNTHETIC_ADDRESS, "city": "Bengaluru", "pincode": "560038"},
        "next_attempt": {
            "date": "2026-12-22",
            "slot": "morning",
            "courier_note": f"Call {_SYNTHETIC_PHONE} at {_SYNTHETIC_ADDRESS}",
        },
        "error": {
            "code": "BAD_SLOT",
            "message": f"Rejected for {_SYNTHETIC_NAME} ({_SYNTHETIC_PHONE}) at {_SYNTHETIC_ADDRESS}",
        },
    }
    resp = httpx.Response(200, json=payload)
    out = _sanitize_mutation_response(resp)

    assert _SYNTHETIC_PHONE not in out
    assert _SYNTHETIC_ADDRESS not in out
    assert _SYNTHETIC_NAME not in out
    assert "payment_link" not in out
    assert "courier_note" not in out

    parsed = json.loads(out)
    assert parsed == {
        "awb": "DLVS1234",
        "status": "REATTEMPT_SCHEDULED",
        "payment_mode": "COD",
        "opted_out": False,
        "next_attempt": {"date": "2026-12-22", "slot": "morning"},
        "error": {"code": "BAD_SLOT"},
    }


def test_sanitize_pincode_response_strips_error_message_and_extra_fields() -> None:
    payload = {
        "pincode": "400013",
        "valid": True,
        "serviceable": False,
        "address": _SYNTHETIC_ADDRESS,
        "error": {
            "code": "NOT_SERVICEABLE",
            "message": f"Address {_SYNTHETIC_ADDRESS}, phone {_SYNTHETIC_PHONE} unserviceable",
        },
    }
    resp = httpx.Response(200, json=payload)
    out = _sanitize_pincode_response(resp)

    assert _SYNTHETIC_PHONE not in out
    assert _SYNTHETIC_ADDRESS not in out
    assert json.loads(out) == {
        "pincode": "400013",
        "valid": True,
        "serviceable": False,
        "error": {"code": "NOT_SERVICEABLE"},
    }


def test_sanitize_timeline_excludes_free_text_detail() -> None:
    timeline = [
        {
            "at": "2026-12-21T10:00:00Z",
            "event": "DELIVERY_FAILED",
            "detail": f"Customer {_SYNTHETIC_NAME} unreachable at {_SYNTHETIC_PHONE}",
        },
        {
            "at": "2026-12-21T10:05:00Z",
            "event": "ADDRESS_UPDATED",
            "detail": f"{_SYNTHETIC_ADDRESS} | phone {_SYNTHETIC_PHONE}",
        },
    ]
    out = json.dumps(_sanitize_timeline(timeline))

    assert _SYNTHETIC_PHONE not in out
    assert _SYNTHETIC_ADDRESS not in out
    assert _SYNTHETIC_NAME not in out
    assert "detail" not in out
    assert json.loads(out) == [
        {"at": "2026-12-21T10:00:00Z", "event": "DELIVERY_FAILED"},
        {"at": "2026-12-21T10:05:00Z", "event": "ADDRESS_UPDATED"},
    ]
