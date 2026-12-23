"""Semantic evidence shared by write acknowledgements and shipment snapshots."""

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, ValidationError


class Evidence(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore")

    awb: str | None = None
    status: str | None = None
    ok: bool = True
    success: bool = True
    timeline: list[dict[str, Any]] = Field(default_factory=list)


class Attempt(BaseModel):
    model_config = ConfigDict(strict=True)
    date: str = Field(pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
    slot: str


class Address(BaseModel):
    model_config = ConfigDict(strict=True)
    line1: str
    pincode: str | int


_ALIASES = {"payment_mode": "prepaid", "address": "address_update"}
_EVENTS = {
    "reattempt": {"reattempt", "reattempt_scheduled", "reattempt_requested"},
    "address_update": {"address", "address_update", "address_updated"},
    "prepaid": {"payment_mode", "payment_mode_changed", "payment_mode_updated", "prepaid"},
    "rto": {"rto", "rto_confirmed", "rto_initiated"},
    "opt_out": {"opt_out", "opted_out"},
}


def _norm(value: Any) -> str:
    return " ".join(value.casefold().split()) if isinstance(value, str) else ""


def _valid(data: dict, awb: str) -> bool:
    evidence = Evidence.model_validate(data)
    return (
        data.get("awb", awb) == awb and evidence.ok and evidence.success
        and not data.get("error")
        and _norm(evidence.status) not in {"failed", "error", "rejected", "cancelled", "pending"}
    )


def _match(action: str, awb: str, expected: dict, data: dict) -> bool | None:
    """None means no current evidence. Explicit contradictions veto older history."""
    if not _valid(data, awb):
        return False
    if action == "reattempt":
        candidates = [data[k] for k in ("next_attempt", "reattempt") if k in data]
        for prefix in ("next_attempt_", ""):
            if any(prefix + k in data for k in ("date", "slot")):
                candidates.append({k: data.get(prefix + k) for k in ("date", "slot")})
        if candidates:
            for candidate in candidates:
                attempt = Attempt.model_validate(candidate)
                if (not _valid(candidate, awb)
                        or attempt.date != expected.get("date", expected.get("date_str"))
                        or _norm(attempt.slot) not in {"morning", "afternoon", "evening"}
                        or _norm(attempt.slot) != _norm(expected.get("slot"))):
                    return False
            return True
    elif action == "address_update":
        addresses = [data["address"]] if "address" in data else []
        for prefix in ("address_", ""):
            if any(prefix + k in data for k in ("line1", "pincode")):
                addresses.append({k: data.get(prefix + k) for k in ("line1", "pincode")})
        if addresses:
            for candidate in addresses:
                address = Address.model_validate(candidate)
                pin = str(address.pincode).strip()
                if (not _valid(candidate, awb) or not re.fullmatch(r"[0-9]{6}", pin)
                        or pin != str(expected.get("pincode")).strip()
                        or not _norm(address.line1)
                        or _norm(address.line1) != _norm(expected.get("line1"))):
                    return False
            return True
    elif action == "prepaid":
        modes = [data[k] for k in ("payment_mode", "mode") if k in data]
        if modes:
            return all(_norm(mode) == "prepaid" for mode in modes)
    elif action == "rto":
        if "rto" in data:
            return data["rto"] is True
        if _norm(data.get("status")) in _EVENTS["rto"]:
            return True
    elif action == "opt_out" and "opted_out" in data:
        return data["opted_out"] is True
    return None


def _prepaid_link_sent(data: dict, awb: str, snapshot: bool) -> bool:
    """Verify the switch to payment by link, never settlement of the payment."""
    if (not _valid(data, awb) or data.get("awb") != awb or data.get("status") != "NDR"
            or data.get("opted_out") is not False or "mode" in data):
        return False
    link = data.get("payment_link")
    if not isinstance(link, str) or not link.startswith("https://") or any(c.isspace() for c in link):
        return False
    url = HttpUrl(link)
    if not url.host or url.username or url.password or not (url.path or "").strip("/"):
        return False
    # Direct acknowledgements omit the timeline. Reads must independently
    # corroborate the same link, not just contain a historical payment event.
    if not snapshot and "timeline" not in data:
        return True
    events = data.get("timeline")
    if not events:
        return False
    last = events[-1]
    return (last.get("event") == "PAYMENT_LINK_SENT" and last.get("detail") == link
            and _valid(last, awb) and not {"mode", "payment_mode"}.intersection(last))


def verify_write_outcome(
    intent_type: str, awb: str, payload: dict, response_data: Any, *, snapshot: bool = False,
) -> bool:
    action = _ALIASES.get(intent_type, intent_type)
    if action not in _EVENTS or not isinstance(response_data, dict) or not awb:
        return False
    try:
        if action == "prepaid" and response_data.get("payment_mode") == "PREPAID_PENDING":
            return _prepaid_link_sent(response_data, awb, snapshot)
        direct = _match(action, awb, payload, response_data)
        if direct is not None:
            return direct
        for item in reversed(response_data.get("timeline", [])):
            name = _norm(item.get("event") or item.get("type") or item.get("action")).replace("-", "_")
            if name not in _EVENTS[action]:
                continue
            if not _valid(item, awb):
                return False
            event = dict(item)
            for key in ("data", "details", "payload", "metadata"):
                if key in item:
                    fields = item[key]
                    if not isinstance(fields, dict) or not _valid(fields, awb):
                        return False
                    if any(k in event and event[k] != v for k, v in fields.items()):
                        return False
                    event.update(fields)
            result = _match(action, awb, payload, event)
            if result is not None:
                return result
            return action == "rto" or name == "prepaid"
    except ValidationError:
        return False
    return False
