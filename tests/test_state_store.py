"""Unit tests for persistent state store, opt-out gates, timeline, and Ops metrics."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import pytest

from app.db import create_db_engine, create_session_factory, init_db
from app.models import Conversation, Shipment
from app.state_store import (
    CustomerOptedOutError,
    TenantMismatchError,
    add_message,
    append_timeline_event,
    close_conversation,
    create_conversation,
    get_ops_metrics,
    get_shipment_timeline,
    is_phone_opted_out,
    mark_shipment_address_corrected,
    serialize_conversation,
    upsert_shipment_from_ndr,
)


def _setup_db(tmp_path: Path):
    eng = create_db_engine(f"sqlite:///{tmp_path / 'state_test.db'}")
    init_db(eng)
    return create_session_factory(eng), eng


def _sample_ndr(
    awb: str = "DLV100",
    *,
    attempt_no: int = 1,
    attempted_at: str = "2026-12-21T10:00:00Z",
    phone: str = "9876543210",
    reason_code: str = "ADDRESS_ISSUE",
    line1: str = "108, Civil Lines",
) -> dict:
    return {
        "ndr_id": f"NDR-{awb}",
        "awb": awb,
        "brand": "Wakefit",
        "reason_code": reason_code,
        "courier_remark": "Address incomplete",
        "attempt_no": attempt_no,
        "attempted_at": attempted_at,
        "payment_mode": "COD",
        "cod_amount": 499,
        "customer": {
            "name": "Riya Verma",
            "phone": phone,
            "preferred_language": "en",
        },
        "address": {
            "line1": line1,
            "landmark": "Near Metro",
            "city": "Mumbai",
            "pincode": "400013",
        },
        "items": [{"sku": "SKU1", "name": "Pillow", "qty": 1}],
    }


def test_persistence_and_idempotent_ndr_upsert(tmp_path: Path) -> None:
    SessionFactory, eng = _setup_db(tmp_path)
    try:
        with SessionFactory() as s1:
            ship = upsert_shipment_from_ndr(s1, _sample_ndr("DLV1"))
            assert ship.status == "open"
            ship2 = upsert_shipment_from_ndr(s1, _sample_ndr("DLV1"))
            assert ship2.awb == "DLV1"

        with SessionFactory() as s2:
            tl = get_shipment_timeline(s2, "DLV1")
            assert [e.event_type for e in tl] == ["ndr_ingested"]
    finally:
        eng.dispose()


def test_upsert_preserves_status_outcome_corrected_address_and_reopens_on_higher_attempt(
    tmp_path: Path,
) -> None:
    SessionFactory, eng = _setup_db(tmp_path)
    try:
        with SessionFactory() as s:
            upsert_shipment_from_ndr(s, _sample_ndr("DLV2", attempt_no=1))
            conv = create_conversation(s, "DLV2", eval_tms_api_key="eval-secret-key")
            mark_shipment_address_corrected(
                s,
                "DLV2",
                line1="Flat 302, Shanti Apartments",
                landmark="SBI ATM",
                pincode="560038",
            )
            close_conversation(
                s,
                conv.id,
                "resolved",
                shipment_status="rescued",
                outcome_action="address_updated",
            )

            # Same attempt poll must NOT overwrite status, outcome, or corrected address
            same_attempt = upsert_shipment_from_ndr(
                s,
                _sample_ndr("DLV2", attempt_no=1, line1="999 Stale TMS Address"),
            )
            assert same_attempt.status == "rescued"
            assert same_attempt.outcome_action == "address_updated"
            assert same_attempt.address_line1 == "Flat 302, Shanti Apartments"

            # Higher attempt_no reopens shipment, still preserving corrected address & outcome
            higher_attempt = upsert_shipment_from_ndr(
                s,
                _sample_ndr("DLV2", attempt_no=2, line1="999 Stale TMS Address"),
            )
            assert higher_attempt.attempt_no == 2
            assert higher_attempt.status == "open"
            assert higher_attempt.outcome_action == "address_updated"
            assert higher_attempt.address_line1 == "Flat 302, Shanti Apartments"

            # eval_tms_api_key was cleared to NULL on close
            refreshed_conv = s.get(Conversation, conv.id)
            assert refreshed_conv is not None
            assert refreshed_conv.eval_tms_api_key is None
    finally:
        eng.dispose()


def test_opt_out_is_per_phone_within_tenant_and_blocks_higher_attempt(tmp_path: Path) -> None:
    SessionFactory, eng = _setup_db(tmp_path)
    try:
        with SessionFactory() as s:
            upsert_shipment_from_ndr(
                s, _sample_ndr("DLV_OPT1", phone="9876543210"), tenant_api_key="tenant-A"
            )
            conv = create_conversation(s, "DLV_OPT1", eval_tms_api_key="tenant-A")
            close_conversation(s, conv.id, "opted_out", outcome_action="opt_out")

            # Higher attempt on opted-out shipment must NOT reopen it
            re_polled = upsert_shipment_from_ndr(
                s,
                _sample_ndr("DLV_OPT1", attempt_no=2, phone="9876543210"),
                tenant_api_key="tenant-A",
            )
            assert re_polled.status == "opted_out"

            # Adding a message to opted-out conversation is blocked
            with pytest.raises(CustomerOptedOutError):
                add_message(s, conv.id, "agent", "Hello again")

            # Different AWB for SAME phone in SAME tenant is blocked from starting conversation
            ship2 = upsert_shipment_from_ndr(
                s, _sample_ndr("DLV_OPT2", phone="+91 98765 43210"), tenant_api_key="tenant-A"
            )
            assert ship2.status == "opted_out"
            with pytest.raises(CustomerOptedOutError):
                create_conversation(s, "DLV_OPT2")

            # SAME phone in a DIFFERENT tenant is isolated and allowed
            ship_other = upsert_shipment_from_ndr(
                s, _sample_ndr("DLV_OTHER_TENANT", phone="9876543210"), tenant_api_key="tenant-B"
            )
            assert ship_other.status == "open"
            conv_other = create_conversation(s, "DLV_OTHER_TENANT")
            assert conv_other.awb == "DLV_OTHER_TENANT"
    finally:
        eng.dispose()


def test_messages_timeline_and_serializer_strip_pii_and_eval_key(tmp_path: Path) -> None:
    SessionFactory, eng = _setup_db(tmp_path)
    try:
        with SessionFactory() as s:
            upsert_shipment_from_ndr(
                s,
                _sample_ndr("DLV3", phone="9876543210", line1="108, Civil Lines"),
            )
            conv = create_conversation(s, "DLV3", eval_tms_api_key="top-secret-eval-key")

            serialized = serialize_conversation(conv)
            assert "eval_tms_api_key" not in serialized
            assert "top-secret-eval-key" not in json.dumps(serialized)

            msg = add_message(
                s,
                conv.id,
                "customer",
                "My phone is 9876543210 and address is 108, Civil Lines or Flat 302, Shanti Apartments, Sector 21",
            )
            assert "9876543210" in msg.text
            assert "9876543210" not in msg.redacted_text
            assert "108, Civil Lines" not in msg.redacted_text
            assert "Flat 302" not in msg.redacted_text
            assert "[PHONE]" in msg.redacted_text
            assert "[ADDRESS]" in msg.redacted_text

            ev = append_timeline_event(
                s,
                "DLV3",
                "address_parsed",
                summary="Customer at 108, Civil Lines (9876543210) updated address",
                conversation_id=conv.id,
                metadata={
                    "phone": "9876543210",
                    "address": "108, Civil Lines",
                    "api_key": "top-secret-eval-key",
                    "note": "Called 9876543210",
                },
            )
            assert "9876543210" not in ev.summary
            assert "108, Civil Lines" not in ev.summary
            assert ev.metadata_json is not None
            assert "9876543210" not in ev.metadata_json
            assert "108, Civil Lines" not in ev.metadata_json
            assert "top-secret-eval-key" not in ev.metadata_json
    finally:
        eng.dispose()


def test_ops_metrics_uses_agent_messages_resolved_statuses_and_attempted_at(
    tmp_path: Path,
) -> None:
    SessionFactory, eng = _setup_db(tmp_path)
    try:
        with SessionFactory() as s:
            t0 = datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc)

            # 1) Rescued in 600s, contacted by agent
            upsert_shipment_from_ndr(
                s, _sample_ndr("M1", attempted_at=t0.isoformat(), phone="9000000001")
            )
            c1 = create_conversation(s, "M1")
            add_message(s, c1.id, "agent", "Hi, please confirm")
            close_conversation(
                s,
                c1.id,
                "resolved",
                shipment_status="rescued",
                outcome_action="reattempt_scheduled",
                resolved_at=t0 + timedelta(seconds=600),
            )

            # 2) RTO confirmed in 1200s, contacted by agent
            upsert_shipment_from_ndr(
                s, _sample_ndr("M2", attempted_at=t0.isoformat(), phone="9000000002")
            )
            c2 = create_conversation(s, "M2")
            add_message(s, c2.id, "agent", "Confirm refusal?")
            close_conversation(
                s,
                c2.id,
                "resolved",
                shipment_status="rto_confirmed",
                outcome_action="rto_marked",
                resolved_at=t0 + timedelta(seconds=1200),
            )

            # 3) Opted out in 1800s, contacted by agent
            upsert_shipment_from_ndr(
                s, _sample_ndr("M3", attempted_at=t0.isoformat(), phone="9000000003")
            )
            c3 = create_conversation(s, "M3")
            add_message(s, c3.id, "agent", "Initial outreach")
            close_conversation(
                s,
                c3.id,
                "opted_out",
                outcome_action="opt_out",
                resolved_at=t0 + timedelta(seconds=1800),
            )

            # 4) Escalated ops with ONLY customer message (NOT contacted by agent, NOT resolved)
            upsert_shipment_from_ndr(
                s, _sample_ndr("M4", attempted_at=t0.isoformat(), phone="9000000004")
            )
            c4 = create_conversation(s, "M4")
            add_message(s, c4.id, "customer", "Need help")
            close_conversation(s, c4.id, "escalated_ops", shipment_status="escalated_ops")

            metrics = get_ops_metrics(s)
            assert metrics == {
                "total_shipments": 4,
                "contacted": 3,
                "resolved": 3,
                "rescued": 1,
                "rescued_pct": 33.3,
                "rto_confirmed": 1,
                "opted_out": 1,
                "escalated_ops": 1,
                "closed_abusive": 0,
                "median_time_to_resolve_seconds": 1200.0,
            }
    finally:
        eng.dispose()


def test_cross_tenant_upsert_and_conversation_rejected_before_mutation(
    tmp_path: Path,
) -> None:
    SessionFactory, eng = _setup_db(tmp_path)
    try:
        with SessionFactory() as s:
            ship_a = upsert_shipment_from_ndr(
                s,
                _sample_ndr("DLV_TENANT", phone="9876543210"),
                tenant_api_key="tenant-A-key",
            )
            orig_fp = ship_a.tenant_fingerprint

            with pytest.raises(TenantMismatchError):
                upsert_shipment_from_ndr(
                    s,
                    _sample_ndr("DLV_TENANT", attempt_no=2, phone="9999999999"),
                    tenant_api_key="tenant-B-key",
                )

            with pytest.raises(TenantMismatchError):
                create_conversation(s, "DLV_TENANT", eval_tms_api_key="tenant-B-key")

            refreshed = s.get(Shipment, "DLV_TENANT")
            assert refreshed is not None
            assert refreshed.tenant_fingerprint == orig_fp
            assert refreshed.customer_phone == "9876543210"
            assert refreshed.attempt_no == 1
    finally:
        eng.dispose()


def test_stale_attempt_does_not_overwrite_shipment_metadata(tmp_path: Path) -> None:
    SessionFactory, eng = _setup_db(tmp_path)
    try:
        with SessionFactory() as s:
            upsert_shipment_from_ndr(
                s,
                _sample_ndr(
                    "DLV_STALE",
                    attempt_no=2,
                    attempted_at="2026-12-21T12:00:00Z",
                    phone="9876500002",
                    reason_code="FUTURE_DELIVERY_REQUESTED",
                    line1="Attempt 2 Address",
                ),
            )

            # Stale attempt 1 arrives later: must be ignored without mutating any field
            res = upsert_shipment_from_ndr(
                s,
                {
                    **_sample_ndr(
                        "DLV_STALE",
                        attempt_no=1,
                        attempted_at="2026-12-21T08:00:00Z",
                        phone="9876500001",
                        reason_code="ADDRESS_ISSUE",
                        line1="Attempt 1 Stale Address",
                    ),
                    "ndr_id": "NDR-STALE-OLD",
                },
            )
            assert res.attempt_no == 2
            assert res.ndr_id == "NDR-DLV_STALE"
            assert res.reason_code == "FUTURE_DELIVERY_REQUESTED"
            assert res.customer_phone == "9876500002"
            assert res.address_line1 == "Attempt 2 Address"
            assert res.attempted_at == "2026-12-21T12:00:00Z"
    finally:
        eng.dispose()


def test_stop_persists_phone_opt_out_across_shipment_phone_change(tmp_path: Path) -> None:
    SessionFactory, eng = _setup_db(tmp_path)
    try:
        with SessionFactory() as s:
            upsert_shipment_from_ndr(
                s,
                _sample_ndr("DLV_STOP1", attempt_no=1, phone="9876543210"),
                tenant_api_key="tenant-A",
            )
            conv = create_conversation(s, "DLV_STOP1", eval_tms_api_key="tenant-A")
            close_conversation(s, conv.id, "opted_out", outcome_action="opt_out")

            # Mutate Shipment.customer_phone on the opted-out shipment to Phone B
            upsert_shipment_from_ndr(
                s,
                _sample_ndr("DLV_STOP1", attempt_no=2, phone="9111111111"),
                tenant_api_key="tenant-A",
            )
            ship1 = s.get(Shipment, "DLV_STOP1")
            assert ship1 is not None
            assert ship1.customer_phone == "9111111111"
            assert ship1.status == "opted_out"
            with pytest.raises(CustomerOptedOutError):
                create_conversation(s, "DLV_STOP1")

            # Phone A remains durably opted out; Phone B and other tenants are NOT suppressed
            assert is_phone_opted_out(s, "9876543210", tenant_api_key="tenant-A") is True
            assert is_phone_opted_out(s, "9111111111", tenant_api_key="tenant-A") is False
            assert is_phone_opted_out(s, "9876543210", tenant_api_key="tenant-B") is False

            # New AWB for Phone B in tenant-A must be open and eligible for outreach
            ship_b = upsert_shipment_from_ndr(
                s,
                _sample_ndr("DLV_NEW_B", phone="9111111111"),
                tenant_api_key="tenant-A",
            )
            assert ship_b.status == "open"
            conv_b = create_conversation(s, "DLV_NEW_B")
            assert conv_b.awb == "DLV_NEW_B"

            # New AWB for Phone A in tenant-A must still be blocked
            ship_a2 = upsert_shipment_from_ndr(
                s,
                _sample_ndr("DLV_STOP2", phone="+91 98765 43210"),
                tenant_api_key="tenant-A",
            )
            assert ship_a2.status == "opted_out"
            with pytest.raises(CustomerOptedOutError):
                create_conversation(s, "DLV_STOP2")
    finally:
        eng.dispose()
