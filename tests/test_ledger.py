"""Unit tests for the restart-persistent write-back ledger."""

from pathlib import Path

from app.db import create_db_engine, create_session_factory, init_db
from app.ledger import (
    WritebackEntry,
    get_or_create_intent,
    mark_ambiguous,
    mark_attempt,
    mark_failed_permanent,
    mark_succeeded,
)


def _make_session_factory(tmp_path: Path):
    db_path = tmp_path / "ledger_test.db"
    eng = create_db_engine(f"sqlite:///{db_path}")
    init_db(eng)
    return create_session_factory(eng), eng


def test_ledger_persists_across_sessions_and_reuses_same_key(tmp_path: Path) -> None:
    SessionFactory, eng = _make_session_factory(tmp_path)
    try:
        with SessionFactory() as s1:
            entry1, created1 = get_or_create_intent(
                s1,
                awb="AWB100",
                intent_type="reattempt",
                payload={"date": "2026-12-22", "slot": "morning", "note": "first"},
                api_key="tenant-secret-key",
                ndr_id="NDR1",
            )
            key1 = entry1.idempotency_key
            assert created1 is True
            assert entry1.status == "pending"
            assert "tenant-secret-key" not in entry1.tenant_fingerprint
            assert "tenant-secret-key" not in entry1.intent_hash

        # Re-open fresh session (simulates process/session restart)
        with SessionFactory() as s2:
            entry2, created2 = get_or_create_intent(
                s2,
                awb="AWB100",
                intent_type="reattempt",
                payload={"date": "2026-12-22", "slot": "morning", "note": "changed note"},
                api_key="tenant-secret-key",
                ndr_id="NDR1",
            )
            assert created2 is False
            assert entry2.idempotency_key == key1
    finally:
        eng.dispose()


def test_ledger_date_a_then_b_then_a_creates_three_distinct_keys(tmp_path: Path) -> None:
    SessionFactory, eng = _make_session_factory(tmp_path)
    try:
        with SessionFactory() as s:
            e1, c1 = get_or_create_intent(
                s,
                awb="AWB200",
                intent_type="reattempt",
                payload={"date": "2026-12-22", "slot": "morning", "note": ""},
                api_key="k1",
            )
            mark_succeeded(s, e1.id, 200, {"ok": 1})

            e2, c2 = get_or_create_intent(
                s,
                awb="AWB200",
                intent_type="reattempt",
                payload={"date": "2026-12-23", "slot": "morning", "note": ""},
                api_key="k1",
            )
            mark_succeeded(s, e2.id, 200, {"ok": 2})

            # Returning to date A after date B must NOT reuse e1; creates e3
            e3, c3 = get_or_create_intent(
                s,
                awb="AWB200",
                intent_type="reattempt",
                payload={"date": "2026-12-22", "slot": "morning", "note": ""},
                api_key="k1",
            )
            assert (c1, c2, c3) == (True, True, True)
            assert len({e1.idempotency_key, e2.idempotency_key, e3.idempotency_key}) == 3
            assert e1.intent_hash == e3.intent_hash
    finally:
        eng.dispose()


def test_ledger_supersedes_older_pending_or_ambiguous_and_handles_failed_permanent(
    tmp_path: Path,
) -> None:
    SessionFactory, eng = _make_session_factory(tmp_path)
    try:
        with SessionFactory() as s:
            e1, _ = get_or_create_intent(
                s,
                awb="AWB300",
                intent_type="reattempt",
                payload={"date": "2026-12-22", "slot": "morning", "note": ""},
                api_key="k1",
            )
            mark_attempt(s, e1.id)
            mark_ambiguous(s, e1.id, "timeout")

            # New intent supersedes ambiguous e1
            e2, c2 = get_or_create_intent(
                s,
                awb="AWB300",
                intent_type="reattempt",
                payload={"date": "2026-12-23", "slot": "afternoon", "note": ""},
                api_key="k1",
            )
            assert c2 is True
            refreshed_e1 = s.get(WritebackEntry, e1.id)
            assert refreshed_e1 is not None
            assert refreshed_e1.status == "superseded"

            # Permanent failure allows creating a fresh entry even for same intent
            mark_failed_permanent(s, e2.id, 422, {"error": "bad"}, "rejected")
            e3, c3 = get_or_create_intent(
                s,
                awb="AWB300",
                intent_type="reattempt",
                payload={"date": "2026-12-23", "slot": "afternoon", "note": ""},
                api_key="k1",
            )
            assert c3 is True
            assert e3.idempotency_key != e2.idempotency_key
            assert e3.status == "pending"
    finally:
        eng.dispose()
