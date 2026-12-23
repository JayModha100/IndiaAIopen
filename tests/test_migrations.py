"""Baseline tests use temporary SQLite files and never the configured deployment URL."""

from dataclasses import replace
from io import StringIO
from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.util import CommandError
from alembic.script import ScriptDirectory
import pytest
import sqlalchemy as sa

from app import config, ledger, models
from app.db import Base, create_db_engine, init_db, verify_0001_baseline_schema, verify_schema_matches_metadata

BASELINE = "0001_baseline_schema"
REVISION = "0002_attempt_lifecycle_ownership"
TABLES = {
    "shipments", "conversations", "messages", "timeline_events", "writeback_ledger",
    "phone_opt_outs", "llm_usage_events", "llm_failure_events", "delivery_attempts",
}


@pytest.fixture
def database(tmp_path, monkeypatch):
    url = "sqlite:///" + (tmp_path / "temporary % baseline.sqlite3").as_posix()
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setattr(config, "settings", replace(config.settings, database_url=url))
    cfg = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"), stdout=StringIO())
    engine = create_db_engine(url)
    try:
        yield cfg, engine
    finally:
        engine.dispose()


def assert_schema(cfg, engine):
    inspector = sa.inspect(engine)
    assert set(Base.metadata.tables) == TABLES
    assert set(inspector.get_table_names()) == TABLES | {"alembic_version"}
    for name, table in Base.metadata.tables.items():
        assert [c["name"] for c in inspector.get_columns(name)] == list(table.columns.keys())
        assert {
            (idx["name"], tuple(idx["column_names"]), bool(idx["unique"]))
            for idx in inspector.get_indexes(name)
        } == {(idx.name, tuple(idx.columns.keys()), idx.unique) for idx in table.indexes}
    report = verify_schema_matches_metadata(engine)
    assert report["matches"], report
    command.check(cfg)
    with engine.connect() as conn:
        assert MigrationContext.configure(conn).get_current_revision() == REVISION


def test_fresh_upgrade(database):
    cfg, engine = database
    assert not sa.inspect(engine).get_table_names()
    command.upgrade(cfg, "head")
    assert_schema(cfg, engine)


def test_downgrade_and_reupgrade(database):
    cfg, engine = database
    command.upgrade(cfg, "head")
    command.downgrade(cfg, "base")
    assert set(sa.inspect(engine).get_table_names()) == {"alembic_version"}
    with engine.connect() as conn:
        assert MigrationContext.configure(conn).get_current_revision() is None
    command.upgrade(cfg, "head")
    assert_schema(cfg, engine)


def test_legacy_preflight_stamp_and_current_preserve_rows(database):
    cfg, engine = database
    init_db(engine)
    with engine.begin() as conn:
        conn.execute(sa.insert(models.Shipment), {"awb": "A1", "reason_code": "COD_NOT_READY"})
        conn.execute(sa.insert(models.Conversation), {"id": "C1", "awb": "A1"})
        conn.execute(sa.insert(models.LlmFailureEvent), {"conversation_id": "C1", "awb": "A1"})
        conn.execute(sa.insert(ledger.WritebackEntry), {
            "awb": "A1", "tenant_fingerprint": "test", "intent_type": "payment_mode", "intent_hash": "h",
            "idempotency_key": "original", "request_body_json": "{}",
        })

    def snapshot():
        with engine.connect() as conn:
            return {table.name: conn.execute(sa.select(table)).all() for table in Base.metadata.sorted_tables}

    before = snapshot()
    assert verify_schema_matches_metadata(engine)["matches"]
    assert "alembic_version" not in sa.inspect(engine).get_table_names()
    command.stamp(cfg, "head")
    command.current(cfg)
    assert REVISION in cfg.stdout.getvalue()
    assert snapshot() == before
    assert_schema(cfg, engine)


def test_missing_table_and_column_block_stamp(database):
    cfg, engine = database
    init_db(engine)
    with engine.begin() as conn:
        conn.exec_driver_sql("DROP TABLE llm_failure_events")
        conn.exec_driver_sql("ALTER TABLE shipments DROP COLUMN address_city")
    report = verify_schema_matches_metadata(engine)
    assert not report["matches"]
    assert report["missing_tables"] == ["llm_failure_events"]
    assert report["missing_columns"] == {"shipments": ["address_city"]}
    assert "alembic_version" not in sa.inspect(engine).get_table_names()
    with pytest.raises(CommandError, match="Baseline stamp refused"):
        command.stamp(cfg, "head")
    with engine.connect() as conn:
        assert MigrationContext.configure(conn).get_current_revision() is None


def test_index_and_constraint_drift(database):
    _, engine = database
    init_db(engine)
    with engine.begin() as conn:
        conn.exec_driver_sql("DROP INDEX ix_shipments_tenant_phone")
        conn.exec_driver_sql("DROP TABLE messages")
        conn.exec_driver_sql("CREATE TABLE messages (id INTEGER, conversation_id VARCHAR(10))")
    report = verify_schema_matches_metadata(engine)
    assert not report["matches"]
    assert report["index_mismatches"]["shipments"] == ["ix_shipments_tenant_phone"]
    assert report["constraint_mismatches"]["messages"] == ["primary_key", "foreign_key"]
    assert "conversation_id" in report["changed_columns"]["messages"]


def test_attempt_migration_round_trip_with_legacy_data(database):
    cfg, engine = database
    command.upgrade(cfg, BASELINE)
    with engine.begin() as conn:
        conn.exec_driver_sql("""
            INSERT INTO shipments
            (awb, tenant_fingerprint, ndr_id, reason_code, attempt_no, payment_mode,
             address_corrected, status, outcome_action, created_at, updated_at)
            VALUES ('A1', 'tenant', 'N1', 'COD_NOT_READY', 1, 'PREPAID', false,
                    'rescued', 'prepaid', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
        """)
        conn.exec_driver_sql("""
            INSERT INTO conversations
            (id, awb, tenant_fingerprint, channel, language, state, reminder_sent,
             human_takeover, opted_out, started_at, updated_at, resolved_at)
            VALUES ('C1','A1','tenant','web_chat','en','resolved',false,false,false,
                    CURRENT_TIMESTAMP,CURRENT_TIMESTAMP,CURRENT_TIMESTAMP),
                   ('C2','A1','tenant','web_chat','en','human_takeover',false,true,false,
                    CURRENT_TIMESTAMP,CURRENT_TIMESTAMP,NULL)
        """)
        conn.exec_driver_sql("""
            INSERT INTO messages (conversation_id, sender, text, redacted_text, created_at)
            VALUES ('C1','agent','done','done',CURRENT_TIMESTAMP)
        """)
    assert verify_schema_matches_metadata(engine, baseline=True)["matches"]
    with engine.connect() as conn:
        original = conn.exec_driver_sql("SELECT * FROM conversations ORDER BY id").all()
    for cycle in range(2):
        command.upgrade(cfg, REVISION)
        assert_schema(cfg, engine)
        with engine.connect() as conn:
            assert conn.exec_driver_sql(
                "SELECT attempt_no, owner_type, owner_id, version FROM conversations ORDER BY id"
            ).all() == [(1, "bot", None, 1), (1, "human", None, 1)]
            attempt = conn.execute(sa.select(models.DeliveryAttempt)).mappings().one()
            assert attempt["tenant_key_hash"] == "tenant" and attempt["attempt_no"] == 1
            assert attempt["status"] == "rescued" and attempt["outcome_action"] == "prepaid"
            assert attempt["resolved_at"] is not None
            assert conn.exec_driver_sql("SELECT text FROM messages").scalar_one() == "done"
            assert not conn.exec_driver_sql("PRAGMA foreign_key_check").all()
        if cycle == 0:
            command.downgrade(cfg, BASELINE)
            assert verify_schema_matches_metadata(engine, baseline=True)["matches"]
            with engine.connect() as conn:
                assert conn.exec_driver_sql("SELECT * FROM conversations ORDER BY id").all() == original
                assert conn.exec_driver_sql("SELECT text FROM messages").scalar_one() == "done"


def test_legacy_stamp_is_revision_specific(database):
    cfg, engine = database
    command.upgrade(cfg, BASELINE)
    command.stamp(cfg, "base")
    with pytest.raises(CommandError, match="delivery_attempts"):
        command.stamp(cfg, "head")
    command.stamp(cfg, BASELINE)
    command.upgrade(cfg, "head")
    assert_schema(cfg, engine)


def test_every_revision_fits_version_column(database):
    cfg, _ = database
    revisions = [r.revision for r in ScriptDirectory.from_config(cfg).walk_revisions()]
    assert {BASELINE, REVISION}.issubset(revisions)
    for rev in revisions:
        assert 0 < len(rev) <= 32, rev


def test_frozen_baseline_and_current_schema_are_distinct(database):
    cfg, engine = database
    command.upgrade(cfg, BASELINE)
    assert verify_0001_baseline_schema(engine)["matches"]
    before = verify_schema_matches_metadata(engine)
    assert not before["matches"] and before["missing_tables"] == ["delivery_attempts"]
    assert "owner_type" in before["missing_columns"]["conversations"]
    command.upgrade(cfg, "head")
    assert verify_schema_matches_metadata(engine)["matches"]
    assert not verify_0001_baseline_schema(engine)["matches"]
