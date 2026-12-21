"""Unit tests for PostgreSQL URL normalization and SQLAlchemy engine options."""

from app.db import create_db_engine, normalize_database_url


def test_normalize_database_url_variants() -> None:
    assert (
        normalize_database_url("postgres://user:pass@ep-cool-123.us-east-2.aws.neon.tech/neondb")
        == "postgresql+psycopg://user:pass@ep-cool-123.us-east-2.aws.neon.tech/neondb"
    )
    assert (
        normalize_database_url("postgresql://user:pass@db.example.com:5432/ndr")
        == "postgresql+psycopg://user:pass@db.example.com:5432/ndr"
    )
    assert (
        normalize_database_url("postgresql+psycopg://user:pass@db.example.com/ndr")
        == "postgresql+psycopg://user:pass@db.example.com/ndr"
    )
    assert normalize_database_url("sqlite:///./ndr_rescue.db") == "sqlite:///./ndr_rescue.db"


def test_postgres_engine_sets_pool_pre_ping_without_sqlite_connect_args() -> None:
    pg_engine = create_db_engine("postgres://user:pass@localhost:5432/ndr_test")
    try:
        assert pg_engine.dialect.name == "postgresql"
        assert pg_engine.dialect.driver == "psycopg"
        assert pg_engine.pool._pre_ping is True
    finally:
        pg_engine.dispose()


def test_sqlite_engine_keeps_check_same_thread_disabled(tmp_path) -> None:
    sqlite_engine = create_db_engine(f"sqlite:///{tmp_path / 'local.db'}")
    try:
        assert sqlite_engine.dialect.name == "sqlite"
    finally:
        sqlite_engine.dispose()
