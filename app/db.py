"""SQLAlchemy database engine, session factory, and schema initialization."""

from sqlalchemy import Connection, Engine, UniqueConstraint, create_engine, inspect
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import settings


class Base(DeclarativeBase):
    """Base declarative class for SQLAlchemy models."""


def normalize_database_url(database_url: str) -> str:
    """Normalize PostgreSQL URLs to use the installed psycopg v3 driver."""
    if database_url.startswith("postgres://"):
        return "postgresql+psycopg://" + database_url[len("postgres://") :]
    if database_url.startswith("postgresql://"):
        return "postgresql+psycopg://" + database_url[len("postgresql://") :]
    return database_url


def create_db_engine(database_url: str | None = None) -> Engine:
    """Create a SQLAlchemy engine for the configured or provided DATABASE_URL."""
    raw_url = database_url or settings.database_url
    url = normalize_database_url(raw_url)
    if url.startswith("sqlite"):
        return create_engine(url, connect_args={"check_same_thread": False})
    return create_engine(url, pool_pre_ping=True)


def create_session_factory(target_engine: Engine) -> sessionmaker[Session]:
    """Create a SQLAlchemy session factory bound to the given engine."""
    return sessionmaker(bind=target_engine, autoflush=False, expire_on_commit=False)


engine = create_db_engine()
SessionLocal = create_session_factory(engine)


def init_db(target_engine: Engine | None = None) -> None:
    """Idempotently create all registered database tables."""
    # Ensure all SQLAlchemy models are imported before metadata.create_all
    import app.ledger  # noqa: F401
    import app.models  # noqa: F401

    bind_engine = target_engine or engine
    Base.metadata.create_all(bind=bind_engine)


def _column_matches(column, reflected, dialect) -> bool:
    expected = column.type.compile(dialect=dialect)
    actual = reflected["type"].compile(dialect=dialect)
    if column.server_default is not None:
        expected_default = str(column.server_default.arg)
        default = (reflected["default"] or "").split("::", 1)[0].strip("()'")
        return (expected == actual and column.nullable == reflected["nullable"]
                and expected_default == default)
    if dialect.name == "postgresql":
        # PostgreSQL stores unqualified FLOAT as a double, and SERIAL as an
        # integer backed by a sequence. REAL and non-generated IDs still differ.
        if expected == "FLOAT":
            expected = "DOUBLE PRECISION"
        if column.autoincrement is True:
            if not (reflected["default"] or "").startswith("nextval("):
                return False
        elif reflected["default"] is not None:
            return False
    elif reflected["default"] is not None:
        return False
    return expected == actual and column.nullable == reflected["nullable"]


def verify_0001_baseline_schema(engine: Engine | Connection) -> dict:
    """Inspect legacy tables against 0001 alone, without executing any DDL."""
    from pathlib import Path

    from alembic.util import load_python_file
    from sqlalchemy import Index, MetaData, Table

    metadata = MetaData()

    class Declarations:
        # Capture only the two declaration operations used by frozen 0001.
        # No bind or Alembic migration context is supplied to this collector.
        @staticmethod
        def create_table(name, *columns):
            return Table(name, metadata, *columns)

        @staticmethod
        def create_index(name, table, columns, *, unique):
            return Index(name, *(metadata.tables[table].c[key] for key in columns), unique=unique)

    directory = Path(__file__).resolve().parents[1] / "migrations" / "versions"
    # load_python_file returns a fresh module, leaving Alembic's global op intact.
    revision = load_python_file(str(directory), "0001_baseline_schema.py")
    revision.op = Declarations
    revision.upgrade()
    if revision.revision != "0001_baseline_schema" or len(metadata.tables) != 8:
        raise RuntimeError("Invalid 0001 baseline definition")
    return _inspect_schema(engine, metadata.tables)


def verify_schema_matches_metadata(engine: Engine | Connection, *, baseline: bool = False) -> dict:
    """Check current ORM metadata. Preserve baseline=True for the Alembic stamp guard."""
    if baseline:
        return verify_0001_baseline_schema(engine)
    import app.ledger  # noqa: F401
    import app.models  # noqa: F401

    return _inspect_schema(engine, Base.metadata.tables)


def _inspect_schema(engine, tables) -> dict:
    if isinstance(engine, Engine):
        with engine.connect() as connection:
            return _inspect_schema(connection, tables)

    inspector = inspect(engine)
    actual = set(inspector.get_table_names()) - {"alembic_version"}
    missing_columns, extra_columns, changed_columns = {}, {}, {}
    index_mismatches, constraint_mismatches = {}, {}
    for name in sorted(actual.intersection(tables)):
        table = tables[name]
        columns = {col["name"]: col for col in inspector.get_columns(name)}
        expected = set(table.c.keys())
        if missing := sorted(expected - columns.keys()):
            missing_columns[name] = missing
        if extra := sorted(columns.keys() - expected):
            extra_columns[name] = extra
        for key in sorted(expected.intersection(columns)):
            if not _column_matches(table.c[key], columns[key], engine.dialect):
                changed_columns.setdefault(name, []).append(key)

        indexes = {idx.name: (tuple(idx.columns.keys()), idx.unique) for idx in table.indexes}
        existing = {
            idx["name"]: (tuple(idx["column_names"]), bool(idx["unique"]))
            for idx in inspector.get_indexes(name) if not idx.get("duplicates_constraint")
        }
        changed = sorted(k for k in indexes.keys() | existing.keys() if indexes.get(k) != existing.get(k))
        if changed:
            index_mismatches[name] = changed

        if list(table.primary_key.columns.keys()) != inspector.get_pk_constraint(name)["constrained_columns"]:
            constraint_mismatches.setdefault(name, []).append("primary_key")
        unique = {(c.name, tuple(c.columns.keys())) for c in table.constraints if isinstance(c, UniqueConstraint)}
        found_unique = {(c["name"], tuple(c["column_names"])) for c in inspector.get_unique_constraints(name)}
        if unique != found_unique:
            constraint_mismatches.setdefault(name, []).append("unique")
        fks = {(tuple(fk.column_keys), fk.referred_table.name,
                tuple(e.column.name for e in fk.elements)) for fk in table.foreign_key_constraints}
        found_fks = {(tuple(fk["constrained_columns"]), fk["referred_table"],
                      tuple(fk["referred_columns"])) for fk in inspector.get_foreign_keys(name)}
        if fks != found_fks:
            constraint_mismatches.setdefault(name, []).append("foreign_key")

    report = {
        "missing_tables": sorted(tables.keys() - actual),
        "extra_tables": sorted(actual - tables.keys()),
        "missing_columns": missing_columns,
        "extra_columns": extra_columns,
        "changed_columns": changed_columns,
        "index_mismatches": index_mismatches,
        "constraint_mismatches": constraint_mismatches,
    }
    return {"matches": not any(report.values()), **report}
