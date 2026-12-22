"""Migration environment. Schema changes require an explicit Alembic command."""

from alembic import context
from alembic.util import CommandError
from sqlalchemy import create_engine, pool
from sqlalchemy.engine import make_url

from app.config import settings
from app.db import Base, normalize_database_url, verify_schema_matches_metadata
import app.models  # noqa: F401
import app.ledger  # noqa: F401

config = context.config
target_metadata = Base.metadata
url = normalize_database_url(settings.database_url)
# ConfigParser treats percent-encoded credentials as interpolation syntax.
config.set_main_option("sqlalchemy.url", url.replace("%", "%%"))


def check_stamp(*, ctx, step, **kwargs):
    """Reject an incompatible baseline stamp before the version transaction commits."""
    if step.is_stamp and step.is_upgrade:
        report = verify_schema_matches_metadata(
            ctx.connection, baseline="0001_baseline_schema" in step.up_revision_ids
        )
        if not report["matches"]:
            raise CommandError(f"Baseline stamp refused. Schema mismatch: {report}")


def run_online(connection):
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        render_as_batch=connection.dialect.name == "sqlite",
        compare_type=True,
        on_version_apply=check_stamp,
    )
    with context.begin_transaction():
        context.run_migrations()


if context.is_offline_mode():
    context.configure(
        url=url,
        literal_binds=True,
        target_metadata=target_metadata,
        render_as_batch=make_url(url).get_backend_name() == "sqlite",
    )
    with context.begin_transaction():
        context.run_migrations()
elif config.attributes.get("connection") is not None:
    run_online(config.attributes["connection"])
else:
    engine = create_engine(config.get_main_option("sqlalchemy.url"), poolclass=pool.NullPool)
    try:
        with engine.connect() as connection:
            run_online(connection)
    finally:
        engine.dispose()
