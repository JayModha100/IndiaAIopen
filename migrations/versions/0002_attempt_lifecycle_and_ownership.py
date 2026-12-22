"""Delivery attempt history and optimistic conversation ownership."""

from alembic import op
import sqlalchemy as sa

# Alembic's default version_num column holds 32 characters.
revision = "0002_attempt_lifecycle_ownership"
down_revision = "0001_baseline_schema"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "delivery_attempts",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("tenant_key_hash", sa.String(64), nullable=False),
        sa.Column("awb", sa.String(64), sa.ForeignKey("shipments.awb"), nullable=False),
        sa.Column("attempt_no", sa.Integer(), nullable=False),
        sa.Column("ndr_id", sa.String(64)),
        sa.Column("reason_code", sa.String(64), nullable=False),
        sa.Column("courier_remark", sa.Text()),
        sa.Column("attempted_at", sa.String(64)),
        sa.Column("status", sa.String(32), nullable=False, server_default="open"),
        sa.Column("outcome_action", sa.String(64)),
        sa.Column("resolved_at", sa.DateTime(timezone=True)),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("tenant_key_hash", "awb", "attempt_no",
                            name="uq_delivery_attempts_tenant_awb_attempt"),
    )
    for key in ("tenant_key_hash", "awb", "ndr_id"):
        op.create_index(f"ix_delivery_attempts_{key}", "delivery_attempts", [key])
    with op.batch_alter_table("conversations") as batch:
        batch.add_column(sa.Column("attempt_no", sa.Integer()))
        batch.add_column(sa.Column("owner_type", sa.String(16), nullable=False, server_default="bot"))
        batch.add_column(sa.Column("owner_id", sa.String(128)))
        batch.add_column(sa.Column("version", sa.Integer(), nullable=False, server_default=sa.text("1")))

    # Only the current attempt is known. Do not invent earlier attempt numbers.
    op.execute("""
        INSERT INTO delivery_attempts
            (tenant_key_hash, awb, attempt_no, ndr_id, reason_code, courier_remark,
             attempted_at, status, outcome_action, resolved_at, created_at, updated_at)
        SELECT s.tenant_fingerprint, s.awb, s.attempt_no, s.ndr_id, s.reason_code,
               s.courier_remark, s.attempted_at, s.status, s.outcome_action,
               CASE WHEN s.status IN ('rescued', 'rto_confirmed', 'opted_out') THEN
                   (SELECT MAX(c.resolved_at) FROM conversations c WHERE c.awb = s.awb
                    AND c.state IN ('resolved', 'opted_out')) END,
               s.created_at, s.updated_at
        FROM shipments s
    """)
    op.execute("""
        UPDATE conversations SET
            owner_type = CASE WHEN opted_out THEN 'none' WHEN human_takeover THEN 'human' ELSE 'bot' END,
            attempt_no = (SELECT s.attempt_no FROM shipments s WHERE s.awb = conversations.awb
                          AND (s.attempt_no = 1 OR conversations.resolved_at IS NULL))
    """)


def downgrade() -> None:
    with op.batch_alter_table("conversations") as batch:
        for column in ("version", "owner_id", "owner_type", "attempt_no"):
            batch.drop_column(column)
    op.drop_table("delivery_attempts")
