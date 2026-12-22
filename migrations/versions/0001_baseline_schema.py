"""Existing eight-table ORM schema, including Step 8 failure telemetry."""

from alembic import op
import sqlalchemy as sa


revision = '0001_baseline_schema'
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        'phone_opt_outs',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('tenant_fingerprint', sa.String(length=64), nullable=False),
        sa.Column('normalized_phone', sa.String(length=32), nullable=False),
        sa.Column('source_awb', sa.String(length=64), nullable=True),
        sa.Column('opted_out_at', sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('tenant_fingerprint', 'normalized_phone', name='uq_phone_opt_outs_tenant_phone')
    )
    op.create_index('ix_phone_opt_outs_tenant_phone', 'phone_opt_outs', ['tenant_fingerprint', 'normalized_phone'], unique=False)

    op.create_table(
        'shipments',
        sa.Column('awb', sa.String(length=64), nullable=False),
        sa.Column('tenant_fingerprint', sa.String(length=64), nullable=False),
        sa.Column('ndr_id', sa.String(length=64), nullable=True),
        sa.Column('brand', sa.String(length=128), nullable=True),
        sa.Column('reason_code', sa.String(length=64), nullable=False),
        sa.Column('courier_remark', sa.Text(), nullable=True),
        sa.Column('attempt_no', sa.Integer(), nullable=False),
        sa.Column('attempted_at', sa.String(length=64), nullable=True),
        sa.Column('payment_mode', sa.String(length=32), nullable=False),
        sa.Column('cod_amount', sa.Integer(), nullable=True),
        sa.Column('customer_name', sa.String(length=256), nullable=True),
        sa.Column('customer_phone', sa.String(length=32), nullable=True),
        sa.Column('preferred_language', sa.String(length=32), nullable=True),
        sa.Column('address_line1', sa.Text(), nullable=True),
        sa.Column('address_landmark', sa.Text(), nullable=True),
        sa.Column('address_city', sa.String(length=128), nullable=True),
        sa.Column('address_pincode', sa.String(length=16), nullable=True),
        sa.Column('address_corrected', sa.Boolean(), nullable=False),
        sa.Column('items_json', sa.Text(), nullable=True),
        sa.Column('status', sa.String(length=32), nullable=False),
        sa.Column('outcome_action', sa.String(length=64), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint('awb')
    )
    op.create_index('ix_shipments_ndr_id', 'shipments', ['ndr_id'], unique=False)
    op.create_index('ix_shipments_reason_code', 'shipments', ['reason_code'], unique=False)
    op.create_index('ix_shipments_status', 'shipments', ['status'], unique=False)
    op.create_index('ix_shipments_tenant_fingerprint', 'shipments', ['tenant_fingerprint'], unique=False)
    op.create_index('ix_shipments_tenant_phone', 'shipments', ['tenant_fingerprint', 'customer_phone'], unique=False)

    op.create_table(
        'writeback_ledger',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('idempotency_key', sa.String(length=64), nullable=False),
        sa.Column('tenant_fingerprint', sa.String(length=64), nullable=False),
        sa.Column('intent_hash', sa.String(length=64), nullable=False),
        sa.Column('awb', sa.String(length=64), nullable=False),
        sa.Column('ndr_id', sa.String(length=64), nullable=False),
        sa.Column('intent_type', sa.String(length=32), nullable=False),
        sa.Column('request_body_json', sa.Text(), nullable=False),
        sa.Column('status', sa.String(length=32), nullable=False),
        sa.Column('response_status', sa.Integer(), nullable=True),
        sa.Column('response_body_json', sa.Text(), nullable=True),
        sa.Column('attempts', sa.Integer(), nullable=False),
        sa.Column('last_error', sa.Text(), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint('id')
    )
    op.create_index('ix_writeback_ledger_awb', 'writeback_ledger', ['awb'], unique=False)
    op.create_index('ix_writeback_ledger_idempotency_key', 'writeback_ledger', ['idempotency_key'], unique=True)
    op.create_index('ix_writeback_ledger_intent_hash', 'writeback_ledger', ['intent_hash'], unique=False)
    op.create_index('ix_writeback_ledger_tenant_fingerprint', 'writeback_ledger', ['tenant_fingerprint'], unique=False)
    op.create_index('ix_writeback_tenant_awb_type_id', 'writeback_ledger', ['tenant_fingerprint', 'awb', 'intent_type', 'id'], unique=False)

    op.create_table(
        'conversations',
        sa.Column('id', sa.String(length=64), nullable=False),
        sa.Column('awb', sa.String(length=64), nullable=False),
        sa.Column('tenant_fingerprint', sa.String(length=64), nullable=False),
        sa.Column('channel', sa.String(length=32), nullable=False),
        sa.Column('language', sa.String(length=32), nullable=False),
        sa.Column('state', sa.String(length=32), nullable=False),
        sa.Column('pending_action_json', sa.Text(), nullable=True),
        sa.Column('reminder_sent', sa.Boolean(), nullable=False),
        sa.Column('human_takeover', sa.Boolean(), nullable=False),
        sa.Column('opted_out', sa.Boolean(), nullable=False),
        sa.Column('eval_tms_api_key', sa.String(length=256), nullable=True),
        sa.Column('started_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('resolved_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('last_message_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('updated_at', sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(['awb'], ['shipments.awb']),
        sa.PrimaryKeyConstraint('id')
    )
    op.create_index('ix_conversations_awb', 'conversations', ['awb'], unique=False)
    op.create_index('ix_conversations_state', 'conversations', ['state'], unique=False)
    op.create_index('ix_conversations_tenant_fingerprint', 'conversations', ['tenant_fingerprint'], unique=False)

    op.create_table(
        'timeline_events',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('awb', sa.String(length=64), nullable=False),
        sa.Column('conversation_id', sa.String(length=64), nullable=True),
        sa.Column('event_type', sa.String(length=64), nullable=False),
        sa.Column('summary', sa.Text(), nullable=False),
        sa.Column('metadata_json', sa.Text(), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(['awb'], ['shipments.awb']),
        sa.PrimaryKeyConstraint('id')
    )
    op.create_index('ix_timeline_events_awb', 'timeline_events', ['awb'], unique=False)
    op.create_index('ix_timeline_events_conversation_id', 'timeline_events', ['conversation_id'], unique=False)

    op.create_table(
        'llm_failure_events',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('tenant_key_hash', sa.String(length=64), nullable=False),
        sa.Column('conversation_id', sa.String(length=64), nullable=False),
        sa.Column('awb', sa.String(length=64), nullable=False),
        sa.Column('model', sa.String(length=128), nullable=False),
        sa.Column('error_type', sa.String(length=64), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(['conversation_id'], ['conversations.id']),
        sa.PrimaryKeyConstraint('id')
    )
    op.create_index('ix_llm_failure_events_awb', 'llm_failure_events', ['awb'], unique=False)
    op.create_index('ix_llm_failure_events_conversation_id', 'llm_failure_events', ['conversation_id'], unique=False)
    op.create_index('ix_llm_failure_events_tenant_key_hash', 'llm_failure_events', ['tenant_key_hash'], unique=False)

    op.create_table(
        'llm_usage_events',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('tenant_key_hash', sa.String(length=64), nullable=False),
        sa.Column('conversation_id', sa.String(length=64), nullable=False),
        sa.Column('awb', sa.String(length=64), nullable=False),
        sa.Column('model', sa.String(length=128), nullable=False),
        sa.Column('prompt_tokens', sa.Integer(), nullable=False),
        sa.Column('completion_tokens', sa.Integer(), nullable=False),
        sa.Column('total_tokens', sa.Integer(), nullable=False),
        sa.Column('cost_inr', sa.Float(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(['conversation_id'], ['conversations.id']),
        sa.PrimaryKeyConstraint('id')
    )
    op.create_index('ix_llm_usage_events_awb', 'llm_usage_events', ['awb'], unique=False)
    op.create_index('ix_llm_usage_events_conversation_id', 'llm_usage_events', ['conversation_id'], unique=False)
    op.create_index('ix_llm_usage_events_tenant_key_hash', 'llm_usage_events', ['tenant_key_hash'], unique=False)

    op.create_table(
        'messages',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('conversation_id', sa.String(length=64), nullable=False),
        sa.Column('sender', sa.String(length=32), nullable=False),
        sa.Column('text', sa.Text(), nullable=False),
        sa.Column('redacted_text', sa.Text(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(['conversation_id'], ['conversations.id']),
        sa.PrimaryKeyConstraint('id')
    )
    op.create_index('ix_messages_conversation_id', 'messages', ['conversation_id'], unique=False)


def downgrade() -> None:
    # Dropping a table also drops its indexes and constraints.
    op.drop_table('messages')
    op.drop_table('llm_usage_events')
    op.drop_table('llm_failure_events')
    op.drop_table('timeline_events')
    op.drop_table('conversations')
    op.drop_table('writeback_ledger')
    op.drop_table('shipments')
    op.drop_table('phone_opt_outs')
