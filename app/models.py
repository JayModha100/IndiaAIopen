"""SQLAlchemy 2.0 ORM models for shipments, conversations, messages, and timeline events."""

from datetime import datetime, timezone
import uuid

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Shipment(Base):
    """Persisted COD NDR shipment state."""

    __tablename__ = "shipments"
    __table_args__ = (
        Index("ix_shipments_tenant_phone", "tenant_fingerprint", "customer_phone"),
    )

    awb: Mapped[str] = mapped_column(String(64), primary_key=True)
    tenant_fingerprint: Mapped[str] = mapped_column(
        String(64), index=True, nullable=False, default=""
    )
    ndr_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    brand: Mapped[str | None] = mapped_column(String(128), nullable=True)
    reason_code: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    courier_remark: Mapped[str | None] = mapped_column(Text, nullable=True)
    attempt_no: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    attempted_at: Mapped[str | None] = mapped_column(String(64), nullable=True)
    payment_mode: Mapped[str] = mapped_column(String(32), nullable=False, default="COD")
    cod_amount: Mapped[int | None] = mapped_column(Integer, nullable=True)
    customer_name: Mapped[str | None] = mapped_column(String(256), nullable=True)
    customer_phone: Mapped[str | None] = mapped_column(String(32), nullable=True)
    preferred_language: Mapped[str | None] = mapped_column(String(32), nullable=True)
    address_line1: Mapped[str | None] = mapped_column(Text, nullable=True)
    address_landmark: Mapped[str | None] = mapped_column(Text, nullable=True)
    address_city: Mapped[str | None] = mapped_column(String(128), nullable=True)
    address_pincode: Mapped[str | None] = mapped_column(String(16), nullable=True)
    address_corrected: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    items_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(
        String(32), index=True, nullable=False, default="open"
    )
    outcome_action: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow
    )


class DeliveryAttempt(Base):
    """One NDR attempt per tenant and shipment, retained across reopenings."""

    __tablename__ = "delivery_attempts"
    __table_args__ = (
        UniqueConstraint("tenant_key_hash", "awb", "attempt_no",
                         name="uq_delivery_attempts_tenant_awb_attempt"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tenant_key_hash: Mapped[str] = mapped_column(String(64), index=True)
    awb: Mapped[str] = mapped_column(String(64), ForeignKey("shipments.awb"), index=True)
    attempt_no: Mapped[int] = mapped_column(Integer)
    ndr_id: Mapped[str | None] = mapped_column(String(64), index=True)
    reason_code: Mapped[str] = mapped_column(String(64))
    courier_remark: Mapped[str | None] = mapped_column(Text)
    attempted_at: Mapped[str | None] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(32), default="open", server_default="open")
    outcome_action: Mapped[str | None] = mapped_column(String(64))
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)


class Conversation(Base):
    """Persisted customer conversation session for a shipment."""

    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(
        String(64), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    awb: Mapped[str] = mapped_column(
        String(64), ForeignKey("shipments.awb"), index=True, nullable=False
    )
    tenant_fingerprint: Mapped[str] = mapped_column(
        String(64), index=True, nullable=False, default=""
    )
    channel: Mapped[str] = mapped_column(String(32), nullable=False, default="web_chat")
    language: Mapped[str] = mapped_column(String(32), nullable=False, default="en")
    state: Mapped[str] = mapped_column(
        String(32), index=True, nullable=False, default="opened"
    )
    pending_action_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    reminder_sent: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    human_takeover: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    opted_out: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    eval_tms_api_key: Mapped[str | None] = mapped_column(String(256), nullable=True)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )
    resolved_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_message_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow
    )
    attempt_no: Mapped[int | None] = mapped_column(Integer)
    owner_type: Mapped[str] = mapped_column(String(16), default="bot", server_default="bot")
    owner_id: Mapped[str | None] = mapped_column(String(128))
    version: Mapped[int] = mapped_column(Integer, default=1, server_default=text("1"))
    __mapper_args__ = {"version_id_col": version}


class Message(Base):
    """Persisted chat message with mandatory PII-redacted text."""

    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    conversation_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("conversations.id"), index=True, nullable=False
    )
    sender: Mapped[str] = mapped_column(String(32), nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    redacted_text: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )


class TimelineEvent(Base):
    """Persisted PII-sanitized audit timeline event per shipment."""

    __tablename__ = "timeline_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    awb: Mapped[str] = mapped_column(
        String(64), ForeignKey("shipments.awb"), index=True, nullable=False
    )
    conversation_id: Mapped[str | None] = mapped_column(
        String(64), index=True, nullable=True
    )
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    metadata_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )


class PhoneOptOut(Base):
    """Durable, tenant-scoped phone opt-out registry independent of mutable shipment rows."""

    __tablename__ = "phone_opt_outs"
    __table_args__ = (
        UniqueConstraint(
            "tenant_fingerprint", "normalized_phone", name="uq_phone_opt_outs_tenant_phone"
        ),
        Index("ix_phone_opt_outs_tenant_phone", "tenant_fingerprint", "normalized_phone"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tenant_fingerprint: Mapped[str] = mapped_column(
        String(64), nullable=False, default=""
    )
    normalized_phone: Mapped[str] = mapped_column(String(32), nullable=False)
    source_awb: Mapped[str | None] = mapped_column(String(64), nullable=True)
    opted_out_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )


class LlmUsageEvent(Base):
    """Persisted token and INR list-price telemetry per successful Gemini call (zero PII)."""

    __tablename__ = "llm_usage_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tenant_key_hash: Mapped[str] = mapped_column(
        String(64), index=True, nullable=False, default=""
    )
    conversation_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("conversations.id"), index=True, nullable=False
    )
    awb: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    model: Mapped[str] = mapped_column(String(128), nullable=False)
    prompt_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    cost_inr: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )


class LlmFailureEvent(Base):
    """Persisted counter rows for failed/timed-out LLM attempts (no tokens, zero PII)."""

    __tablename__ = "llm_failure_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tenant_key_hash: Mapped[str] = mapped_column(
        String(64), index=True, nullable=False, default=""
    )
    conversation_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("conversations.id"), index=True, nullable=False
    )
    awb: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    model: Mapped[str] = mapped_column(String(128), nullable=False, default="")
    error_type: Mapped[str] = mapped_column(
        String(64), nullable=False, default="llm_unavailable"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )
