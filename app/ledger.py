"""Persistent idempotent write-back ledger for TMS mutations."""

from datetime import datetime, timezone
import hashlib
import json
from typing import Any
import uuid

from sqlalchemy import DateTime, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, Session, mapped_column

from app.db import Base

VALID_INTENT_TYPES: frozenset[str] = frozenset(
    {"reattempt", "address", "payment_mode", "rto", "opt_out"}
)
VALID_STATUSES: frozenset[str] = frozenset(
    {"pending", "succeeded", "failed_permanent", "ambiguous", "superseded"}
)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def compute_api_key_fingerprint(api_key: str) -> str:
    """Return a SHA-256 fingerprint of an API key without storing the secret."""
    return hashlib.sha256((api_key or "").encode("utf-8")).hexdigest()


def compute_intent_hash(
    api_key: str,
    awb: str,
    ndr_id: str | None,
    intent_type: str,
    payload: dict[str, Any],
) -> str:
    """Compute SHA-256 over tenant fingerprint, awb, ndr_id, intent_type, and payload without note."""
    payload_without_note = {k: v for k, v in payload.items() if k != "note"}
    canonical = json.dumps(
        {
            "api_key_fingerprint": compute_api_key_fingerprint(api_key),
            "awb": awb,
            "ndr_id": ndr_id or "",
            "intent_type": intent_type,
            "payload": payload_without_note,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class WritebackEntry(Base):
    """Persistent write-back ledger record tracking one Idempotency-Key per intent."""

    __tablename__ = "writeback_ledger"
    __table_args__ = (
        Index(
            "ix_writeback_tenant_awb_type_id",
            "tenant_fingerprint",
            "awb",
            "intent_type",
            "id",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    idempotency_key: Mapped[str] = mapped_column(
        String(64), unique=True, index=True, nullable=False
    )
    tenant_fingerprint: Mapped[str] = mapped_column(
        String(64), index=True, nullable=False
    )
    intent_hash: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    awb: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    ndr_id: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    intent_type: Mapped[str] = mapped_column(String(32), nullable=False)
    request_body_json: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending")
    response_status: Mapped[int | None] = mapped_column(Integer, nullable=True)
    response_body_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow
    )


def get_or_create_intent(
    session: Session,
    awb: str,
    intent_type: str,
    payload: dict[str, Any],
    api_key: str = "",
    ndr_id: str | None = None,
) -> tuple[WritebackEntry, bool]:
    """Return the most recent matching intent or create a new pending ledger entry.

    Reuses an existing entry only when it is the most recent intent for the same
    (tenant_fingerprint, awb, intent_type), has the same intent_hash, and has status
    in {"pending", "ambiguous", "succeeded"}. Otherwise marks older pending/ambiguous
    entries for that tenant/awb/intent_type as "superseded" and creates a new entry
    with a fresh UUID idempotency_key.
    """
    if intent_type not in VALID_INTENT_TYPES:
        allowed = ", ".join(sorted(VALID_INTENT_TYPES))
        raise ValueError(f"Invalid intent_type {intent_type!r}. Must be one of: {allowed}.")

    tenant_fp = compute_api_key_fingerprint(api_key)
    intent_hash = compute_intent_hash(api_key, awb, ndr_id, intent_type, payload)
    request_body_json = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )

    latest = (
        session.query(WritebackEntry)
        .filter(
            WritebackEntry.tenant_fingerprint == tenant_fp,
            WritebackEntry.awb == awb,
            WritebackEntry.intent_type == intent_type,
        )
        .order_by(WritebackEntry.id.desc())
        .first()
    )

    if (
        latest is not None
        and latest.intent_hash == intent_hash
        and latest.status in {"pending", "ambiguous", "succeeded"}
    ):
        return latest, False

    now = _utcnow()
    older_open = (
        session.query(WritebackEntry)
        .filter(
            WritebackEntry.tenant_fingerprint == tenant_fp,
            WritebackEntry.awb == awb,
            WritebackEntry.intent_type == intent_type,
            WritebackEntry.status.in_(["pending", "ambiguous"]),
        )
        .all()
    )
    for older in older_open:
        older.status = "superseded"
        older.updated_at = now

    entry = WritebackEntry(
        idempotency_key=str(uuid.uuid4()),
        tenant_fingerprint=tenant_fp,
        intent_hash=intent_hash,
        awb=awb,
        ndr_id=ndr_id or "",
        intent_type=intent_type,
        request_body_json=request_body_json,
        status="pending",
        attempts=0,
        created_at=now,
        updated_at=now,
    )
    session.add(entry)
    session.commit()
    session.refresh(entry)
    return entry, True


def _get_entry(session: Session, entry_id: int) -> WritebackEntry:
    entry = session.get(WritebackEntry, entry_id)
    if entry is None:
        raise ValueError(f"WritebackEntry id={entry_id} not found.")
    return entry


def mark_attempt(session: Session, entry_id: int) -> WritebackEntry:
    """Increment attempt count and persist before or during an HTTP call."""
    entry = _get_entry(session, entry_id)
    entry.attempts += 1
    entry.updated_at = _utcnow()
    session.commit()
    session.refresh(entry)
    return entry


def mark_succeeded(
    session: Session,
    entry_id: int,
    response_status: int,
    response_body: Any,
) -> WritebackEntry:
    """Mark a ledger entry as succeeded and cache its response."""
    entry = _get_entry(session, entry_id)
    entry.status = "succeeded"
    entry.response_status = response_status
    entry.response_body_json = json.dumps(
        response_body, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    entry.last_error = None
    entry.updated_at = _utcnow()
    session.commit()
    session.refresh(entry)
    return entry


def mark_failed_permanent(
    session: Session,
    entry_id: int,
    response_status: int | None,
    response_body: Any,
    error: str,
) -> WritebackEntry:
    """Mark a ledger entry as permanently failed (e.g. non-429 4xx)."""
    entry = _get_entry(session, entry_id)
    entry.status = "failed_permanent"
    entry.response_status = response_status
    entry.response_body_json = (
        json.dumps(response_body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        if response_body is not None
        else None
    )
    entry.last_error = error
    entry.updated_at = _utcnow()
    session.commit()
    session.refresh(entry)
    return entry


def mark_ambiguous(session: Session, entry_id: int, error: str) -> WritebackEntry:
    """Mark a ledger entry as ambiguous when write outcome cannot be confirmed."""
    entry = _get_entry(session, entry_id)
    entry.status = "ambiguous"
    entry.last_error = error
    entry.updated_at = _utcnow()
    session.commit()
    session.refresh(entry)
    return entry
