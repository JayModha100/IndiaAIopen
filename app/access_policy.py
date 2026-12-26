"""Conversation boundaries, evaluator credentials and safe application logs."""

from datetime import datetime, timedelta, timezone
import logging
import re
from typing import Literal

from cryptography.fernet import Fernet, InvalidToken
from fastapi import HTTPException
from sqlalchemy import func, update
from sqlalchemy.orm import Session, object_session

from app.config import Settings
from app.ledger import compute_api_key_fingerprint
from app.models import Conversation, Shipment
from app.privacy_policy import redact_pii

_LOCAL = Fernet(Fernet.generate_key())
_PREFIX = "enc:v1:"


class EvalCredentialExpiredError(ValueError):
    """A new evaluator conversation is required."""


def ops_tenant(settings: Settings) -> str:
    return compute_api_key_fingerprint(settings.tms_api_key) if settings.tms_api_key else ""


def _load(session: Session, conversation_id: str) -> tuple[Conversation, Shipment]:
    conv = session.get(Conversation, conversation_id)
    shipment = session.get(Shipment, conv.awb) if conv else None
    if not conv or not shipment:
        raise HTTPException(404, "Conversation not found.")
    return conv, shipment


def authorize_ops_conversation(
    session: Session, conversation_id: str,
    operation: Literal["read", "takeover", "reply", "reminder"], settings: Settings,
) -> tuple[Conversation, Shipment]:
    from app.state_store import CLOSED_CONVERSATION_STATES, TERMINAL_CONVERSATION_STATES, is_phone_opted_out

    conv, shipment = _load(session, conversation_id)
    tenant = ops_tenant(settings)
    if conv.channel == "eval" and operation == "read" and settings.enable_eval_hooks:
        return conv, shipment
    if (conv.channel != "web_chat" or conv.tenant_fingerprint != tenant
            or shipment.tenant_fingerprint != tenant
            or operation not in {"read", "takeover", "reply", "reminder"}):
        raise HTTPException(403, "Conversation access denied.")
    if operation != "read":
        if (conv.opted_out or shipment.status == "opted_out"
                or is_phone_opted_out(session, shipment.customer_phone, tenant_fingerprint=tenant)):
            raise HTTPException(409, "Customer has opted out.")
        closed = CLOSED_CONVERSATION_STATES if operation == "reminder" else TERMINAL_CONVERSATION_STATES
        if conv.state in closed:
            raise HTTPException(409, "Conversation is closed.")
        if operation == "reply" and not conv.human_takeover:
            raise HTTPException(409, "Human takeover is required.")
        if operation == "reminder" and conv.human_takeover:
            raise HTTPException(409, "Reminders are suppressed during takeover.")
    return conv, shipment


def authorize_public_chat_conversation(
    session: Session, conversation_id: str, settings: Settings,
) -> tuple[Conversation, Shipment]:
    conv, shipment = _load(session, conversation_id)
    tenant = ops_tenant(settings)
    if conv.channel == "demo":
        # Only the server can issue a demo UUID. Never expose an Ops or eval
        # conversation through this branch, even if the tenant was misconfigured.
        if (not conv.tenant_fingerprint or conv.tenant_fingerprint == tenant
                or conv.tenant_fingerprint != shipment.tenant_fingerprint):
            raise HTTPException(404, "Conversation not found.")
        return conv, shipment
    if (conv.channel != "web_chat" or conv.tenant_fingerprint != tenant
            or shipment.tenant_fingerprint != tenant):
        raise HTTPException(404, "Conversation not found.")
    return conv, shipment


def _cipher(settings: Settings) -> Fernet:
    return Fernet(settings.credential_encryption_key) if settings.credential_encryption_key else _LOCAL


def encrypt_eval_credential(plaintext_key: str, settings: Settings) -> str:
    stored = _PREFIX + _cipher(settings).encrypt(plaintext_key.encode()).decode("ascii")
    if len(stored) > Conversation.eval_tms_api_key.type.length:
        raise ValueError("Evaluator credential exceeds encrypted storage capacity.")
    return stored


def _utc(value: datetime | None) -> datetime:
    value = value or datetime.now(timezone.utc)
    return value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _cutoff(settings: Settings, now_utc: datetime | None) -> datetime:
    return _utc(now_utc) - timedelta(minutes=settings.eval_credential_ttl_minutes)


def decrypt_eval_credential(
    stored_value: str | None, conversation: Conversation, settings: Settings,
    now_utc: datetime | None = None,
) -> str | None:
    last = conversation.last_message_at or conversation.started_at
    if last and _utc(last) < _cutoff(settings, now_utc):
        conversation.eval_tms_api_key = None
        session = object_session(conversation)
        if session:
            session.commit()
        raise EvalCredentialExpiredError("Evaluator credential expired. Start a new conversation.")
    if not stored_value:
        return None
    if stored_value.startswith(_PREFIX):
        try:
            return _cipher(settings).decrypt(stored_value[len(_PREFIX):].encode()).decode()
        except (InvalidToken, UnicodeError):
            raise EvalCredentialExpiredError("Evaluator credential unavailable. Start a new conversation.") from None
    if stored_value.startswith("enc:"):
        raise EvalCredentialExpiredError("Unsupported evaluator credential version.")
    # Upgrade a legacy plaintext row on its first authorized use.
    try:
        conversation.eval_tms_api_key = encrypt_eval_credential(stored_value, settings)
    except ValueError:
        conversation.eval_tms_api_key = None
        session = object_session(conversation)
        if session:
            session.commit()
        raise EvalCredentialExpiredError("Evaluator credential cannot be upgraded.") from None
    session = object_session(conversation)
    if session:
        session.commit()
    return stored_value


def purge_expired_eval_credentials(
    session: Session, settings: Settings, now_utc: datetime | None = None,
) -> int:
    result = session.execute(
        update(Conversation).where(
            Conversation.channel.in_(("eval", "demo")),
            Conversation.eval_tms_api_key.is_not(None),
            func.coalesce(Conversation.last_message_at, Conversation.started_at) < _cutoff(settings, now_utc),
        ).values(eval_tms_api_key=None).execution_options(synchronize_session="fetch")
    )
    session.commit()
    return result.rowcount


_SECRET = re.compile(
    r"""(?ix)\bbearer\s+[^\s,;"']+|enc:v1:[^\s,;"']+"""
    r"""|(?:x-webhook-secret|(?:eval_)?(?:tms_)?api_key|[?&](?:secret|token)|/webhooks/ndr/)"""
    r"""["']?\s*[:=]?\s*(?:"[^"]*"|'[^']*'|[^\s&,"';}]+)"""
)


def _safe_log(value: str) -> str:
    masked = _SECRET.sub("[REDACTED_SECRET]", value)
    clean = redact_pii(masked)
    if "[REDACTED_SECRET]" in masked and "[REDACTED_SECRET]" not in clean:
        return "[REDACTED_SECRET] " + clean
    return clean


class SecretAndPIIRedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            if record.name == "uvicorn.access" and isinstance(record.args, tuple) and len(record.args) == 5:
                # Uvicorn's formatter unpacks these five fields after filtering.
                client, method, path, version, status = record.args
                record.args = (client, method, _safe_log(str(path)), version, status)
            else:
                record.msg, record.args = _safe_log(record.getMessage()), ()
            if record.exc_info:
                record.msg = f"{record.msg} ({record.exc_info[0].__name__})"
            record.exc_info = record.exc_text = record.stack_info = None
        except Exception:
            return False
        return True
