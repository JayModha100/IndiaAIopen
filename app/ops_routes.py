"""FastAPI routes for Ops Console (/api/ops/*), Customer Chat (/api/chat/*), and Webhooks."""

import asyncio
from collections import deque
from datetime import datetime, timedelta, timezone
import hmac
import json
import logging
import time
from typing import Any
import uuid
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel, ConfigDict
from sqlalchemy import exists, select, text
from sqlalchemy.orm.exc import StaleDataError

from app.conversation_policy import get_conversation_lock, set_conversation_ownership

from app.agent import (
    generate_opener,
    handle_customer_message,
    normalize_language,
    trigger_no_reply_reminder,
)
import app.config as config_module
from app.db import SessionLocal, normalize_database_url
from app.access_policy import (
    authorize_ops_conversation, authorize_public_chat_conversation, ops_tenant,
    decrypt_eval_credential, EvalCredentialExpiredError, purge_expired_eval_credentials,
)
from app.ledger import WritebackEntry, compute_api_key_fingerprint
from app.privacy_policy import sanitize_timeline
from app.llm_client import GeminiLLMClient
from app.models import Conversation, LlmUsageEvent, Message, Shipment
from app.poller import poll_open_ndrs, sweep_no_reply_reminders
from app.state_store import (
    TERMINAL_CONVERSATION_STATES,
    CustomerOptedOutError,
    TenantMismatchError,
    add_message,
    append_timeline_event,
    compute_rto_risk,
    create_conversation,
    get_ops_analytics,
    get_ops_metrics,
    get_resolution_source,
    get_sanitized_writebacks,
    get_shipment_timeline,
    serialize_conversation,
    upsert_shipment_from_ndr,
)
from app.tms_client import TMSClient, TMSClientError, TMSPermanentError
from app.tms_contracts import verify_write_outcome
from app.voice_fallback import handle_voice_input, start_outbound_voice_call

logger = logging.getLogger(__name__)

router = APIRouter()
_basic_auth = HTTPBasic(auto_error=False)

_VALID_REASON_CODES: frozenset[str] = frozenset(
    {
        "CUSTOMER_NOT_REACHABLE",
        "ADDRESS_ISSUE",
        "FUTURE_DELIVERY_REQUESTED",
        "CUSTOMER_REFUSED",
        "COD_NOT_READY",
    }
)


class TakeoverRequest(BaseModel):
    enabled: bool


class OpsReplyRequest(BaseModel):
    text: str


class ChatStartRequest(BaseModel):
    isolated_demo: bool = False
    awb: str | None = None
    reason_code: str | None = None
    language: str | None = None
    customer_name: str | None = None


class ChatMessageRequest(BaseModel):
    text: str


class VoiceInputRequest(BaseModel):
    dtmf: str | None = None
    speech_text: str | None = None


class WebhookNdrRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    awb: str


def get_runtime_settings(request: Request) -> config_module.Settings:
    """Return per-app settings override (if set in tests) or loaded config settings."""
    override = getattr(request.app.state, "settings_override", None)
    if override is not None:
        return override
    return config_module.settings


def _get_session_factory(request: Request):
    return getattr(request.app.state, "session_factory", None) or SessionLocal


def _get_tms_client(request: Request) -> TMSClient:
    client = getattr(request.app.state, "tms_client", None)
    if client is None:
        client = TMSClient(
            api_key=get_runtime_settings(request).tms_api_key,
            session_factory=_get_session_factory(request),
        )
        request.app.state.tms_client = client
        request.app.state.owned_tms_client = client
    return client


def _get_llm_client(request: Request) -> GeminiLLMClient | None:
    if hasattr(request.app.state, "llm_client"):
        return request.app.state.llm_client
    rs = get_runtime_settings(request)
    client = GeminiLLMClient(
        api_key=rs.llm_api_key,
        model=rs.llm_model,
        input_cost_per_1m_usd=rs.llm_input_cost_per_1m_usd,
        output_cost_per_1m_usd=rs.llm_output_cost_per_1m_usd,
        usd_to_inr=rs.usd_to_inr,
    )
    request.app.state.llm_client = client
    return client


def _verify_ops_credentials(
    credentials: HTTPBasicCredentials | None,
    runtime_settings: config_module.Settings,
) -> None:
    """Enforce HTTP Basic auth with constant-time compare; refuse if OPS_PASSWORD unset."""
    if not runtime_settings.ops_auth_enabled:
        return
    expected_pass = runtime_settings.ops_password or ""
    expected_user = runtime_settings.ops_username or ""
    if not expected_pass or credentials is None:
        raise HTTPException(
            status_code=401,
            detail="Ops authentication required.",
            headers={"WWW-Authenticate": "Basic"},
        )

    user_ok = hmac.compare_digest(
        credentials.username.encode("utf-8"),
        expected_user.encode("utf-8"),
    )
    pass_ok = hmac.compare_digest(
        credentials.password.encode("utf-8"),
        expected_pass.encode("utf-8"),
    )
    if not (user_ok and pass_ok):
        raise HTTPException(
            status_code=401,
            detail="Invalid Ops credentials.",
            headers={"WWW-Authenticate": "Basic"},
        )


def require_ops_auth(
    request: Request,
    credentials: HTTPBasicCredentials | None = Depends(_basic_auth),
) -> str:
    """FastAPI dependency protecting Ops UI and /api/ops/* endpoints."""
    runtime_settings = get_runtime_settings(request)
    if not runtime_settings.ops_auth_enabled:
        return runtime_settings.ops_username or "ops"
    _verify_ops_credentials(credentials, runtime_settings)
    return credentials.username if credentials else ""


def _verify_webhook_token(
    token: str | None, runtime_settings: config_module.Settings
) -> None:
    secret = runtime_settings.webhook_secret or ""
    if not secret:
        return
    if not token:
        raise HTTPException(status_code=401, detail="Invalid webhook token.")
    if not hmac.compare_digest(token.encode("utf-8"), secret.encode("utf-8")):
        raise HTTPException(status_code=401, detail="Invalid webhook token.")


def _check_demo_rate_limit(request: Request) -> None:
    """Sliding-window rate limiter per client host for public sandbox demo creation."""
    max_requests = int(getattr(request.app.state, "demo_rate_limit_max", 5))
    window_seconds = float(getattr(request.app.state, "demo_rate_limit_window", 60.0))
    clock_fn = getattr(request.app.state, "rate_limit_clock_fn", time.monotonic)
    buckets: dict[str, deque[float]] | None = getattr(
        request.app.state, "demo_rate_buckets", None
    )
    if buckets is None:
        buckets = {}
        request.app.state.demo_rate_buckets = buckets

    client_ip = request.client.host if request.client else "unknown"
    now = clock_fn()
    bucket = buckets.setdefault(client_ip, deque())
    while bucket and (now - bucket[0]) >= window_seconds:
        bucket.popleft()
    if len(bucket) >= max_requests:
        raise HTTPException(
            status_code=429,
            detail="Too many demo chat sessions started. Please try again shortly.",
        )
    bucket.append(now)


def mask_phone(phone: str | None) -> str | None:
    """Mask customer phone number keeping only the trailing 4 digits."""
    if not phone:
        return None
    digits = "".join(ch for ch in str(phone) if ch.isdigit())
    if len(digits) >= 4:
        return f"******{digits[-4:]}"
    return "****"


def _serialize_shipment_safe(shipment: Shipment) -> dict[str, Any]:
    return {
        "awb": shipment.awb,
        "ndr_id": shipment.ndr_id,
        "brand": shipment.brand,
        "reason_code": shipment.reason_code,
        "courier_remark": shipment.courier_remark,
        "attempt_no": shipment.attempt_no,
        "attempted_at": shipment.attempted_at,
        "payment_mode": shipment.payment_mode,
        "cod_amount": shipment.cod_amount,
        "customer_name": shipment.customer_name,
        "customer_phone": mask_phone(shipment.customer_phone),
        "preferred_language": shipment.preferred_language,
        "address_line1": shipment.address_line1,
        "address_landmark": shipment.address_landmark,
        "address_city": shipment.address_city,
        "address_pincode": shipment.address_pincode,
        "status": shipment.status,
        "outcome_action": shipment.outcome_action,
    }


def _drawer_fields(session, shipment: Shipment, tenant_fp: str) -> dict[str, Any]:
    """Read confirmed details for this NDR without fetching TMS or exposing raw bodies."""
    fields = {
        "next_attempt_date": None, "next_attempt_slot": None,
        "payment_link": None, "action_taken": shipment.outcome_action,
    }
    rows = (
        session.query(WritebackEntry.intent_type, WritebackEntry.request_body_json,
                      WritebackEntry.response_body_json)
        .filter(
            WritebackEntry.tenant_fingerprint == tenant_fp,
            WritebackEntry.awb == shipment.awb,
            WritebackEntry.ndr_id == (shipment.ndr_id or ""),
            WritebackEntry.status == "succeeded",
            WritebackEntry.intent_type.in_(("reattempt", "payment_mode")),
        )
        .order_by(WritebackEntry.updated_at.desc(), WritebackEntry.id.desc())
    )
    seen = set()
    for kind, request, response in rows:
        if kind in seen:
            continue
        seen.add(kind)
        try:
            if kind == "reattempt" and shipment.status not in {"rto_confirmed", "opted_out"}:
                # Verified writes use the same request shape even after reconciliation.
                attempt = json.loads(request)
                slot = attempt.get("slot")
                if slot in ("morning", "afternoon", "evening"):
                    fields["next_attempt_date"] = datetime.strptime(attempt["date"], "%Y-%m-%d").date().isoformat()
                    fields["next_attempt_slot"] = slot
            elif kind == "payment_mode" and shipment.payment_mode in ("PREPAID", "PREPAID_PENDING"):
                ack = json.loads(response or "{}")
                if (ack.get("payment_mode") == "PREPAID_PENDING"
                        and verify_write_outcome(kind, shipment.awb, {"mode": "prepaid"}, ack)):
                    fields["payment_link"] = ack["payment_link"]
        except (ValueError, KeyError, TypeError, AttributeError):
            continue  # Incomplete historical data should never prevent opening a case.
    return fields


def _serialize_message(msg: Message) -> dict[str, Any]:
    return {
        "id": msg.id,
        "sender": msg.sender,
        "text": msg.text,
        "created_at": msg.created_at.isoformat() if msg.created_at else None,
    }


def _parse_uuid_or_404(conversation_id: str) -> str:
    try:
        parsed = uuid.UUID(conversation_id)
    except (ValueError, AttributeError) as exc:
        raise HTTPException(status_code=404, detail="Conversation not found.") from exc
    return str(parsed)


def _extract_ndr_payload(raw_response: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(raw_response, dict):
        return None
    if raw_response.get("awb"):
        return raw_response
    for key in ("ndr", "data"):
        nested = raw_response.get(key)
        if isinstance(nested, dict) and nested.get("awb"):
            return nested
        if isinstance(nested, list) and nested and isinstance(nested[0], dict):
            return nested[0]
    return None


_WEEKDAY_NAMES: dict[str, list[str]] = {
    "en": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
    "hinglish": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
    "hi": ["सोमवार", "मंगलवार", "बुधवार", "गुरुवार", "शुक्रवार", "शनिवार", "रविवार"],
    "ta": ["திங்கள்", "செவ்வாய்", "புதன்", "வியாழன்", "வெள்ளி", "சனி", "ஞாயிறு"],
}
_EVENING_WORD: dict[str, str] = {
    "en": "evening",
    "hinglish": "shaam",
    "hi": "शाम",
    "ta": "மாலை",
}


def build_quick_reply_chips(
    shipment: Shipment,
    language: str | None = None,
    *,
    now_ist: datetime | None = None,
) -> list[dict[str, str]]:
    """Build localized quick-reply chips with nearest non-Sunday IST date and conditional UPI."""
    lang = normalize_language(language or shipment.preferred_language)
    tz = ZoneInfo(config_module.settings.app_timezone)
    ist_now = now_ist.astimezone(tz) if (now_ist and now_ist.tzinfo) else (
        now_ist.replace(tzinfo=tz) if now_ist else datetime.now(tz)
    )
    today_ist = ist_now.date()

    target_date = today_ist
    for offset in (1, 2, 3):
        candidate = today_ist + timedelta(days=offset)
        if candidate.weekday() != 6:  # Exclude Sunday
            target_date = candidate
            break
    if target_date.weekday() == 6:
        target_date = today_ist + timedelta(days=1)

    day_name = _WEEKDAY_NAMES.get(lang, _WEEKDAY_NAMES["en"])[target_date.weekday()]
    slot_word = _EVENING_WORD.get(lang, "evening")
    date_iso = target_date.isoformat()

    chips: list[dict[str, str]] = [
        {
            "label": f"{day_name} {slot_word}",
            "text": f"{day_name} ({date_iso}) {slot_word}",
            "kind": "primary",
        },
        {
            "label": {
                "en": "Update address",
                "hinglish": "Address update karo",
                "hi": "पता अपडेट करें",
                "ta": "முகவரியை மாற்று",
            }[lang],
            "text": {
                "en": "I want to update my delivery address",
                "hinglish": "Mujhe apna address update karna hai",
                "hi": "मुझे अपना डिलीवरी पता अपडेट करना है",
                "ta": "எனது டெலிவரி முகவரியை மாற்ற வேண்டும்",
            }[lang],
            "kind": "action",
        },
    ]

    if str(shipment.reason_code or "").upper() == "COD_NOT_READY":
        chips.append(
            {
                "label": {
                    "en": "Pay online (UPI)",
                    "hinglish": "Online pay (UPI)",
                    "hi": "ऑनलाइन भुगतान (UPI)",
                    "ta": "ஆன்லைன் செலுத்து (UPI)",
                }[lang],
                "text": {
                    "en": "I can pay online via UPI",
                    "hinglish": "Main online UPI se pay kar dunga",
                    "hi": "मैं ऑनलाइन यूपीआई से भुगतान कर दूंगा",
                    "ta": "நான் ஆன்லைனில் யூபிஐ மூலம் செலுத்துகிறேன்",
                }[lang],
                "kind": "action",
            }
        )

    chips.append(
        {
            "label": {
                "en": "Cancel order",
                "hinglish": "Order cancel karo",
                "hi": "ऑर्डर रद्द करें",
                "ta": "ஆர்டரை ரத்து செய்",
            }[lang],
            "text": {
                "en": "Please cancel and return it",
                "hinglish": "Order cancel karo, wapas bhej do",
                "hi": "कृपया ऑर्डर रद्द कीजिए",
                "ta": "ஆர்டரை ரத்து செய்யுங்கள்",
            }[lang],
            "kind": "action",
        }
    )

    chips.append({"label": "STOP", "text": "STOP", "kind": "stop"})
    return chips


# --- Ops Endpoints (/api/ops/*) ---


@router.get("/api/ops/metrics")
def ops_metrics(
    request: Request,
    _ops_user: str = Depends(require_ops_auth),
) -> dict[str, Any]:
    """Return live M5 Ops metrics strictly scoped to the active tenant and web_chat channel."""
    runtime_settings = get_runtime_settings(request)
    tenant_fp = ops_tenant(runtime_settings)
    session_factory = _get_session_factory(request)
    with session_factory() as session:
        return get_ops_metrics(session, tenant_fingerprint=tenant_fp)


@router.get("/api/ops/analytics")
def ops_analytics(
    request: Request,
    _ops_user: str = Depends(require_ops_auth),
) -> dict[str, Any]:
    """Return tenant-scoped G1 analytics (funnel, breakdowns, LLM usage/cost, unit economics)."""
    runtime_settings = get_runtime_settings(request)
    tenant_fp = ops_tenant(runtime_settings)
    session_factory = _get_session_factory(request)
    with session_factory() as session:
        return get_ops_analytics(session, tenant_fingerprint=tenant_fp)


@router.get("/api/ops/system-health")
def ops_system_health(
    request: Request,
    _ops_user: str = Depends(require_ops_auth),
) -> dict[str, Any]:
    """Return sanitized integration & database health (executes SELECT 1)."""
    runtime_settings = get_runtime_settings(request)
    normalized_url = normalize_database_url(runtime_settings.database_url)
    backend = "postgresql" if normalized_url.startswith("postgresql") else "sqlite"

    session_factory = _get_session_factory(request)
    db_connected = False
    try:
        with session_factory() as session:
            session.execute(text("SELECT 1"))
            db_connected = True
    except Exception:
        db_connected = False

    return {
        "database": {"backend": backend, "connected": db_connected},
        "tms": {
            "base_url": runtime_settings.tms_base_url,
            "api_key_configured": bool(runtime_settings.tms_api_key),
        },
        "llm": {
            "model": runtime_settings.llm_model,
            "api_key_configured": bool(runtime_settings.llm_api_key),
        },
        "eval_hooks_enabled": runtime_settings.enable_eval_hooks,
        "poller_enabled": runtime_settings.enable_poller,
        "webhook_path": "/api/webhooks/ndr",
        "openapi_docs_path": "/docs",
    }


_BUCKETS = {
    "action": ("open", "in_progress", "escalated_ops", "human_takeover"),
    "rescued": ("rescued",),
    "rto": ("rto_confirmed",),
    "closed": ("opted_out", "closed_abusive"),
    "all": (),
}


@router.get("/api/ops/conversations")
def list_ops_conversations(
    request: Request,
    status: str | None = None,
    bucket: str | None = None,
    reason_code: str | None = None,
    language: str | None = None,
    brand: str | None = None,
    channel: str | None = None,
    q: str | None = None,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    _ops_user: str = Depends(require_ops_auth),
) -> dict[str, Any]:
    """Return filterable conversation list joined with shipment summary, priority, and latest message."""
    runtime_settings = get_runtime_settings(request)
    tenant_fp = ops_tenant(runtime_settings)
    session_factory = _get_session_factory(request)
    with session_factory() as session:
        query = (
            session.query(Conversation, Shipment)
            .join(Shipment, Conversation.awb == Shipment.awb)
            .filter(Conversation.channel == "web_chat")
        )
        query = query.filter(Conversation.tenant_fingerprint == tenant_fp,
                             Shipment.tenant_fingerprint == tenant_fp)
        if bucket:
            states = _BUCKETS.get(bucket.strip().lower())
            if states is None:
                raise HTTPException(422, "Unknown queue bucket.")
            if states:
                query = query.filter(Shipment.status.in_(states) | Conversation.state.in_(states))
        if status:
            statuses = [part.strip() for part in status.split(",") if part.strip()]
            if statuses:
                query = query.filter(
                    Shipment.status.in_(statuses) | Conversation.state.in_(statuses)
                )
        if reason_code:
            query = query.filter(Shipment.reason_code == reason_code.strip())
        if language:
            query = query.filter(Conversation.language == language.strip())
        if brand:
            query = query.filter(Shipment.brand == brand.strip())
        if channel:
            query = query.filter(Conversation.channel == channel.strip())
        if q and q.strip():
            term = f"%{q.strip()}%"
            query = query.filter(
                Shipment.awb.ilike(term) | Shipment.customer_name.ilike(term)
            )

        total = query.count()
        # Avoid two extra database round trips for each displayed row.
        latest_id = (
            select(Message.id).where(Message.conversation_id == Conversation.id)
            .order_by(Message.created_at.desc(), Message.id.desc())
            .limit(1).correlate(Conversation).scalar_subquery()
        )
        has_human = exists().where(
            Message.conversation_id == Conversation.id, Message.sender == "human_ops"
        ).correlate(Conversation)
        rows = (
            query.add_columns(Message, has_human)
            .outerjoin(Message, Message.id == latest_id)
            .order_by(Conversation.last_message_at.desc().nulls_last(), Conversation.id.desc())
            .offset(offset).limit(limit).all()
        )

        items: list[dict[str, Any]] = []
        for conv, shipment, latest_msg, human in rows:
            rto_risk, rto_risk_reason = compute_rto_risk(
                shipment, runtime_settings=runtime_settings
            )
            resolution_source = get_resolution_source(session, conv, shipment, has_human_ops=human)
            entry = serialize_conversation(conv)
            entry["rto_risk"] = rto_risk
            entry["rto_risk_reason"] = rto_risk_reason
            entry["resolution_source"] = resolution_source
            entry["shipment"] = _serialize_shipment_safe(shipment)
            entry["latest_message"] = (
                _serialize_message(latest_msg) if latest_msg is not None else None
            )
            items.append(entry)

        return {
            "conversations": items,
            "total": total,
            "limit": limit,
            "offset": offset,
            "has_more": offset + len(items) < total,
        }


@router.get("/api/ops/conversations/{conversation_id}")
def get_ops_conversation_detail(
    conversation_id: str,
    request: Request,
    _ops_user: str = Depends(require_ops_auth),
) -> dict[str, Any]:
    """Return conversation detail, priority, sanitized writebacks, messages, and timeline."""
    runtime_settings = get_runtime_settings(request)
    session_factory = _get_session_factory(request)
    with session_factory() as session:
        conv, shipment = authorize_ops_conversation(
            session, conversation_id, "read", runtime_settings
        )
        messages = [] if conv.channel == "eval" else (
            session.query(Message)
            .filter(Message.conversation_id == conv.id)
            .order_by(Message.created_at.asc(), Message.id.asc())
            .all()
        )
        timeline = get_shipment_timeline(session, conv.awb)
        if conv.channel == "eval":
            # Smoke inspection only: never expose free text, pending payloads,
            # unrelated threads, raw metadata or credential-bearing fields.
            timeline = [event for event in timeline if event.conversation_id in {None, conv.id}]
        rto_risk, rto_risk_reason = compute_rto_risk(
            shipment, runtime_settings=runtime_settings
        )
        resolution_source = get_resolution_source(session, conv, shipment)
        tenant_fp = conv.tenant_fingerprint or shipment.tenant_fingerprint
        writebacks = [] if conv.channel == "eval" else get_sanitized_writebacks(
            session, conv.awb, tenant_fingerprint=tenant_fp
        )
        conv_payload = serialize_conversation(conv)
        conv_payload["rto_risk"] = rto_risk
        conv_payload["rto_risk_reason"] = rto_risk_reason
        conv_payload["resolution_source"] = resolution_source

        shipment_payload = _serialize_shipment_safe(shipment)
        if conv.channel == "eval":
            shipment_payload = {k: shipment_payload[k] for k in (
                "awb", "status", "outcome_action", "reason_code", "customer_phone", "payment_mode",
            )}
        else:
            shipment_payload.update(_drawer_fields(session, shipment, tenant_fp))

        def serialize_event(ev):
            metadata = json.loads(ev.metadata_json) if ev.metadata_json else None
            summary = ev.summary
            if conv.channel == "eval":
                summary, metadata = sanitize_timeline(ev.event_type, metadata)
            return {
                "id": ev.id, "awb": ev.awb, "conversation_id": ev.conversation_id,
                "event_type": ev.event_type, "summary": summary, "metadata": metadata,
                "created_at": ev.created_at.isoformat() if ev.created_at else None,
            }

        return {
            "conversation": conv_payload,
            "rto_risk": rto_risk,
            "rto_risk_reason": rto_risk_reason,
            "resolution_source": resolution_source,
            "shipment": shipment_payload,
            "messages": [_serialize_message(m) for m in messages],
            "writebacks": writebacks,
            "timeline": [serialize_event(ev) for ev in timeline],
        }


@router.post("/api/ops/conversations/{conversation_id}/takeover")
async def toggle_human_takeover(
    conversation_id: str,
    payload: TakeoverRequest,
    request: Request,
    _ops_user: str = Depends(require_ops_auth),
) -> dict[str, Any]:
    """Enable or release human takeover for a conversation (including escalated_ops)."""
    session_factory = _get_session_factory(request)
    async with get_conversation_lock(conversation_id):
        with session_factory() as session:
            conv, _ = authorize_ops_conversation(
                session, conversation_id, "takeover", get_runtime_settings(request)
            )
            try:
                set_conversation_ownership(session, conv, payload.enabled, _ops_user)
            except StaleDataError as exc:
                session.rollback()
                raise HTTPException(409, "Conversation changed. Refresh and retry.") from exc
            return {"conversation": serialize_conversation(conv)}


@router.post("/api/ops/conversations/{conversation_id}/reply")
def post_ops_reply(
    conversation_id: str,
    payload: OpsReplyRequest,
    request: Request,
    _ops_user: str = Depends(require_ops_auth),
) -> dict[str, Any]:
    """Send a manual human_ops reply while takeover is active and customer is not opted out."""
    clean_text = (payload.text or "").strip()
    if not clean_text:
        raise HTTPException(status_code=400, detail="Reply text cannot be empty.")

    session_factory = _get_session_factory(request)
    with session_factory() as session:
        conv, shipment = authorize_ops_conversation(
            session, conversation_id, "reply", get_runtime_settings(request)
        )
        msg = add_message(session, conv.id, "human_ops", clean_text)
        append_timeline_event(
            session,
            awb=conv.awb,
            event_type="human_ops_replied",
            summary="Manual reply sent by ops agent",
            conversation_id=conv.id,
        )
        return {"message": _serialize_message(msg)}


@router.post("/api/ops/conversations/{conversation_id}/reminder")
def post_ops_reminder(
    conversation_id: str,
    request: Request,
    _ops_user: str = Depends(require_ops_auth),
) -> dict[str, Any]:
    """Manually trigger 1 polite reminder or escalate to ops on second trigger (web_chat only)."""
    session_factory = _get_session_factory(request)
    with session_factory() as session:
        conv, shipment = authorize_ops_conversation(
            session, conversation_id, "reminder", get_runtime_settings(request)
        )
        replies = trigger_no_reply_reminder(session, conv.id)
        session.refresh(conv)
        return {
            "conversation": serialize_conversation(conv),
            "messages": [{"text": text} for text in replies],
        }


@router.post("/api/ops/conversations/{conversation_id}/voice-call")
def post_ops_voice_call(
    conversation_id: str,
    request: Request,
    _ops_user: str = Depends(require_ops_auth),
) -> dict[str, Any]:
    """Trigger an outbound IVR voice call prompt for an open or no-reply web_chat case."""
    conv_uuid = _parse_uuid_or_404(conversation_id)
    runtime_settings = get_runtime_settings(request)
    session_factory = _get_session_factory(request)
    with session_factory() as session:
        conv, _ = authorize_ops_conversation(
            session, conv_uuid, "read", runtime_settings
        )
        if conv.channel != "web_chat" or conv.tenant_fingerprint != ops_tenant(runtime_settings):
            raise HTTPException(status_code=403, detail="Conversation access denied.")
        result = start_outbound_voice_call(session, conv.id)
        if result["call_status"] == "refused":
            raise HTTPException(status_code=409, detail=result["spoken_text"])
        session.refresh(conv)
        return {
            "conversation": serialize_conversation(conv),
            **result,
        }


def _sweep_reminders_sync(
    session_factory: Any,
    runtime_settings: config_module.Settings,
) -> dict[str, int]:
    with session_factory() as session:
        return sweep_no_reply_reminders(
            session,
            reminder_after_minutes=runtime_settings.reminder_after_minutes,
            escalate_after_minutes=runtime_settings.escalate_after_minutes,
            tenant_api_key=runtime_settings.tms_api_key,
            runtime_settings=runtime_settings,
        )


async def _run_background_poll(
    fastapi_app: Any,
    *,
    run_id: str,
    session_factory: Any,
    tms_client: TMSClient,
    runtime_settings: config_module.Settings,
    max_pages: int,
) -> None:
    try:
        poll_stats = await poll_open_ndrs(
            session_factory,
            tms_client,
            api_key=runtime_settings.tms_api_key,
            max_pages=max_pages,
            max_new_conversations=runtime_settings.outreach_batch_size,
        )
        reminder_stats = await asyncio.to_thread(
            _sweep_reminders_sync,
            session_factory,
            runtime_settings,
        )
        fastapi_app.state.ops_poll_state = {
            "status": "completed",
            "run_id": run_id,
            "started_at": fastapi_app.state.ops_poll_state.get("started_at"),
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "max_pages": max_pages,
            "poll": poll_stats,
            "reminders": reminder_stats,
            "error_type": None,
        }
    except asyncio.CancelledError:
        fastapi_app.state.ops_poll_state = {
            "status": "cancelled",
            "run_id": run_id,
            "started_at": fastapi_app.state.ops_poll_state.get("started_at"),
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "max_pages": max_pages,
            "poll": None,
            "reminders": None,
            "error_type": "CancelledError",
        }
        raise
    except Exception as exc:
        logger.warning("Manual background poll %s failed: %s", run_id, type(exc).__name__)
        fastapi_app.state.ops_poll_state = {
            "status": "failed",
            "run_id": run_id,
            "started_at": fastapi_app.state.ops_poll_state.get("started_at"),
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "max_pages": max_pages,
            "poll": None,
            "reminders": None,
            "error_type": type(exc).__name__,
        }


@router.post("/api/ops/poll", status_code=202)
async def trigger_ops_poll(
    request: Request,
    max_pages: int | None = Query(default=None, ge=1, le=5),
    _ops_user: str = Depends(require_ops_auth),
) -> JSONResponse:
    """Start a bounded background NDR poll + reminder sweep and return 202 immediately."""
    runtime_settings = get_runtime_settings(request)
    if not runtime_settings.tms_api_key:
        raise HTTPException(
            status_code=400,
            detail="TMS_API_KEY is not configured.",
        )

    existing_task = getattr(request.app.state, "ops_poll_task", None)
    if existing_task is not None and not existing_task.done():
        raise HTTPException(
            status_code=409,
            detail="An NDR sync run is already in progress.",
        )

    resolved_max_pages = (
        max_pages
        if max_pages is not None
        else min(5, max(1, runtime_settings.ops_poll_default_max_pages))
    )
    run_id = str(uuid.uuid4())
    started_at = datetime.now(timezone.utc).isoformat()
    initial_state = {
        "status": "running",
        "run_id": run_id,
        "started_at": started_at,
        "finished_at": None,
        "max_pages": resolved_max_pages,
        "poll": None,
        "reminders": None,
        "error_type": None,
    }
    request.app.state.ops_poll_state = initial_state

    session_factory = _get_session_factory(request)
    tms_client = _get_tms_client(request)
    request.app.state.ops_poll_task = asyncio.create_task(
        _run_background_poll(
            request.app,
            run_id=run_id,
            session_factory=session_factory,
            tms_client=tms_client,
            runtime_settings=runtime_settings,
            max_pages=resolved_max_pages,
        )
    )
    return JSONResponse(status_code=202, content=initial_state)


@router.get("/api/ops/poll/status")
def get_ops_poll_status(
    request: Request,
    _ops_user: str = Depends(require_ops_auth),
) -> dict[str, Any]:
    """Return status of the latest manual NDR sync run."""
    state = getattr(request.app.state, "ops_poll_state", None)
    if isinstance(state, dict):
        return state
    return {
        "status": "idle",
        "run_id": None,
        "started_at": None,
        "finished_at": None,
        "max_pages": None,
        "poll": None,
        "reminders": None,
        "error_type": None,
    }


# --- Customer Web Chat Endpoints (/api/chat/*) ---


@router.post("/api/chat/start")
async def start_customer_chat(
    payload: ChatStartRequest,
    request: Request,
    credentials: HTTPBasicCredentials | None = Depends(_basic_auth),
) -> dict[str, Any]:
    """Start a demo sandbox chat publicly, or start by arbitrary AWB with Ops auth."""
    runtime_settings = get_runtime_settings(request)
    session_factory = _get_session_factory(request)
    tms_client = _get_tms_client(request)

    requested_awb = (payload.awb or "").strip()
    if requested_awb:
        _verify_ops_credentials(credentials, runtime_settings)
        with session_factory() as session:
            shipment = session.get(Shipment, requested_awb)
            ndr_payload: dict[str, Any] | None = None
            if shipment is not None:
                if shipment.tenant_fingerprint != ops_tenant(runtime_settings):
                    raise HTTPException(403, "Shipment access denied.")
            else:
                if not runtime_settings.tms_api_key:
                    raise HTTPException(
                        status_code=400,
                        detail="TMS_API_KEY is required to fetch AWB from TMS.",
                    )
                try:
                    ndr_resp = await tms_client.get_ndr_by_awb(
                        requested_awb, api_key=runtime_settings.tms_api_key
                    )
                except TMSClientError as exc:
                    raise HTTPException(
                        status_code=502,
                        detail="Failed to fetch NDR record from TMS.",
                    ) from exc
                ndr_payload = _extract_ndr_payload(ndr_resp)
                if ndr_payload is None:
                    raise HTTPException(status_code=404, detail="NDR not found for AWB.")
                try:
                    shipment = upsert_shipment_from_ndr(
                        session,
                        ndr_payload,
                        tenant_api_key=runtime_settings.tms_api_key,
                    )
                except TenantMismatchError as exc:
                    raise HTTPException(status_code=409, detail=str(exc)) from exc

            lang = normalize_language(payload.language or shipment.preferred_language)
            existing_conv = (
                session.query(Conversation)
                .filter(
                    Conversation.awb == shipment.awb,
                    Conversation.attempt_no == shipment.attempt_no,
                    Conversation.channel == "web_chat",
                    Conversation.state.notin_(list(TERMINAL_CONVERSATION_STATES)),
                )
                .order_by(Conversation.started_at.desc())
                .first()
            )
            if existing_conv is not None:
                authorize_public_chat_conversation(session, existing_conv.id, runtime_settings)
                msgs = (
                    session.query(Message)
                    .filter(Message.conversation_id == existing_conv.id)
                    .order_by(Message.created_at.asc(), Message.id.asc())
                    .all()
                )
                return {
                    "conversation_id": existing_conv.id,
                    "awb": shipment.awb,
                    "shipment": _serialize_shipment_safe(shipment),
                    "messages": [_serialize_message(m) for m in msgs],
                    "quick_replies": build_quick_reply_chips(
                        shipment, existing_conv.language
                    ),
                }

            try:
                conv = create_conversation(
                    session,
                    shipment.awb,
                    channel="web_chat",
                    language=lang,
                )
            except CustomerOptedOutError as exc:
                raise HTTPException(
                    status_code=409,
                    detail="Customer phone has opted out.",
                ) from exc

            opener_text = generate_opener(shipment, language=lang)
            msg = add_message(session, conv.id, "agent", opener_text)
            return {
                "conversation_id": conv.id,
                "awb": shipment.awb,
                "shipment": _serialize_shipment_safe(shipment),
                "messages": [_serialize_message(msg)],
                "quick_replies": build_quick_reply_chips(shipment, lang),
            }

    # Public demo sandbox creation (rate-limited, never queries arbitrary AWBs)
    _check_demo_rate_limit(request)
    if not runtime_settings.tms_api_key and not payload.isolated_demo:
        raise HTTPException(
            status_code=400,
            detail="TMS_API_KEY is not configured for sandbox demo creation.",
        )

    reason = (payload.reason_code or "CUSTOMER_NOT_REACHABLE").strip().upper()
    if reason not in _VALID_REASON_CODES:
        raise HTTPException(status_code=400, detail="Unsupported reason_code.")
    lang = normalize_language(payload.language or "en")
    customer_name = (payload.customer_name or "Demo Customer").strip()[:80] or "Demo Customer"

    tenant_key = runtime_settings.tms_api_key
    try:
        if payload.isolated_demo:
            # Sandbox NDRs reuse a phone. Isolate each trial without lifting STOP.
            tenant = await tms_client.create_sandbox_tenant("chat-" + uuid.uuid4().hex[:16])
            key = tenant.get("api_key") if isinstance(tenant, dict) else None
            if not isinstance(key, str) or not key.strip() or key.strip() == tenant_key.strip():
                raise HTTPException(502, "Could not start an isolated demo. Please try again.")
            tenant_key = key.strip()
            with session_factory() as session:
                purge_expired_eval_credentials(session, runtime_settings)
                if session.scalar(select(Shipment.awb).where(
                    Shipment.tenant_fingerprint == compute_api_key_fingerprint(tenant_key)
                ).limit(1)):
                    raise HTTPException(502, "Sandbox session already used. Please try again.")
        sandbox_resp = await tms_client.create_sandbox_ndr(
            reason_code=reason,
            language=lang,
            customer_name=customer_name,
            api_key=tenant_key,
        )
    except TMSClientError as exc:
        raise HTTPException(
            status_code=502,
            detail="Failed to create sandbox NDR.",
        ) from exc

    ndr_payload = _extract_ndr_payload(sandbox_resp)
    if ndr_payload is None:
        raise HTTPException(status_code=502, detail="Unexpected sandbox NDR response.")

    with session_factory() as session:
        try:
            shipment = upsert_shipment_from_ndr(
                session,
                ndr_payload,
                tenant_api_key=tenant_key,
            )
        except TenantMismatchError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        try:
            conv = create_conversation(
                session,
                shipment.awb,
                channel="demo" if payload.isolated_demo else "web_chat",
                language=lang,
                eval_tms_api_key=tenant_key if payload.isolated_demo else None,
                runtime_settings=runtime_settings,
            )
        except CustomerOptedOutError as exc:
            raise HTTPException(
                status_code=409, detail="Demo phone is opted out."
            ) from exc

        opener_text = generate_opener(shipment, language=lang)
        msg = add_message(session, conv.id, "agent", opener_text)
        return {
            "conversation_id": conv.id,
            "awb": shipment.awb,
            "shipment": _serialize_shipment_safe(shipment),
            "messages": [_serialize_message(msg)],
            "quick_replies": build_quick_reply_chips(shipment, lang),
        }


@router.get("/api/chat/{conversation_id}")
def get_customer_chat(conversation_id: str, request: Request) -> dict[str, Any]:
    """Fetch an existing customer chat or isolated demo by UUID."""
    conv_uuid = _parse_uuid_or_404(conversation_id)
    session_factory = _get_session_factory(request)
    with session_factory() as session:
        conv, shipment = authorize_public_chat_conversation(
            session, conv_uuid, get_runtime_settings(request)
        )
        demo_info = {}
        if conv.channel == "demo":
            usage = session.scalar(
                select(LlmUsageEvent).where(
                    LlmUsageEvent.conversation_id == conv.id,
                    LlmUsageEvent.tenant_key_hash == conv.tenant_fingerprint,
                ).order_by(LlmUsageEvent.id.desc()).limit(1)
            )
            if usage is not None:
                demo_info["last_classification"] = {
                    "model": usage.model, "tokens": usage.total_tokens,
                }

        msgs = (
            session.query(Message)
            .filter(Message.conversation_id == conv.id)
            .order_by(Message.created_at.asc(), Message.id.asc())
            .all()
        )
        return {
            **demo_info,
            "conversation": serialize_conversation(conv),
            "shipment": _serialize_shipment_safe(shipment),
            "messages": [_serialize_message(m) for m in msgs],
            "quick_replies": build_quick_reply_chips(shipment, conv.language),
        }


@router.post("/api/chat/{conversation_id}/messages")
async def post_customer_chat_message(
    conversation_id: str,
    payload: ChatMessageRequest,
    request: Request,
) -> dict[str, Any]:
    """Process a customer message inside a UUID-addressed web_chat conversation."""
    conv_uuid = _parse_uuid_or_404(conversation_id)
    session_factory = _get_session_factory(request)
    runtime_settings = get_runtime_settings(request)

    with session_factory() as session:
        conv, _ = authorize_public_chat_conversation(
            session, conv_uuid, runtime_settings
        )
        session.info["runtime_settings"] = runtime_settings
        if conv.channel == "demo":
            if conv.opted_out or conv.state in TERMINAL_CONVERSATION_STATES or conv.state == "escalated_ops":
                return {"messages": [], "state": conv.state, "human_takeover": False,
                        "opted_out": conv.opted_out}
            # Check inactivity before storing a new message can refresh the TTL.
            try:
                key = decrypt_eval_credential(conv.eval_tms_api_key, conv, runtime_settings)
            except EvalCredentialExpiredError:
                key = None
            if not key or compute_api_key_fingerprint(key) != conv.tenant_fingerprint:
                raise HTTPException(410, "Demo session expired. Start a new demo.")
        tms_client = _get_tms_client(request)
        llm_client = _get_llm_client(request)

        try:
            replies = await handle_customer_message(
                session,
                tms_client,
                llm_client,
                conv_uuid,
                payload.text,
            )
        except Exception as exc:
            logger.exception(
                "Chat message handling error for %s: %s",
                conv_uuid,
                type(exc).__name__,
            )
            replies = []

        session.refresh(conv)
        return {
            "messages": [{"text": msg_text} for msg_text in replies],
            "state": conv.state,
            "human_takeover": conv.human_takeover,
            "opted_out": conv.opted_out,
        }


def _check_demo_voice_access(
    session: Any, conv: Conversation, runtime_settings: config_module.Settings
) -> None:
    if conv.channel != "demo":
        return
    try:
        key = decrypt_eval_credential(conv.eval_tms_api_key, conv, runtime_settings)
    except EvalCredentialExpiredError:
        key = None
    if not key or compute_api_key_fingerprint(key) != conv.tenant_fingerprint:
        raise HTTPException(status_code=410, detail="Demo session expired. Start a new demo.")


@router.post("/api/chat/{conversation_id}/voice/start")
def start_customer_voice_call(
    conversation_id: str,
    request: Request,
) -> dict[str, Any]:
    """Start an interactive outbound IVR voice session for a customer conversation."""
    conv_uuid = _parse_uuid_or_404(conversation_id)
    session_factory = _get_session_factory(request)
    runtime_settings = get_runtime_settings(request)
    with session_factory() as session:
        conv, _ = authorize_public_chat_conversation(
            session, conv_uuid, runtime_settings
        )
        _check_demo_voice_access(session, conv, runtime_settings)
        result = start_outbound_voice_call(session, conv.id)
        if result["call_status"] == "refused":
            raise HTTPException(status_code=409, detail=result["spoken_text"])
        return result


@router.post("/api/chat/{conversation_id}/voice/input")
async def post_customer_voice_input(
    conversation_id: str,
    payload: VoiceInputRequest,
    request: Request,
) -> dict[str, Any]:
    """Process customer DTMF keypress or speech transcript in the voice IVR."""
    conv_uuid = _parse_uuid_or_404(conversation_id)
    session_factory = _get_session_factory(request)
    runtime_settings = get_runtime_settings(request)
    with session_factory() as session:
        conv, _ = authorize_public_chat_conversation(
            session, conv_uuid, runtime_settings
        )
        session.info["runtime_settings"] = runtime_settings
        _check_demo_voice_access(session, conv, runtime_settings)
        tms_client = _get_tms_client(request)
        llm_client = _get_llm_client(request)
        result = await handle_voice_input(
            session,
            tms_client,
            llm_client,
            conv.id,
            dtmf=payload.dtmf,
            speech_text=payload.speech_text,
        )
        if result["call_status"] == "refused":
            raise HTTPException(status_code=409, detail=result["spoken_text"])
        return result


# --- Webhook Endpoint (/api/webhooks/ndr) ---


@router.post("/api/webhooks/ndr")
async def ingest_ndr_webhook(
    payload: WebhookNdrRequest,
    request: Request,
) -> dict[str, Any]:
    runtime_settings = get_runtime_settings(request)
    _verify_webhook_token(request.headers.get("X-Webhook-Secret"), runtime_settings)

    awb = (payload.awb or "").strip()
    if not awb:
        return {"status": "ignored", "awb": ""}

    if not runtime_settings.tms_api_key:
        raise HTTPException(status_code=400, detail="TMS_API_KEY is not configured.")

    tms_client = _get_tms_client(request)
    try:
        ndr_resp = await tms_client.get_ndr_by_awb(
            awb, api_key=runtime_settings.tms_api_key
        )
    except TMSPermanentError as exc:
        if exc.status_code == 404:
            return {"status": "ignored", "awb": awb}
        raise HTTPException(
            status_code=502,
            detail="Failed to verify NDR with TMS.",
        ) from exc
    except TMSClientError as exc:
        raise HTTPException(
            status_code=502,
            detail="Failed to verify NDR with TMS.",
        ) from exc

    records = ndr_resp.get("data") if isinstance(ndr_resp, dict) else None
    if not isinstance(records, list) or not records or not isinstance(records[0], dict):
        return {"status": "ignored", "awb": awb}

    ndr_payload = records[0]
    fetched_awb = str(ndr_payload.get("awb") or "").strip()
    if fetched_awb != awb:
        return {"status": "ignored", "awb": awb}

    session_factory = _get_session_factory(request)
    with session_factory() as session:
        try:
            shipment = upsert_shipment_from_ndr(
                session,
                ndr_payload,
                tenant_api_key=runtime_settings.tms_api_key,
            )
        except TenantMismatchError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    return {"status": "accepted", "awb": shipment.awb}
