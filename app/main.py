"""FastAPI entrypoint for Dellivery NDR Rescue (Ops Console, Customer Chat, Poller, Eval)."""

import asyncio
from contextlib import asynccontextmanager, suppress
import logging
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.access_policy import (
    EvalCredentialExpiredError, SecretAndPIIRedactingFilter,
    decrypt_eval_credential, purge_expired_eval_credentials,
)
from app.agent import generate_opener, handle_customer_message, normalize_language
import app.config as config_module
from app.config import settings
from app.db import SessionLocal, init_db
from app.llm_client import GeminiLLMClient
from app.models import Conversation
from app.ops_routes import require_ops_auth, router as ops_router
from app.poller import poll_open_ndrs, sweep_no_reply_reminders
from app.state_store import (
    CLOSED_CONVERSATION_STATES,
    CustomerOptedOutError,
    TenantMismatchError,
    add_message,
    create_conversation,
    upsert_shipment_from_ndr,
)
from app.tms_client import TMSClient, TMSClientError

logger = logging.getLogger(__name__)

# Parent logger filters do not run on propagated child records.
_redactor = SecretAndPIIRedactingFilter()
for _name in ("app", "app.main", "app.ops_routes", "app.agent", "app.tms_client",
              "app.llm_client", "app.poller", "app.access_policy", "app.writeback_service",
              "app.state_store", "uvicorn.access", "uvicorn.error", "httpx", "httpcore"):
    logging.getLogger(_name).addFilter(_redactor)

_STATIC_DIR = Path(__file__).resolve().parent / "static"


class EvalConversationCreateRequest(BaseModel):
    """Request payload for POST /api/eval/conversations."""

    awb: str
    tms_api_key: str


class EvalMessageCreateRequest(BaseModel):
    """Request payload for POST /api/eval/conversations/{conversation_id}/messages."""

    text: str


def _run_sweep_sync(
    session_factory,
    runtime_settings: config_module.Settings,
) -> None:
    """Run synchronous reminder sweep outside the event loop."""
    with session_factory() as session:
        sweep_no_reply_reminders(
            session,
            reminder_after_minutes=runtime_settings.reminder_after_minutes,
            escalate_after_minutes=runtime_settings.escalate_after_minutes,
            tenant_api_key=runtime_settings.tms_api_key,
            runtime_settings=runtime_settings,
        )


async def _poller_loop(fastapi_app: FastAPI) -> None:
    """Periodic background LOW-priority NDR poll + reminder/escalation sweep."""
    await asyncio.sleep(10)
    while True:
        runtime_settings = (
            getattr(fastapi_app.state, "settings_override", None)
            or config_module.settings
        )
        session_factory = (
            getattr(fastapi_app.state, "session_factory", None) or SessionLocal
        )
        tms_client = getattr(fastapi_app.state, "tms_client", None)
        if tms_client is None:
            tms_client = TMSClient(
                session_factory=session_factory,
                api_key=runtime_settings.tms_api_key,
            )
            fastapi_app.state.tms_client = tms_client
            fastapi_app.state.owned_tms_client = tms_client

        try:
            await poll_open_ndrs(
                session_factory,
                tms_client,
                api_key=runtime_settings.tms_api_key,
                max_pages=None,
                max_new_conversations=runtime_settings.outreach_batch_size,
            )
            await asyncio.to_thread(_run_sweep_sync, session_factory, runtime_settings)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Background poller cycle failed: %s", type(exc).__name__)

        await asyncio.sleep(runtime_settings.poll_interval_seconds)


async def _reminder_sweep_loop(fastapi_app: FastAPI) -> None:
    """Periodic reminder sweep and eval-key purge, independent of TMS polling (0 TMS calls)."""
    while True:
        runtime_settings = (
            getattr(fastapi_app.state, "settings_override", None)
            or config_module.settings
        )
        session_factory = (
            getattr(fastapi_app.state, "session_factory", None) or SessionLocal
        )
        if not runtime_settings.enable_reminder_sweep or not runtime_settings.tms_api_key:
            await asyncio.sleep(runtime_settings.reminder_sweep_interval_seconds)
            continue

        try:
            await asyncio.to_thread(_run_sweep_sync, session_factory, runtime_settings)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Background reminder sweep failed: %s", type(exc).__name__)

        await asyncio.sleep(runtime_settings.reminder_sweep_interval_seconds)


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI):
    """Initialize DB schema, optionally start poller/reminder loops, and clean up on exit."""
    init_db()
    runtime_settings = (
        getattr(fastapi_app.state, "settings_override", None) or config_module.settings
    )
    poller_task: asyncio.Task[None] | None = None
    if runtime_settings.enable_poller and runtime_settings.tms_api_key:
        poller_task = asyncio.create_task(_poller_loop(fastapi_app))
    reminder_task: asyncio.Task[None] | None = None
    if runtime_settings.enable_reminder_sweep and runtime_settings.tms_api_key:
        reminder_task = asyncio.create_task(_reminder_sweep_loop(fastapi_app))

    try:
        yield
    finally:
        for bg_task in (poller_task, reminder_task):
            if bg_task is not None:
                bg_task.cancel()
                with suppress(asyncio.CancelledError):
                    await bg_task
        manual_poll_task = getattr(fastapi_app.state, "ops_poll_task", None)
        if manual_poll_task is not None and not manual_poll_task.done():
            manual_poll_task.cancel()
            with suppress(asyncio.CancelledError):
                await manual_poll_task
        owned_tms = getattr(fastapi_app.state, "owned_tms_client", None)
        if owned_tms is not None:
            await owned_tms.aclose()


app = FastAPI(title="Dellivery NDR Rescue", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(_STATIC_DIR), html=False), name="static")
app.include_router(ops_router)


def _runtime_settings() -> config_module.Settings:
    return getattr(app.state, "settings_override", None) or settings


def _ensure_eval_hooks_enabled() -> None:
    enabled = getattr(app.state, "eval_hooks_enabled", None)
    is_enabled = _runtime_settings().enable_eval_hooks if enabled is None else bool(enabled)
    if not is_enabled:
        raise HTTPException(status_code=404, detail="Not Found")


def _get_session_factory():
    return getattr(app.state, "session_factory", None) or SessionLocal


def _get_tms_client() -> TMSClient:
    client = getattr(app.state, "tms_client", None)
    if client is None:
        client = TMSClient(session_factory=_get_session_factory())
        app.state.tms_client = client
        app.state.owned_tms_client = client
    return client


def _get_llm_client() -> GeminiLLMClient | None:
    if hasattr(app.state, "llm_client"):
        return app.state.llm_client
    rs = getattr(app.state, "settings_override", None) or config_module.settings
    client = GeminiLLMClient(
        api_key=rs.llm_api_key,
        model=rs.llm_model,
        input_cost_per_1m_usd=rs.llm_input_cost_per_1m_usd,
        output_cost_per_1m_usd=rs.llm_output_cost_per_1m_usd,
        usd_to_inr=rs.usd_to_inr,
    )
    app.state.llm_client = client
    return client


@app.get("/")
def ops_console(_ops_user: str = Depends(require_ops_auth)) -> FileResponse:
    """Serve the Ops Console UI behind HTTP Basic auth."""
    return FileResponse(_STATIC_DIR / "index.html", media_type="text/html",
                        headers={"Cache-Control": "private, no-store"})


@app.get("/chat")
def customer_chat_ui() -> FileResponse:
    """Serve the WhatsApp-style customer web chat UI."""
    return FileResponse(_STATIC_DIR / "chat.html", media_type="text/html",
                        headers={"Cache-Control": "private, no-store"})


@app.get("/health")
def health() -> dict[str, object]:
    """Return service health status and eval hook availability."""
    return {
        "status": "ok",
        "eval_hooks_enabled": settings.enable_eval_hooks,
    }


@app.post("/api/eval/conversations")
async def create_eval_conversation(
    payload: EvalConversationCreateRequest,
) -> dict[str, Any]:
    """Start an eval conversation for a single AWB fetched via GET /v1/ndr?awb=..."""
    _ensure_eval_hooks_enabled()
    runtime = _runtime_settings()
    session_factory = _get_session_factory()
    with session_factory() as session:
        purge_expired_eval_credentials(session, runtime)

    tms_client = _get_tms_client()
    if not payload.tms_api_key.strip():
        raise HTTPException(422, "Evaluator credential is required.")

    try:
        ndr_response = await tms_client.get_ndr_by_awb(
            payload.awb, api_key=payload.tms_api_key
        )
    except (TMSClientError, ValueError) as exc:
        logger.warning("Eval start TMS lookup failed for AWB %s: %s", payload.awb, type(exc).__name__)
        raise HTTPException(
            status_code=502,
            detail="Failed to fetch NDR record from TMS.",
        ) from exc

    records = ndr_response.get("data") if isinstance(ndr_response, dict) else None
    if not isinstance(records, list) or not records:
        raise HTTPException(status_code=404, detail="NDR not found for AWB.")

    ndr_payload = records[0]
    with session_factory() as session:
        try:
            shipment = upsert_shipment_from_ndr(
                session, ndr_payload, tenant_api_key=payload.tms_api_key
            )
        except TenantMismatchError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        lang = normalize_language(shipment.preferred_language)
        try:
            conv = create_conversation(
                session,
                shipment.awb,
                channel="eval",
                language=lang,
                eval_tms_api_key=payload.tms_api_key,
                runtime_settings=runtime,
            )
        except ValueError as exc:
            raise HTTPException(422, "Cannot store evaluator credential.") from exc
        except CustomerOptedOutError:
            existing_conv = (
                session.query(Conversation)
                .filter(
                    Conversation.awb == shipment.awb,
                    Conversation.channel == "eval",
                )
                .order_by(Conversation.started_at.desc())
                .first()
            )
            return {
                "conversation_id": existing_conv.id if existing_conv else "",
                "messages": [],
            }

        opener_text = generate_opener(shipment, language=lang)
        add_message(session, conv.id, "agent", opener_text)
        return {
            "conversation_id": conv.id,
            "messages": [{"text": opener_text}],
        }


@app.post("/api/eval/conversations/{conversation_id}/messages")
async def post_eval_message(
    conversation_id: str,
    payload: EvalMessageCreateRequest,
) -> dict[str, Any]:
    """Process a customer message inside an eval conversation."""
    _ensure_eval_hooks_enabled()

    session_factory = _get_session_factory()
    tms_client = _get_tms_client()
    llm_client = _get_llm_client()

    with session_factory() as session:
        conv = session.get(Conversation, conversation_id)
        if conv is None or conv.channel != "eval":
            raise HTTPException(status_code=404, detail="Conversation not found.")

        runtime = _runtime_settings()
        session.info["runtime_settings"] = runtime
        try:
            # Check inactivity before adding a message can refresh last_message_at.
            if conv.eval_tms_api_key or conv.state not in CLOSED_CONVERSATION_STATES:
                if not decrypt_eval_credential(conv.eval_tms_api_key, conv, runtime):
                    raise EvalCredentialExpiredError("Evaluator credential expired. Start a new conversation.")
        except EvalCredentialExpiredError as exc:
            raise HTTPException(410, str(exc)) from exc

        try:
            replies = await handle_customer_message(
                session,
                tms_client,
                llm_client,
                conversation_id,
                payload.text,
            )
        except Exception as exc:
            logger.exception(
                "Eval message handling error for conversation %s: %s",
                conversation_id,
                type(exc).__name__,
            )
            return {"messages": []}

        return {"messages": [{"text": msg_text} for msg_text in replies]}
