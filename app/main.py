"""FastAPI entrypoint for Dellivery NDR Rescue with env-gated eval hooks."""

from contextlib import asynccontextmanager
import logging
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.agent import generate_opener, handle_customer_message, normalize_language
from app.config import settings
from app.db import SessionLocal, init_db
from app.llm_client import GeminiLLMClient
from app.models import Conversation
from app.state_store import (
    CustomerOptedOutError,
    TenantMismatchError,
    add_message,
    upsert_shipment_from_ndr,
    create_conversation,
)
from app.tms_client import TMSClient, TMSClientError

logger = logging.getLogger(__name__)


class EvalConversationCreateRequest(BaseModel):
    """Request payload for POST /api/eval/conversations."""

    awb: str
    tms_api_key: str


class EvalMessageCreateRequest(BaseModel):
    """Request payload for POST /api/eval/conversations/{conversation_id}/messages."""

    text: str


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI):
    """Initialize database schema on startup and release shared eval clients on shutdown."""
    init_db()
    yield
    owned_tms = getattr(fastapi_app.state, "owned_tms_client", None)
    if owned_tms is not None:
        await owned_tms.aclose()


app = FastAPI(title="Dellivery NDR Rescue", lifespan=lifespan)


def _ensure_eval_hooks_enabled() -> None:
    enabled = getattr(app.state, "eval_hooks_enabled", None)
    is_enabled = settings.enable_eval_hooks if enabled is None else bool(enabled)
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
    client = GeminiLLMClient()
    app.state.llm_client = client
    return client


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

    tms_client = _get_tms_client()
    session_factory = _get_session_factory()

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
            )
        except CustomerOptedOutError:
            existing_conv = (
                session.query(Conversation)
                .filter(Conversation.awb == shipment.awb)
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
        if conv is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")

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
