"""Async Gemini REST client for redacted free-text intent classification fallback."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import json
import logging
import time
from typing import Any

import httpx

from app.config import settings
from app.pii import is_safe_for_llm

logger = logging.getLogger(__name__)

VALID_LLM_INTENTS: frozenset[str] = frozenset(
    {
        "reattempt",
        "address_update",
        "prepaid",
        "rto",
        "no_promise",
        "redirect",
        "close_politely",
        "opt_out",
        "confirm_yes",
        "confirm_no",
        "unclear",
    }
)
VALID_LLM_SLOTS: frozenset[str] = frozenset({"morning", "afternoon", "evening"})
VALID_LLM_LANGUAGES: frozenset[str] = frozenset({"en", "hinglish", "hi", "ta"})

_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com"


@dataclass(frozen=True)
class LLMClassification:
    """Structured classification returned by the Gemini fallback client."""

    intent: str
    language: str
    day_offset: int | None = None
    date_str: str | None = None
    slot: str | None = None
    reply_text: str | None = None


def _parse_retry_after(header_value: str | None) -> float:
    if not header_value:
        return 0.5
    try:
        return max(0.0, float(header_value.strip()))
    except ValueError:
        return 0.5


def _extract_json_payload(raw_data: dict[str, Any]) -> dict[str, Any] | None:
    """Extract JSON object from Gemini generateContent response envelope."""
    candidates = raw_data.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return None
    content = candidates[0].get("content") if isinstance(candidates[0], dict) else None
    parts = content.get("parts") if isinstance(content, dict) else None
    if not isinstance(parts, list) or not parts:
        return None
    text = parts[0].get("text") if isinstance(parts[0], dict) else None
    if not isinstance(text, str) or not text.strip():
        return None

    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.startswith("json"):
            cleaned = cleaned[4:].strip()
    try:
        parsed = json.loads(cleaned)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


class GeminiLLMClient:
    """Configurable, PII-safe async Gemini client with 10s budget and 429 backoff."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str = _GEMINI_BASE_URL,
        max_retries: int = 3,
        base_backoff_seconds: float = 0.5,
        total_timeout_seconds: float = 10.0,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._api_key = settings.llm_api_key if api_key is None else api_key
        self._model = settings.llm_model if model is None else model
        self._base_url = base_url.rstrip("/")
        self._max_retries = max_retries
        self._base_backoff_seconds = base_backoff_seconds
        self._total_timeout_seconds = total_timeout_seconds
        self._transport = transport
        self._sleep_fn = sleep_fn
        self._clock_fn = clock_fn

    @property
    def model(self) -> str:
        return self._model

    async def classify_and_extract(
        self,
        *,
        redacted_text: str,
        history: list[dict[str, str]],
        reason_code: str,
        brand: str | None,
        cod_amount: int | None,
        valid_dates: list[str],
        language: str,
        conversation_context: dict[str, Any] | None = None,
    ) -> LLMClassification | None:
        """Classify redacted free text via Gemini REST API, returning None on any failure."""
        if not self._api_key or not self._model:
            return None

        ctx = conversation_context or {"reason_code": reason_code}
        if not is_safe_for_llm(redacted_text, ctx):
            return None

        safe_history = [
            {
                "sender": str(item.get("sender", "customer")),
                "text": str(item.get("redacted_text", "")),
            }
            for item in history
            if isinstance(item, dict)
            and isinstance(item.get("redacted_text"), str)
            and is_safe_for_llm(item["redacted_text"], ctx)
        ][-6:]

        system_instruction = (
            "You are a polite COD NDR delivery assistant for Dellivery. "
            "Never promise refunds, discounts, cashback, or free delivery. "
            "Reply only in the customer's language (en, hinglish, hi, or ta). "
            "Return ONLY a JSON object with keys: "
            "intent (one of reattempt, address_update, prepaid, rto, no_promise, redirect, "
            "close_politely, opt_out, confirm_yes, confirm_no, unclear), "
            "language (en|hinglish|hi|ta), day_offset (int or null), "
            "date_str (YYYY-MM-DD or null), slot (morning|afternoon|evening or null), "
            "reply_text (concise string)."
        )

        context_payload = {
            "reason_code": reason_code,
            "brand": brand or "Dellivery partner",
            "cod_amount": cod_amount,
            "valid_ist_dates": valid_dates,
            "current_language": language,
            "safe_history": safe_history,
            "latest_customer_message": redacted_text,
        }

        request_body = {
            "systemInstruction": {"parts": [{"text": system_instruction}]},
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": json.dumps(context_payload, ensure_ascii=False)}],
                }
            ],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
            },
        }

        path = f"/v1beta/models/{self._model}:generateContent"
        headers = {
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json",
        }

        deadline = self._clock_fn() + self._total_timeout_seconds

        try:
            async with asyncio.timeout(self._total_timeout_seconds):
                async with httpx.AsyncClient(
                    base_url=self._base_url,
                    transport=self._transport,
                ) as client:
                    for attempt in range(self._max_retries + 1):
                        remaining = deadline - self._clock_fn()
                        if remaining <= 0:
                            return None

                        try:
                            response = await client.post(
                                path,
                                headers=headers,
                                json=request_body,
                                timeout=min(remaining, self._total_timeout_seconds),
                            )
                        except (httpx.TimeoutException, httpx.TransportError) as exc:
                            logger.warning("Gemini request failed (%s)", type(exc).__name__)
                            if attempt >= self._max_retries:
                                return None
                            delay = min(
                                self._base_backoff_seconds * (2**attempt),
                                max(0.0, deadline - self._clock_fn()),
                            )
                            if delay <= 0:
                                return None
                            await self._sleep_fn(delay)
                            continue

                        if response.status_code == 429:
                            if attempt >= self._max_retries:
                                return None
                            retry_after = _parse_retry_after(
                                response.headers.get("Retry-After")
                            )
                            remaining_after = deadline - self._clock_fn()
                            if retry_after > remaining_after or remaining_after <= 0:
                                return None
                            await self._sleep_fn(retry_after)
                            continue

                        if response.status_code >= 500:
                            if attempt >= self._max_retries:
                                return None
                            delay = min(
                                self._base_backoff_seconds * (2**attempt),
                                max(0.0, deadline - self._clock_fn()),
                            )
                            if delay <= 0:
                                return None
                            await self._sleep_fn(delay)
                            continue

                        if not (200 <= response.status_code < 300):
                            return None

                        try:
                            raw_json = response.json()
                        except ValueError:
                            return None

                        parsed = _extract_json_payload(raw_json)
                        if parsed is None:
                            return None

                        intent = parsed.get("intent")
                        if intent not in VALID_LLM_INTENTS:
                            intent = "unclear"

                        detected_lang = parsed.get("language")
                        if detected_lang not in VALID_LLM_LANGUAGES:
                            detected_lang = (
                                language if language in VALID_LLM_LANGUAGES else "en"
                            )

                        slot = parsed.get("slot")
                        if slot not in VALID_LLM_SLOTS:
                            slot = None

                        day_offset = parsed.get("day_offset")
                        if not isinstance(day_offset, int) or isinstance(day_offset, bool):
                            day_offset = None

                        date_str = parsed.get("date_str")
                        if not isinstance(date_str, str):
                            date_str = None

                        reply_text = parsed.get("reply_text")
                        if not isinstance(reply_text, str) or not reply_text.strip():
                            reply_text = None

                        return LLMClassification(
                            intent=intent,
                            language=detected_lang,
                            day_offset=day_offset,
                            date_str=date_str,
                            slot=slot,
                            reply_text=reply_text,
                        )
        except TimeoutError:
            logger.warning(
                "Gemini request exceeded total %.2fs deadline",
                self._total_timeout_seconds,
            )
            return None

        return None
