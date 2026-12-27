"""Offline unit tests for GeminiLLMClient."""

import asyncio
import json
import time

import httpx

from app.llm_client import GeminiLLMClient


def test_llm_client_uses_configured_model_header_key_and_retries_429() -> None:
    calls: list[dict] = []
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(
            {
                "url": str(request.url),
                "headers": dict(request.headers),
                "body": json.loads(request.content.decode("utf-8")),
            }
        )
        if len(calls) == 1:
            return httpx.Response(429, headers={"Retry-After": "1.5"})
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "intent": "redirect",
                                            "language": "en",
                                            "day_offset": None,
                                            "date_str": None,
                                            "slot": None,
                                            "reply_text": "I can help with your delivery.",
                                        }
                                    )
                                }
                            ]
                        }
                    }
                ]
            },
        )

    async def run() -> None:
        client = GeminiLLMClient(
            api_key="test-gemini-key",
            model="gemini-2.5-flash-lite",
            transport=httpx.MockTransport(handler),
            sleep_fn=fake_sleep,
        )
        blocked = await client.classify_and_extract(
            redacted_text="What is the cricket score today?",
            history=[{"sender": "customer", "redacted_text": "My address is Flat 302 Sector 21"}],
            reason_code="CUSTOMER_NOT_REACHABLE", language="en",
        )
        assert blocked is None and calls == []
        res = await client.classify_and_extract(
            redacted_text="What is the cricket score today?",
            history=[
                {"sender": "agent", "redacted_text": "How can I help with your order?"},
                {"sender": "customer", "redacted_text": "[REDACTED_ADDRESS]"},
            ],
            reason_code="CUSTOMER_NOT_REACHABLE",
            brand="Wakefit",
            cod_amount=499,
            awb="DLV001",
            items=[{"name": "Memory Foam Pillow", "qty": 2}],
            valid_dates=["2026-12-21", "2026-12-22"],
            language="en",
        )
        assert res is not None
        assert res.intent == "redirect"
        assert res.reply_text == "I can help with your delivery."

    asyncio.run(run())
    assert len(calls) == 2
    assert calls[0]["url"] == (
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-lite:generateContent"
    )
    assert "key=" not in calls[0]["url"]
    assert calls[0]["headers"]["x-goog-api-key"] == "test-gemini-key"
    assert sleeps == [1.5]
    # Unsafe address history message must have been filtered out
    sent_text = json.dumps(calls[0]["body"])
    assert "Flat 302" not in sent_text
    assert "Sector 21" not in sent_text
    sent_ctx = json.loads(calls[0]["body"]["contents"][0]["parts"][0]["text"])
    assert sent_ctx["brand"] == "Wakefit"
    assert sent_ctx["cod_amount_inr"] == 499
    assert sent_ctx["awb"] == "DLV001"
    assert sent_ctx["items"] == [{"name": "Memory Foam Pillow", "qty": 2}]


def test_llm_client_returns_none_when_key_missing_or_budget_exceeded_or_unsafe() -> None:
    http_calls = [0]

    def handler(request: httpx.Request) -> httpx.Response:
        http_calls[0] += 1
        return httpx.Response(429, headers={"Retry-After": "12"})

    async def run() -> None:
        # 1) Empty API key -> None, 0 HTTP calls
        no_key = GeminiLLMClient(api_key="", model="gemini-2.5-flash")
        assert (
            await no_key.classify_and_extract(
                redacted_text="Hello there",
                history=[],
                reason_code="CUSTOMER_NOT_REACHABLE",
                brand="Wakefit",
                cod_amount=300,
                valid_dates=["2026-12-21"],
                language="en",
            )
            is None
        )

        # 2) Unsafe address-like input -> fail closed, None, 0 HTTP calls
        safe_client = GeminiLLMClient(
            api_key="test-key",
            model="gemini-2.5-flash",
            transport=httpx.MockTransport(handler),
        )
        assert (
            await safe_client.classify_and_extract(
                redacted_text="Flat 302 Sector 21 560038",
                history=[],
                reason_code="ADDRESS_ISSUE",
                brand="Wakefit",
                cod_amount=300,
                valid_dates=["2026-12-21"],
                language="en",
            )
            is None
        )
        assert http_calls[0] == 0

        # 3) Retry-After exceeds 10s total budget -> returns None without sleeping past budget
        res = await safe_client.classify_and_extract(
            redacted_text="What is the cricket score?",
            history=[],
            reason_code="CUSTOMER_NOT_REACHABLE",
            brand="Wakefit",
            cod_amount=300,
            valid_dates=["2026-12-21"],
            language="en",
        )
        assert res is None
        assert http_calls[0] == 1

    asyncio.run(run())


def test_llm_client_enforces_overall_deadline_with_slow_transport() -> None:
    class SlowTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            await asyncio.sleep(0.25)
            return httpx.Response(200, json={"candidates": []})

    async def run() -> None:
        client = GeminiLLMClient(
            api_key="test-key",
            model="gemini-2.5-flash",
            total_timeout_seconds=0.05,
            transport=SlowTransport(),
        )
        t0 = time.monotonic()
        res = await client.classify_and_extract(
            redacted_text="What is the cricket score?",
            history=[],
            reason_code="CUSTOMER_NOT_REACHABLE",
            brand="Wakefit",
            cod_amount=300,
            valid_dates=["2026-12-21"],
            language="en",
        )
        elapsed = time.monotonic() - t0
        assert res is None
        assert elapsed < 0.15

    asyncio.run(run())
