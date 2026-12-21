"""Offline unit tests for resilient TMSClient."""

import asyncio
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import pytest

from app.db import create_db_engine, create_session_factory, init_db
from app.ledger import WritebackEntry
from app.tms_client import TMSAmbiguousWriteError, TMSClient, TMSPermanentError

IST = ZoneInfo("Asia/Kolkata")


def _setup_db(tmp_path: Path):
    eng = create_db_engine(f"sqlite:///{tmp_path / 'tms_test.db'}")
    init_db(eng)
    return create_session_factory(eng), eng


def test_get_ndr_by_awb_single_request_no_pagination(tmp_path: Path) -> None:
    SessionFactory, eng = _setup_db(tmp_path)
    requests_seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests_seen.append(str(request.url))
        return httpx.Response(
            200,
            json={
                "data": [{"ndr_id": "NDR1", "awb": "AWB1"}],
                "page": 1,
                "per_page": 1,
                "total": 1,
                "next_page": None,
            },
        )

    async def run() -> None:
        async with TMSClient(
            base_url="https://tms.example",
            api_key="key-1",
            session_factory=SessionFactory,
            transport=httpx.MockTransport(handler),
        ) as client:
            res = await client.get_ndr_by_awb("AWB1")
            assert res["data"][0]["awb"] == "AWB1"

    try:
        asyncio.run(run())
        assert len(requests_seen) == 1
        assert requests_seen[0] == "https://tms.example/v1/ndr?awb=AWB1"
    finally:
        eng.dispose()


def test_list_ndr_pages_stops_when_next_page_is_none(tmp_path: Path) -> None:
    SessionFactory, eng = _setup_db(tmp_path)
    pages_seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        page = request.url.params.get("page")
        pages_seen.append(page)
        if page == "1":
            return httpx.Response(
                200, json={"data": [{"awb": "A1"}], "page": 1, "next_page": 2}
            )
        return httpx.Response(
            200, json={"data": [{"awb": "A2"}], "page": 2, "next_page": None}
        )

    async def run() -> None:
        async with TMSClient(
            base_url="https://tms.example",
            api_key="key-1",
            session_factory=SessionFactory,
            transport=httpx.MockTransport(handler),
        ) as client:
            items = await client.list_ndr_pages()
            assert [i["awb"] for i in items] == ["A1", "A2"]

    try:
        asyncio.run(run())
        assert pages_seen == ["1", "2"]
    finally:
        eng.dispose()


def test_priority_high_write_executes_before_queued_low_poll(tmp_path: Path) -> None:
    SessionFactory, eng = _setup_db(tmp_path)
    now_ist = datetime(2026, 12, 21, 12, 0, tzinfo=IST)
    clock = [0.0]
    order: list[str] = []
    low_sleeping = asyncio.Event()
    release_sleep = asyncio.Event()

    async def controlled_sleep(seconds: float) -> None:
        low_sleeping.set()
        await release_sleep.wait()
        clock[0] += seconds

    def handler(request: httpx.Request) -> httpx.Response:
        order.append(f"{request.method} {request.url.path}")
        if request.method == "POST":
            return httpx.Response(200, json={"status": "REATTEMPT_SCHEDULED"})
        return httpx.Response(200, json={"data": [], "next_page": None})

    async def run() -> None:
        async with TMSClient(
            base_url="https://tms.example",
            api_key="key-1",
            session_factory=SessionFactory,
            transport=httpx.MockTransport(handler),
            rate_limit_rpm=1,
            rate_window_seconds=60.0,
            sleep_fn=controlled_sleep,
            clock_fn=lambda: clock[0],
        ) as client:
            # Consume the single slot in window
            await client.get_shipment("AWB0")

            # Queue LOW poll first and wait until it is sleeping on the rate limit
            low_task = asyncio.create_task(client.list_ndr_pages(max_pages=1))
            await low_sleeping.wait()

            # Now queue HIGH write while LOW is waiting; yield so HIGH enters the queue
            high_task = asyncio.create_task(
                client.schedule_reattempt("AWB1", "2026-12-22", "morning", now_ist=now_ist)
            )
            await asyncio.sleep(0)

            # Release the rate-limit sleep; HIGH must run before LOW
            release_sleep.set()
            await asyncio.gather(low_task, high_task)

    try:
        asyncio.run(run())
        assert order == [
            "GET /v1/shipments/AWB0",
            "POST /v1/shipments/AWB1/reattempt",
            "GET /v1/ndr",
        ]
    finally:
        eng.dispose()


def test_retries_consume_rate_limiter_slots(tmp_path: Path) -> None:
    SessionFactory, eng = _setup_db(tmp_path)
    clock = [0.0]
    sleeps: list[float] = []
    calls = [0]

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock[0] += seconds

    def handler(request: httpx.Request) -> httpx.Response:
        calls[0] += 1
        if calls[0] <= 2:
            return httpx.Response(500, json={"error": "transient"})
        return httpx.Response(200, json={"awb": "AWB1"})

    async def run() -> None:
        async with TMSClient(
            base_url="https://tms.example",
            api_key="key-1",
            session_factory=SessionFactory,
            transport=httpx.MockTransport(handler),
            rate_limit_rpm=2,
            rate_window_seconds=60.0,
            base_backoff_seconds=0.5,
            sleep_fn=fake_sleep,
            clock_fn=lambda: clock[0],
            jitter_fn=lambda _: 0.0,
        ) as client:
            res = await client.get_shipment("AWB1")
            assert res == {"awb": "AWB1"}

    try:
        asyncio.run(run())
        assert calls[0] == 3
        # Attempt 1 (t=0) -> 500 -> backoff 0.5s;
        # Attempt 2 (t=0.5) -> 500 -> backoff 1.0s;
        # Attempt 3 (t=1.5) -> rate limiter full (2 slots at t=0, 0.5) -> waits 58.5s until t=60.0!
        assert sleeps == [0.5, 1.0, 58.5]
    finally:
        eng.dispose()


def test_429_honors_retry_after_and_succeeds(tmp_path: Path) -> None:
    SessionFactory, eng = _setup_db(tmp_path)
    sleeps: list[float] = []
    calls = [0]

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    def handler(request: httpx.Request) -> httpx.Response:
        calls[0] += 1
        if calls[0] == 1:
            return httpx.Response(429, headers={"Retry-After": "3"})
        return httpx.Response(200, json={"awb": "AWB1", "status": "NDR"})

    async def run() -> None:
        async with TMSClient(
            base_url="https://tms.example",
            api_key="key-1",
            session_factory=SessionFactory,
            transport=httpx.MockTransport(handler),
            sleep_fn=fake_sleep,
        ) as client:
            res = await client.get_shipment("AWB1")
            assert res["awb"] == "AWB1"

    try:
        asyncio.run(run())
        assert calls[0] == 2
        assert sleeps == [3.0]
    finally:
        eng.dispose()


def test_500_retries_with_backoff_and_succeeds(tmp_path: Path) -> None:
    SessionFactory, eng = _setup_db(tmp_path)
    sleeps: list[float] = []
    calls = [0]

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    def handler(request: httpx.Request) -> httpx.Response:
        calls[0] += 1
        if calls[0] <= 2:
            return httpx.Response(500, json={"error": "upstream"})
        return httpx.Response(200, json={"pincode": "400013", "serviceable": True})

    async def run() -> None:
        async with TMSClient(
            base_url="https://tms.example",
            api_key="key-1",
            session_factory=SessionFactory,
            transport=httpx.MockTransport(handler),
            base_backoff_seconds=0.5,
            sleep_fn=fake_sleep,
            jitter_fn=lambda _: 0.0,
        ) as client:
            res = await client.check_pincode("400013")
            assert res["serviceable"] is True

    try:
        asyncio.run(run())
        assert calls[0] == 3
        assert sleeps == [0.5, 1.0]
    finally:
        eng.dispose()


def test_dropped_write_retries_with_same_key_and_caches_result(tmp_path: Path) -> None:
    SessionFactory, eng = _setup_db(tmp_path)
    now_ist = datetime(2026, 12, 21, 12, 0, tzinfo=IST)
    keys_sent: list[str] = []

    async def no_sleep(_: float) -> None:
        return None

    def handler(request: httpx.Request) -> httpx.Response:
        keys_sent.append(request.headers["Idempotency-Key"])
        if len(keys_sent) == 1:
            raise httpx.ReadTimeout("dropped response", request=request)
        return httpx.Response(200, json={"awb": "AWB1", "status": "REATTEMPT_SCHEDULED"})

    async def run() -> None:
        async with TMSClient(
            base_url="https://tms.example",
            api_key="key-1",
            session_factory=SessionFactory,
            transport=httpx.MockTransport(handler),
            sleep_fn=no_sleep,
            jitter_fn=lambda _: 0.0,
        ) as client:
            r1 = await client.schedule_reattempt(
                "AWB1", "2026-12-22", "morning", now_ist=now_ist
            )
            r2 = await client.schedule_reattempt(
                "AWB1", "2026-12-22", "morning", now_ist=now_ist
            )
            assert r1 == r2

    try:
        asyncio.run(run())
        # Two HTTP attempts (dropped + retry), then 0 HTTP requests on repeat call
        assert len(keys_sent) == 2
        assert keys_sent[0] == keys_sent[1]
    finally:
        eng.dispose()


def test_exhausted_dropped_write_marks_ambiguous_and_resends_stored_body(
    tmp_path: Path,
) -> None:
    SessionFactory, eng = _setup_db(tmp_path)
    now_ist = datetime(2026, 12, 21, 12, 0, tzinfo=IST)
    observed: list[tuple[str, str]] = []
    fail_all = [True]

    async def no_sleep(_: float) -> None:
        return None

    def handler(request: httpx.Request) -> httpx.Response:
        observed.append((request.headers["Idempotency-Key"], request.content.decode()))
        if fail_all[0]:
            raise httpx.RemoteProtocolError("connection dropped", request=request)
        return httpx.Response(200, json={"status": "REATTEMPT_SCHEDULED"})

    async def run() -> None:
        async with TMSClient(
            base_url="https://tms.example",
            api_key="key-1",
            session_factory=SessionFactory,
            transport=httpx.MockTransport(handler),
            max_retries=1,
            sleep_fn=no_sleep,
            jitter_fn=lambda _: 0.0,
        ) as client:
            with pytest.raises(TMSAmbiguousWriteError) as exc_info:
                await client.schedule_reattempt(
                    "AWB9", "2026-12-22", "morning", note="first note", now_ist=now_ist
                )

            with SessionFactory() as s:
                row = s.query(WritebackEntry).filter_by(awb="AWB9").one()
                assert row.status == "ambiguous"
                assert row.idempotency_key == exc_info.value.idempotency_key

            # Recovery attempt even if caller passes a different note:
            # must resend STORED body + STORED key!
            fail_all[0] = False
            res = await client.schedule_reattempt(
                "AWB9", "2026-12-22", "morning", note="second note", now_ist=now_ist
            )
            assert res["status"] == "REATTEMPT_SCHEDULED"

    try:
        asyncio.run(run())
        assert len(observed) == 3
        assert len({k for k, _ in observed}) == 1
        assert json.loads(observed[2][1])["note"] == "first note"
    finally:
        eng.dispose()


def test_invalid_sunday_date_raises_with_zero_http_requests(tmp_path: Path) -> None:
    SessionFactory, eng = _setup_db(tmp_path)
    now_ist = datetime(2026, 12, 24, 10, 0, tzinfo=IST)
    calls = [0]

    def handler(request: httpx.Request) -> httpx.Response:
        calls[0] += 1
        return httpx.Response(200, json={})

    async def run() -> None:
        async with TMSClient(
            base_url="https://tms.example",
            api_key="key-1",
            session_factory=SessionFactory,
            transport=httpx.MockTransport(handler),
        ) as client:
            with pytest.raises(ValueError, match="Sunday"):
                await client.schedule_reattempt(
                    "AWB1", "2026-12-27", "morning", now_ist=now_ist
                )

    try:
        asyncio.run(run())
        assert calls[0] == 0
        with SessionFactory() as s:
            assert s.query(WritebackEntry).count() == 0
    finally:
        eng.dispose()


def test_4xx_non_429_does_not_retry_and_marks_failed_permanent(tmp_path: Path) -> None:
    SessionFactory, eng = _setup_db(tmp_path)
    calls = [0]

    def handler(request: httpx.Request) -> httpx.Response:
        calls[0] += 1
        return httpx.Response(422, json={"error": {"code": "NOT_SERVICEABLE"}})

    async def run() -> None:
        async with TMSClient(
            base_url="https://tms.example",
            api_key="key-1",
            session_factory=SessionFactory,
            transport=httpx.MockTransport(handler),
        ) as client:
            with pytest.raises(TMSPermanentError) as exc_info:
                await client.update_address(
                    "AWB1", "Line 1", "Landmark", "Delhi", "110001"
                )
            assert exc_info.value.status_code == 422

    try:
        asyncio.run(run())
        assert calls[0] == 1
        with SessionFactory() as s:
            row = s.query(WritebackEntry).one()
            assert row.status == "failed_permanent"
            assert row.response_status == 422
    finally:
        eng.dispose()


def test_date_a_then_b_then_a_makes_three_tms_writes(tmp_path: Path) -> None:
    SessionFactory, eng = _setup_db(tmp_path)
    now_ist = datetime(2026, 12, 21, 10, 0, tzinfo=IST)
    keys_sent: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        keys_sent.append(request.headers["Idempotency-Key"])
        return httpx.Response(200, json={"ok": len(keys_sent)})

    async def run() -> None:
        async with TMSClient(
            base_url="https://tms.example",
            api_key="key-1",
            session_factory=SessionFactory,
            transport=httpx.MockTransport(handler),
        ) as client:
            await client.schedule_reattempt("AWB1", "2026-12-22", "morning", now_ist=now_ist)
            await client.schedule_reattempt("AWB1", "2026-12-23", "morning", now_ist=now_ist)
            await client.schedule_reattempt("AWB1", "2026-12-22", "morning", now_ist=now_ist)

    try:
        asyncio.run(run())
        assert len(keys_sent) == 3
        assert len(set(keys_sent)) == 3
    finally:
        eng.dispose()


def test_changed_note_does_not_make_a_new_key(tmp_path: Path) -> None:
    SessionFactory, eng = _setup_db(tmp_path)
    now_ist = datetime(2026, 12, 21, 10, 0, tzinfo=IST)
    keys_sent: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        keys_sent.append(request.headers["Idempotency-Key"])
        return httpx.Response(200, json={"status": "REATTEMPT_SCHEDULED"})

    async def run() -> None:
        async with TMSClient(
            base_url="https://tms.example",
            api_key="key-1",
            session_factory=SessionFactory,
            transport=httpx.MockTransport(handler),
        ) as client:
            r1 = await client.schedule_reattempt(
                "AWB1", "2026-12-22", "morning", note="gate 1", now_ist=now_ist
            )
            r2 = await client.schedule_reattempt(
                "AWB1", "2026-12-22", "morning", note="call on arrival", now_ist=now_ist
            )
            assert r1 == r2

    try:
        asyncio.run(run())
        assert len(keys_sent) == 1
        with SessionFactory() as s:
            assert s.query(WritebackEntry).count() == 1
    finally:
        eng.dispose()


def test_two_concurrent_identical_calls_create_one_ledger_entry(tmp_path: Path) -> None:
    SessionFactory, eng = _setup_db(tmp_path)
    now_ist = datetime(2026, 12, 21, 10, 0, tzinfo=IST)
    http_calls = [0]

    class SlowMockTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            http_calls[0] += 1
            await asyncio.sleep(0.02)
            return httpx.Response(200, json={"status": "REATTEMPT_SCHEDULED"})

    async def run() -> None:
        async with TMSClient(
            base_url="https://tms.example",
            api_key="key-1",
            session_factory=SessionFactory,
            transport=SlowMockTransport(),
        ) as client:
            r1, r2 = await asyncio.gather(
                client.schedule_reattempt(
                    "AWB_CONC", "2026-12-22", "morning", now_ist=now_ist
                ),
                client.schedule_reattempt(
                    "AWB_CONC", "2026-12-22", "morning", now_ist=now_ist
                ),
            )
            assert r1 == r2 == {"status": "REATTEMPT_SCHEDULED"}

    try:
        asyncio.run(run())
        assert http_calls[0] == 1
        with SessionFactory() as s:
            assert s.query(WritebackEntry).filter_by(awb="AWB_CONC").count() == 1
    finally:
        eng.dispose()
