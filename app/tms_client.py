"""Resilient async TMS client with shared coordination, backoff, and ledgered writes."""

import asyncio
from collections import deque
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import heapq
import itertools
import json
import logging
import random
import time
from typing import Any
import weakref

import httpx
from sqlalchemy.orm import Session, sessionmaker

from app.config import settings
from app.db import SessionLocal
from app.ledger import (
    compute_api_key_fingerprint,
    get_or_create_intent,
    mark_ambiguous,
    mark_attempt,
    mark_failed_permanent,
    mark_succeeded,
)
from app.writeback_service import verify_or_reconcile
from app.validators import validate_pincode, validate_reattempt

logger = logging.getLogger(__name__)

PRIORITY_HIGH = 0
PRIORITY_LOW = 1


class TMSClientError(Exception):
    """Base exception for TMS client errors."""


class TMSPermanentError(TMSClientError):
    """Raised when TMS rejects a request with a non-retryable 4xx error."""

    def __init__(self, status_code: int, message: str, body: Any = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = body


class TMSUnexpectedResponseError(TMSClientError):
    """Raised when TMS returns an unexpected non-2xx status such as 3xx."""

    def __init__(self, status_code: int, message: str, body: Any = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = body


class TMSAmbiguousWriteError(TMSClientError):
    """Raised when a write completes without a confirmed 2xx outcome."""

    def __init__(self, idempotency_key: str, message: str) -> None:
        super().__init__(message)
        self.idempotency_key = idempotency_key


class _KeyRateLimiter:
    """Sliding-window rate limiter with strict HIGH-before-LOW priority ordering."""

    def __init__(
        self,
        max_requests: int,
        window_seconds: float,
        clock_fn: Callable[[], float],
        sleep_fn: Callable[[float], Awaitable[None]],
    ) -> None:
        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._clock_fn = clock_fn
        self._sleep_fn = sleep_fn
        self._timestamps: deque[float] = deque()
        self._waiters: list[tuple[int, int, asyncio.Event]] = []
        self._seq = itertools.count()
        self._state_lock = asyncio.Lock()
        self._sleeper_seq: int | None = None

    def _prune_locked(self, now: float, window_seconds: float) -> None:
        cutoff = now - window_seconds
        while self._timestamps and self._timestamps[0] <= cutoff:
            self._timestamps.popleft()

    def _wake_head_locked(self) -> None:
        if self._waiters:
            self._waiters[0][2].set()

    async def acquire(
        self,
        priority: int,
        *,
        max_requests: int | None = None,
        window_seconds: float | None = None,
        clock_fn: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        """Acquire a rate-limiter slot, prioritizing HIGH (0) over LOW (1)."""
        my_seq = next(self._seq)
        my_event = asyncio.Event()
        active_clock = clock_fn or self._clock_fn
        active_sleep = sleep_fn or self._sleep_fn

        async with self._state_lock:
            if max_requests is not None:
                self._max_requests = min(self._max_requests, max_requests)
            if window_seconds is not None:
                self._window_seconds = max(self._window_seconds, float(window_seconds))
            heapq.heappush(self._waiters, (priority, my_seq, my_event))

        try:
            while True:
                wait_for: float | None = None
                async with self._state_lock:
                    now = active_clock()
                    eff_limit = self._max_requests
                    eff_window = self._window_seconds
                    self._prune_locked(now, eff_window)
                    _head_priority, head_seq, _ = self._waiters[0]
                    is_head = head_seq == my_seq

                    if is_head and len(self._timestamps) < eff_limit:
                        heapq.heappop(self._waiters)
                        self._timestamps.append(now)
                        self._wake_head_locked()
                        return

                    if is_head and self._sleeper_seq is None:
                        oldest = self._timestamps[0]
                        wait_for = max(0.0, (oldest + eff_window) - now)
                        self._sleeper_seq = my_seq
                    else:
                        if self._sleeper_seq is None:
                            self._wake_head_locked()
                        my_event.clear()

                if wait_for is not None:
                    await active_sleep(wait_for)
                    async with self._state_lock:
                        if self._sleeper_seq == my_seq:
                            self._sleeper_seq = None
                        self._wake_head_locked()
                else:
                    await my_event.wait()
        except BaseException:
            async with self._state_lock:
                self._waiters = [w for w in self._waiters if w[1] != my_seq]
                heapq.heapify(self._waiters)
                if self._sleeper_seq == my_seq:
                    self._sleeper_seq = None
                self._wake_head_locked()
            raise


class PriorityRateLimiter:
    """Maintains an isolated priority rate limiter per API key fingerprint."""

    def __init__(
        self,
        max_requests: int = 30,
        window_seconds: float = 60.0,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._clock_fn = clock_fn
        self._sleep_fn = sleep_fn
        self._buckets: dict[str, _KeyRateLimiter] = {}

    def get_bucket(
        self,
        api_key: str,
        *,
        max_requests: int | None = None,
        window_seconds: float | None = None,
        clock_fn: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] | None = None,
    ) -> _KeyRateLimiter:
        bucket_key = compute_api_key_fingerprint(api_key)
        bucket = self._buckets.get(bucket_key)
        if bucket is None:
            bucket = _KeyRateLimiter(
                max_requests=self._max_requests if max_requests is None else max_requests,
                window_seconds=(
                    self._window_seconds if window_seconds is None else float(window_seconds)
                ),
                clock_fn=clock_fn or self._clock_fn,
                sleep_fn=sleep_fn or self._sleep_fn,
            )
            self._buckets[bucket_key] = bucket
        return bucket

    async def acquire(
        self,
        api_key: str,
        priority: int,
        *,
        max_requests: int | None = None,
        window_seconds: float | None = None,
        clock_fn: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        bucket = self.get_bucket(
            api_key,
            max_requests=max_requests,
            window_seconds=window_seconds,
            clock_fn=clock_fn,
            sleep_fn=sleep_fn,
        )
        await bucket.acquire(
            priority,
            max_requests=max_requests,
            window_seconds=window_seconds,
            clock_fn=clock_fn,
            sleep_fn=sleep_fn,
        )


class _SharedCoordinator:
    """Process-wide (per event loop) rate-limiter and write-lock coordinator."""

    def __init__(self) -> None:
        self.rate_limiter = PriorityRateLimiter()
        self.write_locks: dict[tuple[str, str], asyncio.Lock] = {}

    def get_write_lock(self, api_key: str, awb: str) -> asyncio.Lock:
        lock_key = (compute_api_key_fingerprint(api_key), awb)
        lock = self.write_locks.get(lock_key)
        if lock is None:
            lock = asyncio.Lock()
            self.write_locks[lock_key] = lock
        return lock


_LOOP_COORDINATORS: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, _SharedCoordinator
] = weakref.WeakKeyDictionary()


def _get_shared_coordinator() -> _SharedCoordinator:
    """Return the single shared coordinator for the active event loop."""
    loop = asyncio.get_running_loop()
    coordinator = _LOOP_COORDINATORS.get(loop)
    if coordinator is None:
        coordinator = _SharedCoordinator()
        _LOOP_COORDINATORS[loop] = coordinator
    return coordinator


def _safe_parse_json(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        return {"raw_text": response.text}


def _parse_evidence(response: httpx.Response) -> dict | None:
    """Only JSON objects can serve as write or reconciliation evidence."""
    try:
        data = response.json()
    except (ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def _parse_retry_after(header_value: str | None, max_wait: float | None) -> float:
    if not header_value:
        wait = 1.0
    else:
        raw = header_value.strip()
        try:
            wait = max(0.0, float(raw))
        except ValueError:
            try:
                target_dt = parsedate_to_datetime(raw)
                if target_dt.tzinfo is None:
                    target_dt = target_dt.replace(tzinfo=timezone.utc)
                wait = max(0.0, (target_dt - datetime.now(timezone.utc)).total_seconds())
            except (TypeError, ValueError):
                wait = 1.0
    if max_wait is not None:
        wait = min(wait, max_wait)
    return wait


class TMSClient:
    """Resilient async client for the Dellivery TMS API."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        session_factory: sessionmaker[Session] = SessionLocal,
        transport: httpx.AsyncBaseTransport | None = None,
        rate_limit_rpm: int = 30,
        rate_window_seconds: float = 60.0,
        max_retries: int = 4,
        base_backoff_seconds: float = 0.5,
        max_retry_after_seconds: float | None = None,
        timeout_seconds: float = 15.0,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
        jitter_fn: Callable[[float], float] | None = None,
    ) -> None:
        self._base_url = (base_url or settings.tms_base_url).rstrip("/")
        self._default_api_key = settings.tms_api_key if api_key is None else api_key
        self._session_factory = session_factory
        self._rate_limit_rpm = rate_limit_rpm
        self._rate_window_seconds = rate_window_seconds
        self._max_retries = max_retries
        self._base_backoff_seconds = base_backoff_seconds
        self._max_retry_after_seconds = max_retry_after_seconds
        self._sleep_fn = sleep_fn
        self._clock_fn = clock_fn
        self._jitter_fn = jitter_fn or (lambda cap: random.uniform(0.0, cap * 0.25))
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=timeout_seconds,
            transport=transport,
        )

    async def __aenter__(self) -> "TMSClient":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the underlying HTTPX async client."""
        await self._client.aclose()

    def _resolve_api_key(self, api_key: str | None) -> str:
        resolved = self._default_api_key if api_key is None else api_key
        if not resolved:
            raise ValueError("TMS API key is required.")
        return resolved

    def _coordinator(self) -> _SharedCoordinator:
        return _get_shared_coordinator()

    async def _request_with_retry(
        self,
        method: str,
        path: str,
        *,
        api_key: str | None,
        priority: int,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
        on_attempt: Callable[[], None] | None = None,
    ) -> httpx.Response:
        headers: dict[str, str] = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        if extra_headers:
            headers.update(extra_headers)

        rate_key = api_key or "__anonymous__"
        coordinator = self._coordinator()
        last_error_msg = "Unknown TMS transport error"

        for attempt in range(self._max_retries + 1):
            await coordinator.rate_limiter.acquire(
                rate_key,
                priority,
                max_requests=self._rate_limit_rpm,
                window_seconds=self._rate_window_seconds,
                clock_fn=self._clock_fn,
                sleep_fn=self._sleep_fn,
            )
            if on_attempt is not None:
                on_attempt()

            try:
                response = await self._client.request(
                    method,
                    path,
                    params=params,
                    json=json_body,
                    headers=headers,
                )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error_msg = f"{type(exc).__name__}: {exc}"
                logger.warning(
                    "TMS %s %s transport error on attempt %d/%d: %s",
                    method,
                    path,
                    attempt + 1,
                    self._max_retries + 1,
                    type(exc).__name__,
                )
                if on_attempt is not None or attempt >= self._max_retries:
                    raise TMSClientError(last_error_msg) from exc
                delay = self._base_backoff_seconds * (2**attempt)
                delay += self._jitter_fn(delay)
                await self._sleep_fn(delay)
                continue

            if response.status_code == 429:
                wait = _parse_retry_after(
                    response.headers.get("Retry-After"),
                    self._max_retry_after_seconds,
                )
                last_error_msg = f"HTTP 429 Rate Limited (Retry-After={wait}s)"
                logger.warning(
                    "TMS %s %s rate limited (429) on attempt %d/%d; sleeping %.2fs",
                    method,
                    path,
                    attempt + 1,
                    self._max_retries + 1,
                    wait,
                )
                if attempt >= self._max_retries:
                    raise TMSClientError(last_error_msg)
                await self._sleep_fn(wait)
                continue

            if response.status_code >= 500:
                last_error_msg = f"HTTP {response.status_code}"
                logger.warning(
                    "TMS %s %s server error (%d) on attempt %d/%d",
                    method,
                    path,
                    response.status_code,
                    attempt + 1,
                    self._max_retries + 1,
                )
                if attempt >= self._max_retries:
                    raise TMSClientError(last_error_msg)
                delay = self._base_backoff_seconds * (2**attempt)
                delay += self._jitter_fn(delay)
                await self._sleep_fn(delay)
                continue

            if 400 <= response.status_code < 500:
                body = _safe_parse_json(response)
                raise TMSPermanentError(
                    status_code=response.status_code,
                    message=f"TMS {method} {path} rejected with HTTP {response.status_code}",
                    body=body,
                )

            if 200 <= response.status_code < 300:
                return response

            body = _safe_parse_json(response)
            raise TMSUnexpectedResponseError(
                status_code=response.status_code,
                message=(
                    f"TMS {method} {path} returned unexpected non-2xx HTTP "
                    f"{response.status_code}"
                ),
                body=body,
            )

        raise TMSClientError(last_error_msg)

    async def _execute_ledgered_write(
        self,
        *,
        awb: str,
        intent_type: str,
        path: str,
        payload: dict[str, Any],
        api_key: str | None = None,
        ndr_id: str | None = None,
        project: Callable[[Session, dict], None] | None = None,
        before_send: Callable[[Session], None] | None = None,
    ) -> dict[str, Any]:
        resolved_key = self._resolve_api_key(api_key)
        lock = self._coordinator().get_write_lock(resolved_key, awb)

        async with lock:
            with self._session_factory() as session:
                if before_send:
                    before_send(session)
                entry, _created = get_or_create_intent(
                    session,
                    awb=awb,
                    intent_type=intent_type,
                    payload=payload,
                    api_key=resolved_key,
                    ndr_id=ndr_id,
                )

                cached = entry.status == "succeeded"
                cached_body = entry.response_body_json
                cached_status = entry.response_status
                if entry.status == "superseded":
                    raise TMSClientError(
                        f"Ledger entry {entry.idempotency_key} is superseded and cannot be sent."
                    )

                body_to_send = json.loads(entry.request_body_json)
                entry_id = entry.id
                idempotency_key = entry.idempotency_key

            def record_attempt() -> None:
                with self._session_factory() as attempt_session:
                    if before_send:
                        before_send(attempt_session)
                    mark_attempt(attempt_session, entry_id)

            body = None
            status = cached_status or 200
            if cached:
                # Older ledger rows may have cached a generic 200. Never replay
                # the POST to validate them.
                try:
                    body = json.loads(cached_body or "null")
                except ValueError:
                    pass
            else:
                try:
                    response = await self._request_with_retry(
                        "POST", path, api_key=resolved_key, priority=PRIORITY_HIGH,
                        json_body=body_to_send,
                        extra_headers={"Idempotency-Key": idempotency_key},
                        on_attempt=record_attempt,
                    )
                    status = response.status_code
                    body = _parse_evidence(response)
                except TMSPermanentError as exc:
                    with self._session_factory() as db:
                        mark_failed_permanent(
                            db, entry_id, response_status=exc.status_code,
                            response_body=exc.body, error=str(exc),
                        )
                    raise
                except TMSClientError:
                    # A dropped POST may have committed remotely.
                    pass

            verified, reconciled = await verify_or_reconcile(
                intent_type, awb, body_to_send, body,
                lambda: self.get_shipment(awb, api_key=resolved_key),
            )
            if verified is None:
                with self._session_factory() as db:
                    mark_ambiguous(db, entry_id, error="TMS outcome unverified")
                raise TMSAmbiguousWriteError(idempotency_key, "TMS outcome unverified")

            with self._session_factory() as db:
                if project:
                    project(db, body_to_send)
                if not cached or reconciled:
                    mark_succeeded(db, entry_id, response_status=200 if reconciled else status,
                                   response_body=verified)
                elif project:
                    db.commit()
            return verified

    # --- Read Endpoints ---

    async def get_ndr_by_awb(
        self, awb: str, api_key: str | None = None
    ) -> dict[str, Any]:
        """Fetch NDR record(s) for a single AWB (HIGH priority, single request)."""
        resolved_key = self._resolve_api_key(api_key)
        response = await self._request_with_retry(
            "GET",
            "/v1/ndr",
            api_key=resolved_key,
            priority=PRIORITY_HIGH,
            params={"awb": awb},
        )
        return _safe_parse_json(response)

    async def list_ndr_pages_with_cursor(
        self,
        status: str = "open",
        per_page: int = 50,
        start_page: int = 1,
        max_pages: int | None = None,
        api_key: str | None = None,
    ) -> tuple[list[dict[str, Any]], int | None]:
        """Paginate GET /v1/ndr from start_page at LOW priority; return (items, next_page)."""
        resolved_key = self._resolve_api_key(api_key)
        results: list[dict[str, Any]] = []
        page = max(1, int(start_page))
        pages_fetched = 0
        next_page: int | None = page

        while True:
            if max_pages is not None and pages_fetched >= max_pages:
                break
            response = await self._request_with_retry(
                "GET",
                "/v1/ndr",
                api_key=resolved_key,
                priority=PRIORITY_LOW,
                params={"status": status, "page": page, "per_page": per_page},
            )
            payload = _safe_parse_json(response)
            items = payload.get("data", [])
            if isinstance(items, list):
                results.extend(items)
            pages_fetched += 1
            raw_next = payload.get("next_page")
            if raw_next is None:
                next_page = None
                break
            next_page = int(raw_next)
            page = next_page

        return results, next_page

    async def list_ndr_pages(
        self,
        status: str = "open",
        per_page: int = 50,
        max_pages: int | None = None,
        api_key: str | None = None,
        start_page: int = 1,
    ) -> list[dict[str, Any]]:
        """Paginate GET /v1/ndr at LOW priority until next_page is None or max_pages reached."""
        items, _ = await self.list_ndr_pages_with_cursor(
            status=status,
            per_page=per_page,
            start_page=start_page,
            max_pages=max_pages,
            api_key=api_key,
        )
        return items

    async def get_shipment(
        self, awb: str, api_key: str | None = None
    ) -> dict[str, Any]:
        """Fetch shipment details and timeline for an AWB (HIGH priority)."""
        resolved_key = self._resolve_api_key(api_key)
        response = await self._request_with_retry(
            "GET",
            f"/v1/shipments/{awb}",
            api_key=resolved_key,
            priority=PRIORITY_HIGH,
        )
        snapshot = _parse_evidence(response)
        if snapshot is None:
            raise TMSClientError("Invalid shipment snapshot")
        return snapshot

    async def check_pincode(
        self, pincode: str, api_key: str | None = None
    ) -> dict[str, Any]:
        """Validate 6-digit Indian pincode locally, then query TMS serviceability (HIGH priority)."""
        clean_pincode = validate_pincode(pincode)
        resolved_key = self._resolve_api_key(api_key)
        response = await self._request_with_retry(
            "GET",
            f"/v1/pincodes/{clean_pincode}",
            api_key=resolved_key,
            priority=PRIORITY_HIGH,
        )
        return _safe_parse_json(response)

    # --- Sandbox Helper Endpoints ---

    async def create_sandbox_tenant(self, name: str) -> dict[str, Any]:
        """Create an ephemeral sandbox tenant."""
        response = await self._request_with_retry(
            "POST",
            "/v1/sandbox/tenants",
            api_key=None,
            priority=PRIORITY_HIGH,
            json_body={"name": name},
        )
        return _safe_parse_json(response)

    async def create_sandbox_ndr(
        self,
        reason_code: str,
        language: str,
        customer_name: str,
        api_key: str | None = None,
    ) -> dict[str, Any]:
        """Create a synthetic NDR in the sandbox tenant."""
        resolved_key = self._resolve_api_key(api_key)
        response = await self._request_with_retry(
            "POST",
            "/v1/sandbox/ndr",
            api_key=resolved_key,
            priority=PRIORITY_HIGH,
            json_body={
                "reason_code": reason_code,
                "language": language,
                "customer_name": customer_name,
            },
        )
        return _safe_parse_json(response)

    # --- Idempotent Write Endpoints ---

    async def schedule_reattempt(
        self,
        awb: str,
        date_str: str,
        slot: str,
        note: str = "",
        api_key: str | None = None,
        ndr_id: str | None = None,
        now_ist: datetime | None = None,
        project: Callable[[Session, dict], None] | None = None,
        before_send: Callable[[Session], None] | None = None,
    ) -> dict[str, Any]:
        """Validate IST date/slot locally and idempotently schedule a re-attempt."""
        validate_reattempt(date_str, slot, now_ist=now_ist)
        return await self._execute_ledgered_write(
            awb=awb,
            intent_type="reattempt",
            path=f"/v1/shipments/{awb}/reattempt",
            payload={"date": date_str.strip(), "slot": slot, "note": note},
            api_key=api_key,
            ndr_id=ndr_id,
            project=project,
            before_send=before_send,
        )

    async def update_address(
        self,
        awb: str,
        line1: str,
        landmark: str,
        city: str,
        pincode: str,
        api_key: str | None = None,
        ndr_id: str | None = None,
        project: Callable[[Session, dict], None] | None = None,
        before_send: Callable[[Session], None] | None = None,
    ) -> dict[str, Any]:
        """Validate pincode format and serviceability, then idempotently update address."""
        clean_pincode = validate_pincode(pincode)
        pincode_info = await self.check_pincode(clean_pincode, api_key=api_key)
        if not pincode_info.get("valid", False) or not pincode_info.get(
            "serviceable", False
        ):
            raise ValueError(
                f"Pincode {clean_pincode} is invalid or not serviceable."
            )

        return await self._execute_ledgered_write(
            awb=awb,
            intent_type="address",
            path=f"/v1/shipments/{awb}/address",
            payload={
                "line1": line1,
                "landmark": landmark,
                "city": city,
                "pincode": clean_pincode,
            },
            api_key=api_key,
            ndr_id=ndr_id,
            project=project,
            before_send=before_send,
        )

    async def switch_to_prepaid(
        self,
        awb: str,
        api_key: str | None = None,
        ndr_id: str | None = None,
        project: Callable[[Session, dict], None] | None = None,
        before_send: Callable[[Session], None] | None = None,
    ) -> dict[str, Any]:
        """Idempotently switch shipment payment mode to prepaid."""
        return await self._execute_ledgered_write(
            awb=awb,
            intent_type="payment_mode",
            path=f"/v1/shipments/{awb}/payment-mode",
            payload={"mode": "prepaid"},
            api_key=api_key,
            ndr_id=ndr_id,
            project=project,
            before_send=before_send,
        )

    async def mark_rto(
        self,
        awb: str,
        reason: str,
        api_key: str | None = None,
        ndr_id: str | None = None,
        project: Callable[[Session, dict], None] | None = None,
        before_send: Callable[[Session], None] | None = None,
    ) -> dict[str, Any]:
        """Idempotently mark shipment for Return-to-Origin."""
        return await self._execute_ledgered_write(
            awb=awb,
            intent_type="rto",
            path=f"/v1/shipments/{awb}/rto",
            payload={"reason": reason},
            api_key=api_key,
            ndr_id=ndr_id,
            project=project,
            before_send=before_send,
        )

    async def mark_opt_out(
        self,
        awb: str,
        api_key: str | None = None,
        ndr_id: str | None = None,
        project: Callable[[Session, dict], None] | None = None,
        before_send: Callable[[Session], None] | None = None,
    ) -> dict[str, Any]:
        """Idempotently opt the shipment/customer out of further outreach."""
        return await self._execute_ledgered_write(
            awb=awb,
            intent_type="opt_out",
            path=f"/v1/shipments/{awb}/opt-out",
            payload={},
            api_key=api_key,
            ndr_id=ndr_id,
            project=project,
            before_send=before_send,
        )
