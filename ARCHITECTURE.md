# Architecture Overview

Dellivery NDR Rescue is a single-worker (`--workers 1`) asynchronous Python FastAPI service backed by a restart-persistent relational database (SQLite locally/tests, Neon PostgreSQL in production).

---

## End-to-End Request & Recovery Flow

```mermaid
flowchart LR
    TMS["Legacy Dellivery TMS (30 rpm)"] -->|"LOW-priority GET /v1/ndr pages"| Poller["Poller & Reminder Sweep (app/poller.py)"]
    TMS -->|"Webhook awb + secret token -> GET /v1/ndr?awb="| Webhook["Webhook Ingest (/api/webhooks/ndr)"]
    EvalClient["Evaluator (/api/eval/*)"] -->|"HIGH-priority GET /v1/ndr?awb="| TMSClient["Resilient TMSClient (app/tms_client.py)"]
    Poller --> Store["State Store & Timeline (app/state_store.py)"]
    Webhook --> Store
    ChatUI["WhatsApp Web Chat (/chat)"] --> Agent["Hybrid Agent (app/agent.py)"]
    EvalClient --> Agent
    Agent --> PII["Local PII Redactor & Address Parser (app/pii.py)"]
    PII -->|"Safe redacted text only (never addresses/phones)"| Gemini["Gemini REST Client (app/llm_client.py)"]
    Agent -->|"IST Validator (app/validators.py) + Confirmation"| Ledger["Persistent Writeback Ledger (app/ledger.py)"]
    Ledger -->|"HIGH-priority POST + 1 UUID Idempotency-Key"| TMSClient
    TMSClient --> TMS
    OpsUI["Ops Console (/ + /api/ops/*)"] --> Store
    OpsUI -->|"Takeover & human_ops reply"| ChatUI
```

---

## Core Modules & Responsibilities

### 1. Database Layer & Persistent Schema (`app/db.py`, `app/models.py`, `app/ledger.py`)
- **Engine & URL Normalization (`app/db.py`):** `normalize_database_url()` rewrites `postgres://` and `postgresql://` URLs to `postgresql+psycopg://` (using `psycopg[binary]==3.3.10`) and configures `pool_pre_ping=True` for non-SQLite engines to survive serverless Neon Postgres connection drops. SQLite uses `check_same_thread=False`.
- **Tables (8 models):**
  - `shipments`: AWB primary key, `tenant_fingerprint` (SHA-256 of tenant key), reason code, `attempt_no`, `attempted_at`, customer metadata, corrected address fields, `status` (`open`, `in_progress`, `rescued`, `rto_confirmed`, `opted_out`, `escalated_ops`, `closed_abusive`), and `outcome_action`.
  - `conversations`: UUID4 string PK, foreign key to `shipments.awb`, `tenant_fingerprint`, `channel` (`web_chat` | `eval`), `language` (`en` | `hinglish` | `hi` | `ta`), `state`, `pending_action_json`, `reminder_sent`, `human_takeover`, `opted_out`, `eval_tms_api_key` (cleared to `NULL` on closure/escalation, excluded from serializers/API outputs).
  - `messages`: stores both `text` (for Ops display via `textContent`) and `redacted_text` (via `redact_pii()`).
  - `timeline_events`: append-only per-AWB audit log whose `summary` and `metadata_json` are sanitized via `sanitize_metadata()` + `redact_pii()`.
  - `phone_opt_outs`: permanent `(tenant_fingerprint, normalized_phone)` suppression registry surviving shipment phone edits and re-attempts.
  - `writeback_ledger`: persistent idempotency table storing `idempotency_key` (UUID4), non-unique indexed `intent_hash`, serialized request body, `status` (`pending`, `succeeded`, `failed_permanent`, `ambiguous`, `superseded`), attempt counter, and cached response body.
  - `llm_usage_events`: restart-persistent, zero-PII token and cost ledger per successful Gemini call (`tenant_key_hash`, `conversation_id`, `awb`, `model`, `prompt_tokens`, `completion_tokens = candidatesTokenCount + thoughtsTokenCount`, `total_tokens`, `cost_inr` computed from explicit pricing env vars with no model defaults).
  - `llm_failure_events`: restart-persistent counter table recording failed/timed-out LLM attempts without tokens or PII (`llm_failures`).
- **Cross-Tenant & Stale-Attempt Guards (`app/state_store.py`):** `upsert_shipment_from_ndr()` rejects cross-tenant AWB collisions (`TenantMismatchError`), ignores stale older attempts (`attempt_no < existing.attempt_no`), preserves `address_corrected` and terminal outcomes, and reopens eligible shipments only on higher attempt numbers when the phone is not opted out.

### 2. Resilient TMS Client (`app/tms_client.py`, `app/validators.py`)
- **Priority Sliding-Window Rate Limiter:** Enforces max `30 requests / 60s` per tenant API key fingerprint inside `_SharedCoordinator` (process-wide per event loop, independent of per-client settings). `PRIORITY_HIGH` requests (all writes, `GET /v1/ndr?awb=`, `GET /v1/shipments/{awb}`, `GET /v1/pincodes/{pin}`) strictly wake and run ahead of queued `PRIORITY_LOW` background pagination (`GET /v1/ndr?status=open&page=N`).
- **Concurrency & Idempotency:** Per-`(tenant_fingerprint, awb)` `asyncio.Lock` serializes writes. `get_or_create_intent()` commits a pending `writeback_ledger` entry with one UUID `idempotency_key` before any HTTP POST, superseding older `pending`/`ambiguous` intents for the same tenant + AWB + intent type and returning cached 2xx responses without extra HTTP calls on identical active intents.
- **Retries & Validation:** Retries honor full `Retry-After` delays on `429` (including delays >60s), apply exponential backoff + jitter on `5xx`/timeouts/transport errors, never blind-retry non-`429` `4xx` errors (`TMSPermanentError`), and treat non-2xx responses (`TMSUnexpectedResponseError`) safely without false ledger success. `update_address()` verifies 6-digit format and live `check_pincode()` serviceability before creating a write intent. `validate_reattempt()` enforces `Asia/Kolkata` dates (`today` to `+3 days`, rejecting Sundays) and valid slots (`morning`, `afternoon`, `evening`).

### 3. Hybrid Conversation Agent & M6 Guardrails (`app/agent.py`, `app/llm_client.py`, `app/pii.py`)
- **Turn Ordering:**
  1. Opt-out / `PhoneOptOut` gate (blocks replies permanently).
  2. Persist + redact message (`add_message`) + detect language (`en`, `hinglish`, `hi`, `ta`; neutral replies preserve conversation language).
  3. **STOP opt-out** (checked before takeover and abuse): saves **one** opt-out confirmation reply, records durable `PhoneOptOut`, clears `eval_tms_api_key`, fires `mark_opt_out`, and suppresses all subsequent messages (`[]`).
  4. `human_takeover` check: pauses automation cleanly while preserving messages.
  5. **Abuse fast-path** (`close_politely` without TMS write-back), **strict whole-message confirmation** (re-validating IST dates at confirmation time; handling partial corrections or repeat `"yes"` safely), **deterministic address/pincode flow** (`extract_address_fields` across 4 scripts + `check_pincode` verification), **no-promise guardrail** (blocks refund/discount/free-delivery promises), and **unambiguous deterministic reattempt/prepaid/RTO parsing**.
  6. **Gemini Free-Text Fallback (`GeminiLLMClient`):** Only invoked if `is_safe_for_llm()` returns `True` (fail-closed on address-gathering states, street/house cues, or 5–6 digit numbers). Calls `https://generativelanguage.googleapis.com/v1beta/models/{LLM_MODEL}:generateContent` with `x-goog-api-key` header, `asyncio.timeout(10.0)` overall budget, `429`/`5xx` retries, and safe `None` fallback to templates. Records a PII-free `llm_used` timeline event whenever Gemini classifies a turn.
  7. **Post-reply guardrail (`enforce_no_promise_reply`)** checks every outbound message before persistence.

### 4. Poller, Ops Console, Customer Chat & Webhooks (`app/poller.py`, `app/ops_routes.py`, `app/static/`)
- **Capped Full-Pagination Poller:** `poll_open_ndrs()` fetches all pages (`next_page is None`) at `LOW` priority, skips opted-out phones, caps newly initiated `web_chat` conversations per poll (`MAX_NEW_CONVERSATIONS_PER_POLL`), and leaves uncontacted shipments in `open` status (not counted as `contacted` in `get_ops_metrics()`).
- **Reminder & Escalation Sweep:** `sweep_no_reply_reminders()` inspects only `channel == "web_chat"` conversations matching the active tenant whose last message is from `sender == "agent"`. Sends at most **1** reminder (`REMINDER_AFTER_MINUTES`); if the customer replies after that reminder, the historical `reminder_sent` deadline is invalidated so escalation (`ESCALATE_AFTER_MINUTES`) is measured from the subsequent unanswered agent reply without sending a second reminder.
- **Channel, Tenant & Cost Analytics Boundaries (`app/state_store.py`, `app/ops_routes.py`):**
  - Ops metrics (`GET /api/ops/metrics`), Ops analytics (`GET /api/ops/analytics`), and the Ops Queue count strictly `channel == "web_chat"` scoped to the active Ops `tenant_fingerprint` (`eval` conversations, eval `LlmUsageEvent`/`LlmFailureEvent` rows, and eval-only shipments are excluded everywhere).
  - All analytics metrics (funnel, reason-code breakdown, language breakdown, LLM usage/failure sums, and `deterministic_resolution_pct = resolved web_chat conversations with 0 LlmUsageEvent rows / resolved web_chat conversations`) are aggregated directly in SQL (`GROUP BY`, `COUNT`, `SUM`, `CASE`, `EXISTS`).
  - Pricing requires explicit `LLM_INPUT_COST_PER_1M_USD`, `LLM_OUTPUT_COST_PER_1M_USD`, and `USD_TO_INR` env vars (checked 2026-12-22 against <https://ai.google.dev/gemini-api/docs/pricing>: `gemini-3.1-flash-lite` $0.25/$1.50 per 1M tokens; `gemini-2.5-flash` $0.30/$2.50 per 1M tokens) and fails loudly if unset when `LLM_API_KEY` is configured.
  - `/` and `/api/ops/*` enforce constant-time HTTP Basic Auth (`OPS_USERNAME`, `OPS_PASSWORD`), refusing access when `OPS_PASSWORD` is unset. Escalated conversations (`escalated_ops`) allow authenticated human takeover and `human_ops` replies, while `resolved`, `opted_out`, and `closed_abusive` terminal states remain locked (`409`).
  - `/chat` and `/api/chat/*` enforce UUID validation, isolate `web_chat` from `eval` conversations (`404`), rate-limit public sandbox demo creation, and require Ops Basic Auth when opening by arbitrary `awb`.
  - Frontend templates ([`index.html`](app/static/index.html), [`chat.html`](app/static/chat.html)) use Tailwind CDN + Vanilla JS and render all dynamic fields exclusively with `textContent` (no `innerHTML`).

---

## Known Limitations

- **Single-process coordination:** In-memory rate-limit buckets and write locks require `--workers 1`; multi-instance deployments would need a distributed coordinator (e.g., Redis).
- **Webhook/poller tenant scope:** Background polling, webhook ingestion, and public demo chat share the configured `TMS_API_KEY`, whereas `/api/eval/*` supports arbitrary per-request tenant keys.
- **Sandbox vs production metrics:** Delivery completion and RTO financial impact cannot be proven against the synthetic sandbox and require live courier attempt feedback.
- **Free-tier platform behavior:** Neon serverless Postgres and Render free web services experience cold-start wakeups after inactivity; `/health` intentionally avoids DB queries so platform health probes stay fast and non-blocking.
