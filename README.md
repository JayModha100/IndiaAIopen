# Dellivery NDR Rescue

Automated, multilingual Cash-on-Delivery (COD) Non-Delivery Report (NDR) recovery agent and Operations Console built with **Python + FastAPI**, **SQLAlchemy + PostgreSQL/SQLite**, and **Gemini free-text classification fallback**.

> **Data Usage & Privacy Notice:** Only sample and synthetic TMS sandbox data is used in this repository and deployment. No real customer data is processed, because free-tier Gemini API data can be used by Google to improve its products, and local PII redaction/fail-closed guards (`app/pii.py`) prevent phone numbers and street addresses from leaving for Gemini or audit timelines.

---

## Live Deployment Links

- **Live Base URL:** `https://indiaaiopen.onrender.com` (Render free Docker web service + Neon Postgres + `gemini-3.1-flash-lite`)
- **Ops Console (`/`):** `https://indiaaiopen.onrender.com/` *(protected by HTTP Basic Auth; credentials provided in the submission notes — use standard browser Basic Auth prompt, never embed credentials in URLs)*
- **Customer Web Chat Simulator (`/chat`):** `https://indiaaiopen.onrender.com/chat`
- **Health Check (`/health`):** `https://indiaaiopen.onrender.com/health`

---

## Milestone Checklist (M1–M6)

| Milestone | Scope | Key Modules & Routes |
|---|---|---|
| **M1 — Discovery & Scope** | Problem baseline, pilot targets, risk register, STOP/refusal/abuse policy | [`docs/discovery.md`](docs/discovery.md) |
| **M2 — Resilient TMS Client & Ledger** | 30 rpm per-key priority rate limiter (`HIGH` writes/AWB/pincode over `LOW` polling), `429` `Retry-After`, `5xx`/timeout backoff, full pagination, restart-persistent `writeback_ledger` with UUID `Idempotency-Key`, IST validator | [`app/tms_client.py`](app/tms_client.py), [`app/ledger.py`](app/ledger.py), [`app/validators.py`](app/validators.py), [`app/db.py`](app/db.py), [`scripts/probe_tms.py`](scripts/probe_tms.py) |
| **M3/M4 — Multilingual Agent & Eval Hooks** | Hybrid deterministic + Gemini (`LLM_MODEL`) agent across `en`, `hinglish`, `hi`, `ta`; confirmation-before-write; `STOP` opt-out; no-promise guardrail; env-gated `/api/eval/*` | [`app/agent.py`](app/agent.py), [`app/llm_client.py`](app/llm_client.py), [`app/main.py`](app/main.py) |
| **M5 — Ops Console, Customer Chat & Poller** | Basic-auth Ops Console (`/` + `/api/ops/*` including SQL-aggregated `GET /api/ops/analytics` & `GET /api/ops/system-health`), UUID-gated public Customer Chat (`/chat` + `/api/chat/*`), token-authenticated TMS webhook (`/api/webhooks/ndr`), capped `poll_open_ndrs` + reminder sweep | [`app/ops_routes.py`](app/ops_routes.py), [`app/poller.py`](app/poller.py), [`app/static/index.html`](app/static/index.html), [`app/static/chat.html`](app/static/chat.html) |
| **M6 & G1 — Security, Cost Telemetry & Eval Harness** | Local address/pincode parser + fail-closed `is_safe_for_llm`, PII masking in DB/timelines/UI (`textContent`), real Gemini `usageMetadata` token/INR list-price persistence (`LlmUsageEvent`) & failure counter (`LlmFailureEvent`), reproducible 300+45 eval harness, single-worker Docker + Neon packaging | [`app/pii.py`](app/pii.py), [`app/models.py`](app/models.py), [`app/state_store.py`](app/state_store.py), [`Dockerfile`](Dockerfile), [`scripts/smoke_live.py`](scripts/smoke_live.py), [`scripts/eval_harness.py`](scripts/eval_harness.py) |

---

## Quickstart (Local Development)

Requires **Python 3.11+** (`asyncio.timeout` is used in `app/llm_client.py`).

1. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS/Linux:
   source .venv/bin/activate
   ```

2. Install pinned dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env` and fill local values (never commit `.env`):
   ```bash
   cp .env.example .env
   ```

4. Run the offline test suite and dependency check:
   ```bash
   pytest -v
   pip check
   ```

5. Start the server (strictly `--workers 1` so in-process TMS rate limits and write locks stay unified):
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
   ```

---

## Environment Variables

Defined in [`app/config.py`](app/config.py) and [`.env.example`](.env.example):

| Variable | Default | Description |
|---|---|---|
| `TMS_BASE_URL` | `https://d2fx6o52qv8n2b.cloudfront.net` | Base URL for Dellivery TMS API |
| `TMS_API_KEY` | `""` | Default tenant API key for Ops polling, webhooks, and public web chat |
| `LLM_API_KEY` | `""` | Gemini API key (sent via `x-goog-api-key` header; if empty, deterministic templates run) |
| `LLM_MODEL` | `gemini-2.5-flash` | Configurable Gemini model name |
| `DATABASE_URL` | `sqlite:///./ndr_rescue.db` | SQLite locally or Neon Postgres (`postgres://...` / `postgresql://...` auto-normalized to `postgresql+psycopg://...`) |
| `ENABLE_EVAL_HOOKS` | `false` | Enables `/api/eval/conversations` and `/api/eval/conversations/{id}/messages` when `true` |
| `APP_TIMEZONE` | `Asia/Kolkata` | Business timezone for IST date validation |
| `ENABLE_POLLER` | `false` | Enables background `poll_open_ndrs` + reminder sweep loop in FastAPI lifespan |
| `POLL_INTERVAL_SECONDS` | `120` | Poller sleep interval; set `POLL_INTERVAL_SECONDS=900` on Render free tier + Neon |
| `REMINDER_AFTER_MINUTES` | `30` | Minutes after last unanswered agent message before sending 1 reminder |
| `ESCALATE_AFTER_MINUTES` | `60` | Minutes after reminder (or post-reply unanswered agent message) before escalating to `escalated_ops` |
| `MAX_NEW_CONVERSATIONS_PER_POLL` | `5` | Maximum newly started `web_chat` outreach conversations per poll cycle |
| `OPS_USERNAME` | `ops` | HTTP Basic Auth username for `/` and `/api/ops/*` |
| `OPS_PASSWORD` | `""` | HTTP Basic Auth password (must be set; empty password refuses all Ops access with `401`; value provided in the submission notes) |
| `WEBHOOK_SECRET` | `""` | Shared secret token required in URL on `POST /api/webhooks/ndr?token=...` or `/api/webhooks/ndr/{token}` |
| `LLM_INPUT_COST_PER_1M_USD` | `None` (required when `LLM_API_KEY` set) | Input USD per 1M tokens — **no model defaults**; fails loudly if unset when `LLM_API_KEY` is set |
| `LLM_OUTPUT_COST_PER_1M_USD` | `None` (required when `LLM_API_KEY` set) | Output USD per 1M tokens (applied to `candidatesTokenCount + thoughtsTokenCount`) — **no model defaults**; fails loudly if unset when `LLM_API_KEY` is set |
| `USD_TO_INR` | `None` (required when `LLM_API_KEY` set) | INR per 1 USD exchange rate — **no defaults**; fails loudly if unset when `LLM_API_KEY` is set |

#### Gemini Pricing Configuration (Checked 2026-12-22)

Official pricing reference: <https://ai.google.dev/gemini-api/docs/pricing> (checked **2026-12-22**).

Pricing variables intentionally have **no defaults** tied to a model and `load_settings()` / `GeminiLLMClient` fail loudly if `LLM_API_KEY` is set without all three pricing env vars:
- **`gemini-3.1-flash-lite`** *(model active on live Render deployment)*:
  - `LLM_INPUT_COST_PER_1M_USD=0.25` ($0.25 / 1M input tokens)
  - `LLM_OUTPUT_COST_PER_1M_USD=1.50` ($1.50 / 1M output tokens, including thinking/reasoning tokens)
  - `USD_TO_INR=85.0` *(example INR/USD conversion rate)*
- **`gemini-2.5-flash`** *(`.env.example` starter `LLM_MODEL`)*:
  - `LLM_INPUT_COST_PER_1M_USD=0.30`
  - `LLM_OUTPUT_COST_PER_1M_USD=2.50`

*(Note: Google AI Studio's free tier bills ₹0.00 under rate limits; the Analytics UI shows both **LLM list-price cost (₹)** and **Free tier billed (₹0.00)** side by side.)*

---

## Docker & Render + Neon Deployment

Build and run locally with Docker (`python:3.11-slim`, non-root `appuser`, single worker):

```bash
docker build -t dellivery-ndr-rescue .
docker run --rm -p 7860:7860 \
  -e DATABASE_URL="postgresql://..." \
  -e TMS_API_KEY="..." \
  -e LLM_API_KEY="..." \
  -e OPS_USERNAME="ops" \
  -e OPS_PASSWORD="<set-secret>" \
  -e WEBHOOK_SECRET="<set-secret>" \
  -e ENABLE_EVAL_HOOKS="true" \
  -e POLL_INTERVAL_SECONDS="900" \
  dellivery-ndr-rescue
```

Recommended Render free web service (Docker) + Neon Postgres settings:
- **Database:** Provision a Neon PostgreSQL database and pass its connection string as `DATABASE_URL` (`postgres://` and `postgresql://` are normalized automatically to `postgresql+psycopg://` with `pool_pre_ping=True`).
- **Health Check Path:** `/health` (does not query the database; returns `{"status": "ok", "eval_hooks_enabled": ...}`).
- **Poller Cadence:** Set `POLL_INTERVAL_SECONDS=900` when `ENABLE_POLLER=true` to stay within TMS `30 rpm` and free-tier quotas.

---

## API Contracts & UI Usage

### Evaluation Hooks (`/api/eval/*`)
No Ops Basic Auth required; gated solely by `ENABLE_EVAL_HOOKS=true` (returns `404` when `false`):
- `POST /api/eval/conversations` with `{"awb": "...", "tms_api_key": "..."}` → fetches only `GET /v1/ndr?awb=...`, creates an `eval`-channel conversation, returns `{"conversation_id": "<uuid>", "messages": [{"text": "..."}]}` (returns `messages: []` if phone opted out).
- `POST /api/eval/conversations/{conversation_id}/messages` with `{"text": "..."}` → runs `handle_customer_message`, returns `{"messages": [{"text": "..."}]}`. Isolated strictly to `channel == "eval"` (`404` for `web_chat` UUIDs).

### Ops Console (`/`) & Endpoints (`/api/ops/*`)
Protected by HTTP Basic Auth (`OPS_USERNAME` + `OPS_PASSWORD`, provided in the submission notes; never pass credentials inside URLs such as `https://user:pass@...` because browsers block `fetch()` calls on credentialed origins):
- View live metrics (`GET /api/ops/metrics`), filter conversations (`GET /api/ops/conversations`), inspect masked shipment details + thread + timeline (`GET /api/ops/conversations/{id}`), toggle Human Takeover on active or `escalated_ops` conversations (`POST .../takeover`), send manual `human_ops` replies (`POST .../reply`), trigger manual reminders (`POST .../reminder`), and sync open NDRs on demand (`POST /api/ops/poll`).

### Customer Web Chat (`/chat`) & Webhook (`/api/webhooks/ndr`)
- `GET /chat` opens the WhatsApp-style simulator (no Basic Auth required). Public `POST /api/chat/start` without `awb` creates a rate-limited sandbox demo NDR; starting by specific `awb` requires Ops Basic Auth. `GET/POST /api/chat/{uuid}` accept `web_chat` UUIDs only (`404` otherwise).
- `POST /api/webhooks/ndr?token=<WEBHOOK_SECRET>` (or `/api/webhooks/ndr/<WEBHOOK_SECRET>`) reads only `awb` from the payload and re-fetches authoritative NDR data from TMS via `GET /v1/ndr?awb=...`.

---

## Live Verification (`scripts/smoke_live.py`)

Set `OPS_USERNAME` and `OPS_PASSWORD` in your shell environment (never pass the password as a CLI flag to avoid shell-history exposure), then run:

```bash
export OPS_USERNAME=ops
export OPS_PASSWORD="<ops-password-from-submission-notes>"
python -m scripts.smoke_live --base-url https://<your-render-service>.onrender.com
```

Exercises `/health`, `/chat`, `/` auth gate, English reattempt + duplicate `"yes"` idempotency, Hinglish invalid-then-valid address update, free-text Hindi Gemini classification (`llm_used` timeline marker verification), and `STOP` opt-out suppression.

---

## Reproducible Evaluation Harness (`scripts/eval_harness.py`)

Runs offline (`LLM` disabled, mocked TMS) across the full 300-conversation sample dataset and the 45-conversation held-out fixture ([`tests/fixtures/heldout.jsonl`](tests/fixtures/heldout.jsonl)) side by side, comparing both **Action Accuracy** and **Action + Field Accuracy** (date offset, slot, street line1, landmark, pincode, rejected malformed pincode), or runs a seeded stratified live Gemini sample with `--use-live-llm --limit N`:

```bash
# Offline 300-row dataset + 45-row held-out comparison
python -m scripts.eval_harness --dataset path/to/sample_conversations.jsonl

# Seeded stratified live Gemini sample (requires LLM_API_KEY + pricing env vars)
python -m scripts.eval_harness --dataset path/to/sample_conversations.jsonl --use-live-llm --limit 20 --seed 42
```

### Ops Metrics & Analytics Data Scope (`web_chat_only`)
- `GET /api/ops/metrics`, `GET /api/ops/analytics`, and the Ops Queue exclude `channel == "eval"` conversations everywhere so `/api/eval/*` benchmark runs never pollute operational KPIs, unit economics, or `potential_rto_cost_avoided_inr`.
- `deterministic_resolution_pct` = `(resolved web_chat conversations with zero LlmUsageEvent rows) / (resolved web_chat conversations) * 100`.
- `cost_per_rescued_inr` reports **LLM list-price cost only** (excludes hosting and messaging; the `₹10` target is all-in), while **Free tier billed** is `₹0.00`.
- `potential_rto_cost_avoided_inr` (`rescued * 175.0`, non-eval `web_chat` only) is explicitly labeled **unverified: counts write-backs, not confirmed deliveries**.

---

## Known Limitations

- **Single-worker constraint (`--workers 1`):** TMS `30 rpm` rate-limit windows and per-`(tenant, awb)` asyncio write locks live in process memory (`_LOOP_COORDINATORS` in `app/tms_client.py`), so horizontal multi-worker scaling without an external lock/rate store would split quota tracking.
- **No production courier outcome proof:** Delivery completion rates (`31% → <24%` RTO target) can only be verified against live courier attempts, not the TMS sandbox.
- **Render free tier & Neon cold starts:** Free-tier web services sleep after inactivity, so initial webhook or eval requests after idle periods incur cold-start latency.
- **Single configured default tenant for poller/webhooks/chat:** Scheduled polling, webhooks, and public demo creation use the single `TMS_API_KEY` env var (whereas `/api/eval/*` accepts per-request `tms_api_key`).
- **Offline tests vs live Render/Neon verification:** Unit and API tests run offline with mocked TMS/Gemini transports; live Render + Neon + Gemini `3.1-flash-lite` end-to-end verification is executed via `scripts/smoke_live.py` against `https://indiaaiopen.onrender.com`. Note that on the live Render deployment, `LLM_INPUT_COST_PER_1M_USD=0.25`, `LLM_OUTPUT_COST_PER_1M_USD=1.50`, and `USD_TO_INR=85.0` must be set in Render environment variables whenever `LLM_API_KEY` is configured.
