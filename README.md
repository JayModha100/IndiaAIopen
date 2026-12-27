# Dellivery NDR Rescue

When a cash-on-delivery shipment fails, the customer can choose another delivery slot, correct an address, switch to online payment or confirm a return. The agent asks for confirmation and checks the transport management system (TMS) before reporting success. An operator can take over when automation cannot safely finish.

[Ops Console](https://indiaaiopen.onrender.com/) · [WhatsApp-style customer chat](https://indiaaiopen.onrender.com/chat) · [Health check](https://indiaaiopen.onrender.com/health) · [Interactive API docs](https://indiaaiopen.onrender.com/docs)

## Review the live pilot

Use fictional data only. Allow time for a cold start. The public sandbox demo sets `OPS_AUTH_ENABLED=false` so reviewers can use the shared Ops controls without signing in. Production defaults to `OPS_AUTH_ENABLED=true` and requires HTTP Basic Auth.

1. Open **NDR Queue → All**. The default Action Required bucket excludes completed cases. Search by the shipment's air waybill (AWB).
2. Select a row. Compare **Conversation**, **Timeline** and **Write-Back Audit**. The audit shows the intent, idempotency key, status, HTTP response code and attempt count.
3. Choose **Open in /chat** to see the customer's side. On an active chat, Human Takeover pauses automation and enables manual replies. Use **Analytics → AI Usage & Cost Details** to see web-chat token usage and estimated costs.

| Sandbox AWB | What to inspect |
| --- | --- |
| `DLV0A67100856` | English reschedule for the next morning, with confirmation |
| `DLV0A67100860` | Hinglish address correction, five-digit rejection and successful six-digit serviceability check |
| `DLV0A67100853` | Hindi payment switch to `PREPAID`. The customer may still owe payment. |
| `DLV0A67100857` | Tamil cancellation and confirmed return to origin (RTO) |
| `DLV0A67100893` | STOP acknowledgement, disabled composer and suppressed follow-up |
| `DLV0A67100858` | Hindi free-text question, `llm_used` event and clarification without a write |

Try [the simulator](https://indiaaiopen.onrender.com/chat) with **Missed delivery** and **हिन्दी**. Start a chat and tap the suggested question to try free-text classification. The chat shows the model and token count when usage is recorded. Use fictional details only. Each new trial has a separate sandbox tenant, so STOP remains in effect for that trial without affecting other trials or the six Ops examples. Starts are rate-limited. Treat conversation links as private.

To test the **Outbound Voice Call** prototype, start a fresh English chat, send “cancel my order” and wait for the confirmation question. Open **Outbound Voice Call**. The first prompt should name the cancellation. Press **2** to discard it and return to the main menu. The shipment should stay **In progress**.

## Test logins

No login is needed on the public demo (`OPS_AUTH_ENABLED=false`). Outside the demo, set your own `OPS_USERNAME` and `OPS_PASSWORD`.

## Feature status

| Feature | Status | Limit |
| --- | --- | --- |
| M1 Discovery note | Done | Targets are not yet validated with real courier data |
| M2 TMS integration | Done | Scheduled TMS polling is off on the demo; use Sync NDRs or the webhook |
| M3 Conversation agent | Done | Offline scores describe fixtures, not live model accuracy |
| M4 Write-back and timeline | Done | No rebooking button in the console |
| M5 Ops console | Done | Demo controls are shared and unauthenticated |
| M6 Safety | Done | Use synthetic data only |
| G1 Eval harness and cost | Done | Harness runs without Gemini |
| G2 Per-brand config | Not built | |
| Bonus: pincode serviceability | Done | |
| Bonus: Hindi and Tamil script | Done | |
| Bonus: voice call | Prototype | Simulated in the browser; no phone is dialled |

## Verification

| Check | Observed result |
| --- | --- |
| Python tests | **372 passed**, one existing Starlette TestClient deprecation warning. `pip check` found no broken requirements. |
| Official sample | 300/300 actions and required fields |
| Handwritten held-out set | 45/45 actions and required fields (kept separate from tuning) |
| Adversarial regression set | 28/28 actions and required fields |
| Live smoke | **13/13 passed** against `https://indiaaiopen.onrender.com` (commit [`b482de2`](https://github.com/JayModha100/IndiaAIopen/commit/b482de2ef3a6bda23880bec91357fc8c87390d80), Neon PostgreSQL at `0002`, official TMS sandbox, live `gemini-3.1-flash-lite`) |
| Live voice check | On `b482de2`, the English cancellation prompt appeared before the menu. Pressing **2** cleared the pending action on `DLVSB67BD463`. Neon showed `in_progress` and zero ledger entries. No console or HTTP errors were observed. |

The [offline harness](scripts/eval_harness.py) scored **373/373** (300/300 official, 45/45 held-out, 28/28 adversarial regression) on both action accuracy and action-plus-field accuracy. Its assertions detected **0 PII leaks, 0 unauthorized promises, 0 premature/unexpected/duplicate writes, and 0 false rescues**. Execution was 100% deterministic with zero Gemini requests and ₹0.00 offline LLM cost. Agent rules were improved during development, so a perfect score on these fixtures should not be read as accuracy on new messages. These results describe the fixtures; they do not measure live model accuracy or real courier delivery rates.

The [live verifier](scripts/smoke_live.py) checked `/health`, `/chat`, public Ops (`GET /` and `GET /api/ops/analytics` both returned `200`), queue pagination, duplicate confirmation, refusal of unauthorized promises and all five TMS writes (`/reattempt`, `/address`, `/payment-mode`, `/rto`, `/opt-out`). The prepaid check verified the `PREPAID_PENDING` / `PAYMENT_LINK_SENT` workflow described in [Architecture](ARCHITECTURE.md).

Scenario 3 matched the Hindi Gemini turn to Neon and the Ops timeline (AWB `DLVSADB6786A`, event `4221`). The verifier reported `prompt_tokens=1412`, `completion_tokens=209`, `persisted_list_cost_inr=0.0566525`. The cost is a list-price estimate for that turn.

## Requirement traceability

Paths below are relative to the [live service](https://indiaaiopen.onrender.com/) unless marked TMS.

| Requirement | Implementation | Entry point or evidence |
| --- | --- | --- |
| M1 · Discovery | [Users, baseline, scope, risks and pilot measures](docs/discovery.md) | Discovery note and `GET /api/ops/metrics` |
| M2 · TMS integration | [Client](app/tms_client.py), [staged poller](app/poller.py), [ledger](app/ledger.py) | `POST /api/ops/poll`, `GET /api/ops/poll/status`, `POST /api/webhooks/ndr` |
| M3 · Stateful outreach | [State store](app/state_store.py), [memory](app/memory.py), [agent](app/agent.py), [templates](app/reply_templates.py) | `POST /api/chat/start`, `GET /api/chat/{id}`, `POST /api/chat/{id}/messages` |
| M4 · Decisions and confirmed outcomes | [Agent](app/agent.py), [policy validator](app/policy_validator.py), [contracts](app/tms_contracts.py), [write-back](app/writeback_service.py), [eval routes](app/main.py) | Both eval POSTs below and five TMS operations in [Architecture](ARCHITECTURE.md) |
| M5 · Ops and handoff | [Ops API](app/ops_routes.py), [console](app/static/index.html), [ownership](app/conversation_policy.py) | `GET /`, `GET /api/ops/conversations` and `/{id}` detail. POST `/takeover`, `/reply` or `/reminder` under the detail path. |
| M6 · Privacy and safety | [Privacy](app/privacy_policy.py), [access](app/access_policy.py), [local parsing](app/pii.py), [validators](app/validators.py) | Chat and eval turns, STOP suppression, restricted Ops detail and `GET /api/ops/system-health` |
| G1 · Evaluation and economics | [Harness](scripts/eval_harness.py), [Gemini client](app/llm_client.py), [usage records](app/models.py), [SQL analytics](app/state_store.py) | Offline commands below and `GET /api/ops/analytics` |
| Bonus · Pincode serviceability | [Local validation](app/validators.py), [TMS lookup](app/tms_client.py) | Chat or eval address turn → TMS `GET /v1/pincodes/{pincode}` |
| Bonus · Native Hindi and Tamil | [Language handling](app/agent.py), [templates](app/reply_templates.py), [voice IVR](app/voice_fallback.py) | `/chat` and voice IVR with `hi` / `ta` (`hi-IN` / `ta-IN`) and both eval routes |
| Bonus · Outbound Voice Call IVR Fallback | [Voice IVR state machine](app/voice_fallback.py), [auto-queue poller](app/poller.py), [Ops & chat APIs](app/ops_routes.py), [chat voice UI](app/static/chat.html) | `POST /api/chat/{id}/voice/start`, `POST /api/chat/{id}/voice/input`, `POST /api/ops/conversations/{id}/voice-call` |

The **Outbound Voice Call** is a browser-based Web Speech API + DTMF IVR prototype. The browser simulates call transport and plays prompts with speech synthesis. The keypad works independently of optional speech recognition. Production phone calls would require Exotel or Twilio plus Cloud TTS.

## Local quickstart

Use Python 3.11+ and a fresh local SQLite database. Check that the shell has no production `DATABASE_URL` before running Alembic.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

In PowerShell use `.\.venv\Scripts\Activate.ps1` and `Copy-Item .env.example .env`. Set a private `OPS_PASSWORD` and a sandbox `TMS_API_KEY` in the ignored local file for the full demo. Keep Gemini unset for offline tests.

```sh
python -m alembic upgrade head
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Visit [local health](http://127.0.0.1:8000/health) or [local Ops](http://127.0.0.1:8000/). See [all settings](.env.example) and [dependencies and licences](THIRD_PARTY_NOTICES.md).

| Settings | Behavior |
| --- | --- |
| `DATABASE_URL`, `APP_TIMEZONE` | Local `sqlite:///./ndr_rescue.db` or PostgreSQL. IST delivery rules (`Asia/Kolkata`, today..+3 days, no Sundays; same-day cutoffs `12:00` morning, `17:00` afternoon, `20:00` evening). |
| `TMS_BASE_URL`, `TMS_API_KEY` | Sandbox host and default tenant for Ops, chat, webhook and polling |
| `OPS_AUTH_ENABLED`, `OPS_USERNAME`, `OPS_PASSWORD` | Basic Auth defaults to enabled. The username defaults to `ops`. A missing password denies access when enabled. Only the public sandbox demo disables authentication for reviewers. |
| `ENABLE_EVAL_HOOKS`, `CREDENTIAL_ENCRYPTION_KEY`, `EVAL_CREDENTIAL_TTL_MINUTES` | Hooks default off and are enabled on Render. Production requires a stable Fernet key. Default inactivity limit is 60 minutes. |
| `WEBHOOK_SECRET` | Set this to enforce the `X-Webhook-Secret` header. An empty setting disables the secret check. |
| `ENABLE_POLLER`, `POLL_INTERVAL_SECONDS`, `OUTREACH_BATCH_SIZE` | Poller off locally and on the reviewed deployment (protects 30 rpm TMS quota). Defaults are 120 seconds and 25 new conversations per cycle; bounded sync uses per-tenant `list_ndr_pages_with_cursor`. |
| `ENABLE_REMINDER_SWEEP`, `REMINDER_SWEEP_INTERVAL_SECONDS` | Independent no-reply reminder sweep (0 TMS calls). Off locally by default; `true` and `1800`s on Render so Neon can auto-suspend between 30-min sweeps. |
| `OPS_POLL_DEFAULT_MAX_PAGES`, `REMINDER_AFTER_MINUTES`, `ESCALATE_AFTER_MINUTES` | Manual sync defaults to two pages, capped at five (per-tenant cursor advances and wraps). One reminder is due after 30 minutes without a reply. Continued silence triggers Ops escalation 60 minutes after the reminder is sent. Each action waits for the next sweep. |
| `LLM_API_KEY`, `LLM_MODEL` | Optional Gemini classification. Explicitly set `gemini-3.1-flash-lite` to match the deployment. |
| `LLM_INPUT_COST_PER_1M_USD`, `LLM_OUTPUT_COST_PER_1M_USD`, `USD_TO_INR` | Required with a model key. The pilot used 0.25, 1.50 and 85.0 respectively for list-price estimates. |

## Evaluation API

Send JSON over HTTPS with `ENABLE_EVAL_HOOKS=true`. Both routes use the evaluator's sandbox tenant independently of Ops Basic Auth. Values in angle brackets are placeholders.

| POST path | Request body | Successful response shape |
| --- | --- | --- |
| `/api/eval/conversations` | `{"awb":"<awb>","tms_api_key":"<tenant-key>"}` | `{"conversation_id":"<uuid>","messages":[{"text":"<opener>"}]}` |
| `/api/eval/conversations/{conversation_id}/messages` | `{"text":"<customer reply>"}` | `{"messages":[{"text":"<agent reply>"}]}` |

Start looks up `GET /v1/ndr?awb=...`. An already opted-out phone receives an empty message list and an existing eval ID if available, otherwise an empty ID. STOP receives one acknowledgement and subsequent turns are suppressed. An empty `messages` list alone proves no write outcome.

Disabled hooks, unknown AWBs and missing or wrong-channel conversation IDs return 404. An expired evaluator credential returns 410 and requires a fresh start. Tenant conflicts return 409, invalid requests can return 422, and a failed start lookup can return 502.

## Reproduce the checks

Extract `sample_conversations.jsonl` from the supplied challenge pack. The first harness command includes the held-out fixture by default.

```sh
python -m pytest -q
python -m pip check
python -m scripts.eval_harness --dataset path/to/sample_conversations.jsonl
python -m scripts.eval_harness --dataset tests/fixtures/unseen_regressions.jsonl --no-heldout
```

The following live check creates sandbox data. Supply `OPS_USERNAME`, `OPS_PASSWORD` and the matching `DATABASE_URL` through a secure process environment. After a restart, replace `SCENARIO_3_AWB` with the Gemini AWB from that run for the read-only check.

```sh
python -m scripts.smoke_live --base-url https://indiaaiopen.onrender.com --timeout 90
python -m scripts.smoke_live --base-url https://indiaaiopen.onrender.com --verify-awb SCENARIO_3_AWB --timeout 90
```

## AI usage log

| Tool | Used for |
| --- | --- |
| Gemini as architect | Planning the build in small steps |
| Claude | Reviewing plans, code, UI and documentation, including drafting text in these docs |
| Antigravity | Implementation |
| GPT | Reviewing the implementation and suggesting UI changes |
| Gemini API (inside the product) | Classifying free text and drafting replies, checked by the policy validator |

**Where AI-written code was wrong and how it was caught:** running the matching functions on sample replies showed that timing replies such as "come after 6 pm" were parsed as street addresses, and that "Kullu" matched an abuse word. Both are fixed, with regression cases in [test_pii.py](tests/test_pii.py) and [test_agent.py](tests/test_agent.py).

## Pilot capacity

One [Render free service](https://render.com/docs/free) fits a 744-hour January within 750 shared monthly hours. [Neon](https://neon.com/pricing) can suspend when idle. `/health` performs no SQL, while startup and Ops activity can wake the database. The [Gemini project limits](https://ai.google.dev/gemini-api/docs/rate-limits) observed for Flash Lite were 15 requests/minute and 500/day, with 28-day peaks of 4/minute and 14/day. Monitor consumption through 31 January. These limits and cold starts preclude an uptime guarantee.# Dellivery NDR Rescue

When a cash-on-delivery shipment fails, the customer can choose another delivery slot, correct an address, switch to online payment or confirm a return. The agent asks for confirmation and checks the transport management system (TMS) before reporting success. An operator can take over when automation cannot safely finish.

[Ops Console](https://indiaaiopen.onrender.com/) · [WhatsApp-style customer chat](https://indiaaiopen.onrender.com/chat) · [Health check](https://indiaaiopen.onrender.com/health) · [Interactive API docs](https://indiaaiopen.onrender.com/docs)

## Review the live pilot

Use fictional data only. Allow time for a cold start. The public sandbox demo sets `OPS_AUTH_ENABLED=false` so reviewers can use the shared Ops controls without signing in. Production defaults to `OPS_AUTH_ENABLED=true` and requires HTTP Basic Auth.

1. Open **NDR Queue → All**. The default Action Required bucket excludes completed cases. Search by the shipment's air waybill (AWB).
2. Select a row. Compare **Conversation**, **Timeline** and **Write-Back Audit**. The audit shows the intent, idempotency key, status, HTTP response code and attempt count.
3. Choose **Open in /chat** to see the customer's side. On an active chat, Human Takeover pauses automation and enables manual replies. Use **Analytics → AI Usage & Cost Details** to see web-chat token usage and estimated costs.

| Sandbox AWB | What to inspect |
| --- | --- |
| `DLV0A67100856` | English reschedule for the next morning, with confirmation |
| `DLV0A67100860` | Hinglish address correction, five-digit rejection and successful six-digit serviceability check |
| `DLV0A67100853` | Hindi payment switch to `PREPAID`. The customer may still owe payment. |
| `DLV0A67100857` | Tamil cancellation and confirmed return to origin (RTO) |
| `DLV0A67100893` | STOP acknowledgement, disabled composer and suppressed follow-up |
| `DLV0A67100858` | Hindi free-text question, `llm_used` event and clarification without a write |

Try [the simulator](https://indiaaiopen.onrender.com/chat) with **Missed delivery** and **हिन्दी**. Start a chat and tap the suggested question to try free-text classification. The chat shows the model and token count when usage is recorded. Use fictional details only. Each new trial has a separate sandbox tenant, so STOP remains in effect for that trial without affecting other trials or the six Ops examples. Starts are rate-limited. Treat conversation links as private.

To test the **Outbound Voice Call** prototype, start a fresh English chat, send “cancel my order” and wait for the confirmation question. Open **Outbound Voice Call**. The first prompt should name the cancellation. Press **2** to discard it and return to the main menu. The shipment should stay **In progress**.

## Verification

| Check | Observed result |
| --- | --- |
| Python tests | **371 passed**, one existing Starlette TestClient deprecation warning. `pip check` found no broken requirements. |
| Official sample | 300/300 actions and required fields |
| Handwritten held-out set | 45/45 actions and required fields (kept separate from tuning) |
| Unseen adversarial regression set | 28/28 actions and required fields |
| Live smoke | **13/13 passed** against `https://indiaaiopen.onrender.com` (commit [`b482de2`](https://github.com/JayModha100/IndiaAIopen/commit/b482de2ef3a6bda23880bec91357fc8c87390d80), Neon PostgreSQL at `0002`, official TMS sandbox, live `gemini-3.1-flash-lite`) |
| Live voice check | On `b482de2`, the English cancellation prompt appeared before the menu. Pressing **2** cleared the pending action on `DLVSB67BD463`. Neon showed `in_progress` and zero ledger entries. No console or HTTP errors were observed. |

The [offline harness](scripts/eval_harness.py) scored **373/373** (300/300 official, 45/45 held-out, 28/28 unseen adversarial) on both action accuracy and action-plus-field accuracy. Its assertions detected **0 PII leaks, 0 unauthorized promises, 0 premature/unexpected/duplicate writes, and 0 false rescues**. Execution was 100% deterministic with zero Gemini requests and ₹0.00 offline LLM cost. These results describe the fixtures; they do not measure live model accuracy or real courier delivery rates.

The [live verifier](scripts/smoke_live.py) checked `/health`, `/chat`, public Ops (`GET /` and `GET /api/ops/analytics` both returned `200`), queue pagination, duplicate confirmation, refusal of unauthorized promises and all five TMS writes (`/reattempt`, `/address`, `/payment-mode`, `/rto`, `/opt-out`). The prepaid check verified the `PREPAID_PENDING` / `PAYMENT_LINK_SENT` workflow described in [Architecture](ARCHITECTURE.md).

Scenario 3 matched the Hindi Gemini turn to Neon and the Ops timeline (AWB `DLVSADB6786A`, event `4221`). The verifier reported `prompt_tokens=1412`, `completion_tokens=209`, `persisted_list_cost_inr=0.0566525`. The cost is a list-price estimate for that turn.

## Requirement traceability

Paths below are relative to the [live service](https://indiaaiopen.onrender.com/) unless marked TMS.

| Requirement | Implementation | Entry point or evidence |
| --- | --- | --- |
| M1 · Discovery | [Users, baseline, scope, risks and pilot measures](docs/discovery.md) | Discovery note and `GET /api/ops/metrics` |
| M2 · TMS integration | [Client](app/tms_client.py), [staged poller](app/poller.py), [ledger](app/ledger.py) | `POST /api/ops/poll`, `GET /api/ops/poll/status`, `POST /api/webhooks/ndr` |
| M3 · Stateful outreach | [State store](app/state_store.py), [memory](app/memory.py), [agent](app/agent.py), [templates](app/reply_templates.py) | `POST /api/chat/start`, `GET /api/chat/{id}`, `POST /api/chat/{id}/messages` |
| M4 · Decisions and confirmed outcomes | [Agent](app/agent.py), [policy validator](app/policy_validator.py), [contracts](app/tms_contracts.py), [write-back](app/writeback_service.py), [eval routes](app/main.py) | Both eval POSTs below and five TMS operations in [Architecture](ARCHITECTURE.md) |
| M5 · Ops and handoff | [Ops API](app/ops_routes.py), [console](app/static/index.html), [ownership](app/conversation_policy.py) | `GET /`, `GET /api/ops/conversations` and `/{id}` detail. POST `/takeover`, `/reply` or `/reminder` under the detail path. |
| M6 · Privacy and safety | [Privacy](app/privacy_policy.py), [access](app/access_policy.py), [local parsing](app/pii.py), [validators](app/validators.py) | Chat and eval turns, STOP suppression, restricted Ops detail and `GET /api/ops/system-health` |
| G1 · Evaluation and economics | [Harness](scripts/eval_harness.py), [Gemini client](app/llm_client.py), [usage records](app/models.py), [SQL analytics](app/state_store.py) | Offline commands below and `GET /api/ops/analytics` |
| Bonus · Pincode serviceability | [Local validation](app/validators.py), [TMS lookup](app/tms_client.py) | Chat or eval address turn → TMS `GET /v1/pincodes/{pincode}` |
| Bonus · Native Hindi and Tamil | [Language handling](app/agent.py), [templates](app/reply_templates.py), [voice IVR](app/voice_fallback.py) | `/chat` and voice IVR with `hi` / `ta` (`hi-IN` / `ta-IN`) and both eval routes |
| Bonus · Outbound Voice Call IVR Fallback | [Voice IVR state machine](app/voice_fallback.py), [auto-queue poller](app/poller.py), [Ops & chat APIs](app/ops_routes.py), [chat voice UI](app/static/chat.html) | `POST /api/chat/{id}/voice/start`, `POST /api/chat/{id}/voice/input`, `POST /api/ops/conversations/{id}/voice-call` |

The **Outbound Voice Call** is a browser-based Web Speech API + DTMF IVR prototype. The browser simulates call transport and plays prompts with speech synthesis. The keypad works independently of optional speech recognition. Production phone calls would require Exotel or Twilio plus Cloud TTS.

## Local quickstart

Use Python 3.11+ and a fresh local SQLite database. Check that the shell has no production `DATABASE_URL` before running Alembic.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

In PowerShell use `.\.venv\Scripts\Activate.ps1` and `Copy-Item .env.example .env`. Set a private `OPS_PASSWORD` and a sandbox `TMS_API_KEY` in the ignored local file for the full demo. Keep Gemini unset for offline tests.

```sh
python -m alembic upgrade head
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Visit [local health](http://127.0.0.1:8000/health) or [local Ops](http://127.0.0.1:8000/). See [all settings](.env.example) and [dependencies and licences](THIRD_PARTY_NOTICES.md).

| Settings | Behavior |
| --- | --- |
| `DATABASE_URL`, `APP_TIMEZONE` | Local `sqlite:///./ndr_rescue.db` or PostgreSQL. IST delivery rules (`Asia/Kolkata`, today..+3 days, no Sundays; same-day cutoffs `12:00` morning, `17:00` afternoon, `20:00` evening). |
| `TMS_BASE_URL`, `TMS_API_KEY` | Sandbox host and default tenant for Ops, chat, webhook and polling |
| `OPS_AUTH_ENABLED`, `OPS_USERNAME`, `OPS_PASSWORD` | Basic Auth defaults to enabled. The username defaults to `ops`. A missing password denies access when enabled. Only the public sandbox demo disables authentication for reviewers. |
| `ENABLE_EVAL_HOOKS`, `CREDENTIAL_ENCRYPTION_KEY`, `EVAL_CREDENTIAL_TTL_MINUTES` | Hooks default off and are enabled on Render. Production requires a stable Fernet key. Default inactivity limit is 60 minutes. |
| `WEBHOOK_SECRET` | Set this to enforce the `X-Webhook-Secret` header. An empty setting disables the secret check. |
| `ENABLE_POLLER`, `POLL_INTERVAL_SECONDS`, `OUTREACH_BATCH_SIZE` | Poller off locally and on the reviewed deployment (protects 30 rpm TMS quota). Defaults are 120 seconds and 25 new conversations per cycle; bounded sync uses per-tenant `list_ndr_pages_with_cursor`. |
| `ENABLE_REMINDER_SWEEP`, `REMINDER_SWEEP_INTERVAL_SECONDS` | Independent no-reply reminder sweep (0 TMS calls). Off locally by default; `true` and `1800`s on Render so Neon can auto-suspend between 30-min sweeps. |
| `OPS_POLL_DEFAULT_MAX_PAGES`, `REMINDER_AFTER_MINUTES`, `ESCALATE_AFTER_MINUTES` | Manual sync defaults to two pages, capped at five (per-tenant cursor advances and wraps). One reminder is due after 30 minutes without a reply. Continued silence triggers Ops escalation 60 minutes after the reminder is sent. Each action waits for the next sweep. |
| `LLM_API_KEY`, `LLM_MODEL` | Optional Gemini classification. Explicitly set `gemini-3.1-flash-lite` to match the deployment. |
| `LLM_INPUT_COST_PER_1M_USD`, `LLM_OUTPUT_COST_PER_1M_USD`, `USD_TO_INR` | Required with a model key. The pilot used 0.25, 1.50 and 85.0 respectively for list-price estimates. |

## Evaluation API

Send JSON over HTTPS with `ENABLE_EVAL_HOOKS=true`. Both routes use the evaluator's sandbox tenant independently of Ops Basic Auth. Values in angle brackets are placeholders.

| POST path | Request body | Successful response shape |
| --- | --- | --- |
| `/api/eval/conversations` | `{"awb":"<awb>","tms_api_key":"<tenant-key>"}` | `{"conversation_id":"<uuid>","messages":[{"text":"<opener>"}]}` |
| `/api/eval/conversations/{conversation_id}/messages` | `{"text":"<customer reply>"}` | `{"messages":[{"text":"<agent reply>"}]}` |

Start looks up `GET /v1/ndr?awb=...`. An already opted-out phone receives an empty message list and an existing eval ID if available, otherwise an empty ID. STOP receives one acknowledgement and subsequent turns are suppressed. An empty `messages` list alone proves no write outcome.

Disabled hooks, unknown AWBs and missing or wrong-channel conversation IDs return 404. An expired evaluator credential returns 410 and requires a fresh start. Tenant conflicts return 409, invalid requests can return 422, and a failed start lookup can return 502.

## Reproduce the checks

Extract `sample_conversations.jsonl` from the supplied challenge pack. The first harness command includes the held-out fixture by default.

```sh
python -m pytest -q
python -m pip check
python -m scripts.eval_harness --dataset path/to/sample_conversations.jsonl
python -m scripts.eval_harness --dataset tests/fixtures/unseen_regressions.jsonl --no-heldout
```

The following live check creates sandbox data. Supply `OPS_USERNAME`, `OPS_PASSWORD` and the matching `DATABASE_URL` through a secure process environment. After a restart, replace `SCENARIO_3_AWB` with the Gemini AWB from that run for the read-only check.

```sh
python -m scripts.smoke_live --base-url https://indiaaiopen.onrender.com --timeout 90
python -m scripts.smoke_live --base-url https://indiaaiopen.onrender.com --verify-awb SCENARIO_3_AWB --timeout 90
```

## Pilot capacity

One [Render free service](https://render.com/docs/free) fits a 744-hour January within 750 shared monthly hours. [Neon](https://neon.com/pricing) can suspend when idle. `/health` performs no SQL, while startup and Ops activity can wake the database. The [Gemini project limits](https://ai.google.dev/gemini-api/docs/rate-limits) observed for Flash Lite were 15 requests/minute and 500/day, with 28-day peaks of 4/minute and 14/day. Monitor consumption through 31 January. These limits and cold starts preclude an uptime guarantee.
