# Dellivery NDR Rescue architecture

A single FastAPI process serves the [Ops Console](https://indiaaiopen.onrender.com/), [customer chat](https://indiaaiopen.onrender.com/chat) and evaluation routes. Neon PostgreSQL holds the durable state. The TMS sandbox is authoritative for shipment changes. See the [README](README.md) for the live cases, API shapes, configuration and verification results.

## From a failed attempt to an outcome

```mermaid
flowchart TD
    T[TMS sandbox] -->|Open NDR pages| P[Staged poller]
    W[NDR webhook] -->|Verify AWB with TMS| I[Upsert shipment and attempt]
    P --> I
    I --> O[Oldest eligible outreach]
    O --> A[Hybrid agent]
    C[Customer web chat] <--> A
    E[Eval hooks with tenant key] <--> A
    A -->|Safe free text only| G[Gemini classification]
    G -->|Intent and slots| A
    A -->|Confirmed action or STOP| L[Idempotency ledger]
    L --> V[TMS write and semantic verification]
    V -->|Verified| D[(PostgreSQL)]
    V -->|Uncertain| H[Ops escalation]
    A -->|Unanswered reminder| H
    D --> U[Ops Console]
    H --> U
    U -->|Takeover and manual reply| C
```

### Ingestion and outreach

[The poller](app/poller.py) separates data collection from customer contact. It paginates open NDRs via `list_ndr_pages_with_cursor` in [the TMS client](app/tms_client.py), tracking a per-tenant in-process cursor (`_next_poll_page`) so bounded manual/scheduled polls advance cleanly across pages and wrap back to page 1 when `next_page` is `None`. A webhook supplies an AWB only; [the route](app/ops_routes.py) fetches the corresponding NDR from TMS, rejects mismatched data and stores the verified record. Outreach runs separately.

The outreach stage selects open attempts for the tenant, excludes suppressed phones and skips attempts with an existing web chat. It processes the oldest first, breaking ties by ID. A higher attempt number can start a fresh conversation. The default limit is 25 starts per cycle. Uncontacted attempts remain eligible for later batches.

Manual **Sync NDRs** returns 202 and exposes progress through `GET /api/ops/poll/status`. The default page limit is two and the maximum is five. A concurrent sync returns 409. The deployed scheduled TMS poller (`ENABLE_POLLER=false`) is disabled to protect the 30 rpm TMS quota. Separately, a decoupled reminder sweep loop (`ENABLE_REMINDER_SWEEP`, `REMINDER_SWEEP_INTERVAL_SECONDS=1800`) runs `sweep_no_reply_reminders` and `purge_expired_eval_credentials` in [the app lifespan](app/main.py) with **0 TMS API calls**, allowing Neon to auto-suspend between 30-minute sweeps. A manual sync can also initiate outreach and sweep reminders, so reading queue endpoints (`GET`) stays strictly read-only.

### Conversation decisions

[The agent](app/agent.py) combines [structured conversation memory](app/memory.py), [Gemini reasoning](app/llm_client.py), and [policy validation](app/policy_validator.py) across English, Hinglish, Hindi and Tamil. The opener uses the reason for failure. Local parsing handles routine confirmations, hesitations/negations, brand-masked abuse checks, ordinal/month dates (`28th december`, `dec 28`), and opt-outs, while nuanced turns and invalid-date pushbacks reason over the 4-part PII-free context (shipment state/NDR summary, conversation history, explicit IST calendar including Sunday exclusions, and execution memory). Explicit confirmation is always validated before TMS writes, and a cancellation-specific affirmation cannot approve a reschedule.

- **Reattempt** uses [IST validation](app/validators.py) (`Asia/Kolkata`) from today through three days ahead, excluding Sundays, with slots `morning`, `afternoon` and `evening` enforced against same-day IST slot cutoffs (`12:00` morning, `17:00` afternoon, `20:00` evening).
- **Address correction** stays local. The agent rejects malformed pincodes, checks serviceability through TMS and asks the customer to confirm the correction.
- **COD not ready** offers online payment. **Refusal** requires explicit confirmation before return to origin.
- **STOP** suppresses further outreach for that tenant and phone. The normal path sends one acknowledgement. Abuse ends politely without a return write. Requests for refunds or discounts receive a controlled refusal.
- **No reply** permits one reminder after the configured wait from the last unanswered agent message. A later sweep escalates after the reminder timeout and logs a single `voice_call_queued` event for non-responders (skipping opted-out and resolved shipments). These are sweep thresholds, so a disabled scheduler does not guarantee delivery at a particular minute.
- **Outbound Voice Call IVR Fallback** ([voice fallback](app/voice_fallback.py)) reuses `handle_customer_message` and the idempotent `writeback_service` for no-reply and active customer chats across `en-IN`, `hi-IN`, and `ta-IN` (`POST /api/chat/{id}/voice/start`, `POST /api/chat/{id}/voice/input`, and Ops Basic-Auth `POST /api/ops/conversations/{id}/voice-call`), keeping `/chat` synchronized via browser Web Speech API (`speechSynthesis` / optional `SpeechRecognition`) + DTMF (`1`/`2`/`3`/`9`) transport that swaps cleanly to Exotel/Twilio + Cloud TTS in production. All 3/3 bonus capabilities (Pincode Serviceability Check, Native Hindi/Tamil Script Replies, and Outbound Voice Call IVR Fallback) are live.

## Privacy and operator control

[Privacy policy](app/privacy_policy.py) combines `phonenumberslite==9.0.21`, known shipment values and local rules for spoken numbers and unnumbered addresses. [Address parsing](app/pii.py) and collection happen before model fallback. The Gemini gate blocks unsafe current text and address-collection contexts, filters risky history and includes at most six safe history entries.

[Gemini](app/llm_client.py) returns a structured reasoning decision (intent, tool call, language, optional date/slot, memory updates, and safe conversational `reply_text`). [Policy validation](app/policy_validator.py) independently verifies confirmation gates, IST cutoffs, and safety (`is_safe_llm_reply`) before execution or rendering, falling back to [controlled templates](app/reply_templates.py) whenever offline or unsafe. Human Ops messages are written by operators. The model has no direct TMS write path.

The timeline uses application-defined summaries and allowlisted metadata. `SecretAndPIIRedactingFilter` protects application logs. The browser writes message text through `textContent`. The Ops audit displays selected ledger fields only. Operational shipment records and ledger bodies can contain data needed to fulfil a request. Protect database access and use only synthetic data with this pilot.

[Access policy](app/access_policy.py) checks channel, tenant, ownership and opt-out state. Ops uses Basic Auth. Treat chat UUIDs as private capability links. Existing web chats require the default tenant. The public simulator sends `isolated_demo: true` without an AWB to `POST /api/chat/start`. Each trial uses a fresh sandbox tenant and a separate `demo` channel with an encrypted, expiring server-side credential. STOP remains tenant-scoped even when the sandbox reuses a phone. Ops lists and analytics exclude demo and eval. Eval turns cannot use demo or web-chat IDs. When hooks are enabled, authenticated Ops can inspect a limited read-only eval detail by ID for verification.

Eval credentials use Fernet (`cryptography==51.0.1`) with a default **60-minute inactivity limit**. Expiry is checked before a new message can refresh activity. Production requires a stable `CREDENTIAL_ENCRYPTION_KEY` backed up outside Git. Local runs without a key use an ephemeral process key. The webhook reads only `X-Webhook-Secret` for authentication when `WEBHOOK_SECRET` is set. Configure it before exposing an integration.

[Conversation ownership](app/conversation_policy.py) combines per-conversation locks with an optimistic version. Takeover increments the version and records an event. An in-flight classification must still own the turn before replying. A pre-send check also guards queued writes. Human replies require takeover. Closed or opted-out cases block manual replies, and reminders are suppressed during takeover.

## What counts as a successful write

[The TMS client](app/tms_client.py) prioritizes HIGH writes, AWB and pincode lookups over LOW polling within a per-key 30 requests/minute budget. It respects `Retry-After` on 429 and backs off on transient 5xx and transport errors.

1. [The ledger](app/ledger.py) identifies the intent using tenant, AWB, NDR, operation and payload. The stored UUID travels as `Idempotency-Key`. Matching pending, ambiguous or succeeded intents reuse their key. A changed intent gets a new key. Cached successes are checked without replaying the POST.
2. [Pydantic contracts](app/tms_contracts.py) check the returned business evidence. An HTTP 2xx alone cannot establish success. A missing, malformed or inconclusive acknowledgement triggers read-after-write reconciliation through `GET /v1/shipments/{awb}`. A dropped response can mask a committed write.
3. [The write-back service](app/writeback_service.py) projects a verified success in the ledger transaction. If evidence remains insufficient, the ledger retains the key as `ambiguous` and the case goes to Ops. Permanent request failures are recorded separately. STOP suppression remains in force even when the remote write fails.

| TMS POST suffix under `/v1/shipments/{awb}` | Evidence checked | Local outcome |
| --- | --- | --- |
| `/reattempt` | Requested date and slot match | `rescued` |
| `/address` | Normalized first line and six-digit pincode match | `rescued` with corrected address |
| `/payment-mode` | Prepaid mode or a verified pending payment link | `rescued` with `payment_mode=PREPAID` |
| `/rto` | Explicit return evidence | `rto_confirmed` |
| `/opt-out` | Positive opt-out evidence. Live smoke requires boolean `opted_out=true`. | `opted_out` |

For `PREPAID_PENDING` the sandbox POST must identify the requested AWB, report `NDR` and `opted_out=false`, provide a valid HTTPS payment link and contain no conflicting mode. The direct response may omit the timeline. A shipment snapshot must end with `PAYMENT_LINK_SENT` whose detail matches that link. A still-COD response cannot prove the switch. Local `PREPAID` describes the selected method. It does not establish settlement.

### Diagnosing a wrong reschedule

Check the customer confirmation against the timeline, ledger intent, key, HTTP result and attempt count. Compare the authoritative TMS slot before attempting another booking. Take over an eligible active conversation to confirm the corrected IST slot with the customer. For a closed case, escalate through the authorized operations process. The console has no direct rebooking control. A changed, confirmed slot needs a new intent. Retrying the same uncertain request retains the original key.

## Storage, reporting and pilot limits

[Alembic](migrations/versions/) tracks `0001_baseline_schema` → `0002_attempt_lifecycle_ownership`. The nine application tables are `shipments`, `delivery_attempts`, `conversations`, `messages`, `timeline_events`, `phone_opt_outs`, `writeback_ledger`, `llm_usage_events` and `llm_failure_events`. The Alembic version table is separate. [Database helpers](app/db.py) distinguish the frozen eight-table baseline from current ORM metadata. Startup does not stamp or upgrade a live database.

A verified outcome updates shipment status, action and `updated_at`. The current delivery attempt and conversation hold `resolved_at`. [SQL reporting](app/state_store.py) separates web chat from evaluation traffic. Needs Action uses the unfiltered action-bucket conversation count. Recovery rate divides rescued shipments by contacted shipments. Median resolution runs from the failed attempt to the recorded outcome. A confirmed return or opt-out is distinct from a rescue.

Gemini usage records count prompt tokens and completion tokens including thoughts. Estimated INR equals `(prompt × input rate + completion × output rate) × USD_TO_INR / 1,000,000`. Cost per rescue divides web-chat list-price model cost by rescued shipments. The ₹10 target includes hosting and messaging too. Potential RTO savings use the ₹175 freight midpoint per rescue. Courier delivery and avoided freight still require field confirmation.

The pilot runs on a Render free web service with one Uvicorn worker (`--workers 1`) so in-process rate limits and per-conversation/AWB locks share process state, paired with Neon free-tier PostgreSQL (`ENABLE_POLLER=false`, `ENABLE_REMINDER_SWEEP=true`, `REMINDER_SWEEP_INTERVAL_SECONDS=1800`) to preserve compute auto-suspend windows while keeping reminders responsive. Multiple workers would need shared distributed coordination. Web chat avoids a dependency on Meta Business API approval. Priority is a transparent rule based on attempts and COD exposure, with thresholds in [configuration](app/config.py); it is not a predictive probability.

Verified test and evaluation snapshot: `pytest` passes **348 tests**; [scripts/eval_harness.py](scripts/eval_harness.py) scores **300/300** official, **45/45** held-out (kept separate from tuning), and **28/28** unseen adversarial with 0 PII leaks, 0 unauthorized promises, 0 premature/unexpected/duplicate writes, 0 false rescues, and ₹0.00 offline LLM cost (100% deterministic offline execution); [scripts/smoke_live.py](scripts/smoke_live.py) passes **13/13** live checks against `https://indiaaiopen.onrender.com` (`7b955f2`), including live `gemini-3.1-flash-lite` reasoning telemetry (`prompt_tokens=1416`, `completion_tokens=211`, `persisted_list_cost_inr=0.0569925`) and all 5 TMS contracts; and live `/chat` Outbound Voice Call IVR DTMF `1→3→1` verified cleanly (`Wakefit` / `DLVSE6D2EC16` → `Rescued` with 0 console/network errors). For production rollout, measure first contact within 30 minutes, replies, verified recoveries, actual reattempt delivery, handoffs, duplicate bookings and all-in cost against the [discovery targets](docs/discovery.md).
