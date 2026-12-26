# M1 Discovery Note — Dellivery NDR Rescue

## 1. Context & Problem Statement

Cash-on-Delivery (COD) orders account for a large share of D2C shipments handled by Dellivery, yet approximately **18% of COD shipments fail on attempt 1**. Once a Non-Delivery Report (NDR) is logged, manual outreach often misses the narrow window before a shipment slips into Return-to-Origin (RTO). Each RTO costs **₹150–₹200 in two-way freight**, eroding margins for D2C brands and creating operational overhead.

## 2. Users & Stakeholders

- **Gurugram NDR Desk (40 specialists, led by Fatima):** Manages daily NDR follow-ups, handles escalations, and takes over complex customer conversations.
- **Last-Mile Ops Head (Ritu Malhotra):** Accountable for pilot RTO reduction, re-attempt conversion, resolution speed, and unit cost discipline.
- **Couriers / Delivery Partners:** Penalized on duplicate re-attempt bookings caused by repeated or uncoordinated TMS writes.
- **D2C Brands (10 pilot brands in dataset):** Highly sensitive to RTO freight losses and unauthorized brand promises (such as unapproved refunds or discounts).
- **COD Customers:** End recipients communicating across **English, Hinglish, Hindi (Devanagari script), and Tamil (Tamil script)**.

## 3. Baseline & Today's Process

In the current manual workflow, NDR desk agents work from spreadsheets and place outbound calls. This reaches only **~35% of customers**, frequently after RTO has already been marked in the TMS. Across the **pilot sample dataset** (not measured company-wide data) of **2,000 COD NDRs** from 10 pilot brands, the baseline pilot RTO rate is **31%**, distributed across five reason codes:

| Reason Code | Pilot Sample Count | Share |
| --- | ---: | ---: |
| `CUSTOMER_NOT_REACHABLE` | 757 | 37.9% |
| `ADDRESS_ISSUE` | 462 | 23.1% |
| `FUTURE_DELIVERY_REQUESTED` | 270 | 13.5% |
| `CUSTOMER_REFUSED` | 266 | 13.3% |
| `COD_NOT_READY` | 245 | 12.3% |

## 4. Success Metrics (4-Week Pilot Targets)

| Metric | Baseline | 4-Week Pilot Target | Definition |
| --- | --- | --- | --- |
| **RTO Rate** | 31% | **< 24%** | `shipments returned / all NDR shipments in the pilot` |
| **Re-attempt Success** | — | **> 70%** | `delivered on re-attempt / re-attempts scheduled` |
| **Median Time to Resolve** | — | **< 2 hours** (first outreach **< 30 min** of NDR) | `NDR timestamp to confirmed outcome (median)` |
| **Cost per Rescued Shipment** | — | **< ₹10** | `(LLM + messaging + hosting cost) / rescued shipments` |

*Measurement Caveat:* Real-world delivery outcomes (RTO rate and re-attempt success) depend on actual courier execution and real courier data; they **cannot be proven on the sandbox** alone and must be validated in live pilot operations.

## 5. Scope & Non-Scope (5-Day Pilot Build)

### In Scope (Milestones M1–M6)
- **Resilient TMS Integration:** Automated/manual TMS polling (`ENABLE_POLLER` or bounded sync via `list_ndr_pages_with_cursor` per-tenant cursor) plus webhook verification, backed by a rate-limited, idempotent TMS client.
- **Multilingual WhatsApp-Style Web Chat:** Automated outreach and resolution per NDR reason code across **English, Hinglish, Hindi (Devanagari), and Tamil**.
- **Action Guardrails & Validation:** Explicit confirmation before any TMS write-back; IST date and same-day slot cutoffs (`Asia/Kolkata`, today..+3 days, no Sundays; cutoffs `12:00` morning, `17:00` afternoon, `20:00` evening); 6-digit Indian pincode serviceability checks.
- **Edge-Case Handling:**
  - *No reply:* Send 1 reminder after 30m, then escalate to Ops at 60m via a decoupled reminder sweep (`ENABLE_REMINDER_SWEEP`, `REMINDER_SWEEP_INTERVAL_SECONDS`, 0 TMS calls).
  - *Refusal:* Politely confirm; if confirmed refused or never ordered, write RTO to TMS.
  - *Abuse:* Polite close, offer Ops contact, no TMS write-back.
  - *Opt-out (`STOP`):* STOP → immediately call opt-out endpoint, send one confirmation message, suppress all further outbound messages.
- **Ops Console & Auditability:** Per-shipment timeline, status filters, live chat, human takeover, and pilot analytics.
- **Privacy, Compliance & Eval Hooks:** PII masking before LLM or logs, blocks against refund/discount promises, and `/api/eval/*` gated by `ENABLE_EVAL_HOOKS`.

### Out of Scope
- Outbound voice calling, per-brand config UI, refunds/discounts/compensation, courier route optimization, and Meta WhatsApp Business API onboarding (uses web chat simulator).

## 6. Key Risks & Mitigations

1. **Legacy TMS Fragility (`30 rpm` limit, `5xx` errors, dropped writes → duplicate-booking penalties):** Priority queue favoring writes and single-AWB/pincode lookups over polling, `429`/`Retry-After` and `5xx` backoff, bounded polling (`ENABLE_POLLER=false` in prod), and **one `Idempotency-Key` per confirmed intent** persisted before calling TMS.
2. **PII Leakage:** Local address/pincode parsing and PII redaction before any LLM call or log write; invoke LLM solely on redacted free text.
3. **Unauthorized Promises:** Prompt constraints plus deterministic guardrail blocking refund, discount, or free-delivery promises.
4. **Single-Worker Render & Neon Free-Tier Constraints:** Persist state in Neon PostgreSQL (`DATABASE_URL`), run single-worker Uvicorn (`--workers 1`) so in-process rate limits/locks stay coherent, and decouple the 30-minute reminder sweep (`REMINDER_SWEEP_INTERVAL_SECONDS=1800`) from TMS polling so Neon can auto-suspend when idle.
5. **LLM Rate Limits & Latency (`429` / timeout):** Keep `LLM_MODEL` env-configurable (`gemini-3.1-flash-lite`), handle routine paths deterministically, and enforce a 10s deadline plus `429` backoff.
