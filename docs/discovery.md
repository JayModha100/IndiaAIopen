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
- **Resilient TMS Integration:** Automated TMS polling as the primary ingestion path (since webhooks drop events), backed by a rate-limited, idempotent TMS client.
- **Multilingual WhatsApp-Style Web Chat:** Automated outreach and interactive resolution tailored per NDR reason code, with replies in **English, Hinglish, Hindi (Devanagari script), and Tamil (Tamil script)** explicitly in scope.
- **Action Guardrails & Validation:** Explicit customer confirmation before any TMS write-back; IST delivery date validation (`Asia/Kolkata`, today through +3 days, excluding Sundays); and 6-digit Indian pincode serviceability checks.
- **Edge-Case Handling:**
  - *No reply:* Send 1 reminder, then hand off to Ops.
  - *Refusal:* Politely confirm; if the customer confirms they refuse or never ordered, write RTO to the TMS.
  - *Abuse:* Polite close, offer Ops contact, and perform no TMS write-back.
  - *Opt-out (`STOP`):* STOP → immediately call the opt-out endpoint, send one opt-out confirmation message, and suppress all further outbound messages.
- **Ops Console & Auditability:** Per-shipment timeline, status filters, live chat view, human takeover, and pilot metrics dashboard.
- **Privacy, Compliance & Eval Hooks:** Strict PII masking (zero phone numbers or addresses sent to the LLM or logs), hard blocks against refund/discount promises, and `/api/eval/*` hooks gated by `ENABLE_EVAL_HOOKS` (default `false`).

### Out of Scope
- Outbound voice calling.
- Per-brand custom configuration UI.
- Issuing refunds, discounts, or compensation.
- Courier route optimization.
- Official Meta WhatsApp Business API onboarding (pilot uses a WhatsApp-style web chat simulator).

## 6. Key Risks & Mitigations

1. **Legacy TMS Fragility (`30 rpm` limit, `5xx` errors, dropped write responses → courier duplicate-booking penalties):** Enforce a priority queue prioritizing TMS writes and single-AWB/pincode lookups over background polling, apply `429`/`Retry-After` and `5xx` exponential backoff, and store **one `Idempotency-Key` per confirmed intent** in a restart-persistent write-back ledger prior to calling the TMS.
2. **PII Leakage to Third-Party AI or Logs:** Run local deterministic address/pincode parsing and PII redaction before any LLM call or log write; invoke the LLM solely on redacted free text.
3. **Unauthorized Brand Promises:** Enforce strict system prompt constraints paired with a deterministic output guardrail blocking refund, discount, or free-delivery commitments.
4. **Free-Tier Host Restarts Wiping State:** Persist shipments, conversations, timelines, and the write-back ledger in a restart-persistent database configured via `DATABASE_URL`.
5. **LLM Rate Limits (`429`):** Keep `LLM_MODEL` configurable via environment variables, handle routine paths deterministically (`STOP`, date/pincode validation, address parsing), and apply `429` retry/backoff on LLM calls.
