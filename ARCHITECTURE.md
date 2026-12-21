# Architecture Overview

> **Status:** Starter skeleton (Step 1). Each component section below will be expanded as its module is implemented.

## Planned Components

1. **TMS Client + Write-Back Ledger** *(to be expanded as built)*
   - Resilient client for the legacy TMS (`30 rpm` rate-limit handling, `429` + `Retry-After`, `5xx`/timeout backoff, full pagination).
   - Priority scheduling favoring writes and single-AWB/pincode lookups over background polling.
   - Restart-persistent write-back ledger storing one `Idempotency-Key` per confirmed intent across retries.

2. **Local PII/Address Parser** *(to be expanded as built)*
   - Deterministic local extraction for Indian addresses and 6-digit pincodes.
   - PII redactor stripping phone numbers and addresses before any LLM call or log write.

3. **Multilingual Conversation Agent** *(to be expanded as built)*
   - Tailored NDR rescue flows for English, Hinglish, Hindi (Devanagari script), and Tamil (Tamil script).
   - IST date validation (`Asia/Kolkata`, today to +3 days, no Sundays), pincode serviceability checks, refusal confirmation before RTO write-back, abuse close without write-back, `STOP` opt-out handling, and refund/discount output guardrails.

4. **Ops Console + WhatsApp-style Web Chat** *(to be expanded as built)*
   - Web chat simulation interface for customer outreach and interactive rescue flows.
   - Ops Console with shipment filters, live chat view, human takeover, per-shipment timeline, and pilot metrics.

5. **Eval Hooks** *(to be expanded as built)*
   - `/api/eval/*` endpoints gated behind `ENABLE_EVAL_HOOKS` (default `false`).
