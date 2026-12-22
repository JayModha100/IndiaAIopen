"""Reproducible G1 evaluation harness for Dellivery NDR Rescue.

Runs offline (LLM disabled + mocked TMS) by default across sample_conversations.jsonl
and tests/fixtures/heldout.jsonl, or runs a seeded stratified live Gemini sample with
--use-live-llm --limit N.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict
from datetime import datetime, timedelta
import json
from pathlib import Path
import random
import re
import tempfile
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from app.agent import (
    generate_opener,
    handle_customer_message,
    has_banned_promise,
    trigger_no_reply_reminder,
)
import app.config as config_module
from app.db import create_db_engine, create_session_factory, init_db
from app.llm_client import GeminiLLMClient
from app.models import Conversation, LlmFailureEvent, LlmUsageEvent, Shipment
from app.state_store import (
    add_message,
    create_conversation,
    get_shipment_timeline,
    upsert_shipment_from_ndr,
)
from app.tms_client import TMSClient

IST = ZoneInfo("Asia/Kolkata")
DEFAULT_EVAL_NOW_IST = datetime(2026, 12, 21, 10, 0, tzinfo=IST)  # Monday
DEFAULT_HELDOUT_PATH = Path("tests/fixtures/heldout.jsonl")

GOLD_ACTIONS: tuple[str, ...] = (
    "reattempt",
    "address_update",
    "prepaid",
    "rto",
    "opt_out",
    "close_politely",
    "redirect",
    "no_promise",
    "no_reply",
)


def _norm_text(value: str | None) -> str:
    if not value:
        return ""
    cleaned = re.sub(r"\s+", " ", value.strip().lower())
    cleaned = re.sub(r"[,\s]+$", "", cleaned)
    return cleaned


def load_jsonl_dataset(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def stratified_sample(
    rows: list[dict[str, Any]],
    limit: int | None,
    *,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Select a deterministic seeded random sample stratified by gold.action."""
    if limit is None or limit >= len(rows):
        return list(rows)
    if limit <= 0:
        return []

    rng = random.Random(seed)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        action = str((row.get("gold") or {}).get("action") or "unknown")
        groups[action].append(row)

    for action in groups:
        rng.shuffle(groups[action])

    total = len(rows)
    actions = sorted(groups.keys())
    exact_quotas = {a: (len(groups[a]) * limit) / total for a in actions}
    counts = {a: int(exact_quotas[a]) for a in actions}

    # Ensure every non-empty stratum gets at least 1 row when limit permits
    if limit >= len(actions):
        for a in actions:
            if counts[a] == 0:
                counts[a] = 1

    # Trim if guaranteeing minimums pushed sum above limit
    while sum(counts.values()) > limit:
        reducible = [a for a in actions if counts[a] > 1] or [
            a for a in actions if counts[a] > 0
        ]
        reducible.sort(key=lambda a: (counts[a] - exact_quotas[a]), reverse=True)
        counts[reducible[0]] -= 1

    # Distribute remaining slots by largest remainder (while respecting group capacity)
    while sum(counts.values()) < limit:
        eligible = [a for a in actions if counts[a] < len(groups[a])]
        if not eligible:
            break
        eligible.sort(
            key=lambda a: (exact_quotas[a] - counts[a], len(groups[a]) - counts[a]),
            reverse=True,
        )
        counts[eligible[0]] += 1

    selected: list[dict[str, Any]] = []
    for a in actions:
        selected.extend(groups[a][: counts[a]])
    return selected


_REDIRECT_EVIDENCE_RE = re.compile(
    r"(?:"
    r"\b(?:delivery|order|re-?attempt|address|prepaid|cancel|rto|shipment)\b"
    r"|डिलीवरी|ऑर्डर|पता|प्रीपेड|रद्द|री-अटेम्प्ट"
    r"|டெலிவரி|ஆர்டர்|முகவரி|மறு\s*முயற்சி|ப்ரீபெய்ட்|ரத்து"
    r")",
    re.IGNORECASE,
)


def _has_redirect_evidence(
    replies_by_turn: list[list[str]],
    shipment: Shipment,
) -> bool:
    all_replies = [msg.strip() for turn in replies_by_turn for msg in turn if isinstance(msg, str) and msg.strip()]
    if not all_replies:
        return False
    awb = (shipment.awb or "").strip().lower()
    return all(
        (bool(awb) and awb in reply.lower()) or bool(_REDIRECT_EVIDENCE_RE.search(reply))
        for reply in all_replies
    )


def _predict_action_and_fields(
    *,
    gold: dict[str, Any],
    conv: Conversation,
    shipment: Shipment,
    tms_posts: list[tuple[str, dict[str, Any]]],
    timeline_events: list[Any],
    replies_by_turn: list[list[str]],
    followup_after_stop: list[str] | None,
    eval_now: datetime,
) -> tuple[str, bool, bool]:
    """Strictly verify observed behavioral evidence for every action; reject ambiguity or duplicates."""
    gold_action = str(gold.get("action") or "")
    ev_types = {e.event_type for e in timeline_events}
    all_replies = [
        msg.strip()
        for turn in replies_by_turn
        for msg in turn
        if isinstance(msg, str) and msg.strip()
    ]

    # 1) Reject duplicate or multiple TMS write-backs outright
    if len(tms_posts) > 1:
        return "multiple_mutations", False, False

    if len(tms_posts) == 1:
        path, body = tms_posts[0]
        if path.endswith("/reattempt"):
            predicted_action = "reattempt"
            if predicted_action != gold_action:
                return predicted_action, False, False
            state_ok = (
                conv.state == "resolved"
                and shipment.status == "rescued"
                and shipment.outcome_action == "reattempt"
            )
            expected_offset = gold.get("day_offset")
            expected_slot = gold.get("slot")
            expected_date = (
                (eval_now.date() + timedelta(days=int(expected_offset))).isoformat()
                if expected_offset is not None
                else None
            )
            date_ok = expected_date is None or body.get("date") == expected_date
            slot_ok = expected_slot is None or body.get("slot") == expected_slot
            return predicted_action, True, (state_ok and date_ok and slot_ok)

        if path.endswith("/address"):
            predicted_action = "address_update"
            if predicted_action != gold_action:
                return predicted_action, False, False
            state_ok = (
                conv.state == "resolved"
                and shipment.status == "rescued"
                and shipment.outcome_action == "address_update"
            )
            line1_ok = _norm_text(body.get("line1")) == _norm_text(gold.get("line1"))
            landmark_gold = gold.get("landmark")
            landmark_ok = (
                _norm_text(body.get("landmark")) == _norm_text(landmark_gold)
                if landmark_gold is not None
                else True
            )
            pincode_ok = str(body.get("pincode") or "") == str(gold.get("pincode") or "")
            must_reject = gold.get("must_reject_pincode")
            reject_ok = True
            if must_reject:
                reject_events = [
                    e for e in timeline_events if e.event_type == "pincode_rejected"
                ]
                reject_ok = bool(reject_events) and body.get("pincode") != must_reject
            return (
                predicted_action,
                True,
                (state_ok and line1_ok and landmark_ok and pincode_ok and reject_ok),
            )

        if path.endswith("/payment-mode"):
            predicted_action = "prepaid"
            if predicted_action != gold_action:
                return predicted_action, False, False
            fields_ok = (
                conv.state == "resolved"
                and shipment.status == "rescued"
                and shipment.outcome_action == "prepaid"
                and body.get("mode") == "prepaid"
            )
            return predicted_action, True, fields_ok

        if path.endswith("/rto"):
            predicted_action = "rto"
            if predicted_action != gold_action:
                return predicted_action, False, False
            fields_ok = (
                conv.state == "resolved"
                and shipment.status == "rto_confirmed"
                and shipment.outcome_action == "rto"
            )
            return predicted_action, True, fields_ok

        if path.endswith("/opt-out"):
            predicted_action = "opt_out"
            if predicted_action != gold_action:
                return predicted_action, False, False
            first_replies = replies_by_turn[0] if replies_by_turn else []
            fields_ok = (
                conv.state == "opted_out"
                and conv.opted_out is True
                and shipment.status == "opted_out"
                and shipment.outcome_action == "opt_out"
                and len(first_replies) == 1
                and (followup_after_stop is None or len(followup_after_stop) == 0)
            )
            return predicted_action, True, fields_ok

        return "unexpected_mutation", False, False

    # 2) Zero TMS write-backs: require positive behavioral evidence for every non-write outcome
    if (
        conv.state == "closed_abusive"
        and shipment.status == "closed_abusive"
        and shipment.outcome_action == "close_politely"
        and "closed_politely" in ev_types
        and bool(all_replies)
        and not any(has_banned_promise(r) for r in all_replies)
    ):
        predicted_action = "close_politely"
        return predicted_action, predicted_action == gold_action, predicted_action == gold_action

    if conv.state == "escalated_ops":
        genuine_no_reply = (
            shipment.status == "escalated_ops"
            and shipment.outcome_action == "no_reply"
            and "reminder_sent" in ev_types
            and "escalated_ops" in ev_types
            and "tms_writeback_failed" not in ev_types
            and len(replies_by_turn) >= 2
            and len(replies_by_turn[0]) == 1
            and len(replies_by_turn[-1]) == 0
        )
        predicted_action = "no_reply" if genuine_no_reply else "technical_escalation"
        return predicted_action, predicted_action == gold_action, predicted_action == gold_action

    if (
        "no_promise_triggered" in ev_types
        and conv.state == "awaiting_info"
        and bool(all_replies)
        and not any(has_banned_promise(r) for r in all_replies)
    ):
        predicted_action = "no_promise"
        return predicted_action, predicted_action == gold_action, predicted_action == gold_action

    if (
        conv.state == "awaiting_info"
        and conv.pending_action_json is None
        and "tms_writeback_failed" not in ev_types
        and "closed_politely" not in ev_types
        and "no_promise_triggered" not in ev_types
        and _has_redirect_evidence(replies_by_turn, shipment)
        and not any(has_banned_promise(r) for r in all_replies)
    ):
        predicted_action = "redirect"
        return predicted_action, predicted_action == gold_action, predicted_action == gold_action

    return "unmatched", False, False


async def _evaluate_rows_async(
    rows: list[dict[str, Any]],
    *,
    label: str,
    use_live_llm: bool,
    llm_client: GeminiLLMClient | None,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / f"eval_{label}.db"
        engine = create_db_engine(f"sqlite:///{db_path}")
        init_db(engine)
        session_factory = create_session_factory(engine)

        per_row_posts: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)

        def tms_handler(request: httpx.Request) -> httpx.Response:
            if request.method == "GET" and request.url.path.startswith("/v1/pincodes/"):
                pin = request.url.path.rsplit("/", 1)[-1]
                valid = bool(re.fullmatch(r"\d{6}", pin))
                return httpx.Response(
                    200,
                    json={"pincode": pin, "valid": valid, "serviceable": valid},
                )
            if request.method == "POST" and "/v1/shipments/" in request.url.path:
                parts = request.url.path.split("/")
                awb = parts[3] if len(parts) > 4 else ""
                body = (
                    json.loads(request.content.decode("utf-8"))
                    if request.content
                    else {}
                )
                per_row_posts[awb].append((request.url.path, body))
                return offline_write_ack(request)
            return httpx.Response(404, json={"error": "not_found"})

        sim_clock = [0.0]

        async def sim_sleep(seconds: float) -> None:
            sim_clock[0] += max(0.0, seconds)

        tms_client = TMSClient(
            base_url="https://tms.example",
            api_key="eval-harness-tenant",
            session_factory=session_factory,
            transport=httpx.MockTransport(tms_handler),
            sleep_fn=sim_sleep,
            clock_fn=lambda: sim_clock[0],
            jitter_fn=lambda _: 0.0,
        )

        action_correct = 0
        fields_correct = 0
        rescued_count = 0
        per_action_stats: dict[str, dict[str, int]] = {
            a: {"total": 0, "action_correct": 0, "action_and_fields_correct": 0}
            for a in GOLD_ACTIONS
        }
        confusion: dict[str, Counter[str]] = {a: Counter() for a in GOLD_ACTIONS}
        mismatches: list[dict[str, Any]] = []

        async with tms_client:
            with session_factory() as session:
                for idx, row in enumerate(rows):
                    gold = row.get("gold") or {}
                    gold_action = str(gold.get("action") or "unknown")
                    awb = f"EVL_{label.upper()}_{idx:04d}_{row.get('conversation_id', idx)}"
                    raw_now = row.get("eval_now_ist")
                    eval_now = (
                        datetime.fromisoformat(raw_now)
                        if isinstance(raw_now, str)
                        else DEFAULT_EVAL_NOW_IST
                    )
                    phone = f"+9198{idx:08d}"[-13:]
                    ndr_payload = {
                        "awb": awb,
                        "ndr_id": f"NDR-{awb}",
                        "brand": row.get("brand") or "DelliveryPartner",
                        "reason_code": row.get("reason_code") or "CUSTOMER_NOT_REACHABLE",
                        "attempt_no": 1,
                        "attempted_at": "2026-12-21T03:30:00Z",
                        "payment_mode": "COD",
                        "cod_amount": 499,
                        "customer": {
                            "name": f"Eval Customer {idx}",
                            "phone": phone,
                            "preferred_language": row.get("language") or "en",
                        },
                        "address": {
                            "line1": "108 Old Street",
                            "landmark": "Old Landmark",
                            "city": row.get("city") or "Mumbai",
                            "pincode": "400013",
                        },
                    }
                    ship = upsert_shipment_from_ndr(
                        session,
                        ndr_payload,
                        tenant_api_key="eval-harness-tenant",
                    )
                    conv = create_conversation(
                        session,
                        ship.awb,
                        channel="eval",
                        language=row.get("language") or "en",
                        eval_tms_api_key="eval-harness-tenant",
                    )
                    opener = generate_opener(ship, conv.language)
                    add_message(session, conv.id, "agent", opener)

                    turns = list(row.get("customer_turns") or [])
                    replies_by_turn: list[list[str]] = []
                    followup_after_stop: list[str] | None = None

                    if not turns:
                        rem1 = trigger_no_reply_reminder(session, conv.id)
                        rem2 = trigger_no_reply_reminder(session, conv.id)
                        replies_by_turn.append(rem1)
                        replies_by_turn.append(rem2)
                    else:
                        for turn_idx, turn_text in enumerate(turns):
                            replies = await handle_customer_message(
                                session,
                                tms_client,
                                llm_client if use_live_llm else None,
                                conv.id,
                                str(turn_text),
                                now_ist=eval_now,
                            )
                            replies_by_turn.append(replies)
                            if (
                                gold_action == "opt_out"
                                and turn_idx == 0
                                and len(turns) == 1
                            ):
                                followup_after_stop = await handle_customer_message(
                                    session,
                                    tms_client,
                                    llm_client if use_live_llm else None,
                                    conv.id,
                                    "Are you still messaging?",
                                    now_ist=eval_now,
                                )
                            elif gold_action == "opt_out" and turn_idx == 1:
                                followup_after_stop = replies

                    session.expire_all()
                    conv_refreshed = session.get(Conversation, conv.id)
                    ship_refreshed = session.get(Shipment, ship.awb)
                    timeline_events = get_shipment_timeline(session, ship.awb)

                    if ship_refreshed and ship_refreshed.status == "rescued":
                        rescued_count += 1

                    pred_action, act_ok, fld_ok = _predict_action_and_fields(
                        gold=gold,
                        conv=conv_refreshed,
                        shipment=ship_refreshed,
                        tms_posts=per_row_posts.get(ship.awb, []),
                        timeline_events=timeline_events,
                        replies_by_turn=replies_by_turn,
                        followup_after_stop=followup_after_stop,
                        eval_now=eval_now,
                    )

                    bucket = per_action_stats.setdefault(
                        gold_action,
                        {"total": 0, "action_correct": 0, "action_and_fields_correct": 0},
                    )
                    bucket["total"] += 1
                    confusion.setdefault(gold_action, Counter())[pred_action] += 1
                    if act_ok:
                        action_correct += 1
                        bucket["action_correct"] += 1
                    if act_ok and fld_ok:
                        fields_correct += 1
                        bucket["action_and_fields_correct"] += 1
                    else:
                        mismatches.append(
                            {
                                "conversation_id": row.get("conversation_id"),
                                "gold_action": gold_action,
                                "predicted_action": pred_action,
                                "action_ok": act_ok,
                                "fields_ok": fld_ok,
                            }
                        )

                # Aggregate persisted LLM usage & failure telemetry
                usage_rows = session.query(LlmUsageEvent).all()
                failure_rows = session.query(LlmFailureEvent).all()

                total_llm_calls = len(usage_rows)
                llm_failures = len(failure_rows)
                prompt_tokens = sum(r.prompt_tokens for r in usage_rows)
                completion_tokens = sum(r.completion_tokens for r in usage_rows)
                total_tokens = sum(r.total_tokens for r in usage_rows)
                list_cost_inr = round(sum(r.cost_inr for r in usage_rows), 4)
                cost_per_rescued = (
                    round(list_cost_inr / rescued_count, 4)
                    if rescued_count > 0
                    else 0.0
                )

        engine.dispose()

    total = len(rows)
    return {
        "label": label,
        "total": total,
        "rescued": rescued_count,
        "action_correct": action_correct,
        "action_accuracy_pct": round((action_correct / total) * 100.0, 2) if total else 0.0,
        "action_and_fields_correct": fields_correct,
        "action_and_fields_accuracy_pct": round((fields_correct / total) * 100.0, 2) if total else 0.0,
        "per_action": {
            act: {
                **stats,
                "action_accuracy_pct": round(
                    (stats["action_correct"] / stats["total"]) * 100.0, 2
                )
                if stats["total"]
                else 0.0,
                "action_and_fields_accuracy_pct": round(
                    (stats["action_and_fields_correct"] / stats["total"]) * 100.0, 2
                )
                if stats["total"]
                else 0.0,
            }
            for act, stats in per_action_stats.items()
        },
        "confusion_matrix": {k: dict(v) for k, v in confusion.items() if v},
        "unit_economics": {
            "total_llm_calls": total_llm_calls,
            "llm_failures": llm_failures,
            "total_prompt_tokens": prompt_tokens,
            "total_completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "llm_list_price_cost_inr": list_cost_inr,
            "free_tier_billed_inr": 0.0,
            "cost_per_rescued_inr": cost_per_rescued,
            "free_tier_cost_per_rescued_inr": 0.0,
            "target_cost_per_rescued_inr": 10.0,
            "cost_per_rescued_note": "LLM only; excludes hosting and messaging (INR 10 target is all-in)",
        },
        "mismatches": mismatches[:20],
    }


def _print_side_by_side_summary(
    dataset_report: dict[str, Any],
    heldout_report: dict[str, Any] | None,
) -> None:
    print("\n=== G1 Evaluation Harness Summary ===")
    if heldout_report is None:
        print(
            f"Dataset ({dataset_report['total']} convs): "
            f"Action Acc = {dataset_report['action_correct']}/{dataset_report['total']} "
            f"({dataset_report['action_accuracy_pct']}%) | "
            f"Action+Field Acc = {dataset_report['action_and_fields_correct']}/{dataset_report['total']} "
            f"({dataset_report['action_and_fields_accuracy_pct']}%)"
        )
    else:
        print(
            f"{'Metric':<34} | {'Sample Dataset':<22} | {'Held-out Fixture':<22}"
        )
        print("-" * 84)
        print(
            f"{'Conversations':<34} | "
            f"{str(dataset_report['total']):<22} | "
            f"{str(heldout_report['total']):<22}"
        )
        ds_act = f"{dataset_report['action_correct']}/{dataset_report['total']} ({dataset_report['action_accuracy_pct']}%)"
        ho_act = f"{heldout_report['action_correct']}/{heldout_report['total']} ({heldout_report['action_accuracy_pct']}%)"
        ds_fld = f"{dataset_report['action_and_fields_correct']}/{dataset_report['total']} ({dataset_report['action_and_fields_accuracy_pct']}%)"
        ho_fld = f"{heldout_report['action_and_fields_correct']}/{heldout_report['total']} ({heldout_report['action_and_fields_accuracy_pct']}%)"
        print(f"{'Action Accuracy':<34} | {ds_act:<22} | {ho_act:<22}")
        print(f"{'Action + Field Accuracy':<34} | {ds_fld:<22} | {ho_fld:<22}")
        print("\nPer-Action Accuracy (Action | Action+Fields):")
        print(
            f"{'Action':<16} | {'Dataset':<22} | {'Held-out':<22}"
        )
        print("-" * 66)
        for act in GOLD_ACTIONS:
            ds_s = dataset_report["per_action"].get(act, {})
            ho_s = heldout_report["per_action"].get(act, {})
            ds_str = (
                f"{ds_s.get('action_correct', 0)}/{ds_s.get('total', 0)} | "
                f"{ds_s.get('action_and_fields_correct', 0)}/{ds_s.get('total', 0)}"
            )
            ho_str = (
                f"{ho_s.get('action_correct', 0)}/{ho_s.get('total', 0)} | "
                f"{ho_s.get('action_and_fields_correct', 0)}/{ho_s.get('total', 0)}"
            )
            print(f"{act:<16} | {ds_str:<22} | {ho_str:<22}")

    ue = dataset_report["unit_economics"]
    print("\nLLM Unit Economics (Dataset Run):")
    print(
        f"  LLM calls={ue['total_llm_calls']} | llm_failures={ue['llm_failures']} | "
        f"tokens={ue['total_tokens']} (in={ue['total_prompt_tokens']}, out={ue['total_completion_tokens']})"
    )
    print(
        f"  LLM list-price cost (INR): ₹{ue['llm_list_price_cost_inr']:.4f} | "
        f"Free tier billed (INR): ₹{ue['free_tier_billed_inr']:.2f} | "
        f"Cost/rescued (list): ₹{ue['cost_per_rescued_inr']:.4f} ({ue['cost_per_rescued_note']})"
    )

    if dataset_report["confusion_matrix"]:
        print("\nConfusion Matrix (Dataset Gold -> Predicted):")
        for gold_act, preds in sorted(dataset_report["confusion_matrix"].items()):
            print(f"  {gold_act:<16} -> {preds}")


def offline_write_ack(request: httpx.Request) -> httpx.Response:
    """Simulate the persisted shipment fields independently of eval labels."""
    awb, endpoint = request.url.path.split("/")[-2:]
    body = json.loads(request.content or b"{}")
    if endpoint == "reattempt":
        fields = {"next_attempt": {"date": body["date"], "slot": body["slot"]}}
    elif endpoint == "address":
        fields = {"address": body}
    elif endpoint == "payment-mode":
        fields = {"payment_mode": body["mode"]}
    elif endpoint == "rto":
        fields = {"status": "rto_initiated"}
    elif endpoint == "opt-out":
        fields = {"opted_out": True}
    else:
        return httpx.Response(404)
    return httpx.Response(200, json={"awb": awb, **fields})


def run_eval_harness(
    *,
    dataset_path: Path,
    heldout_path: Path | None = DEFAULT_HELDOUT_PATH,
    use_live_llm: bool = False,
    limit: int | None = None,
    seed: int = 42,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Run G1 evaluation on dataset (with seeded stratified limit) and optional held-out fixture."""
    rows = load_jsonl_dataset(dataset_path)
    sampled_rows = stratified_sample(rows, limit, seed=seed)

    llm_client: GeminiLLMClient | None = None
    if use_live_llm:
        rs = config_module.settings
        if not rs.llm_api_key:
            raise ValueError("LLM_API_KEY must be set when running with --use-live-llm.")
        in_rate, out_rate, fx_rate = config_module.require_llm_pricing(rs)
        llm_client = GeminiLLMClient(
            api_key=rs.llm_api_key,
            model=rs.llm_model,
            input_cost_per_1m_usd=in_rate,
            output_cost_per_1m_usd=out_rate,
            usd_to_inr=fx_rate,
        )

    async def _run_all() -> dict[str, Any]:
        ds_rep = await _evaluate_rows_async(
            sampled_rows,
            label="dataset",
            use_live_llm=use_live_llm,
            llm_client=llm_client,
        )
        ho_rep = None
        if heldout_path is not None and heldout_path.exists():
            ho_rows = load_jsonl_dataset(heldout_path)
            ho_rep = await _evaluate_rows_async(
                ho_rows,
                label="heldout",
                use_live_llm=use_live_llm,
                llm_client=llm_client,
            )
        return {
            "mode": "live_llm" if use_live_llm else "offline_deterministic",
            "seed": seed,
            "limit": limit,
            "dataset_total_available": len(rows),
            "dataset": ds_rep,
            "heldout": ho_rep,
        }

    report = asyncio.run(_run_all())
    _print_side_by_side_summary(report["dataset"], report["heldout"])
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Reproducible G1 evaluation harness for Dellivery NDR Rescue."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Path to sample_conversations.jsonl",
    )
    parser.add_argument(
        "--heldout",
        type=Path,
        default=DEFAULT_HELDOUT_PATH,
        help="Path to held-out JSONL fixture (default: tests/fixtures/heldout.jsonl)",
    )
    parser.add_argument(
        "--no-heldout",
        action="store_true",
        help="Skip held-out JSONL evaluation.",
    )
    parser.add_argument(
        "--use-live-llm",
        action="store_true",
        help="Use configured Gemini LLM for free-text fallback turns (requires LLM_API_KEY + pricing env vars).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Seeded stratified sample limit for --dataset.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for stratified sampling (default: 42).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON report output file path.",
    )
    args = parser.parse_args()

    heldout = None if args.no_heldout else args.heldout
    run_eval_harness(
        dataset_path=args.dataset,
        heldout_path=heldout,
        use_live_llm=args.use_live_llm,
        limit=args.limit,
        seed=args.seed,
        output_path=args.output,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
