"""Business policy and tool validation layer separating LLM reasoning from execution."""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
import re
from typing import Any

from app import reply_templates as templates
from app.llm_client import LLMClassification
from app.memory import ConversationMemory
from app.models import Conversation, Shipment
from app.privacy_policy import ALLOWED_OBJECTION_TAGS, ALLOWED_QUESTION_TOPICS, is_safe_llm_reply
from app.validators import get_valid_reattempt_dates, validate_reattempt


@dataclass(frozen=True)
class PolicyDecision:
    """Validated orchestrator instruction produced by policy checks on LLM reasoning."""

    outcome: str
    # reply | stage_pending | execute_confirmed | escalate_ops | close_politely | no_promise | fetch_shipment_status
    next_conv_state: str
    reply_lang: str
    reply_text: str
    pending_action: dict[str, Any] | None = None
    update_pending: bool = False
    memory_updates: dict[str, Any] = field(default_factory=dict)
    timeline_event: dict[str, Any] | None = None


def _pick_safe_reply(
    llm_res: LLMClassification,
    fallback_reply: str,
    shipment: Shipment,
    *,
    allow_completion_claims: bool = False,
    forbidden_dates: tuple[str, ...] = (),
) -> str:
    candidate = getattr(llm_res, "reply_text", None)
    if not is_safe_llm_reply(
        candidate,
        intent=llm_res.intent,
        known_phones=[shipment.customer_phone],
        known_addresses=[shipment.address_line1, shipment.address_landmark],
        awb=shipment.awb,
        cod_amount=shipment.cod_amount if shipment.payment_mode == "COD" else None,
        allow_completion_claims=allow_completion_claims,
    ):
        return fallback_reply
    cleaned = candidate.strip()
    # Never echo a date the customer just ruled out if we're proposing next steps
    if forbidden_dates and any(d in cleaned for d in forbidden_dates):
        return fallback_reply
    return cleaned


_HESITATION_NEGATION_RE = re.compile(
    r"(?:^|\b)(?:no\s+wait|hold\s+on|not\s+yet|never\s*mind|don['’]?t|do\s+not|ruko|ek\s+minute|abhi\s+nahi)(?:\b|$)"
    r"|^(?:wait)[.!?\s]*$"
    r"|रुको|अभी\s*नहीं|காத்திருங்கள்",
    re.IGNORECASE,
)


def validate_reasoning_decision(
    llm_res: LLMClassification,
    *,
    conversation: Conversation,
    shipment: Shipment,
    memory: ConversationMemory,
    pending_action: dict[str, Any] | None,
    detected_lang: str,
    ist_now: datetime,
    live_snapshot_fetched: bool = False,
    raw_text: str = "",
    customer_affirmed: bool = False,
) -> PolicyDecision:
    """Validate LLM reasoning outputs against business, IST, safety, and confirmation rules."""
    reply_lang = detected_lang
    tool_call = getattr(llm_res, "tool_call", "none") or "none"
    confirming = bool(getattr(llm_res, "confirming_pending", False)) or llm_res.intent == "confirm_yes"
    rejecting = bool(getattr(llm_res, "rejecting_pending", False)) or llm_res.intent == "confirm_no"

    raw_unavail_dates = [
        d for d in (getattr(llm_res, "unavailable_dates", ()) or ())
        if isinstance(d, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", d)
    ]
    raw_unavail_slots = [
        s for s in (getattr(llm_res, "unavailable_slots", ()) or ())
        if s in {"morning", "afternoon", "evening"}
    ]
    raw_objections = [
        o for o in (getattr(llm_res, "customer_objections", ()) or ())
        if o in ALLOWED_OBJECTION_TAGS
    ]
    q_topic = getattr(llm_res, "question_topic", None)
    if q_topic not in ALLOWED_QUESTION_TOPICS:
        q_topic = None

    combined_unavail_dates = list(dict.fromkeys([*memory.unavailable_dates, *raw_unavail_dates]))
    combined_unavail_slots = list(dict.fromkeys([*memory.unavailable_slots, *raw_unavail_slots]))

    base_mem_updates: dict[str, Any] = {
        "customer_intent": llm_res.intent,
        "identified_problem": getattr(llm_res, "identified_problem", None),
        "unavailable_dates": combined_unavail_dates,
        "unavailable_slots": combined_unavail_slots,
        "objections": raw_objections,
        "prepaid_preference": getattr(llm_res, "prepaid_preference", None),
        "question_topic": q_topic,
    }

    # 1. Hard safety closures & promise blocks never use LLM prose
    if llm_res.intent == "no_promise":
        return PolicyDecision(
            outcome="no_promise",
            next_conv_state="awaiting_info",
            reply_lang=reply_lang,
            reply_text=templates.no_promise(reply_lang),
            memory_updates=base_mem_updates,
            timeline_event={
                "event_type": "no_promise_triggered",
                "summary": "Blocked discount/refund/free-delivery promise request (LLM intent)",
                "metadata": {"action": "no_promise"},
            },
        )

    if llm_res.intent == "close_politely":
        return PolicyDecision(
            outcome="close_politely",
            next_conv_state="closed_abusive",
            reply_lang=reply_lang,
            reply_text=templates.close_politely(reply_lang),
            pending_action=None,
            update_pending=True,
            memory_updates=base_mem_updates,
            timeline_event={
                "event_type": "closed_politely",
                "summary": "Conversation closed politely (LLM intent)",
                "metadata": None,
            },
        )

    # 2. Read-only live TMS status lookup (at most once per turn)
    if tool_call == "fetch_shipment_status" and not live_snapshot_fetched:
        return PolicyDecision(
            outcome="fetch_shipment_status",
            next_conv_state=conversation.state,
            reply_lang=reply_lang,
            reply_text="",
            memory_updates=base_mem_updates,
        )

    # 3. Escalate to Ops when customer needs human intervention
    if llm_res.intent == "escalate_ops" or tool_call == "escalate_to_ops":
        fallback = templates.escalated_ops(reply_lang)
        reply = _pick_safe_reply(llm_res, fallback, shipment, allow_completion_claims=False)
        return PolicyDecision(
            outcome="escalate_ops",
            next_conv_state="escalated_ops",
            reply_lang=reply_lang,
            reply_text=reply,
            memory_updates=base_mem_updates,
            timeline_event={
                "event_type": "escalated_ops",
                "summary": "Escalated to Ops by agent policy",
                "metadata": {"intent": "escalate_ops"},
            },
        )

    # 4. Handle explicit confirmation of an ALREADY staged pending action
    pending_type = pending_action.get("action") if isinstance(pending_action, dict) else None
    hesitating = bool(raw_text and _HESITATION_NEGATION_RE.search(raw_text))
    if (conversation.state == "awaiting_confirmation" and pending_type in {
        "reattempt", "address_update", "prepaid", "rto"
    } and (confirming or tool_call.startswith("execute_")) and (
        not customer_affirmed or not raw_text or hesitating or rejecting
        or re.search(r"[?？]|\b(?:what|can i|why|how|think|talk to someone|wait|not sure)\b", raw_text, re.I)
    )):
        return PolicyDecision(
            outcome="reply", next_conv_state="awaiting_confirmation", reply_lang=reply_lang,
            reply_text=templates.ask_confirmation(reply_lang, pending_action),
            pending_action=pending_action,
        )
    reattempt_matches_pending = pending_type != "reattempt" or (
        (not llm_res.date_str or llm_res.date_str == pending_action.get("date_str"))
        and (not llm_res.slot or llm_res.slot == pending_action.get("slot"))
    )
    if (
        conversation.state == "awaiting_confirmation"
        and pending_type in {"reattempt", "address_update", "prepaid", "rto"}
        and confirming
        and not rejecting
        and not hesitating
        and reattempt_matches_pending
        and (
            llm_res.intent in {"confirm_yes", pending_type}
            or tool_call == f"execute_{pending_type}"
            or (pending_type == "address_update" and tool_call == "execute_address_update")
        )
    ):
        if pending_type == "reattempt":
            try:
                validate_reattempt(
                    str(pending_action.get("date_str") or ""),
                    str(pending_action.get("slot") or ""),
                    now_ist=ist_now,
                )
            except ValueError:
                valid_dates = [d for d in get_valid_reattempt_dates(ist_now) if d not in combined_unavail_dates]
                return PolicyDecision(
                    outcome="reply",
                    next_conv_state="awaiting_info",
                    reply_lang=reply_lang,
                    reply_text=templates.valid_dates_prompt(
                        reply_lang, valid_dates or get_valid_reattempt_dates(ist_now)
                    ),
                    pending_action=None,
                    update_pending=True,
                    memory_updates=base_mem_updates,
                )
        return PolicyDecision(
            outcome="execute_confirmed",
            next_conv_state="resolved",
            reply_lang=reply_lang,
            reply_text="",
            pending_action=pending_action,
            memory_updates=base_mem_updates,
        )

    # 5. Customer declined or rejected the pending option without specifying a replacement
    if rejecting and llm_res.intent in {"confirm_no", "unclear", "redirect", "clarify"}:
        valid_dates = [d for d in get_valid_reattempt_dates(ist_now) if d not in combined_unavail_dates]
        fallback = (
            templates.valid_dates_prompt(reply_lang, valid_dates, "")
            if valid_dates
            else templates.declined(reply_lang)
        )
        reply = _pick_safe_reply(
            llm_res,
            fallback,
            shipment,
            allow_completion_claims=False,
            forbidden_dates=tuple(combined_unavail_dates),
        )
        return PolicyDecision(
            outcome="reply",
            next_conv_state="awaiting_info",
            reply_lang=reply_lang,
            reply_text=reply,
            pending_action=None,
            update_pending=True,
            memory_updates={**base_mem_updates, "preferred_date": None, "preferred_slot": None},
        )

    # 6. Resolved shipment guard against duplicate re-writes
    if shipment.status in {"rescued", "rto_confirmed"} and shipment.outcome_action == llm_res.intent:
        return PolicyDecision(
            outcome="reply",
            next_conv_state=conversation.state if conversation.state == "resolved" else "awaiting_info",
            reply_lang=reply_lang,
            reply_text=_pick_safe_reply(
                llm_res,
                templates.already_updated(reply_lang, shipment),
                shipment,
                allow_completion_claims=True,
            ),
            memory_updates=base_mem_updates,
        )

    # 7. Prepaid intent -> stage awaiting_confirmation (never bypass confirmation!)
    if llm_res.intent == "prepaid" or tool_call == "execute_prepaid":
        if str(shipment.payment_mode or "").upper() == "PREPAID":
            return PolicyDecision(
                outcome="reply",
                next_conv_state=conversation.state,
                reply_lang=reply_lang,
                reply_text=_pick_safe_reply(
                    llm_res, templates.already_updated(reply_lang, shipment), shipment, allow_completion_claims=True
                ),
                memory_updates=base_mem_updates,
            )
        prepaid_action = {"action": "prepaid"}
        reply = _pick_safe_reply(
            llm_res,
            templates.ask_confirmation(reply_lang, prepaid_action),
            shipment,
            allow_completion_claims=False,
        )
        return PolicyDecision(
            outcome="stage_pending",
            next_conv_state="awaiting_confirmation",
            reply_lang=reply_lang,
            reply_text=reply,
            pending_action=prepaid_action,
            update_pending=True,
            memory_updates={**base_mem_updates, "prepaid_preference": True},
        )

    # 8. RTO intent -> stage awaiting_confirmation (never bypass confirmation!)
    if llm_res.intent == "rto" or tool_call == "execute_rto":
        rto_action = {"action": "rto", "reason": "customer_refused"}
        reply = _pick_safe_reply(
            llm_res,
            templates.ask_confirmation(reply_lang, rto_action),
            shipment,
            allow_completion_claims=False,
        )
        return PolicyDecision(
            outcome="stage_pending",
            next_conv_state="awaiting_confirmation",
            reply_lang=reply_lang,
            reply_text=reply,
            pending_action=rto_action,
            update_pending=True,
            memory_updates=base_mem_updates,
        )

    # 9. Reattempt intent -> validate IST dates, slot cutoffs, and unavailable constraints
    if llm_res.intent == "reattempt" or tool_call == "execute_reattempt":
        cand_date = llm_res.date_str
        if cand_date is None and llm_res.day_offset is not None:
            cand_date = (ist_now.date() + timedelta(days=llm_res.day_offset)).isoformat()
        if cand_date is None and not rejecting and memory.preferred_date:
            cand_date = memory.preferred_date

        cand_slot = llm_res.slot
        if cand_slot is None and not rejecting and memory.preferred_slot:
            cand_slot = memory.preferred_slot

        if cand_date and cand_date in combined_unavail_dates:
            cand_date = None
        if cand_slot and cand_slot in combined_unavail_slots:
            cand_slot = None

        all_valid = get_valid_reattempt_dates(ist_now)
        available_dates = [d for d in all_valid if d not in combined_unavail_dates]

        if cand_date and not cand_slot:
            try:
                validate_reattempt(cand_date, "evening", now_ist=ist_now)
                draft = {"action": "reattempt_draft", "date_str": cand_date, "slot": None}
                reply = _pick_safe_reply(
                    llm_res,
                    templates.ask_slot(reply_lang, cand_date),
                    shipment,
                    allow_completion_claims=False,
                    forbidden_dates=tuple(combined_unavail_dates),
                )
                return PolicyDecision(
                    outcome="stage_pending",
                    next_conv_state="awaiting_info",
                    reply_lang=reply_lang,
                    reply_text=reply,
                    pending_action=draft,
                    update_pending=True,
                    memory_updates={**base_mem_updates, "preferred_date": cand_date},
                )
            except ValueError:
                fallback = templates.valid_dates_prompt(reply_lang, available_dates or all_valid)
                reply = _pick_safe_reply(
                    llm_res,
                    fallback,
                    shipment,
                    allow_completion_claims=False,
                )
                return PolicyDecision(
                    outcome="reply",
                    next_conv_state="awaiting_info",
                    reply_lang=reply_lang,
                    reply_text=reply,
                    pending_action=None,
                    update_pending=True,
                    memory_updates=base_mem_updates,
                )

        if cand_date and cand_slot:
            try:
                validate_reattempt(cand_date, cand_slot, now_ist=ist_now)
                ready = {
                    "action": "reattempt",
                    "date_str": cand_date,
                    "slot": cand_slot,
                    "day_offset": llm_res.day_offset,
                }
                reply = _pick_safe_reply(
                    llm_res,
                    templates.ask_confirmation(reply_lang, ready),
                    shipment,
                    allow_completion_claims=False,
                    forbidden_dates=tuple(combined_unavail_dates),
                )
                return PolicyDecision(
                    outcome="stage_pending",
                    next_conv_state="awaiting_confirmation",
                    reply_lang=reply_lang,
                    reply_text=reply,
                    pending_action=ready,
                    update_pending=True,
                    memory_updates={
                        **base_mem_updates,
                        "preferred_date": cand_date,
                        "preferred_slot": cand_slot,
                    },
                )
            except ValueError:
                fallback = templates.valid_dates_prompt(reply_lang, available_dates or all_valid)
                reply = _pick_safe_reply(
                    llm_res,
                    fallback,
                    shipment,
                    allow_completion_claims=False,
                )
                return PolicyDecision(
                    outcome="reply",
                    next_conv_state="awaiting_info",
                    reply_lang=reply_lang,
                    reply_text=reply,
                    pending_action=None,
                    update_pending=True,
                    memory_updates=base_mem_updates,
                )

        if cand_slot and not cand_date:
            draft = {"action": "reattempt_draft", "date_str": None, "slot": cand_slot}
            fallback = templates.valid_dates_prompt(
                reply_lang, available_dates or all_valid, templates.slot_received(reply_lang, cand_slot)
            )
            reply = _pick_safe_reply(
                llm_res,
                fallback,
                shipment,
                allow_completion_claims=False,
                forbidden_dates=tuple(combined_unavail_dates),
            )
            return PolicyDecision(
                outcome="stage_pending",
                next_conv_state="awaiting_info",
                reply_lang=reply_lang,
                reply_text=reply,
                pending_action=draft,
                update_pending=True,
                memory_updates={**base_mem_updates, "preferred_slot": cand_slot},
            )

        # No specific valid date/slot yet (e.g., customer asked generically or rejected available dates)
        fallback = templates.valid_dates_prompt(reply_lang, available_dates or all_valid)
        reply = _pick_safe_reply(
            llm_res,
            fallback,
            shipment,
            allow_completion_claims=False,
            forbidden_dates=tuple(combined_unavail_dates),
        )
        return PolicyDecision(
            outcome="reply",
            next_conv_state="awaiting_info",
            reply_lang=reply_lang,
            reply_text=reply,
            pending_action=None,
            update_pending=rejecting,
            memory_updates=base_mem_updates,
        )

    # 10. Address update intent (never collect PII via LLM; hand off to local prompt)
    if llm_res.intent == "address_update" or tool_call == "request_address":
        return PolicyDecision(
            outcome="stage_pending",
            next_conv_state="awaiting_info",
            reply_lang=reply_lang,
            reply_text=_pick_safe_reply(
                llm_res, templates.ask_address(reply_lang), shipment, allow_completion_claims=False
            ),
            pending_action={"action": "address_draft"},
            update_pending=True,
            memory_updates=base_mem_updates,
        )

    # 11. Conversational turns (order_inquiry, clarify, redirect, unclear)
    # Preserve pending_action if the customer asked a quick side question without rejecting it,
    # UNLESS its scheduled date just became unavailable!
    keep_pending = pending_action is not None and not rejecting
    clear_for_unavail = (
        isinstance(pending_action, dict)
        and pending_action.get("action") in {"reattempt", "reattempt_draft"}
        and pending_action.get("date_str") in combined_unavail_dates
    )
    should_clear = bool(rejecting or clear_for_unavail)
    next_state = (
        "awaiting_confirmation"
        if (keep_pending and not should_clear and conversation.state == "awaiting_confirmation")
        else ("resolved" if conversation.state == "resolved" else "awaiting_info")
    )
    fallback = (
        templates.unclear(reply_lang)
        if llm_res.intent == "unclear"
        else templates.redirect(reply_lang, shipment)
    )
    reply = _pick_safe_reply(
        llm_res,
        fallback,
        shipment,
        allow_completion_claims=(conversation.state == "resolved"),
        forbidden_dates=tuple(combined_unavail_dates),
    )
    return PolicyDecision(
        outcome="reply",
        next_conv_state=next_state,
        reply_lang=reply_lang,
        reply_text=reply,
        pending_action=None if should_clear else pending_action,
        update_pending=should_clear,
        memory_updates=base_mem_updates,
    )
