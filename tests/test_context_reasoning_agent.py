"""End-to-end regression tests for context-aware reasoning, structured memory, policy separation, and tool execution."""

import asyncio
from datetime import datetime, timedelta
import json
from zoneinfo import ZoneInfo

from fastapi.testclient import TestClient
import httpx

from app import main as main_module
from app import reply_templates as templates
from app.agent import handle_customer_message
from app.db import create_db_engine, create_session_factory, init_db
from app.llm_client import GeminiLLMClient
from app.memory import reset_conversation_memory
from app.models import Conversation, Shipment, TimelineEvent
from app.state_store import create_conversation, upsert_shipment_from_ndr
from app.tms_client import TMSClient

IST = ZoneInfo("Asia/Kolkata")
MONDAY_NOW = datetime(2026, 12, 21, 10, 0, tzinfo=IST)


def _ndr_payload(awb: str = "CTX1", reason: str = "CUSTOMER_NOT_REACHABLE") -> dict:
    return {
        "awb": awb,
        "ndr_id": f"NDR-{awb}",
        "brand": "Bewakoof",
        "reason_code": reason,
        "attempt_no": 2,
        "courier_remark": "Customer did not pick up call",
        "payment_mode": "COD",
        "cod_amount": 799,
        "items": [{"name": "Oversized Graphic Hoodie", "qty": 1}],
        "customer": {"name": "Aarav Sharma", "phone": "9876543210", "preferred_language": "en"},
        "address": {"line1": "Flat 404, Lakeview Residency", "landmark": "Near City Park", "city": "Bengaluru", "pincode": "560038"},
    }


def _gemini_responder(script_fn, captured_bodies: list[dict] | None = None) -> GeminiLLMClient:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if captured_bodies is not None:
            captured_bodies.append(body)
        ctx = json.loads(body["contents"][0]["parts"][0]["text"])
        payload = script_fn(ctx)
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}}],
                "usageMetadata": {"promptTokenCount": 250, "candidatesTokenCount": 40, "totalTokenCount": 290},
            },
        )

    return GeminiLLMClient(
        api_key="test-key",
        model="gemini-3.1-flash-lite",
        transport=httpx.MockTransport(handler),
        input_cost_per_1m_usd=0.25,
        output_cost_per_1m_usd=1.50,
        usd_to_inr=85.0,
    )


def test_context_memory_objections_preference_change_and_restart_recovery(tmp_path) -> None:
    reset_conversation_memory()
    eng = create_db_engine(f"sqlite:///{tmp_path / 'ctx_mem.db'}")
    init_db(eng)
    sf = create_session_factory(eng)
    tms_posts: list[tuple[str, dict]] = []

    def tms_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/reattempt"):
            body = json.loads(request.content.decode("utf-8"))
            tms_posts.append((request.url.path, body))
            return httpx.Response(
                200,
                json={"awb": "CTX1", "status": "REATTEMPT_SCHEDULED", "next_attempt": body, "opted_out": False},
            )
        return httpx.Response(200, json={})

    captured: list[dict] = []
    today_str = MONDAY_NOW.date().isoformat()
    tomorrow_str = (MONDAY_NOW.date() + timedelta(days=1)).isoformat()
    day2_str = (MONDAY_NOW.date() + timedelta(days=2)).isoformat()

    def script(ctx: dict) -> dict:
        msg = ctx["latest_customer_message"].lower()
        mem = ctx["execution_context"]["structured_memory"]
        if "not home today" in msg:
            return {
                "intent": "clarify",
                "tool_call": "none",
                "language": "en",
                "unavailable_dates": [today_str],
                "customer_objections": ["not_home"],
                "identified_problem": "not_home_today",
                "question_topic": "date",
                "reply_text": "No worries! Would tomorrow work better, or would you prefer another option?",
            }
        if "leaving town tomorrow" in msg:
            assert today_str in mem["unavailable_dates"]
            assert "not_home" in mem["customer_objections"]
            return {
                "intent": "clarify",
                "tool_call": "none",
                "language": "en",
                "rejecting_pending": True,
                "unavailable_dates": [tomorrow_str],
                "customer_objections": ["out_of_town"],
                "question_topic": "alternative_option",
                "reply_text": f"Got it, skipping tomorrow since you're traveling. Would {day2_str} or switching to online payment work?",
            }
        if "how much" in msg or "cod" in msg:
            # Side question during awaiting_confirmation
            return {
                "intent": "order_inquiry",
                "tool_call": "none",
                "language": "en",
                "confirming_pending": False,
                "rejecting_pending": False,
                "reply_text": "Your Bewakoof Oversized Graphic Hoodie order is ₹799 COD. Should I still book that slot?",
            }
        if "evening" in msg:
            return {
                "intent": "reattempt",
                "tool_call": "ask_confirmation",
                "language": "en",
                "date_str": day2_str,
                "slot": "evening",
                "reply_text": f"Should I confirm your Bewakoof delivery for {day2_str} (evening)?",
            }
        if "go ahead" in msg:
            return {
                "intent": "confirm_yes",
                "tool_call": "execute_reattempt",
                "language": "en",
                "confirming_pending": True,
                "reply_text": "Booking now.",
            }
        return {"intent": "unclear", "tool_call": "none", "language": "en", "reply_text": "How can I help?"}

    tms = TMSClient(api_key="k1", session_factory=sf, transport=httpx.MockTransport(tms_handler))
    llm = _gemini_responder(script, captured)

    async def run() -> None:
        async with tms:
            with sf() as s:
                upsert_shipment_from_ndr(s, _ndr_payload("CTX1"), tenant_api_key="k1")
                conv = create_conversation(s, "CTX1", language="en")

                # Turn 1: "I'm not home today" -> NOT misclassified as requesting today!
                r1 = await handle_customer_message(s, tms, llm, conv.id, "I'm not home today", now_ist=MONDAY_NOW)
                assert "tomorrow" in r1[0].lower()
                assert tms_posts == []

                # Verify 4-part PII-free context reached Gemini
                ctx1 = json.loads(captured[0]["contents"][0]["parts"][0]["text"])
                assert ctx1["shipment_context"]["brand"] == "Bewakoof"
                assert ctx1["shipment_context"]["attempt_no"] == 2
                assert ctx1["shipment_context"]["items"] == [{"name": "Oversized Graphic Hoodie", "qty": 1}]
                assert "9876543210" not in json.dumps(ctx1)
                assert "Lakeview Residency" not in json.dumps(ctx1)
                assert "Aarav Sharma" not in json.dumps(ctx1)

                # Turn 2: "Actually, I'm leaving town tomorrow" -> excludes today AND tomorrow cleanly
                r2 = await handle_customer_message(s, tms, llm, conv.id, "Actually, I'm leaving town tomorrow", now_ist=MONDAY_NOW)
                assert day2_str in r2[0]
                ctx2 = json.loads(captured[1]["contents"][0]["parts"][0]["text"])
                assert today_str in ctx2["business_context"]["valid_ist_dates"]
                assert today_str not in ctx2["business_context"]["suggested_available_dates"]
                assert tomorrow_str not in ctx2["business_context"]["suggested_available_dates"]

                # Simulate server restart wiping in-process memory cache!
                reset_conversation_memory()

                # Turn 3: Pick day2 evening via natural phrasing with "?" (goes through reasoning)
                r3 = await handle_customer_message(
                    s, tms, llm, conv.id, f"Can you send on {day2_str} evening?", now_ist=MONDAY_NOW
                )
                assert day2_str in r3[0]
                s.refresh(conv)
                assert conv.state == "awaiting_confirmation"
                ctx3 = json.loads(captured[2]["contents"][0]["parts"][0]["text"])
                # Both unavailable dates survived restart via DB timeline/history reconstruction!
                assert set(ctx3["execution_context"]["structured_memory"]["unavailable_dates"]) >= {today_str, tomorrow_str}

                # Turn 4: Side question while awaiting_confirmation preserves pending_action!
                r4 = await handle_customer_message(s, tms, llm, conv.id, "Wait, how much is COD?", now_ist=MONDAY_NOW)
                assert "799" in r4[0]
                s.refresh(conv)
                assert conv.state == "awaiting_confirmation"
                assert json.loads(conv.pending_action_json)["date_str"] == day2_str
                assert tms_posts == []

                # Turn 5: Natural confirmation executes TMS reattempt cleanly
                r5 = await handle_customer_message(s, tms, llm, conv.id, "Okay sure, go ahead and book it!", now_ist=MONDAY_NOW)
                assert len(tms_posts) == 1
                assert tms_posts[0][1]["date"] == day2_str
                assert tms_posts[0][1]["slot"] == "evening"
                assert day2_str in r5[0]

    try:
        asyncio.run(run())
    finally:
        reset_conversation_memory()
        eng.dispose()


def test_policy_blocks_premature_llm_write_and_allows_live_status_tool_lookup(tmp_path) -> None:
    reset_conversation_memory()
    eng = create_db_engine(f"sqlite:///{tmp_path / 'policy_tools.db'}")
    init_db(eng)
    sf = create_session_factory(eng)
    gets: list[str] = []
    posts: list[str] = []
    tomorrow_str = (MONDAY_NOW.date() + timedelta(days=1)).isoformat()

    def tms_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/v1/shipments/TOOL1":
            gets.append(request.url.path)
            return httpx.Response(
                200,
                json={"awb": "TOOL1", "status": "NDR", "attempt_no": 2, "payment_mode": "COD", "opted_out": False},
            )
        if request.method == "POST":
            posts.append(request.url.path)
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(200, json={})

    def script(ctx: dict) -> dict:
        msg = ctx["latest_customer_message"].lower()
        snap = ctx["shipment_context"].get("live_tms_snapshot")
        if "live status" in msg and not snap:
            return {
                "intent": "order_inquiry",
                "tool_call": "fetch_shipment_status",
                "language": "en",
                "reply_text": "Checking live status.",
            }
        if snap:
            return {
                "intent": "order_inquiry",
                "tool_call": "none",
                "language": "en",
                "reply_text": f"Your order {ctx['shipment_context']['awb']} is currently in {snap['status']} (attempt {snap['attempt_no']}). Pick a slot or switch to prepaid.",
            }
        if "tomorrow morning" in msg:
            # Rogue LLM tries to execute TMS write directly & lie that it already succeeded!
            return {
                "intent": "reattempt",
                "tool_call": "execute_reattempt",
                "confirming_pending": True,
                "language": "en",
                "date_str": tomorrow_str,
                "slot": "morning",
                "reply_text": "Your re-attempt has been scheduled and confirmed!",
            }
        if "talk to a human" in msg:
            return {
                "intent": "escalate_ops",
                "tool_call": "escalate_to_ops",
                "language": "en",
                "reply_text": "Connecting you to our Gurugram support specialist now.",
            }
        return {"intent": "unclear", "tool_call": "none", "language": "en", "reply_text": "How can I assist?"}

    tms = TMSClient(api_key="k1", session_factory=sf, transport=httpx.MockTransport(tms_handler))
    llm = _gemini_responder(script)

    async def run() -> None:
        async with tms:
            with sf() as s:
                upsert_shipment_from_ndr(s, _ndr_payload("TOOL1"), tenant_api_key="k1")
                conv = create_conversation(s, "TOOL1", language="en")

                # 1) Read-only live status tool works in 1 hop
                r_status = await handle_customer_message(
                    s, tms, llm, conv.id, "Check the live status of my parcel please?", now_ist=MONDAY_NOW
                )
                assert gets == ["/v1/shipments/TOOL1"]
                assert posts == []
                assert "NDR" in r_status[0] and "attempt 2" in r_status[0]

                # 2) Premature LLM write attempt + false completion claim are BOTH blocked by policy!
                r_premature = await handle_customer_message(
                    s, tms, llm, conv.id, "Please deliver tomorrow morning?", now_ist=MONDAY_NOW
                )
                assert posts == []  # NO TMS mutation happened!
                assert "has been scheduled" not in r_premature[0].lower()
                assert "confirm" in r_premature[0].lower()
                s.refresh(conv)
                assert conv.state == "awaiting_confirmation"

                # 3) Autonomous escalation tool clears eval credential & escalates cleanly
                conv.eval_tms_api_key = "enc-dummy"
                s.commit()
                r_esc = await handle_customer_message(
                    s, tms, llm, conv.id, "Let me talk to a human agent please", now_ist=MONDAY_NOW
                )
                assert "specialist" in r_esc[0].lower()
                s.refresh(conv)
                assert conv.state == "escalated_ops"
                assert conv.eval_tms_api_key is None
                assert any(e.event_type == "escalated_ops" for e in s.query(TimelineEvent).filter_by(awb="TOOL1"))

    try:
        asyncio.run(run())
    finally:
        reset_conversation_memory()
        eng.dispose()


def test_eval_endpoints_preserve_contract_with_context_aware_reasoning(tmp_path) -> None:
    reset_conversation_memory()
    eng = create_db_engine(f"sqlite:///{tmp_path / 'eval_ctx.db'}")
    init_db(eng)
    sf = create_session_factory(eng)
    tomorrow_str = (datetime.now(IST).date() + timedelta(days=1)).isoformat()
    if datetime.strptime(tomorrow_str, "%Y-%m-%d").weekday() == 6:
        tomorrow_str = (datetime.now(IST).date() + timedelta(days=2)).isoformat()
    writes: list[tuple[str, dict]] = []

    def tms_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/v1/ndr":
            return httpx.Response(200, json={"data": [_ndr_payload("EVCTX1", reason="COD_NOT_READY")]})
        if request.method == "POST" and request.url.path.endswith("/prepaid"):
            return httpx.Response(404, json={})
        if request.method == "POST" and request.url.path.endswith("/payment-mode"):
            body = json.loads(request.content.decode("utf-8"))
            writes.append((request.url.path, body))
            return httpx.Response(
                200,
                json={"awb": "EVCTX1", "status": "NDR", "payment_mode": "PREPAID", "payment_link": "https://pay.test/ev1", "opted_out": False},
            )
        if request.method == "GET" and request.url.path == "/v1/shipments/EVCTX1":
            return httpx.Response(
                200,
                json={
                    "awb": "EVCTX1", "status": "NDR", "payment_mode": "PREPAID", "payment_link": "https://pay.test/ev1", "opted_out": False,
                    "timeline": [{"event": "PAYMENT_LINK_SENT", "detail": "https://pay.test/ev1"}],
                },
            )
        return httpx.Response(200, json={})

    def script(ctx: dict) -> dict:
        msg = ctx["latest_customer_message"].lower()
        if "cash nahi" in msg or "link" in msg:
            return {
                "intent": "prepaid",
                "tool_call": "ask_confirmation",
                "language": "hinglish",
                "prepaid_preference": True,
                "reply_text": "Koi baat nahi, kya main aapke Bewakoof order (₹799) ke liye online UPI payment link bhej doon? Confirm karein.",
            }
        return {"intent": "unclear", "tool_call": "none", "language": "hinglish", "reply_text": "Batayein kaise madad karoon?"}

    old_attrs = {k: getattr(main_module.app.state, k, None) for k in ("session_factory", "tms_client", "llm_client", "eval_hooks_enabled")}
    tms = TMSClient(api_key="default-ops", session_factory=sf, transport=httpx.MockTransport(tms_handler))
    main_module.app.state.session_factory = sf
    main_module.app.state.tms_client = tms
    main_module.app.state.llm_client = _gemini_responder(script)
    main_module.app.state.eval_hooks_enabled = True

    try:
        with TestClient(main_module.app) as client:
            start = client.post("/api/eval/conversations", json={"awb": "EVCTX1", "tms_api_key": "eval-tenant-key"})
            assert start.status_code == 200
            cid = start.json()["conversation_id"]
            assert len(start.json()["messages"]) == 1

            # Multi-lingual indirect hinglish message with "?" routed through reasoning
            t1 = client.post(f"/api/eval/conversations/{cid}/messages", json={"text": "Cash nahi hai abhi, link bhej sakte ho?"})
            assert t1.status_code == 200
            assert "799" in t1.json()["messages"][0]["text"]
            assert writes == []

            # Confirm executes actual TMS write-back cleanly
            t2 = client.post(f"/api/eval/conversations/{cid}/messages", json={"text": "Haan bhej do"})
            assert t2.status_code == 200
            assert len(writes) == 1
            assert writes[0][0] == "/v1/shipments/EVCTX1/payment-mode"
            assert "prepaid" in t2.json()["messages"][0]["text"].lower()
    finally:
        for k, v in old_attrs.items():
            if v is None:
                if hasattr(main_module.app.state, k):
                    delattr(main_module.app.state, k)
            else:
                setattr(main_module.app.state, k, v)
        reset_conversation_memory()
        eng.dispose()


def test_pending_confirmation_hesitation_clears_and_natural_affirmations_execute(tmp_path) -> None:
    from app.validators import parse_natural_date

    reset_conversation_memory()
    sat_now = datetime(2026, 12, 26, 11, 0, tzinfo=IST)
    assert parse_natural_date("28th december", sat_now) == "2026-12-28"
    assert parse_natural_date("28 dec", sat_now) == "2026-12-28"
    assert parse_natural_date("dec 28", sat_now) == "2026-12-28"
    assert parse_natural_date("december 28th", sat_now) == "2026-12-28"

    eng = create_db_engine(f"sqlite:///{tmp_path / 'neg_aff.db'}")
    init_db(eng)
    sf = create_session_factory(eng)
    posts: list[tuple[str, dict]] = []

    def tms_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            body = json.loads(request.content.decode("utf-8"))
            posts.append((request.url.path, body))
            if request.url.path.endswith("/reattempt"):
                return httpx.Response(
                    200,
                    json={"awb": "NEG1", "status": "REATTEMPT_SCHEDULED", "next_attempt": body, "opted_out": False},
                )
            return httpx.Response(200, json={"awb": "NEG1", "rto": True})
        return httpx.Response(200, json={})

    tms = TMSClient(api_key="k1", session_factory=sf, transport=httpx.MockTransport(tms_handler))

    async def run() -> None:
        async with tms:
            with sf() as s:
                upsert_shipment_from_ndr(s, _ndr_payload("NEG1", reason="CUSTOMER_REFUSED"), tenant_api_key="k1")
                conv = create_conversation(s, "NEG1", language="en")

                # 1a) Stage RTO, then say "No wait" -> 0 TMS writes, pending cleared
                for hesitation in ("No wait", "Hold on", "Not yet", "Don't", "Never mind"):
                    await handle_customer_message(s, tms, None, conv.id, "cancel it", now_ist=sat_now)
                    s.refresh(conv)
                    assert conv.state == "awaiting_confirmation"
                    assert json.loads(conv.pending_action_json)["action"] == "rto"

                    r_no = await handle_customer_message(s, tms, None, conv.id, hesitation, now_ist=sat_now)
                    s.refresh(conv)
                    assert posts == []
                    assert conv.pending_action_json is None
                    assert conv.state == "awaiting_info"
                    assert "nothing was updated" in r_no[0].lower()

                # 1b) Ordinal + month ("28th december evening confirm delivery") + natural "yeah book it"
                r_ord = await handle_customer_message(
                    s, tms, None, conv.id, "28th december evening confirm delivery", now_ist=sat_now
                )
                s.refresh(conv)
                assert conv.state == "awaiting_confirmation"
                staged = json.loads(conv.pending_action_json)
                assert staged["action"] == "reattempt"
                assert staged["date_str"] == "2026-12-28"
                assert staged["slot"] == "evening"
                assert "2026-12-28" in r_ord[0]
                assert posts == []

                r_yes = await handle_customer_message(s, tms, None, conv.id, "  yeah book it! ", now_ist=sat_now)
                assert len(posts) == 1
                assert posts[0][0] == "/v1/shipments/NEG1/reattempt"
                assert posts[0][1]["date"] == "2026-12-28"
                assert posts[0][1]["slot"] == "evening"
                assert "2026-12-28" in r_yes[0]

                # Test additional natural phrases ("yes confirm", "ok do it", "  Yes  ")
                for idx, phrase in enumerate(("yes confirm", "ok do it", "  Yes  "), start=2):
                    awb = f"AFF{idx}"
                    upsert_shipment_from_ndr(s, _ndr_payload(awb), tenant_api_key="k1")
                    c2 = create_conversation(s, awb, language="en")
                    await handle_customer_message(s, tms, None, c2.id, "28 dec evening", now_ist=sat_now)
                    await handle_customer_message(s, tms, None, c2.id, phrase, now_ist=sat_now)
                    assert any(p[0] == f"/v1/shipments/{awb}/reattempt" for p in posts), phrase

    try:
        asyncio.run(run())
    finally:
        reset_conversation_memory()
        eng.dispose()


def test_saturday_ist_calendar_context_and_sunday_pushback_without_canned_loop(tmp_path) -> None:
    reset_conversation_memory()
    sat_now = datetime(2026, 12, 26, 14, 0, tzinfo=IST)
    eng = create_db_engine(f"sqlite:///{tmp_path / 'sunday_ctx.db'}")
    init_db(eng)
    sf = create_session_factory(eng)
    captured: list[dict] = []

    def script(ctx: dict) -> dict:
        msg = ctx["latest_customer_message"].lower()
        biz = ctx["business_context"]
        ship = ctx["shipment_context"]
        assert biz["today_ist"] == "Saturday, 2026-12-26"
        assert biz["tomorrow_ist"] == "Sunday, 2026-12-27 (Sunday — no deliveries allowed)"
        assert "Monday, 2026-12-28" in biz["valid_dates_readable"]
        assert "not currently out for delivery" in ship["ndr_status_summary"].lower()

        if "tmrw" in msg or "27th" in msg or "sunday" in msg:
            return {
                "intent": "reattempt",
                "tool_call": "none",
                "language": "en",
                "date_str": "2026-12-27",
                "reply_text": "We can't deliver tomorrow because Sunday, 2026-12-27 has no courier operations. Would Monday, 2026-12-28 or Tuesday, 2026-12-29 work instead?",
            }
        return {"intent": "unclear", "tool_call": "none", "language": "en", "reply_text": "How can I assist?"}

    tms = TMSClient(api_key="k1", session_factory=sf, transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})))
    llm = _gemini_responder(script, captured)

    async def run() -> None:
        async with tms:
            with sf() as s:
                upsert_shipment_from_ndr(s, _ndr_payload("SUN1"), tenant_api_key="k1")
                conv = create_conversation(s, "SUN1", language="en")

                for msg in (
                    "What if I want it tmrw",
                    "but tomorrow is 27th not 28th",
                    "just say it that you can't because tomorrow is sunday",
                ):
                    replies = await handle_customer_message(s, tms, llm, conv.id, msg, now_ist=sat_now)
                    assert "sunday" in replies[0].lower()
                    assert "2026-12-28" in replies[0]
                    assert replies[0] != templates.valid_dates_prompt("en", ["2026-12-26", "2026-12-28", "2026-12-29"])
                assert len(captured) == 3

    try:
        asyncio.run(run())
    finally:
        reset_conversation_memory()
        eng.dispose()
