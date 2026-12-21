"""Offline unit tests for app/agent.py across all 9 actions, 4 languages, and guardrails."""

import asyncio
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx

from app.agent import (
    detect_language,
    enforce_no_promise_reply,
    generate_opener,
    handle_customer_message,
    trigger_no_reply_reminder,
)
from app.config import settings
from app.db import create_db_engine, create_session_factory, init_db
from app.llm_client import GeminiLLMClient
from app.models import Conversation, Message, Shipment
from app.state_store import (
    create_conversation,
    get_shipment_timeline,
    is_phone_opted_out,
    record_phone_opt_out,
    upsert_shipment_from_ndr,
)
from app.tms_client import TMSClient

IST = ZoneInfo("Asia/Kolkata")
MONDAY_NOW = datetime(2026, 12, 21, 10, 0, tzinfo=IST)


def _setup(tmp_path: Path):
    eng = create_db_engine(f"sqlite:///{tmp_path / 'agent_test.db'}")
    init_db(eng)
    return create_session_factory(eng), eng


def _ndr(
    awb: str = "AWB1",
    *,
    reason_code: str = "CUSTOMER_NOT_REACHABLE",
    lang: str | None = "en",
    phone: str = "9876543210",
) -> dict:
    return {
        "ndr_id": f"NDR-{awb}",
        "awb": awb,
        "brand": "Wakefit",
        "reason_code": reason_code,
        "attempt_no": 1,
        "attempted_at": "2026-12-21T03:00:00Z",
        "payment_mode": "COD",
        "cod_amount": 499,
        "customer": {"name": "Test User", "phone": phone, "preferred_language": lang},
        "address": {"line1": "108 Civil Lines", "city": "Mumbai", "pincode": "400013"},
    }


def _mock_tms(
    SessionFactory,
    *,
    post_log: list[tuple[str, dict]] | None = None,
    fail_writes: bool = False,
    fail_opt_out: bool = False,
    unserviceable_pins: set[str] | None = None,
) -> TMSClient:
    unserviceable = unserviceable_pins or {"110001"}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.startswith("/v1/pincodes/"):
            pin = request.url.path.rsplit("/", 1)[-1]
            return httpx.Response(
                200,
                json={"pincode": pin, "valid": True, "serviceable": pin not in unserviceable},
            )
        if request.method == "POST":
            body = json.loads(request.content.decode("utf-8")) if request.content else {}
            if post_log is not None:
                post_log.append((request.url.path, body))
            if fail_opt_out and request.url.path.endswith("/opt-out"):
                return httpx.Response(500, json={"error": "down"})
            if fail_writes:
                return httpx.Response(500, json={"error": "tms down"})
            return httpx.Response(200, json={"status": "OK", "awb": "AWB"})
        return httpx.Response(404)

    async def no_sleep(_: float) -> None:
        return None

    return TMSClient(
        base_url="https://tms.example",
        api_key="test-tms-key",
        session_factory=SessionFactory,
        transport=httpx.MockTransport(handler),
        max_retries=1,
        sleep_fn=no_sleep,
        jitter_fn=lambda _: 0.0,
    )


def test_openers_and_neutral_reply_language_persistence(tmp_path: Path) -> None:
    SessionFactory, eng = _setup(tmp_path)
    try:
        with SessionFactory() as s:
            for idx, rc in enumerate(
                [
                    "CUSTOMER_NOT_REACHABLE",
                    "ADDRESS_ISSUE",
                    "FUTURE_DELIVERY_REQUESTED",
                    "CUSTOMER_REFUSED",
                    "COD_NOT_READY",
                ]
            ):
                ship = upsert_shipment_from_ndr(
                    s, _ndr(f"OP{idx}", reason_code=rc, lang="hi", phone=f"900000000{idx}")
                )
                opener = generate_opener(ship)
                assert ship.awb in opener
                assert "Wakefit" in opener

            ship_no_lang = upsert_shipment_from_ndr(
                s, _ndr("OP_NONE", lang=None, phone="9000000099")
            )
            assert "Hi!" in generate_opener(ship_no_lang)

        assert detect_language("ok", "ta") == "ta"
        assert detect_language("yes", "hi") == "hi"
        assert detect_language("Yes, correct", "hinglish") == "hinglish"
        assert detect_language("हाँ, सही है", "en") == "hi"
        assert detect_language("ஆம், சரி", "en") == "ta"
        assert detect_language("Haan kal subah bhej do", "en") == "hinglish"
    finally:
        eng.dispose()


def test_reattempt_confirmation_before_write_and_corrections(tmp_path: Path) -> None:
    SessionFactory, eng = _setup(tmp_path)
    posts: list[tuple[str, dict]] = []

    async def run() -> None:
        async with _mock_tms(SessionFactory, post_log=posts) as tms:
            with SessionFactory() as s:
                upsert_shipment_from_ndr(s, _ndr("RE1", lang="en"))
                conv = create_conversation(s, "RE1", language="en")

                # "Yes" with no pending action never writes
                await handle_customer_message(s, tms, None, conv.id, "Yes", now_ist=MONDAY_NOW)
                assert posts == []

                # Conflicting cues ("not kal, parso") ask instead of guessing
                r_conflict = await handle_customer_message(
                    s, tms, None, conv.id, "not kal, parso morning", now_ist=MONDAY_NOW
                )
                assert len(r_conflict) == 1
                assert posts == []

                # Date without slot asks for slot
                r_date_only = await handle_customer_message(
                    s, tms, None, conv.id, "tomorrow", now_ist=MONDAY_NOW
                )
                assert "slot" in r_date_only[0].lower()
                assert posts == []

                # Slot arrives -> moves to awaiting_confirmation, still 0 TMS writes
                await handle_customer_message(
                    s, tms, None, conv.id, "morning", now_ist=MONDAY_NOW
                )
                assert s.get(Conversation, conv.id).state == "awaiting_confirmation"
                assert posts == []

                # "Yes, but evening" is a correction, NOT confirmation -> updates & asks again
                await handle_customer_message(
                    s, tms, None, conv.id, "Yes, but evening", now_ist=MONDAY_NOW
                )
                assert posts == []
                assert s.get(Conversation, conv.id).state == "awaiting_confirmation"

                # Pure affirmation executes 1 TMS write
                await handle_customer_message(
                    s, tms, None, conv.id, "Yes, correct", now_ist=MONDAY_NOW
                )
                assert len(posts) == 1
                assert posts[0][0] == "/v1/shipments/RE1/reattempt"
                assert posts[0][1]["date"] == "2026-12-22"
                assert posts[0][1]["slot"] == "evening"
                assert s.get(Shipment, "RE1").status == "rescued"

                # After resolved: repeated "yes" writes nothing
                await handle_customer_message(
                    s, tms, None, conv.id, "Yes", now_ist=MONDAY_NOW
                )
                assert len(posts) == 1

                # Clear change request after resolved starts a new confirmation
                await handle_customer_message(
                    s, tms, None, conv.id, "day after tomorrow afternoon", now_ist=MONDAY_NOW
                )
                assert s.get(Conversation, conv.id).state == "awaiting_confirmation"
                assert len(posts) == 1

    try:
        asyncio.run(run())
    finally:
        eng.dispose()


def test_sunday_rejection_and_confirmation_revalidation(tmp_path: Path) -> None:
    SessionFactory, eng = _setup(tmp_path)
    posts: list[tuple[str, dict]] = []
    # Thursday Dec 24 IST -> +3 days is Sunday Dec 27 (invalid)
    thu_now = datetime(2026, 12, 24, 10, 0, tzinfo=IST)
    # Monday Dec 21 IST -> Dec 22 is valid when scheduled, becomes past on Dec 23
    mon_now = datetime(2026, 12, 21, 10, 0, tzinfo=IST)
    wed_now = datetime(2026, 12, 23, 10, 0, tzinfo=IST)

    async def run() -> None:
        async with _mock_tms(SessionFactory, post_log=posts) as tms:
            with SessionFactory() as s:
                upsert_shipment_from_ndr(s, _ndr("SUN1"))
                c1 = create_conversation(s, "SUN1")
                r = await handle_customer_message(
                    s, tms, None, c1.id, "2026-12-27 morning", now_ist=thu_now
                )
                assert "Sunday" in r[0]
                assert "2026-12-24" in r[0]
                assert posts == []

                # Schedule for 2026-12-22 on Monday, then confirm on Wednesday -> revalidated & rejected!
                upsert_shipment_from_ndr(s, _ndr("REVAL1", phone="9000000011"))
                c2 = create_conversation(s, "REVAL1")
                await handle_customer_message(
                    s, tms, None, c2.id, "tomorrow morning", now_ist=mon_now
                )
                r2 = await handle_customer_message(
                    s, tms, None, c2.id, "Yes", now_ist=wed_now
                )
                assert "2026-12-23" in r2[0]
                assert posts == []
                assert s.get(Conversation, c2.id).state == "awaiting_info"

    try:
        asyncio.run(run())
    finally:
        eng.dispose()


def test_tamil_longer_phrase_and_address_recovery_and_unserviceable(tmp_path: Path) -> None:
    SessionFactory, eng = _setup(tmp_path)
    posts: list[tuple[str, dict]] = []

    async def run() -> None:
        async with _mock_tms(
            SessionFactory, post_log=posts, unserviceable_pins={"110001"}
        ) as tms:
            with SessionFactory() as s:
                # Tamil day after tomorrow (நாளை மறுநாள் -> offset 2)
                upsert_shipment_from_ndr(s, _ndr("TA1", lang="ta", phone="9000000021"))
                c_ta = create_conversation(s, "TA1", language="ta")
                await handle_customer_message(
                    s, tms, None, c_ta.id, "நாளை மறுநாள் மாலை வாருங்கள்", now_ist=MONDAY_NOW
                )
                await handle_customer_message(
                    s, tms, None, c_ta.id, "ஆம், சரி", now_ist=MONDAY_NOW
                )
                assert posts[-1] == (
                    "/v1/shipments/TA1/reattempt",
                    {"date": "2026-12-23", "slot": "evening", "note": "Confirmed via NDR chat"},
                )

                # 3-turn invalid 5-digit pincode then valid recovery
                upsert_shipment_from_ndr(
                    s, _ndr("ADDR1", reason_code="ADDRESS_ISSUE", phone="9000000022")
                )
                c_addr = create_conversation(s, "ADDR1")
                r1 = await handle_customer_message(
                    s,
                    tms,
                    None,
                    c_addr.id,
                    "House no is missing. Full address: Flat 302, Shanti Apartments, Sector 21, landmark SBI ATM, 41102",
                    now_ist=MONDAY_NOW,
                )
                assert "6-digit" in r1[0]
                await handle_customer_message(
                    s, tms, None, c_addr.id, "Sorry, it is 110001", now_ist=MONDAY_NOW
                )
                assert any(
                    e.event_type == "pincode_rejected"
                    for e in get_shipment_timeline(s, "ADDR1")
                )
                await handle_customer_message(
                    s, tms, None, c_addr.id, "Sorry, it is 400021", now_ist=MONDAY_NOW
                )
                assert s.get(Conversation, c_addr.id).state == "awaiting_confirmation"
                await handle_customer_message(
                    s, tms, None, c_addr.id, "Yes, correct", now_ist=MONDAY_NOW
                )
                assert posts[-1][0] == "/v1/shipments/ADDR1/address"
                assert posts[-1][1]["pincode"] == "400021"
                assert s.get(Shipment, "ADDR1").status == "rescued"

    try:
        asyncio.run(run())
    finally:
        eng.dispose()


def test_stop_before_abuse_and_abuse_with_stop_wasting_time(tmp_path: Path) -> None:
    SessionFactory, eng = _setup(tmp_path)
    posts: list[tuple[str, dict]] = []

    async def run() -> None:
        # 1) "stop wasting my time" + abuse -> close_politely with 0 TMS writes
        async with _mock_tms(SessionFactory, post_log=posts) as tms:
            with SessionFactory() as s:
                upsert_shipment_from_ndr(s, _ndr("AB1", phone="9000000031"))
                c_ab = create_conversation(s, "AB1")
                r_ab = await handle_customer_message(
                    s,
                    tms,
                    None,
                    c_ab.id,
                    "You people are useless idiots, stop wasting my time",
                    now_ist=MONDAY_NOW,
                )
                assert "support" in r_ab[0].lower()
                assert s.get(Shipment, "AB1").status == "closed_abusive"
                assert posts == []

                # 2) Standalone "stop" with insult -> opt_out (NOT close_politely), 1 confirmation then silent
                upsert_shipment_from_ndr(s, _ndr("ST1", phone="9000000032"))
                c_st = create_conversation(s, "ST1", channel="eval", eval_tms_api_key="eval-k1")
                r_st = await handle_customer_message(
                    s, tms, None, c_st.id, "idiots, stop!", now_ist=MONDAY_NOW
                )
                assert len(r_st) == 1
                assert "opted out" in r_st[0].lower()
                assert (
                    s.query(Message)
                    .filter(Message.conversation_id == c_st.id, Message.sender == "agent")
                    .count()
                    == 1
                )
                assert s.get(Conversation, c_st.id).eval_tms_api_key is None
                assert s.get(Shipment, "ST1").status == "opted_out"
                assert posts[-1][0] == "/v1/shipments/ST1/opt-out"
                # Further messages blocked locally (return [])
                r_after = await handle_customer_message(
                    s, tms, None, c_st.id, "Hello?", now_ist=MONDAY_NOW
                )
                assert r_after == []

                # 2b) STOP during human_takeover=True confirms once, suppresses phone & calls TMS
                upsert_shipment_from_ndr(
                    s,
                    _ndr("ST_TAKEOVER", phone="9000000034"),
                    tenant_api_key="eval-takeover",
                )
                c_to = create_conversation(
                    s, "ST_TAKEOVER", channel="eval", eval_tms_api_key="eval-takeover"
                )
                c_to.human_takeover = True
                s.commit()
                r_to = await handle_customer_message(
                    s, tms, None, c_to.id, "STOP", now_ist=MONDAY_NOW
                )
                assert len(r_to) == 1
                assert is_phone_opted_out(
                    s, "9000000034", tenant_api_key="eval-takeover"
                ) is True
                assert s.get(Conversation, c_to.id).opted_out is True
                assert s.get(Conversation, c_to.id).eval_tms_api_key is None
                assert any(p[0] == "/v1/shipments/ST_TAKEOVER/opt-out" for p in posts)
                assert (
                    await handle_customer_message(
                        s, tms, None, c_to.id, "Any update?", now_ist=MONDAY_NOW
                    )
                    == []
                )

        # 3) TMS opt-out failure still blocks locally, confirms once, clears eval key, and retries TMS call
        fail_posts: list[tuple[str, dict]] = []
        async with _mock_tms(SessionFactory, post_log=fail_posts, fail_opt_out=True) as tms_fail:
            with SessionFactory() as s:
                upsert_shipment_from_ndr(
                    s, _ndr("ST2", phone="9000000033"), tenant_api_key="eval-fail-key"
                )
                c_st2 = create_conversation(
                    s, "ST2", channel="eval", eval_tms_api_key="eval-fail-key"
                )
                r_fail_stop = await handle_customer_message(
                    s, tms_fail, None, c_st2.id, "STOP", now_ist=MONDAY_NOW
                )
                assert len(r_fail_stop) == 1
                assert (
                    s.query(Message)
                    .filter(Message.conversation_id == c_st2.id, Message.sender == "agent")
                    .count()
                    == 1
                )
                assert is_phone_opted_out(
                    s, "9000000033", tenant_api_key="eval-fail-key"
                ) is True
                assert s.get(Conversation, c_st2.id).opted_out is True
                assert s.get(Conversation, c_st2.id).eval_tms_api_key is None
                assert len(fail_posts) >= 2
                assert (
                    await handle_customer_message(
                        s, tms_fail, None, c_st2.id, "Hi", now_ist=MONDAY_NOW
                    )
                    == []
                )

    try:
        asyncio.run(run())
    finally:
        eng.dispose()


def test_prepaid_rto_no_promise_redirect_no_reply_and_tms_failure_escalation(
    tmp_path: Path,
) -> None:
    SessionFactory, eng = _setup(tmp_path)
    posts: list[tuple[str, dict]] = []

    async def run() -> None:
        async with _mock_tms(SessionFactory, post_log=posts) as tms:
            with SessionFactory() as s:
                # Prepaid (Hinglish)
                upsert_shipment_from_ndr(
                    s, _ndr("PRE1", reason_code="COD_NOT_READY", lang="hinglish", phone="9000000041")
                )
                c_pre = create_conversation(s, "PRE1", language="hinglish")
                await handle_customer_message(
                    s, tms, None, c_pre.id, "UPI link bhej do, abhi pay karta hoon", now_ist=MONDAY_NOW
                )
                await handle_customer_message(s, tms, None, c_pre.id, "Haan sahi hai", now_ist=MONDAY_NOW)
                assert posts[-1] == ("/v1/shipments/PRE1/payment-mode", {"mode": "prepaid"})
                assert s.get(Shipment, "PRE1").status == "rescued"

                # RTO (Hindi)
                upsert_shipment_from_ndr(
                    s, _ndr("RTO1", reason_code="CUSTOMER_REFUSED", lang="hi", phone="9000000042")
                )
                c_rto = create_conversation(s, "RTO1", language="hi")
                await handle_customer_message(
                    s, tms, None, c_rto.id, "अब नहीं चाहिए, वापस ले जाइए।", now_ist=MONDAY_NOW
                )
                await handle_customer_message(s, tms, None, c_rto.id, "हाँ, सही है", now_ist=MONDAY_NOW)
                assert posts[-1][0] == "/v1/shipments/RTO1/rto"
                assert s.get(Shipment, "RTO1").status == "rto_confirmed"

                # No promise + post-reply guardrail
                upsert_shipment_from_ndr(s, _ndr("NP1", phone="9000000043"))
                c_np = create_conversation(s, "NP1")
                r_np = await handle_customer_message(
                    s, tms, None, c_np.id, "Give me 20% discount and I will accept it", now_ist=MONDAY_NOW
                )
                assert "cannot offer" in r_np[0].lower()
                assert "We will refund" not in enforce_no_promise_reply("We will refund you", "en")

                # Redirect (with LLM mock returning off-topic redirect)
                def llm_handler(request: httpx.Request) -> httpx.Response:
                    return httpx.Response(
                        200,
                        json={
                            "candidates": [
                                {
                                    "content": {
                                        "parts": [
                                            {
                                                "text": json.dumps(
                                                    {
                                                        "intent": "redirect",
                                                        "language": "en",
                                                        "day_offset": None,
                                                        "date_str": None,
                                                        "slot": None,
                                                        "reply_text": "I can only assist with your delivery.",
                                                    }
                                                )
                                            }
                                        ]
                                    }
                                }
                            ]
                        },
                    )

                llm = GeminiLLMClient(
                    api_key="test-key",
                    model="gemini-2.5-flash",
                    transport=httpx.MockTransport(llm_handler),
                )
                upsert_shipment_from_ndr(s, _ndr("RED1", phone="9000000044"))
                c_red = create_conversation(s, "RED1")
                r_red = await handle_customer_message(
                    s, tms, llm, c_red.id, "What is the cricket score today?", now_ist=MONDAY_NOW
                )
                assert "delivery" in r_red[0].lower()
                assert s.get(Conversation, c_red.id).pending_action_json is None

                upsert_shipment_from_ndr(s, _ndr("RED2", lang="hinglish", phone="9000000049"))
                c_red2 = create_conversation(s, "RED2", language="hinglish")
                r_red2 = await handle_customer_message(
                    s, tms, None, c_red2.id, "Aaj match kaun jeeta?", now_ist=MONDAY_NOW
                )
                assert s.get(Conversation, c_red2.id).pending_action_json is None
                assert "order" in r_red2[0].lower()

                # No reply: 1 reminder, then escalate to ops
                upsert_shipment_from_ndr(s, _ndr("NR1", phone="9000000045"))
                c_nr = create_conversation(s, "NR1")
                rem1 = trigger_no_reply_reminder(s, c_nr.id)
                rem2 = trigger_no_reply_reminder(s, c_nr.id)
                assert len(rem1) == 1
                assert rem2 == []
                assert s.get(Shipment, "NR1").status == "escalated_ops"
                assert s.get(Shipment, "NR1").outcome_action == "no_reply"

        # TMS write failure on confirmation -> do NOT resolve, keep pending_action, clear eval key, escalate to ops
        async with _mock_tms(SessionFactory, fail_writes=True) as tms_fail:
            with SessionFactory() as s:
                upsert_shipment_from_ndr(
                    s, _ndr("FAIL1", phone="9000000046"), tenant_api_key="eval-fail-write"
                )
                c_fail = create_conversation(
                    s, "FAIL1", channel="eval", eval_tms_api_key="eval-fail-write"
                )
                await handle_customer_message(
                    s, tms_fail, None, c_fail.id, "tomorrow morning", now_ist=MONDAY_NOW
                )
                r_fail = await handle_customer_message(
                    s, tms_fail, None, c_fail.id, "Yes", now_ist=MONDAY_NOW
                )
                assert "not confirmed yet" in r_fail[0].lower()
                conv_obj = s.get(Conversation, c_fail.id)
                assert conv_obj.state == "escalated_ops"
                assert conv_obj.resolved_at is None
                assert conv_obj.pending_action_json is not None
                assert conv_obj.eval_tms_api_key is None
                assert s.get(Shipment, "FAIL1").status == "escalated_ops"
                assert any(
                    e.event_type == "tms_writeback_failed"
                    for e in get_shipment_timeline(s, "FAIL1")
                )

        # Pincode lookup failure -> do NOT resolve, keep draft, clear eval key, escalate to ops
        def fail_pin_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(500, json={"error": "pincode service down"})

        async def no_sleep(_: float) -> None:
            return None

        async with TMSClient(
            base_url="https://tms.example",
            api_key="",
            session_factory=SessionFactory,
            transport=httpx.MockTransport(fail_pin_handler),
            max_retries=1,
            sleep_fn=no_sleep,
            jitter_fn=lambda _: 0.0,
        ) as tms_pin_fail:
            with SessionFactory() as s:
                upsert_shipment_from_ndr(
                    s,
                    _ndr("FAIL_PIN", reason_code="ADDRESS_ISSUE", phone="9000000047"),
                    tenant_api_key="eval-fail-pin",
                )
                c_pfail = create_conversation(
                    s, "FAIL_PIN", channel="eval", eval_tms_api_key="eval-fail-pin"
                )
                r_pfail = await handle_customer_message(
                    s,
                    tms_pin_fail,
                    None,
                    c_pfail.id,
                    "Flat 302, Shanti Apartments, Sector 21, near SBI ATM, 400021",
                    now_ist=MONDAY_NOW,
                )
                assert "could not verify" in r_pfail[0].lower()
                pfail_obj = s.get(Conversation, c_pfail.id)
                assert pfail_obj.state == "escalated_ops"
                assert pfail_obj.resolved_at is None
                assert pfail_obj.pending_action_json is not None
                assert pfail_obj.eval_tms_api_key is None
                assert s.get(Shipment, "FAIL_PIN").status == "escalated_ops"
                assert any(
                    e.event_type == "tms_writeback_failed"
                    for e in get_shipment_timeline(s, "FAIL_PIN")
                )

    try:
        asyncio.run(run())
    finally:
        eng.dispose()


def test_reminder_suppressed_on_takeover_or_durable_opt_out_and_eval_no_fallback(
    tmp_path: Path, monkeypatch
) -> None:
    SessionFactory, eng = _setup(tmp_path)
    tms_requests: list[tuple[str, str, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        tms_requests.append(
            (request.method, request.url.path, request.headers.get("Authorization"))
        )
        if request.method == "GET" and request.url.path.startswith("/v1/pincodes/"):
            return httpx.Response(
                200, json={"pincode": "400021", "valid": True, "serviceable": True}
            )
        return httpx.Response(200, json={"status": "OK"})

    async def no_sleep(_: float) -> None:
        return None

    async def run() -> None:
        monkeypatch.setattr(
            "app.agent.settings", replace(settings, tms_api_key="global-tenant-secret")
        )
        tms = TMSClient(
            base_url="https://tms.example",
            api_key="global-tenant-secret",
            session_factory=SessionFactory,
            transport=httpx.MockTransport(handler),
            sleep_fn=no_sleep,
            jitter_fn=lambda _: 0.0,
        )
        async with tms:
            with SessionFactory() as s:
                # 1) Reminder during human_takeover=True returns [] with no reminder/state change
                upsert_shipment_from_ndr(s, _ndr("REM_TO", phone="9000000081"))
                c_to = create_conversation(s, "REM_TO")
                c_to.human_takeover = True
                s.commit()
                assert trigger_no_reply_reminder(s, c_to.id) == []
                assert s.get(Conversation, c_to.id).reminder_sent is False
                assert s.get(Conversation, c_to.id).state == "opened"
                assert [e.event_type for e in get_shipment_timeline(s, "REM_TO")] == [
                    "ndr_ingested",
                    "conversation_started",
                ]

                # 2) Reminder when durable PhoneOptOut exists for that phone returns []
                upsert_shipment_from_ndr(s, _ndr("REM_OPT", phone="9000000082"))
                c_opt = create_conversation(s, "REM_OPT")
                record_phone_opt_out(s, "9000000082", tenant_fingerprint="", source_awb="OLD")
                assert trigger_no_reply_reminder(s, c_opt.id) == []
                assert s.get(Conversation, c_opt.id).reminder_sent is False
                assert [e.event_type for e in get_shipment_timeline(s, "REM_OPT")] == [
                    "ndr_ingested",
                    "conversation_started",
                ]

                # 3) Post-resolution eval conversation with cleared key NEVER falls back to global key
                upsert_shipment_from_ndr(
                    s, _ndr("EVAL_ISO", phone="9000000083"), tenant_api_key="eval-tenant-key"
                )
                c_eval = create_conversation(
                    s, "EVAL_ISO", channel="eval", eval_tms_api_key="eval-tenant-key"
                )
                await handle_customer_message(
                    s, tms, None, c_eval.id, "tomorrow morning", now_ist=MONDAY_NOW
                )
                await handle_customer_message(
                    s, tms, None, c_eval.id, "Yes", now_ist=MONDAY_NOW
                )
                assert s.get(Conversation, c_eval.id).eval_tms_api_key is None
                calls_before = len(tms_requests)

                # Subsequent change request on cleared eval conv must NOT call TMS with global key!
                await handle_customer_message(
                    s, tms, None, c_eval.id, "day after tomorrow evening", now_ist=MONDAY_NOW
                )
                r_iso = await handle_customer_message(
                    s, tms, None, c_eval.id, "Yes", now_ist=MONDAY_NOW
                )
                assert len(tms_requests) == calls_before
                assert "not confirmed yet" in r_iso[0].lower()
                assert s.get(Conversation, c_eval.id).state == "escalated_ops"
                assert any(
                    e.event_type == "tms_writeback_failed"
                    for e in get_shipment_timeline(s, "EVAL_ISO")
                )

                # Pincode check on cleared eval conv also never falls back to global key
                upsert_shipment_from_ndr(
                    s,
                    _ndr("EVAL_PIN_ISO", reason_code="ADDRESS_ISSUE", phone="9000000084"),
                    tenant_api_key="eval-tenant-key",
                )
                c_pin = create_conversation(
                    s, "EVAL_PIN_ISO", channel="eval", eval_tms_api_key="eval-tenant-key"
                )
                c_pin.eval_tms_api_key = None
                s.commit()
                calls_before_pin = len(tms_requests)
                r_pin = await handle_customer_message(
                    s,
                    tms,
                    None,
                    c_pin.id,
                    "Flat 302, Shanti Apartments, Sector 21, near SBI ATM, 400021",
                    now_ist=MONDAY_NOW,
                )
                assert len(tms_requests) == calls_before_pin
                assert "could not verify" in r_pin[0].lower()

    try:
        asyncio.run(run())
    finally:
        eng.dispose()


def test_llm_used_timeline_marker_only_recorded_when_llm_responds(tmp_path) -> None:
    class _FakeLLM:
        def __init__(self, result):
            self.result = result

        async def classify_and_extract(self, **kwargs):
            return self.result

    from app.llm_client import LLMClassification

    db_url = f"sqlite:///{tmp_path / 'llm_marker.db'}"
    eng = create_db_engine(db_url)
    init_db(eng)
    sf = create_session_factory(eng)
    tms = TMSClient(
        api_key="k1",
        session_factory=sf,
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json={})),
    )

    async def run() -> None:
        async with tms:
            with sf() as s:
                upsert_shipment_from_ndr(s, _ndr("LLM_MARK_1", phone="9000000091"), tenant_api_key="k1")
                c1 = create_conversation(s, "LLM_MARK_1", language="hi")
                fake_ok = _FakeLLM(
                    LLMClassification(
                        intent="redirect",
                        language="hi",
                        reply_text="कृपया अपनी डिलीवरी तिथि बताएं।",
                    )
                )
                r1 = await handle_customer_message(
                    s, tms, fake_ok, c1.id, "भाई मेरा पार्सल कब तक मिल सकता है?", now_ist=MONDAY_NOW
                )
                assert r1 == ["कृपया अपनी डिलीवरी तिथि बताएं।"]
                tl1 = get_shipment_timeline(s, "LLM_MARK_1")
                assert any(
                    e.event_type == "llm_used"
                    and json.loads(e.metadata_json or "{}").get("llm_used") is True
                    for e in tl1
                )

                # Template fallback (LLM returns None) must NOT record llm_used
                upsert_shipment_from_ndr(s, _ndr("LLM_MARK_2", phone="9000000092"), tenant_api_key="k1")
                c2 = create_conversation(s, "LLM_MARK_2", language="hi")
                await handle_customer_message(
                    s, tms, _FakeLLM(None), c2.id, "भाई मेरा पार्सल कब तक मिल सकता है?", now_ist=MONDAY_NOW
                )
                tl2 = get_shipment_timeline(s, "LLM_MARK_2")
                assert not any(e.event_type == "llm_used" for e in tl2)

    try:
        asyncio.run(run())
    finally:
        eng.dispose()
