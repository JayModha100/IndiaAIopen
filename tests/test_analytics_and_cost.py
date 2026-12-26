"""Tests for G1 real token/cost tracking, pricing enforcement, SQL analytics, and eval harness."""

import asyncio
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from fastapi.testclient import TestClient
import httpx

from scripts.eval_harness import offline_write_ack
import pytest

import app.agent as agent_module
import app.config as config_module
from app.agent import handle_customer_message
from app.config import load_settings, require_llm_pricing, settings
from app.db import create_db_engine, create_session_factory, init_db
from app.llm_client import GeminiLLMClient, compute_cost_inr
from app.main import app
from app.models import Conversation, LlmFailureEvent, LlmUsageEvent, Shipment, TimelineEvent
from app.state_store import (
    add_message,
    append_timeline_event,
    close_conversation,
    create_conversation,
    get_ops_analytics,
    get_ops_metrics,
    upsert_shipment_from_ndr,
)
from app.tms_client import TMSClient
from scripts.eval_harness import (
    _predict_action_and_fields,
    load_jsonl_dataset,
    run_eval_harness,
    stratified_sample,
)


def _sample_ndr(
    awb: str,
    *,
    reason_code: str = "CUSTOMER_NOT_REACHABLE",
    language: str = "en",
    phone: str = "+919876540001",
    attempted_at: str = "2026-12-21T07:00:00Z",
) -> dict:
    return {
        "awb": awb,
        "ndr_id": f"ndr-{awb}",
        "brand": "Wakefit",
        "reason_code": reason_code,
        "attempt_no": 1,
        "attempted_at": attempted_at,
        "payment_mode": "COD",
        "cod_amount": 750,
        "customer": {
            "name": f"Cust {awb}",
            "phone": phone,
            "preferred_language": language,
        },
        "address": {
            "line1": "Flat 101, Rose Garden",
            "landmark": "Near Metro",
            "city": "Bengaluru",
            "pincode": "560038",
        },
    }


def test_pricing_has_no_defaults_and_fails_loudly_when_unset(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("app.config.load_dotenv", lambda *args, **kwargs: False)
    for var in (
        "LLM_API_KEY",
        "LLM_INPUT_COST_PER_1M_USD",
        "LLM_OUTPUT_COST_PER_1M_USD",
        "USD_TO_INR",
    ):
        monkeypatch.delenv(var, raising=False)

    # Without LLM_API_KEY, pricing fields stay None (no hidden model-tied defaults)
    loaded = load_settings()
    assert loaded.llm_input_cost_per_1m_usd is None
    assert loaded.llm_output_cost_per_1m_usd is None
    assert loaded.usd_to_inr is None

    with pytest.raises(ValueError, match="LLM_INPUT_COST_PER_1M_USD"):
        require_llm_pricing(loaded)

    with pytest.raises(ValueError, match="must all be provided"):
        compute_cost_inr(1000, 500, None, 1.50, 85.0)
    with pytest.raises(ValueError, match="must all be provided"):
        compute_cost_inr(1000, 500, 0.25, None, 85.0)
    with pytest.raises(ValueError, match="must all be provided"):
        compute_cost_inr(1000, 500, 0.25, 1.50, None)

    # Exact INR calculation for gemini-3.1-flash-lite rates (0.25 in / 1.50 out @ 85 INR/USD)
    cost = compute_cost_inr(2000, 1000, 0.25, 1.50, 85.0)
    expected = ((2000 / 1_000_000) * 0.25 + (1000 / 1_000_000) * 1.50) * 85.0
    assert cost == pytest.approx(expected, rel=1e-6)

    # Setting LLM_API_KEY without pricing env vars fails loudly in load_settings()
    monkeypatch.setenv("LLM_API_KEY", "live-secret-key")
    with pytest.raises(ValueError, match="USD_TO_INR"):
        load_settings()

    # Live GeminiLLMClient (no mock transport) fails loudly when pricing is unset
    monkeypatch.setattr(config_module, "settings", loaded)
    live_client = GeminiLLMClient(api_key="live-secret-key", model="gemini-3.1-flash-lite")
    with pytest.raises(ValueError, match="Missing required LLM pricing"):
        asyncio.run(
            live_client.classify_and_extract(
                redacted_text="hello there",
                history=[],
                reason_code="CUSTOMER_NOT_REACHABLE",
                brand="Wakefit",
                cod_amount=499,
                valid_dates=["2026-12-22"],
                language="en",
            )
        )


def test_usage_metadata_includes_thoughts_tokens_and_defaults_absent_metadata() -> None:
    def handler_with_thoughts(request: httpx.Request) -> httpx.Response:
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
                                            "reply_text": "How can I assist with your delivery?",
                                        }
                                    )
                                }
                            ]
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 400,
                    "candidatesTokenCount": 60,
                    "thoughtsTokenCount": 40,
                    "totalTokenCount": 500,
                },
            },
        )

    def handler_no_usage(request: httpx.Request) -> httpx.Response:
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
                                            "reply_text": "Please confirm your delivery.",
                                        }
                                    )
                                }
                            ]
                        }
                    }
                ]
            },
        )

    async def run() -> None:
        c1 = GeminiLLMClient(
            api_key="test-key",
            model="gemini-3.1-flash-lite",
            transport=httpx.MockTransport(handler_with_thoughts),
            input_cost_per_1m_usd=0.25,
            output_cost_per_1m_usd=1.50,
            usd_to_inr=85.0,
        )
        res1 = await c1.classify_and_extract(
            redacted_text="What is the score?",
            history=[],
            reason_code="CUSTOMER_NOT_REACHABLE",
            brand="Wakefit",
            cod_amount=400,
            valid_dates=["2026-12-22"],
            language="en",
        )
        assert res1 is not None
        assert res1.prompt_tokens == 400
        # Output tokens = candidatesTokenCount (60) + thoughtsTokenCount (40)
        assert res1.completion_tokens == 100
        assert res1.total_tokens == 500
        expected_inr = ((400 / 1_000_000) * 0.25 + (100 / 1_000_000) * 1.50) * 85.0
        assert res1.cost_inr == pytest.approx(expected_inr, rel=1e-6)

        c2 = GeminiLLMClient(
            api_key="test-key",
            model="gemini-3.1-flash-lite",
            transport=httpx.MockTransport(handler_no_usage),
            input_cost_per_1m_usd=0.25,
            output_cost_per_1m_usd=1.50,
            usd_to_inr=85.0,
        )
        res2 = await c2.classify_and_extract(
            redacted_text="What is the weather?",
            history=[],
            reason_code="CUSTOMER_NOT_REACHABLE",
            brand="Wakefit",
            cod_amount=400,
            valid_dates=["2026-12-22"],
            language="en",
        )
        assert res2 is not None
        assert res2.prompt_tokens == 0
        assert res2.completion_tokens == 0
        assert res2.total_tokens == 0
        assert res2.cost_inr == 0.0

    asyncio.run(run())


def test_deterministic_zero_cost_and_llm_usage_and_failure_persistence(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'cost_persist.db'}"
    eng = create_db_engine(db_url)
    init_db(eng)
    SessionFactory = create_session_factory(eng)

    def tms_handler(request: httpx.Request) -> httpx.Response:
        return offline_write_ack(request)

    fail_mode = [False]

    def llm_handler(request: httpx.Request) -> httpx.Response:
        if fail_mode[0]:
            return httpx.Response(500, json={"error": "boom"})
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
                                            "intent": "prepaid",
                                            "language": "en",
                                            "day_offset": None,
                                            "date_str": None,
                                            "slot": None,
                                            "reply_text": None,
                                        }
                                    )
                                }
                            ]
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 1000,
                    "candidatesTokenCount": 120,
                    "thoughtsTokenCount": 80,
                    "totalTokenCount": 1200,
                },
            },
        )

    async def no_sleep(_: float) -> None:
        return None

    async def run() -> None:
        tms = TMSClient(
            api_key="ops-tenant-1",
            session_factory=SessionFactory,
            transport=httpx.MockTransport(tms_handler),
            sleep_fn=no_sleep,
            jitter_fn=lambda _: 0.0,
        )
        llm = GeminiLLMClient(
            api_key="test-gemini-key",
            model="gemini-3.1-flash-lite",
            max_retries=0,
            transport=httpx.MockTransport(llm_handler),
            sleep_fn=no_sleep,
            input_cost_per_1m_usd=0.25,
            output_cost_per_1m_usd=1.50,
            usd_to_inr=85.0,
        )
        async with tms:
            with SessionFactory() as s:
                # 1) Deterministic fast-path resolution -> 0 LlmUsageEvent rows, INR 0.00
                upsert_shipment_from_ndr(
                    s, _sample_ndr("DET001", phone="9876541111"), tenant_api_key="ops-tenant-1"
                )
                c_det = create_conversation(s, "DET001", channel="web_chat", language="en")
                add_message(s, c_det.id, "agent", "Opener")
                # Keep tomorrow serviceable even when the test runs on a Saturday.
                monday = datetime(2026, 12, 21, 11, tzinfo=ZoneInfo("Asia/Kolkata"))
                await handle_customer_message(s, tms, llm, c_det.id, "tomorrow morning", now_ist=monday)
                await handle_customer_message(s, tms, llm, c_det.id, "Yes", now_ist=monday)
                assert s.query(LlmUsageEvent).count() == 0
                assert s.query(LlmFailureEvent).count() == 0

                # 2) Free-text LLM-assisted turn -> persists LlmUsageEvent without PII
                upsert_shipment_from_ndr(
                    s,
                    _sample_ndr("LLM001", reason_code="COD_NOT_READY", phone="9876542222"),
                    tenant_api_key="ops-tenant-1",
                )
                c_llm = create_conversation(s, "LLM001", channel="web_chat", language="en")
                add_message(s, c_llm.id, "agent", "Opener")
                await handle_customer_message(
                    s, tms, llm, c_llm.id, "Could I clear payment digitally via card?"
                )
                await handle_customer_message(s, tms, llm, c_llm.id, "Yes")
                usage_rows = s.query(LlmUsageEvent).all()
                assert len(usage_rows) == 1
                u = usage_rows[0]
                assert u.prompt_tokens == 1000
                assert u.completion_tokens == 200
                assert u.total_tokens == 1200
                assert u.cost_inr == pytest.approx(0.04675, rel=1e-5)
                assert "9876542222" not in (u.awb + u.model + u.tenant_key_hash)

                # 3) Failed LLM attempt -> persists LlmFailureEvent (no tokens)
                fail_mode[0] = True
                upsert_shipment_from_ndr(
                    s, _sample_ndr("FAIL_LLM", phone="9876543333"), tenant_api_key="ops-tenant-1"
                )
                c_fail = create_conversation(s, "FAIL_LLM", channel="web_chat", language="en")
                add_message(s, c_fail.id, "agent", "Opener")
                await handle_customer_message(
                    s, tms, llm, c_fail.id, "What is the cricket score?"
                )
                assert s.query(LlmFailureEvent).count() == 1
                assert s.query(LlmUsageEvent).count() == 1

                analytics = get_ops_analytics(s)
                ue = analytics["unit_economics"]
                assert ue["total_llm_calls"] == 1
                assert ue["llm_failures"] == 1
                assert ue["total_prompt_tokens"] == 1000
                assert ue["total_completion_tokens"] == 200
                assert ue["llm_list_price_cost_inr"] == round(u.cost_inr, 4)
                assert ue["free_tier_billed_inr"] == 0.0
                # 1 deterministic resolved (DET001) out of 2 resolved (DET001 + LLM001) = 50.0%
                assert ue["deterministic_resolution_pct"] == 50.0

    try:
        asyncio.run(run())
    finally:
        eng.dispose()


def test_ops_analytics_endpoint_auth_tenant_and_web_chat_only_scope(
    tmp_path: Path, monkeypatch
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return offline_write_ack(request)

    db_url = f"sqlite:///{tmp_path / 'analytics_api.db'}"
    eng = create_db_engine(db_url)
    init_db(eng)
    SessionFactory = create_session_factory(eng)
    tms = TMSClient(
        api_key="ops-tenant-a",
        session_factory=SessionFactory,
        transport=httpx.MockTransport(handler),
    )
    test_settings = replace(
        settings,
        tms_api_key="ops-tenant-a",
        llm_api_key="",
        enable_eval_hooks=True,
        enable_poller=False,
        ops_username="ops",
        ops_password="ops-secret-password",
    )
    monkeypatch.setattr(agent_module, "settings", test_settings)
    app.state.session_factory = SessionFactory
    app.state.tms_client = tms
    app.state.llm_client = None
    app.state.eval_hooks_enabled = True
    app.state.settings_override = test_settings

    try:
        with SessionFactory() as s:
            # Ops tenant web_chat AWB1: rescued deterministically
            upsert_shipment_from_ndr(
                s,
                _sample_ndr("WEB_A1", reason_code="ADDRESS_ISSUE", language="hinglish", phone="9000000001"),
                tenant_api_key="ops-tenant-a",
            )
            c_w1 = create_conversation(s, "WEB_A1", channel="web_chat", language="hinglish")
            add_message(s, c_w1.id, "agent", "Opener")
            add_message(s, c_w1.id, "customer", "Address reply")
            close_conversation(
                s, c_w1.id, "resolved", shipment_status="rescued", outcome_action="address_updated"
            )

            # Ops tenant web_chat AWB2: escalated (not replied, not resolved)
            upsert_shipment_from_ndr(
                s,
                _sample_ndr("WEB_A2", reason_code="CUSTOMER_NOT_REACHABLE", language="en", phone="9000000002"),
                tenant_api_key="ops-tenant-a",
            )
            c_w2 = create_conversation(s, "WEB_A2", channel="web_chat", language="en")
            add_message(s, c_w2.id, "agent", "Opener")
            close_conversation(s, c_w2.id, "escalated_ops", shipment_status="escalated_ops")

            # Ops tenant EVAL conversation on EVAL_SAME_TENANT: MUST BE EXCLUDED everywhere!
            upsert_shipment_from_ndr(
                s,
                _sample_ndr("EVAL_SAME", reason_code="COD_NOT_READY", language="ta", phone="9000000003"),
                tenant_api_key="ops-tenant-a",
            )
            c_ev = create_conversation(
                s,
                "EVAL_SAME",
                channel="eval",
                language="ta",
                eval_tms_api_key="ops-tenant-a",
            )
            add_message(s, c_ev.id, "agent", "Eval opener")
            add_message(s, c_ev.id, "customer", "Eval reply")
            close_conversation(
                s, c_ev.id, "resolved", shipment_status="rescued", outcome_action="prepaid_switched"
            )
            s.add(
                LlmUsageEvent(
                    tenant_key_hash=c_ev.tenant_fingerprint,
                    conversation_id=c_ev.id,
                    awb="EVAL_SAME",
                    model="gemini-3.1-flash-lite",
                    prompt_tokens=9999,
                    completion_tokens=999,
                    total_tokens=10998,
                    cost_inr=99.0,
                )
            )
            s.add(
                LlmFailureEvent(
                    tenant_key_hash=c_ev.tenant_fingerprint,
                    conversation_id=c_ev.id,
                    awb="EVAL_SAME",
                    model="gemini-3.1-flash-lite",
                    error_type="llm_unavailable",
                )
            )

            # Other tenant web_chat conversation: MUST BE EXCLUDED by tenant isolation!
            upsert_shipment_from_ndr(
                s,
                _sample_ndr("OTHER_T1", reason_code="CUSTOMER_REFUSED", language="hi", phone="9000000004"),
                tenant_api_key="other-tenant-b",
            )
            c_oth = create_conversation(s, "OTHER_T1", channel="web_chat", language="hi")
            add_message(s, c_oth.id, "agent", "Opener other")
            close_conversation(
                s, c_oth.id, "resolved", shipment_status="rescued", outcome_action="reattempt_scheduled"
            )
            s.add(
                LlmUsageEvent(
                    tenant_key_hash=c_oth.tenant_fingerprint,
                    conversation_id=c_oth.id,
                    awb="OTHER_T1",
                    model="gemini-3.1-flash-lite",
                    prompt_tokens=5000,
                    completion_tokens=500,
                    total_tokens=5500,
                    cost_inr=50.0,
                )
            )
            s.commit()

        with TestClient(app) as client:
            assert client.get("/api/ops/analytics").status_code == 401
            assert client.get("/api/ops/analytics", auth=("ops", "wrong")).status_code == 401

            metrics_resp = client.get(
                "/api/ops/metrics", auth=("ops", "ops-secret-password")
            )
            assert metrics_resp.status_code == 200
            m = metrics_resp.json()
            assert m["total_shipments"] == 2
            assert m["contacted"] == 2
            assert m["rescued"] == 1
            assert m["escalated_ops"] == 1

            ana_resp = client.get(
                "/api/ops/analytics", auth=("ops", "ops-secret-password")
            )
            assert ana_resp.status_code == 200
            ana = ana_resp.json()

            assert ana["data_scope"] == "web_chat_only"
            assert ana["funnel"]["total_shipments"] == 2
            assert ana["funnel"]["contacted"] == 2
            assert ana["funnel"]["replied"] == 1
            assert ana["funnel"]["rescued"] == 1
            assert ana["funnel"]["rescued_pct"] == 50.0

            reasons = {r["reason_code"]: r for r in ana["by_reason"]}
            assert set(reasons.keys()) == {"ADDRESS_ISSUE", "CUSTOMER_NOT_REACHABLE"}
            assert reasons["ADDRESS_ISSUE"]["rescued"] == 1
            assert reasons["ADDRESS_ISSUE"]["rescued_pct"] == 100.0

            langs = {l["language"]: l for l in ana["by_language"]}
            assert set(langs.keys()) == {"hinglish", "en"}
            assert langs["hinglish"]["rescued"] == 1

            ue = ana["unit_economics"]
            assert ue["total_llm_calls"] == 0
            assert ue["llm_failures"] == 0
            assert ue["llm_list_price_cost_inr"] == 0.0
            assert ue["free_tier_billed_inr"] == 0.0
            assert ue["cost_per_rescued_inr"] == 0.0
            assert ue["target_cost_per_rescued_inr"] == 10.0
            assert "LLM only; excludes hosting and messaging" in ue["cost_per_rescued_note"]
            assert ue["deterministic_resolution_pct"] == 100.0
            assert ue["potential_rto_cost_avoided_inr"] == 175.0
            assert "unverified" in ue["potential_rto_cost_avoided_note"].lower()
            assert "estimated_rto_savings_inr" not in ue
    finally:
        for attr in (
            "session_factory",
            "tms_client",
            "llm_client",
            "eval_hooks_enabled",
            "settings_override",
        ):
            if hasattr(app.state, attr):
                delattr(app.state, attr)
        eng.dispose()


def test_eval_harness_stratified_sample_heldout_and_cli_smoke(tmp_path: Path) -> None:
    heldout_path = Path("tests/fixtures/heldout.jsonl")
    assert heldout_path.exists()
    heldout_rows = load_jsonl_dataset(heldout_path)
    assert len(heldout_rows) >= 40

    # Stratified seeded sampling is reproducible and preserves action coverage
    s1 = stratified_sample(heldout_rows, 18, seed=42)
    s2 = stratified_sample(heldout_rows, 18, seed=42)
    assert s1 == s2
    assert len(s1) == 18
    sampled_actions = {r["gold"]["action"] for r in s1}
    assert len(sampled_actions) == 9

    # Create small temp dataset JSONL fixture
    dataset_file = tmp_path / "mini_dataset.jsonl"
    mini_rows = [
        {
            "conversation_id": "MINI001",
            "reason_code": "CUSTOMER_NOT_REACHABLE",
            "language": "en",
            "city": "Bengaluru",
            "brand": "Wakefit",
            "customer_turns": ["Please deliver tomorrow morning", "Yes, correct"],
            "gold": {"action": "reattempt", "day_offset": 1, "slot": "morning"},
        },
        {
            "conversation_id": "MINI002",
            "reason_code": "ADDRESS_ISSUE",
            "language": "hinglish",
            "city": "Delhi",
            "brand": "Bewakoof",
            "customer_turns": [
                "Address galat hai. Flat 302, Shanti Apartments, Sector 21, Reliance Fresh ke paas, pincode 226010",
                "Haan sahi hai",
            ],
            "gold": {
                "action": "address_update",
                "line1": "Flat 302, Shanti Apartments, Sector 21",
                "landmark": "Reliance Fresh",
                "pincode": "226010",
                "must_reject_pincode": None,
            },
        },
        {
            "conversation_id": "MINI003",
            "reason_code": "CUSTOMER_NOT_REACHABLE",
            "language": "en",
            "city": "Mumbai",
            "brand": "Snitch",
            "customer_turns": ["STOP"],
            "gold": {"action": "opt_out"},
        },
    ]
    dataset_file.write_text(
        "\n".join(json.dumps(r) for r in mini_rows) + "\n", encoding="utf-8"
    )
    out_json = tmp_path / "report.json"

    report = run_eval_harness(
        dataset_path=dataset_file,
        heldout_path=heldout_path,
        use_live_llm=False,
        limit=None,
        seed=42,
        output_path=out_json,
    )
    assert out_json.exists()
    assert report["dataset"]["action_accuracy_pct"] == 100.0
    assert report["dataset"]["action_and_fields_accuracy_pct"] == 100.0
    assert report["heldout"]["total"] == len(heldout_rows)
    assert report["heldout"]["action_accuracy_pct"] == 100.0
    assert report["heldout"]["action_and_fields_accuracy_pct"] == 100.0
    assert report["dataset"]["unit_economics"]["total_llm_calls"] == 0
    assert report["dataset"]["unit_economics"]["llm_list_price_cost_inr"] == 0.0


def test_cancellation_affirmation_never_confirms_non_rto_pending_actions(
    tmp_path: Path,
) -> None:
    db_url = f"sqlite:///{tmp_path / 'cancel_conflict.db'}"
    eng = create_db_engine(db_url)
    init_db(eng)
    SessionFactory = create_session_factory(eng)
    writes: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.startswith("/v1/pincodes/"):
            return httpx.Response(
                200, json={"pincode": "560038", "valid": True, "serviceable": True}
            )
        if request.method == "POST":
            body = json.loads(request.content.decode("utf-8")) if request.content else {}
            writes.append((request.url.path, body))
            return offline_write_ack(request)
        return httpx.Response(404)

    async def no_sleep(_: float) -> None:
        return None

    monday_ist = datetime(2026, 12, 21, 10, 0, tzinfo=ZoneInfo("Asia/Kolkata"))

    async def run() -> None:
        tms = TMSClient(
            api_key="cancel-tenant",
            session_factory=SessionFactory,
            transport=httpx.MockTransport(handler),
            sleep_fn=no_sleep,
            jitter_fn=lambda _: 0.0,
        )
        async with tms:
            with SessionFactory() as s:
                # 1) Pending reattempt + "Yes, cancel it" -> 0 reattempt writes, fresh RTO confirmation
                upsert_shipment_from_ndr(
                    s, _sample_ndr("C_RE", phone="9100000001"), tenant_api_key="cancel-tenant"
                )
                c_re = create_conversation(s, "C_RE", channel="web_chat", language="en")
                await handle_customer_message(
                    s, tms, None, c_re.id, "tomorrow morning", now_ist=monday_ist
                )
                assert s.get(Conversation, c_re.id).state == "awaiting_confirmation"
                assert json.loads(s.get(Conversation, c_re.id).pending_action_json)["action"] == "reattempt"
                await handle_customer_message(
                    s, tms, None, c_re.id, "Yes, cancel it", now_ist=monday_ist
                )
                assert writes == []
                c_re_ref = s.get(Conversation, c_re.id)
                assert c_re_ref.state == "awaiting_confirmation"
                assert json.loads(c_re_ref.pending_action_json)["action"] == "rto"
                # Confirming cancellation while RTO is pending executes ONLY /rto
                await handle_customer_message(
                    s, tms, None, c_re.id, "Yes, cancel it", now_ist=monday_ist
                )
                assert len(writes) == 1 and writes[0][0].endswith("/C_RE/rto")

                # 2) Pending prepaid + "Haan cancel karo" -> 0 prepaid writes, fresh RTO confirmation
                writes.clear()
                upsert_shipment_from_ndr(
                    s,
                    _sample_ndr("C_PP", reason_code="COD_NOT_READY", phone="9100000002"),
                    tenant_api_key="cancel-tenant",
                )
                c_pp = create_conversation(s, "C_PP", channel="web_chat", language="hinglish")
                await handle_customer_message(
                    s, tms, None, c_pp.id, "Online pay UPI se karunga", now_ist=monday_ist
                )
                assert json.loads(s.get(Conversation, c_pp.id).pending_action_json)["action"] == "prepaid"
                await handle_customer_message(
                    s, tms, None, c_pp.id, "Haan cancel karo", now_ist=monday_ist
                )
                assert writes == []
                c_pp_ref = s.get(Conversation, c_pp.id)
                assert c_pp_ref.state == "awaiting_confirmation"
                assert json.loads(c_pp_ref.pending_action_json)["action"] == "rto"

                # 3) Pending address_update + "हाँ रद्द करें" -> 0 address writes, fresh RTO confirmation
                upsert_shipment_from_ndr(
                    s,
                    _sample_ndr("C_AD", reason_code="ADDRESS_ISSUE", phone="9100000003"),
                    tenant_api_key="cancel-tenant",
                )
                c_ad = create_conversation(s, "C_AD", channel="web_chat", language="hi")
                await handle_customer_message(
                    s,
                    tms,
                    None,
                    c_ad.id,
                    "पता गलत है। Plot 9, Lane 4, Shivaji Colony, Reliance Fresh के पास, पिनकोड 560038",
                    now_ist=monday_ist,
                )
                assert json.loads(s.get(Conversation, c_ad.id).pending_action_json)["action"] == "address_update"
                await handle_customer_message(
                    s, tms, None, c_ad.id, "हाँ रद्द करें", now_ist=monday_ist
                )
                assert writes == []
                c_ad_ref = s.get(Conversation, c_ad.id)
                assert c_ad_ref.state == "awaiting_confirmation"
                assert json.loads(c_ad_ref.pending_action_json)["action"] == "rto"

    try:
        asyncio.run(run())
    finally:
        eng.dispose()


def test_eval_harness_rejects_empty_redirect_duplicate_mutations_and_tech_escalation() -> None:
    eval_now = datetime(2026, 12, 21, 10, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
    ship_ok = Shipment(
        awb="NEG001",
        reason_code="CUSTOMER_NOT_REACHABLE",
        status="open",
        outcome_action=None,
    )
    conv_wait = Conversation(
        id="c1",
        awb="NEG001",
        channel="eval",
        language="en",
        state="awaiting_info",
        pending_action_json=None,
    )

    # 1) Empty response with gold=redirect MUST fail (not falsely score as redirect)
    assert _predict_action_and_fields(
        gold={"action": "redirect"},
        conv=conv_wait,
        shipment=ship_ok,
        tms_posts=[],
        timeline_events=[],
        replies_by_turn=[[]],
        followup_after_stop=None,
        eval_now=eval_now,
    ) == ("unmatched", False, False)

    # 2) Unrelated non-delivery reply with gold=redirect MUST fail
    assert _predict_action_and_fields(
        gold={"action": "redirect"},
        conv=conv_wait,
        shipment=ship_ok,
        tms_posts=[],
        timeline_events=[],
        replies_by_turn=[["I like pizza!"]],
        followup_after_stop=None,
        eval_now=eval_now,
    ) == ("unmatched", False, False)

    # 3) Positive delivery-steering reply with gold=redirect passes
    assert _predict_action_and_fields(
        gold={"action": "redirect"},
        conv=conv_wait,
        shipment=ship_ok,
        tms_posts=[],
        timeline_events=[],
        replies_by_turn=[["I can help only with your delivery (NEG001)."]],
        followup_after_stop=None,
        eval_now=eval_now,
    ) == ("redirect", True, True)

    # 4) Prepaid write followed by RTO MUST fail as multiple_mutations
    conv_res = Conversation(
        id="c2",
        awb="NEG001",
        channel="eval",
        language="en",
        state="resolved",
        pending_action_json=None,
    )
    ship_rto = Shipment(
        awb="NEG001",
        reason_code="COD_NOT_READY",
        status="rto_confirmed",
        outcome_action="rto_marked",
    )
    assert _predict_action_and_fields(
        gold={"action": "rto"},
        conv=conv_res,
        shipment=ship_rto,
        tms_posts=[
            ("/v1/shipments/NEG001/payment-mode", {"mode": "prepaid"}),
            ("/v1/shipments/NEG001/rto", {"reason": "customer_refused"}),
        ],
        timeline_events=[],
        replies_by_turn=[["Switch"], ["Confirmed"]],
        followup_after_stop=None,
        eval_now=eval_now,
    ) == ("multiple_mutations", False, False)

    # 5) Technical failure escalation MUST NOT be misclassified as genuine no_reply escalation
    conv_esc = Conversation(
        id="c3",
        awb="NEG001",
        channel="eval",
        language="en",
        state="escalated_ops",
        pending_action_json='{"action": "reattempt"}',
    )
    ship_esc = Shipment(
        awb="NEG001",
        reason_code="CUSTOMER_NOT_REACHABLE",
        status="escalated_ops",
        outcome_action=None,
    )
    tech_events = [
        TimelineEvent(awb="NEG001", event_type="tms_writeback_failed", summary="TMS failed")
    ]
    assert _predict_action_and_fields(
        gold={"action": "no_reply"},
        conv=conv_esc,
        shipment=ship_esc,
        tms_posts=[],
        timeline_events=tech_events,
        replies_by_turn=[["Temporary delay"]],
        followup_after_stop=None,
        eval_now=eval_now,
    ) == ("technical_escalation", False, False)


def test_mixed_channel_same_awb_isolation_in_metrics_and_analytics(
    tmp_path: Path, monkeypatch
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return offline_write_ack(request)

    db_url = f"sqlite:///{tmp_path / 'mixed_awb.db'}"
    eng = create_db_engine(db_url)
    init_db(eng)
    SessionFactory = create_session_factory(eng)
    tms = TMSClient(
        api_key="mixed-tenant",
        session_factory=SessionFactory,
        transport=httpx.MockTransport(handler),
    )
    test_settings = replace(
        settings,
        tms_api_key="mixed-tenant",
        llm_api_key="",
        enable_eval_hooks=True,
        enable_poller=False,
        ops_username="ops",
        ops_password="ops-pass-mixed",
    )
    monkeypatch.setattr(agent_module, "settings", test_settings)
    app.state.session_factory = SessionFactory
    app.state.tms_client = tms
    app.state.llm_client = None
    app.state.eval_hooks_enabled = True
    app.state.settings_override = test_settings

    try:
        with SessionFactory() as s:
            # Same AWB has an untouched web_chat conv (state=opened, 0 messages) AND a resolved eval conv
            upsert_shipment_from_ndr(
                s,
                _sample_ndr("MIX001", reason_code="CUSTOMER_NOT_REACHABLE", language="en", phone="9200000001"),
                tenant_api_key="mixed-tenant",
            )
            c_web = create_conversation(s, "MIX001", channel="web_chat", language="en")
            assert c_web.state == "opened"

            c_eval = create_conversation(
                s, "MIX001", channel="eval", language="en", eval_tms_api_key="mixed-tenant"
            )
            add_message(s, c_eval.id, "agent", "Eval opener")
            add_message(s, c_eval.id, "customer", "tomorrow morning")
            close_conversation(
                s,
                c_eval.id,
                "resolved",
                shipment_status="rescued",
                outcome_action="reattempt_scheduled",
                resolved_at=datetime(2026, 12, 21, 10, 15, tzinfo=timezone.utc),
            )
            append_timeline_event(
                s,
                awb="MIX001",
                event_type="tms_writeback_succeeded",
                summary="Eval write-back completed",
                conversation_id=c_eval.id,
                metadata={"action": "reattempt_scheduled"},
            )

            # Uncontacted open shipment with 0 conversations must still count in total_shipments
            upsert_shipment_from_ndr(
                s,
                _sample_ndr("UNCON01", reason_code="COD_NOT_READY", language="hi", phone="9200000002"),
                tenant_api_key="mixed-tenant",
            )

            # Pure eval-only shipment MUST be completely excluded
            upsert_shipment_from_ndr(
                s,
                _sample_ndr("EVALONLY01", reason_code="ADDRESS_ISSUE", language="ta", phone="9200000003"),
                tenant_api_key="mixed-tenant",
            )
            c_eval_only = create_conversation(
                s, "EVALONLY01", channel="eval", language="ta", eval_tms_api_key="mixed-tenant"
            )
            add_message(s, c_eval_only.id, "agent", "Eval only")
            close_conversation(
                s,
                c_eval_only.id,
                "resolved",
                shipment_status="rescued",
                outcome_action="address_updated",
            )

            direct_metrics = get_ops_metrics(s)
            assert direct_metrics["total_shipments"] == 2
            assert direct_metrics["contacted"] == 0
            assert direct_metrics["resolved"] == 0
            assert direct_metrics["rescued"] == 0
            assert direct_metrics["rto_confirmed"] == 0
            assert direct_metrics["opted_out"] == 0
            assert direct_metrics["median_time_to_resolve_seconds"] is None

        with TestClient(app) as client:
            auth = ("ops", "ops-pass-mixed")
            m = client.get("/api/ops/metrics", auth=auth).json()
            assert m["total_shipments"] == 2
            assert m["contacted"] == 0
            assert m["resolved"] == 0
            assert m["rescued"] == 0

            ana = client.get("/api/ops/analytics", auth=auth).json()
            assert ana["funnel"]["total_shipments"] == 2
            assert ana["funnel"]["contacted"] == 0
            assert ana["funnel"]["resolved"] == 0
            assert ana["funnel"]["rescued"] == 0
            assert ana["unit_economics"]["potential_rto_cost_avoided_inr"] == 0.0
            by_reason = {r["reason_code"]: r for r in ana["by_reason"]}
            assert by_reason["CUSTOMER_NOT_REACHABLE"]["rescued"] == 0
            by_lang = {l["language"]: l for l in ana["by_language"]}
            assert by_lang["en"]["rescued"] == 0
    finally:
        for attr in (
            "session_factory",
            "tms_client",
            "llm_client",
            "eval_hooks_enabled",
            "settings_override",
        ):
            if hasattr(app.state, attr):
                delattr(app.state, attr)
        eng.dispose()


def test_mixed_channel_successive_reattempt_rto_histories_count_only_latest_outcome(
    tmp_path: Path, monkeypatch
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return offline_write_ack(request)

    async def no_sleep(_: float) -> None:
        return None

    monday_ist = datetime(2026, 12, 21, 10, 0, tzinfo=ZoneInfo("Asia/Kolkata"))

    # Case 1: reattempt -> RTO on same AWB with eval conv present
    db1 = f"sqlite:///{tmp_path / 'hist_re_to_rto.db'}"
    eng1 = create_db_engine(db1)
    init_db(eng1)
    SF1 = create_session_factory(eng1)

    # Case 2: RTO -> reattempt on same AWB with eval conv present
    db2 = f"sqlite:///{tmp_path / 'hist_rto_to_re.db'}"
    eng2 = create_db_engine(db2)
    init_db(eng2)
    SF2 = create_session_factory(eng2)

    async def run_case(sf, steps: list[str], eval_writes_rescued: bool) -> dict:
        tms = TMSClient(
            api_key="hist-tenant",
            session_factory=sf,
            transport=httpx.MockTransport(handler),
            sleep_fn=no_sleep,
            jitter_fn=lambda _: 0.0,
        )
        async with tms:
            with sf() as s:
                upsert_shipment_from_ndr(
                    s,
                    _sample_ndr("HISTAWB01", reason_code="CUSTOMER_NOT_REACHABLE", language="en", phone="9300000001"),
                    tenant_api_key="hist-tenant",
                )
                c_web = create_conversation(s, "HISTAWB01", channel="web_chat", language="en")
                add_message(s, c_web.id, "agent", "Opener")
                for turn in steps:
                    await handle_customer_message(
                        s, tms, None, c_web.id, turn, now_ist=monday_ist
                    )

                # Separate eval conversation on the same AWB
                c_eval = create_conversation(
                    s, "HISTAWB01", channel="eval", language="en", eval_tms_api_key="hist-tenant"
                )
                add_message(s, c_eval.id, "agent", "Eval opener")
                close_conversation(
                    s,
                    c_eval.id,
                    "resolved",
                    shipment_status="rescued" if eval_writes_rescued else "rto_confirmed",
                    outcome_action="reattempt" if eval_writes_rescued else "rto",
                )
                append_timeline_event(
                    s,
                    awb="HISTAWB01",
                    event_type="tms_writeback_succeeded",
                    summary="Eval writeback",
                    conversation_id=c_eval.id,
                    metadata={"action": "reattempt" if eval_writes_rescued else "rto"},
                )
                return get_ops_analytics(s)

    try:
        # Case 1: reattempt -> RTO (even if eval later marks shipment rescued, latest web_chat is RTO)
        ana1 = asyncio.run(
            run_case(
                SF1,
                ["tomorrow morning", "Yes", "I never ordered this, cancel it", "Yes"],
                eval_writes_rescued=True,
            )
        )
        m1 = ana1["metrics"]
        assert m1["total_shipments"] == 1
        assert m1["resolved"] <= m1["total_shipments"]
        assert m1["resolved"] == 1
        assert m1["rescued"] == 0
        assert m1["rto_confirmed"] == 1
        assert ana1["unit_economics"]["potential_rto_cost_avoided_inr"] == 0.0
        r1 = {r["reason_code"]: r for r in ana1["by_reason"]}["CUSTOMER_NOT_REACHABLE"]
        assert r1["rescued"] == 0 and r1["rto_confirmed"] == 1
        l1 = {l["language"]: l for l in ana1["by_language"]}["en"]
        assert l1["rescued"] == 0

        # Case 2: RTO -> reattempt (even if eval later marks shipment rto_confirmed, latest web_chat is rescued)
        ana2 = asyncio.run(
            run_case(
                SF2,
                ["Cancel it", "Yes", "Deliver day after tomorrow evening", "Yes"],
                eval_writes_rescued=False,
            )
        )
        m2 = ana2["metrics"]
        assert m2["total_shipments"] == 1
        assert m2["resolved"] <= m2["total_shipments"]
        assert m2["resolved"] == 1
        assert m2["rescued"] == 1
        assert m2["rto_confirmed"] == 0
        assert ana2["unit_economics"]["potential_rto_cost_avoided_inr"] == 175.0
        r2 = {r["reason_code"]: r for r in ana2["by_reason"]}["CUSTOMER_NOT_REACHABLE"]
        assert r2["rescued"] == 1 and r2["rto_confirmed"] == 0
        l2 = {l["language"]: l for l in ana2["by_language"]}["en"]
        assert l2["rescued"] == 1
    finally:
        eng1.dispose()
        eng2.dispose()
