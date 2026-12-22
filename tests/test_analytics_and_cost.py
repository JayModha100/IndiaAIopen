"""Tests for G1 real token/cost tracking, pricing enforcement, SQL analytics, and eval harness."""

import asyncio
from dataclasses import replace
import json
from pathlib import Path

from fastapi.testclient import TestClient
import httpx
import pytest

import app.agent as agent_module
import app.config as config_module
from app.agent import handle_customer_message
from app.config import load_settings, require_llm_pricing, settings
from app.db import create_db_engine, create_session_factory, init_db
from app.llm_client import GeminiLLMClient, compute_cost_inr
from app.main import app
from app.models import Conversation, LlmFailureEvent, LlmUsageEvent, Shipment
from app.state_store import (
    add_message,
    close_conversation,
    create_conversation,
    get_ops_analytics,
    get_ops_metrics,
    upsert_shipment_from_ndr,
)
from app.tms_client import TMSClient
from scripts.eval_harness import load_jsonl_dataset, run_eval_harness, stratified_sample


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
        return httpx.Response(200, json={"status": "OK"})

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
                await handle_customer_message(s, tms, llm, c_det.id, "tomorrow morning")
                await handle_customer_message(s, tms, llm, c_det.id, "Yes")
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
        return httpx.Response(200, json={"status": "OK"})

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
