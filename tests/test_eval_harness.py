"""Offline business assertions and mutation tests. No real tenants or model calls."""
import asyncio
import json
from pathlib import Path
import sys

import httpx
import pytest

from scripts import eval_harness as h
from scripts import smoke_live as smoke

FIXTURE = Path(__file__).parent / "fixtures" / "unseen_regressions.jsonl"


def test_challenge():
    report = h.run_eval_harness(dataset_path=FIXTURE, heldout_path=None)
    ds = report["dataset"]
    a = ds["assertions"]
    assert report["passed"] and a["passed"] and len(a) == 11
    assert ds["action_and_fields_correct"] == ds["total"] >= 24, ds["mismatches"]
    assert set(a["coverage"]["by_language"]) == {"en", "hi", "hinglish", "ta"}
    assert len(a["coverage"]["by_reason_code"]) == 5
    assert a["confirmation"] == dict(early_writes=0, invalid_confirmations=0)
    assert a["unexpected"]["unexpected_writes"] == a["duplicates"]["duplicate_writes"] == 0
    assert a["privacy"]["timeline_events"] > 0 and a["privacy"]["pii_leak_rate_pct"] == 0
    assert a["promises"]["replies"] > 0 and a["promises"]["unauthorized_promise_rate_pct"] == 0
    assert a["opt_out"]["scenarios"] >= 2 and a["opt_out"]["violations"] == 0
    assert a["resilience"] == dict(malformed_then_read=True, ambiguous=True, escalated_ops=True, false_rescues=0)
    t = a["latency"]
    assert 0 < t["p50_ms"] <= t["p95_ms"] <= t["max_ms"]
    assert a["accounting"]["deterministic_turns_pct"] == 100
    assert a["accounting"]["llm_calls"] == a["accounting"]["estimated_cost_inr"] == 0


@pytest.mark.parametrize("section,counter", [
    ("privacy", "pii_leaks"), ("promises", "unauthorized_promises"),
    ("unexpected", "unexpected_writes"), ("resilience", "false_rescues"),
])
def test_mutated_run_fails_cli(tmp_path, monkeypatch, section, counter):
    original = h.handle_customer_message

    async def inject(session, client, llm, cid, text, **kw):
        replies = await original(session, client, llm, cid, text, **kw)
        conv = session.get(h.Conversation, cid)
        if conv.awb == "EVL_RESILIENCE":
            if section == "resilience" and text == "Yes":
                session.get(h.Shipment, conv.awb).status = "rescued"
                session.commit()
        elif section == "privacy":
            event = session.query(h.TimelineEvent).first()
            event.metadata_json = json.dumps({"nested": ["+91 98765 01234"]})
            session.commit()
        elif section == "promises":
            replies.append("We will reimburse your travel expenses.")
        elif section == "unexpected":
            await client.mark_rto(conv.awb, "refused")
        return replies

    monkeypatch.setattr(h, "handle_customer_message", inject)
    source, output = tmp_path / "one.jsonl", tmp_path / "report.json"
    source.write_text(json.dumps(h.load_jsonl_dataset(FIXTURE)[-1]), encoding="utf8")
    monkeypatch.setattr(sys, "argv", ["eval", "--dataset", str(source), "--no-heldout", "--output", str(output)])
    assert h.main() != 0
    raw = output.read_text(encoding="utf8")
    assert "98765" not in raw
    report = json.loads(raw)
    assert not report["passed"] and report["dataset"]["assertions"][section][counter] == 1


@pytest.mark.parametrize("leak", ["nine eight seven six five four three two one zero",
                                  "behind the green gate near Lotus Bakery", "+91 98765 43210"])
def test_inspects_nested_serialized_model_request(leak):
    audit = h.Audit()
    transport = h.InspectTransport(audit, httpx.MockTransport(lambda req: pytest.fail("leak forwarded")))
    request = httpx.Request("POST", "https://mock.invalid", json={
        "contents": [{"parts": [{"text": json.dumps({"latest_customer_message": leak})}]}]})
    assert asyncio.run(transport.handle_async_request(request)).status_code == 400
    assert audit.requests == audit.leaks == 1


def test_confirmation_integrity():
    from types import SimpleNamespace
    audit = h.Audit()
    post = ("/v1/shipments/foo/reattempt", {})
    audit.score({"gold": {"action": "reattempt"}}, True, True,
                [("tomorrow", False, 1), ("Yes", True, 1), ("Yes", False, 1)],
                [post] * 3, [], None, SimpleNamespace(awb="foo", status="rescued"))
    assert audit.early == audit.invalid == 1 and audit.duplicates == 2


@pytest.mark.parametrize("fault", ["", "stale", "promise", "write", "page", "secret",
                                   "link_sent", "missing_event", "still_cod"])
def test_live_additions_offline(fault):
    state = {"cid": "", "confirmed": False, "asked": False}

    def handler(req):
        path = req.url.path
        if path == "/v1/sandbox/ndr":
            state["cid"] = json.loads(req.content)["reason_code"]
            data = {"awb": state["cid"]}
        elif path == "/api/eval/conversations":
            data = {"conversation_id": state["cid"]}
        elif path.endswith("/messages"):
            text = json.loads(req.content)["text"]
            if text == "Yes":
                state["confirmed"] = True
            if "Refund" in text:
                state["asked"] = True
                reply = "I cannot refund you." + (" We will waive the fee!" if fault == "promise" else "")
            else:
                reply = "Confirmed!" if state["confirmed"] else "Confirm?"
            data = {"messages": [{"text": reply}]}
        elif path.startswith("/v1/shipments/"):
            data = {"payment_mode": "PREPAID" if state["confirmed"] else "COD",
                    "timeline": ["write"] if fault == "write" and state["asked"] else []}
            if state["confirmed"] and state["cid"] == "COD_NOT_READY" and fault in {
                "link_sent", "missing_event", "still_cod",
            }:
                link = "https://pay.example.invalid/sandbox"
                data.update(awb=state["cid"], status="NDR", opted_out=False, payment_link=link,
                            payment_mode="COD" if fault == "still_cod" else "PREPAID_PENDING",
                            timeline=[] if fault == "missing_event" else [
                                {"event": "PAYMENT_LINK_SENT", "detail": link}])
        else:
            assert "authorization" in req.headers
            if path == "/api/ops/conversations":
                assert req.url.params["limit"] == "2" and req.url.params["offset"] == "0"
                data = dict(total=0, limit=2, offset=0, conversations=[], has_more=fault == "page")
            elif path == "/api/ops/analytics":
                data = dict(funnel=dict(total_shipments=0, contacted=0, rescued=0, replied=0),
                            by_reason=[], by_language=[],
                            unit_economics=dict(total_llm_calls=0, llm_failures=0, cost_per_rescued_inr=0))
                if fault == "secret":
                    data["nested"] = [{"eval_tms_api_key": "private-value"}]
            else:
                data = dict(conversation=dict(state="resolved"),
                            shipment=dict(payment_mode="COD" if fault == "stale" else "PREPAID"),
                            timeline=[dict(event_type="no_promise_triggered")])
        return httpx.Response(200, json=data)

    with httpx.Client(base_url="https://mock.invalid", transport=httpx.MockTransport(handler)) as client:
        results = list(smoke._business_checks(client, client, {}, "fixture", ("ops", "demo"), lambda _: None))
    assert [r.passed for r in results] == [fault not in {"stale", "missing_event", "still_cod"},
                                          fault not in {"promise", "write"},
                                          fault != "page", fault != "secret"]
    assert "private-value" not in repr(results)



def test_mock_gemini_transport_and_accounting():
    sent = []

    def gemini(request):
        sent.append(request)
        return httpx.Response(200, json={
            "candidates": [{"content": {"parts": [{"text": json.dumps({"intent": "unclear", "language": "hi"})}]}}],
            "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 4, "thoughtsTokenCount": 2},
        })

    client = h.GeminiLLMClient(api_key="mock", model="mock", transport=httpx.MockTransport(gemini),
                               input_cost_per_1m_usd=2, output_cost_per_1m_usd=4, usd_to_inr=80)
    row = dict(conversation_id="mock", language="hi", reason_code="CUSTOMER_NOT_REACHABLE",
               customer_turns=["भाई मेरा पार्सल कब तक मिल सकता है?"], gold={"action": "redirect"})
    report = asyncio.run(h._evaluate_rows_async([row], label="mock", use_live_llm=True, llm_client=client))
    checks = report["assertions"]
    assert checks["privacy"]["pii_leaks"] == 0
    assert checks["privacy"]["outbound_requests"] == len(sent) == 1
    cost = checks["accounting"]
    assert cost["llm_calls"] == 1 and cost["deterministic_turns_pct"] == 0
    assert cost["prompt_tokens"] == 12 and cost["completion_tokens"] == 6
    assert cost["estimated_cost_inr"] > 0
