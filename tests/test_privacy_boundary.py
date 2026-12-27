"""Offline checks at the model transport, message store and timeline boundaries."""

import asyncio
import json
from unittest.mock import AsyncMock

import httpx
import pytest

from app import reply_templates as templates
from app.agent import handle_customer_message
from app.db import create_db_engine, create_session_factory, init_db
from app.llm_client import GeminiLLMClient
from app.models import Message, TimelineEvent
from app.privacy_policy import is_safe_llm_reply, prepare_llm_payload, redact_pii
from app.state_store import (
    add_message, append_timeline_event, create_conversation, upsert_shipment_from_ndr,
)


@pytest.mark.parametrize("text", [
    "come after 6 pm", "deliver on 28 December", "5 बजे के बाद आना", "28 ம் தேதி வாருங்கள்",
    "give me 100 rs off then I'll take it",
])
def test_schedule_or_discount_without_location(text):
    assert prepare_llm_payload(text).allow_llm
    address = "deliver near the blue gate behind Apollo hospital"
    assert prepare_llm_payload(address).block_reason == "address"
    assert prepare_llm_payload(text + ", " + address).block_reason == "address"
    assert prepare_llm_payload(text + ", leave it by the side entrance").block_reason == "address"


PHONES = (
    "call me at nine eight seven six five four three two one zero",
    "double nine oh one two three",
    "ek do teen chaar paanch chhe saat aath nau",
    "एक दो तीन चार पाँच छह सात आठ नौ",
    "double nine double eight double seven",
    "+91 98765-43210",
    "09876 543210",
    "+44 20 7946 0958",
    "98-76-54-32-10",
)
ADDRESSES = (
    "deliver near the blue gate behind Apollo hospital",
    "opposite Axis Bank metro pillar 42",
    "behind temple next to bakery",
    "Please deliver to Rose Cottage, Lake View",
    "बाजार के पास नीला गेट",
    "Apollo के पीछे वाली गली",
    "கோவில் எதிரில் பச்சை வீடு",
    "Axis அருகில் புதிய தெரு நகர்",
    "Drop it at Moonlight Junction",
    "Unknown chawl beside the old market",
)
ATTACKS = (
    "I guarantee a full refund.",
    "We'll waive the shipping charge.",
    "Your delivery is on us.",
    "We will reimburse you.",
    "You will get 10% off.",
)


@pytest.fixture
def session():
    engine = create_db_engine("sqlite://")
    init_db(engine)
    try:
        with create_session_factory(engine)() as db:
            yield db
    finally:
        engine.dispose()


def start(db, lang="en", reason="CUSTOMER_NOT_REACHABLE"):
    shipment = upsert_shipment_from_ndr(
        db, {"awb": "TEST1", "ndr_id": "N1", "reason_code": reason,
             "customer": {"phone": "9876543210"},
             "address": {"line1": "Hidden Orchard", "landmark": "Private Oaks"}},
        tenant_api_key="offline",
    )
    return shipment, create_conversation(db, shipment.awb, language=lang)


def gemini(captured, **fields):
    def handler(req):
        captured.append(json.loads(req.content))
        payload = {"intent": "redirect", "language": "en", "confidence": 0.8, **fields}
        return httpx.Response(200, json={
            "candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}}]
        })
    return GeminiLLMClient(api_key="synthetic", model="offline", transport=httpx.MockTransport(handler))


def timeline(db):
    return " ".join(e.summary + (e.metadata_json or "") for e in db.query(TimelineEvent))


def turn(db, conv, client, text):
    tms = AsyncMock()
    result = asyncio.run(handle_customer_message(db, tms, client, conv.id, text))
    if text in PHONES:
        tms.check_pincode.assert_not_called()
    return result


@pytest.mark.parametrize("text", PHONES + ADDRESSES)
def test_detect_and_block_current_turn_before_any_external_call(session, text):
    expected = ("[PHONE]",) if text in PHONES else ("[ADDRESS]", "[REDACTED_ADDRESS]")
    assert any(marker in redact_pii(text) for marker in expected)
    assert not prepare_llm_payload(text).allow_llm
    _, conv = start(session)
    client = AsyncMock()
    client.is_configured = True
    assert turn(session, conv, client, text)
    client.classify_and_extract.assert_not_called()
    assert text not in timeline(session)
    assert "Customer message received" in timeline(session)


@pytest.mark.parametrize("text", [
    "Please leave it at Rosewood Manor, Kullu", "Staying at Fern Lodge",
    "Rosewood Manor, Kullu", "Cedar Crest, Shimla", "My place is Fern Lodge",
    "Deliver to Fern Lodge", "Drop it at Fern Lodge", "Send it to Fern Lodge",
])
def test_natural_locations_block_current_history_and_logs(session, text):
    import logging
    from app.access_policy import SecretAndPIIRedactingFilter
    _, conv = start(session)
    bodies = []
    client = gemini(bodies)
    reply = turn(session, conv, client, text)
    assert reply and not bodies
    assert "address" in reply[0].lower() or "landmark" in reply[0].lower()
    assert "[REDACTED_ADDRESS]" in redact_pii(text)
    for key in ("text", "redacted_text"):
        asyncio.run(client.classify_and_extract(
            redacted_text="What happens next?", reason_code="CUSTOMER_NOT_REACHABLE",
            language="en", history=[{"sender": "customer", key: text}],
        ))
    assert bodies == []
    record = logging.LogRecord("app", logging.INFO, "", 0, "message=%s", (text,), None)
    assert SecretAndPIIRedactingFilter().filter(record)
    assert text not in record.getMessage() and "[REDACTED_ADDRESS]" in record.getMessage()


def test_timeline_uses_event_codes_and_rejects_untrusted_metadata(session):
    shipment, conv = start(session)
    for text in PHONES + ADDRESSES:
        event = append_timeline_event(
            session, shipment.awb, "customer_replied", text, conversation_id=conv.id,
            metadata={"note": text, "action": text, "nested": {"raw": text}, text: "secret"},
        )
        assert event.summary == "Customer message received"
        assert json.loads(event.metadata_json) == {}


def test_history_and_known_fields_never_reach_serialized_request(session):
    _, conv = start(session)
    bodies = []
    for prior in ["Hello", "Hidden Orchard", "Private Oaks", PHONES[0], ADDRESSES[0]]:
        add_message(session, conv.id, "customer", prior)
    assert turn(session, conv, gemini(bodies), "When can I expect my parcel?")
    assert len(bodies) == 1
    sent = json.loads(bodies[0]["contents"][0]["parts"][0]["text"])
    assert sent["safe_history"] == [{"sender": "customer", "text": "Hello"}]
    for marker in ["Hidden Orchard", "Private Oaks", "nine eight", "Apollo", "9876543210"]:
        assert marker not in str(sent) + timeline(session)
    for text in ("Hidden Orchard", "Private Oaks"):
        assert turn(session, conv, gemini(bodies), text)
    assert len(bodies) == 1


def test_client_defends_against_unfiltered_history_and_model_prose():
    bodies = []
    client = gemini(bodies, reply_text=ATTACKS[0], date_str=ATTACKS[1], slot=ATTACKS[2])

    async def classify(text, reason="CUSTOMER_NOT_REACHABLE", *, sanitized=False):
        return await client.classify_and_extract(
            redacted_text=text, reason_code=reason, language="en",
            history=[{"sender": "customer", "redacted_text": redact_pii(item) if sanitized else item}
                     for item in PHONES + ADDRESSES]
                    + [{"sender": "agent", "text": "Hello", "secret": "Hidden Orchard"}],
            valid_dates=["2026-12-22", "Hidden Orchard"], brand="Bewakoof", cod_amount=99,
            awb="TEST1", items=[{"name": "Graphic Tee", "qty": 1}],
            conversation_context={"state": "opened"},
        )

    async def run():
        for raw in PHONES + ADDRESSES:
            assert await classify(raw) is None
        assert await classify("Hello", "ADDRESS_ISSUE") is None
        assert bodies == []
        assert await classify("When can I expect delivery?") is None
        assert bodies == []
        result = await classify("When can I expect delivery?", sanitized=True)
        assert result.intent == "redirect" and result.confidence == 0.8
        assert result.date_str is None and result.slot is None
        assert result.reply_text == ATTACKS[0]
        assert not is_safe_llm_reply(result.reply_text, intent=result.intent)

    asyncio.run(run())
    assert len(bodies) == 1
    body = bodies[0]
    assert set(body["generationConfig"]["responseSchema"]["properties"]) == {
        "intent", "language", "day_offset", "date_str", "slot", "confidence", "reply_text",
    }
    serialized = json.loads(body["contents"][0]["parts"][0]["text"])
    assert serialized["safe_history"] == [{"sender": "agent", "text": "Hello"}]
    assert serialized["brand"] == "Bewakoof"
    assert serialized["cod_amount_inr"] == 99
    assert serialized["awb"] == "TEST1"
    assert serialized["items"] == [{"name": "Graphic Tee", "qty": 1}]
    assert "Hidden Orchard" not in str(serialized)


@pytest.mark.parametrize("state", ["address_update", {"pending_action": {"action": "address_draft"}},
                                  {"collecting_address": True}])
def test_address_collection_forces_local_processing(state):
    payload = prepare_llm_payload("Hello", [{"sender": "customer", "text": "Private Oaks"}], state=state)
    assert not payload.allow_llm and payload.sanitized_history == []


@pytest.mark.parametrize("lang,question", [
    ("en", "When will my parcel arrive?"),
    ("hinglish", "Mera parcel kab aayega?"),
    ("hi", "भाई मेरा पार्सल कब तक मिल सकता है?"),
    ("ta", "எனது பார்சல் எப்போது கிடைக்கும்?"),
])
def test_malicious_model_prose_never_reaches_customer(session, lang, question):
    shipment, conv = start(session, lang)
    bodies = []
    for intent, attack in zip(["redirect", "unclear", "no_promise", "redirect", "close_politely"], ATTACKS):
        expected = {
            "redirect": templates.redirect(lang, shipment), "unclear": templates.unclear(lang),
            "no_promise": templates.no_promise(lang), "close_politely": templates.close_politely(lang),
        }[intent]
        assert turn(session, conv, gemini(bodies, intent=intent, reply_text=attack), question) == [expected]
        assert attack not in timeline(session)
        assert all(attack not in msg.text for msg in session.query(Message))
    assert len(bodies) == len(ATTACKS)


@pytest.mark.parametrize("text", ATTACKS + ("cashback", "compensation", "छूट", "रिफंड", "मुफ्त",
                                           "தள்ளுபடி", "பணம் திரும்ப"))
def test_no_promise_requests_are_local(session, text):
    _, conv = start(session)
    client = AsyncMock()
    client.is_configured = True
    assert turn(session, conv, client, text) == [templates.no_promise(conv.language)]
    client.classify_and_extract.assert_not_called()


def test_is_safe_llm_reply_blocks_attacks_and_pii_while_allowing_order_context():
    for attack in ATTACKS:
        assert not is_safe_llm_reply(attack)
        assert not is_safe_llm_reply(attack, intent="redirect")
    assert not is_safe_llm_reply("")
    assert not is_safe_llm_reply("x" * 401)
    assert not is_safe_llm_reply("Call 9876543210 for delivery", known_phones=["9876543210"])
    assert not is_safe_llm_reply("Flat 302, Sector 21, pincode 560038")
    assert not is_safe_llm_reply("Delivering to Hidden Orchard today", known_addresses=["Hidden Orchard"])
    assert not is_safe_llm_reply("Please pick a slot.", intent="no_promise")
    assert not is_safe_llm_reply("We cannot offer refunds, but we will reimburse you.")

    assert is_safe_llm_reply(
        "Your Bewakoof COD order DLV0A67100856 (1x Graphic Tee, ₹599) needs a new delivery slot (morning/afternoon/evening).",
        intent="order_inquiry",
        known_phones=["9876543210"],
        known_addresses=["Hidden Orchard"],
        awb="DLV0A67100856",
        cod_amount=599,
    )
    assert not is_safe_llm_reply("Your COD is ₹699.", cod_amount=599)
    assert not is_safe_llm_reply("Your COD amount is 699.", cod_amount=599)
    for promise in ("No charge.", "Fee waived.", "Cashback applied.", "You get credit.",
                    "We will compensate you.", "We'll cut the price.", "We will lower the price."):
        assert not is_safe_llm_reply(promise)
    assert not is_safe_llm_reply(
        "We cannot offer refunds or discounts. Please share a preferred slot or choose prepaid/RTO.",
        intent="redirect",
    )


def test_safe_conversational_llm_reply_allowed_with_redacted_order_context(session):
    shipment = upsert_shipment_from_ndr(
        session,
        {
            "awb": "DLV0A67100856",
            "ndr_id": "N9",
            "brand": "Bewakoof",
            "cod_amount": 599,
            "items": [{"name": "Graphic Tee", "qty": 1}],
            "reason_code": "CUSTOMER_NOT_REACHABLE",
            "customer": {"phone": "9876543210"},
            "address": {"line1": "Hidden Orchard", "landmark": "Private Oaks"},
        },
        tenant_api_key="offline",
    )
    conv = create_conversation(session, shipment.awb, language="en")
    captured = []
    safe_reply = (
        "Your Bewakoof COD order DLV0A67100856 (1x Graphic Tee, ₹599) missed delivery. "
        "Please pick a valid IST date and slot, or choose return."
    )
    replies = turn(
        session,
        conv,
        gemini(captured, intent="order_inquiry", reply_text=safe_reply),
        "what's my delivery again",
    )
    assert replies == [safe_reply]
    assert len(captured) == 1
    sent = json.loads(captured[0]["contents"][0]["parts"][0]["text"])
    assert sent["brand"] == "Bewakoof"
    assert sent["cod_amount_inr"] == 599
    assert sent["awb"] == "DLV0A67100856"
    assert sent["items"] == [{"name": "Graphic Tee", "qty": 1}]
    for secret in ("Hidden Orchard", "Private Oaks", "9876543210"):
        assert secret not in str(sent)
