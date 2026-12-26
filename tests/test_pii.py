"""Unit tests for local PII redaction, LLM safety gate, and multilingual address parsing."""

import pytest

from app.pii import (
    ParsedAddress,
    extract_address_fields,
    is_safe_for_llm,
    merge_address_fields,
    redact_pii,
    sanitize_metadata,
)


def test_extract_address_fields_four_languages_combined() -> None:
    en1 = extract_address_fields(
        "The address is wrong. It is Flat 302, Shanti Apartments, Sector 21, near SBI ATM, pincode 560038"
    )
    assert en1.line1 == "Flat 302, Shanti Apartments, Sector 21"
    assert en1.landmark == "SBI ATM"
    assert en1.pincode == "560038"
    assert en1.invalid_pincode is None

    en2 = extract_address_fields(
        "House no is missing. Full address: B-17, Green Park Extension, landmark SBI ATM, 400021"
    )
    assert en2.line1 == "B-17, Green Park Extension"
    assert en2.landmark == "SBI ATM"
    assert en2.pincode == "400021"
    assert en2.invalid_pincode is None

    hg1 = extract_address_fields(
        "Address galat hai. Flat 302, Shanti Apartments, Sector 21, Reliance Fresh ke paas, pincode 226010"
    )
    assert hg1.line1 == "Flat 302, Shanti Apartments, Sector 21"
    assert hg1.landmark == "Reliance Fresh"
    assert hg1.pincode == "226010"

    hg2 = extract_address_fields(
        "Ghar ka number missing tha. House 14, 2nd Cross, Kamaraj Nagar, landmark Hanuman temple, pin 411021"
    )
    assert hg2.line1 == "House 14, 2nd Cross, Kamaraj Nagar"
    assert hg2.landmark == "Hanuman temple"
    assert hg2.pincode == "411021"

    hi = extract_address_fields(
        "पता गलत है। Plot 9, Lane 4, Shivaji Colony, Reliance Fresh के पास, पिनकोड 110016"
    )
    assert hi.line1 == "Plot 9, Lane 4, Shivaji Colony"
    assert hi.landmark == "Reliance Fresh"
    assert hi.pincode == "110016"

    ta = extract_address_fields(
        "முகவரி தவறு. B-17, Green Park Extension, Hanuman temple அருகில், பின்கோடு 600020"
    )
    assert ta.line1 == "B-17, Green Park Extension"
    assert ta.landmark == "Hanuman temple"
    assert ta.pincode == "600020"


@pytest.mark.parametrize("text", [
    "come after 6 pm", "deliver on 28 December", "5 बजे के बाद आना", "28 ம் தேதி வாருங்கள்",
    "cancel order 12345", "order no. 123456", "AWB 12345", "id 1234", "ref 12345",
    "#12345", "Rs. 12345", "₹123456", "give me 100 rs off then I'll take it",
    "100 rupees discount", "give me ₹100 off", "AWB12345", "cancel order no 12345",
])
def test_non_address_numbers(text):
    assert extract_address_fields(text) == ParsedAddress()


def test_postal_context_and_terse_address():
    for cue in ("pin", "pin code", "postal", "zip", "पिन", "பின்கோடு"):
        for digits in ("4110", "41102", "1234567"):
            assert extract_address_fields(f"{cue} {digits}").invalid_pincode == digits
    assert extract_address_fields("Akhara Bazar, Kullu 175101") == ParsedAddress(
        "Akhara Bazar, Kullu", None, "175101", None
    )


def test_extract_address_fields_malformed_5_digit_pincodes() -> None:
    for bad_msg, expected in [
        ("Flat 302, Sector 21, pincode 41102", "41102"),
        ("House 14, Kamaraj Nagar, pin 64101", "64101"),
        ("पता गलत है। Plot 9, Lane 4, पिनकोड 80001", "80001"),
        ("Sorry, 41102 hai", "41102"),
        ("41102", "41102"),
    ]:
        parsed = extract_address_fields(bad_msg)
        assert parsed.pincode is None
        assert parsed.invalid_pincode == expected


def test_followup_pincode_only_and_merge_preserves_existing_fields() -> None:
    for msg, expected_pin in [
        ("Sorry, 411021 hai", "411021"),
        ("Sorry, it is 400021", "400021"),
        ("माफ़ कीजिए, 800012 है", "800012"),
        ("மன்னிக்கவும், 641012", "641012"),
    ]:
        followup = extract_address_fields(msg)
        assert followup.line1 is None
        assert followup.landmark is None
        assert followup.pincode == expected_pin

    pending = ParsedAddress(
        line1="Flat 302, Shanti Apartments, Sector 21",
        landmark="SBI ATM",
        pincode=None,
        invalid_pincode="40002",
    )
    merged = merge_address_fields(pending, extract_address_fields("Sorry, it is 400021"))
    assert merged.line1 == "Flat 302, Shanti Apartments, Sector 21"
    assert merged.landmark == "SBI ATM"
    assert merged.pincode == "400021"
    assert merged.invalid_pincode is None


def test_uncertain_line1_returns_none() -> None:
    assert extract_address_fields("Sorry, it is").line1 is None
    assert extract_address_fields("Please deliver to office").line1 is None
    assert extract_address_fields("Landmark near SBI ATM").line1 is None


# 16 hand-written variants: reordered fields, no commas, no lead-in, no keywords
_HANDWRITTEN_VARIANTS: list[tuple[str, tuple[str | None, str | None, str | None, str | None]]] = [
    (
        "Flat 302 Shanti Apartments Sector 21 near SBI ATM 560038",
        ("Flat 302 Shanti Apartments Sector 21", "SBI ATM", "560038", None),
    ),
    (
        "House 14 2nd Cross Kamaraj Nagar Hanuman temple ke paas 411021",
        ("House 14 2nd Cross Kamaraj Nagar", "Hanuman temple", "411021", None),
    ),
    (
        "Plot 9 Lane 4 Shivaji Colony Reliance Fresh के पास 110016",
        ("Plot 9 Lane 4 Shivaji Colony", "Reliance Fresh", "110016", None),
    ),
    (
        "B-17 Green Park Extension Hanuman temple அருகில் 600020",
        ("B-17 Green Park Extension", "Hanuman temple", "600020", None),
    ),
    (
        "560038, Flat 302, Shanti Apartments, Sector 21, near SBI ATM",
        ("Flat 302, Shanti Apartments, Sector 21", "SBI ATM", "560038", None),
    ),
    (
        "near SBI ATM, Flat 302, Shanti Apartments, Sector 21, 560038",
        ("Flat 302, Shanti Apartments, Sector 21", "SBI ATM", "560038", None),
    ),
    (
        "pincode 226010, Reliance Fresh ke paas, Flat 302, Shanti Apartments",
        ("Flat 302, Shanti Apartments", "Reliance Fresh", "226010", None),
    ),
    (
        "Plot 9 Lane 4 Shivaji Colony 110016",
        ("Plot 9 Lane 4 Shivaji Colony", None, "110016", None),
    ),
    (
        "B-17 Green Park Extension 400021",
        ("B-17 Green Park Extension", None, "400021", None),
    ),
    (
        "House 14, 2nd Cross, Kamaraj Nagar, pin-411021",
        ("House 14, 2nd Cross, Kamaraj Nagar", None, "411021", None),
    ),
    (
        "411021 B-17 Green Park Extension",
        ("B-17 Green Park Extension", None, "411021", None),
    ),
    (
        "पिनकोड 110016, Plot 9, Lane 4, Shivaji Colony, Reliance Fresh के पास",
        ("Plot 9, Lane 4, Shivaji Colony", "Reliance Fresh", "110016", None),
    ),
    (
        "பின்கோடு 600020, B-17, Green Park Extension, Hanuman temple அருகில்",
        ("B-17, Green Park Extension", "Hanuman temple", "600020", None),
    ),
    (
        "Flat 12B Tower 3 Lotus Residency opp City Mall 400076",
        ("Flat 12B Tower 3 Lotus Residency", "City Mall", "400076", None),
    ),
    (
        "Sorry, it is 400021",
        (None, None, "400021", None),
    ),
    (
        "Flat 302 Sector 21 near SBI ATM 41102",
        ("Flat 302 Sector 21", "SBI ATM", None, None),
    ),
]


@pytest.mark.parametrize("text,expected", _HANDWRITTEN_VARIANTS)
def test_handwritten_address_variants(text: str, expected: tuple) -> None:
    parsed = extract_address_fields(text)
    assert (parsed.line1, parsed.landmark, parsed.pincode, parsed.invalid_pincode) == expected


def test_is_safe_for_llm_fails_closed() -> None:
    # Unsafe when collecting address regardless of benign text
    assert is_safe_for_llm("Yes please", {"reason_code": "ADDRESS_ISSUE"}) is False
    assert is_safe_for_llm("Okay", {"collecting_address": True}) is False
    assert is_safe_for_llm("Hello", "collecting_address") is False

    # Unsafe when text contains address cues or 5-6+ digit numbers across 4 languages
    for unsafe_text in [
        "Flat 302 Sector 21",
        "My house is in Indiranagar colony",
        "Plot 9 Lane 4",
        "560038",
        "41102",
        "मेरा फ्लैट सेक्टर 21 में है",
        "என் வீடு காலனி அருகில் உள்ளது",
        "Call me on 9876543210",
    ]:
        assert is_safe_for_llm(unsafe_text) is False

    # Safe free text when not collecting an address
    assert is_safe_for_llm("Please reattempt tomorrow morning", {"reason_code": "FUTURE_DELIVERY_REQUESTED"}) is True
    assert is_safe_for_llm("Kal sham ko deliver kar dena") is True


def test_redact_pii_and_sanitize_metadata() -> None:
    msg = (
        "Call me at +91 98765 43210 or 9123456789. "
        "Deliver to Flat 302, Shanti Apartments, Sector 21, near SBI ATM, pincode 560038."
    )
    redacted = redact_pii(
        msg,
        known_phones=["9876543210"],
        known_addresses=["108, Civil Lines"],
    )
    assert "98765" not in redacted
    assert "9123456789" not in redacted
    assert "Flat 302" not in redacted
    assert "Shanti Apartments" not in redacted
    assert "[PHONE]" in redacted
    assert "[ADDRESS]" in redacted

    known_redacted = redact_pii(
        "My old address was 108, Civil Lines and number 9876543210",
        known_phones=["+91-9876543210"],
        known_addresses=["108, Civil Lines"],
    )
    assert "108, Civil Lines" not in known_redacted
    assert "9876543210" not in known_redacted
    assert "[ADDRESS]" in known_redacted
    assert "[PHONE]" in known_redacted

    meta = {
        "phone": "9876543210",
        "address": "Flat 302, Shanti Apartments",
        "api_key": "secret-123",
        "token": "tok-abc",
        "authorization": "Bearer secret",
        "nested": [
            {"line1": "B-17 Green Park", "note": "Customer called from 9876543210"}
        ],
    }
    clean = sanitize_metadata(meta, known_phones=["9876543210"])
    serialized = str(clean)
    assert "9876543210" not in serialized
    assert "secret-123" not in serialized
    assert "tok-abc" not in serialized
    assert "Bearer secret" not in serialized
    assert "Flat 302" not in serialized
    assert "B-17 Green Park" not in serialized
    assert clean["phone"] == "[REDACTED]"
    assert clean["api_key"] == "[REDACTED]"
    assert clean["nested"][0]["line1"] == "[REDACTED]"
    assert "[PHONE]" in clean["nested"][0]["note"]
