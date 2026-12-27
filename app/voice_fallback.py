"""Self-contained interactive outbound voice IVR fallback for NDR non-responders."""

from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from sqlalchemy.orm import Session

import app.config as config_module
from app.agent import _load_pending_action, handle_customer_message
from app.llm_client import GeminiLLMClient
from app.models import Conversation, Shipment
from app.privacy_policy import is_safe_voice_prompt
from app.reply_templates import ask_confirmation, normalize_language
from app.state_store import (
    RESOLVED_SHIPMENT_STATUSES,
    TERMINAL_CONVERSATION_STATES,
    append_timeline_event,
    is_phone_opted_out,
)
from app.tms_client import TMSClient
from app.validators import get_valid_reattempt_dates

# In-memory IVR stage per conversation_id (zero DB schema changes).
_VOICE_SESSIONS: dict[str, dict[str, Any]] = {}


def reset_voice_sessions() -> None:
    """Clear tracked voice IVR stage state (for isolated unit tests)."""
    _VOICE_SESSIONS.clear()


def _bcp47_for_language(lang: str) -> str:
    if lang == "hi":
        return "hi-IN"
    if lang == "ta":
        return "ta-IN"
    return "en-IN"


def _now_ist(now_ist: datetime | None = None) -> datetime:
    tz = ZoneInfo(config_module.settings.app_timezone)
    if now_ist is None:
        return datetime.now(tz)
    if now_ist.tzinfo is None:
        return now_ist.replace(tzinfo=tz)
    return now_ist.astimezone(tz)


def _next_full_slot_date(now_ist: datetime | None = None) -> str:
    """Pick the nearest valid IST Mon-Sat date where morning/afternoon/evening are all open."""
    now = _now_ist(now_ist)
    dates = get_valid_reattempt_dates(now)
    today_iso = now.date().isoformat()
    if len(dates) > 1 and dates[0] == today_iso and now.hour >= 12:
        return dates[1]
    return dates[0]


def _format_spoken_date(date_str: str) -> str:
    try:
        dt = datetime.strptime(date_str, "%Y-%m-%d").date()
        return dt.strftime("%A, %d %b")
    except ValueError:
        return date_str


def _safe_spoken_text(
    lang: str,
    text: str,
    *,
    known_phones: tuple[str, ...] = (),
    known_addresses: tuple[str, ...] = (),
    awb: str | None = None,
) -> str:
    if is_safe_voice_prompt(
        text,
        known_phones=known_phones,
        known_addresses=known_addresses,
        awb=awb,
        max_chars=600,
    ):
        return text.strip()
    if lang == "hi":
        return "कृपया 1 से 3 के बीच विकल्प चुनें या 9 दबाकर ऑप्ट आउट करें।"
    if lang == "ta":
        return "தயவுசெய்து 1 முதல் 3 வரை தேர்வு செய்யவும் அல்லது நிறுத்த 9 அழுத்தவும்."
    return "Please press 1, 2, 3, or 9 to continue."


def _main_menu_options(lang: str) -> list[dict[str, str]]:
    if lang == "hi":
        return [
            {"dtmf": "1", "label": "डिलीवरी रीशेड्यूल करें"},
            {"dtmf": "2", "label": "ऑनलाइन प्रीपेड भुगतान"},
            {"dtmf": "3", "label": "ऑर्डर रद्द करें"},
            {"dtmf": "9", "label": "कॉल और संदेश रोकें"},
        ]
    if lang == "ta":
        return [
            {"dtmf": "1", "label": "டெலிவரியை மாற்றவும்"},
            {"dtmf": "2", "label": "ஆன்லைன் ப்ரீபெய்ட்"},
            {"dtmf": "3", "label": "ஆர்டரை ரத்து செய்யவும்"},
            {"dtmf": "9", "label": "நிறுத்தவும் (STOP)"},
        ]
    return [
        {"dtmf": "1", "label": "Reschedule delivery"},
        {"dtmf": "2", "label": "Pay online (Prepaid)"},
        {"dtmf": "3", "label": "Cancel order (RTO)"},
        {"dtmf": "9", "label": "Opt out (STOP)"},
    ]


def _slot_menu_options(lang: str) -> list[dict[str, str]]:
    if lang == "hi":
        return [
            {"dtmf": "1", "label": "सुबह (Morning)"},
            {"dtmf": "2", "label": "दोपहर (Afternoon)"},
            {"dtmf": "3", "label": "शाम (Evening)"},
            {"dtmf": "9", "label": "ऑप्ट आउट"},
        ]
    if lang == "ta":
        return [
            {"dtmf": "1", "label": "காலை (Morning)"},
            {"dtmf": "2", "label": "மதியம் (Afternoon)"},
            {"dtmf": "3", "label": "மாலை (Evening)"},
            {"dtmf": "9", "label": "நிறுத்தவும் (STOP)"},
        ]
    return [
        {"dtmf": "1", "label": "Morning slot"},
        {"dtmf": "2", "label": "Afternoon slot"},
        {"dtmf": "3", "label": "Evening slot"},
        {"dtmf": "9", "label": "Opt out (STOP)"},
    ]


def _confirm_menu_options(lang: str) -> list[dict[str, str]]:
    if lang == "hi":
        return [
            {"dtmf": "1", "label": "पुष्टि करें"},
            {"dtmf": "2", "label": "रद्द करें / बदलें"},
            {"dtmf": "9", "label": "ऑप्ट आउट"},
        ]
    if lang == "ta":
        return [
            {"dtmf": "1", "label": "உறுதி செய்க"},
            {"dtmf": "2", "label": "ரத்து செய் / மாற்று"},
            {"dtmf": "9", "label": "நிறுத்தவும் (STOP)"},
        ]
    return [
        {"dtmf": "1", "label": "Confirm"},
        {"dtmf": "2", "label": "Cancel / Change"},
        {"dtmf": "9", "label": "Opt out (STOP)"},
    ]


def _greeting_spoken(lang: str, brand: str, awb: str) -> str:
    if lang == "hi":
        return (
            f"नमस्ते, यह आपके {brand} ऑर्डर, AWB {awb} के लिए डिलीवरी सहायता कॉल है। "
            "डिलीवरी रीशेड्यूल करने के लिए 1 दबाएं, ऑनलाइन प्रीपेड भुगतान के लिए 2 दबाएं, "
            "ऑर्डर रद्द करने के लिए 3 दबाएं, या ऑप्ट आउट करने के लिए 9 दबाएं।"
        )
    if lang == "ta":
        return (
            f"வணக்கம், இது உங்கள் {brand} ஆர்டர், AWB {awb} தொடர்பான டெலிவரி உதவி அழைப்பு. "
            "டெலிவரியை மாற்ற 1 அழுத்தவும், ஆன்லைன் ப்ரீபெய்டிற்கு 2 அழுத்தவும், "
            "ஆர்டரை ரத்து செய்ய 3 அழுத்தவும், அல்லது நிறுத்த 9 அழுத்தவும்."
        )
    return (
        f"Hello, this is an automated delivery support call for your {brand} order, AWB {awb}. "
        "Press 1 to reschedule delivery, press 2 to switch to prepaid online payment, "
        "press 3 to cancel the order, or press 9 to opt out."
    )


def _slot_menu_spoken(lang: str, slot_date: str) -> str:
    readable = _format_spoken_date(slot_date)
    if lang == "hi":
        return (
            f"अगली उपलब्ध डिलीवरी तिथि {readable} ({slot_date}) है। "
            "सुबह के लिए 1 दबाएं, दोपहर के लिए 2 दबाएं, शाम के लिए 3 दबाएं, या अपनी पसंद की तारीख और समय बोलें।"
        )
    if lang == "ta":
        return (
            f"அடுத்த கிடைக்கும் டெலிவரி தேதி {readable} ({slot_date}). "
            "காலை நேரத்திற்கு 1, மதியத்திற்கு 2, மாலை நேரத்திற்கு 3 அழுத்தவும், அல்லது விரும்பிய தேதியைப் பேசவும்."
        )
    return (
        f"Next available delivery date is {readable} ({slot_date}). "
        "Press 1 for morning, press 2 for afternoon, press 3 for evening, or speak any preferred date and slot."
    )


def _confirm_hint(lang: str) -> str:
    if lang == "hi":
        return "पुष्टि करने के लिए 1 दबाएं, या बदलने के लिए 2 दबाएं।"
    if lang == "ta":
        return "உறுதி செய்ய 1 அழுத்தவும், அல்லது மாற்ற 2 அழுத்தவும்."
    return "Press 1 to confirm, or press 2 to discard this request and hear other options."


def _main_hint(lang: str) -> str:
    if lang == "hi":
        return "रीशेड्यूल के लिए 1, प्रीपेड के लिए 2, रद्द करने के लिए 3, या ऑप्ट आउट के लिए 9 दबाएं।"
    if lang == "ta":
        return "மாற்ற 1, ப்ரீபெய்டிற்கு 2, ரத்து செய்ய 3, அல்லது நிறுத்த 9 அழுத்தவும்."
    return "Press 1 to reschedule, 2 for prepaid, 3 to cancel, or 9 to opt out."


def _opt_out_spoken(lang: str) -> str:
    if lang == "hi":
        return "आपको संदेश और कॉल से ऑप्ट आउट कर दिया गया है। धन्यवाद।"
    if lang == "ta":
        return "உங்கள் எண் அழைப்பு மற்றும் செய்திகளிலிருந்து நீக்கப்பட்டது. நன்றி."
    return "You have been opted out and will not be contacted again. Goodbye."


def _refusal_reason(
    session: Session, conv: Conversation, shipment: Shipment
) -> tuple[str, str] | None:
    if (
        conv.opted_out
        or shipment.status == "opted_out"
        or is_phone_opted_out(
            session, shipment.customer_phone, tenant_fingerprint=conv.tenant_fingerprint
        )
    ):
        return (
            "opted_out",
            "Customer phone has opted out; outbound voice call refused.",
        )
    if (
        conv.state in TERMINAL_CONVERSATION_STATES
        or shipment.status in RESOLVED_SHIPMENT_STATUSES
    ):
        return (
            "closed",
            "Conversation or shipment is already resolved/closed; outbound voice call refused.",
        )
    return None


def _localized_yes(lang: str) -> str:
    if lang == "hi":
        return "हाँ"
    if lang == "ta":
        return "ஆம்"
    return "Yes"


def _localized_prepaid(lang: str) -> str:
    if lang == "hi":
        return "ऑनलाइन भुगतान"
    if lang == "ta":
        return "ஆன்லைனில் செலுத்த"
    return "Pay online via prepaid"


def _localized_rto(lang: str) -> str:
    if lang == "hi":
        return "रद्द करें"
    if lang == "ta":
        return "ரத்து செய்யுங்கள்"
    return "Please cancel my order"


def _localized_slot_phrase(lang: str, slot_date: str, slot: str) -> str:
    if lang == "hi":
        slot_label = {"morning": "सुबह", "afternoon": "दोपहर", "evening": "शाम"}[slot]
        return f"{slot_date} {slot_label}"
    if lang == "ta":
        slot_label = {"morning": "காலை", "afternoon": "மதியம்", "evening": "மாலை"}[slot]
        return f"{slot_date} {slot_label}"
    return f"{slot_date} {slot}"


def _build_response(
    *,
    call_status: str,
    lang: str,
    spoken_text: str,
    stage: str,
    menu_options: list[dict[str, str]],
    conv_state: str,
    awb: str | None = None,
    known_phones: tuple[str, ...] = (),
    known_addresses: tuple[str, ...] = (),
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "call_status": call_status,
        "language": lang,
        "bcp47_lang": _bcp47_for_language(lang),
        "spoken_text": _safe_spoken_text(
            lang,
            spoken_text,
            known_phones=known_phones,
            known_addresses=known_addresses,
            awb=awb,
        ),
        "stage": stage,
        "menu_options": menu_options,
        "state": conv_state,
    }
    if extra:
        payload.update(extra)
    return payload


def _present_pending(conv: Conversation, shipment: Shipment, lang: str, *, replies=None):
    pending = _load_pending_action(conv)
    if not pending or pending.get("action") not in {"rto", "prepaid", "address_update", "reattempt"}:
        raise ValueError("Missing pending voice action")
    # Bind to the exact persisted version, without caching any address fields.
    action = pending["action"]
    if action == "address_update":
        question = {
            "hi": "क्या आप डिलीवरी का पता बदलना चाहते हैं?",
            "ta": "டெலிவரி முகவரி மாற்றத்தை உறுதிப்படுத்தவா?",
            "hinglish": "Kya aap delivery address update karna chahte hain?",
        }.get(lang, "Confirm the delivery address update?")
    else:
        question = ask_confirmation(lang, pending)
    phones, addresses = _known_pii(shipment)
    spoken = f"{question} {_confirm_hint(lang)}"
    result = _build_response(
        call_status="in_progress", lang=lang, spoken_text=spoken,
        stage="confirm_pending" if replies is None else "confirming",
        menu_options=_confirm_menu_options(lang), conv_state=conv.state,
        awb=conv.awb, known_phones=phones, known_addresses=addresses,
        extra={"replies": replies} if replies is not None else None,
    )
    if result["spoken_text"] != spoken:
        _VOICE_SESSIONS.pop(conv.id, None)
        raise ValueError("Cannot present voice confirmation safely")
    _VOICE_SESSIONS[conv.id] = {
        "stage": "confirm_pending", "action": action, "version": conv.version,
    }
    return result


def start_outbound_voice_call(
    session: Session,
    conversation_id: str,
    *,
    now_ist: datetime | None = None,
) -> dict[str, Any]:
    """Start an outbound IVR voice call for an active or non-responder conversation."""
    del now_ist  # Reserved for deterministic call context hooks.
    conv = session.get(Conversation, conversation_id)
    shipment = session.get(Shipment, conv.awb) if conv is not None else None
    if conv is None or shipment is None:
        raise ValueError("Conversation not found.")

    lang = normalize_language(conv.language or shipment.preferred_language)
    refusal = _refusal_reason(session, conv, shipment)
    if refusal is not None:
        reason_code, msg = refusal
        return _build_response(
            call_status="refused",
            lang=lang,
            spoken_text=msg,
            stage="refused",
            menu_options=[],
            conv_state=conv.state,
            extra={"reason": reason_code},
        )

    safe_brand = (shipment.brand or "Dellivery").strip() or "Dellivery"
    safe_awb = (shipment.awb or "").strip()
    confirming = conv.state == "awaiting_confirmation" and bool(conv.pending_action_json)

    bcp47 = _bcp47_for_language(lang)
    append_timeline_event(
        session,
        awb=conv.awb,
        event_type="voice_call_started",
        summary="Outbound voice call started",
        conversation_id=conv.id,
        metadata={"bcp47_lang": bcp47, "voice_stage": "confirm_pending" if confirming else "main"},
    )
    if confirming:
        return _present_pending(conv, shipment, lang)
    _VOICE_SESSIONS[conv.id] = {"stage": "main_menu", "action": None}

    return _build_response(
        call_status="in_progress",
        lang=lang,
        spoken_text=_greeting_spoken(lang, safe_brand, safe_awb),
        stage="main",
        menu_options=_main_menu_options(lang),
        conv_state=conv.state,
        awb=safe_awb,
        known_phones=tuple(p for p in (shipment.customer_phone,) if p),
        known_addresses=tuple(a for a in (shipment.address_line1, shipment.address_landmark) if a),
    )


def _known_pii(shipment: Shipment) -> tuple[tuple[str, ...], tuple[str, ...]]:
    phones = tuple(p for p in (shipment.customer_phone,) if isinstance(p, str) and p.strip())
    addrs = tuple(
        a for a in (shipment.address_line1, shipment.address_landmark)
        if isinstance(a, str) and a.strip()
    )
    return phones, addrs


def _finalize_after_agent(
    session: Session,
    conv: Conversation,
    shipment: Shipment,
    replies: list[str],
    *,
    fallback_lang: str,
    action_label: str | None = None,
) -> dict[str, Any]:
    session.refresh(conv)
    lang = normalize_language(conv.language or fallback_lang)
    known_phones, known_addresses = _known_pii(shipment)
    reply_body = " ".join(r.strip() for r in replies if isinstance(r, str) and r.strip())

    if conv.state == "awaiting_confirmation":
        return _present_pending(conv, shipment, lang, replies=replies)

    if conv.state in TERMINAL_CONVERSATION_STATES:
        _VOICE_SESSIONS.pop(conv.id, None)
        meta: dict[str, Any] = {"voice_stage": "completed"}
        if action_label:
            meta["action"] = action_label
        append_timeline_event(
            session,
            awb=conv.awb,
            event_type="voice_call_completed",
            summary="Outbound voice call completed",
            conversation_id=conv.id,
            metadata=meta,
        )
        spoken = reply_body or (_opt_out_spoken(lang) if conv.opted_out else "Thank you. Goodbye.")
        return _build_response(
            call_status="completed",
            lang=lang,
            spoken_text=spoken,
            stage="completed",
            menu_options=[],
            conv_state=conv.state,
            awb=conv.awb,
            known_phones=known_phones,
            known_addresses=known_addresses,
            extra={"replies": replies},
        )

    _VOICE_SESSIONS[conv.id] = {"stage": "main_menu", "action": None}
    spoken = f"{reply_body} {_main_hint(lang)}".strip()
    return _build_response(
        call_status="in_progress",
        lang=lang,
        spoken_text=spoken,
        stage="main",
        menu_options=_main_menu_options(lang),
        conv_state=conv.state,
        awb=conv.awb,
        known_phones=known_phones,
        known_addresses=known_addresses,
        extra={"replies": replies},
    )


async def handle_voice_input(
    session: Session,
    tms_client: TMSClient,
    llm_client: GeminiLLMClient | None,
    conversation_id: str,
    *,
    dtmf: str | None = None,
    speech_text: str | None = None,
    now_ist: datetime | None = None,
) -> dict[str, Any]:
    """Process customer DTMF keypress or speech transcript and route through agent."""
    conv = session.get(Conversation, conversation_id)
    shipment = session.get(Shipment, conv.awb) if conv is not None else None
    if conv is None or shipment is None:
        raise ValueError("Conversation not found.")

    lang = normalize_language(conv.language or shipment.preferred_language)
    refusal = _refusal_reason(session, conv, shipment)
    if refusal is not None:
        reason_code, msg = refusal
        _VOICE_SESSIONS.pop(conv.id, None)
        return _build_response(
            call_status="refused",
            lang=lang,
            spoken_text=msg,
            stage="refused",
            menu_options=[],
            conv_state=conv.state,
            extra={"reason": reason_code},
        )

    presented = _VOICE_SESSIONS.get(conv.id, {})
    current_stage = presented.get("stage", "main_menu")

    clean_dtmf = dtmf.strip() if isinstance(dtmf, str) else ""
    clean_speech = speech_text.strip() if isinstance(speech_text, str) else ""

    if clean_dtmf:
        meta_dtmf = {"voice_stage": current_stage}
        if clean_dtmf in {"1", "2", "3", "9"}:
            meta_dtmf["dtmf"] = clean_dtmf
        append_timeline_event(
            session,
            awb=conv.awb,
            event_type="voice_dtmf_received",
            summary="Voice IVR keypad input received",
            conversation_id=conv.id,
            metadata=meta_dtmf,
        )

        if clean_dtmf == "9":
            replies = await handle_customer_message(
                session, tms_client, llm_client, conv.id, "STOP", now_ist=now_ist
            )
            return _finalize_after_agent(
                session, conv, shipment, replies, fallback_lang=lang, action_label="opt_out"
            )

        if current_stage == "confirm_pending":
            if (conv.state != "awaiting_confirmation" or conv.version != presented["version"]
                    or (_load_pending_action(conv) or {}).get("action") != presented["action"]):
                return start_outbound_voice_call(session, conv.id)
            if clean_dtmf == "1":
                replies = await handle_customer_message(
                    session,
                    tms_client,
                    llm_client,
                    conv.id,
                    _localized_yes(lang),
                    now_ist=now_ist,
                    voice_version=presented["version"],
                )
                return _finalize_after_agent(session, conv, shipment, replies, fallback_lang=lang)
            if clean_dtmf == "2":
                replies = await handle_customer_message(
                    session, tms_client, llm_client, conv.id, "No wait", now_ist=now_ist,
                    voice_version=presented["version"],
                )
                return _finalize_after_agent(session, conv, shipment, replies, fallback_lang=lang)
            return _build_response(
                call_status="in_progress",
                lang=lang,
                spoken_text=_confirm_hint(lang),
                stage="confirming",
                menu_options=_confirm_menu_options(lang),
                conv_state=conv.state,
            )

        if current_stage == "slot_menu":
            slot_map = {"1": "morning", "2": "afternoon", "3": "evening"}
            if clean_dtmf in slot_map:
                slot = slot_map[clean_dtmf]
                slot_date = (
                    _VOICE_SESSIONS.get(conv.id, {}).get("slot_date")
                    or _next_full_slot_date(now_ist)
                )
                phrase = _localized_slot_phrase(lang, slot_date, slot)
                replies = await handle_customer_message(
                    session, tms_client, llm_client, conv.id, phrase, now_ist=now_ist
                )
                return _finalize_after_agent(session, conv, shipment, replies, fallback_lang=lang)
            slot_date = (
                _VOICE_SESSIONS.get(conv.id, {}).get("slot_date")
                or _next_full_slot_date(now_ist)
            )
            return _build_response(
                call_status="in_progress",
                lang=lang,
                spoken_text=_slot_menu_spoken(lang, slot_date),
                stage="slot_menu",
                menu_options=_slot_menu_options(lang),
                conv_state=conv.state,
                extra={"slot_date": slot_date},
            )

        # Main menu
        known_phones, known_addresses = _known_pii(shipment)
        if clean_dtmf == "1":
            if conv.state == "awaiting_confirmation":
                await handle_customer_message(
                    session, tms_client, None, conv.id, "No wait", now_ist=now_ist,
                    voice_version=conv.version,
                )
                session.refresh(conv)
                if conv.state != "awaiting_info":
                    return start_outbound_voice_call(session, conv.id)
            slot_date = _next_full_slot_date(now_ist)
            _VOICE_SESSIONS[conv.id] = {"stage": "slot_menu", "slot_date": slot_date}
            return _build_response(
                call_status="in_progress",
                lang=lang,
                spoken_text=_slot_menu_spoken(lang, slot_date),
                stage="slot_menu",
                menu_options=_slot_menu_options(lang),
                conv_state=conv.state,
                awb=conv.awb,
                known_phones=known_phones,
                known_addresses=known_addresses,
                extra={"slot_date": slot_date},
            )
        if clean_dtmf == "2":
            replies = await handle_customer_message(
                session,
                tms_client,
                llm_client,
                conv.id,
                _localized_prepaid(lang),
                now_ist=now_ist,
            )
            return _finalize_after_agent(session, conv, shipment, replies, fallback_lang=lang)
        if clean_dtmf == "3":
            replies = await handle_customer_message(
                session,
                tms_client,
                llm_client,
                conv.id,
                _localized_rto(lang),
                now_ist=now_ist,
            )
            return _finalize_after_agent(session, conv, shipment, replies, fallback_lang=lang)

        return _build_response(
            call_status="in_progress",
            lang=lang,
            spoken_text=_main_hint(lang),
            stage="main",
            menu_options=_main_menu_options(lang),
            conv_state=conv.state,
        )

    if clean_speech:
        append_timeline_event(
            session,
            awb=conv.awb,
            event_type="voice_speech_received",
            summary="Voice speech input received",
            conversation_id=conv.id,
            metadata={"voice_stage": current_stage},
        )
        replies = await handle_customer_message(
            session, tms_client, llm_client, conv.id, clean_speech, now_ist=now_ist
        )
        return _finalize_after_agent(session, conv, shipment, replies, fallback_lang=lang)

    if current_stage == "confirm_pending":
        return _build_response(
            call_status="in_progress",
            lang=lang,
            spoken_text=_confirm_hint(lang),
            stage="confirming",
            menu_options=_confirm_menu_options(lang),
            conv_state=conv.state,
        )
    if current_stage == "slot_menu":
        slot_date = (
            _VOICE_SESSIONS.get(conv.id, {}).get("slot_date")
            or _next_full_slot_date(now_ist)
        )
        return _build_response(
            call_status="in_progress",
            lang=lang,
            spoken_text=_slot_menu_spoken(lang, slot_date),
            stage="slot_menu",
            menu_options=_slot_menu_options(lang),
            conv_state=conv.state,
            extra={"slot_date": slot_date},
        )
    return _build_response(
        call_status="in_progress",
        lang=lang,
        spoken_text=_main_hint(lang),
        stage="main",
        menu_options=_main_menu_options(lang),
        conv_state=conv.state,
    )
