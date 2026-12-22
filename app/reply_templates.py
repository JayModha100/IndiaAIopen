"""Application-owned customer replies. Never render model-authored text."""

import re
from typing import Any

from app.models import Shipment

VALID_LANGUAGES = frozenset({"en", "hi", "ta", "hinglish"})

_FORBIDDEN_PROMISE_REPLY_RE = re.compile(
    r"(?:"
    r"(?:we\s+will|we'll|i\s+will|can\s+give|approved|issuing|offering)\s+(?:you\s+)?(?:a\s+)?(?:refund|discount|cashback|free\s+delivery)"
    r"|\b\d+%\s*(?:off|discount)\b"
    r"|\b(?:guarantee|promise|approve|issue|provide|grant)\b.{0,30}\b(?:refund|discount|cashback|compensation)\b"
    r"|\b(?:we|i)(?:'ll| will| can) (?:waive|reimburse|compensate)\b|delivery is on us"
    r"|छूट\s*देंगे|रिफंड\s*देंगे|फ्री\s*डिलीवरी\s*देंगे"
    r"|தள்ளுபடி\s*தருகிறோம்|பணம்\s*திருப்பி\s*தருகிறோம்"
    r")",
    re.IGNORECASE,
)


def normalize_language(language: str | None) -> str:
    """Return normalized preferred language, defaulting to English."""
    if not language:
        return "en"
    lowered = language.strip().lower()
    if lowered in VALID_LANGUAGES:
        return lowered
    return "en"


def generate_opener(shipment: Shipment, language: str | None = None) -> str:
    """Generate a tailored, polite WhatsApp-style opener for the NDR reason_code."""
    lang = normalize_language(language or shipment.preferred_language)
    brand = shipment.brand or "Dellivery partner"
    awb = shipment.awb
    reason = shipment.reason_code

    openers: dict[str, dict[str, str]] = {
        "CUSTOMER_NOT_REACHABLE": {
            "en": f"Hi! Your {brand} COD order ({awb}) could not be delivered as you were unreachable. Which date (today to +3 days, Mon–Sat) and slot (morning/afternoon/evening) works for a re-attempt?",
            "hinglish": f"Namaste! Aapka {brand} COD order ({awb}) call/door par sampark na hone ke karan deliver nahi ho paya. Re-attempt ke liye kaunsi date aur slot (subah/dopahar/shaam) sahi rahega?",
            "hi": f"नमस्ते! आपका {brand} COD ऑर्डर ({awb}) संपर्क न हो पाने के कारण डिलीवर नहीं हो सका। पुनः डिलीवरी के लिए कृपया तिथि और समय (सुबह/दोपहर/शाम) बताएं।",
            "ta": f"வணக்கம்! உங்கள் {brand} COD ஆர்டர் ({awb}) தொடர்பு கொள்ள முடியாததால் டெலிவரி செய்யப்படவில்லை. மறு முயற்சிக்கு எந்த தேதி மற்றும் நேரம் (காலை/மதியம்/மாலை) வசதியாக இருக்கும்?",
        },
        "FUTURE_DELIVERY_REQUESTED": {
            "en": f"Hi! Your {brand} COD order ({awb}) is on hold for a future delivery. Please share your preferred date (today to +3 days, Mon–Sat) and slot (morning/afternoon/evening).",
            "hinglish": f"Namaste! Aapke {brand} COD order ({awb}) ke liye aapne baad ki delivery maangi thi. Kripya apni pasand ki date aur slot (subah/dopahar/shaam) batayein.",
            "hi": f"नमस्ते! आपके {brand} COD ऑर्डर ({awb}) की डिलीवरी आगे के लिए रोकी गई है। कृपया नई तिथि और समय (सुबह/दोपहर/शाम) बताएं।",
            "ta": f"வணக்கம்! உங்கள் {brand} COD ஆர்டர் ({awb}) பின்னர் டெலிவரிக்காக நிறுத்தப்பட்டுள்ளது. விருப்பமான தேதி மற்றும் நேரத்தை (காலை/மதியம்/மாலை) தெரிவிக்கவும்.",
        },
        "ADDRESS_ISSUE": {
            "en": f"Hi! We had an address issue delivering your {brand} order ({awb}). Please share your updated house/flat no., landmark, and 6-digit pincode so we can schedule delivery.",
            "hinglish": f"Namaste! Aapke {brand} order ({awb}) ke address mein dikkat aayi hai. Kripya apna sahi house/flat no., landmark aur 6-digit pincode batayein.",
            "hi": f"नमस्ते! आपके {brand} ऑर्डर ({awb}) के पते में समस्या के कारण डिलीवरी नहीं हो सकी। कृपया पूरा पता (मकान/फ्लैट नंबर), लैंडमार्क और 6-अंकीय पिनकोड साझा करें।",
            "ta": f"வணக்கம்! உங்கள் {brand} ஆர்டர் ({awb}) முகவரி பிரச்சனையால் டெலிவரி ஆகவில்லை. சரியான வீடு/பிளாட் எண், அருகிலுள்ள அடையாளம் மற்றும் 6 இலக்க பின்கோடு அனுப்பவும்.",
        },
        "COD_NOT_READY": {
            "en": f"Hi! Delivery of your {brand} COD order ({awb}) was missed as cash wasn't ready. Would you like to switch to prepaid online payment, or pick a new date and slot?",
            "hinglish": f"Namaste! Aapke {brand} COD order ({awb}) ke liye cash ready nahi tha. Kya aap online prepaid payment karna chahenge ya naya delivery slot schedule karein?",
            "hi": f"नमस्ते! आपके {brand} COD ऑर्डर ({awb}) के लिए नकद तैयार न होने से डिलीवरी नहीं हो पाई। क्या आप ऑनलाइन प्रीपेड भुगतान करना चाहेंगे या नई डिलीवरी स्लॉट चुनें?",
            "ta": f"வணக்கம்! உங்கள் {brand} COD ஆர்டர் ({awb}) பணம் தயாராக இல்லாததால் டெலிவரி ஆகவில்லை. ஆன்லைன் ப்ரீபெய்ட் முறையில் செலுத்த விரும்புகிறீர்களா அல்லது புதிய தேதி/நேரம் வேண்டுமா?",
        },
        "CUSTOMER_REFUSED": {
            "en": f"Hi! Your {brand} COD order ({awb}) was marked as refused at delivery. Please confirm if you'd like a re-attempt (share date & slot) or if we should cancel and return (RTO) it.",
            "hinglish": f"Namaste! Aapka {brand} COD order ({awb}) delivery par refuse mark hua hai. Kripya batayein: kya aapko re-attempt chahiye ya order cancel/return (RTO) karein?",
            "hi": f"नमस्ते! आपका {brand} COD ऑर्डर ({awb}) डिलीवरी पर अस्वीकृत दर्ज हुआ है। कृपया बताएं कि क्या आप पुनः डिलीवरी चाहते हैं या इसे रद्द/वापस (RTO) करें?",
            "ta": f"வணக்கம்! உங்கள் {brand} COD ஆர்டர் ({awb}) டெலிவரியில் மறுக்கப்பட்டதாக பதிவாகியுள்ளது. மறு முயற்சி வேண்டுமா அல்லது ஆர்டரை ரத்து/திருப்பி (RTO) அனுப்பலாமா?",
        },
    }
    templates = openers.get(reason, openers["CUSTOMER_NOT_REACHABLE"])
    return templates.get(lang, templates["en"])


def _msg(lang: str, mapping: dict[str, str]) -> str:
    return mapping.get(lang, mapping["en"])


def has_banned_promise(reply_text: str) -> bool:
    """Return True if reply text violates the no-refund/discount/free-delivery guardrail."""
    return bool(_FORBIDDEN_PROMISE_REPLY_RE.search(reply_text))


def enforce_no_promise_reply(reply_text: str, lang: str) -> str:
    """Block any reply that promises a refund, discount, cashback, or free delivery."""
    if not has_banned_promise(reply_text):
        return reply_text
    return no_promise(lang)


def no_promise(lang: str) -> str:
    return _msg(lang, {
        "en": "I cannot offer refunds, discounts, fee waivers, reimbursements or free delivery. Would you like another delivery attempt or a return (RTO)?",
        "hinglish": "Main refund, discount, fee waiver, reimbursement ya free delivery nahi de sakta. Re-attempt karein ya order wapas bhejein (RTO)?",
        "hi": "मैं रिफंड, छूट, शुल्क माफी, खर्च की भरपाई या मुफ्त डिलीवरी नहीं दे सकता। दोबारा डिलीवरी करवाएँ या ऑर्डर वापस भेजें (RTO)?",
        "ta": "பணம் திரும்ப வழங்குவது, தள்ளுபடி, கட்டண விலக்கு, செலவு ஈடு அல்லது இலவச டெலிவரி வழங்குவது இயலாது. மீண்டும் டெலிவரி செய்யலாமா அல்லது திருப்பி அனுப்பலாமா (RTO)?",
    })


def unclear(lang: str) -> str:
    return _msg(lang, {
        "en": "Could you clarify what you need for your delivery? I can help with a new slot, address correction, online payment or return.",
        "hinglish": "Delivery ke liye kya chahiye? Naya slot, address update, online payment ya return bataiye.",
        "hi": "कृपया बताएं कि डिलीवरी के लिए नया समय, पता बदलना, ऑनलाइन भुगतान या ऑर्डर वापस करना चाहते हैं।",
        "ta": "டெலிவரிக்கு புதிய நேரம், முகவரி மாற்றம், ஆன்லைன் கட்டணம் அல்லது திருப்பி அனுப்புதல் வேண்டுமா?",
    })


def valid_dates_prompt(lang: str, valid_dates: list[str], reason_msg: str = "") -> str:
    dates_str = ", ".join(valid_dates)
    prefix = f"{reason_msg} " if reason_msg else ""
    return _msg(
        lang,
        {
            "en": f"{prefix}Please pick a valid IST delivery date (today to +3 days, excluding Sunday): {dates_str}, along with a slot (morning, afternoon, or evening).",
            "hinglish": f"{prefix}Kripya Sunday chhodkar valid delivery date chunein ({dates_str}) aur slot batayein (subah, dopahar, ya shaam).",
            "hi": f"{prefix}कृपया रविवार छोड़कर मान्य डिलीवरी तिथि ({dates_str}) और समय (सुबह, दोपहर या शाम) चुनें।",
            "ta": f"{prefix}ஞாயிறு தவிர்த்து சரியான தேதி ({dates_str}) மற்றும் நேரத்தை (காலை, மதியம் அல்லது மாலை) தேர்வு செய்யவும்.",
        },
    )


def ask_confirmation(lang: str, action: dict[str, Any]) -> str:
    act = action.get("action")
    if act == "reattempt":
        d = action["date_str"]
        s = action["slot"]
        return _msg(
            lang,
            {
                "en": f"Please confirm: should I schedule your re-attempt for {d} ({s})?",
                "hinglish": f"Kripya confirm karein: kya main aapki delivery {d} ({s}) ke liye schedule kar doon?",
                "hi": f"कृपया पुष्टि करें: क्या मैं आपकी पुनः डिलीवरी {d} ({s}) के लिए शेड्यूल कर दूँ?",
                "ta": f"தயவுசெய்து உறுதிப்படுத்தவும்: {d} ({s}) அன்று மறு முயற்சி அமைக்கலாமா?",
            },
        )
    if act == "address_update":
        pin = action["pincode"]
        lm = action.get("landmark") or ""
        return _msg(
            lang,
            {
                "en": f"Please confirm updating your delivery address (landmark: {lm}, pincode: {pin})?",
                "hinglish": f"Kripya confirm karein: kya main updated address (landmark: {lm}, pincode: {pin}) save kar doon?",
                "hi": f"कृपया पुष्टि करें: क्या मैं नया पता (लैंडमार्क: {lm}, पिनकोड: {pin}) अपडेट कर दूँ?",
                "ta": f"தயவுசெய்து உறுதிப்படுத்தவும்: புதுப்பிக்கப்பட்ட முகவரி (அடையாளம்: {lm}, பின்கோடு: {pin}) சேமிக்கலாமா?",
            },
        )
    if act == "prepaid":
        return _msg(
            lang,
            {
                "en": "Please confirm: would you like me to switch this shipment to prepaid online payment?",
                "hinglish": "Kripya confirm karein: kya main is order ko prepaid online payment mein badal doon?",
                "hi": "कृपया पुष्टि करें: क्या मैं इस ऑर्डर को प्रीपेड ऑनलाइन भुगतान में बदल दूँ?",
                "ta": "தயவுசெய்து உறுதிப்படுத்தவும்: இந்த ஆர்டரை ஆன்லைன் ப்ரீபெய்டாக மாற்றலாமா?",
            },
        )
    return _msg(
        lang,
        {
            "en": "Please confirm: should I cancel this order and mark it for Return-to-Origin (RTO)?",
            "hinglish": "Kripya confirm karein: kya main is order ko cancel karke RTO mark kar doon?",
            "hi": "कृपया पुष्टि करें: क्या मैं इस ऑर्डर को रद्द करके वापस (RTO) दर्ज कर दूँ?",
            "ta": "தயவுசெய்து உறுதிப்படுத்தவும்: இந்த ஆர்டரை ரத்து செய்து திருப்பி அனுப்ப (RTO) பதிவு செய்யலாமா?",
        },
    )


def completed(lang: str, shipment: Shipment, outcome_action: str, pending_action: dict[str, Any]) -> str:
    confirm_replies = {
        "reattempt": {
            "en": f"Confirmed! Your {shipment.brand or 'order'} ({shipment.awb}) re-attempt is scheduled for {pending_action.get('date_str')} ({pending_action.get('slot')}).",
            "hinglish": f"Confirm ho gaya! Aapka order ({shipment.awb}) {pending_action.get('date_str')} ({pending_action.get('slot')}) ko re-attempt ke liye schedule ho gaya hai.",
            "hi": f"पुष्टि हो गई! आपका ऑर्डर ({shipment.awb}) {pending_action.get('date_str')} ({pending_action.get('slot')}) के लिए री-अटेम्प्ट शेड्यूल हो गया है।",
            "ta": f"உறுதி செய்யப்பட்டது! உங்கள் ஆர்டர் ({shipment.awb}) {pending_action.get('date_str')} ({pending_action.get('slot')}) மறு முயற்சிக்கு பதிவு செய்யப்பட்டது.",
        },
        "address_update": {
            "en": f"Confirmed! Your updated delivery address for {shipment.awb} has been saved.",
            "hinglish": f"Confirm ho gaya! Order {shipment.awb} ka updated address save ho gaya hai.",
            "hi": f"पुष्टि हो गई! ऑर्डर {shipment.awb} का नया पता अपडेट कर दिया गया है।",
            "ta": f"உறுதி செய்யப்பட்டது! ஆர்டர் {shipment.awb} க்கான புதிய முகவரி சேமிக்கப்பட்டது.",
        },
        "prepaid": {
            "en": f"Confirmed! Your order ({shipment.awb}) has been switched to prepaid online payment.",
            "hinglish": f"Confirm ho gaya! Aapka order ({shipment.awb}) prepaid online payment mein update ho gaya hai.",
            "hi": f"पुष्टि हो गई! आपका ऑर्डर ({shipment.awb}) प्रीपेड ऑनलाइन भुगतान में बदल दिया गया है।",
            "ta": f"உறுதி செய்யப்பட்டது! உங்கள் ஆர்டர் ({shipment.awb}) ஆன்லைன் ப்ரீபெய்டாக மாற்றப்பட்டது.",
        },
        "rto": {
            "en": f"Confirmed! Your order ({shipment.awb}) has been cancelled and marked for return (RTO).",
            "hinglish": f"Confirm ho gaya! Aapka order ({shipment.awb}) cancel karke RTO mark kar diya gaya hai.",
            "hi": f"पुष्टि हो गई! आपका ऑर्डर ({shipment.awb}) रद्द करके वापसी (RTO) के लिए दर्ज कर दिया गया है।",
            "ta": f"உறுதி செய்யப்பட்டது! உங்கள் ஆர்டர் ({shipment.awb}) ரத்து செய்யப்பட்டு திருப்பி அனுப்ப (RTO) பதிவு செய்யப்பட்டது.",
        },
    }
    return _msg(lang, confirm_replies[outcome_action])


def clarify_delivery(lang: str) -> str:
    return _msg(
        lang,
        {
            "en": "Please let me know how you'd like to proceed with your delivery.",
            "hinglish": "Kripya batayein ki aap apni delivery kaise aage badhana chahenge.",
            "hi": "कृपया बताएं कि आप अपनी डिलीवरी को कैसे आगे बढ़ाना चाहते हैं।",
            "ta": "உங்கள் டெலிவரியை எப்படி தொடர விரும்புகிறீர்கள் என தெரிவிக்கவும்.",
        },
    )


def escalated_ops(lang: str) -> str:
    return _msg(
        lang,
        {
            "en": "Your request is not confirmed yet due to a temporary system delay. Our operations team has been notified to complete it for you.",
            "hinglish": "System delay ke karan aapka request abhi confirm nahi hua hai. Humari operations team ko notify kar diya gaya hai.",
            "hi": "तकनीकी देरी के कारण आपका अनुरोध अभी पक्का नहीं हो पाया है। हमारी ऑपरेशंस टीम इसे पूरा करने के लिए सूचित कर दी गई है।",
            "ta": "தற்காலிக தாமதம் காரணமாக உங்கள் கோரிக்கை இன்னும் உறுதிப்படுத்தப்படவில்லை. எங்கள் செயல்பாட்டுக் குழுவிற்கு தகவல் அளிக்கப்பட்டுள்ளது.",
        },
    )


def invalid_pincode(lang: str, pin: str) -> str:
    return _msg(
        lang,
        {
            "en": f"The pincode '{pin}' appears invalid. Please share a valid 6-digit Indian pincode.",
            "hinglish": f"Pincode '{pin}' sahi nahi lag raha (5 digits). Kripya sahi 6-digit pincode batayein.",
            "hi": f"पिनकोड '{pin}' अमान्य है। कृपया 6 अंकों का सही पिनकोड साझा करें।",
            "ta": f"பின்கோடு '{pin}' தவறானது. தயவுசெய்து சரியான 6 இலக்க பின்கோடை அனுப்பவும்.",
        },
    )


def pincode_check_failed(lang: str) -> str:
    return _msg(
        lang,
        {
            "en": "We could not verify pincode serviceability right now. Our operations team will follow up shortly.",
            "hinglish": "Abhi pincode check nahi ho paya. Humari operations team aapse jaldi sampark karegi.",
            "hi": "अभी पिनकोड सेवा जांच नहीं हो पाई। हमारी ऑपरेशंस टीम जल्द ही आपसे संपर्क करेगी।",
            "ta": "பின்கோடு சேவையை இப்போது சரிபார்க்க முடியவில்லை. எங்கள் குழு விரைவில் தொடர்பு கொள்ளும்.",
        },
    )


def unserviceable_pincode(lang: str, pin: str) -> str:
    return _msg(
        lang,
        {
            "en": f"Sorry, we do not deliver to pincode {pin}. Please share another serviceable 6-digit pincode or let me know if you'd like to return (RTO) the order.",
            "hinglish": f"Maaf kijiye, pincode {pin} par delivery available nahi hai. Kripya koi doosra serviceable 6-digit pincode dein ya batayein agar order return (RTO) karna hai.",
            "hi": f"क्षमा करें, पिनकोड {pin} पर डिलीवरी उपलब्ध नहीं है। कृपया कोई अन्य 6-अंकीय पिनकोड दें या बताएं कि क्या ऑर्डर वापस (RTO) करना है।",
            "ta": f"மன்னிக்கவும், பின்கோடு {pin} பகுதிக்கு டெலிவரி இல்லை. வேறு 6 இலக்க பின்கோடு தரவும் அல்லது ஆர்டரை திருப்பி (RTO) அனுப்பலாமா?",
        },
    )


def missing_street(lang: str) -> str:
    return _msg(
        lang,
        {
            "en": "Please share your house/flat number and street/colony name.",
            "hinglish": "Kripya apna house/flat number aur street/colony ka naam batayein.",
            "hi": "कृपया अपना मकान/फ्लैट नंबर और कॉलोनी/गली का नाम बताएं।",
            "ta": "தயவுசெய்து உங்கள் வீடு/பிளாட் எண் மற்றும் தெரு/காலனி பெயரை தெரிவிக்கவும்.",
        },
    )


def missing_landmark(lang: str) -> str:
    return _msg(
        lang,
        {
            "en": "Got the address. Please also share a nearby landmark.",
            "hinglish": "Address mil gaya. Kripya paas ka koi landmark bhi batayein.",
            "hi": "पता मिल गया है। कृपया पास का कोई लैंडमार्क भी बताएं।",
            "ta": "முகவரி கிடைத்தது. அருகிலுள்ள ஒரு அடையாளத்தையும் (landmark) தெரிவிக்கவும்.",
        },
    )


def missing_pincode(lang: str) -> str:
    return _msg(
        lang,
        {
            "en": "Please share your 6-digit delivery pincode.",
            "hinglish": "Kripya apna 6-digit delivery pincode batayein.",
            "hi": "कृपया अपना 6 अंकों का पिनकोड बताएं।",
            "ta": "தயவுசெய்து உங்கள் 6 இலக்க பின்கோடை தெரிவிக்கவும்.",
        },
    )


def opt_out(lang: str) -> str:
    return _msg(
        lang,
        {
            "en": "You have been opted out. We will not send you any further messages.",
            "hinglish": "Aapko opt-out kar diya gaya hai. Ab aapko koi aur message nahi bheja jayega.",
            "hi": "आपको ऑप्ट-आउट कर दिया गया है। अब आपको आगे कोई संदेश नहीं भेजा जाएगा।",
            "ta": "நீங்கள் விலக்கப்பட்டுள்ளீர்கள். இனி உங்களுக்கு எந்த செய்தியும் அனுப்பப்படாது.",
        },
    )


def close_politely(lang: str) -> str:
    return _msg(
        lang,
        {
            "en": "I understand your frustration and apologize for the inconvenience. I'm closing this chat now — if you need assistance, please contact our support desk.",
            "hinglish": "Aapki pareshani ke liye maaf kijiye. Main yeh chat yahin band kar raha hoon — madad ke liye aap humari support team se sampark kar sakte hain.",
            "hi": "आपकी असुविधा के लिए क्षमा चाहते हैं। मैं यह चैट यहीं बंद कर रहा हूँ — सहायता के लिए आप हमारी सपोर्ट टीम से संपर्क कर सकते हैं।",
            "ta": "உங்கள் சிரமத்திற்கு வருந்துகிறோம். இந்த உரையாடலை இத்துடன் முடிக்கிறேன் — உதவிக்கு எங்கள் ஆதரவு குழுவைத் தொடர்பு கொள்ளலாம்.",
        },
    )


def already_updated(lang: str, shipment: Shipment) -> str:
    return _msg(
        lang,
        {
            "en": f"Your shipment ({shipment.awb}) has already been updated. Please share any new change if needed.",
            "hinglish": f"Aapka order ({shipment.awb}) pehle hi update ho chuka hai. Agar koi naya badlav chahiye toh batayein.",
            "hi": f"आपका ऑर्डर ({shipment.awb}) पहले ही अपडेट हो चुका है। यदि कोई नया बदलाव चाहिए तो बताएं।",
            "ta": f"உங்கள் ஆர்டர் ({shipment.awb}) ஏற்கனவே புதுப்பிக்கப்பட்டுள்ளது. புதிய மாற்றம் வேண்டுமெனில் தெரிவிக்கவும்.",
        },
    )


def nothing_to_confirm(lang: str) -> str:
    return _msg(
        lang,
        {
            "en": "Could you please share the specific date/slot, address, or action you would like to confirm?",
            "hinglish": "Kripya batayein ki aap kaunsi date/slot, address ya option confirm karna chahte hain?",
            "hi": "कृपया बताएं कि आप कौनसी तिथि/समय, पता या विकल्प कन्फर्म करना चाहते हैं?",
            "ta": "எந்த தேதி/நேரம், முகவரி அல்லது விருப்பத்தை உறுதிப்படுத்த விரும்புகிறீர்கள் என தெரிவிக்கவும்.",
        },
    )


def declined(lang: str) -> str:
    return _msg(
        lang,
        {
            "en": "No problem — nothing was updated yet. Please tell me what you'd prefer instead.",
            "hinglish": "Koi baat nahi — abhi kuch update nahi hua hai. Kripya batayein aapko kya badlav chahiye.",
            "hi": "कोई बात नहीं — अभी कुछ अपडेट नहीं किया गया है। कृपया बताएं कि आप क्या बदलाव चाहते हैं।",
            "ta": "பரவாயில்லை — இன்னும் எதுவும் மாற்றப்படவில்லை. நீங்கள் விரும்பும் மாற்றத்தைத் தெரிவிக்கவும்.",
        },
    )


def ask_preference(lang: str) -> str:
    return _msg(
        lang,
        {
            "en": "Please tell me the delivery date & slot, updated address, prepaid option, or cancellation you'd like.",
            "hinglish": "Kripya apni delivery date aur slot, naya address, prepaid option ya cancel request batayein.",
            "hi": "कृपया अपनी डिलीवरी तिथि/समय, नया पता, प्रीपेड या रद्द करने का विकल्प बताएं।",
            "ta": "உங்கள் டெலிவரி தேதி/நேரம், புதிய முகவரி, ப்ரீபெய்ட் அல்லது ரத்து விருப்பத்தை தெரிவிக்கவும்.",
        },
    )


def ask_address(lang: str) -> str:
    return _msg(
        lang,
        {
            "en": "Please share your updated delivery address (house/flat number, landmark, and 6-digit pincode).",
            "hinglish": "Kripya apna naya address (house/flat number, landmark aur 6-digit pincode) batayein.",
            "hi": "कृपया अपना नया पता (मकान/फ्लैट नंबर, लैंडमार्क और 6-अंकीय पिनकोड) बताएं।",
            "ta": "தயவுசெய்து உங்கள் புதிய முகவரியை (வீடு/பிளாட் எண், அருகிலுள்ள அடையாளம் மற்றும் 6 இலக்க பின்கோடு) அனுப்பவும்.",
        },
    )


def conflicting_options(lang: str) -> str:
    return _msg(
        lang,
        {
            "en": "I noticed conflicting or multiple options.",
            "hinglish": "Aapke message mein ek se zyada ya alag options dikh rahe hain.",
            "hi": "आपके संदेश में एक से अधिक या परस्पर विरोधी विकल्प हैं।",
            "ta": "உங்கள் செய்தியில் ஒன்றுக்கு மேற்பட்ட அல்லது முரணான விருப்பங்கள் உள்ளன.",
        },
    )


def ask_slot(lang: str, date: str) -> str:
    return _msg(
        lang,
        {
            "en": f"Got {date}. Which delivery slot works best: morning, afternoon, or evening?",
            "hinglish": f"{date} note kar liya hai. Kaunsa slot sahi rahega: subah, dopahar, ya shaam?",
            "hi": f"{date} नोट कर लिया है। कृपया समय चुनें: सुबह, दोपहर या शाम?",
            "ta": f"{date} குறிக்கப்பட்டது. எந்த நேரம் வசதியாக இருக்கும்: காலை, மதியம் அல்லது மாலை?",
        },
    )


def slot_received(lang: str, slot: str) -> str:
    return _msg(
        lang,
        {
            "en": f"Got the {slot} slot.",
            "hinglish": f"{slot} slot note kar liya hai.",
            "hi": f"{slot} स्लॉट नोट कर लिया है।",
            "ta": f"{slot} நேரம் குறிக்கப்பட்டது.",
        },
    )


def redirect(lang: str, shipment: Shipment) -> str:
    return _msg(
        lang,
        {
            "en": f"I can help only with your {shipment.brand or 'Dellivery'} delivery ({shipment.awb}). Would you like to schedule a re-attempt (date & slot), update your address, switch to prepaid, or cancel (RTO)?",
            "hinglish": f"Main sirf aapke {shipment.brand or 'Dellivery'} order ({shipment.awb}) ki delivery mein madad kar sakta hoon. Kripya re-attempt date/slot, naya address, prepaid ya cancel option batayein.",
            "hi": f"मैं केवल आपके {shipment.brand or 'Dellivery'} ऑर्डर ({shipment.awb}) की डिलीवरी में सहायता कर सकता हूँ। कृपया री-अटेम्प्ट तिथि/समय, नया पता, प्रीपेड या रद्द विकल्प बताएं।",
            "ta": f"உங்கள் {shipment.brand or 'Dellivery'} ஆர்டர் ({shipment.awb}) டெலிவரிக்கு மட்டுமே உதவ முடியும். மறு முயற்சி தேதி/நேரம், புதிய முகவரி, ப்ரீபெய்ட் அல்லது ரத்து விருப்பத்தைத் தெரிவிக்கவும்.",
        },
    )


def reminder(lang: str, shipment: Shipment) -> str:
    return _msg(
        lang,
        {
            "en": f"Reminder: Please reply regarding your {shipment.brand or 'Dellivery'} order ({shipment.awb}) so we can arrange delivery or update your preferences.",
            "hinglish": f"Reminder: Kripya apne {shipment.brand or 'Dellivery'} order ({shipment.awb}) ke liye reply karein taaki hum delivery arrange kar sakein.",
            "hi": f"अनुस्मारक: कृपया अपने {shipment.brand or 'Dellivery'} ऑर्डर ({shipment.awb}) के लिए उत्तर दें ताकि हम डिलीवरी की व्यवस्था कर सकें।",
            "ta": f"நினைவூட்டல்: உங்கள் {shipment.brand or 'Dellivery'} ஆர்டர் ({shipment.awb}) டெலிவரிக்காக தயவுசெய்து பதிலளிக்கவும்.",
        },
    )
