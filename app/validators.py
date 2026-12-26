"""Pure IST date, slot, and Indian pincode validators."""

from datetime import date, datetime, timedelta
import re
from zoneinfo import ZoneInfo

from app.config import settings

_SLOT_CUTOFF_HOUR = {"morning": 12, "afternoon": 17, "evening": 20}
VALID_SLOTS: frozenset[str] = frozenset(_SLOT_CUTOFF_HOUR)
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_PINCODE_RE = re.compile(r"^[0-9]{6}$")
_MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}
_MONTH_WORDS = "|".join(sorted(_MONTH_MAP, key=len, reverse=True))
_NATURAL_DATE_RE = re.compile(
    rf"(?:\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH_WORDS})\b"
    rf"|\b({_MONTH_WORDS})\s+(\d{{1,2}})(?:st|nd|rd|th)?\b)",
    re.IGNORECASE,
)


def find_natural_dates(text: str, now_ist: datetime | None = None) -> list[str]:
    """Extract ordinal+month calendar dates (e.g. '28th december', 'dec 28') as YYYY-MM-DD."""
    if not isinstance(text, str) or not text.strip():
        return []
    now = _to_ist(now_ist)
    ref_year = now.year
    ref_month = now.month
    results: list[str] = []
    for match in _NATURAL_DATE_RE.finditer(text):
        day_str = match.group(1) or match.group(4)
        month_str = match.group(2) or match.group(3)
        if not day_str or not month_str:
            continue
        day = int(day_str)
        month = _MONTH_MAP.get(month_str.lower())
        if month is None:
            continue
        year = ref_year + 1 if (ref_month >= 11 and month <= 2) else ref_year
        try:
            parsed = date(year, month, day)
        except ValueError:
            continue
        results.append(parsed.isoformat())
    return results


def parse_natural_date(text: str, now_ist: datetime | None = None) -> str | None:
    """Return a single YYYY-MM-DD from ISO or natural day+month formats, else None."""
    if not isinstance(text, str) or not text.strip():
        return None
    stripped = text.strip()
    if _DATE_RE.fullmatch(stripped):
        try:
            datetime.strptime(stripped, "%Y-%m-%d")
            return stripped
        except ValueError:
            return None
    matches = find_natural_dates(stripped, now_ist=now_ist)
    return matches[0] if len(set(matches)) == 1 else None


def _get_ist_tz() -> ZoneInfo:
    """Return the configured application timezone (Asia/Kolkata by default)."""
    return ZoneInfo(settings.app_timezone)


def _to_ist(now_ist: datetime | None = None) -> datetime:
    """Normalize an optional datetime to the configured IST timezone."""
    tz = _get_ist_tz()
    if now_ist is None:
        return datetime.now(tz)
    if now_ist.tzinfo is None:
        return now_ist.replace(tzinfo=tz)
    return now_ist.astimezone(tz)


def get_valid_reattempt_dates(now_ist: datetime | None = None) -> list[str]:
    """Return valid YYYY-MM-DD dates from IST today through +3 days, excluding Sundays."""
    now = _to_ist(now_ist)
    today_ist = now.date()
    valid_dates: list[str] = []
    first_offset = 1 if now.hour >= _SLOT_CUTOFF_HOUR["evening"] else 0
    for offset in range(first_offset, 4):
        candidate = today_ist + timedelta(days=offset)
        if candidate.weekday() != 6:  # 6 == Sunday
            valid_dates.append(candidate.isoformat())
    return valid_dates


def validate_reattempt(
    date_str: str,
    slot: str,
    now_ist: datetime | None = None,
) -> None:
    """Validate re-attempt date (IST today..+3 days, non-Sunday) and slot."""
    if not isinstance(date_str, str) or not _DATE_RE.fullmatch(date_str.strip()):
        raise ValueError("Re-attempt date must be in YYYY-MM-DD format.")

    clean_date = date_str.strip()
    try:
        parsed_date = datetime.strptime(clean_date, "%Y-%m-%d").date()
    except ValueError as exc:
        raise ValueError(f"Invalid calendar date: {clean_date}") from exc

    now = _to_ist(now_ist)
    today_ist = now.date()
    max_date = today_ist + timedelta(days=3)

    if parsed_date < today_ist:
        raise ValueError(
            f"Re-attempt date {clean_date} cannot be before IST today ({today_ist.isoformat()})."
        )
    if parsed_date > max_date:
        raise ValueError(
            f"Re-attempt date {clean_date} cannot be more than 3 days after IST today ({max_date.isoformat()})."
        )
    if parsed_date.weekday() == 6:
        raise ValueError(f"Re-attempt date {clean_date} cannot be a Sunday.")

    if not isinstance(slot, str) or slot not in VALID_SLOTS:
        allowed = ", ".join(sorted(VALID_SLOTS))
        raise ValueError(f"Invalid slot {slot!r}. Must be one of: {allowed}.")
    if parsed_date == today_ist and now.hour >= _SLOT_CUTOFF_HOUR[slot]:
        raise ValueError(f"Today's {slot} slot has already passed in IST.")


def validate_pincode(pincode: str) -> str:
    """Strip whitespace and validate a 6-digit Indian pincode."""
    if not isinstance(pincode, str):
        raise ValueError("Pincode must be a 6-digit string.")
    cleaned = pincode.strip()
    if not _PINCODE_RE.fullmatch(cleaned):
        raise ValueError("Pincode must be exactly 6 digits.")
    return cleaned
