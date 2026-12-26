"""Unit tests for pure IST date, slot, and pincode validators."""

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pytest

from app.validators import get_valid_reattempt_dates, validate_pincode, validate_reattempt

IST = ZoneInfo("Asia/Kolkata")


def test_get_valid_reattempt_dates_excludes_sunday() -> None:
    # 2026-12-24 is Thursday -> Thu, Fri, Sat; 2026-12-27 is Sunday (excluded)
    now_thu = datetime(2026, 12, 24, 10, 0, tzinfo=IST)
    assert get_valid_reattempt_dates(now_thu) == [
        "2026-12-24",
        "2026-12-25",
        "2026-12-26",
    ]

    # 2026-12-27 is Sunday -> Sunday excluded; Mon, Tue, Wed allowed
    now_sun = datetime(2026, 12, 27, 10, 0, tzinfo=IST)
    assert get_valid_reattempt_dates(now_sun) == [
        "2026-12-28",
        "2026-12-29",
        "2026-12-30",
    ]


@pytest.mark.parametrize("hour", [9, 12, 14, 17, 20, 21])
@pytest.mark.parametrize("slot,cutoff", [("morning", 12), ("afternoon", 17), ("evening", 20)])
def test_today_slot_cutoffs(hour, slot, cutoff):
    now = datetime(2026, 12, 21, hour, tzinfo=IST)
    if hour >= cutoff:
        with pytest.raises(ValueError, match="passed"):
            validate_reattempt("2026-12-21", slot, now)
    else:
        validate_reattempt("2026-12-21", slot, now)
    validate_reattempt("2026-12-22", slot, now)
    assert ("2026-12-21" in get_valid_reattempt_dates(now)) == (hour < 20)


def test_today_slot_list_uses_ist_from_utc():
    before = datetime(2026, 12, 21, 14, 29, tzinfo=timezone.utc)
    assert "2026-12-21" in get_valid_reattempt_dates(before)
    validate_reattempt("2026-12-21", "evening", before)
    assert get_valid_reattempt_dates(before.replace(minute=30)) == [
        "2026-12-22", "2026-12-23", "2026-12-24"
    ]


def test_validate_reattempt_today_and_plus_3_allowed() -> None:
    # Monday 2026-12-21 IST -> Mon..Thu all non-Sunday
    now_mon = datetime(2026, 12, 21, 9, 0, tzinfo=IST)
    validate_reattempt("2026-12-21", "morning", now_ist=now_mon)
    validate_reattempt("2026-12-24", "evening", now_ist=now_mon)


def test_validate_reattempt_respects_ist_midnight_boundary_from_utc() -> None:
    # 2026-12-21 20:00 UTC is 2026-12-22 01:30 IST
    now_utc = datetime(2026, 12, 21, 20, 0, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match="before IST today"):
        validate_reattempt("2026-12-21", "morning", now_ist=now_utc)
    validate_reattempt("2026-12-22", "afternoon", now_ist=now_utc)


def test_validate_reattempt_rejects_yesterday_plus4_sunday_and_bad_slot() -> None:
    now_thu = datetime(2026, 12, 24, 9, 0, tzinfo=IST)

    with pytest.raises(ValueError, match="before IST today"):
        validate_reattempt("2026-12-23", "morning", now_ist=now_thu)

    now_mon = datetime(2026, 12, 21, 9, 0, tzinfo=IST)
    with pytest.raises(ValueError, match="more than 3 days"):
        validate_reattempt("2026-12-25", "morning", now_ist=now_mon)

    with pytest.raises(ValueError, match="Sunday"):
        validate_reattempt("2026-12-27", "morning", now_ist=now_thu)

    with pytest.raises(ValueError, match="Invalid slot"):
        validate_reattempt("2026-12-24", "midnight", now_ist=now_thu)

    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        validate_reattempt("24-12-2026", "morning", now_ist=now_thu)


def test_validate_pincode_valid_and_invalid() -> None:
    assert validate_pincode(" 400013 ") == "400013"

    for bad in ["40001", "4000134", "40001a", "", "   ", "१२३४५६"]:
        with pytest.raises(ValueError, match="6 digits"):
            validate_pincode(bad)
