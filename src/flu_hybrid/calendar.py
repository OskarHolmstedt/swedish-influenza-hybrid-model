"""Calendar features: seasonal harmonics and Swedish school-holiday flags.

All features are computed from the date alone, so the model needs no data
beyond the hub's own files.
"""

from __future__ import annotations

import math
from datetime import date, timedelta
from functools import lru_cache

N_HARMONICS = 4
N_HOLIDAY_FLAGS = 7
N_CALENDAR_FEATURES = N_HARMONICS + N_HOLIDAY_FLAGS


def easter_sunday(year: int) -> date:
    """Gregorian Easter Sunday (anonymous Gregorian algorithm)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = (h + l - 7 * m + 114) % 31 + 1
    return date(year, month, day)


def harmonics(day: date) -> tuple[float, float, float, float]:
    """One- and two-cycle-per-year sine and cosine of the day of year."""
    angle = 2 * math.pi * day.timetuple().tm_yday / 365.25
    return math.sin(angle), math.cos(angle), math.sin(2 * angle), math.cos(2 * angle)


@lru_cache(maxsize=None)
def calendar_features(day: date) -> tuple[float, ...]:
    """Four seasonal harmonics followed by seven holiday indicators."""
    week = day.isocalendar()[1]
    easter = easter_sunday(day.year)
    christmas = (day.month == 12 and day.day >= 21) or (day.month == 1 and day.day <= 7)
    summer = (6, 12) <= (day.month, day.day) <= (8, 18)
    return (
        *harmonics(day),
        float(christmas),
        float(week == 7), float(week == 8), float(week == 9),  # sportlov differs by region
        float(easter - timedelta(days=2) <= day <= easter + timedelta(days=5)),
        float(week == 44),  # höstlov
        float(summer),
    )


def season_start(day: date) -> date:
    """The Sunday ending ISO week 35 that opens the influenza season containing day."""
    year = day.isocalendar()[0]
    start = date.fromisocalendar(year, 35, 7)
    return start if start <= day else date.fromisocalendar(year - 1, 35, 7)


def season_label(reference_date: date) -> str:
    """Hub season of a forecast round, e.g. '2026-27' for 2026-07-01 to 2027-06-30."""
    first = reference_date.year if reference_date.month >= 7 else reference_date.year - 1
    return f"{first}-{(first + 1) % 100:02d}"
