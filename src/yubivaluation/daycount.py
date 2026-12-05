"""Day-count conventions for fixed-income cash-flow scheduling.

Only the conventions actually required by the pricing core are implemented, each
following the market-standard definition. Year fractions are returned as floats
so the rest of the engine can operate in a single continuous-time domain.
"""

from __future__ import annotations

from datetime import date
from enum import Enum


class DayCount(str, Enum):
    """Supported day-count conventions."""

    ACT_365F = "ACT/365F"
    ACT_360 = "ACT/360"
    THIRTY_360 = "30/360"
    ACT_ACT_ISDA = "ACT/ACT"


def _days_act(start: date, end: date) -> int:
    return (end - start).days


def _days_30_360(start: date, end: date) -> int:
    """US (NASD) 30/360 day count."""
    d1, d2 = start.day, end.day
    if d1 == 31:
        d1 = 30
    if d2 == 31 and d1 == 30:
        d2 = 30
    return 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)


def _is_leap(year: int) -> bool:
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def year_fraction(start: date, end: date, convention: DayCount) -> float:
    """Return the accrual year fraction between ``start`` and ``end``.

    ``ACT/ACT`` follows the ISDA split across calendar years (actual days in
    each year divided by that year's actual day count).
    """
    if end < start:
        raise ValueError("end date must not precede start date")
    if end == start:
        return 0.0

    if convention == DayCount.ACT_365F:
        return _days_act(start, end) / 365.0
    if convention == DayCount.ACT_360:
        return _days_act(start, end) / 360.0
    if convention == DayCount.THIRTY_360:
        return _days_30_360(start, end) / 360.0
    if convention == DayCount.ACT_ACT_ISDA:
        if start.year == end.year:
            denom = 366.0 if _is_leap(start.year) else 365.0
            return _days_act(start, end) / denom
        total = 0.0
        # stub in the first (partial) year
        y_end = date(start.year + 1, 1, 1)
        denom = 366.0 if _is_leap(start.year) else 365.0
        total += _days_act(start, y_end) / denom
        # whole years in between
        total += end.year - start.year - 1
        # stub in the final (partial) year
        y_start = date(end.year, 1, 1)
        denom = 366.0 if _is_leap(end.year) else 365.0
        total += _days_act(y_start, end) / denom
        return total

    raise ValueError(f"unsupported day-count convention: {convention}")
