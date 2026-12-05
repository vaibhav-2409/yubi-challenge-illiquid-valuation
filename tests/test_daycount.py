from datetime import date

import pytest

from yubivaluation.daycount import DayCount, year_fraction


def test_act_365f():
    assert year_fraction(date(2024, 1, 1), date(2025, 1, 1), DayCount.ACT_365F) == pytest.approx(366 / 365)


def test_act_360():
    assert year_fraction(date(2024, 1, 1), date(2024, 7, 1), DayCount.ACT_360) == pytest.approx(182 / 360)


def test_30_360_basic():
    # 30/360 between equal days one year apart == 1.0
    assert year_fraction(date(2023, 3, 15), date(2024, 3, 15), DayCount.THIRTY_360) == pytest.approx(1.0)


def test_30_360_end_of_month_rule():
    # 31st collapses to 30th
    yf = year_fraction(date(2023, 1, 31), date(2023, 2, 28), DayCount.THIRTY_360)
    assert yf == pytest.approx(28 / 360)


def test_act_act_isda_leap_split():
    # Spanning 2023->2024 exercises the per-year ISDA split (2024 is leap).
    yf = year_fraction(date(2023, 7, 1), date(2024, 7, 1), DayCount.ACT_ACT_ISDA)
    assert yf == pytest.approx(184 / 365 + 182 / 366, rel=1e-9)


def test_zero_and_ordering():
    d = date(2024, 1, 1)
    assert year_fraction(d, d, DayCount.ACT_365F) == 0.0
    with pytest.raises(ValueError):
        year_fraction(date(2024, 2, 1), date(2024, 1, 1), DayCount.ACT_365F)
