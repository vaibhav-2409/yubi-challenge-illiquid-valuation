"""Fixed-income instrument model: fixed-coupon bonds.

The engine works in a continuous-compounding, year-fraction time domain. A bond
exposes its deterministic cash-flow schedule; pricing is a pure function of a
discount-factor provider, so the same instrument can be repriced off a risk-free
curve, a spread-shifted curve, or a flat yield without special-casing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq


@dataclass(frozen=True)
class Bond:
    """A fixed-rate coupon bond defined relative to the valuation date.

    Parameters
    ----------
    maturity:
        Time to maturity in years (year fraction from the valuation date).
    coupon_rate:
        Annual coupon rate as a decimal (e.g. ``0.05`` for 5%).
    frequency:
        Number of coupon payments per year (``0`` => zero-coupon bond).
    face:
        Redemption / notional amount.
    """

    maturity: float
    coupon_rate: float
    frequency: int = 2
    face: float = 100.0
    rating: int = 0  # 0 = govt/risk-free benchmark; 1..7 = AAA..B credit buckets
    sector: int = 0

    _times: np.ndarray = field(default=None, repr=False, compare=False)
    _amounts: np.ndarray = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.maturity <= 0:
            raise ValueError("maturity must be strictly positive")
        if self.frequency < 0:
            raise ValueError("frequency must be non-negative")
        if self.face <= 0:
            raise ValueError("face must be positive")

        if self.frequency == 0 or self.coupon_rate == 0.0:
            # Zero-coupon: single redemption cash flow.
            times = np.array([self.maturity], dtype=float)
            amounts = np.array([self.face], dtype=float)
        else:
            step = 1.0 / self.frequency
            coupon = self.face * self.coupon_rate * step
            # Build coupon dates backwards from maturity so the schedule is
            # anchored on the (known) redemption date.
            n = int(np.floor(self.maturity / step + 1e-9))
            times = self.maturity - step * np.arange(n, -1, -1)
            times = times[times > 1e-12]
            amounts = np.full(times.shape, coupon, dtype=float)
            amounts[-1] += self.face  # redemption with final coupon
        object.__setattr__(self, "_times", times)
        object.__setattr__(self, "_amounts", amounts)

    # ------------------------------------------------------------------ #
    @property
    def times(self) -> np.ndarray:
        """Cash-flow times (years from valuation date), ascending."""
        return self._times

    @property
    def amounts(self) -> np.ndarray:
        """Cash-flow amounts aligned with :pyattr:`times`."""
        return self._amounts

    # ------------------------------------------------------------------ #
    def price_from_discount_factors(self, discount_factors: np.ndarray) -> float:
        """Dirty price given discount factors evaluated at :pyattr:`times`."""
        df = np.asarray(discount_factors, dtype=float)
        if df.shape != self._times.shape:
            raise ValueError("discount factor vector shape mismatch")
        return float(np.dot(self._amounts, df))

    def price_from_zero_rates(self, zero_rates: np.ndarray, spread: float = 0.0) -> float:
        """Price from continuously-compounded zero rates (+ optional spread)."""
        z = np.asarray(zero_rates, dtype=float)
        df = np.exp(-(z + spread) * self._times)
        return self.price_from_discount_factors(df)

    def price_from_flat_yield(self, y: float) -> float:
        """Price under a flat continuously-compounded yield ``y``."""
        df = np.exp(-y * self._times)
        return self.price_from_discount_factors(df)

    def yield_to_maturity(self, price: float, lo: float = -0.5, hi: float = 2.0) -> float:
        """Continuously-compounded YTM that reprices the bond to ``price``.

        Solved with Brent's method; guaranteed to satisfy the price<->yield
        inverse-parity invariant to solver tolerance.
        """
        if price <= 0:
            raise ValueError("price must be positive")

        def obj(y: float) -> float:
            return self.price_from_flat_yield(y) - price

        f_lo, f_hi = obj(lo), obj(hi)
        if f_lo * f_hi > 0:
            raise ValueError("yield not bracketed; price outside admissible range")
        return float(brentq(obj, lo, hi, xtol=1e-12, rtol=1e-14, maxiter=200))
