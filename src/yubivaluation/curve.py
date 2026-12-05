"""Risk-free zero-coupon curve: Nelson-Siegel-Svensson (NSS) parameterisation.

The NSS form gives a smooth, parsimonious (6-parameter) term structure that is
differentiable everywhere and extrapolates sensibly beyond the observed
benchmark maturities - important when valuing illiquid bonds whose maturities
need not coincide with any traded benchmark.

Zero rates are continuously compounded; discount factors are ``exp(-z(t) t)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .instruments import Bond


def _nss_loadings(t: np.ndarray, tau1: float, tau2: float):
    """Factor loadings for (beta1, beta2, beta3) with safe t -> 0 limits."""
    t = np.asarray(t, dtype=float)
    x1 = t / tau1
    x2 = t / tau2
    # (1 - e^-x) / x  ->  1 as x -> 0  (use series to stay numerically stable)
    with np.errstate(divide="ignore", invalid="ignore"):
        l1 = np.where(x1 > 1e-8, (1.0 - np.exp(-x1)) / x1, 1.0 - x1 / 2.0)
        g2 = np.where(x2 > 1e-8, (1.0 - np.exp(-x2)) / x2, 1.0 - x2 / 2.0)
    l2 = l1 - np.exp(-x1)
    l3 = g2 - np.exp(-x2)
    return l1, l2, l3


@dataclass(frozen=True)
class ZeroCurve:
    """Nelson-Siegel-Svensson zero curve.

    ``z(t) = b0 + b1 L1(t) + b2 L2(t) + b3 L3(t)``
    """

    beta0: float
    beta1: float
    beta2: float
    beta3: float
    tau1: float
    tau2: float

    def zero_rate(self, t) -> np.ndarray:
        l1, l2, l3 = _nss_loadings(np.asarray(t, dtype=float), self.tau1, self.tau2)
        return self.beta0 + self.beta1 * l1 + self.beta2 * l2 + self.beta3 * l3

    def discount_factor(self, t) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        return np.exp(-self.zero_rate(t) * t)

    def instantaneous_forward(self, t) -> np.ndarray:
        """Instantaneous forward rate f(t); positivity => arbitrage-free DFs."""
        t = np.asarray(t, dtype=float)
        x1 = t / self.tau1
        x2 = t / self.tau2
        return (
            self.beta0
            + self.beta1 * np.exp(-x1)
            + self.beta2 * x1 * np.exp(-x1)
            + self.beta3 * x2 * np.exp(-x2)
        )

    def as_array(self) -> np.ndarray:
        return np.array(
            [self.beta0, self.beta1, self.beta2, self.beta3, self.tau1, self.tau2],
            dtype=float,
        )


def fit_zero_curve(
    bonds: list[Bond],
    prices: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    x0: np.ndarray | None = None,
) -> ZeroCurve:
    """Calibrate an NSS curve to observed benchmark bond prices.

    Minimises weighted price residuals with bounded ``tau`` parameters to keep
    the loadings well-conditioned. Deterministic given the inputs.
    """
    prices = np.asarray(prices, dtype=float)
    if len(bonds) != len(prices):
        raise ValueError("bonds and prices length mismatch")
    if len(bonds) < 3:
        raise ValueError("need at least 3 benchmark instruments to fit NSS")

    w = np.ones(len(bonds)) if weights is None else np.asarray(weights, dtype=float)
    w = np.sqrt(w)

    def residuals(p: np.ndarray) -> np.ndarray:
        curve = ZeroCurve(*p)
        model = np.array(
            [b.price_from_zero_rates(curve.zero_rate(b.times)) for b in bonds]
        )
        return w * (model - prices)

    if x0 is None:
        x0 = np.array([0.03, -0.01, -0.01, 0.01, 1.5, 5.0])
    lower = np.array([-0.5, -0.5, -0.5, -0.5, 0.05, 0.05])
    upper = np.array([0.5, 0.5, 0.5, 0.5, 30.0, 30.0])
    x0 = np.clip(x0, lower + 1e-6, upper - 1e-6)

    sol = least_squares(
        residuals, x0, bounds=(lower, upper), method="trf", xtol=1e-12, ftol=1e-12
    )
    return ZeroCurve(*sol.x)
