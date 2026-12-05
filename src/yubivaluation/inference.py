"""Illiquid fixed-income valuation inference engine.

Pipeline
--------
1.  **Risk-free curve.** Calibrate an NSS zero curve to liquid government
    benchmarks (:mod:`.curve`).
2.  **Observed spreads.** For every liquid *credit* bond, invert its market
    price into a constant Z-spread over the risk-free curve. This is the signal
    the market reveals about credit + liquidity premia.
3.  **Probabilistic spread surface.** Fit a Gaussian Process mapping bond
    features -> Z-spread. The GP yields a predictive distribution, not a point,
    so valuation uncertainty is a first-class output.
4.  **Price distribution.** For a target illiquid bond, draw spreads from the GP
    posterior and reprice under each draw. Because price is a smooth monotone
    function of the spread, the Monte-Carlo image is a well-behaved price
    distribution -> point estimate, std, and Bayesian credible interval.
5.  **Conformalisation.** A held-out slice of liquid bonds calibrates a
    split-conformal layer, upgrading the interval to a distribution-free
    marginal coverage guarantee.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .conformal import SplitConformalRegressor
from .curve import ZeroCurve, fit_zero_curve
from .gp import GaussianProcessRegressor
from .instruments import Bond


def _z_spread(bond: Bond, price: float, curve: ZeroCurve) -> float:
    """Constant continuously-compounded spread repricing ``bond`` to ``price``."""
    from scipy.optimize import brentq

    z = curve.zero_rate(bond.times)

    def obj(s: float) -> float:
        return bond.price_from_zero_rates(z, spread=s) - price

    lo, hi = -0.2, 1.0
    f_lo, f_hi = obj(lo), obj(hi)
    if f_lo * f_hi > 0:
        # Price outside the admissible spread window; clamp to the nearer bound.
        return lo if abs(f_lo) < abs(f_hi) else hi
    return float(brentq(obj, lo, hi, xtol=1e-12, rtol=1e-14, maxiter=200))


def _features(bond: Bond) -> np.ndarray:
    """Feature vector for the spread model.

    Uses economically meaningful, generalisable covariates (no identity/lookup
    features): time-to-maturity, sqrt-maturity (curvature), coupon rate, credit
    rating bucket, and sector. This keeps the model from over-fitting to
    specific instruments and lets it extrapolate to unseen bonds.
    """
    return np.array(
        [
            bond.maturity,
            np.sqrt(bond.maturity),
            bond.coupon_rate,
            float(bond.rating),
            float(bond.sector),
        ],
        dtype=float,
    )


@dataclass
class ValuationResult:
    """Valuation output for a single illiquid instrument."""

    price: float
    price_std: float
    spread_bps: float
    spread_std_bps: float
    credible_low: float
    credible_high: float
    conformal_low: float
    conformal_high: float
    credible_level: float
    bond: Bond = field(repr=False)

    def as_dict(self) -> dict:
        return {
            "maturity": self.bond.maturity,
            "coupon_rate": self.bond.coupon_rate,
            "rating": self.bond.rating,
            "sector": self.bond.sector,
            "price": self.price,
            "price_std": self.price_std,
            "spread_bps": self.spread_bps,
            "spread_std_bps": self.spread_std_bps,
            "credible_level": self.credible_level,
            "credible_low": self.credible_low,
            "credible_high": self.credible_high,
            "conformal_low": self.conformal_low,
            "conformal_high": self.conformal_high,
        }


class IlliquidValuationEngine:
    """Deterministic inference engine for illiquid fixed-income valuation."""

    def __init__(
        self,
        *,
        alpha: float = 0.1,
        n_mc: int = 4000,
        calibration_fraction: float = 0.3,
        seed: int = 0,
    ) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        self.alpha = alpha
        self.n_mc = n_mc
        self.calibration_fraction = calibration_fraction
        self.seed = seed
        self.curve: ZeroCurve | None = None
        self.gp: GaussianProcessRegressor | None = None
        self.conformal: SplitConformalRegressor | None = None

    # ------------------------------------------------------------------ #
    def fit(
        self,
        benchmark_bonds: list[Bond],
        benchmark_prices: np.ndarray,
        liquid_bonds: list[Bond],
        liquid_prices: np.ndarray,
    ) -> "IlliquidValuationEngine":
        # 1. Risk-free curve from government benchmarks.
        self.curve = fit_zero_curve(benchmark_bonds, np.asarray(benchmark_prices))

        # 2. Observed Z-spreads of liquid credit bonds.
        liquid_prices = np.asarray(liquid_prices, dtype=float)
        spreads = np.array(
            [_z_spread(b, p, self.curve) for b, p in zip(liquid_bonds, liquid_prices)]
        )
        X = np.vstack([_features(b) for b in liquid_bonds])

        # Deterministic train / conformal-calibration split.
        rng = np.random.default_rng(self.seed)
        n = len(liquid_bonds)
        idx = rng.permutation(n)
        n_cal = max(5, int(round(self.calibration_fraction * n)))
        n_cal = min(n_cal, n - 3)  # always keep >=3 for GP training
        cal_idx, train_idx = idx[:n_cal], idx[n_cal:]

        # 3. Fit GP spread surface on the training slice.
        self.gp = GaussianProcessRegressor().fit(X[train_idx], spreads[train_idx])

        # 4. Conformal calibration on the held-out slice (price-level scores).
        cal_bonds = [liquid_bonds[i] for i in cal_idx]
        cal_prices = liquid_prices[cal_idx]
        mu, sigma = self._price_distribution(cal_bonds)
        self.conformal = SplitConformalRegressor(alpha=self.alpha).calibrate(
            cal_prices, mu, sigma
        )
        return self

    # ------------------------------------------------------------------ #
    def _price_distribution(self, bonds: list[Bond]):
        """Monte-Carlo price mean and std for each bond under the GP posterior."""
        assert self.gp is not None and self.curve is not None
        X = np.vstack([_features(b) for b in bonds])
        s_mean, s_std = self.gp.predict(X, return_std=True)

        rng = np.random.default_rng(self.seed + 1)
        means = np.empty(len(bonds))
        stds = np.empty(len(bonds))
        for i, bond in enumerate(bonds):
            z = self.curve.zero_rate(bond.times)
            draws = rng.normal(s_mean[i], max(s_std[i], 1e-9), size=self.n_mc)
            # Vectorised repricing across all spread draws.
            # prices[k] = sum_j cf_j * exp(-(z_j + s_k) t_j)
            exponent = -(z[None, :] + draws[:, None]) * bond.times[None, :]
            prices = (np.exp(exponent) * bond.amounts[None, :]).sum(axis=1)
            means[i] = prices.mean()
            stds[i] = prices.std(ddof=1)
        return means, stds

    def _price_quantiles(self, bond: Bond, level: float):
        assert self.gp is not None and self.curve is not None
        X = _features(bond)[None, :]
        s_mean, s_std = self.gp.predict(X, return_std=True)
        rng = np.random.default_rng(self.seed + 2)
        z = self.curve.zero_rate(bond.times)
        draws = rng.normal(s_mean[0], max(s_std[0], 1e-9), size=self.n_mc)
        exponent = -(z[None, :] + draws[:, None]) * bond.times[None, :]
        prices = (np.exp(exponent) * bond.amounts[None, :]).sum(axis=1)
        lo = (1.0 - level) / 2.0
        hi = 1.0 - lo
        return (
            float(prices.mean()),
            float(prices.std(ddof=1)),
            float(np.quantile(prices, lo)),
            float(np.quantile(prices, hi)),
            float(s_mean[0]),
            float(s_std[0]),
        )

    # ------------------------------------------------------------------ #
    def value(self, bond: Bond) -> ValuationResult:
        """Value a single illiquid bond with full uncertainty metrics."""
        if self.gp is None or self.curve is None or self.conformal is None:
            raise RuntimeError("engine is not fitted")
        credible_level = 1.0 - self.alpha
        price, std, cred_lo, cred_hi, s_mean, s_std = self._price_quantiles(
            bond, credible_level
        )
        conf_lo, conf_hi = self.conformal.interval(
            np.array([price]), np.array([std])
        )
        return ValuationResult(
            price=price,
            price_std=std,
            spread_bps=s_mean * 1e4,
            spread_std_bps=s_std * 1e4,
            credible_low=cred_lo,
            credible_high=cred_hi,
            conformal_low=float(conf_lo[0]),
            conformal_high=float(conf_hi[0]),
            credible_level=credible_level,
            bond=bond,
        )

    def value_many(self, bonds: list[Bond]) -> list[ValuationResult]:
        return [self.value(b) for b in bonds]
