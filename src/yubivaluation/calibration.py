"""Uncertainty-calibration diagnostics.

These are the "rigorous, mathematically sound confidence metrics" the problem
demands, evaluated out-of-sample on bonds the engine never saw priced:

* empirical coverage of the credible / conformal intervals vs nominal level,
* PIT (probability-integral-transform) uniformity via a KS statistic,
* mean pinball (quantile) loss at the interval edges,
* closed-form Gaussian CRPS, plus RMSE / MAE / within-tolerance hit rate.
"""

from __future__ import annotations

import numpy as np
from scipy.special import erf


def _normal_cdf(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + erf(x / np.sqrt(2.0)))


def _normal_pdf(x: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * x * x) / np.sqrt(2.0 * np.pi)


def empirical_coverage(y: np.ndarray, low: np.ndarray, high: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    low = np.asarray(low, dtype=float)
    high = np.asarray(high, dtype=float)
    return float(np.mean((y >= low) & (y <= high)))


def pit_values(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    sigma = np.maximum(np.asarray(sigma, dtype=float), 1e-12)
    return _normal_cdf((np.asarray(y, dtype=float) - np.asarray(mu, dtype=float)) / sigma)


def pit_ks_statistic(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> float:
    """Kolmogorov-Smirnov distance of PIT values from Uniform(0, 1)."""
    u = np.sort(pit_values(y, mu, sigma))
    n = len(u)
    if n == 0:
        return float("nan")
    cdf = np.arange(1, n + 1) / n
    d_plus = np.max(cdf - u)
    d_minus = np.max(u - (np.arange(0, n) / n))
    return float(max(d_plus, d_minus))


def gaussian_crps(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> float:
    """Mean continuous ranked probability score for Gaussian forecasts."""
    sigma = np.maximum(np.asarray(sigma, dtype=float), 1e-12)
    z = (np.asarray(y, dtype=float) - np.asarray(mu, dtype=float)) / sigma
    crps = sigma * (
        z * (2.0 * _normal_cdf(z) - 1.0)
        + 2.0 * _normal_pdf(z)
        - 1.0 / np.sqrt(np.pi)
    )
    return float(np.mean(crps))


def pinball_loss(y: np.ndarray, q_pred: np.ndarray, tau: float) -> float:
    y = np.asarray(y, dtype=float)
    q_pred = np.asarray(q_pred, dtype=float)
    diff = y - q_pred
    return float(np.mean(np.maximum(tau * diff, (tau - 1.0) * diff)))


def point_error_metrics(y: np.ndarray, mu: np.ndarray, tol: float = 0.5) -> dict:
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    err = mu - y
    return {
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "bias": float(np.mean(err)),
        "within_tol_rate": float(np.mean(np.abs(err) <= tol)),
        "tol": tol,
    }


def calibration_report(
    y: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    credible_low: np.ndarray,
    credible_high: np.ndarray,
    conformal_low: np.ndarray,
    conformal_high: np.ndarray,
    nominal_level: float,
) -> dict:
    """Aggregate calibration + accuracy report for an out-of-sample panel."""
    alpha = 1.0 - nominal_level
    return {
        "n": int(len(y)),
        "nominal_level": nominal_level,
        "credible_coverage": empirical_coverage(y, credible_low, credible_high),
        "conformal_coverage": empirical_coverage(y, conformal_low, conformal_high),
        "mean_credible_width": float(np.mean(credible_high - credible_low)),
        "mean_conformal_width": float(np.mean(conformal_high - conformal_low)),
        "pit_ks": pit_ks_statistic(y, mu, sigma),
        "crps": gaussian_crps(y, mu, sigma),
        "pinball_low": pinball_loss(y, credible_low, alpha / 2.0),
        "pinball_high": pinball_loss(y, credible_high, 1.0 - alpha / 2.0),
        **point_error_metrics(y, mu),
    }
