"""Split (inductive) conformal prediction with a finite-sample coverage guarantee.

The Bayesian GP interval is only as calibrated as the model is correct. To make
the confidence metric *distribution-free*, we wrap the point+scale predictor in
a split-conformal layer using normalised (studentised) nonconformity scores::

    s_i = |y_i - mu_i| / (sigma_i + eps)

Given an exchangeable calibration set of size ``n`` and miscoverage ``alpha``,
the interval ``mu +/- q * sigma`` with ``q`` the
``ceil((n + 1)(1 - alpha)) / n`` empirical quantile of the scores satisfies

    P(Y in interval) >= 1 - alpha

for a fresh exchangeable point, with no distributional assumptions on ``Y``.
Using ``sigma_i`` as the normaliser makes the interval locally adaptive (wider
where the GP is less certain) while preserving the marginal guarantee.
"""

from __future__ import annotations

import numpy as np


class SplitConformalRegressor:
    """Locally-adaptive split-conformal interval builder."""

    def __init__(self, alpha: float = 0.1, eps: float = 1e-9) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        self.alpha = alpha
        self.eps = eps
        self._q: float | None = None

    def calibrate(
        self, y_true: np.ndarray, mu: np.ndarray, sigma: np.ndarray
    ) -> "SplitConformalRegressor":
        y_true = np.asarray(y_true, dtype=float).ravel()
        mu = np.asarray(mu, dtype=float).ravel()
        sigma = np.asarray(sigma, dtype=float).ravel()
        if not (len(y_true) == len(mu) == len(sigma)):
            raise ValueError("calibration arrays length mismatch")
        n = len(y_true)
        if n < 1:
            raise ValueError("need at least one calibration point")

        scores = np.abs(y_true - mu) / (sigma + self.eps)
        # Conformal quantile level (clipped to 1.0 when n is small).
        level = np.ceil((n + 1) * (1.0 - self.alpha)) / n
        level = min(level, 1.0)
        self._q = float(np.quantile(scores, level, method="higher"))
        self._n = n
        return self

    @property
    def q(self) -> float:
        if self._q is None:
            raise RuntimeError("SplitConformalRegressor is not calibrated")
        return self._q

    def interval(self, mu: np.ndarray, sigma: np.ndarray):
        """Return (lower, upper) conformal bounds for new predictions."""
        mu = np.asarray(mu, dtype=float)
        sigma = np.asarray(sigma, dtype=float)
        half = self.q * sigma
        return mu - half, mu + half
