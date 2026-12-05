"""Gaussian-Process regression (implemented from scratch on NumPy/SciPy).

Used as the probabilistic spread model: it maps bond features to a predictive
*distribution* over the credit/liquidity spread, so uncertainty grows smoothly
as a target bond moves away from the support of liquid comparables - exactly the
behaviour required for illiquid valuation.

Kernel: ARD squared-exponential + constant signal variance + homoscedastic
Gaussian noise. Hyperparameters are fit by maximising the exact log marginal
likelihood (type-II MLE) via L-BFGS-B over log-parameters. The implementation is
deterministic: no sampling is involved in training or prediction.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky
from scipy.optimize import minimize


class GaussianProcessRegressor:
    """Zero-mean (on standardised targets) GP with ARD-RBF kernel."""

    def __init__(self, jitter: float = 1e-8, n_restarts: int = 3) -> None:
        self.jitter = jitter
        self.n_restarts = n_restarts
        self._fitted = False

    # ------------------------------------------------------------------ #
    @staticmethod
    def _sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a2 = np.sum(a * a, axis=1)[:, None]
        b2 = np.sum(b * b, axis=1)[None, :]
        d2 = a2 + b2 - 2.0 * a @ b.T
        return np.maximum(d2, 0.0)

    def _kernel(self, a: np.ndarray, b: np.ndarray, theta: np.ndarray) -> np.ndarray:
        # theta = [log signal_std, log ls_1..ls_d]
        signal_var = np.exp(2.0 * theta[0])
        ls = np.exp(theta[1:])
        d2 = self._sq_dists(a / ls, b / ls)
        return signal_var * np.exp(-0.5 * d2)

    # ------------------------------------------------------------------ #
    def _neg_log_marginal(self, params: np.ndarray):
        theta = params[:-1]
        noise_var = np.exp(2.0 * params[-1])
        n = self._Xs.shape[0]
        K = self._kernel(self._Xs, self._Xs, theta)
        K[np.diag_indices_from(K)] += noise_var + self.jitter
        try:
            L = cholesky(K, lower=True)
        except np.linalg.LinAlgError:
            return 1e25
        alpha = cho_solve((L, True), self._ys)
        nll = (
            0.5 * self._ys @ alpha
            + np.sum(np.log(np.diag(L)))
            + 0.5 * n * np.log(2.0 * np.pi)
        )
        return float(nll)

    # ------------------------------------------------------------------ #
    def fit(self, X: np.ndarray, y: np.ndarray) -> "GaussianProcessRegressor":
        X = np.atleast_2d(np.asarray(X, dtype=float))
        y = np.asarray(y, dtype=float).ravel()
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y length mismatch")

        # Standardise inputs/outputs for conditioning + sensible kernel scales.
        self._x_mean = X.mean(axis=0)
        self._x_std = X.std(axis=0)
        self._x_std[self._x_std < 1e-12] = 1.0
        self._y_mean = y.mean()
        self._y_std = y.std()
        if self._y_std < 1e-12:
            self._y_std = 1.0

        self._Xs = (X - self._x_mean) / self._x_std
        self._ys = (y - self._y_mean) / self._y_std
        d = self._Xs.shape[1]

        # Deterministic multi-start around sensible defaults.
        rng = np.random.default_rng(0)
        base = np.concatenate([[0.0], np.zeros(d), [np.log(0.1)]])
        best = None
        starts = [base] + [
            base + rng.uniform(-1.0, 1.0, size=base.shape)
            for _ in range(max(0, self.n_restarts - 1))
        ]
        bounds = [(-6.0, 6.0)] + [(-4.0, 4.0)] * d + [(-9.0, 2.0)]
        for s in starts:
            res = minimize(
                self._neg_log_marginal, s, method="L-BFGS-B", bounds=bounds
            )
            if best is None or res.fun < best.fun:
                best = res

        p = best.x
        self._theta = p[:-1]
        self._noise_var = float(np.exp(2.0 * p[-1]))

        K = self._kernel(self._Xs, self._Xs, self._theta)
        K[np.diag_indices_from(K)] += self._noise_var + self.jitter
        self._chol = cho_factor(K, lower=True)
        self._alpha = cho_solve(self._chol, self._ys)
        self._fitted = True
        return self

    # ------------------------------------------------------------------ #
    def predict(self, X: np.ndarray, *, return_std: bool = True, include_noise: bool = True):
        """Posterior predictive mean (and std) in the original target units."""
        if not self._fitted:
            raise RuntimeError("GaussianProcessRegressor is not fitted")
        X = np.atleast_2d(np.asarray(X, dtype=float))
        Xs = (X - self._x_mean) / self._x_std

        Ks = self._kernel(Xs, self._Xs, self._theta)
        mean_s = Ks @ self._alpha
        mean = mean_s * self._y_std + self._y_mean
        if not return_std:
            return mean

        L = self._chol[0]
        v = cho_solve(self._chol, Ks.T)
        k_ss = np.exp(2.0 * self._theta[0])  # signal variance (diag of RBF)
        var_s = k_ss - np.einsum("ij,ji->i", Ks, v)
        var_s = np.maximum(var_s, 0.0)
        if include_noise:
            var_s = var_s + self._noise_var
        std = np.sqrt(var_s) * self._y_std
        return mean, std
