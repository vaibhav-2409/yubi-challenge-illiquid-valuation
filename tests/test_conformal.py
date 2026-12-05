import numpy as np
import pytest

from yubivaluation.conformal import SplitConformalRegressor


def test_marginal_coverage_guarantee():
    """Distribution-free marginal coverage >= 1 - alpha on exchangeable data.

    Average empirical coverage over many random exchangeable splits must meet
    the nominal level (the guarantee is in expectation over calibration draws).
    """
    rng = np.random.default_rng(0)
    alpha = 0.1
    covered = []
    for _ in range(300):
        # Heteroscedastic truth; model mean is unbiased, sigma is the true scale.
        n = 200
        x = rng.uniform(0, 1, n)
        sigma = 0.5 + x
        mu = np.sin(2 * x)
        y = mu + rng.normal(0, 1, n) * sigma
        cal = slice(0, 100)
        test = slice(100, 200)
        cp = SplitConformalRegressor(alpha=alpha).calibrate(
            y[cal], mu[cal], sigma[cal]
        )
        lo, hi = cp.interval(mu[test], sigma[test])
        covered.append(np.mean((y[test] >= lo) & (y[test] <= hi)))
    assert np.mean(covered) >= 1 - alpha - 0.01


def test_wider_sigma_wider_interval():
    rng = np.random.default_rng(3)
    mu = np.zeros(50)
    sigma = np.ones(50)
    y = rng.normal(0, 1, 50)  # non-degenerate residuals => q > 0
    cp = SplitConformalRegressor(alpha=0.1).calibrate(y, mu, sigma)
    assert cp.q > 0
    lo1, hi1 = cp.interval(np.array([0.0]), np.array([1.0]))
    lo2, hi2 = cp.interval(np.array([0.0]), np.array([2.0]))
    assert (hi2 - lo2) > (hi1 - lo1)


def test_requires_calibration():
    with pytest.raises(RuntimeError):
        SplitConformalRegressor().q
    with pytest.raises(ValueError):
        SplitConformalRegressor(alpha=1.5)
