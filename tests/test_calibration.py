import numpy as np
import pytest

from yubivaluation.calibration import (
    empirical_coverage,
    gaussian_crps,
    pit_ks_statistic,
    pit_values,
    point_error_metrics,
)


def test_empirical_coverage():
    y = np.array([1.0, 2.0, 3.0])
    assert empirical_coverage(y, np.array([0, 0, 0]), np.array([2, 2, 2])) == pytest.approx(2 / 3)


def test_pit_uniform_for_well_specified_model():
    rng = np.random.default_rng(1)
    n = 5000
    mu = np.zeros(n)
    sigma = np.ones(n)
    y = rng.normal(0, 1, n)
    u = pit_values(y, mu, sigma)
    assert u.min() >= 0 and u.max() <= 1
    # Well-specified => PIT ~ Uniform => small KS distance.
    assert pit_ks_statistic(y, mu, sigma) < 0.05


def test_crps_smaller_when_sharper_and_correct():
    y = np.zeros(1000)
    sharp = gaussian_crps(y, np.zeros(1000), 0.1 * np.ones(1000))
    broad = gaussian_crps(y, np.zeros(1000), 1.0 * np.ones(1000))
    assert sharp < broad


def test_point_error_metrics():
    y = np.array([1.0, 2.0, 3.0])
    mu = np.array([1.1, 1.9, 3.2])
    m = point_error_metrics(y, mu, tol=0.5)
    assert m["mae"] == pytest.approx(np.mean([0.1, 0.1, 0.2]))
    assert m["within_tol_rate"] == 1.0
