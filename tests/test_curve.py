import numpy as np
import pytest

from yubivaluation.curve import ZeroCurve, fit_zero_curve
from yubivaluation.instruments import Bond


def make_curve():
    return ZeroCurve(beta0=0.035, beta1=-0.015, beta2=0.012, beta3=0.008, tau1=1.6, tau2=6.0)


def test_discount_factor_at_zero_is_one():
    c = make_curve()
    assert c.discount_factor(np.array([0.0]))[0] == pytest.approx(1.0)


def test_discount_factors_arbitrage_free():
    """Invariant: DF in (0, 1] and non-increasing when forwards are positive."""
    c = make_curve()
    grid = np.linspace(0.0, 30.0, 300)
    df = c.discount_factor(grid)
    fwd = c.instantaneous_forward(grid)
    assert np.all(fwd > 0)                      # positive instantaneous forwards
    assert np.all(df > 0.0) and df[0] <= 1.0 + 1e-12
    assert np.all(np.diff(df) <= 1e-12)         # monotonically non-increasing


def test_zero_rate_t0_limit():
    c = make_curve()
    z0 = c.zero_rate(np.array([1e-9]))[0]
    assert z0 == pytest.approx(c.beta0 + c.beta1, abs=1e-6)


def test_fit_recovers_prices():
    true = make_curve()
    maturities = np.linspace(0.5, 30, 12)
    bonds, prices = [], []
    for m in maturities:
        b = Bond(maturity=float(m), coupon_rate=0.04, frequency=2)
        bonds.append(b)
        prices.append(b.price_from_zero_rates(true.zero_rate(b.times)))
    prices = np.array(prices)
    fitted = fit_zero_curve(bonds, prices)
    model = np.array([b.price_from_zero_rates(fitted.zero_rate(b.times)) for b in bonds])
    assert np.max(np.abs(model - prices)) < 1e-3


def test_fit_requires_minimum_instruments():
    b = Bond(maturity=5.0, coupon_rate=0.04)
    with pytest.raises(ValueError):
        fit_zero_curve([b, b], np.array([100.0, 100.0]))
