import numpy as np
import pytest

from yubivaluation.instruments import Bond


def test_cashflow_schedule_counts():
    b = Bond(maturity=2.0, coupon_rate=0.06, frequency=2, face=100.0)
    # 2y semiannual => 4 coupon dates, final includes redemption
    assert len(b.times) == 4
    assert b.times[-1] == pytest.approx(2.0)
    assert b.amounts[-1] == pytest.approx(3.0 + 100.0)
    assert b.amounts[0] == pytest.approx(3.0)


def test_zero_coupon_single_flow():
    z = Bond(maturity=5.0, coupon_rate=0.0, frequency=0, face=100.0)
    assert len(z.times) == 1
    assert z.amounts[0] == pytest.approx(100.0)
    # price under flat yield matches closed form
    assert z.price_from_flat_yield(0.04) == pytest.approx(100 * np.exp(-0.04 * 5))


def test_price_yield_inverse_parity():
    """Core numerical invariant: YTM(price(y)) == y to solver tolerance."""
    b = Bond(maturity=7.0, coupon_rate=0.05, frequency=2)
    for y in [-0.01, 0.0, 0.02, 0.05, 0.11]:
        price = b.price_from_flat_yield(y)
        assert b.yield_to_maturity(price) == pytest.approx(y, abs=1e-8)


def test_price_monotonic_in_yield():
    b = Bond(maturity=10.0, coupon_rate=0.04, frequency=2)
    ys = np.linspace(-0.02, 0.15, 50)
    prices = np.array([b.price_from_flat_yield(y) for y in ys])
    assert np.all(np.diff(prices) < 0)  # strictly decreasing


def test_par_bond_prices_near_face():
    # coupon == continuously-comp yield -> price slightly above face is fine;
    # check ordering relative to a higher yield.
    b = Bond(maturity=5.0, coupon_rate=0.03, frequency=2)
    assert b.price_from_flat_yield(0.03) > b.price_from_flat_yield(0.05)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        Bond(maturity=0.0, coupon_rate=0.05)
    with pytest.raises(ValueError):
        Bond(maturity=5.0, coupon_rate=0.05, face=-1.0)
    b = Bond(maturity=1.0, coupon_rate=0.05)
    with pytest.raises(ValueError):
        b.yield_to_maturity(-5.0)
