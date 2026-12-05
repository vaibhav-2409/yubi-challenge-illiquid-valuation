import numpy as np
import pytest

from yubivaluation.calibration import calibration_report
from yubivaluation.data import generate_dataset
from yubivaluation.inference import IlliquidValuationEngine
from yubivaluation.instruments import Bond


def _fit_engine(seed=7, alpha=0.1, n_illiquid=60):
    ds = generate_dataset(seed=seed, n_illiquid=n_illiquid)
    engine = IlliquidValuationEngine(alpha=alpha, n_mc=3000, seed=seed)
    engine.fit(ds.benchmark_bonds, ds.benchmark_prices, ds.liquid_bonds, ds.liquid_prices)
    return engine, ds


def test_end_to_end_accuracy_and_coverage():
    """Headline invariant: out-of-sample intervals meet nominal coverage."""
    engine, ds = _fit_engine(alpha=0.1)
    results = engine.value_many(ds.illiquid_bonds)
    y = ds.illiquid_true_prices
    mu = np.array([r.price for r in results])
    sigma = np.array([r.price_std for r in results])
    cred = (np.array([r.credible_low for r in results]),
            np.array([r.credible_high for r in results]))
    conf = (np.array([r.conformal_low for r in results]),
            np.array([r.conformal_high for r in results]))
    rep = calibration_report(y, mu, sigma, cred[0], cred[1], conf[0], conf[1], 0.9)

    # Accurate point estimates (prices are ~par-scale).
    assert rep["rmse"] < 2.0
    # Conformal interval is the guaranteed one: must reach nominal coverage.
    assert rep["conformal_coverage"] >= 0.88
    # Bayesian interval should be in a sensible neighbourhood of nominal.
    assert 0.80 <= rep["credible_coverage"] <= 1.0


def test_uncertainty_tracks_illiquidity_depth():
    """Longer-dated / lower-rated bonds should carry wider price uncertainty."""
    engine, _ = _fit_engine()
    short_hq = engine.value(Bond(maturity=1.0, coupon_rate=0.03, frequency=2, rating=1, sector=0))
    long_lq = engine.value(Bond(maturity=18.0, coupon_rate=0.03, frequency=2, rating=5, sector=0))
    assert long_lq.price_std > short_hq.price_std


def test_credible_interval_brackets_point():
    engine, _ = _fit_engine()
    r = engine.value(Bond(maturity=6.0, coupon_rate=0.04, frequency=2, rating=3, sector=1))
    assert r.credible_low < r.price < r.credible_high
    assert r.conformal_low < r.price < r.conformal_high
    assert r.spread_bps > 0


def test_value_before_fit_raises():
    with pytest.raises(RuntimeError):
        IlliquidValuationEngine().value(Bond(maturity=5.0, coupon_rate=0.04))


def test_determinism_across_runs():
    e1, ds = _fit_engine(seed=11)
    e2, _ = _fit_engine(seed=11)
    r1 = e1.value(ds.illiquid_bonds[0])
    r2 = e2.value(ds.illiquid_bonds[0])
    assert r1.price == pytest.approx(r2.price)
    assert r1.conformal_high == pytest.approx(r2.conformal_high)
