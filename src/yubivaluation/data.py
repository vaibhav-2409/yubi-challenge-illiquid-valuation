"""Synthetic market-data generator for benchmarking the valuation engine.

This is *not* a lookup table: it draws from a parametric data-generating process
with a known latent risk-free curve and a latent credit/liquidity spread surface
plus irreducible idiosyncratic noise. Liquid instruments reveal noisy market
prices; illiquid instruments keep a hidden fair value used only for
out-of-sample evaluation. Every bond (liquid or illiquid) is drawn from the same
process, so calibration/coverage guarantees are meaningful and the model is
forced to *generalise* rather than memorise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .curve import ZeroCurve
from .instruments import Bond

# Latent credit term-structure parameters per rating bucket (1=AAA ... 5=B).
# Level (bps) and per-year slope (bps/yr) of the true spread surface.
_RATING_LEVEL_BPS = {1: 25.0, 2: 55.0, 3: 110.0, 4: 210.0, 5: 380.0}
_RATING_SLOPE_BPS = {1: 1.5, 2: 3.0, 3: 5.0, 4: 8.0, 5: 12.0}
_SECTOR_OFFSET_BPS = {0: 0.0, 1: 15.0, 2: -10.0, 3: 30.0}


@dataclass
class Dataset:
    true_curve: ZeroCurve
    benchmark_bonds: list[Bond]
    benchmark_prices: np.ndarray
    liquid_bonds: list[Bond]
    liquid_prices: np.ndarray
    illiquid_bonds: list[Bond]
    illiquid_true_prices: np.ndarray
    illiquid_true_spreads_bps: np.ndarray


def _true_spread(maturity: float, rating: int, sector: int, idio: float) -> float:
    """Latent continuously-compounded spread (decimal) for a credit bond."""
    bps = (
        _RATING_LEVEL_BPS[rating]
        + _RATING_SLOPE_BPS[rating] * maturity
        + _SECTOR_OFFSET_BPS[sector]
        + idio
    )
    return max(bps, 1.0) / 1e4


def generate_dataset(
    seed: int = 7,
    *,
    n_benchmarks: int = 12,
    n_liquid: int = 140,
    n_illiquid: int = 60,
    idio_sigma_bps: float = 15.0,
    price_noise: float = 0.03,
) -> Dataset:
    """Generate a full benchmark universe for one evaluation run."""
    rng = np.random.default_rng(seed)

    # --- Latent risk-free curve (positive forwards => arbitrage-free) ---
    true_curve = ZeroCurve(
        beta0=0.035, beta1=-0.015, beta2=0.012, beta3=0.008, tau1=1.6, tau2=6.0
    )

    # --- Government benchmarks (liquid, essentially spread-free) ---
    bench_maturities = np.linspace(0.5, 30.0, n_benchmarks)
    benchmark_bonds: list[Bond] = []
    benchmark_prices = np.empty(n_benchmarks)
    for i, m in enumerate(bench_maturities):
        par_rate = float(true_curve.zero_rate(np.array([m]))[0])
        coupon = round(par_rate + rng.uniform(-0.004, 0.004), 4)
        bond = Bond(maturity=float(m), coupon_rate=coupon, frequency=2, rating=0)
        px = bond.price_from_zero_rates(true_curve.zero_rate(bond.times))
        benchmark_prices[i] = px + rng.normal(0.0, price_noise / 3.0)
        benchmark_bonds.append(bond)

    # --- Credit universe (liquid + illiquid from the same process) ---
    def _make_credit(n: int, observed: bool):
        bonds, prices, spreads = [], [], []
        for _ in range(n):
            m = float(rng.uniform(0.75, 20.0))
            rating = int(rng.integers(1, 6))
            sector = int(rng.integers(0, 4))
            base_rate = float(true_curve.zero_rate(np.array([m]))[0])
            coupon = round(max(0.005, base_rate + rng.uniform(0.0, 0.03)), 4)
            idio = float(rng.normal(0.0, idio_sigma_bps))
            s = _true_spread(m, rating, sector, idio)
            bond = Bond(
                maturity=m, coupon_rate=coupon, frequency=2, rating=rating, sector=sector
            )
            fair = bond.price_from_zero_rates(true_curve.zero_rate(bond.times), spread=s)
            px = fair + (rng.normal(0.0, price_noise) if observed else 0.0)
            bonds.append(bond)
            prices.append(px)
            spreads.append(s * 1e4)
        return bonds, np.asarray(prices), np.asarray(spreads)

    liquid_bonds, liquid_prices, _ = _make_credit(n_liquid, observed=True)
    illiquid_bonds, illiquid_true_prices, illiquid_spreads = _make_credit(
        n_illiquid, observed=False
    )

    return Dataset(
        true_curve=true_curve,
        benchmark_bonds=benchmark_bonds,
        benchmark_prices=benchmark_prices,
        liquid_bonds=liquid_bonds,
        liquid_prices=liquid_prices,
        illiquid_bonds=illiquid_bonds,
        illiquid_true_prices=illiquid_true_prices,
        illiquid_true_spreads_bps=illiquid_spreads,
    )
