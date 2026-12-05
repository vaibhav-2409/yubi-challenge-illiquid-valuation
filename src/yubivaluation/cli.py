"""Command-line entry point: end-to-end illiquid valuation on sample data.

    python -m yubivaluation.cli price --seed 7 --alpha 0.10 --n-illiquid 60

Generates a synthetic benchmark universe, calibrates the engine on the liquid
instruments, prices the illiquid panel with uncertainty, then scores the output
against the hidden fair values and prints + persists a calibration report.
Runs deterministically in a few seconds.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

from .calibration import calibration_report
from .data import generate_dataset
from .inference import IlliquidValuationEngine


def _run_price(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    ds = generate_dataset(
        seed=args.seed,
        n_liquid=args.n_liquid,
        n_illiquid=args.n_illiquid,
    )

    engine = IlliquidValuationEngine(alpha=args.alpha, n_mc=args.n_mc, seed=args.seed)
    engine.fit(
        ds.benchmark_bonds,
        ds.benchmark_prices,
        ds.liquid_bonds,
        ds.liquid_prices,
    )

    results = engine.value_many(ds.illiquid_bonds)
    y = ds.illiquid_true_prices
    mu = np.array([r.price for r in results])
    sigma = np.array([r.price_std for r in results])
    cred_lo = np.array([r.credible_low for r in results])
    cred_hi = np.array([r.credible_high for r in results])
    conf_lo = np.array([r.conformal_low for r in results])
    conf_hi = np.array([r.conformal_high for r in results])

    report = calibration_report(
        y, mu, sigma, cred_lo, cred_hi, conf_lo, conf_hi, 1.0 - args.alpha
    )
    elapsed = time.perf_counter() - t0

    _print_summary(results, ds, report, elapsed, args)

    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        config = {k: v for k, v in vars(args).items() if k not in ("func", "command")}
        payload = {
            "config": config,
            "runtime_seconds": elapsed,
            "risk_free_curve": {
                "beta0": engine.curve.beta0,
                "beta1": engine.curve.beta1,
                "beta2": engine.curve.beta2,
                "beta3": engine.curve.beta3,
                "tau1": engine.curve.tau1,
                "tau2": engine.curve.tau2,
            },
            "conformal_q": engine.conformal.q,
            "calibration_report": report,
            "valuations": [r.as_dict() for r in results],
        }
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        print(f"\nReport written to {args.output}")
    return 0


def _print_summary(results, ds, report, elapsed, args) -> None:
    print("=" * 78)
    print(" Yubi Illiquid Asset Valuation & Uncertainty Calibration Engine")
    print("=" * 78)
    print(
        f" seed={args.seed}  alpha={args.alpha}  MC draws={args.n_mc}  "
        f"liquid={len(ds.liquid_bonds)}  illiquid={len(ds.illiquid_bonds)}"
    )
    print(f" end-to-end runtime: {elapsed:.2f}s")
    print("-" * 78)
    print(" Sample valuations (first 8 illiquid bonds):")
    print(
        f"   {'mat':>5} {'cpn':>6} {'rtg':>3} {'true':>9} {'est':>9} "
        f"{'±std':>7} {'spread_bps':>10} {'conf[lo,hi]':>18}"
    )
    for r, true_px in list(zip(results, ds.illiquid_true_prices))[:8]:
        print(
            f"   {r.bond.maturity:5.1f} {r.bond.coupon_rate:6.3f} {r.bond.rating:3d} "
            f"{true_px:9.3f} {r.price:9.3f} {r.price_std:7.3f} "
            f"{r.spread_bps:10.1f} [{r.conformal_low:8.3f},{r.conformal_high:8.3f}]"
        )
    print("-" * 78)
    lvl = report["nominal_level"]
    print(" Out-of-sample uncertainty calibration (vs hidden fair values):")
    print(f"   point RMSE / MAE / bias     : "
          f"{report['rmse']:.4f} / {report['mae']:.4f} / {report['bias']:+.4f}")
    print(f"   nominal level               : {lvl:.0%}")
    print(f"   Bayesian credible coverage  : {report['credible_coverage']:.1%} "
          f"(width {report['mean_credible_width']:.3f})")
    print(f"   conformal coverage          : {report['conformal_coverage']:.1%} "
          f"(width {report['mean_conformal_width']:.3f})")
    print(f"   PIT KS statistic            : {report['pit_ks']:.4f}")
    print(f"   Gaussian CRPS               : {report['crps']:.4f}")
    print(f"   pinball loss (lo / hi)      : "
          f"{report['pinball_low']:.4f} / {report['pinball_high']:.4f}")
    print("=" * 78)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="yubivaluation",
        description="Illiquid fixed-income valuation with uncertainty calibration.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    pr = sub.add_parser("price", help="run the end-to-end valuation pipeline")
    pr.add_argument("--seed", type=int, default=7)
    pr.add_argument("--alpha", type=float, default=0.10, help="miscoverage (1-alpha=level)")
    pr.add_argument("--n-liquid", dest="n_liquid", type=int, default=140)
    pr.add_argument("--n-illiquid", dest="n_illiquid", type=int, default=60)
    pr.add_argument("--n-mc", dest="n_mc", type=int, default=4000)
    pr.add_argument("--output", type=str, default="artifacts/valuation_report.json")
    pr.set_defaults(func=_run_price)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
