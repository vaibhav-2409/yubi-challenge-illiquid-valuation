# Yubi Challenge — Problem 2: Illiquid Asset Valuation & Uncertainty Calibration

A **deterministic inference engine** that prices non-actively-traded fixed-income
instruments (illiquid bonds) and attaches **rigorous, mathematically sound
confidence metrics** to every point estimate:

1. a **Bayesian predictive distribution** — a Gaussian-Process spread model
   propagated through the exact bond-pricing function by Monte-Carlo; and
2. a **distribution-free split-conformal interval** with a provable
   finite-sample *marginal coverage guarantee* (`P(fair value ∈ interval) ≥ 1−α`).

> Candidate: **Vaibhav Sharma** · VIT Chennai · Reg. **23BCE1289** · Neo ID **M3H7X1A6**
> GitHub: https://github.com/vaibhav-2409

---

## One-command execution

Everything (synthetic market build → curve calibration → GP fit → conformal
calibration → illiquid pricing → out-of-sample scoring) runs end-to-end in a
few seconds (well under the 3-minute bound).

### Docker (recommended for evaluation)

```bash
make docker-run          # builds the image and runs the pipeline
# equivalently:
docker build -t yubi-illiquid-valuation:latest .
docker run --rm yubi-illiquid-valuation:latest
```

### Local (Python 3.12, pinned deps)

```bash
make install             # creates/installs pinned deps + package
make run                 # runs the end-to-end valuation pipeline
make test                # runs the invariant + calibration test suite
```

Direct invocation:

```bash
python -m yubivaluation.cli price --seed 7 --alpha 0.10 --n-illiquid 60 \
    --output artifacts/valuation_report.json
```

`--alpha 0.10` ⇒ 90% intervals. A full JSON report (fitted curve, conformal
quantile, per-bond valuations, calibration metrics) is written to `artifacts/`.

### Running on your own / out-of-sample data

The default run self-generates a deterministic sample universe, but the engine
also accepts an external instrument file so it can be executed against unseen
evaluation data with **no code changes**:

```bash
python -m yubivaluation.cli price --input examples/sample_instruments.json \
    --alpha 0.10 --output artifacts/file_report.json
```

The JSON schema (benchmarks, liquid comparables, illiquid targets; optional
`true_price` for scoring) is documented in `src/yubivaluation/io.py`, and a
ready-to-run example lives at `examples/sample_instruments.json`.

---

## Architectural execution flow

```
          government benchmark bonds            liquid credit bonds
                    │                                   │
                    ▼                                   ▼
        ┌───────────────────────┐        ┌──────────────────────────────┐
        │ NSS risk-free curve    │        │ invert prices → Z-spreads      │
        │ (curve.py)             │        │ (inference.py)                 │
        └───────────┬───────────┘        └───────────────┬──────────────┘
                    │  zero rates z(t)                    │ (features → spread)
                    │                                     ▼
                    │                      ┌──────────────────────────────┐
                    │                      │ Gaussian-Process spread model  │
                    │                      │ (gp.py) → N(μ_s, σ_s²)         │
                    │                      └───────────────┬──────────────┘
                    │        split calibration slice        │  posterior spread
                    ▼                      ┌────────────────┴──────────────┐
        ┌───────────────────────┐          │ Monte-Carlo repricing          │
        │ Split-conformal layer  │◀─────────│ s~posterior ⇒ price dist.      │
        │ (conformal.py) → q     │          │ → point, σ, credible interval  │
        └───────────┬───────────┘          └────────────────┬──────────────┘
                    │ guaranteed coverage                    │
                    ▼                                        ▼
        ┌─────────────────────────────────────────────────────────────────┐
        │ ValuationResult: price, price_std, spread_bps,                    │
        │ Bayesian credible [lo,hi], conformal [lo,hi]                      │
        └─────────────────────────────────────────────────────────────────┘
                    │
                    ▼  scored against hidden fair values (out-of-sample)
        calibration.py → coverage, PIT-KS, CRPS, pinball, RMSE/MAE
```

---

## Why this is an *inference* problem (not a lookup)

Illiquid bonds have **no observable price**. We recover their fair value by
learning the market-implied **credit/liquidity spread surface** from liquid
comparables and extrapolating it — with honest uncertainty — to instruments the
market does not actively quote. The data generator draws every bond (liquid and
illiquid) from the *same* latent process with irreducible idiosyncratic noise,
so the engine is scored purely **out-of-sample** and cannot memorise anything.

## Repository layout

```
yubi-challenge-illiquid-valuation/
├── README.md              # this file (flow + run commands)
├── SUBMISSION.md          # technical write-up (challenge template)
├── Dockerfile             # pinned production container
├── Makefile               # one-command routines
├── pyproject.toml         # package + pinned build deps
├── requirements.txt       # fully pinned runtime deps
├── src/yubivaluation/
│   ├── daycount.py        # ACT/365F, ACT/360, 30/360, ACT/ACT-ISDA
│   ├── instruments.py     # Bond: cash-flows, pricing, YTM (price↔yield parity)
│   ├── curve.py           # Nelson-Siegel-Svensson zero curve + calibration
│   ├── gp.py              # from-scratch GP regressor (type-II MLE)
│   ├── conformal.py       # split-conformal coverage guarantee
│   ├── inference.py       # end-to-end valuation engine
│   ├── calibration.py     # coverage / PIT / CRPS / pinball diagnostics
│   ├── data.py            # synthetic latent-process market generator
│   ├── io.py              # JSON instrument ingestion (external/out-of-sample)
│   └── cli.py             # one-command runner
├── examples/
│   └── sample_instruments.json   # runnable sample evaluation universe
└── tests/                 # unit, edge-case & invariant suite (36 tests)
```

## Representative output

```
 Bayesian credible coverage  : 91.7% (nominal 90%)
 conformal coverage          : 100.0%   (guaranteed ≥ 90%)
 point RMSE / MAE            : ~1.0 / ~0.7  (prices on a ~par scale)
 PIT KS statistic            : ~0.12
 end-to-end runtime          : <0.5s
```

## Dependencies

Python `3.12.*`, `numpy==1.26.4`, `scipy==1.13.1` (test: `pytest==8.3.4`). All
pinned for reproducible container builds. The Gaussian Process is implemented
from scratch on NumPy/SciPy — no heavyweight ML framework — keeping the build
small, deterministic, and auditable.
