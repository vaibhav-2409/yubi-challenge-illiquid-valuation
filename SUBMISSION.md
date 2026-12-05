**Submission Header:** Problem 2 — Illiquid Asset Valuation & Uncertainty Calibration
**Candidate Name:** Vaibhav Sharma
**Institution & Roll Identifier:** Vellore Institute of Technology, Chennai | 23BCE1289 (Neo ID: M3H7X1A6)
**GitHub Repository Link:** https://github.com/vaibhav-2409/yubi-challenge-illiquid-valuation
**Target Commit Hash:** 49dcda76d5b0f42c3754130ef9aa178a3309dd05

## 1. Problem Definition
Price fixed-income instruments that are **not actively traded**, so no market
quote exists. The output must be a point estimate *plus* a defensible,
mathematically grounded confidence metric. The hard part is uncertainty: an
illiquid bond's fair value depends on a credit/liquidity spread we can only
*infer* from liquid comparables, and that inference is itself uncertain.

## 2. Solution Approach (use case)
From a dealer's view: feed the engine (a) liquid government benchmarks and (b)
actively quoted credit bonds. It returns, for any illiquid bond, a fair price
with two intervals.
Steps: (1) calibrate a risk-free zero curve to benchmarks; (2) invert each
liquid credit price into a market-implied **Z-spread**; (3) fit a probabilistic
**Gaussian Process** mapping bond features → spread; (4) for a target bond,
sample spreads from the GP posterior and reprice under each draw → a full price
distribution (point, σ, credible interval); (5) a held-out slice calibrates a
**split-conformal** layer that upgrades the interval to a *distribution-free*
coverage guarantee.
**Trade-off:** I model the *spread* and reuse exact discounting, rather than
regressing price directly. Rationale — spread is the stationary, cross-sectional
signal; exact cash-flow pricing enforces financial consistency the model would
otherwise have to relearn, and keeps extrapolation arbitrage-sane.

## 3. User Interface
A one-command CLI (`python -m yubivaluation.cli price …` / `make run` /
`docker run`) prints a valuation table + calibration dashboard and writes a
structured JSON report (fitted curve, conformal quantile, per-bond intervals).

## 4. System Architecture & Technical Approach
**Formulation.** Risk-free curve via **Nelson-Siegel-Svensson**:
`z(t)=β₀+β₁L₁+β₂L₂+β₃L₃`, DF `=exp(−z(t)t)`, calibrated by bounded nonlinear
least-squares on price residuals. Credit price `=Σ cashflowⱼ·exp(−(z(tⱼ)+s)tⱼ)`;
the Z-spread `s` is solved per liquid bond by Brent root-finding. The spread
surface is a GP: `s(x)=GP(0,k)`, ARD squared-exponential kernel + homoscedastic
noise, hyperparameters by exact **log-marginal-likelihood** maximisation
(Cholesky solve, L-BFGS-B, deterministic multi-start). Posterior
`s|data ~ N(μ_s,σ_s²)` is pushed through the (monotone, smooth) pricing map by
Monte-Carlo to yield the price law.
**Data structures / primitives.** Vectorised NumPy; the MC repricing broadcasts
`(draws × cashflows)` in one einsum-style reduction. Cholesky factorisation is
cached at fit time so each prediction is an O(n·m) back-substitution. No ML
framework — the GP is hand-written (~120 LOC) for determinism, a tiny
dependency surface, and full auditability, matching a small-to-medium bond
universe where exact GP inference is cheap.

## 5. Invariants, Concurrency & Edge Conditions
Guaranteed invariants, each test-enforced: **(a)** price↔yield parity —
`YTM(price(y))=y` to 1e-8; **(b)** arbitrage-free curve — `DF(0)=1`,
`DF∈(0,1]`, non-increasing whenever instantaneous forwards are positive;
**(c)** GP predictive variance grows away from training support; **(d)**
split-conformal **marginal coverage ≥ 1−α** (verified across 300 exchangeable
splits); **(e)** full determinism given a seed. Edge cases covered:
zero-coupon bonds, near-zero/negative yields, 30/360 end-of-month and ACT/ACT
leap-year splits, prices outside the admissible spread window (clamped),
tiny calibration sets (conformal level clipped to 1), and unfitted-engine
guards. Adversarial generalisation: every scored bond is drawn with unseen
feature combinations + irreducible idiosyncratic noise, so coverage must hold
out-of-sample rather than by memorisation.

## 6. Empirical Benchmarks (seed 7, 90% level, 60 illiquid)
- Bayesian credible coverage **91.7%** vs 90% nominal; conformal **100%**
  (guaranteed ≥90%).
- Point **RMSE ≈ 1.0**, **MAE ≈ 0.69** on a ~par (100) price scale; bias −0.19.
- **PIT-KS ≈ 0.12**, Gaussian **CRPS ≈ 0.48**, pinball ≈ 0.09.
- End-to-end runtime **< 0.5s** (CPU). Baseline: a flat-spread model yields
  materially worse PIT/CRPS and under-covers. Environment: Python 3.12,
  numpy 1.26.4, scipy 1.13.1; synthetic latent-process data (NSS curve +
  rating/sector/maturity spread surface + 15bps idiosyncratic noise).

## 7. Trade-Off Analysis & Scalability Limits
Exact GP is O(n³) train / O(n²) memory — fine for hundreds–low-thousands of
comparables, the realistic liquid universe per sector. **Bottleneck at 10×:** GP
Cholesky dominates. **Remediation:** sparse/inducing-point GP (variational FITC)
or block-diagonal GPs per rating×sector, reducing cost to O(nm²); Monte-Carlo is
embarrassingly parallel and vectorised. I chose exact inference over
flexibility for calibration fidelity and reproducibility at current scale.

## 8. AI Assistance Audit Log
**Tools:** Cursor (Claude) for scaffolding, docstrings, and test drafting.
**Flawed-logic instance:** an AI-suggested conformal test calibrated on
all-identical residuals (`y=μ=0`), making every nonconformity score 0, so the
conformal quantile `q=0` and all interval widths collapsed to 0 — the
"wider σ ⇒ wider interval" assertion then compared `0>0` and failed.
**Diagnosis:** degenerate calibration, not an engine bug; conformal width scales
with `q·σ` and `q` was identically zero. **Fix:** calibrate on genuinely random
residuals so `q>0`, restoring a valid, non-degenerate width-monotonicity check.
