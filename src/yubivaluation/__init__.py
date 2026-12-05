"""Yubi Illiquid Asset Valuation & Uncertainty Calibration engine.

A deterministic inference engine that prices non-actively-traded fixed-income
instruments and attaches rigorous, mathematically sound confidence metrics:

* a Bayesian predictive distribution (Gaussian-Process spread model propagated
  through the pricing function by Monte-Carlo), and
* a distribution-free split-conformal interval with a finite-sample marginal
  coverage guarantee.
"""

from .daycount import DayCount, year_fraction
from .instruments import Bond
from .curve import ZeroCurve, fit_zero_curve
from .gp import GaussianProcessRegressor
from .conformal import SplitConformalRegressor
from .inference import IlliquidValuationEngine, ValuationResult

__version__ = "1.0.0"

__all__ = [
    "DayCount",
    "year_fraction",
    "Bond",
    "ZeroCurve",
    "fit_zero_curve",
    "GaussianProcessRegressor",
    "SplitConformalRegressor",
    "IlliquidValuationEngine",
    "ValuationResult",
    "__version__",
]
