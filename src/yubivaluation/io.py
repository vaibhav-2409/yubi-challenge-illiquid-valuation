"""Instrument ingestion for out-of-sample / evaluator-supplied data.

The engine's programmatic API already accepts arbitrary ``Bond`` objects; this
module adds a stable, documented *file* interface so the exact same pipeline can
be executed against external evaluation data without code changes.

Input schema (JSON)::

    {
      "benchmark_bonds": [            # liquid risk-free curve instruments
        {"maturity": 2.0, "coupon_rate": 0.045, "frequency": 2,
         "face": 100.0, "price": 99.81},
        ...
      ],
      "liquid_bonds": [               # actively quoted credit comparables
        {"maturity": 5.0, "coupon_rate": 0.06, "frequency": 2, "face": 100.0,
         "rating": 3, "sector": 1, "price": 97.42},
        ...
      ],
      "illiquid_bonds": [             # targets to value (no observed price)
        {"maturity": 7.5, "coupon_rate": 0.055, "frequency": 2, "face": 100.0,
         "rating": 4, "sector": 2, "true_price": 88.10},   # true_price optional
        ...
      ]
    }

``price`` is mandatory for benchmark and liquid bonds. ``true_price`` is optional
for illiquid bonds; when present for *all* of them, the CLI additionally emits an
out-of-sample calibration report.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from .instruments import Bond


@dataclass
class LoadedInstruments:
    benchmark_bonds: list[Bond]
    benchmark_prices: np.ndarray
    liquid_bonds: list[Bond]
    liquid_prices: np.ndarray
    illiquid_bonds: list[Bond]
    illiquid_true_prices: np.ndarray | None


def _bond_from_dict(d: dict, *, require_credit_fields: bool) -> Bond:
    try:
        maturity = float(d["maturity"])
        coupon_rate = float(d["coupon_rate"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"bond entry missing/invalid maturity or coupon_rate: {d}") from exc
    return Bond(
        maturity=maturity,
        coupon_rate=coupon_rate,
        frequency=int(d.get("frequency", 2)),
        face=float(d.get("face", 100.0)),
        rating=int(d.get("rating", 0)),
        sector=int(d.get("sector", 0)),
    )


def _prices(entries: list[dict], key: str, section: str) -> np.ndarray:
    out = []
    for e in entries:
        if key not in e or e[key] is None:
            raise ValueError(f"'{section}' entry missing required '{key}': {e}")
        out.append(float(e[key]))
    return np.asarray(out, dtype=float)


def load_instruments(path: str) -> LoadedInstruments:
    """Load and validate an instrument universe from a JSON file."""
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    for section in ("benchmark_bonds", "liquid_bonds", "illiquid_bonds"):
        if section not in data or not isinstance(data[section], list):
            raise ValueError(f"input JSON must contain list field '{section}'")

    if len(data["benchmark_bonds"]) < 3:
        raise ValueError("need at least 3 benchmark_bonds to calibrate the curve")
    if len(data["liquid_bonds"]) < 6:
        raise ValueError("need at least 6 liquid_bonds for GP + conformal split")
    if len(data["illiquid_bonds"]) < 1:
        raise ValueError("need at least 1 illiquid_bond to value")

    benchmark_bonds = [_bond_from_dict(d, require_credit_fields=False) for d in data["benchmark_bonds"]]
    benchmark_prices = _prices(data["benchmark_bonds"], "price", "benchmark_bonds")
    liquid_bonds = [_bond_from_dict(d, require_credit_fields=True) for d in data["liquid_bonds"]]
    liquid_prices = _prices(data["liquid_bonds"], "price", "liquid_bonds")
    illiquid_bonds = [_bond_from_dict(d, require_credit_fields=True) for d in data["illiquid_bonds"]]

    trues = [d.get("true_price") for d in data["illiquid_bonds"]]
    illiquid_true_prices = (
        np.asarray([float(t) for t in trues], dtype=float)
        if all(t is not None for t in trues)
        else None
    )

    return LoadedInstruments(
        benchmark_bonds=benchmark_bonds,
        benchmark_prices=benchmark_prices,
        liquid_bonds=liquid_bonds,
        liquid_prices=liquid_prices,
        illiquid_bonds=illiquid_bonds,
        illiquid_true_prices=illiquid_true_prices,
    )


def dataset_to_json_dict(ds) -> dict:
    """Serialise a synthetic :class:`~yubivaluation.data.Dataset` to the input schema.

    Used to emit a committed *sample evaluation data* file that round-trips
    through :func:`load_instruments`.
    """
    def _b(bond: Bond, price=None, true_price=None) -> dict:
        d = {
            "maturity": bond.maturity,
            "coupon_rate": bond.coupon_rate,
            "frequency": bond.frequency,
            "face": bond.face,
            "rating": bond.rating,
            "sector": bond.sector,
        }
        if price is not None:
            d["price"] = float(price)
        if true_price is not None:
            d["true_price"] = float(true_price)
        return d

    return {
        "benchmark_bonds": [
            _b(b, price=p) for b, p in zip(ds.benchmark_bonds, ds.benchmark_prices)
        ],
        "liquid_bonds": [
            _b(b, price=p) for b, p in zip(ds.liquid_bonds, ds.liquid_prices)
        ],
        "illiquid_bonds": [
            _b(b, true_price=tp)
            for b, tp in zip(ds.illiquid_bonds, ds.illiquid_true_prices)
        ],
    }
