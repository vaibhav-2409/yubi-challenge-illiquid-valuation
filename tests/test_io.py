import json

import numpy as np
import pytest

from yubivaluation.data import generate_dataset
from yubivaluation.inference import IlliquidValuationEngine
from yubivaluation.io import dataset_to_json_dict, load_instruments


def test_roundtrip_load(tmp_path):
    ds = generate_dataset(seed=5, n_liquid=40, n_illiquid=10)
    path = tmp_path / "u.json"
    path.write_text(json.dumps(dataset_to_json_dict(ds)), encoding="utf-8")

    li = load_instruments(str(path))
    assert len(li.benchmark_bonds) == len(ds.benchmark_bonds)
    assert len(li.liquid_bonds) == len(ds.liquid_bonds)
    assert li.illiquid_true_prices is not None
    assert np.allclose(li.benchmark_prices, ds.benchmark_prices)
    # The loaded universe prices through the engine end-to-end.
    eng = IlliquidValuationEngine(alpha=0.1, n_mc=1500, seed=5)
    eng.fit(li.benchmark_bonds, li.benchmark_prices, li.liquid_bonds, li.liquid_prices)
    r = eng.value(li.illiquid_bonds[0])
    assert r.conformal_low < r.price < r.conformal_high


def test_missing_true_price_yields_none(tmp_path):
    ds = generate_dataset(seed=5, n_liquid=40, n_illiquid=10)
    d = dataset_to_json_dict(ds)
    for b in d["illiquid_bonds"]:
        b.pop("true_price", None)
    path = tmp_path / "u.json"
    path.write_text(json.dumps(d), encoding="utf-8")
    li = load_instruments(str(path))
    assert li.illiquid_true_prices is None


def test_validation_errors(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"benchmark_bonds": [], "liquid_bonds": [], "illiquid_bonds": []}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_instruments(str(path))

    # missing required price on a benchmark entry
    d = {
        "benchmark_bonds": [{"maturity": 2, "coupon_rate": 0.04} for _ in range(3)],
        "liquid_bonds": [{"maturity": 5, "coupon_rate": 0.05, "price": 99} for _ in range(6)],
        "illiquid_bonds": [{"maturity": 5, "coupon_rate": 0.05}],
    }
    path.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(ValueError):
        load_instruments(str(path))
