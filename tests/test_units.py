"""S3 unit building and the pattern-matched contrast (plan.md §11 S3, §19 2026-12-05)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from aggregate import tfc_contrast  # noqa: E402
from build_units import per_ds, split_parts, tfc_arms  # noqa: E402

from mnarfm.windows import sample_windows  # noqa: E402

TAUS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def test_per_ds_default():
    assert per_ds({"a": 1, "default": 2}, "a") == 1
    assert per_ds({"a": 1, "default": 2}, "b") == 2
    assert per_ds([0.8, 1.0], "b") == [0.8, 1.0]


def test_sample_windows_entity_filter_and_all():
    ys = [np.arange(1000.0) for _ in range(4)]
    allw = sample_windows(ys, 100, 10, [0.0, 1.0], 10, None, seed="t")
    some = sample_windows(ys, 100, 10, [0.0, 1.0], 10, None, seed="t", entities=[1, 3])
    assert len(allw) == 4 * 90 and {w.entity for w in some} == {1, 3} and len(some) == 2 * 90


def test_tfc_arms_b4_once_and_drop():
    cfg = {"arms": {"M2a-up": ["B0-mnar", "B0-m0", "B4-full", "B0LI-mnar"]}, "b4_seeds": [0],
           "arms_drop": {"sundial": ["B0LI-mnar"]}}
    assert tfc_arms(cfg, "M2a-up", 0, "tirex") == ["B0-mnar", "B0-m0", "B4-full", "B0LI-mnar"]
    assert tfc_arms(cfg, "M2a-up", 3, "tirex") == ["B0-mnar", "B0-m0", "B0LI-mnar"]
    assert tfc_arms(cfg, "M2a-up", 0, "sundial") == ["B0-mnar", "B0-m0", "B4-full"]
    assert tfc_arms(cfg, "M2b", 0, "tirex") is None


def test_split_parts_complete_and_balanced():
    units = [{"cost": c, "id": i} for i, c in enumerate([6, 6, 4, 4, 1, 1, 1, 1])]
    parts = split_parts(units, 2)
    assert sorted(u["id"] for p in parts for u in p) == list(range(8))
    assert abs(sum(u["cost"] for u in parts[0]) - sum(u["cost"] for u in parts[1])) <= 1


def test_tfc_contrast_recovers_gap():
    rows, rng = [], np.random.default_rng(0)
    for mech, mult in (("M2b", 1.10), ("M0b", 1.0)):
        for s in range(3):
            for e in range(25):
                for o in range(4):
                    base = 1.0 + rng.random()
                    rows.append({"config_id": f"tfc|dx|{mech}_m30_s{s}|mod", "arm": "B0-mnar", "model": "mod",
                                 "mask": f"data/masks/dx/{mech}_m30_s{s}.parquet", "entity": e, "origin": o,
                                 "sum_abs_y": 10.0, **{f"pl_{t:.2f}": base * mult for t in TAUS}})
    out = tfc_contrast(pd.DataFrame(rows), TAUS, np.random.default_rng(1))
    assert list(out.mechanism) == ["M2b_m30_vs_M0b"]
    # independent noise per arm: the gap is 10% in expectation, the CI must cover it
    r = out.iloc[0]
    assert r.H1_lo < 0.10 < r.H1_hi and r.n_seeds == 3 and r.ci == "entity-cluster"
