"""The S0 mask diagnostics (plan.md §5.2) on a tiny synthetic dataset: L17, L21, contexts, tails."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def _series(n=6, T=24000, seed=0):  # 144k points: binomial sd of m̂ ≈ 0.0012
    rng = np.random.default_rng(seed)
    ys = [lfilter([1.0], [1.0, -0.8], rng.standard_normal(T)) for _ in range(n)]
    ys[0][100:110] = np.nan  # a native gap
    return ys


MECHS = [{"name": "M0"}, {"name": "M2a", "direction": "up"}, {"name": "M2a", "direction": "polar", "b": "inf"},
         {"name": "M2a", "direction": "balanced", "b": 1.0}, {"name": "M2a", "direction": "down", "link": "probit"},
         {"name": "M1", "side": "two-sided"}, {"name": "M2b", "direction": "two-sided"},
         {"name": "M2a", "direction": "up", "calib": "prosp"}, {"name": "M0b", "dur": "empirical"}]


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    from mnarfm import io

    d = tmp_path_factory.mktemp("diag")
    data_dir, mask_dir = d / "data" / "v2", d / "masks" / "v2"
    io.save_series(_series(), data_dir / "dsyn.parquet", {"name": "dsyn", "split_index": {"calibration": [0, 12000], "test": [12000, 24000]}})
    c = {"run_id": "T", "data_dir": str(data_dir), "mask_dir": str(mask_dir), "datasets": ["dsyn"], "mechanisms": MECHS,
         "rates": [0.3], "seeds": [0], "L": 128, "H": 12, "split": [0.5, 1.0], "stride": 12, "n_windows": 200,
         "window_seed": 1, "gap_seed": 2, "unit_seed": 3, "calib_span": {"dsyn": "calibration"}, "dur_span": {"dsyn": "all"}}
    p = d / "cfg.yaml"
    p.write_text(yaml.safe_dump(c), encoding="utf-8")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_masks.py"), "--config", str(p)], check=True,
                   env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONUTF8": "1"})
    return c


def test_every_mask_passes_l17_and_l21(cfg):
    from mask_diagnostics import diagnose

    for mech in MECHS:
        r = diagnose(cfg, "dsyn", mech, 0.3, 0)
        if mech.get("calib") == "prosp":
            assert r["l17_pass"] == "" and abs(r["calib_rate"] - 0.3) < 0.01
        else:
            assert r["l17_pass"] is True, r
        if mech["name"] in ("M2b", "M0b"):
            assert r["l21_mismatch"] is None
        else:
            assert r["l21_mismatch"] == 0, r
        assert 0 <= r["empty_context_share"] <= 1 and r["n_windows"] == 200
        assert abs(r["hidden_high_share"] + r["hidden_low_share"] - 1) < 1e-9


def test_l21_detects_a_tampered_mask(cfg):
    import pandas as pd
    from make_masks import mask_id
    from mask_diagnostics import diagnose

    mech = {"name": "M2a", "direction": "up"}
    p = Path(cfg["mask_dir"]) / "dsyn" / f"{mask_id(mech, 0.3, 0)}.parquet"
    df = pd.read_parquet(p)
    df.loc[0, "length"] += 1  # one extra hidden point
    df.to_parquet(p, index=False)
    assert diagnose(cfg, "dsyn", mech, 0.3, 0)["l21_mismatch"] >= 1


def test_tail_shares_follow_the_direction(cfg):
    from mask_diagnostics import diagnose

    assert diagnose(cfg, "dsyn", {"name": "M2a", "direction": "down", "link": "probit"}, 0.3, 0)["hidden_low_share"] > 0.8
    pol = diagnose(cfg, "dsyn", {"name": "M2a", "direction": "polar", "b": "inf"}, 0.3, 0)
    assert 0.3 < pol["hidden_high_share"] < 0.7  # symmetric AR(1): both tails
