"""scripts/hw_compare.py: identical outputs pass; a cell-mean shift above 5e-4, a missing row or a changed non-finite
pattern fails; a rounding-sized change passes (the R029 gate, plan.md §20)."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("hw_compare", ROOT / "scripts" / "hw_compare.py")
hw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hw)


def _fc(n=40, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"config_id": "tfc|d05_penmanshiel|M2a-up_b1_m30_s0|m", "arm": "B0-mnar", "mask": "M2a-up",
                       "entity": np.arange(n) % 4, "origin": np.arange(n), "model": "m", "dataset": "d05_penmanshiel",
                       "task": "tfc"})
    for t in hw.TAUS:
        df[f"pl_{t:.2f}"] = rng.random(n) + 0.5
    return df


def _now(n=30):
    return pd.DataFrame({"config_id": "tnow|d02_aqs|M2a-up_b1_m30_s0|m", "arm": "mnar", "mask": "M2a-up",
                         "entity": 0, "onset": np.arange(n), "step": 0, "y": np.linspace(1, 2, n),
                         "q": [list(np.linspace(0.5, 2.5, 9)) for _ in range(n)], "model": "m", "dataset": "d02_aqs",
                         "task": "tnow"})


def _pass(ref, new, task):
    s, _ = hw.compare(ref, new, task)
    return bool(hw.verdict(s)["pass"].iloc[0])


def test_identical_and_rounding_pass():
    ref = _fc()
    assert _pass(ref, ref.copy(), "tfc")
    new = ref.copy()
    new["pl_0.50"] *= 1 + 1e-7
    assert _pass(ref, new, "tfc")
    assert _pass(_now(), _now(), "tnow")


def test_shift_missing_row_and_nonfinite_fail():
    ref = _fc()
    new = ref.copy()
    new[[c for c in new if c.startswith("pl_")]] *= 1.001  # 1e-3 relative on the cell mean
    assert not _pass(ref, new, "tfc")
    assert not _pass(ref, ref.iloc[1:].copy(), "tfc")
    new = ref.copy()
    new.loc[0, "pl_0.10"] = np.nan
    assert not _pass(ref, new, "tfc")
    now = _now()
    moved = now.copy()
    moved["q"] = [list(np.asarray(v) + 0.05) for v in moved.q]
    assert not _pass(now, moved, "tnow")
