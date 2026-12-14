"""M0 calibration of every model's T-now predictive (plan.md §5.6 ladder step 4, law L5).

    python scripts/calibration_table.py --out results/v1/tables/S2_m0_calibration.csv results/v1/tables/R001 ...

Reads the per-seed T-now tables written by aggregate.py (``tnow_<model>*.csv``, not the pooled ones) and
reports, per model x dataset under M0: mean PIT KS, the Kolmogorov p-value of each seed at its own n,
80% coverage and the share of truths above q0.9. Under M0 the masked points are a random sample, so a
calibrated model has KS p > 0.01, cov80 = 0.80 and share above q0.9 = 0.10.
The p-value treats masked points as independent; M0 gaps have mean run 1.4 (R006), so this is close.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kstwobign


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    files = [f for d in a.dirs for f in Path(d).glob("tnow_*.csv") if "pooled" not in f.name]
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d = d[d["mask"].str.startswith("M0")].copy()
    d["dataset"] = d["config_id"].str.extract(r"(d\d\d_[a-z]+)", expand=False)
    d["ks_p"] = kstwobign.sf(d["pit_ks"] * np.sqrt(d["n_points"]))
    g = d.groupby(["model", "dataset"]).agg(
        n_seeds=("ks_p", "size"), n_points=("n_points", "mean"), pit_ks=("pit_ks", "mean"),
        ks_p_min=("ks_p", "min"), ks_p_max=("ks_p", "max"), cov80=("cov80", "mean"),
        share_above_q90=("share_above_q90", "mean")).reset_index()
    g["all_seeds_p_lt_0.01"] = g["ks_p_max"] < 0.01
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    g.round(4).to_csv(a.out, index=False)
    print(g.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
