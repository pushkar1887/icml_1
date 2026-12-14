"""R014 predictions 3-10 from the per-model pooled tables (plan.md §20 R014).

    python r014_check.py <dir holding <model>/tfc_pooled.csv, tnow_pooled.csv>   (e.g. results/v1/tables/R014)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(sys.argv[1])
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 400)


def read(name):
    fs = [f for f in sorted(D.glob(f"*/{name}.csv")) if f.stat().st_size > 2]
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


fp, tp = read("tfc_pooled"), read("tnow_pooled")
SIX = ["chronos2", "tirex", "timesfm2.5", "moirai2", "sundial", "t0"]
pct = lambda s: (100 * s).round(1)  # noqa: E731
print("models:", sorted(fp.model.unique()) if len(fp) else [], "| T-now models:", sorted(tp.model.unique()) if len(tp) else [])
tag = lambda m: m.rsplit("_", 1)[0]  # noqa: E731
rate = lambda m: m.rsplit("_", 1)[1]  # noqa: E731

print("\n== P3 placebo: placement under M0b (CI covers 0 in >= 90% of cells, |placement| < 1%)")
pb = fp[fp.mechanism.str.startswith("M0b_") & fp.placement_rel.notna()]
cover = (pb.placement_lo <= 0) & (pb.placement_hi >= 0)
print(pb.assign(pl=pct(pb.placement_rel), lo=pct(pb.placement_lo), hi=pct(pb.placement_hi))[
    ["dataset", "mechanism", "model", "pl", "lo", "hi", "placement_verdict"]].to_string(index=False))
print(f"covers 0: {cover.sum()}/{len(pb)} = {cover.mean():.0%}; max |placement| {pct(pb.placement_rel.abs().max())}%")

print("\n== P4 Q15 split, M2b (placement < 0 on D11 for >= 5/6; shape+edges >= +10% for TimesFM, Sundial)")
q = fp[fp.mechanism.str.startswith("M2b_") & fp.placement_rel.notna()]
print(q.assign(H1=pct(q.H1_rel_gap), pl=pct(q.placement_rel), pl_lo=pct(q.placement_lo), pl_hi=pct(q.placement_hi),
               sh=pct(q.shape_rel))[["dataset", "mechanism", "model", "H1", "pl", "pl_lo", "pl_hi", "placement_verdict",
                                     "sh", "shape_verdict"]].sort_values(["mechanism", "dataset", "model"]).to_string(index=False))

print("\n== P5 D11 M2a down vs up at 30% (down > 0 resolved >= 5/6; down > up 6/6) and P6 D1 M2a-up (> 0 for >= 4/6)")
h = fp[fp.mechanism.isin(["M2a-down_m30", "M2a-up_m30", "M2a-polar_m30"])]
print(h.assign(H1=pct(h.H1_rel_gap), lo=pct(h.H1_lo), hi=pct(h.H1_hi), mde=pct(h.H1_mde80))[
    ["dataset", "mechanism", "model", "H1", "lo", "hi", "mde", "H1_verdict"]].sort_values(
    ["dataset", "mechanism", "model"]).to_string(index=False))

print("\n== P7 T1 under MAR: M0c T-now delta vs M0 (|d| < 0.05 or CI covers 0) ; P8 M2a-up |delta| falls with m")
if len(tp):
    t = tp[tp.mechanism.str.startswith(("M0c_", "M2a-up_", "M2b_"))].copy()
    print(t[["dataset", "mechanism", "model", "signed_err_z", "delta_vs_m0", "d_lo", "d_hi", "d_excludes_0"]].round(3)
          .sort_values(["dataset", "model", "mechanism"]).to_string(index=False))
    up = tp[tp.mechanism.str.startswith("M2a-up_")].assign(r=lambda x: x.mechanism.map(rate))
    piv = up.pivot_table(index=["dataset", "model"], columns="r", values="delta_vs_m0")
    have = [c for c in ["m05", "m10", "m30", "m50"] if c in piv]
    mono = piv[have].abs().apply(lambda r: bool(np.all(np.diff(r.dropna().to_numpy()) < 0)), axis=1)
    print(piv[have].round(3).assign(falls=mono).to_string())
    print("monotone fall by model:", mono.groupby(level="model").sum().to_dict())

print("\n== P9 T2 sign: median recorded/full scale ratio (< 1 for up/down/polar/M1, > 1 for M5)")
if "scale_ratio_median" in fp:
    s = fp[fp.scale_ratio_median.notna()].assign(t=lambda x: x.mechanism.map(tag))
    print(s.pivot_table(index=["t"], columns="model", values="scale_ratio_median", aggfunc="median").round(3).to_string())

print("\n== P10 extra rows: H1 sign of Chronos-3 small vs Chronos-2 on the primary M2a-up cells; base vs small on D11")
e = fp[fp.mechanism == "M2a-up_m30"].pivot_table(index="dataset", columns="model", values="H1_rel_gap")
print(pct(e).to_string())
