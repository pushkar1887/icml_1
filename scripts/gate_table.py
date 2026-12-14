"""Combine the pooled tables of several runs into the S2 gate table (plan §11 S2 row, §11.1 step 1).

    python scripts/gate_table.py --out results/v1/tables/S2_gate.csv <tables dir> [<tables dir> ...]

kill_thr_sd = the kill rule's "5% of the series' IQR" (§2) in entity-sd units: 0.05 x median over entities of
IQR/sd on the test split (measured 2026-12-04; D11 speeds have IQR = 0.67 sd, far from Gaussian 1.35).
bias_x_thr = abs(T-now delta vs M0) / kill_thr_sd: above 1 means the bias is not negligible.
"""
import sys
from pathlib import Path
import pandas as pd

THR = {"d08_ett": 0.0680, "d09_weather": 0.0664, "d11_pemsbay": 0.0337}  # 5% of IQR in sd units (test split)
fc, now = [], []
args = sys.argv[1:]
out = Path(args[args.index("--out") + 1]); dirs = [a for i, a in enumerate(args) if a != "--out" and (i == 0 or args[i - 1] != "--out")]
for d in dirs:
    d = Path(d)
    fc.append(pd.read_csv(d / "tfc_pooled.csv")); now.append(pd.read_csv(d / "tnow_pooled.csv"))
fc, now = pd.concat(fc), pd.concat(now)
now = now[~now.mechanism.str.startswith("M0")]
m = fc.merge(now[["dataset", "mechanism", "model", "delta_vs_m0", "d_lo", "d_hi", "share_above_q90"]],
             on=["dataset", "mechanism", "model"], how="left")
m["kill_thr_sd"] = m.dataset.map(THR)
m["bias_x_thr"] = m.delta_vs_m0.abs() / m.kill_thr_sd
cols = ["model", "dataset", "mechanism", "H1_rel_gap", "H1_lo", "H1_hi", "H1_mde80", "H1_verdict",
        "delta_vs_m0", "d_lo", "d_hi", "bias_x_thr", "OSin_rel_vs_b0", "OSout_rel_vs_b0", "B4_rel_vs_m0", "LI_share"]
m = m[[c for c in cols if c in m]].sort_values(["mechanism", "model", "dataset"])
pd.set_option("display.width", 250)
print(m.round(3).to_string(index=False))
out.parent.mkdir(parents=True, exist_ok=True)
m.to_csv(out, index=False)
