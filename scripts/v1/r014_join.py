"""R014 predictions that need R010's rows: P2 (determinism on M2b), P4 vs R010's contrast, P7 (M0c vs M0), P8 (rate sweep).
Cross-run Delta = difference of cell means; CI from the two cells' CIs as if independent (conservative, unpaired)."""
from pathlib import Path

import numpy as np
import pandas as pd

R = Path("results/v1/tables")
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 500)
SIX = ["chronos2", "moirai2", "sundial", "t0", "timesfm25", "tirex"]


def rd(run, name, models=SIX):
    fs = [R / run / m / f"{name}.csv" for m in models if (R / run / m / f"{name}.csv").exists()]
    return pd.concat([pd.read_csv(f) for f in fs if f.stat().st_size > 2], ignore_index=True)


# P2: same M2b masks in both runs -> B0-mnar WQL per config must agree (< 1e-5 relative)
a, b = rd("R010", "tfc"), rd("R014", "tfc")
k = ["config_id", "model"]
m = a[k + ["wql_B0-mnar", "wql_B0-m0", "H1_rel_gap", "H1_lo", "H1_hi", "n_windows"]].merge(
    b[k + ["wql_B0-mnar", "wql_B0-m0", "H1_rel_gap", "n_windows"]], on=k, suffixes=("_10", "_14"))
m = m[m.config_id.str.contains("M2b")]
m["rel_mnar"] = (m["wql_B0-mnar_14"] - m["wql_B0-mnar_10"]).abs() / m["wql_B0-mnar_10"]
m["H1_14_in_R010_CI"] = (m.H1_rel_gap_14 >= m.H1_lo) & (m.H1_rel_gap_14 <= m.H1_hi)
print("== P2 determinism, B0-mnar on R010's M2b masks (configs in both runs):", len(m))
print(m.groupby("model").agg(n=("rel_mnar", "size"), max_rel=("rel_mnar", "max"), med_rel=("rel_mnar", "median"),
                             same_windows=("n_windows_14", lambda s: bool((s == m.loc[s.index, "n_windows_10"]).all())),
                             H1_in_CI=("H1_14_in_R010_CI", "mean")).to_string())
print("worst:", m.sort_values("rel_mnar").tail(3)[k + ["rel_mnar"]].to_string(index=False))

# P4: R014 placement (B0-mnar vs B0-m0b, same M2b mask) vs R010's M2b-vs-M0b contrast on D11 M2b 30%
c10 = rd("R010", "tfc_contrast")
c10 = c10[(c10.dataset == "d11_pemsbay") & c10.mechanism.str.startswith("M2b_m30")]
p14 = rd("R014", "tfc_pooled")
p14 = p14[(p14.dataset == "d11_pemsbay") & (p14.mechanism == "M2b_m30")]
q = c10[["model", "H1_rel_gap"]].rename(columns={"H1_rel_gap": "R010_contrast"}).merge(
    p14[["model", "placement_rel", "placement_lo", "placement_hi", "shape_rel", "H1_rel_gap"]], on="model")
q["diff_pp"] = 100 * (q.placement_rel - q.R010_contrast)
print("\n== P4 D11 M2b 30%: R014 placement vs R010 M2b-vs-M0b contrast (pp)")
print((q.set_index("model") * 100).round(1).assign(diff_pp=q.set_index("model").diff_pp.round(1)).to_string())

# P7/P8: T-now Delta vs M0 at the same rate, M0 cell from whichever run has it
t10, t14 = rd("R010", "tnow_pooled"), rd("R014", "tnow_pooled", SIX + ["ts-icl", "chronos3-small", "chronos3"])
t = pd.concat([t10.assign(run="R010"), t14.assign(run="R014")], ignore_index=True)
t["rate"] = t.mechanism.str.rsplit("_", n=1).str[1]
t["se"] = (t.hi - t.lo) / 3.92
m0 = t[t.mechanism.str.match(r"M0_m\d+$")].drop_duplicates(["dataset", "model", "rate"], keep="last")
m0 = m0.set_index(["dataset", "model", "rate"])[["signed_err_z", "se"]]


def delta(mech_prefix):
    x = t[t.mechanism.str.startswith(mech_prefix + "_")].drop_duplicates(["dataset", "model", "mechanism"], keep="last")
    rows = []
    for _, r in x.iterrows():
        key = (r.dataset, r.model, r.rate)
        paired = pd.notna(r.delta_vs_m0)
        if paired:
            d, lo, hi, how = r.delta_vs_m0, r.d_lo, r.d_hi, "paired"
        elif key in m0.index:
            z0, s0 = m0.loc[key]
            d = r.signed_err_z - z0
            s = np.hypot(r.se, s0)
            lo, hi, how = d - 1.96 * s, d + 1.96 * s, "unpaired"
        else:
            d = lo = hi = np.nan
            how = "no M0"
        rows.append(dict(dataset=r.dataset, model=r.model, mech=r.mechanism, run=r.run, d=d, lo=lo, hi=hi, how=how))
    return pd.DataFrame(rows)


d7 = delta("M0c")
d7["small_or_null"] = (d7.d.abs() < 0.05) | ((d7.lo <= 0) & (d7.hi >= 0))
print("\n== P7 M0c T-now Delta vs M0 (sigma units)")
print(d7.round(3).sort_values(["mech", "dataset", "model"]).to_string(index=False))
for mech in ["M0c_m10", "M0c_m30"]:
    s = d7[d7.mech == mech].pivot(index="model", columns="dataset", values="small_or_null")
    print(mech, "sets passing per model:", s.sum(1).to_dict())
d2b = delta("M2b")
cmp = d7.merge(d2b, on=["dataset", "model"], suffixes=("", "_m2b"))
cmp = cmp[cmp.mech.str[-3:] == cmp.mech_m2b.str[-3:]]
print("M0c |Delta| < M2b |Delta| share:", (cmp.d.abs() < cmp.d_m2b.abs()).mean().round(2), "of", len(cmp))

d8 = delta("M2a-up")
d8["rate"] = d8.mech.str.rsplit("_", n=1).str[1]
piv = d8.pivot_table(index=["dataset", "model"], columns="rate", values="d")
piv = piv[[c for c in ["m05", "m10", "m30", "m50"] if c in piv]]
a_ = piv.abs()
piv["falls"] = (a_.diff(axis=1).iloc[:, 1:] < 0).all(axis=1) & a_.notna().all(axis=1)
print("\n== P8 M2a-up T-now Delta by rate (R010 m30 joined)")
print(piv.round(3).to_string())
ok = piv[piv.index.get_level_values("model").isin(SIX + ["timesfm2.5"])]
print("monotone fall, sets per model:", ok.falls.groupby(level="model").sum().to_dict())
