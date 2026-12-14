"""S3 closing report (plan.md §2 H1-H4, E1; §20 R015 predictions). Reads the per-model tables of every S3 run.

    python scripts/v1/s3_report.py                   # results/v1/tables/{R010,R014,R015}/<model>/*.csv

Later runs override earlier ones for the same (dataset, mechanism, model) cell (R014 re-ran nothing of R010's
primary cells except the Q15 arms; R015 adds D2-D7 and the H4 block).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

R = Path("results/v1/tables")
RUNS = ["R010", "R014", "R015"]
SIX = ["chronos2", "tirex", "timesfm2.5", "moirai2", "sundial", "t0"]
SETS = ["d01_camelsh", "d02_aqs", "d03_coops", "d04_wind", "d05_penmanshiel", "d06_sepsis", "d07_cgm",
        "d08_ett", "d09_weather", "d10_finance", "d11_pemsbay", "d12_skab"]
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 500)


def read(name):
    out = []
    for run in RUNS:
        for f in sorted((R / run).glob(f"*/{name}.csv")):
            if f.stat().st_size > 2:
                out.append(pd.read_csv(f).assign(run=run))
    if not out:
        return pd.DataFrame()
    d = pd.concat(out, ignore_index=True)
    key = ["config_id", "model"] if "config_id" in d else [c for c in ("dataset", "mechanism", "model") if c in d]
    return d.drop_duplicates(key, keep="last") if key else d


def count(d, col, mech, sign):
    x = d[(d.mechanism == mech) & d.model.isin(SIX)]
    v = x.groupby("dataset")[col].apply(lambda s: int((s == sign).sum()))
    return v.reindex(SETS)


def main():
    fp, tp, tail = read("tfc_pooled"), read("tnow_pooled"), read("tfc_tail")
    tn = read("tnow")

    print("== H1: M2a-up 30%, core models resolved > 0 / < 0 per set (holds: >= 4 of 6 on >= 8 of 12)")
    h1 = pd.DataFrame({"up>0": count(fp, "H1_verdict", "M2a-up_m30", "gap>0"),
                       "up<0": count(fp, "H1_verdict", "M2a-up_m30", "gap<0"),
                       "down>0": count(fp, "H1_verdict", "M2a-down_m30", "gap>0"),
                       "down<0": count(fp, "H1_verdict", "M2a-down_m30", "gap<0")})
    print(h1.to_string())
    n_sets = int((h1["up>0"] >= 4).sum())
    print(f"H1 as frozen: {n_sets} of 12 sets with >= 4 of 6 resolved > 0 -> {'holds' if n_sets >= 8 else 'fails'}")

    print("\n== R015 P3: informative-regime predictions (> 0: >= 4 of 6 resolved > 0; ~0: <= 2 of 6 resolved)")
    pred = {"d02_aqs": (">0", "~0"), "d03_coops": (">0", ">0"), "d04_wind": (">0", "~0"),
            "d05_penmanshiel": (">0", "~0"), "d06_sepsis": (">0", "~0"), "d07_cgm": (">0", ">0")}
    right = 0
    for ds, (pu, pdn) in pred.items():
        r = h1.loc[ds]
        if r.isna().all():
            print(f"{ds:16s} no tables yet")
            continue
        ok_u = (r["up>0"] >= 4) if pu == ">0" else (r["up>0"] + r["up<0"] <= 2)
        ok_d = (r["down>0"] >= 4) if pdn == ">0" else (r["down>0"] + r["down<0"] <= 2)
        right += int(bool(ok_u)) + int(bool(ok_d))
        print(f"{ds:16s} up {pu}: {'right' if ok_u else 'WRONG'} ({r['up>0']}+/{r['up<0']}-)   "
              f"down {pdn}: {'right' if ok_d else 'WRONG'} ({r['down>0']}+/{r['down<0']}-)")
    up_right = sum(int(h1.loc[ds, 'up>0'] >= 4) for ds in pred)
    print(f"right: {right} of 12 (needs >= 9), M2a-up {up_right} of 6 (needs >= 5)")

    print("\n== H2 direction: M2a-up 30% T-now delta vs M0 < 0 with CI excluding 0 (>= 5 of 6 on >= 8 of 12)")
    x = tp[(tp.mechanism == "M2a-up_m30") & tp.model.isin(SIX)]
    h2 = x.assign(neg=(x.d_hi < 0)).groupby("dataset").neg.sum().reindex(SETS)
    print(h2.to_string())
    print(f"H2 direction: {int((h2 >= 5).sum())} of 12 sets")

    print("\n== H2 slope: measured delta vs M0 on predicted T1 shift (q50 - E_tilted), M2a configs, seed level")
    if len(tn) and "B1_signed_err_z" in tn:
        t = tn.assign(dataset=tn.config_id.str.split("|").str[1], mech=tn["mask"].str.rsplit("_", n=1).str[0])
        m0 = t[t.mech.str.match(r"M0_m\d+$")].groupby(["dataset", "model", "mech"]).signed_err_z.mean()
        a = t[t.mech.str.startswith("M2a") & t.B1_signed_err_z.notna()].copy()
        a["rate"] = a.mech.str.rsplit("_", n=1).str[1]
        a["m0"] = [m0.get((d, mo, f"M0_{r}"), np.nan) for d, mo, r in zip(a.dataset, a.model, a.rate)]
        a = a.dropna(subset=["m0"])
        a["measured"] = a.signed_err_z - a.m0
        a["predicted"] = a.signed_err_z - a.B1_signed_err_z
        X, Y = a.predicted.to_numpy(), a.measured.to_numpy()
        slope, icpt = np.polyfit(X, Y, 1)
        r2 = np.corrcoef(X, Y)[0, 1] ** 2
        cells = a.groupby(["dataset", "model"]).indices
        keys = list(cells)
        rng = np.random.default_rng(0)
        boots = []
        for _ in range(2000):
            idx = np.concatenate([cells[keys[i]] for i in rng.integers(0, len(keys), len(keys))])
            boots.append(np.polyfit(X[idx], Y[idx], 1)[0])
        lo, hi = np.quantile(boots, [0.025, 0.975])
        print(f"n = {len(a)} seed-level points in {len(keys)} cells; slope {slope:.2f} [{lo:.2f}, {hi:.2f}], "
              f"R2 {r2:.2f}, intercept {icpt:.3f}; level measured/predicted {np.median(Y / X):.2f}")
        print(f"H2 slope rule (slope in [0.7, 1.3] and R2 >= 0.5): {'holds' if 0.7 <= slope <= 1.3 and r2 >= 0.5 else 'fails'}")

    print("\n== H3 (D1-D5): rel. MAE (all) < 0.5 x rel. 0.9 pinball (extreme windows), M2a-up 30%")
    if len(tail):
        h3 = tail[(tail.mechanism == "M2a-up_m30") & tail.model.isin(SIX)]
        print(h3.groupby("dataset").agg(n_models=("model", "size"), holds=("H3_holds", "sum"),
                                        rel_mae=("rel_mae_all", "median"), rel_pl90_ext=("rel_pl90_ext", "median"))
              .round(3).to_string())
    else:
        print("no tfc_tail tables yet")

    print("\n== H4: oracle shares of the M2a-up 30% gap (>= 30% on >= 6 of 12; H4 models Chronos-2, TiRex, Moirai)")
    h4 = fp[(fp.mechanism == "M2a-up_m30") & fp.model.isin(["chronos2", "tirex", "moirai2"])]
    cols = [c for c in ("OSscale_share", "OSscale_rel_vs_b0", "OSin_share", "OSin_rel_vs_b0", "H1_verdict") if c in h4]
    print(h4[["dataset", "model"] + cols].round(3).sort_values(["dataset", "model"]).to_string(index=False))
    if "OSscale_share" in h4:
        ok = h4.groupby("dataset").OSscale_share.apply(lambda s: bool((s >= 0.3).any()))
        print(f"sets with a scale-only share >= 30%: {int(ok.sum())} of {ok.size}")

    print("\n== E1: model ranking stability, M0 vs M2a-up 30% (Kendall tau of B0 WQL ranks per set)")
    taus = []
    for ds in SETS:
        a = fp[(fp.dataset == ds) & (fp.mechanism == "M2a-up_m30") & fp.model.isin(SIX)].set_index("model")
        if len(a) >= 4 and "wql_B0-m0" in a:
            tau, p = kendalltau(a["wql_B0-m0"], a["wql_B0-mnar"])
            taus.append((ds, round(tau, 2), round(p, 3)))
    print(pd.DataFrame(taus, columns=["dataset", "kendall_tau", "p"]).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
