"""Round 1 report (plan.md §11.2 R6, R8, R13, R14, R17; G2b 2026-12-13): corrected v1 scores and the v2 statistics
that saved outputs can answer.

    python scripts/v1/round1_report.py      (V1 archive; tables under results/v1/tables)

Reads the re-aggregated tables in results/v1/tables/round1/<run>/<model>/ (resampling unit per §7.3, bootstrap
p-values). A (run, model) that could not be re-aggregated falls back to its S3 table in results/v1/tables/<run>/ and
is marked "S3 (uncorrected)": its CIs use the old rule and it has no p-values, so it cannot enter a Holm family.
Later runs override earlier ones for the same (dataset, mechanism, model) cell, as in s3_report.py.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import theilslopes

from mnarfm.stats import holm

NEW, OLD = Path("results/v1/tables/round1"), Path("results/v1/tables")
RUNS = ["R010", "R014", "R015"]
SIX = ["chronos2", "tirex", "timesfm2.5", "moirai2", "sundial", "t0"]
SETS = ["d01_camelsh", "d02_aqs", "d03_coops", "d04_wind", "d05_penmanshiel", "d06_sepsis", "d07_cgm",
        "d08_ett", "d09_weather", "d10_finance", "d11_pemsbay", "d12_skab"]
OUT = NEW / "report"
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 400)


def read(name):
    frames = []
    for run in RUNS:
        models_new = {p.parent.name for p in (NEW / run).glob(f"*/{name}.csv")}
        for f in sorted((OLD / run).glob(f"*/{name}.csv")):
            src = NEW / run / f.parent.name / f.name
            use, tag = (src, "round1") if f.parent.name in models_new else (f, "S3 (uncorrected)")
            if use.stat().st_size > 2:
                frames.append(pd.read_csv(use).assign(run=run, source=tag))
        for m in models_new - {p.parent.name for p in (OLD / run).glob(f"*/{name}.csv")}:
            f = NEW / run / m / f"{name}.csv"
            if f.stat().st_size > 2:
                frames.append(pd.read_csv(f).assign(run=run, source="round1"))
    if not frames:
        return pd.DataFrame()
    d = pd.concat(frames, ignore_index=True)
    d["model"] = d["model"].replace({"timesfm25": "timesfm2.5"})
    key = ["config_id", "model"] if "config_id" in d else [c for c in ("dataset", "mechanism", "model") if c in d]
    return d.drop_duplicates(key, keep="last")


def holm_count(d, mech, est, p, sign, need, per_model=False):
    """Per dataset: models whose effect has the predicted sign and Holm-adjusted p < 0.05 (family: the core models
    of that dataset and mechanism that have p-values). Models still on S3 tables (no p-value) are counted as
    missing: a set passes if the available models already reach ``need``, fails if it cannot reach it even with
    every missing model passing, and is undetermined otherwise. ``per_model`` returns one row per
    (dataset, model with a p-value) with its pass flag instead (for joint verdicts across two tests)."""
    rows = []
    for ds in SETS:
        x = d[(d.dataset == ds) & (d.mechanism == mech) & d.model.isin(SIX)]
        if x.empty:
            continue
        have = x[x[p].notna()] if p in x else x.iloc[:0]
        n_miss = len(x) - len(have)
        ok = 0
        if len(have):
            adj = holm(have[p].to_numpy())
            flags = (np.sign(have[est].to_numpy()) == sign) & (adj < 0.05)
            ok = int(flags.sum())
            if per_model:
                rows += [{"dataset": ds, "model": m, "pass": bool(f)} for m, f in zip(have.model, flags)]
        if per_model:
            continue
        verdict = "pass" if ok >= need else ("fail" if ok + n_miss < need else "undetermined")
        rows.append({"dataset": ds, "n_models": len(x), "with_p": len(have), "pass_models": ok, "verdict": verdict,
                     "missing": ",".join(sorted(set(x.model) - set(have.model)))})
    return pd.DataFrame(rows)


def tally(r):
    v = r.verdict.value_counts()
    return f"pass {int(v.get('pass', 0))}, fail {int(v.get('fail', 0))}, undetermined {int(v.get('undetermined', 0))}"


def say(title, df=None):
    print(f"\n== {title}")
    if df is not None:
        print(df.to_string(index=False))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fp, tp, tn, tt = read("tfc_pooled"), read("tnow_pooled"), read("tnow"), read("tfc_tail")
    tc = read("tnow_pooled_common")

    # ---- A. corrected v1 scores ------------------------------------------------------------------------
    for mech, sign in (("M2a-up_m30", 1), ("M2a-down_m30", 1), ("M2a-polar_m30", 1)):
        r = holm_count(fp, mech, "H1_rel_gap", "H1_p", sign, 4)
        r.to_csv(OUT / f"h1v1_corrected_{mech}.csv", index=False)
        say(f"H1 v1, corrected (Holm within set, block/cluster units), {mech}: {tally(r)} (>= 4 of 6; v1 needs 8 of 12 for up)", r)
    for mech, sign in (("M2a-up_m30", -1), ("M2a-down_m30", 1)):
        r = holm_count(tp, mech, "delta_vs_m0", "d_p", sign, 5)
        r.to_csv(OUT / f"h2v1_corrected_{mech}.csv", index=False)
        say(f"H2 direction v1, corrected, {mech}: {tally(r)} (>= 5 of 6)", r)
    h3 = tt[tt.mechanism.eq("M2a-up_m30") & tt.model.isin(SIX) & tt.dataset.isin(SETS[:5])]
    if "H3_contrast_lo" in h3:
        v = h3.groupby("dataset").agg(n=("model", "size"), holds_point=("H3_holds", "sum"),
                                      contrast_ci_above_0=("H3_contrast_lo", lambda s: int((s > 0).sum())))
        v.to_csv(OUT / "h3v1_corrected.csv")
        say("H3 v1 (D1-D5): point rule vs contrast CI > 0 (corrected units)", v.reset_index())

    # ---- B. H2C: mean vs mean (and median vs median) -----------------------------------------------------
    t = tn.assign(dataset=tn.config_id.str.split("|").str[1], mech=tn["mask"].str.rsplit("_", n=1).str[0])
    t["rate"] = t.mech.str.rsplit("_", n=1).str[1]
    m0 = t[t.mech.str.match(r"M0_m\d+$")].groupby(["dataset", "model", "rate"])
    m0_mean, m0_med = m0.signed_err_mean_z.mean() if "signed_err_mean_z" in t else None, m0.signed_err_z.mean()
    a = t[t.mech.str.startswith("M2a") & t.get("B1_mean_shift_z", pd.Series(np.nan, index=t.index)).notna()].copy()
    res = []
    if len(a) and m0_mean is not None:
        key = list(zip(a.dataset, a.model, a.rate))
        a["meas_mean"] = a.signed_err_mean_z - np.array([m0_mean.get(k, np.nan) for k in key])
        a["meas_med"] = a.signed_err_z - np.array([m0_med.get(k, np.nan) for k in key])
        for name, X, Y in (("mean vs mean", "B1_mean_shift_z", "meas_mean"), ("median vs median", "B1_median_shift_z", "meas_med")):
            b = a.dropna(subset=[X, Y])
            if len(b) < 10:
                continue
            x, y = b[X].to_numpy(), b[Y].to_numpy()
            ols = np.polyfit(x, y, 1)[0]
            ts = theilslopes(y, x)
            cells = b.groupby(["dataset", "model"]).indices
            keys, rng = list(cells), np.random.default_rng(0)
            boots = []
            for _ in range(1000):
                idx = np.concatenate([cells[keys[i]] for i in rng.integers(0, len(keys), len(keys))])
                boots.append(theilslopes(y[idx], x[idx])[0])
            lo, hi = np.quantile(boots, [0.025, 0.975])
            lodo = {ds: theilslopes(y[(b.dataset != ds).to_numpy()], x[(b.dataset != ds).to_numpy()])[0] for ds in b.dataset.unique()}
            res.append({"comparison": name, "n_points": len(b), "n_cells": len(keys), "ols_slope": ols,
                        "theil_sen": ts[0], "ts_lo": lo, "ts_hi": hi, "r2": np.corrcoef(x, y)[0, 1] ** 2,
                        "lodo_min": min(lodo.values()), "lodo_max": max(lodo.values()),
                        "H2C_holds": bool(0.7 <= lo and hi <= 1.3 and 0.5 <= min(lodo.values()) and max(lodo.values()) <= 2.0),
                        "max_abs_pred": float(np.abs(x).max()),
                        "extrapolated_share_max": float(b.B1_extrapolated_share.max()) if "B1_extrapolated_share" in b else np.nan})
        r = pd.DataFrame(res)
        r.to_csv(OUT / "h2c_regression.csv", index=False)
        say("H2C: measured shift on the T1 selection term of the model's own distribution (Theil-Sen, cell bootstrap)", r.round(3))
        # the pooled slope is not a per-dataset multiplier: slopes per dataset and per direction (mean vs mean)
        b = a.dropna(subset=["B1_mean_shift_z", "meas_mean"]).assign(direction=lambda x: x.mech.str.extract(r"M2a-(\w+)_")[0])
        per = []
        for key in ("dataset", "direction"):
            for k, g in b.groupby(key):
                if len(g) >= 10 and g.B1_mean_shift_z.std() > 0:
                    s = theilslopes(g.meas_mean.to_numpy(), g.B1_mean_shift_z.to_numpy())
                    per.append({"by": key, "group": k, "n_points": len(g), "n_models": g.model.nunique(),
                                "theil_sen": s[0], "ts_lo_95": s[2], "ts_hi_95": s[3]})
        per = pd.DataFrame(per)
        per.to_csv(OUT / "h2c_slopes_by_group.csv", index=False)
        say("H2C slopes per dataset and per direction (Theil-Sen, its own 95% interval; points within a cell are not independent)", per.round(2))
        worst = a.reindex(a.B1_mean_shift_z.abs().sort_values(ascending=False).index).head(6)
        say("largest predicted mean shifts (outlier check)",
            worst[["dataset", "model", "mask", "B1_mean_shift_z", "meas_mean", "B1_median_shift_z", "meas_med",
                   "B1_extrapolated_share"]].round(3))

    # ---- C. H3v2 per direction ----------------------------------------------------------------------------
    rows = []
    for mech, col in (("M2a-up_m30", "H3v2_up"), ("M2a-down_m30", "H3v2_down"), ("M2a-polar_m30", "H3v2_up"),
                      ("M2a-polar_m30", "H3v2_down")):
        if col not in tt:
            continue
        r = holm_count(tt, mech, col, f"{col}_p", 1, 4)
        rows.append({"mechanism": mech, "contrast": col, "scored_span_thresholds": tally(r)})
        r.to_csv(OUT / f"h3v2_{mech}_{col}.csv", index=False)
        cal = f"{col}_cal"
        if f"{cal}_p" in tt:
            rows[-1]["calibration_thresholds"] = tally(holm_count(tt, mech, cal, f"{cal}_p", 1, 4))
    say("H3v2 (same scoring rule, hidden tail vs ordinary windows; >= 4 of 6 models, Holm; >= 8 of 12 sets)", pd.DataFrame(rows))
    # polar must hurt both tails in the same model: joint verdict per (dataset, model), then >= 4 models per set
    if {"H3v2_up_p", "H3v2_down_p"} <= set(tt.columns):
        up = holm_count(tt, "M2a-polar_m30", "H3v2_up", "H3v2_up_p", 1, 4, per_model=True)
        dn = holm_count(tt, "M2a-polar_m30", "H3v2_down", "H3v2_down_p", 1, 4, per_model=True)
        j = up.merge(dn, on=["dataset", "model"], suffixes=("_up", "_down"))
        j["joint"] = j.pass_up & j.pass_down
        v = j.groupby("dataset").agg(models=("model", "size"), upper=("pass_up", "sum"), lower=("pass_down", "sum"),
                                     both=("joint", "sum")).reset_index()
        v["verdict"] = np.where(v.both >= 4, "pass", np.where(v.both + (6 - v.models) >= 4, "undetermined", "fail"))
        v.to_csv(OUT / "h3v2_polar_joint.csv", index=False)
        say(f"H3v2 polar, joint (same model passes upper AND lower, Holm per tail): {tally(v)}", v)
    # windows that are both upper- and lower-extreme were counted in both strata (aggregate.py before the fix)
    if {"n_upper", "n_lower", "n_ordinary", "n_all"} <= set(tt.columns):
        w = tt[tt.mechanism.eq("M2a-up_m30") & ~tt.dataset.str.contains(":", na=False)].groupby("dataset").first()
        w = w.assign(both=w.n_upper + w.n_lower + w.n_ordinary - w.n_all)
        w = w.assign(upper_share=w.n_upper / w.n_all, lower_share=w.n_lower / w.n_all,
                     both_of_upper=w.both / w.n_upper.where(w.n_upper > 0))
        w[["n_all", "n_upper", "n_lower", "both", "upper_share", "lower_share", "both_of_upper"]].to_csv(OUT / "h3v2_strata_audit.csv")
        say("H3v2 strata audit: share of windows called extreme, and windows in both strata",
            w[["n_all", "n_upper", "n_lower", "both", "upper_share", "lower_share", "both_of_upper"]].round(3).reset_index())

    # ---- D. R18 three-point strength curve with corrected CIs ---------------------------------------------
    rows = []
    for d, m1 in (("up", "M1-up"), ("down", "M1-down"), ("polar", "M1-two-sided")):
        for rate in ("m10", "m30"):
            for (ds, mo), _ in tp[tp.model.isin(SIX)].groupby(["dataset", "model"]):
                g = lambda tab, mech, c: tab.loc[(tab.dataset == ds) & (tab.model == mo) & (tab.mechanism == f"{mech}_{rate}"), c]  # noqa: E731
                row = {"direction": d, "rate": rate, "dataset": ds, "model": mo}
                for tag, mech in (("b1.5", f"M2a-{d}"), ("binf", m1)):
                    for c, cc in (("delta_vs_m0", "tnow"), ("d_lo", "tnow_lo"), ("d_hi", "tnow_hi")):
                        v = g(tp, mech, c)
                        row[f"{cc}_{tag}"] = float(v.iloc[0]) if len(v) else np.nan
                    for c, cc in (("H1_rel_gap", "tfc"), ("H1_lo", "tfc_lo"), ("H1_hi", "tfc_hi")):
                        v = g(fp, mech, c)
                        row[f"{cc}_{tag}"] = float(v.iloc[0]) if len(v) else np.nan
                rows.append(row)
    c = pd.DataFrame(rows)
    c.to_csv(OUT / "strength_curve_3pt_corrected.csv", index=False)
    # count the 12 main sets only: subgroup rows (d07_cgm:test, d08_ett:ETTh1, ...) overlap their parent set
    s = (c[c.dataset.isin(SETS)].dropna(subset=["tnow_b1.5", "tnow_binf"])
         .assign(rise=lambda x: x.tnow_binf.abs() > x["tnow_b1.5"].abs())
         .groupby(["direction", "rate"]).agg(cells=("rise", "size"), tnow_abs_rises=("rise", "sum"),
                                             med_tnow_b15=("tnow_b1.5", lambda v: v.abs().median()),
                                             med_tnow_binf=("tnow_binf", lambda v: v.abs().median())))
    say("R18: T-now |Δ vs M0| from b = 1.5 (M2a) to b = ∞ (M1); polar's endpoint is only a neighbour (§5.2)", s.reset_index().round(3))

    # ---- E. common subset (R13) and context lengths ----------------------------------------------------------
    if len(tc):
        m = tp.merge(tc, on=["dataset", "mechanism", "model"], suffixes=("", "_common"))
        m = m[m.n_points != m.n_points_common]
        cols = ["dataset", "mechanism", "model", "n_points", "n_points_common", "delta_vs_m0", "delta_vs_m0_common"]
        m[cols].to_csv(OUT / "tnow_common_subset.csv", index=False)
        say(f"R13: cells where TS-ICL's failed gaps change the scored set ({len(m)} rows; largest shifts)",
            m.assign(shift=(m.delta_vs_m0 - m.delta_vs_m0_common).abs()).sort_values("shift", ascending=False)[cols].head(12).round(3))
    if "ctx_empty_share" in tp:
        x = tp[tp.mechanism.str.startswith("M0c") & tp.ctx_empty_share.notna()]
        say("R13: M0c gaps with an empty L-step history (all recorded points masked)",
            x.groupby(["dataset", "mechanism"]).ctx_empty_share.max().reset_index().round(3))

    # ---- F. subgroups -------------------------------------------------------------------------------------
    sub = fp[fp.dataset.str.contains(":", na=False) & fp.mechanism.eq("M2a-up_m30") & fp.model.isin(SIX)]
    if len(sub):
        say("R14 subgroups, H1 (M2a-up 30%): models with gap > 0 / < 0 (CI)",
            sub.assign(pos=sub.H1_lo > 0, neg=sub.H1_hi < 0).groupby("dataset")[["pos", "neg"]].sum().reset_index())
    print(f"\nTables written to {OUT}/")


if __name__ == "__main__":
    main()
