"""Turn runner outputs into the G2 numbers (plan.md §11.1 step 1), one row per law-level quantity.

    python scripts/aggregate.py --out-dir <runner out> --run-id R001_S2_probe --dest results/v1/tables/R001

T-fc (matched windows): WQL per arm; relative H1 gap (B0-mnar - B0-m0)/B0-m0 with a block-bootstrap CI
over windows ordered by (entity, origin) (single-source sets, plan.md §7.3) or an entity-cluster CI
when there are >= 20 entities; oracle-scale share (L7 A+B); B4 and LI recovery.
T-now: signed error of the median in entity-sigma units (z, the scale of T1 / L3), randomised PIT KS
and signed KS (L5), 80% coverage, the share of missing values above the model's 0.9 quantile (L11),
and for M2a masks the B1 oracle-pi tilt bias.
OS-out (analytic, no GPU): mu_full + sigma_full * (q_B0 - mu_rec) / sigma_rec, i.e. the network output g(z_obs)
kept in-distribution and only the de-normalisation swapped to the full-context statistics. OS-in (the
hook arm "OS-mnar") feeds g the oracle-standardised tokens instead. The two orderings of the L7
substitution bracket the A + B share (an index-number problem); their gap is the interaction term.
Pooled tables (the G2 gate numbers): seeds of one (dataset, mechanism, model) are pooled. T-fc resamples
windows with all their seeds together (the seeds share windows, so they are not independent); T-now
resamples whole gaps, or entities when there are >= 20.
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.special import expit
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mnarfm import io, metrics, resample, stats  # noqa: E402
from mnarfm.models import REGISTRY  # noqa: E402
from mnarfm.tilt.posterior import tilt_mean, tilt_quantiles  # noqa: E402
from mnarfm.windows import apply_mask  # noqa: E402

LINK = {"logistic": expit, "probit": norm.cdf}
B_BOOT = 2000
# Set per dataset (or subgroup, e.g. "d08_ett:ETTh1") in main(): the label written into every table, the entity
# names (for recording/source units) and the window geometry (block widths). Every CI resamples the unit
# resample.Cells picks for the label (plan.md §7.3; before G2b: entities whenever there were >= 20).
CTX = {"ds": "", "names": None, "L": 512, "H": 24}
SUBGROUPS = {  # reported beside the whole set (plan.md §9.2, G2b): resolutions, sources, unseen patients
    "d08_ett": lambda n: n.split("/")[0],
    "d10_finance": lambda n: n.split("/")[0],
    "d07_cgm": lambda n: "test" if n.startswith("test/") else None,
}


def _cells(ent, time):
    return resample.Cells(CTX["ds"], ent, time, CTX["names"], CTX["L"], CTX["H"])


def _ci_label() -> str:
    return {"entity": "entity-cluster", "group": "recording-cluster", "twoway": "entity x time-block",
            "mbb": "moving-block (shared time)"}[resample.kind_of(CTX["ds"])]


def _gap_ci(sub, a_arm, b_arm, taus, n_entities, rng, base_arm=None):
    """Relative gap sum(pl_a - pl_b)/sum(pl_base) over the same windows (base = b unless given), with a bootstrap
    CI and p-value over the dataset's resampling unit (resample.Cells). A common base makes gaps additive:
    (mnar - m0b)/m0 + (m0b - m0)/m0 = (mnar - m0)/m0 (L18b). Returns (est, lo, hi, n_windows, p)."""
    cols = [f"pl_{t:.2f}" for t in taus]
    base_arm = base_arm or b_arm
    a = sub[sub.arm == a_arm].set_index(["entity", "origin"])[cols].sum(1)
    b = sub[sub.arm == b_arm].set_index(["entity", "origin"])[cols].sum(1)
    c = sub[sub.arm == base_arm].set_index(["entity", "origin"])[cols].sum(1)
    j = a.index.intersection(b.index).intersection(c.index).sort_values()
    a, b, c = a.loc[j].to_numpy(), b.loc[j].to_numpy(), c.loc[j].to_numpy()
    if a.size == 0:  # a part file can hold one arm of a pair without the other (R015 sundial_p9)
        return float("nan"), float("nan"), float("nan"), 0, float("nan")
    ent = np.array([e for e, _ in j])
    org = np.array([o for _, o in j], dtype=float)
    est = (a - b).sum() / c.sum()
    cells = _cells(ent, org)
    d = cells.draw(B_BOOT, rng)
    boots = (cells.apply(d, a) - cells.apply(d, b)) / cells.apply(d, c)
    lo, hi, p = resample.ci_p(est, boots)
    return float(est), lo, hi, int(a.size), p


def _verdict(lo, hi):
    mde = (1.96 + 0.84) * (hi - lo) / 3.92
    return mde, ("gap>0" if lo > 0 else "gap<0" if hi < 0 else "powered null" if mde <= 0.03 else "underpowered")


def _placement_shape(agg, taus, n_ent, rng) -> dict:
    """L18b split of H1 on the same windows: placement = (B0-mnar - B0-m0b)/B0-m0, shape = (B0-m0b - B0-m0)/B0-m0.
    Without the B0-m0 arm, placement is relative to B0-m0b."""
    arms = set(agg.arm)
    if not {"B0-mnar", "B0-m0b"} <= arms:
        return {}
    base = "B0-m0" if "B0-m0" in arms else "B0-m0b"
    out = {}
    pl, lo, hi, _, p = _gap_ci(agg, "B0-mnar", "B0-m0b", taus, n_ent, rng, base_arm=base)
    mde, v = _verdict(lo, hi)
    out.update(placement_rel=pl, placement_lo=lo, placement_hi=hi, placement_p=p, placement_verdict=v)
    if base == "B0-m0":
        sh, lo, hi, _, p = _gap_ci(agg, "B0-m0b", "B0-m0", taus, n_ent, rng)
        mde, v = _verdict(lo, hi)
        out.update(shape_rel=sh, shape_lo=lo, shape_hi=hi, shape_p=p, shape_verdict=v)
    return out


def _own_stats(model: str):
    """The model's own_loc_scale without loading weights (the estimator needs no instance state)."""
    import importlib

    module, cls = REGISTRY[model]
    klass = getattr(importlib.import_module(module), cls)
    return lambda x: klass.own_loc_scale(object.__new__(klass), x)


def load_parts(out_dir, run_id, os_mech=r"/(?:M2a|M1|M5)"):
    """All parts of a run. T-fc quantile grids are kept only where they are used (the B0-mnar arm of the H4
    mechanism, for OS-out); the rest are dropped on read, because S3 grids do not fit in memory (D9: H = 96)."""
    frames = []
    for f in sorted((Path(out_dir) / run_id).glob("*/part-*.parquet")):
        x = pd.read_parquet(f)
        if len(x) and str(x.config_id.iloc[0]).startswith("tfc") and "q" in x:
            keep = (x.arm == "B0-mnar") & x["mask"].str.contains(os_mech, regex=True)
            x["q"] = x["q"].where(keep, None)
        frames.append(x)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_parts_arrow(out_dir, run_id, os_mech=r"/(?:M2a|M1|M5)"):
    """load_parts as one Arrow table, built file by file (no all-rows pandas frame)."""
    tables = []
    for f in sorted((Path(out_dir) / run_id).glob("*/part-*.parquet")):
        x = pd.read_parquet(f)
        if len(x) and str(x.config_id.iloc[0]).startswith("tfc") and "q" in x:
            keep = (x.arm == "B0-mnar") & x["mask"].str.contains(os_mech, regex=True)
            x["q"] = x["q"].where(keep, None)
        tables.append(pa.Table.from_pandas(x, preserve_index=False))
    return pa.concat_tables(tables, promote_options="permissive") if tables else pa.table({"config_id": pa.array([], pa.string())})


def add_os_out(df, taus):
    """Append the analytic OS-out arm, computed from the saved B0-mnar quantiles (L7, other ordering)."""
    b0 = df[(df.arm == "B0-mnar") & df["q"].notna()]
    if b0.empty:
        return df
    out = []
    from mnarfm.data import ensure, ensure_mask

    for (mask, ds_path, model), sub in b0.groupby(["mask", "dataset_path", "model"]):
        ensure(ds_path)  # D1 from the data release, D8/D10 rebuilt (hash-checked)
        ensure_mask(mask)  # S3 batch 2 masks from the masks release
        ys = io.load_series(ds_path)
        rec = io.load_mask(mask, ys)
        stats = _own_stats(model)
        L, H = int(sub.L.iloc[0]), int(sub.H.iloc[0])
        eo = list(zip(sub.entity.astype(int), sub.origin.astype(int)))
        c = np.stack([ys[e][o - L : o] for e, o in eo])
        r = np.stack([rec[e][o - L : o] for e, o in eo]) & np.isfinite(c)
        try:
            s_rec = stats(np.where(r, c, np.nan))
        except AttributeError:  # t0: the statistics need the checkpoint's scaler (no OS-out arm, plan.md R005)
            print(f"OS-out skipped for {model}: its own (loc, scale) needs the loaded checkpoint", flush=True)
            continue
        s_full = stats(np.where(np.isfinite(c), c, np.nan))
        ratio = s_full[:, 1] / s_rec[:, 1]
        degenerate = s_rec[:, 1] < 1e-3 * s_full[:, 1]  # recorded context ~constant: shift only
        ratio = np.where(degenerate, 1.0, ratio)
        rows = sub.copy()
        new_q, pls = [], []
        for i, (q, (y_e, o)) in enumerate(zip(sub.q, eo)):
            qq = np.asarray(q, float).reshape(H, len(taus))
            qq = s_full[i, 0] + ratio[i] * (qq - s_rec[i, 0])
            y = ys[y_e][o : o + H]
            pls.append(metrics.pinball(qq, y, taus).sum(axis=0))
            new_q.append(qq.ravel().tolist())
        pls = np.asarray(pls)
        for k, t in enumerate(taus):
            rows[f"pl_{t:.2f}"] = pls[:, k]
        rows["q"], rows["arm"] = new_q, "OSout-mnar"
        rows["scale_ratio"] = s_rec[:, 1] / s_full[:, 1]  # T2 / L7 sign: < 1 when selection trims a tail, > 1 under M5
        out.append(rows)
    return pd.concat([df, *out], ignore_index=True)


def tfc_table(df, taus, rng):
    rows = []
    for (cfg, mask, model), sub in df.groupby(["config_id", "mask", "model"]):
        n_ent = sub.entity.nunique()
        cols = [f"pl_{t:.2f}" for t in taus]
        wql = {arm: float(np.mean(2 * g[cols].sum(0) / g.sum_abs_y.sum())) for arm, g in sub.groupby("arm")}
        if "B0-m0" not in wql:  # a placement-only config (B0-mnar vs B0-m0b)
            rows.append({"config_id": cfg, "model": model, "mask": Path(mask).stem, "n_entities": n_ent,
                         **{f"wql_{k}": v for k, v in wql.items()}, **_placement_shape(sub, taus, n_ent, rng)})
            continue
        gap, lo, hi, n, p = _gap_ci(sub, "B0-mnar", "B0-m0", taus, n_ent, rng)
        row = {"config_id": cfg, "model": model, "mask": Path(mask).stem, "n_windows": n, "n_entities": n_ent,
               **{f"wql_{k}": v for k, v in wql.items()}, "H1_rel_gap": gap, "H1_lo": lo, "H1_hi": hi, "H1_p": p,
               **_placement_shape(sub, taus, n_ent, rng)}
        d_gap = wql["B0-mnar"] - wql["B0-m0"]
        if "OS-mnar" in wql and d_gap != 0:
            row["oracle_scale_share"] = (wql["B0-mnar"] - wql["OS-mnar"]) / d_gap  # L7 A+B, OS-in ordering
        if "OS-scale-mnar" in wql and d_gap != 0:
            row["oracle_scaleonly_share"] = (wql["B0-mnar"] - wql["OS-scale-mnar"]) / d_gap  # H4 as worded
        if "OSout-mnar" in wql and d_gap != 0:
            row["oracle_scale_share_out"] = (wql["B0-mnar"] - wql["OSout-mnar"]) / d_gap  # OS-out ordering
        if "B4-full" in wql:
            row["B4_rel_vs_m0"] = (wql["B4-full"] - wql["B0-m0"]) / wql["B0-m0"]
        if "B0LI-mnar" in wql and d_gap != 0:
            row["LI_share"] = (wql["B0-mnar"] - wql["B0LI-mnar"]) / d_gap
        row["crossing_share"] = float(sub.crossing.mean())
        rows.append(row)
    return pd.DataFrame(rows)


def _mech(mask: str) -> str:
    return re.sub(r"_s\d+$", "", Path(mask).stem)


def tfc_pooled(df, taus, rng):
    cols = [f"pl_{t:.2f}" for t in taus]
    df = df.assign(dataset=CTX["ds"], mech=df["mask"].map(_mech))
    rows = []
    for (ds, mech, model), sub in df.groupby(["dataset", "mech", "model"]):
        agg = sub.groupby(["arm", "entity", "origin"])[cols + ["sum_abs_y"]].sum().reset_index()
        n_ent = agg.entity.nunique()
        wql = {arm: float(np.mean(2 * g[cols].sum(0) / g.sum_abs_y.sum())) for arm, g in agg.groupby("arm")}
        if "B0-m0" not in wql:
            rows.append({"dataset": ds, "mechanism": mech, "model": model, "n_seeds": sub["mask"].nunique(),
                         "n_entities": n_ent, "ci": _ci_label(),
                         **{f"wql_{k}": v for k, v in wql.items()}, **_placement_shape(agg, taus, n_ent, rng)})
            continue
        gap, lo, hi, n, p = _gap_ci(agg, "B0-mnar", "B0-m0", taus, n_ent, rng)
        d_gap = wql["B0-mnar"] - wql["B0-m0"]
        row = {"dataset": ds, "mechanism": mech, "model": model, "n_seeds": sub["mask"].nunique(), "n_windows": n,
               "n_entities": n_ent, "ci": _ci_label(),
               "H1_rel_gap": gap, "H1_lo": lo, "H1_hi": hi, "H1_p": p, "H1_excludes_0": bool(lo > 0 or hi < 0),
               # minimum detectable effect at alpha 0.05, power 0.8, read off the bootstrap CI (SE = width / 3.92):
               # a CI that includes 0 is a powered null only if MDE80 <= delta = 3% (plan §7.3)
               "H1_mde80": (1.96 + 0.84) * (hi - lo) / 3.92,
               **{f"wql_{k}": v for k, v in wql.items()}}
        row["H1_verdict"] = ("gap>0" if lo > 0 else "gap<0" if hi < 0 else
                             "powered null" if row["H1_mde80"] <= 0.03 else "underpowered")
        row.update(_placement_shape(agg, taus, n_ent, rng))
        # H4: relative effect of each oracle ordering on B0 (always defined); the share of the H1 gap
        # only when the gap is resolved (CI excludes 0), else the ratio is ill-conditioned
        for arm, key in (("OS-mnar", "in"), ("OSout-mnar", "out"), ("OS-scale-mnar", "scale")):
            if arm in wql:
                row[f"OS{key}_rel_vs_b0"] = (wql[arm] - wql["B0-mnar"]) / wql["B0-mnar"]
                row[f"OS{key}_share"] = (wql["B0-mnar"] - wql[arm]) / d_gap if row["H1_excludes_0"] else np.nan
        if "B4-full" in wql:
            row["B4_rel_vs_m0"] = (wql["B4-full"] - wql["B0-m0"]) / wql["B0-m0"]
        if "B0LI-mnar" in wql and d_gap != 0:
            row["LI_share"] = (wql["B0-mnar"] - wql["B0LI-mnar"]) / d_gap
        if "scale_ratio" in sub and sub["scale_ratio"].notna().any():
            row["scale_ratio_median"] = float(sub["scale_ratio"].median())
        rows.append(row)
    return pd.DataFrame(rows)


CONTRASTS = {"M2b": "M0b"}  # MNAR mechanism -> pattern-matched ignorable comparator (Q12, plan §19 2026-12-05)


def _rate(mech: str) -> str:
    return mech.split("_", 1)[1] if "_" in mech else ""


POPS = ("all", "ordinary", "upper", "lower", "both")


def tfc_tail(df, taus, rng, B=B_BOOT):
    """H3 (v1) and H3v2 (G2b 2026-12-13): metric x population, B0-mnar vs B0-m0 on the same windows.
    Populations: all; upper-extreme (a target value above the entity's calibration-period q0.99, column ext_up);
    lower-extreme (below q0.01, ext_lo); ordinary (neither). Metrics: 0.1 / 0.5 / 0.9 pinball and WQL (all
    levels), as relative increases sum(a)/sum(b) - 1, each with a CI from one shared draw (so contrasts are
    paired). Contrasts: up = rel(pl0.90, upper) - rel(pl0.90, ordinary); down = rel(pl0.10, lower) -
    rel(pl0.10, ordinary). v1's H3 statistic (MAE over all windows vs 0.9 pinball on the old 'extreme' stratum,
    q0.99 over the whole series) is kept, now with a CI on its contrast C = rel_pl90_ext/2 - rel_mae_all."""
    if df.empty or "arm" not in df.columns or "ext_up" not in df.columns:
        return pd.DataFrame()
    cols = [f"pl_{t:.2f}" for t in taus]
    d = df[df.arm.isin(["B0-mnar", "B0-m0"])].assign(mech=df["mask"].map(_mech))
    rows = []
    for (mech, model), sub in d.groupby(["mech", "model"]):
        if set(sub.arm) != {"B0-mnar", "B0-m0"}:
            continue
        vals = cols + [c for c in ("ext_up", "ext_lo", "ext_up_cal", "ext_lo_cal", "ext_up_w", "ext_lo_w", "extreme",
                                   "cov80", "signed_err") if c in sub]
        w = sub.pivot_table(index=["mask", "entity", "origin"], columns="arm", values=vals, aggfunc="first")
        w = w.dropna(subset=[(c, a) for c in cols for a in ("B0-mnar", "B0-m0")])
        if len(w) < 20:
            continue
        ent = w.index.get_level_values("entity").to_numpy()
        org = w.index.get_level_values("origin").to_numpy(dtype=float)
        A = {c: w[(c, "B0-mnar")].to_numpy(float) for c in cols}
        Bm = {c: w[(c, "B0-m0")].to_numpy(float) for c in cols}
        A["wql"], Bm["wql"] = sum(A[c] for c in cols), sum(Bm[c] for c in cols)
        up = w[("ext_up", "B0-mnar")].to_numpy().astype(bool)
        lo_ = w[("ext_lo", "B0-mnar")].to_numpy().astype(bool)
        # strata are exclusive (§7.1: windows with both extremes are reported apart; before 2026-12-13 they entered
        # both tails — 31% of D12's and 60% of D6's extreme windows)
        pops = {"all": np.ones(len(w), bool), "upper": up & ~lo_, "lower": lo_ & ~up, "both": up & lo_,
                "ordinary": ~(up | lo_)}
        cells = _cells(ent, org)
        draw = cells.draw(B, rng)
        row = {"dataset": CTX["ds"], "mechanism": mech, "model": model, "n_windows": len(w), "ci": _ci_label(),
               **{f"n_{k}": int(v.sum()) for k, v in pops.items()}}
        boots = {}
        for m in ("pl_0.10", "pl_0.50", "pl_0.90", "wql"):
            for pop, msk in pops.items():
                key = f"rel_{m}_{pop}"
                if msk.sum() < 20:
                    row[key] = np.nan
                    continue
                a, b = A[m] * msk, Bm[m] * msk
                row[key] = float(a.sum() / b.sum() - 1)
                boots[key] = cells.apply(draw, a) / cells.apply(draw, b) - 1
                row[key + "_lo"], row[key + "_hi"], row[key + "_p"] = resample.ci_p(row[key], boots[key])
        for name, k1, k0 in (("up", "rel_pl_0.90_upper", "rel_pl_0.90_ordinary"),
                             ("down", "rel_pl_0.10_lower", "rel_pl_0.10_ordinary")):
            if k1 in boots and k0 in boots:
                est = row[k1] - row[k0]
                row[f"H3v2_{name}"] = est
                row[f"H3v2_{name}_lo"], row[f"H3v2_{name}_hi"], row[f"H3v2_{name}_p"] = resample.ci_p(est, boots[k1] - boots[k0])
        # sensitivity "_cal": calibration-period thresholds (the frozen H3v2 wording); "_w": window-level events with a
        # fixed ~5% share (H3v3 primary). Exclusive strata in both; "_w" is named H3v3_*, "_cal" stays H3v2_*_cal.
        for suf, tag in (("_cal", "H3v2_{}_cal"), ("_w", "H3v3_{}")):
            if (f"ext_up{suf}", "B0-mnar") not in w:
                continue
            us = w[(f"ext_up{suf}", "B0-mnar")].to_numpy().astype(bool)
            ls = w[(f"ext_lo{suf}", "B0-mnar")].to_numpy().astype(bool)
            oc = ~(us | ls)
            row.update({f"n_upper{suf}": int((us & ~ls).sum()), f"n_lower{suf}": int((ls & ~us).sum()),
                        f"n_both{suf}": int((us & ls).sum())})
            for name, m, ext in (("up", "pl_0.90", us & ~ls), ("down", "pl_0.10", ls & ~us)):
                if ext.sum() >= 20 and oc.sum() >= 20:
                    b1 = cells.apply(draw, A[m] * ext) / cells.apply(draw, Bm[m] * ext) - 1
                    b0 = cells.apply(draw, A[m] * oc) / cells.apply(draw, Bm[m] * oc) - 1
                    est = (A[m][ext].sum() / Bm[m][ext].sum() - 1) - (A[m][oc].sum() / Bm[m][oc].sum() - 1)
                    k = tag.format(name)
                    row[k] = float(est)
                    row[k + "_lo"], row[k + "_hi"], row[k + "_p"] = resample.ci_p(est, b1 - b0)
        for c in ("cov80", "signed_err"):  # point summaries by population (no CI)
            if (c, "B0-mnar") in w:
                for pop, msk in pops.items():
                    if msk.sum():
                        row[f"d_{c}_{pop}"] = float(np.nanmean(w[(c, "B0-mnar")].to_numpy(float)[msk] - w[(c, "B0-m0")].to_numpy(float)[msk]))
        # v1 H3 (frozen definition), with a CI on its contrast
        row["rel_mae_all"] = row.get("rel_pl_0.50_all", np.nan)
        if ("extreme", "B0-mnar") in w:
            ext = w[("extreme", "B0-mnar")].to_numpy().astype(bool)
            row["n_extreme"] = int(ext.sum())
            if ext.sum() >= 20 and "rel_pl_0.50_all" in boots:
                a90, b90 = A["pl_0.90"] * ext, Bm["pl_0.90"] * ext
                row["rel_pl90_ext"] = float(a90.sum() / b90.sum() - 1)
                bt = cells.apply(draw, a90) / cells.apply(draw, b90) - 1
                row["ext_lo"], row["ext_hi"], _ = resample.ci_p(row["rel_pl90_ext"], bt)
                row["H3_holds"] = bool(row["rel_pl90_ext"] > 0 and row["rel_mae_all"] < 0.5 * row["rel_pl90_ext"])
                c_est = 0.5 * row["rel_pl90_ext"] - row["rel_mae_all"]
                row["H3_contrast"] = c_est
                row["H3_contrast_lo"], row["H3_contrast_hi"], row["H3_contrast_p"] = resample.ci_p(c_est, 0.5 * bt - boots["rel_pl_0.50_all"])
        rows.append(row)
    return pd.DataFrame(rows)


def tfc_contrast(df, taus, rng):
    """H1 against the pattern-matched control: B0-mnar of the MNAR mask vs B0-mnar of its comparator mask
    (e.g. M2b vs M0b), on the same windows, seeds pooled per window (both arms have the same seed count).
    The two masks hide different points, so the pairing is by window, not by point."""
    cols = [f"pl_{t:.2f}" for t in taus]
    if df.empty or "arm" not in df.columns:  # TNOW-only models (ts-icl) have no TFC rows and no arm column
        return pd.DataFrame()
    df = df[df.arm == "B0-mnar"].assign(dataset=CTX["ds"], mech=df["mask"].map(_mech))
    rows = []
    for (ds, model), sub in df.groupby(["dataset", "model"]):
        for mech in sub.mech.unique():
            ctrl = CONTRASTS.get(mech.split("_")[0])
            if ctrl is None or f"{ctrl}_{_rate(mech)}" not in set(sub.mech):
                continue
            a = sub[sub.mech == mech].assign(arm="A")
            b = sub[sub.mech == f"{ctrl}_{_rate(mech)}"].assign(arm="B")
            if a["mask"].nunique() != b["mask"].nunique():
                continue  # unequal seed counts would weight the arms differently
            agg = pd.concat([a, b]).groupby(["arm", "entity", "origin"])[cols + ["sum_abs_y"]].sum().reset_index()
            n_ent = agg.entity.nunique()
            gap, lo, hi, n, p = _gap_ci(agg, "A", "B", taus, n_ent, rng)
            mde = (1.96 + 0.84) * (hi - lo) / 3.92
            rows.append({"dataset": ds, "mechanism": f"{mech}_vs_{ctrl}", "model": model, "n_seeds": a["mask"].nunique(),
                         "n_windows": n, "n_entities": n_ent, "ci": _ci_label(),
                         "H1_rel_gap": gap, "H1_lo": lo, "H1_hi": hi, "H1_p": p, "H1_excludes_0": bool(lo > 0 or hi < 0),
                         "H1_mde80": mde, "H1_verdict": "gap>0" if lo > 0 else "gap<0" if hi < 0 else
                         "powered null" if mde <= 0.03 else "underpowered"})
    return pd.DataFrame(rows)


def _mean_ci(sub, col, rng, B=B_BOOT):
    """Mean of sub[col] with a CI over the dataset's resampling unit (entity / recording / time block)."""
    v = sub[col].to_numpy(float)
    cells = _cells(sub.entity.to_numpy(), sub.onset.to_numpy(float))
    d = cells.draw(B, rng)
    boots = cells.apply(d, v) / cells.apply(d, np.ones_like(v))
    lo, hi, p = resample.ci_p(float(v.mean()), boots)
    return float(v.mean()), lo, hi, p


def tnow_table(df, taus, rng):
    rows, pooled = [], []
    taus = np.asarray(taus)
    i5, i9 = list(np.round(taus, 6)).index(0.5), len(taus) - 1
    for (cfg, mask, model), sub in df.groupby(["config_id", "mask", "model"]):
        q = np.array([np.asarray(r, dtype=float) for r in sub.q], dtype=float).reshape(len(sub), -1)
        ok = np.isfinite(q).all(1)
        n_nan_gaps = int(sub[~ok].groupby(["entity", "onset"]).ngroups) if not ok.all() else 0
        if not ok.any():  # every gap NaN (R015 ts-icl: whole gaps come back NaN when the context is empty)
            continue
        sub, q = sub[ok], q[ok]
        y = sub.y.to_numpy()
        meta = io.load_mask_meta(mask)
        mu, sd = np.asarray(meta["entity_mean"]), np.asarray(meta["entity_std"])
        ent = sub.entity.to_numpy()
        u = metrics.pit_from_quantiles(q, y, taus, rng)
        ks, sks = metrics.ks_uniform(u)
        ez = (q[:, i5] - y) / sd[ent]
        step0 = (sub["step"].to_numpy() == 0) if "step" in sub else np.zeros(len(y), bool)
        row = {"config_id": cfg, "model": model, "mask": Path(mask).stem, "n_points": len(y), "n_gaps": int(sub.groupby(["entity", "onset"]).ngroups), "n_nan_gaps": n_nan_gaps,
               "signed_err_z": float(ez.mean()), "pit_ks": ks, "pit_signed_ks": sks,
               "signed_err_z_step0": float(ez[step0].mean()) if step0.any() else np.nan,
               "cov80": metrics.coverage(q, y, taus), "share_above_q90": float(np.mean(y > q[:, i9]))}
        ezm = np.full(len(y), np.nan)
        if meta["mechanism"] in ("M2a", "M0"):  # H2C (G2b): the model's predictive MEAN, for mean-vs-mean tests
            mq = np.array([tilt_mean(q[i], taus, lambda yy: np.zeros_like(yy)) for i in range(len(y))])
            ezm = (mq - y) / sd[ent]
            row["signed_err_mean_z"] = float(ezm.mean())
        if meta["mechanism"] == "M2a":  # B1: tilt by the true pi (CPU, from saved grids)
            p = meta["params"]
            s = {"up": lambda z: z, "down": lambda z: -z, "polar": lambda z: z * z - 1}[meta.get("direction", "up")]
            f = LINK[meta.get("link", "logistic")]
            b = meta.get("b", 1.5)

            def rec_prob(i):
                return lambda yy, e=ent[i]: 1 - f(p["a"] + b * s((yy - mu[e]) / sd[e]))

            b1 = np.array([tilt_mean(q[i], taus, rec_prob(i)) for i in range(len(y))])
            b1med = np.array([tilt_quantiles(q[i], taus, rec_prob(i), out_taus=[0.5])[0] for i in range(len(y))])
            row["B1_signed_err_z"] = float(np.mean((b1 - y) / sd[ent]))
            row["B1_bias_removed"] = 1 - abs(row["B1_signed_err_z"]) / abs(row["signed_err_z"]) if row["signed_err_z"] else np.nan
            # H2C predicted shifts (G2b 2026-12-13): the S3 evaluator compared the median q50 with the tilted MEAN
            # (signed_err_z - B1_signed_err_z = q50 - E_tilt). Mean vs mean and median vs median instead:
            row["B1_mean_shift_z"] = float(np.mean((mq - b1) / sd[ent]))
            row["B1_median_shift_z"] = float(np.mean((q[:, i5] - b1med) / sd[ent]))
            if step0.any():
                row["B1_mean_shift_z_step0"] = float(np.mean(((mq - b1) / sd[ent])[step0]))
                row["signed_err_mean_z_step0"] = float(ezm[step0].mean())
            spread = np.maximum(q[:, i9] - q[:, 0], 1e-12)  # tilted mean far outside the grid: tail extrapolation
            row["B1_extrapolated_share"] = float(np.mean(np.abs(b1 - q[:, i5]) > 3 * spread))
            row["B1_max_abs_shift_z"] = float(np.max(np.abs((mq - b1) / sd[ent])))
        rows.append(row)
        sub = sub.assign(ez=ez, ez_mean=ezm, above=(y > q[:, i9]).astype(float))
        keep = ["entity", "onset", "ez", "ez_mean", "above", "mask"] + [c for c in ("zpre", "n_obs_ctx", "step") if c in sub]
        pooled.append(sub[keep].assign(model=model, dataset=CTX["ds"], mech=_mech(mask)))
    return pd.DataFrame(rows), (pd.concat(pooled) if pooled else pd.DataFrame())


def _gap_clusters(sub):
    return (sub["mask"] + "|" + sub.entity.astype(str) + "|" + sub.onset.astype(str)).to_numpy()


def delta_mean_ci(a, b, rng, col="ez", B=B_BOOT):
    """Δ = mean(a[col]) − mean(b[col]), MNAR arm a vs its matched M0 arm b (plan §19: T1's sign test applies to Δ,
    because a model can be biased under MCAR too). Both arms' rows share the dataset's resampling cells and one
    draw, so the bootstrap is paired by unit. Returns (Δ, lo, hi, unit label, p)."""
    va, vb = a[col].to_numpy(float), b[col].to_numpy(float)
    ka, kb = np.isfinite(va), np.isfinite(vb)
    a, b, va, vb = a[ka], b[kb], va[ka], vb[kb]
    if len(a) == 0 or len(b) == 0:
        return np.nan, np.nan, np.nan, _ci_label(), np.nan
    cells = _cells(np.concatenate([a.entity.to_numpy(), b.entity.to_numpy()]),
                   np.concatenate([a.onset.to_numpy(float), b.onset.to_numpy(float)]))
    d = cells.draw(B, rng)
    na, nb = len(a), len(b)
    xa, ca = np.r_[va, np.zeros(nb)], np.r_[np.ones(na), np.zeros(nb)]
    xb, cb = np.r_[np.zeros(na), vb], np.r_[np.zeros(na), np.ones(nb)]
    with np.errstate(invalid="ignore", divide="ignore"):
        boots = cells.apply(d, xa) / cells.apply(d, ca) - cells.apply(d, xb) / cells.apply(d, cb)
    est = float(va.mean() - vb.mean())
    lo, hi, p = resample.ci_p(est, boots)
    return est, lo, hi, _ci_label(), p


def delta_hmatched_ci(a, b, rng, n_strata=10, B=2000):
    """Q16 (R014): Δ of arm a vs M0 points *matched on the pre-gap level* zpre (the standardised last recorded
    value before the gap). A MAR mechanism (M0c) starts gaps after high recorded values, so a random M0 compares
    post-peak points with random ones; T1 predicts Δ = 0 only against points with the same history. M0's points
    are reweighted to a's zpre distribution over decile strata of a's zpre. CI: entities resampled jointly for
    both arms when there are >= 20 (as delta_mean_ci), else gaps resampled independently per arm."""
    a, b = a[a.zpre.notna()], b[b.zpre.notna()]
    if len(a) < 50 or len(b) < 50:
        return np.nan, np.nan, np.nan, "too few", np.nan
    edges = np.quantile(a.zpre.to_numpy(), np.linspace(0, 1, n_strata + 1)[1:-1])
    sa, sb = np.digitize(a.zpre.to_numpy(), edges), np.digitize(b.zpre.to_numpy(), edges)
    cells = _cells(np.concatenate([a.entity.to_numpy(), b.entity.to_numpy()]),
                   np.concatenate([a.onset.to_numpy(float), b.onset.to_numpy(float)]))
    ia, ib = cells.idx[: len(a)], cells.idx[len(a):]
    K = cells.n
    A_s = np.bincount(ia, a.ez.to_numpy(), K)
    A_n = np.zeros((K, n_strata)); np.add.at(A_n, (ia, sa), 1)
    B_s = np.zeros((K, n_strata)); np.add.at(B_s, (ib, sb), b.ez.to_numpy())
    B_n = np.zeros((K, n_strata)); np.add.at(B_n, (ib, sb), 1)

    def est(wa, wb):  # wa, wb: cluster multiplicities
        na = wa @ A_n
        w = na / na.sum()
        mb = (wb @ B_s) / np.where((wb @ B_n) > 0, wb @ B_n, np.nan)
        ok = np.isfinite(mb)
        return (wa @ A_s) / na.sum() - np.sum(w[ok] * mb[ok]) / w[ok].sum()

    one = np.ones(K)
    d = est(one, one)
    draw = cells.draw(B, rng)
    with np.errstate(invalid="ignore", divide="ignore"):
        boots = [est(cells.replicate(draw, i), cells.replicate(draw, i)) for i in range(B)]
    lo, hi, p = resample.ci_p(float(d), boots)
    return float(d), lo, hi, _ci_label(), p


def tnow_pooled(pts, rng):
    rows = []
    for (ds, mech, model), sub in pts.groupby(["dataset", "mech", "model"]):
        est, lo, hi, p = _mean_ci(sub, "ez", rng)
        row = {"dataset": ds, "mechanism": mech, "model": model, "n_seeds": sub["mask"].nunique(), "n_points": len(sub),
               "ci": _ci_label(), "signed_err_z": est, "lo": lo, "hi": hi, "p": p,
               "excludes_0": bool(lo > 0 or hi < 0), "share_above_q90": float(sub.above.mean())}
        if "n_obs_ctx" in sub:  # R13: how much history the gaps had
            g = sub.groupby(["mask", "entity", "onset"]).n_obs_ctx.first()
            row.update(ctx_obs_median=float(g.median()), ctx_empty_share=float((g == 0).mean()))
        # the M0 comparator at the same rate (R014 has M0 at 5/10/30/50%); M0b and M0c get a delta too (M0c: T1 under MAR)
        m0 = pts[(pts.dataset == ds) & (pts.model == model) & (pts.mech == f"M0_{_rate(mech)}")]
        if mech.split("_")[0] != "M0" and len(m0):
            d, dlo, dhi, kind, dp = delta_mean_ci(sub, m0, rng)
            row.update(delta_vs_m0=d, d_lo=dlo, d_hi=dhi, d_p=dp, d_excludes_0=bool(dlo > 0 or dhi < 0), d_ci=kind)
            if mech.startswith("M2a") and "ez_mean" in sub and "ez_mean" in m0 and sub.ez_mean.notna().any() and m0.ez_mean.notna().any():  # H2C mean-vs-mean
                d, dlo, dhi, _, dp = delta_mean_ci(sub, m0, rng, col="ez_mean")
                row.update(delta_mean_vs_m0=d, dm_lo=dlo, dm_hi=dhi, dm_p=dp)
            if "zpre" in sub and mech.split("_")[0] in ("M0c", "M2b", "M2c", "M3"):  # outage-type onsets: Q16
                d, dlo, dhi, kind, dp = delta_hmatched_ci(sub, m0, rng)
                row.update(delta_hm=d, dh_lo=dlo, dh_hi=dhi, dh_p=dp, dh_excludes_0=bool(dlo > 0 or dhi < 0))
        ctrl = CONTRASTS.get(mech.split("_")[0])
        if ctrl is not None:  # pattern-matched comparator (M2b vs M0b), same rate
            cb = pts[(pts.dataset == ds) & (pts.model == model) & (pts.mech == f"{ctrl}_{_rate(mech)}")]
            if len(cb):
                d, dlo, dhi, kind, dp = delta_mean_ci(sub, cb, rng)
                row.update(delta_vs_ctrl=d, dc_lo=dlo, dc_hi=dhi, dc_p=dp, dc_excludes_0=bool(dlo > 0 or dhi < 0), ctrl=ctrl)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=".", help="runner output folder (holds <run-id>/<config>/part-*.parquet)")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--units", default=None, help="units file(s), comma-separated; enables the OS-out arm")
    ap.add_argument("--taus", default="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9")
    ap.add_argument("--save-slim", default=None, help="also write the loaded rows (grids dropped as in load_parts) here")
    ap.add_argument("--from-slim", default=None, help="comma-separated slim files to read instead of --out-dir parts "
                    "(one model run as several kernels, e.g. Sundial's two parts, aggregated together)")
    ap.add_argument("--exclude-gaps", default=None, help="CSV (mask, entity, onset) of T-now gaps some model failed "
                    "on: tnow_pooled_common scores every model on the gaps all of them completed (R13)")
    a = ap.parse_args()
    taus = [float(t) for t in a.taus.split(",")]
    absolute = lambda s: [str(Path(f).resolve()) for f in s.split(",")] if s else []  # noqa: E731
    units, slims, dest = absolute(a.units), absolute(a.from_slim), Path(a.dest).resolve()
    out_dir, save_slim = Path(a.out_dir).resolve(), a.save_slim and Path(a.save_slim).resolve()
    os.chdir(ROOT)  # dataset and mask paths in the parts and units are relative to the repo root
    if slims:
        tbl = pa.concat_tables([pq.read_table(f) for f in slims], promote_options="permissive")
    else:
        tbl = load_parts_arrow(out_dir, a.run_id)
    if save_slim:  # written before any statistics, so a later failure still leaves the rows
        pq.write_table(tbl, save_slim, compression="zstd")
        print(f"slim rows: {tbl.num_rows} -> {save_slim}", flush=True)
    rng = np.random.default_rng(0)
    dest.mkdir(parents=True, exist_ok=True)
    # One dataset at a time: every statistic is within a dataset, and pandas holds each row's quantiles and strings
    # as Python objects (R015: 10.1M moirai2 rows were killed for memory; the Arrow table is ~4x smaller).
    sets = sorted({c.split("|")[1] for c in pc.unique(tbl["config_id"]).to_pylist()})
    excl = None
    if a.exclude_gaps:
        e = pd.read_csv(a.exclude_gaps)
        excl = e.assign(mask=e["mask"].map(lambda m: Path(m).stem), entity=e.entity.astype(np.int64),
                        onset=e.onset.astype(np.int64))[["mask", "entity", "onset"]].drop_duplicates()
    geo_lh = {}  # dataset -> (L, H) of its T-fc windows (block widths of the bootstrap), else of its T-now units
    for f in units:
        for u in json.loads(Path(f).read_text()):
            ds_name, key = u["config_id"].split("|")[1], u["config_id"].startswith("tfc")
            if key or ds_name not in geo_lh:
                geo_lh[ds_name] = (int(u["payload"]["L"]), int(u["payload"].get("H", 24)))
    out, units_used = {}, {}
    for ds in sets:
        df = tbl.filter(pc.match_substring(tbl["config_id"], f"|{ds}|")).to_pandas()
        print(f"{ds}: {len(df)} rows", flush=True)
        names = _entity_names(ds)
        L, H = geo_lh.get(ds, (512, 24))
        labels = [(ds, df)]
        if ds in SUBGROUPS and names is not None:
            grp = np.array([SUBGROUPS[ds](n) for n in names], dtype=object)[df.entity.astype(np.int64).to_numpy()]
            labels += [(f"{ds}:{v}", df[grp == v]) for v in sorted({g for g in grp if g is not None})]
        for label, part in labels:
            CTX.update(ds=label, names=names, L=L, H=H)
            units_used[label] = _ci_label()
            for name, tab in _tables(part, taus, rng, units, excl):
                out.setdefault(name, []).append(tab)
        del df, labels
    pd.set_option("display.width", 250)
    names = ["tfc", "tfc_pooled", "tfc_contrast", "tfc_tail", "tnow", "tnow_pooled", "tnow_pooled_common"]
    tabs = {n: pd.concat([t for t in out.get(n, []) if len(t)], ignore_index=True) if any(len(t) for t in out.get(n, []))
            else pd.DataFrame() for n in names}
    for name in names:
        tabs[name].to_csv(dest / f"{name}.csv", index=False)
        print(f"== {name}")
        print(tabs[name].round(4).to_string(index=False))
    (dest / "summary.json").write_text(json.dumps({"n_tfc_rows": len(tabs["tfc"]), "n_tnow_rows": len(tabs["tnow"]),
                                                   "datasets": sets, "ci_units": units_used, "B": B_BOOT}))


def _entity_names(ds):
    f = ROOT / "data" / "processed" / f"{ds}.json"
    if not f.exists():
        return None
    return json.loads(f.read_text()).get("entities")


def _tail_flags(d_fc):
    """Tail strata per window. Primary (ext_up / ext_lo): a target value above the entity's q0.99 / below its q0.01
    of its own **scored targets** — an evaluation stratum, never model input. Sensitivity (ext_up_cal / ext_lo_cal):
    thresholds from the calibration period (the entity's series before its first scored context; < 500 finite
    points falls back to the whole series). The calibration version was the frozen H3v2 definition; on drifting
    series it marks most windows "extreme" (D3: 4,105 of 5,000 windows above a 2005-era q0.99 after sea-level rise;
    D2: 2,210 below a 2017-22 q0.01 as PM2.5 fell), so the primary moved to the scored span (§19 2026-12-13,
    found on Chronos-3 small before any core model was scored)."""
    keys = ("ext_up", "ext_lo", "ext_up_cal", "ext_lo_cal", "ext_up_w", "ext_lo_w")
    cols = {k: pd.Series(False, index=d_fc.index) for k in keys}
    for ds_path, g in d_fc.groupby("dataset_path"):
        ys = io.load_series(ds_path)
        L, H = int(g.L.iloc[0]), int(g.H.iloc[0])
        ent = g.entity.astype(np.int64).to_numpy()
        org = g.origin.astype(np.int64).to_numpy()
        thr = {}
        for e in np.unique(ent):
            y = ys[e]
            o_e = np.unique(org[ent == e])
            tg = np.concatenate([y[o : o + H] for o in o_e])
            tg = tg[np.isfinite(tg)]
            pre = y[: max(0, int(o_e.min()) - L)]
            pre = pre[np.isfinite(pre)]
            cal = pre if pre.size >= 500 else y[np.isfinite(y)]
            # window-level events (H3v3, 2026-12-13): the window's max (min) is in the entity's top (bottom) 5% of
            # window maxima (minima) over its scored origins, so the extreme share stays ~5% whatever H is (the
            # point rule marked 30% of D12's 60-step windows). Strict inequalities: at a floor (wind 0) no lower
            # event exists and the lower-tail test is reported as not applicable.
            wmax = np.array([np.nanmax(y[o : o + H]) for o in o_e])
            wmin = np.array([np.nanmin(y[o : o + H]) for o in o_e])
            thr[e] = (np.quantile(tg, 0.99), np.quantile(tg, 0.01), np.quantile(cal, 0.99), np.quantile(cal, 0.01),
                      np.nanquantile(wmax, 0.95), np.nanquantile(wmin, 0.05))
        cache = {}
        vals = {k: [] for k in cols}
        for e, o in zip(ent, org):
            if (e, o) not in cache:
                t = ys[e][o : o + H]
                hi, lo = np.nanmax(t), np.nanmin(t)
                u, l, uc, lc, uw, lw = thr[e]
                cache[(e, o)] = (bool(hi > u), bool(lo < l), bool(hi > uc), bool(lo < lc), bool(hi > uw), bool(lo < lw))
            for k, v in zip(keys, cache[(e, o)]):
                vals[k].append(v)
        for k in cols:
            cols[k].loc[g.index] = vals[k]
    return d_fc.assign(**cols)


def _tables(df, taus, rng, units, excl=None):
    """All tables of one dataset's (or subgroup's) rows; CTX holds its label and resampling geometry."""
    d_fc, d_now = df[df.config_id.str.startswith("tfc")], df[df.config_id.str.startswith("tnow")]
    if len(d_fc) and units:  # window geometry (dataset path, L, H) comes from the units file
        geo = {u["config_id"]: (u["payload"]["dataset"], u["payload"]["L"], u["payload"]["H"])
               for f in units for u in json.loads(Path(f).read_text())}
        from mnarfm.data import ensure

        for ds in sorted({geo[c][0] for c in d_fc.config_id.unique() if c in geo}):
            ensure(ds)  # licence-restricted sets (D8, D10) are not in git: rebuilt here, hash-checked
        g = d_fc.config_id.map(geo)
        d_fc = d_fc.assign(dataset_path=g.str[0], L=g.str[1], H=g.str[2])
        d_fc = add_os_out(d_fc, taus)
        d_fc = _tail_flags(d_fc)
    tfc, tfc_p = tfc_table(d_fc, taus, rng), tfc_pooled(d_fc, taus, rng)
    tfc_c = tfc_contrast(d_fc, taus, rng)
    tfc_t = tfc_tail(d_fc, taus, rng)
    if len(d_now) and units:  # Q16: the standardised last recorded value before each gap (pre-gap level)
        from mnarfm.data import ensure

        src = {u["config_id"]: u["payload"]["dataset"] for f in units for u in json.loads(Path(f).read_text())
               if u["config_id"].startswith("tnow")}
        ctx_len = {u["config_id"]: int(u["payload"]["L"]) for f in units for u in json.loads(Path(f).read_text())
                   if u["config_id"].startswith("tnow")}
        from mnarfm.data import ensure_mask

        zpre = np.full(len(d_now), np.nan)
        n_obs = np.full(len(d_now), np.nan)
        cfg_ds = d_now.config_id.map(src)
        for ds in sorted(cfg_ds.dropna().unique()):
            ensure(ds)
            ys = io.load_series(ds)
            for mask in d_now["mask"][cfg_ds == ds].unique():
                meta = io.load_mask_meta(mask)
                mu, sd = np.asarray(meta["entity_mean"]), np.asarray(meta["entity_std"])
                sel = np.flatnonzero(((cfg_ds == ds) & (d_now["mask"] == mask)).to_numpy())
                e = d_now.entity.to_numpy()[sel].astype(np.int64)  # slims may store these as float
                o = d_now.onset.to_numpy()[sel].astype(np.int64)
                pre = np.array([ys[ei][oi - 1] if oi >= 1 else np.nan for ei, oi in zip(e, o)])
                zpre[sel] = (pre - mu[e]) / sd[e]
                try:  # R13: recorded points in the L-step history before each gap (0 = empty context)
                    ensure_mask(mask)
                    rec = io.load_mask(mask, ys)
                    Ls = d_now.config_id.to_numpy()[sel]
                    cnt = {}
                    for i, (ei, oi, cf) in enumerate(zip(e, o, Ls)):
                        k = (ei, oi)
                        if k not in cnt:
                            Lc = ctx_len.get(cf, 512)
                            w0 = max(0, oi - Lc)
                            cnt[k] = int((rec[ei][w0:oi] & np.isfinite(ys[ei][w0:oi])).sum())
                        n_obs[sel[i]] = cnt[k]
                except Exception as ex:  # noqa: BLE001 — context counts are diagnostic; never block the tables
                    print(f"n_obs_ctx skipped for {mask}: {type(ex).__name__}: {ex}", flush=True)
        d_now = d_now.assign(zpre=zpre, n_obs_ctx=n_obs)
    tnow, pts = tnow_table(d_now, taus, rng)
    tnow_p = tnow_pooled(pts, rng) if len(pts) else pd.DataFrame()
    tnow_c = pd.DataFrame()
    if excl is not None and len(pts):  # R13: every model scored on the gaps all models completed
        key = pts.assign(mask=pts["mask"].map(lambda m: Path(m).stem), entity=pts.entity.astype(np.int64),
                         onset=pts.onset.astype(np.int64))
        hit = key.merge(excl.assign(_x=1), on=["mask", "entity", "onset"], how="left")["_x"].notna().to_numpy()
        tnow_c = tnow_pooled(pts[~hit], rng) if (~hit).any() else pd.DataFrame()
    return [("tfc", tfc), ("tfc_pooled", tfc_p), ("tfc_contrast", tfc_c), ("tfc_tail", tfc_t), ("tnow", tnow),
            ("tnow_pooled", tnow_p), ("tnow_pooled_common", tnow_c)]


if __name__ == "__main__":
    main()
