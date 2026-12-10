"""Turn runner outputs into the G2 numbers (plan.md §11.1 step 1), one row per law-level quantity.

    python scripts/aggregate.py --out-dir <runner out> --run-id R001_S2_probe --dest results/tables/R001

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

from mnarfm import io, metrics, stats  # noqa: E402
from mnarfm.models import REGISTRY  # noqa: E402
from mnarfm.tilt.posterior import tilt_mean  # noqa: E402
from mnarfm.windows import apply_mask  # noqa: E402

LINK = {"logistic": expit, "probit": norm.cdf}


def _gap_ci(sub, a_arm, b_arm, taus, n_entities, rng, base_arm=None):
    """Relative gap sum(pl_a - pl_b)/sum(pl_base) over the same windows (base = b unless given), with a bootstrap
    CI. A common base makes gaps additive: (mnar - m0b)/m0 + (m0b - m0)/m0 = (mnar - m0)/m0 (L18b)."""
    cols = [f"pl_{t:.2f}" for t in taus]
    base_arm = base_arm or b_arm
    a = sub[sub.arm == a_arm].set_index(["entity", "origin"])[cols].sum(1)
    b = sub[sub.arm == b_arm].set_index(["entity", "origin"])[cols].sum(1)
    c = sub[sub.arm == base_arm].set_index(["entity", "origin"])[cols].sum(1)
    j = a.index.intersection(b.index).intersection(c.index).sort_values()
    a, b, c = a.loc[j].to_numpy(), b.loc[j].to_numpy(), c.loc[j].to_numpy()
    ent = np.array([e for e, _ in j])
    if a.size == 0:  # a part file can hold one arm of a pair without the other (R015 sundial_p9)
        return float("nan"), float("nan"), float("nan"), 0
    est = (a - b).sum() / c.sum()
    B = 2000
    if n_entities >= 20:
        ids = np.unique(ent)
        idx_by = {e: np.flatnonzero(ent == e) for e in ids}
        boots = []
        for _ in range(B):
            pick = np.concatenate([idx_by[e] for e in rng.choice(ids, ids.size)])
            boots.append((a[pick] - b[pick]).sum() / c[pick].sum())
    else:
        n, L = a.size, max(1, int(np.ceil(np.sqrt(a.size))))
        starts = rng.integers(0, n - L + 1, size=(B, int(np.ceil(n / L))))
        pick = (starts[..., None] + np.arange(L)).reshape(B, -1)[:, :n]
        boots = (a[pick] - b[pick]).sum(1) / c[pick].sum(1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return float(est), float(lo), float(hi), int(a.size)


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
    pl, lo, hi, _ = _gap_ci(agg, "B0-mnar", "B0-m0b", taus, n_ent, rng, base_arm=base)
    mde, v = _verdict(lo, hi)
    out.update(placement_rel=pl, placement_lo=lo, placement_hi=hi, placement_verdict=v)
    if base == "B0-m0":
        sh, lo, hi, _ = _gap_ci(agg, "B0-m0b", "B0-m0", taus, n_ent, rng)
        mde, v = _verdict(lo, hi)
        out.update(shape_rel=sh, shape_lo=lo, shape_hi=hi, shape_verdict=v)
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
        gap, lo, hi, n = _gap_ci(sub, "B0-mnar", "B0-m0", taus, n_ent, rng)
        row = {"config_id": cfg, "model": model, "mask": Path(mask).stem, "n_windows": n, "n_entities": n_ent,
               **{f"wql_{k}": v for k, v in wql.items()}, "H1_rel_gap": gap, "H1_lo": lo, "H1_hi": hi,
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
    df = df.assign(dataset=df.config_id.str.split("|").str[1], mech=df["mask"].map(_mech))
    rows = []
    for (ds, mech, model), sub in df.groupby(["dataset", "mech", "model"]):
        agg = sub.groupby(["arm", "entity", "origin"])[cols + ["sum_abs_y"]].sum().reset_index()
        n_ent = agg.entity.nunique()
        wql = {arm: float(np.mean(2 * g[cols].sum(0) / g.sum_abs_y.sum())) for arm, g in agg.groupby("arm")}
        if "B0-m0" not in wql:
            rows.append({"dataset": ds, "mechanism": mech, "model": model, "n_seeds": sub["mask"].nunique(),
                         "n_entities": n_ent, "ci": "entity-cluster" if n_ent >= 20 else "moving-block",
                         **{f"wql_{k}": v for k, v in wql.items()}, **_placement_shape(agg, taus, n_ent, rng)})
            continue
        gap, lo, hi, n = _gap_ci(agg, "B0-mnar", "B0-m0", taus, n_ent, rng)
        d_gap = wql["B0-mnar"] - wql["B0-m0"]
        row = {"dataset": ds, "mechanism": mech, "model": model, "n_seeds": sub["mask"].nunique(), "n_windows": n,
               "n_entities": n_ent, "ci": "entity-cluster" if n_ent >= 20 else "moving-block",
               "H1_rel_gap": gap, "H1_lo": lo, "H1_hi": hi, "H1_excludes_0": bool(lo > 0 or hi < 0),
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


def tfc_tail(df, taus, rng, B=2000):
    """H3: does the average hide the tail? Per (dataset, mechanism, model) with a matched M0 arm: the relative
    increase in MAE over all windows (2 x the 0.5 pinball; B0-mnar vs B0-m0) and the relative increase in 0.9
    pinball on extreme windows (target above the entity's q0.99). H3 holds in a cell if rel_mae_all < 0.5 x
    rel_pl90_ext. CI on rel_pl90_ext: entities resampled (>= 20) or windows, as elsewhere."""
    if df.empty or "arm" not in df.columns or "extreme" not in df.columns:
        return pd.DataFrame()
    d = df[df.arm.isin(["B0-mnar", "B0-m0"])].assign(dataset=df.config_id.str.split("|").str[1], mech=df["mask"].map(_mech))
    rows = []
    for (ds, mech, model), sub in d.groupby(["dataset", "mech", "model"]):
        if set(sub.arm) != {"B0-mnar", "B0-m0"}:
            continue
        w = sub.pivot_table(index=["mask", "entity", "origin"], columns="arm", values=["pl_0.50", "pl_0.90", "extreme"],
                            aggfunc="first").dropna()
        if w.empty:
            continue
        a50, b50 = w[("pl_0.50", "B0-mnar")].to_numpy(), w[("pl_0.50", "B0-m0")].to_numpy()
        ext = w[("extreme", "B0-mnar")].to_numpy().astype(bool)
        a90, b90 = w[("pl_0.90", "B0-mnar")].to_numpy()[ext], w[("pl_0.90", "B0-m0")].to_numpy()[ext]
        row = {"dataset": ds, "mechanism": mech, "model": model, "n_windows": len(w), "n_extreme": int(ext.sum()),
               "rel_mae_all": float(a50.sum() / b50.sum() - 1)}
        if ext.sum() >= 20:
            ent = w.index.get_level_values("entity").to_numpy()[ext]
            ids, inv = np.unique(ent, return_inverse=True)
            if ids.size >= 20:
                sa, sb = np.bincount(inv, a90), np.bincount(inv, b90)
                pick = rng.integers(0, ids.size, size=(B, ids.size))
                boots = sa[pick].sum(1) / sb[pick].sum(1) - 1
            else:
                pick = rng.integers(0, a90.size, size=(B, a90.size))
                boots = a90[pick].sum(1) / b90[pick].sum(1) - 1
            lo, hi = np.quantile(boots, [0.025, 0.975])
            row.update(rel_pl90_ext=float(a90.sum() / b90.sum() - 1), ext_lo=float(lo), ext_hi=float(hi))
            row["H3_holds"] = bool(row["rel_pl90_ext"] > 0 and row["rel_mae_all"] < 0.5 * row["rel_pl90_ext"])
        rows.append(row)
    return pd.DataFrame(rows)


def tfc_contrast(df, taus, rng):
    """H1 against the pattern-matched control: B0-mnar of the MNAR mask vs B0-mnar of its comparator mask
    (e.g. M2b vs M0b), on the same windows, seeds pooled per window (both arms have the same seed count).
    The two masks hide different points, so the pairing is by window, not by point."""
    cols = [f"pl_{t:.2f}" for t in taus]
    if df.empty or "arm" not in df.columns:  # TNOW-only models (ts-icl) have no TFC rows and no arm column
        return pd.DataFrame()
    df = df[df.arm == "B0-mnar"].assign(dataset=df.config_id.str.split("|").str[1], mech=df["mask"].map(_mech))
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
            gap, lo, hi, n = _gap_ci(agg, "A", "B", taus, n_ent, rng)
            mde = (1.96 + 0.84) * (hi - lo) / 3.92
            rows.append({"dataset": ds, "mechanism": f"{mech}_vs_{ctrl}", "model": model, "n_seeds": a["mask"].nunique(),
                         "n_windows": n, "n_entities": n_ent, "ci": "entity-cluster" if n_ent >= 20 else "moving-block",
                         "H1_rel_gap": gap, "H1_lo": lo, "H1_hi": hi, "H1_excludes_0": bool(lo > 0 or hi < 0),
                         "H1_mde80": mde, "H1_verdict": "gap>0" if lo > 0 else "gap<0" if hi < 0 else
                         "powered null" if mde <= 0.03 else "underpowered"})
    return pd.DataFrame(rows)


def _cluster_mean_ci(v, clusters, rng, B=2000):
    """Mean of v with a bootstrap CI that resamples whole clusters."""
    ids, inv = np.unique(clusters, return_inverse=True)
    s, c = np.bincount(inv, weights=v), np.bincount(inv)
    pick = rng.integers(0, ids.size, size=(B, ids.size))
    boots = s[pick].sum(1) / c[pick].sum(1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return float(v.mean()), float(lo), float(hi)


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
        row = {"config_id": cfg, "model": model, "mask": Path(mask).stem, "n_points": len(y), "n_gaps": int(sub.groupby(["entity", "onset"]).ngroups), "n_nan_gaps": n_nan_gaps,
               "signed_err_z": float(ez.mean()), "pit_ks": ks, "pit_signed_ks": sks,
               "cov80": metrics.coverage(q, y, taus), "share_above_q90": float(np.mean(y > q[:, i9]))}
        if meta["mechanism"] == "M2a":  # B1: tilt by the true pi (CPU, from saved grids)
            p = meta["params"]
            s = {"up": lambda z: z, "down": lambda z: -z, "polar": lambda z: z * z - 1}[meta.get("direction", "up")]
            f = LINK[meta.get("link", "logistic")]
            b = meta.get("b", 1.5)
            b1 = [tilt_mean(q[i], taus, lambda yy, e=ent[i]: 1 - f(p["a"] + b * s((yy - mu[e]) / sd[e])))
                  for i in range(len(y))]
            row["B1_signed_err_z"] = float(np.mean((np.asarray(b1) - y) / sd[ent]))
            row["B1_bias_removed"] = 1 - abs(row["B1_signed_err_z"]) / abs(row["signed_err_z"]) if row["signed_err_z"] else np.nan
        rows.append(row)
        sub = sub.assign(ez=ez, above=(y > q[:, i9]).astype(float))
        keep = ["entity", "onset", "ez", "above", "mask"] + (["zpre"] if "zpre" in sub else [])
        pooled.append(sub[keep].assign(model=model, dataset=cfg.split("|")[1], mech=_mech(mask)))
    return pd.DataFrame(rows), (pd.concat(pooled) if pooled else pd.DataFrame())


def _gap_clusters(sub):
    return (sub["mask"] + "|" + sub.entity.astype(str) + "|" + sub.onset.astype(str)).to_numpy()


def delta_mean_ci(a, b, rng, B=2000):
    """Δ = mean(a.ez) − mean(b.ez), MNAR arm a vs its matched M0 arm b (plan §19: T1's sign test applies to Δ,
    because a model can be biased under MCAR too). The two arms hide different points, so there is no point-level
    pairing. With ≥ 20 entities, entities are resampled jointly for both arms (paired by entity); otherwise each
    arm's gaps are resampled independently."""
    ea, eb = a.entity.to_numpy(), b.entity.to_numpy()
    if np.union1d(ea, eb).size >= 20:
        ids, inv = np.unique(np.concatenate([ea, eb]), return_inverse=True)
        ia, ib = inv[: len(ea)], inv[len(ea):]
        sa, ca = np.bincount(ia, a.ez.to_numpy(), ids.size), np.bincount(ia, minlength=ids.size)
        sb, cb = np.bincount(ib, b.ez.to_numpy(), ids.size), np.bincount(ib, minlength=ids.size)
        pick = rng.integers(0, ids.size, size=(B, ids.size))
        boots = sa[pick].sum(1) / ca[pick].sum(1) - sb[pick].sum(1) / cb[pick].sum(1)
        kind = "entity-paired"
    else:
        def arm(v, cl):
            ids, inv = np.unique(cl, return_inverse=True)
            s, c = np.bincount(inv, weights=v), np.bincount(inv)
            pick = rng.integers(0, ids.size, size=(B, ids.size))
            return s[pick].sum(1) / c[pick].sum(1)
        boots = arm(a.ez.to_numpy(), _gap_clusters(a)) - arm(b.ez.to_numpy(), _gap_clusters(b))
        kind = "gap-independent"
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return float(a.ez.mean() - b.ez.mean()), float(lo), float(hi), kind


def delta_hmatched_ci(a, b, rng, n_strata=10, B=2000):
    """Q16 (R014): Δ of arm a vs M0 points *matched on the pre-gap level* zpre (the standardised last recorded
    value before the gap). A MAR mechanism (M0c) starts gaps after high recorded values, so a random M0 compares
    post-peak points with random ones; T1 predicts Δ = 0 only against points with the same history. M0's points
    are reweighted to a's zpre distribution over decile strata of a's zpre. CI: entities resampled jointly for
    both arms when there are >= 20 (as delta_mean_ci), else gaps resampled independently per arm."""
    a, b = a[a.zpre.notna()], b[b.zpre.notna()]
    if len(a) < 50 or len(b) < 50:
        return np.nan, np.nan, np.nan, "too few"
    edges = np.quantile(a.zpre.to_numpy(), np.linspace(0, 1, n_strata + 1)[1:-1])
    sa, sb = np.digitize(a.zpre.to_numpy(), edges), np.digitize(b.zpre.to_numpy(), edges)
    paired = np.union1d(a.entity, b.entity).size >= 20
    ca = a.entity.to_numpy() if paired else _gap_clusters(a)
    cb = b.entity.to_numpy() if paired else _gap_clusters(b)
    ids, inv = np.unique(np.concatenate([ca, cb]), return_inverse=True)
    ia, ib = inv[: len(ca)], inv[len(ca):]
    K = ids.size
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
    in_a, in_b = np.zeros(K, bool), np.zeros(K, bool)
    in_a[ia], in_b[ib] = True, True
    boots = []
    for _ in range(B):
        if paired:
            w = np.bincount(rng.integers(0, K, K), minlength=K).astype(float)
            boots.append(est(w, w))
        else:  # independent resampling of each arm's own clusters
            wa = np.zeros(K); wb = np.zeros(K)
            pa, pb = np.flatnonzero(in_a), np.flatnonzero(in_b)
            np.add.at(wa, pa[rng.integers(0, pa.size, pa.size)], 1)
            np.add.at(wb, pb[rng.integers(0, pb.size, pb.size)], 1)
            boots.append(est(wa, wb))
    lo, hi = np.nanquantile(boots, [0.025, 0.975])
    return float(d), float(lo), float(hi), "entity-paired" if paired else "gap-independent"


def tnow_pooled(pts, rng):
    rows = []
    for (ds, mech, model), sub in pts.groupby(["dataset", "mech", "model"]):
        n_ent = sub.entity.nunique()
        clusters = sub.entity.to_numpy() if n_ent >= 20 else _gap_clusters(sub)
        est, lo, hi = _cluster_mean_ci(sub.ez.to_numpy(), clusters, rng)
        row = {"dataset": ds, "mechanism": mech, "model": model, "n_seeds": sub["mask"].nunique(), "n_points": len(sub),
               "ci": "entity-cluster" if n_ent >= 20 else "gap-cluster", "signed_err_z": est, "lo": lo, "hi": hi,
               "excludes_0": bool(lo > 0 or hi < 0), "share_above_q90": float(sub.above.mean())}
        # the M0 comparator at the same rate (R014 has M0 at 5/10/30/50%); M0b and M0c get a delta too (M0c: T1 under MAR)
        m0 = pts[(pts.dataset == ds) & (pts.model == model) & (pts.mech == f"M0_{_rate(mech)}")]
        if mech.split("_")[0] != "M0" and len(m0):
            d, dlo, dhi, kind = delta_mean_ci(sub, m0, rng)
            row.update(delta_vs_m0=d, d_lo=dlo, d_hi=dhi, d_excludes_0=bool(dlo > 0 or dhi < 0), d_ci=kind)
            if "zpre" in sub and mech.split("_")[0] in ("M0c", "M2b", "M2c", "M3"):  # outage-type onsets: Q16
                d, dlo, dhi, kind = delta_hmatched_ci(sub, m0, rng)
                row.update(delta_hm=d, dh_lo=dlo, dh_hi=dhi, dh_excludes_0=bool(dlo > 0 or dhi < 0))
        ctrl = CONTRASTS.get(mech.split("_")[0])
        if ctrl is not None:  # pattern-matched comparator (M2b vs M0b), same rate
            cb = pts[(pts.dataset == ds) & (pts.model == model) & (pts.mech == f"{ctrl}_{_rate(mech)}")]
            if len(cb):
                d, dlo, dhi, kind = delta_mean_ci(sub, cb, rng)
                row.update(delta_vs_ctrl=d, dc_lo=dlo, dc_hi=dhi, dc_excludes_0=bool(dlo > 0 or dhi < 0), ctrl=ctrl)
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
    out = {}
    for ds in sets:
        df = tbl.filter(pc.match_substring(tbl["config_id"], f"|{ds}|")).to_pandas()
        print(f"{ds}: {len(df)} rows", flush=True)
        for name, tab in _tables(df, taus, rng, units):
            out.setdefault(name, []).append(tab)
        del df
    pd.set_option("display.width", 250)
    names = ["tfc", "tfc_pooled", "tfc_contrast", "tfc_tail", "tnow", "tnow_pooled"]
    tabs = {n: pd.concat([t for t in out.get(n, []) if len(t)], ignore_index=True) if any(len(t) for t in out.get(n, []))
            else pd.DataFrame() for n in names}
    for name in names:
        tabs[name].to_csv(dest / f"{name}.csv", index=False)
        print(f"== {name}")
        print(tabs[name].round(4).to_string(index=False))
    (dest / "summary.json").write_text(json.dumps({"n_tfc_rows": len(tabs["tfc"]), "n_tnow_rows": len(tabs["tnow"]),
                                                   "datasets": sets}))


def _tables(df, taus, rng, units):
    """All tables of one dataset's rows."""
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
    tfc, tfc_p = tfc_table(d_fc, taus, rng), tfc_pooled(d_fc, taus, rng)
    tfc_c = tfc_contrast(d_fc, taus, rng)
    tfc_t = tfc_tail(d_fc, taus, rng)
    if len(d_now) and units:  # Q16: the standardised last recorded value before each gap (pre-gap level)
        from mnarfm.data import ensure

        src = {u["config_id"]: u["payload"]["dataset"] for f in units for u in json.loads(Path(f).read_text())
               if u["config_id"].startswith("tnow")}
        zpre = np.full(len(d_now), np.nan)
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
        d_now = d_now.assign(zpre=zpre)
    tnow, pts = tnow_table(d_now, taus, rng)
    tnow_p = tnow_pooled(pts, rng) if len(pts) else pd.DataFrame()
    return [("tfc", tfc), ("tfc_pooled", tfc_p), ("tfc_contrast", tfc_c), ("tfc_tail", tfc_t), ("tnow", tnow), ("tnow_pooled", tnow_p)]


if __name__ == "__main__":
    main()
