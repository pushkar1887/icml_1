"""Turn runner outputs into the G2 numbers (plan.md §11.1 step 1), one row per law-level quantity.

    python scripts/aggregate.py --out-dir <runner out> --run-id R001_S2_probe --dest results/tables/R001

T-fc (matched windows): WQL per arm; relative H1 gap (B0-mnar - B0-m0)/B0-m0 with a block-bootstrap CI
over windows ordered by (entity, origin) (single-source sets, plan.md §7.3) or an entity-cluster CI
when there are >= 20 entities; oracle-scale share (L7 A+B); B4 and LI recovery.
T-now: signed error of the median in entity-sigma units (z, the scale of T1 / L3), randomised PIT KS
and signed KS (L5), 80% coverage, the share of missing values above the model's 0.9 quantile (L11),
and for M2a masks the B1 oracle-pi tilt bias.
Pooled tables (the G2 gate numbers): seeds of one (dataset, mechanism, model) are pooled. T-fc resamples
windows with all their seeds together (the seeds share windows, so they are not independent); T-now
resamples whole gaps, or entities when there are >= 20.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mnarfm import io, metrics, stats  # noqa: E402
from mnarfm.runner import merge_parts  # noqa: E402
from mnarfm.tilt.posterior import tilt_mean  # noqa: E402

LINK = {"logistic": expit, "probit": norm.cdf}


def _gap_ci(sub, a_arm, b_arm, taus, n_entities, rng):
    """Relative gap sum(pl_a - pl_b)/sum(pl_b) over the same windows, with a bootstrap CI."""
    cols = [f"pl_{t:.2f}" for t in taus]
    a = sub[sub.arm == a_arm].set_index(["entity", "origin"])[cols].sum(1)
    b = sub[sub.arm == b_arm].set_index(["entity", "origin"])[cols].sum(1)
    j = a.index.intersection(b.index).sort_values()
    a, b = a.loc[j].to_numpy(), b.loc[j].to_numpy()
    ent = np.array([e for e, _ in j])
    est = (a - b).sum() / b.sum()
    B = 2000
    if n_entities >= 20:
        ids = np.unique(ent)
        idx_by = {e: np.flatnonzero(ent == e) for e in ids}
        boots = []
        for _ in range(B):
            pick = np.concatenate([idx_by[e] for e in rng.choice(ids, ids.size)])
            boots.append((a[pick] - b[pick]).sum() / b[pick].sum())
    else:
        n, L = a.size, max(1, int(np.ceil(np.sqrt(a.size))))
        starts = rng.integers(0, n - L + 1, size=(B, int(np.ceil(n / L))))
        pick = (starts[..., None] + np.arange(L)).reshape(B, -1)[:, :n]
        boots = (a[pick] - b[pick]).sum(1) / b[pick].sum(1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return float(est), float(lo), float(hi), int(a.size)


def tfc_table(df, taus, rng):
    rows = []
    for (cfg, mask, model), sub in df.groupby(["config_id", "mask", "model"]):
        n_ent = sub.entity.nunique()
        cols = [f"pl_{t:.2f}" for t in taus]
        wql = {arm: float(np.mean(2 * g[cols].sum(0) / g.sum_abs_y.sum())) for arm, g in sub.groupby("arm")}
        gap, lo, hi, n = _gap_ci(sub, "B0-mnar", "B0-m0", taus, n_ent, rng)
        row = {"config_id": cfg, "model": model, "mask": Path(mask).stem, "n_windows": n, "n_entities": n_ent,
               **{f"wql_{k}": v for k, v in wql.items()}, "H1_rel_gap": gap, "H1_lo": lo, "H1_hi": hi}
        d_gap = wql["B0-mnar"] - wql["B0-m0"]
        if "OS-mnar" in wql and d_gap != 0:
            row["oracle_scale_share"] = (wql["B0-mnar"] - wql["OS-mnar"]) / d_gap  # L7 A+B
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
        gap, lo, hi, n = _gap_ci(agg, "B0-mnar", "B0-m0", taus, n_ent, rng)
        wql = {arm: float(np.mean(2 * g[cols].sum(0) / g.sum_abs_y.sum())) for arm, g in agg.groupby("arm")}
        d_gap = wql["B0-mnar"] - wql["B0-m0"]
        row = {"dataset": ds, "mechanism": mech, "model": model, "n_seeds": sub["mask"].nunique(), "n_windows": n,
               "n_entities": n_ent, "ci": "entity-cluster" if n_ent >= 20 else "moving-block",
               "H1_rel_gap": gap, "H1_lo": lo, "H1_hi": hi, "H1_excludes_0": bool(lo > 0 or hi < 0),
               **{f"wql_{k}": v for k, v in wql.items()}}
        if "OS-mnar" in wql and d_gap != 0:
            row["oracle_scale_share"] = (wql["B0-mnar"] - wql["OS-mnar"]) / d_gap
        if "B4-full" in wql:
            row["B4_rel_vs_m0"] = (wql["B4-full"] - wql["B0-m0"]) / wql["B0-m0"]
        if "B0LI-mnar" in wql and d_gap != 0:
            row["LI_share"] = (wql["B0-mnar"] - wql["B0LI-mnar"]) / d_gap
        rows.append(row)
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
        q = np.stack(sub.q.to_numpy())
        y = sub.y.to_numpy()
        meta = io.load_mask_meta(mask)
        mu, sd = np.asarray(meta["entity_mean"]), np.asarray(meta["entity_std"])
        ent = sub.entity.to_numpy()
        u = metrics.pit_from_quantiles(q, y, taus, rng)
        ks, sks = metrics.ks_uniform(u)
        ez = (q[:, i5] - y) / sd[ent]
        row = {"config_id": cfg, "model": model, "mask": Path(mask).stem, "n_points": len(y), "n_gaps": int(sub.groupby(["entity", "onset"]).ngroups),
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
        pooled.append(sub[["entity", "onset", "ez", "above", "mask"]].assign(model=model, dataset=cfg.split("|")[1], mech=_mech(mask)))
    return pd.DataFrame(rows), (pd.concat(pooled) if pooled else pd.DataFrame())


def tnow_pooled(pts, rng):
    rows = []
    for (ds, mech, model), sub in pts.groupby(["dataset", "mech", "model"]):
        n_ent = sub.entity.nunique()
        clusters = sub.entity.to_numpy() if n_ent >= 20 else (sub["mask"] + "|" + sub.entity.astype(str) + "|" + sub.onset.astype(str)).to_numpy()
        est, lo, hi = _cluster_mean_ci(sub.ez.to_numpy(), clusters, rng)
        rows.append({"dataset": ds, "mechanism": mech, "model": model, "n_seeds": sub["mask"].nunique(), "n_points": len(sub),
                     "ci": "entity-cluster" if n_ent >= 20 else "gap-cluster", "signed_err_z": est, "lo": lo, "hi": hi,
                     "excludes_0": bool(lo > 0 or hi < 0), "share_above_q90": float(sub.above.mean())})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--taus", default="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9")
    a = ap.parse_args()
    taus = [float(t) for t in a.taus.split(",")]
    df = merge_parts(a.out_dir, a.run_id)
    rng = np.random.default_rng(0)
    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    d_fc, d_now = df[df.config_id.str.startswith("tfc")], df[df.config_id.str.startswith("tnow")]
    tfc, tfc_p = tfc_table(d_fc, taus, rng), tfc_pooled(d_fc, taus, rng)
    tnow, pts = tnow_table(d_now, taus, rng)
    tnow_p = tnow_pooled(pts, rng) if len(pts) else pd.DataFrame()
    pd.set_option("display.width", 250)
    for name, tab in [("tfc", tfc), ("tfc_pooled", tfc_p), ("tnow", tnow), ("tnow_pooled", tnow_p)]:
        tab.to_csv(dest / f"{name}.csv", index=False)
        print(f"== {name}")
        print(tab.round(4).to_string(index=False))
    (dest / "summary.json").write_text(json.dumps({"n_tfc_rows": len(tfc), "n_tnow_rows": len(tnow)}))


if __name__ == "__main__":
    main()
