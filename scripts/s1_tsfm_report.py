"""S1's TSFM half on D0 (R021): join each TSFM's T-now forecasts with the exact references on the same targets.

    python scripts/s1_tsfm_report.py --runs <pulled dir> [<pulled dir> ...] --dest results/v2/tables/S1/tsfm

Inputs: ``results/v2/tables/S1/tsfm_targets_reference.parquet`` (``scripts/s1_export.py``: every exported target with
the full-history, gap-blind and oracle errors) and the runner outputs of ``units/v2/R021_s1_<model>.json``
(``<run>/<config>/part-*.parquet``: one row per scored gap point with the 9 quantiles).

Tables (biases in units of the series' sd; prediction − truth; s.e. by a delete-one-group jackknife over series):

* ``h4c.csv``   per model × cell (group, direction, b, m): on the same hidden targets, the selection term = bias of the
                full-history predictor, the history term = gap-blind − full-history, the model error = TSFM − gap-blind,
                all on medians (a TSFM's point forecast is its median); with R022's plug-in reference (iv) the
                model error splits into normalisation = plug-in − gap-blind and network = TSFM − plug-in; the H4c criterion |TSFM − gap-blind| ≤
                max(0.2·|selection term|, 0.02σ) (plan.md §2.4 H4c), and the 9-quantile CRPS of the TSFM and of
                each reference (the same truncated score for all).
* ``h2c.csv``   per model × group × direction × m: the TSFM's distortion over b and Spearman's ρ with b (with and without
                b = 0): |median bias| for up / down; U + L, the excess exceedance over b = 0, for polar.
* ``h4d.csv``   per model × cell × series group (φ; group "all" pools them) with the four histories: CRPS under
                full / m0 / m0b / mnar and the contrasts
                (mnar − m0b)/m0b — on D0 the references give exactly 0 here (plan.md §19), so any value is the network
                reading the selected context — and (m0b − m0)/m0.
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from mnarfm import metrics
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from mnarfm import metrics
from mnarfm.s1.checks import jackknife_mean, spearman

TAUS = np.round(np.arange(1, 10) / 10, 2)
REF = "results/v2/tables/S1/tsfm_targets_reference.parquet"
PLUGIN = "results/v2/tables/S1/tsfm_targets_plugin.parquet"  # R022, scripts/s1_plugin.py (optional)


def jk(values, entity) -> tuple[float, float]:
    """Mean and delete-one-block jackknife s.e. over the series present in this cell.

    The series are renumbered 0..n-1 first: a cell holds one φ group (40 of the 240 series), and blocking the global
    ids would leave only ~4 of the 20 blocks populated (a ~3-df s.e.; fixed 2026-12-23, R021)."""
    codes, uniq = pd.factorize(np.asarray(entity), sort=True)
    return jackknife_mean(values, codes, len(uniq))


def load_runs(dirs: list[str]) -> pd.DataFrame:
    parts = [p for d in dirs for p in glob.glob(str(Path(d) / "**" / "part-*.parquet"), recursive=True)]
    if not parts:
        raise SystemExit("no runner parts found")
    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    df["mask_tag"] = df["mask"].map(lambda s: Path(s).stem)
    return df


def tsfm_scores(df: pd.DataFrame) -> pd.DataFrame:
    q = np.stack(df["q"].to_numpy()).astype(float)  # (n, 9)
    q = np.sort(q, axis=1)  # rearrangement never hurts the pinball loss (L9)
    y = df["y"].to_numpy(float)
    out = df.drop(columns=["q"]).copy()
    out["err50"] = q[:, 4] - y
    out["errq"] = q.mean(axis=1) - y  # mean of the 9 quantiles: a sensitivity for the mean functional
    out["crps"] = metrics.crps_from_quantiles(q, y, TAUS)  # truncated (9 quantiles); compared with the references' qcrps
    out["above90"], out["below10"] = y > q[:, 8], y < q[:, 0]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--ref", default=REF)
    ap.add_argument("--dest", default="results/v2/tables/S1/tsfm")
    a = ap.parse_args(argv)
    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    ref = pd.read_parquet(a.ref)
    if Path(PLUGIN).exists():  # (iv) plug-in gap-blind: splits the model error into normalisation + network (R022)
        ref = ref.merge(pd.read_parquet(PLUGIN), on=["mask", "entity", "onset", "step"], how="left", validate="1:1")
    ref["b"] = ref["mask"].str.extract(r"_b([^_]+)_")[0]
    ref["direction"] = ref["mask"].str.extract(r"M2a-([a-z]+)_")[0]
    ref["m"] = ref["mask"].str.extract(r"_m(\d+)$")[0].astype(int) / 100
    runs = tsfm_scores(load_runs(a.runs))
    key = ["mask_tag", "entity", "onset", "step"]

    # --- H4c on the MNAR history -----------------------------------------------------------------------------------
    rows = []
    mn = runs[runs.arm == "mnar"].merge(ref.rename(columns={"mask": "mask_tag"}), on=key, suffixes=("", "_ref"))
    if len(mn) and not np.allclose(mn.y, mn.y_ref, atol=1e-6):
        raise SystemExit("targets do not match the references (y differs)")
    for (model, tag, grp), g in mn.groupby(["model", "mask_tag", "group"]):
        J = lambda v: jk(v, g.entity.to_numpy())  # noqa: E731
        sel_t, sel_se = J(g.fh_err50)
        hist, hist_se = J(g.gb_err50 - g.fh_err50)
        merr, merr_se = J(g.err50 - g.gb_err50)
        r = {"model": model, "mask": tag, "group": grp, "phi": g.phi.iloc[0], "law": g.law.iloc[0],
             "direction": g.direction.iloc[0], "b": g.b.iloc[0], "m": g.m.iloc[0], "targets": len(g),
             "selection_term": sel_t, "selection_se": sel_se, "history_term": hist, "history_se": hist_se,
             "model_error": merr, "model_error_se": merr_se, "tsfm_bias": J(g.err50)[0],
             "tsfm_bias_qmean": J(g.errq)[0], "gapblind_bias": J(g.gb_err50)[0], "oracle_bias": J(g.or_err50)[0],
             "qcrps_tsfm": g.crps.mean(), "qcrps_gapblind": g.gb_qcrps.mean(), "qcrps_oracle": g.or_qcrps.mean(),
             "qcrps_fullhistory": g.fh_qcrps.mean(),
             "above90": g.above90.mean(), "below10": g.below10.mean()}
        r["h4c_bound"] = max(0.2 * abs(sel_t), 0.02)
        r["h4c_within"] = bool(abs(merr) <= r["h4c_bound"])
        if "pi_err50" in g:  # normalisation = plug-in − gap-blind; network = TSFM − plug-in (they add to the model error)
            norm, norm_se = J(g.pi_err50 - g.gb_err50)
            net, net_se = J(g.err50 - g.pi_err50)
            r.update(plugin_bias=J(g.pi_err50)[0], normalisation_term=norm, normalisation_se=norm_se,
                     network_term=net, network_se=net_se, network_within=bool(abs(net) <= r["h4c_bound"]),
                     qcrps_plugin=g.pi_qcrps.mean(), plugin_above90=g.pi_above90.mean(),
                     plugin_below10=g.pi_below10.mean())
        rows.append(r)
    h4c = pd.DataFrame(rows)
    h4c.to_csv(dest / "h4c.csv", index=False)

    # --- H2c: the TSFM's dose curve over b --------------------------------------------------------------------------
    rows = []
    for (model, grp, d, m), g in h4c.groupby(["model", "group", "direction", "m"]):
        g = g.assign(bn=g.b.map(lambda s: 1e9 if s == "inf" else float(s))).sort_values("bn")
        b0 = g[g.bn == 0]
        if d in ("up", "down"):
            v = g.tsfm_bias.abs()
        elif len(b0):
            v = g.above90 + g.below10 - float(b0.above90.iloc[0] + b0.below10.iloc[0])
        else:
            continue
        pos = g.bn > 0
        rows.append({"model": model, "group": grp, "direction": d, "m": m, "b": list(g.b), "measure": list(np.round(v, 4)),
                     "rho_with_b0": spearman(g.bn, v), "rho_without_b0": spearman(g.bn[pos], v[pos])})
    pd.DataFrame(rows).to_csv(dest / "h2c.csv", index=False)

    # --- H4d: the four histories -----------------------------------------------------------------------------------
    # one row per model × mask × series group (φ), plus a pooled row (group "all")
    rows = []
    four = runs[runs.arm.isin(["full", "m0", "m0b", "mnar"])]
    four = four.merge(ref[["entity", "group", "phi"]].drop_duplicates("entity"), on="entity")
    by_group = [((model, tag, str(grp), phi), g) for (model, tag, grp, phi), g in four.groupby(["model", "mask_tag", "group", "phi"])]
    pooled = [((model, tag, "all", np.nan), g) for (model, tag), g in four.groupby(["model", "mask_tag"])]
    for (model, tag, grp, phi), g in by_group + pooled:
        if g.arm.nunique() < 4:
            continue
        w = g.pivot_table(index=["entity", "onset", "step"], columns="arm", values="crps").dropna()
        ent = w.index.get_level_values("entity").to_numpy()
        r = {"model": model, "mask": tag, "group": grp, "phi": phi, "targets": len(w),
             **{f"crps_{k}": w[k].mean() for k in ("full", "m0", "m0b", "mnar")}}
        for name, num, den in (("placement_D_minus_C", "mnar", "m0b"), ("structure_C_minus_B", "m0b", "m0")):
            est, se = jk(w[num] - w[den], ent)
            r[name] = est / w[den].mean()
            r[f"{name}_se"] = se / w[den].mean()
        rows.append(r)
    pd.DataFrame(rows).to_csv(dest / "h4d.csv", index=False)
    print(f"h4c: {len(h4c)} cells; within the H4c bound: {int(h4c.h4c_within.sum()) if len(h4c) else 0}")


if __name__ == "__main__":
    main()
