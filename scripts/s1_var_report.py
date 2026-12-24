"""R023: the D0-VAR TSFM arm against its exact references (plan.md §20 R023, §2.4 H12).

    python scripts/s1_var_report.py --runs <pulled dir> [<pulled dir> ...] --dest results/v2/tables/S1/var_tsfm

Inputs: ``results/v2/tables/S1/var_targets_reference.parquet`` (``scripts/s1_var_export.py``: every target with the
exact reference of each arm) and the runner outputs of ``units/v2/R023_s1var_<model>.json`` (one row per scored gap
point, 9 quantiles, ``arm`` = mnar / mnar+rec / mnar+fut / mnar+futown).

``ratios.csv``, one row per model × cell (direction, b) × ρ, on the same hidden targets (biases in σ, prediction −
truth; a TSFM's point forecast is its median, the references are Gaussian so median = mean):

* ``bias_<arm>`` / ``ref_bias_<arm>``    the TSFM's and the reference's bias under each arm (U, MCpast, MCfut, MV)
* ``ratio_<arm>`` / ``ref_ratio_<arm>``  bias under the arm / bias under U (the law: MCfut ≈ 1 − ρ²); jackknife s.e.
* ``gain_<arm>`` / ``ref_gain_<arm>``    9-quantile CRPS gain over U, 1 − qCRPS(arm) / qCRPS(U)
* ``t1_ratio``                           T1's selection-term ratio, full-history MC / U (exactly 1 − ρ², Stein)

``trend.csv``: per model × cell, Spearman's ρ between the MC-future ratio and the channel correlation.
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
REF = "results/v2/tables/S1/var_targets_reference.parquet"
ARMS = {"mnar": "U", "mnar+rec": "MCpast", "mnar+fut": "MCfut", "mnar+futown": "MV"}


def blocks(entity) -> tuple[np.ndarray, int]:
    """Series renumbered 0..n-1 inside the cell (one ρ group of 40), so the jackknife fills all its blocks."""
    codes, uniq = pd.factorize(np.asarray(entity), sort=True)
    return codes, len(uniq)


def ratio_jk(num, den, entity, groups: int = 20) -> tuple[float, float]:
    """mean(num) / mean(den) on the same targets, with a delete-one-block (of series) jackknife s.e."""
    codes, n = blocks(entity)
    G = min(groups, n)
    grp = codes * G // n
    sn = np.bincount(grp, weights=np.asarray(num, float), minlength=G)
    sd = np.bincount(grp, weights=np.asarray(den, float), minlength=G)
    est = sn.sum() / sd.sum()
    loo = (sn.sum() - sn) / (sd.sum() - sd)
    return float(est), float(np.sqrt((G - 1) / G * ((loo - loo.mean()) ** 2).sum()))


def load_runs(dirs: list[str]) -> pd.DataFrame:
    parts = [p for d in dirs for p in glob.glob(str(Path(d) / "**" / "part-*.parquet"), recursive=True)]
    if not parts:
        raise SystemExit("no runner parts found")
    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    df["mask_tag"] = df["mask"].map(lambda s: Path(s).stem)
    q = np.sort(np.stack(df["q"].to_numpy()).astype(float), axis=1)  # rearrangement never hurts the pinball loss
    y = df["y"].to_numpy(float)
    df["err50"] = q[:, 4] - y
    df["qcrps"] = metrics.crps_from_quantiles(q, y, TAUS)
    df["arm"] = df["arm"].map(ARMS)
    return df.drop(columns=["q"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--ref", default=REF)
    ap.add_argument("--dest", default="results/v2/tables/S1/var_tsfm")
    a = ap.parse_args(argv)
    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    ref = pd.read_parquet(a.ref).rename(columns={"mask": "mask_tag"})
    runs = load_runs(a.runs)
    key = ["mask_tag", "entity", "onset", "step"]
    wide = runs.pivot_table(index=["model"] + key, columns="arm", values=["err50", "qcrps"]).reset_index()
    wide.columns = ["_".join(c).strip("_") if isinstance(c, tuple) else c for c in wide.columns]
    d = wide.merge(ref, on=key, how="inner", validate="m:1")
    if d.empty:
        raise SystemExit("no TSFM target matches the reference table")
    d["b"] = d.mask_tag.str.extract(r"_b([^_]+)_")[0]
    d["direction"] = d.mask_tag.str.extract(r"M2a-([a-z]+)_")[0]
    rows = []
    for (model, tag, rho), g in d.groupby(["model", "mask_tag", "rho"]):
        g = g.dropna(subset=["err50_U"])
        r = {"model": model, "mask": tag, "direction": g.direction.iloc[0], "b": g.b.iloc[0], "rho": rho,
             "factor": 1 - rho**2, "targets": len(g)}
        codes, n = blocks(g.entity)
        r["t1_ratio"], r["t1_ratio_se"] = ratio_jk(g.fh_MC_err, g.fh_U_err, g.entity)
        for arm in ARMS.values():
            if f"err50_{arm}" not in g or g[f"err50_{arm}"].isna().all():
                continue
            h = g.dropna(subset=[f"err50_{arm}"])
            r[f"n_{arm}"] = len(h)
            r[f"bias_{arm}"], r[f"bias_{arm}_se"] = jackknife_mean(h[f"err50_{arm}"], blocks(h.entity)[0], blocks(h.entity)[1])
            r[f"ref_bias_{arm}"] = h[f"r{arm}_err"].mean()
            r[f"ratio_{arm}"], r[f"ratio_{arm}_se"] = ratio_jk(h[f"err50_{arm}"], h["err50_U"], h.entity)
            r[f"ref_ratio_{arm}"], r[f"ref_ratio_{arm}_se"] = ratio_jk(h[f"r{arm}_err"], h["rU_err"], h.entity)
            r[f"gain_{arm}"] = 1 - h[f"qcrps_{arm}"].mean() / h["qcrps_U"].mean()
            r[f"ref_gain_{arm}"] = 1 - h[f"r{arm}_qcrps"].mean() / h["rU_qcrps"].mean()
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(dest / "ratios.csv", index=False)
    trend = []
    for (model, tag), g in out[out.b != "0"].groupby(["model", "mask"]):
        if "ratio_MCfut" in g and g.ratio_MCfut.notna().sum() >= 3:
            g = g.sort_values("rho")
            trend.append({"model": model, "mask": tag, "rhos": list(g.rho), "ratio_MCfut": list(np.round(g.ratio_MCfut, 3)),
                          "ref_ratio_MCfut": list(np.round(g.ref_ratio_MCfut, 3)), "spearman": spearman(g.rho, g.ratio_MCfut)})
    pd.DataFrame(trend).to_csv(dest / "trend.csv", index=False)
    print(f"{len(out)} model x cell x rho rows; arms per model: "
          f"{runs.groupby('model').arm.unique().map(sorted).to_dict()}")


if __name__ == "__main__":
    main()
