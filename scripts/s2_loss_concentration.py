"""Where a set's H1 placement precision comes from, and what a scale-free estimand would give (G2 decision 2; Pushkar,
2026-12-27: "complete D1 loss-concentration and precision investigation first"). CPU, slims only (no series).

    python scripts/s2_loss_concentration.py --slim data/tmp/R024_d1 --dataset d01_camelsh --L 512 --H 24 \
        --dest results/v2/tables/S2/R027/d1_loss

Rows: R024's primary T-fc cells of one set (M2a / M2b at b = 1, m = 30%, seeds 0-2; arms A = B4-full, C = B0-m0b,
D = B0-mnar; C and D averaged over seeds per window as in ``aggregate_v2._wide``). Per cell (tag x model):
* concentration of the summed loss: Gini of the per-window A loss, the share of sum(A) in the top 1 / 5 / 10% of windows,
  the share of sum|D - C| in the top 1 / 5 / 10%, and the Spearman correlation of A with the window's target scale
  (``sum_abs_y``);
* influence: the placement estimate without the 1% and 5% of windows with the largest |D - C|;
* the placement contrast under five estimands, each with the set's bootstrap (``resample.Cells``, B = 2000) and
  MDE80 = 2.8 x (95% CI width / 3.92):
  E1 sum(D - C) / sum(A)                    the current estimand (aggregate WQL weighting: big windows weigh more)
  E2 mean((D - C) / A)                      every window weighs the same (its own complete-context loss as scale)
  E3 sum((D - C)/y) / sum(A/y), y = sum|y|  per-window WQL weighting (the target's own magnitude as scale)
  E4 sum((D - C)/s_e) / sum(A/s_e)          every entity weighs the same (s_e: the entity's mean A loss in the cell)
  E5 exp(mean(log(D / C))) - 1              geometric-mean ratio of the placement arms (scale-free, robust to tails)
Writes ``cells.csv`` (one row per cell) and ``summary.csv`` (medians over cells), and prints the summary.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import aggregate_v2 as agg  # noqa: E402

ARMS = {"B4-full": "A", "B0-m0b": "C", "B0-mnar": "D"}
PRIMARY = re.compile(r"^(M2a-(up|down|polar|balanced)|M2b-(up|down|two-sided))_b1_m30$")


def load(slims: list[str], dataset: str) -> pd.DataFrame:
    files = sorted({f for s in slims for f in Path(s).rglob(f"slim_tfc_{dataset.replace('@', '-')}*/part-*.parquet")}
                   | {f for s in slims for f in Path(s).rglob(f"slim_tfc_{dataset}/part-*.parquet")})
    if not files:
        raise SystemExit(f"no slim_tfc_{dataset} parts under {slims}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df = df[df.config_id.str.startswith("tfc|") & (df.config_id.str.split("|").str[1] == dataset) & df.arm.isin(ARMS)]
    df = df.assign(tag=df["mask"].map(lambda m: re.sub(r"_s\d+$", "", Path(m).stem)))
    df = df[df.tag.map(lambda t: bool(PRIMARY.match(t)))]
    pl = [c for c in df if c.startswith("pl_")]
    return df.assign(loss=df[pl].sum(axis=1, min_count=len(pl)))


def wide(sub: pd.DataFrame) -> pd.DataFrame:
    """Window x arm losses (C, D averaged over seeds; A from its own rows) with the window's target scale."""
    w = sub.pivot_table(index=["entity", "origin"], columns="arm", values="loss", aggfunc="mean").rename(columns=ARMS)
    y = sub.groupby(["entity", "origin"])["sum_abs_y"].first()
    return w.join(y).dropna(subset=["A", "C", "D"])


def top_share(x: np.ndarray, q: float) -> float:
    x = np.sort(np.abs(x))[::-1]
    k = max(1, int(np.ceil(q * x.size)))
    return float(x[:k].sum() / x.sum()) if x.sum() > 0 else np.nan


def gini(x: np.ndarray) -> float:
    x = np.sort(np.abs(x))
    n = x.size
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum())) if x.sum() > 0 else np.nan


def mde(lo, hi) -> float:
    return float(2.8 * (hi - lo) / 3.92) if np.isfinite(lo) and np.isfinite(hi) else np.nan


def cell_row(w: pd.DataFrame, cells, rng) -> dict:
    A, C, D, y = (w[k].to_numpy(float) for k in ("A", "C", "D", "sum_abs_y"))
    diff = D - C
    ent = w.index.get_level_values(0).to_numpy()
    row = {"n_windows": len(w), "gini_A": gini(A), **{f"top{int(q * 100)}_A": top_share(A, q) for q in (0.01, 0.05, 0.1)},
           **{f"top{int(q * 100)}_absdiff": top_share(diff, q) for q in (0.01, 0.05, 0.1)},
           "spearman_A_scale": float(spearmanr(A, y).correlation)}
    order = np.argsort(-np.abs(diff))
    for q in (0.01, 0.05):
        keep = np.ones(len(w), bool)
        keep[order[: max(1, int(np.ceil(q * len(w))))]] = False
        row[f"E1_without_top{int(q * 100)}"] = float(diff[keep].sum() / A[keep].sum())
    s_e = pd.Series(A).groupby(ent).transform("mean").to_numpy()
    ok_y = y > 0
    estimands = {
        "E1": (diff, A, None),
        "E2": (diff / A, np.ones_like(A), A > 0),
        "E3": (diff / np.where(ok_y, y, 1), A / np.where(ok_y, y, 1), ok_y),
        "E4": (diff / s_e, A / s_e, None),
        "E5": (np.log(D / C), np.ones_like(A), (D > 0) & (C > 0)),
    }
    for name, (num, den, m) in estimands.items():
        sel = np.ones(len(w), bool) if m is None else m
        c = agg.cells_for(cells["ds"], ent[sel], w.index.get_level_values(1).to_numpy()[sel], cells["names"],
                          cells["L"], cells["H"])
        est, lo, hi, _, _ = agg.ratio_stats(c, num[sel], den[sel], rng)
        if name == "E5":  # mean log ratio -> relative change of the geometric mean
            est, lo, hi = np.expm1(est), np.expm1(lo), np.expm1(hi)
        row.update({f"{name}_est": est, f"{name}_lo": lo, f"{name}_hi": hi, f"{name}_mde80": mde(lo, hi)})
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slim", action="append", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--L", type=int, required=True)
    ap.add_argument("--H", type=int, required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    meta = json.loads((ROOT / "data" / "processed" / "v2" / f"{a.dataset.split('@')[0]}.json").read_text(encoding="utf-8"))
    names = meta.get("entities") or meta.get("entity_names")
    cells = {"ds": a.dataset, "names": names, "L": a.L, "H": a.H}
    df = load(a.slim, a.dataset)
    rng = np.random.default_rng(a.seed)
    rows = []
    for (tag, model), sub in df.groupby(["tag", "model"]):
        w = wide(sub)
        if len(w) < 20:
            continue
        rows.append({"dataset": a.dataset, "tag": tag, "model": model, **cell_row(w, cells, rng)})
    out = pd.DataFrame(rows)
    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest / "cells.csv", index=False)
    summ = out.drop(columns=["tag", "model"]).groupby("dataset").median(numeric_only=True).T
    summ.to_csv(dest / "summary.csv")
    print(f"{a.dataset}: {len(out)} cells")
    print(summ.round(4).to_string())


if __name__ == "__main__":
    main()
