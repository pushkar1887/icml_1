"""Cross-hardware equivalence (R029, plan.md §20): the same unit files on two executors, compared row by row.

    python scripts/hw_compare.py --run-id R027_S2 --ref data/tmp/R027/slim_<model> [...] \
        --new data/tmp/R029/r029 --out results/v2/tables/S2/R029

Law: a unit's forecast is a function of (code, data, mask, seed); hardware may change it only by floating-point
rounding. So on matched rows the loss moves by a rounding-sized amount, and no H1/H2 cell mean moves by more than the
gate: one tenth of the smallest E1 MDE80 of the S3 grid (D5, 0.7%; §19 2026-12-30) -> 5e-4 relative. A model that
passes may mix executors in S3; one that fails keeps each of its cells on a single executor.

Per row: dev = max over taus |pinball_new - pinball_ref| / the cell's mean reference loss (scale-free, so cells of
different sets compare). Per cell (model, set, task, mask, arm): rel = |sum loss_new - sum loss_ref| / sum loss_ref
over matched rows finite on both. Coverage and the non-finite pattern must agree exactly. Rows of models absent from
``--new`` are ignored (TabPFN-TS stays on Kaggle).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aggregate_v2  # noqa: E402

GATE = 5e-4
TAUS = np.round(np.arange(0.1, 0.91, 0.1), 2)
FC_KEY = ["config_id", "arm", "mask", "entity", "origin", "channel"]
NOW_KEY = ["config_id", "arm", "mask", "entity", "onset", "step"]
CELL = ["model", "dataset", "task", "mask", "arm"]


def now_losses(df: pd.DataFrame) -> np.ndarray:
    """Pinball loss per tau of T-now rows (q: the 9 quantiles; NaN where the model returned none)."""
    q = np.array([np.full(len(TAUS), np.nan) if v is None else np.asarray(v, float) for v in df["q"]])
    e = df["y"].to_numpy(float)[:, None] - q
    return np.maximum(TAUS * e, (TAUS - 1) * e)


def losses(df: pd.DataFrame, task: str) -> pd.DataFrame:
    if task == "tfc":
        out = df.reindex(columns=FC_KEY).copy()  # "channel" exists only where MC / MV rows are present
        out[[f"l{i}" for i in range(len(TAUS))]] = df.filter(like="pl_").to_numpy(float)
    else:
        out = df[NOW_KEY].copy()
        out[[f"l{i}" for i in range(len(TAUS))]] = now_losses(df)
    for c in CELL:
        out[c] = df[c].to_numpy()
    return out


def compare(ref: pd.DataFrame, new: pd.DataFrame, task: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per-model summary, per-cell table) for one task family."""
    key = FC_KEY if task == "tfc" else NOW_KEY
    lc = [f"l{i}" for i in range(len(TAUS))]
    a, b = losses(ref, task), losses(new, task)
    for x in (a, b):  # one key dtype on both sides (ints are int32 on Windows; a NaN column is float)
        for c in key:
            col = x[c].fillna(-1)
            x[c] = col.astype("float64").astype(str) if pd.api.types.is_numeric_dtype(col) else col.astype(str)
    m = a.merge(b[key + lc], on=key, how="outer", suffixes=("_r", "_n"), indicator=True)
    lr, ln = m[[f"{c}_r" for c in lc]].to_numpy(), m[[f"{c}_n" for c in lc]].to_numpy()
    fin_r, fin_n = np.isfinite(lr).all(1), np.isfinite(ln).all(1)
    both = (m["_merge"] == "both").to_numpy()
    m["fin_mismatch"] = both & (fin_r != fin_n)
    m["ok"] = both & fin_r & fin_n
    with np.errstate(all="ignore"):
        m["loss_r"], m["loss_n"] = lr.mean(1), ln.mean(1)  # NaN where a side has no forecast (not compared)
    scale = m.loc[m.ok].groupby(CELL, dropna=False)["loss_r"].transform("mean")
    m["dev"] = np.nan
    m.loc[m.ok, "dev"] = np.abs(ln[m.ok] - lr[m.ok]).max(1) / scale.where(scale > 0)
    cells = (m.loc[m.ok].groupby(CELL, dropna=False)
             .agg(n=("dev", "size"), sum_r=("loss_r", "sum"), sum_n=("loss_n", "sum"), dev_max=("dev", "max"))
             .reset_index())
    cells["rel"] = (cells.sum_n - cells.sum_r).abs() / cells.sum_r.where(cells.sum_r > 0)
    cells["task_family"] = task
    m["model"] = m["model"].fillna(m["config_id"].str.split("|").str[-1])
    summ = m.groupby("model").agg(
        rows_ref=("_merge", lambda s: int((s != "right_only").sum())),
        rows_new=("_merge", lambda s: int((s != "left_only").sum())),
        only_ref=("_merge", lambda s: int((s == "left_only").sum())),
        only_new=("_merge", lambda s: int((s == "right_only").sum())),
        fin_mismatch=("fin_mismatch", "sum"), matched_finite=("ok", "sum"),
        dev_median=("dev", "median"), dev_p99=("dev", lambda s: s.quantile(0.99)), dev_max=("dev", "max")).reset_index()
    cmax = cells.groupby("model")["rel"].max().rename("cell_rel_max")
    summ = summ.merge(cmax, on="model", how="left")
    summ["task_family"] = task
    return summ, cells


def verdict(summ: pd.DataFrame) -> pd.DataFrame:
    g = summ.groupby("model").agg(only_ref=("only_ref", "sum"), only_new=("only_new", "sum"),
                                  fin_mismatch=("fin_mismatch", "sum"), cell_rel_max=("cell_rel_max", "max"),
                                  dev_p99=("dev_p99", "max"), dev_max=("dev_max", "max")).reset_index()
    g["pass"] = (g.only_ref == 0) & (g.only_new == 0) & (g.fin_mismatch == 0) & (g.cell_rel_max.fillna(0) <= GATE)
    return g


def leak_rows(dirs: list[str], run_id: str) -> pd.DataFrame:
    """L22 rows of the new executor (not read by aggregate_v2.load): in-scope deviations must be 0 (TimesFM <= 2e-3)."""
    xs = []
    for f in sorted({p for d in dirs for p in (Path(d) / run_id).glob("*/part-*.parquet")}):
        x = pd.read_parquet(f)
        x = x[x.config_id.astype(str).str.startswith("leak|")]
        if len(x):
            xs.append(x[["model", "config_id", "pass", "arm", "max_dev", "in_scope"]])
    if not xs:
        return pd.DataFrame(columns=["model", "in_scope_rows", "above_tol"])
    x = pd.concat(xs, ignore_index=True)
    x = x[x.in_scope.astype(bool)]
    tol = np.where(x.model.str.startswith("timesfm"), 2e-3, 0.0)
    x["above"] = x.max_dev.to_numpy(float) > tol
    return x.groupby("model").agg(in_scope_rows=("above", "size"), above_tol=("above", "sum")).reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--ref", action="append", required=True, help="reference slim dirs (Kaggle)")
    ap.add_argument("--new", action="append", required=True, help="new executor's slim dirs (lab server)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rf, rn = aggregate_v2.load(a.ref, a.run_id)
    nf, nn = aggregate_v2.load(a.new, a.run_id)
    models = set(nf.get("model", pd.Series(dtype=str))) | set(nn.get("model", pd.Series(dtype=str)))
    summs, cells = [], []
    for task, r, n in (("tfc", rf, nf), ("tnow", rn, nn)):
        if r.empty and n.empty:
            continue
        r = r[r.model.isin(models)] if len(r) else r
        s, c = compare(r, n, task)
        summs.append(s)
        cells.append(c)
    summ, cells = pd.concat(summs, ignore_index=True), pd.concat(cells, ignore_index=True)
    v = verdict(summ).merge(leak_rows(a.new, a.run_id), on="model", how="left")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summ.to_csv(out / "hw_rows.csv", index=False)
    cells.to_csv(out / "hw_cells.csv", index=False)
    v.to_csv(out / "hw_verdict.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(v.to_string(index=False))
    print(f"gate: cell_rel_max <= {GATE}; all rows matched; same non-finite pattern; L22 above_tol = 0")


if __name__ == "__main__":
    main()
