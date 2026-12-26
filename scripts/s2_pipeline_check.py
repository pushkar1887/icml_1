"""Pipeline checks of a V2 run from its slims (scripts/slim_v2.py output): ladder step 1 and the determinism law.

    python scripts/s2_pipeline_check.py --slim <dir with R0xx/ and runner_log.jsonl> [--slim ...] --run-id R024_S2 \
        --units units/v2/R024_S2_*.json --dest results/v2/tables/S2

Writes (all CPU, no series needed):
* ``units_status.csv``: runner units per model and status (R024 prediction 1: every unit ``ok``).
* ``nonfinite.csv``: per task family x dataset x model x arm, rows whose prediction is not finite, split by whether
  the context had at least one recorded point (a non-finite forecast there is a pipeline failure; on an empty
  context it is the declared behaviour, scored by the LOCF fallback).
* ``empty_context.csv``: T-fc share of windows whose B0-mnar context has no recorded point, per dataset x mask x arm.
  With ``--data-dir`` it is exact (raw-finite context points minus the mask's hidden ones = 0); without, it is
  ``n_missing_ctx >= L``, a lower bound on sets with native gaps (D2, D6, D7, ...).
* ``b4_determinism.csv``: B4-full reads the full history, so its forecast cannot depend on the mask (R019): per
  model x dataset, the max |difference| of each loss column across the masks and parts that share a window.
* ``matched_targets.csv``: every contrast compares the same targets. T-fc (kind ``tfc``, not MV): the arms B4-full,
  B0-m0, B0-m0b, B0-offedge, B0-mnar of one dataset x mask x model share their (entity, origin) set, and each arm's set
  is the same for every model. A shared B4-full unit (config id ``...|B4shared|...``, G2 decision 8) instead holds every
  window of the same dataset and model. T-now (``tnow``, ``tnowretro``): the same for full, m0, m0b, mnar on (entity,
  onset, step). ``n_mismatch`` counts targets of the cell's union that the arm (or model) lacks. Expected 0.
* ``leak_check.csv`` (runs with ``leak`` units, law L22): worst deviation per model x dataset x inner task x pass x arm.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _geometry(units_files) -> dict:
    geom = {}
    for f in units_files:
        for u in json.loads(Path(f).read_text(encoding="utf-8")):
            ds = u["config_id"].split("|")[1]
            p = u["payload"]
            if "L" in p:
                geom[ds] = int(p["L"])
    return geom


class _Elig:
    """Raw-finite points in [origin - L, origin) per window, from the processed series (cumulative counts)."""

    def __init__(self, data_dir: str):
        self.data_dir, self.cum = data_dir, {}

    def __call__(self, ds: str, entity: np.ndarray, origin: np.ndarray, L: int) -> np.ndarray:
        base = ds.split("@")[0]
        if base not in self.cum:
            from mnarfm import io
            from mnarfm.data import ensure

            path = Path(self.data_dir) / f"{base}.parquet"
            ensure(path)
            self.cum[base] = [np.r_[0, np.cumsum(np.isfinite(np.asarray(y, float)))] for y in io.load_series(path)]
        cum = self.cum[base]
        return np.array([cum[e][o] - cum[e][max(o - L, 0)] for e, o in zip(entity, origin)])


TFC_MATCHED = ("B4-full", "B0-m0", "B0-m0b", "B0-offedge", "B0-mnar")
TNOW_MATCHED = ("full", "m0", "m0b", "mnar")


def _targets(x: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """The target keys of a slim frame, one row per (dataset, mask, model, arm, target). Shared B4-full rows carry the
    mask label ``B4shared``: their file name is only a placeholder mask."""
    out = x[["config_id", "model", "arm", "mask"] + cols].copy()
    parts = out.config_id.str.split("|")
    out["task"], out["dataset"] = parts.str[0], parts.str[1]
    shared = parts.str[2] == "B4shared"
    out["mask"] = out["mask"].map(lambda m: Path(m).stem).where(~shared, "B4shared")
    return out.drop(columns="config_id").drop_duplicates()


def _matched(x: pd.DataFrame, key: list[str], arms: tuple, family: str) -> list[dict]:
    """Rows of matched_targets.csv for one family (the frame of ``_targets``)."""
    sets = {g: set(map(tuple, d[key].to_numpy().tolist()))
            for g, d in x.groupby(["dataset", "mask", "model", "arm"], sort=True)}
    rows = []

    def row(check, ds, mask, model, arm, ref, have, n_bad=None):
        rows.append({"check": f"{family}_{check}", "dataset": ds, "mask": mask, "model": model, "arm": arm,
                     "n_reference": len(ref), "n_mismatch": len(ref - have) if n_bad is None else n_bad})

    cells, across = {}, {}
    for (ds, mask, model, arm), s in sets.items():
        across.setdefault((ds, mask, arm), {})[model] = s
        if mask != "B4shared" and arm in arms:
            cells.setdefault((ds, mask, model), {})[arm] = s
    for (ds, mask, model), by_arm in cells.items():
        ref = set().union(*by_arm.values())
        for arm, s in by_arm.items():
            row("arms", ds, mask, model, arm, ref, s)
    for (ds, mask, arm), by_model in across.items():
        ref = set().union(*by_model.values())
        for model, s in by_model.items():
            row("models", ds, mask, model, arm, ref, s)
    for (ds, mask, model, arm), s in sets.items():
        if mask == "B4shared":
            ref = set().union(*(v for (d, k, m, _), v in sets.items() if (d, m) == (ds, model) and k != "B4shared"))
            row("b4shared", ds, mask, model, arm, ref, s, n_bad=len(ref ^ s))
    return rows


def _frames(slims, run_id, family):
    for s in slims:
        for f in sorted((Path(s) / run_id).glob(f"slim_{family}_*/part-*.parquet")):
            yield pq.read_table(f).to_pandas()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slim", action="append", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--units", nargs="+", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--data-dir", default=None, help="processed series: exact empty-context counts")
    a = ap.parse_args()
    elig = _Elig(a.data_dir) if a.data_dir else None
    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    L_of = _geometry(a.units)

    logs = [json.loads(line) for s in a.slim for p in Path(s).glob("runner_log*.jsonl")
            for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    st = pd.DataFrame([{"model": r["unit"][0].split("|")[-1], "status": r["status"].split(":")[0],
                        "seconds": r.get("seconds", np.nan)} for r in logs])
    st.groupby(["model", "status"]).agg(units=("seconds", "size"), gpu_s=("seconds", "sum")).reset_index() \
        .to_csv(dest / "units_status.csv", index=False)

    nonfin, empty, b4 = [], [], []
    tfc_keys, tnow_keys, leak = [], [], []
    for x in _frames(a.slim, a.run_id, "tfc"):
        tfc_keys.append(_targets(x, ["entity", "origin"]))
        x["dataset"] = x.config_id.str.split("|").str[1]
        x["task"] = x.config_id.str.split("|").str[0]
        x["tag"] = x["mask"].map(lambda m: Path(m).stem)
        pl = x.filter(like="pl_").to_numpy(float)
        x["finite"] = np.isfinite(pl).all(axis=1)
        L = x.dataset.map(L_of).to_numpy(float)
        if elig is None:
            x["empty_ctx"] = x.n_missing_ctx.to_numpy(float) >= L
        else:
            n_elig = np.concatenate([elig(ds, d.entity.to_numpy(), d.origin.to_numpy(), int(L_of[ds]))
                                     for ds, d in x.groupby("dataset", sort=False)])
            order = np.concatenate([d.index.to_numpy() for _, d in x.groupby("dataset", sort=False)])
            x.loc[order, "n_elig_ctx"] = n_elig
            x["empty_ctx"] = (x.n_elig_ctx - x.n_missing_ctx) <= 0
        x["nonfinite_recorded_ctx"] = ~x.finite & ~x.empty_ctx
        x["nonfinite_empty_ctx"] = ~x.finite & x.empty_ctx
        g = x.groupby(["task", "dataset", "model", "arm"])
        nonfin.append(g[["nonfinite_recorded_ctx", "nonfinite_empty_ctx"]].sum().assign(rows=g.size()))
        e = x[x.task == "tfc"].groupby(["dataset", "tag", "arm"])
        empty.append(pd.DataFrame({"windows": e.size(), "empty": e["empty_ctx"].sum()}))
        full = x[(x.arm == "B4-full") & (x.task == "tfc")]
        if not full.empty:
            b4.append(full[["model", "dataset", "entity", "origin", "tag", "_shard"] + list(full.filter(like="pl_"))
                           + ["signed_err"]])
    tnow = []
    for x in _frames(a.slim, a.run_id, "tnow"):
        # slim_v2 puts every non-tfc task in this family, so L22 (``leak``) rows are taken out first
        is_leak = x.config_id.str.startswith("leak|")
        if is_leak.any():
            leak.append(x[is_leak].copy())
            x = x[~is_leak].copy()
            if x.empty:
                continue
        tnow_keys.append(_targets(x, ["entity", "onset", "step"]))
        x["dataset"] = x.config_id.str.split("|").str[1]
        x["task"] = x.config_id.str.split("|").str[0]
        q = np.stack(x.q.to_numpy()).astype(float)
        x["finite"] = np.isfinite(q).all(axis=1)
        g = x.groupby(["task", "dataset", "model", "arm"])
        tnow.append(pd.DataFrame({"rows": g.size(), "nonfinite": g.size() - g.finite.sum()}))

    # a run may hold one task only (R024b: T-now alone, so the T-fc lists are empty)
    nf = (pd.concat(nonfin).groupby(level=[0, 1, 2, 3]).sum().reset_index() if nonfin else
          pd.DataFrame(columns=["task", "dataset", "model", "arm", "nonfinite_recorded_ctx", "nonfinite_empty_ctx", "rows"]))
    nf.to_csv(dest / "nonfinite_tfc.csv", index=False)
    tn = (pd.concat(tnow).groupby(level=[0, 1, 2, 3]).sum().reset_index() if tnow else
          pd.DataFrame(columns=["task", "dataset", "model", "arm", "rows", "nonfinite"]))
    tn.to_csv(dest / "nonfinite_tnow.csv", index=False)
    em = (pd.concat(empty).groupby(level=[0, 1, 2]).sum().reset_index() if empty else
          pd.DataFrame(columns=["dataset", "tag", "arm", "windows", "empty"]))
    em["share"] = em["empty"] / em["windows"]
    em.to_csv(dest / "empty_context.csv", index=False)
    if tnow:
        print("T-now non-finite:", int(tn.nonfinite.sum()), "of", int(tn.rows.sum()))
    if b4:
        b = pd.concat(b4, ignore_index=True)
        cols = list(b.filter(like="pl_")) + ["signed_err"]
        key = ["model", "dataset", "entity", "origin"]
        spread = b.groupby(key)[cols].agg(lambda s: float(s.max() - s.min()))
        scale = b.groupby(key)["pl_0.50"].mean()  # the window's own loss: a relative spread
        n = b.groupby(key).tag.nunique()
        w = pd.DataFrame({"n_tags": n, "any": spread.max(axis=1) > 0, "abs": spread.max(axis=1),
                          "rel": spread[[c for c in cols if c.startswith("pl_")]].max(axis=1) / scale.abs()})
        w = w[w.n_tags > 1].reset_index()
        out = w.groupby(["model", "dataset"]).agg(windows=("n_tags", "size"), max_tags=("n_tags", "max"),
                                                 share_windows_differing=("any", "mean"), max_abs_diff=("abs", "max"),
                                                 max_rel_diff=("rel", "max"), median_rel_diff=("rel", "median"))
        out = out.reset_index()
        out.to_csv(dest / "b4_determinism.csv", index=False)
    matched = []
    if tfc_keys:
        k = pd.concat(tfc_keys, ignore_index=True).drop_duplicates()
        matched += _matched(k[k.task == "tfc"], ["entity", "origin"], TFC_MATCHED, "tfc")
    if tnow_keys:
        k = pd.concat(tnow_keys, ignore_index=True).drop_duplicates()
        matched += _matched(k[k.task.isin(["tnow", "tnowretro"])], ["entity", "onset", "step"], TNOW_MATCHED, "tnow")
    mt = pd.DataFrame(matched, columns=["check", "dataset", "mask", "model", "arm", "n_reference", "n_mismatch"])
    mt.to_csv(dest / "matched_targets.csv", index=False)
    print("matched targets: failing cells (expected 0):", int((mt.n_mismatch > 0).sum()), "of", len(mt))
    if leak:
        lk = pd.concat(leak, ignore_index=True)
        lk["dataset"] = lk.config_id.str.split("|").str[1]
        for c in ("in_scope", "ok"):
            lk[c] = lk[c].astype(bool)
        lk = lk.groupby(["model", "dataset", "inner_task", "pass", "arm"]).agg(
            max_dev=("max_dev", "max"), ok=("ok", "all"), in_scope=("in_scope", "all")).reset_index()
        lk.to_csv(dest / "leak_check.csv", index=False)
        print("L22 in-scope rows not ok (expected 0):", int((lk.in_scope & ~lk.ok).sum()), "of", int(lk.in_scope.sum()))
    print("units:", st.groupby(["model", "status"]).size().to_dict())
    print("T-fc non-finite on recorded contexts:", int(nf.nonfinite_recorded_ctx.sum()), "of", int(nf.rows.sum()))
    print("cells with > 5% empty contexts:", int((em.share > 0.05).sum()), "of", len(em))
    if b4:
        print(out.groupby("model")[["share_windows_differing", "max_rel_diff"]].max().to_string())


if __name__ == "__main__":
    main()
