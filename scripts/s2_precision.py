"""Gate G2 precision and cost numbers from a pilot run (plan.md §11.1 G2 items 2-3; R009's procedure). CPU only.

    python scripts/s2_precision.py --out-dir <runner out> --run-id R0xx --units <units.json> \
        --agg-dir <aggregate_v2 CSVs> --dest <dir> [--targets-json f] [--caps caps.csv] [--data-dir d]

Writes precision_h1.csv, precision_h2.csv, precision_h3.csv, precision_h1c.csv and cost.csv. The rows are prepared as
in aggregate_v2 (D10 per-series scale, shared B4-full broadcast, calibration-threshold H3 strata, one set per row in
the H1c count).
* MDE80 = 2.8 x se, se = (hi - lo) / 3.92 of aggregate_v2's CI (t-corrected CIs, few units, give a larger se).
  n_needed = n_pilot (se_pilot / se_target)^2, which assumes new windows are as independent as the pilot's.
* ``mde80_cluster`` = 2.8 sqrt(sigma_d^2 (1 + (k - 1) ICC) / n): sigma_d is that of the seed-averaged per-window
  differential, so it already is R009's var_window + var_mask / S.
* --targets-json: {"default": onsets, "<dataset>": onsets}; onsets are pooled over mask seeds, as in the pilot count.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("aggregate_v2", ROOT / "scripts" / "aggregate_v2.py")
agg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(agg)  # also puts src/ on sys.path

from mnarfm import resample, tasks  # noqa: E402

Z_MDE = 2.8                    # 1.96 + 0.84 (§7.3)
SE_MDE = 0.03 / Z_MDE          # MDE80 <= 3%
SE_TOST = 0.02 / (norm.ppf(0.95) + norm.ppf(0.90))  # +-2% TOST, true effect 0, 80% power
TARGET_ONSETS = 5000
TERMS = {"total": ("D", "A", "A"), "amount": ("B", "A", "A"), "structure": ("C", "B", "A"),
         "placement": ("D", "C", "A"), "edge": ("C", "Cp", "A")}  # as agg.h1_table
# Defaults of mnarfm.tasks (tfc_task, tfc_mv_task, tnow_task, tnow_retro_task) when a payload names no arms.
DEFAULT_ARMS = {"tfc": 6, "tfcmc": 6, "tfcmv": 3, "tnow": 1, "tnowmc": 1, "tnowretro": 1}


# --- estimators -------------------------------------------------------------------------------------------------------
def anova(values, groups) -> tuple[float, float]:
    """One-way random-effects ANOVA: (between-group, within-group) variance components, unbalanced groups allowed.
    The between component is not truncated; NaN when there is one group or no replication."""
    x = pd.DataFrame({"v": np.asarray(values, float), "g": pd.factorize(pd.Series(list(groups)))[0]}).dropna()
    g = x.groupby("g").v.agg(["size", "mean"])
    n, a = len(x), len(g)
    if a < 2 or n <= a:
        return np.nan, np.nan
    within = float(((x.v - g["mean"].reindex(x.g).to_numpy()) ** 2).sum() / (n - a))
    between_ms = float((g["size"] * (g["mean"] - x.v.mean()) ** 2).sum() / (a - 1))
    n0 = (n - (g["size"] ** 2).sum() / n) / (a - 1)
    return float((between_ms - within) / n0), within


def icc(values, groups) -> float:
    b, w = anova(values, groups)
    if not np.isfinite(b):
        return np.nan
    b = max(b, 0.0)
    return b / (b + w) if b + w > 0 else 0.0


def mask_share(values, windows) -> tuple[float, float, float]:
    """(var_window, var_mask, share of one seed's variance due to the mask draw) from per window x seed values."""
    b, w = anova(values, windows)
    if not np.isfinite(b):
        return np.nan, np.nan, np.nan
    b = max(b, 0.0)
    return b, w, (w / (b + w) if b + w > 0 else np.nan)


def n_needed(n_pilot, lo, hi, se_target) -> float:
    se = (hi - lo) / 3.92
    n = n_pilot * (se / se_target) ** 2
    return float(np.ceil(n - 1e-9)) if np.isfinite(n) else np.nan


def h1c_cells(rho: float = 0.3, z: float = 1.96) -> int:
    """Smallest k whose Fisher-z 95% CI at rho = 0 lies inside [-rho, rho]."""
    return int(np.ceil((z / np.arctanh(rho)) ** 2 + 3))


def reachable(n, cap):
    return bool(n <= cap) if np.isfinite(n) and np.isfinite(cap) else np.nan


def cluster_mde(d: np.ndarray, entity: np.ndarray) -> tuple[float, float, float]:
    """(sigma_d, entity ICC, cluster-formula MDE80) of per-window differentials."""
    n = d.size
    sd = float(np.std(d, ddof=1)) if n > 1 else np.nan
    rho = icc(d, entity)
    k = n / np.unique(entity).size
    deff = 1.0 if k <= 1 else 1 + (k - 1) * rho
    return sd, rho, float(Z_MDE * sd * np.sqrt(deff / n))


# --- loading ------------------------------------------------------------------------------------------------------------
def read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def load_pilot(out_dirs, run_id, units, data_dir, datasets=None):
    """The rows aggregate_v2.main scores: complete cohorts, common targets, R14 subgroups (``datasets``: those only)."""
    expected = []
    geom, taus = agg.unit_metadata(units, run_id, expected=expected, datasets=datasets)
    taus = taus or (np.arange(1, 10) / 10).tolist()
    fc, now = agg.load(out_dirs, run_id, datasets)
    fc = agg.normalise_d10(fc, data_dir)
    if not now.empty:
        now = now.assign(finite=np.isfinite(np.stack(now.q.to_numpy()).astype(float)).all(axis=1)
                         & np.isfinite(now.y.to_numpy(float))).drop(columns=["q"])
    if expected:
        receipt = agg.cohort_receipt(fc, now, expected)
        fc, now = agg.complete_cohort(fc, receipt), agg.complete_cohort(now, receipt)
    fc = agg.broadcast_shared_b4(fc)
    fc = agg.add_subgroups(agg.common_predictions(fc, "tfc"), data_dir, geom, "origin")
    now = agg.add_subgroups(agg.common_predictions(now, "tnow"), data_dir, geom, "onset")
    return fc, now, geom, taus


def names_for(ds: str, data_dir: str):
    """Entity names, read only where the resampling rule needs them (recording groups, stratified moving blocks)."""
    base = ds.split(":")[0].split("@")[0]
    base = resample.ALIASES.get(base, base)
    return agg._series(data_dir, ds)[1] if base in resample.GROUP or base in resample.MBB_STRATA else None


# --- H1 -------------------------------------------------------------------------------------------------------------------
def precision_h1(fc, h1, geom, taus, data_dir, caps) -> pd.DataFrame:
    rows = []
    if fc.empty:
        return pd.DataFrame(rows)
    u = fc[~fc.arm.str.startswith("MV-")]
    u = u[~u.arm.str.contains("+", regex=False) | u.arm.str.endswith("+rec")]
    u = u.assign(arm=u.arm.str.removesuffix("+rec"))
    cols = [f"pl_{t:.2f}" for t in taus]
    arms = agg.H1_ARMS
    decomposition = {arms[a] for a in "ABCD"}
    for (ds, tag, model, task), sub in u.groupby(["dataset", "tag", "model", "task"]):
        W = agg._wide(sub, taus)
        shared = W.dropna(subset=list(decomposition)) if decomposition <= set(W.columns) else W
        # boolean mask, not DataFrame.query: with numexpr installed (Kaggle) query("arm != @arms['A']") raises
        # "data type must provide an itemsize" on the string column; without it (laptop) it silently works.
        P = (sub.assign(loss=sub[cols].sum(axis=1, min_count=len(cols))).loc[lambda s: s.arm != arms["A"]]
             .pivot_table(index=["mask", "entity", "origin"], columns="arm", values="loss", aggfunc="mean"))
        if arms["A"] in W:
            P[arms["A"]] = W[arms["A"]].reindex(P.index.droplevel("mask")).to_numpy()
        L, H = geom.get(ds, (512, 24))
        for term, (x, y, z) in TERMS.items():
            x, y, z = arms[x], arms[y], arms[z]
            if not {x, y, z} <= set(W.columns) or not {x, y} <= set(P.columns):
                continue
            w = shared[list({x, y, z})].dropna()
            if w.empty:
                continue
            den = w[z].mean()
            d = ((w[x] - w[y]) / den).to_numpy()
            ent = w.index.get_level_values("entity").to_numpy()
            org = w.index.get_level_values("origin").to_numpy()
            per = ((P[x] - P[y]) / den).dropna()
            per = per[per.index.droplevel("mask").isin(w.index)]
            seeds = per.index.get_level_values("mask").nunique()
            var_w, var_m, share = (mask_share(per, per.index.droplevel("mask")) if seeds > 1
                                   else (np.nan, np.nan, np.nan))
            sd, rho, mde_cluster = cluster_mde(d, ent)
            G = agg.cells_for(ds, ent, org, names_for(ds, data_dir), L, H).units
            match = (h1[(h1.dataset == ds) & (h1.tag == tag) & (h1.model == model) & (h1.task == task)
                        & (h1.term == term)] if not h1.empty else h1)
            lo, hi, est = (match[k].iloc[0] if len(match) else np.nan for k in ("lo", "hi", "est"))
            mde_boot = Z_MDE * (hi - lo) / 3.92
            n3, ntost = n_needed(len(w), lo, hi, SE_MDE), n_needed(len(w), lo, hi, SE_TOST)
            cap = caps.get(ds, np.nan)
            rows.append({"dataset": ds, "tag": tag, "model": model, "task": task, "term": term, "n_windows": len(w),
                         "n_seeds": seeds, "G": G, "est": est, "sigma_d": sd, "icc": rho, "var_window": var_w,
                         "var_mask": var_m, "mask_share": share, "mde80_boot": mde_boot,
                         "mde80_cluster": mde_cluster, "mde_ratio": mde_cluster / mde_boot if mde_boot > 0 else np.nan,
                         "n_needed_mde3": n3, "n_needed_tost2": ntost, "cap": cap,
                         "reachable_mde3": reachable(n3, cap), "reachable_tost2": reachable(ntost, cap)})
    return pd.DataFrame(rows)


# --- H2 -------------------------------------------------------------------------------------------------------------------
def precision_h2(now, h2, targets) -> pd.DataFrame:
    rows = []
    if h2.empty or now.empty:
        return pd.DataFrame(rows)
    h2 = h2[(h2.reference_kind == "M0") & h2.measure.isin(["delta_z", "U", "L"])]
    onsets = (now[now.finite].drop_duplicates(["dataset", "tag", "model", "task", "arm", "mask", "entity", "onset"])
              .groupby(["dataset", "tag", "model", "task", "arm"]).size())
    for r in h2.itertuples(index=False):
        n = onsets.get((r.dataset, r.tag, r.model, r.task, r.arm), 0)
        target = targets.get(r.dataset, targets.get("default", TARGET_ONSETS))
        mde = Z_MDE * (r.hi - r.lo) / 3.92
        rows.append({"dataset": r.dataset, "tag": r.tag, "model": r.model, "task": r.task, "arm": r.arm,
                     "measure": r.measure, "n_onsets": int(n), "n_points": r.n_points, "est": r.est, "mde80": mde,
                     "target_onsets": target, "mde80_target": mde * np.sqrt(n / target) if n else np.nan})
    return pd.DataFrame(rows)


# --- H3 -------------------------------------------------------------------------------------------------------------------
def precision_h3(fc, h3, caps) -> pd.DataFrame:
    rows = []
    if h3.empty or fc.empty:
        return pd.DataFrame(rows)
    u = fc[fc.arm.str.removesuffix("+rec").isin(["B0-mnar", "MV-mnar"])]
    if "channel" in u:
        u = u.assign(entity=u["channel"].fillna(u.entity))
    windows = (u.drop_duplicates(["dataset", "tag", "model", "task", "entity", "origin"])
               .groupby(["dataset", "tag", "model", "task"]).size())
    for r in h3.itertuples(index=False):
        n = windows.get((r.dataset, r.tag, r.model, r.task), np.nan)
        independent = getattr(r, "n_independent_events", np.nan)
        events = independent if np.isfinite(independent) else r.n_events
        need = float(np.ceil(n * 20 / events)) if events > 0 and np.isfinite(n) else np.inf if events == 0 else np.nan
        cap = caps.get(r.dataset, np.nan)
        rows.append({"dataset": r.dataset, "tag": r.tag, "model": r.model, "task": r.task, "tail": r.tail,
                     "reference": r.reference, "n_events": r.n_events, "n_independent_events": independent,
                     "n_windows": n, "windows_needed_20": need, "cap": cap,
                     "reachable": bool(need <= cap) if np.isfinite(cap) and not np.isnan(need) else np.nan,
                     "bounded_tail": getattr(r, "bounded_tail", np.nan)})
    return pd.DataFrame(rows)


# --- H1c ------------------------------------------------------------------------------------------------------------------
def precision_h1c(h1, h2) -> pd.DataFrame:
    """Model x set cells with both a T-now distortion and D - C, per mechanism tag. Sets as in the pooled table
    (``agg.pool_sets``: no subgroups, no D10, D8 once through ETTm1)."""
    need, rows = h1c_cells(), []
    if not h1.empty and not h2.empty:
        keys = ["dataset", "tag", "model"]
        a = agg.pool_sets(h1[(h1.term == "placement") & h1.est.notna()])[keys]
        b = agg.pool_sets(h2[h2.measure.isin(["delta_z", "U", "L"]) & (h2.reference_kind == "M0") & h2.est.notna()])[keys]
        both = a.merge(b, on=keys).drop_duplicates()
        rows = [{"tag": tag, "cells_pilot": len(s), "cells_needed": need, "enough": len(s) >= need}
                for tag, s in both.groupby("tag")]
    return pd.DataFrame(rows or [{"tag": "none", "cells_pilot": 0, "cells_needed": need, "enough": False}])


# --- cost -----------------------------------------------------------------------------------------------------------------
def unit_passes(unit: dict) -> int:
    """Window-arm forward passes of one unit. A leakage-check unit (``leak``) runs its ``inner_task`` three times."""
    kind, p = unit["config_id"].split("|")[0], unit["payload"]
    repeats = 1
    if kind == "leak":
        kind, repeats = p["inner_task"].replace("_", ""), 3
    spec = p["windows"] if "windows" in p else p["onsets"]
    if isinstance(spec, dict) and not Path(spec["ref"]).exists():
        spec = {**spec, "ref": str(ROOT / spec["ref"])}
    n_arms = 1 if kind == "tnowretro" else len(p["arms"]) if "arms" in p else DEFAULT_ARMS[kind]
    return len(tasks.resolve_items(spec, "items")) * n_arms * repeats


def cost_table(out_dirs, run_id, unit_files, datasets=None) -> pd.DataFrame:
    """GPU seconds per 1,000 window-arms. ``gpu_seconds`` is everything logged (failures and duplicates included);
    the rate uses successful attempts only."""
    units = {}
    for f in unit_files:
        for unit in json.loads(Path(f).read_text(encoding="utf-8")):
            if unit["run_id"] == run_id and (not datasets or unit["config_id"].split("|")[1] in datasets):
                units[unit["config_id"], unit["shard_id"]] = unit
    logs = set()
    for d in out_dirs:  # from the part's root: a slim part keeps runner_log.jsonl beside <run_id>/, not inside it
        logs |= {p.resolve() for p in Path(d).rglob("runner_log.jsonl")}  # (R024: every unit read as not run);
        # other runs' logs in the same folder are dropped below, their units are not in ``units``
    lines, unknown = [], 0
    for log in sorted(logs):
        for text in log.read_text(encoding="utf-8").splitlines():
            if not text.strip():
                continue
            rec = json.loads(text)
            key = tuple(rec["unit"])
            if key not in units:
                unknown += 1
                continue
            lines.append({"key": key, "ok": rec["status"] == "ok", "seconds": rec["seconds"]})
    if unknown:
        print(f"cost: {unknown} log lines name units absent from --units (ignored)", file=sys.stderr)
    log = pd.DataFrame(lines, columns=["key", "ok", "seconds"])
    ok_keys, seen = set(log[log.ok.astype(bool)].key), set(log.key)
    groups = {}
    for key, unit in units.items():
        kind, ds, _, model = key[0].split("|", 3)
        groups.setdefault((model, ds, kind), []).append(key)
    rows = []
    for (model, ds, kind), keys in sorted(groups.items()):
        passes = {k: unit_passes(units[k]) for k in keys}
        s = log[log.key.isin(keys)]
        good = s[s.ok.astype(bool)]
        n_ok = sum(passes[k] for k in good.key)
        rows.append({"model": model, "dataset": ds, "kind": kind, "units": len(keys), "units_run": len(seen & set(keys)),
                     "units_failed": len((seen - ok_keys) & set(keys)), "window_arms": sum(passes.values()),
                     "window_arms_ok": n_ok, "gpu_seconds": float(s.seconds.sum()),
                     "s_per_1000": float(good.seconds.sum() / n_ok * 1000) if n_ok else np.nan})
    return pd.DataFrame(rows)


# --- main -----------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", action="extend", nargs="+", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--units", action="extend", nargs="+", required=True)
    ap.add_argument("--agg-dir", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--targets-json")
    ap.add_argument("--caps", help="CSV dataset,cap: eligible windows per set")
    ap.add_argument("--data-dir", default="data/processed/v2")
    ap.add_argument("--dataset", action="append", default=None,
                    help="only these sets (repeat); precision_h1c needs every set, so it is skipped here")
    a = ap.parse_args()
    targets = json.loads(Path(a.targets_json).read_text(encoding="utf-8")) if a.targets_json else {}
    caps = dict(pd.read_csv(a.caps)[["dataset", "cap"]].itertuples(index=False)) if a.caps else {}
    h1, h2, h3 = (read_csv(Path(a.agg_dir) / f"{k}.csv") for k in ("h1", "h2", "h3"))
    fc, now, geom, taus = load_pilot(a.out_dir, a.run_id, a.units, a.data_dir, a.dataset)
    tables = {"precision_h1": precision_h1(fc, h1, geom, taus, a.data_dir, caps),
              "precision_h2": precision_h2(now, h2, targets), "precision_h3": precision_h3(fc, h3, caps),
              "cost": cost_table(a.out_dir, a.run_id, a.units, a.dataset)}
    if not a.dataset:
        tables["precision_h1c"] = precision_h1c(h1, h2)
    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    for k, v in tables.items():
        v.to_csv(dest / f"{k}.csv", index=False)
        print(f"{k}: {len(v)} rows -> {dest / (k + '.csv')}")


if __name__ == "__main__":
    main()
