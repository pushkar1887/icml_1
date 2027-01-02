"""V2 aggregation: runner outputs -> the v3.1 hypothesis tables (plan.md §2.3-§2.4, §7.1-§7.3; V2 S0 2026-12-14).

    python scripts/aggregate_v2.py --out-dir <runner out> --run-id R0xx --units <runner units.json> --dest results/v2/tables/R0xx

V1's ``aggregate.py`` (kept for the V1 record) keys comparators on the mask name before the first "_" and knows only
V1's arms. Here every mask is described by its json (mechanism, direction / side, b, m, durations, calibration), so
``M2b-down``, ``M2b-two-sided``, ``M0c-chain``, b-sweeps and prospective masks are first-class.

Tables (one CSV each; every CI is a bootstrap over the dataset's resampling unit, ``resample.Cells``, B = 2000; Holm
across models within a family = dataset × mechanism tag × arm contrast; a CI covering 0 is "not resolved"):
* ``h1``     T-fc four-arm decomposition on identical windows, base A = B4-full: total (D−A)/A, amount (B−A)/A,
             structure (C−B)/A, placement (D−C)/A, edge (C−C′)/A, and V1's (D−B)/B; placement TOST at ±2% (90% CI);
             under M0b the placement row is the placebo.
* ``h3``     hidden-tail contrast per direction: relative increase of the 0.9 pinball (up; 0.1 for down; both for
             polar) on upper (lower) windows vs ordinary windows, D vs B (primary) and D vs C; window-level exclusive
             strata (H3 option (b), §19 2026-12-27): upper / lower = the window's max / min minus its own context's
             recorded median, over the context's IQR, beyond the 95th / 5th percentile of the same statistic over
             calibration windows; a property of the window alone, free of level and scale drift (``tail_strata``);
             event counts.
* ``h12``    MC: G = (L_A − L_B)|MNAR − (L_A − L_B)|M0 with A = target alone, B = + informative channels, relative to
             L_A|MNAR; direct comparisons B vs shuffled / shifted / irrelevant (each: L_control − L_B over L_B);
             the M4b and M4 conditions vs B.
* ``mv``     MV: per channel (MV-mnar − MV-m0)/MV-m0, joint vs channel-independent.
* ``tnow``   per mask × model × arm: points, mean signed error in entity-σ units (z), 80% coverage, exceedance shares.
* ``h2``     T-now vs M0 at the same rate: Δ signed z error (H2a); excess exceedance U and L (H2b); polar: the mean
             squared standardised error ratio.
* ``h2c``    the dose curve: per dataset × direction × m × model, the measure over b and Spearman ρ with and without
             b = 0; monotonicity violations listed.
* ``h4d``    fixed target, different histories: per gap point, CRPS on the grid under the full / m0 / m0b / mnar
             contexts; (mnar − m0b)/m0b and (m0b − m0)/m0 with CIs, by target type.
* ``cohort``   model shards observed vs declared in --units; supply the complete matching manifests for primary inference.
* ``failures`` non-finite forecasts per dataset × mask × model × task; ``fallback_coverage`` reports
             which predictions can be replaced by matching LOCF results for the secondary analysis.
* ``pooled``  random-effects (DerSimonian–Laird) estimate of h1 placement and h2 ΔU / ΔL per tier, with a 95%
             prediction interval. One row per set (``pool_sets``): no R14 subgroups, no D10 family, D8 once through
             its primary view ETTm1 (ETTh1 is reported only).

The full-context arm A = B4-full does not depend on the mask: ``B4shared`` units compute it once per window and
``broadcast_shared_b4`` copies those rows into every mask tag. D10-family T-fc losses are divided per series by the
calibration-period mean absolute one-step change (MASE scale) before any sum (``normalise_d10``); T-now tables are
already in entity-σ units.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mnarfm import io, resample, stats  # noqa: E402

_v2_spec = importlib.util.spec_from_file_location("make_v2_configs", ROOT / "scripts" / "make_v2_configs.py")
_v2 = importlib.util.module_from_spec(_v2_spec)
_v2_spec.loader.exec_module(_v2)
HOLDOUTS = _v2.HOLDOUTS  # fresh / holdout file -> parent dataset

B_BOOT = 2000
TIER_R = {"d01_camelsh", "d02_aqs", "d03_coops", "d04_wind", "d05_penmanshiel", "d06_sepsis", "d07_cgm",
          "d02_aqs_holdout", "d03_coops_holdout", "d04_wind_holdout"}
H1_ARMS = {"A": "B4-full", "B": "B0-m0", "C": "B0-m0b", "Cp": "B0-offedge", "D": "B0-mnar"}
BOUNDED_TAILS = {"d02_aqs": {"lower"}, "d04_wind": {"lower"}, "d07_cgm": {"upper", "lower"}}
COHORT_KEYS = ["dataset", "task", "mask", "arm", "model"]
FORECAST_KINDS = ("tfc", "tfcmc", "tfcmv", "tnow", "tnowmc", "tnowretro")  # other kinds (leak checks) are not scored
LEAK_ONLY = ("inner_task", "pass", "n_rows", "max_dev", "in_scope", "ok")  # columns only L22 rows fill
PRIMARY_VIEW = {"d08_ett": "ETTm1"}  # the view that stands for its dataset in pooled tables and the H1c count


# --- mask descriptions -----------------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def mask_info(mask_path: str) -> dict:
    """Mechanism parameters from the mask's json (git); the tag drops only the seed."""
    p = Path(mask_path)
    stem = p.stem
    tag = re.sub(r"_s\d+$", "", stem)
    try:
        meta = io.load_mask_meta(p)
    except FileNotFoundError:
        meta = {}
    name = stem.split("_")[0]
    family, _, suffix = name.partition("-")
    mech = meta.get("mechanism", name if name == "M0c-chain" else family)
    direction = meta.get("direction") or meta.get("side") or (suffix if family in ("M1", "M2a", "M2b") else "")
    if not direction and family in ("M1", "M2a", "M2b"):
        direction = "up"
    b = meta.get("b", {"M2a": 1.5, "M2b": 1.5}.get(mech, np.nan))
    return {"tag": tag, "mechanism": mech, "direction": direction, "b": float(b) if b not in ("", None) else np.nan,
            "m": float(meta.get("m", np.nan)), "seed": meta.get("seed"), "dur": meta.get("dur", "geometric"),
            "mean_dur": meta.get("mean_dur", 24), "calib": meta.get("calib", "retro"), "link": meta.get("link", "logistic"),
            "entity_std": meta.get("entity_std"), "dataset": meta.get("dataset", p.parent.name)}


def direction_family(info: dict) -> str:
    """up / down / two-tail: the H2/H3 verdict a mask belongs to (polar, balanced, two-sided = two-tail)."""
    d = info["direction"]
    return "up" if d == "up" else "down" if d == "down" else "two-tail" if d in ("polar", "balanced", "two-sided") else "none"


# --- bootstrap helpers ---------------------------------------------------------------------------------------------
def cells_for(ds: str, entity, time, names, L: int, H: int) -> resample.Cells:
    return resample.Cells(ds, np.asarray(entity), np.asarray(time, float), names, L, H)


def ratio_stats(cells, num, den, rng, level=0.95):
    """est = Σnum / Σden with a bootstrap CI and p-value (paired over the same draw)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if den.sum() == 0:
        return np.nan, np.nan, np.nan, np.nan, None
    est = num.sum() / den.sum()
    d = cells.draw(B_BOOT, rng)
    with np.errstate(divide="ignore", invalid="ignore"):
        boots = cells.apply(d, num) / cells.apply(d, den)
    lo, hi, p = resample.ci_p(est, boots, level, units=cells.small_sample_units)
    return float(est), lo, hi, p, boots


def tost(boots, margin=0.02, est=None, units=None) -> bool:
    """Two one-sided tests at α = 0.05 ⇔ the 90% interval lies inside (−margin, margin). With few independent units
    (``units``, ``Cells.small_sample_units``) the 90% interval is the t-corrected one, as in ``resample.ci_p``: a
    too-narrow interval would claim equivalence too easily (S1, R020)."""
    if boots is None or not np.isfinite(boots).any():
        return False
    if units is not None and est is not None and np.isfinite(est):
        lo, hi, _ = resample.ci_p(est, boots, 0.90, units=units)
        return bool(stats.tost_equivalent(lo, hi, margin))
    lo, hi = np.nanquantile(boots, [0.05, 0.95])
    return bool(stats.tost_equivalent(lo, hi, margin))


def add_holm(df: pd.DataFrame, pcol: str, family: list[str], out: str) -> pd.DataFrame:
    if df.empty or pcol not in df:
        return df
    df[out] = np.nan
    for _, idx in df.groupby(family).groups.items():
        p = df.loc[idx, pcol].to_numpy(float)
        ok = np.isfinite(p)
        if ok.any():
            adj = np.full(p.size, np.nan)
            adj[ok] = stats.holm(p[ok])
            df.loc[idx, out] = adj
    return df


def verdict(lo, hi):
    mde = (1.96 + 0.84) * (hi - lo) / 3.92
    return ("gap>0" if lo > 0 else "gap<0" if hi < 0 else "not resolved"), mde


# --- loading -------------------------------------------------------------------------------------------------------
def _dataset_of(f) -> str:
    """The dataset of a part file from its first config_id (one column, one row group read)."""
    import pyarrow.parquet as pq

    t = pq.ParquetFile(f)
    if t.metadata.num_rows == 0:
        return ""
    return str(t.read_row_group(0, columns=["config_id"]).column(0)[0]).split("|")[1]


def load(out_dirs, run_id, datasets=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(T-fc rows without quantile grids, T-now rows with them). ``datasets`` keeps only those sets' files: a part file
    holds one dataset (runner output and slims alike), so a run that does not fit in memory is aggregated per set."""
    fc, now = [], []
    for f in sorted({file.resolve() for path in out_dirs for file in (Path(path) / run_id).glob("*/part-*.parquet")}):
        if datasets and _dataset_of(f) not in datasets:
            continue
        x = pd.read_parquet(f)
        if x.empty:
            continue
        # kind per row, not from the first row: a slim holds every task of a family and set, and the L22 rows
        # ("leak|...", not scored) sort first, so a first-row test dropped all T-now rows of R027's slims
        kind = x.config_id.astype(str).str.split("|").str[0]
        x = x.loc[kind.isin(FORECAST_KINDS)]
        if x.empty:
            continue
        x = x.drop(columns=[c for c in LEAK_ONLY if c in x and x[c].isna().all()])
        if "_shard" not in x:  # slim files (scripts/slim_v2.py) carry each row's shard
            x = x.assign(_shard=int(f.stem.removeprefix("part-")))
        is_fc = kind.loc[x.index].str.startswith("tfc")
        if is_fc.any():
            fc.append(x.loc[is_fc].drop(columns=[c for c in ("q",) if c in x]))
        if (~is_fc).any():
            now.append(x.loc[~is_fc])
    if not fc and not now:
        raise ValueError(f"No forecast or gap predictions found for {run_id} in {out_dirs}")
    cat = lambda xs: pd.concat(xs, ignore_index=True) if xs else pd.DataFrame()  # noqa: E731
    fc, now = cat(fc), cat(now)
    for df in (fc, now):
        if not df.empty:
            df["dataset"] = df.config_id.str.split("|").str[1]
            df["task"] = df.config_id.str.split("|").str[0]
            if "arm" not in df:
                df["arm"] = "mnar"
            df["tag"] = df["mask"].map(lambda m: mask_info(m)["tag"])
    return fc, now


def common_predictions(df: pd.DataFrame, task: str) -> pd.DataFrame:
    """Keep targets completed by the cohort available in each task, dataset, mask and arm.

    Arm-specific cohorts accommodate model and channel eligibility. An absent model in an entire cell
    cannot be inferred from runner output and remains unresolved in the hypothesis rollup.
    """
    if df.empty:
        return df
    group = ["dataset", "task", "mask", "arm"]
    if task == "tfc":
        finite = np.isfinite(df.filter(like="pl_").to_numpy()).all(axis=1)
        coords = ["entity", "origin"]
        if "channel" in df:
            coords += ["channel"]
    else:
        finite = df["finite"]
        coords = ["entity", "onset", "step"]
    n_models = df.groupby(group, dropna=False)["model"].transform("nunique")
    ok = df["model"].where(finite)
    n_ok = df.assign(_ok_model=ok).groupby(group + coords, dropna=False)["_ok_model"].transform("nunique")
    return df.loc[finite & (n_ok == n_models)]


@lru_cache(maxsize=4)
def _series(data_dir: str, ds: str):
    base = ds.split(":")[0].split("@")[0]  # subgroup labels ("d10_finance:exchange") and views read their file
    p = Path(data_dir) / f"{base}.parquet"
    from mnarfm.data import ensure

    ensure(p)
    meta = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
    return io.load_series(p), meta.get("entities") or meta.get("entity_names")


# --- shared full-context arm -----------------------------------------------------------------------------------------
def broadcast_shared_b4(fc: pd.DataFrame) -> pd.DataFrame:
    """Copy the rows of ``tfc|<dataset>|B4shared|<model>`` units into every mask tag with plain T-fc rows of that
    dataset and model, under the tag's lowest-seed mask (so a tag's seed count is unchanged), and drop the originals.
    A run without shared units is returned unchanged."""
    if fc.empty or "config_id" not in fc:
        return fc
    shared = fc.config_id.str.split("|").str[2] == "B4shared"
    if not shared.any():
        return fc
    rest = fc[~shared]
    plain = rest[(rest.task == "tfc") & ~rest.arm.str.contains("+", regex=False) & ~rest.arm.str.startswith("MV-")]
    first = plain[["dataset", "tag", "mask"]].drop_duplicates()
    seed = first["mask"].map(lambda m: int((re.findall(r"_s(\d+)$", Path(m).stem) or [0])[0]))
    first = first.assign(seed=seed).sort_values(["seed", "mask"]).drop_duplicates(["dataset", "tag"]).drop(columns="seed")
    targets = plain[["dataset", "tag", "model"]].drop_duplicates().merge(first, on=["dataset", "tag"])
    copies = fc[shared].drop(columns=["tag", "mask"]).merge(targets, on=["dataset", "model"])
    return pd.concat([rest, copies[fc.columns]], ignore_index=True)


# --- calibration periods --------------------------------------------------------------------------------------------------
def _warn(msg: str) -> None:
    print(f"warning: {msg}", file=sys.stderr)


@lru_cache(maxsize=8)
def calibration_series(data_dir: str, ds: str) -> list:
    """Per entity of ``ds``'s file, the values of its calibration period (None where the entity has none):
    the json's ``split_index`` calibration span (flat, or grouped by the entity-name prefix); D7 the first 70% of
    each patient; D6 the calibration-role patients only; D12 the sensor's anomaly-free recording; a fresh / holdout
    file its parent's period of the same-named entity, else its own calibration split. A file whose json names its
    ``parent`` (``d10_fx_fresh``: the parent's currencies under the parent's names) is a replicate of the parent's
    series: every entity must match one there (plan.md §19 2026-12-26, G2 decisions 3 and 4)."""
    base = ds.split(":")[0].split("@")[0]
    ys, names = _series(data_dir, base)
    meta = json.loads((Path(data_dir) / f"{base}.json").read_text(encoding="utf-8"))
    names = [str(n) for n in (names or range(len(ys)))]
    index = meta.get("split_index") or {}
    if base in HOLDOUTS:
        parent = HOLDOUTS[base]
        declared = meta.get("parent")
        if declared is not None and declared != parent:
            raise ValueError(f"{base}: its json names parent {declared!r}, HOLDOUTS maps it to {parent!r}")
        of_parent = calibration_series(data_dir, parent)
        parent_names = [str(n) for n in (_series(data_dir, parent)[1] or range(len(of_parent)))]
        lookup = dict(zip(parent_names, of_parent))
        own = index.get("calibration")
        out, unmatched = [], 0
        for y, name in zip(ys, names):
            x = lookup.get(name)
            if x is None:
                unmatched += 1
                x = y[own[0] : own[1]] if own else None
            out.append(x)
        if unmatched and declared:
            raise ValueError(f"{base}: {unmatched} of {len(ys)} entities have no same-named series in its parent "
                             f"{parent}; a replicate takes the parent's calibration period, not its own")
        if unmatched:
            _warn(f"{base}: {unmatched} of {len(ys)} entities have no calibration period in {parent}; using the file's "
                  f"own calibration split" + ("" if own else " (it has none)"))
        return out
    if base == "d07_cgm":
        return [y[: int(0.7 * len(y))] for y in ys]
    if base == "d06_sepsis":
        role = set((meta.get("entity_split") or {}).get("calibration", []))
        return [y if n in role else None for y, n in zip(ys, names)]
    if base == "d12_skab":
        normal = {n.split("/")[-1]: y for y, n in zip(ys, names) if n.startswith("anomaly-free/")}
        return [normal.get(n.split("/")[-1]) for n in names]
    out = []
    for y, name in zip(ys, names):
        span = index["calibration"] if "calibration" in index else (index.get(name.split("/")[0]) or {}).get("calibration")
        out.append(y[span[0] : span[1]] if span else None)
    return out


def normalise_d10(fc: pd.DataFrame, data_dir: str) -> pd.DataFrame:
    """D10 family (FX near 1 beside stock prices and volume): divide each T-fc row's ``pl_*`` and ``sum_abs_y`` by
    its series' mean absolute one-step change over recorded pairs of the calibration period (Hyndman & Koehler 2006),
    so that no series dominates a ratio of summed losses."""
    if fc.empty or not fc.dataset.str.startswith("d10_").any():
        return fc
    cols = [c for c in fc if c.startswith("pl_") or c == "sum_abs_y"]
    fc = fc.copy()
    fc[cols] = fc[cols].astype(float)
    for ds, rows in fc[fc.dataset.str.startswith("d10_")].groupby("dataset"):
        steps = [np.abs(np.diff(x)) if x is not None else np.array([]) for x in calibration_series(data_dir, ds)]
        scale = np.array([d[np.isfinite(d)].mean() if np.isfinite(d).any() else np.nan for d in steps])
        entity = rows["channel"].fillna(rows.entity) if "channel" in rows else rows.entity
        s = scale[entity.to_numpy().astype(int)]
        if not (s > 0).all():
            raise ValueError(f"{ds}: a scored series has no positive calibration-period scale")
        fc.loc[rows.index, cols] = fc.loc[rows.index, cols].to_numpy(float) / s[:, None]
    return fc


# --- R14 reporting subgroups (plan.md §9.2) ---------------------------------------------------------------------------
def subgroup_label(ds: str, entity_name: str, native_ctx: int | None) -> str | None:
    """The R14 subgroup of one row, reported beside its whole set: D10 per source (exchange / stock), D7's unseen test
    patients, D2 by native missingness in the context (rows with real gaps in the target are already excluded)."""
    base = ds.split("@")[0]
    if base == "d10_finance":
        return f"{base}:{entity_name.split('/')[0]}"
    if base == "d07_cgm":
        return f"{base}:test" if entity_name.startswith("test/") else None
    if base == "d02_aqs" and native_ctx is not None:
        return f"{base}:{'ctx_native' if native_ctx > 0 else 'ctx_clean'}"
    return None


def add_subgroups(df: pd.DataFrame, data_dir: str, geom: dict, origin_col: str) -> pd.DataFrame:
    """Rows of every R14 subgroup appended under the label ``<dataset>:<group>`` (same geometry, same resampling rule as
    their set), so every table reports them beside the whole set."""
    if df.empty:
        return df
    extra = []
    for ds, sub in df.groupby("dataset"):
        base = ds.split("@")[0]
        if base not in ("d10_finance", "d07_cgm", "d02_aqs"):
            continue
        ys, names = _series(data_dir, ds)
        L = geom.get(ds, (512, 24))[0]
        keys = sub[["entity", origin_col]].drop_duplicates()
        lab = {}
        for e, o in keys.itertuples(index=False):
            nat = int((~np.isfinite(ys[e][max(o - L, 0) : o])).sum()) if base == "d02_aqs" else None
            lab[(e, o)] = subgroup_label(ds, str(names[e]), nat)
        g = pd.Series([lab[(e, o)] for e, o in zip(sub["entity"], sub[origin_col])], index=sub.index)
        for label, part in sub.groupby(g):
            extra.append(part.assign(dataset=label))
            geom.setdefault(label, geom.get(ds, (512, 24)))
    return pd.concat([df, *extra], ignore_index=True) if extra else df


# --- T-fc: H1 four-arm decomposition ---------------------------------------------------------------------------------
def _wide(sub: pd.DataFrame, taus) -> pd.DataFrame:
    """Window × arm table of the summed pinball loss, averaged over seeds (B4-full runs once per window)."""
    cols = [f"pl_{t:.2f}" for t in taus]
    s = sub.assign(loss=sub[cols].sum(axis=1, min_count=len(cols)))
    coords = ["entity", "origin"]
    mask_arms = [H1_ARMS[k] for k in "BCD"]
    together = s[s.arm.isin(mask_arms)].pivot_table(index=["mask"] + coords, columns="arm",
                                                   values="loss", aggfunc="mean")
    rest = s[~s.arm.isin(mask_arms)].groupby(coords + ["arm"])["loss"].mean().unstack("arm")
    # B, C and D must share exactly the same seeds as well as their targets.
    if set(mask_arms) <= set(together.columns):
        together = together.dropna(subset=mask_arms)
    return together.groupby(coords).mean().join(rest, how="outer")


def top_share(x, q: float = 0.01) -> float:
    """Share of sum|x| carried by the largest ceil(q n) values of |x| (the concentration reported beside E1)."""
    x = np.sort(np.abs(np.asarray(x, float)))[::-1]
    return float(x[: max(1, int(np.ceil(q * x.size)))].sum() / x.sum()) if x.size and x.sum() > 0 else np.nan


def h1_table(fc: pd.DataFrame, taus, geom: dict, names_of, rng) -> pd.DataFrame:
    """H1 rows. E1 (primary, pre-registered): ``est`` = Σ(x − y) / Σ z. E5 (secondary, G2 decision 2, §19 2026-12-27):
    ``e5_est`` = exp(mean over windows of log(x / y)) − 1, the geometric-mean ratio of the term's two arms (scale-free;
    its log is additive: log D/A = log B/A + log C/B + log D/C on the same windows), with its own bootstrap from a separate
    random stream, so E1's intervals are unchanged. ``top1_share``: share of Σ|x − y| in the top 1% of windows."""
    rows = []
    if fc.empty:
        return pd.DataFrame()
    rng5 = np.random.default_rng(20261227)
    u = fc[~fc.arm.str.startswith("MV-")].copy()
    u["task"] = u.get("task", "tfc")
    u = u[~u.arm.str.contains("+", regex=False) | u.arm.str.endswith("+rec")]
    u["arm"] = u.arm.str.removesuffix("+rec")
    for (ds, tag, model, task), sub in u.groupby(["dataset", "tag", "model", "task"]):
        W = _wide(sub, taus)
        info = mask_info(sub["mask"].iloc[0])
        L, H = geom.get(ds, (512, 24))
        base = {"dataset": ds, "tag": tag, "model": model, "task": task, "mechanism": info["mechanism"], "direction": info["direction"],
                "family": direction_family(info), "b": info["b"], "m": info["m"], "n_seeds": sub["mask"].nunique()}
        terms = {"total": ("D", "A", "A"), "amount": ("B", "A", "A"), "structure": ("C", "B", "A"),
                 "placement": ("D", "C", "A"), "edge": ("C", "Cp", "A"), "h1_v1": ("D", "B", "B")}
        decomposition = {H1_ARMS[a] for a in "ABCD"}
        shared = W.dropna(subset=list(decomposition)) if decomposition <= set(W.columns) else W
        for term, (x, y, z) in terms.items():
            need = {H1_ARMS[x], H1_ARMS[y], H1_ARMS[z]}
            if not need <= set(W.columns):
                continue
            w = shared[list(need)].dropna()
            if w.empty:
                continue
            ent = w.index.get_level_values(0).to_numpy()
            org = w.index.get_level_values(1).to_numpy()
            cells = cells_for(ds, ent, org, names_of(ds), L, H)
            est, lo, hi, p, boots = ratio_stats(cells, w[H1_ARMS[x]] - w[H1_ARMS[y]], w[H1_ARMS[z]], rng)
            v, mde = verdict(lo, hi)
            row = {**base, "term": term, "contrast": f"({x}-{y})/{z}", "n_windows": len(w), "est": est, "lo": lo, "hi": hi,
                   "p": p, "verdict": v, "mde80": mde}
            xa, ya = w[H1_ARMS[x]].to_numpy(float), w[H1_ARMS[y]].to_numpy(float)
            pos = (xa > 0) & (ya > 0)
            row["top1_share"] = top_share(xa - ya)
            if pos.sum() >= 2:
                r = np.log(xa[pos] / ya[pos])
                c5 = cells_for(ds, ent[pos], org[pos], names_of(ds), L, H)
                e5, l5, h5, _, _ = ratio_stats(c5, r, np.ones_like(r), rng5)
                row.update(e5_est=float(np.expm1(e5)), e5_lo=float(np.expm1(l5)), e5_hi=float(np.expm1(h5)),
                           e5_mde80=verdict(np.expm1(l5), np.expm1(h5))[1], e5_n=int(pos.sum()))
            if "sum_abs_y" in sub:
                norm_y = sub.drop_duplicates(["entity", "origin"]).set_index(["entity", "origin"])["sum_abs_y"]
                denominator = norm_y.reindex(w.index).sum()
                row["base_wql"] = (2 * w[H1_ARMS[z]].sum() / (len(taus) * denominator)
                                   if denominator > 0 else np.nan)
            if term == "placement":
                row["tost_2pct"] = tost(boots, est=est, units=cells.small_sample_units)
                row["placebo"] = info["mechanism"] == "M0b"
            rows.append(row)
    df = pd.DataFrame(rows)
    return add_holm(df, "p", ["dataset", "tag", "task", "term"], "p_holm")


# --- T-fc: H3 hidden tail ----------------------------------------------------------------------------------------------
CAL_WINDOWS_PER_SERIES = 2000  # calibration windows per series (evenly spaced; D1 has ~9,000 per gauge)


def _excursions(y: np.ndarray, origins: np.ndarray, L: int, H: int) -> tuple[np.ndarray, np.ndarray]:
    """H3 option (b) (§19 2026-12-27): for windows [o, o + H) of ``y``, (max - m) / s and (min - m) / s, where m and s
    are the median and interquartile range of the recorded (finite) values of the window's own context [o - L, o)
    (s = the context sd when the IQR is 0, 1 when that is 0 too). Level- and scale-free, so a drift between the
    calibration and scored periods does not turn every window into an event. NaN with < 8 recorded context points or
    no finite target point."""
    import warnings

    y = np.asarray(y, float)
    origins = np.asarray(origins, int)
    if origins.size == 0:
        return np.array([]), np.array([])
    ctx = np.lib.stride_tricks.sliding_window_view(y, L)[origins - L]
    tgt = np.lib.stride_tricks.sliding_window_view(y, H)[origins]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(ctx, axis=1)
        q75, q25 = np.nanpercentile(ctx, [75, 25], axis=1)
        sd = np.nanstd(ctx, axis=1)
        mx, mn = np.nanmax(tgt, axis=1), np.nanmin(tgt, axis=1)
    scale = np.where(q75 - q25 > 0, q75 - q25, np.where(sd > 0, sd, 1.0))
    ok = (np.isfinite(ctx).sum(axis=1) >= 8) & np.isfinite(tgt).any(axis=1)
    return np.where(ok, (mx - med) / scale, np.nan), np.where(ok, (mn - med) / scale, np.nan)


def _tail_group(base: str, name: str) -> str:
    """Calibration windows are pooled per group (the statistic is scale-free): D8 per resolution, D10 per source."""
    return name.split("/")[0] if base == "d08_ett" or base.startswith("d10_") else ""


@lru_cache(maxsize=8)
def tail_thresholds(data_dir: str, ds: str, L: int, H: int, share: float = 0.05, min_windows: int = 20) -> dict:
    """{group: (upper, lower)}: the (1 - share) and share percentiles of the excursion statistics (``_excursions``)
    over the group's calibration windows (non-overlapping, stride H, at most ``CAL_WINDOWS_PER_SERIES`` per series;
    calibration periods as ``calibration_series``). A group with fewer than ``min_windows`` windows has no entry."""
    base = ds.split(":")[0].split("@")[0]
    _, names = _series(data_dir, base)
    cal = calibration_series(data_dir, base)
    names = [str(n) for n in (names or range(len(cal)))]
    seen, pooled = set(), {}
    for x, name in zip(cal, names):
        if x is None or id(x) in seen:  # D12 maps one anomaly-free recording to several test entities
            continue
        seen.add(id(x))
        o = np.arange(L, len(x) - H + 1, H)
        if o.size > CAL_WINDOWS_PER_SERIES:
            o = o[np.linspace(0, o.size - 1, CAL_WINDOWS_PER_SERIES).astype(int)]
        up, lo = _excursions(x, o, L, H)
        keep = np.isfinite(up)
        g = pooled.setdefault(_tail_group(base, name), ([], []))
        g[0].append(up[keep])
        g[1].append(lo[keep])
    out = {}
    for g, (ups, los) in pooled.items():
        up, lo = np.concatenate(ups or [np.array([])]), np.concatenate(los or [np.array([])])
        if up.size >= min_windows:
            out[g] = (float(np.percentile(up, 100 * (1 - share))), float(np.percentile(lo, 100 * share)))
    return out


def tail_strata(ds: str, data_dir: str, windows: pd.DataFrame, H: int, share: float = 0.05, L: int = 512) -> pd.Series:
    """Exclusive window-level strata (plan.md §7.1): upper / lower / both / ordinary. H3 option (b) (§19 2026-12-27): a
    window is upper (lower) if its context-standardised excursion (``_excursions``, on the series itself, not the
    mask) passes its group's calibration threshold (``tail_thresholds``): a property of the window alone, free of
    level and scale drift. A window whose context has < 8 recorded points is ordinary. A group with no calibration
    windows falls back to the top / bottom ``share`` of the entity's scored windows, with a warning."""
    ys, names = _series(data_dir, ds)
    base = ds.split(":")[0].split("@")[0]
    names = [str(n) for n in (names or range(len(ys)))]
    w = windows[["entity", "origin"]].drop_duplicates().sort_values(["entity", "origin"])
    up_x, lo_x = np.full(len(w), np.nan), np.full(len(w), np.nan)
    for e, idx in w.groupby("entity").indices.items():
        up_x[idx], lo_x[idx] = _excursions(ys[int(e)], w.origin.to_numpy()[idx], L, H)
    thr = tail_thresholds(data_dir, ds, L, H, share)
    cut = np.array([thr.get(_tail_group(base, names[int(e)]), (np.nan, np.nan)) for e in w.entity], float).reshape(-1, 2)
    with np.errstate(invalid="ignore"):
        up, lo = up_x > cut[:, 0], lo_x < cut[:, 1]
    rank = np.isnan(cut[:, 0])
    if rank.any():
        _warn(f"{ds}: no calibration windows for {w.entity[rank].nunique()} entities; tail strata by rank over the "
              "scored windows")
        mx = np.array([np.nanmax(ys[e][o : o + H]) for e, o in zip(w.entity, w.origin)])
        mn = np.array([np.nanmin(ys[e][o : o + H]) for e, o in zip(w.entity, w.origin)])
        g = w.assign(mx=mx, mn=mn).groupby("entity")
        k = np.ceil(share * g["mx"].transform("size"))
        up = np.where(rank, g["mx"].rank(method="first", ascending=False) <= k, up)
        lo = np.where(rank, g["mn"].rank(method="first", ascending=True) <= k, lo)
    st = np.where(up & lo, "both", np.where(up, "upper", np.where(lo, "lower", "ordinary")))
    return pd.Series(st, index=pd.MultiIndex.from_arrays([w.entity, w.origin]), name="stratum")


def independent_events(ds: str, entity, origin, names, L: int, H: int) -> int:
    """Conservatively count distinct eligible blocks using the §7.3 resampling units."""
    entity, origin = np.asarray(entity), np.asarray(origin)
    if not entity.size:
        return 0
    cells = cells_for(ds, entity, origin, names, L, H)
    if cells.kind in ("entity", "group"):
        return int(cells.n)
    base = ds.split("@", 1)[0]
    base = resample.ALIASES.get(base, base)
    source = resample.MBB_STRATA.get(base)
    strata = (np.array([source(names[e]) for e in entity])
              if source and names is not None else np.full(entity.shape, ""))
    total = 0
    for stratum in np.unique(strata):
        next_origin = -np.inf
        for t in np.unique(origin[strata == stratum]):
            if t >= next_origin:
                total += 1
                next_origin = t + L + H
    return total


def h3_table(fc: pd.DataFrame, data_dir: str, geom: dict, names_of, rng, *, eligible_fc=None) -> pd.DataFrame:
    rows = []
    if fc.empty:
        return pd.DataFrame()
    def modes(rows):
        out = rows[rows.arm.isin(["B0-mnar", "B0-m0", "B0-m0b", "B0-mnar+rec", "B0-m0+rec",
                                  "B0-m0b+rec", "MV-mnar", "MV-m0", "MV-m0b"])].copy()
        out["task"] = out.get("task", "tfc")
        if "channel" in out:
            out["entity"] = out["channel"].fillna(out.entity).astype(int)
        out["arm"] = out.arm.str.removesuffix("+rec").str.replace(r"^MV-", "B0-", regex=True)
        return out

    u = modes(fc)
    universe = u if eligible_fc is None else modes(eligible_fc)
    strata_by_ds = {}
    for (ds, tag, model, task), sub in u.groupby(["dataset", "tag", "model", "task"]):
        info = mask_info(sub["mask"].iloc[0])
        fam = direction_family(info)
        if fam == "none":
            continue
        L, H = geom.get(ds, (512, 24))
        # an R14 subgroup ("d10_finance:stock") takes its windows' strata from the whole set: a window's stratum is a
        # property of the window (R024: the universe is taken before add_subgroups, so subgroup labels found no
        # eligible rows and every subgroup row reported 0 events)
        parent = ds.split(":", 1)[0]
        if (parent, task) not in strata_by_ds:
            eligible = universe[(universe.dataset == parent) & (universe.task == task)]
            pL, pH = geom.get(parent, (L, H))
            strata_by_ds[parent, task] = tail_strata(parent, data_dir, eligible, pH, L=pL)
        strata = strata_by_ds[parent, task]
        for tau, tail in (("0.90", "upper"), ("0.10", "lower")):
            if (fam == "up" and tail == "lower") or (fam == "down" and tail == "upper"):
                continue
            seed_rows = sub.pivot_table(index=["entity", "origin", "mask"], columns="arm",
                                        values=f"pl_{tau}", aggfunc="mean")
            for ref in ("B0-m0", "B0-m0b"):
                needed = ["B0-mnar", ref]
                if not set(needed) <= set(seed_rows.columns):
                    continue
                w = (seed_rows[needed].dropna().groupby(["entity", "origin"]).mean()
                     .join(strata, how="inner"))
                is_t, is_o = (w.stratum == tail).to_numpy(), (w.stratum == "ordinary").to_numpy()
                n_events = int(is_t.sum())
                ent = w.index.get_level_values(0).to_numpy()
                org = w.index.get_level_values(1).to_numpy()
                names = names_of(ds)
                count = independent_events(ds, ent[is_t], org[is_t], names, L, H)
                base_ds = ds.split("@", 1)[0]
                base_ds = resample.ALIASES.get(base_ds, base_ds)
                bounded = tail in BOUNDED_TAILS.get(base_ds, set())
                diff = (w["B0-mnar"] - w[ref]).to_numpy()
                den = w[ref].to_numpy()
                eligible = count >= 20 and not bounded
                sufficient = den[is_t].sum() > 0 and den[is_o].sum() > 0
                est = lo = hi = p = np.nan
                if sufficient:
                    est = diff[is_t].sum() / den[is_t].sum() - diff[is_o].sum() / den[is_o].sum()
                if eligible and sufficient:
                    cells = cells_for(ds, ent, org, names, L, H)
                    d = cells.draw(B_BOOT, rng)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        tail_delta = cells.apply(d, diff * is_t) / cells.apply(d, den * is_t)
                        ordinary_delta = cells.apply(d, diff * is_o) / cells.apply(d, den * is_o)
                    lo, hi, p = resample.ci_p(est, tail_delta - ordinary_delta, units=cells.small_sample_units)
                rows.append({"dataset": ds, "tag": tag, "model": model, "task": task, "family": fam,
                             "tail": tail, "tau": float(tau), "reference": ref, "n_events": n_events,
                             "n_independent_events": count, "n_ordinary": int(is_o.sum()),
                             "events_ge_20": count >= 20, "bounded_tail": bounded, "est": est,
                             "lo": lo, "hi": hi, "p": p})
    df = pd.DataFrame(rows)
    return add_holm(df, "p", ["dataset", "tag", "task", "tail", "reference"], "p_holm")


# --- T-fc: H12 (MC) and MV --------------------------------------------------------------------------------------------------
def h12_table(fc: pd.DataFrame, taus, geom: dict, names_of, rng) -> pd.DataFrame:
    rows = []
    if fc.empty:
        return pd.DataFrame()
    # The builder emits U and MC arms as separate tasks in the same run.
    # Compare U and MC only on the intersection of mask, entity and origin.
    if "task" in fc:
        fc = fc[fc.task.isin(["tfc", "tfcmc"])]
    cols = [f"pl_{t:.2f}" for t in taus]
    for (ds, tag, model), sub in fc.groupby(["dataset", "tag", "model"]):
        losses = sub[cols].sum(axis=1, min_count=len(cols))
        W = sub.assign(loss=losses).groupby(["mask", "entity", "origin", "arm"])["loss"].mean().unstack("arm")
        if "B0-mnar+rec" not in W:
            continue
        L, H = geom.get(ds, (512, 24))
        comps = {"gain_G": (["B0-mnar", "B0-mnar+rec", "B0-m0", "B0-m0+rec"], lambda w: (w["B0-mnar"] - w["B0-mnar+rec"])
                            - (w["B0-m0"] - w["B0-m0+rec"]), "B0-mnar")}
        for ctrl in ("shuf", "shift", "irr", "m4b", "m4"):
            comps[f"{ctrl}_vs_rec"] = ([f"B0-mnar+{ctrl}", "B0-mnar+rec"],
                                       lambda w, c=ctrl: w[f"B0-mnar+{c}"] - w["B0-mnar+rec"], "B0-mnar+rec")
        comps["rec_vs_alone"] = (["B0-mnar", "B0-mnar+rec"], lambda w: w["B0-mnar"] - w["B0-mnar+rec"], "B0-mnar")
        for name, (need, num_fn, den) in comps.items():
            if not set(need) <= set(W.columns):
                continue
            w = W[list(dict.fromkeys(need + [den]))].dropna()
            if w.empty:
                continue
            cells = cells_for(ds, w.index.get_level_values("entity"), w.index.get_level_values("origin"), names_of(ds), L, H)
            est, lo, hi, p, _ = ratio_stats(cells, num_fn(w), w[den], rng)
            rows.append({"dataset": ds, "tag": tag, "model": model, "comparison": name, "n_windows": len(w),
                         "est": est, "lo": lo, "hi": hi, "p": p})
    df = pd.DataFrame(rows)
    return add_holm(df, "p", ["dataset", "tag", "comparison"], "p_holm")


def mv_table(fc: pd.DataFrame, taus, geom: dict, names_of, rng) -> pd.DataFrame:
    rows = []
    mv = fc[fc.arm.str.startswith("MV-")] if not fc.empty else fc
    if mv.empty:
        return pd.DataFrame()
    cols = [f"pl_{t:.2f}" for t in taus]
    for (ds, tag, model), sub in mv.groupby(["dataset", "tag", "model"]):
        s = sub.assign(loss=sub[cols].sum(axis=1))
        W = s.groupby(["channel", "origin", "arm"])["loss"].mean().unstack("arm")
        L, H = geom.get(ds, (512, 24))
        for name, (a, b) in {"h1_joint": ("MV-mnar", "MV-m0"), "h1_ci": ("MV-mnar-ci", "MV-m0-ci"),
                             "joint_vs_ci_mnar": ("MV-mnar", "MV-mnar-ci"), "joint_vs_ci_m0": ("MV-m0", "MV-m0-ci")}.items():
            if not {a, b} <= set(W.columns):
                continue
            w = W[[a, b]].dropna()
            cells = cells_for(ds, w.index.get_level_values(0), w.index.get_level_values(1), names_of(ds), L, H)
            est, lo, hi, p, _ = ratio_stats(cells, w[a] - w[b], w[b], rng)
            rows.append({"dataset": ds, "tag": tag, "model": model, "comparison": name, "n": len(w),
                         "est": est, "lo": lo, "hi": hi, "p": p})
    return pd.DataFrame(rows)


# --- T-now: per-point measures, H2, H2c, H4d ---------------------------------------------------------------------------------
def tnow_points(now: pd.DataFrame, taus) -> pd.DataFrame:
    """Per gap point: error of the predictive mean, exceedance flags and grid-truncated CRPS."""
    if now.empty:
        return now
    t = list(np.round(taus, 6))
    q = np.stack(now["q"].to_numpy()).astype(float)
    y = now["y"].to_numpy(float)
    finite = np.isfinite(q).all(axis=1) & np.isfinite(y)
    # Integrate the linear quantile interpolant on the available grid and extend
    # it as constant at each end. Retain the median separately for V1 comparison.
    weights = np.diff(np.r_[0., (np.asarray(taus[:-1]) + np.asarray(taus[1:])) / 2, 1.])
    pred_mean = q @ weights
    med = q[:, t.index(0.5)]
    sd = np.array([(mask_info(m)["entity_std"] or [np.nan] * (e + 1))[e] for m, e in zip(now["mask"], now["entity"])], float)
    sd = np.where(sd > 0, sd, np.nan)
    from mnarfm.metrics import crps_from_quantiles

    crps = crps_from_quantiles(q, y, np.asarray(taus))
    above = np.where(finite, y > q[:, t.index(0.9)], np.nan)
    below = np.where(finite, y < q[:, t.index(0.1)], np.nan)
    cov = np.where(finite, (y >= q[:, t.index(0.1)]) & (y <= q[:, t.index(0.9)]), np.nan)
    out = now.drop(columns=["q"]).assign(
        mean_err=np.where(finite, pred_mean - y, np.nan), median_err=np.where(finite, med - y, np.nan),
        ez=np.where(finite, (pred_mean - y) / sd, np.nan),
        ez2=np.where(finite, ((pred_mean - y) / sd) ** 2, np.nan),
        above90=above, below10=below, in80=cov, crps=np.where(finite, crps / sd, np.nan), finite=finite)
    return out


def _pt_cells(ds, sub, names_of, geom):
    L, H = geom.get(ds, (512, 24))
    return cells_for(ds, sub.entity.to_numpy(), sub.t.to_numpy(), names_of(ds), L, H)


def tnow_table(pts: pd.DataFrame) -> pd.DataFrame:
    if pts.empty:
        return pts
    g = pts.groupby(["dataset", "tag", "model", "task", "arm"])
    return (g.agg(n_points=("ez", "size"), mean_z=("ez", "mean"), cov80=("in80", "mean"),
                  above90=("above90", "mean"), below10=("below10", "mean"), crps_z=("crps", "mean"),
                  mae=("median_err", lambda e: e.abs().mean()), rmse=("median_err", lambda e: np.sqrt(e.pow(2).mean())),
                  finite_share=("finite", "mean")).reset_index())


def comparators(info: dict, infos: dict) -> dict[str, str]:
    """Find the point reference and, for outages, the same-schedule random outage reference."""
    result = {}
    for tag, ref in infos.items():
        if tag == info["tag"] or ref["m"] != info["m"]:
            continue
        if ref["mechanism"] == "M0" and ref["calib"] == "retro":
            result["M0"] = tag
        if (info["mechanism"] in ("M0c", "M0c-chain", "M2b", "M2c", "M3")
                and ref["mechanism"] == "M0b"
                and all(info[key] == ref[key] for key in ("dur", "mean_dur", "calib"))):
            result["M0b"] = tag
    return result


def h2_table(pts: pd.DataFrame, geom: dict, names_of, rng) -> pd.DataFrame:
    rows = []
    if pts.empty:
        return pd.DataFrame()
    pts = pts[pts.arm.isin(["mnar", "mnar+rec", "retro"]) & pts.finite]
    for (ds, model, task, arm), sub in pts.groupby(["dataset", "model", "task", "arm"]):
        infos = {tag: mask_info(s["mask"].iloc[0]) for tag, s in sub.groupby("tag")}
        for tag, info in infos.items():
            if info["mechanism"] == "M0":
                continue
            fam = direction_family(info)
            for ref_kind, ref in comparators(info, infos).items():
                targets = sub[sub.tag.isin([tag, ref])]
                if info["mechanism"] == "M2b":
                    targets = targets[targets.step == 0]
                for meas, col in (("delta_z", "ez"), ("U", "above90"), ("L", "below10"), ("msse_ratio", "ez2")):
                    if fam == "two-tail" and meas == "delta_z":
                        continue
                    both = targets[np.isfinite(targets[col])]
                    is_a = (both.tag == tag).to_numpy(float)
                    is_b = 1.0 - is_a
                    if not is_a.any() or not is_b.any():
                        continue
                    cells = _pt_cells(ds, both, names_of, geom)
                    d = cells.draw(B_BOOT, rng)
                    na, nb = cells.apply(d, is_a), cells.apply(d, is_b)
                    v = both[col].to_numpy(float)
                    ma, mb = (v @ is_a) / is_a.sum(), (v @ is_b) / is_b.sum()
                    with np.errstate(divide="ignore", invalid="ignore"):
                        ba, bb = cells.apply(d, v * is_a) / na, cells.apply(d, v * is_b) / nb
                        est, boots = (ma / mb, ba / bb) if meas == "msse_ratio" else (ma - mb, ba - bb)
                    null = 1.0 if meas == "msse_ratio" else 0.0
                    lo, hi, p = resample.ci_p(est - null, boots - null, units=cells.small_sample_units)
                    rows.append({"dataset": ds, "model": model, "tag": tag, "reference": ref, "reference_kind": ref_kind,
                                 "task": task, "arm": arm, "family": fam, "calib": info["calib"], "link": info["link"],
                                 "mechanism": info["mechanism"], "direction": info["direction"], "b": info["b"], "m": info["m"],
                                 "measure": meas, "est": est, "lo": lo + null, "hi": hi + null, "p": p,
                                 "n_points": int(is_a.sum()), "n_ref": int(is_b.sum())})
    df = pd.DataFrame(rows)
    return add_holm(df, "p", ["dataset", "tag", "task", "arm", "reference_kind", "measure"], "p_holm")


def h2c_table(h2: pd.DataFrame) -> pd.DataFrame:
    """Dose curves over b at fixed direction, m and model; Spearman ρ with and without b = 0."""
    if h2.empty:
        return h2
    rows = []
    d = h2[(h2.mechanism == "M2a") & (h2.reference_kind == "M0")]
    keys = ["dataset", "direction", "m", "model", "task", "arm", "measure", "calib", "link"]
    for k, sub in d.groupby(keys):
        family, meas = sub.family.iloc[0], sub.measure.iloc[0]
        if meas not in (("U", "L") if family == "two-tail" else ("delta_z",)):
            continue
        s = sub.sort_values("b")
        b, v = s.b.to_numpy(float), s.est.to_numpy(float)
        v = np.abs(v) if meas == "delta_z" else v
        if b.size < 3 or len(np.unique(b)) != b.size:
            continue
        b_rank = np.where(np.isinf(b), 1e9, b)
        rho = spearmanr(b_rank, v).correlation
        nz = b_rank > 0
        rho_nz = spearmanr(b_rank[nz], v[nz]).correlation if nz.sum() >= 3 else np.nan
        viol = [f"{b[i]:g}->{b[i + 1]:g}" for i in range(b.size - 1) if v[i + 1] < v[i]]
        full = np.array_equal(b, [0, 0.5, 1, 1.5, 3, np.inf]) and np.isfinite(v).all()
        rows.append({**dict(zip(keys, k)), "full_grid": full,
                     "passes_trend": bool(full and rho >= 0.9 and rho_nz >= 0.9),
                     "b_grid": ",".join(f"{x:g}" for x in b), "values": ",".join(f"{x:.4g}" for x in v),
                     "spearman": rho, "spearman_without_b0": rho_nz, "violations": ";".join(viol)})
    return pd.DataFrame(rows)


def h4d_table(pts: pd.DataFrame, geom: dict, names_of, rng) -> pd.DataFrame:
    rows = []
    if pts.empty:
        return pd.DataFrame()
    arms = {"full", "m0", "m0b", "mnar"}
    p = pts[pts.arm.str.split("+", regex=False).str[0].isin(arms) & pts.finite].copy()
    p["covariates"] = p.arm.str.partition("+")[2]
    p["arm"] = p.arm.str.partition("+")[0]
    for (ds, tag, model, task, covariates), sub in p.groupby(["dataset", "tag", "model", "task", "covariates"]):
        # Match mask IDs too. Averaging different seed subsets for the two arms
        # could turn a paired effect into a difference of target compositions.
        index = ["mask", "entity", "onset", "step"]
        W = sub.pivot_table(index=index, columns="arm", values="crps", aggfunc="mean")
        target_types = (sub.drop_duplicates(index).set_index(index)["target_type"]
                        if "target_type" in sub else pd.Series("unknown", index=W.index))
        if not {"mnar", "m0b"} <= set(W.columns):
            continue
        L, H = geom.get(ds, (512, 24))
        for name, (a, b_) in {"history_mnar_vs_shape": ("mnar", "m0b"), "shape_vs_random": ("m0b", "m0"),
                              "random_vs_full": ("m0", "full")}.items():
            if not {a, b_} <= set(W.columns):
                continue
            paired = W[[a, b_]].dropna()
            for position, w in (("all", paired), ("first", paired[paired.index.get_level_values("step") == 0]),
                                ("later", paired[paired.index.get_level_values("step") > 0])):
                strata = target_types.reindex(w.index)
                for target_type, v in [("all", w)] + [(t, w[strata == t]) for t in ("high", "low", "ordinary")]:
                    if v.empty:
                        continue
                    ent = v.index.get_level_values("entity").to_numpy()
                    tim = (v.index.get_level_values("onset") + v.index.get_level_values("step")).to_numpy()
                    cells = cells_for(ds, ent, tim, names_of(ds), L, H)
                    est, lo, hi, pv, _ = ratio_stats(cells, v[a] - v[b_], v[b_], rng)
                    rows.append({"dataset": ds, "tag": tag, "model": model, "task": task, "covariates": covariates,
                                 "comparison": name, "position": position, "target_type": target_type,
                                 "n_points": len(v), "est": est, "lo": lo, "hi": hi, "p": pv})
    df = pd.DataFrame(rows)
    return add_holm(df, "p", ["dataset", "tag", "task", "covariates", "comparison", "position", "target_type"], "p_holm")


def target_strata(pts: pd.DataFrame) -> pd.DataFrame:
    """H4d evaluation strata from each series' unique scored truths, using strict q0.05/q0.95 cutoffs.

    Define cutoffs before failure exclusion. Different masks, arms and models may repeat a truth,
    and neither those repetitions nor the prediction determines its stratum.
    """
    if pts.empty:
        return pts
    keys = ["dataset", "entity", "t"]
    y = pts[keys + ["y"]].drop_duplicates(keys)
    by_entity = y.groupby(keys[:2])["y"]
    low, high = (by_entity.transform("quantile", quantile) for quantile in (0.05, 0.95))
    y = y.assign(target_type=np.select([y.y < low, y.y > high], ["low", "high"], default="ordinary"))
    return pts.merge(y[keys + ["target_type"]], on=keys, how="left", validate="many_to_one")


def failures_table(fc: pd.DataFrame, pts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if not fc.empty:
        f = fc.assign(ok=np.isfinite(fc.filter(like="pl_").to_numpy()).all(axis=1))
        g = f.groupby(["dataset", "tag", "model", "arm", "task"]).ok
        rows.append(g.agg(n="size", failed=lambda s: int((~s).sum())).reset_index())
    if not pts.empty:
        g = pts.groupby(["dataset", "tag", "model", "arm", "task"]).finite
        rows.append(g.agg(n="size", failed=lambda s: int((~s).sum())).reset_index())
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if not out.empty:
        out["failed_share"] = out.failed / out.n
    return out


def locf_fallback(df: pd.DataFrame, task: str) -> tuple[pd.DataFrame, dict[str, int]]:
    """Replace failed predictions with the saved LOCF result on the exact same task, mask and target.

    The fallback comes from the same task/arm and target population. A missing baseline remains missing,
    which keeps one-sided LOCF from silently scoring retrospective or multivariate model failures.
    """
    report = {"failed": 0, "replaced": 0}
    if df.empty:
        return df, report
    if task == "tfc":
        columns = [k for k in df if k.startswith("pl_")] + [k for k in ("signed_err", "cov80", "crossing") if k in df]
        valid = np.isfinite(df.filter(like="pl_").to_numpy()).all(axis=1)
        coords = ["entity", "origin"] + (["channel"] if "channel" in df else [])
    else:
        columns = ["q"]
        valid = np.isfinite(np.stack(df["q"].to_numpy()).astype(float)).all(axis=1)
        coords = ["entity", "onset", "step"]
    report["failed"] = int((~valid).sum())
    if report["failed"] == 0:
        return df, report
    keys = ["dataset", "task", "mask", "arm"] + coords
    baseline = df.loc[valid & (df.model == "locf"), keys + columns].drop_duplicates(keys)
    if baseline.empty:
        return df, report
    baseline = baseline.assign(_replace=True)
    replacements = df.loc[~valid, keys].assign(_row=df.index[~valid]).merge(baseline, on=keys, how="left")
    replacements = replacements.loc[replacements["_replace"].notna()].set_index("_row")
    out = df.copy()
    out.loc[replacements.index, columns] = replacements[columns]
    report["replaced"] = len(replacements)
    return out, report


def random_effects(est, lo, hi) -> dict:
    """DerSimonian–Laird pooled estimate, 95% CI and 95% prediction interval from per-set estimates and 95% CIs."""
    est, se = np.asarray(est, float), (np.asarray(hi, float) - np.asarray(lo, float)) / 3.92
    ok = np.isfinite(est) & np.isfinite(se) & (se > 0)
    est, se = est[ok], se[ok]
    k = est.size
    if k < 2:
        return {"k": k}
    w = 1 / se**2
    mu_f = (w * est).sum() / w.sum()
    q = (w * (est - mu_f) ** 2).sum()
    tau2 = max(0.0, (q - (k - 1)) / (w.sum() - (w**2).sum() / w.sum()))
    wr = 1 / (se**2 + tau2)
    mu = (wr * est).sum() / wr.sum()
    se_mu = np.sqrt(1 / wr.sum())
    from scipy.stats import t as tdist

    tq = tdist.ppf(0.975, k - 2) if k > 2 else np.nan
    return {"k": k, "pooled": mu, "lo": mu - 1.96 * se_mu, "hi": mu + 1.96 * se_mu, "tau2": tau2,
            "pi_lo": mu - tq * np.sqrt(tau2 + se_mu**2), "pi_hi": mu + tq * np.sqrt(tau2 + se_mu**2)}


def pool_sets(df: pd.DataFrame) -> pd.DataFrame:
    """The rows that count as independent sets, one per set and cell: R14 subgroups (":"), the D10 family (reported
    per source) and the H13 holdout / fresh files (their own analysis, not extra sets) are left out; a dataset's primary
    view stands for it and its other views are dropped."""
    primary = {f"{ds}@{view}": ds for ds, view in PRIMARY_VIEW.items()}
    out = df.assign(dataset=df.dataset.astype(str).replace(primary))
    return out[~out.dataset.str.contains("[:@]") & ~out.dataset.str.startswith("d10_") & ~out.dataset.isin(HOLDOUTS)]


def pooled_table(h1: pd.DataFrame, h2: pd.DataFrame) -> pd.DataFrame:
    rows = []
    sources = []
    if not h1.empty:
        sources.append(("h1_placement", h1[h1.term == "placement"], ["tag", "task", "model"]))
    if not h2.empty:
        sources.append(("h2", h2, ["tag", "reference_kind", "task", "arm", "model", "measure"]))
    for name, df, keys in sources:
        df = pool_sets(df)
        df = df.assign(tier=np.where(df.dataset.isin(TIER_R), "R", "B"))
        for k, sub in df.groupby(keys + ["tier"], dropna=False):
            rows.append({"table": name, **dict(zip(keys + ["tier"], k)),
                         **random_effects(sub.est, sub.lo, sub.hi)})
    return pd.DataFrame(rows)


# --- main -----------------------------------------------------------------------------------------------------------------
def unit_metadata(paths, run_id, expected: list | None = None, datasets=None):
    """Read per-dataset geometry and the quantile grid from the actual runner units (``expected``: only ``datasets``)."""
    geom, grid = {}, None
    for file in paths:
        units = json.loads(Path(file).read_text(encoding="utf-8"))
        for unit in units:
            if unit["run_id"] != run_id:
                continue
            task, ds, _, model = unit["config_id"].split("|", 3)
            if task not in FORECAST_KINDS:
                continue
            payload = unit["payload"]
            geometry, taus = (payload["L"], payload["H"]), list(payload["taus"])
            if ds in geom and geom[ds] != geometry:
                raise ValueError(f"Conflicting L/H geometry for {ds}")
            if grid is not None and grid != taus:
                raise ValueError("Mixed quantile grids need separate aggregations")
            geom[ds], grid = geometry, taus
            if expected is not None and (not datasets or ds in datasets):
                if task == "tnowretro":
                    arms = ["retro"]
                elif task.startswith("tnow"):
                    arms = payload.get("arms", ["mnar"])
                elif task == "tfcmv":
                    arms = payload.get("arms", ["MV-full", "MV-m0", "MV-mnar"])
                else:
                    arms = payload.get("arms", ["B0-mnar", "B0-m0", "B4-full", "B0LI-mnar", "B0LI-m0", "OS-mnar"])
                expected.extend((ds, task, payload["mask"], arm, model, unit["shard_id"]) for arm in arms)
    return geom, grid


def cohort_receipt(fc: pd.DataFrame, now: pd.DataFrame, expected: list) -> pd.DataFrame:
    """Compare actual vs scheduled model shards. Missing shards cannot represent completed repetitions."""
    frames = [s[COHORT_KEYS + ["_shard"]] for s in (fc, now) if not s.empty]
    actual = pd.concat(frames, ignore_index=True).drop_duplicates()
    jobs = actual.groupby(COHORT_KEYS)["_shard"].agg(lambda s: set(s)).rename("actual_shards")
    planned = (pd.DataFrame(expected, columns=COHORT_KEYS + ["_shard"]).groupby(COHORT_KEYS)["_shard"]
               .agg(lambda s: set(s)).rename("expected_shards"))
    receipt = planned.to_frame().join(jobs, how="outer").reset_index()
    for col in ("actual_shards", "expected_shards"):
        receipt[col] = [v if isinstance(v, set) else set() for v in receipt[col]]
    receipt["missing_shards"] = [len(a - b) for a, b in zip(receipt.expected_shards, receipt.actual_shards)]
    receipt["unexpected_shards"] = [len(b - a) for a, b in zip(receipt.expected_shards, receipt.actual_shards)]
    receipt["scheduled"] = receipt.expected_shards.map(len)
    receipt["observed"] = receipt.actual_shards.map(len)
    return receipt.drop(columns=["expected_shards", "actual_shards"])


def complete_cohort(df: pd.DataFrame, receipt: pd.DataFrame) -> pd.DataFrame:
    """Require all manifest-declared model shards for each arm used in the primary results."""
    if df.empty or receipt.empty:
        return df
    scope = COHORT_KEYS[:-1]
    state = receipt.assign(ok=(receipt.missing_shards == 0) & (receipt.unexpected_shards == 0))
    complete = state.groupby(scope, as_index=False)["ok"].all()
    return df.merge(complete[complete.ok][scope], on=scope, how="inner", validate="many_to_one")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", action="append", required=True, help="Repeat to read results from multiple model jobs")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--data-dir", default="data/processed/v2")
    ap.add_argument("--dest", required=True)
    ap.add_argument("--units", action="append", default=[], help="Runner unit JSON, repeat for multiple files")
    ap.add_argument("--geometry", default="{}", help='JSON {dataset: [L, H]} when unit files are unavailable')
    ap.add_argument("--taus", help="Comma-separated grid when unit files are unavailable")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dataset", action="append", default=None,
                    help="aggregate only these sets (repeat); cross-set tables come from aggregate_v2_by_dataset.py")
    a = ap.parse_args()
    expected = []
    geom, taus = unit_metadata(a.units, a.run_id, expected=expected, datasets=a.dataset)
    for k, v in json.loads(a.geometry).items():
        if k in geom and geom[k] != tuple(v):
            ap.error(f"--geometry disagrees with runner units for {k}")
        geom[k] = tuple(v)
    if a.taus:
        requested = [float(x) for x in a.taus.split(",")]
        if taus is not None and taus != requested:
            ap.error("--taus disagrees with runner units")
        taus = requested
    taus = taus or (np.arange(1, 10) / 10).tolist()
    rng = np.random.default_rng(a.seed)
    fc, now = load(a.out_dir, a.run_id, a.dataset)
    fc = normalise_d10(fc, a.data_dir)
    missing = set().union(*(set(s.dataset) for s in (fc, now) if not s.empty)) - geom.keys()
    if missing:
        ap.error(f"Missing geometry for {sorted(missing)}. Provide matching --units or --geometry.")
    names_of = lambda ds: _series(a.data_dir, ds)[1]  # noqa: E731
    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    pts = target_strata(tnow_points(now, taus))
    failures = failures_table(fc, pts)
    eligible_fc = fc
    fc_fallback, fc_fallback_report = locf_fallback(fc, "tfc")
    now_fallback, now_fallback_report = locf_fallback(now, "tnow")
    receipt = cohort_receipt(fc, pts, expected)
    if expected:
        fc = complete_cohort(fc, receipt)
        pts = complete_cohort(pts, receipt)
    fc = broadcast_shared_b4(fc)
    fc_fallback = broadcast_shared_b4(fc_fallback)
    fc = common_predictions(fc, "tfc")
    pts = common_predictions(pts, "tnow")
    fc = add_subgroups(fc, a.data_dir, geom, "origin")  # R14: D10 per source, D7 unseen patients, D2 native strata
    pts = add_subgroups(pts, a.data_dir, geom, "onset")
    h1 = h1_table(fc, taus, geom, names_of, rng)
    h2 = h2_table(pts, geom, names_of, rng)
    tables = {"h1": h1, "h3": h3_table(fc, a.data_dir, geom, names_of, rng, eligible_fc=eligible_fc),
              "h12": h12_table(fc, taus, geom, names_of, rng),
              "mv": mv_table(fc, taus, geom, names_of, rng), "tnow": tnow_table(pts), "h2": h2, "h2c": h2c_table(h2),
              "h4d": h4d_table(pts, geom, names_of, rng), "failures": failures, "cohort": receipt,
              "pooled": pooled_table(h1, h2),
              "fallback_coverage": pd.DataFrame([{"task": "tfc", **fc_fallback_report},
                                                 {"task": "tnow", **now_fallback_report}])}
    if fc_fallback_report["replaced"]:
        root_rng = np.random.default_rng(a.seed)
        tables["h1_locf"] = h1_table(fc_fallback, taus, geom, names_of, root_rng)
        tables["h3_locf"] = h3_table(fc_fallback, a.data_dir, geom, names_of, root_rng, eligible_fc=eligible_fc)
    if now_fallback_report["replaced"]:
        root_rng = np.random.default_rng(a.seed)
        fallback_pts = target_strata(tnow_points(now_fallback, taus))
        tables["h2_locf"] = h2_table(fallback_pts, geom, names_of, root_rng)
        tables["h4d_locf"] = h4d_table(fallback_pts, geom, names_of, root_rng)
    for k, v in tables.items():
        v.to_csv(dest / f"{k}.csv", index=False)
        print(f"{k}: {len(v)} rows -> {dest / (k + '.csv')}")


if __name__ == "__main__":
    main()
