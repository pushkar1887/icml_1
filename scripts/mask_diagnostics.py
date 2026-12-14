"""Diagnostics for every mask of a config (plan.md §5.2 "Diagnostics for every mask"; the S0 gate, §11).

    python scripts/mask_diagnostics.py --config configs/v2/S0_masks.yaml --out results/v2/tables/S0/mask_diagnostics.csv

One row per (dataset view, mask id). L17 uses the full generation span; scored_m uses the view's
evaluation split, tfc_context_m its sampled forecast contexts, tnow_context_m its sampled gap contexts.
* **L17 rate:** realised m pooled over the mask span and the per-entity 5th / 95th percentiles; ``l17_pass`` for
  retrospective masks (|m̂ − m| < 0.005); prospective masks (R21) report their drift instead (``calib_rate`` is the
  rate on the calibration period, where it is controlled).
* **L21 coupling** (pointwise mechanisms, any strength including b = ∞): the uniforms are regenerated from the mask's
  random stream and the stored parameters, and every point must satisfy r_t = 0 ⇔ u_t < p_t(b) (threshold rule at
  b = ∞, the known bound for M1). ``l21_mismatch`` counts violating points (must be 0); outage masks have no per-point
  identity (``l21_mismatch`` empty).
* **Contexts** (the config's scored windows, ``window_seed``, as build_units samples them): share of contexts with no
  recorded point (> 5% → the mask is a **stress test**, not scored as its mechanism), recorded points per context
  (mean, 5th percentile), share of contexts whose last point is hidden (an outage open at the origin).
* **Runs:** number, mean and longest induced run; usable T-now gaps (onset with a full context in the split).
* **Tails:** share of hidden points with ỹ > 0 and with ỹ < 0 on the span's own standardisation (polar / two-sided /
  balanced: the realised high / low split; plan.md §2.3).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from mnarfm import io, masks  # noqa: E402
from mnarfm.data import ensure, ensure_mask  # noqa: E402
from mnarfm.windows import sample_windows, split_bounds  # noqa: E402

from build_units import base_of, entity_filter, per_ds, resolve_split  # noqa: E402
from make_masks import blocks, mask_id, skipped, span_of  # noqa: E402

STRESS_EMPTY_SHARE = 0.05
_SERIES: dict = {}
_WINDOWS: dict = {}


def _load_series(dpath: str):
    """One load per dataset for a whole config (D1: 8.8 M points per mask span; ~380 masks)."""
    if dpath not in _SERIES:
        _SERIES.clear()
        ensure(dpath)
        _SERIES[dpath] = io.load_series(dpath)
    return _SERIES[dpath]


def _l17(prm: dict, pooled: float, m: float) -> bool:
    """L17 as masks.l17_check: the Poisson-binomial law for pointwise masks (expected_m, sd_m stored), else 0.5 pp."""
    if "expected_m" in prm:
        return bool(abs(prm["expected_m"] - m) < 1e-3 and abs(pooled - prm["expected_m"]) <= 4 * prm["sd_m"] + 1e-12)
    if prm.get("granular"):
        return bool(abs(pooled - m) < 0.01)
    return bool(abs(pooled - m) < 0.005)


def _runs(miss: np.ndarray) -> np.ndarray:
    d = np.diff(np.concatenate([[0], miss.astype(np.int8), [0]]))
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


def _stream_and_prob(meta: dict):
    """(random-stream name, function z -> P(r = 0 | z), threshold rule or None) of a pointwise mask, else None."""
    mech, prm = meta["mechanism"], meta.get("params", {})
    link = masks.LINKS[meta.get("link", "logistic")]
    if mech == "M0":
        a = prm["a"]
        return "M0", (lambda z: np.full(z.shape, float(masks.expit(a))))
    if mech == "M5":
        a, b = prm["a"], float(meta.get("b", 1.5))
        return "M5", (lambda z: link(a - b * np.abs(z)))
    if mech != "M2a":
        return None
    d = meta.get("direction", "up")
    b = float(meta.get("b", 1.5))
    stream = f"M2a-{d}"
    if np.isinf(b):
        k = 2 if d == "balanced" else 1
        fns = (lambda z: z, lambda z: -z) if d == "balanced" else ((lambda z: masks._score(z, d)),)
        cuts = [(prm[f"threshold_{i}"], prm[f"p_tie_{i}"]) for i in range(k)]
        return stream, ("threshold", fns, cuts)
    if d == "balanced":
        a1, a2 = prm["a1"], prm["a2"]
        return stream, (lambda z: np.minimum(1.0, link(a1 + b * z) + link(a2 - b * z)))
    a = prm["a"]
    return stream, (lambda z: link(a + b * masks._score(z, d)))


def l21_mismatch(meta: dict, ys_span, recs_span) -> int | None:
    """Points where the stored mask disagrees with r = 0 ⇔ u < p(b) on regenerated uniforms (None: not pointwise)."""
    if meta["mechanism"] == "M1":
        lo, hi = meta["params"]["lower_z"], meta["params"]["upper_z"]
        side = meta.get("side", "up")
        bad = 0
        for y, rec in zip(ys_span, recs_span):
            z = masks.standardise(y)
            el = np.isfinite(z)
            with np.errstate(invalid="ignore"):
                below = (z <= lo) if meta["params"]["lower_inclusive"] else (z < lo)
                above = (z >= hi) if meta["params"]["upper_inclusive"] else (z > hi)
            miss = {"up": above, "down": below, "two-sided": above | below}[side]
            bad += int(((~rec & el) != (miss & el)).sum())
        return bad
    spec = _stream_and_prob(meta)
    if spec is None:
        return None
    stream, rule = spec
    stats = meta["params"].get("stats")
    bad = 0
    for i, (y, rec) in enumerate(zip(ys_span, recs_span)):
        z = masks.standardise(y, None if stats is None else tuple(stats[i]))
        el = np.isfinite(z)
        u = masks.rng_for(meta["seed"], stream, i).random(z.size)
        zz = np.where(el, z, 0.0)
        if isinstance(rule, tuple):  # b = inf: threshold with a randomised tie
            _, fns, cuts = rule
            miss = np.zeros(z.size, bool)
            for fn, (t, p) in zip(fns, cuts):
                sz = fn(zz)
                miss |= (sz > t) | ((sz == t) & (u < p))
        else:
            miss = u < rule(zz)
        bad += int(((~rec & el) != (miss & el)).sum())
    return bad


def _gap_stats(recs, ys, L, split, cap, seed, entities, ctx_lo):
    """Match build_units.gap_onsets, without retaining millions of [entity, start, length] triples."""
    counts, available = [], []
    total = lost = 0
    for e in range(len(ys)) if entities is None else entities:
        eligible = np.isfinite(ys[e])
        recorded = recs[e] & eligible
        missing = ~recorded & eligible
        lo, hi = split_bounds(split, len(eligible))
        total += int(eligible[lo:hi].sum())
        lost += int(missing[lo:hi].sum())
        starts = np.flatnonzero(missing & ~np.r_[False, missing[:-1]]) if missing.size else np.array([], int)
        starts = starts[(starts >= max(lo, ctx_lo + L)) & (starts < hi)]
        if not starts.size:
            continue
        for values, output in ((recorded, counts), (eligible, available)):
            # Only the mask span can contain eligible T-now history on long Tier R series.
            prefix = np.r_[0, np.cumsum(values[ctx_lo:hi], dtype=np.int64)]
            output.append(prefix[starts - ctx_lo] - prefix[starts - ctx_lo - L])
    n = np.concatenate(counts) if counts else np.array([], int)
    k = np.concatenate(available) if available else np.array([], int)
    n_all = len(n)
    if cap is not None and n_all > cap:
        idx = np.sort(masks.rng_for(seed, "onsets").choice(n_all, cap, replace=False))
        n, k = n[idx], k[idx]
    return dict(scored_m=lost / total if total else np.nan, scored_eligible=total,
                usable_gaps=n_all, sampled_gaps=len(n), tnow_empty_count=int((n == 0).sum()),
                tnow_empty_share=float((n == 0).mean()) if n.size else np.nan,
                tnow_context_m=float(1 - n.sum() / k.sum()) if k.sum() else np.nan,
                tnow_recorded_mean=float(n.mean()) if n.size else np.nan,
                tnow_recorded_p05=float(np.quantile(n, 0.05)) if n.size else np.nan)


def diagnose(cfg: dict, ds: str, mech: dict, m: float, seed: int) -> dict:
    mid = mask_id(mech, m, seed)
    dpath = f"{cfg['data_dir']}/{base_of(ds)}.parquet"
    mpath = f"{cfg['mask_dir']}/{base_of(ds)}/{mid}.parquet"
    ensure_mask(mpath)
    ys = _load_series(dpath)
    meta = io.load_mask_meta(mpath)
    recs = io.load_mask(mpath, ys)
    span = span_of(cfg, base_of(ds))
    lo, hi = (0, None) if span is None else span
    ys_span = [y[lo:hi] for y in ys]
    recs_span = [r[lo:hi] for r in recs]
    elig = [np.isfinite(y) for y in ys_span]
    hidden = [e & ~r for e, r in zip(elig, recs_span)]
    n_el = sum(int(e.sum()) for e in elig)
    per_ent = np.array([h.sum() / e.sum() for h, e in zip(hidden, elig) if e.sum()])
    pooled = sum(int(h.sum()) for h in hidden) / n_el if n_el else float("nan")
    prosp = mech.get("calib", "retro") == "prosp"
    row = {"dataset": ds, "mask_id": mid, "mechanism": mech["name"], "direction": mech.get("direction", mech.get("side", "")),
           "b": mech.get("b", ""), "dur": mech.get("dur", ""), "calib": mech.get("calib", "retro"), "m": m, "seed": seed,
           "realised_m": pooled, "m_p05": float(np.quantile(per_ent, 0.05)), "m_p95": float(np.quantile(per_ent, 0.95)),
           "l17_pass": "" if prosp else _l17(meta.get("params", {}), pooled, m),
           "calib_rate": meta.get("params", {}).get("calib_rate", "")}
    row["l21_mismatch"] = l21_mismatch(meta, ys_span, recs_span)
    runs = np.concatenate([_runs(h) for h in hidden]) if hidden else np.zeros(0, int)
    row.update(n_runs=int(runs.size), mean_run=float(runs.mean()) if runs.size else 0.0,
               longest_run=int(runs.max()) if runs.size else 0)
    up = lo_ = 0
    for y, h in zip(ys_span, hidden):
        z = masks.standardise(y)
        up += int((h & (z > 0)).sum())
        lo_ += int((h & (z < 0)).sum())
    tot = max(up + lo_, 1)
    row.update(hidden_high_share=up / tot, hidden_low_share=lo_ / tot)
    # contexts at the scored windows (exactly build_units' sample)
    L, H = per_ds(cfg["L"], ds), per_ds(cfg["H"], ds)
    meta_path = Path(dpath).with_suffix(".json")
    split = resolve_split(cfg, ds, meta_path)
    ents = entity_filter(cfg, ds, meta_path)
    nw = per_ds(cfg["n_windows"], ds)
    wkey = (dpath, ds, L, H, str(split), str(nw), str(cfg.get("window_seed", cfg["run_id"])),
            per_ds(cfg["stride"], ds), None if ents is None else tuple(ents))
    if wkey not in _WINDOWS:
        _WINDOWS.clear()
        _WINDOWS[wkey] = sample_windows(ys, L, H, split, per_ds(cfg["stride"], ds), None if nw == "all" else int(nw),
                                        seed=cfg.get("window_seed", cfg["run_id"]), entities=ents)
    wins = _WINDOWS[wkey]
    n_rec, empty, open_at_origin, n_eligible = [], 0, 0, 0
    for w in wins:
        e_ctx = np.isfinite(ys[w.entity][w.origin - L : w.origin])
        r_ctx = recs[w.entity][w.origin - L : w.origin] & e_ctx
        n_eligible += int(e_ctx.sum())
        k = int(r_ctx.sum())
        n_rec.append(k)
        empty += k == 0
        open_at_origin += bool(e_ctx[-1] and not r_ctx[-1])
    nw_ = max(len(wins), 1)
    row.update(L=L, H=H, n_windows=len(wins), empty_context_share=empty / nw_ if wins else np.nan,
               tfc_context_m=1 - sum(n_rec) / n_eligible if n_eligible else np.nan,
               recorded_per_context_mean=float(np.mean(n_rec)) if n_rec else float("nan"),
               recorded_per_context_p05=float(np.quantile(n_rec, 0.05)) if n_rec else float("nan"),
               open_outage_at_origin_share=open_at_origin / nw_ if wins else np.nan)
    row.update(_gap_stats(recs, ys, L, split, per_ds(cfg.get("tnow_onsets"), ds),
                          (cfg.get("gap_seed", cfg["run_id"]), mid), ents, lo))
    chain = mech["name"] == "M0c-chain"
    row["tfc_stress"] = chain or not wins or row["empty_context_share"] > STRESS_EMPTY_SHARE
    row["tnow_stress"] = chain or not row["sampled_gaps"] or row["tnow_empty_share"] > STRESS_EMPTY_SHARE
    row["stress_test"] = row["tfc_stress"] or row["tnow_stress"]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    rows = []
    for blk in blocks(cfg):
        for ds in (view for ds0 in blk["datasets"] for view in cfg.get("diagnostic_views", {}).get(ds0, [ds0])):
            for mech in blk["mechanisms"]:
                for m in blk["rates"]:
                    for seed in blk["seeds"]:
                        if mask_id(mech, m, seed) in skipped(cfg, base_of(ds)):
                            continue
                        r = diagnose({**cfg, **{k: v for k, v in blk.items() if k not in ("datasets", "mechanisms", "rates", "seeds")}},
                                     ds, mech, m, seed)
                        rows.append(r)
                        print(f"{ds} {r['mask_id']}: m̂ {r['realised_m']:.4f} L17 {r['l17_pass']} L21 {r['l21_mismatch']} "
                              f"empty {r['empty_context_share']:.3f}{' STRESS' if r['stress_test'] else ''} "
                              f"high/low {r['hidden_high_share']:.2f}/{r['hidden_low_share']:.2f}", flush=True)
    df = pd.DataFrame(rows)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    bad17 = df[(df["l17_pass"] == False)]  # noqa: E712 (prospective rows hold "")
    bad21 = df[df["l21_mismatch"].astype(float).fillna(0) > 0]
    print(f"{len(df)} masks; L17 failures {len(bad17)}; L21 mismatches {len(bad21)}; stress tests {int(df['stress_test'].sum())}")
    stress17 = (bad17["mechanism"] == "M0c-chain").sum()
    print(f"L17 failures on M0c-chain (stress only, not a comparator): {stress17}")
    if len(bad17) > stress17 or len(bad21):
        sys.exit(1)


if __name__ == "__main__":
    main()
