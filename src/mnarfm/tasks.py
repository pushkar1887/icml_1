"""Runner tasks (plan.md §7.1, §11 S2). Signature: fn(unit: dict, device: str) -> DataFrame.

T-fc arms (one forward pass each, same windows, plan.md §6.3 and §11.1 G2 diagnostics):
  B0-mnar   NaN context under the MNAR mask (each model's own missing path, §5.5)
  B0-m0     NaN context under the matched-count M0 mask (L18)
  B0-m0b    NaN context with the MNAR context's own runs moved to random places (L18b: same count, same run
            lengths); B0-mnar vs B0-m0b = placement, B0-m0b vs B0-m0 = hole shape (they add up to H1)
  B4-full   the complete context (only raw NaN), the T-fc upper bound
  B0LI-mnar, B0LI-m0, B0LI-m0b  linearly interpolated contexts (impute-then-forecast practice)
  OS-mnar   MNAR context with the oracle (full-context) loc and scale, L7; only for models with
            ``supports_loc_scale``
  OS-scale-mnar  MNAR context with its own recorded loc and the full-context scale: H4 as worded (scale only).
            R014: OS-mnar's full loc carries level information (D1: a few hidden flood hours raise it), which a
            mean-reverting model turns into a large over-forecast (Chronos-2 +219%), so loc and scale are split.
  The oracle statistics always come from the complete context, whether or not B4-full is an arm (R014 bug: without
  a B4-full arm OS-mnar silently used the masked context's own moments, i.e. repeated B0-mnar).
T-now: forecast-into-gap at gap onsets; every missing point of the gap (up to H steps) is scored.
"""

from __future__ import annotations

import functools

import numpy as np
import pandas as pd

from . import io, metrics
from .windows import apply_mask, matched_blocks_context, matched_m0_context


@functools.lru_cache(maxsize=2)
def _model(name: str, device: str):
    from .models import get_model

    return get_model(name, device=device)


@functools.lru_cache(maxsize=4)
def _series(path: str):
    return io.load_series(path)


@functools.lru_cache(maxsize=8)
def _recorded(mask_path: str, series_path: str):
    from .data import ensure_mask

    ensure_mask(mask_path)  # Tier R masks live in the masks release (hash-checked)
    return io.load_mask(mask_path, _series(series_path))


@functools.lru_cache(maxsize=4)
def _ref(path: str) -> dict:
    import json
    from pathlib import Path

    return json.loads(Path(path).read_text())


def resolve_items(spec, kind: str) -> list:
    """Windows / onsets of a unit: an inline list, or ``{"ref": file, "key": k, "lo": i, "hi": j}`` pointing
    into the run's shared windows or onsets file (keeps unit files small at S3 batch 2's scale)."""
    if isinstance(spec, dict):
        return _ref(spec["ref"])[spec["key"]][spec["lo"] : spec["hi"]]
    return spec


def interp_fill(x: np.ndarray) -> np.ndarray:
    """Linear interpolation over recorded points; constant extension at the edges."""
    ok = np.isfinite(x)
    if not ok.any():
        return np.zeros_like(x)
    idx = np.arange(x.size)
    return np.interp(idx, idx[ok], x[ok])


def seed_key(unit: dict):
    """The key every scientific random draw of a unit derives from: the config's ``unit_seed`` (V2, carried in the
    payload as ``seed_key``), else the run ID (V1). With an explicit key, re-running the same configuration under a
    new run ID draws the same matched arms (plan.md §17 Q23)."""
    return (unit.get("payload") or {}).get("seed_key", unit["run_id"])


def echo_task(unit: dict, device: str) -> pd.DataFrame:
    """Trivial task for runner tests and the S0 smoke test (no model)."""
    from .masks import rng_for

    rng = rng_for(seed_key(unit), unit["config_id"], unit["shard_id"])
    return pd.DataFrame({"config_id": [unit["config_id"]], "shard_id": [unit["shard_id"]],
                         "value": [float(rng.standard_normal())], "device": [device]})


def _window_rows(q, y, taus, base: dict) -> dict:
    pl = metrics.pinball(q, y, taus).sum(axis=0)  # (K,) summed over the horizon
    med = q[:, list(np.round(taus, 6)).index(0.5)] if 0.5 in np.round(taus, 6) else q.mean(axis=1)
    return {**base, "sum_abs_y": float(np.abs(y).sum()), **{f"pl_{t:.2f}": float(v) for t, v in zip(taus, pl)},
            "signed_err": float(np.mean(med - y)), "cov80": metrics.coverage(q, y, taus, 0.1, 0.9),
            "crossing": metrics.crossing_share(q), "q": q.astype(np.float32).ravel().tolist()}


def tfc_task(unit: dict, device: str) -> pd.DataFrame:
    p = unit["payload"]
    ys = _series(p["dataset"])
    recs = _recorded(p["mask"], p["dataset"])
    model = _model(p["model"], device)
    L, H, taus = p["L"], p["H"], np.asarray(p["taus"], float)
    arms = list(p.get("arms", ["B0-mnar", "B0-m0", "B4-full", "B0LI-mnar", "B0LI-m0", "OS-mnar"]))
    if not model.supports_loc_scale:
        arms = [a for a in arms if not a.startswith("OS-")]
    ctx = {a: [] for a in arms}
    oracle = any(a.startswith("OS-") for a in arms)
    full = []  # the complete contexts, the source of every oracle statistic
    meta = []
    blocks = any(a.endswith("-m0b") for a in arms)
    for e, o in resolve_items(p["windows"], "windows"):
        y = ys[e]
        c = y[o - L : o]
        elig = np.isfinite(c)
        rec = recs[e][o - L : o] & elig
        rec0 = matched_m0_context(rec, elig, seed=(seed_key(unit), p["mask"]), window_key=(e, o))
        views = {"B0-mnar": lambda: apply_mask(c, rec), "B0-m0": lambda: apply_mask(c, rec0),
                 "B4-full": lambda: apply_mask(c, elig), "OS-mnar": lambda: apply_mask(c, rec),
                 "OS-scale-mnar": lambda: apply_mask(c, rec),
                 "B0LI-mnar": lambda: interp_fill(apply_mask(c, rec)), "B0LI-m0": lambda: interp_fill(apply_mask(c, rec0))}
        if blocks:
            rec_b = matched_blocks_context(rec, elig, seed=(seed_key(unit), p["mask"]), window_key=(e, o))
            views["B0-m0b"] = lambda: apply_mask(c, rec_b)
            views["B0LI-m0b"] = lambda: interp_fill(apply_mask(c, rec_b))
        for a in arms:
            ctx[a].append(views[a]())
        if oracle:
            full.append(views["B4-full"]())
        q99 = float(np.nanquantile(y, 0.99))
        meta.append({"entity": e, "origin": o, "n_missing_ctx": int((elig & ~rec).sum()),
                     "extreme": bool(np.nanmax(y[o : o + H]) > q99), "target": y[o : o + H]})
    bs = p.get("batch_size")
    rows = []
    for a in arms:
        x = np.stack(ctx[a])
        ls = None
        if a.startswith("OS-"):
            ls = model.own_loc_scale(np.stack(full))
            if a == "OS-scale-mnar":  # H4 as worded: the recorded loc, the full-context scale
                ls = np.stack([model.own_loc_scale(x)[:, 0], ls[:, 1]], axis=-1)
        q = model.predict_quantiles(x, H, taus, loc_scale=ls, batch_size=bs)
        for i, m in enumerate(meta):
            base = {"run_id": unit["run_id"], "config_id": unit["config_id"], "arm": a, "model": p["model"],
                    "mask": p["mask"], "entity": m["entity"], "origin": m["origin"],
                    "n_missing_ctx": m["n_missing_ctx"], "extreme": m["extreme"]}
            rows.append(_window_rows(q[i], m["target"], taus, base))
    return pd.DataFrame(rows)


def tnow_task(unit: dict, device: str) -> pd.DataFrame:
    """Forecast-into-gap: origin = gap onset, context [o-L, o) under the same mask, horizon = gap
    length (capped at H). Scored on each missing point; stores quantiles for CPU post-processing
    (PIT, B1 oracle-pi tilt, L11 mass)."""
    p = unit["payload"]
    ys = _series(p["dataset"])
    recs = _recorded(p["mask"], p["dataset"])
    model = _model(p["model"], device)
    L, H, taus = p["L"], p["H"], np.asarray(p["taus"], float)
    x, meta = [], []
    for e, o, h in resolve_items(p["onsets"], "onsets"):
        x.append(apply_mask(ys[e][o - L : o], recs[e][o - L : o]))
        meta.append((e, o, min(h, H)))
    q = model.predict_quantiles(np.stack(x), H, taus, batch_size=p.get("batch_size"))
    rows = []
    for i, (e, o, h) in enumerate(meta):
        for s in range(h):
            yt = ys[e][o + s]
            rows.append({"run_id": unit["run_id"], "config_id": unit["config_id"], "model": p["model"],
                         "mask": p["mask"], "entity": e, "onset": o, "step": s, "t": o + s, "y": float(yt),
                         "q": q[i, s].astype(np.float32).tolist()})
    return pd.DataFrame(rows)


def dispatch_task(unit: dict, device: str) -> pd.DataFrame:
    """Route a unit to tfc_task or tnow_task by ``payload["task"]`` (one queue, one model load)."""
    return {"tfc": tfc_task, "tnow": tnow_task}[unit["payload"]["task"]](unit, device)
