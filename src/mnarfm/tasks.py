"""Runner tasks (plan.md §7.1, §11 S2). Signature: fn(unit: dict, device: str) -> DataFrame.

T-fc arms (one forward pass each, same windows, plan.md §6.3 and §11.1 G2 diagnostics):
  B0-mnar   NaN context under the MNAR mask (each model's own missing path, §5.5)
  B0-m0     NaN context under the matched-count M0 mask (L18)
  B4-full   the complete context (only raw NaN), the T-fc upper bound
  B0LI-mnar, B0LI-m0  linearly interpolated contexts (impute-then-forecast practice)
  OS-mnar   MNAR context with the oracle (full-context) loc/scale, H4 / L7; only for models
            with ``supports_loc_scale``
T-now: forecast-into-gap at gap onsets; every missing point of the gap (up to H steps) is scored.
"""

from __future__ import annotations

import functools

import numpy as np
import pandas as pd

from . import io, metrics
from .windows import apply_mask, matched_m0_context


@functools.lru_cache(maxsize=2)
def _model(name: str, device: str):
    from .models import get_model

    return get_model(name, device=device)


@functools.lru_cache(maxsize=4)
def _series(path: str):
    return io.load_series(path)


@functools.lru_cache(maxsize=8)
def _recorded(mask_path: str, series_path: str):
    return io.load_mask(mask_path, _series(series_path))


def interp_fill(x: np.ndarray) -> np.ndarray:
    """Linear interpolation over recorded points; constant extension at the edges."""
    ok = np.isfinite(x)
    if not ok.any():
        return np.zeros_like(x)
    idx = np.arange(x.size)
    return np.interp(idx, idx[ok], x[ok])


def echo_task(unit: dict, device: str) -> pd.DataFrame:
    """Trivial task for runner tests and the S0 smoke test (no model)."""
    from .masks import rng_for

    rng = rng_for(unit["run_id"], unit["config_id"], unit["shard_id"])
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
    meta = []
    for e, o in p["windows"]:
        y = ys[e]
        c = y[o - L : o]
        elig = np.isfinite(c)
        rec = recs[e][o - L : o] & elig
        rec0 = matched_m0_context(rec, elig, seed=(unit["run_id"], p["mask"]), window_key=(e, o))
        views = {"B0-mnar": apply_mask(c, rec), "B0-m0": apply_mask(c, rec0), "B4-full": apply_mask(c, elig),
                 "B0LI-mnar": interp_fill(apply_mask(c, rec)), "B0LI-m0": interp_fill(apply_mask(c, rec0)),
                 "OS-mnar": apply_mask(c, rec)}
        for a in arms:
            ctx[a].append(views[a])
        q99 = float(np.nanquantile(y, 0.99))
        meta.append({"entity": e, "origin": o, "n_missing_ctx": int((elig & ~rec).sum()),
                     "extreme": bool(np.nanmax(y[o : o + H]) > q99), "target": y[o : o + H]})
    bs = p.get("batch_size")
    rows = []
    for a in arms:
        x = np.stack(ctx[a])
        ls = model.own_loc_scale(np.stack(ctx["B4-full"] if "B4-full" in ctx else ctx[a])) if a.startswith("OS-") else None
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
    for e, o, h in p["onsets"]:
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
