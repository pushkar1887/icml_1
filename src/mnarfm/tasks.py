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

V2 additions (plan.md §7.1, §2.3, §2.4; S0 2026-12-14):
  B0-offedge  arm C′: the MNAR context's runs (edge runs included) moved to random interior places (``windows.
            offedge_blocks_context``); with A = B4-full, B = B0-m0, C = B0-m0b, D = B0-mnar this completes H1's
            four-arm decomposition (amount B − A, structure C − B, placement D − C, edge C − C′). Under an M0b mask,
            D vs C is the placebo.
  MC arms   ``<context>+<covariates>``, context one of B4-full / B0-m0 / B0-mnar (T-fc) or full / m0 / m0b / mnar
            (T-now), covariates (the panel's other channels, past only; ``payload["covariates"]``):
              rec    as recorded (raw NaN only)              m4b    in the target's own outages (M4b, H12 arm F)
              m4     own missingness driven by the target's value (M4: rate m, the mask's direction and b)
              shuf   each channel's context values permuted in time (R24: shuffled)
              shift  the channels ``shift`` steps earlier (R24: time-misaligned)
              irr    synthetic AR(1) channels with each channel's mean, sd and lag-1 autocorrelation over its
                     CALIBRATION period (plan.md §20 G2 decision 5: not the window's own context, whose level and
                     spread carried information) and the window's raw-NaN pattern (R24: irrelevant)
            ``shuf`` keeps the window's own level and spread: it destroys the time alignment only.
  MV arms   ``MV-full``, ``MV-m0``, ``MV-mnar`` (+ ``-ci``): the whole panel (target + ``payload["panel"]`` channels)
            under its own masks (each channel's U mask; MV-m0: each channel's matched-count M0), forecast jointly
            (``-ci``: channel-independent), scored per channel (rows carry ``channel``).
  T-now arms (``payload["arms"]``, default ``["mnar"]`` = V1): fixed target, different histories (H4d): ``full``,
            ``m0``, ``m0b``, ``mnar`` contexts before the same gap; MC suffixes as above.
  tnow_retro the two-sided track (two-sided imputers only): a window [o − L, o + H + R) under the mask, imputed with
            ``impute_quantiles``; the gap's points are scored (``payload["retro_after"]`` = R, default H).

L22 "hidden values stay hidden" (``leak_check``): a U-mode tfc / tnow / tnow_retro unit (``payload["inner_task"]``) run
on the true series, with every scored target point replaced by a sentinel (P1: no arm may change) and, in addition,
every context point the mask hides (P2: the arms whose context is the unit's own mask may not change).
"""

from __future__ import annotations

import contextlib
import functools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import io, metrics
from .windows import (apply_mask, matched_blocks_context, matched_m0_context, offedge_blocks_context,
                      same_outage_covariates)


@functools.lru_cache(maxsize=2)
def _model_cached(name: str, device: str, kw: str):
    from .models import get_model

    return get_model(name, device=device, **json.loads(kw))


def _model(name: str, device: str, kwargs: dict | None = None):
    """A model by registry name; ``kwargs`` (e.g. a trained control's ``checkpoint``, seasonal-naive's ``season``)
    are part of the cache key."""
    return _model_cached(name, device, json.dumps(kwargs or {}, sort_keys=True))


@functools.lru_cache(maxsize=4)
def _load_series(path: str):
    return io.load_series(path)


_SERIES_OVERRIDE: dict[str, list] = {}  # set only inside ``_override_series`` (the L22 leak check)


def _series(path: str):
    if path in _SERIES_OVERRIDE:
        return _SERIES_OVERRIDE[path]
    return _load_series(path)


@contextlib.contextmanager
def _override_series(path: str, ys: list):
    """Every task reading ``path`` sees ``ys`` instead of the stored series, until the block exits."""
    _SERIES_OVERRIDE[path] = ys
    try:
        yield
    finally:
        _SERIES_OVERRIDE.pop(path, None)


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


# --- MC covariates (plan.md §2.3; H12 with the R24 controls) ------------------------------------------------
COV_KINDS = ("rec", "m4b", "m4", "shuf", "shift", "irr", "fut", "futown", "futperm", "futswap")
FUTURE_KINDS = ("fut", "futown", "futperm", "futswap")  # the channels are also known over [o, o + H) (R023, D0-VAR)
# Delivered-vs-read check (S2, §19 2026-12-24): ``futperm`` permutes each channel's horizon block in time within the
# window (same values, so the same horizon mean and sd; a model that reads the horizon values must change);
# ``futswap`` gives each onset the horizon block of another onset of the unit (a seeded derangement).


def split_arm(arm: str) -> tuple[str, str | None]:
    """'B0-mnar+m4b' -> ('B0-mnar', 'm4b'); 'B0-mnar' -> ('B0-mnar', None)."""
    base, _, cov = arm.partition("+")
    if cov and cov not in COV_KINDS:
        raise ValueError(f"arm {arm!r}: covariate kind must be one of {COV_KINDS}")
    return base, (cov or None)


@functools.lru_cache(maxsize=16)
def _m4_mask(mask_path: str, series_path: str, entity: int, n_cov: int, seed_key: str):
    """M4 covariate mask of one target entity over its whole series, from the mask's own m, direction and b."""
    from .masks import M2B_TRIGGERS, m4_cross_channel

    meta = io.load_mask_meta(mask_path)
    d = meta.get("direction")
    if meta["mechanism"] == "M2b":
        d = M2B_TRIGGERS[d or "up"]
    b = float(meta.get("b", 1.5))
    if d not in ("up", "down", "polar") or not np.isfinite(b):
        raise ValueError(f"M4 arm needs a finite-strength up/down/polar mask, got {meta['mechanism']} {d} b={b}")
    y = _series(series_path)[entity]
    rec, _ = m4_cross_channel(y, n_cov, float(meta["m"]), seed=(json.loads(seed_key), mask_path), direction=d, b=b,
                              key=(entity,), link=meta.get("link", "logistic"))
    return rec


@functools.lru_cache(maxsize=None)
def _meta(path: str) -> dict:
    return io.load_mask_meta(path)  # the json beside a parquet file (series or mask)


def _calibration_values(path: str, c: int) -> np.ndarray:
    """Channel ``c`` of ``path`` over its calibration period: ``split_index["calibration"]``; with grouped splits (D8,
    D10) the group named by the entity-name prefix; D12: the whole ``anomaly-free/<sensor>`` recording of the same
    sensor. Else (entity splits, no split) the channel's whole series."""
    ys = _series(path)
    meta = _meta(path)
    names = meta.get("entities") or meta.get("entity_names") or []
    split = meta.get("split_index") or {}
    name = str(names[c]) if names else ""
    span = split.get("calibration")
    if span is None:
        span = (split.get(name.split("/")[0]) or {}).get("calibration") if "/" in name else None
    if span is not None:
        return ys[c][span[0] : span[1]]
    twin = "anomaly-free/" + name.split("/")[-1]
    if not split and twin in names:
        return ys[names.index(twin)]
    return ys[c]


@functools.lru_cache(maxsize=None)
def _calibration_moments(path: str, c: int) -> tuple[float, float, float]:
    """(mean, sd with ddof 0, lag-1 autocorrelation) of channel ``c``'s recorded calibration values (the ``irr``
    control). A channel with nothing recorded there uses its whole series."""
    x = np.asarray(_calibration_values(path, c), float)
    if not np.isfinite(x).any():
        x = np.asarray(_series(path)[c], float)
    ok = np.isfinite(x)
    if not ok.any():
        return 0.0, 1.0, 0.0
    mu, sd = float(x[ok].mean()), float(x[ok].std())
    if not (np.isfinite(sd) and sd > 0):
        sd = 1.0
    pair = ok[1:] & ok[:-1]
    phi = 0.0
    if pair.sum() > 2:
        a, b = x[1:][pair], x[:-1][pair]
        if a.std() > 0 and b.std() > 0:
            phi = float(np.corrcoef(a, b)[0, 1])
    return mu, sd, float(np.clip(np.nan_to_num(phi), -0.99, 0.99))


def _irrelevant(cov: np.ndarray, rng, moments) -> np.ndarray:
    """Synthetic AR(1) channels (R24 'irrelevant') with ``moments`` = (mean, sd, lag-1 autocorrelation) per channel,
    taken from the calibration period, and the window's raw-NaN pattern. A channel with fewer than 3 recorded context
    points stays all-NaN and draws nothing."""
    out = np.full_like(cov, np.nan)
    for c, (x, (mu, sd, phi)) in enumerate(zip(cov, moments)):
        ok = np.isfinite(x)
        if ok.sum() < 3:
            continue
        e = rng.standard_normal(x.size) * np.sqrt(1 - phi**2)
        z = np.empty(x.size)
        z[0] = rng.standard_normal()
        for t in range(1, x.size):
            z[t] = phi * z[t - 1] + e[t]
        out[c] = np.where(ok, mu + sd * z, np.nan)
    return out


def covariate_context(p: dict, unit: dict, kind: str, e: int, o: int, target_hidden: np.ndarray, L: int) -> np.ndarray:
    """(C, L) covariate context of window (e, o) for one covariate condition (past only: steps [o − L, o))."""
    cv = p["covariates"]
    path = cv.get("file") or p["dataset"]
    src = _series(path)
    chans = cv["of"][str(e)]
    if kind == "shift":
        sh = int(cv.get("shift", 4 * L))
        lo, hi = o - L - sh, o - sh
        if lo < 0:
            return np.full((len(chans), L), np.nan)
    else:
        lo, hi = o - L, o
    cov = np.stack([src[c][lo:hi] for c in chans]).astype(float)
    elig = np.isfinite(cov)
    key = (seed_key(unit), p["mask"])
    if kind in ("rec", "shift"):
        return cov
    if kind == "m4b":
        return np.where(same_outage_covariates(target_hidden, elig, float(cv.get("m4b_share", 1.0)), key, (e, o)), cov, np.nan)
    if kind == "m4":
        rec = _m4_mask(p["mask"], p["dataset"], e, len(chans), json.dumps(seed_key(unit)))[:, o - L : o]
        return np.where(rec & elig, cov, np.nan)
    from .masks import rng_for

    rng = rng_for(*key, kind, e, o)
    if kind == "shuf":
        return np.stack([x[rng.permutation(L)] for x in cov])
    return _irrelevant(cov, rng, [_calibration_moments(path, c) for c in chans])  # irr


def future_covariate_context(p: dict, kind: str, e: int, o: int, L: int, H: int) -> tuple[np.ndarray, np.ndarray]:
    """(past (C, L), future (C, H)) covariate blocks of window (e, o) for a known-future kind (R023):
    ``fut``    the channels as recorded in their file, over [o − L, o + H) (NaN past the series end);
    ``futown`` the same, masked by the channels' own mask ``p["covariates"]["mask"]`` (MV: each channel loses the
               points its own mechanism hides, in the context and over the horizon);
    ``futperm`` ``fut`` with each channel's horizon block permuted in time (seeded per window);
    ``futswap`` ``fut`` here; ``tnow_task`` then swaps the horizon blocks between the unit's onsets."""
    cv = p["covariates"]
    path = cv.get("file") or p["dataset"]
    src = _series(path)
    chans = cv["of"][str(e)]
    full = np.full((len(chans), L + H), np.nan)
    for i, c in enumerate(chans):
        seg = np.asarray(src[c][o - L : o + H], float)
        full[i, : seg.size] = seg
    if kind == "futown":
        recs = _recorded(cv["mask"], path)
        for i, c in enumerate(chans):
            r = recs[c][o - L : o + H]
            full[i, : r.size] = np.where(r, full[i, : r.size], np.nan)
    if kind == "futperm":
        from .masks import rng_for

        rng = rng_for(p.get("seed_key", "V2"), p["mask"], "futperm", e, o)
        full[:, L:] = np.stack([x[rng.permutation(H)] for x in full[:, L:]])
    return full[:, :L], full[:, L:]


def swap_future_blocks(fut: list, key) -> list:
    """Each onset gets another onset's horizon block: a seeded derangement (no block stays in place when n >= 2)."""
    from .masks import rng_for

    n = len(fut)
    if n < 2:
        raise ValueError("futswap needs at least two onsets in the unit")
    order = rng_for(*key, "futswap").permutation(n)
    out = list(fut)
    for i in range(n):
        out[order[i]] = fut[order[(i + 1) % n]]
    return out


def _predict(model, x, H, taus, bs, ls=None, cov=None, fut=None):
    if cov is None:
        return model.predict_quantiles(x, H, taus, loc_scale=ls, batch_size=bs)
    if fut is None:
        return model.predict_quantiles(x, H, taus, loc_scale=ls, batch_size=bs, covariates=cov)
    return model.predict_quantiles(x, H, taus, loc_scale=ls, batch_size=bs, covariates=cov, future_covariates=fut)


def tfc_task(unit: dict, device: str) -> pd.DataFrame:
    p = unit["payload"]
    if p.get("mode") == "MV":
        return tfc_mv_task(unit, device)
    ys = _series(p["dataset"])
    recs = _recorded(p["mask"], p["dataset"])
    model = _model(p["model"], device, p.get("model_kwargs"))
    L, H, taus = p["L"], p["H"], np.asarray(p["taus"], float)
    arms = list(p.get("arms", ["B0-mnar", "B0-m0", "B4-full", "B0LI-mnar", "B0LI-m0", "OS-mnar"]))
    if not model.supports_loc_scale:
        arms = [a for a in arms if not a.startswith("OS-")]
    if not model.supports_covariates:
        arms = [a for a in arms if "+" not in a]
    covs = {a: [] for a in arms if "+" in a}
    ctx = {a: [] for a in arms}
    oracle = any(a.startswith("OS-") for a in arms)
    full = []  # the complete contexts, the source of every oracle statistic
    meta = []
    blocks = any(split_arm(a)[0].endswith("-m0b") for a in arms)
    for e, o in resolve_items(p["windows"], "windows"):
        y = ys[e]
        c = y[o - L : o]
        elig = np.isfinite(c)
        rec = recs[e][o - L : o] & elig
        rec0 = matched_m0_context(rec, elig, seed=(seed_key(unit), p["mask"]), window_key=(e, o))
        views = {"B0-mnar": lambda: apply_mask(c, rec), "B0-m0": lambda: apply_mask(c, rec0),
                 "B4-full": lambda: apply_mask(c, elig), "OS-mnar": lambda: apply_mask(c, rec),
                 "OS-scale-mnar": lambda: apply_mask(c, rec),
                 "B0LI-mnar": lambda: interp_fill(apply_mask(c, rec)), "B0LI-m0": lambda: interp_fill(apply_mask(c, rec0)),
                 "B0-offedge": lambda: apply_mask(c, offedge_blocks_context(rec, elig, seed=(seed_key(unit), p["mask"]),
                                                                            window_key=(e, o)))}
        if blocks:
            rec_b = matched_blocks_context(rec, elig, seed=(seed_key(unit), p["mask"]), window_key=(e, o))
            views["B0-m0b"] = lambda: apply_mask(c, rec_b)
            views["B0LI-m0b"] = lambda: interp_fill(apply_mask(c, rec_b))
        for a in arms:
            base, kind = split_arm(a)
            ctx[a].append(views[base]())
            if kind is not None:
                covs[a].append(covariate_context(p, unit, kind, e, o, elig & ~rec, L))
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
        q = _predict(model, x, H, taus, bs, ls, np.stack(covs[a]) if a in covs else None)
        for i, m in enumerate(meta):
            base = {"run_id": unit["run_id"], "config_id": unit["config_id"], "arm": a, "model": p["model"],
                    "mask": p["mask"], "entity": m["entity"], "origin": m["origin"],
                    "n_missing_ctx": m["n_missing_ctx"], "extreme": m["extreme"]}
            rows.append(_window_rows(q[i], m["target"], taus, base))
    return pd.DataFrame(rows)


def tfc_mv_task(unit: dict, device: str) -> pd.DataFrame:
    """MV mode (plan.md §2.3): the panel of window (e, o) — e and ``payload["panel"]["of"][e]`` — every channel under its
    own U mask (MV-mnar), its own matched-count M0 (MV-m0) or full (MV-full), forecast jointly (``-ci``: each channel
    alone), scored per channel whose target is fully recorded. Identical panels at one origin are forecast once."""
    p = unit["payload"]
    ys = _series(p["dataset"])
    recs = _recorded(p["mask"], p["dataset"])
    model = _model(p["model"], device, p.get("model_kwargs"))
    L, H, taus = p["L"], p["H"], np.asarray(p["taus"], float)
    arms = list(p.get("arms", ["MV-full", "MV-m0", "MV-mnar"]))
    if not model.supports_multivariate:
        arms = [a for a in arms if a.endswith("-ci")]
    seen, panels, meta = set(), [], []
    for e, o in resolve_items(p["windows"], "windows"):
        chans = [e] + [c for c in p["panel"]["of"][str(e)] if c != e]
        key = (tuple(sorted(chans)), o)
        if key in seen:
            continue
        seen.add(key)
        panels.append((chans, o))
        meta.append({"entity": e, "origin": o})
    if not panels:
        return pd.DataFrame()
    rows = []
    for a in arms:
        base = a[:-3] if a.endswith("-ci") else a
        xs = []
        for chans, o in panels:
            x = []
            for c in chans:
                ctx = ys[c][o - L : o]
                el = np.isfinite(ctx)
                rec = recs[c][o - L : o] & el
                if base == "MV-m0":
                    rec = matched_m0_context(rec, el, seed=(seed_key(unit), p["mask"]), window_key=(c, o))
                elif base == "MV-full":
                    rec = el
                x.append(apply_mask(ctx, rec))
            xs.append(x)
        sizes = {len(x) for x in xs}
        q_all = {}
        for n_ch in sizes:  # panels of one size are batched together
            idx = [i for i, x in enumerate(xs) if len(x) == n_ch]
            q = model.predict_quantiles_mv(np.stack([np.stack(xs[i]) for i in idx]), H, taus,
                                           batch_size=p.get("batch_size"), joint=not a.endswith("-ci"))
            q_all.update(zip(idx, q))
        for i, (chans, o) in enumerate(panels):
            for j, c in enumerate(chans):
                tgt = ys[c][o : o + H]
                if not np.isfinite(tgt).all():
                    continue
                base_row = {"run_id": unit["run_id"], "config_id": unit["config_id"], "arm": a, "model": p["model"],
                            "mask": p["mask"], "entity": meta[i]["entity"], "channel": c, "origin": o,
                            "n_missing_ctx": int((np.isfinite(ys[c][o - L : o]) & ~recs[c][o - L : o]).sum()),
                            "extreme": False}
                rows.append(_window_rows(q_all[i][j], tgt, taus, base_row))
    return pd.DataFrame(rows)


def tnow_task(unit: dict, device: str) -> pd.DataFrame:
    """Forecast-into-gap: origin = gap onset, context [o-L, o) under the same mask, horizon = gap
    length (capped at H). Scored on each missing point; stores quantiles for CPU post-processing
    (PIT, B1 oracle-pi tilt, L11 mass).

    ``payload["arms"]`` (default ``["mnar"]``, V1's only arm): the same gap's targets after different contexts —
    ``full`` (every eligible point), ``m0`` (matched count, random places), ``m0b`` (shape-matched runs), ``mnar``
    (the mask): H4d, fixed target with different histories. ``+rec`` / ``+m4b`` / ``+m4`` / ``+shuf`` / ``+shift`` /
    ``+irr`` add covariates (MC mode); ``+fut`` / ``+futown`` also give them over the horizon (known-future, R023)."""
    p = unit["payload"]
    ys = _series(p["dataset"])
    recs = _recorded(p["mask"], p["dataset"])
    model = _model(p["model"], device, p.get("model_kwargs"))
    L, H, taus = p["L"], p["H"], np.asarray(p["taus"], float)
    arms = list(p.get("arms", ["mnar"]))
    if not model.supports_covariates:
        arms = [a for a in arms if "+" not in a]
    if not getattr(model, "supports_future_covariates", False):
        arms = [a for a in arms if split_arm(a)[1] not in FUTURE_KINDS]
    onsets = resolve_items(p["onsets"], "onsets")
    rows = []
    for a in arms:
        base, kind = split_arm(a)
        x, cov, fut, meta = [], [], [], []
        for e, o, h in onsets:
            c = ys[e][o - L : o]
            el = np.isfinite(c)
            rec = recs[e][o - L : o] & el
            key = (seed_key(unit), p["mask"])
            if base == "full":
                r = el
            elif base == "m0":
                r = matched_m0_context(rec, el, seed=key, window_key=("tnow", e, o))
            elif base == "m0b":
                r = matched_blocks_context(rec, el, seed=key, window_key=("tnow", e, o))
            elif base == "mnar":
                r = rec
            else:
                raise ValueError(f"T-now arm {a!r}")
            x.append(apply_mask(c, r))
            if kind in FUTURE_KINDS:
                pc, fc = future_covariate_context(p, kind, e, o, L, H)
                cov.append(pc)
                fut.append(fc)
            elif kind is not None:
                cov.append(covariate_context(p, unit, kind, e, o, el & ~rec, L))
            meta.append((e, o, min(h, H)))
        if kind == "futswap":
            fut = swap_future_blocks(fut, (seed_key(unit), p["mask"]))
        q = _predict(model, np.stack(x), H, taus, p.get("batch_size"), cov=np.stack(cov) if cov else None,
                     fut=np.stack(fut) if fut else None)
        for i, (e, o, h) in enumerate(meta):
            for s in range(h):
                rows.append({"run_id": unit["run_id"], "config_id": unit["config_id"], "model": p["model"],
                             "mask": p["mask"], "arm": a, "entity": e, "onset": o, "step": s, "t": o + s,
                             "y": float(ys[e][o + s]), "q": q[i, s].astype(np.float32).tolist()})
    return pd.DataFrame(rows)


def tnow_retro_task(unit: dict, device: str) -> pd.DataFrame:
    """Two-sided (retrospective) T-now track (plan.md §7.1): the window [o − L, o + H + R) under the mask (NaN past
    the series end) is imputed by a two-sided model; the gap's points (up to H) are scored. Ranked only against other
    two-sided methods."""
    p = unit["payload"]
    ys = _series(p["dataset"])
    recs = _recorded(p["mask"], p["dataset"])
    model = _model(p["model"], device, p.get("model_kwargs"))
    if not model.supports_retrospective:
        raise ValueError(f"{p['model']} has no two-sided path; it belongs to the causal track only")
    L, H, taus = p["L"], p["H"], np.asarray(p["taus"], float)
    R = int(p.get("retro_after", H))
    W = L + H + R
    x, meta = [], []
    for e, o, h in resolve_items(p["onsets"], "onsets"):
        seg = np.full(W, np.nan)
        y, r = ys[e][o - L : o - L + W], recs[e][o - L : o - L + W]
        seg[: y.size] = apply_mask(y, r)
        x.append(seg)
        meta.append((e, o, min(h, H)))
    q = model.impute_quantiles(np.stack(x), taus, batch_size=p.get("batch_size"))
    rows = []
    for i, (e, o, h) in enumerate(meta):
        for s in range(h):
            rows.append({"run_id": unit["run_id"], "config_id": unit["config_id"], "model": p["model"],
                         "mask": p["mask"], "arm": "retro", "entity": e, "onset": o, "step": s, "t": o + s,
                         "y": float(ys[e][o + s]), "q": q[i, L + s].astype(np.float32).tolist()})
    return pd.DataFrame(rows)


# --- L22 "hidden values stay hidden" (model-agnostic leakage check) -----------------------------------------------
LEAK_SENTINEL = 1e3  # replaced value: y + LEAK_SENTINEL * (sd of the entity + 1)
LEAK_TOL = 1e-2  # in window sds: float noise reaches ~2e-3 relative, a leaked sentinel moves a forecast by >> 1
LEAK_P2_ARMS = {"tfc": ("B0-mnar", "B0LI-mnar"), "tnow": ("mnar",), "tnow_retro": ("retro",)}
LEAK_COLUMNS = ["run_id", "config_id", "model", "dataset", "mask", "inner_task", "pass", "arm", "n_rows", "max_dev",
                "in_scope", "ok"]


def _leak_spans(p: dict, inner: str, item) -> tuple[int, int, range, range]:
    """(entity, origin, scored target steps, context steps the model is given) of one window or onset."""
    L, H = int(p["L"]), int(p["H"])
    e, o = int(item[0]), int(item[1])
    if inner == "tfc":
        return e, o, range(o, o + H), range(o - L, o)
    end = o + H + int(p.get("retro_after", H)) if inner == "tnow_retro" else o
    return e, o, range(o, o + min(int(item[2]), H)), range(o - L, end)


def _leak_groups(spans: list) -> list[list[int]]:
    """Item indices split so that no item's scored targets lie in another item's context within a group (windows of one
    unit may overlap: the sentinel in one window's target would then be a legitimate change of the next one's context)."""
    def meets(a: range, b: range) -> bool:
        return a.start < b.stop and b.start < a.stop

    groups: list[list[int]] = []
    for i, (e, _, tgt, ctx) in enumerate(spans):
        for g in groups:
            if not any(spans[j][0] == e and (meets(tgt, spans[j][3]) or meets(spans[j][2], ctx)) for j in g):
                g.append(i)
                break
        else:
            groups.append([i])
    return groups


def _sentinel_series(ys: list, spans: list, recs: list | None) -> list:
    """A copy of ``ys`` with the sentinel at the finite scored target points of ``spans`` (P1) and, with ``recs``, also
    at the finite context points the mask hides (P2)."""
    out = list(ys)
    for e, _, tgt, ctx in spans:
        if out[e] is ys[e]:
            out[e] = ys[e].copy()
        idx = np.arange(tgt.start, min(tgt.stop, ys[e].size))
        if recs is not None:
            c = np.arange(max(ctx.start, 0), min(ctx.stop, ys[e].size))
            idx = np.union1d(idx, c[~recs[e][c]])
        idx = idx[np.isfinite(ys[e][idx])]
        out[e][idx] = ys[e][idx] + LEAK_SENTINEL * (float(np.nanstd(ys[e])) + 1.0)
    return out


def leak_check_task(unit: dict, device: str) -> pd.DataFrame:
    """L22: run ``payload["inner_task"]`` on the true series (orig), with the scored targets replaced by a sentinel
    (P1) and with the mask-hidden context points replaced too (P2), and compare the quantiles row by row, in units of
    the window's context sd. P1 must leave every arm unchanged; P2 the arms in ``LEAK_P2_ARMS`` (the other arms read
    the complete context or a different mask and are reported with ``in_scope`` False). U mode only."""
    p = unit["payload"]
    inner = p["inner_task"]
    if inner not in LEAK_P2_ARMS:
        raise ValueError(f"leak_check: inner_task must be one of {tuple(LEAK_P2_ARMS)}, got {inner!r}")
    if p.get("covariates") or p.get("mode") == "MV" or any("+" in a or a.startswith("MV") for a in p.get("arms") or []):
        raise ValueError("leak_check: covariate and MV units are out of scope (U mode only)")
    run = {"tfc": tfc_task, "tnow": tnow_task, "tnow_retro": tnow_retro_task}[inner]
    kind = "windows" if inner == "tfc" else "onsets"
    key = ["arm", "entity", "origin"] if inner == "tfc" else ["arm", "entity", "onset", "step"]
    path = p["dataset"]
    ys = _series(path)
    recs = _recorded(p["mask"], path)
    items = resolve_items(p[kind], kind)
    spans = [_leak_spans(p, inner, it) for it in items]
    scale = {}
    for e, o, _, _ in spans:
        ctx = ys[e][max(o - int(p["L"]), 0) : o]
        sd = float(np.nanstd(ctx)) if np.isfinite(ctx).any() else 0.0
        scale[e, o] = sd if sd > 0 else 1.0
    devs: dict[tuple[str, str], list] = {}
    for group in _leak_groups(spans):
        g_spans = [spans[i] for i in group]
        inner_unit = {**unit, "payload": {**p, "task": inner, kind: [items[i] for i in group]}}
        orig = run(inner_unit, device)
        for name, hide in (("P1", None), ("P2", recs)):
            with _override_series(path, _sentinel_series(ys, g_spans, hide)):
                other = run(inner_unit, device)
            if len(orig) != len(other) or (len(orig) and not orig[key].equals(other[key])):
                raise RuntimeError(f"leak_check {name}: the rows differ from the original pass")
            for row, q in zip(orig.to_dict("records"), other["q"] if len(other) else []):
                a, b = np.asarray(row["q"], float), np.asarray(q, float)
                same = (a == b) | (np.isnan(a) & np.isnan(b))
                with np.errstate(invalid="ignore"):
                    d = np.where(same, 0.0, np.abs(a - b))
                o = int(row["origin" if inner == "tfc" else "onset"])
                dev = float(np.where(np.isnan(d), np.inf, d).max()) / scale[int(row["entity"]), o]
                devs.setdefault((name, row["arm"]), []).append(dev)
    out = []
    for (name, arm), d in sorted(devs.items()):
        worst = float(max(d))
        out.append({"run_id": unit["run_id"], "config_id": unit["config_id"], "model": p["model"],
                    "dataset": Path(path).stem, "mask": p["mask"], "inner_task": inner, "pass": name, "arm": arm,
                    "n_rows": len(d), "max_dev": worst,
                    "in_scope": name == "P1" or arm in LEAK_P2_ARMS[inner], "ok": worst <= LEAK_TOL})
    return pd.DataFrame(out, columns=LEAK_COLUMNS)


def dispatch_task(unit: dict, device: str) -> pd.DataFrame:
    """Route a unit by ``payload["task"]`` (one queue, one model load): tfc (U, MC, MV), tnow, tnow_retro,
    leak_check (L22), control_timing."""
    task = unit["payload"]["task"]
    if task == "control_timing":  # trained-control timing smoke (S2): mnarfm.controls.timing
        from .controls.timing import control_timing_task

        return control_timing_task(unit, device)
    return {"tfc": tfc_task, "tnow": tnow_task, "tnow_retro": tnow_retro_task,
            "leak_check": leak_check_task}[task](unit, device)
