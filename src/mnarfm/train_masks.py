"""Training and validation masks for the trained controls, generated on the fly from a test mask's mechanism spec.

The frozen bank of the Tier R sets holds masks on the test span only, so a control cannot train on a stored mask of the
family it is tested on. Here only the test mask's json is read (the parquet may be absent): same mechanism, rate and
generating parameters, calibrated again on the requested span (``calib="retro"``, so L17 holds there; the stored
intercept or threshold is never read), on a random stream of its own, ``("train-mask", role, <mask stem>, seed)``.
Nothing is stored and the test masks are not touched.

``dur: empirical``: the duration pool is the native gaps of ``dur_split`` / ``dur_entities`` (callers pass the training
span for both roles; default: the generated span), capped by the json's ``dur_pool_rule.dur_pool_max`` as
``make_masks.duration_pool`` does.
"""

from __future__ import annotations

import functools
import importlib.util
from pathlib import Path

import numpy as np

from . import io, masks
from .windows import split_bounds

ROOT = Path(__file__).resolve().parents[2]
ROLES = ("train", "val")


@functools.lru_cache(maxsize=1)
def _param_keys() -> tuple[str, ...]:
    """The json's top-level generating parameters: those ``scripts/make_masks.py`` can write (``calib`` apart)."""
    spec = importlib.util.spec_from_file_location("mnarfm_make_masks", ROOT / "scripts" / "make_masks.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return ("direction", "side", *(k for k in mod.ID_ORDER if k != "calib"))


def masks_like(mask_path, ys, entities, split, role: str, seed: int = 0, dur_split=None,
               dur_entities=None) -> tuple[list[np.ndarray], dict]:
    """``recorded`` arrays (one full-length array per series of ``ys``) of a new mask like ``mask_path`` on the ``split``
    of ``entities``; elsewhere ``isfinite(y)``. Returns (recorded, diagnostics)."""
    if role not in ROLES:
        raise ValueError(f"role {role!r}: one of {ROLES}")
    meta = io.load_mask_meta(mask_path)
    mechanism, m, stem = meta["mechanism"], float(meta["m"]), Path(mask_path).stem
    if mechanism not in masks.MECHANISMS:
        raise ValueError(f"{stem}: mechanism {mechanism!r} cannot be generated on the fly")
    entities = sorted({int(e) for e in entities})

    def slices(sp, ents):
        bounds = [split_bounds(sp, len(ys[e])) for e in ents]
        if not ents or any(hi <= lo for lo, hi in bounds):
            raise ValueError(f"{stem}: empty span for split {sp!r}")
        return bounds, [ys[e][lo:hi] for e, (lo, hi) in zip(ents, bounds)]

    bounds, sl = slices(split, entities)
    params = {k: meta[k] for k in _param_keys() if meta.get(k) is not None}
    diag = {"mask_like": stem, "mechanism": mechanism, "m": m, "role": role, "seed": int(seed),
            "calib": "retro", "test_calib": meta.get("calib", "retro"), "params": dict(params)}
    if params.get("dur") == "empirical":
        _, pool_slices = slices(split if dur_split is None else dur_split,
                                entities if dur_entities is None else sorted({int(e) for e in dur_entities}))
        pool = masks.native_gap_lengths(pool_slices)
        cap = (meta.get("dur_pool_rule") or {}).get("dur_pool_max")
        diag["dur_pool"] = {"native_gaps": int(pool.size), "dur_pool_max": cap}
        if cap is not None:
            pool = pool[pool < int(cap)]
        if pool.size == 0:
            raise ValueError(f"{stem}: no native gaps (below dur_pool_max) for empirical durations")
        params["dur_pool"] = pool
    made = masks.make_masks(sl, mechanism, m, seed=("train-mask", role, stem, int(seed)), calib="retro", **params)
    recorded = [np.isfinite(y) for y in ys]
    for e, (lo, hi), mk in zip(entities, bounds, made):
        recorded[e][lo:hi] = mk.recorded
    hidden = sum(int((mk.eligible & ~mk.recorded).sum()) for mk in made)
    eligible = sum(int(mk.eligible.sum()) for mk in made)
    ok, rule = masks.l17_check(made, m)
    diag.update(fitted=made[0].params, realised_m=hidden / eligible if eligible else float("nan"),
                realised_m_per_entity={e: mk.realised_m for e, mk in zip(entities, made)},
                span={e: list(b) for e, b in zip(entities, bounds)}, l17_pass=ok, l17_rule=rule)
    return recorded, diag
