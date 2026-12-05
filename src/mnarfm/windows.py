"""Forecast windows and the matched-target design (plan.md §7.1). Law L18: matched counts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .masks import rng_for


@dataclass(frozen=True)
class Window:
    entity: int
    origin: int  # first target index; context is [origin - L, origin)
    L: int
    H: int

    @property
    def context(self) -> slice:
        return slice(self.origin - self.L, self.origin)

    @property
    def target(self) -> slice:
        return slice(self.origin, self.origin + self.H)


def make_origins(n: int, L: int, H: int, start: int, end: int, stride: int) -> np.ndarray:
    """Origins o with context [o-L, o) and target [o, o+H) inside [start, end)."""
    first = max(start + L, L)
    last = end - H
    return np.arange(first, last + 1, stride) if last >= first else np.array([], int)


def sample_windows(ys, L, H, split, stride, n_windows, seed, min_target_obs=1.0, entities=None) -> list[Window]:
    """Deterministic sample of up to ``n_windows`` windows from ``split = (start_frac, end_frac)``.

    ``n_windows=None`` keeps every eligible window. ``entities`` (indices) restricts the pool, for
    datasets split by entity rather than by time (D12: valve1 files are the test role, plan.md §9.2).
    A window is eligible only if its target is fully observed in the raw data (semi-synthetic scoring
    needs truth; windows with real gaps go to S5, plan.md §9.2).
    """
    cands = []
    allowed = None if entities is None else set(int(e) for e in entities)
    for e, y in enumerate(ys):
        if allowed is not None and e not in allowed:
            continue
        n = len(y)
        s, t = int(split[0] * n), int(split[1] * n)
        for o in make_origins(n, L, H, s, t, stride):
            tgt = np.asarray(y[o : o + H], float)
            if np.isfinite(tgt).mean() >= min_target_obs:
                cands.append(Window(e, int(o), L, H))
    rng = rng_for(seed, "windows", L, H, split)
    if n_windows is not None and len(cands) > n_windows:
        idx = np.sort(rng.choice(len(cands), n_windows, replace=False))
        cands = [cands[i] for i in idx]
    return cands


def matched_m0_context(recorded_ctx: np.ndarray, eligible_ctx: np.ndarray, seed, window_key) -> np.ndarray:
    """L18: an M0 context mask that drops exactly as many eligible points as the MNAR context mask,
    uniformly at random within the same window. Returns the M0 ``recorded`` mask for the context."""
    k = int((eligible_ctx & ~recorded_ctx).sum())
    pos = np.flatnonzero(eligible_ctx)
    rng = rng_for(seed, "matched-M0", window_key)
    drop = rng.choice(pos, size=k, replace=False) if k else np.array([], int)
    rec = eligible_ctx.copy()
    rec[drop] = False
    return rec


def extreme_stratum(y_target: np.ndarray, entity_q99: float) -> bool:
    """Window is 'extreme' if its target contains a value above the entity's q0.99 (plan.md §7.1)."""
    return bool(np.nanmax(y_target) > entity_q99)


def apply_mask(y_ctx: np.ndarray, recorded_ctx: np.ndarray) -> np.ndarray:
    """Context passed to a model: NaN where not recorded (each model then uses its own path, §5.5)."""
    out = np.asarray(y_ctx, float).copy()
    out[~recorded_ctx] = np.nan
    return out
