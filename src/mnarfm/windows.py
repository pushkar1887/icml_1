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


def split_bounds(split, n: int) -> tuple[int, int]:
    """[start, end) of a split: fractions ``[a, b]`` of the series length, or absolute grid indices
    ``{"index": [s, t]}`` (named splits of Tier R sets, resolved from the dataset's json ``split_index``)."""
    if isinstance(split, dict):
        s, t = split["index"]
        return int(s), min(int(t), n)
    return int(split[0] * n), int(split[1] * n)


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
        s, t = split_bounds(split, n)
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


def _runs(miss: np.ndarray) -> np.ndarray:
    d = np.diff(np.concatenate([[0], miss.astype(np.int8), [0]]))
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


def matched_blocks_context(recorded_ctx: np.ndarray, eligible_ctx: np.ndarray, seed, window_key) -> np.ndarray:
    """L18b: the MNAR context's interior hidden runs, moved to uniformly random places in the same window.

    Kept: the hidden count, the multiset of run lengths, and the runs touching either window edge (so the
    time since the last record at the forecast origin, an ongoing outage, is matched exactly). Interior runs
    are shuffled and placed uniformly with at least one recorded point around each, so no run merges or
    becomes an edge run. For MCAR blocks with geometric durations (M0b: a two-state Markov chain) every
    arrangement with the same edges and run lengths is equally likely, so this arm has exactly the mask's
    distribution: under M0b, B0-mnar vs B0-m0b is a placebo (expected 0). Under MNAR it isolates where the
    mechanism puts interior gaps (value dependence); B0-m0b vs the scattered B0-m0 is hole shape plus edges.
    Runs live on the eligible positions (raw NaN are skipped; the hidden count is exact).
    """
    pos = np.flatnonzero(eligible_ctx)
    hidden = (eligible_ctx & ~recorded_ctx)[pos]
    rec = eligible_ctx.copy()
    n = pos.size
    if n == 0 or not hidden.any() or hidden.all():
        return recorded_ctx & eligible_ctx
    lengths = _runs(hidden)  # runs along the eligible positions, in order
    l0 = int(lengths[0]) if hidden[0] else 0  # left-edge run (kept)
    l1 = int(lengths[-1]) if hidden[-1] else 0  # right-edge run at the origin (kept)
    inner = lengths[1 if l0 else 0 : lengths.size - (1 if l1 else 0)]
    rec[pos[:l0]] = False
    rec[pos[n - l1 :]] = False
    r = inner.size
    if r == 0:
        return rec
    rng = rng_for(seed, "matched-blocks", window_key)
    inner = rng.permutation(inner)
    free = n - l0 - l1 - int(inner.sum())  # recorded points between the edge runs (>= r + 1 by construction)
    extra = free - (r + 1)  # beyond one mandatory recorded point before each run and after the last
    # uniform over compositions of ``extra`` into r + 1 spells (stars and bars)
    slots = np.sort(rng.choice(extra + r, size=r, replace=False))
    before = slots - np.arange(r)
    starts = l0 + before + np.arange(1, r + 1) + np.concatenate([[0], np.cumsum(inner)[:-1]])
    for s, ln in zip(starts, inner):
        rec[pos[s : s + ln]] = False
    return rec


def offedge_blocks_context(recorded_ctx: np.ndarray, eligible_ctx: np.ndarray, seed, window_key) -> np.ndarray:
    """Arm C′ (plan.md §7.1): **all** hidden runs of the MNAR context — the edge runs included — placed at uniformly
    random interior positions (at least one recorded point before each run and after the last), so no run touches
    either context edge. Same hidden count and multiset of run lengths as C (``matched_blocks_context``); C − C′
    isolates the loss of the most recent points (an outage still open at the forecast origin) from gap duration.
    If the runs cannot all fit in the interior (fewer than r + 1 recorded points), C is returned unchanged."""
    pos = np.flatnonzero(eligible_ctx)
    hidden = (eligible_ctx & ~recorded_ctx)[pos]
    n = pos.size
    if n == 0 or not hidden.any() or hidden.all():
        return recorded_ctx & eligible_ctx
    lengths = _runs(hidden)
    r = lengths.size
    free = n - int(lengths.sum())
    if free < r + 1:
        return matched_blocks_context(recorded_ctx, eligible_ctx, seed, window_key)
    rng = rng_for(seed, "offedge-blocks", window_key)
    runs = rng.permutation(lengths)
    extra = free - (r + 1)
    slots = np.sort(rng.choice(extra + r, size=r, replace=False))
    before = slots - np.arange(r)
    starts = before + np.arange(1, r + 1) + np.concatenate([[0], np.cumsum(runs)[:-1]])
    rec = eligible_ctx.copy()
    for s, ln in zip(starts, runs):
        rec[pos[s : s + ln]] = False
    return rec


def same_outage_covariates(target_hidden_ctx: np.ndarray, cov_eligible: np.ndarray, share: float, seed, window_key) -> np.ndarray:
    """M4b (plan.md §5.2, H12 arm F): the covariates go down **with the target**. Each hidden run of the target's
    context takes down each covariate channel with probability ``share`` (1.0 = the whole panel, a full blackout),
    independently per run and channel. ``target_hidden_ctx`` (L,) flags the target's mechanism-hidden points (raw NaN
    excluded: a native gap of the target is not an outage of the mask); ``cov_eligible`` (C, L) are the covariates'
    own raw-finite flags. Returns the covariates' recorded flags
    (C, L). With the target under M0b this is the MCAR control; under M2b, the value-driven version."""
    cov_eligible = np.asarray(cov_eligible, bool)
    out = cov_eligible.copy()
    miss = np.asarray(target_hidden_ctx, bool)
    d = np.diff(np.concatenate([[0], miss.astype(np.int8), [0]]))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    if starts.size == 0:
        return out
    rng = rng_for(seed, "M4b", window_key)
    take = rng.random((cov_eligible.shape[0], starts.size)) < share
    for c in range(cov_eligible.shape[0]):
        for k in np.flatnonzero(take[c]):
            out[c, starts[k] : ends[k]] = False
    return out


def extreme_stratum(y_target: np.ndarray, entity_q99: float) -> bool:
    """Window is 'extreme' if its target contains a value above the entity's q0.99 (plan.md §7.1)."""
    return bool(np.nanmax(y_target) > entity_q99)


def apply_mask(y_ctx: np.ndarray, recorded_ctx: np.ndarray) -> np.ndarray:
    """Context passed to a model: NaN where not recorded (each model then uses its own path, §5.5)."""
    out = np.asarray(y_ctx, float).copy()
    out[~recorded_ctx] = np.nan
    return out
