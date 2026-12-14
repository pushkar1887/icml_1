"""Missingness mechanisms M0-M5 (plan.md §5.2).

Every mechanism returns a boolean array ``recorded`` (True = recorded, i.e. r = 1). Values are
standardised with the **full-data** mean and std of each series (ỹ in §5.1), so the selection acts on
true values, never on recorded statistics. Points that are already missing in the raw data (NaN) are
"ineligible": they stay unrecorded and are excluded from the realised rate.

Laws owned here: L17 (rate calibration) and determinism (diagnostic ladder step 2). Calibration is
pooled over all series of a dataset (the calibration pool), with common random numbers, so the pooled
realised rate equals the target up to the bisection tolerance for outage mechanisms, and up to
binomial noise around the exact expected rate for pointwise ones.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import lfilter
from scipy.special import expit
from scipy.stats import norm

LINKS = {"logistic": expit, "probit": norm.cdf}


def rng_for(*keys) -> np.random.Generator:
    """Deterministic generator from any tuple of keys (seed, mechanism, entity, ...)."""
    digest = hashlib.sha256(repr(keys).encode()).digest()
    return np.random.default_rng(np.random.SeedSequence(int.from_bytes(digest[:16], "little")))


def series_stats(y: np.ndarray) -> tuple[float, float] | None:
    """(mean, std) over the finite values, or None with fewer than two finite values."""
    y = np.asarray(y, float)
    ok = np.isfinite(y)
    if ok.sum() < 2:
        return None
    return float(y[ok].mean()), float(y[ok].std())


def standardise(y: np.ndarray, stats: tuple[float, float] | None = None) -> np.ndarray:
    """ỹ = (y - mean)/std. Retrospective (default): the series' own finite values (oracle statistics of the span the
    mask is made on). Prospective: ``stats`` frozen on an earlier calibration period (plan.md §5.2, R21)."""
    y = np.asarray(y, float)
    if stats is None:
        ok = np.isfinite(y)
        mu, sd = y[ok].mean(), y[ok].std()
    else:
        mu, sd = stats
    return (y - mu) / (sd if sd > 0 else 1.0)


def _zs(ys, frozen):
    """Standardised series; ``frozen["stats"]`` (one (mean, std) per series) replaces the retrospective statistics."""
    stats = (frozen or {}).get("stats")
    if stats is None:
        return [standardise(y) for y in ys]
    if len(stats) != len(ys):
        raise ValueError(f"frozen stats for {len(stats)} series, got {len(ys)}")
    return [standardise(y, st) for y, st in zip(ys, stats)]


@dataclass
class Mask:
    recorded: np.ndarray
    eligible: np.ndarray
    mechanism: str
    target_m: float
    params: dict = field(default_factory=dict)

    @property
    def realised_m(self) -> float:
        n = self.eligible.sum()
        return float(1.0 - self.recorded[self.eligible].sum() / n) if n else float("nan")


# --- selection scores --------------------------------------------------------------------------
def _score(z: np.ndarray, direction: str) -> np.ndarray:
    if direction == "up":
        return z
    if direction == "down":
        return -z
    if direction == "polar":
        return z * z - 1.0
    raise ValueError(f"unknown direction {direction!r}")


def _bisect(rate_fn, target: float, lo: float = -40.0, hi: float = 40.0, iters: int = 60) -> float:
    """Find a with rate_fn(a) = target; rate_fn is (nearly) increasing in a."""
    r_lo, r_hi = rate_fn(lo), rate_fn(hi)
    # Heavy tails (R015 prep: D2 PM2.5 smoke spikes sit 50+ sigma out) let b * z overwhelm a = -40, so the rate
    # never falls to the target inside the default bracket. Widen it (x2 per step) until it holds the target;
    # masks whose target is inside [-40, 40] see the same bracket as before, so they are unchanged.
    for _ in range(12):
        if r_lo <= target or lo < -1e5:
            break
        lo *= 2.0
        r_lo = rate_fn(lo)
    for _ in range(12):
        if r_hi >= target or hi > 1e5:
            break
        hi *= 2.0
        r_hi = rate_fn(hi)
    if not (r_lo <= target <= r_hi):
        raise ValueError(f"target rate {target} outside [{r_lo:.4f}, {r_hi:.4f}] (bracket [{lo:g}, {hi:g}])")
    best_a, best_err = lo, abs(r_lo - target)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        r = rate_fn(mid)
        if abs(r - target) < best_err:
            best_a, best_err = mid, abs(r - target)
        if r < target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-9:
            break
    return best_a


def _calibrate(rate_fn, target: float, tol: float = 1e-3) -> float:
    """Bisection, then (only if it ends more than ``tol`` off) a dense scan of a around it.

    Outage rates are step functions of a with common random numbers, and not always monotone: an earlier onset
    re-times every later gap of that series (durations are drawn per onset time), and under M0c a high pre-gap
    value makes outages chain. On a small pool of trending series (D10, M0c at 10%, seed 0, R014 prep) bisection
    ended 0.0098 off. The scan keeps the a whose rate is closest; a remaining miss is left to the L17 gate."""
    a = _bisect(rate_fn, target)
    best = abs(rate_fn(a) - target)
    for width, n in ((0.5, 201), (2.0, 401)):
        if best <= tol:
            break
        for x in a + np.linspace(-width, width, n):
            e = abs(rate_fn(x) - target)
            if e < best:
                a, best = float(x), e
    return a


# --- pointwise mechanisms: M0, M2a, M5 ---------------------------------------------------------
def _pointwise(ys, m, seed, name, p_miss_fn, frozen=None) -> list[Mask]:
    """p_miss_fn(a, z) gives P(r=0 | z) for intercept a. Calibrate a on the exact expected rate, unless ``frozen``
    carries it (prospective calibration: a and the statistics fixed on an earlier period)."""
    zs = _zs(ys, frozen)
    if frozen and "a" in frozen:
        a = float(frozen["a"])
    else:
        pool = np.concatenate([z[np.isfinite(z)] for z in zs])
        a = _bisect(lambda a_: float(np.mean(p_miss_fn(a_, pool))), m)
    out, ps = [], []
    for i, (y, z) in enumerate(zip(ys, zs)):
        elig = np.isfinite(z)
        u = rng_for(seed, name, i).random(z.size)
        miss = np.zeros(z.size, bool)
        p = p_miss_fn(a, z[elig])
        ps.append(np.broadcast_to(p, z[elig].shape))
        miss[elig] = u[elig] < p
        out.append(Mask(~miss & elig, elig, name, m, {"a": a}))
    return _with_law(out, ps)


def _with_law(out: list[Mask], ps: list) -> list[Mask]:
    """Store the exact law of the pooled realised rate (L17): K ~ PoissonBinomial(p_t), so m̂ has mean Σp/n and sd
    √(Σp(1−p))/n. ``expected_m`` and ``sd_m`` let the rate check use the law instead of a flat tolerance."""
    p = np.concatenate([np.asarray(x, float).ravel() for x in ps]) if ps else np.zeros(0)
    n = max(p.size, 1)
    law = {"expected_m": float(p.sum() / n), "sd_m": float(np.sqrt((p * (1 - p)).sum()) / n)}
    for mk in out:
        mk.params.update(law)
    return out


def m0_points(ys, m, seed, frozen=None):
    """M0: MCAR points, r ~ Bernoulli(1 - m) i.i.d."""
    return _pointwise(ys, m, seed, "M0", lambda a, z: np.full_like(z, expit(a)), frozen)


def _tail_threshold(s_pool: np.ndarray, m: float) -> tuple[float, float]:
    """Threshold t and tie probability p with P(s > t) + p·P(s = t) = m on the pool: the b → ∞ limit of
    σ(a + b·s) at a calibrated rate, where points exactly at the threshold are hidden with a probability (the limit
    of σ at the tie), not by a strict-or-inclusive rule. Exact on discrete data (ties) too."""
    srt = np.sort(s_pool)
    n = srt.size
    target = m * n
    idx = min(max(n - int(np.ceil(target)), 0), n - 1)
    t = float(srt[idx])
    above, tie = int((srt > t).sum()), int((srt == t).sum())
    p = float(np.clip((target - above) / tie, 0.0, 1.0)) if tie else 0.0
    return t, p


def _threshold_masks(ys, zs, m, seed, stream, name, score_fns, rates, frozen=None) -> list[Mask]:
    """b = ∞ for pointwise self-masking: hide s_k(ỹ) above its threshold for each score k (rate rates[k]), on the
    uniforms of ``stream`` (the same as every finite b of that direction: common random numbers, L21)."""
    if frozen and "threshold_0" in frozen:
        cuts = [(float(frozen[f"threshold_{k}"]), float(frozen[f"p_tie_{k}"])) for k in range(len(score_fns))]
    else:
        pool = np.concatenate([z[np.isfinite(z)] for z in zs])
        cuts = [_tail_threshold(fn(pool), r) for fn, r in zip(score_fns, rates)]
    out, ps = [], []
    for i, z in enumerate(zs):
        elig = np.isfinite(z)
        u = rng_for(seed, stream, i).random(z.size)
        miss = np.zeros(z.size, bool)
        pk = np.zeros(int(elig.sum()))
        for fn, (t, p) in zip(score_fns, cuts):
            sz = fn(np.where(elig, z, 0.0))
            miss |= elig & ((sz > t) | ((sz == t) & (u < p)))
            se = sz[elig]
            pk = np.maximum(pk, np.where(se > t, 1.0, np.where(se == t, p, 0.0)))
        ps.append(pk)
        params = {"b": float("inf"), **{f"threshold_{k}": t for k, (t, _) in enumerate(cuts)},
                  **{f"p_tie_{k}": p for k, (_, p) in enumerate(cuts)}}
        out.append(Mask(~miss & elig, elig, name, m, params))
    return _with_law(out, ps)


def m2a_self_masking(ys, m, seed, direction="up", b=1.5, link="logistic", frozen=None):
    """M2a: P(r=0 | ỹ) = link(a + b · s(ỹ)), s = ỹ (up), −ỹ (down), ỹ² − 1 (polar).

    ``direction="balanced"`` (plan.md §5.2): P(r=0 | ỹ) = min(1, link(a₁ + bỹ) + link(a₂ − bỹ)) with a₁ and a₂ each
    calibrated so its tail gives m/2, so a two-tail result cannot come from one skewed tail.
    ``b = inf`` is the strength family's endpoint on the same uniforms: up/down hide the top/bottom m (M1 up to the
    handling of ties), polar hides |ỹ| > c (not M1 two-sided), balanced hides m/2 in each tail (M1 two-sided)."""
    b = float(b)
    stream, name = f"M2a-{direction}", f"M2a-{direction}"
    if direction == "balanced":
        if np.isinf(b):
            zs = _zs(ys, frozen)
            return _threshold_masks(ys, zs, m, seed, stream, name, (lambda z: z, lambda z: -z), (m / 2, m / 2), frozen)
        return _balanced(ys, m, seed, b, LINKS[link], stream, frozen)
    if np.isinf(b):
        zs = _zs(ys, frozen)
        out = _threshold_masks(ys, zs, m, seed, stream, name, (lambda z: _score(z, direction),), (m,), frozen)
        if direction == "polar":  # |ỹ| > c with c² - 1 = threshold
            for mk in out:
                mk.params["c"] = float(np.sqrt(max(mk.params["threshold_0"] + 1.0, 0.0)))
        return out
    f = LINKS[link]
    return _pointwise(ys, m, seed, stream, lambda a, z: f(a + b * _score(z, direction)), frozen)


def _balanced(ys, m, seed, b, f, stream, frozen=None) -> list[Mask]:
    """Balanced two-tail self-masking: two intercepts, each calibrated to m/2 on the pool (expected rates)."""
    zs = _zs(ys, frozen)
    if frozen and "a1" in frozen:
        a1, a2 = float(frozen["a1"]), float(frozen["a2"])
    else:
        pool = np.concatenate([z[np.isfinite(z)] for z in zs])
        a1 = _bisect(lambda a_: float(np.mean(f(a_ + b * pool))), m / 2)
        a2 = _bisect(lambda a_: float(np.mean(f(a_ - b * pool))), m / 2)
    out, ps = [], []
    for i, z in enumerate(zs):
        elig = np.isfinite(z)
        u = rng_for(seed, stream, i).random(z.size)
        miss = np.zeros(z.size, bool)
        ze = z[elig]
        p = np.minimum(1.0, f(a1 + b * ze) + f(a2 - b * ze))
        ps.append(p)
        miss[elig] = u[elig] < p
        out.append(Mask(~miss & elig, elig, stream, m, {"a1": a1, "a2": a2, "b": b}))
    return _with_law(out, ps)


def l17_check(masks_: list[Mask], m: float, tol: float = 0.005, z: float = 4.0) -> tuple[bool, str]:
    """L17 (plan.md §5.4). Pointwise mechanisms carry their exact law: the expected pooled rate must equal m (within
    0.1 pp) and the realised rate must lie within ``z`` sd of it (Poisson-binomial). Outage mechanisms are calibrated
    on the realised rate itself: |m̂ − m| < ``tol``. Returns (pass, rule)."""
    n = sum(int(x.eligible.sum()) for x in masks_)
    mh = sum(int((~x.recorded & x.eligible).sum()) for x in masks_) / n if n else float("nan")
    prm = masks_[0].params
    if "expected_m" in prm:
        e, sd = prm["expected_m"], prm["sd_m"]
        return bool(abs(e - m) < 1e-3 and abs(mh - e) <= z * sd + 1e-12), f"poisson-binomial (E {e:.4f}, sd {sd:.4f})"
    if prm.get("granular"):  # best attainable rate on a tiny pool, certified by a dense scan; 1 pp hard cap
        return bool(abs(mh - m) < 0.01), f"granular: best attainable |m-hat - m| = {prm['rate_gap']:.4f} (< 0.01)"
    return bool(abs(mh - m) < tol), f"|m-hat - m| < {tol}"


def m5_observe_abnormal(ys, m, seed, b=1.5, link="logistic", frozen=None):
    """M5: values far from normal are recorded more: P(r=0 | ỹ) = link(a - b |ỹ|)."""
    f = LINKS[link]
    return _pointwise(ys, m, seed, "M5", lambda a, z: f(a - b * np.abs(z)), frozen)


# --- M1: known-threshold censoring -------------------------------------------------------------
def m1_censor(ys, m, seed, side="up", frozen=None):
    """M1: r = 0 iff ỹ > U (up), ỹ < L (down), or either (two-sided, m/2 each). Bounds are known.

    Each bound is strict or inclusive, whichever puts the pooled rate closer to its target: with an atom at the
    quantile (D9's night-time radiation is 0 for ~47% of its points) the strict bound alone misses m by 2 pp
    (dry run 2026-12-06). Which one was used is stored with the mask (a known bound either way)."""
    zs = _zs(ys, frozen)
    if frozen and "lower_z" in frozen:
        lo_q, hi_q = float(frozen["lower_z"]), float(frozen["upper_z"])
        lo_incl, hi_incl = bool(frozen["lower_inclusive"]), bool(frozen["upper_inclusive"])
    else:
        pool = np.concatenate([z[np.isfinite(z)] for z in zs])
        side_m = m / 2 if side == "two-sided" else m
        lo_q, hi_q = np.quantile(pool, side_m), np.quantile(pool, 1 - side_m)
        lo_incl = abs(np.mean(pool <= lo_q) - side_m) < abs(np.mean(pool < lo_q) - side_m)
        hi_incl = abs(np.mean(pool >= hi_q) - side_m) < abs(np.mean(pool > hi_q) - side_m)
    out = []
    for y, z in zip(ys, zs):
        elig = np.isfinite(z)
        with np.errstate(invalid="ignore"):
            below = (z <= lo_q) if lo_incl else (z < lo_q)
            above = (z >= hi_q) if hi_incl else (z > hi_q)
            miss = {"up": above, "down": below, "two-sided": above | below}[side]
        out.append(Mask(~miss & elig, elig, f"M1-{side}", m,
                        {"lower_z": lo_q, "upper_z": hi_q, "lower_inclusive": bool(lo_incl), "upper_inclusive": bool(hi_incl)}))
    return out


# --- outage mechanisms: M0b, M0c, M2b, M2c, M3 -------------------------------------------------
def _outages(h: np.ndarray, u: np.ndarray, dur: np.ndarray) -> np.ndarray:
    """Onset at t iff u_t < h_t while recording; the gap covers [t, t + dur_t). Returns recorded."""
    rec = np.ones(h.size, bool)
    t_free = 0
    for c in np.flatnonzero(u < h):
        if c < t_free:
            continue
        rec[c : c + dur[c]] = False
        t_free = c + dur[c]
    return rec


def _outages_lagged(z: np.ndarray, a: float, b: float, u: np.ndarray, dur: np.ndarray, f, reset: bool = False) -> np.ndarray:
    """MAR-history: the onset hazard at t depends on the last *recorded* value (never a missing one).

    ``reset=True`` (M0c, V2): after an outage the first finite point is recorded and becomes the driver, so the
    value recorded before an outage cannot trigger the next one back to back. ``reset=False`` (M0c-chain, V1's
    M0c): the pre-outage value keeps driving the hazard right after the outage, which chains outages on
    heavy-tailed series and emptied contexts on D2/D4 (R015-R016; plan.md §5.2).

    Same result as ``_outages_lagged_ref`` (the step-by-step definition, kept for the equality test) with one
    Python step per gap instead of per time point: away from a gap the last recorded value before t is the last
    finite one, so onsets are a vectorised candidate set; only the stretch right after a gap (up to and
    including the first finite point) still reads the value recorded before that gap."""
    n = z.size
    rec = np.ones(n, bool)
    if n < 2:
        return rec
    fin = np.isfinite(z)
    prev = np.maximum.accumulate(np.where(fin, np.arange(n), -1))  # last finite index <= t
    prev = np.concatenate([[-1], prev[:-1]])  # last finite index < t
    nxt = np.minimum.accumulate(np.where(fin, np.arange(n), n)[::-1])[::-1]  # first finite index >= t
    with np.errstate(invalid="ignore"):
        zp = np.where(prev >= 0, z[np.maximum(prev, 0)], np.nan)
        hz = np.where(np.isfinite(zp), f(a + b * np.nan_to_num(zp)), 0.0)
    cand = np.flatnonzero(u < hz)
    cand = cand[cand >= 1]
    t_free, last = 1, 0  # the reference starts with last = 0 at t = 1
    while t_free < n:
        # t in [t_free, first finite >= t_free]: no point recorded since the gap, the hazard reads z[last]
        stop = min(int(nxt[t_free]), n - 1)
        onset = None
        if np.isfinite(z[last]) and stop >= t_free:
            h = f(a + b * z[last])
            hit = np.flatnonzero(u[t_free : stop + 1] < h)
            onset = t_free + int(hit[0]) if hit.size else None
        if onset is None:
            k = np.searchsorted(cand, stop, side="right")  # past ``stop`` the precomputed hazard is the right one
            if k == cand.size:
                break
            onset = int(cand[k])
            last = int(prev[onset])
        rec[onset : onset + dur[onset]] = False
        t_free = onset + int(dur[onset])
        if reset:  # the first finite point after the outage is recorded and becomes the driver
            if t_free >= n:
                break
            s_rec = int(nxt[t_free])
            if s_rec >= n - 1:
                break
            last, t_free = s_rec, s_rec + 1
    return rec


def _outages_lagged_ref(z: np.ndarray, a: float, b: float, u: np.ndarray, dur: np.ndarray, f, reset: bool = False) -> np.ndarray:
    """Reference definition of ``_outages_lagged``: one step per time point (slow; tests only)."""
    rec = np.ones(z.size, bool)
    last, t, armed = 0, 1, True
    while t < z.size:
        zl = z[last]
        if armed and np.isfinite(zl) and u[t] < f(a + b * zl):
            d = dur[t]
            rec[t : t + d] = False
            t += d
            armed = not reset  # with reset, the next onset needs a value recorded after this outage
        else:
            if np.isfinite(z[t]):
                last, armed = t, True
            t += 1
    return rec


def native_gap_lengths(ys) -> np.ndarray:
    """Lengths of the raw (native) gaps: interior runs of NaN. Runs touching a series' first or last point are left
    out (the series starts or ends there; e.g. a station that opens later is not an outage)."""
    out = []
    for y in ys:
        miss = ~np.isfinite(np.asarray(y, float))
        if not miss.any():
            continue
        d = np.diff(np.concatenate([[0], miss.astype(np.int8), [0]]))
        starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        keep = (starts > 0) & (ends < miss.size)
        out.append(ends[keep] - starts[keep])
    return np.concatenate(out).astype(np.int64) if out else np.zeros(0, np.int64)


DURATION_LAWS = ("geometric", "empirical")


def _durations(rng, n, dur, mean_dur, dur_pool, dur_max) -> np.ndarray:
    """One duration per possible onset (drawn after the uniforms, so onsets share common random numbers across
    duration laws). geometric: mean ``mean_dur``; empirical: i.i.d. draws from ``dur_pool``, the dataset's native gap
    lengths on its calibration period (Toye et al. 2025, §3.2; plan.md §5.2, R5). ``dur_max`` truncates either law."""
    if dur == "geometric":
        d = rng.geometric(1.0 / mean_dur, size=n)
    elif dur == "empirical":
        pool = np.asarray(dur_pool if dur_pool is not None else [], np.int64)
        if pool.size == 0 or pool.min() < 1:
            raise ValueError("empirical durations need a non-empty pool of native gap lengths (>= 1)")
        d = rng.choice(pool, size=n)
    else:
        raise ValueError(f"duration law {dur!r}: one of {DURATION_LAWS}")
    return d if dur_max is None else np.minimum(d, int(dur_max))


def _outage_mechanism(ys, m, seed, name, driver_fn, b, mean_dur, link, lagged=False, reset=False, rng_name=None,
                      dur="geometric", dur_pool=None, dur_max=None, frozen=None):
    """driver_fn(z, rng) -> driver array d_t; onset hazard link(a + b * d_t); durations geometric (mean ``mean_dur``)
    or empirical (``dur_pool``), optionally truncated at ``dur_max``.
    ``rng_name`` (default ``name``) names the random stream, so M0c and M0c-chain share their uniforms.
    ``b = inf``: onset iff the driver exceeds the calibrated threshold −a (the Toye-inspired trigger, R19).
    ``frozen``: prospective calibration (statistics and intercept fixed on an earlier period; the rate is not
    re-calibrated on these series)."""
    f = LINKS[link]
    b = float(b)
    if np.isinf(b) and lagged:
        raise ValueError(f"{name}: b = inf is not defined for a lagged (MAR-history) driver")
    zs = _zs(ys, frozen)
    crn = []
    for i, z in enumerate(zs):
        rng = rng_for(seed, rng_name or name, i)
        u = rng.random(z.size)
        dur_i = _durations(rng, z.size, dur, mean_dur, dur_pool, dur_max)
        drv = None if lagged else np.nan_to_num(driver_fn(z, rng), nan=-np.inf)
        crn.append((z, u, dur_i, drv))

    p_tie = float((frozen or {}).get("p_tie", 0.0))

    def masks_for(a):
        out = []
        for z, u, dur, drv in crn:
            if lagged:
                rec = _outages_lagged(z, a, b, u, dur, f, reset=reset)
            elif np.isinf(b):
                trigger = drv > -a
                if p_tie:
                    trigger |= (drv == -a) & (u < p_tie)
                rec = _outages(trigger, u, dur)
            else:
                with np.errstate(invalid="ignore"):
                    h = np.where(np.isneginf(drv), 0.0, f(a + b * np.where(np.isneginf(drv), 0.0, drv)))
                rec = _outages(h, u, dur)
            out.append(rec)
        return out

    def pooled_rate(a):
        miss = n = 0
        for (z, *_), rec in zip(crn, masks_for(a)):
            elig = np.isfinite(z)
            miss += (~rec & elig).sum()
            n += elig.sum()
        return miss / n

    if frozen and "a" in frozen:
        a = float(frozen["a"])
    elif np.isinf(b):
        # R19: retain strict thresholds when attainable. On discrete data, interpolate
        # only within the crossing atom using the pre-drawn uniform at each onset.
        a = _bisect(pooled_rate, m)
        if abs(pooled_rate(a) - m) >= 0.005:
            lo, hi = -40.0, 40.0
            while pooled_rate(lo) > m:
                lo *= 2
            while pooled_rate(hi) < m:
                hi *= 2
            for _ in range(55):
                mid = (lo + hi) / 2
                if pooled_rate(mid) < m:
                    lo = mid
                else:
                    hi = mid
            # the atom being crossed: the smallest driver value that triggers at a = hi (2026-12-15 fix: was max)
            a = -min(float(np.min(d[d > -hi], initial=np.inf)) for _, _, _, d in crn)
            def at_tie(prob):
                nonlocal p_tie
                p_tie = prob
                return pooled_rate(a)
            p_tie = _bisect(at_tie, m, lo=0.0, hi=1.0)
    else:
        a = _calibrate(pooled_rate, m)
    granular = None
    if not (frozen and "a" in frozen) and not np.isinf(b) and abs(pooled_rate(a) - m) >= 0.005:
        # Tiny pools (R018b: FX fresh, 7,824 points): one outage moves the rate by ~mean_dur / n, so 0.5 pp can be
        # unattainable. A dense scan certifies the closest attainable intercept; the gap is recorded (L17 granular).
        best = abs(pooled_rate(a) - m)
        for x in a + np.linspace(-4.0, 4.0, 4001):
            e = abs(pooled_rate(x) - m)
            if e < best:
                a, best = float(x), e
        granular = best
    params = {"a": a, "b": b, "dur": dur, **({"mean_dur": mean_dur} if dur == "geometric" else {}),
              **({"dur_max": int(dur_max)} if dur_max is not None else {}), **({"reset": reset} if lagged else {})}
    if np.isinf(b):
        params.update(p_tie=p_tie, threshold=-a)
    if granular is not None:
        params.update(granular=True, rate_gap=float(granular))
    if dur == "empirical":
        pool = np.asarray(dur_pool, np.int64)
        params.update(dur_pool_n=int(pool.size), dur_pool_median=float(np.median(pool)),
                      dur_pool_p90=float(np.quantile(pool, 0.9)), dur_pool_max=int(pool.max()))
    return [Mask(rec & np.isfinite(z), np.isfinite(z), name, m, params) for (z, *_), rec in zip(crn, masks_for(a))]


def m0b_blocks(ys, m, seed, mean_dur=24, dur="geometric", dur_pool=None, dur_max=None, frozen=None):
    """M0b: MCAR blocks (onset hazard constant), geometric or empirical durations; matched rate."""
    return _outage_mechanism(ys, m, seed, "M0b", lambda z, r: np.zeros_like(z), 0.0, mean_dur, "logistic",
                             dur=dur, dur_pool=dur_pool, dur_max=dur_max, frozen=frozen)


def m0c_mar_history(ys, m, seed, b=1.5, mean_dur=24, dur="geometric", dur_pool=None, dur_max=None, frozen=None):
    """M0c (V2 definition, 2026-12-13): onset hazard depends on the last recorded value (MAR, ignorable); after
    an outage the next finite point is recorded and becomes the driver (plan.md §5.2)."""
    return _outage_mechanism(ys, m, seed, "M0c", None, b, mean_dur, "logistic", lagged=True, reset=True,
                             dur=dur, dur_pool=dur_pool, dur_max=dur_max, frozen=frozen)


def m0c_chain(ys, m, seed, b=1.5, mean_dur=24, dur="geometric", dur_pool=None, dur_max=None, frozen=None):
    """M0c-chain: V1's M0c, kept as a stress test. The value recorded before an outage keeps driving the hazard
    after it, so outages chain on heavy-tailed series (empty contexts). Same random stream as M0c."""
    return _outage_mechanism(ys, m, seed, "M0c-chain", None, b, mean_dur, "logistic", lagged=True, reset=False,
                             rng_name="M0c", dur=dur, dur_pool=dur_pool, dur_max=dur_max, frozen=frozen)


M2B_TRIGGERS = {"up": "up", "down": "down", "two-sided": "polar"}


def m2b_outage(ys, m, seed, b=1.5, mean_dur=24, link="logistic", direction="up", dur="geometric", dur_pool=None,
               dur_max=None, frozen=None):
    """M2b: triggered outage. Onset hazard link(a + b · s(ỹ_t)) with s = ỹ (up), −ỹ (down), ỹ² − 1 (two-sided);
    the value at onset is missing; durations are geometric and independent of y (gauge destroyed at the peak,
    then repaired). "up" keeps V1's name and random stream ("M2b"), so its masks equal V1's on the same data."""
    if direction not in M2B_TRIGGERS:
        raise ValueError(f"M2b direction {direction!r}: one of {sorted(M2B_TRIGGERS)}")
    name = "M2b" if direction == "up" else f"M2b-{direction}"
    score = M2B_TRIGGERS[direction]
    return _outage_mechanism(ys, m, seed, name, lambda z, r: _score(z, score), b, mean_dur, link,
                             dur=dur, dur_pool=dur_pool, dur_max=dur_max, frozen=frozen)


def m2c_stress(ys, m, seed, b=1.0, c=2.0, k=24, thr=1.0, mean_dur=24, dur="geometric", dur_pool=None, dur_max=None,
               frozen=None):
    """M2c: onset hazard depends on ỹ_t and on the share of the last k *true* values above thr."""

    def driver(z, rng):
        exc = np.nan_to_num(z > thr).astype(float)
        cs = np.concatenate([[0.0], np.cumsum(exc)])
        idx = np.arange(z.size)
        past = (cs[idx] - cs[np.maximum(idx - k, 0)]) / k
        return z + (c / b) * past

    return _outage_mechanism(ys, m, seed, "M2c", driver, b, mean_dur, "logistic", dur=dur, dur_pool=dur_pool,
                             dur_max=dur_max, frozen=frozen)


def m3_latent(ys, m, seed, b=3.0, corr=0.6, persistence=0.95, smooth=24, mean_dur=24, dur="geometric",
              dur_pool=None, dur_max=None, frozen=None):
    """M3: onset hazard depends on a hidden regime s_t correlated with smoothed y (not identified)."""

    def driver(z, rng):
        zz = np.nan_to_num(z)
        kern = np.ones(smooth) / smooth
        zbar = np.convolve(zz, kern, mode="full")[: z.size]
        zbar = (zbar - zbar.mean()) / (zbar.std() or 1.0)
        e = rng.standard_normal(z.size) * np.sqrt(1 - persistence**2)
        eta = lfilter([1.0], [1.0, -persistence], e)  # AR(1) with unit stationary variance
        latent = corr * zbar + np.sqrt(1 - corr**2) * eta
        return (latent > 1.0).astype(float)

    return _outage_mechanism(ys, m, seed, "M3", driver, b, mean_dur, "logistic", dur=dur, dur_pool=dur_pool,
                             dur_max=dur_max, frozen=frozen)


# --- M4: cross-channel colluder ----------------------------------------------------------------
def m4_colluder(Y: np.ndarray, m: float, seed, j: int = 0, k: int = 1, b=1.5):
    """M4: channel j goes missing when channel k is high; channel k self-masks (M2a-up).

    Y has shape (T, C). Returns a dict {j: Mask, k: Mask}.
    """
    zj, zk = standardise(Y[:, j]), standardise(Y[:, k])
    mk = m2a_self_masking([Y[:, k]], m, (seed, "M4k"), "up", b)[0]
    elig = np.isfinite(zj) & np.isfinite(zk)
    a = _bisect(lambda a_: float(np.mean(expit(a_ + b * zk[elig]))), m)
    u = rng_for(seed, "M4", j).random(zj.size)
    miss = np.zeros(zj.size, bool)
    miss[elig] = u[elig] < expit(a + b * zk[elig])
    return {j: Mask(~miss & np.isfinite(zj), np.isfinite(zj), "M4", m, {"a": a, "driver": k}), k: mk}


def m4_cross_channel(y_target, n_cov: int, m: float, seed, direction="up", b=1.5, link="logistic", key=(),
                     stats=None) -> tuple[np.ndarray, float]:
    """M4 for the MC mode (plan.md §2.3, §5.2): every covariate channel c is hidden at t with probability
    link(a + b·s(ỹ_t)), driven by the **target's** true value at the same time (s as for M2a), a calibrated so the
    expected rate over the target's finite points is m; one uniform per covariate channel and point (stream
    ``(seed, "M4", key, c)``). Returns (recorded (n_cov, T), a). Where the target is a raw NaN the covariates stay
    recorded. Covariates' own raw NaN are applied by the caller. Not identified non-parametrically when combined with
    the target's own self-masking (self-censoring edge; plan.md §5.2)."""
    z = standardise(y_target, stats)
    f = LINKS[link]
    fin = np.isfinite(z)
    if not fin.any():
        return np.ones((n_cov, z.size), bool), float("nan")
    sz = _score(z[fin], direction)
    a = _bisect(lambda a_: float(np.mean(f(a_ + b * sz))), m)
    p = np.zeros(z.size)
    p[fin] = f(a + b * sz)
    rec = np.ones((n_cov, z.size), bool)
    for c in range(n_cov):
        rec[c] = ~(rng_for(seed, "M4", key, c).random(z.size) < p)
    return rec, a


MECHANISMS = {
    "M0": m0_points,
    "M0b": m0b_blocks,
    "M0c": m0c_mar_history,
    "M0c-chain": m0c_chain,
    "M1": m1_censor,
    "M2a": m2a_self_masking,
    "M2b": m2b_outage,
    "M2c": m2c_stress,
    "M3": m3_latent,
    "M5": m5_observe_abnormal,
}


FROZEN_KEYS = ("p_tie", "a", "a1", "a2", "lower_z", "upper_z", "lower_inclusive", "upper_inclusive", "threshold_0",
               "threshold_1", "p_tie_0", "p_tie_1")


def make_masks(ys, mechanism: str, m: float, seed, calib: str = "retro", calib_ys=None, **params) -> list[Mask]:
    """Entry point used by scripts/make_masks.py. ``ys``: the series the mask is made on (the mask span).

    ``calib="retro"`` (V1, default): standardisation statistics and intercept from ``ys`` itself, so the pooled rate
    is controlled (L17). ``calib="prosp"`` (R21): statistics (per series) and intercept are frozen on ``calib_ys``, an
    earlier calibration period of the same series, and applied unchanged to ``ys``; the realised rate on ``ys`` is
    allowed to drift and is reported. Insufficient calibration observations are an error. Never infer scale
    from the evaluated span. Same uniforms as the retrospective mask (common random numbers)."""
    fn = MECHANISMS[mechanism]
    if calib == "retro":
        return fn(ys, m, seed, **params)
    if calib != "prosp":
        raise ValueError(f"calibration protocol {calib!r}: 'retro' or 'prosp'")
    if calib_ys is None or len(calib_ys) != len(ys):
        raise ValueError("prospective calibration needs calib_ys: one earlier-period slice per series")
    cal_stats = [series_stats(y) for y in calib_ys]
    unavailable = [i for i, st in enumerate(cal_stats) if st is None]
    if unavailable:
        raise ValueError(f"insufficient prospective calibration observations for series {unavailable[:10]}")
    stats = cal_stats
    fit = fn(calib_ys, m, seed, frozen={"stats": stats}, **params)
    cal_n = sum(int(mk.eligible.sum()) for mk in fit)
    cal_rate = float(sum(int((mk.eligible & ~mk.recorded).sum()) for mk in fit) / cal_n) if cal_n else float("nan")
    frozen = {"stats": stats, **{k: v for k, v in fit[0].params.items() if k in FROZEN_KEYS}}
    out = fn(ys, m, seed, frozen=frozen, **params)
    for mk in out:
        mk.params.update(calib="prosp", calib_rate=cal_rate, n_fallback_stats=sum(st is None for st in cal_stats),
                         stats=[list(st) for st in stats])
    return out
