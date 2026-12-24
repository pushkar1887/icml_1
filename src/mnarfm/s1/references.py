"""The H4c reference predictors on T-now targets (plan.md §2.4 H4c, §7.1).

**Targets.** As in the real-data task (``tasks.tnow_task``), every gap whose onset o has a full context (o ≥ L) is
forecast from its onset, and its first H missing points are scored. The k-th missing point (k = 0, 1, …) is t = o + k,
at distance j = k + 1 from the last recorded value a = y[o − 1] (an onset always follows a recorded point).

**Predictors** (all use the true φ, innovation law and recording probability π = 1 − D):

    (i)   full-history   p(y_t | true y_{t−1})                 also sees the hidden values: its bias is T1's selection term
    (ii)  gap-blind      p(y_t | a, j)       = K^j(a, ·)        recorded history only, gaps treated as missing at random
                                                                (the Kalman filter, for Gaussian innovations)
    (iii) MNAR oracle    p(y_t | a, j, the j points since o all missing)  ∝ (K·D)^j (a, ·)

(iii) is the exact Bayes predictor given what a forecaster can know at the onset (a causal nowcast: it does not use
whether later points are recorded), so its bias is 0 and its expected CRPS the lowest possible. The plan calls it a
Monte-Carlo oracle (reweighting draws by π); the grid filter is the same computation with no sampling noise.

H4c's decomposition on the same targets: selection term = bias(i); history term = bias(ii) − bias(i); model error
(GPU stage) = bias(TSFM) − bias(ii). They add up exactly.

**Sign convention:** error = prediction − truth, as in the real-data tables, so under "up" the bias is negative.
(V1's R007 reported truth − prediction.)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ar1 import Grid, Innovation

TAUS = np.round(np.arange(1, 10) / 10, 2)
Q10, Q90 = 0, 8  # positions of 0.1 and 0.9 in TAUS


# --- targets -------------------------------------------------------------------------------------------------------
@dataclass
class Targets:
    """Onsets (series ``e``, onset ``o``, gap length ``h``, scored points ``ncap`` = min(h, H)) and the scored targets
    in onset-major order (``onset`` = index into the onsets, ``k`` = step inside the gap, ``t`` = o + k)."""

    e: np.ndarray
    o: np.ndarray
    h: np.ndarray
    ncap: np.ndarray
    onset: np.ndarray
    k: np.ndarray

    @property
    def te(self) -> np.ndarray:
        return self.e[self.onset]

    @property
    def t(self) -> np.ndarray:
        return self.o[self.onset] + self.k

    def __len__(self):
        return self.onset.size


def tnow_targets(rec: np.ndarray, L: int, H: int, cap: int | None = None, rng=None) -> Targets:
    """Gap onsets with a full context (o ≥ L), optionally a random subset of ``cap`` onsets, and their targets."""
    es, os_, hs = [], [], []
    for e, r in enumerate(rec):
        d = np.diff(np.concatenate([[0], (~r).astype(np.int8), [0]]))
        starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        keep = starts >= L
        es.append(np.full(keep.sum(), e))
        os_.append(starts[keep])
        hs.append((ends - starts)[keep])
    e, o, h = (np.concatenate(x).astype(np.int64) for x in (es, os_, hs))
    if cap is not None and e.size > cap:
        pick = np.sort((rng or np.random.default_rng(0)).choice(e.size, cap, replace=False))
        e, o, h = e[pick], o[pick], h[pick]
    return _targets(e, o, h, H)


def _targets(e, o, h, H) -> Targets:
    ncap = np.minimum(h, H)
    onset = np.repeat(np.arange(e.size), ncap)
    k = np.arange(onset.size) - np.repeat(np.concatenate([[0], np.cumsum(ncap)[:-1]]), ncap)
    return Targets(e, o, h, ncap, onset, k)


SAFE_TRUNCATION = 1e-4  # largest share of a first-step kernel row allowed to fall past the grid ends


def safe_mask(tg: Targets, y: np.ndarray, grid: Grid, pre: np.ndarray | None = None) -> np.ndarray:
    """Per onset: does its first-step kernel row lie on the grid? The mass of the innovation law shifted to φ·a that
    falls past the grid ends must stay below ``SAFE_TRUNCATION``. With heavy tails (t₃, GPD) a few recorded values per
    million lie so far out that the whole row would fall off the grid; such onsets are excluded from every reference
    (and from the TSFM decomposition) and counted."""
    pre = np.zeros(tg.e.size, np.int64) if pre is None else np.asarray(pre, np.int64)
    mu = grid.proc.phi * y[tg.e, tg.o - 1 - pre]
    inn = grid.proc.innov
    return (inn.cdf(grid.edges[0] - mu) + 1.0 - inn.cdf(grid.edges[-1] - mu)) < SAFE_TRUNCATION


def select(tg: Targets, keep: np.ndarray, H: int) -> Targets:
    """The targets of the onsets where ``keep`` is True."""
    return _targets(tg.e[keep], tg.o[keep], tg.h[keep], H)


def safe_onsets(tg: Targets, y: np.ndarray, grid: Grid, H: int) -> tuple[Targets, int]:
    """(targets of the safe onsets, number of onsets excluded)."""
    ok = safe_mask(tg, y, grid)
    return select(tg, ok, H), int((~ok).sum())


# --- summaries of a predictive distribution ----------------------------------------------------------------------
def summarise_rows(P: np.ndarray, grid: Grid, y: np.ndarray) -> dict:
    """Mean, variance, quantiles, PIT and CRPS of each row of P (probability masses on the grid cells) against y.

    The CDF is taken piecewise linear between cell edges (mass spread evenly inside a cell), so PIT, quantiles and
    CRPS = ∫ (F(x) − 1{x ≥ y})² dx are exact for that CDF; no extra discretisation enters when two predictors on the
    same grid are compared."""
    n, G = P.shape
    dy, e0, eG = grid.dy, grid.edges[0], grid.edges[-1]
    Fe = np.zeros((n, G + 1))
    np.cumsum(P, axis=1, out=Fe[:, 1:])
    Fe[:, -1] = 1.0
    Fa, Fb = Fe[:, :-1], Fe[:, 1:]
    c1 = np.zeros((n, G + 1))  # ∫_{e0}^{e_k} F²
    np.cumsum(dy * (Fa * Fa + Fa * Fb + Fb * Fb) / 3.0, axis=1, out=c1[:, 1:])
    seg2 = dy * ((1 - Fa) ** 2 + (1 - Fa) * (1 - Fb) + (1 - Fb) ** 2) / 3.0
    c2 = np.zeros((n, G + 1))  # ∫_{e_k}^{eG} (1 − F)²
    c2[:, :G] = np.cumsum(seg2[:, ::-1], axis=1)[:, ::-1]
    del seg2
    rows = np.arange(n)
    u = (y - e0) / dy
    k0 = np.clip(np.floor(u).astype(np.int64), 0, G - 1)
    f = np.clip(u - k0, 0.0, 1.0)
    fa, fb = Fe[rows, k0], Fe[rows, k0 + 1]
    d = fb - fa
    in1 = dy * (fa * fa * f + fa * d * f * f + d * d * f**3 / 3.0)  # ∫_{e_k0}^{y} F²
    ga, dg = 1.0 - fa, -d
    cell2 = dy * (ga * ga + ga * (ga + dg) + (ga + dg) ** 2) / 3.0
    in2 = cell2 - dy * (ga * ga * f + ga * dg * f * f + dg * dg * f**3 / 3.0)  # ∫_{y}^{e_k0+1} (1 − F)²
    crps = c1[rows, k0] + in1 + in2 + c2[rows, k0 + 1]
    pit = fa + d * f
    lo, hi = y < e0, y > eG
    crps = np.where(lo, (e0 - y) + c2[:, 0], np.where(hi, c1[:, -1] + (y - eG), crps))
    pit = np.where(lo, 0.0, np.where(hi, 1.0, pit))
    q = np.empty((n, TAUS.size))
    for i, tau in enumerate(TAUS):
        idx = np.clip((Fe < tau).sum(axis=1), 1, G)
        f0, f1 = Fe[rows, idx - 1], Fe[rows, idx]
        q[:, i] = e0 + (idx - 1 + (tau - f0) / np.maximum(f1 - f0, 1e-300)) * dy
    mean = P @ grid.y
    var = np.maximum(P @ grid.y**2 - mean**2 + dy * dy / 12.0, 1e-300)
    return {"mean": mean, "var": var, "q": q, "pit": pit, "crps": crps}


class InnovationCRPS:
    """CRPS of the innovation law shifted to x, tabulated once on a fine grid (for the full-history predictor)."""

    def __init__(self, innov: Innovation, per_core: int = 40):
        lo, hi = innov.ppf(1e-10), innov.ppf(1 - 1e-10)
        z = np.arange(lo, hi + innov.core / per_core, innov.core / per_core)
        F = np.clip(innov.cdf(z), 0.0, 1.0)
        F[0], F[-1] = 0.0, 1.0
        self.z, self.dz, self.F = z, z[1] - z[0], F
        Fa, Fb = F[:-1], F[1:]
        self.c1 = np.concatenate([[0.0], np.cumsum(self.dz * (Fa * Fa + Fa * Fb + Fb * Fb) / 3.0)])
        s2 = self.dz * ((1 - Fa) ** 2 + (1 - Fa) * (1 - Fb) + (1 - Fb) ** 2) / 3.0
        self.c2 = np.concatenate([np.cumsum(s2[::-1])[::-1], [0.0]])

    def __call__(self, x: np.ndarray) -> np.ndarray:
        z, F, dz = self.z, self.F, self.dz
        u = (x - z[0]) / dz
        k0 = np.clip(np.floor(u).astype(np.int64), 0, z.size - 2)
        f = np.clip(u - k0, 0.0, 1.0)
        fa, d = F[k0], F[k0 + 1] - F[k0]
        in1 = dz * (fa * fa * f + fa * d * f * f + d * d * f**3 / 3.0)
        ga, dg = 1.0 - fa, -d
        cell2 = dz * (ga * ga + ga * (ga + dg) + (ga + dg) ** 2) / 3.0
        in2 = cell2 - dz * (ga * ga * f + ga * dg * f * f + dg * dg * f**3 / 3.0)
        out = self.c1[k0] + in1 + in2 + self.c2[k0 + 1]
        out = np.where(x < z[0], (z[0] - x) + self.c2[0], out)
        return np.where(x > z[-1], self.c1[-1] + (x - z[-1]), out)


def _flags(y, q):
    return y > q[:, Q90], y < q[:, Q10]


def qcrps(q: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The CRPS a TSFM gets from its 9 quantiles: 2·mean pinball over 0.1…0.9 (a truncated CRPS, metrics.py), so the
    references can be compared with the TSFMs on the same footing."""
    d = y[:, None] - q
    return 2.0 * np.maximum(TAUS * d, (TAUS - 1.0) * d).mean(axis=1)


# --- the predictors ------------------------------------------------------------------------------------------------
def full_history(y: np.ndarray, te: np.ndarray, t: np.ndarray, grid: Grid, crps_tab: InnovationCRPS) -> dict:
    """(i): the predictive of y_t is the innovation law shifted to φ·y_{t−1}, with the true y_{t−1}."""
    innov, phi = grid.proc.innov, grid.proc.phi
    mu = phi * y[te, t - 1]
    yt = y[te, t]
    q = mu[:, None] + innov.ppf(TAUS)[None, :]
    above, below = _flags(yt, q)
    return {"err": mu - yt, "err50": q[:, 4] - yt, "crps": crps_tab(yt - mu), "qcrps": qcrps(q, yt),
            "pit": innov.cdf(yt - mu), "above90": above, "below10": below, "z2": (yt - mu) ** 2 / innov.s**2}


def gap_references(y: np.ndarray, tg: Targets, grid: Grid, D: np.ndarray, pre: np.ndarray | None = None,
                   chunk_cells: float = 1.2e7) -> dict:
    """(ii) gap-blind and (iii) MNAR oracle for every target, by propagating each onset's density along its gap.

    ``pre`` (per onset, default 0): context points just before the onset that a *random* arm removed (H4d's arm B);
    the last recorded value is then y[o − 1 − pre] and those points are propagated without the MNAR weight.
    Onsets are processed in order of decreasing gap length, so the onsets still in their gap at step k are a prefix.
    Returns per-target arrays (onset-major, aligned with ``tg``) for ``gb`` and ``or``, and the largest difference
    between the gap-blind grid mean and its exact mean φ^(j + pre)·a (a discretisation check)."""
    phi, K = grid.proc.phi, grid.K
    n_t = len(tg)
    pre = np.zeros(tg.e.size, np.int64) if pre is None else np.asarray(pre, np.int64)
    a = y[tg.e, tg.o - 1 - pre]
    tstart = np.concatenate([[0], np.cumsum(tg.ncap)[:-1]])
    out = {p: {q: np.empty(n_t) for q in ("err", "err50", "crps", "qcrps", "pit", "z2")} for p in ("gb", "or")}
    for p in out:
        out[p]["above90"] = np.empty(n_t, bool)
        out[p]["below10"] = np.empty(n_t, bool)
    disc = 0.0
    order = np.argsort(-tg.ncap, kind="stable")
    step = max(64, int(chunk_cells / grid.n))
    for c0 in range(0, order.size, step):
        ids_all = order[c0 : c0 + step]
        nc = tg.ncap[ids_all]
        Pg = grid.row_from(a[ids_all])
        pc = pre[ids_all]
        for p in range(int(pc.max(initial=0))):  # randomly removed context points: no MNAR weight
            rows = pc > p
            Pg[rows] = Pg[rows] @ K
        Po = Pg * D[None, :]
        Po /= np.maximum(Po.sum(axis=1, keepdims=True), 1e-300)
        for k in range(int(nc[0])):
            act = int((nc > k).sum())
            ids = ids_all[:act]
            yt = y[tg.e[ids], tg.o[ids] + k]
            pos = tstart[ids] + k
            exact_mean = phi ** (k + 1 + pre[ids]) * a[ids]
            for name, P in (("gb", Pg[:act]), ("or", Po[:act])):
                s = summarise_rows(P, grid, yt)
                mean = exact_mean if name == "gb" else s["mean"]
                if name == "gb":
                    disc = max(disc, float(np.abs(s["mean"] - exact_mean).max()))
                o = out[name]
                o["err"][pos] = mean - yt
                o["err50"][pos] = s["q"][:, 4] - yt  # median error (TSFMs are scored on their median)
                o["crps"][pos] = s["crps"]
                o["qcrps"][pos] = qcrps(s["q"], yt)
                o["pit"][pos] = s["pit"]
                o["z2"][pos] = (yt - s["mean"]) ** 2 / s["var"]
                o["above90"][pos], o["below10"][pos] = _flags(yt, s["q"])
            if k + 1 < int(nc[0]):
                nxt = int((nc > k + 1).sum())
                Pg = Pg[:nxt] @ K
                Pg /= Pg.sum(axis=1, keepdims=True)
                Po = (Po[:nxt] @ K) * D[None, :]
                Po /= np.maximum(Po.sum(axis=1, keepdims=True), 1e-300)
    out["gb_mean_discretisation"] = disc
    return out


# --- (iv) plug-in gap-blind (R022) ---------------------------------------------------------------------------------
def context_moments(y: np.ndarray, rec: np.ndarray, e: np.ndarray, o: np.ndarray, L: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean and sd (ddof 0) of the *recorded* values in each onset's context [o − L, o) — the window a TSFM sees
    (``tasks.tnow_task``) and the statistics instance normalisation takes from it."""
    idx = o[:, None] - L + np.arange(L)[None, :]
    v, r = y[e[:, None], idx], rec[e[:, None], idx].astype(float)
    n = r.sum(axis=1)
    mu = (v * r).sum(axis=1) / n
    sd = np.sqrt((((v - mu[:, None]) ** 2) * r).sum(axis=1) / n)
    return mu, sd


def plugin_gap_blind(y: np.ndarray, rec: np.ndarray, tg: Targets, grid: Grid, L: int,
                     chunk_cells: float = 1.2e7) -> dict:
    """(iv) the gap-blind predictor (ii) with the stationary mean and sd replaced by the context's own (μ̂, σ̂).

    It forecasts like (ii) but in standardised units: Z ~ K^j((a − μ̂)/σ̂, ·), y = μ̂ + σ̂·Z (for Gaussian innovations,
    the Kalman filter with plug-in moments; φ and the innovation law stay known). Against (ii) it isolates T2's
    normalisation term: what a forecaster gets wrong by estimating the level and scale from a selected record.
    Onsets whose standardised first-step row would fall off the grid (``SAFE_TRUNCATION``) get NaN and are counted.
    Returns per-target arrays (onset-major, aligned with ``tg``), the per-onset ``mu`` / ``sd``, ``unsafe`` and the
    largest gap between the grid mean of Z and its exact value φ^j·(a − μ̂)/σ̂ (``mean_discretisation``)."""
    phi, K, inn = grid.proc.phi, grid.K, grid.proc.innov
    mu, sd = context_moments(y, rec, tg.e, tg.o, L)
    za = (y[tg.e, tg.o - 1] - mu) / sd
    m1 = phi * za
    ok = (inn.cdf(grid.edges[0] - m1) + 1.0 - inn.cdf(grid.edges[-1] - m1)) < SAFE_TRUNCATION
    n_t = len(tg)
    out = {q: np.full(n_t, np.nan) for q in ("err", "err50", "crps", "qcrps", "pit")}
    out["above90"], out["below10"] = np.zeros(n_t, bool), np.zeros(n_t, bool)
    tstart = np.concatenate([[0], np.cumsum(tg.ncap)[:-1]])
    order = np.argsort(-tg.ncap, kind="stable")
    order = order[ok[order]]
    disc = 0.0
    step = max(64, int(chunk_cells / grid.n))
    for c0 in range(0, order.size, step):
        ids_all = order[c0 : c0 + step]
        nc = tg.ncap[ids_all]
        P = grid.row_from(za[ids_all])
        for k in range(int(nc[0])):
            ids = ids_all[: int((nc > k).sum())]
            yt = y[tg.e[ids], tg.o[ids] + k]
            m, s_ = mu[ids], sd[ids]
            s = summarise_rows(P, grid, (yt - m) / s_)
            disc = max(disc, float(np.abs(s["mean"] - phi ** (k + 1) * za[ids]).max()))
            q = m[:, None] + s_[:, None] * s["q"]
            pos = tstart[ids] + k
            out["err"][pos] = m + s_ * s["mean"] - yt
            out["err50"][pos] = q[:, 4] - yt
            out["crps"][pos] = s_ * s["crps"]  # CRPS scales with the scale of the predictive
            out["qcrps"][pos] = qcrps(q, yt)
            out["pit"][pos] = s["pit"]
            out["above90"][pos], out["below10"][pos] = _flags(yt, q)
            if k + 1 < int(nc[0]):
                P = P[: int((nc > k + 1).sum())] @ K
                P /= P.sum(axis=1, keepdims=True)
    out.update(mu=mu, sd=sd, unsafe=int((~ok).sum()), mean_discretisation=disc)
    return out
