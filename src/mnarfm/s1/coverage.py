"""Does the production bootstrap reach 95% on data with a known truth? (plan.md §7.3: "A D0 coverage simulation (S1)
checks that the bootstrap reaches nominal 95%".)

Each replicate draws a D0 panel, masks it with M2a-up (b = 1, m = 30%) whose intercept and statistics are frozen at
their population values (so π, and therefore the truth, is the same in every replicate), computes two statistics of
the full-history predictor, and their 95% percentile CIs with ``resample.Cells`` exactly as ``aggregate_v2.py`` does
(B = 2000). Coverage = the share of replicates whose CI contains the truth. Beside the production percentile interval,
a candidate small-sample interval is measured: est ± t_{G−1} · se_boot · √(G/(G−1)), G the number of independent
units the rule draws (R020's first run: 82% coverage with 5 entity clusters, 91.5% with 15).

Statistics (both with exact truths, by Gauss–Hermite quadrature):

    mean    mean signed error on masked points   = T1's selection term = −(1 − φ²)·E[D(1 − D)] / E[D]   (Stein)
    ratio   mean CRPS on masked points / mean CRPS on all points (Gaussian CRPS in closed form)

Panels mirror the real test sets' resampling structure (plan.md §7.3; ``resample.py`` picks the rule from the
dataset name, so each panel borrows the name of a set with that rule):

    entity5 … entity120   5 / 15 / 30 / 120 independent series × 2048 ("d07_cgm": entity clusters; D7 has ≈ 5 test
                          patients, D6 hundreds)
    group16               16 recordings × 8 channels sharing time within a recording, corr 0.6 ("d12_skab")
    twoway_d11, twoway_d3 50 sites × 10,424 steps (19 time blocks) and 30 × 21,440 (40 blocks), corr 0.5
                          (pigeonhole over entities × blocks of L + H)
    mbb_d9, mbb_d5        21 channels × 10,541 and 14 × 20,000 steps sharing time, corr 0.6 (moving blocks)

"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import norm
from scipy.stats import t as student_t

from .. import masks, resample

PHI, B_SLOPE, M = 0.9, 1.0, 0.3
L, H = 512, 24
PANELS = {  # name: (dataset whose rule is used, entities, length, cross-sectional corr, channels per recording)
    "entity5": ("d07_cgm", 5, 2048, 0.0, 1), "entity15": ("d07_cgm", 15, 2048, 0.0, 1),
    "entity30": ("d07_cgm", 30, 2048, 0.0, 1), "entity120": ("d07_cgm", 120, 2048, 0.0, 1),
    "group16": ("d12_skab", 128, 2048, 0.6, 8),
    "twoway_d11": ("d11_pemsbay", 50, 10424, 0.5, 50), "twoway_d3": ("d03_coops", 30, 21440, 0.5, 30),
    "mbb_d9": ("d09_weather", 21, 10541, 0.6, 21), "mbb_d5": ("d05_penmanshiel", 14, 20000, 0.6, 14),
}
_X, _W = np.polynomial.hermite_e.hermegauss(80)
GH_X, GH_W = _X, _W / _W.sum()


def population_intercept() -> float:
    """a with E[σ(a + b y)] = m for y ~ N(0, 1)."""
    return float(brentq(lambda a: float(GH_W @ expit(a + B_SLOPE * GH_X)) - M, -20, 20))


def gauss_crps(z: np.ndarray, s: float) -> np.ndarray:
    """CRPS of N(μ, s²) at y, with z = (y − μ)/s (Gneiting & Raftery 2007)."""
    return s * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def truths(a: float) -> dict:
    s = np.sqrt(1 - PHI**2)
    D = expit(a + B_SLOPE * GH_X)
    mean = -(1 - PHI**2) * B_SLOPE * float(GH_W @ (D * (1 - D))) / float(GH_W @ D)
    yprev, z = np.meshgrid(GH_X, GH_X, indexing="ij")
    w2 = GH_W[:, None] * GH_W[None, :]
    Dy = expit(a + B_SLOPE * (PHI * yprev + s * z))
    num = float((w2 * gauss_crps(z, s) * Dy).sum()) / float((w2 * Dy).sum())
    return {"mean": mean, "ratio": num / (s / np.sqrt(np.pi))}


def panel(kind: str, rng: np.random.Generator) -> np.ndarray:
    """(entities, length) stationary AR(1) paths; series of one recording (``per`` channels) share a common shock."""
    from scipy.signal import lfilter

    _, n, T, corr, per = PANELS[kind]
    s = np.sqrt(1 - PHI**2)
    common = np.repeat(rng.standard_normal((n // per, T)), per, axis=0)
    e = (np.sqrt(corr) * common + np.sqrt(1 - corr) * rng.standard_normal((n, T))) * s
    y0 = rng.standard_normal((n, 1))  # stationary start: y_{-1} ~ N(0, 1)
    return lfilter([1.0], [1.0, -PHI], e, axis=1, zi=PHI * y0)[0]


def one_replicate(kind: str, rep: int, a: float, truth: dict, seed, B: int = 2000) -> dict:
    ds = PANELS[kind][0]
    y = panel(kind, masks.rng_for(seed, "coverage", kind, rep))
    n, T = y.shape
    rec = np.stack([mk.recorded for mk in masks.m2a_self_masking(
        list(y), M, (seed, kind, rep), "up", B_SLOPE, "logistic", frozen={"stats": [(0.0, 1.0)] * n, "a": a})])
    s = np.sqrt(1 - PHI**2)
    err = PHI * y[:, :-1] - y[:, 1:]  # full-history error for t = 1..T−1
    miss = ~rec[:, 1:]
    crps = gauss_crps(-err / s, s)
    t_idx = np.arange(1, T)
    bins = (t_idx // 8)[None, :].repeat(n, 0)
    ent = np.arange(n)[:, None].repeat(T - 1, 1)
    key = ent * (T // 8 + 1) + bins
    uk, inv = np.unique(key.ravel(), return_inverse=True)

    def summed(v):
        return np.bincount(inv, weights=v.ravel(), minlength=uk.size)

    cols = {"e_mis": summed(err * miss), "n_mis": summed(miss.astype(float)), "c_mis": summed(crps * miss),
            "c_all": summed(crps), "n_all": summed(np.ones_like(crps))}
    names = [f"valve1/{e // PANELS[kind][4]:02d}/{e % PANELS[kind][4]}" for e in range(n)]  # recording/channel
    cells = resample.Cells(ds, uk // (T // 8 + 1), (uk % (T // 8 + 1)) * 8, names, L, H)
    rng = masks.rng_for(seed, "coverage-boot", kind, rep)
    d = cells.draw(B, rng)
    bs = {k: cells.apply(d, v) for k, v in cols.items()}
    est_mean = cols["e_mis"].sum() / cols["n_mis"].sum()
    est_ratio = (cols["c_mis"].sum() / cols["n_mis"].sum()) / (cols["c_all"].sum() / cols["n_all"].sum())
    boot_mean = bs["e_mis"] / bs["n_mis"]
    boot_ratio = (bs["c_mis"] / bs["n_mis"]) / (bs["c_all"] / bs["n_all"])
    G = independent_units(cells)
    out = {"kind": kind, "rep": rep, "n_cells": int(cells.n if hasattr(cells, "n") else 0), "units": G}
    tq = student_t.ppf(0.975, max(G - 1, 1))
    for name, est, boots in (("mean", est_mean, boot_mean), ("ratio", est_ratio, boot_ratio)):
        lo, hi, _ = resample.ci_p(est, boots)
        # candidate small-sample interval: est ± t_{G−1} · se_boot · √(G/(G−1)) (measured here, not yet in production)
        half = tq * float(np.nanstd(boots)) * np.sqrt(G / max(G - 1, 1))
        out.update({f"{name}_est": est, f"{name}_lo": lo, f"{name}_hi": hi,
                    f"{name}_covered": bool(lo <= truth[name] <= hi),
                    f"{name}_t_lo": est - half, f"{name}_t_hi": est + half,
                    f"{name}_t_covered": bool(est - half <= truth[name] <= est + half)})
    return out


def independent_units(cells) -> int:
    """How many independent units a resampling rule draws: clusters (entity / group), moving blocks (mbb), or the
    smaller margin of the pigeonhole design (two-way)."""
    if cells.kind == "twoway":
        return int(min(cells.n_e, cells.n_t))
    if cells.kind == "mbb":
        return int(np.ceil(cells.n / max(cells.k, 1)))
    return int(cells.n)
