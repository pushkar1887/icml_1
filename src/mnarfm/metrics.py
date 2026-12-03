"""Forecast and imputation metrics (plan.md §7.2). Laws: L5 (PIT), L8 (proper scores), L9 (no crossing).

Shapes: quantiles ``q`` have shape (..., K) for levels ``taus`` (K,); targets ``y`` have shape (...).
NaN targets are ignored everywhere.
"""

from __future__ import annotations

import numpy as np


def rearrange(q: np.ndarray) -> np.ndarray:
    """L9: sort crossed quantiles (Chernozhukov et al. 2010). Never increases the pinball loss."""
    return np.sort(np.asarray(q, float), axis=-1)


def crossing_share(q: np.ndarray) -> float:
    """Share of quantile vectors with at least one crossing (logged per model, diagnostic step 3)."""
    d = np.diff(np.asarray(q, float), axis=-1)
    return float(np.mean(np.any(d < 0, axis=-1)))


def pinball(q: np.ndarray, y: np.ndarray, taus) -> np.ndarray:
    """Pinball loss per level, shape (..., K). Strictly consistent for the tau-quantile (L8)."""
    taus = np.asarray(taus, float)
    diff = np.asarray(y, float)[..., None] - np.asarray(q, float)
    return np.maximum(taus * diff, (taus - 1.0) * diff)


def wql(q: np.ndarray, y: np.ndarray, taus) -> float:
    """Weighted quantile loss (GluonTS / Chronos convention): mean over tau of 2*sum pinball / sum |y|."""
    y = np.asarray(y, float)
    ok = np.isfinite(y)
    pl = pinball(np.asarray(q)[ok], y[ok], taus)  # (n, K)
    denom = np.abs(y[ok]).sum()
    return float(np.mean(2.0 * pl.sum(axis=0) / denom)) if denom > 0 else float("nan")


def crps_from_quantiles(q: np.ndarray, y: np.ndarray, taus) -> np.ndarray:
    """CRPS ≈ 2 * mean_tau pinball (L8: CRPS = 2∫ pinball dτ, Laio & Tamea 2007).

    Exact in the limit of a fine, evenly spaced midpoint grid. On the 0.1–0.9 grid it omits the outer
    tails; it is then a *truncated* CRPS and must be labelled so.
    """
    return 2.0 * pinball(q, y, taus).mean(axis=-1)


def gaussian_crps(mu, sigma, y) -> np.ndarray:
    """Closed-form CRPS of N(mu, sigma²) (Gneiting & Raftery 2007); reference for test_crps_gaussian."""
    from scipy.stats import norm

    z = (np.asarray(y, float) - mu) / sigma
    return sigma * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def pit_from_quantiles(q: np.ndarray, y: np.ndarray, taus, rng: np.random.Generator) -> np.ndarray:
    """Randomised PIT from a quantile grid (L5).

    Inside the grid: linear interpolation of tau at y. Below q_min: U(0, tau_min). Above q_max:
    U(tau_max, 1). Randomisation keeps the PIT exactly uniform for a calibrated model even though the
    grid stops at tau_max (most TSFMs stop at 0.9).
    """
    q = rearrange(q)
    y = np.asarray(y, float)
    taus = np.asarray(taus, float)
    out = np.full(y.shape, np.nan)
    flat_q = q.reshape(-1, q.shape[-1])
    flat_y = y.reshape(-1)
    flat_o = out.reshape(-1)
    for i in range(flat_y.size):
        yi = flat_y[i]
        if not np.isfinite(yi):
            continue
        qi = flat_q[i]
        if yi < qi[0]:
            flat_o[i] = rng.uniform(0.0, taus[0])
        elif yi > qi[-1]:
            flat_o[i] = rng.uniform(taus[-1], 1.0)
        else:
            flat_o[i] = np.interp(yi, qi, taus)
    return out


def ks_uniform(u: np.ndarray) -> tuple[float, float]:
    """KS distance to U(0,1) and its signed version.

    Signed KS = D+ - D-, where D+ = sup(F_n(u) - u) and D- = sup(u - F_n(u)). It is positive when the
    PIT mass sits at low u (the model's forecasts are too high, e.g. "down" masking), and negative
    when the mass sits near 1 (forecasts too low, e.g. "up" masking, as T1 predicts).
    """
    u = np.sort(np.asarray(u, float)[np.isfinite(u)])
    n = u.size
    if n == 0:
        return float("nan"), float("nan")
    i = np.arange(1, n + 1)
    d_plus = np.max(i / n - u)
    d_minus = np.max(u - (i - 1) / n)
    return float(max(d_plus, d_minus)), float(d_plus - d_minus)


def coverage(q: np.ndarray, y: np.ndarray, taus, lo: float = 0.1, hi: float = 0.9) -> float:
    taus = list(np.round(np.asarray(taus, float), 6))
    il, ih = taus.index(round(lo, 6)), taus.index(round(hi, 6))
    y = np.asarray(y, float)
    ok = np.isfinite(y)
    q = np.asarray(q)[ok]
    return float(np.mean((y[ok] >= q[..., il]) & (y[ok] <= q[..., ih])))


def signed_error(point: np.ndarray, y: np.ndarray) -> float:
    """Mean of (prediction - truth). Under "up" masking, T1 predicts < 0 on masked points (L3)."""
    d = np.asarray(point, float) - np.asarray(y, float)
    return float(np.nanmean(d))


def mase(point: np.ndarray, y: np.ndarray, insample: np.ndarray, season: int = 1) -> float:
    insample = np.asarray(insample, float)
    scale = np.nanmean(np.abs(insample[season:] - insample[:-season]))
    return float(np.nanmean(np.abs(np.asarray(point) - np.asarray(y))) / scale) if scale > 0 else float("nan")
