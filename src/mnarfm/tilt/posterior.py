"""TILT step 2: tilt the predictive distribution by (1 - pi) (plan.md §6.2, law L1/L19).

p_hat(y | r=0, h) ∝ (1 - pi(y, h)) q(y | h). With pi ≡ const the tilt is the identity (L19 i).
"""

from __future__ import annotations

import numpy as np

from .density import cdf_on_grid, value_grid


def tilt_quantiles(q: np.ndarray, taus, pi_fn, out_taus=None, n_grid: int = 512) -> np.ndarray:
    """Tilted quantiles for one predictive quantile vector q (K,).

    pi_fn(y) returns the recording probability at values y (vectorised). Returns quantiles of
    p_hat ∝ (1 - pi) q at ``out_taus`` (default: the input levels).
    """
    out_taus = np.asarray(taus if out_taus is None else out_taus, float)
    y = value_grid(q, taus, n_grid)
    F = cdf_on_grid(q, taus, y)
    mass = np.diff(F)
    mid = 0.5 * (y[1:] + y[:-1])
    w = mass * (1.0 - np.clip(pi_fn(mid), 0.0, 1.0))
    if w.sum() <= 0:
        raise ValueError("tilt weights vanish: pi = 1 on the whole support")
    G = np.concatenate([[0.0], np.cumsum(w) / w.sum()])
    # invert the tilted CDF on the grid (piecewise linear between grid points)
    keep = np.concatenate([[True], np.diff(G) > 0])
    return np.interp(out_taus, G[keep], y[keep])


def tilt_mean(q: np.ndarray, taus, pi_fn, n_grid: int = 512) -> float:
    """Mean of the tilted distribution (used for the T-now bias of B1, and for L19 ii)."""
    y = value_grid(q, taus, n_grid)
    F = cdf_on_grid(q, taus, y)
    mass = np.diff(F)
    mid = 0.5 * (y[1:] + y[:-1])
    w = mass * (1.0 - np.clip(pi_fn(mid), 0.0, 1.0))
    return float((w * mid).sum() / w.sum())
