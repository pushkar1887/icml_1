"""TILT step 0: quantile grid -> CDF on a value grid (plan.md §6.2).

The CDF is the piecewise-linear interpolation of (q_tau, tau) after rearrangement (L9). Beyond the
grid, the mass (tau_min below, 1 - tau_max above) is spread by exponential tails whose rate matches
the slope of the outermost grid interval. That is a placeholder: TILT-tail replaces it with a GPD
fitted to the top and bottom quantiles (B2-tail, S4). Using the same tail rule in B0 and B1 keeps the
S2 comparison fair.
"""

from __future__ import annotations

import numpy as np


TAIL_EPS = 1e-12  # probability mass left outside the value grid


def _tail_scales(q: np.ndarray, taus: np.ndarray) -> tuple[float, float]:
    """Exponential-tail scales that continue the outermost grid slopes in log-probability."""
    s_lo = max((q[1] - q[0]) / max(np.log(taus[1] / taus[0]), 1e-12), 1e-12)
    s_hi = max((q[-1] - q[-2]) / max(np.log((1 - taus[-2]) / (1 - taus[-1])), 1e-12), 1e-12)
    return s_lo, s_hi


def cdf_on_grid(q: np.ndarray, taus, y_grid: np.ndarray) -> np.ndarray:
    """CDF values F(y_grid) for one quantile vector q (K,), with exponential tails."""
    q = np.sort(np.asarray(q, float))
    taus = np.asarray(taus, float)
    y = np.asarray(y_grid, float)
    F = np.interp(y, q, taus)
    s_lo, s_hi = _tail_scales(q, taus)
    lo, hi = y < q[0], y > q[-1]
    F[lo] = taus[0] * np.exp((y[lo] - q[0]) / s_lo)
    F[hi] = 1.0 - (1.0 - taus[-1]) * np.exp(-(y[hi] - q[-1]) / s_hi)
    return F


def value_grid(q: np.ndarray, taus, n: int = 256, n_tail: int = 96) -> np.ndarray:
    """Grid that contains every q_k as a knot (so the untilted inverse CDF is exact at the levels),
    n points inside [q_min, q_max], and n_tail points per tail out to where the tail mass < 1e-12."""
    q = np.sort(np.asarray(q, float))
    taus = np.asarray(taus, float)
    s_lo, s_hi = _tail_scales(q, taus)
    y_lo = q[0] + s_lo * np.log(TAIL_EPS / taus[0])
    y_hi = q[-1] - s_hi * np.log(TAIL_EPS / (1 - taus[-1]))
    inner = np.linspace(q[0], q[-1], n) if q[-1] > q[0] else q[:1]
    return np.unique(np.concatenate([np.linspace(y_lo, q[0], n_tail), inner, q, np.linspace(q[-1], y_hi, n_tail)]))


def cell_masses(F: np.ndarray) -> np.ndarray:
    """Probability mass of each grid cell from CDF values at the grid points (sums to F[-1] - F[0])."""
    return np.diff(F)
