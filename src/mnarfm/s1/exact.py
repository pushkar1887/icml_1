"""Exact population values for one D0 mask, by quadrature on the grid (the "predicted" column of every S1 check).

With π fixed (P(missing | y) = D on the grid) and the stationary AR(1) law, these hold for the population; the
simulation must reproduce them within Monte-Carlo error.

* ``m``            missing rate E[D(y)].
* ``t1_all``       T1's selection term over all masked points (prediction − truth): E[(φ y_{t−1} − y_t)·D(y_t)] / m.
* ``above_fh``, ``below_fh``  share of masked points above the full-history predictive's 0.9 quantile, below its 0.1.
* ``high_share``   share of masked points above the mean (0): the polar balance of plan.md §5.2.
* **Scored targets** (gap positions j = 1..H after a recorded value a; the renewal argument of V1's ``hist_pop``):
  the density of "y_s = a recorded, then j points missing" is g(a)·π(a)·P_j(a) with P_j(a) the mass of the forward
  recursion α_1 = K(a, ·)·D, α_{j+1} = (α_j K)·D. The oracle's mean at (j, a) is M_j(a) = ∫ y α_j / P_j, so
    - ``bias_gb``   gap-blind bias  Σ w (φ^j a − M_j(a)) / Σ w
    - ``bias_fh``   full-history bias on the same targets  Σ w (φ E[y_{t−1} | j, a] − M_j(a)) / Σ w
    - ``bias_or``   0 by construction (the oracle is the conditional mean)
    - ``above_gb``, ``below_gb``  exceedance shares of the gap-blind quantiles (the oracle's are 0.1 exactly).
"""

from __future__ import annotations

import numpy as np

from .ar1 import Grid


def _mass_below(R: np.ndarray, grid: Grid, x: np.ndarray) -> np.ndarray:
    """Mass of each row of R (masses on grid cells, any total) below x, with mass spread evenly inside a cell."""
    n, G = R.shape
    Fe = np.zeros((n, G + 1))
    np.cumsum(R, axis=1, out=Fe[:, 1:])
    u = (np.asarray(x, float) - grid.edges[0]) / grid.dy
    k0 = np.clip(np.floor(u).astype(np.int64), 0, G - 1)
    f = np.clip(u - k0, 0.0, 1.0)
    rows = np.arange(n)
    out = Fe[rows, k0] + f * (Fe[rows, k0 + 1] - Fe[rows, k0])
    out = np.where(u < 0, 0.0, out)
    return np.where(u > G, Fe[:, -1], out)


def _row_quantile(R: np.ndarray, grid: Grid, tau: float) -> np.ndarray:
    n, G = R.shape
    Fe = np.zeros((n, G + 1))
    np.cumsum(R / R.sum(axis=1, keepdims=True), axis=1, out=Fe[:, 1:])
    idx = np.clip((Fe < tau).sum(axis=1), 1, G)
    rows = np.arange(n)
    f0, f1 = Fe[rows, idx - 1], Fe[rows, idx]
    return grid.edges[0] + (idx - 1 + (tau - f0) / np.maximum(f1 - f0, 1e-300)) * grid.dy


def population(grid: Grid, D: np.ndarray, H: int, q10: float, q90: float) -> dict:
    """Exact values for one mask; ``q10``, ``q90`` are the innovation law's 0.1 and 0.9 quantiles."""
    y, K, g, phi = grid.y, grid.K, grid.g, grid.proc.phi
    m = float(g @ D)
    beta = K @ D  # P(next point missing | y_{t−1} = y_i)
    t1_all = float(g @ (phi * y * beta - K @ (D * y)) / m)
    KD = K * D[None, :]
    above_fh = float(g @ (beta - _mass_below(KD, grid, phi * y + q90)) / m)
    below_fh = float(g @ _mass_below(KD, grid, phi * y + q10) / m)
    high_share = float(1.0 - _mass_below((g * D)[None, :], grid, np.array([0.0]))[0] / m)

    rows = np.flatnonzero(g * (1.0 - D) > 1e-14 * g.max())  # recorded values a that actually occur
    a, ga = y[rows], g[rows] * (1.0 - D[rows])
    alpha = KD[rows]  # α_1(a, ·)
    gam = K[rows].copy()  # gap-blind j-step law K^j(a, ·)
    prev = None
    W = S_gb = S_fh = U_gb = L_gb = 0.0
    for j in range(1, H + 1):
        Pj = alpha.sum(axis=1)
        ok = Pj > 1e-300  # rows from which a gap of length j is impossible carry no weight
        safe = np.where(ok, Pj, 1.0)
        Mj = alpha @ y / safe
        if j == 1:
            Eprev = a
        else:
            den = prev @ beta
            Eprev = ((prev * beta[None, :]) @ y) / np.where(den > 1e-300, den, 1.0)
        w = np.where(ok, ga * Pj, 0.0)
        W += w.sum()
        S_gb += w @ (phi**j * a - Mj)
        S_fh += w @ (phi * Eprev - Mj)
        U_gb += w @ (1.0 - _mass_below(alpha, grid, _row_quantile(gam, grid, 0.9)) / safe)
        L_gb += w @ (_mass_below(alpha, grid, _row_quantile(gam, grid, 0.1)) / safe)
        if j < H:
            prev = alpha
            alpha = (alpha @ K) * D[None, :]
            gam = gam @ K
    return {"m": m, "t1_all": t1_all, "above_fh": above_fh, "below_fh": below_fh, "high_share": high_share,
            "scored_rate": float(W), "bias_gb": float(S_gb / W), "bias_fh": float(S_fh / W), "bias_or": 0.0,
            "above_gb": float(U_gb / W), "below_gb": float(L_gb / W), "above_or": 0.1, "below_or": 0.1}
