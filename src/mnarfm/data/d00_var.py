"""D0-VAR: bivariate Gaussian panels with a known answer for H12 (plan.md §2.4 H12, §9.2; V2 S0, 2026-12-14).

Each panel is a pair (target y, companion channel x) on one time grid:
    y_t = φ y_{t−1} + ε_t,   η_t = φ η_{t−1} + ν_t,   x_t = ρ y_t + √(1 − ρ²) η_t,
with ε, ν i.i.d. N(0, 1 − φ²) and independent, so y, x and η all have unit stationary variance and the same
autocorrelation φ^k, and Corr(y_t, x_t) = ρ. Given both full histories up to t − 1, x_t − φ x_{t−1} = ρ ε_t + √(1 − ρ²) ν_t,
so Var(y_t | past, x_t) = (1 − ρ²) Var(y_t | past) exactly: a recorded contemporaneous channel shrinks the predictive
variance — and T1's Gaussian selection term, Cov(y, π | h) ≈ π′·Var(y | h) — by the factor (1 − ρ²)
(×0.91 / 0.75 / 0.51 / 0.19 for ρ = 0.3 / 0.5 / 0.7 / 0.9). The Kalman-with-channel reference must reproduce it within
Monte-Carlo error; the TSFMs' ratio is the finding.

Entities: for each ρ and pair i, ``rho<ρ>/<i>/y`` then ``rho<ρ>/<i>/x`` (a ``panels: {kind: group}`` config pairs them).
Split 70/10/20 in time, as D0.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from ..masks import rng_for

RHOS = (0.3, 0.5, 0.7, 0.9)


def pair(n: int, phi: float, rho: float, rng) -> tuple[np.ndarray, np.ndarray]:
    sd = np.sqrt(1 - phi**2)
    eps, nu = rng.standard_normal(n) * sd, rng.standard_normal(n) * sd
    burn = 200
    e = np.concatenate([rng.standard_normal(burn) * sd, eps])
    v = np.concatenate([rng.standard_normal(burn) * sd, nu])
    y = lfilter([1.0], [1.0, -phi], e)[burn:]
    eta = lfilter([1.0], [1.0, -phi], v)[burn:]
    return y, rho * y + np.sqrt(1 - rho**2) * eta


def build(raw_dir=None, n_per_rho: int = 50, length: int = 4096, phi: float = 0.9, seed: int = 0):
    series, names, rhos = [], [], []
    for rho in RHOS:
        for i in range(n_per_rho):
            y, x = pair(length, phi, rho, rng_for(seed, "d00_var", rho, i))
            series += [y, x]
            names += [f"rho{rho:g}/{i:03d}/y", f"rho{rho:g}/{i:03d}/x"]
            rhos += [rho, rho]
    n = length
    meta = {"name": "d00_var", "entities": names, "freq": "1", "phi": phi, "rho": rhos,
            "variance_factor": {f"{r:g}": 1 - r**2 for r in RHOS},
            "split_index": {"calibration": [0, int(0.7 * n)], "val": [int(0.7 * n), int(0.8 * n)], "test": [int(0.8 * n), n]},
            "law": "Var(y_t | past, x_t) = (1 - rho^2) Var(y_t | past) (exact, Gaussian); H12's selection-term factor",
            "source": "synthetic (mnarfm.data.d00_var)", "licence": "ours"}
    return series, meta
