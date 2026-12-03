"""D0: synthetic series with known laws (plan.md §9.1).

Families (each with a fixed seed): Gaussian AR(1) (the L4 closed-form case), AR(2), GARCH(1,1) with
Student-t innovations (heavy tails, L10), and a 2-regime switching AR(1). The S2/S1 subset is
``n_per_family`` series of ``length`` steps per family.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from ..masks import rng_for


def ar1(n, phi, rng):
    return lfilter([1.0], [1.0, -phi], rng.standard_normal(n) * np.sqrt(1 - phi**2))


def ar2(n, p1, p2, rng):
    return lfilter([1.0], [1.0, -p1, -p2], rng.standard_normal(n))


def garch_t(n, omega=0.05, a=0.1, b=0.85, nu=5.0, rng=None):
    e = rng.standard_t(nu, n) * np.sqrt((nu - 2) / nu)
    x = np.empty(n)
    s2 = omega / (1 - a - b)
    prev = 0.0
    for t in range(n):
        s2 = omega + a * prev**2 + b * s2
        prev = np.sqrt(s2) * e[t]
        x[t] = prev
    return x


def regime_ar1(n, rng, phi=0.9, mu=(0.0, 3.0), stay=0.99):
    s = np.empty(n, int)
    s[0] = 0
    u = rng.random(n)
    for t in range(1, n):
        s[t] = s[t - 1] if u[t] < stay else 1 - s[t - 1]
    return np.asarray(mu)[s] + ar1(n, phi, rng)


def build(raw_dir=None, n_per_family: int = 50, length: int = 4096, seed: int = 0):
    series, families = [], []
    for i in range(n_per_family):
        series.append(ar1(length, 0.9, rng_for(seed, "ar1", i)))
        families.append("ar1_gauss")
        series.append(ar2(length, 1.2, -0.4, rng_for(seed, "ar2", i)))
        families.append("ar2_gauss")
        series.append(garch_t(length, rng=rng_for(seed, "garch", i)))
        families.append("garch_t5")
        series.append(regime_ar1(length, rng_for(seed, "regime", i)))
        families.append("regime_ar1")
    meta = {"name": "d00_synthetic", "freq": "1", "families": families,
            "split": {"calibration": [0.0, 0.7], "val": [0.7, 0.8], "test": [0.8, 1.0]}}
    return series, meta
