"""Inference procedures (plan.md §7.3). Each function names the law or reference it implements."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def cluster_bootstrap_ci(values, clusters, B: int = 2000, alpha: float = 0.05, rng=None):
    """Percentile CI for a mean, resampling whole clusters (entities). Use with >= 20 clusters."""
    rng = rng or np.random.default_rng(0)
    values = np.asarray(values, float)
    clusters = np.asarray(clusters)
    ids, inv = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inv, weights=values)
    counts = np.bincount(inv).astype(float)
    k = ids.size
    draws = rng.integers(0, k, size=(B, k))
    boot = sums[draws].sum(1) / counts[draws].sum(1)
    est = sums.sum() / counts.sum()
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return float(est), float(lo), float(hi)


def block_bootstrap_ci(values, block_len: int, B: int = 2000, alpha: float = 0.05, rng=None):
    """Moving-block bootstrap (Künsch 1989) percentile CI for the mean of an ordered series."""
    rng = rng or np.random.default_rng(0)
    x = np.asarray(values, float)
    n = x.size
    block_len = int(max(1, min(block_len, n)))
    n_blocks = int(np.ceil(n / block_len))
    starts = rng.integers(0, n - block_len + 1, size=(B, n_blocks))
    idx = (starts[..., None] + np.arange(block_len)).reshape(B, -1)[:, :n]
    boot = x[idx].mean(1)
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return float(x.mean()), float(lo), float(hi)


def diebold_mariano(d, h: int = 1):
    """Diebold & Mariano (1995) test of E[d] = 0 for a loss differential d with a Newey–West variance
    (Bartlett kernel, h - 1 lags; h = forecast horizon). Returns (statistic, two-sided p-value)."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = d.size
    dc = d - d.mean()
    var = dc @ dc / n
    for lag in range(1, max(h, 1)):
        w = 1.0 - lag / h
        var += 2 * w * (dc[lag:] @ dc[:-lag]) / n
    stat = d.mean() / np.sqrt(var / n)
    return float(stat), float(2 * norm.sf(abs(stat)))


def holm(pvals) -> np.ndarray:
    """Holm (1979) step-down adjusted p-values (FWER control, no independence assumption)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = p.size
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def tost_equivalent(ci90_lo: float, ci90_hi: float, margin: float) -> bool:
    """Schuirmann (1987) TOST at level alpha via the (1 - 2·alpha) CI: equivalent iff the 90% CI lies
    inside (-margin, +margin). Used for H6's "changes WQL under M0 by < 2%"."""
    return (-margin < ci90_lo) and (ci90_hi < margin)


def power_n(delta: float, sd: float, alpha: float = 0.05, power: float = 0.8) -> float:
    """Independent paired units needed: n = (z_{1-alpha/2} + z_power)^2 sd^2 / delta^2."""
    return float(((norm.ppf(1 - alpha / 2) + norm.ppf(power)) * sd / delta) ** 2)


def design_effect(k: float, icc: float) -> float:
    """Variance inflation from k correlated windows per cluster: 1 + (k - 1) ICC."""
    return 1.0 + (k - 1.0) * icc
