"""Generative M3 on D0: a hidden regime drives both the level and the missingness (plan.md §5.2 M3 row).

    s_t ∈ {0, 1} Markov, P(stay) = 0.98;   y_t = μ_{s_t} + x_t,  x_t = φ x_{t−1} + e_t (unit-variance AR(1));
    P(r_t = 0 | s_t) = σ(a + b·s_t),  a calibrated to the missing rate m.

Selection runs through the latent state, not through y itself: a colluding path (Nabi et al. 2020, Lemma 3; not
identified). T1 still holds with the *induced* recording probability π(y, h) = Σ_s P(s_t = s | y_t, h)(1 − σ(a + b s)):
for the full-history predictor ŷ_t = E[y_t | y_{<t}] (Hamilton filter over the hidden regime),

    E[ŷ_t − y_t | r_t = 0] = E_h[Cov(y_t, π(y_t, h) | h)] / m,

and Cov(y_t, π | h) = Σ_s p_s(1 − q_s)e_s − (Σ_s p_s(1 − q_s))(Σ_s p_s e_s) with p_s = P(s_t = s | h), e_s = E[y_t | s, h],
q_s = σ(a + b s). The check compares the realised mean error on masked points with that average over all points.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit

STAY, MU, PHI = 0.98, (0.0, 1.5), 0.9


def simulate(n_series: int, length: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(y, s), both (n_series, length); s starts from its stationary law (½, ½)."""
    s = np.empty((n_series, length), np.int8)
    s[:, 0] = rng.random(n_series) < 0.5
    flip = rng.random((n_series, length)) > STAY
    for t in range(1, length):
        s[:, t] = np.where(flip[:, t], 1 - s[:, t - 1], s[:, t - 1])
    e = rng.standard_normal((n_series, length)) * np.sqrt(1 - PHI**2)
    x = np.empty_like(e)
    x[:, 0] = rng.standard_normal(n_series)
    for t in range(1, length):
        x[:, t] = PHI * x[:, t - 1] + e[:, t]
    return np.asarray(MU)[s] + x, s


def calibrate(s: np.ndarray, m: float, b: float) -> float:
    """Intercept a with mean over points of σ(a + b s_t) = m (the expected rate on this path, L17)."""
    share1 = float(s.mean())
    lo, hi = -40.0, 40.0
    for _ in range(80):
        a = 0.5 * (lo + hi)
        rate = (1 - share1) * expit(a) + share1 * expit(a + b)
        lo, hi = (a, hi) if rate < m else (lo, a)
    return 0.5 * (lo + hi)


def hamilton(y: np.ndarray, q: np.ndarray) -> dict:
    """Full-history predictions ŷ_t = E[y_t | y_{<t}] and Cov(y_t, π | h) for every t ≥ 1 (q = P(missing | s))."""
    S, T = y.shape
    sd2 = 1.0 - PHI**2
    tr = np.array([[STAY, 1 - STAY], [1 - STAY, STAY]])
    mu = np.asarray(MU)
    f = np.full((S, 2), 0.5)  # P(s_0 | y_0) starts from the stationary law, updated with y_0 below
    lik0 = np.exp(-0.5 * (y[:, :1] - mu[None, :]) ** 2)  # y_0 | s_0 ~ N(μ_s, 1)
    f = f * lik0
    f /= f.sum(1, keepdims=True)
    pred, cov, pmis = np.full((S, T), np.nan), np.full((S, T), np.nan), np.full((S, T), np.nan)
    for t in range(1, T):
        w = f[:, :, None] * tr[None, :, :]  # (S, s', s): P(s_{t−1} = s', s_t = s | h)
        mean = mu[None, None, :] + PHI * (y[:, t - 1, None, None] - mu[None, :, None])  # E[y_t | s', s, y_{t−1}]
        p = w.sum(1)  # P(s_t = s | h)
        e = (w * mean).sum(1) / p  # E[y_t | s_t = s, h]
        ey = (p * e).sum(1)
        epi = (p * (1 - q[None, :])).sum(1)
        cov[:, t] = (p * (1 - q[None, :]) * e).sum(1) - epi * ey
        pred[:, t], pmis[:, t] = ey, 1 - epi
        lik = np.exp(-0.5 * (y[:, t, None, None] - mean) ** 2 / sd2)
        post = w * lik
        f = post.sum(1)
        f /= f.sum(1, keepdims=True)
    return {"pred": pred, "cov": cov, "pmis": pmis}
