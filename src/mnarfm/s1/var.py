"""D0-VAR: the target with a correlated companion channel — H12's law (plan.md §2.4 H12; builder ``data.d00_var``).

    y_t = φ y_{t−1} + ε_t,   η_t = φ η_{t−1} + ν_t,   x_t = ρ y_t + √(1 − ρ²) η_t,   ε, ν ~ N(0, 1 − φ²)

**The law, exactly.** Given the full past and the contemporaneous x_t, y_t is Gaussian with variance
v_MC = (1 − ρ²)(1 − φ²); without the channel v_U = 1 − φ². By Stein's lemma Cov(y, π(y) | h) = v·E[π′(y) | h], and
averaging over h gives v·E[π′(y)] with y ~ N(0, 1) in both modes. So T1's selection term shrinks by exactly
(1 − ρ²) (×0.91 / 0.75 / 0.51 / 0.19), for any differentiable π (and in the limit for b = ∞). The plan states this
to first order; it is exact for the full-history predictor.

**Modes** (plan.md §2.3):

    U    the target alone
    MC   the channel recorded everywhere and read up to time t (a known contemporaneous covariate)
    MV   the channel masked by its own M2a mechanism (same direction, b and m; its own uniforms)

**References on the T-now targets of y:** (i) full-history (true past of both channels, x_t when it is read) and
(ii) the Kalman filter on what is recorded, treating gaps as missing at random. On the first point of a gap the
Kalman filter knows the state exactly (y_{o−1} recorded, η_{o−1} from x_{o−1}), so (ii) = (i) there; on later points
it adds a history term. A channel read only up to the onset (past covariates) adds nothing here: the companion's
past says nothing about the target's future innovations.
"""

from __future__ import annotations

import numpy as np

RHOS = (0.3, 0.5, 0.7, 0.9)


def kalman_nowcast(y: np.ndarray, rec_y: np.ndarray, x: np.ndarray | None, obs_x: np.ndarray | None, phi: float,
                   rho: float) -> tuple[np.ndarray, np.ndarray]:
    """Causal nowcast of y_t from the recorded y before t and the read x up to and including t.

    State (y_t, η_t), each AR(1) with innovation variance 1 − φ²; x_t = ρ y_t + κ η_t is read exactly when
    ``obs_x``; y_t exactly when ``rec_y``. Returns (mean, var) of y_t before y_t itself is used, for every t.
    Vectorised over series (rows)."""
    S, T = y.shape
    s2, kap = 1.0 - phi**2, np.sqrt(1.0 - rho**2)
    m = np.zeros((S, 2))
    P = np.tile(np.eye(2), (S, 1, 1))  # stationary prior
    mean, var = np.empty((S, T)), np.empty((S, T))
    hx = np.array([rho, kap])
    for t in range(T):
        if t > 0:
            m = phi * m
            P = phi**2 * P
            P[:, 0, 0] += s2
            P[:, 1, 1] += s2
        if x is not None:
            o = obs_x[:, t]
            if o.any():
                Ph = P[o] @ hx  # (n, 2)
                sv = Ph @ hx
                ok = sv > 1e-14
                idx = np.flatnonzero(o)[ok]
                G = Ph[ok] / sv[ok, None]
                m[idx] += G * (x[idx, t] - m[idx] @ hx)[:, None]
                P[idx] -= G[:, :, None] * Ph[ok][:, None, :]
        mean[:, t], var[:, t] = m[:, 0], P[:, 0, 0]
        r = rec_y[:, t]
        if r.any():
            idx = np.flatnonzero(r)
            sv = P[idx, 0, 0]
            ok = sv > 1e-14
            idx, sv = idx[ok], sv[ok]
            G = P[idx, :, 0] / sv[:, None]
            m[idx] += G * (y[idx, t] - m[idx, 0])[:, None]
            P[idx] -= G[:, :, None] * P[idx, 0, :][:, None, :]
            m[idx, 0] = y[idx, t]
    return mean, var


def full_history_mc(y: np.ndarray, x: np.ndarray, phi: float, rho: float, te: np.ndarray, t: np.ndarray) -> np.ndarray:
    """(i) with the channel read at t: E[y_t | true past, x_t] = φ y_{t−1} + ρ (x_t − φ x_{t−1})."""
    return phi * y[te, t - 1] + rho * (x[te, t] - phi * x[te, t - 1])
