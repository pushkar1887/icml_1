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


def kalman_window(y: np.ndarray, rec_y: np.ndarray, x: np.ndarray | None, obs_x: np.ndarray | None, phi: float,
                  rho: float) -> tuple[np.ndarray, np.ndarray]:
    """Smoothed (mean, var) of y_t given every observation in the window — the exact reference of a T-now forecast
    that also reads the channel over the horizon (R023). Rows are windows (N, W); stationary prior at the first step.

    Forward Kalman filter (as ``kalman_nowcast``), then the Rauch–Tung–Striebel pass backwards. With the channel read
    at every step the smoother equals the filter for y (x_{t+1} − φ x_t is independent of the state at t); with gaps
    in the channel (MV) a later x carries information about y_t and only the smoother is exact (test_s1)."""
    N, W = y.shape
    s2, kap = 1.0 - phi**2, np.sqrt(1.0 - rho**2)
    hx = np.array([rho, kap])
    m, P = np.zeros((N, 2)), np.tile(np.eye(2), (N, 1, 1))
    mp, Pp = np.empty((W, N, 2)), np.empty((W, N, 2, 2))  # predicted (before step t's observations)
    mf, Pf = np.empty((W, N, 2)), np.empty((W, N, 2, 2))  # filtered

    def update(idx, h, z):
        Ph = P[idx] @ h
        sv = Ph @ h
        ok = sv > 1e-14
        idx, Ph, sv = idx[ok], Ph[ok], sv[ok]
        G = Ph / sv[:, None]
        m[idx] += G * (z[ok] - m[idx] @ h)[:, None]
        P[idx] -= G[:, :, None] * Ph[:, None, :]

    hy = np.array([1.0, 0.0])
    for t in range(W):
        if t > 0:
            m = phi * m
            P = phi**2 * P
            P[:, 0, 0] += s2
            P[:, 1, 1] += s2
        mp[t], Pp[t] = m, P
        if x is not None and obs_x[:, t].any():
            idx = np.flatnonzero(obs_x[:, t])
            update(idx, hx, x[idx, t])
        if rec_y[:, t].any():
            idx = np.flatnonzero(rec_y[:, t])
            update(idx, hy, y[idx, t])
        mf[t], Pf[t] = m, P
    mean, var = np.empty((N, W)), np.empty((N, W))
    ms, Ps = mf[-1].copy(), Pf[-1].copy()
    mean[:, -1], var[:, -1] = ms[:, 0], Ps[:, 0, 0]
    for t in range(W - 2, -1, -1):
        J = phi * Pf[t] @ np.linalg.inv(Pp[t + 1])  # F = φ I; Pp[t + 1] ⪰ (1 − φ²) I, so it is invertible
        ms = mf[t] + np.einsum("nij,nj->ni", J, ms - mp[t + 1])
        Ps = Pf[t] + J @ (Ps - Pp[t + 1]) @ np.transpose(J, (0, 2, 1))
        mean[:, t], var[:, t] = ms[:, 0], Ps[:, 0, 0]
    return mean, np.maximum(var, 0.0)
