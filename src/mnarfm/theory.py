"""Closed forms from plan.md §5.4, used both as predictions and as unit tests.

Convention: r = 1 recorded, pi(y) = P(r = 1 | y) recording probability, rho = E[pi] recording rate,
m = 1 - rho missing rate. "Up" masking means high values go missing (pi decreasing in y).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

_trapz = getattr(np, "trapezoid", None) or np.trapz


# L1: selection (Bayes) identity -------------------------------------------------------------
def selection_densities(y_grid: np.ndarray, p: np.ndarray, pi: np.ndarray):
    """Recorded and missing densities from a full-data density p and recording probability pi.

    Returns (rho, p1, p0) with p1 = pi*p/rho (recorded values) and p0 = (1-pi)*p/(1-rho) (missing).
    """
    p = np.asarray(p, float)
    pi = np.asarray(pi, float)
    rho = float(_trapz(pi * p, y_grid))
    return rho, pi * p / rho, (1.0 - pi) * p / (1.0 - rho)


# L3: covariance form of the blind-spot bias (T1) ---------------------------------------------
def t1_bias(y: np.ndarray, pi_y: np.ndarray) -> float:
    """E[y | r=0] - E[y] = -Cov(y, pi) / (1 - rho), estimated from full-data draws y and pi(y)."""
    y = np.asarray(y, float)
    pi_y = np.asarray(pi_y, float)
    rho = pi_y.mean()
    cov = np.mean((y - y.mean()) * (pi_y - rho))
    return float(-cov / (1.0 - rho))


def recorded_mean_shift(y: np.ndarray, pi_y: np.ndarray) -> float:
    """E[y | r=1] - E[y] = +Cov(y, pi) / rho."""
    y = np.asarray(y, float)
    pi_y = np.asarray(pi_y, float)
    rho = pi_y.mean()
    return float(np.mean((y - y.mean()) * (pi_y - rho)) / rho)


# L4: probit-Gaussian closed form (Heckman 1979; extended skew-normal, Azzalini 1985) -----------
def probit_selection_moments(alpha: float, beta: float) -> dict:
    """Moments of z ~ N(0,1) split by r, when P(r=1 | z) = Phi(alpha - beta*z).

    beta > 0 is "up" masking. Returns rho, m, recorded mean/var, missing mean/var, tau, delta.
    """
    s = np.sqrt(1.0 + beta**2)
    tau, delta = alpha / s, beta / s
    Phi, phi = norm.cdf(tau), norm.pdf(tau)
    lam1 = phi / Phi  # inverse Mills ratio, recorded side
    lam0 = phi / (1.0 - Phi)  # missing side (selection Phi(-alpha + beta z), i.e. tau -> -tau)
    return {
        "rho": float(Phi),
        "m": float(1.0 - Phi),
        "tau": float(tau),
        "delta": float(delta),
        "mean_rec": float(-delta * lam1),
        "var_rec": float(1.0 - delta**2 * lam1 * (tau + lam1)),
        "mean_mis": float(delta * lam0),
        "var_mis": float(1.0 - delta**2 * lam0 * (lam0 - tau)),
    }


def probit_alpha_for_rate(m: float, beta: float) -> float:
    """Intercept alpha giving missing rate m under P(r=1|z) = Phi(alpha - beta z), z ~ N(0,1)."""
    return float(np.sqrt(1.0 + beta**2) * norm.ppf(1.0 - m))


# L5: PIT of missing values -------------------------------------------------------------------
def pit_density_missing(u: np.ndarray, pi_at_quantile, rho: float) -> np.ndarray:
    """Density of F(y) over missing values: (1 - pi(F^{-1}(u))) / (1 - rho)."""
    return (1.0 - np.asarray(pi_at_quantile(u), float)) / (1.0 - rho)


# L7: normalisation decomposition (T2) ---------------------------------------------------------
def normalisation_terms(mu_obs, sigma_obs, mu, sigma, g_obs, g_oracle) -> dict:
    """Split (forecast with recorded stats) - (forecast with oracle stats) into A + B + C.

    forecast = mu_hat + sigma_hat * g(z). A = mu_obs - mu, B = (sigma_obs - sigma) * g_oracle,
    C = sigma_obs * (g_obs - g_oracle). The three terms sum exactly to the difference.
    """
    a = np.asarray(mu_obs) - np.asarray(mu)
    b = (np.asarray(sigma_obs) - np.asarray(sigma)) * np.asarray(g_oracle)
    c = np.asarray(sigma_obs) * (np.asarray(g_obs) - np.asarray(g_oracle))
    return {"A_loc": a, "B_scale": b, "C_pattern": c, "total": a + b + c}


# L10: tails ----------------------------------------------------------------------------------
def hill(x: np.ndarray, k: int) -> float:
    """Hill (1975) estimator of the tail index xi from the k largest positive values."""
    xs = np.sort(np.asarray(x, float)[np.isfinite(x)])[::-1]
    if k < 2 or k >= xs.size or xs[k] <= 0:
        raise ValueError("need 2 <= k < n and positive order statistics")
    return float(np.mean(np.log(xs[:k])) - np.log(xs[k]))


def recorded_tail_index(xi: float, kappa: float) -> float:
    """Tail index of recorded values when the survival is RV(-1/xi) and pi(y) ~ c * y^(-kappa)."""
    return xi / (1.0 + kappa * xi)


# L11: quantile-grid truncation bound ---------------------------------------------------------
def grid_truncation_bound(tau_max: float, pi_at_q: float, rho: float) -> float:
    """Lower bound on P(y > q_taumax | r = 0) when pi is non-increasing in y."""
    return (1.0 - tau_max) * (1.0 - pi_at_q) / (1.0 - rho)


# L13: stability law (T5) ---------------------------------------------------------------------
def t5_amplification(rho: float) -> float:
    """Unclipped TILT error = prior error x 1/(1 - rho) = prior error / m."""
    return 1.0 / (1.0 - rho)


def t5_tilt_wins(tv_q_p: float, tv_q_p0: float, rho: float) -> bool:
    """TILT beats the gap-blind predictor iff TV(q,p)/(1-rho) < TV(q, p0)."""
    return tv_q_p / (1.0 - rho) < tv_q_p0


def total_variation(y_grid: np.ndarray, f: np.ndarray, g: np.ndarray) -> float:
    return float(0.5 * _trapz(np.abs(np.asarray(f) - np.asarray(g)), y_grid))
