"""S1 theory checks: numbers before proofs (plan.md §11 S1, §5.3 T1-T5, §5.4 laws, §6.2 step 3).

    PYTHONPATH=src python scripts/theory_checks.py --quick --out results/s1_quick   (< 90 s, CPU)
    PYTHONPATH=src python scripts/theory_checks.py --out results/s1_full            (< 2 h, CPU)

CPU only, synthetic data with a known law. Gaussian AR(1) y_t = phi y_{t-1} + e_t, stationary N(0, 1),
innovation variance s_e^2 = 1 - phi^2, so p(y_t | full past) = N(phi y_{t-1}, s_e^2) is exact.
Mask: M2a-up (logistic link, slope b = 1.5, calibrated to the missing rate m) from
``mnarfm.masks.m2a_self_masking``, applied to the concatenation of all chains, so the mask's
standardisation uses (essentially) the population mean and std. The recording probability
pi(y) = expit(-(a + b (y - mu_g)/sd_g)) is then exactly the one the mask used.

Every row of every check is  predicted | measured | mc_se | tolerance | pass.
  * predicted  comes from a formula or a deterministic quadrature (no sampling);
  * measured   comes from simulation, mc_se is a delete-one-group jackknife over independent chains;
  * tolerance  is fixed here, before any run, and never tuned. A tolerance of 0.02 is in units of the
    stationary std of y (sigma_y = 1), so "bias in sigma units" is the raw number.
  * se_ok      = mc_se <= tolerance / 5 (the sample is large enough for the check to have power).
Checks are tagged MUST (tests assert them) or SHOULD (reported, failures are findings).

Checks
  T1_bias, T1_pit  MUST 1  blind-spot bias and PIT of masked points, full-history predictor (a)
  H_decomp         MUST 2  selected-history decomposition: (a) full-history, (b) recorded-history Kalman
                           that skips gaps, (c) = (b) tilted by true pi, oracle MNAR posterior
  H_iter           MUST 3  history iteration, k = 1, 2, 3 Jacobi passes (and the sequential limit)
  T2_scale         MUST 4  recorded vs full location and scale; first-order formula of plan §5.3
  T5_stability     SHOULD 5  injected prior error, TV law and clipped share
  T3_tail          SHOULD 6  Hill index of recorded values, posterior mass above q0.9
  T4_recovery      SHOULD 7  pi recovery with q = p
Not done: T6 (Gamma bounds), T7 (lag vs shadow GMM), T8.

Formulas implemented locally because src/mnarfm/theory.py lacks them (to be moved by the orchestrator):
  * t2_first_order(y, pi_y) = Cov(|y|, pi)/(E|y| E pi)          [plan §5.3 T2, line 438]
  * tilt_stats: Gauss-Hermite rho, Cov(y, pi) and tilted mean of N(mu, v) under (1 - pi); the tilted
    mean minus mu equals theory.t1_bias applied to the predictive N(mu, v) (L3)
  * the exact population bias of every predictor in H_decomp / H_iter (grid recursion, `hist_pop`)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import lfilter
from scipy.special import expit, ndtri
from scipy.stats import norm

try:
    from mnarfm import masks, theory
except ImportError:  # run without PYTHONPATH=src
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from mnarfm import masks, theory

_trapz = theory._trapz
B_SLOPE = 1.5  # default slope of masks.m2a_self_masking
SEED = 20261204

# Tolerances (fixed a priori; plan §5.4 rule: never tuned to make a check pass).
TOL_BIAS = 0.02  # bias of a predictor, sigma_y units
TOL_PIT_BIN = 0.01  # PIT histogram bin probability
TOL_RATIO = 0.15  # ratio bias(b) / T1 predicted from (b)'s own predictive
TOL_SHARE = 0.05
TOL_RATE = 0.005  # realised vs target missing rate (L17: 0.5 percentage points)
TOL_SCALE = 0.01  # relative scale ratio (T2)
TOL_SCALE_FIRST_ORDER = 0.03  # plan formula used as predictor of the std ratio (approximation)
TOL_SHIFT = 0.02
TOL_HILL_IID = 0.015
TOL_HILL_AR = 0.04
TOL_MASS = 0.01
TOL_T4_SUP = 0.05
TOL_T4_L1 = 0.02
TOL_T5_ALGEBRA = 1e-6
TOL_T5_CLIP_SHARE = 0.01

# Gauss-Hermite nodes for E over N(0,1)
_X, _W = np.polynomial.hermite_e.hermegauss(40)
XN, WN = _X, _W / _W.sum()
GLX, GLW = np.polynomial.legendre.leggauss(8)


# ------------------------------------------------------------------------------------------------
# bookkeeping
# ------------------------------------------------------------------------------------------------
CHECKS = {
    "T1_bias": ("MUST", "T1 blind-spot bias of the full-history predictor (a)"),
    "T1_pit": ("MUST", "T1 PIT of masked points under the true conditional"),
    "H_decomp": ("MUST", "selected-history decomposition: (a) vs (b) vs (c) vs oracle"),
    "H_iter": ("MUST", "history iteration, k = 1..3 passes"),
    "T2_scale": ("MUST", "T2 normalisation contamination: recorded location and scale"),
    "T2_formula_std": ("SHOULD", "plan T2 first-order formula as a predictor of the std ratio (a falsifiable claim)"),
    "T5_stability": ("SHOULD", "T5 stability under injected prior error"),
    "T3_tail": ("SHOULD", "T3 tail index and grid-truncated mass"),
    "T4_recovery": ("SHOULD", "T4 pi recovery with q = p"),
}


class Recorder:
    def __init__(self):
        self.rows: list[dict] = []

    def add(self, check, case, quantity, predicted, measured, mc_se, tol, kind="abs", note="", **extra):
        predicted, measured, mc_se = float(predicted), float(measured), float(mc_se)
        diff = measured - predicted
        if kind == "abs":
            ok = abs(diff) <= tol
        elif kind == "ge":  # inequality measured >= predicted (tol = 3 MC s.e.)
            ok = measured >= predicted - tol
        elif kind == "le":
            ok = measured <= predicted + tol
        elif kind == "eq":
            ok = measured == predicted
        else:
            raise ValueError(kind)
        z = diff / mc_se if mc_se > 0 else float("nan")
        se_ok = bool(mc_se <= tol / 5) if (kind == "abs" and tol > 0) else None
        row = dict(check=check, priority=CHECKS[check][0], case=case, quantity=quantity, predicted=predicted,
                   measured=measured, mc_se=mc_se, tolerance=float(tol), kind=kind, diff=diff, z=z,
                   se_ok=se_ok, passed=bool(ok), note=note)
        row.update(extra)
        self.rows.append(row)
        return row

    def of(self, check):
        return [r for r in self.rows if r["check"] == check]


def jackknife(fn, arrays: dict, groups: int = 20):
    """Delete-one-group jackknife over independent chains. arrays: name -> (S, ...) per-chain sums."""
    S = next(iter(arrays.values())).shape[0]
    G = min(groups, S)
    edges = np.linspace(0, S, G + 1).astype(int)
    tot = {k: v.sum(0) for k, v in arrays.items()}
    theta = np.asarray(fn(**tot), float)
    reps = []
    for g in range(G):
        sl = slice(edges[g], edges[g + 1])
        reps.append(np.asarray(fn(**{k: tot[k] - v[sl].sum(0) for k, v in arrays.items()}), float))
    reps = np.array(reps)
    se = np.sqrt((G - 1) / G * ((reps - reps.mean(0)) ** 2).sum(0))
    return theta, se


def per_chain(ii, vals, S):
    return np.bincount(ii, weights=vals, minlength=S)


def mean_se(ii, vals, S):
    th, se = jackknife(lambda s, n: s / n, {"s": per_chain(ii, vals, S), "n": per_chain(ii, np.ones(len(ii)), S)})
    return float(th), float(se)


def ratio_se(ii, num, den, S):
    """Ratio of two means over the same points: mean(num)/mean(den)."""
    th, se = jackknife(lambda a, b: a / b, {"a": per_chain(ii, num, S), "b": per_chain(ii, den, S)})
    return float(th), float(se)


# ------------------------------------------------------------------------------------------------
# panel: independent stationary AR(1) chains with the project's M2a-up mask
# ------------------------------------------------------------------------------------------------
@dataclass
class Panel:
    phi: float
    m: float
    y: np.ndarray  # (S, T)
    rec: np.ndarray  # (S, T) bool, True = recorded
    a: float
    b: float
    mu_g: float
    sd_g: float
    realised_m: float

    @property
    def se2(self):
        return 1.0 - self.phi**2

    @property
    def se(self):
        return float(np.sqrt(self.se2))

    def pi(self, y):
        return expit(-(self.a + self.b * (np.asarray(y, float) - self.mu_g) / self.sd_g))

    @property
    def tag(self):
        return f"phi={self.phi},m={self.m}"


def make_panel(phi, m, S, T, seed=SEED, b=B_SLOPE) -> Panel:
    rng = masks.rng_for(seed, "panel", phi, m)
    se = np.sqrt(1.0 - phi**2)
    x = rng.standard_normal((S, T)) * se
    y_prev = rng.standard_normal((S, 1))  # y_{-1} ~ N(0,1): stationary start
    y, _ = lfilter([1.0], [1.0, -phi], x, axis=1, zi=phi * y_prev)
    mk = masks.m2a_self_masking([y.ravel()], m, (seed, phi, m), "up", b, "logistic")[0]
    return Panel(phi, m, y, mk.recorded.reshape(S, T), float(mk.params["a"]), b, float(y.mean()), float(y.std()),
                 float(mk.realised_m))


def pop_panel(phi, m, b=B_SLOPE) -> Panel:
    """Population law only (no data): intercept a calibrated on the exact N(0,1) marginal."""
    from scipy.optimize import brentq

    a = brentq(lambda a_: 1.0 - float(WN @ expit(-(a_ + b * XN))) - m, -30.0, 30.0)
    return Panel(phi, m, None, None, a, b, 0.0, 1.0, m)


def tilt_stats(mu, v, pf, chunk=100_000):
    """For the predictive N(mu, v) and recording probability pf: rho = E pi, cov = Cov(y, pi) and the
    mean of the tilted law (1 - pi) q / (1 - rho). tilted mean - mu = -cov/(1 - rho) = T1 bias (L3)."""
    mu = np.atleast_1d(np.asarray(mu, float)).ravel()
    sd = np.sqrt(np.broadcast_to(np.asarray(v, float), mu.shape))
    rho, cov = np.empty_like(mu), np.empty_like(mu)
    for a in range(0, mu.size, chunk):
        sl = slice(a, a + chunk)
        z = sd[sl, None] * XN[None, :]
        p = pf(mu[sl, None] + z)
        rho[sl] = p @ WN
        cov[sl] = (z * p) @ WN
    return rho, cov, mu - cov / (1.0 - rho)


def make_rho_next(P):
    """rho_next(y) = P(r_{t+1} = 1 | y_t = y) = E pi(phi y + s_e z), tabulated and interpolated."""
    yy = np.linspace(-10, 10, 4001)
    rt = tilt_stats(P.phi * yy, P.se2, P.pi)[0]
    return lambda y: np.interp(y, yy, rt)


def backward_mean(mu, v, pf, rho_next, chunk=100_000):
    """Mean of the density  N(mu, v) (1 - pi(y)) (1 - rho_next(y)): the posterior of a *history* gap value
    given that the NEXT point is also missing (diagnostic variant 'back1', not in the plan)."""
    mu = np.atleast_1d(np.asarray(mu, float)).ravel()
    sd = np.sqrt(np.broadcast_to(np.asarray(v, float), mu.shape))
    out = np.empty_like(mu)
    for a in range(0, mu.size, chunk):
        sl = slice(a, a + chunk)
        y = mu[sl, None] + sd[sl, None] * XN[None, :]
        w = (1.0 - pf(y)) * (1.0 - rho_next(y)) * WN[None, :]
        out[sl] = (w * y).sum(1) / w.sum(1)
    return out


# ------------------------------------------------------------------------------------------------
# population (deterministic) predictions
# ------------------------------------------------------------------------------------------------
def pop_t1(P: Panel):
    """E over masked points of the T1 bias of the full-history predictor, and over recorded points.

    Masked points have h ~ (1 - rho(h)) N(0,1)/m, so E[err | r=0] = E_{h|r=0}[-Cov(y,pi|h)/(1-rho(h))]
    = -E_h[Cov(y,pi|h)]/m  (the (1 - rho(h)) cancels). Same for recorded: +E_h[Cov]/(1 - m)."""
    rho, cov, _ = tilt_stats(P.phi * XN, P.se2, P.pi)
    m = 1.0 - WN @ rho
    return float(-(WN @ cov) / m), float((WN @ cov) / (1.0 - m)), float(m)


def pop_pit_bins(P: Panel, nb=10, lo=0.0, hi=1.0):
    """Bin probabilities of the PIT of masked points: E_h[int_bin (1 - pi(F_h^{-1}(u))) du]/m, with
    density (1 - pi(F^{-1}(u)))/(1 - rho) per h (T1, L5) and h|r=0 weighted by (1 - rho(h))."""
    m = pop_t1(P)[2]
    out = np.zeros(nb)
    mu = P.phi * XN
    for k in range(nb):
        u = lo + (hi - lo) * (k + 0.5 * (GLX + 1)) / nb
        wu = 0.5 * GLW * (hi - lo) / nb
        y = mu[:, None] + P.se * ndtri(u)[None, :]
        out[k] = (WN[:, None] * (1.0 - P.pi(y)) * wu[None, :]).sum()
    return out / m


def hist_pop(P: Panel, J=60, G=361, A=121, ymax=8.0, amax=4.5, with_mi=False):
    """Exact population bias of every predictor of H_decomp / H_iter, from a grid recursion.

    A masked point t whose last recorded value is y_s = a at distance j = t - s has
    E[y_t | recorded history, r_s+1..t = 0] = M_j(a) by the Markov property; the weight of (j, a) among
    masked points is w_j(a) = N(a; 0,1) pi(a) P_j(a), P_j(a) = P(r_{s+1..t} = 0 | y_s = a)
    (renewal argument). Bias of a predictor X_j(a) = sum w (M - X) / sum w."""
    phi, se2, pf = P.phi, P.se2, P.pi
    yg = np.linspace(-ymax, ymax, G)
    dy = yg[1] - yg[0]
    Kmat = norm.pdf(yg[None, :], loc=phi * yg[:, None], scale=P.se) * dy
    omp = 1.0 - pf(yg)
    ag = np.linspace(-amax, amax, A)
    wa = np.full(A, ag[1] - ag[0])
    wa[[0, -1]] *= 0.5
    U = norm.pdf(yg[None, :], loc=phi * ag[:, None], scale=P.se) * dy * omp[None, :]
    Pm, Mo = np.empty((J, A)), np.empty((J, A))
    for jj in range(J):
        Pm[jj] = U.sum(1)
        Mo[jj] = (U @ yg) / np.maximum(Pm[jj], 1e-300)
        U = (U @ Kmat) * omp[None, :]
    W = norm.pdf(ag)[None, :] * pf(ag)[None, :] * Pm * wa[None, :]
    j = np.arange(1, J + 1)[:, None]
    mu_b = phi**j * ag[None, :]
    v_b = (1.0 - phi ** (2 * j)) * np.ones((1, A))
    _, _, tm = tilt_stats(mu_b.ravel(), v_b.ravel(), pf)
    c = tm.reshape(J, A)  # (c): (b) tilted by true pi
    pred = {"a": None, "b": mu_b, "c": c, "oracle": Mo}
    prev = c
    for k in range(1, 4):  # Jacobi pass k: gap at position j re-conditioned on pass k-1 value at j-1
        new = c.copy()
        _, _, t2 = tilt_stats((phi * prev[:-1]).ravel(), se2, pf)
        new[1:] = t2.reshape(J - 1, A)
        pred[f"iter{k}"] = new
        prev = new
    seq = c.copy()  # sequential plug-in chain = Jacobi fixed point
    for jj in range(1, J):
        seq[jj] = tilt_stats(phi * seq[jj - 1], se2, pf)[2]
    pred["seq"] = seq
    rn = make_rho_next(P)  # diagnostic 'back1': history gaps imputed with the next-point-missing weight
    hb = backward_mean(phi * ag, se2, pf, rn)
    back = c.copy()
    for jj in range(1, J):
        back[jj] = tilt_stats(phi * hb, se2, pf)[2]
        hb = backward_mean(phi * hb, se2, pf, rn)
    pred["back1"] = back
    if with_mi:  # unweighted multiple imputation, K -> infinity: draws from the sequentially tilted chain
        Kt = Kmat * omp[None, :]
        Kt = Kt / Kt.sum(1, keepdims=True)
        TMg = tilt_stats(phi * yg, se2, pf)[2]
        D = norm.pdf(yg[None, :], loc=phi * ag[:, None], scale=P.se) * omp[None, :]
        D = D / D.sum(1, keepdims=True)
        mi = c.copy()
        for jj in range(1, J):
            mi[jj] = D @ TMg
            D = D @ Kt
        pred["mi"] = mi
    return dict(W=W, M=Mo, pred=pred, mu_b=mu_b, c=c, J=J, m_hist=float(W.sum()),
                tail_mass=float(1.0 - W.sum() / max(pop_t1(P)[2], 1e-12)))


def hist_pop_bias(H, name, j_sel=None):
    W, M = H["W"], H["M"]
    sel = np.ones(W.shape[0], bool) if j_sel is None else np.isin(np.arange(1, W.shape[0] + 1), j_sel)
    w = W[sel]
    if name == "a":
        raise ValueError("(a) has no (j, a) table; use pop_t1")
    X = H["pred"][name][sel]
    return float((w * (M[sel] - X)).sum() / w.sum())


# ------------------------------------------------------------------------------------------------
# MUST 1: T1 bias and PIT
# ------------------------------------------------------------------------------------------------
def check_t1(P: Panel, R: Recorder, out: dict):
    S, T = P.y.shape
    phi, se = P.phi, P.se
    yp, yc, rc = P.y[:, :-1], P.y[:, 1:], P.rec[:, 1:]
    bias_pop, rec_pop, m_pop = pop_t1(P)

    # L17: realised missing rate vs target and vs the quadrature rate
    rate_ii = np.repeat(np.arange(S), T)
    th, sem = mean_se(rate_ii, (~P.rec).ravel().astype(float), S)
    R.add("T1_bias", P.tag, "missing_rate_vs_target", P.m, th, sem, TOL_RATE, note="L17: realised m vs target")
    R.add("T1_bias", P.tag, "missing_rate_quadrature_vs_target", P.m, m_pop, 0.0, TOL_RATE,
          note="calibrated intercept evaluated on the exact N(0,1) law")

    ii, tt = np.nonzero(~rc)
    h = yp[ii, tt]
    err = yc[ii, tt] - phi * h
    _, _, tm = tilt_stats(phi * h, P.se2, P.pi)
    plug = tm - phi * h  # -Cov(y,pi|h)/(1-rho(h)) at each masked point's own h
    meas, sem = mean_se(ii, err, S)
    R.add("T1_bias", P.tag, "bias_masked_a", bias_pop, meas, sem, TOL_BIAS,
          note="mean(y - phi y_{t-1}) over masked points vs -E_h[Cov(y,pi|h)]/m; sigma_y units",
          bias_in_innovation_sd=meas / se, n=len(ii))
    pm, psem = mean_se(ii, plug, S)
    d, dse = mean_se(ii, err - plug, S)
    R.add("T1_bias", P.tag, "bias_masked_a_plugin", pm, pm + d, dse, TOL_BIAS,
          note="paired plug-in: mean of -Cov/(1-rho) at the masked points' own h; mc_se is of the paired difference")
    iir, ttr = np.nonzero(rc)
    errr = yc[iir, ttr] - phi * yp[iir, ttr]
    measr, semr = mean_se(iir, errr, S)
    R.add("T1_bias", P.tag, "bias_recorded_a", rec_pop, measr, semr, TOL_BIAS,
          note="recorded side: +E_h[Cov]/(1-m) (L3, mean of the recorded values is lower under up)")

    # PIT of masked points under the true conditional
    u = norm.cdf(err / se)
    nb = 10
    bins = np.minimum((u * nb).astype(int), nb - 1)
    cnt = np.bincount(ii * nb + bins, minlength=S * nb).reshape(S, nb).astype(float)
    th, sev = jackknife(lambda c, n: c / n, {"c": cnt, "n": cnt.sum(1)})
    pred = pop_pit_bins(P, nb)
    dif = np.abs(th - pred)
    R.add("T1_pit", P.tag, "pit_max_bin_error", 0.0, dif.max(), sev[np.argmax(dif)], TOL_PIT_BIN,
          note="max over 10 bins |measured - (1-pi)-tilted density|; predicted 0")
    R.add("T1_pit", P.tag, "pit_top_bin", pred[-1], th[-1], sev[-1], TOL_PIT_BIN, note="mass in u in [0.9, 1]")
    R.add("T1_pit", P.tag, "pit_density_increasing", 1.0, float(np.all(np.diff(th) > -3 * sev[1:])), 0.0, 0.0,
          kind="eq", note="up masking: PIT density increasing in u (L5)")
    out.setdefault("pit_bins", []).append(dict(case=P.tag, bins=[
        dict(bin=k, lo=k / nb, hi=(k + 1) / nb, predicted=float(pred[k]), measured=float(th[k]), mc_se=float(sev[k]))
        for k in range(nb)]))

    # T3 part: mass of masked points above the full-law q0.9 (L11)
    tau = 0.9
    over = (u > tau).astype(float)
    mth, msem = mean_se(ii, over, S)
    exact = pop_pit_bins(P, 1, lo=tau, hi=1.0)[0]
    q = phi * XN + se * ndtri(tau)
    bound = (1 - tau) * (WN @ (1.0 - P.pi(q))) / m_pop
    R.add("T3_tail", P.tag, "mass_above_q90_exact", exact, mth, msem, TOL_MASS,
          note="P(y > conditional q0.9 | r=0): (1-tau)-tilted PIT mass")
    R.add("T3_tail", P.tag, "mass_above_q90_vs_bound", bound, mth, msem, 3 * msem, kind="ge",
          note="L11 lower bound (1-tau)(1-pi(q_tau))/(1-rho) averaged over h|r=0; inequality, tol = 3 MC s.e.")


# ------------------------------------------------------------------------------------------------
# MUST 2 and 3: selected history
# ------------------------------------------------------------------------------------------------
def oracle_interp(H, j, ys):
    """Oracle posterior mean for masked points at distance j from last recorded value ys."""
    ag = np.linspace(-4.5, 4.5, H["M"].shape[1])
    out = np.empty(len(j))
    jc = np.minimum(j, H["J"])
    for jv in np.unique(jc):
        sel = jc == jv
        out[sel] = np.interp(ys[sel], ag, H["M"][jv - 1])
    return out


def check_history(P: Panel, R: Recorder, out: dict):
    S, T = P.y.shape
    phi, se2, pf = P.phi, P.se2, P.pi
    y, rec = P.y, P.rec
    last = np.maximum.accumulate(np.where(rec, np.arange(T)[None, :], -1), axis=1)
    ii, tt = np.nonzero(~rec & (last >= 0))  # masked points with an anchor (a recorded value before)
    ss = last[ii, tt]
    j = tt - ss
    ys = y[ii, ss]
    yt = y[ii, tt]
    pred = {"a": phi * y[ii, tt - 1], "b": phi**j * ys}
    v_b = 1.0 - phi ** (2 * j)  # Kalman variance after j - 1 skipped steps: (1 - phi^{2j}) since s_e^2 = 1-phi^2
    _, _, pred["c"] = tilt_stats(pred["b"], v_b, pf)
    t1_own = pred["c"] - pred["b"]  # T1 predicted from (b)'s own predictive (tilted mean minus mean)

    M = np.full(y.shape, np.nan)
    M[ii, tt] = pred["c"]
    C = np.where(rec, y, M)
    for k in (1, 2, 3):  # Jacobi pass: re-condition on the history completed by pass k-1, then tilt
        prev = C[ii, tt - 1]
        assert np.isfinite(prev).all()
        _, _, pred[f"iter{k}"] = tilt_stats(phi * prev, se2, pf)
        Mk = np.full(y.shape, np.nan)
        Mk[ii, tt] = pred[f"iter{k}"]
        C = np.where(rec, y, Mk)
    # sequential plug-in chain (limit of the passes)
    rn = make_rho_next(P)
    c = np.zeros(S)
    hbk = np.zeros(S)  # diagnostic 'back1' chain: gaps imputed with weight (1-pi)(1-rho_next)
    chain = np.empty_like(y)
    pback = np.empty_like(y)
    for t in range(T):
        gap = ~rec[:, t]
        new, newb = y[:, t].copy(), y[:, t].copy()
        pb = y[:, t].copy()
        if gap.any():
            new[gap] = tilt_stats(phi * c[gap], se2, pf)[2]
            pb[gap] = tilt_stats(phi * hbk[gap], se2, pf)[2]
            newb[gap] = backward_mean(phi * hbk[gap], se2, pf, rn)
        chain[:, t], pback[:, t] = new, pb
        c, hbk = new, newb
    pred["seq"] = chain[ii, tt]
    pred["back1"] = pback[ii, tt]

    H = hist_pop(P, with_mi=True)
    pred["oracle"] = oracle_interp(H, j, ys)
    out.setdefault("tail_mass_beyond_J", {})[P.tag] = H["tail_mass"]

    err = {k: yt - v for k, v in pred.items()}
    err["t1_own"] = t1_own  # not an error: the T1 prediction itself
    bias_a_pop = pop_t1(P)[0]
    n = len(ii)
    S_ = S
    res = {}
    for k in ("a", "b", "c", "iter1", "iter2", "iter3", "seq", "back1", "oracle"):
        res[k] = mean_se(ii, err[k], S_)
        res[k + "_mse"] = float(np.mean(err[k] ** 2))
    res["t1_own"] = mean_se(ii, t1_own, S_)

    def popv(name):
        return bias_a_pop if name == "a" else hist_pop_bias(H, name)

    base = f"anchored masked points n={n}; sigma_y units"
    R.add("H_decomp", P.tag, "bias_a_full_history", popv("a"), *res["a"], TOL_BIAS, note=base)
    R.add("H_decomp", P.tag, "bias_b_recorded_history", popv("b"), *res["b"], TOL_BIAS,
          note="(b) Kalman filter skipping gaps (MCAR-assuming); pop = grid recursion")
    R.add("H_decomp", P.tag, "t1_from_b_own_predictive", float((H["W"] * (H["c"] - H["pred"]["b"])).sum() / H["W"].sum()),
          *res["t1_own"], TOL_BIAS, note="mean of -Cov_qb(y,pi)/(1-rho_qb): what TILT would add to (b)")
    R.add("H_decomp", P.tag, "bias_c_b_tilted_by_true_pi", popv("c"), *res["c"], TOL_BIAS)
    R.add("H_decomp", P.tag, "bias_oracle_posterior", 0.0, *res["oracle"], TOL_BIAS,
          note="exact MNAR posterior mean given recorded history and mask: zero bias by construction (exact law)")
    # ratio and shares
    Bb, T1b, Ba = popv("b"), float((H["W"] * (H["c"] - H["pred"]["b"])).sum() / H["W"].sum()), popv("a")
    r_th, r_se = ratio_se(ii, err["b"], t1_own, S_)
    R.add("H_decomp", P.tag, "ratio_bias_b_over_t1_own", Bb / T1b, r_th, r_se, TOL_RATIO,
          note="the quantity measured as 2.25 on real data", ratio_value=r_th)
    s_th, s_se = ratio_se(ii, err["a"], err["b"], S_)
    R.add("H_decomp", P.tag, "share_a_pure_t1_in_bias_b", Ba / Bb, s_th, s_se, TOL_SHARE,
          note="bias(a)/bias(b): share of (b)'s bias that is the pure T1 term at the true predictive")
    hist_th, hist_se = mean_se(ii, err["b"] - err["a"], S_)
    R.add("H_decomp", P.tag, "history_term_b_minus_a", Bb - Ba, hist_th, hist_se, TOL_BIAS,
          note="E[mu_a - mu_b | masked]: bias carried by the selected history")

    # MUST 3
    base3 = "k Jacobi passes: impute gaps with the tilted posterior mean, re-condition, tilt"
    for k in (1, 2, 3):
        R.add("H_iter", P.tag, f"bias_pass_{k}", popv(f"iter{k}"), *res[f"iter{k}"], TOL_BIAS, note=base3)
    R.add("H_iter", P.tag, "bias_pass_0_is_c", popv("c"), *res["c"], TOL_BIAS, note="pass 0 = (c)")
    R.add("H_iter", P.tag, "bias_sequential_limit", popv("seq"), *res["seq"], TOL_BIAS,
          note="sequential plug-in chain = fixed point of the passes")
    R.add("H_iter", P.tag, "bias_back1_diagnostic", popv("back1"), *res["back1"], TOL_BIAS,
          note="DIAGNOSTIC (derived here, not in the plan): history gaps imputed with weight (1-pi)(1-rho_next), "
               "i.e. also conditioning on the next point being missing; target tilted by (1-pi) only")
    cover = {k: float((j <= k + 1).mean()) for k in (0, 1, 2, 3)}
    out.setdefault("summary", []).append(dict(
        case=P.tag, n=n, bias={k: res[k][0] for k in ("a", "b", "c", "iter1", "iter2", "iter3", "seq", "back1", "oracle")},
        bias_se={k: res[k][1] for k in ("a", "b", "c", "iter1", "iter2", "iter3", "seq", "back1", "oracle")},
        bias_pop={k: popv(k) for k in ("a", "b", "c", "iter1", "iter2", "iter3", "seq", "back1", "mi", "oracle")},
        mse={k: res[k + "_mse"] for k in ("a", "b", "c", "iter1", "iter2", "iter3", "seq", "back1", "oracle")},
        t1_own=res["t1_own"][0], ratio=r_th, ratio_pop=Bb / T1b, share_a=s_th,
        share_t1_own=res["t1_own"][0] / res["b"][0], history_term=hist_th,
        coverage_by_pass=cover, mean_run_position=float(j.mean()), frac_j1=float((j == 1).mean())))

    # bias by run position (informational)
    groups = [("j=1", [1]), ("j=2", [2]), ("j=3", [3]), ("j>=4", list(range(4, 200)))]
    rows = []
    for gname, js in groups:
        sel = np.isin(j, js)
        if sel.sum() < 50:
            continue
        for k in ("a", "b", "c", "iter1", "iter2", "iter3", "seq", "back1", "oracle"):
            val, se_ = mean_se(ii[sel], err[k][sel], S_)
            rows.append(dict(case=P.tag, position=gname, predictor=k, share_of_masked=float(sel.mean()), bias=val,
                             mc_se=se_, bias_pop=(hist_pop_bias(H, k, js[: H["J"]]) if k != "a" else float("nan"))))
    out.setdefault("by_position", []).extend(rows)


def ratio_sweep(quick: bool):
    """Deterministic (no sampling) sweep of R = bias(b)/T1-from-(b)'s-own-predictive over persistence, missing
    rate and selection slope: where does the real-data 2.25 live? Information only, no pass/fail."""
    grid = ([(1.5, 0.9, 0.3), (1.5, 0.95, 0.5), (1.5, 0.98, 0.3), (1.5, 0.98, 0.5)] if quick else
            [(b, phi, m) for b in (1.5, 3.0) for phi in (0.5, 0.8, 0.9, 0.95, 0.98) for m in (0.1, 0.3, 0.5)])
    rows = []
    for b, phi, m in grid:
        P = pop_panel(phi, m, b)
        H = hist_pop(P, J=100 if quick else 120, G=401 if quick else 481)
        t1 = float((H["W"] * (H["c"] - H["pred"]["b"])).sum() / H["W"].sum())
        bb = hist_pop_bias(H, "b")
        rows.append(dict(slope_b=b, phi=phi, m=m, bias_a=pop_t1(P)[0], bias_b=bb, t1_own_b=t1, ratio=bb / t1,
                         bias_c=hist_pop_bias(H, "c"), bias_iter3=hist_pop_bias(H, "iter3"),
                         bias_seq=hist_pop_bias(H, "seq"), bias_back1=hist_pop_bias(H, "back1"),
                         tail_mass_beyond_J=H["tail_mass"]))
    return rows


# ------------------------------------------------------------------------------------------------
# MUST 4: T2 scale contamination
# ------------------------------------------------------------------------------------------------
def t2_first_order(y, pi_y):
    """Plan §5.3 T2 (line 438): relative bias of the recorded scale = Cov(|y|, pi) / (E|y| E pi)."""
    y, pi_y = np.abs(np.asarray(y, float)), np.asarray(pi_y, float)
    return float(np.mean((y - y.mean()) * (pi_y - pi_y.mean())) / (y.mean() * pi_y.mean()))


def check_t2(P: Panel, R: Recorder, out: dict):
    S, T = P.y.shape
    y, r = P.y, P.rec.astype(float)
    ay = np.abs(y)
    arr = {k: v.sum(1) for k, v in dict(n=np.ones_like(y), r=r, ay=ay, ayr=ay * r, y=y, yr=y * r, y2=y * y,
                                         y2r=y * y * r).items()}

    def stats(n, r, ay, ayr, y, yr, y2, y2r):
        mean_all, var_all = y / n, y2 / n - (y / n) ** 2
        mean_rec = yr / r
        var_rec = y2r / r - mean_rec**2
        return np.array([(ayr / r) / (ay / n) - 1.0, np.sqrt(var_rec / var_all) - 1.0,
                         (mean_rec - mean_all) / np.sqrt(var_all), np.sqrt((y2r / r) / (y2 / n)) - 1.0])

    th, se = jackknife(stats, arr)
    z = np.linspace(-9, 9, 36001)
    nz, piz = norm.pdf(z), P.pi(z)
    E = lambda f: float(_trapz(nz * f, z))  # noqa: E731
    rho, Eab, Eabp = E(piz), E(np.abs(z)), E(np.abs(z) * piz)
    formula = (Eabp - Eab * rho) / (Eab * rho)  # Cov(|y|,pi)/(E|y| E pi), exact quadrature
    std_exact = np.sqrt(E(z * z * piz) / rho - (E(z * piz) / rho) ** 2) - 1.0
    shift = E(z * piz) / rho  # Cov(y,pi)/rho for y ~ N(0,1) (E y = 0)
    rms = np.sqrt(E(z * z * piz) / rho) - 1.0  # sqrt(1 + Cov(y^2,pi)/Epi) - 1: plan formula applied to y^2
    out.setdefault("t2", []).append(dict(case=P.tag, mean_abs_ratio=th[0] + 1, std_ratio=th[1] + 1, formula=formula + 1,
                                         std_exact=std_exact + 1, mean_shift=th[2], mean_shift_pred=shift))
    R.add("T2_scale", P.tag, "mean_abs_scale_ratio_minus_1", formula, th[0], se[0], TOL_SCALE,
          note="measured E|y|r / E r over E|y| minus 1 vs plan formula Cov(|y|,pi)/(E|y| Epi) (identity for the "
               "mean-abs scale; population quadrature)")
    R.add("T2_scale", P.tag, "std_ratio_minus_1_exact", std_exact, th[1], se[1], TOL_SCALE,
          note="std about the recorded mean (what TSFMs use) vs exact selected-normal variance")
    R.add("T2_formula_std", P.tag, "std_ratio_minus_1_vs_plan_formula", formula, th[1], se[1], TOL_SCALE_FIRST_ORDER,
          note="plan formula used as a predictor of the std ratio: approximation check, not an identity")
    R.add("T2_scale", P.tag, "rms_about_full_mean_ratio_minus_1", rms, th[3], se[3], TOL_SCALE,
          note="sqrt(E[y^2|r=1]/E y^2) - 1 = sqrt(1 + Cov(y^2,pi)/Epi) - 1: the plan's formula with y^2 in place of "
               "|y| is exact for the RMS scale; the std about the recorded mean is smaller by the squared mean shift")
    R.add("T2_scale", P.tag, "recorded_mean_shift", shift, th[2], se[2], TOL_SHIFT,
          note="(E[y|r=1]-E y)/sigma = Cov(y,pi)/rho; location term A of L7")
    sample_formula = t2_first_order(y.ravel()[:200_000], P.pi(y.ravel()[:200_000]))
    out["t2"][-1]["formula_sample"] = sample_formula


# ------------------------------------------------------------------------------------------------
# SHOULD 5: T5 stability, SHOULD 7: T4 recovery (single conditional law p(y | h))
# ------------------------------------------------------------------------------------------------
def _cases():
    return [("marginal", 0.0, 1.0), ("phi0.5_h1", 0.5, 1.0), ("phi0.9_h1", 0.9, 1.0)]


def check_t5(P: Panel, R: Recorder, out: dict, quick: bool):
    n_sim = 400_000 if quick else 4_000_000
    for cname, phi, h in _cases():
        mu, sg = phi * h, float(np.sqrt(1 - phi**2))
        rng = masks.rng_for(SEED, "t5", cname)
        ysim = mu + sg * rng.standard_normal(n_sim)
        rsim = rng.random(n_sim) < P.pi(ysim)
        yrec = ysim[rsim]
        y = mu + sg * np.linspace(-9, 9, 36001)
        dy = y[1] - y[0]
        p = norm.pdf(y, mu, sg)
        pi = P.pi(y)
        rho = float(_trapz(pi * p, y))
        p1, p0 = pi * p / rho, (1 - pi) * p / (1 - rho)
        for delta in (0.0, 0.25, 0.5):
            for s in (1.0, 1.25):
                case = f"{cname},m={P.m},delta={delta},s={s}"
                q = norm.pdf(y, mu + delta * sg, s * sg)
                qf = lambda yy: norm.pdf(yy, mu + delta * sg, s * sg)  # noqa: E731
                tv_qp = theory.total_variation(y, q, p)
                tv_qp0 = theory.total_variation(y, q, p0)
                pihat = pi * p / q
                p0_unc = (q - rho * p1) / (1 - rho)  # signed: pi_hat unclipped
                tv_unc = theory.total_variation(y, p0_unc, p0)
                num = (1 - np.minimum(pihat, 1.0)) * q
                p0_clip = num / _trapz(num, y)
                tv_clip = theory.total_variation(y, p0_clip, p0)
                c = float(_trapz(np.maximum(pi * p - q, 0.0), y))  # clipped mass
                Z = 1 - rho
                bound = 0.5 * (c / (Z + c) + c * (Z + 2 * c) / (Z * (Z + c)))
                share_q = float(_trapz(q * (pihat > 1), y))
                pred_share = float(_trapz(p1 * (pihat > 1), y))
                pihat_rec = P.pi(yrec) * norm.pdf(yrec, mu, sg) / qf(yrec)
                meas_share = float((pihat_rec > 1).mean())
                se_share = float(np.sqrt(max(meas_share * (1 - meas_share), 1e-12) / len(yrec)))
                pred_tv = tv_qp / (1 - rho)
                R.add("T5_stability", case, "tv_tilt_unclipped_algebra", pred_tv, tv_unc, 0.0, TOL_T5_ALGEBRA,
                      note="TV(p0_hat, p0) = TV(q,p)/(1-rho), unclipped (signed) tilt on a grid; deterministic",
                      tv_q_p=tv_qp, tv_q_p0=tv_qp0, rho=rho, amplification=theory.t5_amplification(rho))
                R.add("T5_stability", case, "clip_term_within_bound", bound, abs(tv_clip - tv_unc), 0.0, 1e-9, kind="le",
                      note="|TV_clipped - TV_unclipped| <= derived bound(c, 1-rho); bound derived here [to verify]",
                      clipped_mass=c, tv_clipped=tv_clip)
                R.add("T5_stability", case, "clipped_share_recorded", pred_share, meas_share, se_share, TOL_T5_CLIP_SHARE,
                      note="P(pi_hat > 1) over recorded values: quadrature vs simulation (pi_hat = pi p / q)",
                      clipped_share_q_mass=share_q)
                wins_pred = theory.t5_tilt_wins(tv_qp, tv_qp0, rho)
                wins_meas = bool(tv_clip < tv_qp0)
                R.add("T5_stability", case, "tilt_beats_gap_blind", float(wins_pred), float(wins_meas), 0.0, 0.0, kind="eq",
                      note="unclipped criterion TV(q,p)/(1-rho) < TV(q,p0) vs the clipped TILT actually run; "
                           "mismatch = clipping matters",
                      tv_clipped=tv_clip, tv_gap_blind=tv_qp0, tv_unclipped_formula=pred_tv)


def check_t4(P: Panel, R: Recorder, out: dict, quick: bool):
    n = 1_000_000 if quick else 4_000_000
    reps = 3 if quick else 8
    for cname, phi, h in _cases():
        mu, sg = phi * h, float(np.sqrt(1 - phi**2))
        edges = np.linspace(mu - 5 * sg, mu + 5 * sg, 1001)
        cen, dx = 0.5 * (edges[1:] + edges[:-1]), edges[1] - edges[0]
        lo, hi = mu + sg * ndtri(0.02), mu + sg * ndtri(0.98)
        reg = (cen >= lo) & (cen <= hi)
        sup, l1 = [], []
        for rep in range(reps):
            rng = masks.rng_for(SEED, "t4", cname, rep)
            y = mu + sg * rng.standard_normal(n)
            r = rng.random(n) < P.pi(y)
            yr = y[r]
            bw = 0.9 * min(yr.std(), (np.quantile(yr, 0.75) - np.quantile(yr, 0.25)) / 1.34) * len(yr) ** -0.2
            dens = np.histogram(yr, edges)[0] / (len(yr) * dx)
            dens = gaussian_filter1d(dens, bw / dx, mode="nearest")
            pihat = r.mean() * dens / norm.pdf(cen, mu, sg)  # T4: pi = rho p1 / q with q = p
            err = np.abs(pihat - P.pi(cen))
            sup.append(err[reg].max())
            w1 = (P.pi(cen) * norm.pdf(cen, mu, sg))[reg]
            l1.append((w1 * err[reg]).sum() / w1.sum())
        for name, v, tol in (("sup_error_central_96pct", sup, TOL_T4_SUP), ("l1_error_weighted_by_p1", l1, TOL_T4_L1)):
            v = np.array(v)
            R.add("T4_recovery", f"{cname},m={P.m}", name, 0.0, v.mean(), v.std(ddof=1) / np.sqrt(reps), tol,
                  note=f"KDE of recorded values (Silverman), n={n}, {reps} replicates; error -> 0 as n grows")


# ------------------------------------------------------------------------------------------------
# SHOULD 6: T3 tail (Hill) and Pareto mass above q0.9
# ------------------------------------------------------------------------------------------------
def hill_groups(x_groups, frac):
    est = []
    for x in x_groups:
        k = max(int(frac * len(x)), 10)
        est.append(theory.hill(x, k))
    est = np.array(est)
    return float(est.mean()), float(est.std(ddof=1) / np.sqrt(len(est)))


def check_t3_tail(R: Recorder, out: dict, quick: bool):
    # (i) iid exact Pareto, power-law selection pi = y^-kappa: recorded survival is exactly Pareto
    n = 1_500_000 if quick else 12_000_000
    G = 20
    for xi, kappa in ((0.5, 1.0), (0.3, 1.0), (0.5, 0.5)):
        rng = masks.rng_for(SEED, "t3", xi, kappa)
        y = rng.random(n) ** (-xi)
        rec = rng.random(n) < y ** (-kappa)
        rho = (1 / xi) / (1 / xi + kappa)
        xr = theory.recorded_tail_index(xi, kappa)
        case = f"iid_pareto,xi={xi},kappa={kappa}"
        groups = np.array_split(np.arange(n), G)
        m_rec, se_rec = hill_groups([y[g][rec[g]] for g in groups], 0.01)
        m_full, se_full = hill_groups([y[g] for g in groups], 0.01)
        R.add("T3_tail", case, "hill_recorded", xr, m_rec, se_rec, TOL_HILL_IID, note="xi/(1+kappa xi) [L10]")
        R.add("T3_tail", case, "hill_full", xi, m_full, se_full, TOL_HILL_IID, note="control: full series, tail index xi")
        # mass of missing values above the full-law q0.9
        qt = 0.1 ** (-xi)
        miss = ~rec
        above = (y[miss] > qt).astype(float)
        sec = np.array_split(np.arange(len(above)), G)
        arr = {"a": np.array([above[s].sum() for s in sec]), "n": np.array([float(len(s)) for s in sec])}
        th, se = jackknife(lambda a, n: a / n, arr)
        pi_q = qt ** (-kappa)
        exact = 0.1 * (1 - rho * pi_q) / (1 - rho)
        bound = theory.grid_truncation_bound(0.9, pi_q, rho)
        R.add("T3_tail", case, "mass_above_q90_exact", exact, th, se, TOL_MASS,
              note="Pareto closed form 0.1 (1 - rho pi(q))/(1 - rho)")
        R.add("T3_tail", case, "mass_above_q90_vs_bound", bound, th, se, 3 * se, kind="ge", note="L11 bound, inequality")
    # (ii) AR(1) with positive Pareto innovations: same tail index xi, tail-only claim
    S, T = (200, 5000) if quick else (800, 15000)
    xi, kappa, phi = 0.4, 1.0, 0.5
    rng = masks.rng_for(SEED, "t3ar")
    e = rng.random((S, T)) ** (-xi)
    y = lfilter([1.0], [1.0, -phi], e, axis=1)
    rec = rng.random((S, T)) < np.minimum(1.0, y ** (-kappa))
    xr = theory.recorded_tail_index(xi, kappa)
    sg = np.array_split(np.arange(S), G)
    est_rec = np.array([theory.hill(y[g][rec[g]], int(0.005 * rec[g].sum())) for g in sg])
    est_full = np.array([theory.hill(y[g].ravel(), int(0.005 * y[g].size)) for g in sg])
    m_rec, se_rec = float(est_rec.mean()), float(est_rec.std(ddof=1) / np.sqrt(G))
    m_full, se_full = float(est_full.mean()), float(est_full.std(ddof=1) / np.sqrt(G))
    rel = est_rec - est_full / (1 + kappa * est_full)
    R.add("T3_tail", f"ar1_pareto,phi={phi},xi={xi},kappa={kappa}", "hill_recorded", xr, m_rec, se_rec, TOL_HILL_AR,
          note="tail-only claim; second-order bias of Hill and clustering are inside the tolerance or are a finding")
    R.add("T3_tail", f"ar1_pareto,phi={phi},xi={xi},kappa={kappa}", "hill_full", xi, m_full, se_full, TOL_HILL_AR,
          note="control: no selection. If this fails, Hill's second-order bias for the linear process (not the "
               "selection law) is the cause")
    R.add("T3_tail", f"ar1_pareto,phi={phi},xi={xi},kappa={kappa}", "hill_recorded_vs_full_relation",
          0.0, float(rel.mean()), float(rel.std(ddof=1) / np.sqrt(G)), TOL_HILL_AR,
          note="POST-HOC diagnostic (added after the two absolute rows failed): xi_rec_hat - xi_full_hat/(1+kappa "
               "xi_full_hat), which cancels the Hill bias shared by both estimates")


# ------------------------------------------------------------------------------------------------
# driver
# ------------------------------------------------------------------------------------------------
def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def fmt(x):
    return f"{x:+.4f}" if isinstance(x, (float, np.floating)) else str(x)


def print_check(R: Recorder, check: str, quantities: list[str] | None = None):
    rows = R.of(check)
    if not rows:
        return
    print(f"\n== {check} [{CHECKS[check][0]}] {CHECKS[check][1]}")
    print(f"{'case':44s} {'quantity':34s} {'predicted':>10s} {'measured':>10s} {'mc_se':>8s} {'tol':>8s} {'ok':>5s}")
    for r in rows:
        if quantities and r["quantity"] not in quantities:
            continue
        print(f"{r['case'][:44]:44s} {r['quantity'][:34]:34s} {r['predicted']:+10.4f} {r['measured']:+10.4f} "
              f"{r['mc_se']:8.4f} {r['tolerance']:8.4f} {'PASS' if r['passed'] else 'FAIL':>5s}")


def run(quick: bool, out_dir, seed: int = SEED, verbose: bool = True, only=None) -> dict:
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    T = 1024
    S_by_m = {0.1: 700, 0.3: 520} if quick else {0.1: 6000, 0.3: 6000}  # chains per panel; SE <= tol/5 targeted
    S = max(S_by_m.values())
    R, aux = Recorder(), {}
    want = lambda c: only is None or c in only  # noqa: E731
    panels = {}
    for phi in (0.5, 0.9):
        for m in (0.1, 0.3):
            P = make_panel(phi, m, S_by_m[m], T, seed)
            panels[(phi, m)] = P
            if want("T1_bias") or want("T1_pit") or want("T3_tail"):
                check_t1(P, R, aux)
            if want("H_decomp") or want("H_iter"):
                check_history(P, R, aux)
            if want("T2_scale") or want("T2_formula_std"):
                check_t2(P, R, aux)
            if verbose:
                print(f"[{time.time() - t0:6.1f}s] panel {P.tag} done (realised m = {P.realised_m:.4f})", flush=True)
    if want("H_decomp"):
        aux["sweep"] = ratio_sweep(quick)
        if verbose:
            print(f"[{time.time() - t0:6.1f}s] ratio sweep done")
    P_ref = panels[(0.9, 0.3)]
    if want("T5_stability"):
        check_t5(P_ref, R, aux, quick)
    if want("T4_recovery"):
        check_t4(P_ref, R, aux, quick)
    if want("T3_tail"):
        check_t3_tail(R, aux, quick)
    if verbose:
        print(f"[{time.time() - t0:6.1f}s] all checks done")

    # outputs
    for check in CHECKS:
        write_csv(out_dir / f"{check}.csv", R.of(check))
    if "pit_bins" in aux:
        write_csv(out_dir / "T1_pit_bins.csv", [dict(case=b["case"], **bb) for b in aux["pit_bins"] for bb in b["bins"]])
    if "by_position" in aux:
        write_csv(out_dir / "H_by_position.csv", aux["by_position"])
    if "summary" in aux:
        write_csv(out_dir / "H_summary.csv", [
            dict(case=s["case"], n=s["n"], **{f"bias_{k}": v for k, v in s["bias"].items()},
                 **{f"se_{k}": v for k, v in s["bias_se"].items()}, **{f"pop_{k}": v for k, v in s["bias_pop"].items()},
                 **{f"mse_{k}": v for k, v in s["mse"].items()}, t1_own=s["t1_own"], ratio=s["ratio"],
                 ratio_pop=s["ratio_pop"], share_a=s["share_a"], history_term=s["history_term"],
                 **{f"coverage_pass{k}": v for k, v in s["coverage_by_pass"].items()}) for s in aux["summary"]])
    if "sweep" in aux:
        write_csv(out_dir / "H_ratio_sweep.csv", aux["sweep"])
    if "t2" in aux:
        write_csv(out_dir / "T2_summary.csv", aux["t2"])

    summary = {"meta": dict(mode="quick" if quick else "full", seed=seed, n_series_max=S, n_series_by_m={str(k): v for k, v in S_by_m.items()}, length=T,
                            slope_b=B_SLOPE, runtime_s=time.time() - t0,
                            not_done=["T6 (Gamma bounds)", "T7 (lag vs shadow GMM)", "T8"],
                            note="tolerances in sigma_y units; se_ok = mc_se <= tolerance/5"),
               "checks": {}}
    for check, (prio, title) in CHECKS.items():
        rows = R.of(check)
        if not rows:
            continue
        keep = ("case", "quantity", "predicted", "measured", "mc_se", "tolerance", "kind", "z", "se_ok", "passed")
        summary["checks"][check] = dict(
            title=title, priority=prio, pass_=all(r["passed"] for r in rows), n_rows=len(rows),
            n_fail=sum(not r["passed"] for r in rows), all_se_ok=all(r["se_ok"] in (True, None) for r in rows),
            rows=[{k: r[k] for k in keep} for r in rows])
    summary["meta"]["runtime_s"] = time.time() - t0
    summary["ratio_sweep"] = aux.get("sweep", [])
    summary["history_summary"] = aux.get("summary", [])
    summary["checks_json_note"] = "per check, rows[*] carry predicted, measured, mc_se, tolerance, passed"
    text = json.dumps(summary, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    text = text.replace('"pass_"', '"pass"')
    (out_dir / "summary.json").write_text(text)
    if verbose:
        for check in CHECKS:
            print_check(R, check)
        print_history(aux)
        print("\nSUMMARY", {c: ("PASS" if v["pass_"] else f"FAIL({v['n_fail']})") for c, v in summary["checks"].items()})
        print(f"runtime {summary['meta']['runtime_s']:.1f} s; wrote {out_dir}")
    return json.loads(text)


def print_history(aux):
    print("\n== bias decomposition (sigma_y units; masked points with an anchor)")
    keys = ("a", "b", "c", "iter1", "iter2", "iter3", "seq", "back1", "oracle")
    print(f"{'case':16s} " + " ".join(f"{k:>8s}" for k in keys) + "   T1own    ratio  share_a  hist_term")
    for s in aux.get("summary", []):
        print(f"{s['case']:16s} " + " ".join(f"{s['bias'][k]:+8.4f}" for k in keys)
              + f" {s['t1_own']:+8.4f} {s['ratio']:7.3f} {s['share_a']:8.3f} {s['history_term']:+9.4f}")
    if aux.get("sweep"):
        print("\n== R = bias(b)/T1(b own) sweep, population (no sampling)")
        print(f"{'b':>4s} {'phi':>5s} {'m':>4s} {'bias_a':>8s} {'bias_b':>8s} {'T1own':>8s} {'R':>6s} {'bias_c':>8s} "
              f"{'iter3':>8s} {'seq':>8s} {'back1':>8s}")
        for r in aux["sweep"]:
            print(f"{r['slope_b']:4.1f} {r['phi']:5.2f} {r['m']:4.1f} {r['bias_a']:+8.3f} {r['bias_b']:+8.3f} "
                  f"{r['t1_own_b']:+8.3f} {r['ratio']:6.2f} {r['bias_c']:+8.3f} {r['bias_iter3']:+8.3f} "
                  f"{r['bias_seq']:+8.3f} {r['bias_back1']:+8.3f}")
    print("pass-coverage (share of masked points at run position <= k+1):",
          {s["case"]: {k: round(v, 3) for k, v in s["coverage_by_pass"].items()} for s in aux.get("summary", [])})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="small sample (< 90 s)")
    ap.add_argument("--out", required=True, help="output directory (CSV per check + summary.json)")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--only", nargs="*", default=None, choices=list(CHECKS), help="subset of checks")
    a = ap.parse_args(argv)
    s = run(a.quick, a.out, a.seed, only=a.only)
    must_ok = all(v["pass"] for v in s["checks"].values() if v["priority"] == "MUST")
    return 0 if must_ok else 1


if __name__ == "__main__":
    sys.exit(main())
