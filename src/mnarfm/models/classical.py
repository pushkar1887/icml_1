"""Classical CPU baselines (plan.md §7.1 two T-now tracks, §7.4 "Simple" row). numpy / scipy only.

Causal track (context only, next H steps): ``LOCF``, ``SeasonalNaive``, ``ARKalman``.
Retrospective track (two-sided, ``impute_quantiles``): ``LinearInterp``.

Every model returns Gaussian quantiles on the 99-level grid ``0.01 .. 0.99`` (``select_levels`` restricts to the
requested ``taus``; a level outside the grid raises ValueError). Shared rules: deterministic; a context with no
recorded value gives NaN rows (never raises); a constant context gives finite output (scale floor 1e-6); quantiles are
non-decreasing in tau; output float32; ``loc_scale`` is refused (``supports_loc_scale = False``: these models have no
observed-moment normaliser, so the H4 oracle intervention does not apply).

Scale estimates always come from the context's own recorded values, so they are themselves exposed to the mask (an
MNAR context biases the scale as well as the point); that is part of what these baselines measure.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from .base import Forecaster, select_levels

_LEVELS = tuple(np.round(np.arange(0.01, 1.0, 0.01), 2))
_Z = norm.ppf(np.asarray(_LEVELS, float))
SCALE_FLOOR = 1e-6
_MIN_PAIRS = 5  # pairs needed before an empirical h-step difference sd is trusted
_AR_PMAX = 8  # upper end of the p = "aic" search
_STATIONARY_RADIUS = 1.0 - 1e-4
_SHRINK = 0.98


# ----------------------------------------------------------------------------------------------------------
# shared helpers
# ----------------------------------------------------------------------------------------------------------
def _as_matrix(x, name: str) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError(f"{name} must be (N, L), got shape {a.shape}")
    return np.where(np.isfinite(a), a, np.nan)  # +-inf is treated as not recorded


def _gauss_quantiles(point: np.ndarray, scale: np.ndarray, taus) -> np.ndarray:
    """(N, H) point and scale -> (N, H, K) float32 Gaussian quantiles at ``taus`` (must be on the native grid)."""
    z = select_levels(_Z, _LEVELS, taus)
    q = point[..., None] + np.maximum(scale, SCALE_FLOOR)[..., None] * z
    return q.astype(np.float32)


def _check_no_loc_scale(model: Forecaster, loc_scale) -> None:
    if loc_scale is not None:
        raise NotImplementedError(f"{model.name} has no (loc, scale) normaliser; the oracle hook does not apply")


def _lag_sd(x: np.ndarray, valid: np.ndarray, lag: int):
    """sd (ddof=1) and count of ``x[t+lag] - x[t]`` over the pairs where both ends are recorded. (N,), (N,)."""
    n_win, length = x.shape
    if lag >= length:
        return np.zeros(n_win), np.zeros(n_win, dtype=int)
    d = x[:, lag:] - x[:, :-lag]
    v = valid[:, lag:] & valid[:, :-lag]
    n = v.sum(1)
    mean = np.where(v, d, 0.0).sum(1) / np.maximum(n, 1)
    ss = (np.where(v, d - mean[:, None], 0.0) ** 2).sum(1)
    return np.sqrt(ss / np.maximum(n - 1, 1)), n


def _value_sd(x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """sd (ddof=1) of the recorded values; 0 when fewer than two are recorded."""
    n = valid.sum(1)
    mean = np.where(valid, x, 0.0).sum(1) / np.maximum(n, 1)
    ss = (np.where(valid, x - mean[:, None], 0.0) ** 2).sum(1)
    return np.where(n >= 2, np.sqrt(ss / np.maximum(n - 1, 1)), 0.0)


def _step_diff_scale(x: np.ndarray, valid: np.ndarray, H: int) -> np.ndarray:
    """(N, H) per-step scale of a random-walk forecast, from the context's own recorded differences.

    Step h: sd of y[t+h] - y[t] over recorded pairs (needs >= 5 pairs); else sqrt(h) * the 1-step difference sd
    (needs >= 2 pairs); else the sd of the recorded values. Floored at SCALE_FLOOR.
    """
    sd1, n1 = _lag_sd(x, valid, 1)
    have1 = n1 >= 2
    vsd = _value_sd(x, valid)
    out = np.empty((x.shape[0], H))
    for h in range(1, H + 1):
        sd, n = _lag_sd(x, valid, h)
        fallback = np.where(have1, sd1 * np.sqrt(h), vsd)
        out[:, h - 1] = np.where(n >= _MIN_PAIRS, sd, fallback)
    return np.maximum(out, SCALE_FLOOR)


def _last_recorded(x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """(N,) last recorded value of every row; NaN where nothing is recorded."""
    length = x.shape[1]
    idx = length - 1 - np.argmax(valid[:, ::-1], axis=1)
    val = x[np.arange(x.shape[0]), idx]
    return np.where(valid.any(1), val, np.nan)


# ----------------------------------------------------------------------------------------------------------
# LOCF
# ----------------------------------------------------------------------------------------------------------
class LOCF(Forecaster):
    """Last observation carried forward. Point = last recorded value; scale = the context's own h-step differences."""

    name = "locf"
    missing_path = "last recorded value carried forward; gaps skipped"
    native_levels = _LEVELS
    supports_loc_scale = False

    def __init__(self, device: str = "cpu", **_):
        self.device = device

    def predict_quantiles(self, contexts, H, taus, loc_scale=None, batch_size=None):
        _check_no_loc_scale(self, loc_scale)
        x = _as_matrix(contexts, "contexts")
        valid = np.isfinite(x)
        point = np.repeat(_last_recorded(x, valid)[:, None], H, axis=1)
        return _gauss_quantiles(point, _step_diff_scale(x, valid, H), taus)


# ----------------------------------------------------------------------------------------------------------
# Seasonal naive
# ----------------------------------------------------------------------------------------------------------
class SeasonalNaive(Forecaster):
    """Value at the same phase one (or more) seasons back: the most recent recorded value of that phase.

    Phase of forecast step h is (L - 1 + h) mod season; a phase with no recorded value in the context falls back to
    the LOCF point (and LOCF scale) for that step. Scale at step h: sd of y[t] - y[t - k*season] over recorded pairs,
    k = ceil(h / season) (k = 1 is the spec's seasonal difference); with < 5 pairs, sqrt(k) * the k = 1 sd; with
    < 5 pairs at k = 1 too, the LOCF per-step scale.
    """

    name = "seasonal-naive"
    missing_path = "most recent recorded value at the same seasonal phase; unrecorded phase falls back to LOCF"
    native_levels = _LEVELS
    supports_loc_scale = False

    def __init__(self, device: str = "cpu", season: int = 24, **_):
        season = int(season)
        if season < 1:
            raise ValueError(f"season must be a positive integer, got {season}")
        self.device = device
        self.season = season

    def predict_quantiles(self, contexts, H, taus, loc_scale=None, batch_size=None):
        _check_no_loc_scale(self, loc_scale)
        x = _as_matrix(contexts, "contexts")
        n_win, length = x.shape
        valid = np.isfinite(x)
        s = self.season
        locf_point = _last_recorded(x, valid)
        locf_scale = _step_diff_scale(x, valid, H)

        # last recorded value of every phase class r (index = r mod season)
        phase_val = np.full((n_win, s), np.nan)
        for r in range(min(s, length)):
            col, ok = x[:, r::s], valid[:, r::s]
            pos = col.shape[1] - 1 - np.argmax(ok[:, ::-1], axis=1)
            phase_val[:, r] = np.where(ok.any(1), col[np.arange(n_win), pos], np.nan)
        phases = (length - 1 + np.arange(1, H + 1)) % s
        point = phase_val[:, phases]
        fell_back = ~np.isfinite(point)
        point = np.where(fell_back, locf_point[:, None], point)

        # seasonal-difference scale per cycle count k
        scale = np.full((n_win, H), np.nan)
        sd1, n1 = _lag_sd(x, valid, s)
        for k in range(1, (H - 1) // s + 2):
            sdk, nk = _lag_sd(x, valid, k * s)
            sk = np.where(nk >= _MIN_PAIRS, sdk, np.where(n1 >= _MIN_PAIRS, sd1 * np.sqrt(k), np.nan))
            lo, hi = (k - 1) * s, min(k * s, H)
            scale[:, lo:hi] = sk[:, None]
        scale = np.where(np.isfinite(scale) & ~fell_back, scale, locf_scale)
        return _gauss_quantiles(point, scale, taus)


# ----------------------------------------------------------------------------------------------------------
# AR(p) + Kalman filter, gaps ignorable
# ----------------------------------------------------------------------------------------------------------
def _spectral_radius(phi: np.ndarray) -> np.ndarray:
    n, p = phi.shape
    if p == 1:
        return np.abs(phi[:, 0])
    comp = np.zeros((n, p, p))
    comp[:, 0, :] = phi
    comp[:, np.arange(1, p), np.arange(p - 1)] = 1.0
    return np.abs(np.linalg.eigvals(comp)).max(axis=1)


def _make_stationary(phi: np.ndarray) -> np.ndarray:
    """Shrink every non-stationary coefficient vector by 0.98 repeatedly until its companion radius is < 1 - 1e-4."""
    phi = np.where(np.isfinite(phi), phi, 0.0)
    bad = _spectral_radius(phi) >= _STATIONARY_RADIUS
    for _ in range(2000):
        if not bad.any():
            return phi
        phi[bad] *= _SHRINK
        bad_idx = np.flatnonzero(bad)
        bad[bad_idx] = _spectral_radius(phi[bad_idx]) >= _STATIONARY_RADIUS
    phi[bad] = 0.0
    return phi


def _ar_fit(z: np.ndarray, valid: np.ndarray, p: int):
    """Per-window AR(p) fit on demeaned, zero-filled ``z`` (invalid entries are 0 and masked by ``valid``).

    OLS on the lag tuples (y_t, y_{t-1}, .., y_{t-p}) that are fully recorded when there are >= 10 p of them, else
    pairwise-complete Yule-Walker. Non-stationary fits are shrunk (0.98 per step). Innovation variance = residual
    variance of the final coefficients (OLS: RSS / (n - p); Yule-Walker: gamma0 - 2 phi.r + phi'R phi).
    Returns phi (n, p), sigma2 (n,), n_eff (n,) (the sample the variance rests on, for the AIC).
    """
    n, length = z.shape
    nrec = valid.sum(1)

    # sample autocovariances (pairwise complete, mean already removed)
    gam = np.zeros((n, p + 1))
    for k in range(min(p + 1, length)):
        cnt = (valid[:, k:] & valid[:, : length - k]).sum(1)
        gam[:, k] = (z[:, k:] * z[:, : length - k]).sum(1) / np.maximum(cnt, 1)
    lag_idx = np.abs(np.arange(p)[:, None] - np.arange(p)[None, :])
    toep = gam[:, lag_idx]  # (n, p, p)
    r = gam[:, 1 : p + 1]
    eye = np.eye(p)[None]
    lam = (1e-8 * gam[:, 0] + 1e-12)[:, None, None]
    phi_yw = np.linalg.solve(toep + lam * eye, r[..., None])[..., 0]

    ntup = np.zeros(n, dtype=int)
    phi_ols = phi_yw
    lags = tgt = w = None
    if length > p:
        t_len = length - p
        tgt = z[:, p:]
        lags = np.stack([z[:, p - i : length - i] for i in range(1, p + 1)], axis=1)  # (n, p, T)
        w = valid[:, p:].copy()
        for i in range(1, p + 1):
            w &= valid[:, p - i : length - i]
        ntup = w.sum(1)
        lw = lags * w[:, None, :]
        a = lw @ lags.transpose(0, 2, 1)
        b = (lw @ tgt[..., None])[..., 0]
        ridge = (1e-8 * np.trace(a, axis1=1, axis2=2) / p + 1e-12)[:, None, None]
        phi_ols = np.linalg.solve(a + ridge * eye, b[..., None])[..., 0]
    use_ols = ntup >= 10 * p
    phi = _make_stationary(np.where(use_ols[:, None], phi_ols, phi_yw))

    # innovation variance of the final (possibly shrunk) coefficients
    s2_yw = gam[:, 0] - 2 * np.einsum("ni,ni->n", phi, r) + np.einsum("ni,nij,nj->n", phi, toep, phi)
    s2_yw = np.maximum(s2_yw, 1e-4 * gam[:, 0])
    if lags is not None:
        resid = tgt - np.einsum("ni,nit->nt", phi, lags)
        s2_ols = (w * resid**2).sum(1) / np.maximum(ntup - p, 1)
    else:
        s2_ols = s2_yw
    s2 = np.maximum(np.where(use_ols, s2_ols, s2_yw), 1e-12)
    n_eff = np.where(use_ols, ntup, np.maximum(nrec - p, 1))
    return phi, s2, n_eff


def _stationary_cov(phi: np.ndarray, s2: np.ndarray) -> np.ndarray:
    """(n, p, p) stationary covariance of the AR companion state, via the autocovariance equations."""
    n, p = phi.shape
    m = np.broadcast_to(np.eye(p + 1), (n, p + 1, p + 1)).copy()
    for i in range(1, p + 1):
        for k in range(p + 1):
            m[:, k, abs(k - i)] -= phi[:, i - 1]
    rhs = np.zeros((n, p + 1, 1))
    rhs[:, 0, 0] = s2
    gamma = np.linalg.solve(m, rhs)[..., 0]
    idx = np.abs(np.arange(p)[:, None] - np.arange(p)[None, :])
    return gamma[:, idx]


def _predict_step(x: np.ndarray, pm: np.ndarray, phi: np.ndarray, s2: np.ndarray):
    """One companion-form prediction step: x <- F x, P <- F P F' + Q (Q has s2 at [0, 0])."""
    xn = np.empty_like(x)
    xn[:, 0] = (phi * x).sum(1)
    xn[:, 1:] = x[:, :-1]
    fp = np.empty_like(pm)
    fp[:, 0, :] = np.einsum("ni,nij->nj", phi, pm)
    fp[:, 1:, :] = pm[:, :-1, :]
    pn = np.empty_like(pm)
    pn[:, :, 0] = np.einsum("nij,nj->ni", fp, phi)
    pn[:, :, 1:] = fp[:, :, :-1]
    pn[:, 0, 0] += s2
    return xn, pn


def _kalman_forecast(z: np.ndarray, valid: np.ndarray, phi: np.ndarray, s2: np.ndarray, H: int):
    """Gap-blind Kalman filter over the context, then exact H-step Gaussian mean and variance (demeaned scale).

    State = (z_t, .., z_{t-p+1}), observation z_t = e1' state (no measurement noise). A step with no recorded value
    gets the prediction step only (no update): the gap is treated as ignorable (MAR), the model's own missing path.
    Prior: mean 0 (the recorded mean was removed), covariance = the stationary covariance of the fitted AR.
    """
    n, length = z.shape
    p = phi.shape[1]
    x = np.zeros((n, p))
    pm = _stationary_cov(phi, s2)
    for t in range(length):
        if t > 0:
            x, pm = _predict_step(x, pm, phi, s2)
        m = valid[:, t]
        if m.any():
            gain = pm[:, :, 0] / np.maximum(pm[:, 0, 0], 1e-300)[:, None]
            innov = np.where(m, z[:, t] - x[:, 0], 0.0)
            x = x + gain * innov[:, None]
            pm = pm - (gain[:, :, None] * pm[:, 0, None, :]) * m[:, None, None]
    mean = np.empty((n, H))
    var = np.empty((n, H))
    for h in range(H):
        x, pm = _predict_step(x, pm, phi, s2)
        mean[:, h] = x[:, 0]
        var[:, h] = pm[:, 0, 0]
    return mean, np.maximum(var, 0.0)


class ARKalman(Forecaster):
    """AR(p) on the demeaned context, Kalman filter over the gappy context (predict-only at unrecorded steps).

    ``p`` is an int (default 2) or ``"aic"`` (p in 1..8 by the Gaussian conditional-likelihood AIC per observation,
    log s2_p + 2 (p + 1) / n_p, so that windows whose tuple counts differ with p stay comparable).
    The mean is the recorded mean of the context; forecasts are exact Gaussian (mean, variance) of the fitted AR
    given the filtered state. Gaps are ignorable by assumption ("gap-blind"): the filter widens its uncertainty
    over a gap and reverts toward the mean, it never asks why the value is missing (plan.md §7.4).
    """

    name = "ar-kalman"
    missing_path = "Kalman filter over the context: prediction step only at unrecorded steps (gaps ignorable)"
    native_levels = _LEVELS
    supports_loc_scale = False

    def __init__(self, device: str = "cpu", p=2, **_):
        if isinstance(p, str):
            if p.lower() != "aic":
                raise ValueError(f"p must be an int or 'aic', got {p!r}")
            p = "aic"
        else:
            p = int(p)
            if not 1 <= p <= 20:
                raise ValueError(f"p must be in 1..20, got {p}")
        self.device = device
        self.p = p

    def _chunk(self, x: np.ndarray, H: int):
        valid = np.isfinite(x)
        nrec = valid.sum(1)
        ok = nrec >= 1
        mu = np.where(ok, np.where(valid, x, 0.0).sum(1) / np.maximum(nrec, 1), 0.0)
        z = np.where(valid, x - mu[:, None], 0.0)

        if self.p == "aic":
            fits = [_ar_fit(z, valid, p) for p in range(1, _AR_PMAX + 1)]
            crit = np.stack([np.log(s2) + 2.0 * (p + 1) / np.maximum(ne, 1) for p, (_, s2, ne) in enumerate(fits, 1)])
            p_sel = 1 + np.argmin(crit, axis=0)
        else:
            fits = {self.p: _ar_fit(z, valid, self.p)}
            p_sel = np.full(x.shape[0], self.p)

        mean = np.empty((x.shape[0], H))
        var = np.empty((x.shape[0], H))
        for p in np.unique(p_sel):
            idx = np.flatnonzero(p_sel == p)
            phi, s2, _ = fits[p - 1] if self.p == "aic" else fits[p]
            mean[idx], var[idx] = _kalman_forecast(z[idx], valid[idx], phi[idx], s2[idx], H)
        mean = mean + mu[:, None]
        mean[~ok] = np.nan
        return mean, np.sqrt(var)

    def predict_quantiles(self, contexts, H, taus, loc_scale=None, batch_size=None):
        _check_no_loc_scale(self, loc_scale)
        x = _as_matrix(contexts, "contexts")
        select_levels(_Z, _LEVELS, taus)  # refuse an off-grid level before any work
        step = int(batch_size) if batch_size else 2048
        out = np.empty((x.shape[0], H, len(taus)), dtype=np.float32)
        for lo in range(0, x.shape[0], step):
            mean, sd = self._chunk(x[lo : lo + step], H)
            out[lo : lo + step] = _gauss_quantiles(mean, sd, taus)
        return out


# ----------------------------------------------------------------------------------------------------------
# Linear interpolation (retrospective track)
# ----------------------------------------------------------------------------------------------------------
class LinearInterp(Forecaster):
    """Two-sided linear interpolation between the nearest recorded neighbours; constant extension at the edges.

    Retrospective track only: it reads values after the gap, so it has no causal path and ``predict_quantiles``
    raises. Recorded positions echo their value with zero spread. At an unrecorded position with recorded
    neighbours at distances d1 (left) and d2 (right) the scale is sigma1 * sqrt(d1 d2 / (d1 + d2)) (Brownian bridge);
    at an edge (one neighbour at distance d) sigma1 * sqrt(d). sigma1 = sd of the recorded 1-step differences
    (needs >= 2 such pairs; else the sd of the recorded values), floored at SCALE_FLOOR.
    """

    name = "linear-interp"
    missing_path = "two-sided linear interpolation between recorded neighbours (retrospective track)"
    native_levels = _LEVELS
    supports_loc_scale = False
    supports_retrospective = True

    def __init__(self, device: str = "cpu", **_):
        self.device = device

    def predict_quantiles(self, contexts, H, taus, loc_scale=None, batch_size=None):
        raise NotImplementedError(
            "linear-interp is two-sided (it reads values after a gap); use impute_quantiles on the retrospective track"
        )

    def impute_quantiles(self, windows, taus, batch_size=None):
        with np.errstate(invalid="ignore", divide="ignore"):
            return self._impute(windows, taus)

    def _impute(self, windows, taus):
        x = _as_matrix(windows, "windows")
        n_win, width = x.shape
        z = select_levels(_Z, _LEVELS, taus)
        valid = np.isfinite(x)
        pos = np.arange(width)[None, :]
        rows = np.arange(n_win)[:, None]

        prev = np.maximum.accumulate(np.where(valid, pos, -1), axis=1)  # nearest recorded index <= i, or -1
        nxt = np.minimum.accumulate(np.where(valid, pos, width)[:, ::-1], axis=1)[:, ::-1]  # >= i, or width
        has_prev, has_next = prev >= 0, nxt < width
        vp = x[rows, np.clip(prev, 0, width - 1)]
        vn = x[rows, np.clip(nxt, 0, width - 1)]
        d1 = (pos - prev).astype(float)
        d2 = (nxt - pos).astype(float)

        both = has_prev & has_next
        span = np.where(both, nxt - prev, 1).astype(float)
        interp = vp + (vn - vp) * np.where(both, d1 / span, 0.0)
        point = np.where(both, interp, np.where(has_prev, vp, vn))
        bridge = np.sqrt(d1 * d2 / np.maximum(d1 + d2, 1.0))
        edge = np.sqrt(np.where(has_prev, d1, d2))
        shape = np.where(both, bridge, edge)

        sd1, n1 = _lag_sd(x, valid, 1)
        sigma1 = np.maximum(np.where(n1 >= 2, sd1, _value_sd(x, valid)), SCALE_FLOOR)
        scale = np.where(valid, 0.0, sigma1[:, None] * shape)
        point = np.where(valid, x, point)
        point = np.where(valid.any(1)[:, None], point, np.nan)
        return (point[..., None] + scale[..., None] * z).astype(np.float32)
