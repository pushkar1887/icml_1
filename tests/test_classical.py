"""Classical CPU baselines (src/mnarfm/models/classical.py): shapes, laws of the quantile output, hand-built values,
the AR(1) closed forms, gap-blindness, the Brownian-bridge scale, speed."""

import time

import numpy as np
import pytest
from scipy.stats import norm

from mnarfm.models.classical import ARKalman, LinearInterp, LOCF, SeasonalNaive

Z84 = norm.ppf(0.84)  # a native level standing in for "+1 sd"
TAUS = [0.05, 0.1, 0.5, 0.9, 0.95]
CAUSAL = [LOCF(), SeasonalNaive(season=6), ARKalman(p=2), ARKalman(p="aic")]


def _ar1(n, length, phi=0.8, sigma=1.0, seed=0, burn=200):
    rng = np.random.default_rng(seed)
    e = rng.normal(0.0, sigma, size=(n, length + burn))
    y = np.zeros_like(e)
    for t in range(1, length + burn):
        y[:, t] = phi * y[:, t - 1] + e[:, t]
    return y[:, burn:]


def _gappy(n=8, length=120, seed=1):
    x = _ar1(n, length, seed=seed) + 5.0
    x[np.random.default_rng(seed).random(x.shape) < 0.3] = np.nan
    return x


@pytest.mark.parametrize("model", CAUSAL, ids=lambda m: f"{m.name}-{getattr(m, 'p', '')}")
def test_shape_dtype_monotone_deterministic(model):
    x = _gappy()
    q = model.predict_quantiles(x, 7, TAUS)
    assert q.shape == (8, 7, len(TAUS)) and q.dtype == np.float32
    assert np.isfinite(q).all()
    assert (np.diff(q, axis=-1) >= 0).all()
    np.testing.assert_array_equal(q, model.predict_quantiles(x, 7, TAUS))
    # a subset of levels equals the same columns of the full grid
    full = model.predict_quantiles(x, 7, [0.1, 0.5, 0.9])
    np.testing.assert_allclose(full[..., 1], model.predict_quantiles(x, 7, [0.5])[..., 0])


@pytest.mark.parametrize("model", CAUSAL, ids=lambda m: f"{m.name}-{getattr(m, 'p', '')}")
def test_all_nan_row_gives_nan_and_does_not_raise(model):
    x = _gappy(4)
    x[2] = np.nan
    q = model.predict_quantiles(x, 5, TAUS)
    assert np.isnan(q[2]).all()
    assert np.isfinite(q[[0, 1, 3]]).all()


@pytest.mark.parametrize("model", CAUSAL, ids=lambda m: f"{m.name}-{getattr(m, 'p', '')}")
def test_constant_context_is_finite_and_centered(model):
    x = np.full((3, 60), 2.5)
    x[1, ::3] = np.nan
    q = model.predict_quantiles(x, 6, TAUS)
    assert np.isfinite(q).all() and (np.diff(q, axis=-1) >= 0).all()
    np.testing.assert_allclose(q[..., 2], 2.5, atol=1e-4)


@pytest.mark.parametrize("model", CAUSAL, ids=lambda m: f"{m.name}-{getattr(m, 'p', '')}")
def test_off_grid_level_and_loc_scale_refused(model):
    x = _gappy(2)
    with pytest.raises(ValueError):
        model.predict_quantiles(x, 3, [0.123])
    with pytest.raises(NotImplementedError):
        model.predict_quantiles(x, 3, [0.5], loc_scale=np.ones((2, 2)))


def test_single_recorded_value_does_not_raise():
    x = np.full((1, 30), np.nan)
    x[0, 10] = 4.0
    for m in CAUSAL:
        q = m.predict_quantiles(x, 4, [0.5])
        assert np.isfinite(q).all()


def test_locf_point_and_scale():
    x = np.array([[1.0, np.nan, 3.0, np.nan, np.nan, 7.0, np.nan, np.nan]])
    q = LOCF().predict_quantiles(x, 3, [0.5, 0.84])
    np.testing.assert_allclose(q[0, :, 0], 7.0)  # last recorded value, carried over the trailing gap
    # 1-step recorded pairs: none adjacent -> no 1-step sd; value-sd fallback = sd of [1, 3, 7] (ddof=1)
    sd = np.std([1.0, 3.0, 7.0], ddof=1)
    np.testing.assert_allclose((q[0, :, 1] - q[0, :, 0]) / Z84, sd, rtol=1e-5)


def test_locf_scale_from_h_step_differences():
    rng = np.random.default_rng(3)
    y = np.cumsum(rng.normal(size=(1, 400)), axis=1)
    q = LOCF().predict_quantiles(y, 4, [0.5, 0.84])
    width = (q[0, :, 1] - q[0, :, 0]) / Z84
    for h in range(1, 5):
        np.testing.assert_allclose(width[h - 1], np.std(y[0, h:] - y[0, :-h], ddof=1), rtol=1e-4)
    # fewer than 5 pairs at h -> sqrt(h) * the 1-step sd
    y2 = y[:, :9]
    w2 = LOCF().predict_quantiles(y2, 8, [0.5, 0.84])
    sd1 = np.std(np.diff(y2[0]), ddof=1)
    np.testing.assert_allclose((w2[0, 7, 1] - w2[0, 7, 0]) / Z84, sd1 * np.sqrt(8), rtol=1e-4)


def test_seasonal_naive_points_with_gaps_and_fallback():
    # season 4, L = 10, positions 0..9; forecast steps h = 1..5 have phases (9 + h) % 4 = 2, 3, 0, 1, 2
    x = np.array([[10.0, 11.0, 12.0, 13.0, 20.0, np.nan, np.nan, 23.0, 30.0, 31.0]])
    q = SeasonalNaive(season=4).predict_quantiles(x, 5, [0.5])[0, :, 0]
    # phase 2: positions 2, 6 (nan) -> 12 ; phase 3: positions 3, 7 -> 23 ; phase 0: 0, 4, 8 -> 30 ; phase 1: 1, 5(nan), 9 -> 31
    np.testing.assert_allclose(q, [12.0, 23.0, 30.0, 31.0, 12.0])
    # a phase with nothing recorded falls back to LOCF's point (31)
    x2 = np.array([[10.0, np.nan, 12.0, 13.0, 20.0, np.nan, 14.0, 23.0, 30.0, 31.0]])  # phase 1: positions 1, 5, 9
    x2[0, 9] = np.nan  # phase 1 now empty; last recorded value is 30 (position 8)
    q2 = SeasonalNaive(season=4).predict_quantiles(x2, 4, [0.5])[0, :, 0]
    np.testing.assert_allclose(q2, [14.0, 23.0, 30.0, 30.0])


def test_seasonal_naive_scale_is_seasonal_difference_sd():
    rng = np.random.default_rng(5)
    season = 6
    base = np.tile(rng.normal(size=season), 40)
    y = (base + rng.normal(scale=0.3, size=base.size))[None]
    q = SeasonalNaive(season=season).predict_quantiles(y, 6, [0.5, 0.84])
    expected = np.std(y[0, season:] - y[0, :-season], ddof=1)
    np.testing.assert_allclose((q[0, :, 1] - q[0, :, 0]) / Z84, expected, rtol=1e-4)


def test_ar_kalman_ar1_closed_forms():
    phi, sigma = 0.8, 1.0
    y = _ar1(20, 4000, phi, sigma, seed=11) + 2.0
    H = 6
    taus = [0.5, 0.84]
    q = ARKalman(p=1).predict_quantiles(y, H, taus)
    mean, sd = q[..., 0], (q[..., 1] - q[..., 0]) / Z84
    mu_hat = y.mean(1)
    # 1-step mean = phi (y_L - mu) + mu
    dev = np.abs(y[:, -1] - mu_hat)
    assert (np.abs(mean[:, 0] - (phi * (y[:, -1] - mu_hat) + mu_hat)) <= 0.05 * dev + 0.02).all()
    assert abs(np.mean(sd[:, 0] ** 2) - sigma**2) < 0.08
    for h in range(1, H + 1):
        target = (1 - phi ** (2 * h)) / (1 - phi**2)
        assert abs(np.mean(sd[:, h - 1] ** 2) / target - 1) < 0.08
    # p = 2 recovers the same forecast to estimation error (second coefficient is ~0)
    q2 = ARKalman(p=2).predict_quantiles(y, H, taus)
    assert (np.abs(q2[..., 0] - mean) <= 0.1 * np.abs(y[:, -1:] - mu_hat[:, None]) + 0.05).all()


def test_ar_kalman_is_gap_blind_decay_toward_the_mean():
    y = _ar1(1, 3000, 0.8, 1.0, seed=2) + 10.0
    x = y.copy()
    x[0, -5:] = np.nan  # last five steps unrecorded
    H = 4
    q = ARKalman(p=1).predict_quantiles(x, H, [0.5, 0.84])
    rec = x[0, :-5]
    mu = rec.mean()
    z = rec - mu
    phi_hat = (z[1:] * z[:-1]).sum() / (z[:-1] ** 2).sum()  # the p = 1 OLS fit on the recorded tuples
    s2 = ((z[1:] - phi_hat * z[:-1]) ** 2).sum() / (len(z) - 1 - 1)
    for h in range(1, H + 1):
        k = h + 5  # the filter state is the last recorded point; 5 unrecorded steps + h forecast steps
        np.testing.assert_allclose(q[0, h - 1, 0], mu + phi_hat**k * z[-1], rtol=1e-4, atol=1e-4)
        var = s2 * (1 - phi_hat ** (2 * k)) / (1 - phi_hat**2)
        np.testing.assert_allclose(q[0, h - 1, 1] - q[0, h - 1, 0], np.sqrt(var) * Z84, rtol=2e-4)
    # same series without the gap is sharper at step 1
    full = ARKalman(p=1).predict_quantiles(y, 1, [0.5, 0.84])
    assert (full[0, 0, 1] - full[0, 0, 0]) < (q[0, 0, 1] - q[0, 0, 0])


def test_ar_kalman_nonstationary_fit_is_shrunk():
    t = np.arange(300, dtype=float)
    y = (0.5 * t + np.random.default_rng(0).normal(size=300))[None]  # a trend: OLS phi >= 1
    q = ARKalman(p=2).predict_quantiles(y, 30, [0.5, 0.9])
    assert np.isfinite(q).all() and (np.diff(q, axis=-1) >= 0).all()
    assert np.abs(q[0, -1, 0] - y.mean()) < 5 * y.std()  # reverts toward the mean instead of exploding


def test_ar_kalman_speed_1000_windows():
    rng = np.random.default_rng(0)
    x = _ar1(1000, 512, seed=7)
    x[rng.random(x.shape) < 0.3] = np.nan
    m = ARKalman(p=2)
    m.predict_quantiles(x[:10], 24, [0.5])  # warm-up (BLAS threads)
    best = min(_timed(lambda: m.predict_quantiles(x, 24, [0.1, 0.5, 0.9])) for _ in range(2))
    assert best < 15.0, f"ar-kalman took {best:.1f}s for 1000 x 512"


def _timed(fn):
    t0 = time.perf_counter()
    fn()
    return time.perf_counter() - t0


def test_linear_interp_values_and_brownian_bridge_scale():
    nan = np.nan
    w = np.array([[0.0, 1.0, nan, nan, 4.0, 6.0, nan]])
    taus = [0.5, 0.84]
    q = LinearInterp().impute_quantiles(w, taus)
    assert q.shape == (1, 7, 2) and q.dtype == np.float32
    sigma1 = np.std([1.0, 2.0], ddof=1)  # recorded 1-step differences: 1 -> 0 and 6 - 4
    z = Z84
    np.testing.assert_allclose(q[0, :, 0], [0, 1, 2, 3, 4, 6, 6], atol=1e-6)  # values; edge extended by the constant
    spread = q[0, :, 1] - q[0, :, 0]
    np.testing.assert_allclose(spread[[0, 1, 4, 5]], 0.0, atol=1e-7)  # recorded: echo with zero spread
    np.testing.assert_allclose(spread[2], sigma1 * np.sqrt(1 * 2 / 3) * z, rtol=1e-5)  # d1 = 1, d2 = 2
    np.testing.assert_allclose(spread[3], sigma1 * np.sqrt(2 * 1 / 3) * z, rtol=1e-5)
    np.testing.assert_allclose(spread[6], sigma1 * np.sqrt(1) * z, rtol=1e-5)  # right edge, d = 1
    assert (np.diff(q, axis=-1) >= 0).all()


def test_linear_interp_edges_and_empty_window():
    w = np.array([[np.nan, np.nan, 2.0, 3.0, np.nan], [np.nan] * 5])
    q = LinearInterp().impute_quantiles(w, [0.5])
    np.testing.assert_allclose(q[0, :, 0], [2, 2, 2, 3, 3])
    assert np.isnan(q[1]).all()
    again = LinearInterp().impute_quantiles(w, [0.5])
    np.testing.assert_array_equal(q, again)


def test_linear_interp_has_no_causal_path_and_flags():
    m = LinearInterp()
    assert m.supports_retrospective is True and m.supports_loc_scale is False
    with pytest.raises(NotImplementedError):
        m.predict_quantiles(np.ones((1, 10)), 3, [0.5])
    for other in CAUSAL:
        assert other.supports_retrospective is False
        with pytest.raises(NotImplementedError):
            other.impute_quantiles(np.ones((1, 10)), [0.5])


def test_native_levels_and_describe():
    for m in CAUSAL + [LinearInterp()]:
        assert len(m.native_levels) == 99 and m.native_levels[0] == 0.01 and m.native_levels[-1] == 0.99
        d = m.describe()
        assert d["model"] == m.name and d["missing_path"] and not d["supports"]["loc_scale"]
