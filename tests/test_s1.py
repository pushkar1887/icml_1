"""Unit tests for the S1 package (src/mnarfm/s1): each pins one exact property the S1 checks rely on."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import expit
from scipy.stats import norm

from mnarfm import windows
from mnarfm.masks import rng_for
from mnarfm.s1 import coverage, exact, regime
from mnarfm.s1 import references as ref
from mnarfm.s1 import selection as sel
from mnarfm.s1 import var as d0var
from mnarfm.s1.ar1 import AR1, Grid
from mnarfm.s1.checks import Checks, jackknife_mean


def test_gaussian_grid_has_the_exact_stationary_law():
    g = Grid(AR1(0.9, "gauss"))
    gn = norm.pdf(g.y)
    assert np.abs(g.g - gn / gn.sum()).max() < 1e-12


@pytest.mark.parametrize("law", ["gauss", "t3", "gpd"])
def test_integrated_cdf_matches_quadrature(law):
    inn = AR1(0.9, law).innov
    lo = float(inn.ppf(1e-12))  # start at the support's lower end: adaptive quadrature misses GPD's narrow support
    for x in (-0.2, 0.0, 0.5):
        num = quad(lambda u: float(inn.cdf(u)), lo, x, limit=400)[0]
        assert abs(float(inn.integrated_cdf(np.array([x]))[0]) - num) < 1e-5


def test_gpd_hat_kernel_keeps_every_row_mean():
    g = Grid(AR1(0.98, "gpd"))
    inner = np.abs(g.y) < 4
    assert np.abs((g.K @ g.y - 0.98 * g.y)[inner]).max() < 1e-5
    assert abs(g.g @ g.y) < 1e-3  # no drift of the stationary mean


def test_summaries_match_gaussian_closed_forms():
    g = Grid(AR1(0.0, "gauss"))
    P = g.rows_at(np.array([0.3, -0.5]))  # N(mu, 1) on the grid
    yv = np.array([1.1, -2.0])
    s = ref.summarise_rows(P, g, yv)
    z = yv - np.array([0.3, -0.5])
    crps = z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi)
    assert np.allclose(s["crps"], crps, atol=2e-4)
    assert np.allclose(s["pit"], norm.cdf(z), atol=2e-4)
    assert np.allclose(s["q"][:, ref.Q90], np.array([0.3, -0.5]) + norm.ppf(0.9), atol=2e-3)
    tab = ref.InnovationCRPS(AR1(0.0, "gauss").innov)
    assert np.allclose(tab(z), crps, atol=1e-5)


@pytest.mark.parametrize("cell", [sel.Cell("up", 1.5, 0.3), sel.Cell("polar", 1.0, 0.1), sel.Cell("down", float("inf"), 0.3),
                                  sel.Cell("balanced", 1.0, 0.3), sel.Cell("balanced", float("inf"), 0.3),
                                  sel.Cell("up", 0.5, 0.3, "probit")])
def test_p_missing_reproduces_the_production_masks(cell):
    y = AR1(0.9, "gauss").simulate(4, 600, rng_for(1, "t"))
    rec, prm = sel.make_mask(y, cell, (3, cell.m))
    assert sel.l21_mismatches(y, rec, cell, prm, (3, cell.m)) == 0


def test_t1_term_equals_steins_formula():
    """φ = 0: T1 term (prediction − truth) = −E[D'(y)]/m with D = σ(a + b y), y ~ N(0, 1)."""
    g = Grid(AR1(0.0, "gauss"))
    a, b = -1.0, 1.0
    D = g.cell_average(lambda yy: expit(a + b * yy))
    pop = exact.population(g, D, 24, *norm.ppf([0.1, 0.9]))
    x, w = np.polynomial.hermite_e.hermegauss(80)
    w = w / w.sum()
    d = expit(a + b * x)
    assert abs(pop["t1_all"] - (-b * w @ (d * (1 - d)) / (w @ d))) < 2e-4
    assert pop["bias_or"] == 0.0


def test_oracle_equals_gapblind_when_selection_is_random():
    proc = AR1(0.9, "gauss")
    g = Grid(proc)
    y = proc.simulate(3, 1500, rng_for(2, "t"))
    rec = rng_for(4, "r").random(y.shape) > 0.3
    tg = ref.tnow_targets(rec, 100, 24)
    out = ref.gap_references(y, tg, g, np.full(g.n, 0.3))
    assert np.allclose(out["or"]["crps"], out["gb"]["crps"], atol=1e-12)
    assert out["gb_mean_discretisation"] < 1e-6


def test_kalman_identities():
    phi, rho = 0.9, 0.7
    from mnarfm.data.d00_var import pair

    Y, X = map(np.stack, zip(*[pair(800, phi, rho, rng_for(5, i)) for i in range(3)]))
    rec = rng_for(6, "r").random(Y.shape) > 0.3
    tg = ref.tnow_targets(rec, 50, 24)
    first = tg.k == 0
    km, _ = d0var.kalman_nowcast(Y, rec, X, np.ones_like(rec), phi, rho)
    fh = d0var.full_history_mc(Y, X, phi, rho, tg.te, tg.t)
    assert np.abs(km[tg.te, tg.t][first] - fh[first]).max() < 1e-9
    ku, _ = d0var.kalman_nowcast(Y, rec, None, None, phi, rho)  # U mode = AR(1) gap-blind
    assert np.allclose(ku[tg.te, tg.t], phi ** (tg.k + 1) * Y[tg.te, tg.o[tg.onset] - 1], atol=1e-9)


def test_hamilton_covariance_vanishes_without_selection():
    y, s = regime.simulate(2, 300, rng_for(7, "m3"))
    q = np.array([0.3, 0.3])
    hf = regime.hamilton(y, q)
    assert np.nanmax(np.abs(hf["cov"])) < 1e-12


def test_shape_matched_arm_keeps_the_onsets_neighbour():
    """H4d on D0 rests on this: arm C never removes the point just before a T-now onset."""
    rng = rng_for(8, "c")
    for k in range(200):
        r = rng.random(64) > 0.3
        r[-1] = True  # an onset follows a recorded point
        c = windows.matched_blocks_context(r, np.ones(64, bool), seed=9, window_key=k)
        assert c[-1] and c.sum() == r.sum()


def test_coverage_truth_matches_simulation():
    a = coverage.population_intercept()
    t = coverage.truths(a)
    proc = AR1(0.9, "gauss")
    y = proc.simulate(200, 4000, rng_for(10, "cov"))
    u = rng_for(11, "u").random(y.shape)
    miss = u[:, 1:] < expit(a + y[:, 1:])
    err = (0.9 * y[:, :-1] - y[:, 1:])[miss]
    assert abs(err.mean() - t["mean"]) < 0.01


def test_check_verdicts():
    ck = Checks()
    ck.add("T1_all", "c", "q", 0.0, 0.03, 0.02, 0.02)  # outside, |z| = 1.5: low power
    ck.add("T1_all", "c", "q", 0.0, 0.03, 0.005, 0.02)  # outside, |z| = 6: a bug signal
    ck.add("T1_all", "c", "q", 0.0, 0.01, 0.005, 0.02)
    assert [r["verdict"] for r in ck.rows] == ["low-power", "fail", "pass"]
    est, se = jackknife_mean(np.arange(40.0), np.repeat(np.arange(20), 2), 20)
    assert est == pytest.approx(19.5) and se > 0


def test_anchored_grid_puts_thresholds_on_cell_edges():
    proc = AR1(0.3, "gpd")
    for anchors in ([-0.7084], [-0.7426, 1.7664]):
        g = Grid(proc, max_step=0.0125, anchors=anchors)
        for c in anchors:
            assert np.abs(g.edges - c).min() < 1e-9
        assert abs(g.dy - 0.0125) < 0.0125 * 0.1


def test_safe_onsets_drop_rows_that_fall_off_the_grid():
    proc = AR1(0.9, "t3")
    g = Grid(proc)
    y = np.zeros((1, 700))
    y[0, 599] = 30.0  # a recorded value beyond the grid (±20)
    rec = np.ones((1, 700), bool)
    rec[0, 600] = rec[0, 650] = False
    tg = ref.tnow_targets(rec, 512, 24)
    kept, n = ref.safe_onsets(tg, y, g, 24)
    assert n == 1 and list(kept.o) == [650]


def test_t_corrected_interval_counts_independent_units():
    from mnarfm import resample

    c = resample.Cells("d07_cgm", np.repeat(np.arange(5), 4), np.zeros(20), None, 512, 24)
    assert coverage.independent_units(c) == 5
    rep = coverage.one_replicate("entity5", 0, coverage.population_intercept(),
                                 coverage.truths(coverage.population_intercept()), 1, B=200)
    assert rep["units"] == 5 and rep["mean_t_hi"] - rep["mean_t_lo"] > rep["mean_hi"] - rep["mean_lo"]


def test_tsfm_report_jackknife_blocks_the_series_present_in_the_cell():
    """R021: a cell holds one φ group (series 120..159 of 240). Blocking the global ids filled ~4 of 20 blocks."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "s1_tsfm_report.py"
    spec = importlib.util.spec_from_file_location("s1_tsfm_report", path)
    rep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rep)
    rng = np.random.default_rng(0)
    ent = np.repeat(np.arange(120, 160), 50)
    v = rng.normal(size=ent.size) + 0.5 * (ent % 7)  # series effects, so the block s.e. matters
    est, se = rep.jk(v, ent)
    est0, se0 = jackknife_mean(v, ent - 120, 40)  # the same series numbered 0..39: 20 blocks of 2
    assert est == pytest.approx(est0) and se == pytest.approx(se0)
    assert se != pytest.approx(jackknife_mean(v, ent, 240)[1])  # the old call on global ids differs


@pytest.mark.parametrize("phi", [0.0, 0.9])
def test_plugin_gap_blind_is_the_kalman_filter_with_the_context_moments(phi):
    """R022's reference (iv) for Gaussian innovations: median μ̂ + φ^j (a − μ̂), CRPS of N(that, σ̂²(1 − φ^{2j}))."""
    proc = AR1(phi, "gauss")
    g = Grid(proc)
    y = proc.simulate(3, 1500, rng_for(11, "plugin"))
    rec = expit(-1.0 + 1.5 * y) < np.random.default_rng(3).uniform(size=y.shape)  # up-selection, so μ̂ < 0
    L = 200
    tg = ref.tnow_targets(rec, L, 24)
    out = ref.plugin_gap_blind(y, rec, tg, g, L)
    assert out["unsafe"] == 0 and out["mean_discretisation"] < 1e-6
    mu, sd = out["mu"][tg.onset], out["sd"][tg.onset]
    assert out["mu"].mean() < -0.05  # the recorded context is selected
    j = tg.k + 1
    a, yt = y[tg.te, tg.o[tg.onset] - 1], y[tg.te, tg.t]
    m = mu + phi**j * (a - mu)
    s = sd * np.sqrt(np.maximum(1 - phi ** (2 * j), 1e-12))
    z = (yt - m) / s
    crps = s * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
    assert np.abs(out["err50"] - (m - yt)).max() < 2e-3
    assert np.abs(out["crps"] - crps).max() < 2e-3


@pytest.mark.parametrize("mode", ["MC", "MV", "U"])
def test_window_kalman_is_the_exact_posterior_with_the_channel_known_over_the_horizon(mode):
    """R023's reference: on a T-now window (y recorded only before the onset, x read over context AND horizon)
    `kalman_window` (filter + RTS smoother) equals E[y_t | every observation in the window], by brute-force Gaussian
    conditioning. With x read everywhere the causal filter is already exact; with gaps in x (MV) it is not."""
    phi, rho, W, Lc = 0.9, 0.7, 30, 20
    from mnarfm.data.d00_var import pair

    y, x = pair(W, phi, rho, rng_for(12, mode))
    rng = np.random.default_rng(5)
    rec = np.zeros(W, bool)
    rec[:Lc] = rng.random(Lc) > 0.3
    rec[Lc - 1] = True  # an onset follows a recorded point
    obs = {"MC": np.ones(W, bool), "MV": rng.random(W) > 0.3, "U": np.zeros(W, bool)}[mode]
    xs = None if mode == "U" else x[None]
    mean, var = d0var.kalman_window(y[None], rec[None], xs, obs[None], phi, rho)
    filt, _ = d0var.kalman_nowcast(y[None], rec[None], xs, obs[None], phi, rho)
    if mode != "MV":  # with the channel read everywhere (or absent) the filter is already exact for y
        assert np.abs(filt[0, Lc:] - mean[0, Lc:]).max() < 1e-8
    kap = np.sqrt(1 - rho**2)
    lag = np.abs(np.subtract.outer(np.arange(W), np.arange(W)))
    C = np.kron(np.eye(2), phi**lag)  # (y_0..y_{W-1}, η_0..η_{W-1}), independent unit AR(1)s
    A = [np.eye(2 * W)[t] for t in np.flatnonzero(rec)]
    A += [rho * np.eye(2 * W)[t] + kap * np.eye(2 * W)[W + t] for t in np.flatnonzero(obs)]
    A = np.array(A)
    z = A @ np.concatenate([y, (x - rho * y) / kap])
    S = A @ C @ A.T
    for t in range(Lc, W):
        c = C[t] @ A.T
        m_t = c @ np.linalg.solve(S, z)
        v_t = 1.0 - c @ np.linalg.solve(S, c)
        assert abs(mean[0, t] - m_t) < 1e-8 and abs(var[0, t] - v_t) < 1e-8


def test_var_report_recovers_a_planted_reference(tmp_path):
    """R023's report: a fake TSFM whose 9 quantiles all sit at the reference's prediction must give the reference's
    biases and ratios exactly (joins, arm names, the median and the ratio are wired right)."""
    import importlib.util
    from pathlib import Path

    import pandas as pd

    path = Path(__file__).resolve().parents[1] / "scripts" / "s1_var_report.py"
    spec = importlib.util.spec_from_file_location("s1_var_report", path)
    rep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rep)
    rng = np.random.default_rng(1)
    n = 400
    ent = rng.integers(40, 80, n)
    ref_tab = pd.DataFrame({"mask": "M2a-up_logistic_b1_m30", "group": 1, "rho": 0.5, "entity": ent,
                            "onset": np.arange(n) + 600, "step": 0, "y": rng.normal(size=n),
                            "fh_U_err": rng.normal(-0.1, 1, n), "fh_MC_err": rng.normal(-0.07, 1, n)})
    for arm, mu in (("U", -0.3), ("MCpast", -0.3), ("MCfut", -0.2), ("MV", -0.25)):
        ref_tab[f"r{arm}_err"] = rng.normal(mu, 1, n)
        ref_tab[f"r{arm}_qcrps"] = rng.uniform(0.3, 0.6, n)
    ref_path = tmp_path / "ref.parquet"
    ref_tab.to_parquet(ref_path)
    runs = []
    for spec_arm, arm in rep.ARMS.items():
        pred = ref_tab.y + ref_tab[f"r{arm}_err"]
        runs.append(pd.DataFrame({"model": "fake", "mask": "data/masks/v2/d00var_s1/M2a-up_logistic_b1_m30.parquet",
                                  "arm": spec_arm, "entity": ent, "onset": ref_tab.onset, "step": 0, "y": ref_tab.y,
                                  "q": [[p] * 9 for p in pred]}))
    (tmp_path / "run").mkdir()
    pd.concat(runs).to_parquet(tmp_path / "run" / "part-00000.parquet")
    rep.main(["--runs", str(tmp_path / "run"), "--ref", str(ref_path), "--dest", str(tmp_path / "out")])
    out = pd.read_csv(tmp_path / "out" / "ratios.csv").iloc[0]
    for arm in ("U", "MCpast", "MCfut", "MV"):
        assert out[f"bias_{arm}"] == pytest.approx(out[f"ref_bias_{arm}"], abs=1e-6)
        assert out[f"ratio_{arm}"] == pytest.approx(out[f"ref_ratio_{arm}"], abs=1e-6)
    assert out["ratio_U"] == pytest.approx(1.0)
