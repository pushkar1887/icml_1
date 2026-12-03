"""Exact laws from plan.md §5.4. A failure here is a bug, not a finding (rule 11)."""

import numpy as np
import pytest
from scipy.stats import norm

from mnarfm import metrics, theory
from mnarfm.tilt.posterior import tilt_mean, tilt_quantiles

N = 400_000
RNG = np.random.default_rng(12345)
Z = RNG.standard_normal(N)


def _mc_se(x):
    return x.std() / np.sqrt(x.size)


@pytest.mark.parametrize("alpha,beta", [(1.0, 1.0), (0.5, 2.0), (1.5, 0.5), (0.3, -1.0)])
def test_probit_closed_form(alpha, beta):
    """L4: recorded / missing moments under probit selection equal the closed form (4 MC s.e.)."""
    pi = norm.cdf(alpha - beta * Z)
    r = np.random.default_rng(1).random(N) < pi
    th = theory.probit_selection_moments(alpha, beta)
    assert abs(r.mean() - th["rho"]) < 4 * np.sqrt(th["rho"] * (1 - th["rho"]) / N)
    assert abs(Z[r].mean() - th["mean_rec"]) < 4 * _mc_se(Z[r])
    assert abs(Z[~r].mean() - th["mean_mis"]) < 4 * _mc_se(Z[~r])
    assert abs(Z[r].var() - th["var_rec"]) < 0.01
    assert abs(Z[~r].var() - th["var_mis"]) < 0.01


def test_t1_identity_and_sign():
    """L3: E[y|r=0] - E[y] = -Cov(y,pi)/(1-rho); 'up' masking gives a positive missing-mean shift."""
    pi = norm.cdf(1.0 - 1.0 * Z)  # up: recording probability falls with y
    r = np.random.default_rng(2).random(N) < pi
    predicted = theory.t1_bias(Z, pi)
    assert predicted > 0
    assert abs((Z[~r].mean() - Z.mean()) - predicted) < 4 * _mc_se(Z[~r])
    assert theory.recorded_mean_shift(Z, pi) < 0


def test_moment_recombination():
    """L2: rho E[y|r=1] + (1-rho) E[y|r=0] = E[y] exactly on the sample."""
    r = np.random.default_rng(3).random(N) < norm.cdf(0.5 - 1.5 * Z)
    rho = r.mean()
    assert abs(rho * Z[r].mean() + (1 - rho) * Z[~r].mean() - Z.mean()) < 1e-12


def test_selection_identity_on_grid():
    """L1: p1 and p0 integrate to 1 and recombine to p."""
    y = np.linspace(-8, 8, 4001)
    p = norm.pdf(y)
    pi = norm.cdf(1.0 - y)
    rho, p1, p0 = theory.selection_densities(y, p, pi)
    trapz = getattr(np, "trapezoid", None) or np.trapz
    assert abs(trapz(p1, y) - 1) < 1e-6 and abs(trapz(p0, y) - 1) < 1e-6
    assert np.max(np.abs(rho * p1 + (1 - rho) * p0 - p)) < 1e-12
    assert abs(rho - theory.probit_selection_moments(1.0, 1.0)["rho"]) < 1e-6


def test_grid_truncation_bound():
    """L11: mass of missing values above the full-law q0.9 is at least the bound."""
    alpha, beta = 1.0, 1.0
    pi_fn = lambda z: norm.cdf(alpha - beta * z)  # noqa: E731
    r = np.random.default_rng(4).random(N) < pi_fn(Z)
    q9 = norm.ppf(0.9)
    rho = theory.probit_selection_moments(alpha, beta)["rho"]
    bound = theory.grid_truncation_bound(0.9, pi_fn(q9), rho)
    assert (Z[~r] > q9).mean() >= bound - 4 * np.sqrt(bound * (1 - bound) / (~r).sum())
    assert bound > 0.25


def test_crps_gaussian():
    """L8: 2 * mean pinball over a fine midpoint grid equals the closed-form Gaussian CRPS."""
    taus = (np.arange(20000) + 0.5) / 20000
    for y in (-1.3, 0.0, 0.7, 2.5):
        q = norm.ppf(taus)
        assert abs(metrics.crps_from_quantiles(q, np.array(y), taus) - metrics.gaussian_crps(0, 1, y)) < 1e-4


def test_rearrangement_never_hurts():
    """L9: sorting crossed quantiles never increases the pinball loss."""
    rng = np.random.default_rng(5)
    taus = np.linspace(0.1, 0.9, 9)
    for _ in range(200):
        q = np.sort(rng.normal(size=9)) + rng.normal(scale=0.5, size=9)  # crossed
        y = rng.normal()
        assert metrics.pinball(metrics.rearrange(q), y, taus).sum() <= metrics.pinball(q, y, taus).sum() + 1e-12


def test_pit_uniform_for_calibrated_model():
    """L5: randomised PIT of a calibrated N(0,1) forecast on a 0.1-0.9 grid is uniform."""
    taus = np.linspace(0.1, 0.9, 9)
    n = 20000
    q = np.tile(norm.ppf(taus), (n, 1))
    y = np.random.default_rng(6).standard_normal(n)
    u = metrics.pit_from_quantiles(q, y, taus, np.random.default_rng(7))
    ks, signed = metrics.ks_uniform(u)
    assert ks < 1.63 / np.sqrt(n)  # KS critical value at alpha = 0.01


def test_pit_direction_under_up_masking():
    """L5 + L3: under 'up' masking a gap-blind forecast puts the PIT of missing values near 1."""
    taus = np.linspace(0.1, 0.9, 9)
    r = np.random.default_rng(8).random(N) < norm.cdf(1.0 - 1.0 * Z)
    y = Z[~r][:20000]
    q = np.tile(norm.ppf(taus), (y.size, 1))
    _, signed = metrics.ks_uniform(metrics.pit_from_quantiles(q, y, taus, np.random.default_rng(9)))
    assert signed < 0


def test_tilt_identity():
    """L19 (i): a constant pi leaves the predictive quantiles unchanged."""
    taus = np.linspace(0.1, 0.9, 9)
    q = norm.ppf(taus) * 2.0 + 3.0
    out = tilt_quantiles(q, taus, lambda y: np.full_like(y, 0.7))
    assert np.max(np.abs(out - q)) < 1e-6


def test_tilt_closed_form():
    """L19 (ii): tilting the true N(0,1) predictive by the true probit pi gives the L4 missing mean."""
    taus = (np.arange(999) + 0.5) / 999
    q = norm.ppf(taus)
    m = tilt_mean(q, taus, lambda y: norm.cdf(1.0 - 1.0 * y), n_grid=4000)
    assert abs(m - theory.probit_selection_moments(1.0, 1.0)["mean_mis"]) < 5e-3


def test_t5_amplification():
    """L13: unclipped TILT error equals prior error / m (exact algebra on a grid)."""
    y = np.linspace(-10, 10, 20001)
    p = norm.pdf(y)
    q = norm.pdf(y, loc=0.2, scale=1.1)  # wrong prior
    pi = norm.cdf(1.0 - y)
    rho, p1, p0 = theory.selection_densities(y, p, pi)
    p0_hat = (q - rho * p1) / (1 - rho)  # T4 inversion with prior q
    lhs = theory.total_variation(y, p0_hat, p0)
    rhs = theory.total_variation(y, q, p) * theory.t5_amplification(rho)
    assert abs(lhs - rhs) < 1e-9


def test_hill_on_pareto():
    """L10: the Hill estimator recovers xi on a Pareto sample."""
    xi = 0.5
    x = (1 - np.random.default_rng(10).random(200_000)) ** (-xi)
    assert abs(theory.hill(x, 5000) - xi) < 0.03
