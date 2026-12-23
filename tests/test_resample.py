"""Resampling units (plan.md §7.3, G2b 2026-12-13)."""

import numpy as np

from mnarfm import resample


def _panel(n_ent=30, n_time=400, shock_sd=0.0, seed=0):
    rng = np.random.default_rng(seed)
    shock = rng.normal(0, shock_sd, n_time)  # a common time effect shared by every entity
    ent = np.repeat(np.arange(n_ent), n_time)
    t = np.tile(np.arange(n_time) * 24.0, n_ent)
    v = rng.normal(0, 1, ent.size) + np.tile(shock, n_ent)
    return ent, t, v


def _ci_width(ds, ent, t, v, B=600):
    cells = resample.Cells(ds, ent, t, L=48, H=24)
    d = cells.draw(B, np.random.default_rng(1))
    boots = cells.apply(d, v) / cells.apply(d, np.ones_like(v))
    lo, hi, _ = resample.ci_p(v.mean(), boots)
    return hi - lo, boots


def test_kinds_follow_the_plan():
    assert resample.kind_of("d06_sepsis") == "entity"
    assert resample.kind_of("d12_skab") == "group"
    assert resample.kind_of("d02_aqs") == "twoway"
    assert resample.kind_of("d09_weather") == "mbb"
    assert resample.kind_of("d08_ett:ETTh1") == "mbb"


def test_bootstrap_mean_is_centred_on_the_estimate():
    ent, t, v = _panel()
    for ds in ("d06_sepsis", "d02_aqs", "d09_weather"):
        _, boots = _ci_width(ds, ent, t, v)
        assert abs(boots.mean() - v.mean()) < 0.02


def test_a_shared_time_shock_widens_the_ci_only_for_time_aware_units():
    """With a common shock across entities, entity-only resampling understates the uncertainty of the mean;
    the two-way and moving-block units must widen the CI (the pre-G2b rule got this wrong for D9/D11/D12)."""
    ent, t, v = _panel(shock_sd=1.0)
    w_entity, _ = _ci_width("d06_sepsis", ent, t, v)
    w_twoway, _ = _ci_width("d02_aqs", ent, t, v)
    w_mbb, _ = _ci_width("d09_weather", ent, t, v)
    assert w_twoway > 3 * w_entity
    assert w_mbb > 3 * w_entity


def test_p_value_is_small_for_a_clear_effect_and_large_for_none():
    rng = np.random.default_rng(0)
    assert resample.ci_p(1.0, rng.normal(1.0, 0.1, 2000))[2] < 0.01
    assert resample.ci_p(0.0, rng.normal(0.0, 0.1, 2000))[2] > 0.5


def test_recordings_are_the_unit_for_skab():
    names = [f"valve1/{r}/ch{c}" for r in range(4) for c in range(8)]
    ent = np.repeat(np.arange(32), 10)
    cells = resample.Cells("d12_skab", ent, np.zeros(ent.size), names=names)
    assert cells.n == 4


def test_small_sample_interval_is_t_corrected():
    """S1 (R020): with few independent units the percentile interval under-covers; ci_p(units=G) gives
    est ± t_{G−1}·se·√(G/(G−1)) and the matching t-test p-value. Two-way (pigeonhole) keeps its percentile interval."""
    import numpy as np
    from scipy.stats import t as student_t

    from mnarfm import resample

    rng = np.random.default_rng(0)
    boots = rng.normal(0.1, 0.05, 4000)
    lo, hi, p = resample.ci_p(0.1, boots, units=5)
    se = np.std(boots) * np.sqrt(5 / 4)
    assert np.isclose(hi - 0.1, student_t.ppf(0.975, 4) * se) and np.isclose(0.1 - lo, hi - 0.1)
    assert np.isclose(p, 2 * student_t.sf(0.1 / se, 4))
    plo, phi, _ = resample.ci_p(0.1, boots)
    assert (hi - lo) > (phi - plo)  # wider than the percentile interval
    ent = resample.Cells("d07_cgm", np.repeat(np.arange(5), 10), np.zeros(50), None, 512, 24)
    assert ent.units == 5 and ent.small_sample_units == 5
    big = resample.Cells("d07_cgm", np.arange(200), np.zeros(200), None, 512, 24)
    assert big.small_sample_units is None
    two = resample.Cells("d11_pemsbay", np.repeat(np.arange(4), 30), np.tile(np.arange(30) * 600.0, 4), None, 512, 24)
    assert two.small_sample_units is None  # pigeonhole is conservative already (R020: 96-99%)
    mbb = resample.Cells("d09_weather", np.repeat(np.arange(3), 480), np.tile(np.arange(480) * 24.0, 3), None, 512, 24)
    assert mbb.units == int(np.ceil(480 / mbb.k))
