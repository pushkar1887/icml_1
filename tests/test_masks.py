"""Mechanism invariants: L17 (rate), L18 (matched counts), determinism, direction."""

import numpy as np
import pytest
from scipy.signal import lfilter

from mnarfm import masks
from mnarfm.windows import matched_m0_context


def _ar1(n, phi=0.9, seed=0):
    e = np.random.default_rng(seed).standard_normal(n)
    return lfilter([1.0], [1.0, -phi], e)


@pytest.fixture(scope="module")
def pool():
    return [_ar1(20_000, seed=s) for s in range(4)]


def _pooled_rate(ms):
    miss = sum((~m.recorded & m.eligible).sum() for m in ms)
    return miss / sum(m.eligible.sum() for m in ms)


@pytest.mark.parametrize(
    "mech,params",
    [("M0", {}), ("M2a", {"direction": "up"}), ("M2a", {"direction": "down"}), ("M2a", {"direction": "polar"}),
     ("M5", {}), ("M1", {"side": "up"}), ("M0b", {}), ("M0c", {}), ("M0c-chain", {}), ("M2b", {}), ("M2b", {"direction": "down"}),
     ("M2b", {"direction": "two-sided"}), ("M2a", {"direction": "balanced"}), ("M2a", {"direction": "up", "b": "inf"}),
     ("M2a", {"direction": "polar", "b": float("inf")}), ("M2a", {"direction": "balanced", "b": float("inf")}), ("M2c", {}), ("M3", {})],
)
def test_rate_matching(pool, mech, params):
    """L17: pooled realised missing rate within 0.5 percentage points of the target."""
    for m in (0.1, 0.3):
        ms = masks.make_masks(pool, mech, m, seed=1, **params)
        assert abs(_pooled_rate(ms) - m) < 0.005, (mech, params, m, _pooled_rate(ms))


def test_determinism(pool):
    a = masks.make_masks(pool, "M2b", 0.3, seed=7)
    b = masks.make_masks(pool, "M2b", 0.3, seed=7)
    c = masks.make_masks(pool, "M2b", 0.3, seed=8)
    assert all(np.array_equal(x.recorded, y.recorded) for x, y in zip(a, b))
    assert not all(np.array_equal(x.recorded, y.recorded) for x, y in zip(a, c))


@pytest.mark.parametrize("mech", ["M2a", "M2b"])
def test_up_masking_hides_high_values(pool, mech):
    """L3 sign: under 'up' masking the missing values are higher than the recorded ones."""
    ms = masks.make_masks(pool, mech, 0.3, seed=2)
    z = np.concatenate([masks.standardise(y) for y in pool])
    rec = np.concatenate([m.recorded for m in ms])
    assert z[~rec].mean() > z[rec].mean() + 0.3


def test_m0_is_value_independent(pool):
    ms = masks.make_masks(pool, "M0", 0.3, seed=3)
    z = np.concatenate([masks.standardise(y) for y in pool])
    rec = np.concatenate([m.recorded for m in ms])
    assert abs(z[~rec].mean() - z[rec].mean()) < 0.05


def test_mar_history_uses_only_recorded_values():
    """M0c onset hazard never reads a missing value (it is MAR by construction)."""
    y = _ar1(5000, seed=11)
    ms = masks.make_masks([y], "M0c", 0.3, seed=4)
    assert abs(ms[0].realised_m - 0.3) < 0.03


def test_real_gaps_are_ineligible():
    y = _ar1(5000, seed=12)
    y[100:200] = np.nan
    m = masks.make_masks([y], "M2a", 0.2, seed=5)[0]
    assert not m.recorded[100:200].any() and not m.eligible[100:200].any()


def test_matched_counts():
    """L18: matched M0 drops exactly as many eligible context points as the MNAR mask."""
    rng = np.random.default_rng(0)
    for w in range(50):
        elig = rng.random(512) > 0.05
        rec = elig & (rng.random(512) > 0.3)
        m0 = matched_m0_context(rec, elig, seed=1, window_key=w)
        assert (elig & ~m0).sum() == (elig & ~rec).sum()
        assert not (m0 & ~elig).any()


def test_probit_rate_closed_form():
    """probit_alpha_for_rate inverts the L4 rate formula."""
    from mnarfm.theory import probit_alpha_for_rate, probit_selection_moments

    a = probit_alpha_for_rate(0.3, 1.0)
    assert abs(probit_selection_moments(a, 1.0)["m"] - 0.3) < 1e-12


def test_lagged_outages_fast_equals_reference():
    """M0c: the one-step-per-gap implementation equals the step-by-step definition, raw NaN included
    (also right after a gap, where the hazard must read the value recorded before the gap)."""
    from scipy.special import expit

    rng = np.random.default_rng(3)
    for trial in range(40):
        n = int(rng.integers(2, 400))
        z = rng.standard_normal(n)
        nan_share = [0.0, 0.1, 0.5][trial % 3]
        z[rng.random(n) < nan_share] = np.nan
        if trial % 7 == 0:
            z[: int(rng.integers(1, n + 1))] = np.nan  # leading NaN run
        u = rng.random(n)
        dur = rng.geometric(1.0 / float(rng.choice([1.5, 4, 24])), size=n)
        for a, b in ((-2.0, 1.5), (0.5, 1.5), (-4.0, -2.0), (3.0, 0.0)):
            for reset in (False, True):  # M0c-chain (V1's M0c) and M0c (V2)
                fast = masks._outages_lagged(z, a, b, u, dur, expit, reset=reset)
                ref = masks._outages_lagged_ref(z, a, b, u, dur, expit, reset=reset)
                assert np.array_equal(fast, ref), (trial, a, b, reset)


def _runs(rec):
    d = np.diff(np.concatenate([[0], (~rec).astype(np.int8), [0]]))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def test_m0c_reset_records_the_point_after_each_outage():
    """M0c (V2): with no raw NaN every outage is followed by a recorded point, so no two outages touch and each
    missing run is exactly one outage of its drawn duration. M0c-chain (V1) merges outages back to back when the
    pre-outage value is high (the failure that emptied contexts on D2/D4, R015-R016)."""
    from scipy.special import expit

    rng = np.random.default_rng(5)
    z = rng.standard_t(3, size=20_000)
    u, dur = rng.random(z.size), rng.geometric(1 / 24, size=z.size)
    fixed = masks._outages_lagged(z, -2.0, 3.0, u, dur, expit, reset=True)
    chain = masks._outages_lagged(z, -2.0, 3.0, u, dur, expit, reset=False)
    s, e = _runs(fixed)
    full = e < z.size
    assert np.array_equal(e[full] - s[full], dur[s[full]])  # one run = one outage, never merged
    assert fixed[e[full]].all()  # the point right after an outage is recorded
    s, e = _runs(chain)
    full = e < z.size
    assert (e[full] - s[full] > dur[s[full]]).any()  # chained outages exist in the V1 version


def test_m0c_and_chain_share_random_numbers_and_rate(pool):
    """M0c and M0c-chain read the same uniforms (rng stream "M0c"); the fixed M0c meets L17 (0.5 pp) on a
    heavy-tailed series. The chained version's rate jumps with the intercept there (one onset can chain into a
    very long outage, which is why V1 needed ``skip_masks``), so it gets 1 pp; it also leaves longer outages."""
    ys = [np.random.default_rng(s).standard_t(3, size=8000) for s in range(3)]
    fixed = masks.make_masks(ys, "M0c", 0.3, seed=2)
    chain = masks.make_masks(ys, "M0c-chain", 0.3, seed=2)
    assert abs(_pooled_rate(fixed) - 0.3) < 0.005 and abs(_pooled_rate(chain) - 0.3) < 0.01
    assert fixed[0].params["reset"] is True and chain[0].params["reset"] is False
    longest = lambda ms: max(int((e - s).max()) for s, e in (_runs(m.recorded | ~m.eligible) for m in ms))
    assert longest(fixed) <= longest(chain)


def test_mask_span_round_trip(tmp_path):
    """A mask made on a span is stored on the full grid: load_mask(full series) gives the span mask back."""
    from mnarfm import io

    ys = [_ar1(3000, seed=s) for s in range(3)]
    ys[1][2100:2150] = np.nan
    lo, hi = 1000, 2600
    sl = [y[lo:hi] for y in ys]
    mk = masks.make_masks(sl, "M2b", 0.3, seed=0)
    p = tmp_path / "dx" / "M2b_m30_s0.parquet"
    io.save_mask(mk, sl, p, {"span": [lo, hi]}, offset=lo)
    rec = io.load_mask(p, ys)
    for e, (r, m, y) in enumerate(zip(rec, mk, ys)):
        assert np.array_equal(r[lo:hi], m.recorded), e
        assert np.array_equal(r[:lo], np.isfinite(y[:lo])) and np.array_equal(r[hi:], np.isfinite(y[hi:]))
    meta = io.load_mask_meta(p)
    assert meta["file_sha256"] == io.file_sha256(p) and meta["span"] == [lo, hi]


@pytest.mark.parametrize("side", ["up", "down", "two-sided"])
def test_m1_rate_with_an_atom_at_the_quantile(side):
    """L17 for M1 when an atom straddles the pooled quantile (as D9's night-time radiation zeros do): the bound
    is strict or inclusive, whichever is closer, so the rate holds to 0.005 (strict alone misses by 1.2 pp).
    An atom larger than the target share cannot be split by any threshold; L17 flags that case."""
    rng = np.random.default_rng(1)
    y = rng.standard_normal(40_000)
    order = np.argsort(y)
    n = y.size
    for a, b in ((0.138, 0.151), (0.288, 0.301), (0.699, 0.712), (0.849, 0.862)):
        idx = order[int(a * n) : int(b * n)]
        y[idx] = y[idx].mean()  # an atom of 1.3% of the points
    ms = masks.make_masks([y], "M1", 0.3, seed=0, side=side)
    assert abs(ms[0].realised_m - 0.3) < 0.005


def test_calibrate_recovers_from_a_jumpy_rate_curve():
    """L17 calibration: a rate curve that is a non-monotone step function (as outage rates are) defeats plain
    bisection near the root; the dense scan still finds an a within tolerance when one exists."""
    from scipy.special import expit

    def rate(a):  # smooth trend + a jump of 0.03 that flips every 0.02 in a
        return float(expit(a) + 0.03 * (int(np.floor(a / 0.02)) % 2))

    a = masks._calibrate(rate, 0.2)
    assert abs(rate(a) - 0.2) <= 1e-3
    smooth = masks._calibrate(lambda a: float(expit(a)), 0.3)
    assert abs(expit(smooth) - 0.3) < 1e-6  # well-behaved curves keep the bisection answer


def test_bisect_widens_the_bracket_for_heavy_tails():
    """R015 prep: with z up to ~60 (smoke spikes), sigma(-40 + 1.5 z) is 1 at the spikes, so the rate floor at
    a = -40 exceeded the 10% target. The bracket now widens until it holds the target."""
    from scipy.special import expit

    from mnarfm.masks import _bisect

    z = np.concatenate([np.random.default_rng(0).standard_normal(5000), np.full(700, 60.0)])
    rate = lambda a: float(expit(a + 1.5 * z).mean())  # noqa: E731
    assert rate(-40.0) > 0.1
    a = _bisect(rate, 0.1)
    assert abs(rate(a) - 0.1) < 1e-3 and a < -40.0


def test_mask_ids_name_every_generating_parameter():
    """R20: distinct generating parameters give distinct ids; all-default parameters keep the S3 id."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from make_masks import mask_id

    assert mask_id({"name": "M2a", "direction": "up"}, 0.3, 0) == "M2a-up_m30_s0"
    assert mask_id({"name": "M2a", "direction": "up", "b": 1.5}, 0.3, 0) == "M2a-up_m30_s0"  # default b
    ids = {mask_id({"name": "M2a", "direction": "up", "b": b}, 0.3, 0) for b in (0.0, 0.5, 1.0, 1.5, 3.0)}
    assert len(ids) == 5
    assert mask_id({"name": "M0b", "mean_dur": 96}, 0.3, 1) == "M0b_dur96_m30_s1"
    import pytest
    with pytest.raises(ValueError):
        mask_id({"name": "M2a", "direction": "up", "slope_typo": 2}, 0.3, 0)


def test_strength_sweep_shares_random_numbers_across_b():
    """L21: M2a masks for different b use the same uniforms u_t, so r_t = 0 iff u_t < p_t(b) for every b;
    b = 0 is MCAR at the calibrated rate, and differences between strengths are not mask noise."""
    import numpy as np
    from scipy.special import expit
    from mnarfm import masks

    rng = np.random.default_rng(3)
    ys = [np.cumsum(rng.normal(size=2000)) for _ in range(4)]
    for b in (0.0, 1.5):
        out = masks.m2a_self_masking(ys, 0.3, 7, direction="up", b=b)
        a = out[0].params["a"]
        for i, (y, mk) in enumerate(zip(ys, out)):
            z = masks.standardise(y)
            u = masks.rng_for(7, "M2a-up", i).random(z.size)
            assert np.array_equal(~mk.recorded, u < expit(a + b * z))
    m0 = masks.m2a_self_masking(ys, 0.3, 7, direction="up", b=0.0)
    assert abs(np.mean([(~mk.recorded).mean() for mk in m0]) - 0.3) < 0.02


# --- V2 directions and strength endpoints (plan.md §5.2; S0 2026-12-14) ----------------------------------------
def _z_of(pool):
    return np.concatenate([masks.standardise(y) for y in pool])


@pytest.mark.parametrize("direction,check", [("down", "low"), ("two-sided", "both")])
def test_m2b_triggers_hide_their_tail(pool, direction, check):
    """L3 sign for the new M2b triggers: down hides low values, two-sided hides both tails."""
    ms = masks.make_masks(pool, "M2b", 0.3, seed=2, direction=direction)
    z, rec = _z_of(pool), np.concatenate([m.recorded for m in ms])
    if check == "low":
        assert z[~rec].mean() < z[rec].mean() - 0.3
    else:
        assert np.abs(z[~rec]).mean() > np.abs(z[rec]).mean() + 0.1
        assert (z[~rec] > 0).mean() > 0.3 and (z[~rec] < 0).mean() > 0.3  # both tails are hit


def test_m2b_up_is_unchanged_from_v1(pool):
    """direction="up" keeps V1's mechanism name and random stream: identical masks (V1/V2 reproduction, Q20)."""
    a = masks.make_masks(pool, "M2b", 0.3, seed=5)
    b = masks.make_masks(pool, "M2b", 0.3, seed=5, direction="up")
    assert all(np.array_equal(x.recorded, y.recorded) for x, y in zip(a, b))
    with pytest.raises(ValueError, match="direction"):
        masks.make_masks(pool, "M2b", 0.3, seed=5, direction="polar")


@pytest.mark.parametrize("direction", ["up", "down", "polar", "balanced"])
def test_b_infinity_is_the_limit_on_the_same_uniforms(pool, direction):
    """b = ∞ is an exact member of the strength family: on the same uniforms a very large finite b gives almost
    the same mask, and every hidden score is at least every recorded score."""
    inf = masks.make_masks(pool, "M2a", 0.3, seed=9, direction=direction, b=float("inf"))
    big = masks.make_masks(pool, "M2a", 0.3, seed=9, direction=direction, b=200.0)
    r_inf = np.concatenate([m.recorded for m in inf])
    r_big = np.concatenate([m.recorded for m in big])
    assert (r_inf == r_big).mean() > 0.995
    z = _z_of(pool)
    s = {"up": z, "down": -z, "polar": z * z, "balanced": None}[direction]
    if s is not None:
        assert s[~r_inf].min() >= s[r_inf].max()
    else:  # m/2 from each tail: the hidden points are the top and bottom 15%
        assert abs((z[~r_inf] > 0).mean() - 0.5) < 0.01
    if direction == "polar":
        c = inf[0].params["c"]
        assert np.all(np.abs(z[~r_inf]) >= c - 1e-9) and np.all(np.abs(z[r_inf]) <= c + 1e-9)


def test_b_infinity_hits_the_rate_on_tied_data():
    """Discrete data: a strict or inclusive bound misses m; randomising at the tie (the limit of σ) hits it."""
    rng = np.random.default_rng(1)
    ys = [np.round(rng.gamma(2.0, 1.0, 6000)) for _ in range(3)]  # integers, heavy ties
    ms = masks.make_masks(ys, "M2a", 0.3, seed=0, direction="up", b=float("inf"))
    assert abs(_pooled_rate(ms) - 0.3) < 0.005
    assert 0.0 < ms[0].params["p_tie_0"] < 1.0


def test_balanced_polar_takes_half_from_each_tail_on_skewed_data():
    """Balanced polar (plan.md §5.2): each logistic term is calibrated to m/2, so on skewed data neither tail can
    supply the whole rate; at b = ∞ it hides exactly the top and bottom m/2. (Found 2026-12-14: on log-normal
    data plain polar is *not* dominated by the upper tail — 45-51% of its hidden points have ỹ > 0 — because the
    standardised lower tail is short but dense; the realised split is therefore reported per mask, not assumed.)"""
    from scipy.special import expit

    rng = np.random.default_rng(4)
    ys = [rng.lognormal(0.0, 1.2, 8000) for _ in range(3)]
    z = _z_of(ys)
    bal = masks.make_masks(ys, "M2a", 0.3, seed=1, direction="balanced", b=3.0)
    a1, a2 = bal[0].params["a1"], bal[0].params["a2"]
    assert abs(expit(a1 + 3.0 * z).mean() - 0.15) < 1e-3 and abs(expit(a2 - 3.0 * z).mean() - 0.15) < 1e-3
    assert abs(_pooled_rate(bal) - 0.3) < 0.01  # expected rate ≤ m (the min(1, ·) cap); 24k points of noise
    inf = np.concatenate([m.recorded for m in masks.make_masks(ys, "M2a", 0.3, seed=1, direction="balanced",
                                                                b=float("inf"))])
    hidden = z[~inf]
    assert abs((hidden > 0).mean() - 0.5) < 0.005
    assert hidden[hidden > 0].min() >= np.quantile(z, 0.85) - 1e-9 and hidden[hidden < 0].max() <= np.quantile(z, 0.15) + 1e-9


def test_m2b_infinite_strength_triggers_only_above_the_threshold(pool):
    """M2b at b = ∞ (Toye-inspired, R19): an outage starts only where the driver exceeds −a."""
    ms = masks.make_masks(pool, "M2b", 0.3, seed=3, b=float("inf"))
    assert abs(_pooled_rate(ms) - 0.3) < 0.01  # outage rates are step functions of a
    thr = -ms[0].params["a"]
    for y, mk in zip(pool, ms):
        z = masks.standardise(y)
        d = np.diff(np.concatenate([[0], (~mk.recorded).astype(np.int8)]))
        starts = np.flatnonzero(d == 1)
        assert np.all(z[starts] > thr)


def test_mask_ids_name_the_new_parameters():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from make_masks import mask_id

    assert mask_id({"name": "M2a", "direction": "polar", "b": float("inf")}, 0.3, 0) == "M2a-polar_binf_m30_s0"
    assert mask_id({"name": "M2a", "direction": "balanced", "b": 1.0}, 0.1, 2) == "M2a-balanced_b1_m10_s2"
    assert mask_id({"name": "M2b", "direction": "two-sided"}, 0.3, 4) == "M2b-two-sided_m30_s4"
    assert mask_id({"name": "M0c-chain"}, 0.3, 0) == "M0c-chain_m30_s0"


# --- V2 S0, batch 3 (2026-12-14): durations, prospective calibration, M4, M4b, arm C′ ---------------------------
def test_native_gap_lengths_are_interior_nan_runs():
    y = np.array([np.nan, 1, 2, np.nan, np.nan, 3, np.nan, 4, 5, np.nan, np.nan])
    assert masks.native_gap_lengths([y]).tolist() == [2, 1]  # the leading run and the trailing run are not gaps
    assert masks.native_gap_lengths([np.arange(5.0)]).size == 0


def test_duration_laws_and_truncation():
    g = masks._durations(np.random.default_rng(0), 1000, "geometric", 24, None, None)
    np.testing.assert_array_equal(g, np.random.default_rng(0).geometric(1 / 24, size=1000))  # V1's draws unchanged
    e = masks._durations(np.random.default_rng(0), 1000, "empirical", 24, [3, 50], None)
    assert set(np.unique(e)) <= {3, 50}
    t = masks._durations(np.random.default_rng(0), 1000, "empirical", 24, [50], 10)
    assert (t == 10).all()
    with pytest.raises(ValueError):
        masks._durations(np.random.default_rng(0), 10, "empirical", 24, [], None)


@pytest.mark.parametrize("mech", ["M0b", "M2b", "M0c"])
def test_empirical_durations_meet_the_rate(pool, mech):
    """L17 with durations drawn from a native-gap pool (R5)."""
    dur_pool = [1, 1, 2, 3, 5, 8, 13, 30]
    for m in (0.1, 0.3):
        ms = masks.make_masks(pool, mech, m, seed=2, dur="empirical", dur_pool=dur_pool)
        assert abs(_pooled_rate(ms) - m) < 0.005, (mech, m, _pooled_rate(ms))
        assert ms[0].params["dur"] == "empirical" and ms[0].params["dur_pool_n"] == len(dur_pool)


def test_empirical_run_lengths_come_from_the_pool():
    """With a one-value pool, every induced run is a sum of that duration (runs can only abut, never be cut)."""
    ys = [_ar1(20_000, seed=9)]
    ms = masks.make_masks(ys, "M0b", 0.05, seed=0, dur="empirical", dur_pool=[7])
    miss = ms[0].eligible & ~ms[0].recorded
    d = np.diff(np.concatenate([[0], miss.astype(np.int8), [0]]))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    lengths = (ends - starts)[ends < miss.size]  # a run cut by the series end is shorter
    assert lengths.size > 50 and (lengths % 7 == 0).all()


@pytest.mark.parametrize("mech,params", [("M2a", {"direction": "up"}), ("M2a", {"direction": "polar", "b": float("inf")}),
                                         ("M2a", {"direction": "balanced"}), ("M2b", {}), ("M1", {"side": "up"}),
                                         ("M0c", {})])
def test_prospective_on_the_same_period_equals_retrospective(pool, mech, params):
    """Identity check of R21: calibrating on the very series the mask is made on reproduces the retrospective mask."""
    retro = masks.make_masks(pool, mech, 0.3, seed=4, **params)
    prosp = masks.make_masks(pool, mech, 0.3, seed=4, calib="prosp", calib_ys=pool, **params)
    for r, p in zip(retro, prosp):
        np.testing.assert_array_equal(r.recorded, p.recorded)
    assert prosp[0].params["calib"] == "prosp" and abs(prosp[0].params["calib_rate"] - _pooled_rate(retro)) < 1e-12


def test_prospective_rate_drifts_with_the_level_and_is_reported(pool):
    """Statistics frozen on an earlier period: a later upward shift hides more under 'up' (the rate is not re-fitted)."""
    later = [y + 0.5 * y.std() for y in pool]
    ms = masks.make_masks(later, "M2a", 0.3, seed=5, direction="up", calib="prosp", calib_ys=pool)
    assert _pooled_rate(ms) > 0.33 and abs(ms[0].params["calib_rate"] - 0.3) < 0.005
    retro = masks.make_masks(later, "M2a", 0.3, seed=5, direction="up")
    assert abs(_pooled_rate(retro) - 0.3) < 0.005


def test_prospective_forbids_scored_statistics_without_calibration_data(pool):
    cal = [y.copy() for y in pool]
    cal[0][:] = np.nan  # no calibration-period data for series 0
    with pytest.raises(ValueError, match="insufficient prospective"):
        masks.make_masks(pool, "M2a", 0.3, seed=6, direction="up", calib="prosp", calib_ys=cal)


@pytest.mark.parametrize("direction", ["up", "down", "two-sided"])
def test_m2b_tied_trigger_calibrated(direction):
    ys = [np.tile([0., 0., 0., 1.], 5000)]
    ms = masks.make_masks(ys, "M2b", 0.3, seed=5, direction=direction, b=np.inf)
    assert abs(_pooled_rate(ms) - 0.3) < 0.005
    assert 0 < ms[0].params["p_tie"] < 1
    starts = np.flatnonzero(~ms[0].recorded & np.r_[True, ms[0].recorded[:-1]])
    z = masks.standardise(ys[0])
    assert np.all(masks._score(z, masks.M2B_TRIGGERS[direction])[starts] >= ms[0].params["threshold"])



def test_m4_cross_channel_rate_and_direction():
    y = _ar1(50_000, seed=3)
    rec, a = masks.m4_cross_channel(y, 3, 0.3, seed=0, direction="up", b=1.5, key=("e", 0))
    assert rec.shape == (3, y.size) and np.isfinite(a)
    hidden = ~rec
    for c in range(3):
        assert abs(hidden[c].mean() - 0.3) < 0.01
        assert y[hidden[c]].mean() > y[~hidden[c]].mean() + 0.5 * y.std()  # driven by the target's high values
    assert not np.array_equal(hidden[0], hidden[1])  # one uniform per channel and point
    rec2, _ = masks.m4_cross_channel(y, 3, 0.3, seed=0, direction="up", b=1.5, key=("e", 0))
    np.testing.assert_array_equal(rec, rec2)


def test_same_outage_covariates_m4b():
    from mnarfm.windows import same_outage_covariates

    hidden = np.zeros(40, bool)
    hidden[5:9] = hidden[20:30] = True
    elig = np.ones((3, 40), bool)
    elig[1, 0] = False
    full = same_outage_covariates(hidden, elig, 1.0, seed=0, window_key=(0, 1))
    np.testing.assert_array_equal(full, elig & ~hidden[None, :])
    np.testing.assert_array_equal(same_outage_covariates(hidden, elig, 0.0, seed=0, window_key=(0, 1)), elig)
    half = same_outage_covariates(hidden, elig, 0.5, seed=0, window_key=(0, 1))
    np.testing.assert_array_equal(half, same_outage_covariates(hidden, elig, 0.5, seed=0, window_key=(0, 1)))
    for c in range(3):  # a covariate goes down for whole runs only
        for s, e in ((5, 9), (20, 30)):
            assert half[c, s:e].all() or not half[c, s:e].any()


def test_offedge_blocks_keep_runs_and_leave_the_edges():
    from mnarfm.windows import _runs, matched_blocks_context, offedge_blocks_context

    rng = np.random.default_rng(1)
    for trial in range(200):
        L = 64
        elig = rng.random(L) > 0.05
        rec = elig.copy()
        rec[:3] = False  # an edge run at the start
        rec[L - 5 :] = False  # an outage open at the forecast origin
        rec[20:26] = False
        c = matched_blocks_context(rec, elig, seed=0, window_key=(trial,))
        cp = offedge_blocks_context(rec, elig, seed=0, window_key=(trial,))
        pos = np.flatnonzero(elig)
        h_d, h_c, h_cp = [(elig & ~x)[pos] for x in (rec, c, cp)]
        assert h_d.sum() == h_c.sum() == h_cp.sum()
        assert sorted(_runs(h_d)) == sorted(_runs(h_cp))
        assert not h_cp[0] and not h_cp[-1]  # C′: no run touches either edge
        assert h_c[-1]  # C keeps the open outage at the origin
        np.testing.assert_array_equal(cp, offedge_blocks_context(rec, elig, seed=0, window_key=(trial,)))


def test_mask_ids_name_durations_and_calibration():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from make_masks import mask_id

    assert mask_id({"name": "M2b", "direction": "up", "dur": "empirical"}, 0.3, 0) == "M2b-up_empirical_m30_s0"
    assert mask_id({"name": "M2b", "dur": "empirical", "dur_max": 96}, 0.3, 0) == "M2b_empirical_dmax96_m30_s0"
    assert mask_id({"name": "M0b", "mean_dur": 96}, 0.3, 1) == "M0b_dur96_m30_s1"
    assert mask_id({"name": "M0c", "calib": "prosp"}, 0.1, 2) == "M0c_prosp_m10_s2"
    assert mask_id({"name": "M2a", "direction": "up", "calib": "retro"}, 0.3, 0) == "M2a-up_m30_s0"


def test_l17_law_for_pointwise_masks_on_a_small_pool():
    """2026-12-15 (R018, D10): the realised count of a pointwise mask is Poisson-binomial; L17 checks it against
    that law (expected rate = m, realised within 4 sd), so a small pool's binomial noise is not a calibration failure."""
    ys = [_ar1(6000, seed=s) for s in range(14)]  # D10-sized pool (84k points)
    for b in (1.0, 1.5, float("inf")):
        ms = masks.make_masks(ys, "M2a", 0.3, seed=1, direction="balanced", b=b)
        ok, rule = masks.l17_check(ms, 0.3)
        assert ok, (b, rule, _pooled_rate(ms))
        assert abs(ms[0].params["expected_m"] - 0.3) < 1e-3
    bad = masks.make_masks(ys, "M2a", 0.3, seed=1, direction="up")
    for mk in bad:
        mk.params["expected_m"] = 0.31  # a miscalibrated intercept is still caught
    assert not masks.l17_check(bad, 0.3)[0]


def test_m2b_infinite_strength_meets_the_rate_on_tied_data():
    """2026-12-15 fix: on discrete drivers the b = inf trigger randomises at the crossing atom (the smallest
    triggering value), so the rate holds (R018 D9: the largest value was used and no onset ever fired)."""
    rng = np.random.default_rng(3)
    ys = [np.round(_ar1(20_000, seed=s), 0) + rng.integers(0, 2, 20_000) * 0 for s in range(4)]  # heavy ties
    for direction in ("up", "down", "two-sided"):
        ms = masks.make_masks(ys, "M2b", 0.3, seed=0, direction=direction, b="inf")
        assert abs(_pooled_rate(ms) - 0.3) < 0.005, (direction, _pooled_rate(ms))


def test_outage_rate_on_a_tiny_pool_is_the_best_attainable():
    """R018b (FX fresh, 7,824 points): one outage moves the rate by ~mean_dur / n; when 0.5 pp is out of reach the
    dense scan certifies the closest attainable intercept, recorded as granular, accepted only within 1 pp."""
    ys = [_ar1(978, seed=s) for s in range(8)]
    for seed in range(4):
        ms = masks.make_masks(ys, "M2b", 0.3, seed=seed, direction="two-sided", b=1.0)
        ok, rule = masks.l17_check(ms, 0.3)
        assert ok, rule
        if ms[0].params.get("granular"):
            assert 0.005 <= ms[0].params["rate_gap"] < 0.01
    big = masks.make_masks([_ar1(20_000, seed=s) for s in range(4)], "M2b", 0.3, seed=0)
    assert "granular" not in big[0].params  # large pools never use the fallback
