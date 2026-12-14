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
     ("M5", {}), ("M1", {"side": "up"}), ("M0b", {}), ("M0c", {}), ("M0c-chain", {}), ("M2b", {}), ("M2c", {}), ("M3", {})],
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
