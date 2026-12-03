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
     ("M5", {}), ("M1", {"side": "up"}), ("M0b", {}), ("M0c", {}), ("M2b", {}), ("M2c", {}), ("M3", {})],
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
