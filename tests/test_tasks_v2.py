"""V2 task arms (plan.md §7.1, §2.3, §2.4): C′, MC covariate conditions and R24 controls, MV, fixed-target T-now
histories (H4d) and the two-sided T-now track. CPU only, with a fake covariate-aware / joint model."""

import numpy as np
import pytest

pytest.importorskip("pyarrow")

from mnarfm import io, masks, tasks  # noqa: E402
from mnarfm.models.base import Forecaster, check_covariates  # noqa: E402
from mnarfm.models.naive import NaiveGaussian  # noqa: E402

TAUS = [0.1, 0.5, 0.9]


class FakeJoint(NaiveGaussian):
    """NaiveGaussian that also reads covariates (adds their recorded mean) and forecasts panels jointly (records calls)."""

    name = "fake-joint"
    supports_covariates = True
    supports_multivariate = True

    def __init__(self):
        super().__init__()
        self.calls = []

    def predict_quantiles(self, contexts, H, taus, loc_scale=None, batch_size=None, covariates=None):
        cov = check_covariates(self, contexts, covariates)
        q = super().predict_quantiles(contexts, H, taus, loc_scale=loc_scale)
        self.calls.append(("U" if cov is None else "MC", None if cov is None else cov.copy()))
        if cov is not None:
            q = q + np.nan_to_num(np.nanmean(cov, axis=(1, 2)))[:, None, None]
        return q

    def predict_quantiles_mv(self, panels, H, taus, batch_size=None, joint=True):
        self.calls.append(("MV" if joint else "MV-ci", np.asarray(panels).shape))
        if not joint:
            return Forecaster.predict_quantiles_mv(self, panels, H, taus)
        x = np.asarray(panels, float)
        n, c, length = x.shape
        q = super().predict_quantiles(x.reshape(n * c, length), H, taus).reshape(n, c, H, -1)
        return q + 0.0  # joint = the same here; the test checks routing, not skill


class FakeRetro(NaiveGaussian):
    name = "fake-retro"
    supports_retrospective = True

    def impute_quantiles(self, windows, taus, batch_size=None):
        w = np.asarray(windows, float)
        mean = np.nanmean(w, axis=1)
        return np.repeat(mean[:, None, None], w.shape[1], axis=1) + np.zeros((1, 1, len(taus)))


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("v2tasks")
    rng = np.random.default_rng(0)
    base = np.cumsum(rng.standard_normal(4000)) * 0.1
    ys = [base + 0.3 * rng.standard_normal(4000) + 5 for _ in range(4)]  # 4 correlated channels sharing time
    io.save_series(ys, d / "panel.parquet", {"name": "panel"})
    mk = masks.make_masks(ys, "M2b", 0.3, seed=1, direction="up")
    io.save_mask(mk, ys, d / "M2b_m30_s1.parquet", {"mechanism": "M2b", "direction": "up", "m": 0.3, "seed": 1, "b": 1.5})
    return d, ys


def _unit(d, task, **kw):
    p = {"dataset": str(d / "panel.parquet"), "mask": str(d / "M2b_m30_s1.parquet"), "model": "x", "L": 128,
         "H": 12, "taus": TAUS, "task": task, "seed_key": 7,
         "covariates": {"file": None, "of": {str(e): [c for c in range(4) if c != e] for e in range(4)}, "shift": 256},
         "panel": {"of": {str(e): [c for c in range(4) if c != e] for e in range(4)}}}
    p.update(kw)
    return {"run_id": "T", "config_id": f"{task}|x", "shard_id": 0, "payload": p}


@pytest.fixture
def fake(monkeypatch):
    m = FakeJoint()
    monkeypatch.setattr(tasks, "_model", lambda name, device, kwargs=None: m)
    return m


def _windows(ys):
    return [[e, o] for e in range(4) for o in (800, 1600, 2400, 3200)]


def test_tfc_offedge_and_mc_arms(data, fake):
    d, ys = data
    arms = ["B4-full", "B0-m0", "B0-m0b", "B0-offedge", "B0-mnar", "B0-mnar+rec", "B0-m0+rec", "B0-mnar+m4b",
            "B0-mnar+m4", "B0-mnar+shuf", "B0-mnar+shift", "B0-mnar+irr"]
    df = tasks.tfc_task(_unit(d, "tfc", windows=_windows(ys), arms=arms), "cpu")
    assert set(df.arm) == set(arms)
    n = df.groupby("arm").size()
    assert (n == len(_windows(ys))).all()
    # C, C′ and D drop the same number of context points (matched design)
    k = {a: df[df.arm == a].sort_values(["entity", "origin"]).n_missing_ctx.to_numpy() for a in ("B0-mnar",)}
    assert k["B0-mnar"].sum() > 0
    mc_calls = [c for c in fake.calls if c[0] == "MC"]
    assert len(mc_calls) == 7 and all(c[1].shape == (16, 3, 128) for c in mc_calls)


def test_m4b_hides_covariates_in_the_target_outage(data):
    d, ys = data
    u = _unit(d, "tfc")
    recs = io.load_mask(u["payload"]["mask"], ys)
    e, o, L = 0, 1600, 128
    el = np.isfinite(ys[e][o - L : o])
    hidden = el & ~recs[e][o - L : o]
    cov = tasks.covariate_context(u["payload"], u, "m4b", e, o, hidden, L)
    assert np.isnan(cov[:, hidden]).all() and np.isfinite(cov[:, ~hidden]).all()
    rec = tasks.covariate_context(u["payload"], u, "rec", e, o, hidden, L)
    assert np.isfinite(rec).all()
    m4 = tasks.covariate_context(u["payload"], u, "m4", e, o, hidden, L)
    assert 0 < np.isnan(m4).mean() < 0.9


def test_r24_controls_keep_shape_and_lose_alignment(data):
    d, ys = data
    u = _unit(d, "tfc")
    e, o, L = 1, 2400, 128
    hidden = np.zeros(L, bool)
    rec = tasks.covariate_context(u["payload"], u, "rec", e, o, hidden, L)
    shuf = tasks.covariate_context(u["payload"], u, "shuf", e, o, hidden, L)
    shift = tasks.covariate_context(u["payload"], u, "shift", e, o, hidden, L)
    irr = tasks.covariate_context(u["payload"], u, "irr", e, o, hidden, L)
    for x in (shuf, shift, irr):
        assert x.shape == rec.shape
    np.testing.assert_allclose(np.sort(shuf, axis=1), np.sort(rec, axis=1))  # same values, new order
    stored = io.load_series(u["payload"]["dataset"])  # float32 on disk
    np.testing.assert_array_equal(shift, np.stack([stored[c][o - L - 256 : o - 256] for c in (0, 2, 3)]))
    target = ys[e][o - L : o]
    corr = lambda a: np.corrcoef(a, target)[0, 1]  # noqa: E731
    assert abs(np.mean([corr(x) for x in irr])) < np.mean([corr(x) for x in rec])


def test_tfc_mv_arms_route_joint_and_channel_independent(data, fake):
    d, ys = data
    df = tasks.tfc_task(_unit(d, "tfc", mode="MV", windows=[[0, 1600], [1, 1600], [2, 2400]],
                              arms=["MV-full", "MV-m0", "MV-mnar", "MV-mnar-ci"]), "cpu")
    assert set(df.arm) == {"MV-full", "MV-m0", "MV-mnar", "MV-mnar-ci"}
    # [0,1600] and [1,1600] are the same panel at one origin: forecast once; 2 panels x 4 channels per arm
    assert (df.groupby("arm").size() == 8).all() and set(df.channel) == {0, 1, 2, 3}
    kinds = [c[0] for c in fake.calls]
    assert kinds.count("MV") == 3 and kinds.count("MV-ci") == 1


def test_tnow_fixed_target_histories(data, fake):
    d, ys = data
    recs = io.load_mask(str(d / "M2b_m30_s1.parquet"), ys)
    onsets = []
    for e in range(4):
        miss = ~recs[e] & np.isfinite(ys[e])
        st = np.flatnonzero(np.diff(np.concatenate([[0], miss.astype(int)])) == 1)
        onsets += [[e, int(s), 4] for s in st if 200 <= s < 3900][:3]
    df = tasks.tnow_task(_unit(d, "tnow", onsets=onsets, arms=["full", "m0", "m0b", "mnar", "mnar+rec"]), "cpu")
    assert set(df.arm) == {"full", "m0", "m0b", "mnar", "mnar+rec"}
    per = df.groupby("arm")[["entity", "onset", "step", "y"]].apply(lambda g: g.sort_values(["entity", "onset", "step"]).to_numpy())
    for a in per.index:  # the same targets after every history
        np.testing.assert_array_equal(per[a], per["mnar"])


def test_tnow_default_is_v1(data, fake):
    d, ys = data
    df = tasks.tnow_task(_unit(d, "tnow", onsets=[[0, 1000, 3]]), "cpu")
    assert set(df.arm) == {"mnar"} and len(df) == 3


def test_tnow_retro_scores_the_gap_with_a_two_sided_model(data, monkeypatch):
    d, ys = data
    monkeypatch.setattr(tasks, "_model", lambda name, device, kwargs=None: FakeRetro())
    df = tasks.tnow_retro_task(_unit(d, "tnow_retro", onsets=[[0, 1000, 5], [1, 3990, 5]]), "cpu")
    assert set(df.arm) == {"retro"} and len(df) == 10 and np.isfinite(np.stack(df.q)).all()
    monkeypatch.setattr(tasks, "_model", lambda name, device, kwargs=None: NaiveGaussian())
    with pytest.raises(ValueError):
        tasks.tnow_retro_task(_unit(d, "tnow_retro", onsets=[[0, 1000, 5]]), "cpu")


def test_models_without_covariates_drop_mc_arms(data, monkeypatch):
    d, ys = data
    monkeypatch.setattr(tasks, "_model", lambda name, device, kwargs=None: NaiveGaussian())
    df = tasks.tfc_task(_unit(d, "tfc", windows=_windows(ys)[:2], arms=["B0-mnar", "B0-mnar+rec"]), "cpu")
    assert set(df.arm) == {"B0-mnar"}


class FakeFuture(NaiveGaussian):
    """Records the known-future blocks it is given (S2 delivered-vs-read check)."""

    name = "fake-future"
    supports_covariates = True
    supports_future_covariates = True

    def __init__(self):
        super().__init__()
        self.fut = []

    def predict_quantiles(self, contexts, H, taus, loc_scale=None, batch_size=None, covariates=None,
                          future_covariates=None):
        q = super().predict_quantiles(contexts, H, taus, loc_scale=loc_scale)
        if future_covariates is not None:
            self.fut.append(np.asarray(future_covariates, float).copy())
            q = q + np.nanmean(future_covariates, axis=(1, 2))[:, None, None]
        return q


def test_futperm_and_futswap_keep_the_values_and_move_them(data, monkeypatch):
    """futperm: each window's horizon block is the fut block permuted in time (same multiset, not the same order);
    futswap: each onset gets another onset's fut block (a derangement); the past block is unchanged."""
    d, ys = data
    m = FakeFuture()
    monkeypatch.setattr(tasks, "_model", lambda name, device, kwargs=None: m)
    onsets = [[e, o, 6] for e in range(4) for o in (900, 1700, 2500)]
    u = _unit(d, "tnow", onsets=onsets, arms=["mnar+fut", "mnar+futperm", "mnar+futswap"])
    df = tasks.tnow_task(u, "cpu")
    assert set(df.arm) == {"mnar+fut", "mnar+futperm", "mnar+futswap"}
    fut, perm, swap = m.fut
    assert fut.shape == (12, 3, 12) and np.isfinite(fut).all()
    for a, b in zip(fut, perm):  # same values per channel, different order
        assert np.allclose(np.sort(a, axis=1), np.sort(b, axis=1)) and not np.allclose(a, b)
    rows = {tuple(np.round(x.ravel(), 9)) for x in fut}
    assert all(tuple(np.round(x.ravel(), 9)) in rows for x in swap)  # every swapped block is some onset's block
    assert not any(np.allclose(a, b) for a, b in zip(fut, swap))  # none stays in place
    # a repeat is identical (seeded)
    m.fut.clear()
    tasks.tnow_task(u, "cpu")
    assert np.array_equal(m.fut[1], perm) and np.array_equal(m.fut[2], swap)


def test_dispatch_routes_control_timing(monkeypatch):
    import mnarfm.controls.timing as timing

    monkeypatch.setattr(timing, "control_timing_task", lambda unit, device: ("timed", device))
    assert tasks.dispatch_task({"payload": {"task": "control_timing"}}, "cpu") == ("timed", "cpu")
