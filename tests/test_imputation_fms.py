"""Wrappers for the two imputation foundation models (TS-ICL, MoTM): CPU tests with the upstream model mocked.

Neither torch nor the upstream packages are needed: a numpy stand-in for ``torch`` and fake ``tsicl`` /
``src.modules.motm`` objects are injected, so these run in CI. The fakes mirror the one upstream behaviour each
check depends on (documented in the fake): TS-ICL's z-normalisation by a scaler looked up in ``tsicl.pipeline`` at
call time, and its padding of mixed-count batches; MoTM's use of observed (t, z) pairs only.
"""

import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

from mnarfm.models import motm as motm_mod
from mnarfm.models import tsicl as tsicl_mod
from mnarfm.models.base import Forecaster

TAUS = [0.1, 0.5, 0.9]


# ----------------------------------------------------------------------------- fake torch (numpy backed)
@pytest.fixture
def fake_torch(monkeypatch):
    t = types.ModuleType("torch")
    t.backends = SimpleNamespace(cudnn=SimpleNamespace(), cuda=SimpleNamespace(matmul=SimpleNamespace()))
    t.cuda = SimpleNamespace(is_available=lambda: False)
    t.float32 = np.float32
    t.device = lambda d: str(d)
    t.as_tensor = lambda a, dtype=None, device=None: np.asarray(a, dtype)
    t.linspace = lambda a, b, n: np.linspace(a, b, n, dtype=np.float32)
    monkeypatch.setitem(sys.modules, "torch", t)
    return t


def make_contexts(n=6, L=24, seed=0):
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal((n, L)).cumsum(axis=1) * 2 + 10).astype(np.float32)
    for i in range(n):  # different numbers of missing points per row
        x[i, rng.choice(L, size=i % 4 + 1, replace=False)] = np.nan
    return x


# ----------------------------------------------------------------------------- TS-ICL fakes
class FakeScaler:
    """tsicl.utils.scaler.CustomStandardScaler: observed mean, population std, zero std -> epsilon."""

    def __init__(self, dim=1, epsilon=1e-5):
        self.dim, self.epsilon = dim, epsilon

    def fit(self, X, mask=None):
        self.mean = np.nan_to_num(np.nanmean(X, axis=self.dim, keepdims=True), nan=0.0)
        scale = np.sqrt(np.nanmean((X - self.mean) ** 2, axis=self.dim, keepdims=True))
        self.std = np.where(scale == 0, self.epsilon, scale)

    def transform(self, X):
        return (X - self.mean) / self.std

    def inv_transform(self, X, mask=None):
        return X * self.std + self.mean


class FakeTSICL:
    """Stands in for tsicl.pipeline.TSICL. Forecast: last observed z + (tau - 0.5) + 0.01 h. Impute: linear
    interpolation of z over the observed steps + (tau - 0.5). Like upstream it refuses an empty series and, in a
    batch whose rows have different numbers of observed points, would pad (here: raises, so the test fails)."""

    max_context_length, max_target_length = 4096, 16
    calls: list = []

    def __init__(self, model_path=None, allow_auto_download=True):
        assert allow_auto_download is False
        self.model_path = model_path
        self.forecaster = SimpleNamespace(tf_icl=SimpleNamespace(start_quantile=0.01, end_quantile=0.99, nb_quantiles=99))

    def _z(self, inputs):
        x = np.asarray(inputs, np.float32)
        assert x.ndim == 2
        obs = ~np.isnan(x)
        if (obs.sum(1) == 0).any():
            raise ValueError("sample full of NaNs")
        assert len({int(n) for n in obs.sum(1)}) == 1, "mixed numbers of observed points in one batch (padding)"
        pl = sys.modules["tsicl.pipeline"]
        sc = pl.CustomStandardScaler(dim=1, epsilon=1e-5)  # looked up at call time, as pipeline.py:1363
        series = x[..., None]
        sc.fit(series)
        return x, obs, sc, sc.transform(series)[..., 0]

    def forecast(self, inputs, prediction_length, batch_size, quantile_levels, device, denormalize, squeeze_output):
        assert denormalize and squeeze_output is False
        FakeTSICL.calls.append(("forecast", np.array(inputs), prediction_length, list(quantile_levels)))
        x, obs, sc, z = self._z(inputs)
        last = np.array([z[i, np.flatnonzero(obs[i])[-1]] for i in range(len(x))])
        h = np.arange(prediction_length)
        taus = np.array(quantile_levels)
        qz = last[:, None, None] + (taus[None, None, :] - 0.5) + 0.01 * h[None, :, None]
        return None, (qz * sc.std + sc.mean).astype(np.float32)[:, None]

    def impute(self, inputs, batch_size, quantile_levels, device, denormalize, replace_by_gt, squeeze_output):
        assert denormalize and replace_by_gt is False and squeeze_output is False
        FakeTSICL.calls.append(("impute", np.array(inputs), None, list(quantile_levels)))
        x, obs, sc, z = self._z(inputs)
        t = np.arange(x.shape[1])
        zi = np.stack([np.interp(t, t[obs[i]], z[i, obs[i]]) for i in range(len(x))])
        taus = np.array(quantile_levels)
        qz = zi[:, :, None] + (taus[None, None, :] - 0.5)
        return None, (qz * sc.std + sc.mean).astype(np.float32)[:, None]


@pytest.fixture
def fake_tsicl(monkeypatch, fake_torch):
    pl = types.ModuleType("tsicl.pipeline")
    pl.TSICL, pl.CustomStandardScaler = FakeTSICL, FakeScaler
    about = types.ModuleType("tsicl.__about__")
    about.__version__ = "0.2.1-fake"
    pkg = types.ModuleType("tsicl")
    pkg.pipeline, pkg.__about__ = pl, about
    monkeypatch.setitem(sys.modules, "tsicl", pkg)
    monkeypatch.setitem(sys.modules, "tsicl.pipeline", pl)
    monkeypatch.setitem(sys.modules, "tsicl.__about__", about)
    FakeTSICL.calls = []
    return pl


@pytest.fixture
def tsicl(fake_tsicl, tmp_path):
    ckpt = tmp_path / "tsicl-v1.ckpt"
    ckpt.write_bytes(b"not a real checkpoint")
    return lambda **kw: tsicl_mod.TsIcl(device="cpu", model_path=str(ckpt), expected_sha256=None, **kw)


# ----------------------------------------------------------------------------- TS-ICL tests
def test_interface_and_levels(tsicl):
    m = tsicl()
    assert isinstance(m, Forecaster) and m.name == "ts-icl" and m.supports_loc_scale
    assert len(m.native_levels) == 99 and m.native_levels[0] == 0.01 and m.native_levels[-1] == 0.99
    assert m.missing_path != "undefined" and "observed" in m.missing_path
    d = m.describe()
    assert d["revision"] == tsicl_mod.HF_REVISION and d["sha256"] == tsicl_mod.CKPT_SHA256
    assert d["tsicl_version"] == "0.2.1-fake" and d["max_context_length"] == 4096


@pytest.mark.parametrize("mode", ["forecast", "impute"])
def test_causal_shape_dtype_and_taus_order(tsicl, mode):
    x = make_contexts()
    m = tsicl(causal_mode=mode)
    q = m.predict_quantiles(x, 5, TAUS)
    assert q.shape == (6, 5, 3) and q.dtype == np.float32 and np.isfinite(q).all()
    assert (np.diff(q, axis=-1) > 0).all()  # fake is monotone in tau
    rev = m.predict_quantiles(x, 5, TAUS[::-1])
    np.testing.assert_array_equal(rev, q[..., ::-1])
    assert FakeTSICL.calls[-1][3] == [0.9, 0.5, 0.1]  # upstream indexes in the requested order


def test_forecast_mode_passes_nan_context_and_horizon(tsicl):
    x = make_contexts()
    tsicl().predict_quantiles(x, 5, TAUS)
    kinds = {c[0] for c in FakeTSICL.calls}
    assert kinds == {"forecast"}
    sent = np.concatenate([c[1] for c in FakeTSICL.calls])
    assert sent.shape[1] == x.shape[1] and {c[2] for c in FakeTSICL.calls} == {5}
    assert np.isnan(sent).sum() == np.isnan(x).sum()  # NaN positions are passed through, nothing filled
    # forecast = formula on the observed points only
    q = tsicl().predict_quantiles(x, 5, [0.5])
    for i in range(len(x)):
        obs = x[i][~np.isnan(x[i])]
        z_last = (obs[-1] - obs.mean()) / obs.std()
        expect = (z_last + 0.01 * np.arange(5)) * obs.std() + obs.mean()
        np.testing.assert_allclose(q[i, :, 0], expect, rtol=1e-4)


def test_impute_mode_queries_trailing_block(tsicl):
    x, H = make_contexts(), 7
    m = tsicl(causal_mode="impute")
    q = m.predict_quantiles(x, H, TAUS)
    kind, window = FakeTSICL.calls[0][:2]
    assert kind == "impute"
    L = x.shape[1]
    sent = np.concatenate([c[1] for c in FakeTSICL.calls])
    assert sent.shape[1] == L + H and np.isnan(sent[:, L:]).all()  # timestamps L..L+H-1 are the missing block
    assert q.shape == (6, H, 3)
    # the imputer fake holds the last observed z over the block: the same number whatever the step
    np.testing.assert_allclose(q[:, 0], q[:, -1], rtol=1e-6)
    with pytest.raises(ValueError, match="L \\+ H"):
        m.predict_quantiles(np.zeros((1, 4090), np.float32), 10, TAUS)


def test_batch_independence_and_grouping(tsicl):
    x = make_contexts(n=9)
    m = tsicl()
    full = m.predict_quantiles(x, 4, TAUS)  # FakeTSICL raises if a batch mixes observed counts
    for bs in (1, 2, 5):
        np.testing.assert_array_equal(m.predict_quantiles(x, 4, TAUS, batch_size=bs), full)
    alone = np.stack([m.predict_quantiles(x[i : i + 1], 4, TAUS)[0] for i in range(len(x))])
    np.testing.assert_array_equal(alone, full)
    assert len({len(c[1]) for c in FakeTSICL.calls}) > 1  # the rows were actually split into groups
    # every call carried a single number of observed points
    for _, b, *_ in FakeTSICL.calls:
        assert len({int((~np.isnan(r)).sum()) for r in b}) == 1


def test_all_missing_row_is_nan_not_an_error(tsicl):
    x = make_contexts()
    x[2] = np.nan
    q = tsicl().predict_quantiles(x, 3, TAUS)
    assert np.isnan(q[2]).all() and np.isfinite(np.delete(q, 2, axis=0)).all()
    w = tsicl().impute_quantiles(x, TAUS)
    assert np.isnan(w[2]).all() and np.isfinite(np.delete(w, 2, axis=0)).all()


def test_levels_outside_native_grid_rejected(tsicl):
    m = tsicl()
    with pytest.raises(ValueError, match="native grid"):
        m.predict_quantiles(make_contexts(), 3, [0.105])
    with pytest.raises(ValueError, match="native grid"):
        m.impute_quantiles(make_contexts(), [0.0])


def test_deterministic(tsicl):
    x = make_contexts()
    a, b = tsicl().predict_quantiles(x, 6, TAUS), tsicl().predict_quantiles(x, 6, TAUS)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(tsicl().impute_quantiles(x, TAUS), tsicl().impute_quantiles(x, TAUS))


def test_oracle_identity_and_replacement(tsicl, fake_tsicl):
    x = make_contexts()
    m = tsicl()
    plain = m.predict_quantiles(x, 5, TAUS)
    ident = m.predict_quantiles(x, 5, TAUS, loc_scale=m.own_loc_scale(x))
    np.testing.assert_allclose(ident, plain, rtol=1e-5)  # S0 identity test (fp32 tolerance)
    ls = np.stack([np.full(len(x), 100.0), np.full(len(x), 4.0)], axis=1)
    q = m.predict_quantiles(x, 5, [0.5], loc_scale=ls)
    for i in range(len(x)):  # fake: forecast = last observed value + 0.01 h * scale when the scaler is replaced
        last = x[i][~np.isnan(x[i])][-1]
        np.testing.assert_allclose(q[i, :, 0], last + 0.01 * np.arange(5) * 4.0, rtol=1e-4)
    assert fake_tsicl.CustomStandardScaler is FakeScaler  # hook is removed afterwards
    with pytest.raises(ValueError, match="one \\(loc, scale\\) row"):
        m.predict_quantiles(x, 5, TAUS, loc_scale=ls[:3])
    with pytest.raises(NotImplementedError):  # roll-out refits the scaler: not hooked
        m.predict_quantiles(x, FakeTSICL.max_target_length + 1, TAUS, loc_scale=ls)
    assert m.predict_quantiles(x, FakeTSICL.max_target_length + 1, TAUS).shape[1] == 17  # but runs without it


def test_own_loc_scale_uses_trailing_max_context(tsicl):
    m = tsicl()
    m.max_context_length = 10
    x = np.concatenate([np.full((1, 20), 1000.0), np.arange(10, dtype=float)[None]], axis=1)
    np.testing.assert_allclose(m.own_loc_scale(x)[0, 0], 4.5)


def test_impute_quantiles_two_sided_and_echo(tsicl):
    w = make_contexts(L=30)
    m = tsicl()
    q = m.impute_quantiles(w, TAUS)
    assert q.shape == (6, 30, 3) and q.dtype == np.float32 and np.isfinite(q).all()
    obs = ~np.isnan(w)
    np.testing.assert_array_equal(q[obs], np.repeat(w[obs][:, None], 3, axis=1))  # echoed at recorded steps
    raw = m.impute_quantiles(w, [0.5], echo_observed=False)
    np.testing.assert_allclose(raw[obs][:, 0], w[obs], rtol=1e-4)  # fake imputer reproduces observed steps anyway
    assert (FakeTSICL.calls[-1][0] == "impute")
    with pytest.raises(ValueError, match="at most 4096"):
        m.impute_quantiles(np.zeros((1, 5000), np.float32), TAUS)


def test_inf_rejected(tsicl):
    x = make_contexts()
    x[0, 0] = np.inf
    with pytest.raises(ValueError, match="inf"):
        tsicl().predict_quantiles(x, 3, TAUS)


def test_checkpoint_is_pinned_and_verified(fake_tsicl, tmp_path, monkeypatch):
    f = tmp_path / "c.ckpt"
    f.write_bytes(b"abc")
    with pytest.raises(RuntimeError, match="sha256"):
        tsicl_mod.TsIcl(device="cpu", model_path=str(f))  # default pin does not match this file
    import hashlib

    ok = tsicl_mod.TsIcl(device="cpu", model_path=str(f), expected_sha256=hashlib.sha256(b"abc").hexdigest())
    assert ok.model.model_path == str(f)
    seen = {}
    hub = types.ModuleType("huggingface_hub")
    hub.hf_hub_download = lambda **kw: seen.update(kw) or str(f)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    tsicl_mod.TsIcl(device="cpu", expected_sha256=None)
    assert seen == {"repo_id": "taharnbl/TS-ICL", "filename": "tsicl-v1.ckpt", "revision": tsicl_mod.HF_REVISION}
    with pytest.raises(ValueError):
        tsicl_mod.TsIcl(device="cpu", causal_mode="nope")


def test_group_rows_by_count():
    x = np.array([[1, np.nan, 2], [np.nan, np.nan, np.nan], [1, 2, 3], [np.nan, 5, 6]], np.float32)
    groups = tsicl_mod.group_rows_by_count(x)
    assert [g.tolist() for g in groups] == [[0, 3], [2]]  # counts 2 then 3; the empty row is left out


# ----------------------------------------------------------------------------- MoTM fakes
class FakeUpstreamMoTM:
    """src.modules.motm.MoTM: y_hat(t) = mean(z_context) + 0.5 (t - 0.5), so the query timestamps matter."""

    instances: list = []

    def __init__(self, **kw):
        self.kw, self.calls, self.lambdas = kw, [], []
        FakeUpstreamMoTM.instances.append(self)

    def set_regressor(self, lambda_ridge, share_ridge_weights, lambda_ridge_cov=None):
        assert isinstance(lambda_ridge, float) and share_ridge_weights is False
        self.lambdas.append(lambda_ridge)

    def __call__(self, inputs, predict_on_context=False):
        assert predict_on_context is False
        c, s, t = (np.asarray(inputs[k]) for k in ("coords_c", "series_c", "coords_t"))
        assert not np.isnan(s).any() and not np.isnan(c).any()  # missing points never reach the model
        assert c.shape == s.shape and c.ndim == 3 and t.shape[0] == s.shape[0]
        self.calls.append({k: np.array(v) for k, v in inputs.items()})
        return {"yhat_t": s.mean(axis=1, keepdims=True) + 0.5 * (t - 0.5)}


@pytest.fixture
def fake_motm(monkeypatch, fake_torch, tmp_path):
    FakeUpstreamMoTM.instances = []
    up = SimpleNamespace(MoTM=FakeUpstreamMoTM, inner_loop=object(), instantiate=None, OmegaConf=None)
    monkeypatch.setattr(motm_mod.MoTM, "_import_upstream", staticmethod(lambda p: up))
    monkeypatch.setattr(motm_mod.MoTM, "_load_one", lambda self, up_, d: {
        "inr": f"inr:{d.name}", "inner_steps": 3, "inner_lr": 0.01, "loss_type": "mse", "depth": 4})

    def build(**kw):
        kw.setdefault("checkpoint_dirs", [tmp_path / f"model_{k}" for k in (1, 2, 3)])
        return motm_mod.MoTM(device="cpu", **kw)

    return build


def expected_motm(row, query, T, loc=None, scale=None):
    """Fake model's output in data space for one window row (NaN = unobserved)."""
    grid = np.linspace(0, 1, T, dtype=np.float32)
    obs = ~np.isnan(row)
    loc = np.nanmean(row.astype(float)) if loc is None else loc
    scale = np.sqrt(np.nanmean((row.astype(float) - loc) ** 2)) + 1e-7 if scale is None else scale
    z = (row[obs].astype(float) - loc) / scale
    return (z.mean() + 0.5 * (grid[query] - 0.5)) * scale + loc


# ----------------------------------------------------------------------------- MoTM tests
def test_motm_interface_and_flags(fake_motm):
    m = fake_motm()
    assert isinstance(m, Forecaster) and m.name == "motm" and m.native_levels == (0.5,)
    assert "observed" in m.missing_path and m.supports_loc_scale
    d = m.describe()
    assert d["upstream_commit"] == motm_mod.UPSTREAM_COMMIT and d["distribution"].startswith("none")
    up = FakeUpstreamMoTM.instances[0].kw
    assert up["inr_last_layers"] == 2 and up["agg_func"] == "ridge" and up["share_ridge_weights"] is False
    assert up["dict_params"]["apply_asinh"] == [False] * 3 and len(up["list_inr"]) == 3
    assert fake_motm(inr_last_layers=9).inr_last_layers == 4  # capped at the INR depth (infer_motm.py:154-156)


def test_motm_is_point_only(fake_motm):
    m = fake_motm()
    x = make_contexts()
    for bad in ([0.1, 0.5, 0.9], [0.1], [0.5, 0.9]):
        with pytest.raises(NotImplementedError):
            m.predict_quantiles(x, 4, bad)
        with pytest.raises(NotImplementedError):
            m.impute_quantiles(x, bad)
    q = m.predict_quantiles(x, 4, [0.5])
    assert q.shape == (6, 4, 1) and q.dtype == np.float32 and np.isfinite(q).all()


def test_motm_causal_query_timestamps_and_values(fake_motm):
    x, H = make_contexts(n=3), 5
    L = x.shape[1]
    m = fake_motm()
    q = m.predict_quantiles(x, H, [0.5], batch_size=1)
    grid = np.linspace(0, 1, L + H, dtype=np.float32)  # window of L + H points: timestamps i / (L + H - 1)
    calls = FakeUpstreamMoTM.instances[0].calls
    assert len(calls) == 3
    seen = {}
    for call in calls:
        np.testing.assert_allclose(call["coords_t"][0, :, 0], grid[L:])  # query = L..L+H-1
        n = call["coords_c"].shape[1]
        seen[n] = call
    for row in x:
        obs = np.flatnonzero(~np.isnan(row))
        call = seen[len(obs)]
        np.testing.assert_allclose(call["coords_c"][0, :, 0], grid[obs])  # observed timestamps only, all < L
        loc, scale = np.nanmean(row), np.sqrt(np.nanmean((row - np.nanmean(row)) ** 2)) + 1e-7
        np.testing.assert_allclose(call["series_c"][0, :, 0], (row[obs] - loc) / scale, rtol=1e-4, atol=1e-5)
    for i, row in enumerate(x):
        np.testing.assert_allclose(q[i, :, 0], expected_motm(row, np.arange(L, L + H), L + H), rtol=1e-4)


def test_motm_batch_independence_and_grouping(fake_motm):
    x = make_contexts(n=9)
    m = fake_motm()
    full = m.predict_quantiles(x, 4, [0.5])
    for bs in (1, 2, 4):
        np.testing.assert_array_equal(m.predict_quantiles(x, 4, [0.5], batch_size=bs), full)
    alone = np.stack([m.predict_quantiles(x[i : i + 1], 4, [0.5])[0] for i in range(len(x))])
    np.testing.assert_array_equal(alone, full)
    for inst in FakeUpstreamMoTM.instances:
        for c in inst.calls:  # no padding: a batch is rectangular because every row has the same count
            assert c["series_c"].shape[1] == c["coords_c"].shape[1]


def test_motm_flat_and_empty_windows(fake_motm):
    x = make_contexts()
    x[0] = 5.0  # flat: upstream drops it; here the constant comes back and the model is not called
    x[1, :3] = np.nan
    x[1, 3:] = 7.0
    x[2] = np.nan
    m = fake_motm()
    q = m.predict_quantiles(x, 4, [0.5])
    np.testing.assert_array_equal(q[0], 5.0)
    np.testing.assert_array_equal(q[1], 7.0)
    assert np.isnan(q[2]).all() and np.isfinite(q[3:]).all()
    assert sum(len(c["series_c"]) for c in FakeUpstreamMoTM.instances[0].calls) == len(x) - 3


def test_motm_ridge_strength_follows_pattern(fake_motm):
    m = fake_motm()
    inst = FakeUpstreamMoTM.instances[0]
    x = make_contexts()
    m.predict_quantiles(x, 3, [0.5])
    assert inst.lambdas[-1] == 2.0  # trailing block -> "blocks" setting of infer_benchmark.sh
    m.impute_quantiles(x, [0.5])
    assert inst.lambdas[-1] == 1.0
    m.impute_quantiles(x, [0.5], pattern="block")
    assert inst.lambdas[-1] == 2.0
    with pytest.raises(ValueError):
        m.impute_quantiles(x, [0.5], pattern="other")
    assert fake_motm(lambda_ridge_block=5, lambda_ridge_pointwise=0.25).lam == {"pointwise": 0.25, "block": 5.0}


def test_motm_impute_two_sided(fake_motm):
    w = make_contexts(L=30)
    m = fake_motm()
    q = m.impute_quantiles(w, [0.5])
    assert q.shape == (6, 30, 1) and q.dtype == np.float32 and np.isfinite(q).all()
    obs = ~np.isnan(w)
    np.testing.assert_array_equal(q[..., 0][obs], w[obs])  # echoed
    raw = m.impute_quantiles(w, [0.5], echo_observed=False)
    for i in range(len(w)):
        np.testing.assert_allclose(raw[i, :, 0], expected_motm(w[i], np.arange(30), 30), rtol=1e-4)
    grid = np.linspace(0, 1, 30, dtype=np.float32)
    for inst in FakeUpstreamMoTM.instances:
        for c in inst.calls:
            np.testing.assert_allclose(c["coords_t"][0, :, 0], grid)  # whole window is queried


def test_motm_oracle_identity_and_replacement(fake_motm):
    x = make_contexts()
    m = fake_motm()
    plain = m.predict_quantiles(x, 4, [0.5])
    ident = m.predict_quantiles(x, 4, [0.5], loc_scale=m.own_loc_scale(x))
    np.testing.assert_array_equal(ident, plain)  # exact: same code path
    ls = np.stack([np.full(len(x), 50.0), np.full(len(x), 3.0)], axis=1)
    q = m.predict_quantiles(x, 4, [0.5], loc_scale=ls)
    L, H = x.shape[1], 4
    for i, row in enumerate(x):
        np.testing.assert_allclose(q[i, :, 0], expected_motm(row, np.arange(L, L + H), L + H, 50.0, 3.0), rtol=1e-4)
    with pytest.raises(ValueError, match="one \\(loc, scale\\) row"):
        m.predict_quantiles(x, 4, [0.5], loc_scale=ls[:2])
    base = Forecaster().own_loc_scale(x)  # base estimator differs only by upstream's +1e-7 on the std
    np.testing.assert_allclose(m.own_loc_scale(x)[:, 0], base[:, 0], rtol=1e-6)
    np.testing.assert_allclose(m.own_loc_scale(x)[:, 1], base[:, 1] + 1e-7, rtol=1e-6)


def test_motm_deterministic_and_inf(fake_motm):
    x = make_contexts()
    m = fake_motm()
    np.testing.assert_array_equal(m.predict_quantiles(x, 5, [0.5]), fake_motm().predict_quantiles(x, 5, [0.5]))
    x[0, 0] = -np.inf
    with pytest.raises(ValueError, match="inf"):
        m.predict_quantiles(x, 5, [0.5])


def test_motm_missing_weights_message(fake_torch, monkeypatch):
    monkeypatch.delenv("MNARFM_MOTM_DIRS", raising=False)
    with pytest.raises(FileNotFoundError, match="not public"):
        motm_mod.MoTM(device="cpu")
    with pytest.raises(FileNotFoundError, match="TSFM_Imputation clone"):
        motm_mod.MoTM._import_upstream("/nonexistent/path")
