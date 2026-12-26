"""MC (past-only covariates) and MV (joint panel) input modes of the wrappers, CPU tests with the upstream mocked.

Models: Chronos-2 (MC + MV), TS-ICL (MC through the model's own covariate forecast, MV = channel independent),
Moirai 2.0 (MC + MV), t0 (MC through HISTORICAL rows + MV), TimesFM 2.5 and Chronos-Bolt (neither; they raise).

Neither torch nor any upstream package is needed. A numpy-backed ``torch`` and one fake upstream pipeline per model are
injected. Each fake reproduces only the upstream behaviour a check depends on, named in its docstring, and gives every
row an output that depends on the *other rows of its own group* (``COUPLING``), so a wrong group, a wrong channel
order or a leak between windows changes the numbers. Facts about the real upstream code are in the wrapper module
docstrings, each with its source line; the fakes here do not prove them, the GPU smoke checks do.
"""

import contextlib
import copy
import dataclasses
import enum
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

from mnarfm.models import chronos2 as chronos2_mod
from mnarfm.models import moirai as moirai_mod
from mnarfm.models import t0 as t0_mod
from mnarfm.models import timesfm as timesfm_mod
from mnarfm.models import tsicl as tsicl_mod
from mnarfm.models.base import Forecaster

TAUS = [0.1, 0.5, 0.9]
COUPLING = 0.5
FUT = 0.25  # the fakes add FUT * (mean of the known-future covariate values of the window) to every median
H = 6
L = 32


# ----------------------------------------------------------------------------------------------------- helpers
def last_obs(row):
    ok = np.flatnonzero(~np.isnan(row))
    return float(row[ok[-1]]) if ok.size else 0.0


def make_panels(n=5, c=3, length=L, seed=0, nan_share=0.2):
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal((n, c, length)).cumsum(axis=2) * 2 + 10).astype(np.float32)
    x[rng.random(x.shape) < nan_share] = np.nan
    x[:, :, -1] = rng.uniform(5, 15, size=(n, c)).astype(np.float32)  # the last step is always recorded
    return x


def assert_same(a, b):
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


class FT:
    """Tensor stand-in for the returned values: indexing, ``.float().cpu().numpy()`` and ``.detach()``."""

    def __init__(self, a):
        self.a = np.asarray(a)

    def __getitem__(self, i):
        return FT(self.a[i])

    def float(self):
        return self

    def cpu(self):
        return self

    def detach(self):
        return self

    def numpy(self):
        return self.a

    @property
    def shape(self):
        return self.a.shape


@pytest.fixture
def fake_torch(monkeypatch):
    t = types.ModuleType("torch")
    t.backends = SimpleNamespace(cudnn=SimpleNamespace(), cuda=SimpleNamespace(matmul=SimpleNamespace()))
    t.cuda = SimpleNamespace(is_available=lambda: False)
    t.float32, t.bool = np.float32, np.bool_
    t.device = lambda d: str(d)
    t.as_tensor = lambda a, dtype=None, device=None: np.asarray(a, dtype)
    t.zeros = lambda shape, dtype=None, device=None: np.zeros(shape, dtype)
    t.no_grad = contextlib.nullcontext
    monkeypatch.setitem(sys.modules, "torch", t)
    return t


# ============================================================================================ Chronos-2 / Bolt
class FakeChronosPipe:
    """Stands in for ``Chronos2Pipeline``. A 3-d array is N groups of V target rows; a list of dicts is one group per
    dict (target + past covariates). Every row's median is ``last_obs(row) + COUPLING * mean(last_obs of the OTHER
    rows of its group)``, so groups mix channels and nothing else. Output per group: (n_target_rows, H, K)."""

    quantiles = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    calls: list = []

    @classmethod
    def from_pretrained(cls, model_id, device_map=None, torch_dtype=None):
        return cls()

    def _group(self, rows, n_targets, prediction_length, levels, fut_shift=0.0):
        lo = np.array([last_obs(r) for r in rows])
        out = np.zeros((n_targets, prediction_length, len(levels)), np.float32)
        for v in range(n_targets):
            others = np.delete(lo, v)
            base = lo[v] + (COUPLING * others.mean() if others.size else 0.0) + fut_shift
            out[v] = base + (np.array(levels)[None, :] - 0.5) + 0.01 * np.arange(prediction_length)[:, None]
        return FT(out)

    def predict_quantiles(self, inputs, prediction_length, quantile_levels, batch_size):
        type(self).calls.append(dict(inputs=copy.deepcopy(inputs), prediction_length=prediction_length,
                                     quantile_levels=list(quantile_levels), batch_size=batch_size))
        out = []
        if isinstance(inputs, np.ndarray):
            assert inputs.ndim == 3 and inputs.dtype == np.float32
            for w in inputs:
                out.append(self._group(list(w), len(w), prediction_length, quantile_levels))
        else:
            for d in inputs:
                assert set(d) <= {"target", "past_covariates", "future_covariates"}
                rows = [np.asarray(d["target"])] + [np.asarray(v) for _, v in sorted(d.get("past_covariates", {}).items())]
                fut = d.get("future_covariates", {})
                assert set(fut) <= set(d.get("past_covariates", {}))  # pipeline.py:500-502
                assert all(np.asarray(v).shape == (prediction_length,) for v in fut.values())
                shift = FUT * float(np.nanmean(np.stack([np.asarray(v) for _, v in sorted(fut.items())]))) if fut else 0.0
                out.append(self._group(rows, 1, prediction_length, quantile_levels, shift))
        return out, None


class FakeBoltPipe:
    quantiles = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    calls: list = []

    @classmethod
    def from_pretrained(cls, model_id, device_map=None, torch_dtype=None):
        return cls()

    def predict_quantiles(self, x, prediction_length, quantile_levels):
        type(self).calls.append(dict(inputs=np.array(x), prediction_length=prediction_length))
        lo = np.array([last_obs(r) for r in x])
        q = (lo[:, None, None] + (np.array(quantile_levels)[None, None, :] - 0.5)
             + 0.01 * np.arange(prediction_length)[None, :, None])
        return FT(q.astype(np.float32)), None


@pytest.fixture
def chronos(fake_torch, monkeypatch):
    mod = types.ModuleType("chronos")
    mod.BaseChronosPipeline = FakeChronosPipe
    monkeypatch.setitem(sys.modules, "chronos", mod)
    FakeChronosPipe.calls = []
    return lambda **kw: chronos2_mod.Chronos2(device="cpu", **kw)


@pytest.fixture
def bolt(fake_torch, monkeypatch):
    mod = types.ModuleType("chronos")
    mod.BaseChronosPipeline = FakeBoltPipe
    monkeypatch.setitem(sys.modules, "chronos", mod)
    FakeBoltPipe.calls = []
    return lambda **kw: chronos2_mod.ChronosBolt(device="cpu", **kw)


def expected_u(x, taus=TAUS):
    """The fake's univariate answer: last recorded value + (tau - 0.5) + 0.01 h."""
    lo = np.array([last_obs(r) for r in x])
    t = np.array(taus)
    return (lo[:, None, None] + (t[None, None, :] - 0.5) + 0.01 * np.arange(H)[None, :, None]).astype(np.float32)


def test_chronos2_flags(chronos):
    m = chronos()
    assert m.supports_covariates and m.supports_multivariate


def test_chronos2_u_path_unchanged(chronos):
    x = make_panels(5, 1)[:, 0]
    m = chronos(batch_size=2)
    q = m.predict_quantiles(x, H, TAUS)
    calls = FakeChronosPipe.calls
    assert [c["inputs"].shape for c in calls] == [(2, 1, L), (2, 1, L), (1, 1, L)]  # (B, 1, L) chunks of batch_size
    assert all(c["batch_size"] == 2 and c["prediction_length"] == H for c in calls)
    assert all(c["quantile_levels"] == list(m.native_levels) for c in calls)
    assert_same(np.concatenate([c["inputs"][:, 0] for c in calls]), x)  # NaN kept, float32, same order
    assert q.shape == (5, H, 3) and q.dtype == np.float32
    np.testing.assert_allclose(q, expected_u(x), rtol=0, atol=1e-6)
    # an explicit covariates=None / covariates with zero channels is the same U call
    n_before = len(calls)
    q2 = m.predict_quantiles(x, H, TAUS, covariates=None)
    q3 = m.predict_quantiles(x, H, TAUS, covariates=np.zeros((5, 0, L)))
    assert_same(q, q2)
    assert_same(q, q3)
    assert all(c["inputs"].ndim == 3 and c["inputs"].shape[1] == 1 for c in FakeChronosPipe.calls[n_before:])


def test_chronos2_mc_passes_past_only_covariates_aligned_and_nan_kept(chronos):
    panels = make_panels(5, 3)
    x, cov = panels[:, 0], panels[:, 1:]  # target = channel 0, covariates = the other two
    m = chronos(batch_size=8)  # rows per chunk = 8 -> 8 // 3 = 2 windows per chunk
    q = m.predict_quantiles(x, H, TAUS, covariates=cov)
    calls = FakeChronosPipe.calls
    assert [len(c["inputs"]) for c in calls] == [2, 2, 1]
    assert all(c["batch_size"] == 6 for c in calls)  # upstream's batch_size counts rows: 2 windows x (1 + 2)
    dicts = [d for c in calls for d in c["inputs"]]
    for j, d in enumerate(dicts):
        assert set(d) == {"target", "past_covariates"}  # past-only: no future_covariates key
        assert_same(d["target"], x[j])
        names = sorted(d["past_covariates"])
        assert len(names) == 2
        for k, name in enumerate(names):  # aligned with the window, same step grid, NaN preserved
            assert d["past_covariates"][name].shape == (L,)
            assert_same(d["past_covariates"][name], cov[j, k])
    assert q.shape == (5, H, 3)
    for j in range(5):  # the target's forecast depends on its own covariates only
        lo = last_obs(x[j]) + COUPLING * np.mean([last_obs(cov[j, 0]), last_obs(cov[j, 1])])
        np.testing.assert_allclose(q[j, :, 1], lo + 0.01 * np.arange(H), atol=1e-5)


def test_chronos2_mc_windows_do_not_interact(chronos):
    panels = make_panels(6, 3, seed=2)
    x, cov = panels[:, 0], panels[:, 1:]
    m = chronos()
    together = m.predict_quantiles(x, H, TAUS, covariates=cov)
    for j in range(6):
        alone = m.predict_quantiles(x[j : j + 1], H, TAUS, covariates=cov[j : j + 1])
        assert_same(together[j : j + 1], alone)
    for bs in (3, 7, 100):
        assert_same(together, m.predict_quantiles(x, H, TAUS, covariates=cov, batch_size=bs))


def test_chronos2_mc_rejects_loc_scale_and_bad_shapes(chronos):
    panels = make_panels(3, 3)
    m = chronos()
    with pytest.raises(NotImplementedError):
        m.predict_quantiles(panels[:, 0], H, TAUS, loc_scale=np.ones((3, 2)), covariates=panels[:, 1:])
    with pytest.raises(ValueError):
        m.predict_quantiles(panels[:, 0], H, TAUS, covariates=panels[:, 1:, :-1])  # misaligned in time
    with pytest.raises(ValueError):
        m.predict_quantiles(panels[:, 0], H, TAUS, covariates=panels[:2, 1:])  # misaligned in windows


def test_chronos2_mv_joint_shape_order_and_coupling(chronos):
    panels = make_panels(4, 3)
    m = chronos(batch_size=7)  # rows per chunk 7 -> 7 // 3 = 2 windows per chunk
    q = m.predict_quantiles_mv(panels, H, TAUS)
    assert q.shape == (4, 3, H, 3) and q.dtype == np.float32
    calls = FakeChronosPipe.calls
    assert [c["inputs"].shape for c in calls] == [(2, 3, L), (2, 3, L)]  # (windows, C, L): one group per window
    assert_same(np.concatenate([c["inputs"] for c in calls]), panels)
    for j in range(4):
        lo = np.array([last_obs(panels[j, v]) for v in range(3)])
        for v in range(3):  # channel order preserved
            want = lo[v] + COUPLING * np.delete(lo, v).mean()
            np.testing.assert_allclose(q[j, v, :, 1], want + 0.01 * np.arange(H), atol=1e-5)
    for bs in (1, 3, 100):  # no dependence on how windows are chunked
        assert_same(q, m.predict_quantiles_mv(panels, H, TAUS, batch_size=bs))


def test_chronos2_mv_independent_equals_base_reference(chronos):
    panels = make_panels(4, 3)
    m = chronos()
    ci = m.predict_quantiles_mv(panels, H, TAUS, joint=False)
    ref = Forecaster.predict_quantiles_mv(m, panels, H, TAUS)  # the base channel-independent version
    assert_same(ci, ref)
    assert_same(ci[:, 1], m.predict_quantiles(panels[:, 1], H, TAUS))
    assert not np.array_equal(ci, m.predict_quantiles_mv(panels, H, TAUS, joint=True))  # joint is a different thing
    with pytest.raises(ValueError):
        m.predict_quantiles_mv(panels[:, 0], H, TAUS)


def test_bolt_has_neither_mode_and_u_path_unchanged(bolt):
    m = bolt(batch_size=3)
    assert not m.supports_covariates and not m.supports_multivariate
    x = make_panels(5, 1)[:, 0]
    q = m.predict_quantiles(x, H, TAUS)
    assert [c["inputs"].shape for c in FakeBoltPipe.calls] == [(3, L), (2, L)]  # (B, L) tensors, as before
    np.testing.assert_allclose(q, expected_u(x), atol=1e-6)
    with pytest.raises(ValueError):
        m.predict_quantiles(x, H, TAUS, covariates=make_panels(5, 2))
    panels = make_panels(3, 2)
    assert_same(m.predict_quantiles_mv(panels, H, TAUS), Forecaster.predict_quantiles_mv(m, panels, H, TAUS))


# ===================================================================================================== TS-ICL
class FakeTSICL:
    """Stands in for ``tsicl.pipeline.TSICL.forecast``. Upstream facts reproduced: covariates reach the network only
    with ``allow_covar_forecast=True`` (else dropped); a batch with a NaN in any covariate shares one covariate mask
    (perceiver.py:561 sums over the batch), so the fake refuses it unless the batch has one window; rows of a batch
    must have equal numbers of recorded target points (otherwise upstream pads); an all-NaN series is refused."""

    max_context_length, max_target_length = 4096, 16
    calls: list = []

    def __init__(self, model_path=None, allow_auto_download=True):
        assert allow_auto_download is False
        self.forecaster = SimpleNamespace(tf_icl=SimpleNamespace(start_quantile=0.01, end_quantile=0.99,
                                                                 nb_quantiles=99))

    def forecast(self, inputs, prediction_length, batch_size, quantile_levels, device, denormalize, squeeze_output,
                 **kwargs):
        FakeTSICL.calls.append(dict(inputs=np.array(inputs), prediction_length=prediction_length,
                                    batch_size=batch_size, quantile_levels=list(quantile_levels),
                                    denormalize=denormalize, squeeze_output=squeeze_output,
                                    kwargs={k: (np.array(v) if k == "covars" else v) for k, v in kwargs.items()}))
        x = np.asarray(inputs, np.float32)
        assert x.ndim == 2 and denormalize and squeeze_output is False
        n_obs = (~np.isnan(x)).sum(1)
        assert (n_obs > 0).all(), "sample full of NaNs"
        assert len(set(n_obs.tolist())) == 1, "mixed numbers of recorded points in one batch (padding)"
        extra = 0.0
        covars = kwargs.get("covars")
        if covars is not None and kwargs.get("allow_covar_forecast", False):
            cov = np.asarray(covars, np.float32)  # (B, C, L, 1)
            assert cov.ndim == 4 and cov.shape[0] == len(x) and cov.shape[2] == x.shape[1] and cov.shape[3] == 1
            if np.isnan(cov).any():
                assert len(x) == 1, "batch-shared covariate mask: a window with NaN covariates must be alone"
            extra = np.array([COUPLING * np.mean([last_obs(cov[r, k, :, 0]) for k in range(cov.shape[1])])
                              for r in range(len(x))])
            assert not np.isnan(extra).any()
        last = np.array([last_obs(r) for r in x])
        t = np.array(quantile_levels)
        q = (last + extra)[:, None, None] + (t[None, None, :] - 0.5) + 0.01 * np.arange(prediction_length)[None, :, None]
        return None, q.astype(np.float32)[:, None]


@pytest.fixture
def tsicl(fake_torch, monkeypatch):
    pl = types.ModuleType("tsicl.pipeline")
    pl.TSICL, pl.CustomStandardScaler = FakeTSICL, object
    about = types.ModuleType("tsicl.__about__")
    about.__version__ = "fake"
    pkg = types.ModuleType("tsicl")
    pkg.pipeline, pkg.__about__ = pl, about
    for name, mod in (("tsicl", pkg), ("tsicl.pipeline", pl), ("tsicl.__about__", about)):
        monkeypatch.setitem(sys.modules, name, mod)
    FakeTSICL.calls = []
    return lambda **kw: tsicl_mod.TsIcl(device="cpu", model_path="unused.ckpt", expected_sha256=None, **kw)


def test_tsicl_flags(tsicl):
    m = tsicl()
    assert m.supports_covariates and not m.supports_multivariate  # MV is channel-independent upstream


def test_tsicl_u_path_unchanged(tsicl):
    x = make_panels(4, 1, nan_share=0.0)[:, 0]
    x[1, 3] = np.nan  # recorded points per row: 32, 31, 31, 30 -> rows with different counts are never batched
    x[2, 3] = np.nan
    x[3, 3:5] = np.nan
    m = tsicl(batch_size=2)
    q = m.predict_quantiles(x, H, TAUS)
    calls = FakeTSICL.calls
    assert sorted(len(c["inputs"]) for c in calls) == [1, 1, 2]  # rows 1 and 2 share a count, 0 and 3 do not
    for c in calls:
        assert set(c["kwargs"]) == set()  # not one new keyword reaches upstream
        assert c["prediction_length"] == H and c["denormalize"] and c["squeeze_output"] is False
        assert c["batch_size"] == len(c["inputs"])
    np.testing.assert_allclose(q, expected_u(x), atol=1e-5)
    n = len(calls)
    assert_same(q, m.predict_quantiles(x, H, TAUS, covariates=None))
    assert_same(q, m.predict_quantiles(x, H, TAUS, covariates=np.zeros((4, 0, L))))
    assert all(set(c["kwargs"]) == set() for c in FakeTSICL.calls[n:])


def test_tsicl_mc_requests_the_models_own_covariate_forecast(tsicl):
    panels = make_panels(3, 3, nan_share=0.0)
    x, cov = panels[:, 0], panels[:, 1:]
    m = tsicl()
    q = m.predict_quantiles(x, H, TAUS, covariates=cov)
    calls = FakeTSICL.calls
    assert len(calls) == 1  # fully recorded covariates and equal counts: one batch
    k = calls[0]["kwargs"]
    assert set(k) == {"covars", "allow_covar_forecast"} and k["allow_covar_forecast"] is True
    assert k["covars"].shape == (3, 2, L, 1)  # (B, C, L, 1): length L = past-only, never L + H
    assert_same(k["covars"][..., 0], cov)
    for j in range(3):
        lo = last_obs(x[j]) + COUPLING * np.mean([last_obs(cov[j, 0]), last_obs(cov[j, 1])])
        np.testing.assert_allclose(q[j, :, 1], lo + 0.01 * np.arange(H), atol=1e-5)


def test_tsicl_mc_windows_with_nan_covariates_run_alone(tsicl):
    panels = make_panels(5, 3, nan_share=0.25, seed=4)
    x, cov = panels[:, 0], panels[:, 1:]
    cov[1, 0, :4] = np.nan
    m = tsicl()
    together = m.predict_quantiles(x, H, TAUS, covariates=cov)  # the fake raises if a NaN window shares a batch
    nan_windows = [j for j in range(5) if np.isnan(cov[j]).any()]
    assert all(len(c["inputs"]) == 1 for c in FakeTSICL.calls
               if "covars" in c["kwargs"] and np.isnan(c["kwargs"]["covars"]).any())
    assert len(nan_windows) >= 1
    for j in range(5):
        alone = m.predict_quantiles(x[j : j + 1], H, TAUS, covariates=cov[j : j + 1])
        assert_same(together[j : j + 1], alone)
    assert_same(together, m.predict_quantiles(x, H, TAUS, covariates=cov, batch_size=1))


def test_tsicl_mc_drops_covariates_without_a_recorded_point(tsicl):
    panels = make_panels(2, 3, nan_share=0.0)
    x, cov = panels[:, 0], panels[:, 1:].copy()
    cov[0, 1] = np.nan  # window 0: one covariate entirely unrecorded -> upstream refuses it, so it is dropped
    cov[1, :] = np.nan  # window 1: nothing left -> the plain U call
    m = tsicl()
    q = m.predict_quantiles(x, H, TAUS, covariates=cov)
    mc = [c for c in FakeTSICL.calls if "covars" in c["kwargs"]]
    u = [c for c in FakeTSICL.calls if "covars" not in c["kwargs"]]
    assert len(mc) == 1 and mc[0]["kwargs"]["covars"].shape == (1, 1, L, 1)
    assert_same(mc[0]["kwargs"]["covars"][0, 0, :, 0], cov[0, 0])
    assert len(u) == 1 and len(u[0]["inputs"]) == 1
    np.testing.assert_allclose(q[1], expected_u(x[1:2])[0], atol=1e-5)


def test_tsicl_mc_all_missing_target_row_is_nan_not_an_error(tsicl):
    panels = make_panels(3, 2, nan_share=0.0)
    x, cov = panels[:, 0].copy(), panels[:, 1:]
    x[1] = np.nan
    q = tsicl().predict_quantiles(x, H, TAUS, covariates=cov)
    assert np.isnan(q[1]).all() and np.isfinite(q[[0, 2]]).all()


def test_tsicl_mc_refusals(tsicl):
    panels = make_panels(2, 2, nan_share=0.0)
    x, cov = panels[:, 0], panels[:, 1:]
    m = tsicl()
    with pytest.raises(NotImplementedError):
        m.predict_quantiles(x, H, TAUS, loc_scale=np.ones((2, 2)), covariates=cov)
    with pytest.raises(NotImplementedError):
        m.predict_quantiles(x, FakeTSICL.max_target_length + 1, TAUS, covariates=cov)  # roll-out not verified
    with pytest.raises(NotImplementedError):
        tsicl(causal_mode="impute").predict_quantiles(x, H, TAUS, covariates=cov)
    bad = cov.copy()
    bad[0, 0, 2] = np.inf
    with pytest.raises(ValueError):
        m.predict_quantiles(x, H, TAUS, covariates=bad)
    with pytest.raises(ValueError):
        m.predict_quantiles(x, H, TAUS, covariates=cov[:, :, :-1])


def test_tsicl_mv_is_the_channel_independent_reference(tsicl):
    panels = make_panels(3, 3, nan_share=0.0)
    m = tsicl()
    q = m.predict_quantiles_mv(panels, H, TAUS)
    assert q.shape == (3, 3, H, 3)
    assert_same(q, Forecaster.predict_quantiles_mv(m, panels, H, TAUS))
    assert_same(q, m.predict_quantiles_mv(panels, H, TAUS, joint=False))
    assert_same(q[:, 2], m.predict_quantiles(panels[:, 2], H, TAUS))


# ==================================================================================================== Moirai 2.0
class FakeMoiraiTransform:
    """gluonts default transform for target_dim = 1: ``CausalMeanValueImputation`` (leading NaN -> first recorded,
    later NaN -> running mean of the past) and the observed mask taken before filling (forecast.py:1019-1039)."""

    def __call__(self, entries, is_train):
        for e in entries:
            row = np.asarray(e["target"], np.float32)
            obs = ~np.isnan(row)
            filled = row.copy()
            first = np.flatnonzero(obs)
            for t in range(len(row)):
                if not obs[t]:
                    past = filled[:t][obs[:t]] if t else np.array([])
                    filled[t] = past.mean() if past.size else (row[first[0]] if first.size else 0.0)
            yield {"target": filled[None, :], "observed_target": obs[None, :]}


class FakeMoiraiScaler:
    correction, minimum_scale = 1, 1e-5


FakeMoiraiScaler.__name__ = "PackedStdScaler"


class FakeMoiraiModule:
    patch_size, num_predict_token = 16, 4
    quantile_levels = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)

    def __init__(self):
        self.scaler = FakeMoiraiScaler()

    def to(self, device):
        return self

    def float(self):
        return self

    def eval(self):
        return self


class FakeMoiraiForecast:
    """Stands in for ``Moirai2Forecast.forward``. Returns (B, K, H) for one target variate and (B, K, H, C) for
    several (``preds.squeeze(-1)``, forecast.py:1017). Median of variate v: last recorded value of its filled
    series + COUPLING * mean(last values of the other target variates and of every past covariate)."""

    calls: list = []
    device = "cpu"

    def __init__(self, prediction_length, target_dim, feat_dynamic_real_dim, past_feat_dynamic_real_dim,
                 context_length, module):
        self.h = SimpleNamespace(prediction_length=prediction_length, target_dim=target_dim,
                                 feat_dynamic_real_dim=feat_dynamic_real_dim,
                                 past_feat_dynamic_real_dim=past_feat_dynamic_real_dim, context_length=context_length)
        self.module = module

    def to(self, device):
        return self

    def get_default_transform(self):
        assert self.h.target_dim == 1  # the transform used for the fill is the one-channel one
        return FakeMoiraiTransform()

    def __call__(self, past_target, past_observed_target, past_is_pad, past_feat_dynamic_real=None,
                 past_observed_feat_dynamic_real=None, feat_dynamic_real=None, observed_feat_dynamic_real=None,
                 **unexpected):
        assert not unexpected
        fdim = 0 if feat_dynamic_real is None else np.asarray(feat_dynamic_real).shape[-1]
        assert fdim == self.h.feat_dynamic_real_dim
        fshift = np.zeros(np.asarray(past_target).shape[0])
        if fdim:
            fd, fo = np.asarray(feat_dynamic_real), np.asarray(observed_feat_dynamic_real)
            assert fd.shape[1] == self.h.context_length + self.h.prediction_length and fo.shape == fd.shape
            assert not np.isnan(fd).any()
            fshift = FUT * fd[:, self.h.context_length :, :].mean(axis=(1, 2))
            FakeMoiraiForecast.known.append(dict(values=fd.copy(), observed=fo.copy()))
        pt, po = np.asarray(past_target), np.asarray(past_observed_target)
        FakeMoiraiForecast.calls.append(dict(
            td=self.h.target_dim, pd=self.h.past_feat_dynamic_real_dim, H=self.h.prediction_length,
            L=self.h.context_length, past_target=pt.copy(), past_observed_target=po.copy(),
            past_is_pad=np.asarray(past_is_pad).copy(),
            past=None if past_feat_dynamic_real is None else np.asarray(past_feat_dynamic_real).copy(),
            past_obs=None if past_observed_feat_dynamic_real is None
            else np.asarray(past_observed_feat_dynamic_real).copy()))
        B, length, td = pt.shape
        assert length == self.h.context_length and td == self.h.target_dim and not np.isnan(pt).any()
        pdim = 0 if past_feat_dynamic_real is None else np.asarray(past_feat_dynamic_real).shape[-1]
        assert pdim == self.h.past_feat_dynamic_real_dim
        K, Hh = len(self.module.quantile_levels), self.h.prediction_length
        out = np.zeros((B, K, Hh, td), np.float32)
        for b in range(B):
            lastv = [pt[b, -1, v] for v in range(td)]
            lastc = [] if not pdim else [np.asarray(past_feat_dynamic_real)[b, -1, k] for k in range(pdim)]
            for v in range(td):
                others = [lastv[u] for u in range(td) if u != v] + lastc
                base = lastv[v] + (COUPLING * np.mean(others) if others else 0.0) + fshift[b]
                out[b, :, :, v] = (base + (np.array(self.module.quantile_levels)[:, None] - 0.5)
                                   + 0.01 * np.arange(Hh)[None, :])
        return FT(out[..., 0] if td == 1 else out)


@pytest.fixture
def moirai(fake_torch, monkeypatch):
    pkg = types.ModuleType("uni2ts.model.moirai2")
    pkg.Moirai2Forecast, pkg.Moirai2Module = FakeMoiraiForecast, FakeMoiraiModule
    for name in ("uni2ts", "uni2ts.model"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "uni2ts.model.moirai2", pkg)
    FakeMoiraiForecast.calls = []
    FakeMoiraiForecast.known = []
    return lambda **kw: moirai_mod.Moirai2(device="cpu", module=FakeMoiraiModule(), **kw)


def filled(row):
    return next(FakeMoiraiTransform()(iter([{"target": row}]), False))["target"][0]


def test_moirai_flags(moirai):
    m = moirai()  # G2 decision 7 (2026-12-26): a channel-independent reference by default
    assert m.supports_loc_scale and not m.supports_covariates and not m.supports_multivariate
    m = moirai(channels=True)  # R019 / R023 reproduction
    assert m.supports_covariates and m.supports_multivariate and m.supports_loc_scale


def test_moirai_refuses_mc_and_joint_mv_by_default(moirai):
    panels = make_panels(2, 3)
    m = moirai()
    with pytest.raises(ValueError, match="no covariate path"):
        m.predict_quantiles(panels[:, 0], H, TAUS, covariates=panels[:, 1:])
    with pytest.raises(ValueError, match="no joint"):
        m.predict_quantiles_mv(panels, H, TAUS)
    ci = m.predict_quantiles_mv(panels, H, TAUS, joint=False)  # the channel-independent reference still works
    assert_same(ci[:, 1], m.predict_quantiles(panels[:, 1], H, TAUS))


def test_moirai_u_path_unchanged(moirai):
    x = make_panels(3, 1)[:, 0]
    m = moirai(channels=True)  # the U path is the same with the MC path switched on (R019 reproduction)
    q = m.predict_quantiles(x, H, TAUS)
    (c,) = FakeMoiraiForecast.calls
    assert (c["td"], c["pd"], c["H"], c["L"]) == (1, 0, H, L) and c["past"] is None  # one target, no covariates
    assert c["past_target"].shape == (3, L, 1) and c["past_observed_target"].shape == (3, L, 1)
    assert_same(c["past_observed_target"][..., 0], ~np.isnan(x))  # mask before filling
    assert_same(c["past_target"][..., 0], np.stack([filled(r) for r in x]))  # causal-mean fill
    assert q.shape == (3, H, 3)
    np.testing.assert_allclose(q, expected_u(np.stack([filled(r) for r in x])), atol=1e-5)
    n = len(FakeMoiraiForecast.calls)
    assert_same(q, m.predict_quantiles(x, H, TAUS, covariates=None))
    assert_same(q, m.predict_quantiles(x, H, TAUS, covariates=np.zeros((3, 0, L))))
    assert all(c["pd"] == 0 and c["td"] == 1 for c in FakeMoiraiForecast.calls[n:])


def test_moirai_mc_covariates_are_past_features_aligned_with_the_same_fill(moirai):
    panels = make_panels(4, 3)
    x, cov = panels[:, 0], panels[:, 1:]
    m = moirai(channels=True)
    q = m.predict_quantiles(x, H, TAUS, covariates=cov)
    (c,) = FakeMoiraiForecast.calls
    assert (c["td"], c["pd"]) == (1, 2)
    assert c["past"].shape == (4, L, 2) and c["past_obs"].shape == (4, L, 2)  # past only: length L, no future
    for j in range(4):
        assert_same(c["past_target"][j, :, 0], filled(x[j]))
        for k in range(2):  # covariate k of window j, same fill rule as the target, mask before filling
            assert_same(c["past"][j, :, k], filled(cov[j, k]))
            assert_same(c["past_obs"][j, :, k], ~np.isnan(cov[j, k]))
    assert not c["past_is_pad"].any()
    for j in range(4):
        lo = filled(x[j])[-1] + COUPLING * np.mean([filled(cov[j, 0])[-1], filled(cov[j, 1])[-1]])
        np.testing.assert_allclose(q[j, :, 1], lo + 0.01 * np.arange(H), atol=1e-5)
    for bs in (2, 3, 100):  # windows are batch rows: chunking does not change anything
        assert_same(q, m.predict_quantiles(x, H, TAUS, covariates=cov, batch_size=bs))


def test_moirai_mv_joint_shape_order_and_joint_false(moirai):
    panels = make_panels(4, 3)
    m = moirai(channels=True)
    q = m.predict_quantiles_mv(panels, H, TAUS)
    (c,) = FakeMoiraiForecast.calls
    assert (c["td"], c["pd"]) == (3, 0) and c["past_target"].shape == (4, L, 3)
    assert q.shape == (4, 3, H, 3) and q.dtype == np.float32
    for j in range(4):
        for v in range(3):  # channel v of window j sits at past_target[j, :, v]
            assert_same(c["past_target"][j, :, v], filled(panels[j, v]))
        lo = np.array([filled(panels[j, v])[-1] for v in range(3)])
        for v in range(3):
            want = lo[v] + COUPLING * np.delete(lo, v).mean()
            np.testing.assert_allclose(q[j, v, :, 1], want + 0.01 * np.arange(H), atol=1e-5)
    for bs in (1, 4, 100):
        assert_same(q, m.predict_quantiles_mv(panels, H, TAUS, batch_size=bs))
    ci = m.predict_quantiles_mv(panels, H, TAUS, joint=False)
    assert_same(ci, Forecaster.predict_quantiles_mv(m, panels, H, TAUS))
    assert_same(ci[:, 2], m.predict_quantiles(panels[:, 2], H, TAUS))
    assert not np.array_equal(ci, q)


def test_moirai_mv_with_one_channel_equals_u(moirai):
    x = make_panels(3, 1)[:, 0]
    m = moirai(channels=True)
    assert_same(m.predict_quantiles_mv(x[:, None, :], H, TAUS)[:, 0], m.predict_quantiles(x, H, TAUS))


def test_moirai_joint_modes_refusals(moirai):
    panels = make_panels(2, 3)
    x, cov = panels[:, 0], panels[:, 1:]
    m = moirai(channels=True)
    with pytest.raises(NotImplementedError):
        m.predict_quantiles(x, H, TAUS, loc_scale=np.ones((2, 2)), covariates=cov)
    with pytest.raises(NotImplementedError):  # the recursive decode is untested upstream with several variates
        m.predict_quantiles(x, 65, TAUS, covariates=cov)
    with pytest.raises(NotImplementedError):
        m.predict_quantiles_mv(panels, 65, TAUS)
    p = moirai(entry="predict", channels=True)
    with pytest.raises(NotImplementedError):
        p.predict_quantiles(x, H, TAUS, covariates=cov)
    with pytest.raises(NotImplementedError):
        p.predict_quantiles_mv(panels, H, TAUS)


# ====================================================================================================== TimesFM
class FakeTimesFMModel:
    WEIGHTS_FILENAME = "model.safetensors"
    calls: list = []

    def __init__(self, torch_compile=False):
        self.model = SimpleNamespace(device=None, device_count=None)
        self.global_batch_size = 0

    def load_checkpoint(self, path, torch_compile=False):
        pass

    def compile(self, cfg):
        self.cfg = cfg

    def forecast(self, horizon, inputs):
        FakeTimesFMModel.calls.append(dict(horizon=horizon, inputs=[np.array(r) for r in inputs],
                                           gbs=self.global_batch_size))
        lo = np.array([last_obs(np.asarray(r, float)) for r in inputs])
        t = np.arange(10)[None, None, :] / 10.0
        q = lo[:, None, None] + t + 0.01 * np.arange(horizon)[None, :, None]
        return None, q.astype(np.float32)


@pytest.fixture
def timesfm(fake_torch, monkeypatch):
    tf = types.ModuleType("timesfm")
    tf.ForecastConfig = lambda **kw: SimpleNamespace(**kw)
    tf.TimesFM_2p5_200M_torch = FakeTimesFMModel
    hub = types.ModuleType("huggingface_hub")
    hub.hf_hub_download = lambda repo_id, filename, revision=None: "unused"
    monkeypatch.setitem(sys.modules, "timesfm", tf)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    FakeTimesFMModel.calls = []
    return lambda **kw: timesfm_mod.TimesFM25(device="cpu", **kw)


def test_timesfm_has_neither_mode(timesfm):
    m = timesfm(batch_size=4)
    assert not m.supports_covariates and not m.supports_multivariate
    x = make_panels(5, 1)[:, 0]
    q = m.predict_quantiles(x, H, [0.1, 0.5, 0.9])
    (c,) = FakeTimesFMModel.calls  # U path: one forecast call on float64 rows, global batch shrunk to batch_size
    assert c["horizon"] == H and c["gbs"] == 4 and len(c["inputs"]) == 5
    assert all(r.dtype == np.float64 for r in c["inputs"]) and q.shape == (5, H, 3)
    with pytest.raises(ValueError):
        m.predict_quantiles(x, H, [0.5], covariates=make_panels(5, 2))
    with pytest.raises(NotImplementedError):
        m.predict_quantiles(x, H, [0.5], loc_scale=np.ones((5, 2)))
    panels = make_panels(3, 2)
    assert_same(m.predict_quantiles_mv(panels, H, [0.5]), Forecaster.predict_quantiles_mv(m, panels, H, [0.5]))


# ========================================================================================================= t0
class MaskType(enum.IntEnum):
    VALID, PAD, MISSING, CENSORED, WITHHELD = 0, 1, 2, 3, 4


class VariateType(enum.IntEnum):
    TARGET, HISTORICAL, FUTURE = 0, 1, 2


@dataclasses.dataclass
class FakeTimeSeries:
    variates: np.ndarray
    mask: np.ndarray
    group_ids: np.ndarray
    variate_type: np.ndarray


class FakeT0Forecast:
    def __init__(self, q):
        self.quantiles = FT(q)


class FakeT0Model:
    """Stands in for ``T0Forecaster``. ``predict`` takes a 2-d array (independent series), a 3-d array [B, V, T] (V
    jointly forecast, output [B, V, H, Q]) or a ``TimeSeries`` (output [n_target_rows, H, Q] in row order; rows of one
    group forecast jointly; HISTORICAL rows are read but not returned). Median of a target row: its last recorded
    value + COUPLING * mean(last recorded values of the other rows of its group)."""

    calls: list = []

    @classmethod
    def from_pretrained(cls, model_id, revision=None):
        return cls()

    def __init__(self):
        self.config = SimpleNamespace(quantile_levels=t0_mod._GAMMA_LEVELS, scaler_eps=0.01,
                                      scaler_eps_mode="std_clamp", scaler_use_arcsinh=True,
                                      scaler_zero_no_value=False, patch_size=32)
        self.max_horizon = 1024

    def to(self, device):
        return self

    def float(self):
        return self

    def eval(self):
        return self

    def predict(self, model_input, horizon, quantile_levels, **kwargs):
        levels = np.array(quantile_levels)
        rec = dict(horizon=horizon, kwargs=dict(kwargs), n_levels=len(levels))
        if isinstance(model_input, FakeTimeSeries):
            ts = model_input
            rec["ts"] = dataclasses.replace(ts, **{f.name: np.array(getattr(ts, f.name))
                                                   for f in dataclasses.fields(ts)})
            FakeT0Model.calls.append(rec)
            vals = np.where(ts.mask == MaskType.VALID, ts.variates, np.nan)
            groups, kinds = ts.group_ids[:, -1], ts.variate_type[:, -1]
            out = []
            for r in np.flatnonzero(kinds == VariateType.TARGET):
                same = np.flatnonzero(groups == groups[r])
                others = [last_obs(vals[o]) for o in same if o != r]
                base = last_obs(vals[r]) + (COUPLING * np.mean(others) if others else 0.0)
                out.append(base + (levels[None, :] - 0.5) + 0.01 * np.arange(horizon)[:, None])
            return FakeT0Forecast(np.stack(out).astype(np.float32))
        x = np.asarray(model_input)
        rec["input"] = x.copy()
        FakeT0Model.calls.append(rec)
        if x.ndim == 2:
            lo = np.array([last_obs(r) for r in x])
            fc = kwargs.get("future_covariates")
            if fc is not None:  # (B, F, T + H): upstream checks horizon against the implied width (data.py:150-160)
                fc = np.asarray(fc)
                assert fc.ndim == 3 and fc.shape[0] == x.shape[0] and fc.shape[2] == x.shape[1] + horizon
                lo = lo + FUT * np.nanmean(fc[:, :, x.shape[1] :], axis=(1, 2))
            q = lo[:, None, None] + (levels[None, None, :] - 0.5) + 0.01 * np.arange(horizon)[None, :, None]
            return FakeT0Forecast(q.astype(np.float32))
        out = np.zeros((x.shape[0], x.shape[1], horizon, len(levels)), np.float32)
        for b in range(x.shape[0]):
            lo = np.array([last_obs(r) for r in x[b]])
            for v in range(x.shape[1]):
                oth = np.delete(lo, v)
                base = lo[v] + (COUPLING * oth.mean() if oth.size else 0.0)
                out[b, v] = base + (levels[None, :] - 0.5) + 0.01 * np.arange(horizon)[:, None]
        return FakeT0Forecast(out)


@pytest.fixture
def t0(fake_torch, monkeypatch):
    mod = types.ModuleType("t0")
    mod.T0Forecaster, mod.TimeSeries = FakeT0Model, FakeTimeSeries
    mod.MaskType, mod.VariateType = MaskType, VariateType
    monkeypatch.setitem(sys.modules, "t0", mod)
    FakeT0Model.calls = []
    return lambda **kw: t0_mod.T0(device="cpu", **kw)


def test_t0_flags(t0):
    m = t0()
    assert m.supports_covariates and m.supports_multivariate and not m.supports_loc_scale


def test_t0_u_path_unchanged(t0):
    x = make_panels(5, 1)[:, 0]
    m = t0(batch_size=2)
    q = m.predict_quantiles(x, H, [0.1, 0.5, 0.9])
    calls = FakeT0Model.calls
    assert [c["input"].shape for c in calls] == [(2, L), (2, L), (1, L)]
    flags = dict(trim_leading_missing=True, symmetric_averaging=False, clip_nonnegative=False, snap_integers=False)
    assert all(c["kwargs"] == flags and c["horizon"] == H and c["n_levels"] == 21 for c in calls)
    assert_same(np.concatenate([c["input"] for c in calls]), x)
    np.testing.assert_allclose(q, expected_u(x), atol=1e-5)
    n = len(calls)
    assert_same(q, m.predict_quantiles(x, H, [0.1, 0.5, 0.9], covariates=None))
    assert_same(q, m.predict_quantiles(x, H, [0.1, 0.5, 0.9], covariates=np.zeros((5, 0, L))))
    assert all(c["input"].ndim == 2 for c in FakeT0Model.calls[n:])


def test_t0_mc_builds_historical_rows_in_one_group_per_window(t0):
    panels = make_panels(4, 3)
    x, cov = panels[:, 0], panels[:, 1:]
    m = t0(batch_size=7)  # rows per chunk 7 -> 7 // 3 = 2 windows per chunk
    q = m.predict_quantiles(x, H, [0.1, 0.5, 0.9], covariates=cov)
    calls = FakeT0Model.calls
    assert [c["ts"].variates.shape for c in calls] == [(6, L), (6, L)]  # width L: no future columns, no future values
    assert all(c["horizon"] == H and c["kwargs"]["trim_leading_missing"] and c["ts"].variates.dtype == np.float32
               for c in calls)
    for ci, c in enumerate(calls):
        ts = c["ts"]
        assert ts.mask.dtype == np.int8 and ts.group_ids.dtype == np.int64 and ts.variate_type.dtype == np.int64
        for w in range(2):
            j = 2 * ci + w
            rows = slice(3 * w, 3 * w + 3)
            assert (ts.variate_type[rows] == np.array([[0], [1], [1]])).all()  # TARGET, HISTORICAL, HISTORICAL
            assert (ts.group_ids[rows] == w).all()  # one group per window, constant over time
            for r, src in enumerate([x[j], cov[j, 0], cov[j, 1]]):
                nan = np.isnan(src)
                assert_same(ts.variates[3 * w + r], np.where(nan, 0.0, src))  # NaN -> 0, as from_array
                assert_same(ts.mask[3 * w + r], np.where(nan, MaskType.MISSING, MaskType.VALID))
    assert q.shape == (4, H, 3)
    for j in range(4):
        lo = last_obs(x[j]) + COUPLING * np.mean([last_obs(cov[j, 0]), last_obs(cov[j, 1])])
        np.testing.assert_allclose(q[j, :, 1], lo + 0.01 * np.arange(H), atol=1e-5)
    for bs in (1, 3, 100):
        assert_same(q, m.predict_quantiles(x, H, [0.1, 0.5, 0.9], covariates=cov, batch_size=bs))


def test_t0_mc_windows_do_not_interact(t0):
    panels = make_panels(5, 3, seed=7)
    x, cov = panels[:, 0], panels[:, 1:]
    m = t0()
    together = m.predict_quantiles(x, H, TAUS, covariates=cov)
    for j in range(5):
        assert_same(together[j : j + 1], m.predict_quantiles(x[j : j + 1], H, TAUS, covariates=cov[j : j + 1]))


def test_t0_mc_refusals(t0):
    panels = make_panels(2, 3)
    m = t0()
    with pytest.raises(NotImplementedError):
        m.predict_quantiles(panels[:, 0], H, TAUS, loc_scale=np.ones((2, 2)), covariates=panels[:, 1:])
    with pytest.raises(ValueError):
        m.predict_quantiles(panels[:, 0], H, TAUS, covariates=panels[:, 1:, :-1])
    with pytest.raises(ValueError):
        m.predict_quantiles(panels[:, 0], H, [0.123], covariates=panels[:, 1:])  # level outside the native grid


def test_t0_mv_joint_shape_order_and_joint_false(t0):
    panels = make_panels(4, 3)
    m = t0(batch_size=7)
    q = m.predict_quantiles_mv(panels, H, TAUS)
    calls = FakeT0Model.calls
    assert [c["input"].shape for c in calls] == [(2, 3, L), (2, 3, L)]  # [B, V, T]: one group of V rows per window
    assert_same(np.concatenate([c["input"] for c in calls]), panels)
    assert q.shape == (4, 3, H, 3) and q.dtype == np.float32
    for j in range(4):
        lo = np.array([last_obs(panels[j, v]) for v in range(3)])
        for v in range(3):
            want = lo[v] + COUPLING * np.delete(lo, v).mean()
            np.testing.assert_allclose(q[j, v, :, 1], want + 0.01 * np.arange(H), atol=1e-5)
    for bs in (1, 3, 100):
        assert_same(q, m.predict_quantiles_mv(panels, H, TAUS, batch_size=bs))
    ci = m.predict_quantiles_mv(panels, H, TAUS, joint=False)
    assert_same(ci, Forecaster.predict_quantiles_mv(m, panels, H, TAUS))
    assert_same(ci[:, 1], m.predict_quantiles(panels[:, 1], H, TAUS))
    assert not np.array_equal(ci, q)
    assert m.predict_quantiles_mv(np.zeros((0, 3, L)), H, TAUS).shape == (0, 3, H, 3)


# ============================================================================================== all five models
@pytest.mark.parametrize("name,fixture", [("chronos2", "chronos"), ("ts-icl", "tsicl"), ("moirai2", "moirai"),
                                          ("t0", "t0"), ("timesfm2.5", "timesfm"), ("chronos-bolt", "bolt")])
def test_describe_reports_the_supported_modes(name, fixture, request):
    m = request.getfixturevalue(fixture)()
    d = m.describe()
    assert d["model"] == name
    want = {"chronos2": (True, True), "ts-icl": (True, False), "moirai2": (False, False), "t0": (True, True),
            "timesfm2.5": (False, False), "chronos-bolt": (False, False)}[name]
    assert (d["supports"]["covariates"], d["supports"]["multivariate"]) == want


def test_sundial_noise_is_batch_independent():
    """R019 (2026-12-22): Sundial's sampling noise no longer depends on batch-mates, batch size or position.
    Needs real torch (Generator, repeat/expand semantics), which CI does not install; on real weights the same
    property is the smoke's batch_order check (0 on Kaggle 2xT4, R019)."""
    import numpy as np

    torch = pytest.importorskip("torch")

    from mnarfm.models import sundial as sd

    class FakeFlow:  # mimics hf:flow_loss.py sample(): z.repeat(S, 1); randn(B*S, C); reshape(S, B, C).T
        def __call__(self, input_ids, revin, use_cache, return_dict, max_output_length, num_samples):
            z = input_ids.float()
            B, C = z.shape[0], 720
            cond = z.repeat(num_samples, 1).mean(1, keepdim=True)
            noise = torch.randn(cond.shape[0], C)
            x = (noise + cond).reshape(num_samples, B, C).transpose(0, 1)[:, :, :max_output_length]
            return type("O", (), {"logits": x})()

    m = object.__new__(sd.Sundial)
    m.torch, m.num_samples, m.seed, m.batch_size, m.device = torch, 20, 0, 4, torch.device("cpu")
    m.model = FakeFlow()
    rng = np.random.default_rng(0)
    x = rng.standard_normal((9, 64)) + 5
    taus = [0.1, 0.5, 0.9]
    q = m.predict_quantiles(x, 12, taus)
    q_rev = m.predict_quantiles(x[::-1].copy(), 12, taus)[::-1]
    q_bs = m.predict_quantiles(x, 12, taus, batch_size=2)
    q_one = np.concatenate([m.predict_quantiles(x[i : i + 1], 12, taus) for i in range(len(x))])
    for other in (q_rev, q_bs, q_one):
        np.testing.assert_allclose(other, q, atol=1e-5)
    np.testing.assert_allclose(m.predict_quantiles(3 + 2 * x, 12, taus), 3 + 2 * q, atol=1e-4)  # L6 shares noise
    assert torch.randn is not None and torch.randn(2, 3).shape == (2, 3)  # patch removed


# ================================================================================ known-future covariates (R023)
def future_block(n, c, seed=3, nan_share=0.3):
    rng = np.random.default_rng(seed)
    f = (rng.standard_normal((n, c, H)) + 4).astype(np.float32)
    f[rng.random(f.shape) < nan_share] = np.nan
    f[:, :, 0] = 4.0  # at least one known value per channel
    return f


def test_chronos2_future_covariates_share_the_past_names_and_keep_nan(chronos):
    panels = make_panels(4, 3)
    x, cov, fut = panels[:, 0], panels[:, 1:], future_block(4, 2)
    m = chronos(batch_size=6)
    q = m.predict_quantiles(x, H, TAUS, covariates=cov, future_covariates=fut)
    dicts = [d for c in FakeChronosPipe.calls for d in c["inputs"]]
    assert len(dicts) == 4
    for j, d in enumerate(dicts):
        assert sorted(d["future_covariates"]) == sorted(d["past_covariates"]) == ["c0000", "c0001"]
        for k in range(2):
            np.testing.assert_array_equal(d["future_covariates"][f"c{k:04d}"], fut[j, k])  # NaN passed as NaN
    plain = m.predict_quantiles(x, H, TAUS, covariates=cov)
    np.testing.assert_allclose(q - plain, (FUT * np.nanmean(fut, axis=(1, 2)))[:, None, None] * np.ones_like(q), atol=1e-5)
    assert all("future_covariates" not in d for c in FakeChronosPipe.calls[-1:] for d in c["inputs"])


def test_future_covariates_are_refused_without_the_past_block_or_with_a_bad_shape(chronos, t0, moirai):
    panels = make_panels(2, 2)
    for m in (chronos(), t0(), moirai(known_future=True)):
        assert m.supports_future_covariates
        with pytest.raises(ValueError):
            m.predict_quantiles(panels[:, 0], H, TAUS, future_covariates=future_block(2, 1))
        with pytest.raises(ValueError):
            m.predict_quantiles(panels[:, 0], H, TAUS, covariates=panels[:, 1:], future_covariates=future_block(2, 1)[:, :, :-1])


def test_t0_future_covariates_are_one_row_over_context_and_horizon(t0):
    panels = make_panels(5, 2)
    x, cov, fut = panels[:, 0], panels[:, 1:], future_block(5, 1)
    m = t0(batch_size=4)  # 4 // 2 = 2 windows per call
    q = m.predict_quantiles(x, H, TAUS, covariates=cov, future_covariates=fut)
    calls = FakeT0Model.calls
    assert [c["input"].shape for c in calls] == [(2, L), (2, L), (1, L)] and all(c["horizon"] == H for c in calls)
    full = np.concatenate([np.concatenate([cov, fut], axis=2)[i : i + 2] for i in range(0, 5, 2)])
    np.testing.assert_array_equal(np.concatenate([c["kwargs"]["future_covariates"] for c in calls]), full)
    lo = np.array([last_obs(r) for r in x]) + FUT * np.nanmean(fut, axis=(1, 2))
    np.testing.assert_allclose(q[:, :, 1], lo[:, None] + 0.01 * np.arange(H)[None, :], atol=1e-5)
    for j in range(5):  # windows do not interact
        assert_same(q[j : j + 1], m.predict_quantiles(x[j : j + 1], H, TAUS, covariates=cov[j : j + 1],
                                                      future_covariates=fut[j : j + 1]))


def test_moirai_future_covariates_are_feat_dynamic_real_with_the_same_fill(moirai):
    panels = make_panels(3, 2)
    x, cov, fut = panels[:, 0], panels[:, 1:], future_block(3, 1)
    with pytest.raises(ValueError, match="no known-future|no covariate path"):  # off by default (R025; G2 decision 7)
        moirai().predict_quantiles(x, H, TAUS, covariates=cov, future_covariates=fut)
    m = moirai(known_future=True)
    q = m.predict_quantiles(x, H, TAUS, covariates=cov, future_covariates=fut)
    call = FakeMoiraiForecast.calls[-1]
    assert call["past"] is None  # known channels go only to feat_dynamic_real
    k = FakeMoiraiForecast.known[-1]
    for j in range(3):
        row = np.concatenate([cov[j, 0], fut[j, 0]])
        np.testing.assert_array_equal(k["values"][j, :, 0], filled(row))
        np.testing.assert_array_equal(k["observed"][j, :, 0], ~np.isnan(row))
    plain = m.predict_quantiles(x, H, TAUS)
    shift = FUT * np.array([filled(np.concatenate([cov[j, 0], fut[j, 0]]))[L:].mean() for j in range(3)])
    np.testing.assert_allclose(q[:, :, 1] - plain[:, :, 1], shift[:, None] * np.ones((3, H)), atol=1e-5)
