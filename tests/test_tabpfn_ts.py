"""TabPFN-TS wrapper: data shaping with the upstream predictor mocked. No weights, no network, no package needed."""

import numpy as np
import pandas as pd
import pytest

from mnarfm.models.tabpfn_ts import TabPFNTS


class PosFeature:
    """Stand-in for RunningIndexFeature + CalendarFeature: row count within the series and the timestamp hour."""

    def __call__(self, df):
        df = df.copy()
        df["running_index"] = df.groupby(level="item_id", sort=False).cumcount().astype(np.float64)
        df["hour"] = df.index.get_level_values("timestamp").hour.astype(np.float64)
        return df


class Recorder:
    """Mock of the upstream per-series inference routine: logs every call, returns mean(train_y) + level."""

    def __init__(self):
        self.calls = []

    def __call__(self, train_X, train_y, test_X, quantiles=None):
        self.calls.append((np.array(train_X), np.array(train_y), np.array(test_X), list(quantiles)))
        base = np.full(len(test_X), float(np.mean(train_y)))
        res = {"target": base}
        res.update({q: base + q for q in quantiles})
        return res


def _model(rec=None, **kw):
    rec = rec or Recorder()
    return TabPFNTS(inference_routine=rec, feature_generators=[PosFeature()], **kw), rec


def test_class_contract():
    m, _ = _model()
    assert m.name == "tabpfn-ts" and m.supports_retrospective and not m.supports_loc_scale
    assert len(m.native_levels) == 99 and m.describe()["config"]["time_aligned"] is True


def test_causal_table_has_true_time_positions_and_recorded_rows_only():
    m, rec = _model()
    ctx = np.array([[1.0, np.nan, 3.0, np.nan, np.nan, 6.0]])
    q = m.predict_quantiles(ctx, 2, [0.1, 0.5])
    assert q.shape == (1, 2, 2) and q.dtype == np.float32
    (train_X, train_y, test_X, qs), = rec.calls
    assert qs == [0.1, 0.5]
    np.testing.assert_array_equal(train_y, [1.0, 3.0, 6.0])  # NaN-target rows are not training rows
    np.testing.assert_array_equal(train_X[:, 0], [0, 2, 5])  # running index = true position, gaps kept
    np.testing.assert_array_equal(test_X[:, 0], [6, 7])  # the horizon follows the context in time
    np.testing.assert_array_equal(test_X[:, 1], [6, 7])  # synthetic hourly calendar, 2000-01-01 00:00 start
    np.testing.assert_allclose(q[0, :, 0], np.mean([1, 3, 6]) + 0.1, rtol=1e-6)
    np.testing.assert_allclose(q[0, :, 1], np.mean([1, 3, 6]) + 0.5, rtol=1e-6)


def test_time_aligned_false_reproduces_the_shipped_compressed_index():
    m, rec = _model(time_aligned=False)
    ctx = np.array([[1.0, np.nan, 3.0, np.nan, np.nan, 6.0]])
    m.predict_quantiles(ctx, 2, [0.5])
    train_X, _, test_X, _ = rec.calls[0]
    np.testing.assert_array_equal(train_X[:, 0], [0, 1, 2])  # rows counted after the drop
    np.testing.assert_array_equal(test_X[:, 0], [3, 4])
    np.testing.assert_array_equal(train_X[:, 1], [0, 2, 5])  # calendar still reads the true timestamps


def test_causal_rows_without_enough_data_are_nan_and_batches_agree():
    m, rec = _model()
    ctx = np.array([[np.nan] * 6, [2.0, np.nan, np.nan, np.nan, np.nan, np.nan], [1.0, 2.0, 3.0, np.nan, 5.0, 6.0]])
    q = m.predict_quantiles(ctx, 3, [0.5])
    assert np.isnan(q[0]).all() and np.isnan(q[1]).all()  # 0 and 1 recorded value (< min_recorded)
    assert np.isfinite(q[2]).all()
    assert len(rec.calls) == 1
    one_by_one = np.concatenate([m.predict_quantiles(ctx[i : i + 1], 3, [0.5]) for i in range(3)])
    np.testing.assert_array_equal(q, one_by_one)
    np.testing.assert_array_equal(q, m.predict_quantiles(ctx, 3, [0.5], batch_size=1))


def test_retrospective_uses_post_gap_rows_and_echoes_recorded_values():
    m, rec = _model()
    w = np.array([[1.0, 2.0, np.nan, np.nan, 5.0, 6.0, np.nan], [np.nan] * 7, [4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0]])
    q = m.impute_quantiles(w, [0.1, 0.9])
    assert q.shape == (3, 7, 2) and q.dtype == np.float32
    assert len(rec.calls) == 1  # the complete window needs no model call, the empty one has no data
    train_X, train_y, test_X, _ = rec.calls[0]
    np.testing.assert_array_equal(train_y, [1.0, 2.0, 5.0, 6.0])  # includes the points AFTER the gap
    np.testing.assert_array_equal(train_X[:, 0], [0, 1, 4, 5])
    np.testing.assert_array_equal(test_X[:, 0], [2, 3, 6])
    mean = np.mean([1.0, 2.0, 5.0, 6.0])
    np.testing.assert_allclose(q[0, [2, 3, 6], 0], mean + 0.1, rtol=1e-6)
    np.testing.assert_allclose(q[0, [2, 3, 6], 1], mean + 0.9, rtol=1e-6)
    np.testing.assert_allclose(q[0, [0, 1, 4, 5], 0], [1, 2, 5, 6])  # recorded steps echo, zero spread
    np.testing.assert_array_equal(q[0, [0, 1, 4, 5], 0], q[0, [0, 1, 4, 5], 1])
    assert np.isnan(q[1]).all()
    np.testing.assert_allclose(q[2, :, 0], w[2])


def test_off_grid_level_and_loc_scale_refused_before_any_call():
    m, rec = _model()
    ctx = np.arange(10.0)[None]
    with pytest.raises(ValueError):
        m.predict_quantiles(ctx, 2, [0.123])
    with pytest.raises(ValueError):
        m.impute_quantiles(np.where(np.arange(10) % 3 == 0, np.nan, 1.0)[None], [0.123])
    with pytest.raises(NotImplementedError):
        m.predict_quantiles(ctx, 2, [0.5], loc_scale=np.ones((1, 2)))
    assert rec.calls == []


def test_pandas_frame_is_item_major_in_time_order():
    m, _ = _model(freq="D", start="2020-03-01")
    x = np.array([[1.0, 2.0, np.nan], [4.0, np.nan, 6.0]])
    is_test = np.isnan(x)
    feats, y, te, bounds = m._featurize(x, is_test, np.ones_like(x, dtype=bool))
    np.testing.assert_array_equal(bounds, [0, 3, 6])
    np.testing.assert_array_equal(te, [False, False, True, False, True, False])
    np.testing.assert_array_equal(feats[:, 0], [0, 1, 2, 0, 1, 2])
    assert pd.Timestamp("2020-03-01").hour == 0 and feats.shape == (6, 2)


def test_upstream_package_default_generators_when_installed():
    pkg = pytest.importorskip("tabpfn_time_series")  # only on the Kaggle GPU image
    names = [type(g).__name__ for g in pkg.TABPFN_TS_DEFAULT_FEATURES]
    assert names == ["KnownCovariateLagFeature", "RunningIndexFeature", "CalendarFeature", "AutoSeasonalFeature"]
