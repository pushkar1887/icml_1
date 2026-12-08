"""End-to-end CPU tests: data/mask I/O, tasks, oracle hook identity, L6, the 2-GPU runner logic."""

import numpy as np
import pytest

pytest.importorskip("pyarrow")

from mnarfm import io, masks  # noqa: E402
from mnarfm.models import get_model  # noqa: E402
from mnarfm.runner import Unit, merge_parts, run_units  # noqa: E402
from mnarfm.tasks import tfc_task, tnow_task  # noqa: E402

TAUS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    rng = np.random.default_rng(0)
    ys = [np.cumsum(rng.standard_normal(3000)) * 0.1 + 5 for _ in range(3)]
    ys[1][500:520] = np.nan
    io.save_series(ys, d / "toy.parquet", {"name": "toy", "freq": "1h"})
    mk = masks.make_masks(ys, "M2a", 0.3, seed=1, direction="up")
    io.save_mask(mk, ys, d / "masks" / "M2a-up_m30_s1.parquet", {"mechanism": "M2a", "direction": "up", "m": 0.3})
    return d, ys, mk


def test_mask_roundtrip(dataset):
    d, ys, mk = dataset
    rec = io.load_mask(d / "masks" / "M2a-up_m30_s1.parquet", io.load_series(d / "toy.parquet"))
    for a, b in zip(rec, mk):
        assert np.array_equal(a, b.recorded)


def test_affine_equivariance_naive():
    """L6 on the reference model (real TSFMs are checked in the S0 Kaggle smoke test)."""
    m = get_model("naive-gaussian", device="cpu")
    x = np.random.default_rng(1).standard_normal((4, 64))
    x[:, 10:20] = np.nan
    q1 = m.predict_quantiles(x, 5, TAUS)
    q2 = m.predict_quantiles(3 + 2 * x, 5, TAUS)
    assert np.allclose(q2, 3 + 2 * q1, rtol=1e-5, atol=1e-5)


def test_oracle_hook_identity():
    """Passing the model's own loc/scale reproduces the plain forecast exactly."""
    m = get_model("naive-gaussian", device="cpu")
    x = np.random.default_rng(2).standard_normal((4, 64))
    assert np.allclose(m.predict_quantiles(x, 3, TAUS), m.predict_quantiles(x, 3, TAUS, loc_scale=m.own_loc_scale(x)))


def _units(d, ys, kind):
    payload = {"dataset": str(d / "toy.parquet"), "mask": str(d / "masks" / "M2a-up_m30_s1.parquet"),
               "model": "naive-gaussian", "L": 256, "H": 24, "taus": TAUS}
    if kind == "tfc":
        payload["windows"] = [[e, o] for e in range(3) for o in (1000, 1500, 2000)]
        return [Unit("R000", "tfc", 0, payload)]
    rec = io.load_mask(payload["mask"], ys)
    onsets = []
    for e in range(3):
        miss = ~rec[e] & np.isfinite(ys[e])
        starts = np.flatnonzero(np.diff(np.concatenate([[0], miss.astype(int)])) == 1)
        onsets += [[e, int(s), 3] for s in starts if 300 <= s < 2900][:5]
    payload["onsets"] = onsets
    return [Unit("R000", "tnow", 0, payload)]


def test_tfc_task_arms(dataset):
    d, ys, _ = dataset
    u = _units(d, ys, "tfc")[0]
    df = tfc_task({"run_id": u.run_id, "config_id": u.config_id, "shard_id": 0, "payload": u.payload}, "cpu")
    assert set(df.arm) == {"B0-mnar", "B0-m0", "B4-full", "B0LI-mnar", "B0LI-m0", "OS-mnar"}
    assert len(df) == 6 * 9
    # matched design: the MNAR and M0 arms see the same number of missing context points
    assert (df.groupby(["entity", "origin"]).n_missing_ctx.nunique() == 1).all()


def test_oracle_arms_use_the_full_context_without_b4(dataset):
    """R014 bug: without a B4-full arm, OS-mnar used the masked context's own moments (= B0-mnar). The oracle
    now always comes from the complete context; OS-scale-mnar keeps the recorded loc and swaps the scale only."""
    d, ys, _ = dataset
    u = _units(d, ys, "tfc")[0]
    u.payload["arms"] = ["B0-mnar", "B0-m0", "OS-mnar", "OS-scale-mnar"]
    df = tfc_task({"run_id": u.run_id, "config_id": u.config_id, "shard_id": 0, "payload": u.payload}, "cpu")
    assert set(df.arm) == {"B0-mnar", "B0-m0", "OS-mnar", "OS-scale-mnar"}
    key = ["entity", "origin"]
    w = {a: g.set_index(key).sort_index() for a, g in df.groupby("arm")}
    cols = [c for c in df.columns if c.startswith("pl_")]
    moved = lambda a: (w[a][cols] - w["B0-mnar"][cols]).abs().to_numpy().max()  # noqa: E731
    assert moved("OS-mnar") > 1e-6 and moved("OS-scale-mnar") > 1e-6  # neither repeats B0-mnar
    assert (w["OS-mnar"][cols] - w["OS-scale-mnar"][cols]).abs().to_numpy().max() > 1e-6  # loc matters


def test_tnow_task(dataset):
    d, ys, _ = dataset
    u = _units(d, ys, "tnow")[0]
    df = tnow_task({"run_id": u.run_id, "config_id": u.config_id, "shard_id": 0, "payload": u.payload}, "cpu")
    assert len(df) > 0 and np.isfinite(df.y).all()


def test_runner_resume_and_merge(tmp_path):
    units = [Unit("R000", f"cfg{i}", s, {"batch_size": 4}) for i in range(2) for s in range(3)]
    units.append(Unit("R000", "tfc|with|pipes", 0, {}))  # '|' must not break paths (Windows)
    s1 = run_units(units, "mnarfm.tasks:echo_task", tmp_path, n_gpus=0)
    assert s1["queued"] == 7 and s1["missing"] == 0
    s2 = run_units(units, "mnarfm.tasks:echo_task", tmp_path, n_gpus=0)
    assert s2["queued"] == 0 and s2["skipped"] == 7
    df = merge_parts(tmp_path, "R000")
    assert len(df) == 7 and set(df.device) == {"cpu"}
    # determinism: the same unit gives the same value whichever worker ran it
    run_units(units[:1], "mnarfm.tasks:echo_task", tmp_path / "again", n_gpus=0)
    again = merge_parts(tmp_path / "again", "R000")
    assert again.value.iloc[0] == df[(df.config_id == "cfg0") & (df.shard_id == 0)].value.iloc[0]


def test_runner_reports_failures(tmp_path):
    """A failing unit must show up as missing, never as silent success."""
    s = run_units([Unit("R000", "bad", 0, {})], "mnarfm.tasks:tfc_task", tmp_path, n_gpus=0)
    assert s["missing"] == 1
