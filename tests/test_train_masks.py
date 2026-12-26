"""train_masks.masks_like: training / validation masks generated from a test mask's json (test-span banks).

Law L17 (predicted before running): recalibrated on the requested span, the realised rate there is m, whatever the
stored intercept of the test mask says.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mnarfm import controls, io  # noqa: E402
from mnarfm.controls.timing import COLUMNS, control_timing_task  # noqa: E402
from mnarfm.train_masks import masks_like  # noqa: E402
from mnarfm.windows import sample_windows  # noqa: E402

TRAIN, VAL = {"index": [0, 12000]}, {"index": [12000, 16000]}
T = 20000
# top-level fields as the bank writes them (data/masks/v2/d02_aqs/*.json); params.a is a deliberately absurd value
SPECS = {
    "M0_m30_s0": {"mechanism": "M0"},
    "M0b_m30_s0": {"mechanism": "M0b"},
    "M2a-up_b1_m30_s0": {"mechanism": "M2a", "direction": "up", "b": 1.0},
    "M2b-up_b1_m30_s0": {"mechanism": "M2b", "direction": "up", "b": 1.0},
}


def series(n=4, length=T):
    rng = np.random.default_rng(0)
    t = np.arange(length)
    ys = [3 + 2 * np.sin(2 * np.pi * t / 24 + p) + 0.5 * rng.normal(size=t.size) for p in range(n)]
    ys[0][100:105] = np.nan  # a native gap inside the training span
    ys[0][15000:15003] = np.nan
    return ys


def spec_json(tmp_path, stem, intercept=123.0, **extra):
    path = tmp_path / f"{stem}.parquet"  # never written: only the json is needed
    meta = {"dataset": "toy", "m": 0.3, "seed": 0, "span": [16000, T], "params": {"a": intercept},
            **SPECS.get(stem, {}), **extra}
    path.with_suffix(".json").write_text(json.dumps(meta))
    return path


@pytest.mark.parametrize("stem", SPECS)
def test_l17_outside_span_determinism_and_streams(tmp_path, stem):
    ys, path = series(), spec_json(tmp_path, stem)
    rec, diag = masks_like(path, ys, range(4), TRAIN, "train", 0)
    assert diag["l17_pass"], diag
    assert abs(diag["realised_m"] - 0.3) < 0.005 and diag["calib"] == "retro"
    hidden = sum((np.isfinite(y) & ~r)[:12000].sum() for y, r in zip(ys, rec))
    assert hidden / sum(np.isfinite(y[:12000]).sum() for y in ys) == pytest.approx(diag["realised_m"])
    for y, r in zip(ys, rec):
        assert r.shape == y.shape and not r[~np.isfinite(y)].any()
        np.testing.assert_array_equal(r[12000:], np.isfinite(y[12000:]))

    again, _ = masks_like(path, ys, range(4), TRAIN, "train", 0)
    spec_json(tmp_path, stem, intercept=-55.0)
    other_a, _ = masks_like(path, ys, range(4), TRAIN, "train", 0)
    for x, y, z in zip(rec, again, other_a):
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(x, z)
    for role, seed in (("val", 0), ("train", 1)):
        different, _ = masks_like(path, ys, range(4), TRAIN, role, seed)
        assert any((x != y).any() for x, y in zip(rec, different)), (role, seed)


def test_entity_subset_and_empirical_durations(tmp_path):
    ys = series()
    for k in range(0, 12000, 400):
        ys[1][k + 200 : k + 203] = np.nan  # the duration pool: native gaps of length 3 (and one of 5)
    path = spec_json(tmp_path, "M0b_empirical_m30_s0", mechanism="M0b", dur="empirical",
                     dur_pool_rule={"dur_pool_max": 4})
    rec, diag = masks_like(path, ys, [1, 3], VAL, "val", 0, dur_split=TRAIN, dur_entities=[0, 1])
    assert diag["dur_pool"] == {"native_gaps": 31, "dur_pool_max": 4} and diag["fitted"]["dur_pool_max"] == 3
    assert sorted(diag["realised_m_per_entity"]) == [1, 3] and diag["l17_pass"]
    for e in (0, 2):
        np.testing.assert_array_equal(rec[e], np.isfinite(ys[e]))


def test_training_windows_hold_nan_exactly_where_hidden(tmp_path, monkeypatch):
    """train_control.py --masks-from with a fake control: what reaches fit is the generated mask, nothing else."""
    seen = {}

    class Fake:
        def __init__(self, name, device="cpu", **hp):
            self.hp, self.device = hp, type("D", (), {"type": "cpu"})()

        def fit(self, train, val, seed, L, H=None):
            seen.update(train=train, val=val)
            return {"best_val_loss": 0.0, "epochs_run": 1}

        def save(self, directory):
            pass

    monkeypatch.setattr(controls, "get_control", Fake)
    ys, data = series(2, 1500), tmp_path / "toy.parquet"
    io.save_series(ys, data, {"split_index": {"calibration": [0, 800], "val": [800, 1100], "test": [1100, 1500]}})
    path = spec_json(tmp_path, "M2a-up_b1_m30_s0", span=[1100, 1500])
    out = tmp_path / "ctrl"
    args = ["--model", "grud", "--data", str(data), "--masks-from", str(path), "--mask-seed", "3", "--split",
            "calibration", "--val-split", "val", "--L", "24", "--H", "6", "--n-train", "40", "--n-val", "10",
            "--device", "cpu", "--out", str(out)]
    assert _script().main(args) == 0
    ys = io.load_series(data)
    for part, role, split, n, ws in (("train", "train", {"index": [0, 800]}, 40, 0),
                                     ("val", "val", {"index": [800, 1100]}, 10, 1)):
        rec, _ = masks_like(path, ys, [0, 1], split, role, 3)
        wins = sample_windows(ys, 24, 6, split, 6, n, ws, entities=[0, 1])
        hidden = np.stack([~rec[w.entity][w.origin - 24 : w.origin + 6] for w in wins])
        assert hidden.any()
        np.testing.assert_array_equal(np.isnan(seen[part]), hidden)
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert run["mask"] is None and run["mask_seed"] == 3 and run["mask_family"]["mechanism"] == "M2a"
    assert set(run["train_masks"]) == {"train", "val"}
    with pytest.raises(SystemExit):
        _script().main([*args, "--val-mask", str(path)])
    with pytest.raises(SystemExit):
        _script().main([*args, "--mask", str(path)])


def _script():
    spec = importlib.util.spec_from_file_location("train_control", ROOT / "scripts" / "train_control.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_train_control_masks_from_real_control(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("pypots")
    ys, data = series(2, 1500), tmp_path / "toy.parquet"
    io.save_series(ys, data, {"split_index": {"calibration": [0, 1000], "val": [1000, 1500]}})
    out = tmp_path / "ctrl"
    args = ["--model", "grud", "--data", str(data), "--masks-from", str(spec_json(tmp_path, "M2a-up_b1_m30_s0")),
            "--split", "calibration", "--val-split", "val", "--L", "24", "--H", "6", "--n-train", "40", "--n-val", "10",
            "--device", "cpu", "--hp", "epochs=1", "rnn_hidden_size=8", "--out", str(out)]
    assert _script().main(args) == 0
    assert (out / "weights.pt").is_file()


def test_timing_task_masks_from_and_patience(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("pypots")
    ys, data = series(2, 1500), tmp_path / "toy.parquet"
    io.save_series(ys, data, {"split_index": {"calibration": [0, 1000], "val": [1000, 1500]}})
    payload = {"dataset": str(data), "masks_from": str(spec_json(tmp_path, "M2a-up_b1_m30_s0")),
               "train_split": "calibration", "val_split": "val", "L": 24, "H": 6, "n_train": 40, "n_val": 10,
               "n_infer": 8, "epochs": 2, "patience": 1, "controls": ["grud"]}
    df = control_timing_task({"run_id": "r", "config_id": "c", "payload": payload}, "cpu")
    assert list(df.columns) == COLUMNS and (df.status == "ok").all(), df.status.tolist()
