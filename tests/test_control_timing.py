"""control_timing_task (controls/timing.py): row schema, phases, failure isolation, no files left in the repo."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mnarfm import controls, io, masks  # noqa: E402
from mnarfm.controls.timing import COLUMNS, control_timing_task  # noqa: E402

L, H = 24, 6
BROKEN: set = set()
SEEN: list = []


class Fake:
    """Keeps the two contracts of a real control that matter here: fixed width and point-only levels."""

    def __init__(self, name, device="cpu", **hp):
        self.name, self.hp = name, hp
        self.point_only = name == "saits"

    def fit(self, train, val, seed, L, H=None):
        if self.name in BROKEN:
            raise MemoryError("boom")
        assert np.isnan(train).any()  # the mask reached the training windows
        self.width, self.L, self.H = train.shape[1], L, H
        SEEN.append((self.name, train.shape, H, self.hp))
        return {"epochs_run": self.hp["epochs"]}

    def save(self, directory):
        assert ROOT not in Path(directory).resolve().parents
        (Path(directory) / "weights.pt").write_bytes(b"x")

    def predict_quantiles(self, x, H, taus, batch_size=None):
        assert x.shape[1] == self.L and self.H == H and (not self.point_only or taus == [0.5])
        return np.zeros((len(x), H, len(taus)))

    def impute_quantiles(self, w, taus, batch_size=None):
        assert w.shape[1] == self.width and self.H is None
        q = np.zeros((len(w), w.shape[1], len(taus)))
        q[0] = np.nan
        return q


def make_unit(tmp_path, names, **extra):
    rng = np.random.default_rng(0)
    t = np.arange(1500)
    ys = [3 + 2 * np.sin(2 * np.pi * t / 24 + ph) + 0.2 * rng.normal(size=t.size) for ph in (0.0, 1.0)]
    data, mask = tmp_path / "toy.parquet", tmp_path / "toy_mask.parquet"
    io.save_series(ys, data, {"split_index": {"calibration": [0, 1000], "val": [1000, 1500]}})
    mk = masks.make_masks(ys, "M2a", 0.3, seed=0, direction="up")
    io.save_mask(mk, ys, mask, {"dataset": "toy", "mechanism": "M2a", "direction": "up", "m": 0.3, "seed": 0})
    payload = {"dataset": str(data), "mask": str(mask), "train_split": "calibration", "val_split": "val", "L": L,
               "H": H, "n_train": 40, "n_val": 10, "n_infer": 8, "epochs": 1, "controls": names, "seed": 0, **extra}
    return {"run_id": "r", "config_id": "c", "shard_id": 0, "payload": payload}


def repo_files():
    skip = {".git", "__pycache__", ".pytest_cache", "third_party", "data"}
    return {p for d in ROOT.iterdir() if d.name not in skip and d.is_dir() for p in d.rglob("*")
            if "__pycache__" not in p.parts} | set(ROOT.iterdir()) | set((ROOT / "data" / "tmp").glob("*"))


@pytest.fixture
def fake(monkeypatch):
    BROKEN.clear()
    SEEN.clear()
    monkeypatch.setattr(controls, "get_control", Fake)


def test_rows_phases_and_consistency(tmp_path, fake):
    before = repo_files() - {ROOT / ".pytest_cache"}
    df = control_timing_task(make_unit(tmp_path, ["saits", "grud"]), "cpu")
    assert repo_files() - {ROOT / ".pytest_cache"} == before
    assert list(df.columns) == COLUMNS and (df["status"] == "ok").all(), df["status"].tolist()
    assert list(zip(df["control"], df["phase"])) == [
        ("saits", "fit"), ("saits", "causal"), ("saits", "fit_retro"), ("saits", "retro"),
        ("grud", "fit"), ("grud", "causal")]
    np.testing.assert_allclose(df["seconds_per_1000"], df["seconds"] / df["n"] * 1000)
    assert df.loc[df.phase.str.startswith("fit"), "n"].tolist() == [40, 40, 40]
    assert df.loc[df.phase.isin(["causal", "retro"]), "n"].tolist() == [8, 8, 8]
    assert df.peak_mem_mb.isna().all() and df.loc[df.phase.str.startswith("fit"), "finite_share"].isna().all()
    assert df.loc[df.phase == "retro", "finite_share"].item() == pytest.approx(7 / 8)
    assert [(s[1][1], s[2]) for s in SEEN] == [(L + H, H), (L + 2 * H, None), (L + H, H)]
    assert all(s[3] == {"epochs": 1, "patience": 1} for s in SEEN)


def test_failure_gives_one_row_and_the_loop_continues(tmp_path, fake):
    BROKEN.add("saits")
    df = control_timing_task(make_unit(tmp_path, ["saits", "grud"], retro_after=0, batch_size=4), "cpu")
    assert df.loc[df.control == "saits", "phase"].tolist() == ["fit"]
    assert df.status.iloc[0] == "failed: MemoryError: boom"
    assert df.loc[df.control == "grud", "status"].tolist() == ["ok", "ok"]
    assert SEEN[-1][3]["batch_size"] == 4


def test_masks_from_and_patience(tmp_path, fake):
    unit = make_unit(tmp_path, ["grud"], patience=3, epochs=100)
    stored = control_timing_task(unit, "cpu")
    assert stored[["train_mask_m", "val_mask_m"]].isna().all().all()
    assert COLUMNS[COLUMNS.index("device") + 1 : COLUMNS.index("device") + 3] == ["train_mask_m", "val_mask_m"]
    unit["payload"]["masks_from"] = unit["payload"].pop("mask")
    Path(unit["payload"]["masks_from"]).unlink()  # only the json is needed
    df = control_timing_task(unit, "cpu")
    assert (df.status == "ok").all(), df.status.tolist()
    assert df[["train_mask_m", "val_mask_m"]].sub(0.3).abs().max().max() < 0.03
    assert SEEN[-1][3] == {"epochs": 100, "patience": 3} and df.epochs_run.iloc[0] == 100


def test_real_saits_one_epoch(tmp_path):
    pytest.importorskip("pypots")
    df = control_timing_task(make_unit(tmp_path, ["saits"]), "cpu")
    assert (df.status == "ok").all(), df.status.tolist()
    assert df.phase.tolist() == ["fit", "causal", "fit_retro", "retro"]


def test_scaled_pinball_scores_only_the_kept_points():
    """R027 (decision 9): inference rows carry a WQL-style score against the truth on the kept points only."""
    import numpy as np

    from mnarfm.controls.timing import COLUMNS, scaled_pinball

    y = np.array([[1.0, 2.0, np.nan, 4.0]])
    q = np.repeat(y[..., None], 3, axis=-1)
    q[0, 3] = [3.0, 4.0, 5.0]  # perfect on the first two points; the last point has spread around the truth
    keep = np.array([[True, True, True, False]])
    assert scaled_pinball(q, y, [0.1, 0.5, 0.9], keep) == 0.0  # NaN truth dropped, point 4 not kept
    full = scaled_pinball(q, y, [0.1, 0.5, 0.9], np.ones_like(keep))
    expect = 2 * np.mean([0.1, 0.0, 0.1]) / 3 / np.mean([1.0, 2.0, 4.0])  # pinball at point 4: 0.1, 0, 0.1
    assert abs(full - expect) < 1e-12
    assert COLUMNS[-4:] == ["best_epoch", "best_val_loss", "history", "wql"]
