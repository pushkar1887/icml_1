"""Kaggle launcher rendering and the S0 smoke script, on CPU with the reference model (no network)."""

import ast
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("yaml")

from mnarfm import io  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _ops():
    spec = importlib.util.spec_from_file_location("kaggle_ops", ROOT / "scripts" / "kaggle_ops.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("smoke", ["first", "only", "skip"])
def test_launcher_renders(smoke):
    text = _ops().render("units/x.json", "chronos", "a" * 40, smoke)
    ast.parse(text)
    for k in ("{repo}", "{commit}", "{units}", "{extra}", "{smoke}"):
        assert k not in text
    assert f'SMOKE = "{smoke}"' in text


def test_push_dry_run_requests_t4x2(monkeypatch, capsys):
    ops = _ops()
    monkeypatch.setenv("KAGGLE_USERNAME_A1", "someone")
    monkeypatch.setattr(sys, "argv", ["kaggle_ops.py", "push", "--account", "A1", "--units", "units/R001_S2_probe_chronos2.json",
                                      "--extra", "chronos", "--commit", "b" * 40, "--dry-run"])
    ops.main()
    meta = json.loads(capsys.readouterr().out.split("\n# Kaggle")[0])
    assert meta["machine_shape"] == "NvidiaTeslaT4" and meta["slug"].startswith("someone/mnarfm-")


def test_smoke_reference_model(tmp_path):
    rng = np.random.default_rng(0)
    ys = [np.cumsum(rng.standard_normal(2000)) + 50 for _ in range(4)]
    io.save_series(ys, tmp_path / "toy.parquet", {"name": "toy"})
    units = [{"run_id": "R", "config_id": "c", "shard_id": 0,
              "payload": {"model": "naive-gaussian", "dataset": str(tmp_path / "toy.parquet"), "L": 128, "H": 8,
                          "taus": [0.1, 0.5, 0.9]}}]
    (tmp_path / "u.json").write_text(json.dumps(units))
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "smoke_model.py"), "--units", str(tmp_path / "u.json"),
                        "--out", str(tmp_path / "smoke"), "--n", "16", "--n-speed", "32"],
                       capture_output=True, text=True, env={**__import__("os").environ, "MNARFM_FORCE_CPU": "1"})
    assert r.returncode == 0, r.stderr
    rep = json.loads((tmp_path / "smoke" / "smoke.json").read_text())
    c = rep["checks"]
    assert rep["all_pass"], c
    assert c["L6"]["dev"] < 1e-5 and c["identity"]["dev"] < 1e-9 and c["hook_live"]["pass"]
    assert c["cross_gpu"]["pass"] is None
