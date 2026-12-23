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
    assert c["L6_raw"]["pass"] is None and c["L6_stress"]["pass"] is None


def test_smoke_l6_is_scale_free(tmp_path):
    """R014 canary: on D1 (m3/s, spread ~1e-2) a raw shift a = 3 is ~100 window scales. L6 runs on the model's own
    standardised contexts, so its level / scale ratio is the same on every dataset; L6_raw records the raw one, and
    constant contexts (eps branch, outside the law) are skipped and counted."""
    rng = np.random.default_rng(1)
    ys = [5.0 + 0.01 * np.cumsum(rng.standard_normal(1500)) for _ in range(3)] + [np.full(1500, 2.0)]
    io.save_series(ys, tmp_path / "flow.parquet", {"name": "flow"})
    units = [{"run_id": "R", "config_id": "c", "shard_id": 0,
              "payload": {"model": "naive-gaussian", "dataset": str(tmp_path / "flow.parquet"), "L": 128, "H": 8,
                          "taus": [0.1, 0.5, 0.9]}}]
    (tmp_path / "u.json").write_text(json.dumps(units))
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "smoke_model.py"), "--units", str(tmp_path / "u.json"),
                        "--out", str(tmp_path / "smoke"), "--n", "40", "--n-speed", "32"],
                       capture_output=True, text=True, env={**__import__("os").environ, "MNARFM_FORCE_CPU": "1"})
    assert r.returncode == 0, r.stderr
    c = json.loads((tmp_path / "smoke" / "smoke.json").read_text())["checks"]
    assert c["L6"]["pass"] and c["L6"]["n_constant_skipped"] > 0
    assert c["L6"]["n_windows"] + c["L6"]["n_constant_skipped"] == 40
    assert c["L6"]["max_level_over_scale"] < 5          # (3 + 2*0) / (2*1) = 1.5 on standardised contexts
    assert c["L6_raw"]["max_level_over_scale"] > 50     # (3 + 2*5) / (2 * ~0.05) on the raw ones


def _aggregate():
    spec = importlib.util.spec_from_file_location("aggregate", ROOT / "scripts" / "aggregate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("n_ent", [40, 8])  # entity-paired and gap-independent branches
def test_hmatched_delta_removes_the_history_confound(n_ent):
    """Q16: the error depends on the pre-gap level only (a model miscalibrated given h, no MNAR). M0c-like gaps
    start after high values, M0 gaps anywhere: the raw Δ is far from 0, the h-matched Δ covers 0."""
    import pandas as pd

    agg, rng = _aggregate(), np.random.default_rng(0)

    def arm(n, zpre_mean, mask):
        z = rng.normal(zpre_mean, 1.0, n)
        return pd.DataFrame({"entity": rng.integers(0, n_ent, n), "onset": np.arange(n), "zpre": z,
                             "ez": -0.4 * z + rng.normal(0, 0.3, n), "mask": mask})

    a, b = arm(4000, 1.2, "M0c"), arm(4000, 0.0, "M0")
    d_raw, *_ = agg.delta_mean_ci(a, b, rng)
    d, lo, hi, *_ = agg.delta_hmatched_ci(a, b, rng, B=400)
    assert d_raw < -0.3
    assert abs(d) < 0.05 and lo <= 0 <= hi


def test_tfc_stats_accept_tnow_only_runs():
    """R014 ts-icl: a TNOW-only model leaves no TFC rows and no arm column; the TFC tables must come out empty."""
    import pandas as pd

    agg, rng, taus = _aggregate(), np.random.default_rng(0), [0.1, 0.5, 0.9]
    d_fc = pd.DataFrame(columns=["run_id", "config_id", "model", "mask", "entity", "onset", "q"])
    for f in (agg.tfc_table, agg.tfc_pooled, agg.tfc_contrast):
        assert f(d_fc, taus, rng).empty


@pytest.mark.parametrize("n_ent", [40, 8])  # entity-paired and gap-independent branches
def test_delta_vs_m0_recovers_a_known_shift(n_ent):
    """T-now Δ vs matched M0 (plan §19): a common per-entity offset cancels, the MNAR shift is recovered."""
    import pandas as pd

    agg, rng = _aggregate(), np.random.default_rng(0)

    def arm(shift, mask):
        ent = rng.integers(0, n_ent, 4000)
        offset = np.linspace(-0.5, 0.5, n_ent)[ent]  # model-data baseline bias, shared by both arms
        return pd.DataFrame({"entity": ent, "onset": rng.integers(0, 200, 4000), "mask": mask,
                             "ez": offset + shift + rng.normal(0, 1, 4000)})

    d, lo, hi, kind, p = agg.delta_mean_ci(arm(-0.2, "a"), arm(0.0, "b"), rng)
    assert kind == "entity-cluster"  # paired by the dataset's resampling unit (resample.Cells)
    assert lo < -0.2 < hi and hi < 0 and abs(d + 0.2) < 0.1 and p < 0.05


def test_chronos3_classes_define_predict():
    """R014: Chronos3Small was inserted mid-class, leaving Chronos3 with the abstract predict_quantiles."""
    from mnarfm.models.base import Forecaster
    from mnarfm.models.chronos3 import Chronos3, Chronos3Small

    for cls in (Chronos3, Chronos3Small):
        assert cls.predict_quantiles is not Forecaster.predict_quantiles, cls.__name__
    assert Chronos3Small.model_id == "amazon/chronos-3-small" and Chronos3.model_id == "amazon/chronos-3-base"


def test_tfc_tail_flags_a_tail_only_loss():
    """H3: a loss that grows only on extreme windows shows a large rel_pl90_ext and a small rel_mae_all."""
    import pandas as pd

    agg, rng = _aggregate(), np.random.default_rng(0)
    rows = []
    for e in range(30):
        for o in range(40):
            ext = o < 4
            for arm in ("B0-mnar", "B0-m0"):
                bump = 2.0 if (arm == "B0-mnar" and ext) else 1.0
                rows.append({"config_id": "tfc|dX|M2a-up_m30_s0|m", "mask": "masks/dX/M2a-up_m30_s0.parquet",
                             "model": "m", "arm": arm, "entity": e, "origin": o, "extreme": ext,
                             "ext_up": ext, "ext_lo": False, "pl_0.10": 1.0,
                             "pl_0.50": 1.0 * (1.1 if bump > 1 else 1.0), "pl_0.90": 1.0 * bump})
    t = agg.tfc_tail(pd.DataFrame(rows), [0.1, 0.5, 0.9], rng, B=200)
    r = t.iloc[0]
    assert r.n_extreme == 120 and abs(r.rel_pl90_ext - 1.0) < 1e-9 and r.rel_mae_all < 0.02 and r.H3_holds
    # H3v2 (same scoring rule): 0.9 pinball rises on upper-extreme windows only
    assert abs(r["rel_pl_0.90_upper"] - 1.0) < 1e-9 and abs(r["rel_pl_0.90_ordinary"]) < 1e-9
    assert r.H3v2_up_lo > 0 and r.H3_contrast_lo > 0


def test_tfc_tail_strata_are_exclusive():
    """§7.1: a window with both an upper and a lower extreme is its own stratum ("both"), in neither tail; the
    window-level flags (_w) give the H3v3 contrast on exclusive strata too."""
    import pandas as pd

    agg, rng = _aggregate(), np.random.default_rng(0)
    rows = []
    for e in range(30):
        for o in range(40):
            up, lo = o < 4, 2 <= o < 6  # o in {2, 3}: both extremes
            for arm in ("B0-mnar", "B0-m0"):
                bump = 3.0 if (arm == "B0-mnar" and up and lo) else 1.0  # only mixed windows get worse
                rows.append({"config_id": "tfc|dX|M2a-polar_m30_s0|m", "mask": "masks/dX/M2a-polar_m30_s0.parquet",
                             "model": "m", "arm": arm, "entity": e, "origin": o, "extreme": up,
                             "ext_up": up, "ext_lo": lo, "ext_up_w": up, "ext_lo_w": lo,
                             "pl_0.10": bump, "pl_0.50": 1.0, "pl_0.90": bump})
    r = agg.tfc_tail(pd.DataFrame(rows), [0.1, 0.5, 0.9], rng, B=200).iloc[0]
    assert (r.n_upper, r.n_lower, r.n_both, r.n_ordinary) == (60, 60, 60, 1020)
    assert abs(r["rel_pl_0.90_upper"]) < 1e-9 and abs(r["rel_pl_0.10_lower"]) < 1e-9  # mixed windows excluded
    assert abs(r["rel_pl_0.90_both"] - 2.0) < 1e-9
    assert abs(r.H3v3_up) < 1e-9 and abs(r.H3v3_down) < 1e-9 and r.n_both_w == 60


def test_auth_kind_is_read_from_the_credential_file(tmp_path):
    """2026-12-22: any account may hold a legacy kaggle.json or an API token; the kind comes from the file."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import kaggle_ops

    legacy = tmp_path / "kaggle.json"
    legacy.write_text('{"username": "someone", "key": "0123abcd"}', encoding="utf-8")
    bare = tmp_path / "token.txt"
    bare.write_text("KGAT_dummy_value\n", encoding="utf-8")
    wrapped = tmp_path / "token.json"
    wrapped.write_text('{"api_token": "KGAT_dummy_value"}', encoding="utf-8")
    assert kaggle_ops.auth_kind("A5", str(legacy)) == "json"
    assert kaggle_ops.auth_kind("A1", str(bare)) == "kgat"
    assert kaggle_ops.auth_kind("A1", str(wrapped)) == "kgat"
    assert kaggle_ops._token_text(str(bare)) == "KGAT_dummy_value" == kaggle_ops._token_text(str(wrapped))
    assert kaggle_ops.auth_kind("A2") == "json" and kaggle_ops.auth_kind("A6") == "kgat"  # no file: as before


def test_slug_turns_dots_into_dashes_like_kaggle():
    """R021: Kaggle stored units/v2/R021_s1_timesfm2.5.json's kernel as ...-timesfm2-5; status / pull must use that."""
    from kaggle_ops import slug_for

    assert slug_for("units/v2/R021_s1_timesfm2.5.json", False) == "mnarfm-r021-s1-timesfm2-5"
