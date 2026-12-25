import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location("s2_precision", Path(__file__).resolve().parents[1] / "scripts" / "s2_precision.py")
s2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s2)


def test_planted_variance_components():
    rng = np.random.default_rng(3)
    n_ent, k, S = 600, 10, 5
    s_e, s_w, s_m = 0.03, 0.17, 0.3  # variances below: entity, window, mask draw
    var_e, var_w, var_m = s_e, s_w, s_m
    entity = np.repeat(np.arange(n_ent), k)
    window = np.arange(entity.size)
    base = rng.normal(0, np.sqrt(var_e), n_ent)[entity] + rng.normal(0, np.sqrt(var_w), entity.size)
    per = base[:, None] + rng.normal(0, np.sqrt(var_m), (entity.size, S))
    var_window, var_mask, share = s2.mask_share(per.ravel(), np.repeat(window, S))
    assert var_window == pytest.approx(var_e + var_w, rel=0.08)
    assert var_mask == pytest.approx(var_m, rel=0.05)
    assert share == pytest.approx(var_m / (var_e + var_w + var_m), abs=0.02)
    d = per.mean(axis=1)
    total = var_e + var_w + var_m / S
    sd, rho, mde = s2.cluster_mde(d, entity)
    assert sd == pytest.approx(np.sqrt(total), rel=0.04)
    assert rho == pytest.approx(var_e / total, abs=0.03)
    assert mde == pytest.approx(2.8 * np.sqrt(total * (1 + (k - 1) * var_e / total) / d.size), rel=0.08)


def test_icc_truncated_and_undefined():
    assert s2.icc([1., -1., 1., -1.], [0, 0, 1, 1]) == 0.0
    assert np.isnan(s2.icc([1., 2.], [0, 0]))
    assert np.isnan(s2.mask_share([1., 2.], [0, 1])[2])


def test_sample_size_algebra():
    assert s2.SE_TOST == pytest.approx(0.02 / 2.9264, rel=1e-4)
    lo, hi, n = -0.03, 0.05, 1000
    se = (hi - lo) / 3.92
    assert s2.n_needed(n, lo, hi, s2.SE_MDE) == np.ceil(n * (2.8 * se / 0.03) ** 2)
    assert s2.n_needed(n, lo, hi, s2.SE_TOST) == np.ceil(n * (se / s2.SE_TOST) ** 2)
    assert np.isnan(s2.n_needed(n, np.nan, hi, s2.SE_MDE))


def test_h1c_cell_count():
    k = s2.h1c_cells()
    assert k == 44  # (1.96 / atanh 0.3)^2 + 3 = 43.1
    assert 1.96 / np.sqrt(k - 3) <= np.arctanh(0.3) < 1.96 / np.sqrt(k - 4)


def test_cost_rate(tmp_path):
    ref = tmp_path / "windows.json"
    ref.write_text(json.dumps({"x": [[0, i] for i in range(300)]}))
    cid, tn = "tfc|x|m|model", "tnow|x|m|model"
    units = [{"run_id": "R1", "config_id": cid, "shard_id": 0,
              "payload": {"arms": ["a", "b"], "windows": {"ref": str(ref), "key": "x", "lo": 0, "hi": 200}}},
             {"run_id": "R1", "config_id": cid, "shard_id": 1, "payload": {"windows": [[0, 0]] * 100}},
             {"run_id": "R1", "config_id": tn, "shard_id": 0, "payload": {"onsets": [[0, 1, 2]] * 50}}]
    path = tmp_path / "units.json"
    path.write_text(json.dumps(units))
    out = tmp_path / "out" / "R1" / "job"
    out.mkdir(parents=True)
    log = [([cid, 0], "ok", 8.0), ([cid, 1], "failed: x", 1.0), ([cid, 1], "ok", 12.0), ([tn, 0], "failed: y", 3.0)]
    (out / "runner_log.jsonl").write_text("".join(json.dumps({"unit": u, "status": s, "seconds": t}) + "\n"
                                                  for u, s, t in log))
    r = s2.cost_table([tmp_path / "out"], "R1", [path]).set_index("kind")
    assert r.loc["tfc", "window_arms"] == 200 * 2 + 100 * 6
    assert r.loc["tfc", "gpu_seconds"] == 21.0
    assert r.loc["tfc", "s_per_1000"] == pytest.approx(20.0 / 1000 * 1000)
    assert r.loc["tfc", "units_failed"] == 0
    assert r.loc["tnow", "units_failed"] == 1
    assert np.isnan(r.loc["tnow", "s_per_1000"])


def test_end_to_end(tmp_path, monkeypatch):
    agg = s2.agg
    monkeypatch.setattr(agg, "B_BOOT", 60)
    ds, run_id, taus = "d06_sepsis", "R017", [0.1, 0.5, 0.9]
    data = tmp_path / "data"
    rng = np.random.default_rng(0)
    agg.io.save_series([rng.normal(size=200) for _ in range(6)], data / f"{ds}.parquet",
                       {"entities": [str(i) for i in range(6)]})
    root = tmp_path / "runner"
    out = root / run_id / "job"
    out.mkdir(parents=True)
    units, parts, log = [], 0, []
    fc_arms = ["B0-mnar", "B0-m0", "B0-m0b", "B0-offedge", "B4-full"]
    for tag, mech in (("M0", "M0"), ("M2a-up", "M2a")):
        for seed in (0, 1):
            mask = tmp_path / f"{tag}_m30_s{seed}.parquet"
            mask.with_suffix(".json").write_text(json.dumps({"mechanism": mech, "m": 0.3, "entity_std": [1.] * 6}))
            frames = {}
            onsets = [[e, o, 2] for e in range(6) for o in (20, 60)]
            frames["tnow"] = [{"arm": "mnar", "entity": e, "onset": o, "step": s, "t": o + s, "y": rng.normal(),
                               "q": (np.array([-1., 0., 1.]) + rng.normal(0, 0.3)).tolist()}
                              for e, o, _ in onsets for s in range(2)]
            if tag != "M0":
                arms = fc_arms if seed == 0 else fc_arms[:-1]
                frames["tfc"] = [{"arm": a, "entity": e, "origin": o, "sum_abs_y": 5.,
                                  **{f"pl_{t:.2f}": 1 + rng.random() for t in taus}}
                                 for a in arms for e in range(6) for o in range(20, 180, 8)]
            for kind, rows in frames.items():
                cid = f"{kind}|{ds}|{mask.stem}|model"
                pd.DataFrame(rows).assign(config_id=cid, model="model", mask=str(mask), run_id=run_id).to_parquet(
                    out / f"part-{parts:05d}.parquet")
                payload = {"L": 16, "H": 4, "taus": taus, "mask": str(mask)}
                if kind == "tfc":
                    payload.update(arms=arms, windows=[[e, o] for e in range(6) for o in range(20, 180, 8)])
                else:
                    payload.update(onsets=onsets)
                units.append({"run_id": run_id, "config_id": cid, "shard_id": parts, "payload": payload})
                log.append({"unit": [cid, parts], "status": "ok", "seconds": 2.0})
                parts += 1
    (out / "runner_log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log))
    ufile = tmp_path / "units.json"
    ufile.write_text(json.dumps(units))
    caps = tmp_path / "caps.csv"
    caps.write_text(f"dataset,cap\n{ds},1000\n")
    agg_dir, dest = tmp_path / "agg", tmp_path / "precision"
    common = ["--out-dir", str(root), "--units", str(ufile), "--run-id", run_id, "--data-dir", str(data)]
    monkeypatch.setattr(sys, "argv", ["aggregate_v2", *common, "--dest", str(agg_dir)])
    agg.main()
    monkeypatch.setattr(sys, "argv", ["s2_precision", *common, "--agg-dir", str(agg_dir), "--dest", str(dest),
                                      "--caps", str(caps)])
    s2.main()
    h1 = pd.read_csv(dest / "precision_h1.csv")
    assert set(h1.term) == {"total", "amount", "structure", "placement", "edge"}
    assert h1.n_seeds.eq(2).all() and h1.G.eq(6).all() and h1.mde80_boot.gt(0).all()
    assert h1[["sigma_d", "icc", "mask_share", "mde80_cluster", "n_needed_mde3", "n_needed_tost2"]].notna().all().all()
    h2 = pd.read_csv(dest / "precision_h2.csv")
    assert set(h2.measure) == {"delta_z", "U", "L"}
    assert h2.n_onsets.eq(24).all()
    assert np.allclose(h2.mde80_target, h2.mde80 * np.sqrt(24 / 5000))
    h3 = pd.read_csv(dest / "precision_h3.csv")
    assert {"n_events", "n_independent_events", "windows_needed_20", "reachable"} <= set(h3.columns)
    assert h3.n_windows.eq(120).all()
    h1c = pd.read_csv(dest / "precision_h1c.csv")
    assert h1c.cells_pilot.item() == 1 and h1c.cells_needed.item() == 44
    cost = pd.read_csv(dest / "cost.csv").set_index("kind")
    assert cost.loc["tfc", "window_arms"] == 120 * 9
    assert cost.loc["tfc", "s_per_1000"] == pytest.approx(4 / 1080 * 1000)
