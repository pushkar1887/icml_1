"""scripts/slim_v2.py: the slim drops only the T-fc quantile grid, so aggregate_v2 reads the same rows from it.

Law: aggregation is a function of the columns aggregate_v2.load keeps; the slim keeps exactly those (and every row),
so load(full) == load(slim) row for row, with each row's runner shard kept (the cohort receipt depends on it).
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


agg, slim_v2 = _module("aggregate_v2"), _module("slim_v2")


def _write_run(root: Path, run_id: str, mask: str) -> None:
    rng = np.random.default_rng(0)
    for shard in (0, 3):
        for task, ds in (("tfc", "d01_camelsh"), ("tfcmc", "d05_penmanshiel"), ("tnow", "d01_camelsh"),
                         ("tnowretro", "d08_ett@ETTh1")):
            cid = f"{task}|{ds}|M2a-up_b1_m30_s0|model"
            d = root / "out" / run_id / cid.replace("|", "__")
            d.mkdir(parents=True, exist_ok=True)
            if task.startswith("tfc"):
                x = pd.DataFrame({"config_id": cid, "model": "model", "mask": mask, "arm": ["B0-mnar", "B4-full"] * 3,
                                  "entity": 0, "origin": np.arange(6) + 10 * shard, "pl_0.50": rng.random(6),
                                  "q": [rng.random(12).tolist() for _ in range(6)]})
            else:
                x = pd.DataFrame({"config_id": cid, "model": "model", "mask": mask, "arm": "mnar", "entity": 1,
                                  "onset": 100 + shard, "step": np.arange(4), "y": rng.random(4),
                                  "q": [rng.random(9).tolist() for _ in range(4)]})
            x.to_parquet(d / f"part-{shard:05d}.parquet")
    (root / "out" / "runner_log.jsonl").write_text('{"status": "ok"}\n', encoding="utf-8")


def _sorted(df):
    keys = [c for c in ("config_id", "arm", "entity", "origin", "onset", "step", "_shard") if c in df]
    return df.sort_values(keys).reset_index(drop=True)


def test_slim_reads_back_identically_and_keeps_shards(tmp_path):
    mask = str(tmp_path / "M2a-up_b1_m30_s0.parquet")
    Path(mask).with_suffix(".json").write_text(json.dumps({"mechanism": "M2a", "m": 0.3}), encoding="utf-8")
    run_id = "R999"
    _write_run(tmp_path / "full", run_id, mask)
    m = slim_v2.slim([str(tmp_path / "full" / "out")], run_id, str(tmp_path / "slim"))
    assert m["files"] == {"tfc": 2, "tfcmc": 2, "tnow": 2, "tnowretro": 2} and "runner_log.jsonl" in m["logs"]
    assert len(list((tmp_path / "slim" / run_id).glob("*/part-*.parquet"))) == 4  # tfc and tnow x 2 datasets each
    fc_full, now_full = agg.load([str(tmp_path / "full" / "out")], run_id)
    fc_slim, now_slim = agg.load([str(tmp_path / "slim")], run_id)
    assert "q" not in fc_slim and "q" in now_slim
    pd.testing.assert_frame_equal(_sorted(fc_full)[sorted(fc_full)], _sorted(fc_slim)[sorted(fc_full)])
    pd.testing.assert_frame_equal(_sorted(now_full)[sorted(now_full)], _sorted(now_slim)[sorted(now_full)])
    assert set(fc_slim._shard) == {0, 3} and set(now_slim._shard) == {0, 3}


def test_load_keeps_only_the_requested_datasets(tmp_path):
    mask = str(tmp_path / "M2a-up_b1_m30_s0.parquet")
    Path(mask).with_suffix(".json").write_text(json.dumps({"mechanism": "M2a", "m": 0.3}), encoding="utf-8")
    _write_run(tmp_path / "full", "R999", mask)
    fc, now = agg.load([str(tmp_path / "full" / "out")], "R999", {"d01_camelsh"})
    assert set(fc.dataset) == {"d01_camelsh"} and set(now.dataset) == {"d01_camelsh"}
    fc, now = agg.load([str(tmp_path / "full" / "out")], "R999", {"d08_ett@ETTh1"})
    assert fc.empty and set(now.dataset) == {"d08_ett@ETTh1"}


def test_by_dataset_driver_matches_a_single_run(tmp_path, monkeypatch):
    """Two sets aggregated one at a time give the same per-set point estimates as one run over both, and the
    cross-set tables (pooled, h2c) are rebuilt from the concatenation."""
    import sys

    drv = _module("aggregate_v2_by_dataset")
    run_id, arms = "R998", ["B0-mnar", "B0-m0", "B0-m0b", "B4-full"]
    data_dir, root, units = tmp_path / "data_dir", tmp_path / "runner", []
    for k, ds in enumerate(("d06_sepsis", "d07_cgm")):
        agg.io.save_series([np.arange(30.) + k], data_dir / (ds + ".parquet"), {"entities": ["sample"]})
        mask = str(tmp_path / "M0b_m30_s0.parquet")
        Path(mask).with_suffix(".json").write_text(json.dumps({"mechanism": "M0b", "m": 0.3}), encoding="utf-8")
        cid = f"tfc|{ds}|M0b_m30_s0|model"
        out = root / run_id / cid.replace("|", "__")
        out.mkdir(parents=True)
        pd.DataFrame([{"config_id": cid, "model": "model", "mask": mask, "arm": arm, "entity": 0, "origin": 20,
                       "sum_abs_y": 20., "pl_0.50": loss} for arm, loss in zip(arms, (4. + k, 2., 3., 1.))]
                     ).to_parquet(out / "part-00000.parquet")
        units.append({"run_id": run_id, "config_id": cid, "shard_id": 0,
                      "payload": {"L": 5, "H": 1, "taus": [0.5], "arms": arms, "mask": mask}})
    uf = tmp_path / "units.json"
    uf.write_text(json.dumps(units), encoding="utf-8")
    dest = tmp_path / "by"
    monkeypatch.setattr(sys, "argv", ["drv", "--out-dir", str(root), "--run-id", run_id, "--units", str(uf),
                                      "--data-dir", str(data_dir), "--dest", str(dest), "--no-precision"])
    assert drv.main() == 0
    h1 = pd.read_csv(dest / "tables" / "h1.csv").query("term == 'placement'").set_index("dataset").est
    assert h1.to_dict() == {"d06_sepsis": 1., "d07_cgm": 2.}
    assert (dest / "tables" / "pooled.csv").exists() and (dest / "tables" / "cohort.csv").exists()
    assert pd.read_csv(dest / "by_dataset_status.csv").returncode.eq(0).all()


def test_merge_replaces_one_sets_task_rows_only(tmp_path):
    """R024b: d08_ett@ETTh1's T-now rows come from the rerun; its T-fc rows and every other set stay."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("merge_v2_tables", ROOT / "scripts" / "merge_v2_tables.py")
    mt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mt)
    base, patch, dest = tmp_path / "base", tmp_path / "patch", tmp_path / "out"
    for d in (base / "tables", patch / "tables", base / "precision", patch / "precision"):
        d.mkdir(parents=True)
    v = "d08_ett@ETTh1"
    pd.DataFrame({"dataset": [v, v, "d08_ett@ETTm1"], "task": ["tnow", "tfc", "tnow"], "est": [1.0, 2.0, 3.0]}
                 ).to_csv(base / "tables" / "tnow.csv", index=False)
    pd.DataFrame({"dataset": [v, v], "task": ["tnow", "tnowretro"], "est": [10.0, 11.0]}
                 ).to_csv(patch / "tables" / "tnow.csv", index=False)
    pd.DataFrame({"task": ["tfc"], "failed": [0]}).to_csv(base / "tables" / "fallback_coverage.csv", index=False)
    rep = mt.merge(base, patch, dest, v, ["tnow", "tnowretro", "tnowmc"]).set_index("table")
    out = pd.read_csv(dest / "tables" / "tnow.csv")
    assert sorted(out.est) == [2.0, 3.0, 10.0, 11.0]  # ETTh1 tnow 1.0 replaced; its tfc row and ETTm1 kept
    assert rep.loc["tables/tnow", "dropped"] == 1 and rep.loc["tables/tnow", "added"] == 2
    assert pd.read_csv(dest / "tables" / "fallback_coverage.csv").shape == (1, 2)
    assert (dest / "tables" / "pooled.csv").exists() and (dest / "precision" / "precision_h1c.csv").exists()


def test_load_keeps_tnow_rows_after_leak_rows(tmp_path):
    """R029 finding: a slim mixes L22 rows ("leak|...", sorted first) with T-now rows; load must read kinds per row."""
    d = tmp_path / "R9" / "slim_tnow_d01_camelsh"
    d.mkdir(parents=True)
    leak = pd.DataFrame({"config_id": "leak|d01_camelsh|M2a-up_b1_m30_s0|m", "model": "m", "mask": "M2a-up_b1_m30_s0",
                         "arm": "full", "pass": "P1", "max_dev": 0.0, "in_scope": True, "ok": True, "_shard": 0}, index=[0])
    now = pd.DataFrame({"config_id": "tnow|d01_camelsh|M2a-up_b1_m30_s0|m", "model": "m", "mask": "M2a-up_b1_m30_s0",
                        "arm": "mnar", "entity": [0, 1], "onset": 5, "step": 0, "y": [1.0, 2.0],
                        "q": [[0.5] * 9, [1.5] * 9], "_shard": 1})
    pd.concat([leak, now], ignore_index=True).to_parquet(d / "part-slim.parquet", index=False)
    fc, got = agg.load([str(tmp_path)], "R9")
    assert fc.empty and len(got) == 2 and set(got.task) == {"tnow"}
    assert not {"pass", "max_dev", "in_scope", "ok"} & set(got.columns)
