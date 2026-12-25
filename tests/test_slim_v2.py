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
