"""scripts/server_publish.py: what reaches GitHub is exactly what the server produced, and nothing outside its folder.

Checks (no network): per-model slims keep every row (aggregate_v2.load reads them as it reads one slim per group);
each manifest entry's sha256 and size match its file and a corrupted download is caught; asset names map back to
paths; the branch rule refuses paths outside results/v2/server/ and files >= 50 MB; a unit run by two batches is
flagged; a token file readable by others is refused.
"""

import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pub, agg = _module("server_publish"), _module("aggregate_v2")


def _runner_out(root: Path, run_id: str, shards=(0, 1)) -> Path:
    rng = np.random.default_rng(0)
    for shard in shards:
        for model in ("chronos2", "moirai2"):
            cid = f"tfc|d01_camelsh|M2a-up_b1_m30_s0|{model}"
            d = root / run_id / cid.replace("|", "__")
            d.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"config_id": cid, "model": model, "mask": "M2a-up_b1_m30_s0",
                          "arm": ["B0-mnar", "B4-full"] * 3, "entity": 0, "origin": np.arange(6) + 10 * shard,
                          "pl_0.50": rng.random(6), "q": [rng.random(4).tolist() for _ in range(6)]}
                         ).to_parquet(d / f"part-{shard:05d}.parquet", index=False)
    (root / "runner_log.jsonl").write_text('{"unit": 0, "ok": true}\n', encoding="utf-8")
    return root


def test_build_splits_by_model_and_keeps_every_row(tmp_path):
    out = _runner_out(tmp_path / "out", "R9")
    m, rec, files = pub.build([out], "R9", "s0-g2", tmp_path / "work")
    names = sorted(n for n, _ in files)
    assert names == ["slim_tfc_d01_camelsh__part-slim-chronos2.parquet", "slim_tfc_d01_camelsh__part-slim-moirai2.parquet"]
    assert sum(a["rows"] for a in m["assets"]) == 24 == m["rows_out"]["tfc|d01_camelsh"]
    assert (rec / "runner_log.jsonl").is_file() and (rec / "env.txt").is_file()
    full = agg.load([str(out)], "R9")[0]
    slim = agg.load([str(tmp_path / "work")], "R9")[0]
    cols = [c for c in full.columns if c != "q"]
    key = ["model", "_shard", "origin", "arm"] if "_shard" in full else ["model", "origin", "arm"]
    pd.testing.assert_frame_equal(full[cols].sort_values(key).reset_index(drop=True),
                                  slim[cols].sort_values(key).reset_index(drop=True), check_like=True)


def test_manifest_checksums_catch_corruption(tmp_path):
    out = _runner_out(tmp_path / "out", "R9")
    m, _, files = pub.build([out], "R9", "b", tmp_path / "work")
    dl = tmp_path / "dl" / "b" / "R9"
    for name, f in files:
        tgt = dl / pub.asset_rel(name)
        tgt.parent.mkdir(parents=True, exist_ok=True)
        tgt.write_bytes(f.read_bytes())
    assert pub.verify_assets(m, dl) == []
    first = dl / pub.asset_rel(files[0][0])
    first.write_bytes(first.read_bytes()[:-1] + b"\0")
    assert pub.verify_assets(m, dl) == [f"checksum {files[0][0]}"]


def test_asset_names_round_trip():
    rel = "slim_tnow_d08_ett-ETTh1/part-slim-tabpfn-ts.parquet"
    assert pub.asset_rel(pub.asset_name(rel)) == rel and "/" not in pub.asset_name(rel)


def test_branch_rule():
    ok = [("results/v2/server/R9/b/manifest.json", 10), ("results/v2/server/R9/b/old.txt", -1)]
    assert pub.bad_paths(ok) == []
    assert pub.bad_paths([("plan.md", 10)]) == ["plan.md"]
    assert pub.bad_paths([("src/mnarfm/runner.py", -1)]) == ["src/mnarfm/runner.py"]
    assert pub.bad_paths([("results/v2/server/R9/b/x.parquet", 50 * 1024 * 1024)]) != []
    assert pub.bad_paths([("results/v2/serverX/a", 1)]) != []


def test_unit_in_two_batches_is_flagged(tmp_path):
    for batch, shards in (("g2", (0, 1)), ("g3", (1, 2))):
        out = _runner_out(tmp_path / f"out_{batch}", "R9", shards)
        _, _, files = pub.build([out], "R9", batch, tmp_path / f"work_{batch}")
        for name, f in files:
            tgt = tmp_path / "dl" / batch / "R9" / pub.asset_rel(name)
            tgt.parent.mkdir(parents=True, exist_ok=True)
            tgt.write_bytes(f.read_bytes())
    twice = pub.overlap(tmp_path / "dl", "R9")
    assert [k[1] for k in twice] == [1, 1] and {k[0].split("|")[-1] for k in twice} == {"chronos2", "moirai2"}


def test_work_dir_guard(tmp_path):
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "keep.txt").write_text("x")
    with pytest.raises(SystemExit):
        pub.build([_runner_out(tmp_path / "out", "R9")], "R9", "b", tmp_path / "work")
    assert (tmp_path / "work" / "keep.txt").is_file()


@pytest.mark.skipif(os.name != "posix", reason="file modes are POSIX")
def test_token_file_must_be_private(tmp_path):
    f = tmp_path / "gh_token"
    f.write_text("dummy\n")
    f.chmod(0o644)
    with pytest.raises(SystemExit):
        pub.read_token(f)
    f.chmod(0o600)
    assert pub.read_token(f) == "dummy"


def test_other_run_ids_in_the_out_dir_are_reported(tmp_path):
    """R029: the out dir held R027_S2 and R027c_S2; a publish of one must name the other, not drop it silently."""
    for rid, n in (("R1", 2), ("R1c", 3)):
        for i in range(n):
            (tmp_path / rid / f"cfg{i}").mkdir(parents=True)
            (tmp_path / rid / f"cfg{i}" / "part-00000.parquet").write_bytes(b"x")
    (tmp_path / "empty_dir").mkdir()
    (tmp_path / "runner_log.jsonl").write_text("{}")
    assert pub.other_runs([tmp_path], "R1") == {"R1c": 3}
    assert pub.other_runs([tmp_path], "R1c") == {"R1": 2}


def test_rclone_is_mnar_ics_own_binary_config_and_cache():
    """Never an rclone or config from the shared account's home (the user's folder rule, plan.md §12.4)."""
    cmd = pub.rclone("lsd", "gdrive:")
    assert cmd[0] == str(pub.BASE / "bin" / "rclone")
    assert cmd[cmd.index("--config") + 1] == str(pub.BASE / "secrets" / "rclone.conf")
    assert cmd[cmd.index("--cache-dir") + 1] == str(pub.BASE / "cache" / "rclone")
    assert cmd[-2:] == ["lsd", "gdrive:"]
    assert pub.BASE == pub.ROOT.parent
