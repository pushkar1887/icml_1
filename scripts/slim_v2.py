"""Slim a V2 run's outputs where they live (a Kaggle CPU kernel, notebooks/kaggle/aggregate_template.py). CPU only.

    python scripts/slim_v2.py --out-dir <runner out> --run-id R024_S2 --dest <dir> [--log-dir <dir with runner_log>]

Why: a T-fc part file is ~94% its quantile grid ``q`` (H x taus floats per window; R024: 3.3 MB for 2,250 rows), and
``aggregate_v2.load`` drops that column on read. Copying the grids to the laptop is wasted transfer and disk (R024: one
part projected to several GB against 4.5 GB free). The slim keeps every other column of every row, so
``aggregate_v2`` gives the same tables from the slim as from the full output (``tests/test_slim_v2.py``).

Output: ``<dest>/<run_id>/slim_<tfc|tnow>_<dataset>/part-slim.parquet`` (one file per task family and dataset), each row
carrying its runner shard in ``_shard`` (read by ``aggregate_v2.load`` instead of the file name), plus the run's
``runner_log.jsonl`` / ``env.json`` and ``slim_manifest.json`` (files and rows read per task, rows written).
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import pandas as pd


def safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "-" for c in name).replace("__", "_-")


def slim(out_dirs: list[str], run_id: str, dest: str, log_dirs: list[str] | None = None,
         by_model: bool = False) -> dict:
    """``by_model``: one ``part-slim-<model>.parquet`` per model in each group (``aggregate_v2.load`` reads any
    ``part-*.parquet``), so one D1 file stays far below a Release asset's 2 GB at S3's 10,000 windows."""
    groups: dict[tuple[str, str], list[pd.DataFrame]] = defaultdict(list)
    manifest = {"run_id": run_id, "files": defaultdict(int), "rows_in": defaultdict(int), "rows_out": {}, "logs": []}
    files = sorted({f.resolve() for p in out_dirs for f in (Path(p) / run_id).glob("*/part-*.parquet")})
    if not files:
        raise SystemExit(f"no part files of {run_id} under {out_dirs}")
    for f in files:
        x = pd.read_parquet(f)
        if x.empty:
            continue
        task, ds = str(x.config_id.iloc[0]).split("|")[:2]
        family = "tfc" if task.startswith("tfc") else "tnow"
        if family == "tfc" and "q" in x:
            x = x.drop(columns=["q"])
        if "_shard" not in x:
            x["_shard"] = int(f.stem.removeprefix("part-"))
        manifest["files"][task] += 1
        manifest["rows_in"][task] += len(x)
        groups[family, ds].append(x)
    root = Path(dest) / run_id
    for (family, ds), xs in sorted(groups.items()):
        out = root / f"slim_{family}_{ds.replace('@', '-')}"
        out.mkdir(parents=True, exist_ok=True)
        df = pd.concat(xs, ignore_index=True)
        for model, x in (df.groupby("model", sort=True) if by_model else [(None, df)]):
            name = "part-slim.parquet" if model is None else f"part-slim-{safe(str(model))}.parquet"
            x.to_parquet(out / name, compression="zstd", index=False)
        manifest["rows_out"][f"{family}|{ds}"] = len(df)
    seen: dict[str, int] = defaultdict(int)  # numbered across all dirs, so a second --out-dir's log is kept too
    for p in log_dirs if log_dirs is not None else out_dirs:  # the runner's own logs sit beside <run_id>/
        for name in ("runner_log.jsonl", "env.json"):
            for src in sorted(Path(p).rglob(name)):
                i, seen[name] = seen[name], seen[name] + 1
                tgt = Path(dest) / (name if i == 0 else f"{Path(name).stem}_{i}{Path(name).suffix}")
                shutil.copyfile(src, tgt)
                manifest["logs"].append(str(tgt.name))
    manifest = {k: dict(v) if isinstance(v, defaultdict) else v for k, v in manifest.items()}
    (Path(dest) / "slim_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", action="append", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--log-dir", action="append", default=None, help="where runner_log.jsonl lives (default: --out-dir)")
    ap.add_argument("--by-model", action="store_true", help="one part file per model (S3 Release assets)")
    a = ap.parse_args()
    m = slim(a.out_dir, a.run_id, a.dest, a.log_dir, a.by_model)
    print(json.dumps({k: m[k] for k in ("files", "rows_in")}, indent=1))
    print("groups written:", len(m["rows_out"]))


if __name__ == "__main__":
    main()
