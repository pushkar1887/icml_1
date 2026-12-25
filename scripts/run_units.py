"""Run a units file on all visible GPUs (Kaggle 2×T4: two workers) and write env.json.

    python scripts/run_units.py --units units/v1/R001_chronos2.json --out /kaggle/working/out
"""

import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mnarfm.runner import Unit, count_gpus, run_units  # noqa: E402



def env_info(model_name: str) -> dict:
    info = {"python": platform.python_version(), "gpus": count_gpus()}
    try:
        info["commit"] = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        info["nvidia_smi"] = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip()
    except OSError:
        pass
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
    except ImportError:
        pass
    from mnarfm.models import REGISTRY

    info["model"] = model_name
    if model_name not in REGISTRY:  # e.g. the trained-control timing unit (task control_timing, R026): no one model
        return info
    module, cls = REGISTRY[model_name]
    import importlib

    info["missing_path"] = getattr(importlib.import_module(module), cls).missing_path  # plan.md §5.5
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-gpus", type=int, default=None)
    a = ap.parse_args()
    os.chdir(ROOT)  # unit paths are relative to the repo root
    raw = json.loads(Path(a.units).read_text())
    from mnarfm.data import ensure

    for ds in sorted({u["payload"]["dataset"] for u in raw if "dataset" in u["payload"]}):
        ensure(ds)  # licence-restricted sets are rebuilt from source here (hash-checked)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "env.json").write_text(json.dumps(env_info(raw[0]["payload"]["model"]), indent=1))
    units = [Unit(u["run_id"], u["config_id"], u["shard_id"], u["payload"], u.get("cost", 1.0)) for u in raw]
    # one queue for T-fc and T-now: each worker loads its model replica once
    summary = run_units(units, "mnarfm.tasks:dispatch_task", out, n_gpus=a.n_gpus)
    print(summary, flush=True)
    if summary.get("missing"):
        sys.exit(f"{summary['missing']} units failed; see {out / 'runner_log.jsonl'}")


if __name__ == "__main__":
    main()
