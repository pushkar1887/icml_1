"""Run a units file on all visible GPUs (Kaggle 2×T4: two workers) and write env.json.

    python scripts/run_units.py --units units/v1/R001_chronos2.json --out /kaggle/working/out

Exit code: 0 every unit written; 75 (EX_TEMPFAIL) the only missing units ran out of GPU memory (or were not reached
after one did), so the scheduler (scripts/sched.py) runs them again later; 1 a unit failed.

MNARFM_RUN_OUT: the run folder. Units are built before it exists, so trained controls' scoring units name their
checkpoints as ``${MNARFM_RUN_OUT}/controls/...``; the scheduler sets it, and a manual run takes --out (absolute).
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mnarfm.runner import EX_OOM, Unit, count_gpus, run_units  # noqa: E402


def env_info(model_name: str) -> dict:
    info = {"python": platform.python_version(), "python_executable": sys.executable, "gpus": count_gpus()}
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


def ensure_all(datasets: list[str]) -> None:
    """ensure() each dataset, one process at a time: the scheduler starts several run_units at once, and two processes
    fetching or rebuilding the same missing set would write one file together (neither the release download nor
    io.save_series is atomic). The lock file sits in the temporary folder, which the scheduler keeps inside the base
    folder (TMPDIR)."""
    if not datasets:
        return
    from mnarfm.data import ensure

    try:
        import fcntl
    except ImportError:  # Windows: the laptop never builds data (mnarfm.data._laptop_guard)
        fcntl = None
    with open(Path(tempfile.gettempdir()) / "mnarfm-ensure.lock", "a") as lock:
        if fcntl is not None:
            fcntl.flock(lock, fcntl.LOCK_EX)
        for ds in datasets:
            ensure(ds)  # licence-restricted sets are rebuilt from source here (hash-checked)


def exit_code(summary: dict) -> int:
    """0, EX_OOM (requeue: only out-of-memory units are missing) or 1 (a unit failed), from run_units' summary."""
    if not summary.get("missing"):
        return 0
    return 1 if summary.get("failed") else EX_OOM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-gpus", type=int, default=None)
    a = ap.parse_args()
    os.chdir(ROOT)  # unit paths are relative to the repo root
    raw = json.loads(Path(a.units).read_text())
    ensure_all(sorted({u["payload"]["dataset"] for u in raw if "dataset" in u["payload"]}))
    out = Path(a.out)
    os.environ.setdefault("MNARFM_RUN_OUT", str(out.resolve()))  # before the workers start: they inherit it
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f"env.json.{os.getpid()}.tmp"  # several jobs share a run folder (scripts/sched.py): replace, never mix
    tmp.write_text(json.dumps(env_info(raw[0]["payload"]["model"]), indent=1))
    os.replace(tmp, out / "env.json")
    units = [Unit(u["run_id"], u["config_id"], u["shard_id"], u["payload"], u.get("cost", 1.0)) for u in raw]
    # one queue for T-fc and T-now: each worker loads its model replica once
    summary = run_units(units, "mnarfm.tasks:dispatch_task", out, n_gpus=a.n_gpus)
    print(summary, flush=True)
    code = exit_code(summary)
    if code:
        why = "out of GPU memory, to run again" if code == EX_OOM else "failed"
        print(f"{summary['missing']} units not written ({why}); see {out / 'runner_log.jsonl'}", file=sys.stderr)
    sys.exit(code)


if __name__ == "__main__":
    main()
