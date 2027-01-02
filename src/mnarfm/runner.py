"""Two-GPU (2×T4) work-queue runner (plan.md §12.7).

One worker process per GPU, no model parallelism. Each worker sets CUDA_VISIBLE_DEVICES *before*
anything imports torch, loads its own model replica (via the task's own cache) and pulls work units
from a shared queue. Each unit writes one Parquet part atomically, so a killed session loses at most
one in-flight unit per GPU, and a rerun skips finished units.

A task is a function "package.module:function" with signature ``fn(unit: dict, device: str) ->
pandas.DataFrame``. It must derive all randomness from the unit (seed = hash of run, config, shard),
so the result does not depend on which GPU ran it.

This module never imports torch at import time (only inside a GPU worker, for the peak-memory reading), so it is
safe to import in the parent process.

CUDA out-of-memory: the unit is logged with status "oom", not written, and its worker stops; ``run_units`` reports it
and ``scripts/run_units.py`` exits ``EX_OOM`` (75), so the scheduler (``scripts/sched.py``) requeues the unit and lowers
that GPU's concurrency. Batch sizes are never reduced: a unit's numbers must not depend on what other users run on a
shared GPU (TiRex's bf16 path makes batch shape matter, plan.md §20 R029).
"""

from __future__ import annotations

import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path

EX_OOM = 75  # sysexits.h EX_TEMPFAIL: a unit ran out of GPU memory and was not written; run it again later


@dataclass(frozen=True)
class Unit:
    run_id: str
    config_id: str
    shard_id: int
    payload: dict = field(default_factory=dict, compare=False, hash=False)
    cost: float = 1.0

    def out_path(self, out_dir: Path) -> Path:
        return Path(out_dir) / self.run_id / safe_name(self.config_id) / f"part-{self.shard_id:05d}.parquet"


def safe_name(s: str) -> str:
    """Config ids use '|' as a separator; that is not a legal path character on Windows."""
    return re.sub(r"[^A-Za-z0-9._=-]+", "__", s)


def visible_gpus() -> list[int]:
    """Physical ids of the GPUs this process may use, without importing torch.

    ``nvidia-smi -L`` lists every GPU in the machine and ignores CUDA_VISIBLE_DEVICES. On a shared server
    (8 GPUs, ``CUDA_VISIBLE_DEVICES=2``) that made the smoke test try ``cuda:1`` and would have made
    ``run_units`` start one worker on each of the 8 GPUs. So CUDA_VISIBLE_DEVICES, when set, is the list;
    an empty value means no GPU. Only integer ids are accepted (a UUID list raises).
    """
    if os.environ.get("MNARFM_FORCE_CPU"):
        return []
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env is not None:
        items = [s.strip() for s in env.split(",") if s.strip()]
        if not all(s.isdigit() for s in items):
            raise ValueError(f"CUDA_VISIBLE_DEVICES={env!r}: use integer GPU ids")
        return [int(s) for s in items]
    if shutil.which("nvidia-smi") is None:
        return []
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return list(range(sum(1 for line in out.splitlines() if line.startswith("GPU "))))


def count_gpus() -> int:
    """Number of GPUs this process may use (see visible_gpus)."""
    return len(visible_gpus())


def _resolve(spec: str):
    module, fn = spec.split(":")
    return getattr(importlib.import_module(module), fn)


def _write_atomic(df, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _is_oom(exc: BaseException) -> bool:
    return "out of memory" in str(exc).lower()


def _peak_start():
    """torch, with its CUDA peak-memory counter reset, or None (CPU, no torch, or any failure: a memory read must never
    fail a unit)."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        # reset_peak_memory_stats raises "Invalid device argument" before CUDA and its caching allocator exist
        torch.cuda.init()
        torch.zeros(1, device="cuda:0")
        torch.cuda.reset_peak_memory_stats()
        return torch
    except Exception:  # noqa: BLE001
        return None


def _peak_gib(torch) -> float | None:
    """Peak GPU memory allocated since ``_peak_start``, in GiB."""
    if torch is None:
        return None
    try:
        return round(torch.cuda.max_memory_allocated() / 2**30, 3)
    except Exception:  # noqa: BLE001
        return None


def _set_threads() -> None:
    """torch's CPU threads from MNARFM_TORCH_THREADS (set by scripts/sched.py): torch's default is one thread per core,
    and several workers on a shared 512-thread machine oversubscribe it (plan.md §20 R029: TS-ICL 5x slower)."""
    n = os.environ.get("MNARFM_TORCH_THREADS")
    if not n:
        return
    try:
        import torch
    except ImportError:
        return
    torch.set_num_threads(int(n))


def _worker(gpu: int | None, task_spec: str, queue, out_dir: str, log_path: str) -> int:
    """Pull units until the queue's end marker. Returns 0, 1 (a unit failed) or EX_OOM: a unit ran out of GPU memory,
    and the worker stops there, leaving the rest of the queue to other workers or a rerun."""
    if gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
        device = "cuda:0"
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        device = "cpu"
    _set_threads()
    fn = _resolve(task_spec)
    code = 0
    while True:
        item = queue.get()
        if item is None:
            return code
        unit = Unit(**item)
        t0 = time.time()
        torch = None if gpu is None else _peak_start()
        try:
            df = fn(asdict(unit), device)
            df["gpu"] = -1 if gpu is None else gpu
            _write_atomic(df, unit.out_path(Path(out_dir)))
            status = "ok"
        except Exception as exc:  # noqa: BLE001 - logged and the queue continues
            status = "oom" if _is_oom(exc) else (
                "failed: " + "".join(traceback.format_exception_only(type(exc), exc)).strip())
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"run_id": unit.run_id, "unit": [unit.config_id, unit.shard_id], "gpu": gpu,
                                "status": status, "seconds": round(time.time() - t0, 2),
                                "batch_size": unit.payload.get("batch_size"), "peak_gib": _peak_gib(torch)}) + "\n")
        if status == "oom":
            return code or EX_OOM
        if status != "ok":
            code = 1


def _worker_main(*args) -> None:
    sys.exit(_worker(*args))  # the exit code tells run_units whether a unit failed or ran out of memory


def run_units(units: list[Unit], task_spec: str, out_dir: str | Path, n_gpus: int | None = None) -> dict:
    """Run all unfinished units on up to ``n_gpus`` GPUs (default: all visible; 0 means one CPU worker).

    Returns a summary {"total", "skipped", "queued", "workers", "missing", "oom", "failed"}: ``missing`` units were not
    written; ``oom`` a worker stopped at a CUDA out-of-memory unit; ``failed`` a unit failed (or a worker died).
    """
    import multiprocessing as mp

    out_dir = Path(out_dir)
    pending = [u for u in units if not u.out_path(out_dir).exists()]
    pending.sort(key=lambda u: -u.cost)  # longest first: better balance across the two GPUs
    vis = visible_gpus()
    n = len(vis) if n_gpus is None else min(n_gpus, len(vis))
    gpus: list[int | None] = list(vis[:n]) if n > 0 else [None]
    if not pending:
        return {"total": len(units), "skipped": len(units), "queued": 0, "workers": 0}
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    for u in pending:
        queue.put(asdict(u))
    for _ in gpus:
        queue.put(None)
    log_path = str(out_dir / "runner_log.jsonl")
    out_dir.mkdir(parents=True, exist_ok=True)
    procs = [ctx.Process(target=_worker_main, args=(g, task_spec, queue, str(out_dir), log_path)) for g in gpus]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    queue.cancel_join_thread()  # a worker that stopped at an OOM leaves units queued: do not block exit on them
    missing = sum(1 for u in pending if not u.out_path(out_dir).exists())
    codes = [p.exitcode for p in procs]
    oom = EX_OOM in codes
    return {"total": len(units), "skipped": len(units) - len(pending), "queued": len(pending),
            "workers": len(gpus), "missing": missing, "oom": oom,
            "failed": any(c not in (0, EX_OOM) for c in codes) or (missing > 0 and not oom)}


def merge_parts(out_dir: str | Path, run_id: str):
    """Concatenate all parts of a run into one DataFrame."""
    import pandas as pd

    parts = sorted((Path(out_dir) / run_id).glob("*/part-*.parquet"))
    return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True) if parts else pd.DataFrame()
