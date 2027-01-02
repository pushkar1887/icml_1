#!/usr/bin/env python3
"""R030 stage 1: the lab-server checks of S3's machinery (plan.md §20 R030, parts C-F) in one command.

    nohup <repo>/.venv/bin/python -u <repo>/scripts/r030_check.py > <base>/logs/R030_check.nohup 2>&1 &
    <repo>/.venv/bin/python <repo>/scripts/r030_check.py --dry-run     # the plan only (GPUs, specs, commands)
        --parts D,F     only these parts (default C,D,E,F; always run in that order)
        --redo          run the selected parts again (their old run folders move to runs/R030/old/, nothing deleted)

base = the folder that holds the repository (MNARFM_BASE overrides; anything else is refused); every file this writes,
and every file the jobs write (run folders, logs, caches), is inside it. Results: <base>/runs/R030/summary.md (one line
per check: PASS / FAIL and the key number), summary.json, parts/<P>.json; run folders <base>/runs/R030/<out>/; logs
<base>/logs/R030/. Exit 0 only if every selected part passed. Progress is saved as it goes: a part with a result file is
skipped on a rerun (unless --redo), an interrupted part resumes (the scheduler's outputs are on disk; part F keeps its
crash-test phase in parts/F.state.json). To stop everything: kill this process, then
``sched.py abort <spec> --config <base>/runs/R030/specs/<part>_overlay.yaml`` for the spec that was running.

Parts (laws, predictions and pass rules: plan.md §20 R030):
  C  environments: scripts/envs.py check, else build, for every server family (configs/families.yaml less tabpfn,
     Kaggle-only; --families overrides); then tests/test_controls_resume.py in <base>/envs/controls on a GPU (pytest
     installed there first if missing). Pass: every family's check passes; the tests pass, none skipped for missing
     upstream dependencies.
  D  cross-GPU identity: ~100 of R030_trial's units (every model) on the two GPUs with the most free memory (one spec
     each, gpus [i] / [j]); every part file compared with its twin: same columns, same NaN pattern, max |d| = 0.
  E  CPU threads: 40 TS-ICL units (R027_ts-icl.json) at threads unset / 16 / 8 / 4 on one GPU, then 40 ar-kalman units
     (R027_chronos2.json; the CPU lane) at cpu_threads 1 / 2 / 4; one job per setting, one setting after another.
     Seconds per unit, speed-up of 8 vs unset (prediction >= 2x), outputs equal across settings (TS-ICL max relative
     |d| <= 1e-6, classical <= 1e-12); recommends threads_max and cpu_threads.
  F  scheduler trial (configs/sched/R030_trial.yaml, every GPU) with a crash: at >= 30% done one worker's process group
     gets SIGKILL, then the scheduler gets SIGKILL; relaunch; at >= 60% `sched.py stop`; relaunch to the end. Checks:
     every unit written; no unit with two "ok" log lines; outputs equal D's run A where both hold a unit (max |d| = 0);
     cpu_models units ran with gpu null and GPU models' units on a GPU; our workers per GPU grew; every path the
     scheduler was given is inside base.

Safety: only pids from this run's claim files (the job wrapper, a session leader, checked by start time and command
line) or this process's own children are signalled.
"""

from __future__ import annotations

import argparse
import calendar
import functools
import importlib.util
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mnarfm.runner import Unit  # noqa: E402  (no torch at import)

PARTS = ("C", "D", "E", "F")
TRIAL = "configs/sched/R030_trial.yaml"
DEFAULTS = "configs/sched/defaults.yaml"
FAMILIES = "configs/families.yaml"
KAGGLE_ONLY = {"tabpfn"}  # §19 2027-01-02: TabPFN-TS runs on Kaggle A1 only
D_UNITS = 100
E_UNITS = 40
TSICL_UNITS, CLASSICAL_UNITS, CLASSICAL_MODEL = "units/v2/R027_ts-icl.json", "units/v2/R027_chronos2.json", "ar-kalman"
TSICL_THREADS = ("unset", 16, 8, 4)
CPU_THREADS = (1, 2, 4)
TOL_TSICL, TOL_CLASSICAL = 1e-6, 1e-12
IGNORE_COLS = ("gpu",)  # the runner writes the physical GPU id (-1 on CPU) into every row: differs by construction
F_KILL_AT, F_STOP_AT = 0.30, 0.60
POLL_S = 5
THREAD_VARS = ("MNARFM_TORCH_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
               "NUMEXPR_NUM_THREADS")


# ---------------------------------------------------------------- small helpers

def utc(t: float | None = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() if t is None else t))


def parse_utc(s: str) -> float:
    return float(calendar.timegm(time.strptime(s, "%Y-%m-%dT%H:%M:%SZ")))


def inside(path, base) -> bool:
    p, b = Path(path).resolve(), Path(base).resolve()
    return p == b or b in p.parents


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def read_jsonl(path) -> list[dict]:
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
    except OSError:
        pass
    return out


def load_yaml(path):
    import yaml

    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def pid_start(pid: int) -> str | None:
    """A live process's start time (/proc/<pid>/stat field 22), as scripts/sched.py; None: gone, zombie, no /proc."""
    try:
        f = Path(f"/proc/{int(pid)}/stat").read_text().rsplit(")", 1)[1].split()
    except (OSError, IndexError, ValueError):
        return None
    return None if f[0] in ("Z", "X") else f[19]


def pid_alive(pid, start) -> bool:
    now = pid_start(pid)
    return now is not None and (start is None or now == start)


def cmdline(pid: int) -> str:
    try:
        return Path(f"/proc/{int(pid)}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
    except OSError:
        return ""


def loadavg() -> float | None:
    try:
        return round(os.getloadavg()[0], 1)
    except (OSError, AttributeError):
        return None


def rel_out(u: dict) -> str:
    """A unit's output file relative to its run folder (runner.Unit.out_path)."""
    return Unit(u["run_id"], u["config_id"], int(u["shard_id"])).out_path(Path(".")).as_posix()


def ukey(u: dict) -> tuple:
    return (u["run_id"], u["config_id"], int(u["shard_id"]))


@functools.lru_cache(maxsize=None)
def _script(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_script_r030", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- base folder, GPUs

def resolve_base(arg: str | None = None, repo: Path = ROOT, environ=None) -> Path:
    """The repository's parent, or MNARFM_BASE; any other folder is refused (Pushkar: everything stays in MNAR_IC)."""
    environ = os.environ if environ is None else environ
    parent = Path(repo).resolve().parent
    allowed = {parent} | ({Path(environ["MNARFM_BASE"]).resolve()} if environ.get("MNARFM_BASE") else set())
    base = Path(arg).resolve() if arg else Path(environ.get("MNARFM_BASE") or parent).resolve()
    if base not in allowed:
        raise SystemExit(f"refusing: base {base} is neither the repository's parent ({parent}) nor MNARFM_BASE")
    if base == Path(base.anchor):
        raise SystemExit(f"refusing: base {base} is a file-system root")
    return base


def query_gpus(run=subprocess.run, environ=None) -> list[dict]:
    """nvidia-smi's GPUs (restricted to CUDA_VISIBLE_DEVICES when set, as scripts/sched.py's probe)."""
    environ = os.environ if environ is None else environ
    out = run(["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.used,memory.free",
               "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=60, check=True).stdout
    rows = []
    for line in out.splitlines():
        c = [x.strip() for x in line.split(",")]
        if len(c) >= 6 and c[0].isdigit():
            rows.append({"index": int(c[0]), "uuid": c[1], "name": c[2], "total_mb": float(c[3]),
                         "used_mb": float(c[4]), "free_mb": float(c[5])})
    vis = environ.get("CUDA_VISIBLE_DEVICES")
    if vis is not None:
        keep = {int(s) for s in vis.split(",") if s.strip().isdigit()}
        rows = [r for r in rows if r["index"] in keep]
    return rows


def most_free(gpus: list[dict], k: int) -> list[dict]:
    """The k GPUs with the most free memory (ties: lower index)."""
    return sorted(gpus, key=lambda g: (-g["free_mb"], g["index"]))[:k]


# ---------------------------------------------------------------- context

@dataclass
class Ctx:
    repo: Path
    base: Path
    dry: bool = False
    smi: Callable[[], list] = query_gpus
    max_hours: float = 6.0
    families: list | None = None
    home: Path = field(init=False)  # <base>/runs/R030: summary, parts, specs, units, run folders
    logs: Path = field(init=False)  # <base>/logs/R030

    def __post_init__(self):
        self.repo, self.base = Path(self.repo).resolve(), Path(self.base).resolve()
        self.home, self.logs = self.base / "runs" / "R030", self.base / "logs" / "R030"
        for p in (self.home, self.logs):
            self.guard(p)

    def guard(self, p) -> Path:
        if not inside(p, self.base):
            raise SystemExit(f"refusing: {Path(p).resolve()} is outside the base folder {self.base}")
        return Path(p)

    def run_dir(self, out: str) -> Path:
        return self.guard(self.home / out)

    def say(self, msg: str) -> None:
        line = f"{utc()} {msg}"
        print(line, flush=True)
        if not self.dry:
            self.logs.mkdir(parents=True, exist_ok=True)
            with open(self.logs / "driver.log", "a", encoding="utf-8") as f:
                f.write(line + "\n")

    def child_env(self, drop=(), extra=None) -> dict:
        """os.environ with HOME, XDG_*, pip / uv caches, TMPDIR and the model caches inside <base>/cache."""
        env = {k: v for k, v in os.environ.items() if k not in drop and k != "PYTHONPATH"}
        envs = _script("envs")
        cache = envs.cache_env(self.base)
        for k, v in cache.items():
            if os.path.isabs(v):
                self.guard(v)
                Path(v).mkdir(parents=True, exist_ok=True)
        env.update(cache)
        env["MNARFM_BASE"] = str(self.base)
        env.update(extra or {})
        return env


def knobs(ctx: Ctx) -> dict:
    return load_yaml(ctx.repo / DEFAULTS) or {}


def overlay_doc(ctx: Ctx, **extra) -> dict:
    """Scheduler knobs for every R030 run: the base, run folders under runs/R030, job logs under logs/R030."""
    return {"base": str(ctx.base), "runs_root": str(ctx.home), "logs_root": str(ctx.logs), **extra}


def spec_doc(name: str, units: Path, gpus=None) -> dict:
    t = {"name": "units", "units": str(units)}
    if gpus is not None:
        t["gpus"] = [int(g) for g in gpus]
    return {"name": name, "out": name, "tasks": [t]}


def sched_argv(ctx: Ctx, verb: str, specs, overlay: Path) -> list[str]:
    return [sys.executable, "-u", str(ctx.repo / "scripts" / "sched.py"), verb, *map(str, specs), "--config",
            str(overlay)]


# ---------------------------------------------------------------- units

def load_units(ctx: Ctx, rel: str, match: str | None = None, model: str | None = None) -> list[dict]:
    pat = re.compile(match) if match else None
    units = json.loads((ctx.repo / rel).read_text(encoding="utf-8"))
    return [u for u in units if (pat is None or pat.search(u["config_id"]))
            and (model is None or u["payload"]["model"] == model)]


def trial_units(ctx: Ctx) -> list[dict]:
    """Every unit of configs/sched/R030_trial.yaml (its units files filtered by each task's match)."""
    out = []
    for t in load_yaml(ctx.repo / TRIAL)["tasks"]:
        out += load_units(ctx, t["units"], t.get("match"))
    return out


def spread(units: list[dict], k: int) -> list[dict]:
    """k units evenly spaced over the sorted list (deterministic; all of them if there are k or fewer)."""
    s = sorted(units, key=ukey)
    if len(s) <= k:
        return s
    return [s[round(i * (len(s) - 1) / (k - 1))] for i in range(k)] if k > 1 else s[:1]


def per_model(units: list[dict], total: int) -> list[dict]:
    """About ``total`` units covering every model equally."""
    models = sorted({u["payload"]["model"] for u in units})
    k = math.ceil(total / len(models))
    return [u for m in models for u in spread([u for u in units if u["payload"]["model"] == m], k)]


def families_info(ctx: Ctx):
    from mnarfm import families as F

    fams = F.load(ctx.repo / FAMILIES)
    gpu_fn = getattr(F, "needs_gpu", None) or (
        lambda m, fs: m not in fs[F.family_of(m, fs)].get("cpu_models", []))
    return fams, (lambda m: gpu_fn(m, fams))


# ---------------------------------------------------------------- comparing outputs

def _matrix(s):
    """A column as a 2-D float array (numbers, booleans, lists of numbers; None -> a NaN row), or None (compare as
    text: strings, dates, ragged lists)."""
    import numpy as np
    import pandas as pd

    if pd.api.types.is_bool_dtype(s) or (pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_complex_dtype(s)):
        return s.to_numpy(dtype=float, na_value=np.nan).reshape(-1, 1)
    if s.dtype != object:
        return None
    rows, width = [], None
    for v in s:
        if v is None or (isinstance(v, float) and math.isnan(v)):
            rows.append(None)
            continue
        if isinstance(v, (list, tuple, np.ndarray)):
            try:
                a = np.asarray(v, dtype=float).ravel()
            except (TypeError, ValueError):
                return None
            if width is not None and a.size != width:
                return None
            width = a.size
            rows.append(a)
            continue
        return None
    width = 1 if width is None else width
    return np.vstack([np.full(width, np.nan) if r is None else r for r in rows]) if rows else np.zeros((0, width))


def compare_frames(a, b, ignore=IGNORE_COLS) -> dict:
    """Two outputs of one unit: same columns (less ``ignore``), rows, NaN pattern; max |d| and max relative |d|
    (|d| over the column's largest magnitude) over numeric cells; text cells must match exactly."""
    import numpy as np

    r = {"columns": True, "rows": True, "nan_mismatch": 0, "text_mismatch": 0, "shape_mismatch": 0, "max_abs": 0.0,
         "max_rel": 0.0, "problems": []}
    ca, cb = [c for c in a.columns if c not in ignore], [c for c in b.columns if c not in ignore]
    if set(ca) != set(cb):
        r["columns"] = False
        r["problems"].append(f"columns differ: only A {sorted(set(ca) - set(cb))}, only B {sorted(set(cb) - set(ca))}")
    if len(a) != len(b):
        r["rows"] = False
        r["problems"].append(f"rows {len(a)} vs {len(b)}")
        return r
    for c in (x for x in ca if x in set(cb)):
        xa, xb = _matrix(a[c]), _matrix(b[c])
        if xa is None or xb is None:
            n = int((a[c].astype(str).to_numpy() != b[c].astype(str).to_numpy()).sum())
            if n:
                r["text_mismatch"] += n
                r["problems"].append(f"{c}: {n} cells differ")
            continue
        if xa.shape != xb.shape:
            r["shape_mismatch"] += 1
            r["problems"].append(f"{c}: shape {xa.shape} vs {xb.shape}")
            continue
        na, nb = np.isnan(xa), np.isnan(xb)
        n = int((na != nb).sum())
        if n:
            r["nan_mismatch"] += n
            r["problems"].append(f"{c}: NaN pattern differs in {n} cells")
        both = ~na & ~nb
        da, db = xa[both], xb[both]
        if not da.size:
            continue
        with np.errstate(invalid="ignore"):
            d = np.where(da == db, 0.0, np.abs(da - db))
        m = float(np.nanmax(d)) if d.size else 0.0
        fin = np.concatenate([np.abs(da[np.isfinite(da)]), np.abs(db[np.isfinite(db)])])
        scale = float(fin.max()) if fin.size else 0.0
        rel = 0.0 if m == 0 else (m / scale if scale > 0 else math.inf)
        r["max_abs"], r["max_rel"] = max(r["max_abs"], m), max(r["max_rel"], rel)
    return r


def frames_equal(r: dict, rel_tol: float | None = None) -> bool:
    shape_ok = r["columns"] and r["rows"] and not (r["nan_mismatch"] or r["text_mismatch"] or r["shape_mismatch"])
    return shape_ok and (r["max_abs"] == 0 if rel_tol is None else r["max_rel"] <= rel_tol)


def compare_runs(dir_a: Path, dir_b: Path, model_of: dict, rel_tol: float | None = None,
                 extra_in_a: bool = True) -> dict:
    """Every expected part file (``model_of``: path relative to the run folder -> model) and, with ``extra_in_a``, every
    other part file present in A, against the same path in B. Exact (max |d| = 0) unless ``rel_tol``."""
    import pandas as pd

    rels = dict(model_of)
    if extra_in_a and Path(dir_a).is_dir():
        for p in Path(dir_a).glob("*/*/part-*.parquet"):
            rels.setdefault(p.relative_to(dir_a).as_posix(), "(not expected)")
    models: dict[str, dict] = {}
    problems, ok = [], True
    for rel, m in sorted(rels.items()):
        s = models.setdefault(m, {"files": 0, "equal": 0, "missing_a": 0, "missing_b": 0, "max_abs": 0.0,
                                  "max_rel": 0.0})
        pa, pb = Path(dir_a) / rel, Path(dir_b) / rel
        if not pa.exists() or not pb.exists():
            s["missing_a" if not pa.exists() else "missing_b"] += 1
            ok = False
            if len(problems) < 20:
                problems.append(f"{rel}: missing in {'A' if not pa.exists() else 'B'}")
            continue
        r = compare_frames(pd.read_parquet(pa), pd.read_parquet(pb))
        s["files"] += 1
        s["max_abs"], s["max_rel"] = max(s["max_abs"], r["max_abs"]), max(s["max_rel"], r["max_rel"])
        if frames_equal(r, rel_tol):
            s["equal"] += 1
        else:
            ok = False
            if len(problems) < 20:
                problems.append(f"{rel}: " + ("; ".join(r["problems"]) or f"max |d| {r['max_abs']:.3g}"))
    if "(not expected)" in models:
        ok = False
    compared = sum(s["files"] for s in models.values())
    return {"equal": ok and compared > 0, "compared": compared, "models": models, "problems": problems}


# ---------------------------------------------------------------- runner_log.jsonl and events.jsonl

def ok_counts(lines: list[dict], keys=None) -> dict:
    """Number of "ok" lines per unit key (run_id, config_id, shard); restricted to ``keys`` when given."""
    n: dict = {}
    for r in lines:
        try:
            k = (r["run_id"], r["unit"][0], int(r["unit"][1]))
        except (KeyError, IndexError, TypeError, ValueError):
            continue
        if r.get("status") == "ok" and (keys is None or k in keys):
            n[k] = n.get(k, 0) + 1
    return n


def double_ok(lines: list[dict], keys=None) -> list:
    return sorted(k for k, v in ok_counts(lines, keys).items() if v > 1)


def lane_check(lines: list[dict], model_of_key: dict, needs_gpu) -> dict:
    """cpu_models units must log gpu null, GPU models' units a GPU index (the last ok line of each unit)."""
    last = {}
    for r in lines:
        try:
            k = (r["run_id"], r["unit"][0], int(r["unit"][1]))
        except (KeyError, IndexError, TypeError, ValueError):
            continue
        if r.get("status") == "ok" and k in model_of_key:
            last[k] = r.get("gpu")
    out = {"cpu_units": 0, "cpu_on_cpu": 0, "gpu_units": 0, "gpu_on_gpu": 0, "violations": []}
    for k, g in sorted(last.items()):
        if needs_gpu(model_of_key[k]):
            out["gpu_units"] += 1
            out["gpu_on_gpu"] += g is not None
        else:
            out["cpu_units"] += 1
            out["cpu_on_cpu"] += g is None
        if (g is None) == needs_gpu(model_of_key[k]) and len(out["violations"]) < 10:
            out["violations"].append(f"{k[1]} shard {k[2]}: gpu {g}")
    out["pass"] = out["cpu_on_cpu"] == out["cpu_units"] and out["gpu_on_gpu"] == out["gpu_units"]
    return out


def workers_over_time(events: list[dict]) -> dict:
    """Our running jobs per GPU over time from events.jsonl (launch / adopt add a job, finish / release end it); CPU
    jobs (gpu null) are counted under "cpu"."""
    live: dict[str, object] = {}
    peak: dict[str, int] = {}
    first_two: float | None = None
    t0 = None
    guard: dict[str, int] = {}
    for e in events:
        ev, job = e.get("ev"), e.get("job")
        try:
            t = parse_utc(e["t"])
        except (KeyError, ValueError):
            continue
        t0 = t if t0 is None else t0
        if ev in ("launch", "adopt") and job is not None:
            live[job] = "cpu" if e.get("gpu") is None else str(e["gpu"])
        elif ev in ("finish", "release"):
            live.pop(job, None)
        elif ev == "guard":
            guard[e.get("verdict", "?")] = guard.get(e.get("verdict", "?"), 0) + 1
        counts: dict[str, int] = {}
        for g in live.values():
            counts[g] = counts.get(g, 0) + 1
        for g, n in counts.items():
            peak[g] = max(peak.get(g, 0), n)
            if g != "cpu" and n >= 2 and first_two is None:
                first_two = t - t0
    gpu_peak = {g: n for g, n in peak.items() if g != "cpu"}
    return {"peak": dict(sorted(peak.items())), "grew": any(n >= 2 for n in gpu_peak.values()),
            "first_two_s": first_two, "guard": guard}


def config_paths_inside(ctx: Ctx, overlay: dict) -> list[str]:
    """The scheduler's roots, job-environment paths and family interpreters (defaults.yaml + overlay, placeholders
    expanded as scripts/sched.py does) that fall outside base."""
    cfg = knobs(ctx)
    cfg.update(overlay)
    base = Path(cfg.get("base") or ctx.repo.parent)

    def ex(s, **kw):
        for k, v in {"repo": ctx.repo, "base": base, **kw}.items():
            s = str(s).replace("{" + k + "}", str(v))
        return s

    roots = {k: ex(cfg[k]) for k in ("runs_root", "logs_root", "cache_root")}
    paths = dict(roots)
    paths.update({f"env.{k}": ex(v, cache=roots["cache_root"]) for k, v in (cfg.get("env") or {}).items()})
    paths["python"] = ex(cfg["python"], family="x")
    return [f"{k}={v}" for k, v in paths.items() if os.path.isabs(v) and not inside(v, ctx.base)]


# ---------------------------------------------------------------- running the scheduler

class Sched:
    """A scheduler process: our child, or (after a driver restart) the live one recorded in the run folder."""

    def __init__(self, popen=None, pid=None, start=None):
        self.popen, self.pid, self.start = popen, (popen.pid if popen else pid), start

    def alive(self) -> bool:
        return self.popen.poll() is None if self.popen else pid_alive(self.pid, self.start)

    def wait(self, timeout_s: float) -> tuple[bool, int | None]:
        """(finished, exit code: None if not our child)."""
        end = time.time() + timeout_s
        while self.alive():
            if time.time() > end:
                return False, None
            time.sleep(POLL_S)
        return True, (self.popen.returncode if self.popen else None)


def live_scheduler(run_dirs) -> Sched | None:
    for rd in run_dirs:
        lock = read_json(Path(rd) / "sched" / "scheduler.json")
        if lock and pid_alive(lock["pid"], lock.get("start")) and "sched.py" in cmdline(lock["pid"]):
            return Sched(pid=int(lock["pid"]), start=lock.get("start"))
    return None


def start_sched(ctx: Ctx, argv, log: str, run_dirs, drop=()) -> Sched:
    found = live_scheduler(run_dirs)
    if found:
        ctx.say(f"adopting the running scheduler pid {found.pid} on {[str(r) for r in run_dirs]}")
        return found
    ctx.say(f"start: {shlex.join(map(str, argv))}  (log {ctx.logs / (log + '.log')})")
    ctx.logs.mkdir(parents=True, exist_ok=True)
    with open(ctx.logs / f"{log}.log", "ab") as fh:
        p = subprocess.Popen(argv, cwd=ctx.repo, env=ctx.child_env(drop=drop), stdin=subprocess.DEVNULL, stdout=fh,
                             stderr=subprocess.STDOUT, start_new_session=True)
    return Sched(popen=p)


def run_sched(ctx: Ctx, specs, overlay: Path, log: str, run_dirs, drop=()) -> dict:
    """Start (or adopt) a scheduler and wait for it; after --max-hours it is aborted."""
    s = start_sched(ctx, sched_argv(ctx, "run", specs, overlay), log, run_dirs, drop)
    done, rc = s.wait(ctx.max_hours * 3600)
    if not done:
        ctx.say(f"timeout after {ctx.max_hours} h: aborting {specs}")
        for sp in specs:
            subprocess.run(sched_argv(ctx, "abort", [sp], overlay), cwd=ctx.repo, env=ctx.child_env())
        s.wait(300)
    return {"finished": done, "rc": rc}


def write_plan_files(ctx: Ctx, files: dict) -> None:
    import yaml

    for p, obj in files.items():
        p = ctx.guard(Path(p))
        p.parent.mkdir(parents=True, exist_ok=True)
        text = yaml.safe_dump(obj, sort_keys=False) if p.suffix == ".yaml" else json.dumps(obj, indent=1)
        p.write_text(text, encoding="utf-8")


# ---------------------------------------------------------------- plans (what --dry-run prints)

def server_families(ctx: Ctx) -> list[str]:
    fams, _ = families_info(ctx)
    return ctx.families or [f for f in fams if f not in KAGGLE_ONLY]


def pytest_pin(ctx: Ctx) -> str | None:
    try:
        text = (ctx.repo / "configs" / "pins" / "chronos.txt").read_text(encoding="utf-8")
    except OSError:
        return None
    m = re.search(r"(?m)^\s*pytest==([^\s#]+)", text)
    return m.group(1) if m else None


def env_python(ctx: Ctx, fam: str) -> Path:
    return ctx.base / "envs" / fam / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def plan_C(ctx: Ctx, gpus: list[dict]) -> dict:
    envs = [sys.executable, str(ctx.repo / "scripts" / "envs.py")]
    fams = server_families(ctx)
    py, pin = env_python(ctx, "controls"), pytest_pin(ctx)
    req = f"pytest=={pin}" if pin else "pytest"
    install = (["uv", "pip", "install", "--python", str(py), req] if shutil.which("uv")
               else [str(py), "-m", "pip", "install", req])
    g = most_free(gpus, 1)
    return {"part": "C", "families": fams, "gpu": g[0]["index"] if g else None,
            "commands": {"check": [envs + ["check", f] for f in fams], "build (if the check fails)":
                         [envs + ["build", f] for f in fams],
                         "pytest (if missing)": [install],
                         "tests": [[str(py), "-m", "pytest", "-o", "addopts=", "-q", "-rs",
                                    "tests/test_controls_resume.py"]]},
            "pytest": req + ("" if pin else " (latest: configs/pins/chronos.txt pins no pytest)"),
            "error": None if g else "no GPU visible"}


def plan_D(ctx: Ctx, gpus: list[dict]) -> dict:
    two = most_free(gpus, 2)
    sub = per_model(trial_units(ctx), D_UNITS)
    units_path = ctx.home / "units" / "D_subset.json"
    specs, files = [], {units_path: sub}
    for label, g in zip("AB", two):
        sp = ctx.home / "specs" / f"R030_gpu{label}.yaml"
        files[sp] = spec_doc(f"R030_gpu{label}", units_path, [g["index"]])
        specs.append(sp)
    overlay = ctx.home / "specs" / "D_overlay.yaml"
    files[overlay] = overlay_doc(ctx)
    models: dict[str, int] = {}
    for u in sub:
        models[u["payload"]["model"]] = models.get(u["payload"]["model"], 0) + 1
    return {"part": "D", "gpus": [(g["index"], g["name"], round(g["free_mb"])) for g in two], "units": len(sub),
            "models": models, "files": files, "specs": specs, "overlay": overlay,
            "command": sched_argv(ctx, "run", specs, overlay),
            "error": None if len(two) == 2 else f"needs two GPUs, {len(two)} visible"}


def plan_E(ctx: Ctx, gpus: list[dict]) -> dict:
    g = most_free(gpus, 1)
    ts = spread(load_units(ctx, TSICL_UNITS), E_UNITS)
    cl = spread(load_units(ctx, CLASSICAL_UNITS, model=CLASSICAL_MODEL), E_UNITS)
    tsp, clp = ctx.home / "units" / "E_tsicl.json", ctx.home / "units" / "E_classical.json"
    files, runs = {tsp: ts, clp: cl}, []
    one_job = {"units_per_chunk": E_UNITS, "chunk_minutes": 10 ** 6}  # one job per setting: no concurrent workers
    kn = knobs(ctx)
    have_cpu_knob = "cpu_threads" in kn
    drop = tuple(sorted(set(THREAD_VARS) | set(kn.get("thread_env") or [])))  # "unset" = none in the job's env
    for k in TSICL_THREADS:
        name = f"R030_thr_{k}"
        ov = overlay_doc(ctx, **one_job, **({"thread_env": []} if k == "unset" else {"threads": k}))
        runs.append({"group": "tsicl", "setting": k, "name": name, "units": ts,
                     "spec": ctx.home / "specs" / f"{name}.yaml",
                     "overlay": ctx.home / "specs" / f"{name}_overlay.yaml",
                     "spec_doc": spec_doc(name, tsp, [g[0]["index"]] if g else None), "overlay_doc": ov,
                     "drop": drop})
    for k in CPU_THREADS:
        name = f"R030_cthr_{k}"
        runs.append({"group": "classical", "setting": k, "name": name, "units": cl,
                     "spec": ctx.home / "specs" / f"{name}.yaml",
                     "overlay": ctx.home / "specs" / f"{name}_overlay.yaml",
                     "spec_doc": spec_doc(name, clp), "overlay_doc": overlay_doc(ctx, **one_job, cpu_threads=k),
                     "drop": drop})
    for r in runs:
        files[r["spec"]], files[r["overlay"]] = r["spec_doc"], r["overlay_doc"]
        r["command"] = sched_argv(ctx, "run", [r["spec"]], r["overlay"])
    return {"part": "E", "gpu": g[0]["index"] if g else None, "files": files, "runs": runs,
            "cpu_threads_knob": have_cpu_knob, "error": None if g else "no GPU visible",
            "notes": [] if have_cpu_knob else ["configs/sched/defaults.yaml has no cpu_threads knob yet: the classical "
                                               "runs will fail until the scheduler's CPU lane is merged"]}


def plan_F(ctx: Ctx) -> dict:
    overlay = ctx.home / "specs" / "F_overlay.yaml"
    spec = ctx.repo / TRIAL
    return {"part": "F", "spec": spec, "overlay": overlay, "files": {overlay: overlay_doc(ctx)},
            "run_dir": ctx.run_dir(load_yaml(spec).get("out", "R030_trial")),
            "command": sched_argv(ctx, "run", [spec], overlay),
            "stop": sched_argv(ctx, "stop", [spec], overlay), "units": len(trial_units(ctx)), "error": None}


def dry_run_text(ctx: Ctx, parts) -> str:
    try:
        gpus = ctx.smi()
    except (OSError, subprocess.SubprocessError) as e:
        gpus = []
        print(f"(nvidia-smi unavailable: {e}; GPU choices below are empty)")
    out = [f"base {ctx.base}; results {ctx.home}; logs {ctx.logs}", "GPUs: " + (", ".join(
        f"{g['index']} {g['name']} {g['free_mb'] / 1024:.1f}/{g['total_mb'] / 1024:.1f} GiB free" for g in gpus)
        or "none")]
    import yaml

    def files(fs):
        for p, obj in fs.items():
            if Path(p).suffix == ".yaml":
                out.append(f"  write {p}:\n    " + yaml.safe_dump(obj, sort_keys=False).strip().replace("\n", "\n    "))
            else:
                out.append(f"  write {p} ({len(obj)} units)")

    for p in parts:
        pl = {"C": lambda: plan_C(ctx, gpus), "D": lambda: plan_D(ctx, gpus), "E": lambda: plan_E(ctx, gpus),
              "F": lambda: plan_F(ctx)}[p]()
        out.append(f"== part {p}" + (f"  (cannot run: {pl['error']})" if pl.get("error") else ""))
        if p == "C":
            out.append(f"  families {', '.join(pl['families'])}; tests on GPU {pl['gpu']}; {pl['pytest']}")
            for what, cmds in pl["commands"].items():
                out += [f"  {what}: {shlex.join(c)}" for c in cmds]
        elif p == "D":
            out.append(f"  GPUs {pl['gpus']}; {pl['units']} units {pl['models']}")
            files(pl["files"])
            out.append(f"  run: {shlex.join(map(str, pl['command']))}")
        elif p == "E":
            out.append(f"  GPU {pl['gpu']} for TS-ICL; classical on the CPU lane")
            out += [f"  note: {n}" for n in pl["notes"]]
            files(pl["files"])
            out += [f"  run ({r['group']} {r['setting']}): {shlex.join(map(str, r['command']))}" for r in pl["runs"]]
        else:
            files(pl["files"])
            out.append(f"  run in the background: {shlex.join(map(str, pl['command']))}  ({pl['units']} units)")
            out.append(f"  at >= {F_KILL_AT:.0%}: SIGKILL one worker's process group, then the scheduler; relaunch;"
                       f" at >= {F_STOP_AT:.0%}: {shlex.join(map(str, pl['stop']))}; relaunch to the end")
    return "\n".join(out)


# ---------------------------------------------------------------- parts

def check(name: str, ok: bool, detail: str) -> dict:
    return {"name": name, "pass": bool(ok), "detail": detail}


def _run_logged(ctx: Ctx, argv, log: str, **kw) -> SimpleNamespace:
    """Run a command with its output streamed into <logs>/<log>.log (a long build shows progress there); returns its
    exit code and the output it wrote."""
    f = ctx.logs / f"{log}.log"
    ctx.say(f"run: {shlex.join(map(str, argv))}  (log {f})")
    f.parent.mkdir(parents=True, exist_ok=True)
    with open(f, "ab") as fh:
        fh.write(f"$ {shlex.join(map(str, argv))}\n".encode())
        fh.flush()
        start = fh.tell()
        rc = subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT, **kw).returncode
    with open(f, "rb") as fh:
        fh.seek(start)
        out = fh.read().decode(errors="replace")
    with open(f, "a", encoding="utf-8") as fh:
        fh.write(f"\n[exit {rc}]\n")
    return SimpleNamespace(returncode=rc, stdout=out)


def part_C(ctx: Ctx, state: dict) -> dict:
    pl = plan_C(ctx, ctx.smi())
    checks, env = [], ctx.child_env()
    for fam, chk, bld in zip(pl["families"], pl["commands"]["check"], pl["commands"]["build (if the check fails)"]):
        if _run_logged(ctx, chk, f"C_{fam}", cwd=ctx.repo, env=env).returncode == 0:
            checks.append(check(f"environment {fam}", True, "built before; pin and import checks pass"))
            continue
        b = _run_logged(ctx, bld, f"C_{fam}", cwd=ctx.repo, env=env).returncode
        c = _run_logged(ctx, chk, f"C_{fam}", cwd=ctx.repo, env=env).returncode
        checks.append(check(f"environment {fam}", b == 0 and c == 0,
                            f"built (exit {b}); pin and import checks exit {c}; log {ctx.logs / f'C_{fam}.log'}"))
    py = env_python(ctx, "controls")
    if not py.exists() or pl["gpu"] is None:
        checks.append(check("controls resume tests", False, f"not run: {'no GPU' if py.exists() else f'no {py}'}"))
        return {"checks": checks}
    note = "pytest already there"
    if _run_logged(ctx, [str(py), "-m", "pytest", "--version"], "C_tests", cwd=ctx.repo, env=env).returncode:
        r = _run_logged(ctx, pl["commands"]["pytest (if missing)"][0], "C_tests", cwd=ctx.repo, env=env).returncode
        c = _run_logged(ctx, [sys.executable, str(ctx.repo / "scripts" / "envs.py"), "check", "controls"], "C_tests",
                        cwd=ctx.repo, env=env)
        note = f"installed {pl['pytest']} (exit {r}); controls pins and imports after it: exit {c.returncode}"
        checks.append(check("controls env after the pytest install", r == 0 and c.returncode == 0, note))
    t = _run_logged(ctx, pl["commands"]["tests"][0], "C_tests", cwd=ctx.repo,
                    env=ctx.child_env(extra={"CUDA_VISIBLE_DEVICES": str(pl["gpu"])}))
    counts = {k: int(v) for v, k in re.findall(r"(\d+) (passed|failed|skipped|errors?|xfailed|xpassed)", t.stdout)}
    skips = [ln.strip() for ln in t.stdout.splitlines() if ln.startswith("SKIPPED")]
    upstream = [s for s in skips if "upstream dependencies absent" in s]
    ok = t.returncode == 0 and counts.get("passed", 0) > 0 and not upstream
    checks.append(check("controls resume tests (real networks, GPU)", ok,
                        f"GPU {pl['gpu']}: {counts.get('passed', 0)} passed, {counts.get('failed', 0)} failed, "
                        f"{counts.get('skipped', 0)} skipped ({len(upstream)} for missing upstream dependencies); "
                        f"exit {t.returncode}; {note}"))
    return {"checks": checks, "data": {"skips": skips[:30], "counts": counts}}


def _archive_foreign(ctx: Ctx, state: dict, outs) -> list[str]:
    """On a part's first start, run folders left by something else (e.g. a manual R030_trial run) move to old/."""
    moved = []
    if state.get("started"):
        return moved
    for o in outs:
        d = ctx.run_dir(o)
        if live_scheduler([d]):
            raise SystemExit(f"a scheduler is running on {d} (not started by this check): stop it first")
        if d.exists() and any(d.iterdir()):
            dst = ctx.guard(ctx.home / "old" / f"{o}-{time.strftime('%Y%m%dT%H%M%S')}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            d.rename(dst)
            moved.append(f"{d} -> {dst}")
    return moved


def part_D(ctx: Ctx, state: dict) -> dict:
    if state.get("plan"):  # a resumed part keeps its GPUs and units
        pl = {"specs": [Path(p) for p in state["plan"]["specs"]], "overlay": Path(state["plan"]["overlay"]),
              "gpus": state["plan"]["gpus"], "error": None}
    else:
        pl = plan_D(ctx, ctx.smi())
        if pl["error"]:
            return {"checks": [check("cross-GPU identity", False, pl["error"])]}
        moved = _archive_foreign(ctx, state, ["R030_gpuA", "R030_gpuB"])
        write_plan_files(ctx, pl["files"])
        state.update(started=utc(), moved=moved, plan={"specs": [str(p) for p in pl["specs"]],
                                                       "overlay": str(pl["overlay"]), "gpus": pl["gpus"]})
        save_state(ctx, "D", state)
    sub = json.loads((ctx.home / "units" / "D_subset.json").read_text(encoding="utf-8"))
    a, b = ctx.run_dir("R030_gpuA"), ctx.run_dir("R030_gpuB")
    res = run_sched(ctx, pl["specs"], pl["overlay"], "D_sched", [a, b])
    model_of = {rel_out(u): u["payload"]["model"] for u in sub}
    cmp = compare_runs(a, b, model_of)
    _, needs_gpu = families_info(ctx)
    per = "; ".join(f"{m}{'' if m == '(not expected)' or needs_gpu(m) else ' (CPU lane)'} {s['equal']}/"
                    f"{s['files'] + s['missing_a'] + s['missing_b']} equal, max |d| {s['max_abs']:.3g}"
                    for m, s in cmp["models"].items())
    done_a = sum((a / r).exists() for r in model_of)
    done_b = sum((b / r).exists() for r in model_of)
    gpus = " vs ".join(f"{i} ({n})" for i, n, _ in pl["gpus"])
    return {"checks": [
        check("runs complete", done_a == done_b == len(model_of) and res["finished"],
              f"A {done_a}/{len(model_of)}, B {done_b}/{len(model_of)} units written; scheduler exit {res['rc']}"),
        check("cross-GPU identity", cmp["equal"], f"GPUs {gpus}: {per}"
              + (f"; first problems: {cmp['problems'][:3]}" if cmp["problems"] else ""))],
        "data": {"compare": cmp, "gpus": pl["gpus"], "sched": res}}


def _timing(lines: list[dict], keys: set) -> dict:
    import statistics

    s = [float(r.get("seconds") or 0) for r in lines if r.get("status") == "ok"
         and (r.get("run_id"), (r.get("unit") or [None])[0], int((r.get("unit") or [0, 0])[1])) in keys]
    return {"n": len(s), "median_s": round(statistics.median(s), 3) if s else None,
            "mean_s": round(sum(s) / len(s), 3) if s else None}


def recommend(timings: dict) -> object:
    """The fastest setting by median seconds per unit; a smaller value within 5% of it wins (leaves CPUs to others)."""
    known = {k: v["median_s"] for k, v in timings.items() if isinstance(k, int) and v.get("median_s")}
    if not known:
        return None
    best = min(known.values())
    return min(k for k, v in known.items() if v <= best * 1.05)


def part_E(ctx: Ctx, state: dict) -> dict:
    pl = plan_E(ctx, ctx.smi()) if "gpu_fixed" not in state else None
    if pl is not None:
        if pl["error"]:
            return {"checks": [check("CPU threads", False, pl["error"])]}
        moved = _archive_foreign(ctx, state, [r["name"] for r in pl["runs"]])
        write_plan_files(ctx, pl["files"])
        state.update(started=utc(), moved=moved, gpu_fixed=pl["gpu"])
        save_state(ctx, "E", state)
    else:  # resumed: the spec files written at the first start keep its GPU
        pl = plan_E(ctx, [{"index": state["gpu_fixed"], "name": "", "free_mb": 0, "total_mb": 0}])
    timings: dict = {"tsicl": {}, "classical": {}}
    runs_state = state.setdefault("runs", {})
    for r in pl["runs"]:
        d = ctx.run_dir(r["name"])
        if r["group"] == "classical" and not pl["cpu_threads_knob"]:
            runs_state[r["name"]] = {"skipped": "no cpu_threads knob in configs/sched/defaults.yaml"}
            continue
        if not runs_state.get(r["name"], {}).get("finished"):
            load = loadavg()
            res = run_sched(ctx, [r["spec"]], r["overlay"], f"E_{r['name']}", [d], drop=r["drop"])
            runs_state[r["name"]] = {**res, "load_at_start": load}
            save_state(ctx, "E", state)
        keys = {ukey(u) for u in r["units"]}
        t = _timing(read_jsonl(d / "runner_log.jsonl"), keys)
        t["written"] = sum((d / rel_out(u)).exists() for u in r["units"])
        t["load_at_start"] = runs_state[r["name"]].get("load_at_start")
        timings[r["group"]][r["setting"]] = t
    checks = []
    for group, ref, tol, knob, label in (("tsicl", "unset", TOL_TSICL, "threads_max", "TS-ICL"),
                                         ("classical", 1, TOL_CLASSICAL, "cpu_threads", CLASSICAL_MODEL)):
        runs = [r for r in pl["runs"] if r["group"] == group]
        tm = timings[group]
        if not tm:
            checks.append(check(f"{label} threads", False, "not run: " + "; ".join(
                runs_state.get(r["name"], {}).get("skipped", "?") for r in runs[:1])))
            continue
        complete = all(tm.get(r["setting"], {}).get("written") == len(r["units"]) for r in runs)
        worst, problems = 0.0, []
        for r in runs:
            if r["setting"] == ref:
                continue
            c = compare_runs(ctx.run_dir(runs[0]["name"]), ctx.run_dir(r["name"]),
                             {rel_out(u): u["payload"]["model"] for u in r["units"]}, rel_tol=tol)
            worst = max([worst] + [s["max_rel"] for s in c["models"].values()])
            problems += [f"{r['setting']}: {p}" for p in c["problems"][:2]] if not c["equal"] else []
        speeds = ", ".join(f"{k} {v['median_s']}" for k, v in tm.items())
        rec = recommend(tm)
        extra = ""
        if group == "tsicl" and tm.get("unset", {}).get("median_s") and tm.get(8, {}).get("median_s"):
            x = tm["unset"]["median_s"] / tm[8]["median_s"]
            extra = f"; 8 vs unset {x:.2f}x (prediction >= 2x: {'met' if x >= 2 else 'not met'})"
        checks.append(check(f"{label} threads (timing)", complete,
                            f"median s/unit {speeds}{extra}; recommend {knob} = {rec}"
                            + ("" if complete else "; some runs incomplete")))
        checks.append(check(f"{label} outputs equal across threads", complete and not problems and worst <= tol,
                            f"max relative |d| {worst:.3g} (pass <= {tol:g})"
                            + (f"; {problems[:3]}" if problems else "")))
    return {"checks": checks, "data": {"timings": {g: {str(k): v for k, v in t.items()} for g, t in timings.items()},
                                       "gpu": state.get("gpu_fixed"),
                                       "recommend": {"threads_max": recommend(timings["tsicl"]),
                                                     "cpu_threads": recommend(timings["classical"])}}}


def kill_one_worker(ctx: Ctx, run_dir: Path, timeout_s: float = 900) -> dict | None:
    """SIGKILL the process group of one running GPU units job of this run (its wrapper leads the group), chosen from
    the claim files; checked by start time, command line and group id before the signal."""
    end = time.time() + timeout_s
    claims = run_dir / "sched" / "claims"
    while time.time() < end:
        for cf in sorted(claims.glob("*.json")):
            c, p = read_json(cf), read_json(cf.with_suffix(".pid"))
            if not (c and p and c.get("kind") == "units" and c.get("gpu") is not None):
                continue
            pid = int(p["pid"])
            if not pid_alive(pid, p.get("start")) or "_exec" not in cmdline(pid) or c["id"] not in cmdline(pid):
                continue
            if os.getpgid(pid) != pid:
                continue
            os.killpg(pid, signal.SIGKILL)
            ctx.say(f"F: SIGKILL to worker group {pid} (job {c['id']}, GPU {c['gpu']}, "
                    f"{len(c.get('units') or [])} units)")
            return {"job": c["id"], "pid": pid, "gpu": c["gpu"], "units": c.get("units") or [], "t": utc()}
        time.sleep(POLL_S)
    return None


def kill_scheduler(ctx: Ctx, s: Sched) -> dict | None:
    if not s.alive() or "sched.py" not in (cmdline(s.pid) if os.name == "posix" else "sched.py"):
        return None
    os.kill(s.pid, signal.SIGKILL)
    if s.popen:
        s.popen.wait()
    s.wait(60)
    ctx.say(f"F: SIGKILL to scheduler {s.pid}")
    return {"pid": s.pid, "t": utc()}


def part_F(ctx: Ctx, state: dict) -> dict:
    pl = plan_F(ctx)
    rd = pl["run_dir"]
    units = trial_units(ctx)
    rels = [rel_out(u) for u in units]

    def frac() -> float:
        return sum((rd / r).exists() for r in rels) / len(rels)

    def wait_frac(s: Sched, f: float) -> bool:
        end = time.time() + ctx.max_hours * 3600
        while time.time() < end:
            if frac() >= f:
                return True
            if not s.alive():
                return frac() >= f
            time.sleep(POLL_S)
        return False

    if not state.get("started"):
        state["moved"] = _archive_foreign(ctx, state, [rd.name])
        write_plan_files(ctx, pl["files"])
        state.update(started=utc(), t_start=time.time(), phase="start", notes=[])
        save_state(ctx, "F", state)
    if state["phase"] == "start":
        s = start_sched(ctx, pl["command"], "F_sched_1", [rd])
        if wait_frac(s, F_KILL_AT) and s.alive():
            state["killed_worker"] = kill_one_worker(ctx, rd)
            time.sleep(POLL_S * 3)  # the scheduler sees the lost job (or the next one adopts and reaps it)
            state["killed_scheduler"] = kill_scheduler(ctx, s)
        else:
            state["notes"].append(f"the run ended before {F_KILL_AT:.0%} was reached: no crash exercised")
            s.wait(ctx.max_hours * 3600)
        state["phase"] = "killed"
        save_state(ctx, "F", state)
    if state["phase"] == "killed":
        s = start_sched(ctx, pl["command"], "F_sched_2", [rd])
        if wait_frac(s, F_STOP_AT) and s.alive():
            r = _run_logged(ctx, pl["stop"], "F_stop", cwd=ctx.repo, env=ctx.child_env())
            state["stop"] = {"at": round(frac(), 3), "rc": r.returncode, "t": utc()}
            done, rc = s.wait(ctx.max_hours * 3600)
            state["stop"].update(exited=done, sched_rc=rc)
        else:
            state["notes"].append(f"the run ended before {F_STOP_AT:.0%}: stop not exercised")
            s.wait(ctx.max_hours * 3600)
        state["phase"] = "stopped"
        save_state(ctx, "F", state)
    if state["phase"] == "stopped":
        res = run_sched(ctx, [pl["spec"]], pl["overlay"], "F_sched_3", [rd])
        state.update(phase="done", final=res)
        save_state(ctx, "F", state)
    return f_checks(ctx, state, units, rd, pl)


def f_checks(ctx: Ctx, state: dict, units: list[dict], rd: Path, pl: dict) -> dict:
    rels = {rel_out(u): u for u in units}
    missing = [r for r in rels if not (rd / r).exists()]
    lines = read_jsonl(rd / "runner_log.jsonl")
    keys = {ukey(u) for u in units}
    counts = ok_counts(lines, keys)
    dbl = double_ok(lines, keys)
    zero = sum(1 for k in keys if counts.get(k, 0) == 0)
    # equal to part D's run A where both hold a unit
    a = ctx.run_dir("R030_gpuA")
    overlap = {r: u["payload"]["model"] for r, u in rels.items() if (a / r).exists() and (rd / r).exists()}
    cmp = compare_runs(a, rd, overlap, extra_in_a=False) if overlap else {"equal": False, "models": {},
                                                                          "problems": ["part D's run A holds no unit"]}
    _, needs_gpu = families_info(ctx)
    lanes = lane_check(lines, {ukey(u): u["payload"]["model"] for u in units}, needs_gpu)
    growth = workers_over_time(read_jsonl(rd / "events.jsonl"))
    outside = config_paths_inside(ctx, pl["files"][pl["overlay"]])
    chunks = [str(p) for p in (rd / "sched" / "chunks").glob("*.json") if not inside(p, ctx.base)]
    new_out = new_outside_entries(state.get("t_start"))
    crash_ok = bool(state.get("killed_worker") and state.get("killed_scheduler") and state.get("stop", {}).get("exited")
                    and state.get("final", {}).get("rc") == 0)
    kw = state.get("killed_worker") or {}
    return {"checks": [
        check("crash, stop and resume steps", crash_ok,
              f"worker killed: {'job ' + kw['job'] + ' on GPU ' + str(kw['gpu']) if kw else 'no'}; scheduler killed: "
              f"{'yes' if state.get('killed_scheduler') else 'no'}; stop at "
              f"{state.get('stop', {}).get('at', 'n/a')}; final scheduler exit {state.get('final', {}).get('rc')}"
              + (f"; {state['notes']}" if state.get("notes") else "")),
        check("every unit written", not missing, f"{len(rels) - len(missing)}/{len(rels)} outputs"
              + (f"; missing e.g. {missing[:3]}" if missing else "")),
        check("no unit logged ok twice", not dbl, f"{len(dbl)} units with two ok lines; {zero} with none (a unit "
              "killed after its write and before its log line)" + (f"; e.g. {dbl[:3]}" if dbl else "")),
        check("outputs equal part D's run A", cmp["equal"],
              f"{len(overlap)} shared units, max |d| "
              f"{max([s['max_abs'] for s in cmp['models'].values()] or [float('nan')]):.3g}"
              + (f"; {cmp['problems'][:3]}" if cmp["problems"] else "")),
        check("CPU lane and GPU lane", lanes["pass"],
              f"cpu_models units on CPU {lanes['cpu_on_cpu']}/{lanes['cpu_units']}, GPU models' units on a GPU "
              f"{lanes['gpu_on_gpu']}/{lanes['gpu_units']}" + (f"; e.g. {lanes['violations'][:3]}"
                                                                if lanes["violations"] else "")),
        check("workers per GPU grew", growth["grew"],
              f"peak workers {growth['peak']}; first GPU at 2 workers after {growth['first_two_s']} s; guard verdicts "
              f"{growth['guard']}"),
        check("nothing configured outside base", not outside and not chunks,
              ("all scheduler roots, job caches and interpreters inside base" if not (outside or chunks)
               else f"outside: {outside + chunks}") + f"; note: {len(new_out)} entries of this user in ~/.cache, "
              "~/.config, ~/.local, ~/.triton, ~/.nv, /tmp changed since F started (check by eye: parts/F.json "
              "data.new_outside; other activity of the account shows there too)")],
        "data": {"missing": missing[:50], "double_ok": dbl[:50], "zero_ok": zero, "lanes": lanes, "growth": growth,
                 "compare": cmp, "state": {k: v for k, v in state.items() if k != "notes"}, "notes": state.get("notes"),
                 "new_outside": new_out}}


def new_outside_entries(since: float | None) -> list[str]:
    """Top-level entries of $HOME's cache dirs and /tmp owned by this user and changed since F started (listing only;
    a note to check by eye: other activity of the same account shows here too)."""
    if since is None or os.name != "posix":
        return []
    home = Path(os.path.expanduser("~"))
    out = []
    for d in (home / ".cache", home / ".config", home / ".local", home / ".triton", home / ".nv", Path("/tmp")):
        try:
            for e in os.scandir(d):
                st = e.stat(follow_symlinks=False)
                if st.st_uid == os.getuid() and st.st_mtime >= since:
                    out.append(e.path)
        except OSError:
            continue
    return out[:50]


# ---------------------------------------------------------------- results, summary, driver

def part_file(ctx: Ctx, p: str) -> Path:
    return ctx.home / "parts" / f"{p}.json"


def save_state(ctx: Ctx, p: str, state: dict) -> None:
    f = ctx.guard(ctx.home / "parts" / f"{p}.state.json")
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, f)


def save_result(ctx: Ctx, p: str, res: dict) -> None:
    f = ctx.guard(part_file(ctx, p))
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, f)


def finished(ctx: Ctx, p: str) -> dict | None:
    r = read_json(part_file(ctx, p))
    return r if r and not r.get("crashed") else None


RUN_OUTS = {"D": ["R030_gpuA", "R030_gpuB"], "E": [f"R030_thr_{k}" for k in TSICL_THREADS]
            + [f"R030_cthr_{k}" for k in CPU_THREADS], "F": ["R030_trial"], "C": []}


def archive(ctx: Ctx, p: str) -> None:
    """--redo: the part's run folders, result and state move to runs/R030/old/<stamp>/ (nothing is deleted)."""
    dst = ctx.guard(ctx.home / "old" / f"{p}-{time.strftime('%Y%m%dT%H%M%S')}")
    for src in [ctx.run_dir(o) for o in RUN_OUTS[p]] + [part_file(ctx, p), ctx.home / "parts" / f"{p}.state.json"]:
        if src.exists():
            dst.mkdir(parents=True, exist_ok=True)
            src.rename(dst / src.name)
    if dst.exists():
        ctx.say(f"--redo {p}: old files moved to {dst}")


RUNNERS = {"C": part_C, "D": part_D, "E": part_E, "F": part_F}
TITLES = {"C": "environments", "D": "cross-GPU identity", "E": "CPU threads", "F": "scheduler trial"}


def run_parts(ctx: Ctx, parts, redo: bool = False, runners=None) -> dict:
    runners = runners or RUNNERS
    results = {}
    for p in parts:
        if redo:
            archive(ctx, p)
        prev = finished(ctx, p)
        if prev:
            ctx.say(f"part {p} finished before ({prev.get('finished')}): skipped (--redo runs it again)")
            results[p] = prev
            continue
        ctx.say(f"== part {p}: {TITLES[p]}")
        state = read_json(ctx.home / "parts" / f"{p}.state.json", {}) or {}
        t0 = time.time()
        try:
            res = runners[p](ctx, state)
        except Exception as e:  # noqa: BLE001 - one part's crash is reported, the others still run; a rerun retries it
            res = {"checks": [check(TITLES[p], False, f"crashed: {e!r}")], "crashed": True,
                   "traceback": traceback.format_exc()[-4000:]}
        res.update(part=p, finished=utc(), minutes=round((time.time() - t0) / 60, 1),
                   passed=bool(res["checks"]) and all(c["pass"] for c in res["checks"]))
        save_result(ctx, p, res)
        results[p] = res
        write_summary(ctx, parts)
        ctx.say(f"part {p}: {'PASS' if res['passed'] else 'FAIL'}")
    return results


def write_summary(ctx: Ctx, selected) -> tuple[str, bool]:
    lines = [f"# R030 stage 1: lab-server checks ({utc()})", "", f"base {ctx.base}; details in {ctx.home}/parts/, "
             f"logs in {ctx.logs}/", ""]
    parts, ok = {}, True
    for p in PARTS:
        r = read_json(part_file(ctx, p))
        if r is None:
            if p in selected:
                lines.append(f"- NOT RUN  {p} {TITLES[p]}")
                ok = False
            continue
        parts[p] = r
        ok = ok and (r.get("passed") or p not in selected)
        for c in r["checks"]:
            lines.append(f"- {'PASS' if c['pass'] else 'FAIL'}  {p} {c['name']}: {c['detail']}")
    lines += ["", f"Overall ({', '.join(selected)}): {'PASS' if ok else 'FAIL'}"]
    md = "\n".join(lines) + "\n"
    ctx.home.mkdir(parents=True, exist_ok=True)
    (ctx.home / "summary.md").write_text(md, encoding="utf-8")
    (ctx.home / "summary.json").write_text(json.dumps({"generated": utc(), "selected": list(selected), "pass": ok,
                                                       "parts": parts}, indent=1, default=str), encoding="utf-8")
    return md, ok


def lock(ctx: Ctx) -> None:
    f = ctx.home / "driver.json"
    old = read_json(f)
    if old and old.get("pid") != os.getpid() and pid_alive(old["pid"], old.get("start")):
        raise SystemExit(f"another r030_check.py (pid {old['pid']}) is running; wait for it or kill it")
    ctx.home.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"pid": os.getpid(), "start": pid_start(os.getpid()), "since": utc()}), encoding="utf-8")


def parse_parts(s: str) -> list[str]:
    want = {x.strip().upper() for x in s.split(",") if x.strip()}
    bad = want - set(PARTS)
    if bad or not want:
        raise SystemExit(f"--parts: choose from {','.join(PARTS)} (got {s!r})")
    return [p for p in PARTS if p in want]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--parts", default=",".join(PARTS), help="comma-separated, from C,D,E,F (default: all)")
    ap.add_argument("--redo", action="store_true", help="run the selected parts again (old folders move to old/)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan; run and write nothing")
    ap.add_argument("--families", default=None, help="part C: these families instead of all server families")
    ap.add_argument("--base", default=None, help="must be the repository's parent or MNARFM_BASE (the default)")
    ap.add_argument("--max-hours", type=float, default=6.0, help="per scheduler run; then it is aborted")
    a = ap.parse_args(argv)
    parts = parse_parts(a.parts)
    ctx = Ctx(ROOT, resolve_base(a.base), dry=a.dry_run, max_hours=a.max_hours, smi=lambda: query_gpus(),
              families=[f.strip() for f in a.families.split(",")] if a.families else None)
    if a.dry_run:
        print(dry_run_text(ctx, parts))
        return 0
    if os.name != "posix":
        raise SystemExit("the checks run on the Linux lab server (use --dry-run elsewhere)")
    lock(ctx)
    try:
        run_parts(ctx, parts, a.redo)
        md, ok = write_summary(ctx, parts)
    finally:
        (ctx.home / "driver.json").unlink(missing_ok=True)
    print(md, flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
