"""Adaptive multi-GPU job scheduler for the shared lab server (plan.md §12.4, §12.7; S3).

    python scripts/sched.py run configs/sched/<spec>.yaml [<spec>.yaml ...] [--config <overrides>.yaml]
    python scripts/sched.py status <spec.yaml | run folder>
    python scripts/sched.py stop <spec.yaml>     # no new launches; running jobs finish, then the scheduler exits
    python scripts/sched.py abort <spec.yaml>    # also terminates the spec's running jobs; finished units stay

``run`` is a foreground loop (start it with nohup) and is safe to start again at any time: every decision comes from
disk. A unit is done when its output file exists (runner.Unit.out_path), a command task when its ``done`` path exists.
Each running job has a claim in ``<run folder>/sched/claims/``; workers run in their own session, so they outlive the
scheduler, and a restarted scheduler adopts live claims instead of starting a second copy of their chunks. Several
specs given to one ``run`` share one resource pool, in the order given (spec order, then task order = priority).

Every tick the resources are read, never configured: GPUs and per-process GPU memory (nvidia-smi, restricted to
CUDA_VISIBLE_DEVICES when set), CPUs and load, MemAvailable and the workers' RSS (/proc). At most one worker starts per
GPU and tick, and only if (a) the GPU's free memory covers the next job's footprint plus the growth our own workers there
still have to make, (b) MemAvailable covers its RSS, (c) settle_s has passed since the last launch there, (d) the
throughput guard allows it. Footprints are learned per family (max observed x safety) and kept in the run folder. No
memory is reserved for other users (Pushkar): the pool grows as their jobs finish. Batch sizes never change with memory
pressure (plan.md §20 R029); a worker that runs out of GPU memory exits 75 (runner.EX_OOM), its unfinished units are
requeued, and that GPU is held one worker lower and cooled down.

CPU lane (Pushkar, 2027-01-02): units of a family's ``cpu_models`` (classical baselines, linear-interp;
``mnarfm.families.needs_gpu``) run as CPU jobs that never hold a GPU slot: CUDA_VISIBLE_DEVICES="" (run_units then
starts one CPU worker), cpu_threads threads each, at most one new CPU job per tick, and only while the free CPUs (cpu
count minus the load not ours, minus the threads our jobs hold) and MemAvailable cover it. Chunks never mix the lanes.

Knobs: configs/sched/defaults.yaml (``--config`` overlays some of them). Run spec: ``load_spec``. Per run folder:
``events.jsonl``, ``timing.tsv`` (scripts/server_run.sh's columns, one row per job; scripts/server_publish.py copies it),
``env_<family>.txt`` and the runner's own files; job logs in ``<logs_root>/<spec name>/<job>.log``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mnarfm.families import family_of, needs_gpu  # noqa: E402
from mnarfm.families import load as load_families  # noqa: E402
from mnarfm.runner import EX_OOM, Unit  # noqa: E402

CPU = -1  # job.gpu of a CPU-lane job (the runner also writes gpu -1 for a CPU worker)
DEFAULTS = ROOT / "configs" / "sched" / "defaults.yaml"
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
TIMING_HEADER = "units\tstart_utc\tend_utc\twall_s\tgpu\texit\n"  # scripts/server_run.sh's columns
CLAIM_KEYS = ("id", "spec", "task", "kind", "family", "gpu", "units", "key", "done", "chunk", "started", "threads")


# ---------------------------------------------------------------- small helpers

def utc(t: float | None = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() if t is None else t))


def write_json(path: Path, obj) -> None:
    """Atomic (temp file + replace): a reader, or a restarted scheduler, never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    for attempt in range(50):  # Windows refuses to replace a file that another process holds open for a moment
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 49:
                raise
            time.sleep(0.02)


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def expand(s: str, ctx: dict) -> str:
    """Replace the known placeholders only ({out}, {repo}, ...), so other braces (a JSON argument) stay as they are."""
    for k, v in ctx.items():
        s = s.replace("{" + k + "}", str(v))
    return s


def inside(path: Path, base: Path) -> bool:
    p, b = Path(path).resolve(), Path(base).resolve()
    return p == b or b in p.parents


def safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)[:60]


def pid_start(pid: int) -> str | None:
    """A live process's start time (/proc/<pid>/stat field 22), or None: gone, a zombie, or no /proc (not Linux).
    With the pid it names one process, even after the pid is reused."""
    try:
        f = Path(f"/proc/{int(pid)}/stat").read_text().rsplit(")", 1)[1].split()
    except (OSError, IndexError, ValueError):
        return None
    return None if f[0] in ("Z", "X") else f[19]


def pid_alive(pid, start) -> bool:
    now = pid_start(pid)
    return now is not None and (start is None or now == start)


def kill_session(pid: int, sig) -> None:
    """Signal a job's whole process group: the wrapper is a session leader, so its pgid is its pid (POSIX)."""
    try:
        os.killpg(pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


# ---------------------------------------------------------------- configuration and run specs

def load_config(*overlays) -> dict:
    """defaults.yaml with each overlay (a YAML file or a dict) on top; a knob absent from defaults.yaml is refused."""
    import yaml

    cfg = yaml.safe_load(DEFAULTS.read_text(encoding="utf-8"))
    for o in overlays:
        if o is None:
            continue
        d = o if isinstance(o, dict) else (yaml.safe_load(Path(o).read_text(encoding="utf-8")) or {})
        unknown = sorted(set(d) - set(cfg))
        if unknown:
            raise SystemExit(f"unknown scheduler knobs {unknown} (the knobs are in {DEFAULTS})")
        for k, v in d.items():
            cfg[k] = {**cfg[k], **v} if isinstance(cfg[k], dict) and isinstance(v, dict) else v
    return cfg


@dataclass
class Site:
    """Where things live, placeholders expanded. Refuses a root or an absolute job-environment path outside ``base``
    (Pushkar: on the lab server every file stays inside the folder that holds the repository)."""
    repo: Path
    base: Path
    runs_root: Path
    logs_root: Path
    cache_root: Path
    families: Path
    env: dict

    @classmethod
    def of(cls, cfg: dict) -> "Site":
        repo = ROOT
        base = Path(expand(str(cfg["base"]), {"repo": repo})) if cfg.get("base") else repo.parent
        ctx = {"repo": repo, "base": base.resolve()}
        roots = {k: Path(expand(str(cfg[k]), ctx)).resolve() for k in ("runs_root", "logs_root", "cache_root")}
        ctx["cache"] = roots["cache_root"]
        env = {k: expand(str(v), ctx) for k, v in (cfg.get("env") or {}).items()}
        bad = [f"{k}={v}" for k, v in roots.items() if not inside(v, base)]
        bad += [f"{k}={v}" for k, v in env.items() if os.path.isabs(v) and not inside(Path(v), base)]
        if bad:
            raise SystemExit(f"refusing: outside the base folder {base.resolve()}: {', '.join(bad)}")
        return cls(repo, base.resolve(), roots["runs_root"], roots["logs_root"], roots["cache_root"],
                   repo / expand(str(cfg["families"]), ctx), env)


@dataclass
class URec:
    """One unit of a units task."""
    raw: dict  # as in the units file (a chunk file holds these)
    key: tuple  # (run_id, config_id, shard_id), as in runner_log.jsonl
    path: Path  # its output file
    rel: str  # that path relative to the run folder: the key of its failure count
    model: str
    family: str
    cost: float
    lane: str = "gpu"  # "cpu" for a family's cpu_models (mnarfm.families.needs_gpu)


@dataclass
class Task:
    spec: str
    out: Path
    name: str
    kind: str  # "units" or "command"
    after: list
    gpus: set | None
    units: list = field(default_factory=list)  # URec, largest cost first
    pending: list = field(default_factory=list)  # the units not yet done
    families: dict = field(default_factory=dict)  # lane -> families of its units
    family: str | None = None  # command tasks (always the GPU lane)
    argv: list = field(default_factory=list)
    done: Path | None = None
    key: str | None = None
    is_done: bool = False


@dataclass
class Spec:
    name: str
    path: Path
    out: Path  # the run folder
    tasks: list
    index: dict = field(default_factory=dict)  # name -> Task (S3's controls specs hold over 1,000 tasks)

    def task(self, name: str) -> Task:
        return self.index[name]


def spec_head(path, site: Site) -> tuple[str, Path]:
    """A spec's name and run folder, without reading its units files."""
    import yaml

    d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    name, out = str(d["name"]), str(d.get("out", d["name"]))
    for s in (name, out):
        if not NAME.match(s):
            raise SystemExit(f"{path}: bad name {s!r} (letters, digits, . _ - only)")
    return name, site.runs_root / out


def load_spec(path, site: Site, families: dict, cache: dict | None = None) -> Spec:
    """A run spec (configs/sched/*.yaml)::

        name: S3_seed0               # logs go to <logs_root>/<name>/
        out: S3                      # run folder <runs_root>/<out>/ (specs may share one); default: name
        tasks:                       # priority = list order
          - name: primary/tirex
            units: units/v2/R031_S3_tirex.json   # a units task: these units ...
            match: 'tirex$'                      # ... whose config_id matches (re.search; optional)
            gpus: [0, 1]                         # optional: only these GPU indices
          - name: train/x
            family: controls                     # a command task: that family's python runs command (cwd: repo)
            command: [scripts/train_control.py, --out, '{out}/controls/x']
            done: '{out}/controls/x/weights.pt'  # done when this path exists
          - name: score/x
            units: units/v2/R031c_S3_controls.json
            after: [train/x]                     # ready only when these tasks are done (optional)

    A units task's family comes from each unit's payload.model through configs/families.yaml. Paths are relative to
    the repository unless they start with a placeholder ({out}, {repo}, {base}). ``cache`` (units file -> its units)
    may be shared by several calls: one units file can serve many tasks (S3 controls: 192)."""
    name, out = spec_head(path, site)
    import yaml

    d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    ctx = {"out": out, "repo": site.repo, "base": site.base}
    cache = {} if cache is None else cache
    spec = Spec(name, Path(path).resolve(), out, [])
    for t in d["tasks"]:
        tn = str(t["name"])
        if tn in spec.index:
            raise SystemExit(f"{path}: task {tn!r} appears twice")
        if ("units" in t) == ("command" in t):
            raise SystemExit(f"{path}: task {tn!r} needs exactly one of 'units' and 'command'")
        task = Task(name, out, tn, "units" if "units" in t else "command", [str(x) for x in t.get("after") or []],
                    None if t.get("gpus") is None else {int(g) for g in t["gpus"]})
        if task.kind == "units":
            pat = re.compile(t["match"]) if t.get("match") else None
            src = (site.repo / expand(str(t["units"]), ctx)).resolve()
            if src not in cache:
                cache[src] = json.loads(src.read_text(encoding="utf-8"))
            for u in cache[src]:
                if pat is not None and not pat.search(u["config_id"]):
                    continue
                unit = Unit(u["run_id"], u["config_id"], int(u["shard_id"]), cost=float(u.get("cost", 1.0)))
                p, model = unit.out_path(out), u["payload"]["model"]
                try:
                    fam = family_of(model, families)
                except KeyError as e:
                    raise SystemExit(f"{path}: task {tn!r}: {e.args[0]}")
                task.units.append(URec(u, (unit.run_id, unit.config_id, unit.shard_id), p,
                                       p.relative_to(out).as_posix(), model, fam, unit.cost,
                                       "gpu" if needs_gpu(model, families) else "cpu"))
            if not task.units:
                raise SystemExit(f"{path}: task {tn!r} selects no units")
            task.units.sort(key=lambda r: -r.cost)  # largest first, so no long unit is left alone at the end
            task.pending = list(task.units)
            for u in task.units:
                task.families.setdefault(u.lane, set()).add(u.family)
        else:
            lack = {"family", "done"} - set(t)
            if lack or t["family"] not in families:
                raise SystemExit(f"{path}: command task {tn!r} needs 'done' and a 'family' of configs/families.yaml")
            task.family, task.key = str(t["family"]), f"cmd:{name}/{tn}"
            task.argv = [expand(str(x), ctx) for x in t["command"]]
            task.done = site.repo / expand(str(t["done"]), ctx)
        spec.tasks.append(task)
        spec.index[tn] = task
    for t in spec.tasks:
        unknown = sorted(set(t.after) - set(spec.index))
        if unknown:
            raise SystemExit(f"{path}: task {t.name!r} waits for unknown tasks {unknown}")
    state: dict[str, int] = {}

    def visit(n: str, trail: list) -> None:  # 'after' must not loop, or the run could never finish
        if state.get(n) == 1:
            raise SystemExit(f"{path}: 'after' loops: {' -> '.join(trail + [n])}")
        if state.get(n) != 2:
            state[n] = 1
            for m in spec.task(n).after:
                visit(m, trail + [n])
            state[n] = 2

    for t in spec.tasks:
        visit(t.name, [])
    return spec


# ---------------------------------------------------------------- resources

class Probe:
    """Resource readings for one tick (nvidia-smi, /proc, os). Tests inject a fake with the same six methods."""

    def __init__(self):
        if not Path("/proc/meminfo").is_file() or shutil.which("nvidia-smi") is None:
            raise SystemExit("the scheduler needs Linux (/proc) and nvidia-smi")
        env = os.environ.get("CUDA_VISIBLE_DEVICES")
        items = [s.strip() for s in (env or "").split(",") if s.strip()]
        if env is not None and not all(s.isdigit() for s in items):
            raise SystemExit(f"CUDA_VISIBLE_DEVICES={env!r}: use integer GPU ids")
        self.visible = None if env is None else {int(s) for s in items}
        self.page_mb = os.sysconf("SC_PAGE_SIZE") / 2**20

    @staticmethod
    def _smi(what: str, fields: str) -> list[list[str]]:
        out = subprocess.run(["nvidia-smi", f"--query-{what}={fields}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=60, check=True).stdout
        return [[c.strip() for c in line.split(",")] for line in out.splitlines() if line.strip()]

    def gpus(self) -> list[dict]:
        rows = [{"index": int(i), "uuid": u, "total_mb": float(t), "used_mb": float(us), "free_mb": float(f)}
                for i, u, t, us, f in self._smi("gpu", "index,uuid,memory.total,memory.used,memory.free")]
        return [r for r in rows if self.visible is None or r["index"] in self.visible]

    def apps(self) -> list[tuple[int, str, float]]:
        """(pid, GPU uuid, MiB) of every compute process; CUDA context included."""
        out = []
        for row in self._smi("compute-apps", "pid,gpu_uuid,used_memory"):
            try:
                out.append((int(row[0]), row[1], float(row[2])))
            except (ValueError, IndexError):  # '[N/A]' where the driver hides per-process memory
                continue
        return out

    def procs(self) -> dict[int, tuple[int, float]]:
        """{pid: (session id, RSS MiB)} of every process: a job is the session its wrapper leads."""
        out = {}
        for d in os.scandir("/proc"):
            if d.name.isdigit():
                try:
                    f = Path(f"/proc/{d.name}/stat").read_text().rsplit(")", 1)[1].split()
                    out[int(d.name)] = (int(f[3]), int(f[21]) * self.page_mb)
                except (OSError, IndexError, ValueError):
                    continue
        return out

    def cpu(self) -> tuple[int, float]:
        return os.cpu_count() or 1, os.getloadavg()[0]

    def mem_available_mb(self) -> float:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024
        raise RuntimeError("no MemAvailable in /proc/meminfo")

    def alive(self, pid: int, start) -> bool:
        return pid_alive(pid, start)


@dataclass
class GpuState:
    """One GPU: settle time, OOM cooldown, the held worker count and the throughput guard.

    Guard: after a worker is added (n -> n + 1), the window that starts settle_s later is compared with the window
    before. Work = cost x the model's seconds per cost, so a new mix of models does not read as a change of speed. The
    gain is what the extra worker time added, in average workers: below min_gain the GPU is held at n (finished workers
    are replaced only up to n) and +1 is tried again after probe_s."""
    index: int
    last_launch: float | None = None
    cooldown_until: float = 0.0
    held: int | None = None  # no more workers than this, except one re-probe after reprobe_at
    reprobe_at: float = 0.0
    level: int = 0  # a launch below it replaces a finished worker; at or above it, it adds one
    trial: tuple | None = None  # (t added, workers before, rate before, mean workers before)
    work: deque = field(default_factory=deque)  # (t, model, cost) finished on this GPU
    counts: list = field(default_factory=list)  # (t, our workers from t on)

    def note(self, t: float, n: int) -> None:
        self.counts.append((t, n))

    def mean_workers(self, a: float, b: float) -> float:
        total, n_prev, t_prev = 0.0, 0, a
        for t, n in self.counts:
            if t <= a:
                n_prev = n
                continue
            if t >= b:
                break
            total += n_prev * (t - t_prev)
            t_prev, n_prev = t, n
        return (total + n_prev * (b - t_prev)) / (b - a) if b > a else 0.0

    def rate(self, a: float, b: float, spc) -> float:
        """Work finished in (a, b], per minute."""
        return sum(c * spc(m) for t, m, c in self.work if a < t <= b) / ((b - a) / 60) if b > a else 0.0

    def units_per_min(self, a: float, b: float) -> float:
        return sum(1 for t, _, _ in self.work if a < t <= b) / ((b - a) / 60) if b > a else 0.0

    def prune(self, before: float) -> None:
        while self.work and self.work[0][0] < before:
            self.work.popleft()
        i = 0
        while i + 1 < len(self.counts) and self.counts[i + 1][0] < before:
            i += 1
        del self.counts[:i]  # keep the last count before the cut: it is the level there

    def allows(self, n: int, now: float) -> bool:
        if self.held is not None and n >= self.held:
            return self.trial is None and now >= self.reprobe_at
        return self.trial is None or n <= self.trial[1]

    def launched(self, n_before: int, now: float, guard: bool, window: float, rate) -> None:
        self.last_launch = now
        self.note(now, n_before + 1)
        if n_before < self.level:
            return
        w0 = self.mean_workers(now - window, now)
        r0 = rate(now - window, now) if guard else 0.0
        if not guard or r0 <= 0 or w0 < 0.5:  # nothing to compare with: the addition is accepted
            self.level, self.held = n_before + 1, None
        else:
            self.trial = (now, n_before, r0, w0)

    def verdict(self, now: float, settle: float, window: float, min_gain: float, probe_s: float, rate):
        """("accept" | "hold" | "unclear", gain) once the window after the addition has filled; None before."""
        if self.trial is None or now < self.trial[0] + settle + window:
            return None
        t0, n0, r0, w0 = self.trial
        a, b = t0 + settle, t0 + settle + window
        r1, w1 = rate(a, b), self.mean_workers(a, b)
        self.trial = None
        if w1 - w0 < 0.5:  # the extra worker did not stay (no work or no memory): no evidence, no hold
            self.level, self.held = n0 + 1, None
            return "unclear", None
        gain = (r1 - r0) / ((w1 - w0) * r0 / w0)
        if gain >= min_gain:
            self.level, self.held = n0 + 1, None
            return "accept", gain
        self.level = self.held = n0
        self.reprobe_at = now + probe_s
        return "hold", gain

    def oom(self, n_at: int, now: float, cooldown: float, probe_s: float) -> None:
        self.level = self.held = max(1, min(self.held or n_at, n_at) - 1)
        self.cooldown_until, self.reprobe_at, self.trial = now + cooldown, now + probe_s, None


# ---------------------------------------------------------------- run folders and jobs

class RunDir:
    """The scheduler's files in one run folder (several specs may share it)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.sd = self.path / "sched"
        self.claims, self.chunks = self.sd / "claims", self.sd / "chunks"
        self.claims.mkdir(parents=True, exist_ok=True)
        self.chunks.mkdir(parents=True, exist_ok=True)
        self.failures: dict[str, int] = read_json(self.sd / "failures.json", {}) or {}
        self.done: set = set()  # output files seen on disk
        self.log_pos = 0  # bytes of runner_log.jsonl already read

    def event(self, ev: str, **kw) -> None:
        with open(self.path / "events.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": utc(), "ev": ev, **kw}) + "\n")

    def timing(self, units: str, start: float, end: float, gpu: str, rc) -> None:  # gpu: an index or "cpu"
        f = self.path / "timing.tsv"
        head = "" if f.exists() else TIMING_HEADER
        with open(f, "a", encoding="utf-8") as fh:
            fh.write(f"{head}{units}\t{utc(start)}\t{utc(end)}\t{int(round(end - start))}\t{gpu}\t{rc}\n")

    def flag(self, kind: str, spec: str) -> Path:
        return self.sd / f"{kind}.{spec}"


@dataclass
class Job:
    rd: RunDir
    id: str
    spec: str
    task: str
    kind: str
    family: str
    gpu: int
    units: list  # output files relative to the run folder (units jobs)
    key: str | None  # command jobs: the failure-count key
    done: str | None  # command jobs: the done path
    chunk: str | None  # units jobs: the chunk file relative to the run folder
    started: float  # wall clock
    threads: int
    popen: subprocess.Popen | None = None  # None: adopted from an earlier scheduler
    pid: int | None = None
    pid_start: str | None = None
    gpu_mb: float = 0.0
    rss_mb: float = 0.0
    killed_at: float | None = None

    @property
    def lane(self) -> str:
        return "cpu" if self.gpu == CPU else "gpu"

    @property
    def where(self) -> str:  # for timing.tsv and the log
        return "cpu" if self.gpu == CPU else str(self.gpu)

    def file(self, ext: str) -> Path:
        return self.rd.claims / f"{self.id}.{ext}"

    def claim(self) -> dict:
        return {k: getattr(self, k) for k in CLAIM_KEYS}


# ---------------------------------------------------------------- the scheduler

class Scheduler:
    def __init__(self, spec_paths, cfg: dict, probe=None, clock=time.time):
        self.cfg, self.clock = cfg, clock
        self.site = Site.of(cfg)
        self.families = load_families(self.site.families)
        cache: dict = {}  # each units file parsed once across the specs, then freed
        self.specs = [load_spec(p, self.site, self.families, cache) for p in spec_paths]
        if len({s.name for s in self.specs}) != len(self.specs):
            raise SystemExit(f"two specs share a name: {[s.name for s in self.specs]}")
        self.rds = {s.out: RunDir(s.out) for s in self.specs}
        self.by_key = {u.key: u for s in self.specs for t in s.tasks for u in t.units}
        self.probe = probe if probe is not None else Probe()
        self.jobs: dict[str, Job] = {}
        self.gpu: dict[int, GpuState] = {}
        self.rates: dict[str, list] = {}  # model (or "cmd:<family>") -> [seconds, cost] of finished work
        self.fp: dict[str, dict] = {}  # family (CPU lane: "<family>:cpu") -> max observed {"gpu_mb", "rss_mb"} per job
        self.cpu_last: float | None = None  # the last CPU-lane launch (settle_s applies between them too)
        self.frozen: set = set()
        self.seq = 0
        self.dirty = True
        self.guard = cfg["min_gain"] is not None

    # ---- start and adoption
    def start(self) -> None:
        for rd in self.rds.values():
            lock = read_json(rd.sd / "scheduler.json")
            if lock and lock.get("pid") != os.getpid() and self.probe.alive(lock["pid"], lock.get("start")):
                raise SystemExit(f"scheduler pid {lock['pid']} already runs {rd.path}: stop it, or give all its "
                                 "specs to one 'run'")
            write_json(rd.sd / "scheduler.json", {"pid": os.getpid(), "start": pid_start(os.getpid()),
                                                  "host": socket.gethostname(), "since": utc(),
                                                  "specs": [str(s.path) for s in self.specs if s.out == rd.path]})
        fams = {u.family for s in self.specs for t in s.tasks for u in t.units}
        fams |= {t.family for s in self.specs for t in s.tasks if t.kind == "command"}
        lack = sorted(f"{f} ({self._python(f)})" for f in fams if not Path(self._python(f)).is_file())
        if lack:
            raise SystemExit(f"no python for families {', '.join(lack)}: build them (scripts/server_env.sh)")
        for v in self.site.env.values():
            if os.path.isabs(v):
                Path(v).mkdir(parents=True, exist_ok=True)
        for s in self.specs:
            (self.site.logs_root / s.name).mkdir(parents=True, exist_ok=True)
        for rd in self.rds.values():
            for fam, v in (read_json(rd.sd / "footprints.json", {}) or {}).items():
                cur = self.fp.setdefault(fam, {})
                for k in ("gpu_mb", "rss_mb"):
                    cur[k] = max(cur.get(k, 0.0), float(v.get(k, 0.0)))
        for s in self.specs:
            for t in s.tasks:
                self.rds[t.out].done.update(u.path for u in t.units if u.path.exists())
        self._read_logs(self.clock(), initial=True)
        for rd in self.rds.values():
            self._adopt(rd)
        for s in self.specs:  # an explicit 'run' lifts an earlier stop or abort
            for kind in ("STOP", "ABORT"):
                self.rds[s.out].flag(kind, s.name).unlink(missing_ok=True)
            self.rds[s.out].event("start", spec=s.name, pid=os.getpid(), tasks=len(s.tasks),
                                  units=sum(len(t.units) for t in s.tasks))

    def _adopt(self, rd: RunDir) -> None:
        now, wall = self.clock(), time.time()
        for cf in sorted(rd.claims.glob("*.json")):
            c = read_json(cf)
            if not c:
                continue
            job = Job(rd, **{k: c.get(k) for k in CLAIM_KEYS})
            p = read_json(job.file("pid"))
            if p:
                job.pid, job.pid_start = int(p["pid"]), p.get("start")
            if rd.flag("ABORT", job.spec).exists():
                job.killed_at = wall  # killed by 'abort' while no scheduler ran: not a failure
            self.jobs[job.id] = job
            launched = now - max(0.0, wall - job.started)
            if job.gpu == CPU:
                self.cpu_last = max(self.cpu_last or -math.inf, launched)
            else:
                g = self._gst(job.gpu)
                g.last_launch = max(g.last_launch or -math.inf, launched)
                g.level = max(g.level, self._n(job.gpu))
                g.note(now, self._n(job.gpu))
            rd.event("adopt", job=job.id, pid=job.pid, gpu=job.gpu, task=job.task)

    # ---- one tick
    def tick(self) -> None:
        now = self.clock()
        for s in self.specs:
            if self.rds[s.out].flag("ABORT", s.name).exists():
                for j in list(self.jobs.values()):
                    if j.spec == s.name:
                        self._kill(j)
        self._reap(now)
        self._read_logs(now)
        try:
            gpus = self.probe.gpus()
            self._usage()
            ram = self.probe.mem_available_mb()
            ncpu, load = self.probe.cpu()
        except Exception as e:  # noqa: BLE001 - a failed reading skips this tick's launches, never the run
            for rd in self.rds.values():
                rd.event("probe_error", error=repr(e)[:300])
            return
        for g in gpus:
            self._gst(g["index"])
        w = self.cfg["window_s"]
        for g in self.gpu.values():
            g.prune(now - self.cfg["settle_s"] - 3 * w)
            v = g.verdict(now, self.cfg["settle_s"], w, self.cfg["min_gain"], self.cfg["probe_s"],
                          self._rate(g)) if self.guard else None
            if v:
                self._event_all("guard", gpu=g.index, verdict=v[0], level=g.level, held=g.held,
                                gain=None if v[1] is None else round(v[1], 3))
        if self.dirty:
            self._refresh()
        ram = self._launch(now, gpus, ram, ncpu, load)
        self._launch_cpu(now, ram, ncpu, load)
        self._state(now, gpus, ncpu, load)

    def _reap(self, now: float) -> None:
        for job in list(self.jobs.values()):
            ex = read_json(job.file("exit"))
            if job.popen is not None:
                rc = job.popen.poll()
                if rc is None:
                    continue
                ex = ex or {"rc": rc, "end": time.time()}  # the wrapper died before it could write its exit file
            elif ex is None:
                if job.pid is None:
                    p = read_json(job.file("pid"))
                    if p:
                        job.pid, job.pid_start = int(p["pid"]), p.get("start")
                    elif time.time() - job.started > self.cfg["launch_grace_s"]:
                        self._release(job, now)  # the scheduler died between claim and launch
                    continue
                if self.probe.alive(job.pid, job.pid_start):
                    continue
                ex = read_json(job.file("exit")) or {"rc": None, "end": time.time()}  # None: lost
            self._finish(job, ex["rc"], float(ex.get("end") or time.time()), now)

    def _finish(self, job: Job, rc, end: float, now: float) -> None:
        rd, retries = job.rd, self.cfg["retries"]
        if job.kind == "units":
            not_done = []
            for rel in job.units:
                p = rd.path / rel
                if p.exists():
                    rd.done.add(p)
                else:
                    not_done.append(rel)
            ok = rc == 0 and not not_done
        else:
            ok = rc == 0 and Path(job.done).exists()
            not_done = [] if ok else [job.key]
        aborted = job.killed_at is not None or rd.flag("ABORT", job.spec).exists()  # 'abort' may kill it first
        result = "ok" if ok else "aborted" if aborted else "oom" if rc == EX_OOM else "lost" if rc is None else "failed"
        g = None if job.gpu == CPU else self._gst(job.gpu)  # the CPU lane has no GPU state (no backoff, no guard)
        if result == "oom" and g is not None:  # the units are requeued as they are; the GPU is held one lower, cooled
            g.oom(self._n(job.gpu), now, self.cfg["cooldown_s"], self.cfg["probe_s"])
            self._event_all("oom", gpu=job.gpu, job=job.id, held=g.held)
        if result in ("failed", "lost"):  # each unfinished unit counts one failure; retried together (_cut)
            for k in not_done:
                n = rd.failures[k] = rd.failures.get(k, 0) + 1
                rd.event("retry" if n <= retries else "failed", key=k, count=n, job=job.id)
            write_json(rd.sd / "failures.json", rd.failures)
        if job.kind == "command" and ok:
            r = self.rates.setdefault(f"cmd:{job.family}", [0.0, 0.0])
            r[0], r[1] = r[0] + max(0.0, end - job.started), r[1] + 1
            if g is not None:
                g.work.append((now, f"cmd:{job.family}", 1.0))
        rd.timing(job.chunk or f"cmd:{job.task}", job.started, end, job.where, "lost" if rc is None else rc)
        rd.event("finish", job=job.id, task=job.task, gpu=job.gpu, rc=rc, result=result,
                 seconds=round(end - job.started, 1), not_done=len(not_done))
        print(f"{utc()} {result:7s} {job.id} {job.lane} {job.where} rc {rc} {end - job.started:.0f} s", flush=True)
        for ext in ("json", "pid", "exit"):
            job.file(ext).unlink(missing_ok=True)
        del self.jobs[job.id]
        if g is not None:
            g.note(now, self._n(job.gpu))
        self.dirty = True

    def _release(self, job: Job, now: float) -> None:
        job.rd.event("release", job=job.id, task=job.task, why="no worker started")
        for ext in ("json", "pid", "exit"):
            job.file(ext).unlink(missing_ok=True)
        del self.jobs[job.id]
        if job.gpu != CPU:
            self._gst(job.gpu).note(now, self._n(job.gpu))

    def _kill(self, job: Job) -> None:
        wall = time.time()
        if job.killed_at is None:
            job.killed_at, sig = wall, signal.SIGTERM
        elif wall - job.killed_at > self.cfg["abort_grace_s"]:
            sig = getattr(signal, "SIGKILL", signal.SIGTERM)
        else:
            return
        if os.name != "posix":
            if job.popen is not None:
                job.popen.terminate()
        elif job.pid is not None and (job.popen is not None or self.probe.alive(job.pid, job.pid_start)):
            kill_session(job.pid, sig)

    def _read_logs(self, now: float, initial: bool = False) -> None:
        """New runner_log.jsonl lines: seconds per cost per model (chunk sizes, ETA) and finished work per GPU."""
        for rd in self.rds.values():
            try:
                with open(rd.path / "runner_log.jsonl", "rb") as fh:
                    fh.seek(rd.log_pos)
                    data = fh.read()
            except OSError:
                continue
            end = data.rfind(b"\n") + 1  # a line still being written waits for the next tick
            rd.log_pos += end
            for line in data[:end].splitlines():
                try:
                    r = json.loads(line)
                    u = self.by_key.get((r.get("run_id"), *r["unit"]))
                except (ValueError, KeyError, TypeError):
                    continue
                if u is None or r.get("status") != "ok":
                    continue
                rate = self.rates.setdefault(u.model, [0.0, 0.0])
                rate[0], rate[1] = rate[0] + float(r.get("seconds") or 0.0), rate[1] + u.cost
                if not initial and r.get("gpu") is not None:
                    self._gst(int(r["gpu"])).work.append((now, u.model, u.cost))

    def _usage(self) -> None:
        """Each job's GPU memory and RSS, summed over its session; the max per family is its footprint."""
        live = [j for j in self.jobs.values() if j.pid is not None]
        if not live:
            return
        members: dict[int, list] = {}
        for pid, (sid, rss) in self.probe.procs().items():
            members.setdefault(sid, []).append((pid, rss))
        apps: dict[int, float] = {}
        for pid, _, mb in self.probe.apps():
            apps[pid] = apps.get(pid, 0.0) + mb
        changed = False
        for j in live:
            m = members.get(j.pid, [])
            j.rss_mb, j.gpu_mb = sum(r for _, r in m), sum(apps.get(p, 0.0) for p, _ in m)
            seen = self.fp.setdefault(self._fpkey(j.family, j.lane), {})
            for k, v in (("gpu_mb", j.gpu_mb), ("rss_mb", j.rss_mb)):
                if v > seen.get(k, 0.0):
                    seen[k], changed = v, True
        if changed:
            for rd in self.rds.values():
                write_json(rd.sd / "footprints.json", self.fp)

    def _refresh(self) -> None:
        for s in self.specs:
            for t in s.tasks:
                if t.kind == "units":
                    t.pending = [u for u in t.pending if u.path not in self.rds[t.out].done]
        self.dirty = False

    # ---- launching
    def _launch(self, now: float, gpus: list[dict], ram: float, ncpu: int, load: float) -> float:
        """GPU lane: at most one new job per GPU. Returns the host RAM left for the CPU lane this tick."""
        cfg, inflight = self.cfg, self._inflight()
        ram -= sum(self._grow(j)[1] for j in self.jobs.values())
        for g in sorted(gpus, key=lambda g: self._growth(g["index"]) - g["free_mb"]):  # roomiest GPU first
            i, st = g["index"], self.gpu[g["index"]]
            if now < st.cooldown_until or (st.last_launch is not None and now - st.last_launch < cfg["settle_s"]):
                continue
            n = self._n(i)
            if not st.allows(n, now):
                continue
            free = g["free_mb"] - self._growth(i)
            for task, fam in self._candidates(inflight, i):  # priority order; a smaller family may fill the gap
                need_gpu, need_rss = (x * cfg["safety"] for x in self._est(fam))
                if free < need_gpu + cfg["headroom_gb"] * 1024 or ram < need_rss:
                    continue
                extra = {"need_gpu_mb": round(need_gpu), "free_mb": round(free)}
                if self._start(task, fam, i, inflight, self._threads(ncpu, load), extra) is not None:
                    st.launched(n, now, self.guard, cfg["window_s"], self._rate(st))
                    ram -= need_rss
                    break
        return ram

    def _launch_cpu(self, now: float, ram: float, ncpu: int, load: float) -> None:
        """CPU lane: at most one new job per tick, no GPU memory check; free CPUs must cover cpu_threads and
        MemAvailable its RSS (learned per family on this lane); settle_s between CPU launches."""
        cfg = self.cfg
        if self.cpu_last is not None and now - self.cpu_last < cfg["settle_s"]:
            return
        cap = cfg["cpu_jobs_max"]
        if cap is not None and sum(1 for j in self.jobs.values() if j.gpu == CPU) >= cap:
            return
        k, free = int(cfg["cpu_threads"]), self._free_cpus(ncpu, load)
        if free < k:
            return
        inflight = self._inflight()
        for task, fam in self._candidates(inflight, None):
            need_rss = self._est(fam, "cpu")[1] * cfg["safety"]
            if ram < need_rss:
                continue
            extra = {"need_rss_mb": round(need_rss), "free_cpus": round(free, 1)}
            if self._start(task, fam, CPU, inflight, k, extra) is not None:
                self.cpu_last = now
                return

    def _free_cpus(self, ncpu: int, load: float) -> float:
        """cpu_count minus the load that is not ours, minus the threads our running jobs hold."""
        ours = sum(j.threads for j in self.jobs.values())
        return ncpu - max(0.0, load - ours) - ours

    def _candidates(self, inflight: set, gpu: int | None):
        """(task, family) with work to start, in priority order (spec order, then task order): on this GPU, or on the
        CPU lane (gpu None: the units of cpu_models only; command tasks always take a GPU)."""
        retries, lane = self.cfg["retries"], "gpu" if gpu is not None else "cpu"
        for s in self.specs:
            rd = self.rds[s.out]
            if rd.flag("STOP", s.name).exists() or rd.flag("ABORT", s.name).exists():
                continue
            for t in s.tasks:
                lanes = t.families if t.kind == "units" else {"gpu": None}
                if lane not in lanes or (lane == "gpu" and t.gpus is not None and gpu not in t.gpus):
                    continue
                if not all(self._done(s.task(n)) for n in t.after):
                    continue
                if t.kind == "command":
                    if not self._done(t) and t.key not in inflight and rd.failures.get(t.key, 0) <= retries:
                        yield t, t.family
                    continue
                seen: set = set()
                for u in t.pending:
                    if (u.lane == lane and u.family not in seen and u.path not in inflight
                            and rd.failures.get(u.rel, 0) <= retries):
                        seen.add(u.family)
                        yield t, u.family
                        if seen == t.families[lane]:
                            break

    def _cut(self, t: Task, fam: str, inflight: set, rd: RunDir, lane: str = "gpu") -> list:
        """A chunk: about chunk_minutes of work (cost x the model's seconds per cost), or units_per_chunk units of
        models not timed yet. Units that failed before are retried together, never with fresh ones, so a retry is
        charged to retried units only; a broken environment (R029: Sundial failed at import) costs a few jobs, not one
        per unit. A unit that kills its worker outright takes the chunk's unfinished units through the retries with
        it (reported in events.jsonl)."""
        limit, out, est, untimed, tries = self.cfg["chunk_minutes"] * 60, [], 0.0, 0, None
        for u in t.pending:
            if u.family != fam or u.lane != lane or u.path in inflight:  # a chunk never mixes the lanes
                continue
            n = rd.failures.get(u.rel, 0)
            if n > self.cfg["retries"] or (tries is not None and n != tries):
                continue
            tries = n
            out.append(u)
            spc = self._spc(u.model)
            if spc is None:
                untimed += 1
            else:
                est += u.cost * spc
            if est >= limit or untimed >= self.cfg["units_per_chunk"]:
                break
        return out

    def _start(self, t: Task, fam: str, gpu: int, inflight: set, threads: int, extra: dict) -> Job | None:
        """Cut the chunk (units) and launch the job on this GPU, or on the CPU lane (gpu CPU)."""
        rd = self.rds[t.out]
        while True:  # unique against adopted claims and the chunk files kept from earlier runs
            self.seq += 1
            jid = f"{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}-{os.getpid()}-{self.seq:04d}-{safe(t.name)}"
            if jid not in self.jobs and not (rd.claims / f"{jid}.json").exists() and not (
                    rd.chunks / f"{jid}.json").exists():
                break
        ctx = {"out": t.out, "repo": self.site.repo, "base": self.site.base}
        if t.kind == "units":
            units = self._cut(t, fam, inflight, rd, "cpu" if gpu == CPU else "gpu")
            if not units:
                return None
            chunk = rd.chunks / f"{jid}.json"
            write_json(chunk, [u.raw for u in units])
            argv = [self._python(fam), *(expand(str(a), {**ctx, "chunk": chunk}) for a in self.cfg["units_cmd"])]
            job = Job(rd, jid, t.spec, t.name, t.kind, fam, gpu, [u.rel for u in units], None, None,
                      chunk.relative_to(rd.path).as_posix(), time.time(), threads)
            inflight.update(u.path for u in units)
            cost = sum(u.cost for u in units)
        else:
            argv = [self._python(fam), *t.argv]
            job = Job(rd, jid, t.spec, t.name, t.kind, fam, gpu, [], t.key, str(t.done), None, time.time(), threads)
            inflight.add(t.key)
            cost = 1.0
        write_json(job.file("json"), job.claim())  # the claim exists before the worker does
        env = self._env(gpu, threads, t.out)
        self._freeze(rd, fam, env)
        wrapper = [sys.executable, str(Path(__file__).resolve()), "_exec", "--dir", str(rd.claims), "--job", jid,
                   "--", *argv]
        try:
            with open(self.site.logs_root / t.spec / f"{jid}.log", "ab") as log:
                job.popen = subprocess.Popen(wrapper, cwd=self.site.repo, env=env, stdin=subprocess.DEVNULL,
                                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as e:  # e.g. no process slot on a loaded machine: try again on a later tick
            job.file("json").unlink(missing_ok=True)
            rd.event("launch_error", job=jid, task=t.name, error=repr(e)[:300])
            return None
        job.pid = job.popen.pid
        self.jobs[jid] = job
        rd.event("launch", job=jid, spec=t.spec, task=t.name, family=fam, gpu=gpu, lane=job.lane,
                 units=len(job.units), cost=round(cost, 3), threads=threads, **extra)
        what = f"{len(job.units)} units" if job.units else "command"
        print(f"{utc()} launch  {jid} {job.lane} {job.where} [{fam}] {what}, {threads} threads", flush=True)
        return job

    def _threads(self, ncpu: int, load: float) -> int:
        """'auto': clamp(floor(free CPUs / (our workers + 1)), 1, threads_max); free = cpu_count - others' load."""
        if str(self.cfg["threads"]) != "auto":
            return int(self.cfg["threads"])
        ours = sum(j.threads for j in self.jobs.values())
        free = ncpu - max(0.0, load - ours)
        return max(1, min(int(self.cfg["threads_max"]), int(free // (len(self.jobs) + 1))))

    def _env(self, gpu: int, threads: int, out: Path) -> dict:
        env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
        env.update(self.site.env)
        env["CUDA_VISIBLE_DEVICES"] = "" if gpu == CPU else str(gpu)  # empty: run_units starts one CPU worker
        env["MNARFM_RUN_OUT"] = str(out)  # the run folder: units built before it existed name checkpoints under it
        env.update({v: str(threads) for v in self.cfg["thread_env"]})
        return env

    def _freeze(self, rd: RunDir, fam: str, env: dict) -> None:
        """env_<family>.txt: the family environment's packages, once per run folder and start (as server_run.sh)."""
        if not self.cfg["freeze"] or (rd.path, fam) in self.frozen:
            return
        self.frozen.add((rd.path, fam))
        py = self._python(fam)
        cmd = ["uv", "pip", "freeze", "--python", py] if shutil.which("uv") else [py, "-m", "pip", "freeze"]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=300, env=env)
            text = r.stdout or f"(no package list: {r.stderr.strip()[-500:]})\n"
        except (OSError, subprocess.SubprocessError) as e:
            text = f"(no package list: {e})\n"
        (rd.path / f"env_{fam}.txt").write_text(text, encoding="utf-8")

    # ---- estimates
    def _python(self, fam: str) -> str:
        tmpl = (self.cfg.get("python_by_family") or {}).get(fam, self.cfg["python"])
        return expand(str(tmpl), {"base": self.site.base, "repo": self.site.repo, "family": fam})

    @staticmethod
    def _fpkey(fam: str, lane: str) -> str:
        return fam if lane == "gpu" else f"{fam}:cpu"  # footprints are learned per (family, lane)

    def _est(self, fam: str, lane: str = "gpu") -> tuple[float, float]:
        """(GPU MiB, RSS MiB) one job of the family reaches on this lane: the max observed, else families.yaml's
        gpu_gb_hint and the defaults (a CPU job needs no GPU memory)."""
        seen = self.fp.get(self._fpkey(fam, lane), {})
        rss = seen.get("rss_mb") or float(self.cfg["rss_gb_default"]) * 1024
        if lane == "cpu":
            return 0.0, rss
        hint = (self.families.get(fam) or {}).get("gpu_gb_hint")
        return seen.get("gpu_mb") or float(self.cfg["gpu_gb_default"] if hint is None else hint) * 1024, rss

    def _grow(self, j: Job) -> tuple[float, float]:
        """What a running job may still allocate (GPU, RSS): a young worker has not reached its footprint yet."""
        g, r = self._est(j.family, j.lane)
        return max(0.0, g - j.gpu_mb), max(0.0, r - j.rss_mb)

    def _growth(self, gpu: int) -> float:
        return sum(self._grow(j)[0] for j in self.jobs.values() if j.gpu == gpu)

    def _spc(self, model: str) -> float | None:
        s, c = self.rates.get(model, (0.0, 0.0))
        return s / c if c > 0 else None

    def _rate(self, g: GpuState):
        known = [s / c for s, c in self.rates.values() if c > 0]
        fallback = sum(known) / len(known) if known else 1.0
        return lambda a, b: g.rate(a, b, lambda m: self._spc(m) or fallback)

    # ---- small queries
    def _gst(self, i: int) -> GpuState:
        return self.gpu.setdefault(int(i), GpuState(int(i)))

    def _n(self, gpu: int) -> int:
        return sum(1 for j in self.jobs.values() if j.gpu == gpu)

    def _done(self, t: Task) -> bool:
        if t.kind == "units":
            return not t.pending
        t.is_done = t.is_done or t.done.exists()
        return t.is_done

    def _inflight(self) -> set:
        s: set = set()
        for j in self.jobs.values():
            if j.kind == "units":
                s.update(j.rd.path / r for r in j.units)
            else:
                s.add(j.key)
        return s

    def _event_all(self, ev: str, **kw) -> None:
        for rd in self.rds.values():
            rd.event(ev, **kw)

    def _state(self, now: float, gpus: list[dict], ncpu: int, load: float) -> None:
        """A snapshot for 'status' (written every tick)."""
        w, cpu_jobs = self.cfg["window_s"], [j for j in self.jobs.values() if j.gpu == CPU]
        snap = {"t": time.time(), "pid": os.getpid(), "start": pid_start(os.getpid()),
                "specs": [str(s.path) for s in self.specs], "jobs": len(self.jobs),
                "cpu": {"jobs": len(cpu_jobs), "threads": sum(j.threads for j in cpu_jobs), "ncpu": ncpu,
                        "load": round(load, 1), "free_cpus": round(self._free_cpus(ncpu, load), 1)},
                "rates": {m: s / c for m, (s, c) in self.rates.items() if c > 0}, "footprints": self.fp,
                "gpus": [{**g, "ours": self._n(g["index"]), "held": self.gpu[g["index"]].held,
                          "level": self.gpu[g["index"]].level, "trial": self.gpu[g["index"]].trial is not None,
                          "cooling_s": round(max(0.0, self.gpu[g["index"]].cooldown_until - now)),
                          "units_per_min": round(self.gpu[g["index"]].units_per_min(now - w, now), 2)}
                         for g in gpus]}
        for rd in self.rds.values():
            write_json(rd.sd / "state.json", snap)

    # ---- the loop
    def finished(self) -> bool:
        """No job runs, and no spec can still progress (done, stopped, aborted, or left only with failed work)."""
        if self.jobs:
            return False
        if self.dirty:
            self._refresh()
        return not any(self._active(s) for s in self.specs)

    def _active(self, s: Spec) -> bool:
        rd, retries, memo = self.rds[s.out], self.cfg["retries"], {}
        if rd.flag("STOP", s.name).exists() or rd.flag("ABORT", s.name).exists():
            return False

        def can(t: Task) -> bool:  # not done, and able to progress
            if t.name not in memo:
                memo[t.name] = False
                waiting = [d for d in (s.task(n) for n in t.after) if not self._done(d)]
                memo[t.name] = not self._done(t) and (
                    all(can(d) for d in waiting) if waiting
                    else rd.failures.get(t.key, 0) <= retries if t.kind == "command"
                    else any(rd.failures.get(u.rel, 0) <= retries for u in t.pending))
            return memo[t.name]

        return any(can(t) for t in s.tasks)

    def run(self) -> int:
        self.start()
        try:
            while True:
                self.tick()
                if self.finished():
                    break
                time.sleep(self.cfg["tick_s"])
        finally:
            self.close()
        bad = 0
        for s in self.specs:
            rd = self.rds[s.out]
            rows = task_rows(s, rd.failures, self.cfg["retries"], [], {})
            failed, left = sum(r["failed"] for r in rows), sum(r["total"] - r["done"] for r in rows)
            state = ("stopped" if rd.flag("STOP", s.name).exists() else "aborted" if rd.flag("ABORT", s.name).exists()
                     else "complete" if not left else "incomplete")
            bad += failed + (state == "incomplete")
            print(f"{s.name}: {state}, {left} units or tasks left, {failed} failed (events in {rd.path})", flush=True)
        return 1 if bad else 0

    def close(self) -> None:
        for rd in self.rds.values():
            rd.event("exit", pid=os.getpid(), jobs=len(self.jobs))
            lock = read_json(rd.sd / "scheduler.json")
            if lock and lock.get("pid") == os.getpid():
                (rd.sd / "scheduler.json").unlink(missing_ok=True)


# ---------------------------------------------------------------- status, stop, abort, the job wrapper

def task_rows(spec: Spec, failures: dict, retries: int, claims: list, rates: dict) -> list[dict]:
    """Per task: done / total units (a command task counts one), running jobs, failed, and the work left in seconds
    of one worker (measured seconds per cost; models not timed yet are counted in 'untimed')."""
    rows = []
    for t in spec.tasks:
        running = sum(1 for c in claims if c and c.get("spec") == spec.name and c.get("task") == t.name)
        if t.kind == "units":
            left = [u for u in t.units if not u.path.exists()]
            live = [u for u in left if failures.get(u.rel, 0) <= retries]
            rows.append({"task": t.name, "total": len(t.units), "done": len(t.units) - len(left), "running": running,
                         "failed": len(left) - len(live), "left_s": sum(u.cost * rates[u.model] for u in live
                                                                        if u.model in rates),
                         "untimed": sum(1 for u in live if u.model not in rates)})
        else:
            done = t.done.exists()
            failed = not done and failures.get(t.key, 0) > retries
            r = rates.get(f"cmd:{t.family}")
            rows.append({"task": t.name, "total": 1, "done": int(done), "running": running, "failed": int(failed),
                         "left_s": r if (r and not done and not failed) else 0.0,
                         "untimed": int(not done and not failed and not r)})
    return rows


def status_text(target, cfg: dict) -> str:
    site = Site.of(cfg)
    target = Path(target)
    rd = target.resolve() if target.is_dir() else spec_head(target, site)[1]
    state = read_json(rd / "sched" / "state.json") or {}
    paths = state.get("specs", []) if target.is_dir() else [target]
    fams, cache = load_families(site.families), {}
    specs = [load_spec(p, site, fams, cache) for p in paths]
    claims = [read_json(f) for f in sorted((rd / "sched" / "claims").glob("*.json"))]
    failures = read_json(rd / "sched" / "failures.json", {}) or {}
    rates = state.get("rates", {})
    out = [f"run folder {rd}"]
    if state:
        up = pid_alive(state["pid"], state.get("start"))
        out.append(f"scheduler pid {state['pid']} {'running' if up else 'not running'}; "
                   f"state {time.time() - state['t']:.0f} s old")
        out.append("GPU  ours  free/total GB  held  units/min")
        for g in state.get("gpus", []):
            held = "-" if g["held"] is None else str(g["held"])
            note = (" (guard trial)" if g["trial"] else "") + (f" (cooling {g['cooling_s']} s)" if g["cooling_s"] else "")
            out.append(f"{g['index']:>3}  {g['ours']:>4}  {g['free_mb'] / 1024:6.1f}/{g['total_mb'] / 1024:5.1f}"
                       f"  {held:>4}  {g['units_per_min']:9.1f}{note}")
        c = state.get("cpu")
        if c:
            out.append(f"CPU lane: {c['jobs']} jobs holding {c['threads']} threads; free CPUs {c['free_cpus']} of "
                       f"{c['ncpu']} (load average {c['load']})")
    else:
        out.append("no scheduler state yet")
    out.append("task                                 done/total  running  failed  left (worker-h)")
    left, untimed = 0.0, 0
    for s in specs:
        for r in task_rows(s, failures, cfg["retries"], claims, rates):
            left, untimed = left + r["left_s"], untimed + r["untimed"]
            out.append(f"{s.name + ':' + r['task']:36s} {r['done']:>6}/{r['total']:<6} {r['running']:>6}  "
                       f"{r['failed']:>6}  {r['left_s'] / 3600:8.2f}")
    n = sum(1 for c in claims if c)
    eta = f"ETA ~ {left / n / 3600:.1f} h at {n} running jobs" if n else "no job running"
    out.append(f"{eta}; {left / 3600:.1f} worker-h left (seconds per cost measured on this run; {untimed} units or "
               "tasks of untimed models not counted)")
    return "\n".join(out)


def cmd_exec(a) -> None:
    """The job wrapper, leader of the job's session: records its pid, runs the job, records the exit code (so a
    scheduler that restarted meanwhile still learns it), and exits with it."""
    d, argv = Path(a.dir), a.argv[1:] if a.argv[:1] == ["--"] else a.argv
    signal.signal(signal.SIGTERM, lambda *_: None)  # abort stops the job; the wrapper stays to record its exit
    write_json(d / f"{a.job}.pid", {"pid": os.getpid(), "start": pid_start(os.getpid())})
    try:
        rc = subprocess.call(argv)
    except OSError as e:
        print(f"sched: cannot start {argv[:1]}: {e}", flush=True)
        rc = 127
    write_json(d / f"{a.job}.exit", {"rc": rc, "end": time.time()})
    sys.exit(rc if rc >= 0 else 128 - rc)


def cmd_abort(a, cfg: dict) -> None:
    name, out = spec_head(a.spec, Site.of(cfg))
    rd = RunDir(out)
    rd.flag("ABORT", name).touch()
    jobs = []
    for cf in sorted(rd.claims.glob("*.json")):
        c, p = read_json(cf), read_json(cf.with_suffix(".pid"))
        if c and p and c.get("spec") == name and pid_alive(p["pid"], p.get("start")):
            jobs.append(p)
    if os.name != "posix":
        print(f"abort {name}: flag written; a running scheduler stops its jobs (no signals from here on {os.name})")
        return
    for p in jobs:
        kill_session(int(p["pid"]), signal.SIGTERM)
    deadline = time.time() + cfg["abort_grace_s"]
    while time.time() < deadline and any(pid_alive(p["pid"], p.get("start")) for p in jobs):
        time.sleep(0.5)
    left = [p for p in jobs if pid_alive(p["pid"], p.get("start"))]
    for p in left:
        kill_session(int(p["pid"]), signal.SIGKILL)
    print(f"abort {name}: {len(jobs)} jobs stopped ({len(left)} needed SIGKILL); finished units stay in {out}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("specs", nargs="+")
    for name in ("status", "stop", "abort"):
        sub.add_parser(name).add_argument("spec", help="a spec file (status: or a run folder)")
    for p in (r, *(sub.choices[n] for n in ("status", "stop", "abort"))):
        p.add_argument("--config", default=None, help=f"knobs overlaid on {DEFAULTS.relative_to(ROOT)}")
    e = sub.add_parser("_exec")
    e.add_argument("--dir", required=True)
    e.add_argument("--job", required=True)
    e.add_argument("argv", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    if a.cmd == "_exec":
        return cmd_exec(a)
    cfg = load_config(a.config)
    if a.cmd == "run":
        sys.exit(Scheduler(a.specs, cfg).run())
    if a.cmd == "status":
        print(status_text(a.spec, cfg))
    elif a.cmd == "stop":
        name, out = spec_head(a.spec, Site.of(cfg))
        RunDir(out).flag("STOP", name).touch()
        print(f"stop {name}: no new launches; running jobs finish, then the scheduler exits")
    else:
        cmd_abort(a, cfg)


if __name__ == "__main__":
    main()
