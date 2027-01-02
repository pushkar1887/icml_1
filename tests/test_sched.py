"""scripts/sched.py (the lab server's job scheduler) and the runner changes it relies on (plan.md §12.4, §12.7).

The scheduler is driven tick by tick with a fake resource probe, a fake clock and real worker processes: a tiny fake
worker writes the output files of its chunk (or exits 75, fails, or waits for a gate file). Checked: spec loading and the
path guard; chunking and priority order; the ramp (one launch per GPU per tick, settle time, memory gating with the
growth our young workers still have to make); the throughput guard; OOM backoff; ``after``; resume after the scheduler
is killed (live claims adopted, dead ones released, no unit written twice); STOP; retries (a broken environment costs
one job per attempt); abort (POSIX); the CPU lane (cpu_models never reach a GPU and GPU models never a CPU job; empty
CUDA_VISIBLE_DEVICES; one launch per tick gated by free CPUs and RAM; resume keeps the lane). Runner: a
CUDA OOM is logged "oom", not halved and not written, and run_units exits 75; every log line carries its run id.
"""

import argparse
import importlib.util
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mnarfm import runner  # noqa: E402
from mnarfm.families import load as load_families  # noqa: E402


def _module(name):
    spec = importlib.util.spec_from_file_location(f"{name}_script", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses look their module up; not "sched": that is a stdlib module
    spec.loader.exec_module(mod)
    return mod


sched, run_units_script = _module("sched"), _module("run_units")

FAKE = r'''
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, {src!r})
from mnarfm.runner import Unit, safe_name


def wait(p):
    t0 = time.time()
    while not Path(p).exists():
        if time.time() - t0 > 60:
            sys.exit("fake worker: waited 60 s for " + p)
        time.sleep(0.02)


def append(path, text):  # several fake jobs append at once, and Windows has no atomic append: take a lock file
    t0 = time.time()
    while True:
        try:
            fd = os.open(str(path) + ".lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            if time.time() - t0 > 30:
                raise
            time.sleep(0.005)
    try:
        with open(path, "a") as f:
            f.write(text)
    finally:
        os.close(fd)
        os.remove(str(path) + ".lock")


args = sys.argv[1:]
if args[0] == "--units":  # a units job: fake --units <chunk> --out <run folder>
    units, out = json.loads(Path(args[1]).read_text()), Path(args[3])
    cvd = os.environ["CUDA_VISIBLE_DEVICES"]
    gpu = int(cvd) if cvd else None  # empty: a CPU job (the runner logs gpu None for its CPU worker)
    append(out / "calls.jsonl", json.dumps({{"units": [u["config_id"] for u in units], "gpu": gpu, "cvd": cvd,
                                             "home": os.environ["HOME"], "threads": os.environ["MNARFM_TORCH_THREADS"],
                                             "run_out": os.environ["MNARFM_RUN_OUT"]}}) + "\n")
    if any(u["payload"].get("fake") == "crash" for u in units):
        sys.exit("fake worker: broken environment")  # exit 1 before any unit, as an import error would
    rc = 0
    for u in units:
        p = u["payload"]
        if "gate" in p:
            wait(p["gate"])
        if p.get("fake") == "fail":
            rc = 1
            continue
        mark = out / (safe_name(u["config_id"]) + ".oom")
        if p.get("fake") == "oom_once" and not mark.exists():
            mark.touch()
            sys.exit(75)
        path = Unit(u["run_id"], u["config_id"], u["shard_id"]).out_path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")
        append(out / "writes.txt", u["config_id"] + "\n")
        append(out / "runner_log.jsonl", json.dumps({{"run_id": u["run_id"], "unit": [u["config_id"], u["shard_id"]],
                                                      "gpu": gpu, "status": "ok", "seconds": 1.0}}) + "\n")
    sys.exit(rc)
if len(args) > 1:  # a command job: fake <done path> [<gate>]; the done file holds its MNARFM_RUN_OUT
    wait(args[1])
Path(args[0]).parent.mkdir(parents=True, exist_ok=True)
Path(args[0]).write_text(os.environ["MNARFM_RUN_OUT"])
'''


class FakeProbe:
    """GPUs with settable free memory; per-job GPU memory and RSS keyed by the job's (wrapper's) pid."""

    def __init__(self, n=2, free_gb=90.0):
        self.free = {i: free_gb * 1024 for i in range(n)}
        self.usage, self.rss, self.popens = {}, {}, {}
        self.mem, self.ncpu, self.load = 10.0**6, 64, 0.0

    def gpus(self):
        return [{"index": i, "uuid": f"GPU-{i}", "total_mb": 96 * 1024.0, "used_mb": 96 * 1024.0 - f, "free_mb": f}
                for i, f in self.free.items()]

    def apps(self):
        return [(pid, "GPU-x", mb) for pid, mb in self.usage.items()]

    def procs(self):
        return {pid: (pid, self.rss.get(pid, 0.0)) for pid in set(self.usage) | set(self.rss)}

    def cpu(self):
        return self.ncpu, self.load

    def mem_available_mb(self):
        return self.mem

    def alive(self, pid, start):  # jobs of an earlier scheduler object in the same test are this process's children
        p = self.popens.get(pid)
        return p is not None and p.poll() is None


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


@pytest.fixture
def lab(tmp_path):
    """A base folder with a fake worker, a families file and gates; releases every gate and stops leftover jobs."""
    (tmp_path / "fake_worker.py").write_text(FAKE.format(src=str(ROOT / "src")), encoding="utf-8")
    (tmp_path / "families.yaml").write_text("families:\n  fa: {models: [ma, mc], cpu_models: [mc]}\n"  # mc: CPU lane
                                            "  fb: {models: [mb], gpu_gb_hint: 1.0}\n", encoding="utf-8")
    made, gates = [], []

    class Lab:
        base = tmp_path

        def gate(self, name):
            gates.append(tmp_path / "gates" / name)
            (tmp_path / "gates").mkdir(exist_ok=True)
            return str(gates[-1])

        def units(self, name, rows, run_id="R9"):
            """rows: (config_id, model, cost, payload extras)."""
            f = tmp_path / f"{name}.json"
            f.write_text(json.dumps([{"run_id": run_id, "config_id": c, "shard_id": 0, "cost": cost,
                                      "payload": {"model": m, **(extra or {})}} for c, m, cost, extra in rows]))
            return str(f)

        def spec(self, name, tasks, out=None):
            f = tmp_path / f"{name}.yaml"
            f.write_text(yaml.safe_dump({"name": name, **({"out": out} if out else {}), "tasks": tasks}))
            return str(f)

        def cfg(self, **over):
            d = {"base": str(tmp_path), "families": str(tmp_path / "families.yaml"), "python": sys.executable,
                 "units_cmd": [str(tmp_path / "fake_worker.py"), "--units", "{chunk}", "--out", "{out}"],
                 "freeze": False, "settle_s": 0, "min_gain": None, "safety": 1.0, "gpu_gb_default": 3.0,
                 "rss_gb_default": 1.0, "units_per_chunk": 1, "cooldown_s": 300, "probe_s": 1000,
                 "launch_grace_s": 5, "abort_grace_s": 5}
            d.update(over)
            return sched.load_config(d)

        def sched(self, specs, cfg, probe=None, clock=None):
            s = sched.Scheduler(specs, cfg, probe or FakeProbe(), clock or Clock())
            made.append(s)
            s.start()
            return s

    yield Lab()
    for g in gates:
        Path(g).touch()
    for s in made:
        for j in list(s.jobs.values()):
            if j.popen is not None and j.popen.poll() is None:
                j.popen.kill()


def _settle(s, left=0, timeout=30):
    """Reap finished jobs, launching nothing, until at most ``left`` jobs run."""
    t0 = time.time()
    while True:
        s._reap(s.clock())
        s._read_logs(s.clock())
        if len(s.jobs) <= left:
            return
        assert time.time() - t0 < timeout, f"{len(s.jobs)} jobs still running"
        time.sleep(0.05)


def _run(s, timeout=60):
    """Tick (the clock moves 1 s per tick) until the scheduler has nothing left to do."""
    t0 = time.time()
    while True:
        s.tick()
        if s.finished():
            return
        assert time.time() - t0 < timeout, "the run did not finish"
        s.clock.t += 1.0
        time.sleep(0.05)


def _writes(s, spec_name=None):
    out = next(iter(s.rds))
    f = out / "writes.txt"
    return f.read_text().split() if f.exists() else []


def _events(s, ev):
    rd = next(iter(s.rds.values()))
    return [e for e in map(json.loads, (rd.path / "events.jsonl").read_text().splitlines()) if e["ev"] == ev]


def _chunk_units(s, job):
    return [u["config_id"] for u in json.loads((job.rd.path / job.chunk).read_text())]


# ---------------------------------------------------------------- loading and guards

def test_spec_loading_placeholders_and_guards(lab):
    u = lab.units("u", [("c0", "ma", 1.0, None), ("c1", "mb", 2.0, None), ("c2", "ma", 3.0, None)])
    sp = lab.spec("S", [{"name": "score", "units": u, "match": "c[01]", "after": ["train"]},
                        {"name": "train", "family": "fa", "command": ["x.py", "--out", "{out}/ctl", '{"a": 1}'],
                         "done": "{out}/ctl/w.pt"}])
    site = sched.Site.of(lab.cfg())
    spec = sched.load_spec(sp, site, load_families(lab.base / "families.yaml"))
    assert spec.out == (lab.base / "runs" / "S").resolve()
    train, score = spec.task("train"), spec.task("score")
    assert train.argv == ["x.py", "--out", f"{spec.out}/ctl", '{"a": 1}']  # other braces stay
    assert train.done == Path(f"{spec.out}/ctl/w.pt") and train.family == "fa"
    assert [x.raw["config_id"] for x in score.units] == ["c1", "c0"]  # match, then largest cost first
    assert score.families == {"gpu": {"fa", "fb"}}
    assert score.units[0].path == runner.Unit("R9", "c1", 0).out_path(spec.out)
    cache = {}  # two tasks on one units file: parsed once, split by their patterns
    two = sched.load_spec(lab.spec("T2", [{"name": "x", "units": u, "match": "c0"},
                                          {"name": "y", "units": u, "match": "c[12]"}]),
                          site, load_families(lab.base / "families.yaml"), cache)
    assert len(cache) == 1 and [len(t.units) for t in two.tasks] == [1, 2]

    with pytest.raises(SystemExit, match="outside the base folder"):
        sched.Site.of(lab.cfg(runs_root=str(lab.base.parent / "elsewhere")))
    with pytest.raises(SystemExit, match="outside the base folder"):
        sched.Site.of(lab.cfg(env={"HF_HOME": str(lab.base.parent / "hf")}))
    with pytest.raises(SystemExit, match="unknown scheduler knobs"):
        lab.cfg(gpus=[0])
    fams = load_families(lab.base / "families.yaml")
    bad = lab.spec("B", [{"name": "a", "units": u, "after": ["zz"]}])
    with pytest.raises(SystemExit, match="unknown tasks"):
        sched.load_spec(bad, site, fams)
    loop = lab.spec("L", [{"name": "a", "units": u, "after": ["b"]}, {"name": "b", "units": u, "after": ["a"]}])
    with pytest.raises(SystemExit, match="loops"):
        sched.load_spec(loop, site, fams)


def test_defaults_and_trial_spec_load():
    cfg = sched.load_config()
    assert cfg["headroom_gb"] == 0 and cfg["min_gain"] > 0 and str(cfg["threads"]) == "auto"
    assert {"HOME", "HF_HOME", "TMPDIR", "MNARFM_ALLOW_RAW"} <= set(cfg["env"])
    site = sched.Site.of(cfg)
    assert sched.inside(site.cache_root, site.base) and all(
        sched.inside(Path(v), site.base) for v in site.env.values() if os.path.isabs(v))
    trial = yaml.safe_load((ROOT / "configs" / "sched" / "R030_trial.yaml").read_text())
    assert trial["out"] == "R030_trial" and all((ROOT / t["units"]).is_file() for t in trial["tasks"])


# ---------------------------------------------------------------- chunking, priority, ramp

def test_chunks_follow_priority_and_group_by_family(lab):
    a = lab.units("a", [("a_m1", "ma", 1.0, None), ("a_m3", "ma", 3.0, None), ("a_m2", "ma", 2.0, None),
                        ("a_b5", "mb", 5.0, None), ("a_b1", "mb", 1.0, None)])
    b = lab.units("b", [("b0", "ma", 1.0, None), ("b1", "ma", 1.0, None)])
    sp = lab.spec("P", [{"name": "A", "units": a}, {"name": "B", "units": b}])
    s = lab.sched([sp], lab.cfg(units_per_chunk=2), FakeProbe(n=1))
    _run(s)
    launches = [(e["task"], e["family"], e["units"]) for e in _events(s, "launch")]
    assert launches == [("A", "fb", 2), ("A", "fa", 2), ("A", "fa", 1), ("B", "fa", 2)]
    chunks = sorted((s.rds[s.specs[0].out].chunks).glob("*.json"))
    assert [[u["config_id"] for u in json.loads(c.read_text())] for c in chunks] == [
        ["a_b5", "a_b1"], ["a_m3", "a_m2"], ["a_m1"], ["b0", "b1"]]
    assert sorted(_writes(s)) == sorted(["a_m1", "a_m3", "a_m2", "a_b5", "a_b1", "b0", "b1"])
    timing = (s.specs[0].out / "timing.tsv").read_text().splitlines()
    assert timing[0] == "units\tstart_utc\tend_utc\twall_s\tgpu\texit" and len(timing) == 5
    assert all(line.split("\t")[5] == "0" and line.startswith("sched/chunks/") for line in timing[1:])
    assert s._spc("ma") == pytest.approx(5 / 8) and s._spc("mb") == pytest.approx(2 / 6)  # 1 s per unit, in the log
    text = sched.status_text(sp, lab.cfg(units_per_chunk=2))
    assert "P:A" in text and "5/5" in text and "P:B" in text and "2/2" in text


def test_cut_sizes_chunks_from_measured_rates_and_keeps_retries_apart(lab):
    a = lab.units("a", [("m1", "ma", 1.0, None), ("m3", "ma", 3.0, None), ("m2", "ma", 2.0, None)])
    s = lab.sched([lab.spec("C", [{"name": "A", "units": a}])], lab.cfg(chunk_minutes=5, units_per_chunk=20))
    t, rd = s.specs[0].tasks[0], s.rds[s.specs[0].out]
    ids = lambda units: [u.raw["config_id"] for u in units]  # noqa: E731
    assert ids(s._cut(t, "fa", set(), rd)) == ["m3", "m2", "m1"]  # not timed yet: up to units_per_chunk
    s.rates["ma"] = [120.0, 1.0]  # 120 s per unit of cost
    assert ids(s._cut(t, "fa", set(), rd)) == ["m3"]  # 360 s >= 5 min
    s.cfg["chunk_minutes"] = 10
    assert ids(s._cut(t, "fa", set(), rd)) == ["m3", "m2"]  # 600 s
    rd.failures[t.units[1].rel] = 1  # m2 failed once: not mixed into a chunk of fresh units
    assert ids(s._cut(t, "fa", set(), rd)) == ["m3", "m1"]
    rd.failures[t.units[0].rel] = 1  # m3 too: a retry chunk of both
    assert ids(s._cut(t, "fa", set(), rd)) == ["m3", "m2"]
    rd.failures[t.units[0].rel] = 3  # past retries: never again
    assert ids(s._cut(t, "fa", {t.units[2].path}, rd)) == ["m2"]


def test_ramp_one_launch_per_gpu_per_tick_settle_and_memory(lab):
    g = lab.gate("go")
    u = lab.units("u", [(f"c{i}", "ma", 1.0, {"gate": g}) for i in range(8)])
    probe, clock = FakeProbe(n=2), Clock()
    probe.free = {0: 2 * 1024.0, 1: 20 * 1024.0}
    s = lab.sched([lab.spec("R", [{"name": "A", "units": u}])], lab.cfg(settle_s=30), probe, clock)
    on = lambda: sorted(j.gpu for j in s.jobs.values())  # noqa: E731

    s.tick()  # GPU 0 has 2 GB free, a job needs 3: only GPU 1
    assert on() == [1]
    first = next(iter(s.jobs.values()))
    clock.t += 10
    s.tick()  # GPU 1 is settling, GPU 0 still lacks memory
    assert on() == [1]
    probe.usage[first.pid], probe.free[1] = 3072.0, 17 * 1024.0  # its allocation shows
    clock.t += 21
    s.tick()
    assert on() == [1, 1] and s.fp["fa"]["gpu_mb"] == 3072.0  # learned footprint
    probe.free[0] = 10 * 1024.0  # another user's job ended on GPU 0
    clock.t += 1
    s.tick()  # GPU 0 now fits one; GPU 1 launched 1 s ago
    assert on() == [0, 1, 1]
    probe.free[0] = 5 * 1024.0  # 5 GB free, but GPU 0's young worker may still take 3 of them
    clock.t += 40
    s.tick()  # GPU 0: 5 - 3 < 3, no; GPU 1: 17 - 3 (the second worker's growth) >= 3, yes
    assert on() == [0, 1, 1, 1]
    for j in s.jobs.values():
        probe.usage[j.pid] = 3072.0
    probe.free = {0: 90 * 1024.0, 1: 90 * 1024.0}
    clock.t += 40
    s.tick()  # plenty everywhere: still one launch per GPU and tick
    assert on() == [0, 0, 1, 1, 1, 1]
    Path(g).touch()
    _settle(s)
    assert sorted(_writes(s)) == [f"c{i}" for i in range(6)]
    calls = [json.loads(x) for x in (s.specs[0].out / "calls.jsonl").read_text().splitlines()]
    assert len(calls) == 6 and {c["gpu"] for c in calls} == {0, 1}  # CUDA_VISIBLE_DEVICES = the job's GPU
    assert all(sched.inside(Path(c["home"]), lab.base) and int(c["threads"]) >= 1 for c in calls)
    assert {c["run_out"] for c in calls} == {str(s.specs[0].out)}  # MNARFM_RUN_OUT = the absolute run folder


def test_threads_auto_shares_the_free_cpus():
    class S:
        cfg = {"threads": "auto", "threads_max": 8}
        jobs = {}

    assert sched.Scheduler._threads(S, 64, 20.0) == 8  # 44 free CPUs, one worker: capped at threads_max
    S.jobs = {i: argparse.Namespace(threads=8) for i in range(10)}
    assert sched.Scheduler._threads(S, 64, 100.0) == 4  # others' load 20: 44 free over 11 workers
    S.jobs = {i: argparse.Namespace(threads=1) for i in range(100)}
    assert sched.Scheduler._threads(S, 64, 300.0) == 1


# ---------------------------------------------------------------- the throughput guard

def _feed(g, t0, t1, per_min, n):
    """n workers from t0 on, finishing per_min units (model 'm', cost 1) per minute until t1."""
    g.note(t0, n)
    k = int((t1 - t0) / 60 * per_min)
    for i in range(1, k + 1):
        g.work.append((t0 + i * (t1 - t0) / k, "m", 1.0))


def test_guard_holds_when_an_added_worker_adds_little_and_reprobes_later():
    rate = lambda g: (lambda a, b: g.rate(a, b, lambda m: 1.0))  # noqa: E731
    g = sched.GpuState(0)
    g.launched(0, 0.0, True, 600, rate(g))  # the first worker: nothing to compare with
    assert g.level == 1 and g.trial is None
    g.counts.clear()
    _feed(g, 0.0, 600.0, 20, 2)  # two workers, 20 units/min
    g.level = 2
    g.launched(2, 600.0, True, 600, rate(g))  # the third worker goes on trial
    assert g.trial is not None and not g.allows(3, 601.0) and g.allows(2, 601.0)  # replacements only
    _feed(g, 600.0, 1260.0, 21, 3)  # +5% of total = 0.1 of an average worker
    assert g.verdict(1200.0, 60, 600, 0.25, 1200, rate(g)) is None  # the window after it has not filled
    v = g.verdict(1260.0, 60, 600, 0.25, 1200, rate(g))
    assert v[0] == "hold" and v[1] == pytest.approx(0.1, abs=0.02)
    assert g.held == 2 and not g.allows(2, 1300.0) and g.allows(1, 1300.0)  # finishing workers replaced up to 2
    assert g.allows(2, 2460.0)  # probe_s later: one more worker is tried

    g2 = sched.GpuState(1)
    _feed(g2, 0.0, 600.0, 20, 2)
    g2.level = 2
    g2.launched(2, 600.0, True, 600, rate(g2))
    _feed(g2, 600.0, 1260.0, 29, 3)  # +45% of total = 0.9 of an average worker
    assert g2.verdict(1260.0, 60, 600, 0.25, 1200, rate(g2))[0] == "accept" and g2.level == 3 and g2.held is None

    g3 = sched.GpuState(2)
    _feed(g3, 0.0, 600.0, 20, 2)
    g3.level = 2
    g3.launched(2, 600.0, True, 600, rate(g3))
    _feed(g3, 600.0, 1260.0, 20, 2)  # the extra worker did not stay: no evidence, no hold
    assert g3.verdict(1260.0, 60, 600, 0.25, 1200, rate(g3))[0] == "unclear" and g3.held is None


def test_guard_rate_is_weighted_by_seconds_per_cost():
    g = sched.GpuState(0)
    g.work.extend([(10.0, "fast", 1.0), (20.0, "slow", 1.0)])
    assert g.rate(0.0, 60.0, {"fast": 1.0, "slow": 10.0}.get) == pytest.approx(11.0)
    assert g.units_per_min(0.0, 60.0) == pytest.approx(2.0)


# ---------------------------------------------------------------- OOM, after, retries, STOP

def test_oom_requeues_holds_one_lower_cools_down_then_reprobes(lab):
    g0, g1 = lab.gate("g0"), lab.gate("g1")
    u = lab.units("u", [("c0", "ma", 3.0, {"gate": g0, "fake": "oom_once"}), ("c1", "ma", 2.0, {"gate": g1}),
                        ("c2", "ma", 1.0, None), ("c3", "ma", 0.5, None)])
    clock = Clock()
    s = lab.sched([lab.spec("O", [{"name": "A", "units": u}])], lab.cfg(), FakeProbe(n=1), clock)
    s.tick()
    clock.t += 1
    s.tick()
    assert sorted(_chunk_units(s, j)[0] for j in s.jobs.values()) == ["c0", "c1"]
    Path(g0).touch()  # c0 runs out of GPU memory
    _settle(s, left=1)
    st = s.gpu[0]
    assert st.held == 1 and st.cooldown_until == clock.t + 300 and _events(s, "oom")
    assert not s.rds[s.specs[0].out].failures  # an OOM is not a failure
    clock.t += 301
    s.tick()  # cooled down, but one worker (c1) runs and the GPU is held at one
    assert len(s.jobs) == 1
    clock.t = st.reprobe_at + 1
    s.tick()  # probe_s later: one more worker is tried, and c0 (largest cost, requeued) goes first
    assert sorted(_chunk_units(s, j)[0] for j in s.jobs.values()) == ["c0", "c1"] and st.held is None
    Path(g1).touch()
    _run(s)
    assert sorted(_writes(s)) == ["c0", "c1", "c2", "c3"]  # each written once
    rows = [r.split("\t") for r in (s.specs[0].out / "timing.tsv").read_text().splitlines()[1:]]
    assert sorted(r[5] for r in rows) == ["0", "0", "0", "0", "75"]


def test_after_waits_for_the_command_task(lab):
    g = lab.gate("trained")
    u = lab.units("u", [("s0", "ma", 1.0, None), ("s1", "ma", 1.0, None)])
    sp = lab.spec("D", [{"name": "score", "units": u, "after": ["train"]},
                        {"name": "train", "family": "fb", "done": "{out}/ctl/done.txt",
                         "command": [str(lab.base / "fake_worker.py"), "{out}/ctl/done.txt", g]}])
    clock = Clock()
    s = lab.sched([sp], lab.cfg(), FakeProbe(n=2), clock)
    s.tick()
    clock.t += 1
    s.tick()  # the second GPU is free, but 'score' is not ready
    assert [j.kind for j in s.jobs.values()] == ["command"]
    Path(g).touch()
    _settle(s)
    _run(s)
    assert sorted(_writes(s)) == ["s0", "s1"]
    assert (s.specs[0].out / "ctl" / "done.txt").read_text() == str(s.specs[0].out)  # a command job's MNARFM_RUN_OUT
    launches = [e["task"] for e in _events(s, "launch")]
    assert launches[0] == "train" and set(launches[1:]) == {"score"}
    assert "cmd:train" in (s.specs[0].out / "timing.tsv").read_text()


def test_failed_unit_is_retried_then_reported(lab):
    u = lab.units("u", [("bad", "ma", 3.0, {"fake": "fail"}), ("ok1", "ma", 2.0, None), ("ok2", "ma", 1.0, None)])
    sp = lab.spec("F", [{"name": "A", "units": u}])
    s = lab.sched([sp], lab.cfg(units_per_chunk=10, retries=2), FakeProbe(n=1))
    _run(s)
    chunks = [[u["config_id"] for u in json.loads(c.read_text())]
              for c in sorted(s.rds[s.specs[0].out].chunks.glob("*.json"))]
    assert chunks == [["bad", "ok1", "ok2"], ["bad"], ["bad"]]  # only the unfinished unit is retried
    rd = s.rds[s.specs[0].out]
    assert list(rd.failures.values()) == [3] and len(_events(s, "failed")) == 1 and len(_events(s, "retry")) == 2
    assert sorted(_writes(s)) == ["ok1", "ok2"]
    rows = sched.task_rows(s.specs[0], rd.failures, 2, [], {})
    assert rows[0]["failed"] == 1 and rows[0]["done"] == 2


def test_a_broken_environment_costs_one_job_per_attempt_not_one_per_unit(lab):
    u = lab.units("u", [(f"c{i}", "ma", 1.0, {"fake": "crash"}) for i in range(6)] + [("other", "mb", 1.0, None)])
    s = lab.sched([lab.spec("E", [{"name": "A", "units": u}])], lab.cfg(units_per_chunk=6, retries=2),
                  FakeProbe(n=1))
    _run(s)
    fa_jobs = [e for e in _events(s, "launch") if e["family"] == "fa"]
    assert [e["units"] for e in fa_jobs] == [6, 6, 6]  # the same six units, retried together
    assert len(_events(s, "failed")) == 6 and _writes(s) == ["other"]


def test_stop_lets_running_jobs_finish_and_launches_nothing(lab):
    g = lab.gate("go")
    u = lab.units("u", [(f"c{i}", "ma", 1.0, {"gate": g}) for i in range(3)])
    sp = lab.spec("T", [{"name": "A", "units": u}])
    cfg_file = lab.base / "cfg.yaml"
    cfg_file.write_text(yaml.safe_dump({"base": str(lab.base), "families": str(lab.base / "families.yaml")}))
    clock = Clock()
    s = lab.sched([sp], lab.cfg(), FakeProbe(n=1), clock)
    s.tick()
    sched.main(["stop", sp, "--config", str(cfg_file)])
    assert s.rds[s.specs[0].out].flag("STOP", "T").is_file()
    clock.t += 100
    s.tick()
    assert len(s.jobs) == 1 and not s.finished()
    Path(g).touch()
    _settle(s)
    assert s.finished() and len(_writes(s)) == 1
    again = lab.sched([sp], lab.cfg(), FakeProbe(n=1), clock)  # a new 'run' lifts the stop
    assert not again.rds[again.specs[0].out].flag("STOP", "T").exists()
    _run(again)
    assert sorted(_writes(again)) == ["c0", "c1", "c2"]


# ---------------------------------------------------------------- resume after the scheduler dies

def test_restart_adopts_live_claims_and_never_runs_a_unit_twice(lab):
    g = lab.gate("go")
    u = lab.units("u", [(f"c{i}", "ma", 4.0 - i, {"gate": g}) for i in range(4)])
    sp = lab.spec("K", [{"name": "A", "units": u}])
    probe, clock = FakeProbe(n=2), Clock()
    first = lab.sched([sp], lab.cfg(), probe, clock)
    first.tick()
    assert len(first.jobs) == 2
    probe.popens = {j.pid: j.popen for j in first.jobs.values()}
    deadline = time.time() + 30
    while not all(j.file("pid").exists() for j in first.jobs.values()):  # the wrappers have started
        assert time.time() < deadline
        time.sleep(0.05)
    claimed = {_chunk_units(first, j)[0] for j in first.jobs.values()}
    del first  # the scheduler dies; its workers run on

    clock.t += 100
    second = lab.sched([sp], lab.cfg(), probe, clock)
    adopted = [j for j in second.jobs.values() if j.popen is None]
    assert len(adopted) == 2 and {_chunk_units(second, j)[0] for j in adopted} == claimed == {"c0", "c1"}
    second.tick()  # one launch per GPU, and only for the unclaimed units
    own = {_chunk_units(second, j)[0] for j in second.jobs.values() if j.popen is not None}
    assert own == {"c2", "c3"}
    Path(g).touch()
    _run(second)
    assert sorted(_writes(second)) == ["c0", "c1", "c2", "c3"]  # each unit written exactly once
    assert len((second.specs[0].out / "timing.tsv").read_text().splitlines()) == 5
    assert not second.rds[second.specs[0].out].failures and not list(second.rds[second.specs[0].out].claims.iterdir())


def test_restart_releases_dead_claims(lab):
    u = lab.units("u", [("lost", "ma", 3.0, None), ("never", "ma", 2.0, None), ("finished", "ma", 1.0, None)])
    sp = lab.spec("Z", [{"name": "A", "units": u}])
    cfg = lab.cfg()
    spec = sched.load_spec(sp, sched.Site.of(cfg), load_families(lab.base / "families.yaml"))
    rd = sched.RunDir(spec.out)
    rel = {x.raw["config_id"]: x.rel for x in spec.tasks[0].units}
    old = time.time() - 1000
    for name in ("lost", "never", "finished"):
        sched.write_json(rd.claims / f"j-{name}.json", {"id": f"j-{name}", "spec": "Z", "task": "A", "kind": "units",
                                                        "family": "fa", "gpu": 0, "units": [rel[name]], "key": None,
                                                        "done": None, "chunk": None, "started": old, "threads": 1})
    sched.write_json(rd.claims / "j-lost.pid", {"pid": 999999, "start": None})  # dead, no exit file: lost
    sched.write_json(rd.claims / "j-finished.pid", {"pid": 999998, "start": None})
    sched.write_json(rd.claims / "j-finished.exit", {"rc": 0, "end": old + 5})  # finished while nobody watched
    (spec.out / rel["finished"]).parent.mkdir(parents=True)
    (spec.out / rel["finished"]).write_text("x")
    s = lab.sched([sp], cfg, FakeProbe(n=1))
    assert len(s.jobs) == 3
    s._reap(s.clock())
    assert not s.jobs and rd.claims.exists() and not list(rd.claims.iterdir())
    assert s.rds[spec.out].failures == {rel["lost"]: 1}  # a lost job counts one failure; a never-started one none
    assert [e["job"] for e in _events(s, "release")] == ["j-never"]
    assert {e["result"] for e in _events(s, "finish")} == {"lost", "ok"}
    _run(s)
    assert sorted(_writes(s)) == ["lost", "never"]


def test_a_second_scheduler_on_the_same_run_folder_is_refused(lab):
    u = lab.units("u", [("c0", "ma", 1.0, None)])
    sp = lab.spec("Q", [{"name": "A", "units": u}])
    s = lab.sched([sp], lab.cfg(), FakeProbe(n=1))
    lock = s.rds[s.specs[0].out].sd / "scheduler.json"
    sched.write_json(lock, {**json.loads(lock.read_text()), "pid": 424242})
    probe = FakeProbe(n=1)
    probe.popens = {424242: argparse.Namespace(poll=lambda: None)}  # that scheduler is alive
    with pytest.raises(SystemExit, match="already runs"):
        lab.sched([sp], lab.cfg(), probe)


# ---------------------------------------------------------------- the CPU lane (cpu_models: classical baselines)

def _chunk_of(s, event):
    chunk = s.specs[0].out / "sched" / "chunks" / f"{event['job']}.json"
    return [u["config_id"] for u in json.loads(chunk.read_text())]


def test_mixed_units_file_splits_into_gpu_and_cpu_jobs(lab):
    """Like R027_chronos2.json (chronos2 + locf): the GPU model waits for GPU memory, the CPU model never does."""
    u = lab.units("u", [("g1", "ma", 3.0, None), ("c1", "mc", 2.5, None), ("g2", "ma", 2.0, None),
                        ("c2", "mc", 1.0, None)])
    probe = FakeProbe(n=1, free_gb=0.0)  # no GPU memory at all
    s = lab.sched([lab.spec("M", [{"name": "A", "units": u}])], lab.cfg(units_per_chunk=10, cpu_threads=3), probe)
    s.tick()
    assert [(j.gpu, j.lane) for j in s.jobs.values()] == [(sched.CPU, "cpu")]  # GPU units wait; no CPU job for them
    probe.free[0] = 90 * 1024.0
    _run(s)
    lanes = {e["lane"]: _chunk_of(s, e) for e in _events(s, "launch")}
    assert lanes == {"cpu": ["c1", "c2"], "gpu": ["g1", "g2"]}  # one chunk per lane, never mixed
    calls = {tuple(c["units"]): c for c in map(json.loads, (s.specs[0].out / "calls.jsonl").read_text().splitlines())}
    cpu, gpu = calls[("c1", "c2")], calls[("g1", "g2")]
    assert cpu["cvd"] == "" and cpu["threads"] == "3" and cpu["run_out"] == str(s.specs[0].out)  # a CPU job's env
    assert gpu["cvd"] == "0" and gpu["gpu"] == 0
    rows = [r.split("\t") for r in (s.specs[0].out / "timing.tsv").read_text().splitlines()[1:]]
    assert sorted(r[4] for r in rows) == ["0", "cpu"] and sorted(_writes(s)) == ["c1", "c2", "g1", "g2"]
    assert s._spc("mc") == pytest.approx(2 / 3.5)  # CPU units are timed from the runner log like any other


def test_cpu_launches_are_gated_by_free_cpus_ram_and_one_per_tick(lab):
    g = lab.gate("go")
    u = lab.units("u", [(f"c{i}", "mc", 1.0, {"gate": g}) for i in range(8)])
    probe, clock = FakeProbe(n=2, free_gb=0.0), Clock()  # the CPU lane makes no GPU memory check
    probe.ncpu, probe.load = 8, 0.0
    sp = lab.spec("C", [{"name": "A", "units": u}])
    cfg = lab.cfg(cpu_threads=2, settle_s=10)
    s = lab.sched([sp], cfg, probe, clock)
    n = lambda: sum(1 for j in s.jobs.values() if j.gpu == sched.CPU)  # noqa: E731
    s.tick()
    assert n() == 1  # one CPU launch per tick
    s.tick()
    assert n() == 1  # settle_s between CPU launches
    for k in (2, 3, 4):
        clock.t += 10
        s.tick()
        assert n() == k
    clock.t += 10
    s.tick()
    assert n() == 4  # 4 jobs x 2 threads hold all 8 CPUs
    probe.ncpu, probe.load = 16, 14.0  # 6 of the load is not ours: free = 16 - 6 - 8 = 2
    clock.t += 10
    s.tick()
    assert n() == 5
    probe.ncpu, probe.load, probe.mem = 64, 0.0, 100.0  # CPUs to spare, but MemAvailable below a job's RSS
    clock.t += 10
    s.tick()
    assert n() == 5
    probe.mem = 10.0**6
    clock.t += 10
    s.tick()
    assert n() == 6
    s.cfg["cpu_jobs_max"] = 6
    clock.t += 10
    s.tick()
    assert n() == 6 and len(s.jobs) == 6  # capped; and nothing went to a GPU
    assert "CPU lane: 6 jobs holding 12 threads" in sched.status_text(sp, cfg)
    Path(g).touch()
    _settle(s)
    assert len(_writes(s)) == 6


def test_restart_keeps_the_cpu_lane(lab):
    g = lab.gate("go")
    u = lab.units("u", [("gpu0", "ma", 2.0, {"gate": g}), ("cpu0", "mc", 1.0, {"gate": g}),
                        ("cpu1", "mc", 0.5, {"gate": g})])
    sp = lab.spec("L", [{"name": "A", "units": u}])
    probe, clock = FakeProbe(n=1), Clock()
    first = lab.sched([sp], lab.cfg(), probe, clock)
    first.tick()  # one GPU job and one CPU job
    assert sorted(j.lane for j in first.jobs.values()) == ["cpu", "gpu"]
    probe.popens = {j.pid: j.popen for j in first.jobs.values()}
    deadline = time.time() + 30
    while not all(j.file("pid").exists() for j in first.jobs.values()):
        assert time.time() < deadline
        time.sleep(0.05)
    del first

    clock.t += 100
    second = lab.sched([sp], lab.cfg(), probe, clock)
    adopted = {_chunk_units(second, j)[0]: j for j in second.jobs.values()}
    assert adopted["cpu0"].gpu == sched.CPU and adopted["gpu0"].gpu == 0 and second._n(0) == 1
    second.tick()  # cpu1 goes to the CPU lane; nothing is started twice
    own = [(j.lane, _chunk_units(second, j)) for j in second.jobs.values() if j.popen is not None]
    assert own == [("cpu", ["cpu1"])]
    Path(g).touch()
    _run(second)
    assert sorted(_writes(second)) == ["cpu0", "cpu1", "gpu0"]
    rows = [r.split("\t") for r in (second.specs[0].out / "timing.tsv").read_text().splitlines()[1:]]
    assert sorted(r[4] for r in rows) == ["0", "cpu", "cpu"]


@pytest.mark.skipif(os.name != "posix", reason="abort signals process groups (POSIX); the lab server is Linux")
def test_abort_stops_running_jobs_and_counts_no_failure(lab):
    g = lab.gate("never")
    u = lab.units("u", [("c0", "ma", 2.0, {"gate": g}), ("c1", "ma", 1.0, {"gate": g})])
    sp = lab.spec("X", [{"name": "A", "units": u}])
    cfg = lab.cfg()
    s = lab.sched([sp], cfg, FakeProbe(n=1))
    s.tick()
    job = next(iter(s.jobs.values()))
    deadline = time.time() + 30
    while not job.file("pid").exists():
        assert time.time() < deadline
        time.sleep(0.05)
    sched.cmd_abort(argparse.Namespace(spec=sp), cfg)
    _settle(s)
    assert [e["result"] for e in _events(s, "finish")] == ["aborted"]
    assert not s.rds[s.specs[0].out].failures and s.finished() and not _writes(s)


# ---------------------------------------------------------------- runner: OOM, run id, threads, env.json

CALLS = []


def oom_task(unit, device):
    """A task for the runner tests: raises CUDA's out-of-memory error or a plain failure when the payload says so."""
    CALLS.append(dict(unit["payload"]))
    if unit["payload"].get("oom"):
        raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
    if unit["payload"].get("fail"):
        raise ValueError("broken unit")
    return pd.DataFrame({"x": [1.0]})


class ListQueue:
    def __init__(self, items):
        self.items = list(items)

    def get(self):
        return self.items.pop(0)


def test_worker_logs_oom_never_halves_and_stops(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    CALLS.clear()
    units = [runner.Unit("R9", "ok0", 0, {"batch_size": 8}), runner.Unit("R9", "boom", 0, {"batch_size": 8, "oom": 1}),
             runner.Unit("R9", "later", 0, {"batch_size": 8})]
    log = tmp_path / "runner_log.jsonl"
    code = runner._worker(None, f"{__name__}:oom_task", ListQueue([asdict(u) for u in units] + [None]),
                          str(tmp_path), str(log))
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    assert code == runner.EX_OOM == 75
    assert [r["status"] for r in rows] == ["ok", "oom"] and {r["run_id"] for r in rows} == {"R9"}
    assert [c["batch_size"] for c in CALLS] == [8, 8]  # one call per unit, batch size untouched
    assert units[0].out_path(tmp_path).exists() and not units[1].out_path(tmp_path).exists()

    CALLS.clear()
    units = [runner.Unit("R9", "bad", 0, {"fail": 1}), runner.Unit("R9", "good", 0, {})]
    code = runner._worker(None, f"{__name__}:oom_task", ListQueue([asdict(u) for u in units] + [None]),
                          str(tmp_path), str(log))
    assert code == 1 and len(CALLS) == 2  # a failure does not stop the worker
    assert json.loads(log.read_text().splitlines()[-2])["status"].startswith("failed: ValueError")


def test_run_units_summary_and_exit_codes(tmp_path):
    s = runner.run_units([runner.Unit("R7", "cfg", 0, {})], "mnarfm.tasks:echo_task", tmp_path / "a", n_gpus=0)
    assert s["missing"] == 0 and not s["oom"] and not s["failed"] and run_units_script.exit_code(s) == 0
    assert json.loads((tmp_path / "a" / "runner_log.jsonl").read_text())["run_id"] == "R7"
    s = runner.run_units([runner.Unit("R7", "boom", 0, {"oom": 1}), runner.Unit("R7", "after", 0, {})],
                         f"{__name__}:oom_task", tmp_path / "b", n_gpus=0)
    assert s["missing"] == 2 and s["oom"] and not s["failed"] and run_units_script.exit_code(s) == 75
    s = runner.run_units([runner.Unit("R7", "bad", 0, {"fail": 1}), runner.Unit("R7", "boom", 0, {"oom": 1})],
                         f"{__name__}:oom_task", tmp_path / "c", n_gpus=0)
    assert s["failed"] and run_units_script.exit_code(s) == 1  # a failure wins over an OOM
    assert run_units_script.exit_code({"total": 3, "skipped": 3, "queued": 0, "workers": 0}) == 0


def test_torch_threads_come_from_the_environment(monkeypatch):
    seen = []
    monkeypatch.setitem(sys.modules, "torch", argparse.Namespace(set_num_threads=seen.append))
    monkeypatch.delenv("MNARFM_TORCH_THREADS", raising=False)
    runner._set_threads()
    monkeypatch.setenv("MNARFM_TORCH_THREADS", "3")
    runner._set_threads()
    assert seen == [3]


def test_run_units_sets_run_out_from_out_unless_set(tmp_path, monkeypatch):
    units = tmp_path / "u.json"
    units.write_text(json.dumps([{"run_id": "R7", "config_id": "c", "shard_id": 0, "payload": {"model": "m"}}]))
    seen = []
    monkeypatch.setattr(run_units_script, "env_info", lambda model: {})
    monkeypatch.setattr(run_units_script, "run_units",
                        lambda *a, **k: seen.append(os.environ.get("MNARFM_RUN_OUT")) or {"missing": 0})
    monkeypatch.chdir(tmp_path)  # main changes into the repository; this restores the folder afterwards
    monkeypatch.setattr(sys, "argv", ["run_units.py", "--units", str(units), "--out", str(tmp_path / "out")])
    monkeypatch.setenv("MNARFM_RUN_OUT", "x")  # registered first, so teardown removes what main sets
    monkeypatch.delenv("MNARFM_RUN_OUT")
    with pytest.raises(SystemExit) as e:
        run_units_script.main()
    assert e.value.code == 0 and seen == [str((tmp_path / "out").resolve())]  # a manual run: its own --out
    monkeypatch.setenv("MNARFM_RUN_OUT", str(tmp_path / "set-by-the-scheduler"))
    with pytest.raises(SystemExit):
        run_units_script.main()
    assert seen[-1] == str(tmp_path / "set-by-the-scheduler")  # a value already set is kept


def test_env_info_records_the_python_executable(monkeypatch):
    monkeypatch.setattr(run_units_script.subprocess, "run", lambda *a, **k: argparse.Namespace(stdout=""))
    monkeypatch.setitem(sys.modules, "torch", None)  # not importable: skipped
    info = run_units_script.env_info("not-a-registered-model")
    assert info["python_executable"] == sys.executable and info["model"] == "not-a-registered-model"
