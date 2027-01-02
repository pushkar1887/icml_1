"""scripts/r030_check.py: the one-command driver of R030's lab-server checks (plan.md §20 R030, parts C-F).

Laptop-checkable pieces, with nvidia-smi faked: the plan (GPU choice, specs and overlays written, commands), the dry run
(prints, writes nothing), the exact-equality comparison of two runs' outputs (equal, a changed value, a changed NaN
pattern, a missing file, the runner's gpu column ignored, list columns), the relative tolerance of part E, the "two ok
lines" and lane checks on runner_log.jsonl, worker growth from events.jsonl, the base-folder guard, part skipping on a
rerun, the summary, and (POSIX only) that a worker is killed only when its claim, start time and command line match.
"""

import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _module():
    spec = importlib.util.spec_from_file_location("r030_check_script", ROOT / "scripts" / "r030_check.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


r030 = _module()

SMI = ("0, GPU-a, NVIDIA A100-SXM4-80GB, 81920, 70000, 11920\n"
       "1, GPU-b, NVIDIA A100-SXM4-80GB, 81920, 1000, 80920\n"
       "2, GPU-c, NVIDIA A100-SXM4-80GB, 81920, 20000, 61920\n"
       "3, GPU-d, NVIDIA A100-SXM4-80GB, 81920, 500, 81420\n")


def fake_run(*_a, **_k):
    return SimpleNamespace(stdout=SMI)


def gpus(environ=None):
    return r030.query_gpus(run=fake_run, environ=environ or {})


@pytest.fixture
def ctx(tmp_path):
    base = tmp_path / "MNAR_IC"
    base.mkdir()
    return r030.Ctx(ROOT, base, smi=gpus)


# ---------------------------------------------------------------- base folder and GPUs

def test_base_is_the_repo_parent_or_mnarfm_base_and_nothing_else(tmp_path):
    repo = tmp_path / "MNAR_IC" / "icml"
    assert r030.resolve_base(None, repo=repo, environ={}) == repo.parent.resolve()
    assert r030.resolve_base(str(repo.parent), repo=repo, environ={}) == repo.parent.resolve()
    assert r030.resolve_base(None, repo=repo, environ={"MNARFM_BASE": str(tmp_path)}) == tmp_path.resolve()
    with pytest.raises(SystemExit, match="neither"):
        r030.resolve_base(str(tmp_path / "elsewhere"), repo=repo, environ={})
    with pytest.raises(SystemExit, match="root"):  # a repository at /icml would make base = /
        r030.resolve_base(None, repo=Path(tmp_path.anchor) / "icml", environ={})


def test_every_output_path_must_be_inside_base(ctx, tmp_path):
    assert ctx.guard(ctx.home / "specs" / "x.yaml")
    with pytest.raises(SystemExit, match="outside the base"):
        ctx.guard(tmp_path / "other" / "x.yaml")
    with pytest.raises(SystemExit, match="outside the base"):
        r030.write_plan_files(ctx, {tmp_path / "x.yaml": {"a": 1}})
    assert not (tmp_path / "x.yaml").exists()


def test_gpu_query_respects_cuda_visible_devices_and_picks_the_most_free():
    g = gpus()
    assert [x["index"] for x in g] == [0, 1, 2, 3]
    assert [x["index"] for x in r030.most_free(g, 2)] == [3, 1]
    vis = gpus({"CUDA_VISIBLE_DEVICES": "0,2"})
    assert [x["index"] for x in vis] == [0, 2]
    assert [x["index"] for x in r030.most_free(vis, 2)] == [2, 0]


# ---------------------------------------------------------------- plans

def test_plan_D_two_most_free_gpus_one_spec_each_and_every_model(ctx):
    pl = r030.plan_D(ctx, gpus())
    assert pl["error"] is None
    assert [g[0] for g in pl["gpus"]] == [3, 1]
    trial = r030.trial_units(ctx)
    models = {u["payload"]["model"] for u in trial}
    sub = pl["files"][ctx.home / "units" / "D_subset.json"]
    assert {u["payload"]["model"] for u in sub} == models  # every model of the trial
    assert 90 <= len(sub) <= 110 and set(pl["models"].values()) == {len(sub) // len(models)}
    assert {r030.ukey(u) for u in sub} <= {r030.ukey(u) for u in trial}  # part F's outputs cover part D's units
    specs = [pl["files"][p] for p in pl["specs"]]
    assert [(s["name"], s["out"], s["tasks"][0]["gpus"]) for s in specs] == [("R030_gpuA", "R030_gpuA", [3]),
                                                                           ("R030_gpuB", "R030_gpuB", [1])]
    ov = pl["files"][pl["overlay"]]
    assert all(r030.inside(ov[k], ctx.base) for k in ("base", "runs_root", "logs_root"))
    assert r030.config_paths_inside(ctx, ov) == []
    cmd = pl["command"]
    assert cmd[2].endswith("sched.py") and cmd[3] == "run" and cmd[-2] == "--config"
    assert cmd[4:6] == [str(p) for p in pl["specs"]]
    assert "cannot" not in r030.dry_run_text(ctx, ["D"])


def test_plan_D_needs_two_gpus(ctx):
    assert "two GPUs" in r030.plan_D(ctx, gpus({"CUDA_VISIBLE_DEVICES": "2"}))["error"]


def test_plan_E_thread_settings_as_overlays(ctx):
    pl = r030.plan_E(ctx, gpus())
    ts = [r for r in pl["runs"] if r["group"] == "tsicl"]
    cl = [r for r in pl["runs"] if r["group"] == "classical"]
    assert [r["setting"] for r in ts] == ["unset", 16, 8, 4] and [r["setting"] for r in cl] == [1, 2, 4]
    unset = ts[0]["overlay_doc"]
    assert unset["thread_env"] == [] and "threads" not in unset  # no thread variable reaches the job
    assert {"MNARFM_TORCH_THREADS", "OMP_NUM_THREADS"} <= set(ts[0]["drop"])  # nor from the driver's own env
    assert [r["overlay_doc"].get("threads") for r in ts[1:]] == [16, 8, 4]
    assert [r["overlay_doc"]["cpu_threads"] for r in cl] == [1, 2, 4]
    for r in pl["runs"]:
        assert r["overlay_doc"]["units_per_chunk"] == 40  # one job per setting: no second worker skews the timing
        assert len(r["units"]) == 40 and r["spec_doc"]["out"] == r["name"]
        assert r["command"][3] == "run" and r["command"][4] == str(r["spec"])
    assert all(r["spec_doc"]["tasks"][0]["gpus"] == [3] for r in ts)  # one GPU, the most free
    assert all("gpus" not in r["spec_doc"]["tasks"][0] for r in cl)  # the CPU lane places them
    assert {u["payload"]["model"] for u in cl[0]["units"]} == {"ar-kalman"}
    assert {u["payload"]["model"] for u in ts[0]["units"]} == {"ts-icl"}
    assert len({r["name"] for r in pl["runs"]}) == 7


def test_plan_F_runs_the_trial_spec_into_runs_R030(ctx):
    pl = r030.plan_F(ctx)
    assert pl["command"][4] == str(ROOT / "configs" / "sched" / "R030_trial.yaml")
    assert pl["run_dir"] == ctx.home / "R030_trial" and pl["units"] == 478
    assert pl["stop"][3] == "stop"


def test_plan_C_families_less_kaggle_only_and_pytest_rule(ctx):
    pl = r030.plan_C(ctx, gpus())
    assert "tabpfn" not in pl["families"] and {"controls", "tsicl", "chronos"} <= set(pl["families"])
    assert pl["gpu"] == 3
    assert pl["commands"]["tests"][0][-1] == "tests/test_controls_resume.py"
    pin = r030.pytest_pin(ctx)
    assert pl["pytest"].startswith(f"pytest=={pin}" if pin else "pytest (latest")
    assert r030.plan_C(r030.Ctx(ROOT, ctx.base, families=["tirex"]), gpus())["families"] == ["tirex"]


def test_dry_run_prints_the_plan_and_writes_nothing(tmp_path, monkeypatch, capsys):
    base = tmp_path / "MNAR_IC"
    base.mkdir()
    monkeypatch.setenv("MNARFM_BASE", str(base))
    fake = gpus()
    monkeypatch.setattr(r030, "query_gpus", lambda *a, **k: fake)  # the laptop may have a real nvidia-smi
    assert r030.main(["--dry-run"]) == 0
    out = capsys.readouterr().out
    for s in ("== part C", "== part D", "== part E", "== part F", "R030_gpuA", "thread_env: []", "SIGKILL"):
        assert s in out
    assert "GPUs [(3, " in out  # the fake's two most free GPUs, not the laptop's
    assert list(base.iterdir()) == []


# ---------------------------------------------------------------- comparing outputs

def frame(**change):
    df = pd.DataFrame({"config_id": ["a|m", "a|m", "a|m"], "origin": [0, 1, 2], "y": [1.0, np.nan, 3.0],
                       "pl_0.1": [0.5, 0.25, np.inf], "q": [[1.0, 2.0], None, [3.0, 4.0]], "gpu": [3, 3, 3]})
    for k, v in change.items():
        df[k] = v
    return df


def test_compare_frames_exact():
    assert r030.frames_equal(r030.compare_frames(frame(), frame(gpu=[1, 1, 1])))  # gpu id differs by construction
    r = r030.compare_frames(frame(), frame(y=[1.0, np.nan, 3.0 + 1e-12]))
    assert not r030.frames_equal(r) and r["max_abs"] > 0
    r = r030.compare_frames(frame(), frame(y=[1.0, 2.0, 3.0]))
    assert r["nan_mismatch"] == 1 and not r030.frames_equal(r)
    r = r030.compare_frames(frame(), frame(q=[[1.0, 2.0], None, [3.0, 4.5]]))
    assert r["max_abs"] == 0.5
    r = r030.compare_frames(frame(), frame(q=[[1.0, 2.0], [0.0, 0.0], [3.0, 4.0]]))
    assert r["nan_mismatch"] == 2
    r = r030.compare_frames(frame(), frame(config_id=["a|m", "b|m", "a|m"]))
    assert r["text_mismatch"] == 1
    r = r030.compare_frames(frame(), frame().drop(columns=["y"]))
    assert not r["columns"] and not r030.frames_equal(r)
    r = r030.compare_frames(frame(), frame(**{"pl_0.1": [0.5, 0.25, -np.inf]}))
    assert r["max_abs"] == np.inf


def test_compare_frames_relative_tolerance():
    r = r030.compare_frames(frame(), frame(y=[1.0, np.nan, 3.0 * (1 + 1e-9)]))
    assert r["max_rel"] <= 1e-8 and r030.frames_equal(r, rel_tol=1e-6) and not r030.frames_equal(r)
    r = r030.compare_frames(frame(), frame(y=[1.0, np.nan, 3.1]))
    assert not r030.frames_equal(r, rel_tol=1e-6)


def write_part(d: Path, rel: str, df) -> None:
    p = d / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p, index=False)


def test_compare_runs_missing_and_changed_files(tmp_path):
    a, b = tmp_path / "A", tmp_path / "B"
    units = [{"run_id": "R", "config_id": f"tfc|d|m|{m}", "shard_id": s, "payload": {"model": m}}
             for m in ("tirex", "sundial") for s in (0, 1)]
    model_of = {r030.rel_out(u): u["payload"]["model"] for u in units}
    for rel in model_of:
        write_part(a, rel, frame())
        write_part(b, rel, frame(gpu=[5, 5, 5]))
    res = r030.compare_runs(a, b, model_of)
    assert res["equal"] and res["compared"] == 4 and res["models"]["tirex"]["equal"] == 2
    rel = r030.rel_out(units[3])
    write_part(b, rel, frame(y=[1.0, np.nan, 3.5]))
    res = r030.compare_runs(a, b, model_of)
    assert not res["equal"] and res["models"]["sundial"]["max_abs"] == 0.5 and res["models"]["tirex"]["equal"] == 2
    (b / rel).unlink()
    res = r030.compare_runs(a, b, model_of)
    assert not res["equal"] and res["models"]["sundial"]["missing_b"] == 1
    write_part(a, "R/extra/part-00000.parquet", frame())  # a file in A that no unit expects
    res = r030.compare_runs(a, a, model_of)
    assert "(not expected)" in res["models"] and not res["equal"]
    assert not r030.compare_runs(tmp_path / "none", tmp_path / "none2", {})["equal"]  # nothing compared: no pass


# ---------------------------------------------------------------- logs and events

def log_line(cfg, shard, status="ok", gpu=0, run="R"):
    return {"run_id": run, "unit": [cfg, shard], "gpu": gpu, "status": status, "seconds": 1.0}


def test_two_ok_lines_are_caught_and_oom_lines_are_not():
    lines = [log_line("a|tirex", 0), log_line("a|tirex", 1, "oom"), log_line("a|tirex", 1), log_line("a|tirex", 2),
             log_line("a|tirex", 2), log_line("a|tirex", 3, "failed: x"), log_line("a|tirex", 0, run="other")]
    assert r030.double_ok(lines) == [("R", "a|tirex", 2)]
    assert r030.double_ok(lines, keys={("R", "a|tirex", 0), ("R", "a|tirex", 1)}) == []
    assert r030.ok_counts(lines)[("R", "a|tirex", 1)] == 1


def test_lane_check_cpu_models_on_cpu_gpu_models_on_a_gpu():
    needs_gpu = lambda m: m != "locf"  # noqa: E731
    model_of = {("R", "a|locf", 0): "locf", ("R", "a|tirex", 0): "tirex", ("R", "a|tirex", 1): "tirex"}
    good = [log_line("a|locf", 0, gpu=None), log_line("a|tirex", 0, gpu=2), log_line("a|tirex", 1, gpu=5)]
    r = r030.lane_check(good, model_of, needs_gpu)
    assert r["pass"] and (r["cpu_on_cpu"], r["cpu_units"], r["gpu_on_gpu"], r["gpu_units"]) == (1, 1, 2, 2)
    bad = [log_line("a|locf", 0, gpu=1), log_line("a|tirex", 0, gpu=None)]
    r = r030.lane_check(bad, model_of, needs_gpu)
    assert not r["pass"] and len(r["violations"]) == 2


def test_families_info_uses_cpu_models():
    _, needs_gpu = r030.families_info(r030.Ctx(ROOT, ROOT.parent))
    assert needs_gpu("tirex") and needs_gpu("chronos2") and not needs_gpu("locf") and not needs_gpu("ar-kalman")


def ev(t, e, **kw):
    return {"t": r030.utc(1_800_000_000 + t), "ev": e, **kw}


def test_workers_per_gpu_over_time():
    events = [ev(0, "start"), ev(1, "launch", job="j1", gpu=0), ev(2, "launch", job="c1", gpu=None),
              ev(70, "launch", job="j2", gpu=0), ev(80, "finish", job="j1", gpu=0), ev(90, "adopt", job="j2", gpu=0),
              ev(95, "guard", verdict="hold"), ev(140, "launch", job="j3", gpu=1), ev(150, "release", job="j2")]
    g = r030.workers_over_time(events)
    assert g["grew"] and g["peak"] == {"0": 2, "1": 1, "cpu": 1}
    assert g["first_two_s"] == 70 and g["guard"] == {"hold": 1}
    assert not r030.workers_over_time(events[:3])["grew"]


def test_config_paths_outside_base_are_reported(ctx, tmp_path):
    assert r030.config_paths_inside(ctx, r030.overlay_doc(ctx)) == []
    bad = r030.config_paths_inside(ctx, r030.overlay_doc(ctx, cache_root=str(tmp_path / "elsewhere")))
    assert any(s.startswith("cache_root=") for s in bad) and any(s.startswith("env.HOME=") for s in bad)


def test_recommend_prefers_the_smaller_of_near_ties():
    t = {"unset": {"median_s": 9.0}, 16: {"median_s": 2.0}, 8: {"median_s": 2.05}, 4: {"median_s": 3.0}}
    assert r030.recommend(t) == 8
    assert r030.recommend({1: {"median_s": 1.0}, 2: {"median_s": 0.5}, 4: {"median_s": 0.49}}) == 2
    assert r030.recommend({"unset": {"median_s": 1.0}}) is None


# ---------------------------------------------------------------- parts: skipping, crashes, summary

def test_finished_parts_are_skipped_on_a_rerun_crashes_retried_redo_reruns(ctx):
    calls = {"D": 0, "E": 0}

    def part_D(c, state):
        calls["D"] += 1
        return {"checks": [r030.check("cross-GPU identity", True, "100/100 equal")]}

    def part_E(c, state):
        calls["E"] += 1
        if calls["E"] == 1:
            raise RuntimeError("boom")
        return {"checks": [r030.check("TS-ICL threads", False, "slow")]}

    runners = {"D": part_D, "E": part_E}
    res = r030.run_parts(ctx, ["D", "E"], runners=runners)
    assert res["D"]["passed"] and res["E"]["crashed"] and not res["E"]["passed"]
    res = r030.run_parts(ctx, ["D", "E"], runners=runners)  # D skipped, the crashed E retried
    assert calls == {"D": 1, "E": 2} and res["E"].get("crashed") is None
    r030.run_parts(ctx, ["D", "E"], runners=runners)  # both finished: nothing runs
    assert calls == {"D": 1, "E": 2}
    (ctx.home / "R030_gpuA").mkdir(parents=True)
    r030.run_parts(ctx, ["D"], redo=True, runners=runners)
    assert calls["D"] == 2 and not (ctx.home / "R030_gpuA").exists()
    assert any((p / "R030_gpuA").is_dir() for p in (ctx.home / "old").iterdir())  # moved, not deleted
    md, ok = r030.write_summary(ctx, ["D", "E", "F"])
    assert not ok and "- PASS  D cross-GPU identity: 100/100 equal" in md and "- FAIL  E TS-ICL threads" in md
    assert "- NOT RUN  F scheduler trial" in md
    assert json.loads((ctx.home / "summary.json").read_text())["pass"] is False
    assert r030.write_summary(ctx, ["D"])[1]  # only D selected: it passed


def test_a_foreign_run_folder_moves_away_on_a_parts_first_start(ctx):
    d = ctx.home / "R030_trial"
    d.mkdir(parents=True)
    (d / "events.jsonl").write_text("{}\n")
    moved = r030._archive_foreign(ctx, {}, ["R030_trial"])
    assert len(moved) == 1 and not d.exists()
    d.mkdir()
    (d / "x").write_text("1")
    assert r030._archive_foreign(ctx, {"started": "t"}, ["R030_trial"]) == [] and d.exists()  # resume keeps it


# ---------------------------------------------------------------- POSIX: who may be killed

@pytest.mark.skipif(os.name != "posix", reason="process groups and /proc: the lab server is Linux")
def test_only_a_claimed_live_job_wrapper_is_killed(ctx):
    rd = ctx.home / "R030_trial"
    claims = rd / "sched" / "claims"
    claims.mkdir(parents=True)
    foreign = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    jid = "20270102T000000-1-0001-sundial"
    ours = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "_exec", "--job", jid],
                            start_new_session=True)
    try:
        time.sleep(0.5)
        claim = {"id": "x-foreign", "kind": "units", "gpu": 0, "units": ["a"]}
        (claims / "x-foreign.json").write_text(json.dumps(claim))
        (claims / "x-foreign.pid").write_text(json.dumps({"pid": foreign.pid, "start": r030.pid_start(foreign.pid)}))
        assert r030.kill_one_worker(ctx, rd, timeout_s=1) is None and foreign.poll() is None  # not our wrapper
        (claims / f"{jid}.json").write_text(json.dumps({**claim, "id": jid}))
        (claims / f"{jid}.pid").write_text(json.dumps({"pid": ours.pid, "start": "not-its-start-time"}))
        assert r030.kill_one_worker(ctx, rd, timeout_s=1) is None and ours.poll() is None  # pid reused: refused
        (claims / f"{jid}.pid").write_text(json.dumps({"pid": ours.pid, "start": r030.pid_start(ours.pid)}))
        k = r030.kill_one_worker(ctx, rd, timeout_s=5)
        assert k and k["job"] == jid and ours.wait(10) == -9 and foreign.poll() is None
    finally:
        for p in (foreign, ours):
            if p.poll() is None:
                p.kill()


def test_commands_stream_into_their_log_and_return_their_output(ctx):
    r = r030._run_logged(ctx, [sys.executable, "-c", "print('12 passed, 1 skipped'); raise SystemExit(3)"], "C_tests")
    assert r.returncode == 3 and "12 passed" in r.stdout
    r2 = r030._run_logged(ctx, [sys.executable, "-c", "print('second')"], "C_tests")
    assert r2.stdout.strip() == "second"  # only this command's output
    log = (ctx.logs / "C_tests.log").read_text()
    assert "12 passed" in log and "[exit 3]" in log and "[exit 0]" in log
