"""The checks added for G2 (plan.md §20): the calibration-period ``irr`` control, the L22 leak check, the runner's
peak-memory field, the matched-target check of the pipeline script and Moirai 2.0's horizon-prefix check. CPU only."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow")

from mnarfm import io, masks, runner, tasks  # noqa: E402
from mnarfm.models.naive import NaiveGaussian  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TAUS = [0.1, 0.5, 0.9]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --- (a) the irrelevant control takes its moments from the calibration period -------------------------------------
PHI, MU, SD, CAL, L = 0.8, 10.0, 2.0, 20000, 4096


def _ar1(n, rng):
    z = np.empty(n)
    z[0] = rng.standard_normal()
    for t in range(1, n):
        z[t] = PHI * z[t - 1] + np.sqrt(1 - PHI**2) * rng.standard_normal()
    return z


def _irr_setup(tmp_path, name, context_values):
    rng = np.random.default_rng(3)
    ys = [MU + SD * _ar1(CAL + 2 * L, rng) for _ in range(2)]
    o = CAL + L + 100
    for y in ys:
        y[o - L : o] = context_values(y[o - L : o])  # outside the calibration period
        y[o - 50 : o - 40] = np.nan
    io.save_series(ys, tmp_path / f"{name}.parquet", {"name": name, "split_index": {"calibration": [0, CAL]}})
    p = {"dataset": str(tmp_path / f"{name}.parquet"), "mask": "m", "covariates": {"of": {"0": [1]}}}
    unit = {"run_id": "T", "payload": {**p, "seed_key": 1}}
    return tasks.covariate_context(p, unit, "irr", 0, o, np.zeros(L, bool), L)


def test_irr_uses_calibration_moments_not_the_context(tmp_path):
    a = _irr_setup(tmp_path, "a", lambda c: c)
    b = _irr_setup(tmp_path, "b", lambda c: 100.0 + 7.0 * c)  # another level and spread, same NaN pattern
    np.testing.assert_array_equal(a, b)
    ok = np.isfinite(a[0])
    assert (~ok).sum() == 10 and not ok[L - 50 : L - 40].any()  # the raw-NaN pattern is kept
    se_mean = SD * np.sqrt((1 + PHI) / (1 - PHI) / L)
    assert abs(a[0][ok].mean() - MU) < 4 * se_mean
    assert abs(a[0][ok].std() / SD - 1) < 0.12
    assert abs(np.corrcoef(a[0][ok][1:], a[0][ok][:-1])[0, 1] - PHI) < 0.06


def test_calibration_span_resolution(tmp_path):
    ys = [np.arange(10.0) + 100 * i for i in range(4)]

    def save(name, meta):
        io.save_series(ys, tmp_path / f"{name}.parquet", meta)
        return str(tmp_path / f"{name}.parquet")

    grouped = save("grouped", {"entities": ["A/x", "A/y", "B/x", "B/y"],
                               "split_index": {"A": {"calibration": [0, 3]}, "B": {"calibration": [0, 5]}}})
    np.testing.assert_array_equal(tasks._calibration_values(grouped, 1), ys[1][:3])
    np.testing.assert_array_equal(tasks._calibration_values(grouped, 2), ys[2][:5])
    skab = save("skab", {"entities": ["anomaly-free/x", "anomaly-free/y", "valve1/0/x", "valve1/0/y"]})
    np.testing.assert_array_equal(tasks._calibration_values(skab, 3), ys[1])
    patients = save("patients", {"entities": ["calibration/a", "val/b", "test/c", "test/d"], "split_index": {},
                                 "entity_split": {}})
    np.testing.assert_array_equal(tasks._calibration_values(patients, 2), ys[2])


# --- (b) L22: hidden values stay hidden ---------------------------------------------------------------------------
class Retro(NaiveGaussian):
    name = "fake-retro"
    supports_retrospective = True

    def impute_quantiles(self, windows, taus, batch_size=None):
        w = np.asarray(windows, float)
        return np.repeat(np.nanmean(w, axis=1)[:, None, None], w.shape[1], axis=1) + np.zeros((1, 1, len(taus)))


@pytest.fixture(scope="module")
def leak_data(tmp_path_factory):
    d = tmp_path_factory.mktemp("leak")
    rng = np.random.default_rng(0)
    ys = [np.cumsum(rng.standard_normal(3000)) * 0.1 + 5 for _ in range(3)]
    io.save_series(ys, d / "toy.parquet", {"name": "toy"})
    mk = masks.make_masks(ys, "M2b", 0.3, seed=1, direction="up")
    io.save_mask(mk, ys, d / "M2b_m30_s1.parquet", {"mechanism": "M2b", "direction": "up", "m": 0.3})
    return d


def _leak_unit(d, inner, **kw):
    mask = str(d / "M2b_m30_s1.parquet")
    ys = io.load_series(d / "toy.parquet")
    p = {"dataset": str(d / "toy.parquet"), "mask": mask, "model": "m", "L": 128, "H": 12, "taus": TAUS,
         "task": "leak_check", "inner_task": inner}
    if inner == "tfc":  # stride H: each window's target lies in the next window's context
        p["windows"] = [[e, o] for e in range(3) for o in range(1000, 1060, 12)]
    else:
        recs = io.load_mask(mask, ys)
        onsets = []
        for e in range(3):
            miss = ~recs[e] & np.isfinite(ys[e])
            starts = np.flatnonzero(np.diff(np.concatenate([[0], miss.astype(int)])) == 1)
            onsets += [[e, int(s), int(np.argmin(miss[s:]))] for s in starts if 300 <= s < 2900][:5]
        p["onsets"] = onsets
    p.update(kw)
    return {"run_id": "R", "config_id": f"leak|toy|M2b_m30_s1|m", "shard_id": 0, "payload": p}


def _use(monkeypatch, model):
    monkeypatch.setattr(tasks, "_model", lambda name, device, kwargs=None: model)


ARMS = {"tfc": ["B4-full", "B0-m0", "B0-mnar", "B0LI-mnar", "OS-mnar"], "tnow": ["full", "m0", "mnar"]}


@pytest.mark.parametrize("inner", ["tfc", "tnow", "tnow_retro"])
def test_leak_check_passes_an_honest_model(leak_data, monkeypatch, inner):
    _use(monkeypatch, Retro() if inner == "tnow_retro" else NaiveGaussian())
    unit = _leak_unit(leak_data, inner, **({"arms": ARMS[inner]} if inner in ARMS else {}))
    df = tasks.dispatch_task(unit, "cpu")
    assert list(df.columns) == tasks.LEAK_COLUMNS and set(df["pass"]) == {"P1", "P2"}
    assert df[df.in_scope].ok.all(), df
    assert not tasks._SERIES_OVERRIDE  # restored
    scoped = set(df[(df["pass"] == "P2") & df.in_scope].arm)
    assert scoped == {"tfc": {"B0-mnar", "B0LI-mnar"}, "tnow": {"mnar"}, "tnow_retro": {"retro"}}[inner]
    if inner == "tfc":
        out = df[(df["pass"] == "P2") & ~df.in_scope]
        assert {"B4-full", "B0-m0", "OS-mnar"} <= set(out.arm)
        assert not out[out.arm == "B4-full"].ok.any()  # it reads the hidden points, legitimately
        assert (df.n_rows == 15).all()


@pytest.mark.parametrize("inner", ["tfc", "tnow"])
def test_leak_check_catches_a_context_that_skips_the_mask(leak_data, monkeypatch, inner):
    _use(monkeypatch, NaiveGaussian())
    monkeypatch.setattr(tasks, "apply_mask", lambda c, rec: np.array(c, float))
    df = tasks.leak_check_task(_leak_unit(leak_data, inner, arms=ARMS[inner]), "cpu")
    arm = "B0-mnar" if inner == "tfc" else "mnar"
    bad = df[(df.arm == arm) & (df["pass"] == "P2")]
    assert bad.in_scope.all() and not bad.ok.any() and bad.max_dev.iloc[0] > 1


def test_leak_check_catches_a_model_that_reads_the_targets(leak_data, monkeypatch):
    class Leaky(NaiveGaussian):
        def predict_quantiles(self, contexts, H, taus, **kw):
            q = super().predict_quantiles(contexts, H, taus)
            return q + np.nanmax(tasks._series(str(leak_data / "toy.parquet"))[0])

    _use(monkeypatch, Leaky())
    df = tasks.leak_check_task(_leak_unit(leak_data, "tfc", arms=["B0-mnar"]), "cpu")
    assert not df[df["pass"] == "P1"].ok.any()


def test_leak_check_groups_and_refusals(leak_data):
    spans = [tasks._leak_spans({"L": 128, "H": 12}, "tfc", [0, o]) for o in (1000, 1012, 1024)] + [
        tasks._leak_spans({"L": 128, "H": 12}, "tfc", [1, 1012])]
    assert tasks._leak_groups(spans) == [[0, 3], [1], [2]]
    for kw in ({"covariates": {"of": {}}}, {"mode": "MV"}, {"arms": ["B0-mnar+rec"]}, {"inner_task": "x"}):
        unit = _leak_unit(leak_data, "tfc")
        unit["payload"].update(kw)
        with pytest.raises(ValueError):
            tasks.leak_check_task(unit, "cpu")


# --- (c) the runner's peak memory ---------------------------------------------------------------------------------
def test_runner_logs_null_peak_on_cpu(tmp_path):
    s = runner.run_units([runner.Unit("R000", "cfg", 0, {})], "mnarfm.tasks:echo_task", tmp_path, n_gpus=0)
    assert s["missing"] == 0
    rec = json.loads((tmp_path / "runner_log.jsonl").read_text())
    assert rec["status"] == "ok" and "peak_gib" in rec and rec["peak_gib"] is None


def test_peak_memory_helpers_never_fail(monkeypatch):
    calls = []
    cuda = SimpleNamespace(is_available=lambda: True, init=lambda: calls.append("init"),
                           reset_peak_memory_stats=lambda: calls.append("reset"),
                           max_memory_allocated=lambda: 3 * 2**29)
    fake = SimpleNamespace(cuda=cuda, zeros=lambda *a, **k: calls.append("alloc"))
    monkeypatch.setitem(sys.modules, "torch", fake)
    assert runner._peak_gib(runner._peak_start()) == 1.5 and calls == ["init", "alloc", "reset"]

    def boom():
        raise RuntimeError("Invalid device argument")

    cuda.reset_peak_memory_stats = boom
    assert runner._peak_start() is None and runner._peak_gib(None) is None
    cuda.max_memory_allocated = boom
    assert runner._peak_gib(fake) is None
    monkeypatch.setitem(sys.modules, "torch", None)  # not importable
    assert runner._peak_start() is None


# --- (d) matched targets in the pipeline check --------------------------------------------------------------------
def _slim_run(root, drop=None):
    """Two models, T-fc (with a shared B4-full unit), T-now and a leak part; ``drop(frame, family)`` plants a fault."""
    tfc, tnow = [], []
    for model in ("a", "b"):
        for e in (0, 1):
            for o in (100, 200):
                base = {"model": model, "entity": e, "origin": o, "n_missing_ctx": 3, "_shard": 0, "pl_0.50": 1.0,
                        "signed_err": 0.0}
                tfc.append({**base, "config_id": f"tfc|ds|B4shared|{model}", "arm": "B4-full",
                            "mask": "x/M0_m30_s0.parquet"})
                for arm in ("B0-mnar", "B0-m0"):
                    tfc.append({**base, "config_id": f"tfc|ds|M2b_m30_s0|{model}", "arm": arm,
                                "mask": "x/M2b_m30_s0.parquet"})
            for arm in ("full", "mnar"):
                for step in (0, 1):
                    tnow.append({"config_id": f"tnow|ds|M2b_m30_s0|{model}", "model": model, "arm": arm,
                                 "mask": "x/M2b_m30_s0.parquet", "entity": e, "onset": 50, "step": step,
                                 "q": [0.0, 1.0], "_shard": 0})
    leak = [{"config_id": "leak|ds|M2b_m30_s0|a", "model": "a", "mask": "x/M2b_m30_s0.parquet", "arm": arm,
             "inner_task": "tfc", "pass": "P2", "max_dev": dev, "in_scope": scope, "ok": dev <= 1e-2,
             "n_rows": 4, "_shard": 0}
            for arm, dev, scope in (("B0-mnar", 0.0, True), ("B4-full", 9.0, False))]
    frames = {"tfc": pd.DataFrame(tfc), "tnow": pd.DataFrame(tnow)}
    if drop:
        frames = {k: drop(v, k) for k, v in frames.items()}
    frames["tnow"] = pd.concat([frames["tnow"], pd.DataFrame(leak)], ignore_index=True)  # as slim_v2 writes it
    for family, x in frames.items():
        part = root / "R1" / f"slim_{family}_ds"
        part.mkdir(parents=True)
        x.to_parquet(part / "part-slim.parquet", index=False)
    (root / "runner_log.jsonl").write_text(json.dumps({"unit": ["tfc|ds|M2b_m30_s0|a", 0], "status": "ok"}) + "\n")
    (root / "units.json").write_text(json.dumps([{"config_id": "tfc|ds|M2b_m30_s0|a", "payload": {"L": 64}}]))


def _check(root, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["s2_pipeline_check.py", "--slim", str(root), "--run-id", "R1", "--units",
                                      str(root / "units.json"), "--dest", str(root / "tables")])
    _script("s2_pipeline_check").main()
    return pd.read_csv(root / "tables" / "matched_targets.csv")


def test_matched_targets_clean_run(tmp_path, monkeypatch, capsys):
    _slim_run(tmp_path)
    mt = _check(tmp_path, monkeypatch)
    assert {"tfc_arms", "tfc_models", "tfc_b4shared", "tnow_arms", "tnow_models"} == set(mt.check)
    assert (mt.n_mismatch == 0).all() and (mt.n_reference > 0).all()
    out = capsys.readouterr().out
    assert "failing cells (expected 0): 0 of" in out and "L22 in-scope rows not ok (expected 0): 0 of 1" in out
    lk = pd.read_csv(tmp_path / "tables" / "leak_check.csv")
    assert set(lk.arm) == {"B0-mnar", "B4-full"} and lk[lk.arm == "B4-full"].max_dev.iloc[0] == 9.0
    nf = pd.read_csv(tmp_path / "tables" / "nonfinite_tnow.csv")
    assert set(nf.task) == {"tnow"}  # leak rows stay out of the forecast checks


def test_matched_targets_catches_planted_mismatches(tmp_path, monkeypatch, capsys):
    def drop(x, family):
        if family == "tfc":  # one window lost by one arm of model a, one by model b's shared B4-full unit
            bad = (x.model == "a") & (x.arm == "B0-m0") & (x.entity == 1) & (x.origin == 200)
            bad |= (x.model == "b") & (x.arm == "B4-full") & (x.entity == 0) & (x.origin == 100)
        else:  # one step lost by model b's mnar arm
            bad = (x.model == "b") & (x.arm == "mnar") & (x.entity == 0) & (x.step == 1)
        return x[~bad]

    _slim_run(tmp_path, drop)
    mt = _check(tmp_path, monkeypatch)
    bad = {(r.check, r.model, r.arm) for r in mt[mt.n_mismatch > 0].itertuples()}
    assert bad == {("tfc_arms", "a", "B0-m0"), ("tfc_models", "a", "B0-m0"), ("tfc_models", "b", "B4-full"),
                   ("tfc_b4shared", "b", "B4-full"), ("tnow_arms", "b", "mnar"), ("tnow_models", "b", "mnar")}
    assert f"failing cells (expected 0): {len(bad)} of" in capsys.readouterr().out


# --- (e) Moirai 2.0 horizon prefix --------------------------------------------------------------------------------
class Recursive(NaiveGaussian):
    """NaiveGaussian whose long-horizon path shifts the first block by ``drift`` window sds (0 = consistent)."""

    def __init__(self, drift=0.0):
        super().__init__()
        self.drift = drift

    def predict_quantiles(self, contexts, H, taus, **kw):
        q = super().predict_quantiles(contexts, H, taus)
        return q + self.drift * self.own_loc_scale(contexts)[:, 1][:, None, None] if H > 64 else q


def test_moirai_horizon_prefix_check():
    smoke = _script("smoke_model")
    x = np.random.default_rng(0).standard_normal((4, 128)).cumsum(axis=1)
    s = NaiveGaussian().own_loc_scale(x)[:, 1]
    ok = smoke.horizon_prefix(Recursive(), x, TAUS, s, nu=0.0)
    assert ok["pass"] and ok["dev"] == 0 and ok["threshold"] == 1e-5
    assert not smoke.horizon_prefix(Recursive(1e-3), x, TAUS, s, nu=0.0)["pass"]
    assert smoke.horizon_prefix(Recursive(1e-3), x, TAUS, s, nu=1e-2)["pass"]  # within 3 nu
    ls = NaiveGaussian().own_loc_scale(x)
    z = (x - ls[:, :1]) / ls[:, 1:]
    info = smoke.horizon_info(Recursive(), x, z, NaiveGaussian().own_loc_scale(z)[:, 1], TAUS, 0)
    assert info["pass"] is None and info["finite_share_tail"] == 1.0
    assert info["L6"]["pass"] is None and info["L6"]["dev"] < 1e-5
