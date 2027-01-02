"""Saving progress and resuming exactly (Pushkar's rule; plan.md §12, S3 stage 0): the trained controls.

Laws checked (predictions written before running):
  resume     : a fit interrupted right after epoch k's checkpoint and restarted gives bitwise the same weights and the
               same per-epoch losses as an uninterrupted fit (CPU), for every fit_loop control (GRU-D, DMM, CTF);
               a finished checkpoint is not retrained; a checkpoint of another fit (config hash) or a torn file is
               ignored and the fit starts fresh, with a log line saying why
  search     : a search interrupted inside trial 1 reruns neither trial 0 nor trial 1's finished epochs, and ends with
               the same trial scores and the same final weights as an uninterrupted search; a CUDA out-of-memory
               error is not recorded as a failed trial (it propagates)
  worker     : train_control.py exits 0 at once when weights.pt exists, resumes an interrupted fit from <out>/ckpt,
               exits 75 on CUDA out of memory without writing weights.pt, honours MNARFM_TORCH_THREADS, and
               --hp-from reuses a finished search's settings
  PyPOTS     : a failure PyPOTS swallowed mid-fit is re-raised with its type (out of memory -> OutOfMemoryError)

Backends. "standin": each control's own ``_fit`` (optimiser, batch order, artificial-missing draws, LR halving, the
resumable state it hands to ``fit_loop``) around a small stand-in network with dropout (and, for DMM, posterior noise
from the global RNG), so the test runs where PyPOTS / einops / the clones are absent (the laptop, the main CI).
"real": the upstream networks, where their dependencies are installed (lab server, controls environment).
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mnarfm.controls import base  # noqa: E402
from mnarfm.controls.base import GRID  # noqa: E402

N, L, H = 24, 36, 12
W = L + H
FIT_LOOP = ["grud", "dmm", "ctf"]
TINY = {"grud": dict(rnn_hidden_size=8), "dmm": dict(d_model=16, d_inner=16, n_heads=2, d_k=8, n_samples=4),
        "ctf": dict(d_model=16, d_ff=16, n_heads=2, patch_len=6, e_layers=1)}
EXTRA = {"grud": {}, "dmm": dict(resample_artificial=True), "ctf": dict(dropout=0.2)}  # exercise every resumed state


class Interrupt(BaseException):
    """A kill between two epochs (not an Exception: the search must not record it as a failed trial)."""


def _real_available(name: str) -> bool:
    if name == "grud":
        return importlib.util.find_spec("pypots") is not None
    repo = {"dmm": ("MNARFM_DMM_REPO", "DMM"), "ctf": ("MNARFM_CTF_REPO", "ChannelTokenFormer")}[name]
    return importlib.util.find_spec("einops") is not None and Path(os.environ.get(repo[0]) or ROOT / "third_party" / repo[1]).is_dir()


def standin_build(name: str):
    nn = torch.nn

    if name == "grud":
        def _build(self):
            Hh, K, C = self.H, len(GRID), self.C

            class Net(nn.Module):
                def __init__(s):
                    super().__init__()
                    s.rnn = nn.GRU(3 * C, 8, batch_first=True)
                    s.drop = nn.Dropout(0.3)
                    s.head = nn.Linear(8, Hh * K)

                def forward(s, x, m, d, locf):
                    _, h = s.rnn(torch.cat([x, m, d], -1))
                    return s.head(s.drop(h[-1])).view(-1, K, Hh).transpose(1, 2)

            self.net = Net().to(self.device)
            self.taus = torch.tensor(GRID, dtype=torch.float32, device=self.device)
    elif name == "dmm":
        def _build(self):
            C = self.C

            class Net(nn.Module):
                def __init__(s):
                    super().__init__()
                    s.lin = nn.Linear(2 * C, C)
                    s.mix = nn.Conv1d(C, C, 3, padding=1)
                    s.drop = nn.Dropout(0.3)
                    s.model = nn.Module()  # DMM._sample_z switches the KL terms off on net.model

                def forward(s, x, m, training):
                    h = s.lin(s.drop(torch.cat([x, m], -1)))
                    h = h + s.mix(h.transpose(1, 2)).transpose(1, 2)
                    if training:  # a posterior draw from the global RNG, as upstream's z = mu + std * eps
                        h = h + 0.05 * torch.randn_like(h)
                        return h, 1e-3 * (h ** 2).mean()
                    return h

            self.net = Net().to(self.device)
            self.tau_num_used = 1
    else:
        def _build(self):
            hp, K = self.hp, len(GRID)
            self.Lc = (self.L // hp["patch_len"]) * hp["patch_len"]
            Lc, Hh = self.Lc, self.H

            class Net(nn.Module):
                def __init__(s):
                    super().__init__()
                    s.drop = nn.Dropout(hp["dropout"])
                    s.lin = nn.Linear(Lc, Hh * K)

                def forward(s, x, _a, _b, _c, flag):  # (B, Lc, C) -> (B, H * K, C), like the upstream model
                    return s.lin(s.drop(x.transpose(1, 2))).transpose(1, 2)

            self.net = Net().to(self.device)
            self.taus = torch.tensor(GRID, dtype=torch.float32, device=self.device)
    return _build


def control_class(name: str):
    from mnarfm.controls import CONTROLS

    module, cls = CONTROLS[name]
    return getattr(importlib.import_module(module), cls)


@pytest.fixture(params=["standin", "real"])
def backend(request, monkeypatch):
    if request.param == "real":
        for name in FIT_LOOP:
            if not _real_available(name):
                pytest.skip(f"{name}: upstream dependencies absent (PyPOTS / einops / clone)")
    else:
        for name in FIT_LOOP:
            monkeypatch.setattr(control_class(name), "_build", standin_build(name))
    return request.param


def make(name: str, **kw):
    hp = {**TINY[name], **EXTRA[name], "epochs": 5, "patience": 3, "batch_size": 8, **kw}
    return control_class(name)(device="cpu", **hp)


def data():
    rng = np.random.default_rng(0)

    def windows(n, seed):
        r = np.random.default_rng(seed)
        t = np.arange(W)[None, :]
        x = 3 + 2 * np.sin(2 * np.pi * t / 12 + r.uniform(0, 6, (n, 1))) + 0.2 * r.normal(size=(n, W))
        return np.where(rng.random(x.shape) < 0.15 + 0.2 * (x > np.median(x)), np.nan, x)

    return windows(N, 1), windows(8, 2)


def weights(c) -> dict:
    return {k: v.detach().clone() for k, v in c._module().state_dict().items()}


def same_weights(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def losses(log: dict) -> list:
    return [(h["epoch"], h["train_loss"], h["val_loss"]) for h in log["history"]]


def interrupt_after(monkeypatch, n_checkpoints: int) -> None:
    """Raise Interrupt right after the n-th epoch checkpoint written from now on."""
    count = {"n": 0}

    def hook(epoch):
        count["n"] += 1
        if count["n"] == n_checkpoints:
            raise Interrupt(f"killed after epoch {epoch}")

    monkeypatch.setattr(base, "_after_checkpoint", hook)


# ---- fit ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", FIT_LOOP)
@pytest.mark.parametrize("k", [1, 3])
def test_interrupted_fit_resumes_bitwise(name, k, backend, tmp_path, monkeypatch):
    tr, va = data()
    ref = make(name)
    log_ref = ref.fit(tr, va, seed=0, L=L, H=H)
    interrupt_after(monkeypatch, k)
    with pytest.raises(Interrupt):
        make(name).fit(tr, va, seed=0, L=L, H=H, ckpt_dir=tmp_path / "ck")
    assert (tmp_path / "ck" / "fit_state.pt").is_file()
    monkeypatch.setattr(base, "_after_checkpoint", lambda epoch: None)
    res = make(name)
    log = res.fit(tr, va, seed=0, L=L, H=H, ckpt_dir=tmp_path / "ck")
    assert log["resumed_from_epoch"] == k
    assert losses(log) == losses(log_ref)
    assert (log["best_epoch"], log["best_val_loss"], log["epochs_run"]) == \
           (log_ref["best_epoch"], log_ref["best_val_loss"], log_ref["epochs_run"])
    assert same_weights(weights(res), weights(ref))
    ctx = tr[:4, :L]
    np.testing.assert_array_equal(res.predict_quantiles(ctx, H, [0.5]), ref.predict_quantiles(ctx, H, [0.5]))


@pytest.mark.parametrize("name", FIT_LOOP)
def test_finished_checkpoint_is_not_retrained(name, backend, tmp_path, monkeypatch):
    tr, va = data()
    first = make(name)
    log1 = first.fit(tr, va, seed=0, L=L, H=H, ckpt_dir=tmp_path / "ck")
    calls = {"n": 0}
    monkeypatch.setattr(base, "_after_checkpoint", lambda epoch: calls.__setitem__("n", calls["n"] + 1))
    again = make(name)
    log2 = again.fit(tr, va, seed=0, L=L, H=H, ckpt_dir=tmp_path / "ck")
    assert calls["n"] == 0 and log2["resumed_from_epoch"] == log1["epochs_run"]
    assert losses(log2) == losses(log1) and same_weights(weights(again), weights(first))


@pytest.mark.parametrize("name", FIT_LOOP)
def test_foreign_or_torn_checkpoint_starts_fresh(name, backend, tmp_path, monkeypatch, capsys):
    tr, va = data()
    interrupt_after(monkeypatch, 2)
    with pytest.raises(Interrupt):
        make(name).fit(tr, va, seed=0, L=L, H=H, ckpt_dir=tmp_path / "ck")
    monkeypatch.setattr(base, "_after_checkpoint", lambda epoch: None)
    ref = make(name)
    log_ref = ref.fit(tr, va, seed=1, L=L, H=H)
    other = make(name)  # another seed: another config hash
    log = other.fit(tr, va, seed=1, L=L, H=H, ckpt_dir=tmp_path / "ck")
    assert "belongs to another fit" in capsys.readouterr().out
    assert log["resumed_from_epoch"] == 0 and losses(log) == losses(log_ref)
    assert same_weights(weights(other), weights(ref))
    (tmp_path / "ck" / "fit_state.pt").write_bytes(b"torn")
    torn = make(name)
    log_t = torn.fit(tr, va, seed=1, L=L, H=H, ckpt_dir=tmp_path / "ck")
    assert "unreadable" in capsys.readouterr().out and losses(log_t) == losses(log_ref)


# ---- search ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", FIT_LOOP)
def test_search_resumes_at_trial_granularity(name, backend, tmp_path, monkeypatch):
    tr, va = data()
    ref = make(name, epochs=2, patience=2)
    res_ref = ref.search(tr, va, n_trials=2, seed=0, L=L, H=H, ckpt_dir=tmp_path / "ref")
    assert ref.fitted and res_ref["resumed_trials"] == 0
    assert ref.train_log["best_val_loss"] == res_ref["trials"][res_ref["best_trial"]]["val_loss"]

    interrupt_after(monkeypatch, 3)  # trials run 2 epochs each: the 3rd checkpoint is trial 1, epoch 1
    with pytest.raises(Interrupt):
        make(name, epochs=2, patience=2).search(tr, va, n_trials=2, seed=0, L=L, H=H, ckpt_dir=tmp_path / "s")
    prog = json.loads((tmp_path / "s" / "search_progress.json").read_text(encoding="utf-8"))
    assert len(prog["trials"]) == 1 and (tmp_path / "s" / "trial_1" / "fit_state.pt").is_file()
    monkeypatch.setattr(base, "_after_checkpoint", lambda epoch: None)

    cls = control_class(name)
    fits, orig = [], cls.fit

    def counting_fit(self, *a, **kw):
        fits.append(Path(kw["ckpt_dir"]).name)
        log = orig(self, *a, **kw)
        fits.append(log["resumed_from_epoch"])
        return log

    monkeypatch.setattr(cls, "fit", counting_fit)
    c = make(name, epochs=2, patience=2)
    res = c.search(tr, va, n_trials=2, seed=0, L=L, H=H, ckpt_dir=tmp_path / "s")
    assert res["resumed_trials"] == 1
    assert fits == ["trial_1", 1, "trial_2", 0]  # trial 0 not rerun; trial 1 resumed after its epoch 1
    assert [t["val_loss"] for t in res["trials"]] == [t["val_loss"] for t in res_ref["trials"]]
    assert res["best_trial"] == res_ref["best_trial"] and res["best_hp"] == res_ref["best_hp"]
    assert same_weights(weights(c), weights(ref)) and c.hp == ref.hp
    assert sorted(p.name for p in (tmp_path / "s").iterdir()) == [f"best_{res['best_trial']}", "search_progress.json"]


def test_search_does_not_record_out_of_memory_as_a_failed_trial(backend, tmp_path, monkeypatch):
    tr, va = data()
    cls = control_class("ctf")
    orig = cls.fit

    def oom_on_trial_1(self, *a, **kw):
        if Path(kw["ckpt_dir"]).name == "trial_1":
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 GiB")
        return orig(self, *a, **kw)

    monkeypatch.setattr(cls, "fit", oom_on_trial_1)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        make("ctf", epochs=1, patience=1).search(tr, va, n_trials=2, seed=0, L=L, H=H, ckpt_dir=tmp_path / "s")
    prog = json.loads((tmp_path / "s" / "search_progress.json").read_text(encoding="utf-8"))
    assert [t["status"] for t in prog["trials"]] == ["ok"]
    monkeypatch.setattr(cls, "fit", orig)
    res = make("ctf", epochs=1, patience=1).search(tr, va, n_trials=2, seed=0, L=L, H=H, ckpt_dir=tmp_path / "s")
    assert res["resumed_trials"] == 1 and [t["status"] for t in res["trials"]] == ["ok"] * 3


def test_is_oom():
    assert base.is_oom(torch.cuda.OutOfMemoryError("CUDA out of memory."))
    assert base.is_oom(RuntimeError("CUDA error: out of memory"))
    assert base.is_oom(RuntimeError("CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling cublasCreate"))
    assert not base.is_oom(RuntimeError("no finite validation loss"))
    assert not base.is_oom(ValueError("CUDA out of memory"))


def test_pypots_swallowed_failures_are_reraised_with_their_type():
    from mnarfm.controls._pypots import pypots_failure, raise_pypots_failure

    ok = ["Epoch 001 - training loss (MAE): 0.5, validation MSE: 0.4"]
    assert pypots_failure(ok) is None
    raise_pypots_failure(ok)
    oom = ok + ["\u274c Exception: CUDA out of memory. Tried to allocate 2.00 GiB",
                "Training got interrupted. Please investigate the error printed above."]
    with pytest.raises(torch.cuda.OutOfMemoryError):
        raise_pypots_failure(oom)
    with pytest.raises(RuntimeError, match="kept its best epoch"):
        raise_pypots_failure(ok + ["\u274c Exception: shape mismatch"])
    with pytest.raises(KeyboardInterrupt):
        raise_pypots_failure(ok + ["\u203c\ufe0f Training got interrupted by the user. Exist now ..."])


def test_checkpoint_paths_expand_the_run_folder(monkeypatch, tmp_path):
    monkeypatch.setenv(base.RUN_OUT_ENV, str(tmp_path))
    assert base.resolve_checkpoint("${MNARFM_RUN_OUT}/controls/x") == tmp_path / "controls" / "x"
    monkeypatch.delenv(base.RUN_OUT_ENV)
    with pytest.raises(FileNotFoundError, match="unset environment variable"):
        base.resolve_checkpoint("${MNARFM_RUN_OUT}/controls/x")


# ---- train_control.py (the scheduler's training command) -----------------------------------------------------------
def _script():
    spec = importlib.util.spec_from_file_location("train_control_resume", ROOT / "scripts" / "train_control.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def toy(tmp_path):
    from mnarfm import io
    from mnarfm import masks as masks_mod

    rng = np.random.default_rng(0)
    t = np.arange(1500)
    ys = [3 + 2 * np.sin(2 * np.pi * t / 24 + p) + 0.2 * rng.normal(size=t.size) for p in (0.0, 1.0)]
    data_p = tmp_path / "toy.parquet"
    io.save_series(ys, data_p, {"split_index": {"calibration": [0, 1000], "val": [1000, 1500]}})
    mask_p = tmp_path / "toy_mask.parquet"
    mk = masks_mod.make_masks(ys, "M2a", 0.3, seed=0, direction="up")
    io.save_mask(mk, ys, mask_p, {"dataset": "toy", "mechanism": "M2a", "direction": "up", "m": 0.3, "seed": 0})

    def args(out, *extra, epochs=4, seed=1):
        return ["--model", "grud", "--data", str(data_p), "--mask", str(mask_p), "--split", "calibration",
                "--val-split", "val", "--L", "24", "--H", "6", "--n-train", "40", "--n-val", "10", "--seed", str(seed),
                "--device", "cpu", "--hp", f"epochs={epochs}", "patience=3", "rnn_hidden_size=8", "--out", str(out),
                *extra]

    return args


def _weights(out: Path) -> dict:
    return torch.load(out / "weights.pt", weights_only=True)


def test_train_control_resume_idempotence_and_oom(toy, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(control_class("grud"), "_build", standin_build("grud"))
    mod = _script()
    a, b = tmp_path / "a", tmp_path / "b"
    assert mod.main(toy(a)) == 0
    interrupt_after(monkeypatch, 2)
    with pytest.raises(Interrupt):
        mod.main(toy(b))
    assert not (b / "weights.pt").exists() and (b / "ckpt" / "fit" / "fit_state.pt").is_file()
    monkeypatch.setattr(base, "_after_checkpoint", lambda epoch: None)
    assert mod.main(toy(b)) == 0
    assert same_weights(_weights(a), _weights(b)) and not (b / "ckpt").exists()
    run = json.loads((b / "run.json").read_text(encoding="utf-8"))
    assert run["resumed_from_epoch"] == 2
    assert [h["val_loss"] for h in json.loads((b / "config.json").read_text())["train_log"]["history"]] == \
           [h["val_loss"] for h in json.loads((a / "config.json").read_text())["train_log"]["history"]]

    # idempotent: the done marker exists -> exit 0 at once, nothing loaded or trained
    mtime = (b / "weights.pt").stat().st_mtime_ns
    monkeypatch.setattr(control_class("grud"), "fit", lambda *x, **k: pytest.fail("refit after done"))
    capsys.readouterr()
    assert mod.main(toy(b)) == 0 and "done already" in capsys.readouterr().out
    assert (b / "weights.pt").stat().st_mtime_ns == mtime
    monkeypatch.undo()

    # CUDA out of memory -> exit 75, nothing final written
    monkeypatch.setattr(control_class("grud"), "_build", standin_build("grud"))

    def oom(self, tr, va):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 8.00 GiB")

    monkeypatch.setattr(control_class("grud"), "_fit", oom)
    c = tmp_path / "c"
    assert mod.main(toy(c)) == mod.EXIT_OOM == 75
    assert not (c / "weights.pt").exists() and not (c / "run.json").exists()


def test_train_control_threads_search_and_hp_from(toy, tmp_path, monkeypatch):
    monkeypatch.setattr(control_class("grud"), "_build", standin_build("grud"))
    mod = _script()
    before = torch.get_num_threads()
    monkeypatch.setenv("MNARFM_TORCH_THREADS", "2")
    try:
        s1 = tmp_path / "s1"
        assert mod.main(toy(s1, "--search", "--n-trials", "2", epochs=2)) == 0
        assert torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(before)
    search = json.loads((s1 / "search.json").read_text(encoding="utf-8"))
    run1 = json.loads((s1 / "run.json").read_text(encoding="utf-8"))
    best = search["trials"][search["best_trial"]]
    assert run1["best_val_loss"] == best["val_loss"]  # the best trial's fit is the model, no refit
    assert len(search["trials"]) == 3 and not (s1 / "ckpt").exists()
    s2 = tmp_path / "s2"
    args2 = toy(s2, "--hp-from", str(s1 / "search.json"), epochs=2, seed=2)
    if search["best_hp"]["rnn_hidden_size"] != 8:  # a --hp value for a searched key that differs is refused
        with pytest.raises(SystemExit, match="searched keys"):
            mod.main(args2)
    assert mod.main([x for x in args2 if x != "rnn_hidden_size=8"]) == 0
    run2 = json.loads((s2 / "run.json").read_text(encoding="utf-8"))
    assert run2["seed"] == 2 and all(run2["hp"][k] == search["best_hp"][k] for k in search["search_space"])
    with pytest.raises(SystemExit, match="no such file"):
        mod.main(toy(tmp_path / "s3", "--hp-from", str(tmp_path / "missing.json")))
    with pytest.raises(SystemExit):
        mod.main(toy(tmp_path / "s4", "--hp-from", str(s1 / "search.json"), "--search"))


def test_train_control_pools_two_sources(tmp_path, monkeypatch):
    """D10 (exchange + stock, each with its own split_index): ``--source a,b`` trains one control on both groups,
    each with its own splits and masks; a single source keeps the old behaviour."""
    from mnarfm import io
    from mnarfm import masks as masks_mod

    monkeypatch.setattr(control_class("grud"), "_build", standin_build("grud"))
    rng = np.random.default_rng(1)
    lengths = [1000, 1000, 600, 600]
    ys = [3 + 2 * np.sin(2 * np.pi * np.arange(n) / 24 + i) + 0.2 * rng.normal(size=n) for i, n in enumerate(lengths)]
    data_p = tmp_path / "two.parquet"
    io.save_series(ys, data_p, {"entities": ["a/0", "a/1", "b/0", "b/1"],
                                "split_index": {"a": {"calibration": [0, 700], "val": [700, 900], "test": [900, 1000]},
                                                "b": {"calibration": [0, 400], "val": [400, 500], "test": [500, 600]}}})
    mask_p = tmp_path / "two_mask.parquet"
    mk = masks_mod.make_masks(ys, "M2a", 0.3, seed=0, direction="up")
    io.save_mask(mk, ys, mask_p, {"dataset": "two", "mechanism": "M2a", "direction": "up", "m": 0.3, "seed": 0})
    mod = _script()

    def args(out, source, n_train=60):
        return ["--model", "grud", "--data", str(data_p), "--mask", str(mask_p), "--split", "calibration",
                "--val-split", "val", "--source", source, "--L", "24", "--H", "6", "--n-train", str(n_train),
                "--n-val", "12", "--device", "cpu", "--hp", "epochs=1", "--out", str(out)]

    seen, cut = [], mod.cut_windows

    def spy(ys_, rec, wins, hi_off, channels):
        seen.append(sorted({w.entity for w in wins}))
        return cut(ys_, rec, wins, hi_off, channels)

    monkeypatch.setattr(mod, "cut_windows", spy)
    assert mod.main(args(tmp_path / "ab", "a,b")) == 0
    assert seen == [[0, 1, 2, 3], [0, 1, 2, 3]]  # training and validation windows from both groups
    run = json.loads((tmp_path / "ab" / "run.json").read_text(encoding="utf-8"))
    assert run["entities"] == [0, 1, 2, 3] and run["val_entities"] == [0, 1, 2, 3] and run["n_train"] == 60
    assert run["split_resolved"]["train"] == {"a": {"index": [0, 700]}, "b": {"index": [0, 400]}}
    assert {e for e, _ in run["train_window_origins_head"]} <= {0, 1, 2, 3}
    assert mod.main(args(tmp_path / "a", "a")) == 0
    run_a = json.loads((tmp_path / "a" / "run.json").read_text(encoding="utf-8"))
    assert run_a["entities"] == [0, 1] and run_a["split_resolved"]["train"] == {"index": [0, 700]}
    with pytest.raises(SystemExit):
        mod.main([*args(tmp_path / "x", "a,b"), "--entities", "0"])
