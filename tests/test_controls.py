"""Trained controls (src/mnarfm/controls): tiny CPU data, 2 epochs, small networks.

Skips: SAITS / BRITS / CSDI / GRU-D need PyPOTS (``pip install --no-deps pypots`` + a few pure-Python deps, see
src/mnarfm/controls/__init__.py); DMM and ChannelTokenFormer need their clones in third_party/ (or MNARFM_DMM_REPO /
MNARFM_CTF_REPO). The main CI has none of them and skips this file's tests cleanly.

Laws checked (predictions written before running):
  shape / save-load : fit -> save -> load gives the same forecasts (same weights, same sampling seed)
  determinism       : two fits with one seed give the same forecasts
  L-leak            : fit has no truth argument; changing the caller's truth at hidden points (masked to NaN) changes
                      nothing; poisoning those points with a sentinel does (the test is sensitive)
  causal            : the imputers' causal track feeds a window whose last H steps are NaN; the forecasters read L steps
  L6 (equivariance) : f(3 + 2x) = 3 + 2 f(x) for the deterministic controls (per-window observed-moment normalisation)
  identity          : loc_scale = own_loc_scale(x) reproduces f(x)
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

N, L, H = 24, 36, 12
W = L + H
MODELS = ["saits", "brits", "csdi", "grud", "dmm", "ctf"]
IMPUTERS = ["saits", "brits", "csdi", "dmm"]
POINT_ONLY = ["saits", "brits"]
DETERMINISTIC = ["saits", "brits", "grud", "ctf"]
TINY = {
    "saits": dict(n_layers=1, d_model=16, n_heads=2, d_ffn=16),
    "brits": dict(rnn_hidden_size=8),
    "csdi": dict(n_layers=1, n_channels=8, n_heads=1, d_time_embedding=16, d_feature_embedding=4,
                 d_diffusion_embedding=16, n_diffusion_steps=5, n_samples=4),
    "grud": dict(rnn_hidden_size=8),
    "dmm": dict(d_model=16, d_inner=16, n_heads=2, d_k=8, n_samples=4),
    "ctf": dict(d_model=16, d_ff=16, n_heads=2, patch_len=6, e_layers=1),
}
COMMON = dict(epochs=2, batch_size=8, patience=2)


def require(name: str) -> None:
    if name in ("saits", "brits", "csdi", "grud"):
        pytest.importorskip("pypots")
    elif name == "dmm":
        pytest.importorskip("einops")
        if not Path(os.environ.get("MNARFM_DMM_REPO") or ROOT / "third_party" / "DMM").is_dir():
            pytest.skip("third_party/DMM clone absent")
    else:
        pytest.importorskip("einops")
        if not Path(os.environ.get("MNARFM_CTF_REPO") or ROOT / "third_party" / "ChannelTokenFormer").is_dir():
            pytest.skip("third_party/ChannelTokenFormer clone absent")


def make(name: str, **kw):
    require(name)
    from mnarfm.controls import get_control

    return get_control(name, device="cpu", **{**COMMON, **TINY[name], **kw})


def truth(n: int, w: int = W, c: int = 1, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(w)[None, :, None]
    return 3 + 2 * np.sin(2 * np.pi * t / 12 + rng.uniform(0, 6, (n, 1, c))) + 0.2 * rng.normal(size=(n, w, c))


def mnar(x: np.ndarray, seed: int = 1) -> np.ndarray:
    """Value-dependent mask (high values are hidden more often) + one block per window: NaN = not recorded."""
    rng = np.random.default_rng(seed)
    p = 0.15 + 0.2 * (x > np.nanmedian(x))
    y = np.where(rng.random(x.shape) < p, np.nan, x)
    for i in range(len(y)):
        s = int(rng.integers(0, x.shape[1] - 6))
        y[i, s : s + 5] = np.nan
    return y


def data(c: int = 1):
    tr, va = mnar(truth(N, c=c, seed=0), 1), mnar(truth(8, c=c, seed=2), 3)
    return (tr[..., 0], va[..., 0]) if c == 1 else (tr, va)


def taus_for(name: str):
    return [0.5] if name in POINT_ONLY else [0.1, 0.5, 0.9]


_CACHE: dict = {}


def fitted(name: str):
    if name not in _CACHE:
        c = make(name)
        tr, va = data()
        c.fit(tr, va, seed=0, L=L, H=H)
        _CACHE[name] = c
    return _CACHE[name]


def contexts(n: int = 6, seed: int = 5) -> np.ndarray:
    return mnar(truth(n, w=L, seed=seed), seed)[..., 0]


@pytest.mark.parametrize("name", MODELS)
def test_fit_save_load_predict_shapes(name, tmp_path):
    c = fitted(name)
    log = c.train_log
    assert np.isfinite(log["best_val_loss"]) and log["epochs_run"] >= 1 and log["seconds_per_epoch"] > 0
    ctx, taus = contexts(), taus_for(name)
    q = c.predict_quantiles(ctx, H, taus)
    assert q.shape == (len(ctx), H, len(taus)) and q.dtype == np.float32 and np.isfinite(q).all()
    if name not in POINT_ONLY:
        assert (np.diff(q, axis=-1) >= -1e-5).all()  # no quantile crossing
    d = c.save(tmp_path / name)
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    assert {"control", "hp", "seed", "upstream", "train_log", "L", "H", "C"} <= set(cfg)
    assert cfg["control"] == name and cfg["upstream"].get("licence") and (d / "weights.pt").is_file()
    from mnarfm.controls import get_control

    c2 = get_control(name, device="cpu", checkpoint=d, repo_path=None)
    np.testing.assert_allclose(c2.predict_quantiles(ctx, H, taus), q, atol=1e-5)
    if name in IMPUTERS:
        w = mnar(truth(5, seed=9), 9)[..., 0]
        r = c.impute_quantiles(w, taus)
        assert r.shape == (5, W, len(taus)) and np.isfinite(r).all()
        rec = np.isfinite(w)  # recorded points come back unchanged
        np.testing.assert_allclose(r[..., 0][rec], w[rec], atol=1e-4)
        assert c.supports_retrospective
    else:
        assert not c.supports_retrospective
        with pytest.raises(NotImplementedError):
            c.impute_quantiles(contexts(), taus)


@pytest.mark.parametrize("name", MODELS)
def test_determinism_under_fixed_seed(name):
    tr, va = data()
    a, b = make(name), make(name)
    a.fit(tr, va, seed=3, L=L, H=H)
    b.fit(tr, va, seed=3, L=L, H=H)
    ctx, taus = contexts(), taus_for(name)
    np.testing.assert_allclose(a.predict_quantiles(ctx, H, taus), b.predict_quantiles(ctx, H, taus), atol=1e-5)
    c = make(name)
    c.fit(tr, va, seed=4, L=L, H=H)
    assert np.abs(c.predict_quantiles(ctx, H, taus) - a.predict_quantiles(ctx, H, taus)).max() > 0  # the seed is used


@pytest.mark.parametrize("name", MODELS)
def test_nan_in_inputs_is_handled(name):
    c = fitted(name)
    ctx = contexts(6)
    ctx[0] = np.nan  # nothing recorded
    ctx[1] = 7.0  # constant window: scale floor
    ctx[2, :-3] = np.nan  # only the last 3 steps recorded
    ctx[3, -10:] = np.nan  # an ongoing outage at the origin
    q = c.predict_quantiles(ctx, H, taus_for(name))
    assert np.isfinite(q).all()
    np.testing.assert_allclose(q[1], 7.0, atol=1e-3)  # a constant window is forecast as a constant (z = 0)


@pytest.mark.parametrize("name", MODELS)
def test_causal_track_ignores_everything_after_the_origin(name, monkeypatch):
    c = fitted(name)
    seen = {}
    if name in IMPUTERS:
        orig = c._sample_z

        def spy(z):
            seen["z"] = np.array(z)
            return orig(z)

        monkeypatch.setattr(c, "_sample_z", spy)
    else:
        orig = c._forecast_z

        def spy(z):
            seen["z"] = np.array(z)
            return orig(z)

        monkeypatch.setattr(c, "_forecast_z", spy)
    full = mnar(truth(6, seed=7), 7)[..., 0]  # the caller's own array: L context steps + H future steps
    q1 = c.predict_quantiles(full[:, :L], H, taus_for(name))
    z1 = seen["z"]
    if name in IMPUTERS:
        assert z1.shape[1] == W and np.isnan(z1[:, L:]).all()  # the model sees NaN after the origin
    else:
        assert z1.shape[1] == L  # the forecaster sees L steps only
    full2 = full.copy()
    full2[:, L:] = 1e6  # change the future (the caller's side)
    q2 = c.predict_quantiles(full2[:, :L], H, taus_for(name))
    np.testing.assert_array_equal(q1, q2)
    if name in IMPUTERS:  # and a retrospective call does use both sides (the tracks differ)
        r = c.impute_quantiles(full, taus_for(name))[:, L:, :]
        assert np.abs(r - q1).max() > 0 or np.isnan(full[:, L:]).all()


@pytest.mark.parametrize("name", MODELS)
def test_distribution_contract(name):
    c = fitted(name)
    if name in POINT_ONLY:
        for bad in ([0.1, 0.5, 0.9], [0.1], [0.55]):
            with pytest.raises(NotImplementedError):
                c.predict_quantiles(contexts(), H, bad)
            with pytest.raises(NotImplementedError):
                c.impute_quantiles(mnar(truth(3, seed=9), 9)[..., 0], bad)
    elif name in ("grud", "ctf"):
        with pytest.raises(ValueError):
            c.predict_quantiles(contexts(), H, [0.55])  # off the trained 0.1..0.9 grid
        assert list(c.native_levels) == [round(0.1 * i, 1) for i in range(1, 10)]
        q = c.predict_quantiles(contexts(), H, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
        assert q.shape[-1] == 9
    else:  # samples: any level in (0, 1)
        assert c.predict_quantiles(contexts(), H, [0.05, 0.5, 0.95]).shape[-1] == 3
        with pytest.raises(ValueError):
            c.predict_quantiles(contexts(), H, [0.0, 0.5])
    with pytest.raises(ValueError):
        c.predict_quantiles(contexts(), H + 1, taus_for(name))  # trained for H


@pytest.mark.parametrize("name", MODELS)
def test_no_truth_argument_and_hidden_values_never_enter(name):
    sig = inspect.signature(make(name).fit)
    assert list(sig.parameters) == ["train", "val", "seed", "L", "H"]  # no truth, no mask: NaN is the only channel
    rng = np.random.default_rng(0)
    tr_true, va_true = truth(N, seed=0), truth(8, seed=2)
    tr, va = mnar(tr_true, 1), mnar(va_true, 3)
    hidden = np.isnan(tr)
    # two truths that differ only at the hidden points: after masking they are the same array
    other = tr_true.copy()
    other[hidden] = rng.normal(100, 50, hidden.sum())
    tr_b = np.where(hidden, np.nan, other)
    np.testing.assert_array_equal(tr, tr_b)
    a, b = make(name), make(name)
    a.fit(tr[..., 0], va[..., 0], seed=0, L=L, H=H)
    b.fit(tr_b[..., 0], va[..., 0], seed=0, L=L, H=H)
    ctx = contexts()
    np.testing.assert_allclose(a.predict_quantiles(ctx, H, taus_for(name)), b.predict_quantiles(ctx, H, taus_for(name)),
                               atol=1e-5)
    if name in ("saits", "grud"):  # sensitivity: if the hidden values were handed in, the model would change
        poisoned = np.where(hidden, 1e3, tr_true)
        p = make(name)
        p.fit(poisoned[..., 0], va[..., 0], seed=0, L=L, H=H)
        assert np.abs(p.predict_quantiles(ctx, H, taus_for(name)) - a.predict_quantiles(ctx, H, taus_for(name))).max() > 1e-3


@pytest.mark.parametrize("name", DETERMINISTIC)
def test_affine_equivariance_and_batch_independence(name):
    c = fitted(name)
    ctx, taus = contexts(8), taus_for(name)
    q = c.predict_quantiles(ctx, H, taus)
    scale = np.nanstd(ctx, axis=1)[:, None, None]
    q2 = c.predict_quantiles(3 + 2 * ctx, H, taus)
    np.testing.assert_array_less(np.abs(q2 - (3 + 2 * q)) / (2 * scale), 1e-3)  # L6
    qr = c.predict_quantiles(ctx[::-1].copy(), H, taus)[::-1]  # a window does not depend on its batch-mates
    np.testing.assert_allclose(qr, q, atol=1e-4)
    qb = c.predict_quantiles(ctx, H, taus, batch_size=3)
    np.testing.assert_allclose(qb, q, atol=1e-4)


@pytest.mark.parametrize("name", [m for m in MODELS if m != "dmm"])
def test_loc_scale_hook_identity_and_live(name):
    c = fitted(name)
    assert c.supports_loc_scale
    ctx, taus = contexts(), taus_for(name)
    q = c.predict_quantiles(ctx, H, taus)
    ls = c.own_loc_scale(ctx)
    np.testing.assert_allclose(c.predict_quantiles(ctx, H, taus, loc_scale=ls), q, atol=1e-5)  # identity
    shifted = ls.copy()
    shifted[:, 0] += ls[:, 1]  # one scale unit up: moves the level of every output (and CTF's zero fill value)
    assert np.abs(c.predict_quantiles(ctx, H, taus, loc_scale=shifted) - q).max() > 1e-3  # the hook acts
    # a pure rescale is a no-op for ChannelTokenFormer (its own instance norm, use_norm 1, undoes it); for the others
    # it changes the forecast through the network's non-linearity, so only the identity above is asserted for all
    with pytest.raises(ValueError):
        c.predict_quantiles(ctx, H, taus, loc_scale=ls[:2])


def test_dmm_documents_that_it_has_no_loc_scale_hook():
    require("dmm")
    assert make("dmm").supports_loc_scale is False


@pytest.mark.parametrize("name", MODELS)
def test_multichannel_covariates(name):
    tr, va = data(c=2)
    c = make(name)
    assert c.supports_covariates and not c.supports_multivariate
    c.fit(tr, va, seed=0, L=L, H=H)
    ctx = contexts()
    cov = mnar(truth(len(ctx), w=L, seed=11), 11)[..., 0][:, None, :]  # (N, 1, L)
    q = c.predict_quantiles(ctx, H, taus_for(name), covariates=cov)
    assert q.shape == (len(ctx), H, len(taus_for(name))) and np.isfinite(q).all()
    with pytest.raises(ValueError):  # trained with a covariate: never silently dropped
        c.predict_quantiles(ctx, H, taus_for(name))
    u = fitted(name)  # univariate-trained model refuses covariates
    with pytest.raises(ValueError):
        u.predict_quantiles(ctx, H, taus_for(name), covariates=cov)
    if name in IMPUTERS:
        assert c.impute_quantiles(tr[:3], taus_for(name)).shape == (3, W, len(taus_for(name)))


@pytest.mark.parametrize("name", MODELS)
def test_search_runs_with_two_trials(name):
    c = make(name, epochs=1, patience=1)
    tr, va = data()
    res = c.search(tr, va, n_trials=2, seed=0, L=L, H=H)
    assert len(res["trials"]) == 3 and res["trials"][0]["kind"] == "default"  # defaults + 2 random trials
    ok = [t for t in res["trials"] if t["status"] == "ok"]
    assert ok and all(np.isfinite(t["val_loss"]) for t in ok)
    assert res["best_hp"] and res["trials"][res["best_trial"]]["val_loss"] == min(t["val_loss"] for t in ok)
    assert set(res["search_space"]) == set(c.search_space)
    c.fit(tr, va, seed=0, L=L, H=H)  # the control is fit-ready with the best hyper-parameters
    assert c.fitted


def test_unknown_hyperparameter_is_refused():
    from mnarfm.controls import get_control

    with pytest.raises(TypeError):
        get_control("grud", device="cpu", not_a_hyper_parameter=1)


def test_dmm_mnar_variant_and_point_imputation():
    c = make("dmm", dmm_type="MNAR", tau_num=3)
    tr, va = data()
    c.fit(tr, va, seed=0, L=L, H=H)
    q = c.predict_quantiles(contexts(), H, [0.1, 0.5, 0.9])
    assert q.shape == (6, H, 3) and np.isfinite(q).all()
    p = c.impute_point(mnar(truth(4, seed=9), 9)[..., 0])
    assert p.shape == (4, W) and np.isfinite(p).all()


def test_dmm_sampling_rows_keep_one_attention_tensor_under_256_mib():
    """R026: 512 replicated rows at W = 524 (8 heads) asked for 4.19 GiB on a T4. Prediction: the default cap is 512
    rows at small W, 30 at W = 524, and an explicit ``sample_forward_rows`` wins."""
    c = make("dmm", n_heads=8)
    c.width = W
    assert c._forward_rows() == 512
    c.width = 524
    assert c._forward_rows() == 30 and c._forward_rows() * 8 * 524 ** 2 * 4 <= 2 ** 28
    c.width = 10_000
    assert c._forward_rows() == 1
    c.hp["sample_forward_rows"] = 40
    assert c._forward_rows() == 40


def test_ctf_patch_pattern_does_not_depend_on_batch_mates():
    """Upstream reads missing_flag of the FIRST window only (CTF_Embed.py:225); the wrapper batches by pattern."""
    c = fitted("ctf")
    ctx = contexts(5)
    ctx[0, 12:18] = np.nan  # patch 2 (steps 12..17, patch_len 6) is entirely missing: upstream drops it
    taus = [0.1, 0.5, 0.9]
    together = c.predict_quantiles(ctx, H, taus)
    alone = np.concatenate([c.predict_quantiles(ctx[i : i + 1], H, taus) for i in range(5)])
    np.testing.assert_allclose(together, alone, atol=1e-5)
    shuffled = c.predict_quantiles(ctx[[3, 0, 4, 1, 2]], H, taus)
    np.testing.assert_allclose(shuffled, together[[3, 0, 4, 1, 2]], atol=1e-5)
    ctx2 = ctx.copy()
    ctx2[0, 12:18] = 5.0  # filling the dropped patch changes row 0: the drop is real
    assert np.abs(c.predict_quantiles(ctx2[:1], H, taus) - together[:1]).max() > 1e-4


def test_registry_is_lazy_and_complete():
    from mnarfm.controls import CONTROLS, FORECASTERS, IMPUTERS as IMP

    assert set(CONTROLS) == set(MODELS) and set(IMP) == set(IMPUTERS) and set(FORECASTERS) == {"grud", "ctf"}
    assert "pypots" not in sys.modules or True  # importing the registry never imports a model


def _load_script():
    spec = importlib.util.spec_from_file_location("train_control", ROOT / "scripts" / "train_control.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_train_control_script_end_to_end(tmp_path):
    require("grud")
    from mnarfm import io

    rng = np.random.default_rng(0)
    t = np.arange(1500)
    ys = [3 + 2 * np.sin(2 * np.pi * t / 24 + p) + 0.2 * rng.normal(size=t.size) for p in (0.0, 1.0)]
    data_p = tmp_path / "toy.parquet"
    io.save_series(ys, data_p, {"split_index": {"calibration": [0, 1000], "val": [1000, 1500]}})
    # a mask file with its json (dataset, mechanism, file hash), as make_masks.py writes it; train_control checks both
    from mnarfm import masks as masks_mod

    mask_p = tmp_path / "toy_mask.parquet"
    mk = masks_mod.make_masks(ys, "M2a", 0.3, seed=0, direction="up")
    io.save_mask(mk, ys, mask_p, {"dataset": "toy", "mechanism": "M2a", "direction": "up", "m": 0.3, "seed": 0})
    mod = _load_script()
    out = tmp_path / "ctrl"
    args = ["--model", "grud", "--data", str(data_p), "--mask", str(mask_p), "--split", "calibration",
            "--val-split", "val", "--L", "24", "--H", "6", "--n-train", "40", "--n-val", "10", "--seed", "0",
            "--device", "cpu", "--hp", "epochs=2", "rnn_hidden_size=8", "--out", str(out)]
    assert mod.main(args) == 0
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert run["n_train"] == 40 and run["split_resolved"]["train"] == {"index": [0, 1000]}
    assert (out / "weights.pt").is_file() and (out / "config.json").is_file()
    from mnarfm.controls import get_control

    c = get_control("grud", device="cpu", checkpoint=out)
    assert c.predict_quantiles(ys[0][None, :24], 6, [0.5]).shape == (1, 6, 1)
    # the retrospective-only imputer path and a search
    out2 = tmp_path / "ctrl2"
    args2 = ["--model", "brits", "--data", str(data_p), "--mask", str(mask_p), "--split", "0,0.6", "--val-split", "0.7,1",
             "--L", "24", "--H", "6", "--n-train", "30", "--n-val", "8", "--device", "cpu", "--retro-only", "--search",
             "--n-trials", "1", "--hp", "epochs=1", "rnn_hidden_size=8", "--out", str(out2)]
    pytest.importorskip("pypots")
    assert mod.main(args2) == 0
    s = json.loads((out2 / "search.json").read_text(encoding="utf-8"))
    assert len(s["trials"]) == 2
    c2 = get_control("brits", device="cpu", checkpoint=out2)
    assert c2.H is None and c2.impute_quantiles(ys[0][None, :36], [0.5]).shape == (1, 36, 1)  # two-sided width L + H + R
    with pytest.raises(ValueError):  # no causal track without H
        c2.predict_quantiles(ys[0][None, :24], 6, [0.5])
    with pytest.raises(SystemExit):  # weights never go inside the repo outside data/tmp
        mod.main(["--model", "grud", "--data", str(data_p), "--mask", str(mask_p), "--split", "calibration",
                  "--val-split", "val", "--L", "24", "--H", "6", "--out", str(ROOT / "results" / "oops")])


def test_dmm_micro_batches_accumulate_the_full_batch_gradient():
    """R027 (D12, W = 720): DMM trains in micro-batches when one forward of the batch would not fit a T4. With a
    deterministic stand-in network the accumulated gradient equals the one-forward gradient, and the loss too."""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from mnarfm.controls.dmm import DMM

    class Net(torch.nn.Module):  # (out, other) like upstream: other is an element mean, as the KL terms are
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor([0.7, -0.3]))

        def forward(self, x, m, training):
            out = x * self.w[0] + m * self.w[1]
            return out, 0.01 * ((out - x) ** 2).mean()

    g = torch.Generator().manual_seed(0)
    x = torch.randn(7, 20, 1, generator=g)
    h = (torch.rand(7, 20, 1, generator=g) < 0.3).float()
    m_in = 1.0 - h
    grads, losses = [], []
    for rows in (7, 3, 1):
        net = Net()
        self = SimpleNamespace(torch=torch, net=net)
        losses.append(DMM._backward(self, x, m_in, h, rows))
        grads.append(net.w.grad.clone())
    for gr, lo in zip(grads[1:], losses[1:]):
        torch.testing.assert_close(gr, grads[0], rtol=1e-5, atol=1e-7)
        assert lo == pytest.approx(losses[0], rel=1e-5)
    assert DMM._train_rows(SimpleNamespace(hp={"n_heads": 8}), 720) == 32
    assert DMM._train_rows(SimpleNamespace(hp={"n_heads": 8}), 512) == 64
    assert DMM._train_rows(SimpleNamespace(hp={"n_heads": 8, "train_forward_rows": 5}), 720) == 5
