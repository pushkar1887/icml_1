"""Timing smoke for the trained controls (plan.md §11 S2, §12.3): one unit = one dataset, one mask, a list of controls.

Windows are built by the functions of ``scripts/train_control.py`` (recorded values only, no truth in training).
Phases per control: ``fit`` (width L + H), ``causal`` and, for imputers, ``fit_retro`` + ``retro``. The second fit is
needed because an imputer has a fixed number of steps: the one fitted with H refuses windows of width
L + H + retro_after (``base.ImputerControl._run``), so the retrospective track is its own model, as
``train_control.py --retro-only``. Inference windows come from the validation split and its mask; ``n`` is the number
actually available (<= n_infer). Payload ``masks_from`` (a test mask path) replaces ``mask`` / ``val_mask``: both splits' masks
are generated from its json (``mnarfm.train_masks``, stream ``mask_seed``), realised rates in ``train_mask_m`` /
``val_mask_m``. ``patience`` (default ``epochs``: no early stopping) sets the controls' early stopping. Payload ``batch_size`` sets the training batch size and ``predict_batch_size`` the
inference one (default: ``batch_size``, else each control's own). Nothing is kept: weights go to a temporary directory.
Fit rows carry ``best_epoch``, ``best_val_loss`` and the per-epoch ``history`` (json); inference rows carry ``wql``:
the quantiles scored against the truth of the same validation windows (causal: every finite target point; retro:
the points the mask hid), for training-seed and patience comparisons (R027, G2 decision 9). Scoring only: the
controls never receive the truth.
"""

from __future__ import annotations

import functools
import gc
import importlib.util
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .. import controls, io
from ..windows import sample_windows, split_bounds

ROOT = Path(__file__).resolve().parents[3]
TAUS = [round(0.1 * i, 1) for i in range(1, 10)]
COLUMNS = ["run_id", "config_id", "control", "phase", "n", "seconds", "seconds_per_1000", "epochs_run",
           "seconds_per_epoch", "peak_mem_mb", "finite_share", "status", "device", "train_mask_m", "val_mask_m",
           "best_epoch", "best_val_loss", "history", "wql"]


def scaled_pinball(q: np.ndarray, y: np.ndarray, levels, keep: np.ndarray) -> float:
    """WQL-style score of quantiles ``q`` (N, T, K) against the truth ``y`` (N, T) on the points ``keep``: twice the mean
    pinball loss over points and levels divided by the mean |y| (a point-only control has one level, 0.5)."""
    keep = keep & np.isfinite(y) & np.isfinite(q).all(axis=-1)
    if not keep.any():
        return float("nan")
    tau = np.asarray(levels, float)
    d = y[keep][:, None] - q[keep]
    loss = np.maximum(tau * d, (tau - 1.0) * d).mean()
    return float(2.0 * loss / max(np.abs(y[keep]).mean(), 1e-12))


@functools.lru_cache(maxsize=1)
def _train_script():
    spec = importlib.util.spec_from_file_location("mnarfm_train_control", ROOT / "scripts" / "train_control.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cuda(device: str):
    """torch if peak memory can be measured on ``device``, else None."""
    if not str(device).startswith("cuda"):
        return None
    try:
        import torch
    except ImportError:
        return None
    return torch if torch.cuda.is_available() else None


def _measure(fn, device: str):
    """(result, wall seconds, peak GPU MB or NaN)."""
    torch = _cuda(device)
    mem_ok = False
    if torch:
        # R026 attempt 2: reset_peak_memory_stats raises "Invalid device argument" before the caching allocator of
        # the device exists, i.e. before the first CUDA allocation; initialise it, and never let a memory read fail
        torch.cuda.init()
        torch.zeros(1, device=device)
        try:
            torch.cuda.reset_peak_memory_stats(device)
            mem_ok = True
        except RuntimeError:
            pass
    t0 = time.perf_counter()
    out = fn()
    if torch:
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - t0
    mem = np.nan
    if mem_ok:
        try:
            mem = torch.cuda.max_memory_allocated(device) / 2**20
        except RuntimeError:
            pass
    return out, seconds, mem


def control_timing_task(unit: dict, device: str) -> pd.DataFrame:
    p = unit["payload"]
    tc = _train_script()
    from ..data import ensure, ensure_mask  # release assets (large sets, masks): fetched and hash-checked

    ensure(p["dataset"])
    masks_from = p.get("masks_from")  # only its json is read: nothing to fetch
    if not masks_from:
        for m in {p["mask"], p.get("val_mask") or p["mask"]}:
            ensure_mask(m)
    data = Path(p["dataset"])
    ys = io.load_series(data)
    meta_path = data.with_suffix(".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    L, H = int(p["L"]), int(p["H"])
    R = int(p.get("retro_after", H))
    seed, wseed = int(p.get("seed", 0)), int(p.get("window_seed", 0))
    epochs, n_infer, bs = int(p["epochs"]), int(p["n_infer"]), p.get("batch_size")
    pbs = p.get("predict_batch_size", bs)  # inference batch; defaults to the training batch
    patience = int(p.get("patience", epochs))
    taus = [float(t) for t in p.get("taus", TAUS)]

    splits, recs, ents, families = {}, {}, {}, []
    for part, role in (("train", "calibration"), ("val", "val")):
        spec = p[f"{part}_split"]
        sp = tc.resolve_split(spec, meta_path, p.get("source")) if isinstance(spec, str) else list(spec)
        splits[part] = sp
        ents[part] = tc._partition(meta, ys, sp, role, None, None, p.get("source"))
        if not masks_from:
            mask = p["mask"] if part == "train" else p.get("val_mask") or p["mask"]
            recs[part], family = tc._mask(mask, data, ys, sp, ents[part])
            families.append(family)
    realised = {"train": np.nan, "val": np.nan}
    if masks_from:
        recs, diags, _ = tc.generated_masks(masks_from, data, ys, splits, ents, int(p.get("mask_seed", 0)))
        realised = {part: d["realised_m"] for part, d in diags.items()}
    elif families[0] != families[1]:
        raise ValueError("training and validation need the same mask family")
    for e in set(ents["train"]) & set(ents["val"]):
        if split_bounds(splits["train"], len(ys[e]))[1] > split_bounds(splits["val"], len(ys[e]))[0]:
            raise ValueError("training and validation must be chronological and non-overlapping")

    def windows(part, n, ws, hi_off, truth=False):
        wins = sample_windows(ys, L, hi_off, splits[part], H, n, ws, min_target_obs=1.0, entities=ents[part])
        if not wins:
            raise ValueError(f"no window in the {part} split (L={L}, width after origin {hi_off})")
        if not any((np.isfinite(ys[w.entity][w.origin - L:w.origin])
                    & ~recs[part][w.entity][w.origin - L:w.origin]).any() for w in wins):
            raise ValueError(f"no induced missingness in the sampled {part} contexts")
        masked = tc.cut_windows(ys, recs[part], wins, hi_off, None)
        if not truth:
            return masked
        # the same windows unmasked: scoring only (the controls never see it; R027 decision 9 check)
        return masked, tc.cut_windows(ys, [np.ones(len(y), bool) for y in ys], wins, hi_off, None)

    rows = []

    def add(name, phase, n, seconds=np.nan, mem=np.nan, epochs_run=np.nan, finite=np.nan, status="ok", log=None,
            wql=np.nan):
        log = log or {}
        rows.append({"run_id": unit["run_id"], "config_id": unit["config_id"], "control": name, "phase": phase,
                     "n": int(n), "seconds": float(seconds),
                     "seconds_per_1000": float(seconds) / n * 1000 if n else np.nan,
                     "epochs_run": float(epochs_run), "seconds_per_epoch": float(seconds) / max(epochs_run, 1)
                     if np.isfinite(epochs_run) else np.nan, "peak_mem_mb": float(mem),
                     "finite_share": float(finite), "status": status, "device": device,
                     "train_mask_m": realised["train"], "val_mask_m": realised["val"],
                     "best_epoch": float(log.get("best_epoch", np.nan)), "best_val_loss": float(log.get("best_val_loss", np.nan)),
                     "history": json.dumps([{k: h[k] for k in ("epoch", "train_loss", "val_loss") if k in h}
                                            for h in log.get("history", [])]) if log else "",
                     "wql": float(wql)})

    def fit(name, hi_off, horizon):
        tr = windows("train", int(p["n_train"]), wseed, hi_off)
        va = windows("val", int(p["n_val"]), wseed + 1, hi_off)
        hp = {"epochs": epochs, "patience": patience}
        if bs:
            hp["batch_size"] = int(bs)
        ctrl = controls.get_control(name, device=device, **hp)
        if str(device).startswith("cuda") and ctrl.device.type != "cuda":
            raise RuntimeError("requested GPU unavailable, refusing silent CPU training")
        log, seconds, mem = _measure(lambda: ctrl.fit(tr, va, seed=seed, L=L, H=horizon), device)
        with tempfile.TemporaryDirectory() as tmp:
            ctrl.save(tmp)
        return ctrl, (len(tr), seconds, mem, log.get("epochs_run", epochs), log)

    for name in p["controls"]:
        phase, n, ctrl = "fit", 0, None
        try:
            ctrl, (n, seconds, mem, ran, log) = fit(name, H, H)
            add(name, phase, n, seconds, mem, ran, log=log)
            levels = [0.5] if ctrl.point_only else taus

            phase, n = "causal", 0
            xw, yw = windows("val", n_infer, wseed + 2, H, truth=True)
            x = xw[:, :L]
            n = len(x)
            q, seconds, mem = _measure(lambda: ctrl.predict_quantiles(x, H, levels, batch_size=pbs), device)
            add(name, phase, n, seconds, mem, finite=np.isfinite(q).mean(),
                wql=scaled_pinball(np.asarray(q, float), yw[:, L:], levels, np.ones(yw[:, L:].shape, bool)))

            if name in controls.IMPUTERS:
                ctrl = q = None
                phase, n = "fit_retro", 0
                ctrl, (n, seconds, mem, ran, log) = fit(name, H + R, None)
                add(name, phase, n, seconds, mem, ran, log=log)

                phase, n = "retro", 0
                w, yw = windows("val", n_infer, wseed + 2, H + R, truth=True)
                n = len(w)
                q, seconds, mem = _measure(lambda: ctrl.impute_quantiles(w, levels, batch_size=pbs), device)
                add(name, phase, n, seconds, mem, finite=np.isfinite(q).mean(),  # scored where the mask hid a value
                    wql=scaled_pinball(np.asarray(q, float), yw, levels, np.isnan(w) & np.isfinite(yw)))
        except Exception as exc:  # noqa: BLE001 - one failed row, the next control still runs
            add(name, phase, n, status=f"failed: {type(exc).__name__}: {str(exc)[:300]}")
        ctrl = q = None
        gc.collect()
        torch = _cuda(device)
        if torch:
            torch.cuda.empty_cache()
    return pd.DataFrame(rows, columns=COLUMNS)
