"""S0 smoke checks for one model family on the visible GPUs (plan.md §11 S0, §12.7; laws L6, L7).

    python scripts/smoke_model.py --units units/v1/R001_S2_probe_chronos2.json --out /kaggle/working/out/smoke

Model, dataset, L, H and taus come from the first unit. Contexts are real windows of that dataset
with 20% of points set to NaN at random (M0), so every model's missing path (§5.5) is exercised.
Deviations are measured in units of the window's own scale s_i (the model's own_loc_scale), so the
thresholds do not depend on the data's units.

Check       Law / claim                                              Predicted (written before running)
shape       interface: (N, H, K), all finite                        holds
noise_floor f(z + 1e-6 N(0,1)) vs f(z) on the standardised varying   ~1e-6 for an fp32 model; ~1e-2 for
            contexts L6 uses: the model's own numerical resolution  a model with bf16 internals (TiRex sLSTM)
            nu. noise_floor_raw: the same on raw x (informational; R014: near-constant D1 baseflow windows gave
            nu_raw = 3.3 for TimesFM, fp32 rounding of the level over a tiny scale, which made 3 nu vacuous)
L6          f(3 + 2z) = 3 + 2 f(z)  (b > 0) on the model's own        max |dev| / (2 s_i) < max(1e-4, 3 nu)
            standardised contexts z = (x - loc_i) / s_i (R014: a raw a = 3 is not the same test on every dataset)
L6_raw      the same on raw x                                        informational: fp32 rounding grows with
                                                                     the level / scale ratio |3 + 2 loc_i| / (2 s_i)
L6_stress   f(100 + 0.5x) = 100 + 0.5 f(x), level >> scale           informational: fp32 rounding of the
                                                                     level, ~1e-7 * 100 / (0.5 s) per point
identity    loc_scale = own_loc_scale(x) reproduces f(x) exactly     max |dev| / s_i < max(1e-5, 3 nu)
hook_live   loc_scale with 2x the scale changes f(x)                 max |dev| / s_i > 1e-3 (hook acts)
repeat      the same batch twice on GPU 0                            max |dev| / s_i < 1e-6
batch_order the same windows in reversed order: a window's forecast    max |dev| / s_i < max(1e-5, 3 nu); a model
            must not depend on its batch-mates (Chronos-3's cross-  that attends across the batch moves by ~1e-2
            learning default; TS-ICL's padding by duplication)
cross_gpu   the same batch on GPU 0 and GPU 1 (plan §12.7)           max |dev| / s_i < 1e-5
speed       windows per second at the default batch size              recorded (replaces §12.2 guesses)
horizon_prefix  Moirai 2.0 only: the first 64 steps at H = 96          max |dev| / s_i < max(1e-5, 3 nu) (the
            (recursive decode) equal the forecast at H = 64             first block is one direct pass)
horizon_info    the finite share of steps 64-95 and L6 at H = 96        informational

Why nu: L6 and the identity are exact laws, but a model whose internals round to bf16 (8-bit mantissa)
is a piecewise-constant function of its input, so any fp32-level change can flip a rounding and move
the output by ~1e-2 sigma (R002: TiRex). A deviation within 3 nu is numerical resolution, not a law failure.

Writes smoke.json. Exit code 0 when the model loads (failed checks are data, not crashes); 1 when the
model cannot load or predict at all.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mnarfm import io  # noqa: E402
from mnarfm.models import get_model  # noqa: E402
from mnarfm.runner import count_gpus  # noqa: E402

THRESH = {"L6": 1e-4, "identity": 1e-5, "repeat": 1e-6, "cross_gpu": 1e-5}


def contexts(dataset: str, L: int, n: int, nan_share: float, seed: int = 0) -> np.ndarray:
    ys = io.load_series(dataset)
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        y = ys[rng.integers(len(ys))]
        if y.size < L + 1:
            continue
        o = int(rng.integers(L, y.size))
        x = np.array(y[o - L : o], dtype=np.float64)
        if np.isfinite(x).sum() < L // 2:
            continue
        x[rng.random(L) < nan_share] = np.nan
        out.append(x)
    return np.stack(out)


def panel_contexts(dataset: str, L: int, n: int, n_ch: int, nan_share: float, seed: int = 5):
    """(n, n_ch, L) panels: n_ch random entities over the same steps (None if entities do not share one time axis),
    20% of points NaN at random per channel."""
    ys = io.load_series(dataset)
    if len({len(y) for y in ys}) != 1 or len(ys) < n_ch:
        return None
    rng = np.random.default_rng(seed)
    T = len(ys[0])
    out = []
    while len(out) < n:
        o = int(rng.integers(L, T))
        ch = rng.choice(len(ys), n_ch, replace=False)
        x = np.stack([np.asarray(ys[c][o - L : o], float) for c in ch])
        if not np.isfinite(x).all():
            continue
        x[rng.random(x.shape) < nan_share] = np.nan
        out.append(x)
    return np.stack(out)


def scaled_dev(qa: np.ndarray, qb: np.ndarray, s: np.ndarray) -> float:
    return float(np.max(np.abs(qa - qb) / s[:, None, None]))


def sundial_vs_generate(m, dataset: str, L: int, H: int, taus, n: int = 256, seed: int = 3, n_seeds: int = 5) -> dict:
    """Q14 (R008, R009): is Sundial's under-dispersion ours or the model's? Our wrapper calls forward() with our
    own RevIN; upstream's notebook calls model.generate(..., num_samples). On full contexts (no NaN, so no
    interpolation) with the same CPU seed, both should give the same samples. Predicted: max |dev| / s < 1e-4
    and equal 80% coverage, i.e. the wrapper is faithful and the low coverage is Sundial's own."""
    import torch

    ys = io.load_series(dataset)
    rng = np.random.default_rng(seed)
    xs, tg = [], []
    while len(xs) < n:
        y = ys[rng.integers(len(ys))]
        if y.size < L + H + 1:
            continue
        o = int(rng.integers(L, y.size - H))
        x, t = y[o - L : o], y[o : o + H]
        if np.isfinite(x).all() and np.isfinite(t).all():
            xs.append(x)
            tg.append(t)
    x, t = np.stack(xs), np.stack(tg)
    levels = np.asarray(taus, float)
    lo, hi = list(np.round(levels, 6)).index(0.1), list(np.round(levels, 6)).index(0.9)
    s = m.own_loc_scale(x)[:, 1]

    def cov(q, lead=None):
        inn = (t >= q[..., lo]) & (t <= q[..., hi])
        return float(inn.mean() if lead is None else inn[:, lead].mean())

    # R019 (2026-12-22): the wrapper now gives every window the same base noise (batch independence), so its draws
    # no longer equal generate()'s position-dependent ones; faithfulness is checked on the distribution over seeds.
    # Predicted: mean cov80 and median width agree within 2 seed-sd; ours varies more across seeds (shared noise).
    # 2026-12-23: 5 seeds gave z 2.59 / 2.11 (fail), but with df 4 the z<2 rule false-fails a faithful wrapper 12%
    # of the time (P(|t_4|>2)); rerun at 30 seeds (false-fail ~5%), same rule, predicted cov80 ours 0.367 +- 0.01.
    seed0, rows = m.seed, []
    try:
        for sd in range(n_seeds):
            m.seed = sd
            ours = m.predict_quantiles(x, H, taus, batch_size=n)
            with torch.no_grad(), torch.random.fork_rng(devices=[]):
                torch.manual_seed(sd)
                g = m.model.generate(torch.from_numpy(x.astype(np.float32)).to(m.device), max_new_tokens=H,
                                     num_samples=m.num_samples)
            g = g.double().cpu().numpy().reshape(n, m.num_samples, H)
            up = np.moveaxis(np.quantile(g, levels, axis=1, method="linear"), 0, -1)  # (n, H, K)
            rows.append({"seed": sd, "cov80_ours": cov(ours), "cov80_generate": cov(up),
                         "width80_ours": float(np.median((ours[..., hi] - ours[..., lo]) / s[:, None])),
                         "width80_generate": float(np.median((up[..., hi] - up[..., lo]) / s[:, None]))})
    finally:
        m.seed = seed0
    a = {k: np.array([r[k] for r in rows]) for k in rows[0] if k != "seed"}

    def agree(k1, k2):
        sd = np.sqrt((a[k1].var(ddof=1) + a[k2].var(ddof=1)) / n_seeds)
        return float(abs(a[k1].mean() - a[k2].mean()) / max(sd, 1e-9))

    z_cov, z_w = agree("cov80_ours", "cov80_generate"), agree("width80_ours", "width80_generate")
    return {"n": n, "n_seeds": n_seeds, "per_seed": rows,
            **{f"{k}_mean": float(v.mean()) for k, v in a.items()}, **{f"{k}_sd": float(v.std(ddof=1)) for k, v in a.items()},
            "z_cov80": z_cov, "z_width80": z_w, "pass": bool(z_cov < 2 and z_w < 2)}


def chronos3_parity(m, x: np.ndarray, H: int, taus, q: np.ndarray, s: np.ndarray) -> dict:
    """The wrapper does Chronos-3's symmetric averaging itself (so the oracle hook sees (-loc, s) on the negated
    pass). Against the pipeline's own averaging, same options: predicted max |dev| / s < 1e-5 (fp32 order)."""
    from mnarfm.models.base import select_levels

    preds = m.pipe.predict(x.astype(np.float32)[:, None, :], prediction_length=H, batch_size=len(x),
                           symmetric_averaging=True, **m.options)
    up = select_levels(np.stack([p[0].float().cpu().numpy().T for p in preds]), m.native_levels, taus)
    dev = scaled_dev(q, up, s)
    return {"dev": dev, "threshold": 1e-5, "pass": dev < 1e-5}


def chronos3_l6_ablation(m, x: np.ndarray, H: int, taus, s: np.ndarray, nu: float, n_speed: int = 256) -> dict:
    """R011: L6 failed (dev 0.21) although the network only sees instance-normed values. Which pipeline step breaks
    affine equivariance? Per variant (symmetric averaging, context upsampling on/off): the L6 dev per window
    (max, median, share > 1e-3) and windows/s. Then chronos-3-small with the defaults. Informational."""
    import time as _t

    from mnarfm.models import get_model

    def l6_rows(mm):
        q = mm.predict_quantiles(x, H, taus)
        q2 = mm.predict_quantiles(3.0 + 2.0 * x, H, taus)
        d = np.max(np.abs(q2 - (3.0 + 2.0 * q)) / (2.0 * s[:, None, None]), axis=(1, 2))
        xs = np.concatenate([x] * max(1, n_speed // len(x)))[:n_speed]
        t = _t.perf_counter()
        mm.predict_quantiles(xs, H, taus)
        return {"max": float(d.max()), "median": float(np.median(d)), "share_gt_1e-3": float(np.mean(d > 1e-3)),
                "worst_rows": [int(i) for i in np.argsort(d)[-3:]], "windows_per_s": round(len(xs) / (_t.perf_counter() - t), 1)}

    out = {"nu": nu}
    sym0, up0 = m.symmetric, m.options["context_upsampling"]
    try:
        for sym in (True, False):
            for up in (True, False):
                m.symmetric, m.options["context_upsampling"] = sym, up
                out[f"sym{int(sym)}_up{int(up)}"] = l6_rows(m)
    finally:
        m.symmetric, m.options["context_upsampling"] = sym0, up0
    out["model_level"] = chronos3_model_level_l6(m, x)
    dev = m.pipe.model.device.type + (":0" if m.pipe.model.device.type == "cuda" else "")
    for size in ("tiny", "mini", "small", "large"):  # R011c: every released size, upstream defaults otherwise
        try:
            mm = get_model("chronos3", device=dev, model_id=f"amazon/chronos-3-{size}")
            out[f"{size}_sym1_up1"] = {**l6_rows(mm), "model_level": chronos3_model_level_l6(mm, x)}
            del mm
        except Exception as e:  # noqa: BLE001 - one size failing must not hide the others
            out[f"{size}_sym1_up1"] = {"error": repr(e)[:500]}
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
    return {**out, "pass": None}


def chronos3_model_level_l6(m, x: np.ndarray) -> dict:
    """L6 on the bare network (no pipeline): model(context) for x and 3 + 2x, one forward pass, no averaging or
    upsampling. Records the instance-normed context both times: if the normed inputs agree to fp32 but the
    outputs do not, something other than the normed context carries the values into the network."""
    import torch

    norm = m.pipe.model.instance_norm
    seen = []
    original = norm.forward

    def spy(xx, loc_scale=None, adjust_loc_scale=None, skip=None):
        out = original(xx, loc_scale, adjust_loc_scale, skip)
        if loc_scale is None:
            seen.append(out[0].detach().float().cpu().numpy())
        return out

    norm.forward = spy
    try:
        with torch.no_grad():
            c = torch.as_tensor(x, dtype=torch.float32, device=m.pipe.model.device)
            q1 = m.pipe.model(context=c, num_output_patches=1).quantile_preds.float().cpu().numpy()
            q2 = m.pipe.model(context=3.0 + 2.0 * c, num_output_patches=1).quantile_preds.float().cpu().numpy()
    finally:
        del norm.forward
    s = m.own_loc_scale(x)[:, 1]
    d_out = np.max(np.abs(q2 - (3.0 + 2.0 * q1)) / (2.0 * s[:, None, None]), axis=(1, 2))
    a, b = seen[0], seen[1]
    fin = np.isfinite(a) & np.isfinite(b)
    return {"out_dev_max": float(d_out.max()), "out_dev_median": float(np.median(d_out)),
            "normed_input_dev_max": float(np.max(np.abs(a[fin] - b[fin]))) if fin.any() else None,
            "normed_nan_pattern_equal": bool((np.isnan(a) == np.isnan(b)).all())}


def l6_row(m, aa: float, bb: float, thresh: float | None, xx: np.ndarray, qq: np.ndarray, ss: np.ndarray, H: int,
           taus, n_skipped: int) -> dict:
    """L6, f(aa + bb x) = aa + bb f(x): ``qq`` is f(xx) at horizon H, ``ss`` the windows' scales."""
    q2 = m.predict_quantiles(aa + bb * xx, H, taus)
    dw = np.max(np.abs(q2 - (aa + bb * qq)) / (bb * ss)[:, None, None], axis=(1, 2))
    r = np.abs(aa + bb * m.own_loc_scale(xx)[:, 0]) / (bb * ss)
    w = int(np.argmax(dw))
    return {"a": aa, "b": bb, "dev": float(dw[w]), "dev_median": float(np.median(dw)),
            "worst_level_over_scale": float(r[w]), "max_level_over_scale": float(r.max()),
            "n_windows": int(len(xx)), "n_constant_skipped": n_skipped,
            "threshold": thresh, "pass": None if thresh is None else bool(dw[w] < thresh)}


def horizon_prefix(m, x: np.ndarray, taus, s: np.ndarray, nu: float, prefix_h: int = 96, base_h: int = 64) -> dict:
    """Moirai 2.0 decodes H > 64 recursively: its first ``base_h`` steps must equal the direct forecast at H = base_h."""
    ql = m.predict_quantiles(x, prefix_h, taus)
    qb = m.predict_quantiles(x, base_h, taus)
    dev = scaled_dev(ql[:, :base_h], qb, s)
    thr = max(1e-5, 3 * nu)
    return {"H": prefix_h, "base_H": base_h, "dev": dev, "threshold": thr, "pass": bool(dev <= thr)}


def horizon_info(m, x: np.ndarray, z: np.ndarray, sz: np.ndarray, taus, n_skipped: int, prefix_h: int = 96,
                 base_h: int = 64) -> dict:
    """Information only: the finite share of the recursive steps [base_h, prefix_h) and L6 at H = prefix_h."""
    ql = m.predict_quantiles(x, prefix_h, taus)
    qz = m.predict_quantiles(z, prefix_h, taus)
    return {"H": prefix_h, "finite_share_tail": float(np.isfinite(ql[:, base_h:]).mean()),
            "L6": l6_row(m, 3.0, 2.0, None, z, qz, sz, prefix_h, taus, n_skipped), "pass": None}


def gpu_names() -> list[str]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout
        return [line.strip() for line in out.splitlines() if line.strip()]
    except (OSError, subprocess.SubprocessError):
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--n-speed", type=int, default=512)
    ap.add_argument("--prefix-h", type=int, default=96, help="long horizon of Moirai 2.0's horizon_prefix check")
    a = ap.parse_args()
    os.chdir(ROOT)
    u = json.loads(Path(a.units).read_text())[0]["payload"]
    from mnarfm.data import ensure

    ensure(u["dataset"])
    name, L, H, taus = u["model"], u["L"], u["H"], u["taus"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n_gpu = count_gpus()
    rep = {"model": name, "dataset": u["dataset"], "L": L, "H": H, "taus": taus, "n_windows": a.n,
           "gpus": gpu_names(), "n_gpus": n_gpu, "python": platform.python_version(), "checks": {}}

    def save():
        (out / "smoke.json").write_text(json.dumps(rep, indent=1, default=str))

    dev0 = "cuda:0" if n_gpu else "cpu"
    try:
        import torch

        rep["torch"], rep["cuda"] = torch.__version__, torch.version.cuda
    except ImportError:
        pass
    try:
        t0 = time.time()
        m = get_model(name, device=dev0)
        rep["load_seconds"] = round(time.time() - t0, 1)
        rep["describe"] = m.describe()
        x = contexts(u["dataset"], L, a.n, nan_share=0.2)
        s = m.own_loc_scale(x)[:, 1]
        q = m.predict_quantiles(x, H, taus)
    except Exception:  # noqa: BLE001 - recorded, then a hard failure
        rep["fatal"] = traceback.format_exc()
        save()
        print(rep["fatal"], flush=True)
        sys.exit(1)

    c = rep["checks"]
    c["shape"] = {"shape": list(q.shape), "finite": bool(np.isfinite(q).all()),
                  "crossing_share": float(np.mean(np.diff(q, axis=-1) < 0)),
                  "pass": q.shape == (a.n, H, len(taus)) and bool(np.isfinite(q).all())}

    # Windows constant at fp32 resolution (scale <= 1e-6 x level) are outside every scale-relative law: their
    # deviations measure fp32 rounding of the level over a scale near 0 (R014 D1). They are skipped and counted.
    varying = np.nanstd(x, axis=1) > 1e-6 * np.maximum(1.0, np.abs(np.nanmean(x, axis=1)))
    xv, qv, sv = x[varying], q[varying], s[varying]
    lsv = m.own_loc_scale(xv)
    z = (xv - lsv[:, :1]) / lsv[:, 1:]
    qz = m.predict_quantiles(z, H, taus)
    sz = m.own_loc_scale(z)[:, 1]

    def noise_floor():
        zp = z + (1e-6 * sz[:, None]) * np.random.default_rng(7).standard_normal(z.shape)
        nu = scaled_dev(m.predict_quantiles(zp, H, taus), qz, sz)
        return {"nu": nu, "bf16_like": nu > 1e-4, "n_windows": int(len(z)),
                "n_constant_skipped": int((~varying).sum()), "pass": True}

    def noise_floor_raw():
        xp = xv + (1e-6 * sv[:, None]) * np.random.default_rng(7).standard_normal(xv.shape)
        d = np.max(np.abs(m.predict_quantiles(xp, H, taus) - qv) / sv[:, None, None], axis=(1, 2))
        r = np.abs(lsv[:, 0]) / sv
        return {"nu_raw": float(d.max()), "nu_raw_median": float(np.median(d)),
                "worst_level_over_scale": float(r[int(np.argmax(d))]), "pass": None}

    def check(key, fn):
        try:
            c[key] = fn()
        except Exception:  # noqa: BLE001
            c[key] = {"pass": False, "error": traceback.format_exc()}
        save()

    check("noise_floor", noise_floor)
    check("noise_floor_raw", noise_floor_raw)
    nu = c["noise_floor"].get("nu", 0.0)

    # L6 is a law of the model, so it is tested on contexts in the model's own standardisation (loc 0, scale 1),
    # where a = 3, b = 2 mean the same thing on every dataset. On raw contexts a fixed a = 3 is a shift of up to
    # 3 / s_i scales: R014's canary on D1 (m3/s, s_i down to ~1e-2) broke L6 at 1.5e-3 by fp32 rounding of that
    # level alone (L6_stress 0.03). L6_raw and L6_stress stay informational and record the worst window's
    # level / scale ratio |a + b loc_i| / (b s_i), the quantity that fp32 rounding grows with. Constant contexts
    # (s_i = 0, the model's eps branch) are outside the law and only counted.
    def l6(aa, bb, thresh, xx, qq, ss):
        return l6_row(m, aa, bb, thresh, xx, qq, ss, H, taus, int((~varying).sum()))

    def l6_std():
        return l6(3.0, 2.0, max(THRESH["L6"], 3 * nu), z, qz, sz)

    check("L6", l6_std)
    check("L6_raw", lambda: l6(3.0, 2.0, None, xv, qv, sv))
    check("L6_stress", lambda: l6(100.0, 0.5, None, xv, qv, sv))
    if m.supports_loc_scale:
        ls = m.own_loc_scale(x)

        def identity():
            d = scaled_dev(m.predict_quantiles(x, H, taus, loc_scale=ls), q, s)
            thr = max(THRESH["identity"], 3 * nu)
            return {"dev": d, "threshold": thr, "pass": d < thr}

        def hook_live():
            ls2 = ls.copy()
            ls2[:, 1] *= 2
            d = scaled_dev(m.predict_quantiles(x, H, taus, loc_scale=ls2), q, s)
            return {"dev": d, "threshold_min": 1e-3, "pass": d > 1e-3}

        check("identity", identity)
        check("hook_live", hook_live)

    def repeat():
        d = scaled_dev(m.predict_quantiles(x, H, taus), q, s)
        return {"dev": d, "threshold": THRESH["repeat"], "pass": d < THRESH["repeat"]}

    check("repeat", repeat)

    def batch_order():
        d = scaled_dev(m.predict_quantiles(x[::-1].copy(), H, taus)[::-1], q, s)
        thr = max(1e-5, 3 * nu)
        return {"dev": d, "threshold": thr, "pass": d < thr}

    check("batch_order", batch_order)
    if n_gpu >= 2:
        def cross_gpu():
            m1 = get_model(name, device="cuda:1")
            d = scaled_dev(m1.predict_quantiles(x, H, taus), q, s)
            del m1
            return {"dev": d, "threshold": THRESH["cross_gpu"], "pass": d < THRESH["cross_gpu"]}

        check("cross_gpu", cross_gpu)
    else:
        c["cross_gpu"] = {"pass": None, "note": f"{n_gpu} GPU(s) visible"}

    def speed():
        xs = contexts(u["dataset"], L, a.n_speed, nan_share=0.2, seed=1)
        t = time.perf_counter()
        m.predict_quantiles(xs, H, taus)
        dt = max(time.perf_counter() - t, 1e-9)
        return {"windows": a.n_speed, "seconds": round(dt, 3), "windows_per_s": round(a.n_speed / dt, 1), "pass": True}

    check("speed", speed)
    # MC / MV input paths (plan.md §2.3, V2 S0): checked on real weights for the models that declare them.
    # Predicted (written before running): mc_differs True (the covariates reach the network); mc_batch_order and
    # mv_batch_order within max(1e-5, 3 nu) (one group per window); mv_ci_equals_u exact (it *is* the U path);
    # mv_c1_equals_u within max(1e-5, 3 nu) (a one-channel joint panel is the univariate forecast).
    if m.supports_covariates or m.supports_multivariate:
        P = panel_contexts(u["dataset"], L, min(a.n, 32), n_ch=4, nan_share=0.2)
        if P is None:
            c["mcmv"] = {"pass": None, "note": "dataset entities do not share one time axis"}
        else:
            tgt, cov = P[:, 0], P[:, 1:]
            st = m.own_loc_scale(tgt)[:, 1]
            q_u = m.predict_quantiles(tgt, H, taus)
            thr = max(1e-5, 3 * nu)
            if m.supports_covariates:
                def mc():
                    q_mc = m.predict_quantiles(tgt, H, taus, covariates=cov)
                    q_rev = m.predict_quantiles(tgt[::-1].copy(), H, taus, covariates=cov[::-1].copy())[::-1]
                    return {"shape": list(q_mc.shape), "finite": bool(np.isfinite(q_mc).all()),
                            "differs_from_U": scaled_dev(q_mc, q_u, st), "batch_order_dev": scaled_dev(q_rev, q_mc, st),
                            "threshold": thr, "pass": bool(np.isfinite(q_mc).all() and scaled_dev(q_mc, q_u, st) > 1e-6
                                                          and scaled_dev(q_rev, q_mc, st) < thr)}
                check("mc", mc)
            if m.supports_multivariate:
                def mv():
                    q_j = m.predict_quantiles_mv(P, H, taus, joint=True)
                    q_ci = m.predict_quantiles_mv(P, H, taus, joint=False)
                    q_rev = m.predict_quantiles_mv(P[::-1].copy(), H, taus, joint=True)[::-1]
                    q_c1 = m.predict_quantiles_mv(P[:, :1], H, taus, joint=True)[:, 0]
                    sp = np.stack([m.own_loc_scale(P[:, k])[:, 1] for k in range(P.shape[1])], 1)
                    dev = lambda a_, b_: float(np.max(np.abs(a_ - b_) / sp[:, :, None, None]))  # noqa: E731
                    out = {"shape": list(q_j.shape), "finite": bool(np.isfinite(q_j).all()),
                           "joint_vs_ci": dev(q_j, q_ci), "batch_order_dev": dev(q_rev, q_j),
                           "ci_equals_u": scaled_dev(q_ci[:, 0], q_u, st), "c1_equals_u": scaled_dev(q_c1, q_u, st),
                           "threshold": thr}
                    out["pass"] = bool(out["finite"] and out["batch_order_dev"] < thr and out["ci_equals_u"] < thr
                                       and out["c1_equals_u"] < thr)
                    return out
                check("mv", mv)
    if name == "moirai2":
        check("horizon_prefix", lambda: horizon_prefix(m, x, taus, s, nu, a.prefix_h))
        check("horizon_info", lambda: {**horizon_info(m, x, z, sz, taus, int((~varying).sum()), a.prefix_h),
                                       "pass": None})
    if name == "sundial":
        check("upstream_generate", lambda: sundial_vs_generate(m, u["dataset"], L, H, taus, n_seeds=30))
    if name == "chronos3":
        check("pipeline_parity", lambda: chronos3_parity(m, x, H, taus, q, s))
        check("l6_ablation", lambda: chronos3_l6_ablation(m, x, H, taus, s, nu))
    rep["all_pass"] = all(v.get("pass") is not False for k, v in c.items() if k != "horizon_info")
    save()
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "error"} for k, v in c.items()}, indent=1), flush=True)
    print("all_pass", rep["all_pass"], flush=True)


if __name__ == "__main__":
    main()
