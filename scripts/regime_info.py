"""Informative-regime predictor of H1's sign (plan.md §20 R015 pre-registration).

VR_up = mean |dz| over points in the entity's top 30% (the regime M2a-up hides at m = 30%) / mean |dz| over all
points; VR_down the same for the bottom 30%. z = per-entity standardised value on the scored split, dz = one-step
change, counted only where both points are observed. A regime with VR > 1 carries more of the series' dynamics
than average, so hiding it should hurt forecasts more than hiding the same count at random (H1 > 0).

    python scripts/regime_info.py --config configs/S3_b2.yaml d11_pemsbay d08_ett ...
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mnarfm import io  # noqa: E402
from mnarfm.windows import split_bounds  # noqa: E402


def vr(ys, split, q=0.30, names=None, prefix=None):
    num_up, num_dn, num_all, n_up, n_dn, n_all = 0.0, 0.0, 0.0, 0, 0, 0
    for e, y in enumerate(ys):
        if prefix and names and not names[e].startswith(prefix):
            continue
        s, t = split_bounds(split, len(y))
        x = np.asarray(y[s:t], float)
        ok = np.isfinite(x)
        if ok.sum() < 50:
            continue
        sd = np.nanstd(x)
        if not sd > 0:
            continue
        z = (x - np.nanmean(x)) / sd
        lo, hi = np.nanquantile(z, q), np.nanquantile(z, 1 - q)
        d = np.abs(np.diff(z))
        both = ok[1:] & ok[:-1]
        lvl = z[1:]  # the regime of the point a step lands on
        up, dn = both & (lvl >= hi), both & (lvl <= lo)
        num_up += d[up].sum(); n_up += up.sum()
        num_dn += d[dn].sum(); n_dn += dn.sum()
        num_all += d[both].sum(); n_all += both.sum()
    m_all = num_all / n_all
    return {"VR_up": (num_up / n_up) / m_all, "VR_down": (num_dn / n_dn) / m_all, "n_steps": int(n_all)}


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _m2a_mask(z, direction, m, b, rng):
    """M2a on a standardised series: P(missing) = sigmoid(a + b * s(z)), a by bisection so the mean is m."""
    s = {"up": z, "down": -z}[direction]
    fin = np.isfinite(s)
    lo, hi = -30.0, 30.0
    for _ in range(60):
        a = 0.5 * (lo + hi)
        p = _sigmoid(a + b * s[fin]).mean()
        lo, hi = (a, hi) if p < m else (lo, a)
    p = np.zeros_like(z)
    p[fin] = _sigmoid(a + b * s[fin])
    return rng.random(len(z)) < p  # True = hidden


def _ar_forecast(ctx, H, p):
    """Linear interpolation of the gaps, then AR(p) by least squares on the context, iterated H steps."""
    x = np.asarray(ctx, float)
    ok = np.isfinite(x)
    if ok.sum() < 2 * p + 2:
        return np.full(H, np.nanmean(x))
    idx = np.arange(len(x))
    x = np.interp(idx, idx[ok], x[ok])
    mu = x.mean()
    x = x - mu
    X = np.stack([x[p - k - 1 : len(x) - k - 1] for k in range(p)], 1)
    coef, *_ = np.linalg.lstsq(np.c_[X, np.ones(len(X))], x[p:], rcond=None)
    hist = list(x[-p:][::-1])
    out = []
    for _ in range(H):
        f = float(np.dot(coef[:p], hist[:p]) + coef[p])
        out.append(f)
        hist.insert(0, f)
    return np.array(out) + mu


def cheap_h1(ys, split, L, H, stride, direction, m=0.30, b=1.5, p=24, n_windows=1500, seed=0, names=None,
             prefix=None):
    """H1 with a classical forecaster: MAE(B0-mnar) / MAE(B0-m0) - 1 on the same windows, where B0-m0 hides the
    same count of context points uniformly (L18). Masks: M2a over the scored split, standardised per entity."""
    rng = np.random.default_rng(seed)
    cands = []
    masks = {}
    for e, y in enumerate(ys):
        if prefix and names and not names[e].startswith(prefix):
            continue
        s, t = split_bounds(split, len(y))
        x = np.asarray(y, float)
        seg = x[s:t]
        sd = np.nanstd(seg)
        if not sd > 0:
            continue
        z = np.full(len(x), np.nan)
        z[s:t] = (seg - np.nanmean(seg)) / sd
        hid = np.zeros(len(x), bool)
        hid[s:t] = _m2a_mask(z[s:t], direction, m, b, rng)
        masks[e] = hid
        for o in range(max(s + L, L), t - H + 1, stride):
            if np.isfinite(x[o : o + H]).all():
                cands.append((e, o))
    if len(cands) > n_windows:
        cands = [cands[i] for i in np.sort(rng.choice(len(cands), n_windows, replace=False))]
    err_mnar = err_m0 = 0.0
    for e, o in cands:
        x = np.asarray(ys[e], float)
        ctx, tgt = x[o - L : o].copy(), x[o : o + H]
        elig = np.isfinite(ctx)
        hide = masks[e][o - L : o] & elig
        a = ctx.copy(); a[hide] = np.nan
        k = int(hide.sum())
        r = ctx.copy()
        if k:
            r[rng.choice(np.flatnonzero(elig), size=k, replace=False)] = np.nan
        err_mnar += np.abs(_ar_forecast(a, H, p) - tgt).sum()
        err_m0 += np.abs(_ar_forecast(r, H, p) - tgt).sum()
    return {"H1_cheap": err_mnar / err_m0 - 1.0, "n_windows": len(cands)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--cheap", action="store_true", help="also run the classical-forecaster H1 (CPU, minutes)")
    ap.add_argument("datasets", nargs="+")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    per = lambda k, ds, d=None: (cfg.get(k) or {}).get(ds, (cfg.get(k) or {}).get("default", d)) if isinstance(cfg.get(k), dict) else cfg.get(k, d)  # noqa: E731
    out = {}
    for ds in a.datasets:
        path = Path(cfg.get("data_dir", "data/processed")) / f"{ds}.parquet"
        meta = json.loads(path.with_suffix(".json").read_text())
        split = per("split", ds)
        if isinstance(split, str):
            split = {"index": meta["split_index"][split]}
        prefix = (cfg.get("entity_prefix") or {}).get(ds)
        ys = io.load_series(path)
        out[ds] = vr(ys, split, names=meta.get("entities"), prefix=prefix)
        if a.cheap:
            L, H, st = per("L", ds, 512), per("H", ds, 24), per("stride", ds, 24)
            for d in ("up", "down"):
                out[ds][f"H1_cheap_{d}"] = cheap_h1(ys, split, L, H, st, d, names=meta.get("entities"),
                                                    prefix=prefix)["H1_cheap"]
        print(ds, {k: round(v, 3) if isinstance(v, float) else v for k, v in out[ds].items()}, flush=True)
    return out


if __name__ == "__main__":
    main()
