"""Export S1's D0-VAR TSFM arm (R023; plan.md §20 R023, §2.4 H12).

    python scripts/s1_var_export.py [--quick --root <dir>]

What it does, in order:

1. Re-simulates each ρ group exactly as ``s1_d0.py var`` did in R020 (same seed, 200 pairs) and keeps the first 40
   pairs: target y and its channel x, y_t = 0.9 y_{t−1} + ε_t, x_t = ρ y_t + √(1 − ρ²) η_t.
2. Makes R020's masks on the full draw (same keys): y's M2a mask (the target's outage) and x's own M2a mask (MV), and
   keeps the same 40 rows.
3. Writes the dataset ``data/processed/v2/d00var_s1.parquet`` — entities 0–159 the targets, 160–319 their channels
   (channel of target e = e + 160) — and per cell two mask files: ``<cell>.parquet`` (y masked, x rows untouched) and
   ``<cell>_x.parquet`` (x masked by its own mechanism, y rows untouched).
4. Picks up to 1,000 T-now onsets per cell × ρ with o + H ≤ T (the channel must exist over the whole horizon),
   reloads the stored float32 values and computes the exact reference of every arm on every target:
   ``results/v2/tables/S1/var_targets_reference.parquet``.
5. Writes the onsets file and one units file per model (``units/v2/R023_s1var_<model>.json``), one unit per
   cell × ρ × arm, so a failing arm cannot take the others with it (the runner logs it and goes on).

Arms (what the TSFM sees in its window [o − L, o + H)) and their exact references (``var.kalman_window``):

    U        mnar           y alone                                   φ^j · y_{o−1}
    MCpast   mnar+rec       + x over the context                      the same (x's past adds nothing)
    MCfut    mnar+fut       + x over the context and the gap          the causal Kalman filter (exact here)
    MV       mnar+futown    + x as recorded by its own mask           the RTS smoother (exact)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s1_d0  # noqa: E402  (same seed and sizes as R020)

from mnarfm import io, masks  # noqa: E402
from mnarfm.data.d00_var import pair  # noqa: E402
from mnarfm.s1 import references as ref  # noqa: E402
from mnarfm.s1 import selection as sel  # noqa: E402
from mnarfm.s1 import var as d0var  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PHI = 0.9
MODELS = ["chronos2", "t0", "moirai2"]  # the core TSFMs with a native known-future covariate input
DATASET = "data/processed/v2/d00var_s1.parquet"
MASK_DIR = "data/masks/v2/d00var_s1"
ONSETS = "units/v2/R023_s1var_onsets.json"
ARMS = {"U": "mnar", "MCpast": "mnar+rec", "MCfut": "mnar+fut", "MV": "mnar+futown"}
TAUS = np.round(np.arange(1, 10) / 10, 2)


def cells() -> list[sel.Cell]:
    return [sel.Cell(d, b, 0.3) for d in ("up", "down") for b in (0.0, 1.0, float("inf"))]


def gaussian_scores(mean, sd, y) -> dict:
    """Median error, exact CRPS, 9-quantile CRPS and 10/90 exceedance of N(mean, sd²) at y."""
    q = mean[:, None] + sd[:, None] * norm.ppf(TAUS)[None, :]
    z = (y - mean) / sd
    crps = sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
    return {"err": mean - y, "crps": crps, "qcrps": ref.qcrps(q, y), "above90": y > q[:, 8], "below10": y < q[:, 0]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small sizes, written under --root (for tests)")
    ap.add_argument("--root", default=str(ROOT))
    a = ap.parse_args(argv)
    S, T = (16, 2048) if a.quick else (s1_d0.SIZES["full"]["var_S"], 4096)
    keep, cap = (6, 60) if a.quick else (40, 1000)
    root = Path(a.root)
    L, H, SEED = s1_d0.L, s1_d0.H, s1_d0.SEED
    rhos = d0var.RHOS
    n_t = keep * len(rhos)  # targets are entities 0..n_t-1, their channels n_t..2 n_t-1

    # 1–2. pairs and masks, as in R020
    ys, xs, recy, recx = [], [], {}, {}
    for rho in rhos:
        Y, X = map(np.stack, zip(*[pair(T, PHI, rho, masks.rng_for(SEED, "s1-var", rho, i)) for i in range(S)]))
        ys += list(Y[:keep])
        xs += list(X[:keep])
        for cell in cells():
            ry, _ = sel.make_mask(Y, cell, (SEED, "s1-var-y", rho, cell.m))
            rx, _ = sel.make_mask(X, cell, (SEED, "s1-var-x", rho, cell.m))
            recy.setdefault(cell.tag, []).extend(ry[:keep])
            recx.setdefault(cell.tag, []).extend(rx[:keep])
    series = ys + xs
    groups_meta = [{"rho": rho, "targets": [g * keep, (g + 1) * keep], "channels": [n_t + g * keep, n_t + (g + 1) * keep]}
                   for g, rho in enumerate(rhos)]
    io.save_series(series, root / DATASET, {"name": "d00var_s1", "freq": "1", "phi": PHI, "groups": groups_meta,
                                            "source": "synthetic (scripts/s1_var_export.py)", "licence": "ours",
                                            "seed": SEED, "note": f"first {keep} pairs of each R020 D0-VAR group"})
    full = np.ones(T, bool)
    for cell in cells():
        for suffix, own, other in (("", recy[cell.tag], "y"), ("_x", recx[cell.tag], "x")):
            rec = own + [full] * n_t if suffix == "" else [full] * n_t + own
            mks = [masks.Mask(r, np.ones(T, bool), f"M2a-{cell.direction}", cell.m, {}) for r in rec]
            io.save_mask(mks, series, root / MASK_DIR / f"{cell.tag}{suffix}.parquet",
                         {"mechanism": "M2a", "direction": cell.direction, "b": "inf" if np.isinf(cell.b) else cell.b,
                          "m": cell.m, "link": cell.link, "masked_rows": other, "dataset": DATASET,
                          "calib": "known statistics (mean 0, sd 1), intercept pooled over R020's 200 pairs"})

    # 4. onsets and the exact references on the stored values
    V = np.stack(io.load_series(root / DATASET))
    onsets, parts, slices = {}, [], []
    for cell in cells():
        mpath, xpath = f"{MASK_DIR}/{cell.tag}.parquet", f"{MASK_DIR}/{cell.tag}_x.parquet"
        Ry = np.stack(io.load_mask(root / mpath, list(V)))
        Rx = np.stack(io.load_mask(root / xpath, list(V)))
        lst = []
        for g, rho in enumerate(rhos):
            lo_e = g * keep
            Yg, Xg = V[lo_e : lo_e + keep], V[n_t + lo_e : n_t + lo_e + keep]
            tg = ref.tnow_targets(Ry[lo_e : lo_e + keep], L, H)
            tg = ref.select(tg, tg.o + H <= T, H)
            if tg.e.size > cap:
                pick = np.zeros(tg.e.size, bool)
                pick[masks.rng_for(SEED, "s1-var-tsfm-onsets", rho, cell.tag).choice(tg.e.size, cap, replace=False)] = True
                tg = ref.select(tg, pick, H)
            start = len(lst)
            lst += [[int(lo_e + e), int(o), int(h)] for e, o, h in zip(tg.e, tg.o, tg.h)]
            slices.append((cell, g, mpath, xpath, start, len(lst)))
            win = tg.o[:, None] - L + np.arange(L + H)[None, :]
            Yw, Xw = Yg[tg.e[:, None], win], Xg[tg.e[:, None], win]
            ryw = Ry[lo_e + tg.e[:, None], win] & (np.arange(L + H) < L)[None, :]  # the gap and beyond: unseen
            obs = {"U": None, "MCpast": np.broadcast_to(np.arange(L + H) < L, Yw.shape),
                   "MCfut": np.ones_like(ryw), "MV": Rx[n_t + lo_e + tg.e[:, None], win]}
            yt = Yg[tg.te, tg.t]
            cols = {"mask": cell.tag, "group": g, "rho": rho, "entity": (lo_e + tg.te).astype(np.int32),
                    "onset": tg.o[tg.onset].astype(np.int32), "step": tg.k.astype(np.int16), "y": yt,
                    "fh_U_err": PHI * Yg[tg.te, tg.t - 1] - yt,
                    "fh_MC_err": d0var.full_history_mc(Yg, Xg, PHI, rho, tg.te, tg.t) - yt}
            for arm, ox in obs.items():
                mean, var = d0var.kalman_window(Yw, ryw, None if ox is None else Xw, ox, PHI, rho)
                m_t, v_t = mean[tg.onset, L + tg.k], var[tg.onset, L + tg.k]
                sc = gaussian_scores(m_t, np.sqrt(v_t), yt)
                cols.update({f"r{arm}_{k}": (v.astype(np.float32) if v.dtype != bool else v) for k, v in sc.items()})
            exact_u = PHI ** (tg.k + 1) * Yg[tg.te, tg.o[tg.onset] - 1] - yt
            assert np.abs(cols["rU_err"] - exact_u).max() < 1e-5 and np.abs(cols["rMCpast_err"] - exact_u).max() < 1e-5
            parts.append(pd.DataFrame(cols))
        onsets[mpath] = lst
        print(f"  {cell.tag:28s} onsets {len(lst):6d}", flush=True)
    out_tab = root / "results/v2/tables/S1/var_targets_reference.parquet"
    out_tab.parent.mkdir(parents=True, exist_ok=True)
    table = pd.concat(parts, ignore_index=True)
    table.to_parquet(out_tab, index=False, compression="zstd")
    print(f"reference table: {len(table)} targets", flush=True)

    # 5. onsets and units
    (root / ONSETS).parent.mkdir(parents=True, exist_ok=True)
    (root / ONSETS).write_text(json.dumps(onsets))
    taus = [round(0.1 * i, 1) for i in range(1, 10)]
    of = {str(e): [n_t + e] for e in range(n_t)}
    for model in MODELS:
        units = []
        for cell, g, mpath, xpath, lo, hi in slices:
            for arm, spec in ARMS.items():
                units.append({"run_id": "R023_s1var", "config_id": f"s1var|{cell.tag}|g{g}|{model}|{arm}", "shard_id": 0,
                              "cost": int(hi - lo) * (2 if arm != "U" else 1),
                              "payload": {"model": model, "task": "tnow", "dataset": DATASET, "mask": mpath, "L": L,
                                          "H": H, "taus": taus, "seed_key": "V2-S1", "arms": [spec],
                                          "covariates": {"of": of, "mask": xpath},
                                          "onsets": {"ref": ONSETS, "key": mpath, "lo": lo, "hi": hi}}})
        (root / f"units/v2/R023_s1var_{model}.json").write_text(json.dumps(units))
        print(f"{model}: {len(units)} units, {sum(u['cost'] for u in units)} cost", flush=True)


if __name__ == "__main__":
    main()
