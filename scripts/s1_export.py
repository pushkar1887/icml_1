"""Export S1's TSFM targets (plan.md §11 S1 row: "process references first (CPU), TSFMs second").

    python scripts/s1_export.py [--quick]

What it does, in order:

1. Re-simulates each group (φ, innovation law) exactly as ``s1_d0.py ar1`` did in R020 (same seed, same 400-series
   draw) and keeps the first 40 series, so the TSFMs see series of that simulation.
2. Makes every mask cell on the full draw (same seed, so the masks are R020's) and keeps the same 40 rows.
3. Writes the dataset ``data/processed/v2/d00_s1.parquet`` (+ json) and one mask file per cell
   ``data/masks/v2/d00_s1/<cell>.parquet`` (+ json). Values are stored as float32, as every dataset is.
4. Picks up to 1,000 T-now onsets per cell and group, reloads the *stored* series and masks (what the TSFMs will read)
   and computes the three references on exactly those targets: ``results/v2/tables/S1/tsfm_targets_reference.parquet``.
5. Writes the shared onsets file and one units file per core TSFM (``units/v2/R021_s1_<model>.json``): one T-now unit
   per cell × group (history ``mnar``); on a subset of cells H4d's four histories (``full``, ``m0``, ``m0b``, ``mnar``).
   Sundial (100 flow samples per window, ≈ 20 windows/s on 2×T4) gets the first 400 onsets of each slice.

Groups: Gaussian φ ∈ {0, 0.3, 0.9, 0.98} (H4c primary) and φ = 0.9 with t₃ and GPD innovations (sensitivity).
Cells: M2a up / down / polar × b ∈ {0, 0.5, 1, 1.5, 3, ∞} × m ∈ {10, 30}%, logistic.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s1_d0  # noqa: E402  (same seeds and sizes as the R020 run)

from mnarfm import io, masks  # noqa: E402
from mnarfm.s1 import references as ref  # noqa: E402
from mnarfm.s1 import selection as sel  # noqa: E402
from mnarfm.s1.ar1 import AR1, Grid  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GROUPS = [(0.0, "gauss"), (0.3, "gauss"), (0.9, "gauss"), (0.98, "gauss"), (0.9, "t3"), (0.9, "gpd")]
MODELS = ["chronos2", "tirex", "timesfm2.5", "moirai2", "sundial", "t0"]
DATASET = "data/processed/v2/d00_s1.parquet"
MASK_DIR = "data/masks/v2/d00_s1"
ONSETS = "units/v2/R021_s1_onsets.json"
H4D_GROUPS = {(0.3, "gauss"), (0.9, "gauss"), (0.98, "gauss")}  # H4d's four histories here, b ∈ {1, ∞}, m = 30%


def cells() -> list[sel.Cell]:
    return [sel.Cell(d, b, m) for m in (0.1, 0.3) for d in ("up", "down", "polar") for b in sel.B_SWEEP]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small sizes, written under --root (for tests)")
    ap.add_argument("--root", default=str(ROOT))
    a = ap.parse_args(argv)
    sz = s1_d0.SIZES["quick" if a.quick else "full"]
    keep, cap, cap_sundial = (8, 100, 40) if a.quick else (40, 1000, 400)
    root = Path(a.root)
    L, H, SEED = s1_d0.L, s1_d0.H, s1_d0.SEED

    # 1–2. series and masks, as in R020
    ys, group_of, recs, params = [], [], {}, {}
    for gi, (phi, law) in enumerate(GROUPS):
        proc = AR1(phi, law)
        y = proc.simulate(sz["S"], sz["T"], masks.rng_for(SEED, "s1-series", phi, law))
        ys += list(y[:keep])
        group_of += [gi] * keep
        for cell in cells():
            rec, prm = sel.make_mask(y, cell, (SEED, "s1-mask", phi, law, cell.m))
            recs.setdefault(cell.tag, []).extend(rec[:keep])
            params.setdefault(cell.tag, []).append({"phi": phi, "law": law, **{k: float(v) for k, v in prm.items()
                                                                                 if isinstance(v, (int, float))}})
    # 3. dataset and masks
    groups_meta = [{"phi": phi, "law": law, "entities": [gi * keep, (gi + 1) * keep]} for gi, (phi, law) in enumerate(GROUPS)]
    io.save_series(ys, root / DATASET, {"name": "d00_s1", "freq": "1", "source": "synthetic (scripts/s1_export.py)",
                                        "licence": "ours", "groups": groups_meta, "seed": SEED,
                                        "note": f"first {keep} series of each R020 group (s1_d0.py ar1, same seed)"})
    for cell in cells():
        mks = [masks.Mask(r, np.ones(r.size, bool), f"M2a-{cell.direction}", cell.m, {}) for r in recs[cell.tag]]
        io.save_mask(mks, ys, root / MASK_DIR / f"{cell.tag}.parquet",
                     {"mechanism": "M2a", "direction": cell.direction, "b": "inf" if np.isinf(cell.b) else cell.b,
                      "m": cell.m, "link": cell.link, "calib": "known statistics (mean 0, sd 1), intercept pooled",
                      "dataset": DATASET, "s1_groups": params[cell.tag]})
    # 4. onsets and the references on the stored values
    ys32 = io.load_series(root / DATASET)
    onsets, ref_rows, slices = {}, [], []
    for cell in cells():
        mpath = f"{MASK_DIR}/{cell.tag}.parquet"
        rec_all = io.load_mask(root / mpath, ys32)
        lst = []
        for gi, (phi, law) in enumerate(GROUPS):
            lo_e = gi * keep
            Y = np.stack(ys32[lo_e : lo_e + keep])
            R = np.stack(rec_all[lo_e : lo_e + keep])
            proc = AR1(phi, law)
            prm = next(p for p in params[cell.tag] if p["phi"] == phi and p["law"] == law)
            grid = s1_d0.cell_grid(Grid(proc), cell, prm)  # b = ∞: fine grid with the thresholds on cell edges
            D = sel.p_missing_cells(grid, cell, prm)
            tg = ref.tnow_targets(R, L, H, cap=cap, rng=masks.rng_for(SEED, "s1-tsfm-onsets", phi, law, cell.tag))
            tg, _ = ref.safe_onsets(tg, Y, grid, H)  # the references must be exact on every exported target
            start = len(lst)
            lst += [[int(lo_e + e), int(o), int(h)] for e, o, h in zip(tg.e, tg.o, tg.h)]
            slices.append((cell, gi, mpath, start, len(lst)))
            fh = ref.full_history(Y, tg.te, tg.t, grid, ref.InnovationCRPS(proc.innov))
            gr = ref.gap_references(Y, tg, grid, D)
            ref_rows.append(pd.DataFrame({
                "mask": cell.tag, "group": gi, "phi": phi, "law": law, "entity": (lo_e + tg.te).astype(np.int32),
                "onset": tg.o[tg.onset].astype(np.int32), "step": tg.k.astype(np.int16), "y": Y[tg.te, tg.t],
                **{f"{p}_{q}": src[q].astype(np.float32) for p, src in (("fh", fh), ("gb", gr["gb"]), ("or", gr["or"]))
                   for q in ("err", "err50", "crps", "qcrps", "above90", "below10")}}))
        onsets[mpath] = lst
        print(f"  {cell.tag:30s} onsets {len(lst):6d}", flush=True)
    out_tab = root / "results/v2/tables/S1/tsfm_targets_reference.parquet"
    out_tab.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(ref_rows, ignore_index=True).to_parquet(out_tab, index=False, compression="zstd")
    # 5. onsets file and units
    (root / ONSETS).parent.mkdir(parents=True, exist_ok=True)
    (root / ONSETS).write_text(json.dumps(onsets))  # keyed by mask path, as tasks.resolve_items reads it
    taus = [round(0.1 * i, 1) for i in range(1, 10)]
    for model in MODELS:
        units = []
        for cell, gi, mpath, lo, hi in slices:
            phi, law = GROUPS[gi]
            h4d = (phi, law) in H4D_GROUPS and cell.m == 0.3 and cell.b in (1.0, float("inf"))
            top = min(hi, lo + cap_sundial) if model == "sundial" else hi
            units.append({"run_id": "R021_s1", "config_id": f"s1|{cell.tag}|g{gi}|{model}", "shard_id": 0,
                          "cost": int(top - lo) * (4 if h4d else 1),
                          "payload": {"model": model, "task": "tnow", "dataset": DATASET, "mask": mpath, "L": L, "H": H,
                                      "taus": taus, "seed_key": "V2-S1", "arms": ["full", "m0", "m0b", "mnar"] if h4d else ["mnar"],
                                      "onsets": {"ref": ONSETS, "key": mpath, "lo": lo, "hi": top}}})
        (root / f"units/v2/R021_s1_{model}.json").write_text(json.dumps(units))
        print(f"{model}: {len(units)} units, {sum(u['cost'] for u in units)} forecast windows", flush=True)


if __name__ == "__main__":
    main()
