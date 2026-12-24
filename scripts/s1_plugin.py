"""R022: the plug-in gap-blind reference (iv) on every R021 target (plan.md §20 R022).

    python scripts/s1_plugin.py

For each mask cell and series group it rebuilds the exported targets from
``results/v2/tables/S1/tsfm_targets_reference.parquet`` (same onsets, same order), reloads the stored float32 series
and masks (what the TSFMs read), and runs ``references.plugin_gap_blind``: the gap-blind predictor with the mean and
sd taken from the recorded values of the TSFM's own context [o − L, o). Output, one row per target, keyed like the
reference table: ``results/v2/tables/S1/tsfm_targets_plugin.parquet`` (columns ``pi_*``).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s1_d0  # noqa: E402
import s1_export  # noqa: E402

from mnarfm import io  # noqa: E402
from mnarfm.s1 import references as ref  # noqa: E402
from mnarfm.s1.ar1 import AR1, Grid  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "results/v2/tables/S1/tsfm_targets_reference.parquet"
OUT = ROOT / "results/v2/tables/S1/tsfm_targets_plugin.parquet"


def main() -> None:
    L, H = s1_d0.L, s1_d0.H
    table = pd.read_parquet(REF, columns=["mask", "group", "phi", "law", "entity", "onset", "step", "y"])
    Y = np.stack(io.load_series(ROOT / s1_export.DATASET))
    grids = {(phi, law): Grid(AR1(phi, law)) for phi, law in s1_export.GROUPS}
    parts, unsafe, disc = [], 0, 0.0
    for tag, by_mask in table.groupby("mask", sort=False):
        R = np.stack(io.load_mask(ROOT / s1_export.MASK_DIR / f"{tag}.parquet", list(Y)))
        for (gi, phi, law), t in by_mask.groupby(["group", "phi", "law"], sort=False):
            first = t.step.to_numpy() == 0
            e, o = t.entity.to_numpy()[first].astype(np.int64), t.onset.to_numpy()[first].astype(np.int64)
            ncap = np.diff(np.append(np.flatnonzero(first), len(t)))
            tg = ref._targets(e, o, ncap, H)  # ncap ≤ H already, so h = ncap rebuilds the same targets
            assert np.array_equal(tg.k, t.step.to_numpy()) and np.allclose(Y[tg.te, tg.t], t.y.to_numpy())
            pi = ref.plugin_gap_blind(Y, R, tg, grids[(phi, law)], L)
            unsafe += pi["unsafe"]
            disc = max(disc, pi["mean_discretisation"])
            parts.append(pd.DataFrame({
                "mask": tag, "entity": t.entity.to_numpy(), "onset": t.onset.to_numpy(), "step": t.step.to_numpy(),
                **{f"pi_{q}": pi[q].astype(np.float32) for q in ("err", "err50", "crps", "qcrps")},
                "pi_above90": pi["above90"], "pi_below10": pi["below10"],
                "pi_mu": pi["mu"][tg.onset].astype(np.float32), "pi_sd": pi["sd"][tg.onset].astype(np.float32)}))
        print(f"  {tag:30s} done", flush=True)
    out = pd.concat(parts, ignore_index=True)
    out.to_parquet(OUT, index=False, compression="zstd")
    print(f"{len(out)} targets, {unsafe} unsafe onsets (NaN), grid-mean discretisation {disc:.1e} -> {OUT.name}")


if __name__ == "__main__":
    main()
