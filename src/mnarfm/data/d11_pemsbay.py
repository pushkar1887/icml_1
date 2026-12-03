"""D11: PEMS-BAY traffic speed, 5 min, 2017-01-01 to 2017-06-30 (Li et al., ICLR 2018, DCRNN; plan.md §9.1).

The file ends 2017-06-30 23:55 (52116 steps = 181 days); the DCRNN paper text says May 31.

Entities: 50 of the 325 sensors, drawn once with a fixed seed (plan.md §9.1). Speed in mph.
Source [verified 2026-12-03]: Hugging Face mirror ``jimmygao3218/PEMSBAY``, file ``PEMS-BAY.h5``
(136 MB), DCRNN's pandas HDF store, read with h5py; the shape is checked on the runner (52116 × 325).
Zero speed is DCRNN's missing-reading code (their masked losses ignore 0), so 0 becomes raw NaN.
50 entities ≥ 20, so the entity-cluster bootstrap applies (plan.md §7.3). Detector failures are a
real, partly MNAR missingness source (plan.md §9.1).
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://huggingface.co/datasets/jimmygao3218/PEMSBAY/resolve/main/PEMS-BAY.h5"
N_SENSORS = 50
SHAPE = (52116, 325)


def _read_dcrnn_h5(path) -> pd.DataFrame:
    """DCRNN's file is a pandas "fixed" HDF store written by Python 2-era pandas, whose byte-string
    attributes current pandas cannot parse. The arrays underneath are plain HDF5, so read them with h5py:
    axis0 = columns (sensor ids), axis1 = index (int64 ns timestamps), block0_values = the speeds."""
    import h5py

    with h5py.File(path, "r") as f:
        g = f[list(f.keys())[0]]
        blocks = [k for k in g.keys() if k.startswith("block") and k.endswith("_values")]
        if blocks != ["block0_values"]:
            raise ValueError(f"expected one value block, found {blocks}")
        cols, idx, vals = g["axis0"][:], g["axis1"][:], g["block0_values"][:]
    if vals.shape == (len(cols), len(idx)):
        vals = vals.T
    cols = [c.decode() if isinstance(c, bytes) else str(c) for c in cols]
    return pd.DataFrame(vals, index=pd.to_datetime(idx), columns=cols)


def build(raw_dir):
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / "PEMS-BAY.h5"
    if not path.exists():
        urllib.request.urlretrieve(URL, path)
    df = _read_dcrnn_h5(path)
    if df.shape != SHAPE:
        raise ValueError(f"PEMS-BAY shape {df.shape}, expected {SHAPE}: wrong file")
    pick = np.sort(np.random.default_rng(2017).choice(df.shape[1], N_SENSORS, replace=False))
    sub = df.iloc[:, pick]
    vals = sub.to_numpy(np.float64, copy=True)  # pandas >= 3 (copy-on-write) returns read-only views
    zero = vals == 0
    vals[zero] = np.nan
    n = len(sub)
    meta = {"name": "d11_pemsbay", "entities": [str(c) for c in sub.columns], "freq": "5min",
            "start": str(sub.index[0]), "end": str(sub.index[-1]),
            "split_index": {"calibration": [0, int(0.7 * n)], "val": [int(0.7 * n), int(0.8 * n)], "test": [int(0.8 * n), n]},
            "zero_as_missing_share": float(zero.mean()), "sensor_seed": 2017, "single_source": False,
            "source": URL, "licence": "Caltrans PeMS public data; DCRNN release; mirror tagged CC-BY-4.0 [to verify]"}
    return [vals[:, j] for j in range(N_SENSORS)], meta
