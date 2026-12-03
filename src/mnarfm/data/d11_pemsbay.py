"""D11: PEMS-BAY traffic speed, 5 min, 2017-01-01 to 2017-05-31 (Li et al., ICLR 2018, DCRNN; plan.md §9.1).

Entities: 50 of the 325 sensors, drawn once with a fixed seed (plan.md §9.1). Speed in mph.
Source [verified 2026-12-03]: Hugging Face mirror ``jimmygao3218/PEMSBAY``, file ``PEMS-BAY.h5``
(136 MB). It is DCRNN's pandas HDF store; the shape is checked on the runner (52116 × 325).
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


def build(raw_dir):
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / "PEMS-BAY.h5"
    if not path.exists():
        urllib.request.urlretrieve(URL, path)
    df = pd.read_hdf(path)  # needs PyTables (extra "data")
    if df.shape != SHAPE:
        raise ValueError(f"PEMS-BAY shape {df.shape}, expected {SHAPE}: wrong file")
    pick = np.sort(np.random.default_rng(2017).choice(df.shape[1], N_SENSORS, replace=False))
    sub = df.iloc[:, pick]
    vals = sub.to_numpy(np.float64)
    zero = vals == 0
    vals[zero] = np.nan
    n = len(sub)
    meta = {"name": "d11_pemsbay", "entities": [str(c) for c in sub.columns], "freq": "5min",
            "start": str(sub.index[0]), "end": str(sub.index[-1]),
            "split_index": {"calibration": [0, int(0.7 * n)], "val": [int(0.7 * n), int(0.8 * n)], "test": [int(0.8 * n), n]},
            "zero_as_missing_share": float(zero.mean()), "sensor_seed": 2017, "single_source": False,
            "source": URL, "licence": "Caltrans PeMS public data; DCRNN release; mirror tagged CC-BY-4.0 [to verify]"}
    return [vals[:, j] for j in range(N_SENSORS)], meta
