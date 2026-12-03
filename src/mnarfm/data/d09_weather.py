"""D9: Weather, the MPI-BGC Jena roof station in 2020 (21 variables, 10 min; plan.md §9.1).

The long-horizon "Weather" benchmark (Wu et al., NeurIPS 2021, Autoformer) is this station's 2020
record. Entities are the 21 variables (21 series). Split 70/10/20 in time (plan.md §9.2).
Source [verified 2026-12-03]: https://www.bgc-jena.mpg.de/wetter/data/mpi_roof_2020{a,b}.zip (1.3 MB each).
The station writes -9999 for a failed reading; that becomes raw NaN (real missing, never part of a
mask). Missing timestamps on the regular 10-min grid are raw NaN too.
**[FLAG] single source:** CIs use the block bootstrap and Diebold–Mariano (plan.md §7.3).
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://www.bgc-jena.mpg.de/wetter/data/mpi_roof_2020{half}.zip"


def build(raw_dir):
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for half in ("a", "b"):
        path = raw_dir / f"mpi_roof_2020{half}.zip"
        if not path.exists():
            urllib.request.urlretrieve(URL.format(half=half), path)
        frames.append(pd.read_csv(path, encoding="latin-1"))
    df = pd.concat(frames, ignore_index=True)
    tcol = df.columns[0]
    df[tcol] = pd.to_datetime(df[tcol], format="%d.%m.%Y %H:%M:%S")
    df = df.drop_duplicates(tcol).set_index(tcol).sort_index()
    df = df[(df.index > "2020-01-01") & (df.index <= "2021-01-01")]
    grid = pd.date_range(df.index.min(), df.index.max(), freq="10min")
    n_off_grid = int((~df.index.isin(grid)).sum())
    df = df.reindex(grid)
    cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if len(cols) != 21:
        raise ValueError(f"expected 21 variables, found {len(cols)}: {cols}")
    vals = df[cols].to_numpy(np.float64, copy=True)  # writable under pandas copy-on-write
    sentinel = vals <= -9990
    vals[sentinel] = np.nan
    n = len(df)
    meta = {"name": "d09_weather", "entities": cols, "freq": "10min", "start": str(grid[0]), "end": str(grid[-1]),
            "split_index": {"calibration": [0, int(0.7 * n)], "val": [int(0.7 * n), int(0.8 * n)], "test": [int(0.8 * n), n]},
            "raw_nan_share": float(np.isnan(vals).mean()), "sentinel_share": float(sentinel.mean()),
            "off_grid_rows_dropped": n_off_grid, "single_source": True,
            "source": URL.format(half="{a,b}"), "licence": "MPI-BGC Jena weather data, free use with attribution [to verify]"}
    return [vals[:, j] for j in range(len(cols))], meta
