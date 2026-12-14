"""H13: the D9 Jena roof station in 2025 with the same 21 variables."""

import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from ..io import file_sha256

NAME = "d09_weather_2025"
URL = "https://weather.bgc-jena.mpg.de/data/mpi_roof_2025.zip"
START = pd.Timestamp("2025-01-01 00:10")
END = pd.Timestamp("2026-01-01 00:00")
TEST_START = pd.Timestamp("2025-11-01")


def _panel(df, reference):
    cols = reference["entities"]
    if len(cols) != 21 or len(set(cols)) != 21 or not set(cols) <= set(df.columns[1:]):
        raise ValueError("D9 fresh station file does not have the frozen 21-variable panel")
    tcol = df.columns[0]
    time = pd.to_datetime(df[tcol], format="%d.%m.%Y %H:%M:%S")
    df = df.assign(**{tcol: time}).drop_duplicates(tcol).set_index(tcol).sort_index()
    df = df[(df.index >= START) & (df.index <= END)]
    grid = pd.date_range(START, END, freq="10min")
    off_grid = int((~df.index.isin(grid)).sum())
    vals = df.reindex(grid)[cols].to_numpy(np.float64, copy=True)
    vals[vals <= -9990] = np.nan
    n = len(grid)
    a, b = int(0.7 * n), int(grid.searchsorted(TEST_START))
    coverage = np.isfinite(vals[b:]).mean(axis=0)
    if (coverage == 0).any():
        raise ValueError(f"D9 fresh test period lacks observations for {[c for c, share in zip(cols, coverage) if not share]}")
    return [vals[:, j] for j in range(len(cols))], {
        "name": NAME, "entities": cols, "freq": "10min", "start": str(START), "end": str(END),
        "stamp": "end of averaging interval (local standard time)", "time_zone": "UTC+01:00",
        "split_index": {"calibration": [0, a], "val": [a, b], "test": [b, n]},
        "single_source": True, "source": URL, "licence": "CC BY 4.0 (MPI-BGC Beutenberg station)",
        "raw_nan_share": float(np.isnan(vals).mean()), "off_grid_rows_dropped": off_grid, "reference": reference["name"],
    }


def build(raw_dir):
    raw_dir = Path(raw_dir)
    ref = raw_dir.parents[1] / "processed" / "v2" / "d09_weather.json"
    reference = json.loads(ref.read_bytes())
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / "mpi_roof_2025.zip"
    if not path.exists():
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(URL, part)
        part.replace(path)
    series, meta = _panel(pd.read_csv(path, encoding="latin-1"), reference)
    meta["source_file_sha256"] = file_sha256(path)
    return series, meta
