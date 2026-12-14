"""H13: authorized Caltrans five-minute speed panel for the frozen D11 sensors."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..io import file_sha256

NAME = "d11_fresh"
START = pd.Timestamp("2026-01-01", tz="UTC")
END = pd.Timestamp("2026-12-01", tz="UTC")


def build(raw_dir):
    """Consume an authorized wide export and manifest in data/raw/d11_fresh.

    The timestamp column is ISO 8601 with offsets or UTC. The other columns are
    station IDs and contain speed in mph. The manifest must identify the raw
    source, terms, and units before the data are eligible for the runner.
    """
    raw_dir = Path(raw_dir)
    path = raw_dir / "pemsbay_speed_5min.csv"
    manifest = raw_dir / "source.json"
    if not path.exists() or not manifest.exists():
        raise FileNotFoundError("D11 fresh requires the authorized Caltrans PeMS 5-minute speed export and source.json")
    meta = json.loads(manifest.read_bytes())
    if meta.get("units") != "mph" or not all(meta.get(k) for k in ("source", "licence")):
        raise ValueError("PeMS source.json must identify the source and licence, and declare mph")
    ref = raw_dir.parents[1] / "processed" / "v2" / "d11_pemsbay.json"
    ids = json.loads(ref.read_bytes())["entities"]
    df = pd.read_csv(path)
    if not {"timestamp", *ids} <= set(df):
        raise ValueError("D11 fresh export does not match the frozen sensor IDs")
    timestamps = df.pop("timestamp")
    if not timestamps.str.contains(r"(?:[+-][0-9]{2}:[0-9]{2}|Z)$", regex=True).all():
        raise ValueError("D11 fresh requires explicit timestamp offsets or UTC")
    time = pd.to_datetime(timestamps, format="ISO8601", utc=True)
    if time.duplicated().any() or not time.dt.floor("5min").eq(time).all():
        raise ValueError("D11 fresh timestamps must be unique and on the five-minute grid")
    grid = pd.date_range(START, END, freq="5min", inclusive="left")
    vals = df.set_index(time).reindex(grid)[ids].to_numpy(float, copy=True)
    # The original DCRNN setup treats a reported zero as missing.
    vals[vals == 0] = np.nan
    n = len(grid)
    a, b = int(0.7 * n), int(0.8 * n)
    if not np.isfinite(vals[b:]).any():
        raise ValueError("PeMS export has no observations in the registered fresh test period")
    return [vals[:, j] for j in range(len(ids))], {
        "name": NAME, "entities": ids, "freq": "5min", "start": str(grid[0]), "end": str(grid[-1]),
        "time_zone": "UTC", "units": "mph", "split_index": {"calibration": [0, a], "val": [a, b], "test": [b, n]},
        "single_source": False, "source": meta["source"], "licence": meta["licence"], "reference": "d11_pemsbay",
        "source_file_sha256": file_sha256(path),
    }
