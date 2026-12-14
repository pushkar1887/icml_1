"""H13: GHCNh wind and pressure on the frozen D4 stations (Q18)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import d04_wind as base

NAME = "d04_wind_holdout"
START = pd.Timestamp("2026-01-01")
END = pd.Timestamp("2026-11-30 23:00")
_BUILD = {}


def _hourly(df, prior=None):
    # The 2025 file can supply reports 1–10 min before the first hour of 2026.
    if prior is not None:
        df = pd.concat([prior, df], ignore_index=True)
    reports = base.reduce_reports(df).sort_values("t", kind="stable")
    offset = int((START - base.GRID_START) / pd.Timedelta(minutes=1))
    t = reports["t"].to_numpy() - offset
    h = -(-t // 60)
    dist = 60 * h - t
    n = int((END - START) / pd.Timedelta(hours=1)) + 1
    in_window = (dist <= 10) & (h >= 0) & (h < n)
    outputs = []
    for col in ("wind", "slp"):
        values = reports[col].to_numpy()
        selected = np.flatnonzero(in_window & np.isfinite(values))
        ordered = selected[np.lexsort((selected, dist[selected], h[selected]))]
        first = np.unique(h[ordered], return_index=True)[1]
        winner = ordered[first]
        out = np.full(n, np.nan)
        out[h[winner]] = values[winner]
        outputs.append(out)
    return outputs


def _build(raw_dir, _get):
    raw_dir = Path(raw_dir)
    key = raw_dir.resolve()
    if key in _BUILD and _get is None:
        return _BUILD[key]
    ref = raw_dir.parents[1] / "processed" / "v2" / "d04_wind.json"
    reference = json.loads(ref.read_bytes())
    ids = reference["entities"]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("missing or duplicated frozen D4 station IDs")
    get = _get or base._http_get
    n = int((END - START) / pd.Timedelta(hours=1)) + 1
    wind, pressure = [], []
    for station in ids:
        def fetch(year):
            basename = f"GHCNh_{station}_{year}.parquet"
            return base._fetch(raw_dir, base.YEAR_URL.format(gid=station, year=year), get, f"by-year/{year}/{basename}")

        path = fetch(2026)
        if path is None:
            wind.append(np.full(n, np.nan))
            pressure.append(np.full(n, np.nan))
            continue
        old = fetch(2025)
        prior = None if old is None else pd.read_parquet(
            old, columns=base._COLS, filters=[("DATE", ">=", "2025-12-31T23:50:00")])
        y, x = _hourly(pd.read_parquet(path, columns=base._COLS), prior)
        wind.append(y)
        pressure.append(x)
    if not any(np.isfinite(y).any() for y in wind):
        raise ValueError("no eligible 2026 wind observations for the frozen D4 cohort")
    a, b = int(0.7 * n), int(0.8 * n)
    meta = {"name": NAME, "entities": ids, "freq": "1h", "start": str(START), "end": str(END), "time_zone": "UTC",
            "stamp": reference["stamp"], "units": reference["units"], "split_index": {
                "calibration": [0, a], "val": [a, b], "test": [b, n]},
            "single_source": False, "source": base.YEAR_URL, "licence": reference.get("licence"), "reference": reference["name"],
            "n_without_2026_observations": sum(not np.isfinite(y).any() for y in wind)}
    result = (wind, meta), (pressure, {**meta, "name": NAME + "_shadow", "units": "hPa",
                                      "n_without_2026_observations": sum(not np.isfinite(y).any() for y in pressure)})
    if _get is None:
        _BUILD[key] = result
    return result


def build(raw_dir, _get=None):
    return _build(raw_dir, _get)[0]


def build_shadow(raw_dir, _get=None):
    return _build(raw_dir, _get)[1]
