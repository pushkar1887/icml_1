"""H13: NOAA CO-OPS verified hourly water levels on D3's frozen stations (Q18)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import d03_coops as base

NAME = "d03_coops_holdout"
START = pd.Timestamp("2026-01-01")
END = pd.Timestamp("2026-11-30 23:00")


def _build(raw_dir, product, _get):
    raw_dir = Path(raw_dir)
    ref = raw_dir.parents[1] / "processed" / "v2" / "d03_coops.json"
    reference = json.loads(ref.read_bytes())
    stations = reference["entities"]
    if not stations or len(stations) != len(set(stations)):
        raise ValueError("missing or duplicated frozen D3 station IDs")
    n = int((END - START) / base.HOUR) + 1
    observed = product == "hourly_height"
    extra = {} if observed else {"interval": "h"}
    kind = "data" if observed else "predictions"
    begin, end = f"{START:%Y%m%d}", f"{END:%Y%m%d}"
    series, flags = [], {}

    def get(url):
        if _get is not None:
            return _get(url)
        base._pause()  # Preserve the original CO-OPS request pacing for uncached calls.
        return base._http_json(url)

    for station in stations:
        values = np.full(n, np.nan)
        codes = np.full(n, None, dtype=object)
        url = base.data_url(product, station, begin, end, **extra)
        resp = base._cached(raw_dir, f"{product}/{station}_{begin}_{end}", url, get)
        try:
            rows = base.rows_of(resp, kind)
        except base.NoDatum:
            rows = []
        base.fill_rows(rows, values, codes if observed else None, start=START)
        series.append(values)
        if observed:
            flags[station] = base.code_runs(codes)
    if not any(np.isfinite(y).any() for y in series):
        raise ValueError(f"no eligible 2026 {product} for the frozen D3 cohort")
    a, b = int(0.7 * n), int(0.8 * n)
    return series, {
        "name": NAME if observed else NAME + "_shadow", "entities": stations, "freq": "1h",
        "start": str(START), "end": str(END), "time_zone": "UTC", "stamp": reference["stamp"],
        "units": reference["units"], "split_index": {"calibration": [0, a], "val": [a, b], "test": [b, n]},
        "single_source": False, "bootstrap_cluster": reference.get("bootstrap_cluster"),
        "flag_runs": {"format": "per station: [hour, length, flag]", "by_entity": flags},
        "source": {"api": base.DATA_API, "product": product}, "licence": reference.get("licence"),
        "reference": reference["name"], "n_without_2026_observations": sum(not np.isfinite(y).any() for y in series),
    }


def build(raw_dir, _get=None):
    return _build(raw_dir, "hourly_height", _get)


def build_shadow(raw_dir, _get=None):
    return _build(raw_dir, "predictions", _get)
