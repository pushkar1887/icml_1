"""H13: recent FX series from FRED H.10, an in-domain replicate of D10 Exchange."""

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from ..io import file_sha256

NAME = "d10_fx_fresh"
START = pd.Timestamp("2023-01-02")
END = pd.Timestamp("2026-11-30")
VAL_START = pd.Timestamp("2025-07-01")
TEST_START = pd.Timestamp("2025-11-01")
URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}&cosd={start:%Y-%m-%d}&coed={end:%Y-%m-%d}"
RATES = {
    "AUD": ("DEXUSAL", True),
    "GBP": ("DEXUSUK", True),
    "CAD": ("DEXCAUS", False),
    "CNY": ("DEXCHUS", False),
    "JPY": ("DEXJPUS", False),
    "NZD": ("DEXUSNZ", True),
    "SGD": ("DEXSIUS", False),
    "TWD": ("DEXTAUS", False),
}


def _series(path, code, reciprocal, grid):
    df = pd.read_csv(path)
    if df.shape[1] != 2 or df.columns[1] != code:
        raise ValueError(f"{code}: invalid FRED series header")
    time = pd.to_datetime(df.iloc[:, 0], format="%Y-%m-%d")
    rate = pd.to_numeric(df[code], errors="coerce")
    if time.duplicated().any() or (rate.dropna() <= 0).any():
        raise ValueError(f"{code}: duplicates or non-positive exchange rate")
    y = pd.Series(rate.to_numpy(), index=time).reindex(grid).to_numpy(float, copy=True)
    if reciprocal:
        y = np.reciprocal(y)
    return y


def build(raw_dir):
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    grid = pd.bdate_range(START, END)
    a, b = int(grid.searchsorted(VAL_START)), int(grid.searchsorted(TEST_START))
    source, source_hashes, series = {}, {}, []
    for currency, (code, reciprocal) in RATES.items():
        url = URL.format(code=code, start=START, end=END)
        path = raw_dir / f"{code}_{START:%Y%m%d}_{END:%Y%m%d}.csv"
        if not path.exists():
            part = path.with_suffix(".part")
            urllib.request.urlretrieve(url, part)
            part.replace(path)
        y = _series(path, code, reciprocal, grid)
        if not np.isfinite(y[b:]).any():
            raise ValueError(f"{code}: no observations in the registered fresh test period")
        series.append(y)
        source[currency] = url
        source_hashes[currency] = file_sha256(path)
    # H.10 publishes no reading on certain US holidays. Remove only dates when
    # the entire panel is absent, retaining any channel-specific missingness.
    available = np.isfinite(np.stack(series)).any(axis=0)
    n = int(available.sum())
    a, b = int(available[:a].sum()), int(available[:b].sum())
    retained = grid[available]
    series = [y[available] for y in series]
    return series, {
        "name": NAME, "entities": [f"exchange/{x}" for x in RATES], "freq": "business-day observations",
        "start": str(retained[0].date()), "end": str(retained[-1].date()),
        "units": "currency units per U.S. dollar", "stamp": "FRED H.10 daily noon New York rate",
        "time_zone": "America/New_York", "split_index": {"calibration": [0, a], "val": [a, b], "test": [b, n]},
        "single_source": True, "reference": "d10_finance/exchange only", "source": source,
        "source_file_sha256": source_hashes,
        "licence": "Federal Reserve Board H.10, retrieved from FRED (public domain, attribution requested)",
        "n_panel_missing_dates_removed": int((~available).sum()),
        "test_dates": [str(retained[b].date()), str(retained[-1].date())],
    }
