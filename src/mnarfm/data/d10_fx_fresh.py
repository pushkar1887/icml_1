"""H13: recent FX series from FRED H.10, an in-domain replicate of D10 Exchange.

The parent (``d10_finance``, LSTNet's exchange_rate file) holds 8 currencies as U.S. dollars per unit of AUD, GBP, CAD,
CHF, CNY, JPY, NZD, SGD, in that order (its first row matches H.10 rates of January 1990). This file keeps the parent's
currencies, order, orientation and entity names ("exchange/0" .. "exchange/7"), so the aggregation finds each fresh
series' parent by name: calibration-period MASE scale and H3 tail thresholds come from the parent's calibration span
(plan.md §19 2026-12-26, G2 decisions 3 and 4; Pushkar 2027-01-02). FRED names H.10 series DEXUSxx = U.S. dollars to
one xx (kept as published) and DEXxxUS = xx to one U.S. dollar (reciprocal taken). ``scripts/check_fx_parent.py``
checks each parent series against its code here over the parent's period (GitHub Actions).
"""

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from ..io import file_sha256

NAME = "d10_fx_fresh"
PARENT = "d10_finance"
START = pd.Timestamp("2023-01-02")
END = pd.Timestamp("2026-11-30")
VAL_START = pd.Timestamp("2025-07-01")
TEST_START = pd.Timestamp("2025-11-01")
URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}&cosd={start:%Y-%m-%d}&coed={end:%Y-%m-%d}"
# The parent's order: currency -> (FRED code, reciprocal needed for U.S. dollars per currency unit)
RATES = {
    "AUD": ("DEXUSAL", False),  # U.S. dollars to one Australian dollar
    "GBP": ("DEXUSUK", False),  # U.S. dollars to one U.K. pound sterling
    "CAD": ("DEXCAUS", True),   # Canadian dollars to one U.S. dollar
    "CHF": ("DEXSZUS", True),   # Swiss francs to one U.S. dollar
    "CNY": ("DEXCHUS", True),   # Chinese yuan renminbi to one U.S. dollar
    "JPY": ("DEXJPUS", True),   # Japanese yen to one U.S. dollar
    "NZD": ("DEXUSNZ", False),  # U.S. dollars to one New Zealand dollar
    "SGD": ("DEXSIUS", True),   # Singapore dollars to one U.S. dollar
}
ENTITIES = [f"exchange/{k}" for k in range(len(RATES))]  # the parent's names for the same currencies
UNITS = "U.S. dollars per currency unit"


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


def fetch(code, start, end, raw_dir) -> Path:
    """The FRED csv of ``code`` over [start, end] in ``raw_dir`` (downloaded once)."""
    path = Path(raw_dir) / f"{code}_{start:%Y%m%d}_{end:%Y%m%d}.csv"
    if not path.exists():
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(URL.format(code=code, start=start, end=end), part)
        part.replace(path)
    return path


def build(raw_dir):
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    grid = pd.bdate_range(START, END)
    a, b = int(grid.searchsorted(VAL_START)), int(grid.searchsorted(TEST_START))
    source, source_hashes, series = {}, {}, []
    for currency, (code, reciprocal) in RATES.items():
        path = fetch(code, START, END, raw_dir)
        y = _series(path, code, reciprocal, grid)
        if not np.isfinite(y[b:]).any():
            raise ValueError(f"{code}: no observations in the registered fresh test period")
        series.append(y)
        source[currency] = URL.format(code=code, start=START, end=END)
        source_hashes[currency] = file_sha256(path)
    # H.10 publishes no reading on certain US holidays. Remove only dates when
    # the entire panel is absent, retaining any channel-specific missingness.
    available = np.isfinite(np.stack(series)).any(axis=0)
    n = int(available.sum())
    a, b = int(available[:a].sum()), int(available[:b].sum())
    retained = grid[available]
    series = [y[available] for y in series]
    return series, {
        "name": NAME, "entities": ENTITIES, "currencies": list(RATES),
        "fred_series": [code for code, _ in RATES.values()], "parent": PARENT,
        "freq": "business-day observations",
        "start": str(retained[0].date()), "end": str(retained[-1].date()),
        "units": UNITS, "stamp": "FRED H.10 daily noon New York rate",
        "time_zone": "America/New_York", "split_index": {"calibration": [0, a], "val": [a, b], "test": [b, n]},
        "single_source": True, "reference": "d10_finance/exchange only", "source": source,
        "source_file_sha256": source_hashes,
        "licence": "Federal Reserve Board H.10, retrieved from FRED (public domain, attribution requested)",
        "n_panel_missing_dates_removed": int((~available).sum()),
        "test_dates": [str(retained[b].date()), str(retained[-1].date())],
    }
