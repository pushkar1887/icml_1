"""D10: Finance, daily (plan.md §9.1): Exchange (8 FX rates) + STOCK (GOOG, 6 columns) = 14 series.

Exchange: the LSTNet exchange_rate dataset (Lai et al., SIGIR 2018): 8 currencies, daily 1990-2016,
7588 rows, no header, no dates (a business-day-style daily index; the row order is the time order).
STOCK: GOOG daily 2004-2019 as shipped in TimeGAN's ``data/stock_data.csv`` (Open, High, Low, Close,
Adj_Close, Volume), also the file used by PRDIM. No date column either.
Sources [verified 2026-12-03, HTTP 200]:
  https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/master/exchange_rate/exchange_rate.txt.gz (177 KB)
  https://raw.githubusercontent.com/jsyoon0823/TimeGAN/master/data/stock_data.csv (228 KB)
Split 70/10/20 in time, computed per part (the two parts have different lengths, so entities are a
list of arrays). Entity names are "exchange/<k>" and "stock/<column>".
**[FLAG] single source:** each part is one tiny source, so single_source is True for both parts and
CIs use the block bootstrap and Diebold-Mariano (plan.md §7.3), never an entity-cluster bootstrap.
**[FLAG] Volume** is on a very different scale (about 1e7) from prices (about 1e1 to 1e3) and heavy-tailed;
it is kept as a series (the PRDIM protocol uses all six columns) and any per-series scaling must be
done downstream.
Raw missing values are NaN (neither file is expected to have any; the share is recorded in meta).
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

URL_EXCHANGE = "https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/master/exchange_rate/exchange_rate.txt.gz"
URL_STOCK = "https://raw.githubusercontent.com/jsyoon0823/TimeGAN/master/data/stock_data.csv"
STOCK_COLS = ["Open", "High", "Low", "Close", "Adj_Close", "Volume"]
SHAPES = {"exchange": (7588, 8), "stock": (None, 6)}


def _fetch(url, path):
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    return path


def _split(n):
    return {"calibration": [0, int(0.7 * n)], "val": [int(0.7 * n), int(0.8 * n)], "test": [int(0.8 * n), n]}


def build(raw_dir):
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    ex = pd.read_csv(_fetch(URL_EXCHANGE, raw_dir / "exchange_rate.txt.gz"), header=None)
    if ex.shape != SHAPES["exchange"]:
        raise ValueError(f"exchange shape {ex.shape}, expected {SHAPES['exchange']}: wrong file")
    st = pd.read_csv(_fetch(URL_STOCK, raw_dir / "stock_data.csv"))
    if list(st.columns) != STOCK_COLS:
        raise ValueError(f"stock columns {list(st.columns)}, expected {STOCK_COLS}")
    series, names, splits, nan_counts, total = [], [], {}, 0, 0
    for part, df, cols in (("exchange", ex, list(range(ex.shape[1]))), ("stock", st, STOCK_COLS)):
        vals = df[cols].to_numpy(np.float64, copy=True)  # writable under pandas copy-on-write
        vals[~np.isfinite(vals)] = np.nan
        splits[part] = _split(len(vals))
        nan_counts += int(np.isnan(vals).sum())
        total += vals.size
        for j, c in enumerate(cols):
            series.append(vals[:, j])
            names.append(f"{part}/{c}")
    meta = {"name": "d10_finance", "entities": names, "freq": "1D",
            "lengths": {"exchange": len(ex), "stock": len(st)}, "split_index": splits,
            "raw_nan_share": nan_counts / total,
            "single_source": {"exchange": True, "stock": True},
            "note": "Volume is ~1e7-scale and heavy-tailed; kept, scale per series downstream",
            "source": {"exchange": URL_EXCHANGE, "stock": URL_STOCK},
            "licence": {"exchange": "LSTNet data repo has no licence file [to verify]",
                        "stock": "TimeGAN repo licence reported as 'Other' by GitHub; underlying Yahoo Finance GOOG prices [to verify]"}}
    return series, meta
