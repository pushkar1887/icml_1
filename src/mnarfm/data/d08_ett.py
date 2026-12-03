"""D8: ETTh1 + ETTm1 (one transformer, two resolutions; counted once, plan.md §9.1).

Entities are the 7 channels of each file (14 series). The standard 12/4/4-month split is kept.
**[FLAG] single source:** CIs use the block bootstrap and Diebold–Mariano, never an entity-cluster
bootstrap (plan.md §7.3, K18).
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/{name}.csv"
FILES = {"ETTh1": 24, "ETTm1": 96}  # steps per day
CHANNELS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]


def build(raw_dir):
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    series, names, splits = [], [], {}
    for name, per_day in FILES.items():
        path = raw_dir / f"{name}.csv"
        if not path.exists():
            urllib.request.urlretrieve(URL.format(name=name), path)
        df = pd.read_csv(path)
        month = 30 * per_day
        splits[name] = {"calibration": [0, 12 * month], "val": [12 * month, 16 * month], "test": [16 * month, 20 * month]}
        for ch in CHANNELS:
            series.append(df[ch].to_numpy(np.float64)[: 20 * month])
            names.append(f"{name}/{ch}")
    meta = {"name": "d08_ett", "entities": names, "freq": {"ETTh1": "1h", "ETTm1": "15min"},
            "split_index": splits, "single_source": True, "licence": "ETDataset licence [to verify]"}
    return series, meta
