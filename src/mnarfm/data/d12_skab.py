"""D12: SKAB industrial testbed, 1 s, 8 sensors (Katser & Kozitsin 2020; plan.md §9.1).

Source [verified 2026-12-03, HTTP 200]: https://github.com/waico/SKAB (GPL-3.0 [verified via GitHub API]).
Files: ``data/anomaly-free/anomaly-free.csv`` (calibration role, 815 KB) and every file in ``data/valve1/``
(0.csv .. 15.csv, ~110 KB each; test role). The list of valve1 files is read at build time from the GitHub
contents API, with the verified 16 names as fallback. CSVs are ';' separated with a ``datetime`` column;
valve1 files also carry ``anomaly`` and ``changepoint`` labels, which are dropped from the series; the
anomaly share per file is recorded in meta["anomaly_share"].
Entities: one series per (file, sensor), named "<file>/<sensor>". The split is **by file**, not by time
(plan.md §9.2): meta["roles"] gives each entity's file, sensor and role ("calibration" or "test").
Window protocol L = 600, H = 60, so a test file needs >= 660 steps; meta["lengths"] records each file's
length and meta["too_short"] lists any file below 660.
Time axis = row order (one reading per row, nominally 1 s). The logger's interval is slightly above 1 s, so
reindexing to an exact 1 s grid (the first build, R003) left a fake NaN every ~20 rows and no complete
60-step target (found 2026-12-05, R010 prep). meta["interval_s"] records each file's sampling intervals so a
real stop (a long interval) stays visible.
**[FLAG] few independent units:** 8 sensors of one rig, so CIs use the block bootstrap and
Diebold-Mariano (plan.md §7.3), single_source True.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

RAW = "https://raw.githubusercontent.com/waico/SKAB/master/data/{path}"
API = "https://api.github.com/repos/waico/SKAB/contents/data/valve1"
VALVE1_FALLBACK = [f"{i}.csv" for i in range(16)]
SENSORS = ["Accelerometer1RMS", "Accelerometer2RMS", "Current", "Pressure", "Temperature",
           "Thermocouple", "Voltage", "Volume Flow RateRMS"]
L, H = 600, 60


def _fetch(path_in_repo, dest):
    if not dest.exists():
        urllib.request.urlretrieve(RAW.format(path=path_in_repo), dest)
    return dest


def _valve1_names():
    try:
        with urllib.request.urlopen(API, timeout=30) as r:
            names = [e["name"] for e in json.load(r) if e["name"].endswith(".csv")]
        if names:
            return sorted(names, key=lambda s: int(s.split(".")[0]))
    except Exception:
        pass
    return VALVE1_FALLBACK


def build(raw_dir):
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "valve1").mkdir(exist_ok=True)
    jobs = [("anomaly-free", "anomaly-free/anomaly-free.csv", "calibration", raw_dir / "anomaly-free.csv")]
    jobs += [(f"valve1/{n[:-4]}", f"valve1/{n}", "test", raw_dir / "valve1" / n) for n in _valve1_names()]
    series, names, roles, lengths, anom, intervals, nan_n, tot = [], [], [], {}, {}, {}, 0, 0
    for fname, repo_path, role, dest in jobs:
        df = pd.read_csv(_fetch(repo_path, dest), sep=";", index_col="datetime", parse_dates=True).sort_index()
        df = df[~df.index.duplicated()]
        dt = df.index.to_series().diff().dt.total_seconds().dropna()
        intervals[fname] = {"median": float(dt.median()), "share_gt_1_5": float((dt > 1.5).mean()), "max": float(dt.max())}
        vals = df[SENSORS].to_numpy(np.float64, copy=True)  # writable under pandas copy-on-write
        lengths[fname] = len(df)
        anom[fname] = float(df["anomaly"].mean()) if "anomaly" in df else None
        nan_n += int(np.isnan(vals).sum())
        tot += vals.size
        for j, s in enumerate(SENSORS):
            series.append(vals[:, j])
            names.append(f"{fname}/{s}")
            roles.append({"file": fname, "sensor": s, "role": role})
    meta = {"name": "d12_skab", "entities": names, "roles": roles, "freq": "1s", "L": L, "H": H,
            "split": "by file: anomaly-free = calibration, valve1 = test", "lengths": lengths,
            "too_short": [f for f, n in lengths.items() if n < L + H], "anomaly_share": anom,
            "raw_nan_share": nan_n / tot, "time_axis": "row order (not reindexed)", "interval_s": intervals,
            "single_source": True,
            "source": RAW.format(path="{anomaly-free/anomaly-free.csv, valve1/*.csv}"),
            "licence": "GPL-3.0 [verified: GitHub API license endpoint, waico/SKAB]"}
    return series, meta
