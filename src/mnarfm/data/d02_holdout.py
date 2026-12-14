"""H13: AQS 2026 PM2.5 on D2's frozen monitors (plan.md Q18).

The EPA download is a rolling release. Keep the available period and report it,
without extending a partial release to an entirely missing year.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..io import file_sha256
from . import d02_aqs as base

NAME = "d02_aqs_holdout"
START = pd.Timestamp("2026-01-01")
END = pd.Timestamp("2027-01-01")


def _panel(rows, reference):
    acc = base._Acc()
    ids = reference["entities"]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("missing or duplicated frozen D2 monitor IDs")
    parts = [rows[col].str.strip().str.zfill(width) for col, width in
             (("County Code", 3), ("Site Num", 4))]
    keys = base.STATE + "-" + parts[0] + "-" + parts[1] + "-" + base.PARAMETER + "-" + rows["POC"].str.strip()
    rows = rows.loc[keys.isin(ids) & ~rows["Method Code"].str.strip().isin(base.DROP_METHODS)].copy()
    if not set(rows["Units of Measure"]).issubset(base.EXPECTED_UNITS):
        raise ValueError("D2 2026 units differ from the original PM2.5 units")
    if not rows["Parameter Code"].eq(base.PARAMETER).all():
        raise ValueError("D2 2026 rows contain a different parameter")
    ts = pd.to_datetime(rows["Date GMT"] + " " + rows["Time GMT"], format="%Y-%m-%d %H:%M", errors="coerce")
    use = (ts >= START) & (ts < END) & ts.dt.minute.eq(0)
    rows, ts = rows.loc[use], ts.loc[use]
    values = pd.to_numeric(rows["Sample Measurement"], errors="coerce").to_numpy(float)
    if not np.isfinite(values).any():
        raise ValueError("no eligible 2026 observations for the frozen D2 cohort")

    # Derive t on the new grid, but reuse the original duplicate-selection rules.
    mid = ((rows["County Code"].astype(np.int64) * 10_000 + rows["Site Num"].astype(np.int64)) * 100
           + rows["POC"].astype(np.int64))
    quals = rows["Qualifier"].str.strip()
    acc.quals = sorted(quals.unique())
    q = quals.map({code: i for i, code in enumerate(acc.quals)})
    method = pd.to_numeric(rows["Method Code"], errors="coerce").fillna(-1)
    lc = pd.to_datetime(rows["Date of Last Change"], format="%Y-%m-%d", errors="coerce")
    lcd = ((lc - pd.Timestamp("1970-01-01")).dt.days).fillna(0)
    data = base._dedupe(pd.DataFrame(dict(mid=mid, t=((ts - START) / base.HOUR).astype(np.int32), value=values,
                                          q=q, method=method, lc=lcd)), acc)
    n = int(data.loc[np.isfinite(data["value"]), "t"].max()) + 1
    by_id = {base.entity_id(int(i)): d for i, d in data.groupby("mid")}
    out = []
    for monitor in ids:
        values = np.full(n, np.nan)
        if monitor in by_id:
            d = by_id[monitor]
            d = d[d["t"] < n]
            values[d["t"].to_numpy(int)] = d["value"]
        out.append(values)
    a, b = int(0.7 * n), int(0.8 * n)
    return out, {
        "name": NAME, "entities": ids, "freq": "1h", "start": str(START),
        "end": str(START + (n - 1) * base.HOUR), "time_zone": "UTC", "stamp": reference["stamp"],
        "units": reference["units"], "split_index": {"calibration": [0, a], "val": [a, b], "test": [b, n]},
        "single_source": False, "source": base.URL.format(year=2026), "licence": reference.get("licence"),
        "reference": reference["name"], "n_without_2026_observations": sum(not np.isfinite(y).any() for y in out),
        "quality_status": "partial, preliminary release; preserve input snapshot and record exact period",
    }


def build(raw_dir):
    raw_dir = Path(raw_dir)
    ref = raw_dir.parents[1] / "processed" / "v2" / "d02_aqs.json"
    meta = json.loads(ref.read_bytes())
    rows, _ = base._read_year(raw_dir, 2026)
    series, out = _panel(rows, meta)
    path = raw_dir / "hourly_88101_2026.zip"
    cached = raw_dir / "ca" / "hourly_88101_2026_CA.csv.gz"
    out["source_file_sha256"] = file_sha256(path if path.exists() else cached)
    return series, out
