"""D2: air quality, hourly PM2.5 (EPA AQS parameter 88101, FRM/FEM) at 60 California monitors, 2017-2025
(plan.md §9.1, real-world MNAR: monitor outages on smoke days).

Source (checked 2026-12-08; [verified] = fetched, [to verify] = not read):
  * EPA AirData pre-generated files, one zip per year:
    ``https://aqs.epa.gov/aqsweb/airdata/hourly_88101_<YEAR>.zip`` [verified: download_files.html, HEAD request].
    2025 is present and as complete as the June 2026 refresh makes it: 8,367,660 rows / 66,951 KB, as of 2026-06-25
    (2024: 8,139,551 rows; the files are refreshed twice a year, agencies have 6 months to report) [verified]. The
    2025 file holds local-year 2025 (Date Local, local STANDARD time), so its Date GMT runs 2025-01-01 08:00 (CA)
    to 2026-01-01 07:59 [verified on the first 400 kB of the 2025 file, Alabama rows; Date GMT max 2026-01-01].
    The grid starts 2017-01-01 00:00 UTC = 2016-12-31 16:00 PST, so the 2016 file is read too (lead-in: only rows
    inside the grid are kept). The 2025 file reaches 2025-12-31 23:00 UTC (= 15:00 PST), so the grid end is complete.
  * Columns (24, quoted, header row) [verified]: State Code, County Code, Site Num, Parameter Code, POC, Latitude,
    Longitude, Datum, Parameter Name, Date Local, Time Local, Date GMT, Time GMT, Sample Measurement, Units of
    Measure, MDL, Uncertainty, Qualifier, Method Type, Method Code, Method Name, State Name, County Name, Date of
    Last Change. ``Time GMT`` is the time of day sampling BEGAN (hour start) [verified: FileFormats.html §6.2].
    Units are "Micrograms/cubic meter (LC)" (local conditions) [verified on the 2025 head].
  * Teledyne T640/T640X: EPA's data advisory (posted 2024-08-26) recommends methods 636/638 and the corrected
    736/738 and EXCLUDING the original 236/238 [verified: Data_Advisory_PM25_88101_Pregen_Files.pdf]; here rows with
    Method Code 236 or 238 are dropped before anything else.
  * Qualifier codes [verified: aqs.epa.gov/aqsweb/documents/codetables/qualifiers.html]: wildfire-U.S. RT
    (request exclusion) and IT (informational), prescribed fire RM/IM, Canadian fire RF/IF, Mexico/Central America
    fire RG/IG, wildland fire use RU/IU, legacy E (forest fire) and Q (prescribed burning). Null-data codes (AV power
    failure, AN machine malfunction, BK logger down, BB unable to reach site, ...) exist in AQS but the pre-generated
    hourly files carry no null rows on the 2025 head (0 blank Sample Measurement in 47,809 rows; qualifiers seen: SX,
    IM, 6, V). They need the key-based AQS API (Data Mart ``sampleData``), which this builder does not use:
    DEFERRED to the real-MNAR stage (``meta["null_reason_codes"]``).

Hourly rule: the grid is UTC, hour-start labels, 2017-01-01 00:00 to 2025-12-31 23:00 (78,888 h). A grid hour with no
usable row is NaN and is never filled; values are kept as reported (negatives included).
Duplicates (several rows for one monitor and UTC hour) are resolved by ONE deterministic rule, in this order:
  1. a row with a numeric Sample Measurement beats a blank one;
  2. the latest ``Date of Last Change`` (the most recent AQS version);
  3. the smaller numeric Method Code;
  4. the smaller value;
  5. the qualifier string in sort order.
Entity = monitor = (county, site, POC), id ``06-<county>-<site>-88101-<poc>`` (the AQS monitor id). One POC per site:
the one with the most observed hours in 2017-2024 (ties: the lowest POC).
Selection: 60 monitors with >= 80% of the 2017-01-01..2024-12-31 hours observed, drawn round-robin over counties
(the county is the bootstrap cluster, plan.md §7.3) in an order shuffled once by ``default_rng(SEED)``. If fewer than
60 monitors reach 80%, the threshold steps down 80 -> 70 -> 60 -> 50% (``meta["selection"]["min_coverage"]``).
"""

from __future__ import annotations

import collections
import http.client
import json
import os
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

NAME = "d02_aqs"
HOUR = pd.Timedelta(hours=1)
STATE = "06"
PARAMETER = "88101"
URL = "https://aqs.epa.gov/aqsweb/airdata/hourly_88101_{year}.zip"
PAGE_URL = "https://aqs.epa.gov/aqsweb/airdata/download_files.html"
FORMATS_URL = "https://aqs.epa.gov/aqsweb/airdata/FileFormats.html"
ADVISORY_URL = "https://aqs.epa.gov/aqsweb/airdata/Data_Advisory_PM25_88101_Pregen_Files.pdf"
QUALIFIERS_URL = "https://aqs.epa.gov/aqsweb/documents/codetables/qualifiers.html"
USER_AGENT = "mnarfm-d02-builder/0.1 (research data builder)"

GRID_START = pd.Timestamp("2017-01-01 00:00")
GRID_END = pd.Timestamp("2025-12-31 23:00")
SELECT_END = pd.Timestamp("2024-12-31 23:00")  # coverage is judged on GRID_START..SELECT_END
SPLITS = {  # half-open [start, end) in time (plan.md §9.2)
    "calibration": ("2017-01-01", "2023-01-01"), "val": ("2023-01-01", "2024-01-01"),
    "test": ("2024-01-01", "2026-01-01")}

N_MONITORS = 60
SEED = 2017
MIN_COVERAGE_LADDER = (0.80, 0.70, 0.60, 0.50)
DROP_METHODS = ("236", "238")  # original T640 / T640X, superseded by 736 / 738 (EPA advisory 2024-08-26)
EXPECTED_UNITS = {"Micrograms/cubic meter (LC)"}
CHUNK = 500_000  # CSV rows per read (the 2025 file is 2.4 GB uncompressed, 8.4 M rows)
USECOLS = ["State Code", "County Code", "Site Num", "Parameter Code", "POC", "Latitude", "Longitude", "Date GMT",
           "Time GMT", "Sample Measurement", "Units of Measure", "Qualifier", "Method Code", "Method Name",
           "County Name", "Date of Last Change"]

# Wildfire / smoke exceptional-event qualifiers kept as runs for a later real-MNAR stage (descriptions verified
# against the AQS qualifier code table). Other event codes (dust, fireworks, ...) are counted, not run-coded.
FIRE_QUALIFIERS = {
    "RT": "Wildfire-U. S. (request exclusion)", "IT": "Wildfire-U. S. (informational)",
    "RF": "Fire - Canadian (request exclusion)", "IF": "Fire - Canadian (informational)",
    "RG": "Fire - Mexico/Central America (request exclusion)", "IG": "Fire - Mexico/Central America (informational)",
    "RM": "Prescribed Fire (request exclusion)", "IM": "Prescribed Fire (informational)",
    "RU": "Wildland Fire Use Fire-U. S. (request exclusion, inactive code)",
    "IU": "Wildland Fire Use Fire-U. S. (informational, inactive code)",
    "E": "Forest Fire (request exclusion, inactive legacy code)", "Q": "Prescribed Burning (informational, inactive)"}
NULL_REASON_CODES = {"AV": "Power Failure", "AN": "Machine Malfunction", "BK": "Site computer/data logger down",
                     "BB": "Unable to Reach Site", "BE": "Building/Site Repair", "AM": "Miscellaneous Void"}


def _n() -> int:
    return int((GRID_END - GRID_START) / HOUR) + 1


def _ix(ts) -> int:
    """Grid index of a timestamp (hours since GRID_START)."""
    return int((pd.Timestamp(ts) - GRID_START) / HOUR)


def _years() -> list[int]:
    """Files to read: the year before the grid starts (UTC hours 00-07 of Jan 1 are local Dec 31 in the previous
    local-year file) to the year of the grid end."""
    return list(range(GRID_START.year - 1, GRID_END.year + 1))


def entity_id(mid: int) -> str:
    """AQS monitor id ``SS-CCC-NNNN-PPPPP-Q`` from the packed integer (county, site, POC)."""
    return f"{STATE}-{mid // 1_000_000:03d}-{(mid // 100) % 10_000:04d}-{PARAMETER}-{mid % 100}"


# ---------------------------------------------------------------- network helpers

def _open(url, headers=None, timeout=120):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    return urllib.request.urlopen(req, timeout=timeout)


def _retry(fn, tries=6, what="request"):
    """Exponential back-off; honours Retry-After on 429/503."""
    for k in range(tries):
        try:
            return fn()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or k == tries - 1:
                raise
            wait = e.headers.get("Retry-After") if e.headers else None
            time.sleep(float(wait) if wait and wait.isdigit() else min(30 * 2 ** k, 600))
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException):
            if k == tries - 1:
                raise
            time.sleep(min(10 * 2 ** k, 300))
    raise RuntimeError(what)


def _remote_size(url: str) -> int:
    def go():
        with _open(url, {"Range": "bytes=0-0"}) as f:
            cr = f.headers.get("Content-Range")
            return int(cr.split("/")[1]) if cr else int(f.headers["Content-Length"])
    return _retry(go, what=url)


def _download(url: str, dest: Path) -> None:
    """Resumable download to ``dest`` (via ``dest.part``); the size is the server's Content-Range total."""
    dest = Path(dest)
    if dest.exists():
        return
    size = _remote_size(url)
    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(50):
        have = part.stat().st_size if part.exists() else 0
        if have >= size:
            break

        def go(have=have):
            with _open(url, {"Range": f"bytes={have}-"} if have else None) as f:
                resume = bool(have) and f.status == 206  # a server that ignores Range sends 200: restart
                with open(part, "ab" if resume else "wb") as o:
                    while chunk := f.read(1 << 20):
                        o.write(chunk)
        _retry(go, what=url)
    else:
        raise RuntimeError(f"{url}: download did not complete")
    if part.stat().st_size != size:
        raise RuntimeError(f"{dest.name}: {part.stat().st_size} bytes, expected {size}")
    part.replace(dest)


# ---------------------------------------------------------------- reading one year

def _read_year(raw_dir: Path, year: int) -> tuple[pd.DataFrame, int]:
    """California rows (all strings) of ``hourly_88101_<year>.zip`` and the national row count of the file.

    The zip is streamed in chunks (2.4 GB of CSV for 2025); the California rows are cached next to it so a re-run
    does not read the national file again."""
    cache = raw_dir / "ca" / f"hourly_88101_{year}_CA.csv.gz"
    meta = cache.with_suffix("").with_suffix(".json")
    if cache.exists() and meta.exists():
        return (pd.read_csv(cache, dtype=str, keep_default_na=False),
                int(json.loads(meta.read_text())["n_rows_file"]))
    zpath = raw_dir / f"hourly_88101_{year}.zip"
    _download(URL.format(year=year), zpath)
    parts, total = [], 0
    with zipfile.ZipFile(zpath) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if len(names) != 1:
            raise ValueError(f"{zpath.name}: expected one CSV member, found {zf.namelist()}")
        with zf.open(names[0]) as f:
            header = pd.read_csv(f, nrows=0).columns
            missing = [c for c in USECOLS if c not in header]
            if missing:
                raise ValueError(f"{zpath.name}: columns {missing} not in the header {list(header)}")
        with zf.open(names[0]) as f:
            for chunk in pd.read_csv(f, usecols=USECOLS, dtype=str, keep_default_na=False, chunksize=CHUNK):
                total += len(chunk)
                parts.append(chunk[chunk["State Code"] == STATE])
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=USECOLS)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(cache.name + ".part")
    df.to_csv(tmp, index=False, compression="gzip")
    meta.write_text(json.dumps({"n_rows_file": total}))
    os.replace(tmp, cache)
    return df, total


# ---------------------------------------------------------------- cleaning

class _Acc:
    """What the per-year cleaning learns: counts, units, qualifier vocabulary and per-monitor attributes."""

    def __init__(self):
        self.stats = collections.Counter()
        self.units: set[str] = set()
        self.quals = [""]  # code -> qualifier string; code 0 = no qualifier
        self.qcode = {"": 0}
        self.coords = collections.defaultdict(collections.Counter)  # mid -> {(lat, lon): rows}
        self.county_name = collections.defaultdict(collections.Counter)  # county code -> {name: rows}
        self.method_name = collections.defaultdict(collections.Counter)  # method code -> {name: rows}
        self.null_row_quals = collections.Counter()  # qualifiers on rows without a numeric value
        self.dropped_methods = collections.Counter()


def _mode(counter: collections.Counter):
    """Most common key; ties go to the smallest key (deterministic)."""
    best = max(counter.values())
    return min(k for k, v in counter.items() if v == best)


_EMPTY = ["mid", "t", "value", "q", "method", "lc"]


def _clean(df: pd.DataFrame, acc: _Acc) -> pd.DataFrame:
    """One year's California rows (strings) -> compact rows on the grid: mid (packed county/site/POC), t (grid
    index), value, q (qualifier code), method, lc (Date of Last Change, days). Applies the T640 rule and clips to
    the grid; blank values stay (as NaN) because their qualifier still matters for the run lists."""
    st = acc.stats
    st["n_ca_rows"] += len(df)
    if len(df) == 0:
        return pd.DataFrame({c: pd.Series(dtype="float64") for c in _EMPTY})
    if (df["Parameter Code"] != PARAMETER).any():
        raise ValueError(f"rows with Parameter Code != {PARAMETER}: {sorted(set(df['Parameter Code']) - {PARAMETER})}")
    acc.units |= set(df["Units of Measure"].unique())
    method = df["Method Code"].str.strip()
    drop = method.isin(DROP_METHODS)
    st["n_t640_original_dropped"] += int(drop.sum())
    acc.dropped_methods.update(method[drop])
    df, method = df[~drop], method[~drop]

    ts = pd.to_datetime(df["Date GMT"] + " " + df["Time GMT"], format="%Y-%m-%d %H:%M", errors="coerce")
    bad = ts.isna() | (ts.dt.minute != 0)
    st["n_bad_timestamp"] += int(bad.sum())
    tf = ((ts - GRID_START) / HOUR).to_numpy()
    inside = ~bad.to_numpy() & (tf >= 0) & (tf < _n())
    st["n_outside_grid"] += int((~bad.to_numpy() & ~inside).sum())
    df, method, tf = df[inside], method[inside], tf[inside]
    if len(df) == 0:
        return pd.DataFrame({c: pd.Series(dtype="float64") for c in _EMPTY})

    county = pd.to_numeric(df["County Code"], errors="coerce")
    site = pd.to_numeric(df["Site Num"], errors="coerce")
    poc = pd.to_numeric(df["POC"], errors="coerce")
    if county.isna().any() or site.isna().any() or poc.isna().any():
        raise ValueError("non-numeric County Code, Site Num or POC")
    if (county >= 1000).any() or (site >= 10_000).any() or (poc >= 100).any():
        raise ValueError("County Code, Site Num or POC outside the packed id range")
    mid = (county.to_numpy(np.int64) * 10_000 + site.to_numpy(np.int64)) * 100 + poc.to_numpy(np.int64)

    value = pd.to_numeric(df["Sample Measurement"], errors="coerce").to_numpy(np.float64)
    q = df["Qualifier"].str.strip()
    for s in q.unique():
        if s not in acc.qcode:
            acc.qcode[s] = len(acc.quals)
            acc.quals.append(s)
    qcode = q.map(acc.qcode).to_numpy(np.int16)
    st["n_null_value_rows"] += int(np.isnan(value).sum())
    acc.null_row_quals.update(q[np.isnan(value)])
    mnum = pd.to_numeric(method, errors="coerce").fillna(-1).to_numpy(np.int16)
    lc = pd.to_datetime(df["Date of Last Change"], format="%Y-%m-%d", errors="coerce")
    lcd = ((lc - pd.Timestamp("1970-01-01")).dt.days).fillna(0).to_numpy(np.int32)

    # per-monitor attributes, learnt from all kept rows
    g = df.assign(_mid=mid)
    for (m, la, lo), n in g.groupby(["_mid", "Latitude", "Longitude"], sort=False).size().items():
        acc.coords[int(m)][(float(la), float(lo))] += int(n)
    for (c, name), n in df.assign(_c=county.to_numpy(np.int64)).groupby(["_c", "County Name"], sort=False).size().items():
        acc.county_name[int(c)][name] += int(n)
    for (mc, name), n in df.assign(_m=method).groupby(["_m", "Method Name"], sort=False).size().items():
        acc.method_name[mc][name] += int(n)
    return pd.DataFrame({"mid": mid, "t": tf.astype(np.int32), "value": value, "q": qcode, "method": mnum, "lc": lcd})


def _dedupe(rows: pd.DataFrame, acc: _Acc) -> pd.DataFrame:
    """One row per (monitor, hour); the rule is in the module docstring."""
    order = sorted(range(len(acc.quals)), key=acc.quals.__getitem__)
    rank = np.empty(len(order), np.int64)
    rank[order] = np.arange(len(order))
    v = rows["value"].to_numpy()
    isn = np.isnan(v)
    idx = np.lexsort((rank[rows["q"].to_numpy()], np.where(isn, np.inf, v), rows["method"].to_numpy(),
                      -rows["lc"].to_numpy().astype(np.int64), isn, rows["t"].to_numpy(), rows["mid"].to_numpy()))
    r = rows.iloc[idx].reset_index(drop=True)
    mid, t = r["mid"].to_numpy(), r["t"].to_numpy()
    first = np.ones(len(r), bool)
    first[1:] = (mid[1:] != mid[:-1]) | (t[1:] != t[:-1])
    acc.stats["n_duplicate_rows_dropped"] += int((~first).sum())
    return r[first].reset_index(drop=True)


# ---------------------------------------------------------------- selection

def select_monitors(coverage: dict[str, float], county: dict[str, str], n: int = N_MONITORS, seed: int = SEED,
                    min_cov: float = 0.80):
    """Deterministic draw, round-robin over counties. Returns (sorted monitor ids, info).

    Pool: coverage >= ``min_cov``. Counties and the monitors within each county are visited in an order shuffled
    once by ``default_rng(seed)`` from sorted input; round r gives every county that still has monitors one more,
    so the draw spreads over as many counties as possible and does not depend on dict order."""
    rng = np.random.default_rng(seed)
    pool = sorted(m for m, c in coverage.items() if c >= min_cov - 1e-12)
    strata = sorted({county[m] for m in pool})
    order = [strata[i] for i in rng.permutation(len(strata))]
    members = {}
    for h in strata:
        m = [g for g in pool if county[g] == h]
        members[h] = [m[i] for i in rng.permutation(len(m))]
    chosen, r = [], 0
    while len(chosen) < n and any(members.values()):
        r += 1
        for h in order:
            if len(chosen) >= n:
                break
            if members[h]:
                chosen.append(members[h].pop(0))
    chosen = sorted(chosen)
    info = {"pool_size": len(pool), "n_counties_in_pool": len(strata), "rounds": r,
            "n_counties_selected": len({county[m] for m in chosen})}
    return chosen, info


def _runs(t: np.ndarray, codes: np.ndarray) -> list[list]:
    """[start grid index, length, code] of maximal runs of consecutive hours with the same code (``t`` sorted,
    unique)."""
    if len(t) == 0:
        return []
    brk = np.flatnonzero((np.diff(t) != 1) | (codes[1:] != codes[:-1])) + 1
    starts, ends = np.r_[0, brk], np.r_[brk, len(t)]
    return [[int(t[s]), int(e - s), str(codes[s])] for s, e in zip(starts, ends)]


# ---------------------------------------------------------------- build

def build(raw_dir):
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    acc, parts, file_rows = _Acc(), [], {}
    for year in _years():
        df, total = _read_year(raw_dir, year)
        file_rows[year] = total
        parts.append(_clean(df, acc))
    if not acc.stats["n_ca_rows"]:
        raise ValueError("no California rows found in the AirData files")
    if acc.units - EXPECTED_UNITS:
        raise ValueError(f"unexpected units {sorted(acc.units)}, expected {sorted(EXPECTED_UNITS)}")
    rows = _dedupe(pd.concat(parts, ignore_index=True), acc)
    N = _n()
    sel_n = _ix(SELECT_END) + 1

    # one POC per site: most observed hours in the selection window (ties: lowest POC); then coverage
    ok = rows[(rows["t"] < sel_n) & rows["value"].notna()]
    hours = ok.groupby("mid").size()
    best = {}
    for mid_, h in hours.items():
        site = int(mid_) // 100
        cur = best.get(site)
        if cur is None or h > cur[1] or (h == cur[1] and mid_ < cur[0]):
            best[site] = (int(mid_), int(h))
    coverage = {entity_id(m): h / sel_n for m, h in best.values()}
    mid_of = {entity_id(m): m for m, _ in best.values()}
    county_of = {e: f"{m // 1_000_000:03d}" for e, m in mid_of.items()}

    used, pools = None, {}
    for thr in MIN_COVERAGE_LADDER:
        pools[f"{thr:.2f}"] = sum(c >= thr - 1e-12 for c in coverage.values())
        if used is None and pools[f"{thr:.2f}"] >= N_MONITORS:
            used = thr
    if used is None:
        raise ValueError(f"fewer than {N_MONITORS} monitors reach {MIN_COVERAGE_LADDER[-1]:.0%} coverage: {pools}")
    chosen, info = select_monitors(coverage, county_of, N_MONITORS, SEED, used)

    series, runs, methods, loc = [], {}, [], []
    fire_codes = {acc.qcode[c] for c in FIRE_QUALIFIERS if c in acc.qcode}
    qarr = np.array(acc.quals, dtype=object)
    by_mid = {m: g for m, g in rows.groupby("mid", sort=False)}
    for e in chosen:
        m = mid_of[e]
        g = by_mid[m]
        y = np.full(N, np.nan)
        y[g["t"].to_numpy()] = g["value"].to_numpy()
        series.append(y)
        f = g[g["q"].isin(fire_codes)]  # rows are sorted by t, one per hour
        runs[e] = _runs(f["t"].to_numpy(), qarr[f["q"].to_numpy()])
        methods.append(sorted(str(x) for x in g["method"].unique()))
        la, lo = _mode(acc.coords[m])
        loc.append((la, lo))
    county_codes = [county_of[e] for e in chosen]
    county_names = [_mode(acc.county_name[int(c)]) for c in county_codes]
    split = {k: [_ix(a), _ix(b)] for k, (a, b) in SPLITS.items()}
    valid = np.concatenate([np.arange(*split[k]) for k in split])
    period_nan = {k: float(np.mean([np.isnan(y[a:b]).mean() for y in series])) for k, (a, b) in split.items()}
    all_codes = collections.Counter()
    for g in (by_mid[mid_of[e]] for e in chosen):
        all_codes.update(qarr[g["q"].to_numpy()])
    vocab = sorted({c for r in runs.values() for _, _, c in r})
    method_names = {mc: _mode(c) for mc, c in acc.method_name.items()}

    meta = {
        "name": NAME, "entities": chosen, "county_code": county_codes, "county": county_names,
        "site": [e.split("-")[2] for e in chosen], "poc": [int(e.split("-")[4]) for e in chosen],
        "lat": [la for la, _ in loc], "lon": [lo for _, lo in loc], "method_codes": methods,
        "method_names": {k: v for k, v in sorted(method_names.items()) if k in {c for ms in methods for c in ms}},
        "freq": "1h", "start": str(GRID_START), "end": str(GRID_END), "time_zone": "UTC",
        "stamp": "hour start (AQS Time GMT = time of day sampling began)",
        "units": "ug/m3, PM2.5 local conditions (AQS 'Micrograms/cubic meter (LC)'); negative values kept as reported",
        "split_index": split,
        "split_note": "half-open [start, end) grid indices; calibration 2017-2022, val 2023, test 2024-2025 (plan.md §9.2)",
        "raw_nan_share": float(np.mean([np.isnan(y[valid]).mean() for y in series])),
        "raw_nan_share_by_period": period_nan,
        "coverage_selection_window": {e: round(coverage[e], 4) for e in chosen},
        "selection": {
            "rule": "pool = one monitor per California site (the POC with the most observed hours 2017-2024, ties to "
                    "the lowest POC) with >= min_coverage of the hours 2017-01-01..2024-12-31 observed; drawn "
                    "round-robin over counties, county order and members shuffled once by default_rng(seed); the "
                    "threshold steps down 0.80 -> 0.70 -> 0.60 -> 0.50 only if the pool is smaller than n",
            "n": N_MONITORS, "seed": SEED, "min_coverage": used, "ladder": list(MIN_COVERAGE_LADDER),
            "relaxed": used != MIN_COVERAGE_LADDER[0], "pool_by_threshold": pools, "n_sites_with_data": len(best),
            "selection_window": [str(GRID_START), str(SELECT_END)], "selection_hours": sel_n, **info},
        "hourly_rule": "grid hour = UTC hour start from Date GMT + Time GMT; no usable row = NaN, never filled",
        "t640_rule": {"dropped_method_codes": list(DROP_METHODS),
                      "kept_corrected": ["636", "638", "736", "738"], "rows_dropped": dict(acc.dropped_methods),
                      "source": f"{ADVISORY_URL} [verified]"},
        "duplicate_rule": "per (monitor, UTC hour): numeric value over blank; latest Date of Last Change; smaller "
                          "numeric Method Code; smaller value; qualifier string in sort order",
        "null_reason_codes": {
            "status": "deferred", "codes": NULL_REASON_CODES,
            "reason": "AQS null-data qualifiers (AV, AN, BK, BB, ...) are not in the pre-generated hourly files "
                      "(no blank Sample Measurement on the 2025 head); they need the key-based AQS Data Mart API "
                      "(sampleData), not used here. Blank-value rows in the files, if any, are counted in "
                      "build_counts.null_value_rows_by_qualifier"},
        "qualifier_runs": runs,
        "qualifier_runs_format": "per entity: [start grid index, length, code]; maximal runs of consecutive hours whose "
                                 "row carries the same wildfire/exceptional-event qualifier (value present or not)",
        "qualifier_codes": {c: FIRE_QUALIFIERS[c] for c in sorted(FIRE_QUALIFIERS)},
        "qualifier_vocabulary_in_runs": vocab,
        "qualifier_counts_selected": {k if k else "(none)": int(v) for k, v in sorted(all_codes.items())},
        "build_counts": {
            "files": {str(y): {"n_rows_file": file_rows[y]} for y in file_rows},
            **{k: int(v) for k, v in sorted(acc.stats.items())},
            "null_value_rows_by_qualifier": {k if k else "(none)": int(v) for k, v in sorted(acc.null_row_quals.items())},
            "units_seen": sorted(acc.units)},
        "n_hours": N, "single_source": False,
        "source": {"files": URL, "download_page": PAGE_URL, "file_formats": FORMATS_URL,
                   "t640_advisory": ADVISORY_URL, "qualifier_codes": QUALIFIERS_URL,
                   "years_read": _years(), "lead_in_year": GRID_START.year - 1},
        "licence": "EPA AirData pages state no licence [verified: download_files.html, FileFormats.html]; EPA says data "
                   "it produces is by default public domain, 17 U.S.C. 105 [verified: epa.gov/web-policies-and-"
                   "procedures/epa-disclaimers, worded for geospatial data]; the readings are reported to AQS by "
                   "state and local agencies, so public-domain status of this processed copy is [to verify]",
    }
    return series, meta
