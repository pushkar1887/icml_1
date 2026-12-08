"""D4: hourly surface wind speed at 40 NOAA stations on the US hurricane coast (TX to NC), 2000-2025
(plan.md §9.1, real-world MNAR: anemometers that fail at peak wind). Shadow: sea-level pressure.

Product choice (checked 2026-12-08, small fetches; every claim is tagged in the agent report):
  * ISD-Lite (``isd-lite/data/<YEAR>/<USAF>-<WBAN>-<YEAR>.gz``, wind m/s x 10, SLP hPa x 10, missing -9999) is no
    longer a live product. ncei.noaa.gov/pub/data/noaa/isd-lite answers 301 to the AWS bucket ``noaa-isd-pds``;
    every 2025 object there was written on 2025-08-30 and there is no 2026 directory. Station KLCH 2025 ends
    2025-08-27 05 UTC, so Sep-Dec 2025 would be missing for every station by construction (a fake outage).
  * GHCNh (Global Historical Climatology Network hourly, v1.1.0, the documented successor of ISD/Global Hourly)
    is live (2026 files written 2026-12-07). Used here: by-year Parquet files
    ``.../hourly/access/by-year/<YEAR>/parquet/GHCNh_<GHCN id>_<YEAR>.parquet`` (about 1.1 MB per station-year; the
    PSV twin is 13 MB). Station-years that do not exist answer 404.
GHCNh stores one ROW PER REPORT (METAR at :53, FM-12 at :00, SPECI at any minute; 5-minute and 1-minute reports
at some sites), not one per hour. wind_speed is in m/s (no scale factor), calm = 0.0 with measurement code ``C``,
a missing value is an empty field (null); there is no numeric missing code (ISD's 9999 / ISD-Lite's -9999 are gone).

One value per station-hour (ISD-Lite capture rule, applied by us to GHCNh): the hour label HH:00 takes the report
with a non-null value whose time lies in [HH:00 - 10 min, HH:00], the closest to HH:00 (ties: first row in the
file). Wind speed and sea-level pressure are chosen separately. A value is an instantaneous reading, not an hourly
mean. Reports at HH:11..HH:49 (SPECI) are ignored. Never filled.

Coding of lost hours (the open question of plan.md §9.1), per grid hour with no wind value:
  NOROW   no report at all in the capture window (row absent; e.g. KPAM after 2018-10-10 17:24, Michael)
  NOWIND  a row exists in the window but its wind field is null (e.g. KLCH after 2020-08-27 07:08, Laura: the
          barometer kept reporting; KCWF the same)
  QCERR   the only reports carry a wind value flagged legacy-erroneous (quality code 3 or 7) and were dropped
  RANGE   the only reports carry a wind value outside [0, 80] m/s (e.g. KPAM 2018-11-01 13:31 = 90.1 m/s) and were
          dropped
  NOFILE  the station-year file does not exist (404) and no report reached the hour
All other quality codes are kept: NCEI's flags c/r/w and legacy 2/6 also hit true extremes and would turn the
storm peak into artificial missingness; their counts are in the meta.

Sea-level pressure artefact: METAR SLP groups below 960 hPa are decoded as 1000-1060 (true 900-960 plus 100;
verified KLCH 2020-08-27 06:53 = 1059.4 with station pressure 958.3, KPAM 2018-10-10 17:05 = 1036.6 with 935.8).
A report is repaired (minus 100 hPa) when station-level pressure is present and sea-level pressure exceeds the
station-pressure reduction exp(elevation / 8400 m) by 85-115 hPa; repaired counts are in the meta.

Grid: UTC, hour labels, 2000-01-01 00:00 to 2025-12-31 23:00 (227,928 h). Splits: 2000-2016 / 2017-2019 / 2020-2025.
"""

from __future__ import annotations

import io
import re
import time
import urllib.error
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

NAME = "d04_wind"
HOUR = pd.Timedelta(hours=1)
GRID_START = pd.Timestamp("2000-01-01 00:00")
GRID_END = pd.Timestamp("2025-12-31 23:00")
YEARS = list(range(2000, 2026))
SPLITS = {"calibration": ("2000-01-01", "2017-01-01"), "val": ("2017-01-01", "2020-01-01"),
          "test": ("2020-01-01", "2026-01-01")}  # half-open [start, end)

GHCNH = "https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly"
STATION_LIST_URL = f"{GHCNH}/doc/ghcnh-station-list.csv"
INVENTORY_URL = f"{GHCNH}/doc/ghcnh-inventory.txt"
YEAR_URL = GHCNH + "/access/by-year/{year}/parquet/GHCNh_{gid}_{year}.parquet"
ISD_HISTORY_URL = "https://noaa-isd-pds.s3.amazonaws.com/isd-history.csv"  # USAF numbers only (frozen snapshot)
USER_AGENT = "mnarfm-d04-builder/0.1 (research data builder)"

N_STATIONS = 40
SEED = 2004
MIN_COVERAGE = 0.80          # share of the 227,928 grid hours with a wind value, 2000-2025
FORCED_MIN_COVERAGE = 0.30   # forced stations are in whatever their coverage, but not if the file set is broken
MAX_COAST_KM = 50.0
OFFSHORE_TOL_KM = 10.0       # the coast polyline is coarse: stations up to this far on the sea side still count
MIN_SEPARATION_KM = 10.0     # a drawn station may not sit within this distance of one already chosen (not forced)
INV_MIN_REPORTS = 400        # reports per month for a month to count as "adequately sampled" in the pre-screen
INV_MIN_SHARE = 0.75         # share of the 312 months that must be adequate (pre-screen only)
WIND_MAX = 80.0              # m/s, physical bound
SLP_RANGE = (850.0, 1090.0)  # hPa
MIN_RUN_STORED = 6           # missing runs shorter than this are counted but not listed in the meta
DOWNLOAD_THREADS = 4

STATES = {"TX", "LA", "MS", "AL", "FL", "GA", "SC", "NC"}
NOT_A_STATION = re.compile(r"PLATFORM|OFFSHORE|CANYON|\bOIL\b|\bRIG\b|BUOY", re.I)
SEGMENTS = ["TX", "LA-MS-AL", "FL-Gulf", "FL-Atlantic", "GA-SC-NC"]

# Station ids are GHCN ids: US + W + 000 + WBAN. The brief calls KCWF "Cameron LA"; in the station list KCWF is
# LAKE CHARLES CHENNAULT INTL AP (Cameron heliport is KCVW). Plan §9.1 names KLCH/KCWF for Laura.
FORCED = {
    "USW00013846": "Tyndall AFB FL (KPAM): Michael 2018, gust 139 mph 'before the observation systems stopped "
                   "reporting' [verified: NWS TAE, plan.md §1116]",
    "USW00003937": "Lake Charles LA (KLCH): Laura 2020, 133 mph 'just before the KLCH ASOS equipment was destroyed'; "
                   "the barometer kept recording [verified: NWS LCH, plan.md §1116]",
    "USW00013941": "Lake Charles Chennault Intl AP LA (KCWF): Laura 2020 [verified: NWS LCH, plan.md §1116]",
}

# Coast polyline, west to east along the Gulf, south around Florida, north along the Atlantic: land is on the LEFT
# of the direction of travel everywhere. (lat, lon, segment of the leg that starts here). Approximate (about 10 km);
# it only defines "within ~50 km of the coast" and the bootstrap-cluster segment of a station.
COAST = [
    (25.96, -97.15, "TX"), (26.45, -97.30, "TX"), (27.00, -97.40, "TX"), (27.60, -97.20, "TX"), (27.85, -97.05, "TX"),
    (28.25, -96.50, "TX"), (28.43, -96.33, "TX"), (28.94, -95.30, "TX"), (29.30, -94.78, "TX"), (29.52, -94.50, "TX"),
    (29.57, -94.39, "TX"), (29.68, -93.85, "LA-MS-AL"),
    (29.76, -93.33, "LA-MS-AL"), (29.58, -92.60, "LA-MS-AL"), (29.45, -91.85, "LA-MS-AL"), (29.40, -91.35, "LA-MS-AL"),
    (29.05, -90.55, "LA-MS-AL"), (29.20, -90.00, "LA-MS-AL"), (29.00, -89.25, "LA-MS-AL"), (29.55, -89.35, "LA-MS-AL"),
    (29.95, -89.75, "LA-MS-AL"), (30.20, -89.60, "LA-MS-AL"), (30.28, -89.35, "LA-MS-AL"), (30.35, -89.09, "LA-MS-AL"),
    (30.40, -88.90, "LA-MS-AL"), (30.33, -88.50, "LA-MS-AL"), (30.25, -88.10, "LA-MS-AL"), (30.25, -87.70, "LA-MS-AL"),
    (30.30, -87.45, "FL-Gulf"),
    (30.33, -87.20, "FL-Gulf"), (30.38, -86.50, "FL-Gulf"), (30.15, -85.70, "FL-Gulf"), (29.67, -85.35, "FL-Gulf"),
    (29.65, -84.90, "FL-Gulf"), (29.78, -84.40, "FL-Gulf"), (30.08, -84.17, "FL-Gulf"), (29.67, -83.40, "FL-Gulf"),
    (29.13, -83.05, "FL-Gulf"), (28.90, -82.70, "FL-Gulf"), (28.00, -82.80, "FL-Gulf"), (27.65, -82.75, "FL-Gulf"),
    (27.30, -82.55, "FL-Gulf"), (26.70, -82.25, "FL-Gulf"), (26.15, -81.80, "FL-Gulf"), (25.85, -81.40, "FL-Gulf"),
    (25.15, -81.10, "FL-Gulf"), (25.13, -80.90, "FL-Gulf"),
    (25.40, -80.35, "FL-Atlantic"), (25.77, -80.13, "FL-Atlantic"), (26.12, -80.10, "FL-Atlantic"),
    (26.70, -80.03, "FL-Atlantic"), (27.20, -80.15, "FL-Atlantic"), (27.65, -80.35, "FL-Atlantic"),
    (28.45, -80.55, "FL-Atlantic"), (29.20, -80.98, "FL-Atlantic"), (29.90, -81.27, "FL-Atlantic"),
    (30.35, -81.40, "FL-Atlantic"), (30.67, -81.45, "FL-Atlantic"),
    (31.00, -81.40, "GA-SC-NC"), (32.00, -80.85, "GA-SC-NC"), (32.20, -80.70, "GA-SC-NC"), (32.75, -79.85, "GA-SC-NC"),
    (33.30, -79.20, "GA-SC-NC"), (33.70, -78.90, "GA-SC-NC"), (33.85, -77.95, "GA-SC-NC"), (34.40, -77.60, "GA-SC-NC"),
    (34.60, -76.55, "GA-SC-NC"), (35.25, -75.52, "GA-SC-NC"), (35.95, -75.62, "GA-SC-NC"), (36.40, -75.80, "GA-SC-NC"),
    (36.55, -75.87, "GA-SC-NC"),
]

# hour codes (uint8); 0 = observed
CODES = {1: "NOROW", 2: "NOWIND", 3: "QCERR", 4: "RANGE", 5: "NOFILE"}
NOROW, NOWIND, QCERR, RANGE, NOFILE = 1, 2, 3, 4, 5


def _ix(ts) -> int:
    """Grid index of a timestamp (hours since GRID_START)."""
    return int((pd.Timestamp(ts) - GRID_START) / HOUR)


N = _ix(GRID_END) + 1  # 227,928
_START_MIN = np.datetime64(GRID_START.to_datetime64(), "m")


# ---------------------------------------------------------------- network

def _http_get(url: str, tries: int = 6, timeout: int = 180) -> bytes | None:
    """Bytes of ``url``; None on 404 (a station-year that does not exist). Exponential back-off on 429/5xx and
    on connection errors; honours Retry-After."""
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as f:
                return f.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code not in (429, 500, 502, 503, 504) or k == tries - 1:
                raise
            wait = e.headers.get("Retry-After") if e.headers else None
            time.sleep(float(wait) if wait and wait.isdigit() else min(20 * 2 ** k, 300))
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if k == tries - 1:
                raise
            time.sleep(min(10 * 2 ** k, 300))
    raise RuntimeError(url)


def _fetch(raw_dir: Path, url: str, get, rel: str) -> Path | None:
    """Cached download to ``raw_dir/rel``; a 404 leaves ``<rel>.404`` so it is not asked again. None if absent."""
    dest = raw_dir / rel
    if dest.exists():
        return dest
    miss = dest.with_name(dest.name + ".404")
    if miss.exists():
        return None
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = get(url)
    if data is None:
        miss.write_bytes(b"")
        return None
    part = dest.with_name(dest.name + ".part")
    part.write_bytes(data)
    part.replace(dest)
    return dest


# ---------------------------------------------------------------- geography

def _xy(lat, lon, lat0):
    """Local equirectangular km."""
    return np.asarray(lon) * 111.32 * np.cos(np.radians(lat0)), np.asarray(lat) * 110.57


def coast_position(lat: float, lon: float) -> tuple[float, float, str]:
    """(distance to the coast polyline in km, signed: positive = land side, segment label of the nearest leg)."""
    px, py = _xy(lat, lon, lat)
    best = (np.inf, 0.0, "")
    for (la, lo, seg), (lb, lob, _) in zip(COAST[:-1], COAST[1:]):
        ax, ay = _xy(la, lo, lat)
        bx, by = _xy(lb, lob, lat)
        dx, dy = bx - ax, by - ay
        t = float(np.clip(((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy), 0, 1))
        d = float(np.hypot(px - (ax + t * dx), py - (ay + t * dy)))
        if d < best[0]:
            cross = dx * (py - ay) - dy * (px - ax)
            best = (d, d if cross >= 0 else -d, seg)
    return best[0], best[1], best[2]


def _haversine_km(a, b) -> float:
    la1, lo1, la2, lo2 = map(np.radians, (a[0], a[1], b[0], b[1]))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return float(2 * 6371.0 * np.arcsin(np.sqrt(h)))


# ---------------------------------------------------------------- station list, pre-screen

def _read_station_list(raw_dir: Path, get) -> pd.DataFrame:
    p = _fetch(raw_dir, STATION_LIST_URL, get, "ghcnh-station-list.csv")
    if p is None:
        raise FileNotFoundError(STATION_LIST_URL)
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    return df.rename(columns={"GHCN_ID": "id", "LATITUDE": "lat", "LONGITUDE": "lon", "ELEVATION": "elev",
                              "STATE": "state", "NAME": "name", "WMO_ID": "wmo", "ICAO": "icao"})


def _candidates(stations: pd.DataFrame) -> list[dict]:
    """US WBAN-network stations with an ICAO id, on land within MAX_COAST_KM of the coast polyline, not a
    platform. Sorted by id. The forced stations are always candidates."""
    out = []
    for r in stations.itertuples(index=False):
        if not r.id.startswith("USW") or not r.icao:
            continue
        try:
            lat, lon, elev = float(r.lat), float(r.lon), float(r.elev)
        except ValueError:
            continue
        forced = r.id in FORCED
        if not forced and (r.state not in STATES or NOT_A_STATION.search(r.name) or elev >= 200):
            continue
        d, signed, seg = coast_position(lat, lon)
        if not forced and (d > MAX_COAST_KM or signed < -OFFSHORE_TOL_KM):
            continue
        out.append({"id": r.id, "icao": r.icao, "name": r.name.strip(), "state": r.state, "lat": lat, "lon": lon,
                    "elev": elev, "wmo": r.wmo, "wban": r.id[-5:], "segment": seg, "coast_km": round(signed, 1)})
    out.sort(key=lambda c: c["id"])
    missing = set(FORCED) - {c["id"] for c in out}
    if missing:
        raise ValueError(f"forced stations not in the station list: {sorted(missing)}")
    return out


def _inventory_screen(raw_dir: Path, get, ids: set[str]) -> dict[str, float]:
    """Share of the 312 months of 2000-2025 with >= INV_MIN_REPORTS reports, from ghcnh-inventory.txt (reports per
    month; 93 MB for all stations, read once). A pre-screen only: the selection rule is on observed hours."""
    p = _fetch(raw_dir, INVENTORY_URL, get, "ghcnh-inventory.txt")
    if p is None:
        raise FileNotFoundError(INVENTORY_URL)
    good = dict.fromkeys(ids, 0)
    with open(p, encoding="utf8", errors="replace") as f:
        next(f)
        for line in f:
            sid = line[:11]
            if sid not in good:
                continue
            parts = line.split()
            if len(parts) != 14 or not parts[1].isdigit() or not (YEARS[0] <= int(parts[1]) <= YEARS[-1]):
                continue
            good[sid] += sum(int(v) >= INV_MIN_REPORTS for v in parts[2:])
    return {k: v / (12 * len(YEARS)) for k, v in good.items()}


def _usaf_map(raw_dir: Path, get) -> dict[str, str]:
    """WBAN -> USAF from isd-history.csv (the latest period of each WBAN with a real USAF number)."""
    p = _fetch(raw_dir, ISD_HISTORY_URL, get, "isd-history.csv")
    if p is None:
        return {}
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    df = df[(df["USAF"] != "999999") & (df["WBAN"] != "99999")].sort_values("END")
    return dict(zip(df["WBAN"], df["USAF"]))  # last (latest END) wins


# ---------------------------------------------------------------- reports -> hours

_COLS = ["DATE", "ELEVATION", "wind_speed", "wind_speed_Quality_Code", "sea_level_pressure", "station_level_pressure"]


def reduce_reports(df: pd.DataFrame) -> pd.DataFrame:
    """Report table: minutes since GRID_START, wind (m/s, NaN if missing or dropped), wdrop (0 none, QCERR, RANGE),
    slp (hPa, repaired), slp_fixed (bool), wqc (the wind quality code, for the meta)."""
    ts = pd.to_datetime(df["DATE"], format="%Y-%m-%dT%H:%M:%S")
    tmin = (ts.to_numpy().astype("datetime64[m]") - _START_MIN).astype(np.int64)
    wind = pd.to_numeric(df["wind_speed"], errors="coerce").to_numpy(np.float64, copy=True)
    qc = df["wind_speed_Quality_Code"].astype("object").where(df["wind_speed_Quality_Code"].notna(), "").to_numpy()
    wdrop = np.zeros(len(df), np.uint8)
    bad_range = np.isfinite(wind) & ((wind < 0) | (wind > WIND_MAX))
    bad_qc = np.isfinite(wind) & np.isin(qc, ["3", "7"]) & ~bad_range
    wdrop[bad_range] = RANGE
    wdrop[bad_qc] = QCERR
    wind[bad_range | bad_qc] = np.nan
    slp = pd.to_numeric(df["sea_level_pressure"], errors="coerce").to_numpy(np.float64, copy=True)
    stn = pd.to_numeric(df["station_level_pressure"], errors="coerce").to_numpy(np.float64)
    elev = pd.to_numeric(df["ELEVATION"], errors="coerce").to_numpy(np.float64)
    with np.errstate(invalid="ignore"):
        excess = slp - stn * np.exp(elev / 8400.0)
        fixed = np.isfinite(excess) & (excess > 85) & (excess < 115)
        slp[fixed] -= 100.0
        slp[(slp < SLP_RANGE[0]) | (slp > SLP_RANGE[1])] = np.nan
    return pd.DataFrame({"t": tmin, "wind": wind, "wdrop": wdrop, "slp": slp, "slp_fixed": fixed, "wqc": qc})


def hourly(rep: pd.DataFrame, nofile_years=()) -> dict:
    """Capture rule on a report table (sorted by file order, any years): wind, slp (float64 NaN-filled, length N),
    code (uint8 per hour, 0 = observed) and counts."""
    t = rep["t"].to_numpy()
    h = -(-t // 60)                      # ceil to the hour label
    dist = h * 60 - t                    # minutes before the label
    inwin = (dist <= 10) & (h >= 0) & (h < N)
    order = np.arange(len(rep))

    def pick(vals, mask):
        sel = inwin & mask
        idx = np.flatnonzero(sel)
        o = idx[np.lexsort((order[idx], dist[idx], h[idx]))]
        hh = h[o]
        first = np.unique(hh, return_index=True)[1]
        out = np.full(N, np.nan)
        out[hh[first]] = vals[o[first]]
        return out

    wind_v = rep["wind"].to_numpy()
    slp_v = rep["slp"].to_numpy()
    wind = pick(wind_v, np.isfinite(wind_v))
    slp = pick(slp_v, np.isfinite(slp_v))
    code = np.zeros(N, np.uint8)
    has_row = np.zeros(N, bool)
    has_row[h[inwin]] = True
    drop = rep["wdrop"].to_numpy()
    for c in (RANGE, QCERR):             # QCERR wins when both kinds are present
        m = inwin & (drop == c)
        d = np.zeros(N, bool)
        d[h[m]] = True
        code[d] = c
    miss = ~np.isfinite(wind)
    code[miss & (code == 0) & has_row] = NOWIND
    code[miss & ~has_row] = NOROW
    code[~miss] = 0
    for y in nofile_years:
        a, b = _ix(f"{y}-01-01"), _ix(f"{y + 1}-01-01")
        sl = code[a:b]
        sl[sl == NOROW] = NOFILE
    return {"wind": wind, "slp": slp, "code": code, "n_reports": len(rep),
            "n_wind_range_dropped": int(((drop == RANGE) & inwin).sum()),
            "n_wind_qc_dropped": int(((drop == QCERR) & inwin).sum()),
            "n_slp_repaired": int(rep["slp_fixed"].to_numpy().sum())}


def runs(code: np.ndarray, min_len: int = 1) -> list[list]:
    """[start grid index, length, code name] for each maximal run of one code != 0, length >= min_len."""
    out = []
    ch = np.flatnonzero(np.diff(code, prepend=0, append=0) != 0)
    for a, b in zip(ch[:-1], ch[1:]):
        if code[a] and b - a >= min_len:
            out.append([int(a), int(b - a), CODES[int(code[a])]])
    return out


def _station_hourly(raw_dir: Path, get, gid: str) -> dict:
    """Download (cached) the 26 station-year files of one station and reduce them to the hourly grid."""
    urls = {y: YEAR_URL.format(year=y, gid=gid) for y in YEARS}
    rel = {y: f"by-year/{y}/GHCNh_{gid}_{y}.parquet" for y in YEARS}
    with ThreadPoolExecutor(DOWNLOAD_THREADS) as ex:
        paths = dict(zip(YEARS, ex.map(lambda y: _fetch(raw_dir, urls[y], get, rel[y]), YEARS)))
    frames, nofile, wqc = [], [], {}
    for y in YEARS:
        if paths[y] is None:
            nofile.append(y)
            continue
        df = pd.read_parquet(paths[y], columns=_COLS)
        r = reduce_reports(df)
        for k, v in zip(*np.unique(r["wqc"].to_numpy(), return_counts=True)):
            wqc[str(k)] = wqc.get(str(k), 0) + int(v)
        frames.append(r)
    rep = pd.concat(frames, ignore_index=True) if frames else reduce_reports(pd.DataFrame({c: [] for c in _COLS}))
    rep = rep.sort_values("t", kind="stable", ignore_index=True)
    res = hourly(rep, nofile)
    res["nofile_years"] = nofile
    res["wind_qc_counts"] = dict(sorted(wqc.items()))
    res["coverage"] = float(np.isfinite(res["wind"]).mean())
    return res


# ---------------------------------------------------------------- selection

def _select(raw_dir: Path, get):
    stations = _read_station_list(raw_dir, get)
    cands = _candidates(stations)
    inv = _inventory_screen(raw_dir, get, {c["id"] for c in cands})
    by_id = {c["id"]: c for c in cands}
    log, results = {}, {}

    def evaluate(cid, keep_always):
        r = _station_hourly(raw_dir, get, cid)
        log[cid] = {"coverage": round(r["coverage"], 4), "nofile_years": r["nofile_years"]}
        if keep_always or r["coverage"] >= MIN_COVERAGE:
            results[cid] = r
        return r["coverage"]

    chosen = []
    for cid in sorted(FORCED):
        cov = evaluate(cid, True)
        if cov < FORCED_MIN_COVERAGE:
            raise ValueError(f"forced station {cid}: coverage {cov:.2f} < {FORCED_MIN_COVERAGE}")
        chosen.append(cid)
    count = {s: 0 for s in SEGMENTS}
    for cid in chosen:
        count[by_id[cid]["segment"]] += 1
    queues, screened_out = {}, []
    for k, seg in enumerate(SEGMENTS):
        pool = [c["id"] for c in cands if c["segment"] == seg and c["id"] not in FORCED]
        ok = [i for i in pool if inv.get(i, 0.0) >= INV_MIN_SHARE]
        screened_out += [i for i in pool if i not in ok]
        perm = np.random.default_rng([SEED, k]).permutation(len(ok))
        queues[seg] = deque(ok[j] for j in perm)
    skipped_close = []
    while len(chosen) < N_STATIONS:
        open_ = [s for s in SEGMENTS if queues[s]]
        if not open_:
            raise ValueError(f"only {len(chosen)} stations pass the selection rule, need {N_STATIONS}")
        seg = min(open_, key=lambda s: (count[s], SEGMENTS.index(s)))
        while queues[seg]:
            cid = queues[seg].popleft()
            c = by_id[cid]
            if any(_haversine_km((c["lat"], c["lon"]), (by_id[o]["lat"], by_id[o]["lon"])) < MIN_SEPARATION_KM
                   for o in chosen):
                skipped_close.append(cid)
                continue
            if evaluate(cid, False) >= MIN_COVERAGE:
                chosen.append(cid)
                count[seg] += 1
                break
    chosen.sort(key=lambda i: (SEGMENTS.index(by_id[i]["segment"]), i))
    usaf = _usaf_map(raw_dir, get)
    entities = []
    for cid in chosen:
        c = dict(by_id[cid])
        c["usaf"] = usaf.get(c["wban"])
        entities.append(c)
    return {"entities": entities, "results": {i: results[i] for i in chosen}, "log": log, "n_candidates": len(cands),
            "n_candidates_by_segment": {s: sum(c["segment"] == s for c in cands) for s in SEGMENTS},
            "n_screened_out_by_inventory": len(screened_out), "skipped_close": skipped_close,
            "inventory_share": {i: round(inv[i], 3) for i in inv if i in log}, "count": dict(count)}


_MEMO: dict = {}


def _build_all(raw_dir, _get=None):
    raw_dir = Path(raw_dir)
    key = str(raw_dir.resolve())
    if _get is None and key in _MEMO:
        return _MEMO[key]
    raw_dir.mkdir(parents=True, exist_ok=True)
    sel = _select(raw_dir, _get or _http_get)
    ents = sel["entities"]
    res = sel["results"]
    wind = [res[e["id"]]["wind"] for e in ents]
    slp = [res[e["id"]]["slp"] for e in ents]
    split = {k: [_ix(a), min(_ix(b), N)] for k, (a, b) in SPLITS.items()}
    codes_names = list(CODES.values())

    def share(y, a, b):
        return float(np.isnan(y[a:b]).mean())

    per_entity = []
    for e, y, s in zip(ents, wind, slp):
        r = res[e["id"]]
        code = r["code"]
        cnt = {n: int((code == k).sum()) for k, n in CODES.items()}
        per_entity.append({
            "coverage": round(r["coverage"], 4), "hours_by_code": cnt,
            "hours_by_code_by_split": {sp: {n: int((code[a:b] == k).sum()) for k, n in CODES.items()}
                                       for sp, (a, b) in split.items()},
            "nofile_years": r["nofile_years"], "n_reports": r["n_reports"],
            "wind_qc_counts": r["wind_qc_counts"], "n_wind_range_dropped": r["n_wind_range_dropped"],
            "n_wind_qc_dropped": r["n_wind_qc_dropped"], "n_slp_repaired": r["n_slp_repaired"],
            "slp_nan_share": share(s, 0, N)})
    base = {"freq": "1h", "start": str(GRID_START), "end": str(GRID_END), "time_zone": "UTC", "split_index": split,
            "split_note": "half-open [start, end) grid indices; calibration 2000-2016, val 2017-2019, test 2020-2025",
            "n_hours": N, "single_source": False}
    meta = {
        "name": NAME, "entities": [e["id"] for e in ents], "entity_names": [e["name"] for e in ents],
        "icao": [e["icao"] for e in ents], "usaf": [e["usaf"] for e in ents], "wban": [e["wban"] for e in ents],
        "wmo_id": [e["wmo"] or None for e in ents], "state": [e["state"] for e in ents],
        "lat": [e["lat"] for e in ents], "lon": [e["lon"] for e in ents], "elevation_m": [e["elev"] for e in ents],
        "segment": [e["segment"] for e in ents], "segments": SEGMENTS, "distance_to_coast_km": [e["coast_km"] for e in ents],
        **base,
        "stamp": "instantaneous reading at the hour label: the report closest to HH:00 within [HH:00 - 10 min, HH:00] "
                 "(ISD-Lite capture rule applied to GHCNh); not an hourly mean; wind and pressure chosen separately",
        "units": "m s-1 (wind_speed, GHCNh native, no scale factor; 0.0 = calm is a value)",
        "raw_nan_share": float(np.mean([np.isnan(y).mean() for y in wind])),
        "raw_nan_share_by_period": {sp: float(np.mean([share(y, a, b) for y in wind])) for sp, (a, b) in split.items()},
        "selection": {
            "rule": f"candidates = GHCNh stations with id USW* (WBAN network) and an ICAO id, state in {sorted(STATES)}, "
                    f"elevation < 200 m, name not a platform/offshore/buoy, within {MAX_COAST_KM:.0f} km of the coast "
                    f"polyline on the land side (tolerance {OFFSHORE_TOL_KM:.0f} km seaward); forced stations always in "
                    f"(coverage >= {FORCED_MIN_COVERAGE:.0%}); pre-screen on ghcnh-inventory.txt (>= {INV_MIN_SHARE:.0%} of "
                    f"the 312 months with >= {INV_MIN_REPORTS} reports); per segment a seeded permutation of the "
                    f"pre-screened candidates; the next station is always taken from the segment with the fewest "
                    f"chosen so far (ties: segment order), skipping stations < {MIN_SEPARATION_KM:.0f} km from a "
                    f"chosen one and stations with < {MIN_COVERAGE:.0%} of the {N} grid hours observed; until "
                    f"{N_STATIONS}. Walking the permutation until one passes equals drawing uniformly from the "
                    f"passing pool.",
            "n": N_STATIONS, "seed": SEED, "seed_per_segment": "np.random.default_rng([seed, segment index])",
            "min_coverage": MIN_COVERAGE, "forced": FORCED, "n_candidates": sel["n_candidates"],
            "n_candidates_by_segment": sel["n_candidates_by_segment"],
            "n_screened_out_by_inventory": sel["n_screened_out_by_inventory"], "skipped_too_close": sel["skipped_close"],
            "evaluated": sel["log"], "inventory_share_evaluated": sel["inventory_share"],
            "chosen_per_segment": sel["count"], "coast_polyline_vertices": len(COAST)},
        "missing_runs": {"format": f"per entity: [start grid index, length, code]; runs of >= {MIN_RUN_STORED} hours "
                                   f"with no wind value (shorter runs are only counted in per_entity.hours_by_code)",
                         "codes": {"NOROW": "no report in the capture window (row absent)",
                                   "NOWIND": "a row exists in the window, wind field null",
                                   "QCERR": "wind flagged legacy-erroneous (quality 3/7) and dropped",
                                   "RANGE": f"wind outside [0, {WIND_MAX:.0f}] m/s and dropped",
                                   "NOFILE": "station-year file absent (404)"},
                         "min_run_stored": MIN_RUN_STORED,
                         "by_entity": {e["id"]: runs(res[e["id"]]["code"], MIN_RUN_STORED) for e in ents}},
        "per_entity": dict(zip([e["id"] for e in ents], per_entity)),
        "lost_hour_coding": "GHCNh has no numeric missing code (empty field). A lost hour is either an absent row "
                            "(NOROW: KPAM Michael) or a row with a null wind (NOWIND: KLCH and KCWF Laura, where the "
                            "barometer kept reporting). Both occur.",
        "hourly_rule": "ISD-Lite capture window; see stamp",
        "source": {"product": "GHCNh v1.1.0, by-year Parquet", "url_pattern": YEAR_URL, "station_list": STATION_LIST_URL,
                   "inventory": INVENTORY_URL, "usaf_from": ISD_HISTORY_URL,
                   "isd_lite_status": "NCEI /pub URL redirects (301) to s3://noaa-isd-pds; 2025 files last written "
                                      "2025-08-30, no 2026 directory: frozen, not used"},
        "licence": "NOAA NCEI data are U.S. government works, no use restrictions [to verify: GHCNh documentation "
                   "states no licence text; NCEI 'Data Access / Use Policy' page not read]",
    }
    smeta = {
        "name": NAME + "_shadow", "entities": meta["entities"], **base,
        "variable": "sea_level_pressure, same report-selection rule as the wind (closest to HH:00 in [-10 min, 0])",
        "units": "hPa", "stamp": meta["stamp"],
        "slp_repair": "reports whose sea-level pressure exceeds exp(elevation/8400) x station pressure by 85-115 hPa "
                      "get -100 hPa (METAR decoder artefact below 960 hPa); values outside "
                      f"{SLP_RANGE} are NaN",
        "n_slp_repaired": [p["n_slp_repaired"] for p in per_entity],
        "raw_nan_share": float(np.mean([np.isnan(s).mean() for s in slp])),
        "raw_nan_share_by_period": {sp: float(np.mean([share(s, a, b) for s in slp])) for sp, (a, b) in split.items()},
        "source": meta["source"], "licence": meta["licence"]}
    out = (wind, slp, meta, smeta)
    if _get is None:
        _MEMO[key] = out
    return out


def build(raw_dir, _get=None):
    wind, _, meta, _ = _build_all(raw_dir, _get)
    return wind, meta


def build_shadow(raw_dir, _get=None):
    """Sea-level pressure (hPa) of the same stations on the same grid."""
    _, slp, _, smeta = _build_all(raw_dir, _get)
    return slp, smeta
