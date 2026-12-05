"""D1: hydrology, hourly USGS streamflow of ~200 US basins (plan.md §9.1, real-world MNAR).

Sources (all checked 2026-12-05 unless marked [to verify]):
  * 1990-2024: CAMELSH "Hourly2" observed streamflow (Tran et al., Sci. Data 12:1307, 2025,
    doi:10.1038/s41597-025-05612-6), Zenodo record 16729675 (doi:10.5281/zenodo.16729675), CC BY 4.0.
    ``Hourly2.zip`` (4.18 GB) holds ``Hourly2/<gauge>_hourly.nc``, 5,767 NetCDF4 files, 1980-01-01 00:00 to
    2024-12-31 23:00 UTC (394,488 h), variables ``streamflow`` (m3 s-1), ``water_level`` (m), ``time``
    ("hours since 1980-01-01 00:00:00"). Missing = NaN. There are NO reason codes in CAMELSH.
  * 2025-11-01 to 2026-10-31: USGS Water Data API (OGC API, collection ``continuous``, parameter 00060),
    ``https://api.waterdata.usgs.gov/ogcapi/v1``. Optional key from $USGS_API_KEY, polite paging and back-off.
  * Shadow: CAMELSH NLDAS-2 forcing, variable ``Rainf`` (hourly basin-mean precipitation, kg m-2 = mm per
    hour), inside the 7z archives of Zenodo records 15066778 (``timeseries.7z``, 3,166 observed basins) and
    15070091 (``timeseries_nonobs.7z``). Read by HTTP range requests, nothing is stored but the 200 basins.

Hourly rule, derived by comparison with the API (all 8,721 hours of Watauga 2023, Nolichucky 2024-09-26/27):
CAMELSH Hourly2 = the instantaneous reading stamped exactly HH:00 UTC (not the hourly mean; the mean agrees
for 67% of hours). An hour without a HH:00 reading, or with a null value, is NaN. The same rule is used for
the API period so that both parts of a series are one process. Unit conversion ft3/s to m3/s uses 0.0283168,
the constant in the CAMELSH code (github.com/vinhngoctran/CAMELSH, functions/datatransform.m).

Grid: UTC, hour-start labels, 1990-01-01 00:00 to 2026-10-31 23:00 (322,872 h). CAMELSH ends 2024-12-31, the
API period starts 2025-11-01, so 2025-01-01 to 2025-10-31 is an EXCLUDED INTERIM (all NaN by construction,
not real missingness): ``meta["split_index"]["excluded_interim"]``.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

NAME = "d01_camelsh"
HOUR = pd.Timedelta(hours=1)
GRID_START = pd.Timestamp("1990-01-01 00:00")
GRID_END = pd.Timestamp("2026-10-31 23:00")
CAMELSH_END = pd.Timestamp("2024-12-31 23:00")  # last hour of CAMELSH
POST_START = pd.Timestamp("2025-11-01 00:00")
SPLITS = {  # half-open [start, end) in time
    "calibration": ("1990-01-01", "2015-01-01"), "val": ("2015-01-01", "2020-01-01"),
    "test": ("2020-01-01", "2025-01-01"), "excluded_interim": ("2025-01-01", "2025-11-01"),
    "post_release": ("2025-11-01", "2026-11-01")}

ZENODO = "https://zenodo.org/records/{rec}/files/{name}?download=1"
HOURLY_ZIP = {"url": ZENODO.format(rec=16729675, name="Hourly2.zip"), "size": 4176462827,
              "md5": "8bab1c99329db3fa6b1b6cb464a2a573"}
FORCING_7Z = {"obs": ZENODO.format(rec=15066778, name="timeseries.7z"),
              "nonobs": ZENODO.format(rec=15070091, name="timeseries_nonobs.7z")}
API = "https://api.waterdata.usgs.gov/ogcapi/v1"
USER_AGENT = "mnarfm-d01-builder/0.1 (research data builder)"
# Optional api.data.gov key for the Water Data API (its docs recommend one; robots.txt disallows anonymous
# crawling of the items path). Read from the environment only (a GitHub Actions secret), never stored.
# Header name X-Api-Key [to verify against the API docs on the first keyed run]
API_KEY_ENV = "USGS_API_KEY"
API_PAUSE_S = 1.0
CFS_TO_CMS = 0.0283168
SQMI_TO_KM2 = 2.589988

N_BASINS = 200
SEED = 1990
MIN_COVERAGE = 0.80  # observed share of the 306,816 hours of 1990-01-01..2024-12-31
PRIORITY_MIN_COVERAGE = 0.50
FORCED = {"03465500": "Nolichucky River at Embreeville TN: destroyed by Hurricane Helene, record ended at the "
                      "flood peak 2024-09-27 [verified: usgs.gov news 'usgs-collecting-flood-data-and-repairing-"
                      "streamgages-damaged-hurricane'; API: value null, qualifier RATINGDEV from 2024-09-27 15:30]"}
PRIORITY = {  # included when coverage >= PRIORITY_MIN_COVERAGE; reasons are notes, not verified claims
    "08171000": "Blanco River at Wimberley TX, May 2015 flood: gauge failed near 40 ft, crest 44.9 ft / 175,000 "
                "cfs estimated [to verify: Wikipedia and NWS summaries only, no USGS primary source read]",
    "03466500": "Nolichucky River below Nolichucky Dam TN, Helene: stilling well damaged, radar gauge retrofitted "
                "[verified: usgs.gov news above]; regulated river"}
EVENT_WINDOWS = {  # gauge -> (first, last) day, UTC: fetch the API qualifiers for the failure itself
    "03465500": ("2024-09-26", "2024-10-05"), "08171000": ("2015-05-22", "2015-05-27"),
    "03466500": ("2024-09-26", "2024-10-05")}


def _ix(ts) -> int:
    """Grid index of a timestamp (hours since GRID_START)."""
    return int((pd.Timestamp(ts) - GRID_START) / HOUR)


N = _ix(GRID_END) + 1
CAMELSH_N = _ix(CAMELSH_END) + 1  # 306,816 hours of 1990-2024


# ---------------------------------------------------------------- network helpers

def _open(url, headers=None, timeout=120):
    extra = {}
    if url.startswith(API) and os.environ.get(API_KEY_ENV):
        extra["X-Api-Key"] = os.environ[API_KEY_ENV]
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **extra, **(headers or {})})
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
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if k == tries - 1:
                raise
            time.sleep(min(10 * 2 ** k, 300))
    raise RuntimeError(what)


def _http_json(url: str) -> dict:
    def go():
        with _open(url) as f:
            return json.loads(f.read())
    return _retry(go, what=url)


def _download(url: str, dest: Path, size: int | None = None, md5: str | None = None) -> None:
    """Resumable download to ``dest`` (via ``dest.part``); verifies size and md5 when given."""
    dest = Path(dest)
    if dest.exists():
        return
    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(50):
        have = part.stat().st_size if part.exists() else 0
        if size is not None and have >= size:
            break

        def go(have=have):
            with _open(url, {"Range": f"bytes={have}-"} if have else None) as f:
                resume = bool(have) and f.status == 206  # a server that ignores Range sends 200: restart
                with open(part, "ab" if resume else "wb") as o:
                    while chunk := f.read(1 << 20):
                        o.write(chunk)
        _retry(go, what=url)
        if size is None:
            break
    else:
        raise RuntimeError(f"{url}: download did not complete")
    if size is not None and part.stat().st_size != size:
        raise RuntimeError(f"{dest.name}: {part.stat().st_size} bytes, expected {size}")
    if md5:
        h = hashlib.md5()
        with open(part, "rb") as f:
            while chunk := f.read(1 << 24):
                h.update(chunk)
        if h.hexdigest() != md5:
            part.unlink()
            raise RuntimeError(f"{dest.name}: md5 {h.hexdigest()} != {md5}")
    part.replace(dest)


class _HttpRangeFile(io.RawIOBase):
    """Read-only seekable file over HTTP Range requests with a 16 MB block cache (Zenodo honours Range)."""

    BLOCK = 16 << 20

    def __init__(self, url):
        self.url, self.pos, self.n_requests, self._cache = url, 0, 0, {}
        with _open(url, {"Range": "bytes=0-0"}) as f:
            self.size = int(f.headers["Content-Range"].split("/")[1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def _block(self, b):
        if b not in self._cache:
            if len(self._cache) >= 2:
                self._cache.pop(next(iter(self._cache)))
            s, e = b * self.BLOCK, min((b + 1) * self.BLOCK, self.size) - 1

            def go():
                with _open(self.url, {"Range": f"bytes={s}-{e}"}) as f:
                    return f.read()
            self._cache[b] = _retry(go, what=f"{self.url} {s}-{e}")
            self.n_requests += 1
        return self._cache[b]

    def read(self, n=-1):
        n = self.size - self.pos if n is None or n < 0 else min(n, self.size - self.pos)
        out = []
        while n > 0:
            b = self.pos // self.BLOCK
            blk = self._block(b)
            o = self.pos - b * self.BLOCK
            chunk = blk[o:o + n]
            out.append(chunk)
            self.pos += len(chunk)
            n -= len(chunk)
        return b"".join(out)

    def readinto(self, buf):
        d = self.read(len(buf))
        buf[:len(d)] = d
        return len(d)


def _open_binary(ref):
    """URL -> range file; local path -> ordinary file (used by the offline tests)."""
    return _HttpRangeFile(ref) if str(ref).startswith("http") else open(ref, "rb")


# ---------------------------------------------------------------- NetCDF

def _read_nc(data: bytes, want: tuple[str, ...]) -> tuple[pd.DatetimeIndex, dict[str, np.ndarray]]:
    """NetCDF4/HDF5 (real files, h5py) or NetCDF3 (scipy; used by the tests) -> (UTC times, variables).

    The time variable is ``time`` (Hourly2) or ``DateTime`` (forcing), "hours since <origin>". Fill values
    (|x| > 1e30, netCDF default 9.97e36) become NaN."""
    if data[:4] == b"\x89HDF":
        import h5py

        f = h5py.File(io.BytesIO(data), "r")
        get = lambda k: f[k][:]  # noqa: E731
        units = lambda k: f[k].attrs["units"]  # noqa: E731
        keys = set(f.keys())
        close = f.close
    else:
        from scipy.io import netcdf_file

        f = netcdf_file(io.BytesIO(data), mmap=False)
        get = lambda k: np.array(f.variables[k][:])  # noqa: E731
        units = lambda k: f.variables[k].units  # noqa: E731
        keys = set(f.variables)
        close = f.close
    tk = next(k for k in ("time", "DateTime") if k in keys)
    u = units(tk)
    u = u.decode() if isinstance(u, bytes) else str(u)
    m = re.fullmatch(r"hours since (\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d)", u.strip())
    if not m:
        raise ValueError(f"unsupported time units {u!r}")
    times = pd.Timestamp(m.group(1)) + pd.to_timedelta(np.asarray(get(tk), np.float64), unit="h")
    out = {}
    for k in want:
        v = np.asarray(get(k), np.float64)
        v[np.abs(v) > 1e30] = np.nan
        out[k] = v
    close()
    return pd.DatetimeIndex(times), out


def _to_grid(times: pd.DatetimeIndex, values: np.ndarray, start, n) -> np.ndarray:
    """Place hourly ``values`` stamped ``times`` on the grid [start, start + n h); outside = NaN."""
    out = np.full(n, np.nan)
    ix = np.asarray((times - pd.Timestamp(start)) / HOUR).astype(np.int64)
    ok = (ix >= 0) & (ix < n)
    out[ix[ok]] = np.asarray(values)[ok]
    return out


# ---------------------------------------------------------------- Water Data API

def _fetch_features(params: dict, collection: str = "continuous", get=None) -> list[dict]:
    """All features of an items query, following ``rel=next`` links (cursor paging), politely."""
    get = get or _http_json
    url = f"{API}/collections/{collection}/items?" + urllib.parse.urlencode(params, safe=",:/")
    feats = []
    while url:
        page = get(url)
        feats += page.get("features", [])
        url = next((li["href"] for li in page.get("links", []) if li.get("rel") == "next"), None)
        if url:
            time.sleep(API_PAUSE_S)
    return feats


def hourly_from_rows(features: list[dict], start, n: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """API ``continuous`` features -> (m3/s on [start, start+n h), reason code per hour, info).

    HH:00:00 readings only (see module docstring). Code per NaN hour: "|"-joined qualifiers of the HH:00 row
    (e.g. RATINGDEV, Ice, Eqp), "NULL" if the row has a null value and no qualifier, "NOROW" if the source
    has no HH:00 row; None for valid hours. If a gauge has several time series the one with most valid
    HH:00 values is used."""
    vals = np.full(n, np.nan)
    codes = np.full(n, None, dtype=object)
    has_row = np.zeros(n, bool)
    info = {"n_rows": len(features), "n_valid_hours": 0, "n_provisional": 0, "time_series_ids": [], "statistic_ids": []}
    if not features:
        codes[:] = "NOROW"
        return vals, codes, info
    pr = [f["properties"] for f in features]
    # ISO8601: the API mixes whole-second and fractional stamps ("2025-11-03T15:45:00.203000+00:00", R012)
    t = pd.DatetimeIndex(pd.to_datetime([p["time"] for p in pr], utc=True, format="ISO8601")).tz_convert(None)
    top = (t.minute == 0) & (t.second == 0)  # sub-second jitter on a HH:00:00 reading still counts as HH:00
    tsid = np.array([p.get("time_series_id") or "" for p in pr])
    info["time_series_ids"] = sorted(set(tsid.tolist()))
    info["statistic_ids"] = sorted({p.get("statistic_id") or "" for p in pr})
    if len(info["time_series_ids"]) > 1:
        score = {s: sum(1 for p, tp, ts in zip(pr, top, tsid) if ts == s and tp and p.get("value") is not None)
                 for s in info["time_series_ids"]}
        keep = max(sorted(score), key=lambda s: score[s])
    else:
        keep = info["time_series_ids"][0]
    ix = np.asarray((t - pd.Timestamp(start)) / HOUR).astype(np.int64)
    for p, i, tp, ts in zip(pr, ix, top, tsid):
        if not tp or ts != keep or i < 0 or i >= n:
            continue
        has_row[i] = True
        if p.get("value") is None:
            vals[i] = np.nan
            q = p.get("qualifier")
            codes[i] = "|".join(q) if q else "NULL"
        else:
            vals[i] = float(p["value"]) * CFS_TO_CMS
            codes[i] = None
            info["n_provisional"] += p.get("approval_status") == "Provisional"
    codes[~has_row] = "NOROW"
    info["n_valid_hours"] = int(np.isfinite(vals).sum())
    return vals, codes, info


def fetch_api_hourly(gauge: str, first, last, get=None) -> tuple[np.ndarray, np.ndarray, dict]:
    """Discharge (m3/s), reason codes and info for the whole days ``first``..``last`` (UTC, inclusive)."""
    start = pd.Timestamp(first)
    end = pd.Timestamp(last) + pd.Timedelta(days=1)
    n = int((end - start) / HOUR)
    params = {"f": "json", "monitoring_location_id": f"USGS-{gauge}", "parameter_code": "00060",
              "time": f"{start:%Y-%m-%dT%H:%M:%SZ}/{end - pd.Timedelta(seconds=1):%Y-%m-%dT%H:%M:%SZ}",
              "limit": 50000, "skipGeometry": "true",
              "properties": "time,value,qualifier,approval_status,time_series_id,statistic_id"}
    return hourly_from_rows(_fetch_features(params, get=get), start, n)


def _locations(raw_dir: Path, gauges: list[str], get=None) -> dict[str, dict]:
    """huc / lat / lon / drainage area / name per gauge from the API ``monitoring-locations`` collection (cached)."""
    cache = raw_dir / "api_monitoring_locations.json"
    have = json.loads(cache.read_text()) if cache.exists() else {}
    need = [g for g in gauges if g not in have]
    for i in range(0, len(need), 50):
        batch = need[i:i + 50]
        feats = _fetch_features({"f": "json", "id": ",".join(f"USGS-{g}" for g in batch), "limit": 100,
                                 "properties": "id,hydrologic_unit_code,drainage_area,monitoring_location_name"},
                                collection="monitoring-locations", get=get)
        for f in feats:
            p, c = f["properties"], (f.get("geometry") or {}).get("coordinates") or [None, None]
            have[f["id"].replace("USGS-", "")] = {
                "huc": p.get("hydrologic_unit_code"), "area_sqmi": p.get("drainage_area"),
                "name": p.get("monitoring_location_name"), "lon": c[0], "lat": c[1]}
        for g in batch:
            have.setdefault(g, {"huc": None, "area_sqmi": None, "name": None, "lon": None, "lat": None})
        time.sleep(API_PAUSE_S)
        cache.write_text(json.dumps(have))
    return {g: have[g] for g in gauges}


# ---------------------------------------------------------------- selection

def select_basins(coverage: dict[str, float], huc4: dict[str, str | None], n: int = N_BASINS, seed: int = SEED,
                  forced=(), priority=(), min_cov: float = MIN_COVERAGE, priority_min_cov: float = PRIORITY_MIN_COVERAGE):
    """Deterministic stratified draw. Returns (sorted gauge ids, info).

    Pool: coverage >= ``min_cov`` and a known HUC-4. ``forced`` gauges are always in (coverage reported, not
    required); ``priority`` gauges are in when coverage >= ``priority_min_cov``. The rest is drawn round-robin
    over HUC-4 strata (equal allocation: round r gives every stratum holding fewer than r chosen gauges one
    more, strata and members visited in an order shuffled once by ``default_rng(seed)`` from sorted input), so
    the draw spreads over as many HUC-4s as possible and does not depend on dict order."""
    chosen = [g for g in forced]
    chosen += [g for g in priority if g not in chosen and coverage.get(g, 0.0) >= priority_min_cov]
    rng = np.random.default_rng(seed)
    pool = sorted(g for g, c in coverage.items() if c >= min_cov and huc4.get(g) and g not in chosen)
    strata = sorted({huc4[g] for g in pool})
    order = [strata[i] for i in rng.permutation(len(strata))]
    members = {}
    for h in strata:
        m = [g for g in pool if huc4[g] == h]
        members[h] = [m[i] for i in rng.permutation(len(m))]
    count = {h: 0 for h in strata}
    for g in chosen:
        if huc4.get(g) in count:
            count[huc4[g]] += 1
    r = 0
    while len(chosen) < n and any(members.values()):
        r += 1
        for h in order:
            if len(chosen) >= n:
                break
            if count[h] < r and members[h]:
                chosen.append(members[h].pop(0))
                count[h] += 1
    chosen = sorted(set(chosen))
    info = {"pool_size": len(pool), "n_strata_in_pool": len(strata), "rounds": r,
            "n_huc4_selected": len({huc4.get(g) for g in chosen if huc4.get(g)})}
    return chosen, info


def _hourly_zip(raw_dir: Path):
    import zipfile

    path = raw_dir / "Hourly2.zip"
    _download(HOURLY_ZIP["url"], path, HOURLY_ZIP["size"], HOURLY_ZIP["md5"])
    zf = zipfile.ZipFile(path)
    members = {Path(i.filename).name.split("_")[0]: i.filename for i in zf.infolist() if i.filename.endswith(".nc")}
    return zf, members


def _read_streamflow(zf, member: str) -> np.ndarray:
    """One Hourly2 member -> m3/s on the 1990-2024 grid (CAMELSH_N hours)."""
    times, v = _read_nc(zf.read(member), ("streamflow",))
    return _to_grid(times, v["streamflow"], GRID_START, CAMELSH_N)


def _forcing_index(raw_dir: Path) -> dict[str, tuple[str, str]]:
    """gauge -> (archive key, member) for the two CAMELSH forcing archives (cached)."""
    cache = raw_dir / "forcing_index.json"
    if cache.exists():
        return {g: tuple(v) for g, v in json.loads(cache.read_text()).items()}
    import py7zr

    idx = {}
    for key in ("nonobs", "obs"):  # obs last so it wins if a gauge were in both
        with _open_binary(FORCING_7Z[key]) as fh, py7zr.SevenZipFile(fh) as arc:
            for name in arc.getnames():
                if name.endswith(".nc"):
                    idx[Path(name).stem] = (key, name)
    cache.write_text(json.dumps(idx))
    return idx


def _selection(raw_dir: Path, get=None) -> dict:
    """Coverage, locations and the chosen gauges; computed once, cached in ``raw_dir/selection.json``."""
    cache = raw_dir / "selection.json"
    if cache.exists():
        return json.loads(cache.read_text())
    zf, members = _hourly_zip(raw_dir)
    findex = _forcing_index(raw_dir)
    special = list(FORCED) + list(PRIORITY)
    missing = [g for g in FORCED if g not in members or g not in findex]
    if missing:
        raise RuntimeError(f"forced gauges absent from Hourly2 or forcing archives: {missing}")
    cand = sorted({g for g in members if findex.get(g, ("", ""))[0] == "obs"} | {g for g in special if g in members and g in findex})
    cov = {}
    for g in cand:
        cov[g] = float(np.isfinite(_read_streamflow(zf, members[g])).mean())
    loc = _locations(raw_dir, [g for g in cand if cov[g] >= MIN_COVERAGE or g in special], get=get)
    huc4 = {g: (loc[g]["huc"] or "")[:4] if re.fullmatch(r"\d{8,12}", loc[g]["huc"] or "") else None for g in loc}
    gauges, info = select_basins(cov, huc4, N_BASINS, SEED, forced=list(FORCED), priority=list(PRIORITY))
    sel = {"gauges": gauges, "coverage": {g: cov[g] for g in gauges}, "loc": {g: loc[g] for g in gauges},
           "huc4": {g: huc4[g] for g in gauges}, "n_candidates": len(cand),
           "n_pool_cov": int(sum(c >= MIN_COVERAGE for c in cov.values())),
           "n_pool_no_huc": int(sum(1 for g, c in cov.items() if c >= MIN_COVERAGE and not huc4.get(g))),
           "priority_status": {g: ("included" if g in gauges else f"not included (coverage {cov.get(g)})") for g in PRIORITY},
           "forcing_member": {g: findex[g][1] for g in gauges}, "forcing_archive": {g: findex[g][0] for g in gauges},
           "info": info}
    cache.write_text(json.dumps(sel))
    return sel


# ---------------------------------------------------------------- build

def _runs(codes: np.ndarray, offset: int) -> list[list]:
    """Run-length list [start, length, code] of consecutive equal non-None codes (start in grid indices)."""
    out, i, n = [], 0, len(codes)
    while i < n:
        if codes[i] is None:
            i += 1
            continue
        j = i
        while j + 1 < n and codes[j + 1] == codes[i]:
            j += 1
        out.append([offset + i, j - i + 1, str(codes[i])])
        i = j + 1
    return out


def _post_cache(raw_dir: Path, gauge: str, first, last, get):
    """API pull for one gauge, cached as gz JSON of the HH:00 reduction (resumable)."""
    cache = raw_dir / "api" / f"{gauge}_{pd.Timestamp(first):%Y%m%d}_{pd.Timestamp(last):%Y%m%d}.json.gz"
    if cache.exists():
        d = json.loads(gzip.decompress(cache.read_bytes()))
        return np.array([np.nan if v is None else v for v in d["v"]]), np.array(d["c"], dtype=object), d["info"]
    v, c, info = fetch_api_hourly(gauge, first, last, get=get)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(gzip.compress(json.dumps({"v": [None if np.isnan(x) else float(x) for x in v], "c": list(c),
                                                "info": info}).encode()))
    time.sleep(API_PAUSE_S)
    return v, c, info


def _period_nan(arrs: list[np.ndarray], a: int, b: int) -> float:
    return float(np.mean([np.isnan(y[a:b]).mean() for y in arrs]))


def build(raw_dir, _get=None):
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    sel = _selection(raw_dir, get=_get)
    zf, members = _hourly_zip(raw_dir)
    gauges = sel["gauges"]
    series, runs, post_info, event_info = [], {}, {}, {}
    for g in gauges:
        y = np.full(N, np.nan)
        y[:CAMELSH_N] = _read_streamflow(zf, members[g])
        v, c, info = _post_cache(raw_dir, g, "2025-11-01", "2026-10-31", _get)
        y[_ix(POST_START):] = v
        r = _runs(c, _ix(POST_START))
        if g in EVENT_WINDOWS:  # reason codes for the known failure itself (CAMELSH has none)
            f0, f1 = EVENT_WINDOWS[g]
            ev, ec, einfo = _post_cache(raw_dir, g, f0, f1, _get)
            o = _ix(f0)
            ec = np.where(np.isnan(y[o:o + len(ec)]), ec, None)  # only hours that are NaN in the series
            r = _runs(ec, o) + r
            event_info[g] = {"window": [f0, f1], "api_valid_hours": int(np.isfinite(ev).sum()),
                             "series_nan_hours": int(np.isnan(y[o:o + len(ev)]).sum()),
                             "api_valid_where_series_nan": int((np.isfinite(ev) & np.isnan(y[o:o + len(ev)])).sum())}
        series.append(y)
        runs[g] = r
        post_info[g] = {k: info[k] for k in ("n_rows", "n_valid_hours", "n_provisional")}
        post_info[g]["time_series_ids"] = info["time_series_ids"]
        post_info[g]["statistic_ids"] = info["statistic_ids"]
    zf.close()
    split = {k: [_ix(a), _ix(b)] for k, (a, b) in SPLITS.items()}
    period_nan = {k: _period_nan(series, a, b) for k, (a, b) in split.items() if k != "excluded_interim"}
    valid = np.concatenate([np.arange(*split[k]) for k in ("calibration", "val", "test", "post_release")])
    loc = sel["loc"]
    codes = sorted({c for r in runs.values() for _, _, c in r})
    meta = {
        "name": NAME, "entities": gauges, "entity_names": [loc[g]["name"] for g in gauges],
        "huc4": [sel["huc4"][g] for g in gauges], "huc_full": [loc[g]["huc"] for g in gauges],
        "lat": [loc[g]["lat"] for g in gauges], "lon": [loc[g]["lon"] for g in gauges],
        "drainage_area_km2": [None if loc[g]["area_sqmi"] is None else round(loc[g]["area_sqmi"] * SQMI_TO_KM2, 2) for g in gauges],
        "freq": "1h", "start": str(GRID_START), "end": str(GRID_END), "time_zone": "UTC", "stamp": "hour start",
        "units": "m3 s-1 (CAMELSH converts ft3/s x 0.0283168; the API part is converted the same way)",
        "split_index": split,
        "split_note": "half-open [start, end) grid indices; excluded_interim (2025-01-01..2025-10-31) is all NaN by "
                      "construction (CAMELSH ends 2024-12-31, API period starts 2025-11-01) and is not real missingness",
        "raw_nan_share": float(np.mean([np.isnan(y[valid]).mean() for y in series])),
        "raw_nan_share_by_period": period_nan,
        "raw_nan_share_by_entity_post_release": {g: float(np.isnan(y[split["post_release"][0]:]).mean()) for g, y in zip(gauges, series)},
        "coverage_1990_2024": sel["coverage"],
        "selection": {"rule": f"pool = gauges in CAMELSH Hourly2 AND in the original observed set (timeseries.7z) with "
                              f">= {MIN_COVERAGE:.0%} of the {CAMELSH_N} hours of 1990-2024 observed and a known HUC-4 (API "
                              f"monitoring-locations); forced gauges always in; priority gauges in if coverage >= "
                              f"{PRIORITY_MIN_COVERAGE:.0%}; rest drawn round-robin over HUC-4 strata, equal allocation",
                      "n": N_BASINS, "seed": SEED, "min_coverage": MIN_COVERAGE, "forced": FORCED, "priority": PRIORITY,
                      "priority_status": sel["priority_status"], "n_candidates": sel["n_candidates"],
                      "n_pool": sel["n_pool_cov"], "n_pool_no_huc": sel["n_pool_no_huc"], **sel["info"]},
        "hourly_rule": "value of the HH:00:00 UTC reading; no HH:00 reading or null value = NaN (never filled)",
        "reason_codes": {"camelsh_period": "none: CAMELSH stores NaN only; codes exist for the API period and for "
                                           "EVENT_WINDOWS (fetched from the API for the same hours)",
                         "qualifier_runs": runs, "format": "per gauge: [start grid index, length, code]; code = "
                         "'|'-joined USGS qualifiers of the HH:00 row (e.g. RATINGDEV, Ice, Eqp), NULL (null, no "
                         "qualifier) or NOROW (no HH:00 row). Hours that are NaN only.", "vocabulary": codes,
                         "event_windows": event_info},
        "api_post_release": {"per_gauge": post_info, "approval_status_note": "n_provisional = valid hours flagged Provisional"},
        "n_hours": N, "single_source": False,
        "source": {"camelsh_streamflow": HOURLY_ZIP["url"].split("?")[0], "camelsh_doi": "10.5281/zenodo.16729675",
                   "camelsh_paper": "10.1038/s41597-025-05612-6", "post_release": f"{API}/collections/continuous (parameter 00060)",
                   "monitoring_locations": f"{API}/collections/monitoring-locations", "hourly2_md5": HOURLY_ZIP["md5"]},
        "licence": "CAMELSH CC BY 4.0 [verified: Zenodo record]; USGS data U.S. public domain "
                   "[verified: api.waterdata.usgs.gov/robots.txt header]",
    }
    return series, meta


def _extract_precip(refs: dict[str, str], targets: dict[str, list[str]], out_dir: Path) -> None:
    """Stream the Rainf column of the wanted members out of the (remote) 7z archives into ``out_dir/<gauge>.npy``
    (float32, 1990-2024 grid). Memory: one 41 MB member at a time."""
    import py7zr
    import py7zr.io as pio

    out_dir.mkdir(parents=True, exist_ok=True)

    def done(name: str, data: bytes):
        g = Path(name).stem
        times, v = _read_nc(data, ("Rainf",))
        np.save(out_dir / f"{g}.npy", _to_grid(times, v["Rainf"], GRID_START, CAMELSH_N).astype(np.float32))

    class Sink(pio.Py7zIO):
        def __init__(self, name):
            self.name, self.buf, self.finished = name, io.BytesIO(), False

        def write(self, s):
            return self.buf.write(s)

        def read(self, size=None):
            return self.buf.read(size)

        def seek(self, offset, whence=0):
            return self.buf.seek(offset, whence)

        def flush(self):
            pass

        def size(self):
            return self.buf.getbuffer().nbytes

        def close(self):
            self.finish()

        def finish(self):
            if not self.finished:
                self.finished = True
                done(self.name, self.buf.getvalue())
                self.buf = io.BytesIO()

    class Factory(pio.WriterFactory):
        def __init__(self):
            self.sinks = []

        def create(self, filename):
            s = Sink(filename)
            self.sinks.append(s)
            return s

    for key, members in targets.items():
        todo = [m for m in members if not (out_dir / f"{Path(m).stem}.npy").exists()]
        if not todo:
            continue
        fac = Factory()
        with _open_binary(refs[key]) as fh, py7zr.SevenZipFile(fh) as arc:
            arc.extract(targets=todo, factory=fac)
        for s in fac.sinks:  # py7zr versions without the close() hook
            s.finish()


def build_shadow(raw_dir):
    """Basin-mean hourly precipitation (NLDAS-2 ``Rainf``, mm per hour) for the same entities and grid.
    NaN from 2025-01-01: CAMELSH forcing ends 2024-12-31 (no post-release shadow from this source)."""
    raw_dir = Path(raw_dir)
    sel = _selection(raw_dir)
    gauges = sel["gauges"]
    targets: dict[str, list[str]] = {}
    for g in gauges:
        targets.setdefault(sel["forcing_archive"][g], []).append(sel["forcing_member"][g])
    out_dir = raw_dir / "precip"
    _extract_precip(FORCING_7Z, targets, out_dir)
    series = []
    for g in gauges:
        y = np.full(N, np.nan)
        y[:CAMELSH_N] = np.load(out_dir / f"{g}.npy").astype(np.float64)
        series.append(y)
    split = {k: [_ix(a), _ix(b)] for k, (a, b) in SPLITS.items()}
    meta = {"name": NAME + "_shadow", "entities": gauges, "freq": "1h", "start": str(GRID_START), "end": str(GRID_END),
            "split_index": split, "variable": "Rainf: NLDAS-2 hourly total precipitation, area-weighted basin mean",
            "units": "kg m-2 per hour (= mm/h)", "time_zone": "UTC",
            "stamp": "as CAMELSH forcing 'DateTime' (hour label); whether NLDAS-2 labels the hour end is [to verify]",
            "raw_nan_share_by_period": {k: _period_nan(series, a, b) for k, (a, b) in split.items() if k in ("calibration", "val", "test")},
            "post_release": "NaN: CAMELSH forcing stops at 2024-12-31 23:00", "single_source": False,
            "source": {"obs_archive": FORCING_7Z["obs"].split("?")[0], "nonobs_archive": FORCING_7Z["nonobs"].split("?")[0],
                       "dois": ["10.5281/zenodo.15066778", "10.5281/zenodo.15070091"]},
            "licence": "CAMELSH CC BY 4.0 [verified: Zenodo records]; NLDAS-2 is NASA public data"}
    return series, meta
