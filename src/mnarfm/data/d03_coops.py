"""D3: coastal water level, hourly NOAA CO-OPS verified heights at 30 Gulf and Atlantic stations (plan.md §9.1).

Source (checked 2026-12-08, one station / one month / one year per request, ~7 MB in all; keyless):
  * Data API ``https://api.tidesandcurrents.noaa.gov/api/prod/datagetter``, ``product=hourly_height`` (verified
    hourly heights), ``datum=MSL``, ``units=metric``, ``time_zone=gmt``, ``format=json``. Limit: 365 days per
    request (error text "Range Limit Exceeded ... 365 days"); a calendar year, leap years included (366 days),
    is accepted. One response row per observed hour: ``{"t": "2012-10-01 00:00", "v": "0.836", "s": "0.01",
    "f": "0,0"}``. Hours without a verified value are absent (no empty rows); a year without any value is HTTP 200
    with ``{"error": {"message": "No data was found. ..."}}``; a station without an accepted MSL gives
    ``"There is no MSL for the station: <id>"``.
  * Hourly rule, verified on Cedar Key 2023-06-01..07 against ``product=water_level`` (6-minute, verified): every
    hourly_height value equals the 6-minute value stamped HH:00 exactly (168 of 168 hours, max difference 0.0);
    it is NOT an hourly mean. Same rule as D1 (instantaneous HH:00 reading).
  * Flags ``f`` (response help, ``hourly_height``): two comma-separated bits (I = value inferred by CO-OPS,
    L = max/min expected water level exceeded). Flagged hours keep their value; the runs go to
    ``meta["flag_runs"]`` for the later real-MNAR stage. Any other flag length is named f0, f1, ...
  * Shadow: ``product=predictions&interval=h`` (harmonic predictions, same datum/units/time zone, 1 year per
    request, stamped HH:00). Predictions exist when the gauge is dead (Naples 2025: gauge retired, predictions
    complete). They contain the astronomical tide only (no surge), so observed - predicted is the surge residual.
  * Stations: ``mdapi/prod/webapi/stations.json?type=waterlevels`` lists the 303 ACTIVE stations only (retired
    ones such as Naples 8725110, removed 2024-01-12, are absent; forced stations are therefore fetched by id).
  * Selection screen: ``product=monthly_mean`` (one request per station, whole 1996-2025 span) counts the
    months that have an MSL mean; this proxy only decides who enters the pool. The coverage rule itself is
    applied to the downloaded hourly data (exact), and a station that fails it is replaced deterministically.

Datum (verified on Sandy Hook 8531680, March of 1996, 2004, 2012, 2020, hourly_height in STND, MSL and MLLW):
the API converts the WHOLE record with the CURRENT accepted datum offsets, so STND - MSL is the constant
1.551 m in all four years (std 0.0000) although the station's superseded 1960-1978 epoch had MSL 4.83 ft
against 5.09 ft now. There is thus no step at datum-epoch updates and no silent adjustment by us. What stays in
the data: real sea-level rise (MSL fixed to one epoch, about +3 to +4 mm per year at these stations) and
vertical land motion; a physical gauge move or re-levelling that CO-OPS did not carry into its datum would show
as a step. ``meta["annual_mean_msl_m"]`` and ``max_annual_step_m`` expose each station's annual means so such
steps can be seen; nothing is corrected. A station without MSL is excluded from the pool.

Grid: UTC, instants HH:00, 1996-01-01 00:00 to 2025-12-31 23:00 (262,992 h). Verified hourly heights are
complete to 2026-10-31 at the check date, so 2025 has no end-of-record lag. Missing = NaN, never filled.
Units: m above MSL.
"""

from __future__ import annotations

import gzip
import http.client
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

NAME = "d03_coops"
HOUR = pd.Timedelta(hours=1)
GRID_START = pd.Timestamp("1996-01-01 00:00")
GRID_END = pd.Timestamp("2025-12-31 23:00")
SPLITS = {"calibration": ("1996-01-01", "2017-01-01"), "val": ("2017-01-01", "2021-01-01"),
          "test": ("2021-01-01", "2026-01-01")}  # half-open [start, end) in time

DATA_API = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"
STATIONS_URL = "https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations.json?type=waterlevels"
STATION_URL = "https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations/{id}.json"
USER_AGENT = "mnarfm-d03-builder/0.1 (research data builder)"
APPLICATION = "mnarfm_builder"
PAUSE_S = 0.4  # between uncached requests; CO-OPS publishes no rate limit but asks for sleeps
TRIES = 4  # per request, for application-level errors (HTTP-level retries are in _retry)

N_STATIONS = 30
SEED = 1996
MIN_COVERAGE = 0.80  # observed share of the grid hours
FORCED = {"8531680": "Sandy Hook NJ: gauge failed during Sandy (2012-10-29), peak not recorded [verified: plan.md "
                     "§9.1, Forbes et al. 2014]",
          "8725110": "Naples FL: Ian 2022 'Incomplete Data' [to verify: NWS Miami summary]; gauge retired "
                     "2024-01-12 [verified: mdapi details.json], so it has no data after January 2024",
          "8727520": "Cedar Key FL: Helene 2024 record surge recorded without an incomplete-data marker "
                     "(the complete-record control) [to verify: NWS Tampa Bay summary]"}
COAST_STATES = ("TX", "LA", "MS", "AL", "FL", "GA", "SC", "NC", "VA", "MD", "DE", "PA", "DC", "NJ", "NY", "CT", "RI",
                "MA", "ME", "NH")
SEGMENT_OF_STATE = {"TX": "Gulf-TX", "LA": "Gulf-LA-MS-AL", "MS": "Gulf-LA-MS-AL", "AL": "Gulf-LA-MS-AL",
                    "GA": "SE-Atlantic", "SC": "SE-Atlantic", "NC": "NC-VA", "VA": "NC-VA", "MD": "Mid-Atlantic",
                    "DE": "Mid-Atlantic", "PA": "Mid-Atlantic", "DC": "Mid-Atlantic", "NJ": "Mid-Atlantic",
                    "NY": "NY-CT-RI", "CT": "NY-CT-RI", "RI": "NY-CT-RI", "MA": "New-England", "ME": "New-England",
                    "NH": "New-England"}
FLAG_NAMES = {2: ("I", "L")}  # hourly_height: I inferred, L max/min expected level exceeded


class CoopsError(RuntimeError):
    """A CO-OPS application error that is neither "no data" nor "no MSL"."""


class NoDatum(Exception):
    """The station has no accepted MSL datum ("There is no MSL for the station")."""


def _n() -> int:
    return int((GRID_END - GRID_START) / HOUR) + 1


N = _n()


def _ix(ts) -> int:
    """Grid index of a timestamp (hours since GRID_START)."""
    return int((pd.Timestamp(ts) - GRID_START) / HOUR)


def segment_of(state: str, lat: float, lon: float) -> str | None:
    """Coast segment of a station (the entity-cluster bootstrap unit).

    Florida is split by position: east coast = longitude > -81.55 and latitude > 25.3 (Fernandina -81.47, Miami
    -80.16, Lake Worth -80.03), west coast and the Keys (Key West, Vaca Key, Naples, Cedar Key) = the rest."""
    if state == "FL":
        return "SE-Atlantic" if lon > -81.55 and lat > 25.3 else "Gulf-FL"
    return SEGMENT_OF_STATE.get(state)


# ---------------------------------------------------------------- network helpers

def _retry(fn, tries=6, what="request"):
    """Exponential back-off; honours Retry-After on 429/503. An empty or truncated body counts as transient."""
    for k in range(tries):
        try:
            return fn()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or k == tries - 1:
                raise
            wait = e.headers.get("Retry-After") if e.headers else None
            time.sleep(float(wait) if wait and wait.isdigit() else min(30 * 2 ** k, 600))
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException, ValueError):
            if k == tries - 1:
                raise
            time.sleep(min(10 * 2 ** k, 300))
    raise RuntimeError(what)


def _http_json(url: str) -> dict:
    def go():
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=180) as f:
            return json.loads(f.read())
    return _retry(go, what=url)


def _pause() -> None:
    if PAUSE_S:
        time.sleep(PAUSE_S)


def data_url(product: str, station: str, begin: str, end: str, **extra) -> str:
    q = {"product": product, "application": APPLICATION, "begin_date": begin, "end_date": end,
         "datum": "MSL", "station": station, "time_zone": "gmt", "units": "metric", "format": "json", **extra}
    return DATA_API + "?" + urllib.parse.urlencode(q)


def year_ranges(start=None, end=None) -> list[tuple[str, str]]:
    """Calendar-year (begin, end) YYYYMMDD pairs covering [start, end]; each is at most 366 days, the API's
    one-year limit for hourly and prediction requests. Defaults to the grid."""
    start = GRID_START if start is None else pd.Timestamp(start)
    end = GRID_END if end is None else pd.Timestamp(end)
    out = []
    for y in range(start.year, end.year + 1):
        a = max(start, pd.Timestamp(f"{y}-01-01"))
        b = min(end, pd.Timestamp(f"{y}-12-31"))
        out.append((f"{a:%Y%m%d}", f"{b:%Y%m%d}"))
    return out


def classify(resp: dict) -> str:
    """"ok", "empty" (no data), "no_msl" or "error" for a parsed response."""
    err = resp.get("error") if isinstance(resp, dict) else None
    if not err:
        return "ok"
    msg = (err.get("message", "") if isinstance(err, dict) else str(err)).lower()
    if "no msl" in msg:
        return "no_msl"
    if msg.strip().startswith("no data was found") or "no predictions data was found" in msg:
        return "empty"
    return "error"


def _cached(raw_dir: Path, rel: str, url: str, get) -> dict:
    """Parsed JSON of ``url``, cached gz under ``raw_dir/cache/rel``. Application errors other than no-data and
    no-MSL are retried and then raised, never cached."""
    path = raw_dir / "cache" / (rel + ".json.gz")
    if path.exists():
        return json.loads(gzip.decompress(path.read_bytes()))
    for k in range(TRIES):
        resp = get(url)
        kind = classify(resp)
        if kind != "error":
            break
        if k < TRIES - 1:
            time.sleep(min(15 * 2 ** k, 120) if PAUSE_S else 0)
    else:
        raise CoopsError(f"{url}: {resp.get('error')}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(gzip.compress(json.dumps(resp, separators=(",", ":")).encode(), mtime=0))
    os.replace(tmp, path)
    _pause()
    return resp


# ---------------------------------------------------------------- parsing

@lru_cache(maxsize=None)
def flag_code(f: str | None) -> str:
    """"1,0" -> "I"; "0,0" -> ""; "1,1" -> "IL" (see FLAG_NAMES)."""
    if f is None or f == "":
        return ""
    bits = [b.strip() == "1" for b in str(f).split(",")]
    names = FLAG_NAMES.get(len(bits)) or tuple(f"f{i}" for i in range(len(bits)))
    return "".join(nm for nm, b in zip(names, bits) if b)


def rows_of(resp: dict, key: str) -> list[dict]:
    """Rows of a response (``data`` for observations, ``predictions``); [] when the API says no data."""
    kind = classify(resp)
    if kind == "no_msl":
        raise NoDatum(resp["error"].get("message", "no MSL"))
    if kind == "error":
        raise CoopsError(str(resp.get("error")))
    return [] if kind == "empty" else list(resp.get(key) or [])


def fill_rows(rows: list[dict], vals: np.ndarray, codes: np.ndarray | None = None, start=None) -> dict:
    """Place hourly ``rows`` ({"t": "YYYY-MM-DD HH:MM" UTC, "v": str, "f": "0,0"}) on the grid ``vals`` (NaN
    where absent). Rows off the HH:00 mark or off the grid are skipped and counted. ``codes`` (object array)
    gets the flag code of every flagged observed hour. Returns counts."""
    start = GRID_START if start is None else pd.Timestamp(start)
    n = len(vals)
    info = {"n_rows": len(rows), "n_off_hour": 0, "n_out_of_grid": 0, "n_empty_value": 0, "n_duplicate": 0}
    if not rows:
        return info
    t = pd.DatetimeIndex(pd.to_datetime([r["t"] for r in rows], format="%Y-%m-%d %H:%M"))
    on = (t.minute == 0) & (t.second == 0)
    ix = np.asarray((t - start) / HOUR)
    inside = on & (ix >= 0) & (ix < n)
    info["n_off_hour"] = int((~on).sum())
    info["n_out_of_grid"] = int((on & ~inside).sum())
    v = np.array([np.nan if r.get("v") in ("", None) else float(r["v"]) for r in rows])
    sel = np.flatnonzero(inside)
    ii = ix[sel].astype(np.int64)
    info["n_duplicate"] = int(len(ii) - len(np.unique(ii)))
    info["n_empty_value"] = int(np.isnan(v[sel]).sum())
    vals[ii] = v[sel]
    if codes is not None:
        codes[ii] = None
        for j, i in zip(sel, ii):
            if np.isfinite(v[j]):
                c = flag_code(rows[j].get("f"))
                if c:
                    codes[i] = c
    return info


def code_runs(codes: np.ndarray) -> list[list]:
    """Runs [start grid index, length, code] of consecutive equal non-None codes."""
    idx = [i for i, c in enumerate(codes) if c is not None]
    out = []
    for i in idx:
        if out and out[-1][0] + out[-1][1] == i and out[-1][2] == codes[i]:
            out[-1][1] += 1
        else:
            out.append([i, 1, str(codes[i])])
    return out


def load_station(raw_dir: Path, station: str, get, product: str = "hourly_height", min_obs: float | None = None):
    """One station on the grid: (values, flag codes) for ``hourly_height``, (values, None) for ``predictions``.

    ``min_obs``: observed-hour count a station must reach; the download stops, returning None, as soon as the
    remaining years cannot reach it. Raises NoDatum if the station has no MSL."""
    raw_dir = Path(raw_dir)
    n = _n()
    vals = np.full(n, np.nan)
    obs = product == "hourly_height"
    codes = np.full(n, None, dtype=object) if obs else None
    key = "data" if obs else "predictions"
    extra = {} if obs else {"interval": "h"}
    ranges = year_ranges()
    for k, (b, e) in enumerate(ranges):
        resp = _cached(raw_dir, f"{product}/{station}_{b[:4]}", data_url(product, station, b, e, **extra), get)
        fill_rows(rows_of(resp, key), vals, codes)
        if min_obs is not None:
            nxt = _ix(pd.Timestamp(ranges[k + 1][0])) if k + 1 < len(ranges) else n
            if np.isfinite(vals).sum() + (n - nxt) < min_obs:
                return None
    return vals, codes


# ---------------------------------------------------------------- stations and selection

def _compact(s: dict) -> dict:
    return {"id": str(s["id"]), "name": s.get("name"), "state": s.get("state"), "lat": s.get("lat"),
            "lon": s.get("lng", s.get("lon")), "affiliations": s.get("affiliations") or "",
            "tidal": bool(s.get("tidal")), "greatlakes": bool(s.get("greatlakes"))}


def load_stations(raw_dir: Path, get) -> dict[str, dict]:
    """Active water-level stations (compact fields), plus the forced ones fetched by id; cached."""
    raw_dir = Path(raw_dir)
    cache = raw_dir / "stations.json"
    if cache.exists():
        return json.loads(cache.read_text())
    raw_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for s in get(STATIONS_URL)["stations"]:
        out[str(s["id"])] = _compact(s)
    for g in FORCED:
        if g not in out:
            out[g] = _compact(get(STATION_URL.format(id=g))["stations"][0])
    cache.write_text(json.dumps(out, sort_keys=True))
    return out


def is_candidate(s: dict) -> bool:
    """Coast state, tidal (so harmonic predictions exist), not Great Lakes. No affiliation filter: long records
    sit in NWLON, NWLORTS and PORTS stations alike (Sandy Hook and Galveston Pier 21 are NWLORTS); the
    monthly-mean screen removes short records. 144 of the 303 active stations pass on 2026-12-08."""
    return (s["state"] in COAST_STATES and s["tidal"] and not s["greatlakes"]
            and s["lat"] is not None and s["lon"] is not None)


def n_months() -> int:
    return (GRID_END.year - GRID_START.year) * 12 + GRID_END.month - GRID_START.month + 1


def screen_station(raw_dir: Path, station: str, get) -> float | None:
    """Share of grid months that have an MSL monthly mean (proxy for hourly coverage); None if no MSL."""
    resp = _cached(Path(raw_dir), f"monthly_mean/{station}",
                   data_url("monthly_mean", station, f"{GRID_START:%Y%m%d}", f"{GRID_END:%Y%m%d}"), get)
    kind = classify(resp)
    if kind == "no_msl":
        return None
    if kind == "empty":
        return 0.0
    ok = [r for r in resp.get("data", []) if r.get("MSL") not in ("", None)
          and GRID_START <= pd.Timestamp(year=int(r["year"]), month=int(r["month"]), day=1) <= GRID_END]
    return len(ok) / n_months()


def select_stations(coverage: dict[str, float | None], segment: dict[str, str | None], n: int = N_STATIONS,
                    seed: int = SEED, forced=(), min_cov: float = MIN_COVERAGE, rejected=()):
    """Deterministic stratified draw. Returns (sorted station ids, info).

    Pool: ``coverage >= min_cov`` and a known segment. ``forced`` stations are always in (they count toward their
    segment). The rest is drawn round-robin over segments with equal allocation: round r gives every segment
    holding fewer than r chosen stations one more, segments and members visited in an order shuffled once by
    ``default_rng(seed)`` from sorted input. ``rejected`` stations are removed AFTER the shuffle, so a
    replacement is the next member of the same segment and the other draws do not move."""
    forced = list(forced)
    chosen = list(forced)
    pool = sorted(g for g, c in coverage.items() if c is not None and c >= min_cov and g not in forced
                  and segment.get(g))
    strata = sorted({segment[g] for g in pool})
    rng = np.random.default_rng(seed)
    order = [strata[i] for i in rng.permutation(len(strata))]
    rej = set(rejected)
    members = {}
    for s in strata:
        m = [g for g in pool if segment[g] == s]
        members[s] = [m[i] for i in rng.permutation(len(m))]
    members = {s: [g for g in m if g not in rej] for s, m in members.items()}
    count = {s: 0 for s in strata}
    for g in forced:
        if segment.get(g) in count:
            count[segment[g]] += 1
    r = 0
    while len(chosen) < n and any(members.values()):
        r += 1
        for s in order:
            if len(chosen) >= n:
                break
            if count[s] < r and members[s]:
                chosen.append(members[s].pop(0))
                count[s] += 1
    chosen = sorted(set(chosen))
    info = {"pool_size": len(pool), "n_segments_in_pool": len(strata), "rounds": r,
            "per_segment": {s: sum(1 for g in chosen if segment.get(g) == s) for s in sorted(set(segment.values()) - {None})}}
    return chosen, info


def _selection(raw_dir: Path, get) -> dict:
    """Stations, their exact coverage and the selection record; computed once, cached in ``selection.json``."""
    raw_dir = Path(raw_dir)
    cache = raw_dir / "selection.json"
    if cache.exists():
        return json.loads(cache.read_text())
    st = load_stations(raw_dir, get)
    segment = {g: segment_of(s["state"], s["lat"], s["lon"]) for g, s in st.items()}
    cands = sorted(g for g, s in st.items() if is_candidate(s) and g not in FORCED)
    proxy, no_msl = {}, []
    for g in cands:
        c = screen_station(raw_dir, g, get)
        if c is None:
            no_msl.append(g)
        proxy[g] = c
    thr = MIN_COVERAGE * _n()
    exact: dict[str, float] = {}
    rejected: dict[str, dict] = {}
    while True:
        chosen, sinfo = select_stations(proxy, segment, N_STATIONS, SEED, forced=list(FORCED),
                                        rejected=list(rejected))
        new = [g for g in chosen if g not in exact]
        if not new:
            break
        for g in new:
            try:
                r = load_station(raw_dir, g, get, min_obs=None if g in FORCED else thr)
            except NoDatum as e:
                if g in FORCED:
                    raise
                rejected[g] = {"reason": f"no MSL datum on download: {e}", "proxy_coverage": proxy.get(g)}
                continue
            if r is None or (g not in FORCED and np.isfinite(r[0]).sum() < thr):
                rejected[g] = {"reason": f"exact hourly coverage < {MIN_COVERAGE:.0%}", "proxy_coverage": proxy.get(g)}
                continue
            exact[g] = float(np.isfinite(r[0]).mean())
    if len(chosen) < N_STATIONS:
        raise RuntimeError(f"only {len(chosen)} stations pass the rules, need {N_STATIONS}")
    sel = {"stations": chosen, "station_info": {g: {**st[g], "segment": segment[g]} for g in chosen},
           "coverage_exact": {g: exact[g] for g in chosen}, "proxy_coverage": {g: proxy.get(g) for g in chosen},
           "rejected": rejected, "n_candidates": len(cands), "n_no_msl": len(no_msl), "no_msl": sorted(no_msl),
           "n_pool_proxy": int(sum(1 for c in proxy.values() if c is not None and c >= MIN_COVERAGE)),
           "forced_status": {g: ("passes the coverage rule" if exact[g] >= MIN_COVERAGE else
                                 f"FAILS the coverage rule ({exact[g]:.3f}), kept as forced") for g in FORCED},
           "select_info": sinfo}
    cache.write_text(json.dumps(sel, sort_keys=True))
    return sel


# ---------------------------------------------------------------- build

def _period_nan(arrs: list[np.ndarray], a: int, b: int) -> float:
    return float(np.mean([np.isnan(y[a:b]).mean() for y in arrs]))


def _annual(y: np.ndarray) -> dict[str, float | None]:
    """Annual mean per calendar year of the grid (None if < 75% of the year's hours are observed)."""
    yr = pd.date_range(GRID_START, GRID_END, freq="h").year.to_numpy()
    out = {}
    for k in range(GRID_START.year, GRID_END.year + 1):
        v = y[yr == k]
        out[str(k)] = float(np.nanmean(v)) if np.isfinite(v).mean() >= 0.75 else None
    return out


def _split() -> dict[str, list[int]]:
    return {k: [_ix(a), _ix(b)] for k, (a, b) in SPLITS.items()}


def build(raw_dir, _get=None):
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    get = _get or _http_json
    sel = _selection(raw_dir, get)
    ents = sel["stations"]
    info = sel["station_info"]
    series, runs, annual = [], {}, {}
    for g in ents:
        y, codes = load_station(raw_dir, g, get)
        series.append(y)
        runs[g] = code_runs(codes)
        annual[g] = _annual(y)
    split = _split()
    steps = {}
    for g in ents:
        a = [v for v in annual[g].values() if v is not None]
        steps[g] = float(np.max(np.abs(np.diff(a)))) if len(a) > 1 else None
    vocab = sorted({c for r in runs.values() for _, _, c in r})
    n_flagged = {g: int(sum(l for _, l, _ in runs[g])) for g in ents}
    meta = {
        "name": NAME, "entities": ents, "entity_names": [info[g]["name"] for g in ents],
        "state": [info[g]["state"] for g in ents], "lat": [info[g]["lat"] for g in ents],
        "lon": [info[g]["lon"] for g in ents], "segment": [info[g]["segment"] for g in ents],
        "bootstrap_cluster": "segment",
        "freq": "1h", "start": str(GRID_START), "end": str(GRID_END), "time_zone": "UTC",
        "stamp": "instant HH:00 UTC (hourly_height = the verified 6-minute value stamped HH:00, not an hourly mean)",
        "units": "m above MSL (datum=MSL, units=metric); the API applies the current accepted datum to the whole record",
        "split_index": split,
        "split_note": "half-open [start, end) absolute grid indices; calibration 1996-2016, val 2017-2020, test 2021-2025",
        "raw_nan_share": float(np.mean([np.isnan(y).mean() for y in series])),
        "raw_nan_share_by_period": {k: _period_nan(series, a, b) for k, (a, b) in split.items()},
        "raw_nan_share_by_entity": {g: float(np.isnan(y).mean()) for g, y in zip(ents, series)},
        "coverage_exact": sel["coverage_exact"],
        "selection": {
            "rule": f"pool = active tidal stations (not Great Lakes) in {len(COAST_STATES)} coastal states with "
                    f">= {MIN_COVERAGE:.0%} of the grid's months holding an MSL monthly mean (screen), and then "
                    f">= {MIN_COVERAGE:.0%} of the {_n()} grid hours observed (exact, on the downloaded hourly data; a "
                    f"failing station is replaced by the next member of its segment); forced stations always in; the "
                    f"rest drawn round-robin over coast segments, equal allocation (select_stations)",
            "n": N_STATIONS, "seed": SEED, "min_coverage": MIN_COVERAGE, "forced": FORCED,
            "forced_status": sel["forced_status"], "n_candidates": sel["n_candidates"],
            "n_pool_proxy": sel["n_pool_proxy"], "n_no_msl": sel["n_no_msl"], "rejected_after_exact_check": sel["rejected"],
            "segments": {s: sorted(g for g in ents if info[g]["segment"] == s) for s in sorted({info[g]["segment"] for g in ents})},
            "segment_rule": "state groups " + json.dumps(SEGMENT_OF_STATE) + "; FL east coast (lon > -81.55 and lat > 25.3) = "
                            "SE-Atlantic, rest of FL = Gulf-FL", **sel["select_info"]},
        "hourly_rule": "hourly_height value = the verified 6-minute reading stamped HH:00 UTC; absent hour = NaN (never filled)",
        "flag_runs": runs,
        "flag_note": {"format": "per station: [start grid index, length, code]; code = letters of the set flags of an "
                                "OBSERVED hour (I = inferred by CO-OPS, L = max/min expected level exceeded). Flagged hours "
                                "keep their value in the series. Hours that are NaN have no flag (the API omits them).",
                      "vocabulary": vocab, "flagged_hours": n_flagged},
        "datum_note": "API applies the current accepted MSL offset to the full record (STND-MSL constant 1996-2020 at Sandy "
                      "Hook [verified 2026-12-08]); no adjustment here. Sea-level rise and vertical land motion remain in "
                      "the values; annual_mean_msl_m / max_annual_step_m expose steps.",
        "annual_mean_msl_m": annual, "max_annual_step_m": steps,
        "end_of_record": "verified hourly heights complete to 2026-10-31 at the check date (2026-12-08); no lag at 2025-12-31",
        "n_hours": _n(), "single_source": False,
        "source": {"hourly_height": f"{DATA_API}?product=hourly_height (datum=MSL, units=metric, time_zone=gmt)",
                   "stations": STATIONS_URL, "screen": f"{DATA_API}?product=monthly_mean",
                   "docs": "https://api.tidesandcurrents.noaa.gov/api/prod/"},
        "licence": "US public domain: 'information on government servers are in the public domain ... may be used "
                   "freely' (NOS disclaimer) [verified 2026-12-08: tidesandcurrents.noaa.gov/disclaimers.html]; NOS "
                   "requests attribution",
    }
    return series, meta


def build_shadow(raw_dir, _get=None):
    """Astronomical (harmonic) hourly tide predictions, same datum, units, stations and grid. No surge in them, so
    they exist while the gauge is dead (Naples after 2024-01, any storm outage). A station whose predictions the
    API refuses entirely is all NaN and listed in ``meta["shadow_unavailable"]``."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    get = _get or _http_json
    sel = _selection(raw_dir, get)
    ents = sel["stations"]
    series, unavailable = [], []
    for g in ents:
        try:
            y, _ = load_station(raw_dir, g, get, product="predictions")
        except NoDatum:
            y = np.full(_n(), np.nan)
            unavailable.append(g)
        series.append(y)
    split = _split()
    meta = {"name": NAME + "_shadow", "entities": ents, "freq": "1h", "start": str(GRID_START), "end": str(GRID_END),
            "time_zone": "UTC", "split_index": split,
            "variable": "astronomical tide prediction (product=predictions, interval=h, harmonic constants)",
            "units": "m above MSL (datum=MSL, units=metric)", "stamp": "instant HH:00 UTC, as the observations",
            "raw_nan_share": float(np.mean([np.isnan(y).mean() for y in series])),
            "raw_nan_share_by_period": {k: _period_nan(series, a, b) for k, (a, b) in split.items()},
            "shadow_unavailable": unavailable,
            "note": "tide only: observed minus predicted is the surge/meteorological residual; predictions use the current "
                    "datum and constituents, so slow sea-level change is not in them",
            "single_source": False,
            "source": {"predictions": f"{DATA_API}?product=predictions&interval=h", "docs": "https://api.tidesandcurrents.noaa.gov/api/prod/"},
            "licence": "US public domain [verified 2026-12-08: tidesandcurrents.noaa.gov/disclaimers.html]; NOS requests attribution"}
    return series, meta
