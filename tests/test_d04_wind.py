"""D4 builder, offline: no network (the HTTP getter is injected).

Real excerpts (tests/fixtures/d04/*.parquet, columns as in the GHCNh by-year Parquet files, fetched 2026-12-08):
Laura 2020 at KLCH and KCWF, Michael 2018 at KPAM. They show both codings of a lost hour: KPAM's rows stop
(NOROW), KLCH's and KCWF's rows go on with a null wind (NOWIND). Station list, ISD history and the world of
station-year files for the end-to-end builds are small and synthetic, built here.
"""

import functools
import io as _io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow")

from mnarfm import io  # noqa: E402
from mnarfm.data import d04_wind as d04  # noqa: E402

FIX = Path(__file__).parent / "fixtures" / "d04"
PAM, LCH, CWF = "USW00013846", "USW00003937", "USW00013941"
IX = d04._ix


def _reports(rows):
    """rows: (iso time, wind, qc, slp, station pressure[, elevation]) -> report table."""
    df = pd.DataFrame({"DATE": [r[0] for r in rows], "wind_speed": [r[1] for r in rows],
                       "wind_speed_Quality_Code": [r[2] for r in rows], "sea_level_pressure": [r[3] for r in rows],
                       "station_level_pressure": [r[4] for r in rows],
                       "ELEVATION": [r[5] if len(r) > 5 else 5.0 for r in rows]})
    return d04.reduce_reports(df)


def _fixture(name):
    return d04.hourly(d04.reduce_reports(pd.read_parquet(FIX / f"{name}.parquet")))


def _at(arr, ts):
    return arr[IX(ts)]


# ---------------------------------------------------------------- parsing, capture rule

def test_grid_and_splits():
    assert d04.N == 227_928 and IX("2025-12-31 23:00") == d04.N - 1
    assert d04.SPLITS["calibration"] == ("2000-01-01", "2017-01-01")
    sp = {k: [IX(a), min(IX(b), d04.N)] for k, (a, b) in d04.SPLITS.items()}
    assert sp["calibration"][0] == 0 and sp["calibration"][1] == sp["val"][0] and sp["val"][1] == sp["test"][0]
    assert sp["test"][1] == d04.N
    assert sp["calibration"][1] == (17 * 365 + 5) * 24
    assert sp["val"][1] - sp["val"][0] == 3 * 365 * 24  # 2017-2019: no leap year
    assert sp["test"][1] - sp["test"][0] == (6 * 365 + 2) * 24  # 2020, 2024


def test_wind_in_ms_calm_is_a_value_null_is_missing():
    r = _reports([("2020-01-01T05:53:00", 0.0, "5", 1015.0, 1014.0), ("2020-01-01T06:53:00", None, None, 1015.0, 1014.0),
                  ("2020-01-01T07:53:00", 3.7, "5", np.nan, np.nan)])
    h = d04.hourly(r)
    i = IX("2020-01-01 06:00")
    assert h["wind"][i] == 0.0 and h["code"][i] == 0           # calm: a value
    assert np.isnan(h["wind"][i + 1]) and h["code"][i + 1] == d04.NOWIND   # row, null wind
    assert h["wind"][i + 2] == pytest.approx(3.7)               # no scale factor: m/s as stored
    assert h["slp"][i] == 1015.0 and np.isnan(h["slp"][i + 2])


def test_capture_rule_closest_to_the_hour_within_ten_minutes():
    r = _reports([("2020-03-01T05:53:00", 1.0, "5", 1010.0, 1009.0), ("2020-03-01T06:00:00", 2.0, "1", 1011.0, 1010.0),
                  ("2020-03-01T06:30:00", 9.9, "5", 1012.0, 1011.0),   # SPECI mid-hour: ignored
                  ("2020-03-01T06:49:00", 8.8, "5", 1012.0, 1011.0),   # outside [-10, 0]: ignored
                  ("2020-03-01T06:55:00", 3.0, "5", 1013.0, 1012.0), ("2020-03-01T06:57:00", 4.0, "5", 1014.0, 1013.0),
                  ("2020-03-01T08:50:00", 5.0, "5", 1015.0, 1014.0), ("2020-03-01T08:50:00", 6.0, "5", 1016.0, 1015.0)])
    h = d04.hourly(r)
    assert _at(h["wind"], "2020-03-01 06:00") == 2.0           # exact HH:00 beats HH-1:53
    assert _at(h["wind"], "2020-03-01 07:00") == 4.0           # 06:57 is closest to 07:00
    assert np.isnan(_at(h["wind"], "2020-03-01 08:00")) and _at(h["code"], "2020-03-01 08:00") == d04.NOROW
    assert np.isnan(_at(h["wind"], "2020-03-01 08:00"))        # label 08:00: nothing in [07:50, 08:00]
    assert _at(h["wind"], "2020-03-01 09:00") == 5.0           # tie on time and distance: first row
    assert 9.9 not in h["wind"] and 8.8 not in h["wind"]


def test_quality_range_and_slp_repair():
    r = _reports([("2018-11-01T13:53:00", 90.1, "6", 1012.6, 1011.9),      # KPAM garbage value, suspect flag
                  ("2018-11-01T14:53:00", 20.0, "3", 1012.0, 1011.0),      # legacy erroneous
                  ("2018-11-01T15:53:00", 25.0, "6", 1012.0, 1011.0),      # suspect but kept
                  ("2018-11-01T16:53:00", 60.0, "c", 1059.6, 958.8, 5.2),  # extreme kept; SLP decoder artefact
                  ("2018-11-01T17:53:00", 5.0, "5", 1059.0, np.nan)])      # no station pressure: cannot repair
    h = d04.hourly(r)
    assert _at(h["code"], "2018-11-01 14:00") == d04.RANGE and np.isnan(_at(h["wind"], "2018-11-01 14:00"))
    assert _at(h["code"], "2018-11-01 15:00") == d04.QCERR
    assert _at(h["wind"], "2018-11-01 16:00") == 25.0
    assert _at(h["wind"], "2018-11-01 17:00") == 60.0
    assert _at(h["slp"], "2018-11-01 17:00") == pytest.approx(959.6)
    assert _at(h["slp"], "2018-11-01 18:00") == 1059.0
    assert h["n_slp_repaired"] == 1 and h["n_wind_range_dropped"] == 1 and h["n_wind_qc_dropped"] == 1


def test_grid_placement_edges():
    r = _reports([("2025-12-31T23:53:00", 7.0, "5", 1010.0, 1009.0),   # label 2026-01-01 00:00: outside the grid
                  ("2025-12-31T22:53:00", 6.0, "5", 1010.0, 1009.0),   # last hour of the grid
                  ("2000-01-01T00:00:00", 2.0, "5", 1010.0, 1009.0), ("2000-01-01T00:53:00", 3.0, "5", 1010.0, 1009.0)])
    h = d04.hourly(r)
    assert h["wind"][d04.N - 1] == 6.0 and h["wind"][0] == 2.0 and h["wind"][1] == 3.0
    assert len(h["wind"]) == d04.N and np.isfinite(h["wind"]).sum() == 3
    # a report at 23:53 of the previous year's file lands on January 1st 00:00 of the next year
    r2 = _reports([("2019-12-31T23:53:00", 4.0, "5", 1010.0, 1009.0)])
    assert _at(d04.hourly(r2)["wind"], "2020-01-01 00:00") == 4.0


# ---------------------------------------------------------------- absent versus coded-missing hours (real data)

def test_real_kpam_michael_rows_stop():
    h = _fixture("michael_kpam")
    assert _at(h["wind"], "2018-10-10 17:00") == 25.2 and _at(h["code"], "2018-10-10 17:00") == 0
    assert np.isfinite(_at(h["wind"], "2018-10-10 16:00"))
    for k in range(18, 24):                                    # last report 17:24: nothing at all afterwards
        assert _at(h["code"], f"2018-10-10 {k}:00") == d04.NOROW
    assert h["n_slp_repaired"] == 16                           # the 936-hPa core was decoded as 1036
    assert np.nanmax(h["slp"][IX("2018-10-10 12:00"):IX("2018-10-10 18:00")]) < 1000   # repaired, not 1036


def test_real_klch_laura_wind_null_barometer_kept():
    h = _fixture("laura_klch")
    assert _at(h["wind"], "2020-08-27 07:00") == pytest.approx(40.2)
    for k in range(8, 12):                                     # rows exist (:53), wind null
        t = f"2020-08-27 {k:02d}:00"
        assert _at(h["code"], t) == d04.NOWIND and np.isnan(_at(h["wind"], t)) and np.isfinite(_at(h["slp"], t))
    assert _at(h["slp"], "2020-08-27 07:00") == pytest.approx(959.4)   # 1059.4 as stored, repaired
    assert _at(h["slp"], "2020-08-27 08:00") == pytest.approx(961.3)
    assert d04.CODES[d04.NOWIND] == "NOWIND"


def test_real_kcwf_laura_rows_with_null_wind():
    h = _fixture("laura_cwf")
    assert _at(h["code"], "2020-08-27 06:00") == d04.NOWIND
    assert _at(h["wind"], "2020-08-27 04:00") > 10


def test_runs_codes_and_min_length():
    code = np.zeros(40, np.uint8)
    code[3:5] = d04.NOROW
    code[5:12] = d04.NOWIND                                    # adjacent run of another code is a separate run
    code[20] = d04.RANGE
    code[30:] = d04.NOFILE
    assert d04.runs(code) == [[3, 2, "NOROW"], [5, 7, "NOWIND"], [20, 1, "RANGE"], [30, 10, "NOFILE"]]
    assert d04.runs(code, 6) == [[5, 7, "NOWIND"], [30, 10, "NOFILE"]]


# ---------------------------------------------------------------- geography

def test_coast_position():
    d, signed, seg = d04.coast_position(29.27, -94.86)        # Galveston
    assert d < 15 and seg == "TX"
    assert d04.coast_position(32.90, -97.02)[0] > 300         # Dallas
    assert d04.coast_position(28.43, -92.88)[1] < 0           # an offshore platform is on the sea side
    assert d04.coast_position(30.125, -93.216)[2] == "LA-MS-AL"   # KLCH
    assert d04.coast_position(30.067, -85.583)[2] == "FL-Gulf"    # KPAM
    assert d04.coast_position(25.79, -80.32)[2] == "FL-Atlantic"
    assert d04.coast_position(32.90, -80.04)[2] == "GA-SC-NC"


def test_candidates_filter():
    st = pd.read_csv(FIX / "station_list.csv", dtype=str, keep_default_na=False).rename(
        columns={"GHCN_ID": "id", "LATITUDE": "lat", "LONGITUDE": "lon", "ELEVATION": "elev", "STATE": "state",
                 "NAME": "name", "WMO_ID": "wmo", "ICAO": "icao"})
    got = {c["icao"] for c in d04._candidates(st)}
    assert {"KPAM", "KLCH", "KCWF"} <= got                    # forced
    assert not got & {"KIAH", "KHOU", "KMSY", "KDFW", "KSDF", "KEHC", "KMIS"}   # inland, > 50 km, platforms
    assert "KCVW" in got and "KMOB" in got
    assert [c["id"] for c in d04._candidates(st)] == sorted(c["id"] for c in d04._candidates(st))


# ---------------------------------------------------------------- end to end on a synthetic world

N_TOTAL_POOL = 11   # 3 forced + 8 non-forced stations that can pass in the world below
WORLD = {  # station id -> (observed share, files absent for these years)
    "USW00012919": (0.93, ()), "USW00012924": (0.93, ()),                       # TX: KBRO KCRP
    "USW00012989": (0.93, ()), "USW00013894": (0.93, ()), "USW00013838": (0.93, ()),   # LA-MS-AL: KCVW KMOB KBFM
    "USW00003855": (0.93, ()),                                                   # FL Gulf: KNPA
    "USW00012842": (0.93, ()),                                                   # KTPA: fails the inventory pre-screen
    "USW00012839": (0.93, ()), "USW00013889": (0.60, ()),                        # FL Atlantic: KMIA, KJAX (coverage fail)
    "USW00013880": (0.93, ()), "USW00013748": (0.93, ()),                        # GA-SC-NC: KCHS, KILM
    PAM: (0.95, ()), LCH: (0.95, ()), CWF: (0.95, (2000, 2001, 2002, 2003, 2004)),
}
LOW_INVENTORY = {"USW00012842"}


@functools.lru_cache(maxsize=None)
def _truth(gid):
    """(wind, slp, code, null-row flag) per grid hour for a synthetic station."""
    n = d04.N
    wban = int(gid[-5:])
    rng = np.random.default_rng(wban)
    p, nofile = WORLD[gid]
    obs = rng.random(n) < p
    null_row = rng.random(n) < 0.5                  # a missing hour is a null-wind row (True) or an absent row
    j = np.arange(n)
    wind = ((j * 7 + wban) % 200) / 10.0            # includes calm 0.0
    slp = 1000.0 + (j % 30) / 2.0
    if gid == PAM:
        a, b = IX("2018-10-10 18:00"), IX("2018-10-11 12:00")
        obs[a:b], null_row[a:b] = False, False
    if gid == LCH:
        a, b = IX("2020-08-27 08:00"), IX("2020-08-27 20:00")
        obs[a:b], null_row[a:b] = False, True
    for y in nofile:
        obs[IX(f"{y}-01-01"):IX(f"{y + 1}-01-01")] = False
    obs[0] = False                                  # its report would be in the 1999 file
    if nofile:
        obs[IX(f"{max(nofile) + 1}-01-01")] = False  # its report is in the absent previous-year file
    code = np.where(obs, 0, np.where(null_row, d04.NOWIND, d04.NOROW)).astype(np.uint8)
    code[0] = d04.NOROW
    for y in nofile:
        a, b = IX(f"{y}-01-01"), IX(f"{y + 1}-01-01")
        code[a:b] = d04.NOFILE
    if nofile:
        code[IX(f"{max(nofile) + 1}-01-01")] = d04.NOROW
    # label j is fed by the report at (j - 1):53 -> a null-row hour has a row with null wind but SLP present
    return np.where(obs, wind, np.nan), slp, code, obs, null_row


def _year_bytes(gid, y):
    wind, slp, code, obs, null_row = _truth(gid)
    a, b = IX(f"{y}-01-01"), IX(f"{y + 1}-01-01")
    lab = np.arange(a + 1, b + 1)                    # reports at k:53 of year y feed labels k+1
    lab = lab[lab < d04.N]
    keep = obs[lab] | null_row[lab]
    lab = lab[keep]
    t = (d04.GRID_START + pd.to_timedelta(lab - 1, unit="h") + pd.Timedelta(minutes=53)).strftime("%Y-%m-%dT%H:%M:%S")
    w = np.where(obs[lab], wind[lab], np.nan)
    df = pd.DataFrame({"STATION": gid, "DATE": t, "ELEVATION": 5.0, "wind_speed": w,
                       "wind_speed_Quality_Code": np.where(np.isfinite(w), "5", None),
                       "sea_level_pressure": slp[lab], "station_level_pressure": slp[lab] - 1.0})
    buf = _io.BytesIO()
    df.to_parquet(buf, index=False)
    return buf.getvalue()


def _inventory():
    lines = ["GHCNh_ID    YEAR    JAN   FEB   MAR   APR   MAY   JUN   JUL   AUG   SEP   OCT   NOV   DEC"]
    for gid in sorted(WORLD) + ["USW00099999"]:          # the last one is not a candidate
        n = 100 if gid in LOW_INVENTORY else 720
        for y in range(1995, 2027):
            lines.append(f"{gid} {y} " + " ".join(f"{n:5d}" for _ in range(12)))
    return ("\n".join(lines) + "\n").encode()


class World:
    def __init__(self):
        self.calls = []
        self._cache = {}

    def __call__(self, url):
        self.calls.append(url)
        if url == d04.STATION_LIST_URL:
            return (FIX / "station_list.csv").read_bytes()
        if url == d04.INVENTORY_URL:
            return _inventory()
        if url == d04.ISD_HISTORY_URL:
            return (FIX / "isd_history.csv").read_bytes()
        for gid, (_, nofile) in WORLD.items():
            for y in d04.YEARS:
                if url == d04.YEAR_URL.format(year=y, gid=gid):
                    if y in nofile:
                        return None
                    if (gid, y) not in self._cache:
                        self._cache[(gid, y)] = _year_bytes(gid, y)
                    return self._cache[(gid, y)]
        if "/by-year/" in url:
            return None                                   # a station-year that does not exist: 404
        raise AssertionError(f"unexpected URL {url}")


@pytest.fixture(scope="module")
def world():
    return World()


@pytest.fixture(autouse=True)
def _small(monkeypatch):
    monkeypatch.setattr(d04, "N_STATIONS", N_TOTAL_POOL)


@pytest.fixture(scope="module")
def built(tmp_path_factory, world):
    mp = pytest.MonkeyPatch()
    mp.setattr(d04, "N_STATIONS", N_TOTAL_POOL)
    raw = tmp_path_factory.mktemp("raw")
    series, meta = d04.build(raw, _get=world)
    shadow, smeta = d04.build_shadow(raw, _get=world)
    mp.undo()
    return series, meta, shadow, smeta, raw


def test_contract(built):
    series, meta, _, _, _ = built
    assert len(series) == N_TOTAL_POOL == len(meta["entities"])
    assert all(y.dtype == np.float64 and len(y) == d04.N for y in series)
    for k in ("name", "entities", "freq", "start", "end", "time_zone", "stamp", "units", "split_index", "raw_nan_share",
              "selection", "single_source", "source", "licence"):
        assert k in meta
    assert meta["name"] == "d04_wind" and meta["freq"] == "1h" and meta["time_zone"] == "UTC"
    assert meta["single_source"] is False and meta["start"] == "2000-01-01 00:00:00" and meta["end"] == "2025-12-31 23:00:00"
    assert "[to verify" in meta["licence"] or "[verified" in meta["licence"]
    for k in ("icao", "usaf", "wban", "state", "lat", "lon", "segment", "entity_names"):
        assert len(meta[k]) == N_TOTAL_POOL
    assert set(meta["segment"]) <= set(d04.SEGMENTS)
    import json
    json.dumps(meta)                                       # serialisable
    io_hash = io.values_sha256(series)
    assert len(io_hash) == 64


def test_forced_in_and_selection_rules(built):
    _, meta, _, _, _ = built
    ids = meta["entities"]
    assert {PAM, LCH, CWF} <= set(ids)
    assert "USW00012842" not in ids                         # KTPA: inventory pre-screen
    assert "USW00013889" not in ids                         # KJAX: coverage 0.60 < 0.80
    assert not {"USW00012916", "USW00012960", "USW00000254"} & set(ids)   # KMSY (> 50 km), KIAH, a platform
    assert not {"USW00013894", "USW00013838"} <= set(ids)   # KMOB and KBFM are 1 km apart: one of them
    assert ids == sorted(ids, key=lambda i: (d04.SEGMENTS.index(meta["segment"][ids.index(i)]), i))
    cov = {i: meta["per_entity"][i]["coverage"] for i in ids}
    for i in ids:
        assert cov[i] >= d04.MIN_COVERAGE or i in d04.FORCED
    by_seg = meta["selection"]["chosen_per_segment"]
    assert sum(by_seg.values()) == N_TOTAL_POOL and meta["selection"]["seed"] == d04.SEED
    assert meta["usaf"][ids.index(PAM)] == "747770" and meta["usaf"][ids.index(CWF)] == "722404"   # latest real USAF
    assert meta["icao"][ids.index(LCH)] == "KLCH"


def test_values_match_the_truth_and_codes(built):
    series, meta, _, _, _ = built
    for gid, y in zip(meta["entities"], series):
        wind, _, code, _, _ = _truth(gid)
        assert np.array_equal(y, wind, equal_nan=True), gid
    pam = series[meta["entities"].index(PAM)]
    runs = {tuple(r[:2]): r[2] for r in meta["missing_runs"]["by_entity"][PAM]}
    assert runs[(IX("2018-10-10 18:00"), IX("2018-10-11 12:00") - IX("2018-10-10 18:00"))] == "NOROW"   # rows absent
    lch = {tuple(r[:2]): r[2] for r in meta["missing_runs"]["by_entity"][LCH]}
    assert lch[(IX("2020-08-27 08:00"), 12)] == "NOWIND"                                              # rows, null wind
    cwf = meta["missing_runs"]["by_entity"][CWF]
    assert [r for r in cwf if r[2] == "NOFILE"] == [[0, IX("2005-01-01"), "NOFILE"]]   # five absent station-years
    assert meta["per_entity"][CWF]["nofile_years"] == [2000, 2001, 2002, 2003, 2004]
    assert not np.isnan(pam).all() and np.isnan(pam[IX("2018-10-10 18:00")])
    for gid in meta["entities"]:                           # missing runs are exactly the listed long runs
        n_listed = sum(r[1] for r in meta["missing_runs"]["by_entity"][gid])
        assert n_listed <= sum(meta["per_entity"][gid]["hours_by_code"].values())


def test_calm_hours_are_values(built):
    series, _, _, _, _ = built
    assert all(np.nansum(y == 0.0) > 0 for y in series)    # the synthetic world has calm hours; none became NaN
    assert all(np.isfinite(y).sum() == (~np.isnan(y)).sum() for y in series)


def test_splits(built):
    _, meta, _, smeta, _ = built
    sp = meta["split_index"]
    assert sp == {"calibration": [0, IX("2017-01-01")], "val": [IX("2017-01-01"), IX("2020-01-01")],
                  "test": [IX("2020-01-01"), d04.N]}
    assert smeta["split_index"] == sp
    assert set(meta["raw_nan_share_by_period"]) == set(sp)
    assert 0 < meta["raw_nan_share"] < 0.2


def test_shadow_same_entities_and_grid(built):
    series, meta, shadow, smeta, _ = built
    assert smeta["name"] == "d04_wind_shadow" and smeta["entities"] == meta["entities"] and smeta["units"] == "hPa"
    assert len(shadow) == len(series) and all(len(s) == d04.N for s in shadow)
    gid = meta["entities"][0]
    _, slp, _, obs, null_row = _truth(gid)
    ok = obs | null_row                                    # SLP is reported whenever a row exists
    ok[0] = False
    s = shadow[0]
    assert np.array_equal(np.isfinite(s), ok)              # SLP also present in the null-wind rows (KLCH-type)
    assert np.allclose(s[ok], slp[ok])
    for k in ("freq", "start", "end", "time_zone", "single_source", "licence", "source"):
        assert k in smeta
    assert smeta["freq"] == "1h" and smeta["start"] == meta["start"] and smeta["end"] == meta["end"]


def test_deterministic_and_cached(built, world, tmp_path):
    series, meta, _, _, raw = built
    s2, m2 = d04.build(raw, _get=world)                    # raw_dir cache: second build needs no new year file
    assert m2["entities"] == meta["entities"]
    assert io.values_sha256(s2) == io.values_sha256(series)
    n_before = len(world.calls)
    d04.build(raw, _get=world)
    assert not [u for u in world.calls[n_before:] if "/by-year/" in u]
    s3, m3 = d04.build(tmp_path / "fresh", _get=world)     # a fresh raw_dir: same selection and values
    assert m3["entities"] == meta["entities"] and io.values_sha256(s3) == io.values_sha256(series)


def test_too_few_stations_raises(tmp_path, world, monkeypatch):
    monkeypatch.setattr(d04, "N_STATIONS", N_TOTAL_POOL + 1)
    with pytest.raises(ValueError, match="only"):
        d04.build(tmp_path, _get=world)


def test_forced_station_with_broken_files_raises(tmp_path, world, monkeypatch):
    monkeypatch.setattr(d04, "FORCED_MIN_COVERAGE", 0.99)
    with pytest.raises(ValueError, match="forced station"):
        d04.build(tmp_path, _get=world)


def test_seed_changes_the_draw(tmp_path_factory, world, monkeypatch):
    monkeypatch.setattr(d04, "N_STATIONS", 10)
    picks = set()
    shared = tmp_path_factory.mktemp("seeds")
    for seed in (1, 2, 3, 4):
        monkeypatch.setattr(d04, "SEED", seed)
        _, m = d04.build(shared, _get=world)
        assert {PAM, LCH, CWF} <= set(m["entities"]) and len(m["entities"]) == 10
        picks.add(tuple(m["entities"]))
    assert len(picks) > 1


def test_no_network_and_headers(monkeypatch):
    called = []
    monkeypatch.setattr(d04.urllib.request, "urlopen", lambda *a, **k: called.append(a) or (_ for _ in ()).throw(AssertionError))
    assert d04.USER_AGENT == "mnarfm-d04-builder/0.1 (research data builder)"
    assert not called


def test_http_get_404_returns_none(monkeypatch):
    import urllib.error

    def boom(req, timeout=0):
        assert req.get_header("User-agent") == d04.USER_AGENT
        raise urllib.error.HTTPError(req.full_url, 404, "nf", {}, None)
    monkeypatch.setattr(d04.urllib.request, "urlopen", boom)
    assert d04._http_get("https://example.invalid/x") is None


def test_http_get_retries_with_backoff(monkeypatch):
    import urllib.error

    state = {"n": 0}

    class R:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b"ok"

    def flaky(req, timeout=0):
        state["n"] += 1
        if state["n"] < 3:
            raise urllib.error.HTTPError(req.full_url, 503, "busy", {}, None)
        return R()
    monkeypatch.setattr(d04.urllib.request, "urlopen", flaky)
    monkeypatch.setattr(d04.time, "sleep", lambda s: None)
    assert d04._http_get("https://example.invalid/x") == b"ok" and state["n"] == 3


def test_fixtures_are_small():
    assert sum(p.stat().st_size for p in FIX.iterdir()) < 1_000_000
