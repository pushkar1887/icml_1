"""D3 builder, offline. Real CO-OPS responses in tests/fixtures/d03 (fetched 2026-12-08) for the parsing tests; a
synthetic API (``FakeApi``) with the real response shapes for the end-to-end build on a shortened grid.

Real fixtures: Sandy Hook 8531680 hourly_height October 2012 (696 of 744 hours: the API omits missing hours; two
hours flagged "1,0" = inferred), Cedar Key 8727520 hourly_height and predictions 2023-06-01..07, the three error
messages (no data, no MSL, range limit), a monthly_mean head, and active-station list entries."""

import json
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mnarfm import io
from mnarfm.data import d03_coops as d03

FIX = Path(__file__).parent / "fixtures" / "d03"


def fx(name):
    return json.loads((FIX / name).read_text())


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr(d03, "PAUSE_S", 0)


def _grid_vals():
    return np.full(d03.N, np.nan), np.full(d03.N, None, dtype=object)


# ---------------------------------------------------------------- constants, requests, parsing (real fixtures)

def test_grid_and_split_indices():
    assert d03.N == 262_992  # 30 years incl. 8 leap days
    sp = d03._split()
    hours = lambda a, b: int((pd.Timestamp(b) - pd.Timestamp(a)) / pd.Timedelta(hours=1))  # noqa: E731
    assert sp["calibration"] == [0, hours("1996-01-01", "2017-01-01")]
    assert sp["val"] == [sp["calibration"][1], hours("1996-01-01", "2021-01-01")]
    assert sp["test"] == [sp["val"][1], d03.N] and sp["test"][1] == hours("1996-01-01", "2026-01-01")
    assert d03._ix("2012-10-29 13:00") == hours("1996-01-01", "2012-10-29 13:00")


def test_year_ranges_one_calendar_year_each():
    r = d03.year_ranges()
    assert len(r) == 30 and r[0] == ("19960101", "19961231") and r[-1] == ("20250101", "20251231")
    for b, e in r:  # the API refuses more than 365 days (end - begin); a leap year spans 365
        assert (pd.Timestamp(e) - pd.Timestamp(b)).days <= 365
    assert d03.year_ranges("1996-03-05", "1997-02-01") == [("19960305", "19961231"), ("19970101", "19970201")]


def test_data_url_parameters():
    u = d03.data_url("hourly_height", "8531680", "20120101", "20121231")
    q = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(u).query))
    assert q == {"product": "hourly_height", "application": "mnarfm_builder", "begin_date": "20120101",
                 "end_date": "20121231", "datum": "MSL", "station": "8531680", "time_zone": "gmt",
                 "units": "metric", "format": "json"}
    assert d03.data_url("predictions", "8531680", "20120101", "20121231", interval="h").endswith("interval=h")


def test_parse_real_hourly_month_with_gap_and_flags():
    resp = fx("hourly_8531680_201210.json")
    rows = d03.rows_of(resp, "data")
    assert len(rows) == 696  # October has 744 hours: 48 are absent from the response
    vals, codes = _grid_vals()
    info = d03.fill_rows(rows, vals, codes)
    assert info["n_rows"] == 696 and info["n_off_hour"] == info["n_out_of_grid"] == info["n_duplicate"] == 0
    a = d03._ix("2012-10-01 00:00")
    assert vals[a] == 0.836 and vals[a + 1] == 0.913
    month = vals[a:a + 744]
    assert np.isfinite(month).sum() == 696 and np.isnan(month).sum() == 48
    # absent hours are exactly the ones the response does not list, and they are NaN with no flag code
    listed = {int(d03._ix(r["t"])) for r in rows}
    absent = [i for i in range(a, a + 744) if i not in listed]
    assert len(absent) == 48 and np.isnan(vals[absent]).all() and all(codes[i] is None for i in absent)
    assert absent[0] == d03._ix("2012-10-30 00:00") and absent == list(range(absent[0], absent[0] + 48))
    # the two inferred hours keep their value and carry the code "I"
    i13, i14 = d03._ix("2012-10-29 13:00"), d03._ix("2012-10-29 14:00")
    assert (vals[i13], vals[i14]) == (2.048, 1.912) and codes[i13] == codes[i14] == "I"
    assert d03.code_runs(codes) == [[i13, 2, "I"]]
    assert np.isnan(vals[:a]).all() and np.isnan(vals[a + 744:]).all()  # nothing outside the month


def test_parse_real_hourly_week_and_predictions_share_the_grid():
    obs = d03.rows_of(fx("hourly_8727520_202306_week.json"), "data")
    prd = d03.rows_of(fx("predictions_8727520_202306_week.json"), "predictions")
    assert len(obs) == len(prd) == 168
    assert [r["t"] for r in obs] == [r["t"] for r in prd]  # same hourly stamps
    vo, co = _grid_vals()
    vp, _ = _grid_vals()
    d03.fill_rows(obs, vo, co)
    d03.fill_rows(prd, vp)
    a = d03._ix("2023-06-01 00:00")
    assert vo[a] == -0.022 and vp[a] == -0.393
    assert np.array_equal(np.isfinite(vo), np.isfinite(vp)) and np.isfinite(vp).sum() == 168
    bad = [r["t"] for r in obs if r["f"] != "0,0"]  # one real inferred hour in that week
    assert len(bad) == 1 and d03.code_runs(co) == [[d03._ix(bad[0]), 1, "I"]]


def test_error_responses():
    assert d03.classify(fx("error_no_data.json")) == "empty" and d03.rows_of(fx("error_no_data.json"), "data") == []
    assert d03.classify(fx("error_no_msl.json")) == "no_msl"
    with pytest.raises(d03.NoDatum):
        d03.rows_of(fx("error_no_msl.json"), "data")
    assert d03.classify(fx("error_range_limit.json")) == "error"
    with pytest.raises(d03.CoopsError):
        d03.rows_of(fx("error_range_limit.json"), "data")
    assert d03.classify(fx("hourly_8727520_202306_week.json")) == "ok"


def test_fill_rows_skips_off_hour_and_off_grid_rows_and_empty_values():
    rows = [{"t": "2012-10-01 00:00", "v": "1.0", "f": "0,0"},
            {"t": "2012-10-01 00:06", "v": "9.0", "f": "0,0"},  # not on the hour
            {"t": "1995-12-31 23:00", "v": "9.0", "f": "0,0"},  # before the grid
            {"t": "2012-10-01 02:00", "v": "", "f": "0,0"},  # empty value = missing
            {"t": "2012-10-01 03:00", "v": "2.0", "f": "1,1"}]
    vals, codes = _grid_vals()
    info = d03.fill_rows(rows, vals, codes)
    assert (info["n_off_hour"], info["n_out_of_grid"], info["n_empty_value"]) == (1, 1, 1)
    a = d03._ix("2012-10-01 00:00")
    assert vals[a] == 1.0 and np.isnan(vals[a + 2]) and vals[a + 3] == 2.0 and codes[a + 3] == "IL"
    assert np.isfinite(vals).sum() == 2


def test_flag_code_and_runs():
    assert d03.flag_code("0,0") == "" and d03.flag_code("1,0") == "I" and d03.flag_code("0,1") == "L"
    assert d03.flag_code("1,1") == "IL" and d03.flag_code("0,1,0,1") == "f1f3" and d03.flag_code(None) == ""
    c = np.full(12, None, dtype=object)
    c[[2, 3, 4, 7, 8, 10]] = ["I", "I", "L", "I", "I", "IL"]
    assert d03.code_runs(c) == [[2, 2, "I"], [4, 1, "L"], [7, 2, "I"], [10, 1, "IL"]]
    assert d03.code_runs(np.full(5, None, dtype=object)) == []


def test_cached_retries_then_raises_and_caches_only_good_responses(tmp_path):
    ok = fx("hourly_8727520_202306_week.json")
    err = fx("error_range_limit.json")
    calls = []

    def flaky(url):
        calls.append(url)
        return err if len(calls) < 3 else ok

    assert d03._cached(tmp_path, "x/a", "u", flaky) == ok and len(calls) == 3
    assert d03._cached(tmp_path, "x/a", "u", flaky) == ok and len(calls) == 3  # served from the cache

    calls.clear()
    with pytest.raises(d03.CoopsError):
        d03._cached(tmp_path, "x/b", "u", lambda url: (calls.append(url), err)[1])
    assert len(calls) == d03.TRIES and not (tmp_path / "cache" / "x" / "b.json.gz").exists()

    nd = fx("error_no_data.json")  # "no data" is a valid answer: cached, not retried
    calls.clear()
    for _ in range(2):
        assert d03._cached(tmp_path, "x/c", "u", lambda url: (calls.append(url), nd)[1]) == nd
    assert len(calls) == 1


# ---------------------------------------------------------------- stations, screen, selection

def _stations_get(url):
    if url == d03.STATIONS_URL:
        return fx("stations_subset.json")
    if url == d03.STATION_URL.format(id="8725110"):
        return fx("station_8725110.json")
    raise AssertionError(url)


def test_stations_segments_and_candidates(tmp_path):
    st = d03.load_stations(tmp_path, _stations_get)
    assert "8725110" in st and st["8725110"]["name"] == "Naples" and st["8725110"]["lon"] == -81.8075
    assert d03.load_stations(tmp_path, lambda url: pytest.fail("cache not used")) == st
    seg = {g: d03.segment_of(s["state"], s["lat"], s["lon"]) for g, s in st.items()}
    assert seg == {"8311030": "NY-CT-RI", "8410140": "New-England", "8531680": "Mid-Atlantic",
                   "8720030": "SE-Atlantic", "8723214": "SE-Atlantic", "8724580": "Gulf-FL", "8725110": "Gulf-FL",
                   "8727520": "Gulf-FL", "8761955": "Gulf-LA-MS-AL", "8771450": "Gulf-TX"}
    cand = sorted(g for g, s in st.items() if d03.is_candidate(s))
    # Ogdensburg (Great Lakes / not tidal) and Carrollton (river, not tidal) are out; NWLORTS stations are in
    assert cand == ["8410140", "8531680", "8720030", "8723214", "8724580", "8725110", "8727520", "8771450"]
    assert d03.segment_of("PR", 18.0, -66.0) is None


def test_screen_station_counts_months_with_msl(tmp_path):
    get = lambda url: fx("monthly_mean_8531680_1996_97.json")  # noqa: E731
    assert d03.screen_station(tmp_path, "8531680", get) == pytest.approx(24 / 360)


def test_screen_station_special_answers(tmp_path):
    assert d03.screen_station(tmp_path, "1", lambda u: fx("error_no_msl.json")) is None
    assert d03.screen_station(tmp_path, "2", lambda u: fx("error_no_data.json")) == 0.0
    rows = {"data": [{"year": "1996", "month": "1", "MSL": "0.1"}, {"year": "1996", "month": "2", "MSL": ""},
                     {"year": "1995", "month": "12", "MSL": "0.1"}]}  # empty MSL and out-of-grid month do not count
    assert d03.screen_station(tmp_path, "3", lambda u: rows) == pytest.approx(1 / 360)


def _toy_pool():
    seg = {}
    for s, k in (("A", 5), ("B", 5), ("C", 2), ("D", 1)):
        for j in range(k):
            seg[f"{s}{j}"] = s
    seg["F1"], seg["F2"] = "A", "B"
    cov = {g: 0.9 for g in seg}
    cov["A0"] = 0.5  # below the rule: never drawn
    cov["F2"] = 0.1  # forced stations ignore the rule
    cov["B4"] = None  # no MSL
    return cov, seg


def test_select_stations_deterministic_forced_and_round_robin():
    cov, seg = _toy_pool()
    a, info = d03.select_stations(cov, seg, n=8, seed=7, forced=["F1", "F2"])
    b, _ = d03.select_stations(dict(reversed(list(cov.items()))), dict(reversed(list(seg.items()))), n=8, seed=7,
                               forced=["F2", "F1"])
    assert a == b == sorted(a) and len(a) == 8 and {"F1", "F2"} <= set(a)  # dict/forced order do not matter
    assert "A0" not in a and "B4" not in a
    assert info["pool_size"] == 11 and info["n_segments_in_pool"] == 4
    # equal allocation: forced count toward their segment; A and B hold F1/F2, so C and D fill first
    per = info["per_segment"]
    assert per["C"] == 2 and per["D"] == 1 and per["A"] + per["B"] == 5 and abs(per["A"] - per["B"]) <= 1
    # more requested than exist: everything eligible, no error
    allg, _ = d03.select_stations(cov, seg, n=99, seed=7, forced=["F1", "F2"])
    assert len(allg) == 2 + 11


def test_rejection_replaces_within_the_segment_and_leaves_other_draws():
    cov, seg = _toy_pool()
    base, _ = d03.select_stations(cov, seg, n=8, seed=7, forced=["F1", "F2"])
    victim = next(g for g in base if g not in ("F1", "F2") and seg[g] == "B")
    new, _ = d03.select_stations(cov, seg, n=8, seed=7, forced=["F1", "F2"], rejected=[victim])
    assert victim not in new and len(new) == 8
    assert set(base) - set(new) == {victim}  # every other station stays
    added = (set(new) - set(base)).pop()
    assert seg[added] == "B"  # the next member of the same segment


# ---------------------------------------------------------------- end to end on a synthetic API

class FakeApi:
    """CO-OPS-shaped responses for a shortened grid (1996-1998). ``spec``: id -> (state, lat, lon, missing share of
    hours, first year with data, months proxy share). Records every request."""

    def __init__(self, spec, forced_off_list=()):
        self.spec, self.off, self.log = spec, set(forced_off_list), []

    def entry(self, g):
        state, lat, lon = self.spec[g][:3]
        return {"id": g, "name": f"St{g}", "state": state, "lat": lat, "lng": lon, "affiliations": "NWLON",
                "tidal": True, "greatlakes": False}

    def _hours(self, begin, end):
        return pd.date_range(pd.Timestamp(begin), pd.Timestamp(end) + pd.Timedelta(hours=23), freq="h")

    def __call__(self, url):
        self.log.append(url)
        if url == d03.STATIONS_URL:
            return {"stations": [self.entry(g) for g in self.spec if g not in self.off]}
        if url.startswith(d03.STATION_URL.split("{")[0]):
            return {"stations": [self.entry(url.rsplit("/", 1)[1][:-5])]}
        q = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
        g, prod = q["station"], q["product"]
        state, lat, lon, miss, first, proxy = self.spec[g]
        if prod != "monthly_mean":  # the screen asks for the whole span; hourly and predictions are limited to a year
            assert (pd.Timestamp(q["end_date"]) - pd.Timestamp(q["begin_date"])).days <= 365
        assert (q["datum"], q["units"], q["time_zone"], q["format"]) == ("MSL", "metric", "gmt", "json")
        if proxy is None and prod == "monthly_mean":
            return fx("error_no_msl.json")
        if prod == "monthly_mean":
            m = pd.date_range(pd.Timestamp(q["begin_date"]), pd.Timestamp(q["end_date"]), freq="MS")
            m = m[: int(round(proxy * len(m)))]
            return {"data": [{"year": str(t.year), "month": str(t.month), "MSL": "0.01"} for t in m]}
        h = self._hours(q["begin_date"], q["end_date"])
        k = (h - pd.Timestamp("1996-01-01")) / pd.Timedelta(hours=1)
        v = 0.5 * np.sin(2 * np.pi * k / 12.42) + 0.001 * int(g[-3:])
        if prod == "predictions":
            assert q["interval"] == "h"
            return {"predictions": [{"t": f"{t:%Y-%m-%d %H:%M}", "v": f"{x:.3f}"} for t, x in zip(h, v)]}
        assert prod == "hourly_height"
        keep = (h.year >= first) & ((k.astype(int) * 7 + int(g[-3:])) % 100 >= miss * 100)
        f = np.where(k.astype(int) % 250 == 3, "1,0", "0,0")
        rows = [{"t": f"{t:%Y-%m-%d %H:%M}", "v": f"{x:.3f}", "s": "0.01", "f": fl}
                for t, x, fl, kp in zip(h, v, f, keep) if kp]
        return {"metadata": {"id": g}, "data": rows} if rows else fx("error_no_data.json")


def _spec():
    s = {}
    n = 0

    def add(state, lat, lon, k, miss=0.02, first=1996, proxy=1.0):
        nonlocal n
        for _ in range(k):
            n += 1
            s[f"1{n:06d}"] = (state, lat, lon, miss, first, proxy)
    add("NJ", 40.4, -74.0, 1)  # 1000001: forced, Mid-Atlantic
    add("FL", 26.1, -81.8, 1, first=1998)  # 1000002: forced, data in 1998 only (fails the rule, kept) and off-list
    add("FL", 29.1, -83.0, 1)  # 1000003: forced
    add("TX", 29.3, -94.8, 4)
    add("LA", 29.9, -90.1, 3)
    add("NC", 35.2, -75.7, 3)
    add("ME", 44.9, -67.0, 3)
    add("NY", 40.7, -74.0, 3)
    add("FL", 30.6, -81.4, 3)
    add("TX", 29.0, -95.0, 1, proxy=None)  # no MSL: out of the pool
    add("TX", 27.0, -97.0, 2, proxy=0.5)  # short record by the screen: out of the pool
    return s


@pytest.fixture
def small(monkeypatch):
    """Shortened grid 1996-1998 and 6 stations (3 forced) so the end-to-end build is fast."""
    spec = _spec()
    monkeypatch.setattr(d03, "GRID_END", pd.Timestamp("1998-12-31 23:00"))
    monkeypatch.setattr(d03, "SPLITS", {"calibration": ("1996-01-01", "1997-01-01"), "val": ("1997-01-01", "1998-01-01"),
                                        "test": ("1998-01-01", "1999-01-01")})
    monkeypatch.setattr(d03, "N_STATIONS", 9)
    monkeypatch.setattr(d03, "FORCED", {"1000001": "NJ", "1000002": "FL gauge retired", "1000003": "FL control"})
    return spec


def test_build_end_to_end(tmp_path, small):
    spec = small
    api = FakeApi(spec, forced_off_list=["1000002"])
    # the Texas station the draw would pick has a complete-looking screen but 35% of its hours missing:
    # rejected after the exact check, replaced by another Texas station
    seg = {g: d03.segment_of(v[0], v[1], v[2]) for g, v in spec.items()}
    cov = {g: v[5] for g, v in spec.items()}
    pick, _ = d03.select_stations(cov, seg, forced=list(d03.FORCED), n=9)
    bad = next(g for g in pick if spec[g][0] == "TX")
    spec[bad] = (*spec[bad][:3], 0.35, 1996, 1.0)
    series, meta = d03.build(tmp_path, _get=api)
    n = 3 * 8760 + 24  # 1996 is a leap year
    assert d03._n() == n and len(series) == len(meta["entities"]) == 9
    assert all(len(y) == n and y.dtype == np.float64 for y in series)
    assert meta["entities"] == sorted(meta["entities"]) and {"1000001", "1000002", "1000003"} <= set(meta["entities"])
    # contract keys
    for k in ("name", "entities", "freq", "start", "end", "time_zone", "stamp", "units", "split_index", "raw_nan_share",
              "selection", "single_source", "source", "licence"):
        assert k in meta
    assert meta["name"] == "d03_coops" and meta["freq"] == "1h" and meta["time_zone"] == "UTC"
    assert meta["single_source"] is False and "[verified" in meta["licence"]
    assert meta["split_index"] == {"calibration": [0, 8784], "val": [8784, 17544], "test": [17544, n]}
    assert [len(meta[k]) for k in ("entity_names", "state", "lat", "lon", "segment")] == [9] * 5
    # the forced station without data before 1998 is kept and reported as failing the rule
    f2 = meta["entities"].index("1000002")
    assert np.isnan(series[f2][:17544]).all() and np.isfinite(series[f2][17544:]).any()
    assert "FAILS" in meta["selection"]["forced_status"]["1000002"]
    assert meta["selection"]["forced_status"]["1000001"] == "passes the coverage rule"
    # no-MSL and short-screen stations never enter; the 60%-missing one was drawn, rejected, replaced
    assert not {"1000023", "1000024", "1000025"} & set(meta["entities"])
    assert bad not in meta["entities"] and meta["selection"]["rejected_after_exact_check"][bad]["reason"].startswith("exact")
    assert meta["selection"]["n_no_msl"] == 1
    for g in meta["entities"]:
        if g != "1000002":
            assert meta["coverage_exact"][g] >= 0.8
    # every non-forced entity is a pool member; segments are balanced (8 segments present in the draw)
    segs = meta["selection"]["segments"]
    assert sum(len(v) for v in segs.values()) == 9 and max(len(v) for v in segs.values()) <= 3
    # values placed at the right hour, absent hours NaN, flags recorded as runs
    g0 = "1000001"
    y = series[meta["entities"].index(g0)]
    h = 100
    assert y[h] == pytest.approx(0.5 * np.sin(2 * np.pi * h / 12.42) + 0.001 * int(g0[-3:]), abs=6e-4) or np.isnan(y[h])
    assert 0.01 < meta["raw_nan_share_by_entity"][g0] < 0.05
    runs = meta["flag_runs"][g0]
    assert runs and all(r[2] == "I" for r in runs) and all(isinstance(x, int) for r in runs for x in r[:2])
    flagged = {r[0] for r in runs}
    assert flagged <= {k for k in range(3, n, 250)} and meta["flag_note"]["vocabulary"] == ["I"]
    assert all(r[0] >= 17544 for r in meta["flag_runs"]["1000002"])  # no flag before the first observed year
    json.dumps(meta)  # serialisable for save_series
    # requests: one calendar year each, never repeated; the forced off-list station was fetched by id
    assert any(u == d03.STATION_URL.format(id="1000002") for u in api.log)
    assert len(api.log) == len(set(api.log))
    hourly = [u for u in api.log if "product=hourly_height" in u]
    assert max((pd.Timestamp(dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(u).query))["end_date"])
                - pd.Timestamp(dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(u).query))["begin_date"])).days
               for u in hourly) <= 365
    # early stop: the 60%-missing station cannot reach 80% after two of three years, so its third year is never requested
    bad_hourly = [u for u in hourly if f"station={bad}" in u]
    assert len(bad_hourly) == 2
    # a second build is served from raw_dir: no requests, identical values
    api2 = FakeApi(spec, forced_off_list=["1000002"])
    series2, meta2 = d03.build(tmp_path, _get=api2)
    assert api2.log == [] and io.values_sha256(series2) == io.values_sha256(series) and meta2 == meta


def test_build_is_deterministic_across_fresh_raw_dirs(tmp_path, small):
    a = d03.build(tmp_path / "a", _get=FakeApi(small, forced_off_list=["1000002"]))
    b = d03.build(tmp_path / "b", _get=FakeApi(dict(reversed(list(small.items()))), forced_off_list=["1000002"]))
    assert a[1] == b[1] and io.values_sha256(a[0]) == io.values_sha256(b[0])


def test_shadow_same_entities_and_grid(tmp_path, small):
    api = FakeApi(small, forced_off_list=["1000002"])
    series, meta = d03.build(tmp_path, _get=api)
    api.log.clear()
    shadow, smeta = d03.build_shadow(tmp_path, _get=api)
    assert smeta["name"] == "d03_coops_shadow" and smeta["entities"] == meta["entities"]
    assert smeta["split_index"] == meta["split_index"] and smeta["start"] == meta["start"] and smeta["end"] == meta["end"]
    assert len(shadow) == len(series) and all(len(s) == len(y) for s, y in zip(shadow, series))
    assert all("product=predictions" in u and "interval=h" in u for u in api.log) and len(api.log) == 9 * 3
    # predictions are complete, including where the gauge has no data (the retired forced station before 1998)
    f2 = meta["entities"].index("1000002")
    assert np.isfinite(shadow[f2]).all() and np.isnan(series[f2][:17544]).all()
    assert smeta["raw_nan_share"] == 0.0 and smeta["shadow_unavailable"] == []
    # the fake gauge reads the prediction itself, so observed minus predicted is 0 wherever it has data
    ok = np.isfinite(series[0])
    assert np.allclose(series[0][ok], shadow[0][ok], atol=1e-12)
    json.dumps(smeta)
    api.log.clear()
    d03.build_shadow(tmp_path, _get=api)  # raw cache: nothing refetched
    assert api.log == []


def test_save_series_round_trip(tmp_path, small):
    pytest.importorskip("pyarrow")
    series, meta = d03.build(tmp_path / "raw", _get=FakeApi(small, forced_off_list=["1000002"]))
    p = tmp_path / "out" / "d03_coops.parquet"
    io.save_series(series, p, meta)
    back = io.load_series(p)
    assert len(back) == 9 and np.allclose(np.nan_to_num(back[0]), np.nan_to_num(series[0]), atol=1e-6)
    assert json.loads(p.with_suffix(".json").read_text())["values_sha256"] == io.values_sha256(series)
