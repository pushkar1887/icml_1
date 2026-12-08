"""D2 builder (EPA AQS hourly PM2.5, California), offline.

Fixtures (tests/fixtures/d02/):
  * ``al_2025_head_real.csv``: real rows from the head of hourly_88101_2025.zip (Alabama, fetched 2026-12-08 with an
    HTTP range request): shows the real column layout, quoting and the non-California rows the builder must skip.
  * ``ca_scenarios.csv``: hand-made California rows in the same format for one monitor-hour rule each (UTC
    placement, T640 rule, duplicates, qualifiers, negative values, off-grid and off-hour rows).
The end-to-end tests write tiny yearly zips (the real file names and layout: local-year files, Date Local in
standard time = UTC-8) for a 6-month grid and run ``build`` on them.
"""

import csv
import http.server
import io as _io
import json
import threading
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow")

from mnarfm import io  # noqa: E402
from mnarfm.data import d02_aqs as d02  # noqa: E402

FIX = Path(__file__).parent / "fixtures" / "d02"
HEADER = ["State Code", "County Code", "Site Num", "Parameter Code", "POC", "Latitude", "Longitude", "Datum",
          "Parameter Name", "Date Local", "Time Local", "Date GMT", "Time GMT", "Sample Measurement",
          "Units of Measure", "MDL", "Uncertainty", "Qualifier", "Method Type", "Method Code", "Method Name",
          "State Name", "County Name", "Date of Last Change"]
LC = "Micrograms/cubic meter (LC)"


def _fix(name):
    return pd.read_csv(FIX / name, dtype=str, keep_default_na=False)


def _clean(df, acc=None):
    acc = acc or d02._Acc()
    return d02._clean(df, acc), acc


def _mid(county, site, poc):
    return (county * 10_000 + site) * 100 + poc


# ---------------------------------------------------------------- parsing and the monitor-hour rules

def test_real_format_header_and_columns():
    df = _fix("al_2025_head_real.csv")
    assert list(df.columns) == HEADER
    assert set(d02.USECOLS) <= set(df.columns)
    assert set(df["State Code"]) == {"01"} and set(df["Units of Measure"]) == {LC}
    assert set(df["Qualifier"]) >= {"", "IM", "SX", "6", "V"}  # qualifier column as in the real file


def test_clean_real_rows_on_real_grid():
    """Real rows parse: Time GMT is the hour start; qualifiers, method code and the packed monitor id are kept."""
    df = _fix("al_2025_head_real.csv")
    rows, acc = _clean(df)
    assert len(rows) == len(df) == 13 and acc.stats["n_outside_grid"] == 0
    first = rows.iloc[0]
    assert first["t"] == d02._ix("2025-01-01 06:00") and first["value"] == 1.0
    assert int(first["mid"]) == _mid(3, 10, 3) and d02.entity_id(int(first["mid"])) == "06-003-0010-88101-3"
    assert set(acc.quals) >= {"", "IM", "SX", "6", "V"}
    assert acc.units == {LC}


def test_grid_placement_utc_and_lead_in():
    """UTC placement: the row for 2017-01-01 00:00 UTC is grid index 0 although its Date Local is 2016-12-31."""
    rows, acc = _clean(_fix("ca_scenarios.csv"))
    a = rows[rows["mid"] == _mid(1, 7, 1)].set_index("t")
    assert a.loc[0, "value"] == 11.5
    assert acc.stats["n_outside_grid"] == 1  # 2016-12-31 23:00 UTC, one hour before the grid
    assert 10 not in a.index  # 10:30 is not on the hour
    assert acc.stats["n_bad_timestamp"] == 1


def test_negative_values_kept():
    rows, _ = _clean(_fix("ca_scenarios.csv"))
    a = rows[rows["mid"] == _mid(1, 7, 1)].set_index("t")
    assert a.loc[1, "value"] == -1.5


def test_t640_original_methods_dropped_corrected_kept():
    df = _fix("ca_scenarios.csv")
    rows, acc = _clean(df)
    rows = d02._dedupe(rows, acc)
    b = rows[rows["mid"] == _mid(19, 8, 3)].set_index("t")
    assert b.loc[0, "value"] == 7.0 and b.loc[0, "method"] == 736  # 236 (10.0) lost to 736 (7.0)
    assert 1 not in b.index  # only a 238 row: dropped, so the hour is absent (NaN), not filled from anything
    assert b.loc[2, "value"] == 4.0 and b.loc[2, "method"] == 638
    assert acc.stats["n_t640_original_dropped"] == 2 and dict(acc.dropped_methods) == {"236": 1, "238": 1}


def test_duplicates_resolved_by_the_documented_rule():
    rows, acc = _clean(_fix("ca_scenarios.csv"))
    n_before = len(rows)
    rows = d02._dedupe(rows, acc)
    a = rows[rows["mid"] == _mid(1, 7, 1)].set_index("t")
    assert a.loc[3, "value"] == 6.0  # latest Date of Last Change wins
    assert a.loc[4, "value"] == 9.0  # a numeric value beats a newer blank row
    assert acc.stats["n_duplicate_rows_dropped"] == 2 and len(rows) == n_before - 2
    assert not rows.duplicated(["mid", "t"]).any()


def test_duplicate_rule_is_order_independent():
    df = _fix("ca_scenarios.csv")
    outs = []
    for d in (df, df.iloc[::-1].reset_index(drop=True), df.sample(frac=1, random_state=3).reset_index(drop=True)):
        rows, acc = _clean(d)
        # qualifier codes depend on first-seen order, so compare strings
        r = d02._dedupe(rows, acc)
        r = r.assign(qs=[acc.quals[c] for c in r["q"]]).drop(columns="q")
        outs.append(r.sort_values(["mid", "t"]).reset_index(drop=True))
    pd.testing.assert_frame_equal(outs[0], outs[1])
    pd.testing.assert_frame_equal(outs[0], outs[2])


def test_absent_hours_are_nan_never_filled():
    acc = d02._Acc()
    rows = d02._dedupe(d02._clean(_fix("ca_scenarios.csv"), acc), acc)
    a = rows[rows["mid"] == _mid(1, 7, 1)]
    y = np.full(d02._n(), np.nan)
    y[a["t"].to_numpy()] = a["value"].to_numpy()
    assert np.isnan(y[2]) and np.isnan(y[12:]).all()
    assert np.isfinite(y[[0, 1, 3, 4, 5, 6, 7, 8, 9, 11]]).all()


def test_units_and_parameter_guards():
    df = _fix("ca_scenarios.csv")
    acc = d02._Acc()
    d02._clean(df.assign(**{"Units of Measure": "Parts per billion"}), acc)
    assert acc.units == {"Parts per billion"}  # build() raises on this set (see test_build_rejects_unexpected_units)
    with pytest.raises(ValueError, match="Parameter Code"):
        d02._clean(df.assign(**{"Parameter Code": "44201"}), d02._Acc())


def test_qualifier_runs():
    acc = d02._Acc()
    rows = d02._dedupe(d02._clean(_fix("ca_scenarios.csv"), acc), acc)
    a = rows[rows["mid"] == _mid(1, 7, 1)]
    fire = {acc.qcode[c] for c in d02.FIRE_QUALIFIERS if c in acc.qcode}
    f = a[a["q"].isin(fire)]
    got = d02._runs(f["t"].to_numpy(), np.array(acc.quals, dtype=object)[f["q"].to_numpy()])
    assert got == [[5, 3, "RT"], [8, 1, "IT"], [9, 1, "RT"]]  # SX at t=11 is a QA code: no run


def test_runs_function():
    t = np.array([2, 3, 4, 7, 8, 9, 10])
    c = np.array(["RT", "RT", "IT", "IT", "IT", "RT", "RT"], dtype=object)
    assert d02._runs(t, c) == [[2, 2, "RT"], [4, 1, "IT"], [7, 2, "IT"], [9, 2, "RT"]]
    assert d02._runs(np.array([], int), np.array([], object)) == []


# ---------------------------------------------------------------- selection

def _cov(n_counties=6, per=4, seed=0):
    rng = np.random.default_rng(seed)
    cov, cty = {}, {}
    for c in range(n_counties):
        for k in range(per):
            e = f"06-{c + 1:03d}-{k + 1:04d}-88101-1"
            cov[e], cty[e] = float(0.7 + 0.3 * rng.random()), f"{c + 1:03d}"
    return cov, cty


def test_selection_deterministic_and_order_free():
    cov, cty = _cov()
    a, info = d02.select_monitors(cov, cty, n=10, seed=7, min_cov=0.8)
    shuffled = dict(reversed(list(cov.items())))
    b, _ = d02.select_monitors(shuffled, cty, n=10, seed=7, min_cov=0.8)
    assert a == b and a == sorted(a) and len(a) == len(set(a))
    c, _ = d02.select_monitors(cov, cty, n=10, seed=8, min_cov=0.8)
    assert a != c  # the seed matters
    assert all(cov[m] >= 0.8 for m in a)
    assert info["pool_size"] == sum(v >= 0.8 for v in cov.values())


def test_selection_round_robin_spreads_over_counties():
    cov = {f"06-{c:03d}-{k:04d}-88101-1": 0.95 for c in range(1, 6) for k in range(1, 6)}
    cty = {e: e.split("-")[1] for e in cov}
    a, info = d02.select_monitors(cov, cty, n=5, seed=1, min_cov=0.8)
    assert len({cty[m] for m in a}) == 5 and info["rounds"] == 1
    b, info2 = d02.select_monitors(cov, cty, n=12, seed=1, min_cov=0.8)
    counts = pd.Series([cty[m] for m in b]).value_counts()
    assert counts.max() - counts.min() <= 1 and info2["rounds"] == 3
    assert set(a) <= set(d02.select_monitors(cov, cty, n=10, seed=1, min_cov=0.8)[0])  # nested for one seed


def test_selection_small_pool_returns_all():
    cov, cty = _cov(2, 2)
    a, _ = d02.select_monitors(cov, cty, n=60, seed=1, min_cov=0.0)
    assert len(a) == 4


# ---------------------------------------------------------------- end to end on tiny yearly zips

MINI_START, MINI_END, MINI_SEL_END = "2017-01-01 00:00", "2017-06-30 23:00", "2017-04-30 23:00"
# (county, county name, site, poc, observed share, lat)
MONITORS = [
    (1, "Alameda", 1, 1, 0.95, 37.1), (1, "Alameda", 2, 1, 0.90, 37.2), (1, "Alameda", 3, 1, 0.85, 37.3),
    (19, "Fresno", 1, 1, 0.99, 36.1), (19, "Fresno", 2, 1, 0.81, 36.2),
    (37, "Los Angeles", 1, 1, 0.95, 34.1), (37, "Los Angeles", 2, 1, 0.50, 34.2),
    (67, "Sacramento", 1, 1, 0.90, 38.1),
    (73, "San Diego", 1, 1, 0.85, 32.1), (73, "San Diego", 1, 2, 0.95, 32.1)]  # two POCs at one site
N_MINI = 4344  # 181 days


def _value(mid, t):
    return float(5 + (mid % 97) * 0.1 + (t % 24) * 0.5)


def _observed(mid, share):
    rng = np.random.default_rng(mid)
    obs = rng.random(N_MINI) < share
    obs[100:110] = obs[200:205] = True  # the qualifier hours are always observed
    return obs


def _write_zip(path, rows, header=HEADER, cell_units=LC):
    buf = _io.StringIO()
    w = csv.writer(buf, quoting=csv.QUOTE_NONNUMERIC, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(Path(path).name.replace(".zip", ".csv"), buf.getvalue())


def _row(cty, cname, site, poc, lat, ts, val, q="", mc="209", units=LC, state="06", lc="2026-01-01"):
    loc = ts - pd.Timedelta(hours=8)  # California local standard time
    return [state, f"{cty:03d}", f"{site:04d}", "88101", poc, lat, -120.0, "NAD83", "PM2.5 - Local Conditions",
            loc.strftime("%Y-%m-%d"), loc.strftime("%H:%M"), ts.strftime("%Y-%m-%d"), ts.strftime("%H:%M"), val,
            units, 5, "", q, "FEM", mc, "Met One BAM-1022 Mass Monitor", "California" if state == "06" else "Alabama",
            cname, lc]


def _make_raw(raw_dir, units=LC, header=HEADER):
    """Yearly zips 2016 and 2017 in the real layout: a file holds one LOCAL year (Date Local, UTC-8)."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    by_year = {2016: [], 2017: []}
    start = pd.Timestamp(MINI_START)
    for cty, cname, site, poc, share, lat in MONITORS:
        mid = _mid(cty, site, poc)
        obs = _observed(mid, share)
        for i in range(-8, N_MINI):  # 8 lead-in hours before the grid
            ts = start + pd.Timedelta(hours=i)
            if i >= 0 and not obs[i]:
                continue
            q = "RT" if 100 <= i < 110 else "IT" if 200 <= i < 205 else ""
            r = _row(cty, cname, site, poc, lat, ts, _value(mid, i), q, units=units)
            by_year[(ts - pd.Timedelta(hours=8)).year].append(r)
    extra = [_row(1, "Alameda", 1, 1, 37.1, pd.Timestamp("2017-03-01 12:00"), 99.0, mc="236"),  # T640 original
             _row(3, "Baldwin", 10, 3, 30.5, pd.Timestamp("2017-03-01 12:00"), 1.0, state="01")]
    by_year[2017] += extra
    for y, rows in by_year.items():
        _write_zip(raw_dir / f"hourly_88101_{y}.zip", rows, header)
    return by_year


@pytest.fixture
def mini(monkeypatch):
    monkeypatch.setattr(d02, "GRID_START", pd.Timestamp(MINI_START))
    monkeypatch.setattr(d02, "GRID_END", pd.Timestamp(MINI_END))
    monkeypatch.setattr(d02, "SELECT_END", pd.Timestamp(MINI_SEL_END))
    monkeypatch.setattr(d02, "SPLITS", {"calibration": ("2017-01-01", "2017-04-01"), "val": ("2017-04-01", "2017-05-01"),
                                        "test": ("2017-05-01", "2017-07-01")})
    monkeypatch.setattr(d02, "N_MONITORS", 5)


def test_read_year_keeps_california_only_and_counts_file_rows(tmp_path, mini):
    by_year = _make_raw(tmp_path)
    df, total = d02._read_year(tmp_path, 2017)
    assert total == len(by_year[2017]) and set(df["State Code"]) == {"06"} and len(df) == total - 1
    assert (tmp_path / "ca" / "hourly_88101_2017_CA.csv.gz").exists()
    (tmp_path / "hourly_88101_2017.zip").unlink()  # second read comes from the cache
    df2, total2 = d02._read_year(tmp_path, 2017)
    assert total2 == total and df2.equals(df)


def test_build_end_to_end(tmp_path, mini):
    _make_raw(tmp_path)
    series, meta = d02.build(tmp_path)
    N = d02._n()
    assert N == N_MINI and len(series) == 5 and all(y.shape == (N,) and y.dtype == np.float64 for y in series)
    # contract keys
    for k in ("name", "entities", "freq", "start", "end", "time_zone", "stamp", "units", "split_index",
              "raw_nan_share", "selection", "single_source", "source", "licence", "qualifier_runs",
              "null_reason_codes", "county_code", "county", "site", "poc", "lat", "lon", "method_codes"):
        assert k in meta, k
    assert meta["name"] == "d02_aqs" and meta["freq"] == "1h" and meta["time_zone"] == "UTC"
    assert meta["single_source"] is False and meta["null_reason_codes"]["status"] == "deferred"
    assert meta["start"] == str(pd.Timestamp(MINI_START)) and meta["end"] == str(pd.Timestamp(MINI_END))
    json.dumps(meta)  # fully serialisable
    ents = meta["entities"]
    assert ents == sorted(ents) and len(set(ents)) == 5 == len(meta["county_code"]) == len(meta["poc"])
    # round-robin over counties: five counties, one monitor each
    assert len(set(meta["county_code"])) == 5 and meta["selection"]["pool_size"] == 8
    assert meta["selection"]["min_coverage"] == 0.8 and meta["selection"]["relaxed"] is False
    assert meta["selection"]["n_sites_with_data"] == 9  # 10 monitors, one site with two POCs
    # one POC per site: San Diego site 1 appears only through POC 2 (more hours), and low coverage is out
    sd = [i for i, e in enumerate(ents) if meta["county_code"][i] == "073"]
    if sd:
        assert meta["poc"][sd[0]] == 2
    assert "06-037-0002-88101-1" not in ents  # 50% coverage
    # values: exact grid placement, NaN where absent, values as written (UTC hour start)
    for e, y in zip(ents, series):
        _, c, s, _, p = e.split("-")
        mid = _mid(int(c), int(s), int(p))
        share = next(sh for cc, _, ss, pp, sh, _ in MONITORS if (cc, ss, pp) == (int(c), int(s), int(p)))
        obs = _observed(mid, share)
        assert np.array_equal(np.isfinite(y), obs)
        assert np.allclose(y[obs], [_value(mid, t) for t in np.flatnonzero(obs)])
    # the 236 row (99.0) never enters; 2017-03-01 12:00 = hour index
    t_x = int((pd.Timestamp("2017-03-01 12:00") - pd.Timestamp(MINI_START)) / pd.Timedelta(hours=1))
    assert meta["build_counts"]["n_t640_original_dropped"] == 1
    assert all(not np.any(y == 99.0) for y in series) and t_x > 0
    # splits are half-open absolute indices over the whole grid
    sp = meta["split_index"]
    assert sp == {"calibration": [0, 90 * 24], "val": [90 * 24, 120 * 24], "test": [120 * 24, N]}
    assert 0 <= meta["raw_nan_share"] < 0.3 and set(meta["raw_nan_share_by_period"]) == set(sp)
    # qualifier runs (the same hours for every monitor)
    for e in ents:
        assert meta["qualifier_runs"][e] == [[100, 10, "RT"], [200, 5, "IT"]]
    assert meta["qualifier_vocabulary_in_runs"] == ["IT", "RT"]
    # counts: file rows, lead-in rows clipped (8 hours x 10 monitors, minus none off-hour)
    assert meta["build_counts"]["n_outside_grid"] == 8 * len(MONITORS)  # the lead-in hours, clipped
    assert set(meta["build_counts"]["files"]) == {"2016", "2017"} and meta["source"]["lead_in_year"] == 2016


def test_build_deterministic_and_cache_independent(tmp_path, mini):
    a, b = tmp_path / "a", tmp_path / "b"
    _make_raw(a)
    s1, m1 = d02.build(a)
    s2, m2 = d02.build(a)  # second build reads the California cache
    _make_raw(b)
    s3, m3 = d02.build(b)
    h = io.values_sha256(s1)
    assert h == io.values_sha256(s2) == io.values_sha256(s3)
    assert json.dumps(m1, sort_keys=True) == json.dumps(m2, sort_keys=True) == json.dumps(m3, sort_keys=True)


def test_build_roundtrip_through_save_series(tmp_path, mini):
    _make_raw(tmp_path / "raw")
    series, meta = d02.build(tmp_path / "raw")
    p = tmp_path / "out" / "d02_aqs.parquet"
    io.save_series(series, p, meta)
    back = io.load_series(p)
    assert len(back) == 5 and io.values_sha256(back) == json.loads(p.with_suffix(".json").read_text())["values_sha256"]
    assert all(np.array_equal(np.isnan(a), np.isnan(b)) for a, b in zip(series, back))


def test_selection_threshold_steps_down_when_pool_is_small(tmp_path, mini, monkeypatch):
    _make_raw(tmp_path)
    monkeypatch.setattr(d02, "N_MONITORS", 9)  # only 8 sites reach 80%; the ninth is at 50%
    series, meta = d02.build(tmp_path)
    assert len(series) == 9 and meta["selection"]["relaxed"] is True and meta["selection"]["min_coverage"] == 0.5
    assert meta["selection"]["pool_by_threshold"] == {"0.80": 8, "0.70": 8, "0.60": 8, "0.50": 9}
    monkeypatch.setattr(d02, "N_MONITORS", 10)
    with pytest.raises(ValueError, match="fewer than 10 monitors"):
        d02.build(tmp_path)


def test_build_rejects_unexpected_units(tmp_path, mini):
    _make_raw(tmp_path, units="Parts per billion")
    with pytest.raises(ValueError, match="unexpected units"):
        d02.build(tmp_path)


def test_read_year_reports_missing_columns(tmp_path, mini):
    cut = [c for c in HEADER if c != "Time GMT"]
    tmp_path.mkdir(exist_ok=True)
    _write_zip(tmp_path / "hourly_88101_2017.zip", [], header=cut)
    with pytest.raises(ValueError, match="Time GMT"):
        d02._read_year(tmp_path, 2017)


def test_years_include_lead_in_year():
    assert d02._years() == list(range(2016, 2026))
    assert d02._n() == 78_888  # 2017-01-01 00:00 .. 2025-12-31 23:00
    sp = {k: [d02._ix(a), d02._ix(b)] for k, (a, b) in d02.SPLITS.items()}
    assert sp["calibration"][0] == 0 and sp["test"][1] == d02._n()
    assert sp["calibration"][1] == sp["val"][0] and sp["val"][1] == sp["test"][0]
    assert sp["calibration"][1] == d02._ix("2023-01-01") == (365 * 6 + 1) * 24  # 2020 is a leap year


# ---------------------------------------------------------------- network code (a local server, no internet)

class _Server:
    def __init__(self, payload, fail=0, truncate_once=False):
        self.payload, self.fail, self.truncate_once = payload, fail, truncate_once
        self.n, self.agents = 0, []
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                outer.n += 1
                outer.agents.append(self.headers.get("User-Agent"))
                if outer.n <= outer.fail:
                    self.send_error(503)
                    return
                if self.path.startswith("/missing"):
                    self.send_error(404)
                    return
                data, s, code = outer.payload, 0, 200
                rng = self.headers.get("Range")
                if rng:
                    a, b = rng.split("=")[1].split("-")
                    s, e = int(a), int(b) if b else len(data) - 1
                    body, code = data[s:e + 1], 206
                else:
                    body = data
                self.send_response(code)
                self.send_header("Content-Length", str(len(body)))
                if code == 206:
                    self.send_header("Content-Range", f"bytes {s}-{s + len(body) - 1}/{len(data)}")
                self.end_headers()
                if outer.truncate_once and len(body) > 1000 and not (rng or "").startswith("bytes=0-0"):
                    outer.truncate_once = False
                    self.wfile.write(body[: len(body) // 2])
                    self.wfile.flush()
                    self.close_connection = True
                    return
                self.wfile.write(body)

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/hourly_88101_2024.zip"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def test_download_retries_resumes_and_sends_user_agent(tmp_path, monkeypatch):
    monkeypatch.setattr(d02.time, "sleep", lambda s: None)
    payload = np.random.default_rng(0).bytes(300_000)
    srv = _Server(payload, fail=2, truncate_once=True)
    try:
        dest = tmp_path / "x" / "hourly_88101_2024.zip"
        d02._download(srv.url, dest)
        assert dest.read_bytes() == payload and not dest.with_name(dest.name + ".part").exists()
        assert srv.n >= 5  # 2 x 503, size probe, truncated body, resumed rest
        assert all(a == d02.USER_AGENT and a.startswith("mnarfm-d02-builder/0.1") for a in srv.agents)
        n = srv.n
        d02._download(srv.url, dest)  # present: no request
        assert srv.n == n
    finally:
        srv.close()


def test_download_does_not_retry_a_404(tmp_path, monkeypatch):
    monkeypatch.setattr(d02.time, "sleep", lambda s: None)
    srv = _Server(b"x" * 10)
    try:
        import urllib.error
        with pytest.raises(urllib.error.HTTPError):
            d02._download(srv.url.replace("hourly_88101_2024.zip", "missing.zip"), tmp_path / "m.zip")
        assert srv.n == 1
    finally:
        srv.close()


def test_url_pattern_and_no_credentials():
    assert d02.URL.format(year=2025) == "https://aqs.epa.gov/aqsweb/airdata/hourly_88101_2025.zip"
    src = Path(d02.__file__).read_text()
    for bad in ("api_key", "API_KEY", "apikey", "password", "X-Api-Key", "environ"):
        assert bad not in src.replace("os.replace", ""), bad
