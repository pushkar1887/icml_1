"""D1 builder, offline: a fake Zenodo layout (Hourly2.zip + two forcing 7z) and hand-made Water Data API pages.

The fake files mimic the real ones (checked 2026-12-05): Hourly2/<gauge>_hourly.nc with ``streamflow`` (m3 s-1,
NaN = missing) and ``time`` ("hours since 1980-01-01 00:00:00", 394,488 hourly steps to 2024-12-31 23:00);
forcing members Data/CAMELSH/timeseries[_nonobs]/<gauge>.nc with ``DateTime`` and ``Rainf``. NetCDF3 (scipy) is
used so the tests need no h5py; the HDF5 reader has its own test (skipped without h5py).
"""

import functools
import http.server
import json
import threading
import urllib.parse
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow")

from mnarfm import io  # noqa: E402
from mnarfm.data import d01_camelsh as d01  # noqa: E402

FIX = Path(__file__).parent / "fixtures" / "d01"
N80 = 394_488  # hours 1980-01-01 .. 2024-12-31 (the real Hourly2 axis)
OFF90 = int((pd.Timestamp("1990-01-01") - pd.Timestamp("1980-01-01")) / pd.Timedelta(hours=1))
NOLI, BLANCO, A = "03465500", "08171000", "01011000"
# gauge -> (observed share of 1990-2024; in the original observed set, i.e. timeseries.7z?)
FAKE = {NOLI: (0.945, False), A: (0.95, True), "01013500": (0.90, True), "02000001": (0.90, True),
        "02000002": (0.85, True), "03000001": (0.99, True), "04000001": (0.82, True), "04000002": (0.50, True),
        "05000001": (0.81, True), "05000002": (0.99, True), BLANCO: (0.60, False)}


def _nc3(path, time_name, times, variables, time_kind):
    from scipy.io import netcdf_file

    f = netcdf_file(str(path), "w")
    f.createDimension("t", len(times))
    tv = f.createVariable(time_name, time_kind, ("t",))
    tv[:] = times
    tv.units = "hours since 1980-01-01 00:00:00"
    for name, (kind, arr, units) in variables.items():
        v = f.createVariable(name, kind, ("t",))
        v[:] = arr
        v.units = units
    f.close()
    return Path(path).read_bytes()


def _streamflow(g, share):
    rng = np.random.default_rng(int(g))
    y = (10 + 5 * np.sin(np.arange(N80) / 500) + rng.random(N80)).astype(np.float32)
    miss = rng.random(N80) >= share
    miss[:OFF90] = False  # coverage is judged on 1990-2024 only
    y[miss] = np.nan
    return y


def _h80(ts):
    return int((pd.Timestamp(ts) - pd.Timestamp("1980-01-01")) / pd.Timedelta(hours=1))


def _rain(g):
    return ((np.arange(N80) + int(g)) % 7 * 0.5).astype(np.float64)


ORIG_INDEX = d01._forcing_index
N_SEL = 9  # forced + priority + 7 pool gauges: everything that passes the rules


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    monkeypatch.setattr(d01, "API_PAUSE_S", 0.0)
    monkeypatch.setenv("no_proxy", "127.0.0.1")


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """raw dir with Hourly2.zip pre-placed (so nothing is downloaded) and the truth arrays."""
    d = tmp_path_factory.mktemp("d01world")
    raw = d / "raw"
    raw.mkdir()
    flows = {}
    with zipfile.ZipFile(raw / "Hourly2.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("Hourly2/", b"")
        for g, (share, _) in FAKE.items():
            flows[g] = _streamflow(g, share)
            if g == NOLI:  # the Helene loss: observed through 2024-09-27 15:00, NaN afterwards
                cut = _h80("2024-09-27 16:00")
                flows[g][_h80("2024-09-26"):cut] = 12.0
                flows[g][cut:] = np.nan
            zf.writestr(f"Hourly2/{g}_hourly.nc", _nc3(d / "x.nc", "time", np.arange(N80, dtype="f8"),
                                                          {"streamflow": ("f", flows[g], "m3 s-1")}, "d"))
    return raw, flows


@pytest.fixture(scope="module")
def forcing7z(world):
    """the two CAMELSH forcing archives, same member layout as the real ones (needs py7zr)."""
    py7zr = pytest.importorskip("py7zr")
    raw, _ = world
    for key, folder, keep in (("timeseries", "timeseries", True), ("timeseries_nonobs", "timeseries_nonobs", False)):
        with py7zr.SevenZipFile(raw / f"{key}.7z", "w") as z:
            for g, (_, obs) in FAKE.items():
                if obs == keep:
                    z.writestr(_nc3(raw.parent / "y.nc", "DateTime", np.arange(N80, dtype="i4"),
                                    {"Rainf": ("d", _rain(g), "kg m-2")}, "i"), f"Data/CAMELSH/{folder}/{g}.nc")
    return raw


def _fake_index(raw_dir):
    return {g: ("obs" if obs else "nonobs", f"Data/CAMELSH/{'timeseries' if obs else 'timeseries_nonobs'}/{g}.nc")
            for g, (_, obs) in FAKE.items()}


def _api(urls=None):
    pages = {k: json.loads((FIX / f"continuous_{k}.json").read_text()) for k in
             ("01011000_page1", "01011000_page2", "03465500_post", "03465500_helene")}
    locs = json.loads((FIX / "monitoring_locations.json").read_text())["features"]

    def get(url):
        if urls is not None:
            urls.append(url)
        q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        assert "api_key" not in q and "api_key" not in url
        if "/monitoring-locations/" in url:
            ids = q["id"][0].split(",")
            return {"features": [f for f in locs if f["id"] in ids]}
        gauge = q["monitoring_location_id"][0].replace("USGS-", "") if "monitoring_location_id" in q else A
        if "cursor" in q:
            return pages["01011000_page2"]
        if gauge == A:
            return pages["01011000_page1"]
        if gauge == NOLI:
            return pages["03465500_helene" if q["time"][0].startswith("2024-09") else "03465500_post"]
        return {"features": [], "links": []}
    return get


@pytest.fixture(scope="module")
def built(world):
    raw, flows = world
    mp = pytest.MonkeyPatch()  # pytest's monkeypatch is function-scoped
    mp.setattr(d01, "API_PAUSE_S", 0.0)
    mp.setattr(d01, "N_BASINS", N_SEL)
    mp.setattr(d01, "_forcing_index", _fake_index)
    urls = []
    try:
        series, meta = d01.build(raw, _get=_api(urls))
        yield series, meta, flows, raw, urls
    finally:
        mp.undo()


def test_grid_regular_and_lengths(built):
    series, meta, *_ = built
    assert len(series) == len(meta["entities"]) == N_SEL
    assert all(len(y) == d01.N == 322_872 for y in series) and all(y.dtype == np.float64 for y in series)
    assert meta["start"] == "1990-01-01 00:00:00" and meta["end"] == "2026-10-31 23:00:00" and meta["freq"] == "1h"
    assert d01.N == int((pd.Timestamp("2026-11-01") - pd.Timestamp("1990-01-01")) / pd.Timedelta(hours=1))
    json.dumps(meta)  # fully serialisable (io.save_series writes it)


def test_split_index_ranges(built):
    s = built[1]["split_index"]
    hours = lambda ts: int((pd.Timestamp(ts) - pd.Timestamp("1990-01-01")) / pd.Timedelta(hours=1))  # noqa: E731
    assert s["calibration"] == [0, hours("2015-01-01")] and s["val"] == [hours("2015-01-01"), hours("2020-01-01")]
    assert s["test"] == [hours("2020-01-01"), hours("2025-01-01")]
    assert s["excluded_interim"] == [hours("2025-01-01"), hours("2025-11-01")]
    assert s["post_release"] == [hours("2025-11-01"), d01.N]
    assert s["test"][1] == s["excluded_interim"][0] and s["excluded_interim"][1] == s["post_release"][0]


def test_camelsh_part_is_copied_with_nan_preserved(built):
    series, meta, flows, *_ = built
    for g, y in zip(meta["entities"], series):
        src = flows[g][OFF90:].astype(np.float64)
        assert np.array_equal(np.isnan(y[:d01.CAMELSH_N]), np.isnan(src))  # no gap filled, none invented
        assert np.array_equal(y[:d01.CAMELSH_N][~np.isnan(src)], src[~np.isnan(src)])
        assert np.isnan(y[d01.CAMELSH_N:d01._ix("2025-11-01")]).all()  # interim stays NaN
    assert any(np.isnan(y[:d01.CAMELSH_N]).any() for y in series)


def test_nolichucky_forced_and_selection_rule(built):
    series, meta, *_ = built
    e = meta["entities"]
    assert NOLI in e and e == sorted(e)  # forced; entity order = sorted gauge ids
    assert BLANCO in e  # priority gauge below the 80% rule but above 50%
    assert meta["selection"]["priority_status"]["03466500"].startswith("not included")  # absent from Hourly2
    assert "05000002" not in e and "04000002" not in e  # no HUC / coverage 0.5
    cov = meta["coverage_1990_2024"]
    assert all(cov[g] >= 0.8 for g in e if g not in (NOLI, BLANCO)) and 0.5 <= cov[BLANCO] < 0.8
    assert meta["selection"]["seed"] == d01.SEED and meta["selection"]["min_coverage"] == 0.8
    assert meta["selection"]["n_huc4_selected"] == len({h for h in meta["huc4"]})
    assert set(meta["selection"]["forced"]) == {NOLI}


def test_selection_deterministic_and_stratified():
    cov = {f"{i:08d}": 0.9 for i in range(60)}
    huc = {g: f"{i % 12:04d}" for i, g in enumerate(cov)}
    a, info = d01.select_basins(cov, huc, n=24, seed=7, forced=["00000003"])
    b, _ = d01.select_basins(dict(reversed(list(cov.items()))), dict(reversed(list(huc.items()))), n=24, seed=7, forced=["00000003"])
    c, _ = d01.select_basins(cov, huc, n=24, seed=8, forced=["00000003"])
    assert a == b and a != c and len(a) == 24 and "00000003" in a
    counts = pd.Series([huc[g] for g in a]).value_counts()
    assert counts.max() - counts.min() <= 1 and info["n_huc4_selected"] == 12  # equal allocation over HUC-4s
    low = {**cov, "00000001": 0.5}
    d, _ = d01.select_basins(low, huc, n=24, seed=7, forced=["00000003"])
    assert "00000001" not in d


def test_meta_fields(built):
    series, meta, *_ = built
    i = meta["entities"].index(NOLI)
    assert meta["huc4"][i] == "0601" and meta["huc_full"][i] == "060101080605"
    assert meta["lat"][i] == pytest.approx(36.1782, abs=1e-3) and meta["lon"][i] == pytest.approx(-82.4552, abs=1e-3)
    assert meta["drainage_area_km2"][i] == pytest.approx(805 * 2.589988, abs=0.01)
    assert meta["single_source"] is False and meta["name"] == "d01_camelsh" and "m3" in meta["units"]
    assert meta["reason_codes"]["camelsh_period"].startswith("none")
    sp = meta["split_index"]
    per = meta["raw_nan_share_by_period"]
    for k in ("calibration", "val", "test", "post_release"):
        assert per[k] == pytest.approx(np.mean([np.isnan(y[sp[k][0]:sp[k][1]]).mean() for y in series]))
    assert per["post_release"] > 0.99  # the fake API has data for 2 gauges, a few hours each
    assert "excluded_interim" not in per and 0 < meta["raw_nan_share"] < 1


def test_api_hourly_rule_top_of_hour_not_mean(built):
    series, meta, *_ = built
    y = series[meta["entities"].index(A)]
    p = d01._ix("2025-11-01")
    c = d01.CFS_TO_CMS
    assert y[p] == pytest.approx(100 * c)  # :00 reading, not the mean 115 of the four quarter-hours
    assert np.isnan(y[p + 1])  # :00 is null (Ice); the 50 at :15 is not used
    assert np.isnan(y[p + 2])  # no :00 row, the 70 at :15 is not used
    assert y[p + 3] == pytest.approx(200 * c)  # primary series 'aaaa' (3 valid hours), not the 999 of 'bbbb'
    assert np.isnan(y[p + 4]) and np.isnan(y[p + 5])
    assert y[p + 6] == pytest.approx(150 * c)  # the 06:07 reading is not a HH:00 value
    assert np.isnan(y[p + 7:]).all()


def test_api_paging_and_politeness(built):
    *_, urls = built
    cont = [u for u in urls if "collections/continuous" in u]
    assert any("cursor=" in u for u in cont)  # followed the rel=next link of page 1
    first = [u for u in cont if "cursor=" not in u and "monitoring_location_id=USGS-01011000" in u][0]
    assert "parameter_code=00060" in first and "limit=50000" in first and "2025-11-01T00:00:00Z/2026-10-31T23:59:59Z" in first
    assert not any("api_key" in u for u in urls)


def test_qualifier_runs(built):
    series, meta, *_ = built
    rc = meta["reason_codes"]
    runs = rc["qualifier_runs"]
    p = d01._ix("2025-11-01")
    post_n = d01.N - p
    assert runs[A] == [[p + 1, 1, "Ice"], [p + 2, 1, "NOROW"], [p + 4, 1, "NULL"], [p + 5, 1, "Eqp|Ice"],
                       [p + 7, post_n - 7, "NOROW"]]
    # Nolichucky: the Helene window (CAMELSH has NaN only) then the post-release period
    h16 = d01._ix("2024-09-27 16:00")
    w_end = d01._ix("2024-10-06")
    assert runs[NOLI][0] == [h16, 4, "RATINGDEV"] and runs[NOLI][1] == [h16 + 4, w_end - h16 - 4, "NOROW"]
    assert runs[NOLI][2:] == [[p, 2, "RATINGDEV"], [p + 2, post_n - 2, "NOROW"]]
    assert {"RATINGDEV", "NOROW", "NULL", "Ice", "Eqp|Ice"} <= set(rc["vocabulary"])
    ev = rc["event_windows"][NOLI]
    assert ev["window"] == ["2024-09-26", "2024-10-05"] and ev["api_valid_where_series_nan"] == 0
    y = series[meta["entities"].index(NOLI)]
    assert np.isfinite(y[h16 - 1]) and np.isnan(y[h16])  # last observed hour 15:00; the loss starts at 16:00
    # every run covers NaN hours only
    for g, rr in runs.items():
        yy = series[meta["entities"].index(g)]
        assert all(np.isnan(yy[s:s + n]).all() for s, n, _ in rr)


def test_save_series_roundtrip(built, tmp_path):
    series, meta, *_ = built
    io.save_series(series, tmp_path / "d01_camelsh.parquet", meta)
    back = io.load_series(tmp_path / "d01_camelsh.parquet")
    assert len(back) == N_SEL and all(len(b) == d01.N for b in back)
    assert all(np.array_equal(np.isnan(a), np.isnan(b)) for a, b in zip(series, back))
    assert json.loads((tmp_path / "d01_camelsh.json").read_text())["values_sha256"] == io.values_sha256(series)


# ------------------------------------------------------------------ shadow, HTTP range, readers

class _Range(http.server.SimpleHTTPRequestHandler):
    """Static server that honours Range like Zenodo does."""

    def do_GET(self):
        data = (Path(self.directory) / urllib.parse.urlparse(self.path).path.lstrip("/")).read_bytes()
        rng = self.headers.get("Range")
        s, e, code = 0, len(data) - 1, 200
        if rng:
            a, b = rng.split("=")[1].split("-")
            s, e, code = int(a), min(int(b) if b else len(data) - 1, len(data) - 1), 206
        body = data[s:e + 1]
        self.send_response(code)
        if code == 206:
            self.send_header("Content-Range", f"bytes {s}-{e}/{len(data)}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture
def server(world):
    raw, _ = world
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_Range, directory=str(raw)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_forcing_index_and_shadow_from_remote_7z(built, forcing7z, server, monkeypatch, tmp_path):
    series, meta, flows, work, _ = built
    monkeypatch.setitem(d01.FORCING_7Z, "obs", f"{server}/timeseries.7z")
    monkeypatch.setitem(d01.FORCING_7Z, "nonobs", f"{server}/timeseries_nonobs.7z")
    monkeypatch.setattr(d01._HttpRangeFile, "BLOCK", 1 << 16)  # many blocks: exercise the cache
    idx = ORIG_INDEX(tmp_path)  # header of both archives read over HTTP Range
    assert idx == _fake_index(None) and idx[NOLI][0] == "nonobs" and idx[A][0] == "obs"
    sh, smeta = d01.build_shadow(work)
    assert smeta["entities"] == meta["entities"] and smeta["split_index"] == meta["split_index"]
    assert all(len(y) == d01.N for y in sh) and smeta["name"] == "d01_camelsh_shadow"
    for g, y in zip(meta["entities"], sh):  # Nolichucky and Blanco come from the nonobs archive
        assert np.array_equal(y[:d01.CAMELSH_N], _rain(g)[OFF90:])
        assert np.isnan(y[d01.CAMELSH_N:]).all()
    assert (work / "precip" / f"{NOLI}.npy").exists() and smeta["units"].startswith("kg m-2")


def test_http_range_file_and_resumable_download(world, server, monkeypatch, tmp_path):
    import hashlib

    raw, _ = world
    monkeypatch.setattr(d01._HttpRangeFile, "BLOCK", 1000)
    data = (raw / "Hourly2.zip").read_bytes()
    f = d01._HttpRangeFile(f"{server}/Hourly2.zip")
    assert f.size == len(data)
    f.seek(-37, 2)
    assert f.read() == data[-37:]
    f.seek(990)
    assert f.read(2500) == data[990:3490]  # spans blocks
    assert len(zipfile.ZipFile(f).namelist()) == len(FAKE) + 1  # a zip opens over Range
    (tmp_path / "x.zip.part").write_bytes(data[:5000])  # an interrupted download
    d01._download(f"{server}/Hourly2.zip", tmp_path / "x.zip", len(data), hashlib.md5(data).hexdigest())
    assert (tmp_path / "x.zip").read_bytes() == data and not (tmp_path / "x.zip.part").exists()
    with pytest.raises(RuntimeError):
        d01._download(f"{server}/Hourly2.zip", tmp_path / "y.zip", len(data), "0" * 32)


def test_read_nc_hdf5_and_netcdf3_agree(tmp_path):
    h5py = pytest.importorskip("h5py")
    y = np.array([1.0, np.nan, 3.0, 9.96921e36], np.float32)
    path = tmp_path / "f.nc"
    with h5py.File(path, "w") as f:  # as xarray/netCDF4 wrote the real files
        f["time"] = np.arange(4, dtype="f8")
        f["time"].attrs["units"] = np.bytes_(b"hours since 1980-01-01 00:00:00")
        f["streamflow"] = y
    t1, v1 = d01._read_nc(path.read_bytes(), ("streamflow",))
    t2, v2 = d01._read_nc(_nc3(tmp_path / "g.nc", "time", np.arange(4, dtype="f8"), {"streamflow": ("f", y, "m3 s-1")}, "d"), ("streamflow",))
    assert t1.equals(t2) and t1[0] == pd.Timestamp("1980-01-01")
    assert np.array_equal(v1["streamflow"], v2["streamflow"], equal_nan=True) and np.isnan(v1["streamflow"][[1, 3]]).all()


def test_mixed_iso_timestamps_parse():
    """R012: the live API mixes whole-second and fractional-second stamps."""
    from mnarfm.data.d01_camelsh import hourly_from_rows
    feats = [{"properties": {"time": tm, "value": "10", "time_series_id": "a"}} for tm in
             ("2025-11-03T15:00:00+00:00", "2025-11-03T15:45:00.203000+00:00", "2025-11-03T16:00:00.500000+00:00")]
    v, c, info = hourly_from_rows(feats, "2025-11-03 15:00", 3)
    assert np.isfinite(v[:2]).all() and np.isnan(v[2]) and c[2] == "NOROW"
