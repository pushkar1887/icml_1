"""D7 builder (AZT1D CGM), offline: tiny CSVs in the real column format (tests/fixtures/d07, made by make_fixtures.py)
and a local HTTP server that stands in for Mendeley Data (files API, a redirect, a zip honouring HTTP Range).

The real zip layout (checked 2026-12-08): ``AZT1D 2025/CGM Records/Subject <n>/Subject <n>.csv`` next to a manuscript
PDF, per-patient PNG folders, ``.DS_Store`` and ``__MACOSX`` entries, which the fake zip reproduces."""

import functools
import http.server
import importlib.util
import io
import json
import re
import threading
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mnarfm.data import d07_cgm as d07

FIX = Path(__file__).parent / "fixtures" / "d07"
CSVS = {int(re.search(r"(\d+)", p.stem).group(1)): p for p in FIX.glob("Subject_*.csv")}


@pytest.fixture(scope="module")
def built():
    return d07.build_from_csvs(CSVS)


def _series(built, pid):
    series, meta = built
    name = next(n for n in meta["entities"] if n.endswith("/" + pid))
    return series[meta["entities"].index(name)], name, meta


# ---------------------------------------------------------------- parsing
def test_fixture_size_and_format():
    assert sum(p.stat().st_size for p in FIX.iterdir()) < 1_000_000
    assert len(CSVS) == 12
    assert (FIX / "Subject_1.csv").read_text().splitlines()[0].endswith(",CGM")


def test_parse_sentinels_text_flags_and_blank_rows():
    text = ("EventDateTime,DeviceMode,CGM\n"
            "2024-01-01 00:00:00,,120\n2024-01-01 00:05:00,,40\n2024-01-01 00:10:00,,400\n"
            "2024-01-01 00:15:00,,LO\n2024-01-01 00:20:00,,High\n2024-01-01 00:25:00,,\n"
            "2024-01-01 00:30:00,,39\n2024-01-01 00:35:00,,155\n")
    p = d07.parse_csv(io.StringIO(text))
    assert list(p["tag"]) == [0, -1, 1, -1, 1, -1, 0]       # blank row is not a reading; 39 is below the floor
    assert np.isnan(p["value"][[1, 2, 3, 4, 5]]).all() and p["value"][0] == 120 and p["value"][6] == 155
    assert p["n_rows"] == 8 and p["n_blank"] == 1
    assert list(p["t"][:3]) == [0, 300, 600]


def test_parse_sorts_in_time_order_stably():
    text = "EventDateTime,CGM\n2024-01-01 00:10:00,130\n2024-01-01 00:00:00,100\n2024-01-01 00:05:00,110\n"
    p = d07.parse_csv(io.StringIO(text))
    assert list(p["value"]) == [100, 110, 130]


# ---------------------------------------------------------------- header variants (real patient 14 / 8)
def test_variant_header_of_patient_14_is_found():
    p = d07.parse_csv(FIX / "variant_header_14.csv", "Subject 14")
    assert p["column"] == "Readings (CGM / BGM)" and len(p["value"]) == int(4.5 * 288) and p["tag"].sum() == 0
    series, meta = d07.build_from_csvs({**CSVS, 14: FIX / "variant_header_14.csv"})
    name = next(n for n in meta["entities"] if n.endswith("/S14"))
    assert meta["patients"][name]["glucose_column"] == "Readings (CGM / BGM)"
    assert meta["patients"][next(n for n in meta["entities"] if n.endswith("/S01"))]["glucose_column"] == "CGM"
    assert len(series[meta["entities"].index(name)]) == int(4.5 * 288)


@pytest.mark.parametrize("header", ["﻿EventDateTime,  cgm ", "EventDateTime,Glucose",
                                    "eventdatetime,READINGS (CGM/BGM)", "Timestamp,CGM (mg/dL)"])
def test_header_matching_ignores_case_spaces_bom_punctuation(header):
    cols = header.split(",")
    tcol, gcol = d07.find_columns(cols)
    p = d07.parse_csv(io.StringIO(header + "\n2024-01-01 00:00:00,100\n2024-01-01 00:05:00,110\n"), "x")
    assert (tcol, gcol) == (cols[0], cols[1]) and list(p["value"]) == [100, 110]


def test_no_glucose_column_raises_naming_patient_and_header():
    text = "EventDateTime,Basal,Insulin\n2024-01-01 00:00:00,1,2\n"
    with pytest.raises(ValueError) as e:
        d07.parse_csv(io.StringIO(text), "Subject 99")
    msg = str(e.value)
    assert "Subject 99" in msg and "glucose" in msg and "'Basal'" in msg and "'Insulin'" in msg
    with pytest.raises(ValueError, match="Subject 7: no time column"):
        d07.parse_csv(io.StringIO("When,CGM\n2024-01-01 00:00:00,100\n"), "Subject 7")
    with pytest.raises(ValueError, match="Subject 98"):                  # the name reaches the error through build
        d07.build_from_csvs({98: io.StringIO(text)})


def test_decimal_readings_like_patient_8_are_kept_and_counted():
    text = "EventDateTime,CGM\n2024-01-01 00:00:00,163.4\n2024-01-01 00:05:00,40\n2024-01-01 00:10:00,162.4\n"
    p = d07.parse_csv(io.StringIO(text))
    assert p["n_decimal"] == 2 and list(p["tag"]) == [0, -1, 0] and p["value"][0] == 163.4


# ---------------------------------------------------------------- grid
def test_snap_regular_grid_and_gap_leave_nan_not_interpolation():
    t = np.array([0, 300, 600, 1500, 1800.0])               # two readings missing between 600 and 1500
    y, tags, rep, dropped, conflicts = d07.snap(t, np.array([1, 2, 3, 4, 5.0]), np.zeros(5, np.int8))
    assert len(y) == 7 and list(rep) == [1, 1, 1, 0, 0, 1, 1]
    assert np.isnan(y[3:5]).all() and list(y[[0, 1, 2, 5, 6]]) == [1, 2, 3, 4, 5]
    assert dropped == conflicts == 0


def test_snap_same_slot_first_wins_and_conflicts_counted():
    t = np.array([0, 60, 300, 300, 305, 600.0])
    y, _, _, dropped, conflicts = d07.snap(t, np.array([10, 99, 20, 20, 21, 30.0]), np.zeros(6, np.int8))
    assert list(y) == [10, 20, 30]                          # never averaged
    assert dropped == 3 and conflicts == 2                  # 99 and 21 differ; the exact copy does not count


def test_snap_phase_change_does_not_accumulate():
    t = np.concatenate([np.arange(10) * 300, 3000 + 180 + np.arange(10) * 300.0])   # sensor change: +3 min
    y, *_ = d07.snap(t, np.arange(20.0), np.zeros(20, np.int8))
    assert len(y) == 21 and np.isnan(y).sum() == 1         # 3 min late = one empty slot after the break, then regular


def test_jitter_and_phase_fixture_loses_only_removed_readings(built):
    y, name, meta = _series(built, "S02")
    # the generator removed 6 readings and moved the phase by +3 min after them: that 8-min interval is two slots
    assert len(y) == 5 * 288 + 1 and int(np.isnan(y).sum()) == 7
    assert meta["patients"][name]["n_same_slot_dropped"] == 0


def test_duplicates_and_interleaved_series_fixture(built):
    y, name, meta = _series(built, "S03")
    info = meta["patients"][name]
    assert len(y) == 5 * 288 and not np.isnan(y).any()
    # 34 bolus events x 2 same-timestamp copies, plus 6 interleaved readings a minute off the grid (different values)
    assert info["n_same_slot_dropped"] == 74 and info["n_same_slot_conflicts"] == 6
    df = pd.read_csv(FIX / "Subject_3.csv", usecols=["EventDateTime", "CGM"])
    ts = pd.to_datetime(df.EventDateTime)
    grid = df[(ts.dt.minute % 5 == 0)].drop_duplicates("EventDateTime", keep="first")   # the sensor's own series
    assert len(grid) == len(y) and np.array_equal(y, grid.CGM.to_numpy(float))           # first reading wins, no mixing


# ---------------------------------------------------------------- LO / HI
def test_lo_hi_become_nan_with_censor_runs(built):
    y, name, meta = _series(built, "S01")
    assert meta["censor_runs"][name] == [[400, 3, "LO", 40], [700, 2, "HI", 400]]
    assert np.isnan(y[400:403]).all() and np.isnan(y[700:702]).all()
    assert np.nanmin(y) > d07.LO_BOUND and np.nanmax(y) < d07.HI_BOUND
    assert np.isnan(y[403:408]).all()                        # the signal loss after the LO run is a plain gap
    info = meta["patients"][name]
    assert info["n_lo"] == 3 and info["n_hi"] == 2
    assert info["reported_share"] > info["observed_share"]   # LO/HI were reported by the sensor, but are NaN
    assert meta["censoring"]["LO"] == 40 and meta["censoring"]["HI"] == 400


def test_censor_runs_adjacent_lo_and_hi_are_separate_runs():
    tags = np.array([0, -1, -1, 1, 1, 1, 0, -1], np.int8)
    assert d07.censor_runs(tags) == [[1, 2, "LO", 40], [3, 3, "HI", 400], [7, 1, "LO", 40]]


# ---------------------------------------------------------------- selection and split
def test_eligibility(built):
    _, meta = built
    assert set(meta["selection"]["excluded"]) == {"S04", "S05"}
    assert "span" in meta["selection"]["excluded"]["S04"] and "reported share" in meta["selection"]["excluded"]["S05"]
    assert meta["selection"]["n_candidates"] == 12 and meta["selection"]["n_selected"] == 10
    assert all(i["span_days"] >= 4 and i["reported_share"] >= 0.7 for i in meta["patients"].values())


def test_split_prefixes_and_meta_contract(built):
    series, meta = built
    sp = meta["entity_split"]
    assert [len(sp[k]) for k in ("calibration", "val", "test")] == [7, 1, 2]
    assert meta["entities"] == sp["calibration"] + sp["val"] + sp["test"] and len(series) == 10
    for role, names in sp.items():
        assert all(n.startswith(role + "/") for n in names)
    ids = [n.split("/")[1] for n in meta["entities"]]
    assert len(set(ids)) == 10 and not {"S04", "S05"} & set(ids)    # a patient is in exactly one split
    for key in ("name", "entities", "freq", "units", "split_index", "entity_split", "raw_nan_share", "selection",
                "single_source", "source", "licence", "grid", "patients", "censor_runs"):
        assert key in meta
    assert meta["name"] == "d07_cgm" and meta["freq"] == "5min" and meta["units"] == "mg/dL"
    assert meta["split_index"] == {} and "[verified" in meta["licence"]
    assert all(s.dtype == np.float64 for s in series)
    total = sum(len(s) for s in series)
    assert meta["raw_nan_share"] == pytest.approx(sum(np.isnan(s).sum() for s in series) / total)
    json.dumps(meta)                                         # io.save_series writes it as json


def test_split_is_deterministic_and_by_patient():
    a, b = d07.split_ids(range(1, 26)), d07.split_ids(range(1, 26))
    assert a == b and [len(a[k]) for k in ("calibration", "val", "test")] == [17, 3, 5]
    assert sorted(a["calibration"] + a["val"] + a["test"]) == list(range(1, 26))
    assert d07.split_ids(range(1, 26), seed=1) != a
    assert [len(v) for v in d07.split_ids(range(3)).values()] == [1, 1, 1]


def test_build_is_deterministic(built):
    series2, meta2 = d07.build_from_csvs(CSVS)
    series, meta = built
    assert meta == meta2 and all(np.array_equal(a, b, equal_nan=True) for a, b in zip(series, series2))


def test_selected_entities_all_fail_when_nothing_eligible():
    with pytest.raises(ValueError, match="no patient"):
        d07.build_from_csvs({4: CSVS[4], 5: CSVS[5]})


def test_save_series_round_trip(built, tmp_path):
    pytest.importorskip("pyarrow")
    from mnarfm import io as mio

    series, meta = built
    mio.save_series(series, tmp_path / "d07_cgm.parquet", meta)
    back = mio.load_series(tmp_path / "d07_cgm.parquet")
    assert [len(x) for x in back] == [len(x) for x in series]       # different lengths are kept
    assert np.isnan(back[meta["entities"].index(_series(built, "S01")[1])][400:403]).all()


# ---------------------------------------------------------------- download (local server)
def _fake_zip():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("AZT1D 2025/", "")
        z.writestr("AZT1D 2025/README.txt", "readme")
        z.writestr("AZT1D 2025/Manuscript.pdf", b"%PDF" + bytes(200_000))
        z.writestr("AZT1D 2025/CGM Records/.DS_Store", b"x")
        z.writestr("__MACOSX/AZT1D 2025/CGM Records/Subject 1/._Subject 1.csv", b"junk")
        z.writestr("AZT1D 2025/Visual Statistics/Subject 1/day1.png", bytes(5000))
        for n, p in CSVS.items():
            z.writestr(f"AZT1D 2025/CGM Records/Subject {n}/Subject {n}.csv", p.read_bytes())
    return buf.getvalue()


class _Handler(http.server.BaseHTTPRequestHandler):
    blob = b""
    hits: list = []
    ranges = True
    api_ok = True

    def log_message(self, *a):
        pass

    def do_GET(self):  # noqa: N802
        type(self).hits.append((self.path, self.headers.get("Range"), self.headers.get("User-Agent")))
        if self.path.startswith("/api"):
            if not self.api_ok:
                return self._send(404, b"")
            body = json.dumps([{"filename": d07.ZIP_NAME, "content_details": {
                "download_url": f"http://127.0.0.1:{self.server.server_port}/zip"}}]).encode()
            return self._send(200, body)
        if self.path == "/zip":
            self.send_response(302)
            self.send_header("Location", "/blob")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        rng = re.match(r"bytes=(\d+)-(\d+)", self.headers.get("Range") or "")
        if rng and self.ranges:
            a, b = int(rng.group(1)), min(int(rng.group(2)), len(self.blob) - 1)
            return self._send(206, self.blob[a:b + 1], {"Content-Range": f"bytes {a}-{b}/{len(self.blob)}"})
        self._send(200, self.blob)

    def _send(self, code, body, extra=None):
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def server(monkeypatch):
    blob = _fake_zip()
    handler = type("H", (_Handler,), {"blob": blob, "hits": [], "ranges": True, "api_ok": True})
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"
    monkeypatch.setattr(d07, "FILES_API", base + "/api")
    monkeypatch.setattr(d07, "FALLBACK_URL", base + "/zip")
    monkeypatch.setattr(d07, "ZIP_SIZE", len(blob))
    monkeypatch.setattr(d07, "BACKOFF_S", 0.0)
    yield handler
    srv.shutdown()


def test_build_downloads_with_range_requests_and_caches(server, tmp_path):
    series, meta = d07.build(tmp_path / "raw")
    ref_series, ref_meta = d07.build_from_csvs(CSVS)
    assert meta["entities"] == ref_meta["entities"] and all(np.array_equal(a, b, equal_nan=True) for a, b in zip(series, ref_series))
    csvs = sorted(p.name for p in (tmp_path / "raw").glob("Subject_*.csv"))
    assert len(csvs) == 12 and (tmp_path / "raw" / "_complete.json").exists()
    assert all(rng for path, rng, _ in server.hits if path == "/blob")            # never a whole-file GET
    assert all(ua == d07.UA for _, _, ua in server.hits)
    n = len(server.hits)
    d07.build(tmp_path / "raw")
    assert len(server.hits) == n                                                  # the cache needs no network


def test_files_api_down_uses_the_verified_url(server, tmp_path):
    server.api_ok = False
    assert len(d07.fetch_csvs(tmp_path / "raw")) == 12


def test_server_without_range_falls_back_to_full_download(server, tmp_path):
    server.ranges = False
    out = d07.fetch_csvs(tmp_path / "raw")
    assert len(out) == 12 and (tmp_path / "raw" / "AZT1D_2025.zip").exists()


def test_wrong_zip_size_is_refused(server, tmp_path, monkeypatch):
    monkeypatch.setattr(d07, "ZIP_SIZE", 123)
    with pytest.raises(ValueError, match="expected 123"):
        d07.fetch_csvs(tmp_path / "raw")


def test_transient_errors_are_retried(monkeypatch):
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionResetError()
        return "ok"

    monkeypatch.setattr(d07, "BACKOFF_S", 0.0)
    assert d07._retry(flaky, "x") == "ok" and len(calls) == 3
