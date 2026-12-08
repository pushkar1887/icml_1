"""D5 builder, offline: tiny zips in the real Greenbyte format (tests/fixtures/d05/).

``header.txt`` is the real 300-column header line of the 2016 and 2021 turbine files (checked 2026-12-08 against
the Zenodo record); the comment lines, status header and row layout were copied from real files. Wind speed is
column 1, every other cell is 0. ``python tests/test_d05_penmanshiel.py`` rewrites the committed zips.

Fixture world (all UTC):
  scada_2016.zip: WT01 and WT02 (WT02 starts a day later), status files of both
  scada_2017.zip: WT01 (overlaps the 2016 file on 2 stamps), WT04 (appears only here), status of WT01
  static.csv: BOM, trailing empty rows, WT05 (not in the data)
"""

import csv
import functools
import hashlib
import http.server
import io
import threading
import urllib.parse
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow")

from mnarfm import io as mio  # noqa: E402
from mnarfm.data import d05_penmanshiel as d05  # noqa: E402

FIX = Path(__file__).parent / "fixtures" / "d05"
NAN = float("nan")
T0 = pd.Timestamp("2016-06-02")
STEP = pd.Timedelta(minutes=10)

SCADA_HEAD = ("# This file was exported by Greenbyte at 2022-02-01 14:25:13. Please see https://www.greenbyte.com for more "
              "information about Greenbyte.\n#\n# Turbine: Penmanshiel {t}\n# Turbine type: Senvion MM82\n# Time zone: {tz}\n"
              "# Time interval: {a} 00:00:00 - {b} 00:00:00 (366 days)\n#\n"
              '# Data that is missing or is erroneous has been marked with the value "NaN"\n')
STATUS_HEAD = ("# This file was exported by Greenbyte at 2022-02-01 14:32:24. Please see https://www.greenbyte.com for more "
               "information about Greenbyte.\n#\n# Turbine: Penmanshiel {t}\n# Turbine type: Senvion MM82 (Senvion MM82 kW)\n"
               "# Time zone: {tz}\n# Time interval: {a} 00:00:00 - {b} 00:00:00 (366 days)\n#\n# Penmanshiel {t} Sum "
               "production: 1847231 kWh\n\n"
               "Timestamp start,Timestamp end,Duration,Status,Code,Message,Comment,Service contract category,IEC category\n")


def scada_csv(t: int, a: str, b: str, rows, tz="UTC", header=None) -> bytes:
    """rows: [(stamp, wind value or None for an empty cell)]."""
    head = header or (FIX / "header.txt").read_text(encoding="utf-8")
    ncell = len(next(csv.reader([head[1:].strip()])))
    out = [SCADA_HEAD.format(t=f"{t:02d}", tz=tz, a=a, b=b), head]
    for stamp, v in rows:
        cells = ["0"] * ncell
        cells[0], cells[1] = stamp, "" if v is None else repr(v) if v == v else "NaN"
        out.append(",".join(cells) + "\n")
    return "".join(out).encode("utf-8")


def status_csv(t: int, a: str, b: str, events, tz="UTC") -> bytes:
    """events: [(start, end, Status, Code, Message, IEC category, Service category[, Duration])]."""
    out = [STATUS_HEAD.format(t=f"{t:02d}", tz=tz, a=a, b=b)]
    for s, e, st, code, msg, iec, svc, *dur in events:
        out.append(f"{s},{e},{dur[0] if dur else '00:00:00'},{st},{code},{msg},,{svc},{iec}\n")
    return "".join(out).encode("utf-8")


def write_zip(path, members: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in members.items():
            zi = zipfile.ZipInfo(name, date_time=(2022, 2, 1, 0, 0, 0))  # fixed stamp: deterministic bytes
            zi.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(zi, data)


def _s(ts) -> str:
    return str(pd.Timestamp(ts))


def _rows(first: str, vals):
    return [(_s(pd.Timestamp(first) + k * STEP), v) for k, v in enumerate(vals)]


EV_STOP = ("2016-06-03 00:26:26", "2016-06-03 00:44:26", "Stop", "64", "Max. wind speed", "Out of Environmental Specification",
           "External stop (low wind speed)  (5)")
EV_COMM = ("2016-06-03 02:00:00", "2016-06-03 02:20:00", "Communication", "9997", "Data communication unavailable", "", "")
EV_INFO = ("2016-06-03 00:00:00", "2016-06-03 12:00:00", "Informational", "0", "System OK", "Full Performance", "")
EV_WARN = ("2016-06-03 03:00:00", "2016-06-03 03:01:00", "Warning", "77", "Reduced power transformer", "", "Warnings (27)")
EV_BEFORE = ("2016-05-01 10:00:00", "2016-05-01 11:00:00", "Stop", "20", "Manual stop - on site", "Scheduled Maintenance",
             "Manual stop (service)  (9)")
# real files contain '-' as a timestamp (D5 build on the runner, 2026-12)
EV_DASH_DUR = ("2016-06-03 04:05:00", "-", "Stop", "710", "Battery test", "Technical Standby", "Operating states  (28)", "00:30:00")
EV_OPEN = ("2017-01-01 00:20:00", "-", "Stop", "9210", "Externally stopped", "Out of Electrical Specification",
           "External stop (grid) (4)", "-")
EV_BAD_START = ("-", "2016-06-03 05:00:00", "Stop", "20", "Manual stop - on site", "Scheduled Maintenance", "Manual stop (service)  (9)")
EV_REVERSED = ("2016-06-03 06:00:00", "2016-06-03 05:00:00", "Stop", "21", "Manual stop - remote", "", "Remote stop (30)")
EV_INFO_DASH = ("2016-06-03 07:00:00", "-", "Informational", "0", "System OK", "Full Performance", "", "-")
EV_LATE = ("2016-12-31 23:55:00", "2017-01-01 00:03:00", "Stop", "9210", "Externally stopped", "Out of Electrical Specification",
           "External stop (grid) (4)")

# WT01 2016: a zero placeholder row, values, an explicit NaN, a gap of 2 absent stamps, and the year-end rows
WT01_A = (_rows("2016-06-02 23:30:00", [0.0, 5.5, NAN])
          + [("2016-06-03 00:10:00", 6.5)]  # no row at 2016-06-03 00:00
          + _rows("2016-12-31 23:40:00", [7.0, NAN, 9.0]))
WT01_B = [("2016-12-31 23:50:00", 8.0), ("2017-01-01 00:00:00", 9.5), ("2017-01-01 00:10:00", 10.0), ("2017-01-01 00:20:00", 200.0),
          ("2017-01-01 00:30:00", None)]
WT02_A = _rows("2016-06-03 00:00:00", [1.0, 2.0, 3.0])
WT04_B = _rows("2017-01-01 00:40:00", [4.0, 5.0, 6.0])  # its last row, 2017-01-01 01:00, ends the whole record


def make_fixtures(d: Path) -> None:
    d.mkdir(parents=True, exist_ok=True)
    y16, y17 = "2016-01-01", "2017-01-01"
    write_zip(d / "scada_2016.zip", {
        "Turbine_Data_Penmanshiel_01_2016-06-02_-_2017-01-01_1042.csv": scada_csv(1, y16, y17, WT01_A),
        "Status_Penmanshiel_01_2016-06-02_-_2017-01-01_1042.csv": status_csv(1, y16, y17, [EV_STOP, EV_COMM, EV_INFO, EV_WARN, EV_BEFORE, EV_LATE]),
        "Turbine_Data_Penmanshiel_02_2016-06-03_-_2017-01-01_1043.csv": scada_csv(2, y16, y17, WT02_A),
        "Status_Penmanshiel_02_2016-06-03_-_2017-01-01_1043.csv": status_csv(2, y16, y17, [EV_STOP]),
    })
    write_zip(d / "scada_2017.zip", {
        "Turbine_Data_Penmanshiel_01_2017-01-01_-_2018-01-01_1042.csv": scada_csv(1, y17, "2018-01-01", WT01_B),
        "Status_Penmanshiel_01_2017-01-01_-_2018-01-01_1042.csv": status_csv(1, y17, "2018-01-01", [EV_LATE]),
        "Turbine_Data_Penmanshiel_04_2017-01-01_-_2018-01-01_1044.csv": scada_csv(4, y17, "2018-01-01", WT04_B),
        "Status_Penmanshiel_04_2017-01-01_-_2018-01-01_1044.csv": status_csv(4, y17, "2018-01-01", [EV_DASH_DUR, EV_OPEN, EV_BAD_START, EV_REVERSED, EV_INFO_DASH]),
    })
    (d / "static.csv").write_bytes(
        b"\xef\xbb\xbfWind Farm,Title,Alternative Title,Identity,Manufacturer,Model,Rated power (kW),Hub Height (m),Rotor Diameter (m),"
        b"Latitude,Longitude,Elevation (m),Country,Commercial Operations Date,\n"
        b"Penmanshiel,Penmanshiel 01,T01,MM82/59 82765-01,Senvion,MM82,2050,59,82,55.902502,-2.306389,212.26,UK,01/09/2016,\n"
        b"Penmanshiel,Penmanshiel 02,T02,MM82/59 82766-02,Senvion,MM82,2050,59,82,55.900008,-2.301268,200.46,UK,01/09/2016,\n"
        b"Penmanshiel,Penmanshiel 04,T04,MM82/59 82768-04,Senvion,MM82,2050,59,82,55.905943,-2.30269,208.91,UK,01/09/2016,\n"
        b"Penmanshiel,Penmanshiel 05,T05,MM82/59 82769-05,Senvion,MM82,2050,59,82,55.903294,-2.298367,201.38,UK,01/09/2016,\n"
        + b",,,,,,,,,,,,,,\n" * 3)


def _src(path: Path, check=True) -> dict:
    data = path.read_bytes()
    return {"name": path.name, "url": path.as_uri(), "size": len(data) if check else None,
            "md5": hashlib.md5(data).hexdigest() if check else None}


def _idx(ts) -> int:
    return int((pd.Timestamp(ts) - T0) // STEP)


@pytest.fixture
def built(tmp_path):
    srcs = [_src(FIX / "scada_2016.zip"), _src(FIX / "scada_2017.zip")]
    series, meta = d05.build(tmp_path / "raw", sources=srcs, static=_src(FIX / "static.csv"), expect_turbines=3)
    return series, meta


# ------------------------------------------------------------------ real-format reading

def test_fixture_header_is_the_real_one():
    head = (FIX / "header.txt").read_text(encoding="utf-8")
    names = next(csv.reader([head[1:].strip()]))
    assert len(names) == 300 and names[:2] == ["Date and time", "Wind speed (m/s)"]
    assert any("Standard deviation" in n for n in names)  # quoted names with commas parse as one cell


def test_read_scada_values_and_stamps():
    f = io.BytesIO(scada_csv(1, "2016-01-01", "2017-01-01", _rows("2016-06-02 23:30:00", [0.0, 5.5, NAN]) + [("2016-06-03 01:00:00", None)]))
    ts, y, info = d05.read_scada(f)
    assert list(ts) == [pd.Timestamp("2016-06-02 23:30"), pd.Timestamp("2016-06-02 23:40"), pd.Timestamp("2016-06-02 23:50"),
                        pd.Timestamp("2016-06-03 01:00")]
    assert y[0] == 0.0 and y[1] == 5.5 and np.isnan(y[2]) and np.isnan(y[3])  # NaN token and empty cell
    assert info == {"rows": 4, "out_of_range": 0}


def test_read_scada_finds_the_column_by_name():
    # a header with the wind speed column at index 3 and a value in the neighbouring columns that must not be read
    head = '# Date and time,Foo,"Bar, baz (m/s)",Wind speed (m/s),Qux\n'
    raw = SCADA_HEAD.format(t="01", tz="UTC", a="2016-01-01", b="2017-01-01") + head + "2016-06-02 00:00:00,1,2,3.5,4\n"
    ts, y, _ = d05.read_scada(io.BytesIO(raw.encode()))
    assert y.tolist() == [3.5]


def test_read_scada_range_filter_and_errors():
    rows = _rows("2016-06-02 00:00:00", [-10.0, 80.0, 80.5, -11.0, 1e9])
    ts, y, info = d05.read_scada(io.BytesIO(scada_csv(1, "a", "b", rows)))
    assert y[:2].tolist() == [-10.0, 80.0] and np.isnan(y[2:]).all() and info["out_of_range"] == 3
    with pytest.raises(ValueError, match="time zone"):
        d05.read_scada(io.BytesIO(scada_csv(1, "a", "b", rows, tz="Europe/London")))
    with pytest.raises(ValueError, match="10-minute grid"):
        d05.read_scada(io.BytesIO(scada_csv(1, "a", "b", [("2016-06-02 00:05:00", 1.0)])))
    with pytest.raises(ValueError, match="no data rows"):
        d05.read_scada(io.BytesIO(scada_csv(1, "a", "b", [])))
    with pytest.raises(ValueError):  # not a number
        d05.read_scada(io.BytesIO(scada_csv(1, "a", "b", [("2016-06-02 00:00:00", 1.0)]).replace(b",1.0,", b",abc,", 1)))
    nocol = b"# Time zone: UTC\n# Date and time,Power (kW)\n2016-06-02 00:00:00,1\n"
    with pytest.raises(ValueError, match="no column"):
        d05.read_scada(io.BytesIO(nocol))


def test_read_status_keeps_stops_and_communication():
    ev, info = d05.read_status(io.BytesIO(status_csv(1, "a", "b", [EV_STOP, EV_INFO, EV_COMM, EV_WARN])))
    assert [(e[2], e[3], e[4]) for e in ev] == [("Stop", "64", "Max. wind speed"),
                                                ("Communication", "9997", "Data communication unavailable")]
    assert ev[0][0] == pd.Timestamp("2016-06-03 00:26:26") and ev[0][1] == pd.Timestamp("2016-06-03 00:44:26")
    assert ev[0][5] == "Out of Environmental Specification" and ev[0][6].startswith("External stop")
    assert info["counts"] == {"Stop": 1, "Informational": 1, "Communication": 1, "Warning": 1}
    with pytest.raises(ValueError, match="time zone"):
        d05.read_status(io.BytesIO(status_csv(1, "a", "b", [EV_STOP], tz="CET")))


def test_read_static_bom_and_blank_rows():
    st = d05.read_static(FIX / "static.csv")
    assert sorted(st) == [1, 2, 4, 5]
    assert st[1] == {"lat": 55.902502, "lon": -2.306389, "elevation_m": 212.26, "rated_power_kw": 2050.0,
                     "hub_height_m": 59.0, "rotor_diameter_m": 82.0}


# ------------------------------------------------------------------ build

def test_grid_and_placement(built):
    series, meta = built
    assert meta["entities"] == ["WT01", "WT02", "WT04"] and len(series) == 3
    assert meta["start"] == "2016-06-02 00:00:00" and meta["end"] == "2017-01-01 01:00:00" and meta["freq"] == "10min"
    n = _idx("2017-01-01 01:00:00") + 1
    assert meta["n_steps"] == n and all(len(y) == n and y.dtype == np.float64 for y in series)
    y1, y2, y4 = series
    assert y1[_idx("2016-06-02 23:30")] == 0.0  # exact zero kept
    assert y1[_idx("2016-06-02 23:40")] == 5.5 and np.isnan(y1[_idx("2016-06-02 23:50")])  # explicit NaN
    assert np.isnan(y1[_idx("2016-06-03 00:00")])  # no row at all
    assert y1[_idx("2016-06-03 00:10")] == 6.5
    assert y2[_idx("2016-06-03 00:00"):_idx("2016-06-03 00:30")].tolist() == [1.0, 2.0, 3.0]
    assert y4[_idx("2017-01-01 00:40"):].tolist() == [4.0, 5.0, 6.0]
    assert np.isnan(y4[:_idx("2017-01-01 00:40")]).all()  # before its first row


def test_files_of_one_turbine_are_joined_without_duplication(built):
    series, meta = built
    y1 = series[0]
    assert y1[_idx("2016-12-31 23:40")] == 7.0
    assert y1[_idx("2016-12-31 23:50")] == 8.0  # NaN in the 2016 file, finite in the 2017 file: the finite value
    assert y1[_idx("2017-01-01 00:00")] == 9.0  # two different finite values: the earlier file's
    assert y1[_idx("2017-01-01 00:10")] == 10.0
    assert np.isnan(y1[_idx("2017-01-01 00:20")])  # 200 m/s is outside the signal range
    assert np.isnan(y1[_idx("2017-01-01 00:30")])  # empty cell
    j = meta["join"]
    assert j["rows"] == [len(WT01_A) + len(WT01_B), len(WT02_A), 3] and j["duplicate_rows"] == [2, 0, 0]
    assert j["conflicts"] == [1, 0, 0]
    assert meta["value_filter"]["n_set_to_nan"] == 1
    assert meta["n_files"] == {"scada": 4, "status": 4}


def test_splits_are_chronological_70_10_20(built):
    _, meta = built
    n = meta["n_steps"]
    sp = meta["split_index"]
    assert sp == {"calibration": [0, int(0.7 * n)], "val": [int(0.7 * n), int(0.8 * n)], "test": [int(0.8 * n), n]}
    assert sp["calibration"][1] == sp["val"][0] and sp["val"][1] == sp["test"][0]


def test_nan_shares_count_from_each_turbines_first_row(built):
    series, meta = built
    first = meta["first_row_index"]
    assert first == [_idx("2016-06-02 23:30"), _idx("2016-06-03 00:00"), _idx("2017-01-01 00:40")]
    own = [float(np.isnan(y[f:]).mean()) for y, f in zip(series, first)]
    assert meta["raw_nan_share_by_entity"] == pytest.approx(own)
    assert meta["raw_nan_share"] == pytest.approx(np.mean(own))
    assert meta["raw_nan_share_full_grid"] > meta["raw_nan_share"]
    assert meta["raw_nan_share_by_entity"][2] == 0.0  # WT04 has every step from its first row to the end
    assert meta["exact_zero_share"] == pytest.approx(1 / 13)  # 13 recorded values, one is the 0.0 placeholder row


def test_status_runs(built):
    _, meta = built
    runs = meta["status_runs"]
    assert set(runs) == {"WT01", "WT02", "WT04"}
    k = _idx("2016-06-03 00:20")  # 00:26:26 .. 00:44:26 touches the cells at 00:20, 00:30, 00:40
    assert [k, 3, "Stop:64"] in runs["WT01"] and runs["WT02"] == [[k, 3, "Stop:64"]]
    assert [_idx("2016-06-03 02:00"), 2, "Communication:9997"] in runs["WT01"]  # ends on a cell boundary: 2 cells, not 3
    assert not any(r[2].startswith(("Informational", "Warning")) for r in runs["WT01"])
    assert not any(r[0] < 0 for r in runs["WT01"])  # the event of 2016-05-01 lies before the grid: dropped
    late = [r for r in runs["WT01"] if r[2] == "Stop:9210"]
    assert late == [[_idx("2016-12-31 23:50"), 2, "Stop:9210"]]  # in both files, stored once; 23:55..00:03 = 2 cells
    assert runs["WT01"] == sorted(runs["WT01"])
    voc = meta["status"]["vocabulary"]
    assert voc["Stop:64"] == {"message": ["Max. wind speed"], "iec_category": ["Out of Environmental Specification"],
                              "service_category": ["External stop (low wind speed)  (5)"]}
    assert meta["status"]["counts_all_events_by_status"]["Informational"] == 2
    assert meta["status"]["n_runs"]["WT01"] == len(runs["WT01"])


def test_status_dash_timestamps_and_other_bad_tokens(built):
    _, meta = built
    w4 = meta["status_runs"]["WT04"]
    assert w4 == sorted(w4) and len(w4) == 3
    assert [_idx("2016-06-03 04:00"), 4, "Stop:710"] in w4  # end '-': start 04:05 + Duration 00:30 = 04:35 -> 4 cells
    assert [_idx("2017-01-01 00:20"), 5, "Stop:9210"] in w4  # open (end and Duration '-'): to the last data row, 01:00
    assert [_idx("2016-06-03 06:00"), 1, "Stop:21"] in w4  # end before start: one cell
    assert not any(r[2] == "Stop:20" for r in w4)  # start '-': row skipped
    tr = meta["status"]["timestamp_rules"]
    assert {k: tr[k] for k in ("skipped_bad_start", "end_from_duration", "open_end", "end_before_start")} == {
        "skipped_bad_start": 1, "end_from_duration": 1, "open_end": 1, "end_before_start": 1}


def test_read_status_never_crashes_on_odd_rows():
    odd = status_csv(1, "a", "b", [("NaT", "garbage", "Stop", "1", "m", "", "", "x"),
                                   ("2016-06-03 00:00:00", "", "Stop", "2", "m", "", "", "725:26:33"),
                                   ("2016-13-45 99:00:00", "-", "Communication", "3", "m", "", "")])
    odd += b"2016-06-03 00:00:00,2016-06-03 00:10:00\n\n" + b"2016-06-03 01:00:00,-,-,Stop,4\n"  # short rows
    ev, info = d05.read_status(io.BytesIO(odd))
    by_code = {e[3]: e for e in ev}
    assert set(by_code) == {"2", "4"}
    assert by_code["2"][1] == pd.Timestamp("2016-06-03 00:00:00") + pd.Timedelta(hours=725, minutes=26, seconds=33)  # Duration > 24 h
    assert by_code["4"][1] is None  # open: build() runs it to the turbine's last data row
    assert info["skipped_bad_start"] == 2 and info["end_from_duration"] == 1 and info["open_end"] == 1


def test_meta_contract_and_positions(built):
    _, meta = built
    for k in ("name", "entities", "freq", "start", "end", "time_zone", "stamp", "units", "split_index", "raw_nan_share",
              "single_source", "source", "licence"):
        assert k in meta, k
    assert meta["name"] == "d05_penmanshiel" and meta["time_zone"] == "UTC" and meta["single_source"] is True
    assert "[verified" in meta["licence"] and "CC BY 4.0" in meta["licence"]
    assert meta["lat"] == [55.902502, 55.900008, 55.905943] and meta["elevation_m"][0] == 212.26
    import json
    json.dumps(meta)  # serialisable as it is


def test_deterministic_and_saveable(built, tmp_path):
    series, meta = built
    s2, m2 = d05.build(tmp_path / "raw2", sources=[_src(FIX / "scada_2016.zip"), _src(FIX / "scada_2017.zip")],
                       static=_src(FIX / "static.csv"), expect_turbines=3)
    assert mio.values_sha256(series) == mio.values_sha256(s2) and m2 == meta
    mio.save_series(series, tmp_path / "d05_penmanshiel.parquet", meta)
    back = mio.load_series(tmp_path / "d05_penmanshiel.parquet")
    assert [len(y) for y in back] == [meta["n_steps"]] * 3
    assert np.array_equal(np.isnan(back[0]), np.isnan(series[0]))


def test_turbine_count_check_and_keep_zips(tmp_path):
    srcs = [_src(FIX / "scada_2016.zip"), _src(FIX / "scada_2017.zip")]
    with pytest.raises(ValueError, match="expected 14"):
        d05.build(tmp_path / "a", sources=srcs, static=_src(FIX / "static.csv"))
    d05.build(tmp_path / "b", sources=srcs, static=_src(FIX / "static.csv"), expect_turbines=3, keep_zips=False)
    assert not list((tmp_path / "b").glob("*.zip"))


def test_build_without_static_file(tmp_path):
    series, meta = d05.build(tmp_path, sources=[_src(FIX / "scada_2016.zip")], static=False, expect_turbines=2)
    assert meta["entities"] == ["WT01", "WT02"] and meta["lat"] == [None, None]


def test_multi_file_overlap_inside_one_zip_and_unmatched_members(tmp_path):
    # two files of one turbine in one archive (an overlap on one stamp) plus members the builder must ignore
    a = scada_csv(7, "2016-01-01", "2017-01-01", _rows("2020-01-01 00:00:00", [1.0, 2.0, 3.0]))
    b = scada_csv(7, "2017-01-01", "2018-01-01", _rows("2020-01-01 00:20:00", [3.0, 4.0]))
    write_zip(tmp_path / "x.zip", {"Turbine_Data_Penmanshiel_07_a.csv": a, "Turbine_Data_Penmanshiel_07_b.csv": b,
                                   "readme.txt": b"ignore me", "Device_Data_Penmanshiel_07_a.csv": b"x"})
    series, meta = d05.build(tmp_path / "raw", sources=[_src(tmp_path / "x.zip")], static=False, expect_turbines=1)
    assert series[0].tolist() == [1.0, 2.0, 3.0, 4.0] and meta["join"]["duplicate_rows"] == [1]
    assert meta["join"]["conflicts"] == [0] and meta["start"] == "2020-01-01 00:00:00"


# ------------------------------------------------------------------ download

class _Range(http.server.SimpleHTTPRequestHandler):
    """Static server that honours Range like Zenodo does (or ignores it, when ``ignore_range``)."""

    ignore_range = False

    def do_GET(self):
        data = (Path(self.directory) / urllib.parse.unquote(urllib.parse.urlparse(self.path).path.lstrip("/"))).read_bytes()
        rng = None if self.ignore_range else self.headers.get("Range")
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


def _serve(directory, ignore_range=False):
    handler = type("H", (_Range,), {"ignore_range": ignore_range})
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(handler, directory=str(directory)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


@pytest.mark.parametrize("ignore_range", [False, True])
def test_download_resumes_and_verifies(tmp_path, ignore_range):
    src = _src(FIX / "scada_2016.zip")
    data = (FIX / "scada_2016.zip").read_bytes()
    srv, base = _serve(FIX, ignore_range)
    try:
        src["url"] = f"{base}/scada_2016.zip"
        raw = tmp_path / "raw"
        raw.mkdir()
        (raw / "scada_2016.zip.part").write_bytes(data[: len(data) // 2])  # an interrupted earlier attempt
        out = d05._download(src, raw)
        assert out.read_bytes() == data and not (raw / "scada_2016.zip.part").exists()
        mtime = out.stat().st_mtime_ns
        assert d05._download(src, raw) == out and out.stat().st_mtime_ns == mtime  # cached, not fetched again
        bad = dict(src, name="bad.zip", md5="0" * 32)
        with pytest.raises(RuntimeError, match="md5"):
            d05._download(bad, raw)
        assert not (raw / "bad.zip").exists() and not (raw / "bad.zip.part").exists()
        short = dict(src, name="short.zip", size=len(data) + 5, md5=None)
        with pytest.raises(RuntimeError):
            d05._download(short, raw)
        assert not (raw / "short.zip").exists()
    finally:
        srv.shutdown()


def test_source_table_matches_the_record():
    names = [s["name"] for s in d05.SOURCES]
    assert len(names) == 12 and len(set(names)) == 12
    assert 3.5e9 < sum(s["size"] for s in d05.SOURCES) < 3.7e9  # plan.md §9.1: 3.6 GB
    assert all(len(s["md5"]) == 32 and s["url"].startswith("https://zenodo.org/api/records/5946808/files/") for s in d05.SOURCES)
    assert {n.split("_")[2] for n in names} == {"2016", "2017", "2018", "2019", "2020", "2021"}
    assert {n.split("_")[3] for n in names} == {"WT01-10", "WT11-15"}


if __name__ == "__main__":  # rewrite the committed fixtures
    make_fixtures(FIX)
