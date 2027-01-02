"""Q18 and H13 checks for frozen cohorts and fresh calendar periods."""

import json
import re
import sys
import urllib.request
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from mnarfm import io
from mnarfm.data import d02_holdout, d03_holdout, d04_holdout, d09_fresh, d10_fx_fresh, d11_fresh
from mnarfm.windows import split_bounds


BASE = Path(__file__).resolve().parents[1] / "data" / "processed" / "v1"


@pytest.fixture(autouse=True)
def offline_dev_environment(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("builder fixtures must not download from the network")

    monkeypatch.setattr(urllib.request, "urlopen", fail)
    monkeypatch.setattr(urllib.request, "urlretrieve", fail)
    # The CI workflow installs only [dev], so a new holdout cannot inherit either
    # of these dependencies merely because a developer happened to have them.
    monkeypatch.setitem(sys.modules, "h5py", None)
    monkeypatch.setitem(sys.modules, "py7zr", None)


def _assert_partition(splits, n):
    a, b = splits["calibration"], splits["val"]
    c = splits["test"]
    assert a[0] == 0 and a[1] == b[0] and b[1] == c[0] and c[1] == n
    assert all(lo < hi for lo, hi in (a, b, c))


def _assert_roundtrip(tmp_path, series, meta):
    n = len(series[0])
    assert all(len(y) == n for y in series)
    assert len(series) == len(meta["entities"])
    _assert_partition(meta["split_index"], n)
    lo, hi = split_bounds({"index": meta["split_index"]["test"]}, n)
    assert any(np.isfinite(y[lo:hi]).any() for y in series)
    out = tmp_path / f"{meta['name']}.parquet"
    io.save_series(series, out, meta)
    receipt = json.loads(out.with_suffix(".json").read_bytes())
    assert receipt["values_sha256"] == io.values_sha256(io.load_series(out))
    assert receipt["spec_sha256"] == io.spec_sha256(receipt)
    assert receipt["spec_sha256"] != io.spec_sha256({**receipt, "entities": receipt["entities"][::-1]})


@pytest.mark.parametrize("number", range(13))
def test_archived_cohort_metadata_and_split_bounds(number):
    paths = [p for p in BASE.glob(f"d{number:02d}_*.json") if not p.stem.endswith("_shadow")]
    assert len(paths) == 1
    path = paths[0]
    meta = json.loads(path.read_bytes())
    lengths = meta["lengths"]
    assert meta["name"] == path.stem and len(lengths) == meta["n_entities"]
    assert min(lengths) > 0 and re.fullmatch(r"[0-9a-f]{64}", meta["values_sha256"])
    ids = meta.get("entities")
    if ids is not None:
        assert len(ids) == len(set(ids)) == len(lengths)
    if number == 0:
        n = lengths[0]
        _assert_partition({p: split_bounds(fractions, n) for p, fractions in meta["split"].items()}, n)
    elif number in (6, 7):
        roles = [sid for cohort in meta["entity_split"].values() for sid in cohort]
        assert len(roles) == len(set(roles)) and set(roles) == set(ids)
    elif number in (8, 10):
        groups = set()
        for sid, n in zip(ids, lengths):
            group = sid.split("/")[0]
            groups.add(group)
            _assert_partition(meta["split_index"][group], n)
        assert groups == ({"ETTh1", "ETTm1"} if number == 8 else {"exchange", "stock"})
        if number == 8:
            assert meta["freq"] == {"ETTh1": "1h", "ETTm1": "15min"}
    elif number == 12:
        assert len(meta["roles"]) == len(ids)
        assert {"calibration", "test"} == {r["role"] for r in meta["roles"]}
        for sid, role in zip(ids, meta["roles"]):
            assert (role["role"] == "test") == sid.startswith("valve1/")
    else:
        n = lengths[0]
        assert set(lengths) == {n}
        if number == 1:
            holdout = meta["split_index"]["post_release"]
            start = pd.Timestamp(meta["start"])
            assert start + pd.Timedelta(hours=holdout[0]) == pd.Timestamp("2025-11-01")
            assert start + pd.Timedelta(hours=holdout[1]) == pd.Timestamp("2026-11-01")
            assert meta["split_index"]["test"][1] < holdout[0] < holdout[1] == n
            n = meta["split_index"]["test"][1]
        _assert_partition(meta["split_index"], n)


def _reference(tmp_path, name, entities, **kw):
    root = tmp_path / "processed" / "v2"
    root.mkdir(parents=True, exist_ok=True)
    (root / f"{name}.json").write_text(json.dumps({"name": name, "entities": entities, **kw}))


def test_aqs_holdout_keeps_cohort_and_uses_actual_2026_availability():
    template = {"County Code": "001", "Site Num": "0009", "POC": "3", "Parameter Code": "88101",
                "Date GMT": "2026-01-01", "Time GMT": "00:00", "Sample Measurement": "35",
                "Units of Measure": "Micrograms/cubic meter (LC)", "Qualifier": "", "Method Code": "736",
                "Date of Last Change": "2026-05-01"}
    rows = pd.DataFrame([template, {**template, "Date GMT": "2025-12-31"},
                         {**template, "Time GMT": "01:00", "Method Code": "236"},
                         {**template, "Time GMT": "23:00", "Sample Measurement": ""},
                         {**template, "Time GMT": "20:00", "Site Num": "0011", "Sample Measurement": "42"},
                         {**template, "Time GMT": "09:00", "Site Num": "5000"}])
    ids = ["06-001-0011-88101-3", "06-001-0009-88101-3", "06-001-9999-88101-3"]
    series, meta = d02_holdout._panel(rows, {"name": "d02_aqs", "entities": ids, "stamp": "UTC", "units": "ug/m3"})
    assert meta["entities"] == ids
    assert meta["end"] == "2026-01-01 20:00:00"
    assert np.flatnonzero(np.isfinite(series[0])).tolist() == [20]
    assert np.flatnonzero(np.isfinite(series[1])).tolist() == [0]
    assert not np.isfinite(series[2]).any()


def test_coops_holdout_preserves_missing_station_and_fills_hours(tmp_path):
    ids = ["1001", "1000"]
    _reference(tmp_path, "d03_coops", ids, stamp="hourly", units="m")

    def get(url):
        assert "begin_date=20260101" in url and "end_date=20261130" in url
        assert "datum=MSL" in url and "time_zone=gmt" in url
        if "station=1001&" in url:
            return {"error": {"message": "No data was found."}}
        return {"data": [{"t": "2026-01-01 01:00", "v": "1.25", "f": "0,0"}]}

    series, meta = d03_holdout.build(tmp_path / "raw" / "d03_coops_holdout", _get=get)
    assert meta["entities"] == ids
    assert not np.isfinite(series[0]).any()
    assert np.flatnonzero(np.isfinite(series[1])).tolist() == [1]
    assert series[1][1] == 1.25


def test_wind_holdout_uses_original_hourly_capture_and_quality_rules():
    rows = pd.DataFrame([
        {"DATE": "2025-12-31T23:58:00", "wind_speed": 11, "wind_speed_Quality_Code": "1"},
        {"DATE": "2026-01-01T00:49:00", "wind_speed": 7, "wind_speed_Quality_Code": "1"},
        {"DATE": "2026-01-01T00:52:00", "wind_speed": 5, "wind_speed_Quality_Code": "1"},
        {"DATE": "2026-01-01T00:59:00", "wind_speed": 8, "wind_speed_Quality_Code": "3"},
    ]).assign(ELEVATION=10, sea_level_pressure=1001, station_level_pressure=1000)
    wind, pressure = d04_holdout._hourly(rows.iloc[1:], rows.iloc[:1])
    np.testing.assert_equal(wind[:3], [11, 5, np.nan])
    np.testing.assert_equal(pressure[:3], [1001, 1001, np.nan])


def test_jena_fresh_respects_reference_order_and_excludes_stale_targets():
    cols = [f"sensor {i}" for i in range(21)]
    df = pd.DataFrame({"time": ["01.01.2024 00:10:00", "01.11.2025 00:00:00"],
                       **{c: [99, i] for i, c in reversed(list(enumerate(cols)))}})
    series, meta = d09_fresh._panel(df, {"entities": cols, "name": "d09_weather"})
    assert meta["entities"] == cols
    i = meta["split_index"]["test"][0]
    assert [y[i] for y in series] == list(range(21))
    assert np.isfinite(series[0]).sum() == 1
    with pytest.raises(ValueError, match="frozen 21-variable"):
        d09_fresh._panel(df.drop(columns=cols[0]), {"entities": cols, "name": "d09_weather"})


def test_fx_quote_conversion_and_missing_days(tmp_path):
    f = tmp_path / "DEXUSAL.csv"
    f.write_text("observation_date,DEXUSAL\n2026-01-01,0.5\n2026-01-02,\n")
    grid = pd.bdate_range("2026-01-01", "2026-01-02")
    np.testing.assert_equal(d10_fx_fresh._series(f, "DEXUSAL", True, grid), [2, np.nan])


def test_d11_fails_closed_without_authorized_input(tmp_path):
    with pytest.raises(FileNotFoundError, match="authorized Caltrans PeMS"):
        d11_fresh.build(tmp_path / "raw" / "d11_fresh")


def test_fresh_aqs_build_uses_committed_panel_and_source_receipt(tmp_path):
    ids = ["06-001-0009-88101-3", "06-001-0009-88101-4"]
    _reference(tmp_path, "d02_aqs", ids, stamp="hour start", units="ug/m3")
    raw_dir = tmp_path / "raw" / "d02_aqs_holdout"
    cache = raw_dir / "ca" / "hourly_88101_2026_CA.csv.gz"
    cache.parent.mkdir(parents=True)
    rows = pd.DataFrame([
        {"County Code": "001", "Site Num": "0009", "POC": poc, "Parameter Code": "88101",
         "Date GMT": date, "Time GMT": "01:00", "Sample Measurement": pm25,
         "Units of Measure": "Micrograms/cubic meter (LC)", "Qualifier": "", "Method Code": "736",
         "Date of Last Change": "2026-05-01"}
        for poc, date, pm25 in [(3, "2026-01-01", 5), (4, "2026-02-01", 25), (3, "2026-03-01", 15)]
    ])
    rows.to_csv(cache, index=False)
    cache.with_suffix("").with_suffix(".json").write_text('{"n_rows_file": 3}')
    series, meta = d02_holdout.build(raw_dir)
    assert meta["entities"] == ids
    assert meta["source_file_sha256"] == io.file_sha256(cache)
    _assert_roundtrip(tmp_path, series, meta)


def test_coops_shadow_uses_the_same_test_geometry(tmp_path):
    _reference(tmp_path, "d03_coops", ["1000", "1001"], stamp="hourly", units="m")
    raw = tmp_path / "raw" / "d03_coops_holdout"

    def get(url):
        query = parse_qs(urlparse(url).query)
        product = query["product"][0]
        assert product in ("hourly_height", "predictions")
        if product == "predictions":
            assert query["interval"] == ["h"]
        key = "predictions" if product == "predictions" else "data"
        return {key: [{"t": "2026-11-30 00:00", "v": "1.25", "f": "0,0"}]}

    y, main = d03_holdout.build(raw, _get=get)
    x, shadow = d03_holdout.build_shadow(raw, _get=get)
    assert all(main[k] == shadow[k] for k in ("entities", "start", "end", "split_index"))
    _assert_roundtrip(tmp_path, y, main)
    _assert_roundtrip(tmp_path, x, shadow)


def test_fresh_wind_builder_and_pressure_share_the_same_grid(tmp_path):
    ids = ["USW00003937", "USW00003938"]
    _reference(tmp_path, "d04_wind", ids, stamp="hourly observation", units="m/s")
    rows = pd.DataFrame([{"DATE": "2026-11-30T00:00:00", "wind_speed": 11, "wind_speed_Quality_Code": "1",
                          "ELEVATION": 10, "sea_level_pressure": 1001, "station_level_pressure": 1000}])
    blob = rows.to_parquet(index=False)

    def get(url):
        assert "access/by-year/" in url
        return blob if url.endswith("GHCNh_USW00003937_2026.parquet") else None

    raw = tmp_path / "raw" / "d04_wind_holdout"
    series, meta = d04_holdout.build(raw, _get=get)
    shadow_series, shadow = d04_holdout.build_shadow(raw, _get=get)
    assert meta["entities"] == shadow["entities"] == ids
    assert meta["split_index"] == shadow["split_index"]
    assert not np.isfinite(series[1]).any()
    assert sum(np.isfinite(shadow_series[0])) == 1
    _assert_roundtrip(tmp_path, series, meta)
    _assert_roundtrip(tmp_path, shadow_series, shadow)


def test_fresh_weather_build_reads_annual_archive(tmp_path):
    cols = [f"sensor {i}" for i in range(21)]
    _reference(tmp_path, "d09_weather", cols)
    raw = tmp_path / "raw" / "d09_weather_2025"
    raw.mkdir(parents=True)
    path = raw / "mpi_roof_2025.zip"
    df = pd.DataFrame({"time": ["01.11.2025 00:00:00"], **{c: [i] for i, c in enumerate(cols)}})
    with ZipFile(path, "w") as archive:
        archive.writestr("mpi_roof_2025.csv", df.to_csv(index=False))
    series, meta = d09_fresh.build(raw)
    assert meta["entities"] == cols
    assert meta["source_file_sha256"] == io.file_sha256(path)
    _assert_roundtrip(tmp_path, series, meta)


def test_fresh_fx_fixture_releases_and_split_boundaries(tmp_path, monkeypatch):
    def fetch(url, dest):
        code = parse_qs(urlparse(url).query)["id"][0]
        pd.DataFrame({"observation_date": ["2023-01-02", "2025-07-01", "2025-11-03", "2026-11-30"],
                      code: [2, 2, 2, 4]}).to_csv(dest, index=False)

    monkeypatch.setattr(urllib.request, "urlretrieve", fetch)
    series, meta = d10_fx_fresh.build(tmp_path / "raw" / "d10_fx_fresh")
    assert meta["test_dates"] == ["2025-11-03", "2026-11-30"]
    assert len(meta["source_file_sha256"]) == 8
    assert series[0].tolist() == [2, 2, 2, 4]  # AUD: DEXUSAL is already U.S. dollars per AUD (the parent's orientation)
    assert series[2].tolist() == [0.5, 0.5, 0.5, 0.25]  # CAD: reciprocal of DEXCAUS (CAD per U.S. dollar)
    _assert_roundtrip(tmp_path, series, meta)


def test_fresh_pems_local_input_preserves_sensor_identity(tmp_path):
    ids = ["400005", "400003"]
    _reference(tmp_path, "d11_pemsbay", ids)
    raw = tmp_path / "raw" / "d11_fresh"
    raw.mkdir(parents=True)
    manifest = raw / "source.json"
    manifest.write_text(json.dumps({"source": "test only", "licence": "fixture", "units": "mph"}))
    path = raw / "pemsbay_speed_5min.csv"
    path.write_text("timestamp,400003,400005\n2026-11-29T20:00:00-08:00,0,43\n")
    series, meta = d11_fresh.build(raw)
    assert meta["entities"] == ids
    assert series[0][np.isfinite(series[0])].tolist() == [43]
    assert not np.isfinite(series[1]).any()
    _assert_roundtrip(tmp_path, series, meta)
