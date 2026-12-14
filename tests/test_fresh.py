"""Q18 and H13 checks for frozen cohorts and fresh calendar periods."""

import json

import numpy as np
import pandas as pd
import pytest

from mnarfm.data import d02_holdout, d03_holdout, d04_holdout, d09_fresh, d10_fx_fresh, d11_fresh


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
