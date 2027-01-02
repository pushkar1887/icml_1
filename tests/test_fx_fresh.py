"""H13 fresh FX file as a replicate of D10 Exchange: the builder's order, orientation, names and meta; the aggregation's
parent lookup (MASE scale, H3 tail thresholds); the FRED parent check. Synthetic FRED csvs only, no network."""

import importlib.util
import json
import sys
import urllib.request
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import pytest

from mnarfm import io
from mnarfm.data import d10_fx_fresh as fx

ROOT = Path(__file__).resolve().parents[1]
# the parent's first row (January 1990; data/processed/v2/d10_finance.json "source"): U.S. dollars per unit
PARENT_ROW0 = [0.785500, 1.611000, 0.861698, 0.634196, 0.211242, 0.006838, 0.593000, 0.525486]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


agg = _script("aggregate_v2")
chk = _script("check_fx_parent")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("tests must not download from the network")

    monkeypatch.setattr(urllib.request, "urlopen", fail)
    monkeypatch.setattr(urllib.request, "urlretrieve", fail)


def serve(monkeypatch, quotes: dict):
    """Serve FRED csvs: ``quotes[code]`` is a date-indexed Series in FRED's own quotation (NaN = no reading)."""
    def fetch(url, dest):
        q = parse_qs(urlparse(url).query)
        s = quotes[q["id"][0]]
        s = s[(s.index >= q["cosd"][0]) & (s.index <= q["coed"][0])]
        pd.DataFrame({"observation_date": s.index.strftime("%Y-%m-%d"), q["id"][0]: s.to_numpy()}).to_csv(
            dest, index=False, na_rep="")

    monkeypatch.setattr(urllib.request, "urlretrieve", fetch)


# --- builder -------------------------------------------------------------------------------------------------------
def test_parent_order_orientation_and_codes():
    assert list(fx.RATES) == ["AUD", "GBP", "CAD", "CHF", "CNY", "JPY", "NZD", "SGD"]
    for cur, (code, rec) in fx.RATES.items():
        # FRED naming: DEXUSxx = U.S. dollars to one xx (kept); DEXxxUS = xx to one U.S. dollar (reciprocal)
        assert rec == (code.endswith("US") and not code.startswith("DEXUS")), code
    assert fx.ENTITIES == [f"exchange/{k}" for k in range(8)]


def test_h10_quotes_become_the_parents_first_row(tmp_path):
    """H.10-style quotes (4-5 digits, each in FRED's quotation) converted by RATES give the parent's January 1990 row."""
    quoted = {"DEXUSAL": 0.7855, "DEXUSUK": 1.6110, "DEXCAUS": 1.1605, "DEXSZUS": 1.5768, "DEXCHUS": 4.7339,
              "DEXJPUS": 146.25, "DEXUSNZ": 0.5930, "DEXSIUS": 1.9030}
    grid = pd.bdate_range("1990-01-02", "1990-01-02")
    row = []
    for code, rec in fx.RATES.values():
        f = tmp_path / f"{code}.csv"
        f.write_text(f"observation_date,{code}\n1990-01-02,{quoted[code]}\n")
        row.append(fx._series(f, code, rec, grid)[0])
    assert np.round(row, 6).tolist() == PARENT_ROW0


def test_build_keeps_parent_names_order_and_meta(tmp_path, monkeypatch):
    dates = pd.DatetimeIndex(["2023-01-02", "2025-07-01", "2025-11-03", "2026-11-30"])
    # code k quotes k + 2 (FRED's quotation), so a series' position and orientation identify it
    quotes = {code: pd.Series([k + 2.0] * 3 + [2 * (k + 2.0)], index=dates)
              for k, (code, _) in enumerate(fx.RATES.values())}
    serve(monkeypatch, quotes)
    series, meta = fx.build(tmp_path / "raw")
    for k, (code, rec) in enumerate(fx.RATES.values()):
        q = np.array([k + 2.0] * 3 + [2 * (k + 2.0)])
        np.testing.assert_allclose(series[k], 1 / q if rec else q)
    assert series[0].tolist() == [2, 2, 2, 4]            # AUD: DEXUSAL is already U.S. dollars per AUD
    assert series[2].tolist() == [0.25, 0.25, 0.25, 0.125]  # CAD: reciprocal of DEXCAUS
    assert meta["entities"] == [f"exchange/{k}" for k in range(8)]
    assert meta["currencies"] == ["AUD", "GBP", "CAD", "CHF", "CNY", "JPY", "NZD", "SGD"]
    assert meta["fred_series"] == ["DEXUSAL", "DEXUSUK", "DEXCAUS", "DEXSZUS", "DEXCHUS", "DEXJPUS", "DEXUSNZ",
                                   "DEXSIUS"]
    assert meta["parent"] == "d10_finance" and meta["units"] == "U.S. dollars per currency unit"
    assert "TWD" not in meta["source"] and list(meta["source"]) == meta["currencies"]
    assert all(f"id={c}&" in meta["source"][cur] for cur, c in zip(meta["currencies"], meta["fred_series"]))
    assert meta["test_dates"] == ["2025-11-03", "2026-11-30"]
    assert meta["split_index"] == {"calibration": [0, 1], "val": [1, 2], "test": [2, 4]}
    io.save_series(series, tmp_path / "d10_fx_fresh.parquet", meta)
    assert json.loads((tmp_path / "d10_fx_fresh.json").read_text())["parent"] == "d10_finance"


# --- aggregation: the fresh file reads its parent's calibration period -------------------------------------------
def planted(d: Path, fresh_names=None, parent_key="d10_finance"):
    """Parent: 8 FX walks (calibration [0, 300], steps 0.01 (k + 1) there, 50x larger after) and one stock series.
    Fresh: 8 walks with steps 100x the parent's and its own calibration split [0, 60]."""
    rng = np.random.default_rng(5)
    walk = lambda n, s: 1 + np.cumsum(rng.choice([-s, s], n))  # noqa: E731
    fxp = [np.concatenate([walk(300, 0.01 * (k + 1)), walk(100, 0.5 * (k + 1))]) for k in range(8)]
    io.save_series(fxp + [walk(100, 5.0)], d / "d10_finance.parquet",
                   {"entities": fx.ENTITIES + ["stock/Close"],
                    "split_index": {"exchange": {"calibration": [0, 300]}, "stock": {"calibration": [0, 50]}}})
    fresh = [100 + walk(120, 1.0 * (k + 1)) for k in range(8)]
    fresh[0][80:84] += 40.0  # a planted upward excursion
    meta = {"entities": fresh_names or fx.ENTITIES, "split_index": {"calibration": [0, 60]}}
    if parent_key:
        meta["parent"] = parent_key
    io.save_series(fresh, d / "d10_fx_fresh.parquet", meta)
    return fxp, fresh


def test_fresh_scale_and_tail_thresholds_come_from_the_parent(tmp_path, capsys):
    fxp, fresh = planted(tmp_path)
    d = str(tmp_path)
    fc = pd.DataFrame({"dataset": "d10_fx_fresh", "entity": range(8), "pl_0.50": 1.0, "sum_abs_y": 1.0})
    out = agg.normalise_d10(fc, d)
    parent_scale = [np.abs(np.diff(y.astype(np.float32)[:300].astype(float))).mean() for y in fxp]
    np.testing.assert_allclose(out["pl_0.50"], 1 / np.array(parent_scale), rtol=1e-5)  # not the fresh split's 100x
    L, H = 16, 4
    thr = agg.tail_thresholds(d, "d10_fx_fresh", L, H)
    assert thr == {"exchange": agg.tail_thresholds(d, "d10_finance", L, H)["exchange"]}
    origins = np.arange(L, 120 - H + 1, H)
    w = pd.DataFrame({"entity": 0, "origin": origins})
    got = agg.tail_strata("d10_fx_fresh", d, w, H, L=L)
    up, lo = agg._excursions(io.load_series(tmp_path / "d10_fx_fresh.parquet")[0], origins, L, H)
    with np.errstate(invalid="ignore"):
        u, l_ = up > thr["exchange"][0], lo < thr["exchange"][1]
    expected = np.where(u & l_, "both", np.where(u, "upper", np.where(l_, "lower", "ordinary")))
    assert got.tolist() == expected.tolist() and "upper" in got.tolist()
    assert "warning" not in capsys.readouterr().err  # every entity matched, no rank fallback


def test_a_declared_replicate_must_match_every_parent_name(tmp_path):
    (tmp_path / "a").mkdir()
    planted(tmp_path / "a", fresh_names=fx.ENTITIES[:7] + ["exchange/TWD"])
    with pytest.raises(ValueError, match="1 of 8 entities have no same-named series"):
        agg.calibration_series(str(tmp_path / "a"), "d10_fx_fresh")
    (tmp_path / "b").mkdir()
    planted(tmp_path / "b", parent_key="d09_weather")
    with pytest.raises(ValueError, match="names parent 'd09_weather'"):
        agg.calibration_series(str(tmp_path / "b"), "d10_fx_fresh")


# --- the FRED parent check --------------------------------------------------------------------------------------
def fred_world(seed=0, end="1991-06-28"):
    """FRED quotes (their own quotation, H.10-like rounding, holidays and single missing readings) and a parent built
    from them as LSTNet's file would be: U.S. dollars per unit, 6 decimals, no gaps (forward-filled), some FRED dates
    skipped and some rows repeated."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("1990-01-01", end)
    usd = np.exp(np.log(PARENT_ROW0) + np.cumsum(rng.normal(0, 0.005, (len(dates), 8)), axis=0))
    usd[:, 4] = np.where(np.arange(len(dates)) < 200, PARENT_ROW0[4], 0.19)  # CNY: a peg, then a step
    holiday = np.zeros(len(dates), bool)
    holiday[[0, 50, 120, 250]] = True
    quotes, fred_usd = {}, np.empty_like(usd)
    for k, (code, rec) in enumerate(fx.RATES.values()):
        q = np.round(1 / usd[:, k] if rec else usd[:, k], 4 if code != "DEXJPUS" else 2)
        q[holiday] = np.nan
        q[rng.choice(len(q), 3, replace=False)] = np.nan
        quotes[code] = pd.Series(q, index=dates)
        fred_usd[:, k] = 1 / q if rec else q
    keep = ~np.isnan(fred_usd).all(axis=1)
    rows = pd.DataFrame(fred_usd[keep]).ffill().bfill().to_numpy()
    rows = np.delete(rows, np.arange(5, len(rows), 37), axis=0)  # dates the parent lacks
    rows = np.insert(rows, [30, 90, 91], rows[[29, 89, 90]], axis=0)  # repeated rows
    return quotes, np.round(rows, 6), dates[keep][-1]


def save_parent(d: Path, rows: np.ndarray):
    d.mkdir(exist_ok=True)
    io.save_series([rows[:, k] for k in range(8)] + [np.arange(50.0)], d / "d10_finance.parquet",
                   {"entities": fx.ENTITIES + ["stock/Close"]})


def test_parent_check_passes_on_a_true_replicate_and_reports_the_calendar(tmp_path, monkeypatch, capsys):
    quotes, rows, last = fred_world()
    serve(monkeypatch, quotes)
    save_parent(tmp_path / "ok", rows)
    assert chk.main(["--data-dir", str(tmp_path / "ok"), "--end", "1991-12-31"]) == 0
    out = capsys.readouterr().out
    info = json.loads(out.splitlines()[0])
    assert info["aligned"] == len(rows) and info["first_date"] == "1990-01-02" and info["last_date"] == str(last.date())
    assert info["rows_sharing_a_date"] == 3 and info["fred_dates_skipped"] > 0
    assert out.rstrip().endswith("PASS")


def test_parent_check_fails_an_inverted_or_swapped_currency(tmp_path, monkeypatch):
    quotes, rows, _ = fred_world(seed=1)
    serve(monkeypatch, quotes)
    inverted = rows.copy()
    inverted[:, 3] = 1 / inverted[:, 3]  # CHF in Swiss francs per U.S. dollar
    passed, table, info = chk.check(inverted, tmp_path / "raw_a", pd.Timestamp("1991-12-31"))
    assert not passed and table["pass"].tolist() == [k != 3 for k in range(8)]
    assert info["aligned_share"] == 1.0  # one wrong currency does not steer the alignment
    swapped = rows[:, [6, 1, 2, 3, 4, 5, 0, 7]]  # AUD and NZD exchanged
    passed, table, _ = chk.check(swapped, tmp_path / "raw_b", pd.Timestamp("1991-12-31"))
    assert not passed and table.loc[~table["pass"], "currency"].tolist() == ["AUD", "NZD"]


def test_parent_check_fails_when_rows_do_not_align(tmp_path, monkeypatch):
    quotes, rows, _ = fred_world(seed=2)
    serve(monkeypatch, quotes)
    shuffled = np.random.default_rng(0).permutation(rows)  # no calendar puts these rows in order
    passed, _, info = chk.check(shuffled, tmp_path / "raw", pd.Timestamp("1991-12-31"))
    assert not passed and info["aligned_share"] < chk.MIN_ALIGNED
