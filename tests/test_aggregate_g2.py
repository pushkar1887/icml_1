"""G2 aggregation rules (shared B4-full arm, D10 per-series scale, pooled sets, calibration tail strata), on planted data."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location("s2_precision_g2", Path(__file__).resolve().parents[1] / "scripts" / "s2_precision.py")
s2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s2)
agg = s2.agg

LOSS = {"B0-m0": 2., "B0-m0b": 3., "B0-offedge": 2.5, "B0-mnar": 5.}
TAGS = ("M2a-up_m30", "M2b-up_m30")


def rows_for(ds, tag, seed, arms, scale=(1., 1.), config="x", entities=(0, 1)):
    rng = np.random.default_rng(7)
    a = rng.uniform(0.5, 1.5, (len(entities), 4))  # planted per-window A loss, the same for every caller
    return [{"config_id": f"tfc|{ds}|{config}|model", "dataset": ds, "tag": tag, "model": "model", "task": "tfc",
             "mask": f"{tag}_s{seed}.parquet", "arm": arm, "entity": e, "origin": 20 * o, "sum_abs_y": 4. * scale[i],
             "pl_0.50": (a[i, o] if arm == "B4-full" else LOSS[arm] + a[i, o] * o) * scale[i]}
            for i, e in enumerate(entities) for o in range(4) for arm in arms]


def h1_of(fc, monkeypatch, ds="d06_sepsis"):
    monkeypatch.setattr(agg, "B_BOOT", 60)
    geom = {ds: (10, 5), f"{ds}:exchange": (10, 5), f"{ds}:stock": (10, 5)}
    return agg.h1_table(fc, [0.5], geom, lambda d: None, np.random.default_rng(1))


def test_shared_b4_matches_per_tag_arm_and_leaves_no_m0_group(monkeypatch):
    ds = "d06_sepsis"
    old = pd.DataFrame([r for tag in TAGS for s in (1, 2) for r in rows_for(ds, tag, s, [*LOSS, "B4-full"])])
    new = pd.DataFrame([r for tag in TAGS for s in (1, 2) for r in rows_for(ds, tag, s, LOSS)]
                       + rows_for(ds, "M0_m30", 0, ["B4-full"], config="B4shared"))
    out = agg.broadcast_shared_b4(new)
    assert set(out.tag) == set(TAGS)
    a = out[out.arm == "B4-full"]
    assert set(a["mask"]) == {f"{t}_s1.parquet" for t in TAGS}  # the lowest seed present
    expected, got = h1_of(old, monkeypatch), h1_of(out, monkeypatch)
    pd.testing.assert_frame_equal(expected, got)
    assert got.n_seeds.eq(2).all()
    assert agg.broadcast_shared_b4(old) is old  # a run without shared units


def test_d10_series_scale_removes_stock_dominance(tmp_path, monkeypatch):
    ds = "d10_finance"
    fx = np.tile([1., 2.], 50)            # calibration steps of 1
    stock = np.tile([0., 1e6], 50)        # calibration steps of 1e6
    stock[60:] *= 100                     # outside the calibration span: must not enter the scale
    agg.io.save_series([fx, stock], tmp_path / f"{ds}.parquet",
                       {"entities": ["exchange/0", "stock/Volume"],
                        "split_index": {k: {"calibration": [0, 60]} for k in ("exchange", "stock")}})
    fc = pd.DataFrame([r for r in rows_for(ds, "M2a-up_m30", 0, [*LOSS, "B4-full"], scale=(1., 1e6))])
    small = fc.entity == 0
    fc.loc[small & (fc.arm == "B0-mnar"), "pl_0.50"] += 10.  # the FX effect
    raw = h1_of(fc, monkeypatch, ds).set_index("term").est
    out = agg.normalise_d10(fc, str(tmp_path))
    assert np.allclose(out.loc[~small, "pl_0.50"], fc.loc[~small, "pl_0.50"] / 1e6)
    assert np.allclose(out.sum_abs_y, 4.)
    norm = h1_of(out, monkeypatch, ds).set_index("term").est
    fx_only = h1_of(fc[small], monkeypatch, ds).set_index("term").est
    stock_only = h1_of(fc[~small], monkeypatch, ds).set_index("term").est
    assert raw["placement"] == pytest.approx(stock_only["placement"], rel=1e-4)
    assert abs(norm["placement"] - stock_only["placement"]) > 1.
    assert min(stock_only["placement"], fx_only["placement"]) < norm["placement"] < max(stock_only["placement"],
                                                                                       fx_only["placement"])
    both = agg.add_subgroups(out, str(tmp_path), {}, "origin")
    per = h1_of(both, monkeypatch, ds)
    per = per[per.term == "placement"].set_index("dataset").est
    assert per["d10_finance:exchange"] == pytest.approx(fx_only["placement"])
    assert per["d10_finance:stock"] == pytest.approx(stock_only["placement"])
    other = fc.assign(dataset="d09_weather")
    assert agg.normalise_d10(other, str(tmp_path)) is other


def test_d10_fresh_file_takes_parent_span_by_name_else_its_own(tmp_path, capsys):
    index = {"exchange": {"calibration": [0, 10]}}
    agg.io.save_series([np.arange(20.) * 2], tmp_path / "d10_finance.parquet",
                       {"entities": ["exchange/0"], "split_index": index})
    agg.io.save_series([np.arange(8.) * 7, np.arange(8.) * 5], tmp_path / "d10_fx_fresh.parquet",
                       {"entities": ["exchange/0", "exchange/AUD"], "split_index": {"calibration": [0, 4]}})
    fc = pd.DataFrame({"dataset": "d10_fx_fresh", "entity": [0, 1], "pl_0.50": [10., 10.], "sum_abs_y": [20., 20.]})
    out = agg.normalise_d10(fc, str(tmp_path))
    assert out["pl_0.50"].tolist() == [5., 2.]
    assert "1 of 2 entities have no calibration period in d10_finance" in capsys.readouterr().err


def test_pooled_and_h1c_count_one_row_per_set():
    sets = ["d02_aqs", "d02_aqs:ctx_native", "d07_cgm", "d07_cgm:test", "d08_ett@ETTh1", "d08_ett@ETTm1",
            "d09_weather", "d10_finance", "d10_finance:stock", "d10_fx_fresh", "d02_aqs_holdout"]  # holdouts: H13 only
    h1 = pd.DataFrame([{"dataset": d, "tag": "t", "task": "tfc", "model": "m", "term": "placement", "est": i / 10,
                        "lo": i / 10 - 0.1, "hi": i / 10 + 0.1} for i, d in enumerate(sets)])
    kept = agg.pool_sets(h1)
    assert kept.dataset.tolist() == ["d02_aqs", "d07_cgm", "d08_ett", "d09_weather"]
    assert kept.est.tolist() == [0.0, 0.2, 0.5, 0.6]  # d08 carries ETTm1's numbers
    pooled = agg.pooled_table(h1, pd.DataFrame()).set_index("tier")
    assert pooled.loc["R", "k"] == 2 and pooled.loc["B", "k"] == 2
    assert pooled.loc["B", "pooled"] == pytest.approx(0.55)
    h2 = h1.drop(columns="term").assign(measure="U", reference_kind="M0")
    assert s2.precision_h1c(h1, h2).cells_pilot.item() == 4


def strata(tmp_path, ds, origins, H=4, L=16, entities=(0,)):
    w = pd.DataFrame([(e, o) for e in entities for o in origins], columns=["entity", "origin"])
    return agg.tail_strata(ds, str(tmp_path), w, H, L=L)


def test_tail_option_b_is_a_property_of_the_window(tmp_path):
    """H3 option (b) (§19 2026-12-27): context-standardised excursions against calibration percentiles of the same
    statistic; a window's stratum does not depend on how many windows are scored."""
    rng = np.random.default_rng(0)
    y = rng.normal(size=3000)
    y[2000:2004] = 10.0
    y[2100:2104] = [-10.0, 10.0, 0.0, 0.0]
    agg.io.save_series([y], tmp_path / "d09_weather.parquet", {"entities": ["T"], "split_index": {"calibration": [0, 1500]}})
    up, lo = agg._excursions(y[:1500], np.arange(16, 1500 - 4 + 1, 4), 16, 4)
    thr = agg.tail_thresholds(str(tmp_path), "d09_weather", 16, 4)[""]
    assert thr == pytest.approx((np.percentile(up[np.isfinite(up)], 95), np.percentile(lo[np.isfinite(lo)], 5)))
    few = strata(tmp_path, "d09_weather", range(1600, 2400, 4))
    more = strata(tmp_path, "d09_weather", range(1600, 2990, 2))
    assert more.loc[few.index].equals(few)
    assert more.loc[(0, 2000)] == "upper" and more.loc[(0, 2100)] == "both"


def test_tail_option_b_ignores_level_and_scale_drift(tmp_path):
    """The level rule turned every window of a trending series into an event (R027: D10 stock 100%); (b) does not."""
    rng = np.random.default_rng(1)
    y = rng.normal(size=4000)
    drift = y.copy()
    drift[1500:] = 1000.0 + 50.0 * y[1500:]  # the scored period at another level and scale
    for name, series in (("d09_weather", y), ("d11_pemsbay", drift)):
        agg.io.save_series([series], tmp_path / f"{name}.parquet",
                           {"entities": ["T"], "split_index": {"calibration": [0, 1500]}})
    origins = range(1600, 3990, 4)  # contexts entirely inside the scored period
    a, b = strata(tmp_path, "d09_weather", origins), strata(tmp_path, "d11_pemsbay", origins)
    assert a.equals(b)
    assert 0.0 < (b == "upper").mean() < 0.15


def test_tail_option_b_groups_and_calibration_sources(tmp_path):
    rng = np.random.default_rng(2)
    seg = lambda n: rng.normal(size=n)  # noqa: E731
    agg.io.save_series([seg(400), seg(400) * 30], tmp_path / "d08_ett.parquet",
                       {"entities": ["ETTh1/OT", "ETTm1/OT"],
                        "split_index": {"ETTh1": {"calibration": [0, 300]}, "ETTm1": {"calibration": [0, 300]}}})
    assert set(agg.tail_thresholds(str(tmp_path), "d08_ett@ETTh1", 16, 4)) == {"ETTh1", "ETTm1"}
    names = ["anomaly-free/P", "anomaly-free/Q", "valve1/0/P", "valve1/0/Q"]
    agg.io.save_series([seg(400) for _ in names], tmp_path / "d12_skab.parquet", {"entities": names})
    assert set(agg.tail_thresholds(str(tmp_path), "d12_skab", 16, 4)) == {""}  # sensors pooled (scale-free)
    sep = ["calibration/a", "calibration/b", "test/c"]
    agg.io.save_series([seg(200), seg(200), np.full(200, 5.0)], tmp_path / "d06_sepsis.parquet",
                       {"entities": sep, "entity_split": {"calibration": sep[:2], "test": sep[2:]}})
    out = strata(tmp_path, "d06_sepsis", [20, 40], entities=(2,))  # constant test patient: no excursion
    assert out.tolist() == ["ordinary", "ordinary"]


def test_tail_option_b_holdout_parent_and_unknown_layout(tmp_path, capsys):
    rng = np.random.default_rng(3)
    agg.io.save_series([rng.normal(size=600)], tmp_path / "d02_aqs.parquet",
                       {"entities": ["s"], "split_index": {"calibration": [0, 600]}})
    agg.io.save_series([rng.normal(size=300) * 100], tmp_path / "d02_aqs_holdout.parquet",
                       {"entities": ["s"], "split_index": {"calibration": [0, 100]}})
    assert agg.tail_thresholds(str(tmp_path), "d02_aqs_holdout", 16, 4) == agg.tail_thresholds(str(tmp_path), "d02_aqs", 16, 4)
    agg.io.save_series([np.arange(400.)], tmp_path / "d99_new.parquet", {"entities": ["s"]})
    capsys.readouterr()
    out = strata(tmp_path, "d99_new", range(16, 396, 4))
    assert (out == "upper").sum() == 5 and (out == "lower").sum() == 5
    assert "d99_new: no calibration windows" in capsys.readouterr().err


def test_runner_output_with_shared_and_leak_units(tmp_path, monkeypatch):
    monkeypatch.setattr(agg, "B_BOOT", 60)
    ds, run_id = "d06_sepsis", "R1"
    data = tmp_path / "data"
    agg.io.save_series([np.arange(30.)], data / f"{ds}.parquet", {"entities": ["s"]})
    out = tmp_path / "runner" / run_id / "job"
    out.mkdir(parents=True)
    m0, mnar = str(tmp_path / "M0_m30_s0.parquet"), str(tmp_path / "M2a-up_m30_s0.parquet")
    for p, mech in ((m0, "M0"), (mnar, "M2a")):
        Path(p).with_suffix(".json").write_text(json.dumps({"mechanism": mech, "m": 0.3}))
    units, i = [], 0
    for kind, tag, mask, arms in (("tfc", "B4shared", m0, ["B4-full"]), ("tfc", "M2a-up_m30_s0", mnar, list(LOSS)),
                                  ("leak", "M2a-up_m30_s0", mnar, list(LOSS))):
        cid = f"{kind}|{ds}|{tag}|model"
        rows = [{"arm": a, "entity": 0, "origin": 20, "sum_abs_y": 2., **{f"pl_{t}": 1. if a == "B4-full" else LOSS[a] for t in ("0.10", "0.50", "0.90")}}
                for a in arms]
        if kind == "leak":
            rows = [{"arm": "mnar", "entity": 0, "diff": 0.}]  # no scored columns: must not be read as T-now
        pd.DataFrame(rows).assign(config_id=cid, model="model", mask=mask).to_parquet(out / f"part-{i:05d}.parquet")
        payload = {"L": 5, "H": 1, "taus": [0.1, 0.5, 0.9], "arms": arms, "mask": mask, "windows": [[0, 20]]}
        if kind == "leak":
            payload["inner_task"] = "tfc"
        units.append({"run_id": run_id, "config_id": cid, "shard_id": i, "payload": payload})
        i += 1
    ufile = tmp_path / "units.json"
    ufile.write_text(json.dumps(units))
    fc, now = agg.load([tmp_path / "runner"], run_id)
    assert now.empty and set(fc.task) == {"tfc"}
    dest = tmp_path / "agg"
    monkeypatch.setattr(sys, "argv", ["aggregate_v2", "--out-dir", str(tmp_path / "runner"), "--units", str(ufile),
                                      "--run-id", run_id, "--data-dir", str(data), "--dest", str(dest)])
    agg.main()
    h1 = pd.read_csv(dest / "h1.csv")
    assert set(h1.tag) == {"M2a-up_m30"}
    assert h1.set_index("term").est["total"] == pytest.approx(4.)  # (D - A) / A = (5 - 1) / 1
    receipt = pd.read_csv(dest / "cohort.csv")
    assert receipt.missing_shards.eq(0).all() and set(receipt.task) == {"tfc"}
    pilot = s2.load_pilot([tmp_path / "runner"], run_id, [ufile], str(data))[0]
    assert set(pilot.tag) == {"M2a-up_m30"} and (pilot.arm == "B4-full").sum() == 1
    cost = s2.cost_table([tmp_path / "runner"], run_id, [ufile]).set_index("kind")
    assert cost.loc["leak", "window_arms"] == 3 * 4 and cost.loc["tfc", "window_arms"] == 1 + 4


@pytest.mark.parametrize("inner,key,arms,expected", [("tnow", "onsets", ["mnar", "m0"], 3 * 2 * 2),
                                                     ("tnow_retro", "onsets", None, 3 * 2),
                                                     ("tfc", "windows", None, 3 * 2 * 6)])
def test_leak_unit_passes(inner, key, arms, expected):
    payload = {"inner_task": inner, key: [[0, 1, 1], [0, 2, 1]]}
    if arms:
        payload["arms"] = arms
    assert s2.unit_passes({"config_id": "leak|x|m|model", "payload": payload}) == expected


def test_h1_e5_secondary_estimand_and_log_additivity(monkeypatch):
    """G2 decision 2 (§19 2026-12-27): E1 stays the primary estimand; E5 = exp(mean log(x/y)) - 1 rides beside it, its
    logs add up across the decomposition, and E1's numbers do not change when E5 is added."""
    monkeypatch.setattr(agg, "B_BOOT", 50)
    rng = np.random.default_rng(0)
    rows = []
    for e in range(6):
        for o in range(0, 400, 20):
            a = rng.uniform(1, 5)
            for arm, f in (("B4-full", 1.0), ("B0-m0", 1.1), ("B0-m0b", 1.15), ("B0-mnar", 1.3)):
                rows.append({"dataset": "d09_weather", "tag": "M2a-up_b1_m30", "model": "m", "task": "tfc",
                             "entity": e, "origin": o, "mask": "M2a-up_b1_m30_s0.parquet", "arm": arm,
                             "pl_0.50": a * f * rng.uniform(0.9, 1.1)})
    fc = pd.DataFrame(rows)
    monkeypatch.setattr(agg, "mask_info", lambda m: {"tag": "M2a-up_b1_m30", "mechanism": "M2a", "direction": "up",
                                                     "b": 1.0, "m": 0.3})
    h1 = agg.h1_table(fc, [0.5], {"d09_weather": (16, 4)}, lambda ds: None, np.random.default_rng(1)).set_index("term")
    w = fc.pivot_table(index=["entity", "origin"], columns="arm", values="pl_0.50")
    assert h1.loc["placement", "e5_est"] == pytest.approx(np.expm1(np.log(w["B0-mnar"] / w["B0-m0b"]).mean()))
    assert h1.loc["placement", "est"] == pytest.approx((w["B0-mnar"] - w["B0-m0b"]).sum() / w["B4-full"].sum())
    lg = np.log1p(h1["e5_est"])
    assert lg["total"] == pytest.approx(lg["amount"] + lg["structure"] + lg["placement"])
    assert 0 < h1.loc["placement", "top1_share"] < 1
