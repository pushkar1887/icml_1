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


def strata(tmp_path, ds, origins, H=4, entities=(0,)):
    w = pd.DataFrame([(e, o) for e in entities for o in origins], columns=["entity", "origin"])
    return agg.tail_strata(ds, str(tmp_path), w, H)


def test_tail_stratum_is_a_property_of_the_window(tmp_path):
    rng = np.random.default_rng(0)
    y = rng.normal(size=2000).astype(np.float32).astype(float)
    y[1500:1504] = 10.
    y[1600:1604] = [-10., 10., 0., 0.]
    agg.io.save_series([y], tmp_path / "d09_weather.parquet",
                       {"entities": ["T"], "split_index": {"calibration": [0, 1000]}})
    w = y[:1000].reshape(250, 4)
    hi, lo = agg.tail_thresholds(str(tmp_path), "d09_weather", 4)[0]
    assert hi == pytest.approx(np.nanpercentile(w.max(axis=1), 95))
    assert lo == pytest.approx(np.nanpercentile(w.min(axis=1), 5))
    few = strata(tmp_path, "d09_weather", range(1000, 1520, 4))
    more = strata(tmp_path, "d09_weather", range(1000, 1999 - 4, 2))
    assert more.loc[few.index].equals(few)
    assert more.loc[(0, 1500)] == "upper" and more.loc[(0, 1600)] == "both"
    assert (few == "upper").sum() != int(np.ceil(0.05 * len(few)))  # not the rank rule


def test_tail_windows_need_half_their_points_and_twenty_windows(tmp_path, capsys):
    y = np.zeros(400)
    y[:80:4] = 100.           # 20 windows with one finite point (100): all dropped
    y[1:80:4] = y[2:80:4] = y[3:80:4] = np.nan
    y[80:] = np.tile(np.arange(4.), 80)
    short = np.full(400, 50.)
    short[40:] = np.nan       # 10 usable windows: pooled thresholds
    agg.io.save_series([y, short], tmp_path / "d09_weather.parquet",
                       {"entities": ["a", "b"], "split_index": {"calibration": [0, 400]}})
    own, pooled = agg.tail_thresholds(str(tmp_path), "d09_weather", 4)
    assert own == (3., 0.)
    assert pooled == (50., 0.)
    assert "dataset-level tail thresholds" in capsys.readouterr().err


def test_tail_spans_grouped_cgm_and_skab(tmp_path):
    base = np.tile(np.arange(4.), 50)
    for ds, names, meta in (
            ("d08_ett", ["ETTh1/OT", "ETTm1/OT"],
             {"split_index": {"ETTh1": {"calibration": [0, 100]}, "ETTm1": {"calibration": [100, 200]}}}),
            ("d07_cgm", ["test/S1", "calibration/S2"], {"split_index": {}}),
            ("d12_skab", ["anomaly-free/P", "anomaly-free/Q", "valve1/0/Q", "valve1/0/P"], {})):
        ys = [base * (i + 1) for i in range(len(names))]
        ys[0] = np.r_[base[:140], base[140:] * 1000]  # beyond d07's first 70%
        agg.io.save_series(ys, tmp_path / f"{ds}.parquet", {"entities": names, **meta})
    d = str(tmp_path)
    assert agg.tail_thresholds(d, "d08_ett@ETTh1", 4) == [(3., 0.), (6., 0.)]
    assert agg.tail_thresholds(d, "d07_cgm", 4) == [(3., 0.), (6., 0.)]
    skab = agg.tail_thresholds(d, "d12_skab", 4)
    assert skab[2] == skab[1] == (6., 0.)  # valve1/0/Q from anomaly-free/Q
    assert skab[3] == skab[0]


def test_tail_sepsis_uses_calibration_patients_for_everyone(tmp_path, capsys):
    cal = [np.tile(np.arange(4.), 30), np.tile(np.arange(4.) + 10, 30)]
    test = [np.tile([-1., 0., 0., 50.], 30)]
    names = ["calibration/a", "calibration/b", "test/c"]
    agg.io.save_series(cal + test, tmp_path / "d06_sepsis.parquet",
                       {"entities": names, "entity_split": {"calibration": names[:2], "test": names[2:]}})
    thr = agg.tail_thresholds(str(tmp_path), "d06_sepsis", 4)
    assert thr == [(13., 0.)] * 3
    out = strata(tmp_path, "d06_sepsis", [0, 4], entities=(2,))
    assert out.tolist() == ["both", "both"]
    assert capsys.readouterr().err == ""


def test_tail_holdout_takes_parent_thresholds_and_unknown_layout_ranks(tmp_path, capsys):
    low, high = np.tile(np.arange(4.), 30), np.tile(np.arange(4.) * 100, 30)
    agg.io.save_series([low], tmp_path / "d02_aqs.parquet", {"entities": ["s"], "split_index": {"calibration": [0, 120]}})
    agg.io.save_series([high], tmp_path / "d02_aqs_holdout.parquet",
                       {"entities": ["s"], "split_index": {"calibration": [0, 120]}})
    assert agg.tail_thresholds(str(tmp_path), "d02_aqs_holdout", 4) == [(3., 0.)]
    agg.io.save_series([np.arange(400.)], tmp_path / "d99_new.parquet", {"entities": ["s"]})
    capsys.readouterr()
    out = strata(tmp_path, "d99_new", range(0, 400, 4))
    assert (out == "upper").sum() == 5 and (out == "lower").sum() == 5
    assert "d99_new: no calibration period" in capsys.readouterr().err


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
