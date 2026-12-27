import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


spec = importlib.util.spec_from_file_location("aggregate_v2", Path(__file__).resolve().parents[1] / "scripts" / "aggregate_v2.py")
agg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agg)


def make_mask(tmp, name, **meta):
    mask = tmp / (name + ".parquet")
    mask.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
    return str(mask)


def test_outage_comparator_matches_direction_independent_schedule(tmp_path):
    options = {"m": 0.3, "dur": "empirical", "mean_dur": 24, "calib": "prosp"}
    m0 = make_mask(tmp_path, "M0_m30_s0", mechanism="M0", m=0.3)
    m0b = make_mask(tmp_path, "M0b_empirical_prosp_m30_s0", mechanism="M0b", **options)
    wrong = make_mask(tmp_path, "M0b_m30_s0", mechanism="M0b", m=0.3)
    info = {i["tag"]: i for i in map(agg.mask_info, (m0, m0b, wrong))}
    for stem, name, direction in (("M2b-down", "M2b", "down"), ("M2b-two-sided", "M2b", "two-sided"),
                                  ("M0c-chain", "M0c-chain", None)):
        mask = make_mask(tmp_path, stem + "_m30_s0", mechanism=name, direction=direction, **options)
        test = agg.mask_info(mask)
        assert test["mechanism"] == name
        assert test["direction"] == (direction or "")
        assert agg.comparators(test, info) == {"M0": "M0_m30", "M0b": "M0b_empirical_prosp_m30"}


def test_dataset_and_arm_specific_common_targets():
    rows = []
    for dataset in ("x", "y"):
        for model in ("a", "b"):
            for origin in (3, 4):
                rows.append({"dataset": dataset, "model": model, "origin": origin, "entity": 0,
                             "mask": "M2a-up", "task": "tfc", "arm": "B0-mnar",
                             "pl_0.50": np.nan if (dataset, model, origin) == ("x", "a", 3) else 1.})
    result = agg.common_predictions(pd.DataFrame(rows), "tfc")
    assert len(result) == 6
    assert not ((result.dataset == "x") & (result.origin == 3)).any()
    assert ((result.dataset == "y") & (result.origin == 3)).sum() == 2


def test_h1_components_sum_on_shared_windows(tmp_path, monkeypatch):
    monkeypatch.setattr(agg, "B_BOOT", 60)
    mask = make_mask(tmp_path, "M2a-up_m30_s0", mechanism="M2a", m=0.3)
    rows = []
    for entity in (0, 1):
        for arm, loss in zip(("A", "B", "C", "D", "Cp"), (1., 2., 3., 5., 2.5)):
            rows.append({"dataset": "d06_sepsis", "tag": "M2a-up_m30", "model": "test", "task": "tfc",
                         "entity": entity, "origin": 25, "mask": mask, "arm": agg.H1_ARMS[arm],
                         "pl_0.50": np.nan if entity == 1 and arm == "C" else (loss + entity),
                         "sum_abs_y": 2.})
    result = agg.h1_table(pd.DataFrame(rows), [0.5], {"d06_sepsis": (10, 5)}, lambda ds: None, np.random.default_rng(1))
    est = result.set_index("term").est
    assert est["total"] == pytest.approx(est["amount"] + est["structure"] + est["placement"])
    assert est["placement"] == pytest.approx(2.)
    assert result.n_windows.eq(1).all()


def test_h3_requires_distinct_shared_time_events(tmp_path, monkeypatch):
    ds = "d09_weather"
    mask = make_mask(tmp_path, "M2a-up_m30_s0", mechanism="M2a", m=0.3)
    # 30 channels and two origins of one physical event give 60 rows.
    rows = [{"dataset": ds, "tag": "M2a-up_m30", "model": "test", "task": "tfc", "entity": e,
             "origin": t, "mask": mask, "arm": arm, "pl_0.90": loss}
            for e in range(30) for t in (10, 11, 100) for arm, loss in (("B0-mnar", 2.), ("B0-m0", 1.))]

    def synthetic_strata(ds, data_dir, windows, horizon, L=None):
        w = windows[["entity", "origin"]].drop_duplicates()
        return pd.Series(np.where(w.origin < 100, "upper", "ordinary"),
                         index=pd.MultiIndex.from_frame(w), name="stratum")

    monkeypatch.setattr(agg, "tail_strata", synthetic_strata)
    out = agg.h3_table(pd.DataFrame(rows), "", {ds: (5, 4)}, lambda ds: None, np.random.default_rng(1))
    assert out.n_events.item() == 60
    assert out.n_independent_events.item() == 1
    assert not out.events_ge_20.item()
    assert out.p_holm.isna().all()


def test_h3_subgroup_rows_take_the_whole_set_strata(tmp_path, monkeypatch):
    """R024: subgroup rows (added after the eligible universe was taken) found no strata and reported 0 events."""
    ds = "d10_finance"
    mask = make_mask(tmp_path, "M2a-up_m30_s0", mechanism="M2a", m=0.3)
    rows = [{"dataset": d, "tag": "M2a-up_m30", "model": "test", "task": "tfc", "entity": e, "origin": t, "mask": mask,
             "arm": arm, "pl_0.90": loss}
            for d, ents in ((ds, range(4)), (f"{ds}:stock", (2, 3)))
            for e in ents for t in (10, 50, 100) for arm, loss in (("B0-mnar", 2.), ("B0-m0", 1.))]
    seen = []

    def synthetic_strata(name, data_dir, windows, horizon, L=None):
        seen.append(name)
        w = windows[["entity", "origin"]].drop_duplicates()
        return pd.Series(np.where(w.origin == 10, "upper", "ordinary"), index=pd.MultiIndex.from_frame(w), name="stratum")

    monkeypatch.setattr(agg, "tail_strata", synthetic_strata)
    fc = pd.DataFrame(rows)
    out = agg.h3_table(fc, "", {ds: (5, 4), f"{ds}:stock": (5, 4)}, lambda d: None, np.random.default_rng(1),
                       eligible_fc=fc[fc.dataset == ds]).set_index("dataset")
    assert out.loc[ds, "n_events"] == 4 and out.loc[f"{ds}:stock", "n_events"] == 2  # one upper window per entity
    assert seen == [ds]  # strata computed once, on the whole set


def test_tnow_mean_ignores_failed_prediction_and_uses_point_reference(tmp_path, monkeypatch):
    monkeypatch.setattr(agg, "B_BOOT", 60)
    m0 = make_mask(tmp_path, "M0_m30_s0", mechanism="M0", m=0.3, entity_std=[1., 1.])
    up = make_mask(tmp_path, "M2a-up_m30_s0", mechanism="M2a", direction="up", m=0.3, entity_std=[1., 1.])
    rows = []
    for entity in (0, 1):
        for mask, quantiles in ((m0, [0., 0., 0.]), (up, [-2., -1., 0.])):
            rows.append({"dataset": "d06_sepsis", "tag": agg.mask_info(mask)["tag"], "model": "test", "arm": "mnar",
                         "task": "tnow", "entity": entity, "mask": mask, "onset": 10, "step": 0, "t": 10, "y": 0.,
                         "q": quantiles,})
    rows.append({**rows[-1], "onset": 11, "t": 11, "q": [np.nan] * 3})
    pts = agg.tnow_points(pd.DataFrame(rows), [0.1, 0.5, 0.9])
    assert np.isnan(pts.above90.iloc[-1])
    out = agg.h2_table(pts, {"d06_sepsis": (10, 5)}, lambda ds: None, np.random.default_rng(1))
    assert out.loc[out.measure == "delta_z", "est"].item() == pytest.approx(-1.)
    assert out.n_points.eq(2).all()


def test_geometry_comes_from_actual_runner_units(tmp_path):
    path = tmp_path / "units.json"
    path.write_text(json.dumps([{"run_id": "R017", "config_id": "tfc|d08_ett@ETTm1|mask|model",
                                 "payload": {"L": 512, "H": 96, "taus": [0.1, 0.5, 0.9]}}]), encoding="utf-8")
    assert agg.unit_metadata([path], "R017") == ({"d08_ett@ETTm1": (512, 96)}, [0.1, 0.5, 0.9])


def test_h12_pairs_univariate_and_multichannel_tasks(monkeypatch):
    monkeypatch.setattr(agg, "B_BOOT", 60)
    base = {"dataset": "d09_weather", "tag": "M2a-up_m30", "model": "test", "entity": 0, "origin": 15,
            "mask": "M2a-up_m30_s0"}
    rows = [{**base, "task": task, "arm": arm, "pl_0.50": loss}
            for task, arm, loss in (("tfc", "B0-mnar", 6.), ("tfc", "B0-m0", 4.),
                                    ("tfcmc", "B0-mnar+rec", 2.), ("tfcmc", "B0-m0+rec", 3.))]
    rows.append({**base, "origin": 16, "task": "tfc", "arm": "B0-mnar", "pl_0.50": 20.})
    out = agg.h12_table(pd.DataFrame(rows), [0.5], {"d09_weather": (5, 4)}, lambda ds: None, np.random.default_rng(0))
    assert out.loc[out.comparison == "gain_G", "n_windows"].item() == 1
    assert out.loc[out.comparison == "gain_G", "est"].item() == pytest.approx(((6 - 2) - (4 - 3)) / 6)


def test_locf_fallback_matches_exact_target_and_tracks_missing():
    base = {"dataset": "d09_weather", "task": "tnow", "mask": "m", "arm": "mnar",
            "entity": 1, "onset": 15, "step": 0}
    x = pd.DataFrame([{**base, "model": "locf", "q": [1., 2., 3.]},
                      {**base, "model": "test", "q": [np.nan] * 3},
                      {**base, "model": "test", "onset": 16, "q": [np.nan] * 3}])
    out, report = agg.locf_fallback(x, "tnow")
    assert report == {"failed": 2, "replaced": 1}
    assert out.iloc[1].q == [1., 2., 3.]
    assert np.isnan(out.iloc[2].q).all()


def test_h4_target_strata_ignore_repeated_model_rows():
    df = pd.DataFrame({"dataset": "d06_sepsis", "entity": 0, "t": np.arange(21), "y": np.arange(21)})
    result = agg.target_strata(pd.concat([df, df.iloc[[0] * 200]], ignore_index=True))
    assert result.loc[result.t == 0, "target_type"].eq("low").all()
    assert result.loc[result.t == 1, "target_type"].eq("ordinary").all()
    assert result.loc[result.t == 20, "target_type"].eq("high").all()


def test_cli_refuses_primary_effect_for_incomplete_model_cohort(tmp_path, monkeypatch):
    monkeypatch.setattr(agg, "B_BOOT", 60)
    ds, run_id = "d06_sepsis", "R017"
    data_dir = tmp_path / "data_dir"
    agg.io.save_series([np.arange(30.)], data_dir / (ds + ".parquet"), {"entities": ["sample"]})
    mask = make_mask(tmp_path, "M0b_m30_s0", mechanism="M0b", m=0.3)
    root = tmp_path / "runner"
    out = root / run_id / "model-output"
    out.mkdir(parents=True)
    arms = ["B0-mnar", "B0-m0", "B0-m0b", "B4-full"]
    config_id = f"tfc|{ds}|M0b_m30_s0|model"
    predictions = pd.DataFrame([{"config_id": config_id, "model": "model", "mask": mask, "arm": arm,
                                 "entity": 0, "origin": 20, "sum_abs_y": 20., "pl_0.50": loss}
                                for arm, loss in zip(arms, (4., 2., 3., 1.))])
    predictions.to_parquet(out / "part-00000.parquet")
    units = tmp_path / "units.json"
    unit = {"run_id": run_id, "config_id": config_id, "shard_id": 0,
            "payload": {"L": 5, "H": 1, "taus": [0.5], "arms": arms, "mask": mask}}
    dest = tmp_path / "results"
    monkeypatch.setattr(sys, "argv", ["aggregate_v2", "--out-dir", str(root), "--units", str(units), "--run-id", run_id,
                                      "--data-dir", str(data_dir), "--dest", str(dest)])
    units.write_text(json.dumps([unit]), encoding="utf-8")
    agg.main()
    assert pd.read_csv(dest / "cohort.csv").missing_shards.eq(0).all()
    placement = pd.read_csv(dest / "h1.csv").query("term == 'placement'")
    assert placement.est.item() == 1.
    assert placement.placebo.item()
    different = {**unit, "config_id": config_id.replace("|model", "|missing")}
    units.write_text(json.dumps([unit, different]), encoding="utf-8")
    agg.main()
    receipt = pd.read_csv(dest / "cohort.csv")
    assert receipt.query("model == 'missing'").missing_shards.eq(1).all()
    assert not (dest / "h1.csv").read_text().strip()


def test_r14_subgroup_labels():
    """plan.md §9.2 R14: D10 per source, D7 unseen test patients, D2 by native missingness in the context."""
    import importlib.util
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("agg_v2_r14", root / "scripts" / "aggregate_v2.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(root / "src"))
    spec.loader.exec_module(mod)
    assert mod.subgroup_label("d10_finance", "exchange/3", None) == "d10_finance:exchange"
    assert mod.subgroup_label("d10_finance", "stock/Volume", None) == "d10_finance:stock"
    assert mod.subgroup_label("d07_cgm", "test/S11", None) == "d07_cgm:test"
    assert mod.subgroup_label("d07_cgm", "calibration/S01", None) is None
    assert mod.subgroup_label("d02_aqs", "06-037-1103-88101-3", 4) == "d02_aqs:ctx_native"
    assert mod.subgroup_label("d02_aqs", "06-037-1103-88101-3", 0) == "d02_aqs:ctx_clean"
    assert mod.subgroup_label("d11_pemsbay", "400052", 0) is None
    from mnarfm import resample
    assert resample.kind_of("d10_finance:exchange") == resample.kind_of("d10_finance")
