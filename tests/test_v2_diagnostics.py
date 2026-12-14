"""R018 mask eligibility and sample identity on synthetic fixtures only."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import mask_diagnostics as diag
from build_units import entity_filter, gap_onsets, per_ds
from make_masks import blocks, duration_pool, mask_id
from make_v2_configs import TIER_B, TIER_R, blocks_for, config


def _cfg(ds):
    return config(ds, "", [b for group in blocks_for(ds).values() for b in group])


def test_all_duration_arms_distinct():
    for ds in TIER_R + TIER_B:
        cfg = _cfg(ds)
        assert cfg["units_dir"] == "units/v2"
        conditions = [mech for b in blocks(cfg) for mech in b["mechanisms"]]
        for name in ("M0b", "M0c", "M2b", "M2c", "M3"):
            variants = [mech for mech in conditions if mech["name"] == name]
            assert {6, 24, 96} <= {mech.get("mean_dur", 24) for mech in variants}
            assert any(mech.get("dur") == "empirical" for mech in variants) == ("dur_span" in cfg)
        ids = [mask_id(mech, m, seed) for b in blocks(cfg) for mech in b["mechanisms"]
               for m in b["rates"] for seed in b["seeds"]]
        assert len(ids) == len(set(ids))


def test_d6_duration_pool_excludes_test_and_validation_patients(tmp_path):
    ds = "d06_sepsis"
    cfg = dict(_cfg(ds), data_dir=str(tmp_path))
    (tmp_path / f"{ds}.json").write_text(json.dumps({"entities": ["test/1", "calibration/2", "val/3"]}))
    ys = [np.r_[1, np.full(k, np.nan), 1] for k in (5, 2, 8)]
    pool, rule = duration_pool(cfg, ds, ys)
    assert pool.tolist() == [2] and rule["dur_entities"] == 1
    del cfg["dur_entity_prefix"]
    with pytest.raises(ValueError, match="calibration"):
        duration_pool(cfg, ds, ys)


def test_d8_keeps_two_physical_day_views(tmp_path):
    cfg = _cfg("d08_ett")
    p = tmp_path / "data.json"
    p.write_text(json.dumps({"entities": ["ETTh1/OT", "ETTm1/OT"]}))
    views = cfg["diagnostic_views"]["d08_ett"]
    assert [(entity_filter(cfg, v, p), per_ds(cfg["H"], v), per_ds(cfg["stride"], v)) for v in views] == [
        ([0], 24, 24), ([1], 96, 96)]


@pytest.mark.parametrize("cap", [3, 1000])
def test_gap_stats_match_actual_sample_and_exclude_native_nans(cap):
    rng = np.random.default_rng(11)
    ys = [rng.normal(size=110) for _ in range(4)]
    for y in ys:
        y[43:47] = np.nan
    recs = [(rng.random(y.size) < 0.4) & np.isfinite(y) for y in ys]
    L, split, seed, ents = 4, [0.4, 0.9], (19, "example"), [0, 2]
    r = diag._gap_stats(recs, ys, L, split, cap, seed, ents, 42)
    expected = gap_onsets(recs, ys, L, split, cap, seed, entities=ents, ctx_lo=42)
    counts = [recs[e][s - L:s].sum() for e, s, _ in expected]
    assert r["sampled_gaps"] == len(expected)
    assert r["tnow_empty_share"] == np.mean(np.asarray(counts) == 0)
    assert r["tnow_recorded_mean"] == np.mean(counts)
    assert r["scored_eligible"] == 2 * (99 - 44 - 3)
    assert r["scored_m"] == pytest.approx(1 - sum(recs[e][44:99].sum() for e in ents) / r["scored_eligible"])


@pytest.mark.parametrize("name,expected_exit", [("M0c-chain", False), ("M0c", True)])
def test_stress_only_rate_failure_is_reported(tmp_path, monkeypatch, name, expected_exit):
    p, out = tmp_path / "mask.yaml", tmp_path / "diag.csv"
    p.write_text(yaml.safe_dump({"datasets": ["x"], "mechanisms": [{"name": name}], "rates": [0.3], "seeds": [1]}))
    monkeypatch.setattr(sys, "argv", ["diag", "--config", str(p), "--out", str(out)])
    monkeypatch.setattr(diag, "diagnose", lambda *args: dict(mask_id="test", mechanism=name, l17_pass=False,
                        l21_mismatch=None, stress_test=True, empty_context_share=0.6, hidden_high_share=0.5,
                        hidden_low_share=0.5, realised_m=0.31))
    if expected_exit:
        with pytest.raises(SystemExit):
            diag.main()
    else:
        diag.main()
    assert "False" in out.read_text()


def test_rebuild_comparison_required(tmp_path):
    from make_masks import check_rebuild
    import json
    for v in ("v1", "v2"):
        (tmp_path / v).mkdir()
        (tmp_path / v / "dx.json").write_text("{}")
    p = tmp_path / "v2" / "dx.parquet"
    with pytest.raises(ValueError, match="Q23"):
        check_rebuild(p)
    for match in (True, False):
        p.with_suffix(".json").write_text(json.dumps({"reference_comparison":
            {"values_equal": True, "spec_equal": match}}))
        if match:
            check_rebuild(p)
        else:
            with pytest.raises(ValueError, match="Q23"):
                check_rebuild(p)
