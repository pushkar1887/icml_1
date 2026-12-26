"""S3 unit building and the pattern-matched contrast (plan.md §11 S3, §19 2026-12-05)."""

import sys
from pathlib import Path

import numpy as np
import pytest
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from aggregate import tfc_contrast  # noqa: E402
from build_units import per_ds, split_parts, tfc_arms  # noqa: E402

from mnarfm.windows import sample_windows  # noqa: E402

TAUS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def test_per_ds_default():
    assert per_ds({"a": 1, "default": 2}, "a") == 1
    assert per_ds({"a": 1, "default": 2}, "b") == 2
    assert per_ds([0.8, 1.0], "b") == [0.8, 1.0]


def test_sample_windows_entity_filter_and_all():
    ys = [np.arange(1000.0) for _ in range(4)]
    allw = sample_windows(ys, 100, 10, [0.0, 1.0], 10, None, seed="t")
    some = sample_windows(ys, 100, 10, [0.0, 1.0], 10, None, seed="t", entities=[1, 3])
    assert len(allw) == 4 * 90 and {w.entity for w in some} == {1, 3} and len(some) == 2 * 90


def test_tfc_arms_b4_once_and_drop():
    cfg = {"arms": {"M2a-up": ["B0-mnar", "B0-m0", "B4-full", "B0LI-mnar"]}, "b4_seeds": [0],
           "arms_drop": {"sundial": ["B0LI-mnar"]}}
    assert tfc_arms(cfg, "M2a-up", 0, "tirex") == ["B0-mnar", "B0-m0", "B4-full", "B0LI-mnar"]
    assert tfc_arms(cfg, "M2a-up", 3, "tirex") == ["B0-mnar", "B0-m0", "B0LI-mnar"]
    assert tfc_arms(cfg, "M2a-up", 0, "sundial") == ["B0-mnar", "B0-m0", "B4-full"]
    assert tfc_arms(cfg, "M2b", 0, "tirex") is None


def test_split_parts_complete_and_balanced():
    units = [{"cost": c, "id": i} for i, c in enumerate([6, 6, 4, 4, 1, 1, 1, 1])]
    parts = split_parts(units, 2)
    assert sorted(u["id"] for p in parts for u in p) == list(range(8))
    assert abs(sum(u["cost"] for u in parts[0]) - sum(u["cost"] for u in parts[1])) <= 1


def test_tfc_contrast_recovers_gap():
    rows, rng = [], np.random.default_rng(0)
    for mech, mult in (("M2b", 1.10), ("M0b", 1.0)):
        for s in range(3):
            for e in range(25):
                for o in range(4):
                    base = 1.0 + rng.random()
                    rows.append({"config_id": f"tfc|dx|{mech}_m30_s{s}|mod", "arm": "B0-mnar", "model": "mod",
                                 "mask": f"data/masks/dx/{mech}_m30_s{s}.parquet", "entity": e, "origin": o,
                                 "sum_abs_y": 10.0, **{f"pl_{t:.2f}": base * mult for t in TAUS}})
    out = tfc_contrast(pd.DataFrame(rows), TAUS, np.random.default_rng(1))
    assert list(out.mechanism) == ["M2b_m30_vs_M0b"]
    # independent noise per arm: the gap is 10% in expectation, the CI must cover it
    r = out.iloc[0]
    assert r.H1_lo < 0.10 < r.H1_hi and r.n_seeds == 3 and r.ci == "entity-cluster"


def _runs_along(miss):
    d = np.diff(np.concatenate([[0], miss.astype(np.int8), [0]]))
    return sorted((np.flatnonzero(d == -1) - np.flatnonzero(d == 1)).tolist())


def _hidden_edges(miss_along):
    """(left-edge run length, right-edge run length) along the eligible positions."""
    n = miss_along.size
    l0 = int(np.argmin(miss_along)) if not miss_along.all() else n
    l1 = int(np.argmin(miss_along[::-1])) if not miss_along.all() else n
    return l0, l1


def test_matched_blocks_keep_count_runs_and_edges():
    """L18b: same hidden count, same multiset of run lengths (on eligible positions), same edge runs (the
    ongoing gap at the origin is untouched), deterministic, never hides a raw-NaN point; interior runs move."""
    from mnarfm.windows import matched_blocks_context

    rng = np.random.default_rng(0)
    moved = 0
    for w in range(300):
        n = 512
        elig = rng.random(n) > (0.0 if w % 2 else 0.05)
        miss = np.zeros(n, bool)
        t = int(rng.integers(0, 20))
        while t < n:  # geometric gaps and spells
            ln = int(rng.geometric(1 / [2, 12, 40][w % 3]))
            miss[t : t + ln] = True
            t += ln + int(rng.geometric(1 / [3, 20, 60][w % 3]))
        rec = elig & ~miss
        out = matched_blocks_context(rec, elig, seed="s", window_key=w)
        assert not (out & ~elig).any()
        assert (elig & ~out).sum() == (elig & ~rec).sum()
        pos = np.flatnonzero(elig)
        assert _runs_along((~out)[pos]) == _runs_along((~rec)[pos])
        assert _hidden_edges((~out)[pos]) == _hidden_edges((~rec)[pos])
        assert np.array_equal(out, matched_blocks_context(rec, elig, seed="s", window_key=w))
        moved += not np.array_equal(out, rec)
    assert moved > 250


def test_matched_blocks_placement_is_uniform():
    """One interior run of length 10 among 100 eligible points: its start is uniform on 1..89 (a recorded
    point on each side keeps it interior)."""
    from mnarfm.windows import matched_blocks_context

    elig = np.ones(100, bool)
    rec = elig.copy()
    rec[40:50] = False
    starts = [int(np.flatnonzero(~matched_blocks_context(rec, elig, seed=1, window_key=k))[0]) for k in range(8900)]
    counts = np.bincount(starts, minlength=90)
    assert counts[0] == 0 and counts.size == 90 and counts[1:].min() > 60 and counts[1:].max() < 145  # mean 100


def test_matched_blocks_placebo_under_markov_blocks():
    """Under MCAR blocks with geometric spells (M0b = a two-state Markov chain) the control has the mask's own
    distribution: the hidden share at every position (edges and the origin included) agrees within MC error."""
    from mnarfm.windows import matched_blocks_context

    rng = np.random.default_rng(5)
    n, W = 128, 6000
    p_on, p_off = 1 / 20, 1 / 6  # onset hazard while recording, repair hazard while hidden: m = 0.23
    elig = np.ones(n, bool)
    a = np.zeros((W, n))
    b = np.zeros((W, n))
    for w in range(W):
        miss = np.empty(n, bool)
        state = rng.random() < p_on / (p_on + p_off)  # stationary start
        for t in range(n):
            miss[t] = state
            state = (rng.random() >= p_off) if state else (rng.random() < p_on)
        a[w] = miss
        b[w] = ~matched_blocks_context(~miss, elig, seed="pl", window_key=w)
    prof_a, prof_b = a.mean(0), b.mean(0)
    se = np.sqrt(2 * 0.23 * 0.77 / W) * 2.0  # spells make positions correlated: a generous factor
    assert np.abs(prof_a - prof_b).max() < 4 * se
    assert abs(prof_a[-1] - prof_b[-1]) < 3 * se  # the origin: the edge rule keeps it matched


def test_split_bounds_and_named_split(tmp_path):
    import json

    from build_units import resolve_split

    from mnarfm.windows import split_bounds

    assert split_bounds([0.8, 1.0], 1000) == (800, 1000)
    assert split_bounds({"index": [100, 5000]}, 1000) == (100, 1000)
    meta = tmp_path / "dx.json"
    meta.write_text(json.dumps({"split_index": {"test": [600, 900]}}))
    assert resolve_split({"split": {"dx": "test", "default": [0.8, 1.0]}}, "dx", meta) == {"index": [600, 900]}
    assert resolve_split({"split": {"dx": "test", "default": [0.8, 1.0]}}, "dy", meta) == [0.8, 1.0]


def test_gap_onsets_respect_the_span_start():
    from build_units import gap_onsets

    y = np.arange(1000.0)
    rec = np.ones(1000, bool)
    rec[[650, 700, 950]] = False
    ons = gap_onsets([rec], [y], 100, {"index": [600, 1000]}, 100, seed=0, ctx_lo=0)
    assert [o[1] for o in ons] == [650, 700, 950]
    ons = gap_onsets([rec], [y], 100, {"index": [600, 1000]}, 100, seed=0, ctx_lo=600)
    assert [o[1] for o in ons] == [700, 950]  # 650's context would start before the span


def test_split_parts_keep_file_order():
    units = [{"cost": c, "id": i} for i, c in enumerate([1, 6, 1, 6, 4, 1, 4, 1])]
    for part in split_parts(units, 3):
        ids = [u["id"] for u in part]
        assert ids == sorted(ids)


def test_placement_and_shape_add_up_to_h1():
    from aggregate import _gap_ci, _placement_shape

    rng = np.random.default_rng(0)
    rows = []
    for e in range(30):
        for o in range(10):
            base = 1.0 + rng.random()
            for arm, mult in (("B0-mnar", 1.07 + 0.02 * rng.random()), ("B0-m0b", 1.03), ("B0-m0", 1.0)):
                rows.append({"arm": arm, "entity": e, "origin": o, **{f"pl_{t:.2f}": base * mult for t in TAUS}})
    df = pd.DataFrame(rows)
    h1 = _gap_ci(df, "B0-mnar", "B0-m0", TAUS, 30, np.random.default_rng(1))[0]
    ps = _placement_shape(df, TAUS, 30, np.random.default_rng(1))
    assert abs(ps["placement_rel"] + ps["shape_rel"] - h1) < 1e-12
    assert abs(ps["shape_rel"] - 0.03) < 1e-9 and ps["shape_verdict"] == "gap>0"


def _tiny_setup(tmp_path, monkeypatch):
    """A 3-entity dataset with a named split, two masks via make_masks' code path, run from tmp_path."""
    import json

    import yaml

    from mnarfm import io

    monkeypatch.chdir(tmp_path)
    ys = [np.sin(np.arange(3000.0) / (7 + e)) + 0.1 * e for e in range(3)]
    io.save_series(ys, "data/processed/dx.parquet", {"split_index": {"test": [2000, 3000]}})
    cfg = {"run_id": "RT", "data_dir": "data/processed", "mask_dir": "data/masks", "split": {"dx": "test"},
           "mask_span": {"dx": "test"}, "L": 100, "H": 10, "stride": 10, "n_windows": "all", "tnow_onsets": 40,
           "taus": TAUS, "shard_size": 25, "unit_refs": True, "model_tasks": {"imp": ["tnow"]},
           "blocks": [{"datasets": ["dx"], "mechanisms": [{"name": "M2b"}], "rates": [0.3], "seeds": [0, 1],
                       "arms": {"M2b": ["B0-mnar", "B0-m0", "B0-m0b"]}},
                      {"datasets": ["dx"], "mechanisms": [{"name": "M0"}], "rates": [0.1], "seeds": [0],
                       "models": ["fc"]}]}
    Path("cfg.yaml").write_text(yaml.safe_dump(cfg))
    import make_masks

    monkeypatch.setattr(sys, "argv", ["make_masks.py", "--config", "cfg.yaml"])
    make_masks.main()
    return cfg, json


def test_blocks_refs_and_span_end_to_end(tmp_path, monkeypatch):
    from build_units import build, write_refs

    from mnarfm import io
    from mnarfm.tasks import resolve_items

    cfg, json = _tiny_setup(tmp_path, monkeypatch)
    meta = io.load_mask_meta("data/masks/dx/M2b_m30_s0.parquet")
    assert meta["span"] == [2000, 3000] and abs(np.mean(meta["realised_m"]) - 0.3) < 0.05
    rec = io.load_mask("data/masks/dx/M2b_m30_s0.parquet", io.load_series("data/processed/dx.parquet"))
    assert all(r[:2000].all() for r in rec)  # no mechanism gap outside the span
    refs = {}
    fc = build(cfg, "fc", refs)
    write_refs(cfg, refs)
    tfc = [u for u in fc if u["payload"]["task"] == "tfc"]
    wins = [w for u in tfc if u["config_id"].endswith("M2b_m30_s0|fc") for w in resolve_items(u["payload"]["windows"], "w")]
    assert wins == json.loads(Path("units/RT_windows.json").read_text())["dx"]
    assert all(2000 <= o - 100 and o + 10 <= 3000 for _, o in wins)
    assert tfc[0]["payload"]["arms"] == ["B0-mnar", "B0-m0", "B0-m0b"]
    for u in fc:
        if u["payload"]["task"] == "tnow":
            assert all(s - 100 >= 2000 for _, s, _ in resolve_items(u["payload"]["onsets"], "o"))
    imp = build(cfg, "imp", {})
    assert imp and {u["payload"]["task"] for u in imp} == {"tnow"}
    # a v2 config puts the shared windows/onsets files in its units_dir, and the units point there
    v2 = {**cfg, "units_dir": "units/v2"}
    refs = {}
    fc2 = build(v2, "fc", refs)
    write_refs(v2, refs)
    assert json.loads(Path("units/v2/RT_windows.json").read_text())["dx"] == wins
    assert {u["payload"]["windows"]["ref"] for u in fc2 if u["payload"]["task"] == "tfc"} == {"units/v2/RT_windows.json"}
    assert not any("M0_m10" in u["config_id"] for u in imp)  # block 2 is for model "fc" only


def test_duplicate_mask_across_blocks_is_refused(tmp_path, monkeypatch):
    import pytest
    from build_units import build

    cfg, _ = _tiny_setup(tmp_path, monkeypatch)
    cfg["blocks"].append(dict(cfg["blocks"][0]))
    with pytest.raises(ValueError, match=r"same \(config, shard\)"):
        build(cfg, "fc", {})


def test_tnow_delta_uses_the_m0_of_the_same_rate():
    """T-now Δ compares a mask with M0 at its own rate (R014 has M0 at 5/10/30/50%); M0c gets a Δ (T1 under MAR)."""
    from aggregate import tnow_pooled

    rows = []
    for mech, ez in (("M0_m10", 0.0), ("M0_m30", 1.0), ("M2a-up_m10", -0.5), ("M0c_m10", 0.02)):
        for e in range(25):
            for g in range(4):
                rows.append({"dataset": "dx", "mech": mech, "model": "mod", "mask": f"m/{mech}_s0", "entity": e,
                             "onset": g, "ez": ez + 0.01 * ((e + g) % 3), "above": 0.0})
    out = tnow_pooled(pd.DataFrame(rows), np.random.default_rng(0)).set_index("mechanism")
    assert abs(out.loc["M2a-up_m10", "delta_vs_m0"] + 0.5) < 1e-9  # vs M0_m10, not the pooled M0s
    assert abs(out.loc["M0c_m10", "delta_vs_m0"] - 0.02) < 1e-9
    assert np.isnan(out.loc["M0_m30"].get("delta_vs_m0", np.nan))


def test_skipped_masks_are_neither_made_nor_run(tmp_path, monkeypatch):
    from build_units import build

    cfg, _ = _tiny_setup(tmp_path, monkeypatch)
    cfg["skip_masks"] = {"dx": ["M2b_m30_s1"]}
    units = build(cfg, "fc", {})
    assert units and not any("M2b_m30_s1" in u["config_id"] for u in units)
    assert any("M2b_m30_s0" in u["config_id"] for u in units)


def test_v2_configs_need_explicit_seeds_and_run_id_no_longer_matters(tmp_path, monkeypatch):
    """plan.md §17 Q23: windows, gap subsamples and matched-arm draws depend on explicit seeds, not the run ID."""
    from build_units import build, check_seeds

    from mnarfm.tasks import seed_key

    with pytest.raises(ValueError, match="window_seed"):
        check_seeds({"run_id": "R017", "data_dir": "data/processed/v2"})
    check_seeds({"run_id": "R010", "data_dir": "data/processed/v1"})  # V1 configs may rely on the run ID
    check_seeds({"run_id": "R017", "data_dir": "data/processed/v2", "window_seed": 1, "gap_seed": 2, "unit_seed": 3})

    cfg, json = _tiny_setup(tmp_path, monkeypatch)
    cfg = {**cfg, "n_windows": 20, "tnow_onsets": 5}
    seeds = {"window_seed": 11, "gap_seed": 12, "unit_seed": "v2-main"}

    def drawn(c):
        refs = {}
        units = build(c, "fc", refs)
        return refs, {u["payload"].get("seed_key") for u in units}

    a, ka = drawn({**cfg, **seeds, "run_id": "RA"})
    b, kb = drawn({**cfg, **seeds, "run_id": "RB"})
    assert a == b and ka == kb == {"v2-main"}  # same seeds, different run IDs: identical samples and arm key
    la, _ = drawn({**cfg, "run_id": "RA"})
    lb, _ = drawn({**cfg, "run_id": "RB"})
    assert la["windows"] != lb["windows"] or la["onsets"] != lb["onsets"]  # V1 behaviour: the run ID drew them
    assert seed_key({"run_id": "R1", "payload": {"seed_key": "k"}}) == "k"
    assert seed_key({"run_id": "R1", "payload": {}}) == "R1"


# --- V2 S0 (2026-12-14): panels, MC/MV units, T-now arms, the two-sided track, model kwargs -----------------------
@pytest.fixture
def v2_cfg(tmp_path):
    from mnarfm import io, masks
    from make_masks import mask_id

    rng = np.random.default_rng(0)
    base = np.cumsum(rng.standard_normal(3000))
    ys = [base + rng.standard_normal(3000) * s for s in (0.1, 0.2, 5.0, 0.3)]
    names = ["site/a", "site/b", "other/c", "site/d"]
    data_dir = tmp_path / "data" / "v2"
    io.save_series(ys, data_dir / "dp.parquet", {"name": "dp", "entity_names": names,
                                                  "split_index": {"calibration": [0, 1500], "test": [1500, 3000]}})
    io.save_series(ys, data_dir / "dp_shadow.parquet", {"name": "dp_shadow"})
    mech = {"name": "M2a", "direction": "up"}
    mk = masks.make_masks(ys, "M2a", 0.3, seed=0, direction="up")
    io.save_mask(mk, ys, tmp_path / "masks" / "v2" / "dp" / f"{mask_id(mech, 0.3, 0)}.parquet",
                 {"mechanism": "M2a", "direction": "up", "m": 0.3, "seed": 0})
    return {"run_id": "TV2", "data_dir": str(data_dir), "mask_dir": str(tmp_path / "masks" / "v2"), "shard_size": 50,
            "L": 128, "H": 12, "taus": TAUS, "split": [0.5, 1.0], "stride": 12, "n_windows": 40, "tnow_onsets": 30,
            "window_seed": 1, "gap_seed": 2, "unit_seed": 3, "datasets": ["dp"], "mechanisms": [mech], "rates": [0.3],
            "seeds": [0]}


def test_panel_kinds(v2_cfg):
    from build_units import panel_map
    from mnarfm import io

    ds = Path(v2_cfg["data_dir"]) / "dp.parquet"
    ys = io.load_series(ds)
    grp = panel_map({**v2_cfg, "panels": {"dp": {"kind": "group"}}}, "dp", ys, ds.with_suffix(".json"))
    assert grp["of"]["0"] == [1, 3] and grp["of"]["2"] == []  # "other/c" has no partner
    near = panel_map({**v2_cfg, "panels": {"dp": {"kind": "nearest", "k": 2}}}, "dp", ys, ds.with_suffix(".json"))
    assert near["of"]["0"] == [1, 3]  # the noisy channel 2 is the least correlated
    sh = panel_map({**v2_cfg, "panels": {"dp": {"kind": "shadow", "file": "dp_shadow"}}}, "dp", ys, ds.with_suffix(".json"))
    assert sh["file"].endswith("dp_shadow.parquet") and sh["of"]["3"] == [3]


def test_mc_mv_tnow_and_retro_units(v2_cfg):
    from build_units import build

    cfg = {**v2_cfg, "panels": {"dp": {"kind": "group"}}, "cov_shift": {"default": 256},
           "model_tasks": {"ts-icl": ["tfc", "tnow", "tnow_retro"]},
           "model_kwargs": {"ts-icl": {"season": {"dp": 24, "default": 1}}},
           "blocks": [{"arms": {"M2a-up": ["B0-mnar", "B0-mnar+rec", "B0-offedge"]},
                       "tnow_arms": {"M2a-up": ["full", "m0", "mnar", "mnar+m4b"]}, "tasks": ["tfc", "tnow", "tnow_retro"]},
                      {"mode": "MV", "tasks": ["tfc"], "arms": {"M2a-up": ["MV-mnar", "MV-mnar-ci"]}}]}
    units = build(cfg, "ts-icl")
    kinds = {u["config_id"].split("|")[0] for u in units}
    assert kinds == {"tfc", "tfcmc", "tfcmv", "tnow", "tnowmc", "tnowretro"}
    tfc = [u for u in units if u["config_id"].startswith("tfc|")]
    assert {a for u in tfc for a in u["payload"]["arms"]} == {"B0-mnar", "B0-offedge"}
    assert 2 in {e for u in tfc for e, _ in u["payload"]["windows"]}  # U arms keep every target
    mc = [u for u in units if u["config_id"].startswith("tfcmc|")]
    assert all(u["payload"]["arms"] == ["B0-mnar+rec"] for u in mc)
    assert {e for u in mc for e, _ in u["payload"]["windows"]} <= {0, 1, 3}  # entity 2 has no partner channel
    assert mc[0]["payload"]["covariates"]["shift"] == 256
    assert tfc[0]["payload"]["model_kwargs"] == {"season": 24}
    mv = [u for u in units if u["config_id"].startswith("tfcmv|")][0]["payload"]
    assert mv["mode"] == "MV" and mv["arms"] == ["MV-mnar", "MV-mnar-ci"] and "panel" in mv
    tnow = [u for u in units if u["config_id"].startswith("tnow|")][0]["payload"]
    assert tnow["arms"] == ["full", "m0", "mnar"] and "covariates" not in tnow
    tmc = [u for u in units if u["config_id"].startswith("tnowmc|")][0]["payload"]
    assert tmc["arms"] == ["mnar+m4b"] and "covariates" in tmc
    retro = [u for u in units if u["config_id"].startswith("tnowretro|")][0]["payload"]
    assert retro["task"] == "tnow_retro" and retro["retro_after"] == 12
    # a model without tnow_retro in model_tasks gets no two-sided units
    assert not [u for u in build(cfg, "tirex") if "retro" in u["config_id"]]


def test_mc_arms_without_panels_are_refused(v2_cfg):
    from build_units import build

    cfg = {**v2_cfg, "arms": {"M2a-up": ["B0-mnar+rec"]}}
    with pytest.raises(ValueError, match="panels"):
        build(cfg, "chronos2")


def test_dataset_views_share_file_and_masks(v2_cfg):
    """R14: a view <file>@<group> has its own geometry over the file's entities named <group>/..., same masks."""
    from build_units import base_of, build, per_ds

    assert base_of("d08_ett@ETTm1") == "d08_ett" and per_ds({"d08_ett@ETTm1": 96, "d08_ett": 24}, "d08_ett@ETTm1") == 96
    assert per_ds({"d08_ett": 24, "default": 1}, "d08_ett@ETTh1") == 24
    cfg = {**v2_cfg, "datasets": ["dp@site"], "H": {"dp@site": 6, "default": 12}}
    units = [u for u in build(cfg, "chronos2") if u["config_id"].startswith("tfc|")]
    assert units and all(u["payload"]["H"] == 6 for u in units)
    assert all(u["payload"]["mask"].replace("\\\\", "/").split("/")[-2] == "dp" for u in units)
    assert {e for u in units for e, _ in u["payload"]["windows"]} <= {0, 1, 3}  # site/a, site/b, site/d
    assert all(u["config_id"].split("|")[1] == "dp@site" for u in units)


def test_views_on_one_mask_keep_their_own_onsets_in_shared_refs(v2_cfg):
    """R024: with unit_refs, d08_ett@ETTh1 and @ETTm1 stored their onsets under the same mask path, so ETTm1's list
    replaced ETTh1's and every ETTh1 T-now unit forecast ETTm1 gaps. Each view's T-now / retro units must resolve to
    onsets of its own entities only."""
    from build_units import build

    cfg = {**v2_cfg, "datasets": ["dp@site", "dp@other"], "unit_refs": True,
           "blocks": [{"tasks": ["tfc", "tnow", "tnow_retro"]}],  # as S2_pilot.yaml: tasks live in the blocks
           "model_tasks": {"chronos2": ["tfc", "tnow", "tnow_retro"]}}
    refs = {}
    units = build(cfg, "chronos2", refs)
    group = {"dp@site": {0, 1, 3}, "dp@other": {2}}
    for kind in ("tnow", "tnowretro"):
        for view, allowed in group.items():
            us = [u for u in units if u["config_id"].startswith(f"{kind}|{view}|")]
            assert us, (kind, view)
            spec = [u["payload"]["onsets"] for u in us]
            ents = {e for s in spec for e, _, _ in refs["onsets"][s["key"]][s["lo"] : s["hi"]]}
            assert ents and ents <= allowed, (kind, view, ents)
    tfc = {v: {e for u in units if u["config_id"].startswith(f"tfc|{v}|")
               for e, _ in refs["windows"][u["payload"]["windows"]["key"]]} for v in group}
    assert all(tfc[v] <= group[v] for v in group)


def test_a_different_list_under_one_ref_key_is_refused():
    from build_units import _put_ref

    refs = {}
    _put_ref(refs, "onsets", "m.parquet", [[0, 5, 2]])
    _put_ref(refs, "onsets", "m.parquet", [[0, 5, 2]])  # the same mask again in another block: fine
    with pytest.raises(ValueError, match="one key"):
        _put_ref(refs, "onsets", "m.parquet", [[7, 5, 2]])


def test_b4_shared_runs_once_per_window_and_leaves_every_mask_unit(v2_cfg):
    """G2 decision 8 (2026-12-26): with ``b4_shared`` the plain B4-full arm leaves the per-mask T-fc units and runs once
    per window in ``tfc|<ds>|B4shared|<model>`` units over the same windows; MC arms with a full context stay per mask."""
    from build_units import build, tfc_arms
    from mnarfm import io, masks
    from make_masks import mask_id

    ys = io.load_series(Path(v2_cfg["data_dir"]) / "dp.parquet")
    for mech in ({"name": "M0"}, {"name": "M0b"}):  # the placeholder mask (M0) and a second tag
        mk = masks.make_masks(ys, mech["name"], 0.3, seed=0)
        io.save_mask(mk, ys, Path(v2_cfg["mask_dir"]) / "dp" / f"{mask_id(mech, 0.3, 0)}.parquet",
                     {"mechanism": mech["name"], "m": 0.3, "seed": 0})
    core = ["B4-full", "B0-m0", "B0-m0b", "B0-mnar"]
    cfg = {**v2_cfg, "b4_shared": True, "panels": {"dp": {"kind": "group"}},
           "blocks": [{"mechanisms": [{"name": "M2a", "direction": "up"}, {"name": "M0b"}], "tasks": ["tfc"],
                       "arms": {"M2a-up": core + ["B4-full+rec", "B0-mnar+rec"], "M0b": core}}]}
    units = build(cfg, "chronos2")
    shared = [u for u in units if u["config_id"] == "tfc|dp|B4shared|chronos2"]
    per_mask = [u for u in units if u["config_id"].startswith("tfc|") and "B4shared" not in u["config_id"]]
    assert shared and all(u["payload"]["arms"] == ["B4-full"] for u in shared)
    assert all(u["payload"]["mask"].endswith("M0_m30_s0.parquet") for u in shared)
    assert all("B4-full" not in u["payload"]["arms"] for u in per_mask)
    win = lambda us: sorted(tuple(w) for u in us for w in u["payload"]["windows"])  # noqa: E731
    assert win(shared) == win([u for u in per_mask if "M0b" in u["config_id"]])  # one pass per window, same windows
    mc = [u for u in units if u["config_id"].startswith("tfcmc|")]
    assert all("B4-full+rec" in u["payload"]["arms"] for u in mc)  # MC full-context arms are not shared
    assert tfc_arms({"b4_shared": True}, "M2a-up", 0, "tirex") == ["B0-mnar", "B0-m0", "B0LI-mnar", "B0LI-m0", "OS-mnar"]
    assert not [u for u in build({**cfg, "b4_shared": False}, "chronos2") if "B4shared" in u["config_id"]]
