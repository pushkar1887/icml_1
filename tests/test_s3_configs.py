"""S3 grid (scripts/make_s3_configs.py, R031_S3 / R031t_S3), its scheduler specs, the Kaggle parts
(scripts/s3_kaggle_parts.py) and the two build_units additions S3 needs (a block's own n_windows, per-dataset refs).
Plan.md §11 S3 row, §19 G2 decisions (2 revised, 2b, 7, 8, 10a, 11, 12, 13)."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import make_s2_configs as s2  # noqa: E402
import make_s3_configs as s3  # noqa: E402
import s3_kaggle_parts as kp  # noqa: E402

TAUS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


@pytest.fixture(scope="module")
def cfg():
    return s3.config()


@pytest.fixture(scope="module")
def cfg_t():
    return s3.config_tabpfn()


@pytest.fixture(scope="module")
def ex():
    return s3.load_executors()


@pytest.fixture(scope="module")
def ids(cfg, cfg_t):
    """Every config_id the two configs imply, per model (build_units' own logic, data loaders patched; L22 included).
    Shard counts do not change ids, so the sets are built small."""
    caps = {d: 300 for d in s3.SETS + s3.HOLDOUTS}
    out = {}
    for c in (cfg, cfg_t):
        for m, us in s3.dry_units(c, caps=caps, onsets=lambda ds, mid: 250).items():
            if not m.startswith("_"):
                out.setdefault(c["run_id"], {})[m] = sorted({u["config_id"] for u in us})
    return out


# --- the configs --------------------------------------------------------------------------------------------------------
def test_committed_files_are_the_generators_output(cfg, cfg_t, ex):
    for path, c in ((s3.OUT, cfg), (s3.OUT_TABPFN, cfg_t)):
        assert yaml.safe_load(path.read_text(encoding="utf-8")) == yaml.safe_load(s3.dump(c)), path
    for seed in s3.MASK_SEEDS:
        p = s3.SCHED / f"S3_seed{seed}.yaml"
        assert yaml.safe_load(p.read_text(encoding="utf-8")) == yaml.safe_load(s3.dump(s3.spec(cfg, ex, seed))), p


def test_every_named_mask_is_in_the_frozen_bank(cfg, cfg_t):
    for c in (cfg, cfg_t):
        n, missing = s3.missing_masks(c)
        assert n > 300 and missing == [], missing[:5]


def test_g2_decisions_are_encoded(cfg):
    blocks = {b["name"]: b for b in cfg["blocks"]}
    # decision 12: mask seeds 0-2 on every block; M1 is deterministic and exists at seed 0 only
    for b in cfg["blocks"]:
        only_m1 = all(m["name"] == "M1" for m in b["mechanisms"])
        assert b["seeds"] == ([0] if only_m1 else [0, 1, 2]), b["name"]
    assert cfg["window_seed"] == cfg["gap_seed"] == cfg["unit_seed"] == "V2"
    # decisions 2 revised and 2b: 5,000 windows or the cap, D8 every window, D1 10,000 on the primary block only
    assert cfg["n_windows"] == {"default": 5000, "d08_ett@ETTh1": "all", "d08_ett@ETTm1": "all"}
    prim = cfg["blocks"][0]
    assert prim["key"] == "primary" and prim["n_windows"] == {"d01_camelsh": 10000}
    assert [b["name"] for b in cfg["blocks"] if b.get("n_windows")] == [prim["name"]]
    # decision 12: H2 onsets 5,000 pooled over the 3 seeds
    assert cfg["tnow_onsets"] == {"default": 1667} and 1667 * 3 >= 5000 > 1666 * 3
    assert cfg["b4_shared"] is True  # decision 8
    # all 12 sets, D8 as both views; H13 on the six holdout / fresh files (decision 10a: no D11 fresh period)
    assert prim["datasets"] == s2.R027_SETS and len({s2.base_name(d) for d in prim["datasets"]}) == 12
    hold = blocks["H13 holdout / fresh files"]
    assert hold["datasets"] == s2.R027_HOLDOUTS and not any(d.startswith("d11") for d in hold["datasets"])
    assert hold["rates"] == [0.3] and len(hold["mechanisms"]) == 9 and hold["tasks"] == ["tfc", "tnow"]
    assert set(hold["arms"]["M2a-up_b1"]) == {"B4-full", "B0-m0", "B0-m0b", "B0-mnar"}  # A, B, C, D
    # the pilot's primary block at S3 scale
    tag = s2.tag
    assert prim["mechanisms"] == s2.PRIMARY and prim["rates"] == [0.3]
    assert prim["arms"][tag(s2.m2a("up", 1.0))] == s2.CORE + s2.LI + s2.OS
    assert prim["arms"][tag(s2.m2b("two-sided", 1.0))] == s2.CORE + s2.LI and prim["arms"]["M0b"] == s2.CORE
    assert prim["tnow_arms"][tag(s2.m2b("up", 1.0))] == s2.H4D and "tnow_retro" in prim["tasks"]
    assert cfg["model_tasks"] == {"ts-icl": ["tnow", "tnow_retro"], "linear-interp": ["tnow_retro"]}
    # H2c (§2.4): T-now at m in {10, 30}%, b in {0, 0.5, 1, 1.5, 3, inf}, four directions
    tnow_tags = {(s2.tag(m), r) for b in cfg["blocks"] if "tnow" in b["tasks"] and b["datasets"] == s2.R027_SETS
                 for m in b["mechanisms"] for r in b["rates"]}
    for r in (0.3, 0.1):
        for d in s2.DIRS + ["balanced"]:
            for bb in (0.0, 0.5, 1.0, 1.5, 3.0, s3.INF):
                assert (tag(s2.m2a(d, bb)), r) in tnow_tags, (d, bb, r)
    # MC / MV models (§2.3; decision 7: Moirai 2.0 is a channel-independent reference)
    mc, mv = blocks["P5 MC"], blocks["P6 MV"]
    assert set(mc["models"]) == {"chronos2", "t0", "ts-icl"} and mc["datasets"] == [d for d in s2.R027_SETS if d in s2.PANELS]
    assert set(mv["models"]) == {"chronos2", "t0", "tirex", "sundial", "moirai2"} and mv["mode"] == "MV"
    assert cfg["arms_drop"] == {"sundial": ["B0LI-mnar", "B0LI-m0", "B0LI-m0b"]}
    # seasonal naive: D3 the lunar day, D12 season = H (no cycle)
    season = cfg["model_kwargs"]["seasonal-naive"]["season"]
    assert season["d03_coops"] == season["d03_coops_holdout"] == 25 and season["d12_skab"] == cfg["H"]["d12_skab"] == 60
    assert "last-window" in s3.OUT.read_text(encoding="utf-8") and "lunar day" in s3.OUT.read_text(encoding="utf-8")


def test_tfc_dose_response_covers_every_strength_once(cfg):
    """The exploratory T-fc b sweep (S3 row; §2.3 strengths; H2c note; §12.3): M2a up / down / polar, m in {10, 30}%,
    b in {0, 0.5, 1, 1.5, 3, inf}, each (direction, b, m) run with T-fc arms by exactly one block, at 3 mask seeds, on all
    13 views, for every T-fc model; the new block has the anchors' arms and runs last."""
    tfc_blocks = {}
    for b in cfg["blocks"]:
        if "tfc" in b["tasks"] and b.get("mode") != "MV" and b["datasets"] == s2.R027_SETS and b["key"] != "mc":
            for m in b["mechanisms"]:
                for r in b["rates"]:
                    tfc_blocks.setdefault((s2.tag(m), r), []).append(b["key"])
    for r in (0.3, 0.1):
        for d in s2.DIRS:
            for bb in (0.0, 0.5, 1.0, 1.5, 3.0, s3.INF):
                k = (s2.tag(s2.m2a(d, bb)), r)
                assert len(tfc_blocks.get(k, [])) == 1, (k, tfc_blocks.get(k))
    sweep = [b for b in cfg["blocks"] if b["key"] == "tfcsweep"]
    assert [b["rates"] for b in sweep] == [[0.3], [0.1]] and all(b["tasks"] == ["tfc"] for b in sweep)
    got = {(m["direction"], str(m["b"]), b["rates"][0]) for b in sweep for m in b["mechanisms"]}
    want = {(d, str(bb), r) for d in s2.DIRS for r, bs in ((0.3, (0.0, 0.5, 3.0, s3.INF)), (0.1, (0.0, 0.5, 1.5, 3.0, s3.INF)))
            for bb in bs}
    assert got == want
    for b in sweep:
        assert b["seeds"] == [0, 1, 2] and b["datasets"] == s2.R027_SETS and set(b["models"]) == set(s3.TFC_MODELS)
        assert all(a == ["B4-full", "B0-m0", "B0-mnar"] == s2.ANCHOR_ARMS["M2a-up"] for a in b["arms"].values())
        assert set(b["arms"]) == {s2.tag(m) for m in b["mechanisms"]}
    assert s3.BLOCK_ORDER[-1] == "tfcsweep" and cfg["blocks"][-1]["key"] == "tfcsweep"


def test_tabpfn_config_is_decision_13(cfg_t):
    assert cfg_t["run_id"] == "R031t_S3" and cfg_t["tnow_onsets"] == {"default": 500}
    (b,) = cfg_t["blocks"]
    assert b["models"] == ["tabpfn-ts"] and b["datasets"] == s2.R027_SETS and b["rates"] == [0.3]
    assert b["seeds"] == [0, 1, 2] and b["tasks"] == ["tnow", "tnow_retro"] and b["mechanisms"] == s2.PRIMARY
    assert "tnow_arms" not in b and "arms" not in b  # T-now's default arm is "mnar" (tasks.tnow_task)
    assert cfg_t["model_tasks"] == {"tabpfn-ts": ["tnow", "tnow_retro"]} and "panels" not in cfg_t


def test_executors_file_is_the_only_split(cfg, cfg_t, ex):
    """The split is data (decision 11): every grid model maps to a declared executor; the rules that are not a choice
    hold (R029: TiRex on one executor, the scheduler; decision 13: TabPFN-TS on A1, the licence secret)."""
    grid = {m for c in (cfg, cfg_t) for b in c["blocks"] for m in b["models"]}
    assert grid <= set(ex["models"]), grid - set(ex["models"])
    assert set(ex["models"].values()) <= set(ex["executors"])
    assert {s["kind"] for s in ex["executors"].values()} <= {"scheduler", "kaggle"}
    assert ex["single_executor"] == ["tirex"] and ex["executors"][ex["models"]["tirex"]]["kind"] == "scheduler"
    assert ex["executors"][ex["models"]["tabpfn-ts"]]["accounts"] == ["A1"]
    for m in grid:  # every model has a Kaggle rate (the T4 basis of the projection and of the Kaggle parts)
        assert m in ex["rates"]["kaggle"], m


def test_moving_a_model_is_one_line_in_the_executors_file(cfg, ex, ids):
    """Moving LOCF from Kaggle to the server (one edit of configs/v2/S3_executors.yaml) puts each of its units in exactly
    one server task of its seed and takes it out of the Kaggle parts; no code changes."""
    ex = {**ex, "models": {**ex["models"], "locf": "kaggle"}}  # the mechanics, whatever the live split says
    moved = {**ex, "models": {**ex["models"], "locf": "server"}}
    assert "locf" in s3.scheduler_models(cfg, moved) and "locf" not in s3.scheduler_models(cfg, ex)
    tasks = [(s, t["name"], t["units"], re.compile(t["match"])) for s in s3.MASK_SEEDS for t in s3.spec(cfg, moved, s)["tasks"]]
    for cid in ids[cfg["run_id"]]["locf"]:
        f = s3.l22_file(cfg["run_id"], "locf") if cid.startswith("leak|") else s3.units_file(cfg["run_id"], "locf")
        hits = [(s, n) for s, n, uf, rx in tasks if uf == f and rx.search(cid)]
        assert len(hits) == 1 and hits[0][0] == s3.seed_of(cid), (cid, hits)
    fams = {"chronos": {"models": ["chronos2", "locf"]}}
    units = {"chronos2": [_unit("tfc|d02_aqs|M2a-up_b1_m30_s0|chronos2")], "locf": [_unit("tfc|d02_aqs|M2a-up_b1_m30_s0|locf")]}
    kag = {m: u for m, u in units.items() if moved["executors"][moved["models"][m]]["kind"] == "kaggle"}
    parts = kp.plan(cfg, moved, kag, fams, [0])
    assert {u["config_id"].rsplit("|", 1)[1] for p in parts for u in p["units"]} == {"chronos2"}


# --- the scheduler specs ------------------------------------------------------------------------------------------------
def test_server_specs_partition_every_server_unit(cfg, ex, ids):
    """Each server-model config_id (units file + L22 file) matches exactly one task of exactly one seed spec, the one of
    its mask seed; no Kaggle-model id matches any task; no task is dead."""
    specs = [yaml.safe_load((s3.SCHED / f"S3_seed{s}.yaml").read_text(encoding="utf-8")) for s in s3.MASK_SEEDS]
    tasks = [(s, t["name"], t["units"], re.compile(t["match"])) for s, sp in enumerate(specs) for t in sp["tasks"]]
    server = set(s3.scheduler_models(cfg, ex))  # from configs/v2/S3_executors.yaml, whatever it says
    assert "tirex" in server and server <= {m for b in cfg["blocks"] for m in b["models"]}
    used = set()
    for run, per_model in ids.items():
        for model, cids in per_model.items():
            for cid in cids:
                f = s3.l22_file(run, model) if cid.startswith("leak|") else s3.units_file(run, model)
                hits = [(s, n) for s, n, uf, rx in tasks if uf == f and rx.search(cid)]
                if model in server and run == cfg["run_id"]:
                    assert len(hits) == 1, (cid, hits)
                    assert hits[0][0] == s3.seed_of(cid), (cid, hits)
                    used.add(hits[0])
                else:
                    assert not [n for _, n, _, rx in tasks if rx.search(cid)], cid
    assert used == {(s, n) for s, n, _, _ in tasks}, {(s, n) for s, n, _, _ in tasks} - used
    for s, n, uf, _ in tasks:  # every task reads its own model's file
        assert uf in (s3.units_file(cfg["run_id"], n.split("/", 1)[1]), s3.l22_file(cfg["run_id"], n.split("/", 1)[1]))


def test_spec_order_is_decision_11(cfg, ex):
    """Seed by seed; within a seed L22 first, the primary block on every set next, fastest model first."""
    sp = s3.spec(cfg, ex, 0)
    keys = [t["name"].split("/")[0] for t in sp["tasks"]]
    order = ["l22"] + s3.BLOCK_ORDER
    assert keys == sorted(keys, key=order.index) and keys[0] == "l22" and keys[len(s3.scheduler_models(cfg, ex))] == "primary"
    prim = [t["name"].split("/")[1] for t in sp["tasks"] if t["name"].startswith("primary/")]
    speeds = [s3.speed_key(ex, "server", m) for m in prim]
    assert speeds == sorted(speeds) and keys[-1] == "tfcsweep"  # the exploratory T-fc sweep runs last
    assert [t["name"].split("/")[0] for t in s3.spec(cfg, ex, 2)["tasks"]][-1] == "tfcsweep"
    assert all(not t["name"].startswith("l22/") for s in (1, 2) for t in s3.spec(cfg, ex, s)["tasks"])
    assert {yaml.safe_load((s3.SCHED / f"S3_seed{s}.yaml").read_text(encoding="utf-8"))["out"] for s in (0, 1, 2)} == {"S3"}


def test_every_unit_has_exactly_one_block(cfg, ids):
    block_of = s3.block_classifier(cfg)
    seen = {}
    for model, cids in ids[cfg["run_id"]].items():
        for cid in cids:
            seen.setdefault(block_of(cid), 0)
            seen[block_of(cid)] += 1
    assert set(seen) == {"l22", *s3.BLOCK_ORDER}
    with pytest.raises(ValueError):
        block_of("tfc|d02_aqs|M2a-up_b7_m30_s0|tirex")  # a mask of no block


def test_leak_units_follow_r027(ids):
    main = ids["R031_S3"]
    for m in ("tirex", "ts-icl", "locf", "linear-interp"):
        leak = [c for c in main[m] if c.startswith("leak|")]
        sets = {c.split("|")[1] for c in leak}
        assert all(c.split("|")[2] == "M2a-up_b1_m30_s0" for c in leak)
        assert sets == (set(s2.R027_SETS) | (set() if m == "linear-interp" else set(s2.R027_HOLDOUTS))), m
    tab = [c for c in ids["R031t_S3"]["tabpfn-ts"] if c.startswith("leak|")]
    assert {c.split("|")[1] for c in tab} == {"d02_aqs", "d06_sepsis", "d11_pemsbay", "d12_skab"}


def test_file_sizes_fit_rule_9(cfg):
    """With the real caps, the largest per-set onsets file and a units file stay below 50 MB (R024: 13.5 bytes per
    onset; the single-file layout would be ~72 MB, hence unit_refs: per_dataset)."""
    import build_units as bu

    us = s3.dry_units(cfg, models=["chronos2"], onsets=s3.onset_estimate())
    per_set = {}
    for k, v in us["_refs"]["chronos2"]["onsets"].items():
        per_set[bu.ref_dataset("onsets", k)] = per_set.get(bu.ref_dataset("onsets", k), 0) + len(v)
    assert max(per_set.values()) * 13.5 < 50e6 and len(json.dumps(us["chronos2"])) < 50e6
    assert cfg["unit_refs"] == "per_dataset"
    assert {u["payload"]["windows"]["ref"] for u in us["chronos2"] if "windows" in u["payload"]
            and "d01_camelsh|" in u["config_id"]} == {"units/v2/R031_S3_windows_d01_camelsh.json"}
    d1 = [u for u in us["chronos2"] if u["config_id"].startswith("tfc|d01_camelsh|")]
    key = {u["config_id"].split("|")[2]: u["payload"]["windows"]["key"] for u in d1}
    assert key["M2a-up_b1_m30_s0"] == key["B4shared"] == "d01_camelsh#n10000" and key["M2a-up_b1_m10_s0"] == "d01_camelsh"
    assert sum(u["payload"]["windows"]["hi"] - u["payload"]["windows"]["lo"] for u in d1
               if u["config_id"].split("|")[2] == "M2a-up_b1_m30_s0") == 10000


# --- build_units additions ----------------------------------------------------------------------------------------------
@pytest.fixture
def tiny(tmp_path):
    from make_masks import mask_id
    from mnarfm import io, masks

    rng = np.random.default_rng(0)
    ys = [np.cumsum(rng.standard_normal(3000)) + 10 * e for e in range(4)]
    names = ["g/a", "g/b", "h/c", "h/d"]
    data = tmp_path / "data" / "v2"
    for f in ("dp", "dq"):
        io.save_series(ys, data / f"{f}.parquet", {"name": f, "entity_names": names})
        for mech, kw in (({"name": "M2a", "direction": "up"}, {"direction": "up"}),
                         ({"name": "M2a", "direction": "down"}, {"direction": "down"})):
            mk = masks.make_masks(ys, "M2a", 0.3, seed=0, **kw)
            io.save_mask(mk, ys, tmp_path / "masks" / "v2" / f / f"{mask_id(mech, 0.3, 0)}.parquet",
                         {"mechanism": "M2a", "m": 0.3, "seed": 0, **kw})
    up, down = {"name": "M2a", "direction": "up"}, {"name": "M2a", "direction": "down"}
    return {"run_id": "TS3", "data_dir": str(data), "mask_dir": str(tmp_path / "masks" / "v2"),
            "units_dir": str(tmp_path / "units"), "shard_size": 25, "L": 128, "H": 12, "taus": TAUS,
            "split": [0.5, 1.0], "stride": 12, "n_windows": 40, "tnow_onsets": 30, "window_seed": 1, "gap_seed": 2,
            "unit_seed": 3, "unit_refs": True, "b4_shared": True, "datasets": ["dp"], "rates": [0.3], "seeds": [0],
            "blocks": [{"datasets": ["dp"], "mechanisms": [up], "tasks": ["tfc", "tnow"], "n_windows": {"dp": 90},
                        "arms": {"M2a-up": ["B4-full", "B0-m0", "B0-mnar"]}},
                       {"datasets": ["dp"], "mechanisms": [down], "tasks": ["tfc"],
                        "arms": {"M2a-down": ["B4-full", "B0-m0", "B0-mnar"]}}]}


def _resolve(refs, spec):
    return refs["windows"][spec["key"]][spec["lo"] : spec["hi"]]


def test_block_n_windows_is_a_nested_superset(tiny):
    from build_units import build, superset_windows

    refs = {}
    units = build(tiny, "chronos2", refs)
    base, big = refs["windows"]["dp"], refs["windows"]["dp#n90"]
    assert len(base) == 40 and len(big) == 90 and big == sorted(big) and all(w in big for w in base)
    wins = lambda cid: [w for u in units if u["config_id"] == cid for w in _resolve(refs, u["payload"]["windows"])]
    assert wins("tfc|dp|M2a-up_m30_s0|chronos2") == big and wins("tfc|dp|M2a-down_m30_s0|chronos2") == base
    assert wins("tfc|dp|B4shared|chronos2") == big  # A is computed for every window of the largest block
    refs2 = {}
    build(tiny, "tirex", refs2)  # model-independent (the shared file) and deterministic
    assert refs2["windows"] == refs["windows"]
    assert superset_windows([[0, 5]], [[0, 5], [1, 7], [2, 9]], 9, "k") == [[0, 5], [1, 7], [2, 9]]  # capped at all
    plain = {**tiny, "blocks": [{k: v for k, v in b.items() if k != "n_windows"} for b in tiny["blocks"]]}
    refs3 = {}
    build(plain, "chronos2", refs3)
    assert set(refs3["windows"]) == {"dp"} and refs3["windows"]["dp"] == base  # unchanged without the key


def test_block_n_windows_refuses_what_it_cannot_do(tiny):
    from build_units import build

    small = {**tiny, "blocks": [{**tiny["blocks"][0], "n_windows": {"dp": 10}}, tiny["blocks"][1]]}
    with pytest.raises(ValueError, match="below"):
        build(small, "chronos2", {})
    dflt = {**tiny, "blocks": [{**tiny["blocks"][0], "n_windows": {"default": 90}}, tiny["blocks"][1]]}
    with pytest.raises(ValueError, match="default"):
        build(dflt, "chronos2", {})
    mc = {**tiny, "panels": {"dp": {"kind": "group"}},
          "blocks": [{**tiny["blocks"][0], "arms": {"M2a-up": ["B0-mnar", "B0-mnar+rec"]}}]}
    with pytest.raises(ValueError, match="U-mode"):
        build(mc, "chronos2", {})


def test_per_dataset_refs_files(tiny):
    from build_units import build, ref_file, write_refs

    cfg = {**tiny, "unit_refs": "per_dataset", "datasets": ["dp", "dq"],
           "blocks": [{**b, "datasets": ["dp", "dq"], "n_windows": {"dp": 90}} if "n_windows" in b else
                      {**b, "datasets": ["dp", "dq"]} for b in tiny["blocks"]]}
    refs = {}
    units = build(cfg, "chronos2", refs)
    write_refs(cfg, refs)
    for u in units:
        spec = u["payload"].get("windows") or u["payload"]["onsets"]
        ds = u["config_id"].split("|")[1]
        kind = "windows" if "windows" in u["payload"] else "onsets"
        assert spec["ref"] == ref_file(cfg, kind, ds) and spec["ref"].endswith(f"TS3_{kind}_{ds}.json")
        assert spec["key"] in json.loads(Path(spec["ref"]).read_text())
    units_dir = Path(cfg["units_dir"])
    assert sorted(p.name for p in units_dir.iterdir()) == ["TS3_onsets_dp.json", "TS3_onsets_dq.json",
                                                           "TS3_windows_dp.json", "TS3_windows_dq.json"]
    assert set(json.loads((units_dir / "TS3_windows_dp.json").read_text())) == {"dp", "dp#n90"}
    one = {**cfg, "unit_refs": True, "units_dir": str(units_dir / "one")}
    refs = {}
    build(one, "chronos2", refs)
    write_refs(one, refs)  # the default layout is unchanged: one file per kind
    assert sorted(p.name for p in (units_dir / "one").iterdir()) == ["TS3_onsets.json", "TS3_windows.json"]


def test_dry_build_gives_the_real_build_units(tiny):
    """The data-free build (projection, partition test) patches only the loaders: same ids, shards and arms."""
    from build_units import build, sample_windows
    from mnarfm import io

    ys = io.load_series(Path(tiny["data_dir"]) / "dp.parquet")
    cap = len(sample_windows(ys, 128, 12, [0.5, 1.0], 12, None, seed=1))
    real = build({**tiny, "unit_refs": False}, "chronos2", {})
    with s3.dry_build({"dp": cap}) as bu:
        dry = bu.build({**tiny, "unit_refs": False}, "chronos2", {})
    sig = lambda us: sorted((u["config_id"], u["shard_id"], tuple(u["payload"].get("arms", ())),
                             len(u["payload"].get("windows") or u["payload"]["onsets"])) for u in us)
    assert sig(real) == sig(dry)


# --- Kaggle parts -------------------------------------------------------------------------------------------------------
def _unit(cid, n=250, arms=("B0-m0", "B0-mnar"), inner=None):
    key = "windows" if cid.split("|")[0].startswith("tfc") or inner == "tfc" else "onsets"
    p = {key: {"ref": "r.json", "key": "k", "lo": 0, "hi": n}, "arms": list(arms)}
    if inner:
        p["inner_task"] = inner
    return {"run_id": "R031_S3", "config_id": cid, "shard_id": 0, "payload": p}


def test_kaggle_parts_are_capped_complete_and_in_priority_order(cfg, ex):
    fams = {"chronos": {"models": ["chronos2", "locf"]}, "tsicl": {"models": ["ts-icl"]}}
    units_of = {"chronos2": [], "locf": [], "ts-icl": []}
    n = 2500  # large units, so a small cap splits the Chronos family into several parts
    for s in (0, 1):
        for m in ("chronos2", "locf"):
            for ds in ("d02_aqs", "d06_sepsis"):
                units_of[m] += [_unit(f"tfc|{ds}|M2a-up_b1_m30_s{s}|{m}", n),
                                _unit(f"tfc|{ds}|M2b-up_b1_dur6_m30_s{s}|{m}", n),
                                _unit(f"tnow|{ds}|M2a-up_b0_m10_s{s}|{m}", n, arms=("mnar",)),
                                _unit(f"tfc|{ds}|M0b_m10_s{s}|{m}", n)]
        units_of["ts-icl"] += [_unit(f"tnow|d02_aqs|M0_m30_s{s}|ts-icl", arms=("mnar",)),
                               _unit(f"tnowmc|d05_penmanshiel|M2a-up_b1_m30_s{s}|ts-icl", arms=("mnar+rec",))]
    units_of["chronos2"] += [_unit("tfc|d02_aqs|B4shared|chronos2", n, arms=("B4-full",)),
                             _unit("leak|d02_aqs|M2a-up_b1_m30_s0|chronos2", n, inner="tfc")]
    cap = 0.01
    ex_small = {**ex, "models": {**ex["models"], "locf": "kaggle"},  # mechanics test: LOCF on Kaggle here
                "kaggle": {**ex["kaggle"], "max_session_h": cap}}
    parts = kp.plan(cfg, ex_small, units_of, fams, [0, 1])
    kp.check(parts, units_of, [0, 1], cap)
    block_of, order = s3.block_classifier(cfg), ["l22"] + s3.BLOCK_ORDER
    for (seed, fam) in {(p["seed"], p["family"]) for p in parts}:
        ps = sorted((p for p in parts if p["seed"] == seed and p["family"] == fam), key=lambda p: p["index"])
        seq = [u for p in ps for u in p["units"]]
        ranks = [order.index(block_of(u["config_id"])) for u in seq]
        assert ranks == sorted(ranks), (seed, fam)
        assert {s3.seed_of(u["config_id"]) for u in seq} == {seed}
        models = {u["config_id"].rsplit("|", 1)[1] for u in seq}
        assert models <= set(fams[fam]["models"])
    assert len([p for p in parts if p["family"] == "chronos" and p["seed"] == 0]) > 1  # the cap split them
    first = next(p for p in parts if p["family"] == "chronos" and p["seed"] == 0 and p["index"] == 1)
    assert first["units"][0]["config_id"].startswith("leak|")  # L22 first
    assert {p["account"] for p in parts} <= {"A2", "A3", "A4"}
    assert kp.part_file(first) == "units/v2/R031_S3_s0_chronos_p1.json"


def test_kaggle_cut_is_balanced_and_refuses_an_oversized_unit():
    us = [{"i": i} for i in range(10)]
    parts = kp.cut(us, [1.0] * 10, cap=4.5)
    assert [len(p) for p in parts] == [4, 3, 3] or [len(p) for p in parts] == [3, 4, 3] or \
        sorted(len(p) for p in parts) == [3, 3, 4]
    assert [u for p in parts for u in p] == us and kp.cut([], [], 4.5) == []
    with pytest.raises(ValueError):
        kp.cut([{"i": 0}], [5.0], cap=4.5)
