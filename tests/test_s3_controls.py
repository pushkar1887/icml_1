"""S3 trained-control jobs (scripts/make_s3_controls.py; plan.md §7.4, §19 G2 decisions 9 and 12).

Checks (no data needed): the cell count (12 sets x 8 families x 3 training seeds = 288; D10 pools its two sources), the
task names and counts per spec, that every ``after`` names a training task of the same spec, that every training
command parses with train_control.py's own parser and carries decision 9's settings (<= 50 epochs, patience 15, the
10-trial search on training seed 1 only, seeds 2-3 and every two-sided fit on seed 1's settings), that the scoring
config is one build_units accepts (seeds, tasks per model, T-fc arms), and that the units of every checkpoint are
selected by exactly one scoring task, the one that runs after that checkpoint's training task.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mk = _load("make_s3_controls_t", "scripts/make_s3_controls.py")
TAGS = [mk.family_tag(m) for m in mk.FAMILIES]
KIND = {"tfc": "tfc", "tnow": "tnow", "tnow_retro": "tnowretro"}


@pytest.fixture(scope="module")
def rendered():
    files, cfg, main_cfg, est = mk.render(mk.find_main_config())  # the main grid's geometry when it exists
    specs = {k: mk.sched_spec(cfg, k) for k in mk.TRAIN_SEEDS}
    return files, cfg, specs, est


def test_families_sets_and_cells():
    assert TAGS == ["M0", "M0b", "M2a-up_b1", "M2a-down_b1", "M2a-polar_b1", "M2b-up_b1", "M2b-down_b1",
                    "M2b-two-sided_b1"]
    assert len(mk.SETS) == len({mk.base_of(d) for d in mk.SETS}) == mk.N_SETS == 12
    assert mk.N_SETS * len(TAGS) * len(mk.TRAIN_SEEDS) == 288  # the 2026-12-28 row's cells
    assert mk.SETS["d10_finance"]["source"] == "exchange,stock"  # one control over both groups (decision 3: per-source report)
    assert "d08_ett@ETTm1" in mk.SETS and not any("ETTh1" in d for d in mk.SETS)  # decision 6


def test_spec_counts_names_and_after(rendered):
    _, _, specs, _ = rendered
    per_cell = sum(len(mk.TRACKS[m]) for m in mk.CONTROLS)  # 2 imputers x 2 tracks + 2 forecasters
    n = len(mk.SETS) * len(TAGS) * per_cell
    assert n == 576
    for k, spec in specs.items():
        assert spec["name"] == f"S3_controls_seed{k}" and spec["out"] == "S3"
        train = [t for t in spec["tasks"] if "command" in t]
        score = [t for t in spec["tasks"] if "units" in t]
        assert len(train) == len(score) == n and len(spec["tasks"]) == 2 * n
        assert spec["tasks"][:n] == train  # training tasks first, then the scoring tasks
        names = [t["name"] for t in spec["tasks"]]
        assert len(names) == len(set(names))
        train_names = {t["name"] for t in train}
        for t in spec["tasks"]:
            assert all(a in train_names for a in t.get("after", [])), t["name"]
            assert t["name"].endswith(f"/t{k}")
        for t in score:
            assert len(t["after"]) == 1 and t["units"] == f"units/v2/R031c_S3_{t['name'].split('/')[1].split('-')[0]}.json"
            re.compile(t["match"])
        for t in train:
            assert t["family"] == "controls" and t["done"] == t["command"][t["command"].index("--out") + 1] + "/weights.pt"
            assert t["done"].startswith("{out}/controls/")
        # one search per (set, control) on M0b at seed 1: every other seed-1 fit waits for it; seeds 2-3 wait for nothing
        waiting = [t for t in train if "after" in t]
        n_fits = sum(len(mk.TRACKS[m]) for m in mk.CONTROLS) * len(mk.SETS) * len(TAGS)
        assert len(waiting) == (n_fits - len(mk.SETS) * len(mk.CONTROLS) if k == mk.SEARCH_SEED else 0)
        assert all(t["after"][0].split("/")[3] == "M0b" and t["after"][0].endswith("/t1") for t in waiting)


def test_training_commands_parse_and_follow_decision_9(rendered):
    _, cfg, specs, _ = rendered
    parser = _load("train_control_t", "scripts/train_control.py").build_parser()
    for k, spec in specs.items():
        for t in spec["tasks"]:
            if "command" not in t:
                continue
            cmd = t["command"]
            assert cmd[0] == "scripts/train_control.py"
            a = parser.parse_args(cmd[1:])
            model, ds, tag = t["name"].split("/")[1].split("-")[0], t["name"].split("/")[2], t["name"].split("/")[3]
            retro = "-retro/" in t["name"]
            assert a.model == model and a.seed == k and a.retro_only == retro
            assert a.hp == [f"epochs={mk.EPOCHS}", f"patience={mk.PATIENCE}"] and (mk.EPOCHS, mk.PATIENCE) == (50, 15)
            assert (a.n_train, a.n_val, a.window_seed, a.mask_seed) == (2000, 300, 0, 0)
            assert a.masks_from == f"data/masks/v2/{mk.SETS[ds]['file']}/{tag}_m30_s0.parquet" and a.mask is None
            assert a.data == f"data/processed/v2/{mk.SETS[ds]['file']}.parquet" and a.source == mk.SETS[ds].get("source")
            assert (a.L, a.H) == (mk._per(cfg["L"], ds), mk._per(cfg["H"], ds))
            assert a.out == "{out}/" + mk.ckpt_rel(model, ds, tag, k, "retro" if retro else "causal")
            if mk.is_search(tag, k, "retro" if retro else "causal"):  # one search per (set, control): M0b, seed 1
                assert a.search and a.n_trials == 10 and a.hp_from is None and tag == "M0b" and k == 1
            else:
                assert not a.search and a.hp_from == "{out}/" + mk.ckpt_rel(model, ds, "M0b", 1, "causal") + "/search.json"
                if k == mk.SEARCH_SEED:
                    assert t["after"] == [mk.train_name(model, ds, "M0b", 1, "causal")]
            assert a.device == "cuda"
    assert {d: (s["split"], s["val"]) for d, s in mk.SETS.items() if s["split"] != "calibration"} == \
           {"d07_cgm": ("0,0.8", "0,0.8"), "d12_skab": ("0,0.8", "0.8,1")}
    assert (mk._per(cfg["L"], "d08_ett@ETTm1"), mk._per(cfg["H"], "d08_ett@ETTm1")) == (512, 96)


def test_scoring_config_is_accepted_by_build_units(rendered):
    _, cfg, _, _ = rendered
    bu = _load("build_units_t", "scripts/build_units.py")
    bu.check_seeds(cfg)  # a V2 config names its window / gap / unit seeds
    assert cfg["run_id"] == "R031c_S3" and cfg["b4_shared"] is False and "panels" not in cfg
    for m in mk.CONTROLS:
        (blk, tasks), = bu._model_blocks(cfg, m)
        assert tasks == (["tfc", "tnow"] if m in ("grud", "ctf") else ["tnow", "tnow_retro"])
        assert blk["seeds"] == [0, 1, 2] and blk["rates"] == [0.3] and blk["datasets"] == list(mk.SETS)
        for tag in TAGS[1:]:
            assert bu.tfc_arms(blk, tag, 0, m) == mk.CORE_ARMS
        assert [bu.mask_id(me, 0.3, 0) for me in blk["mechanisms"]] == [f"{t}_m30_s0" for t in TAGS]
    # D1's primary T-fc block: 10,000 windows as a nested superset of the set's 5,000 (build_units block n_windows)
    assert mk._per(cfg["n_windows"], "d01_camelsh") == 5000 and cfg["blocks"][0]["n_windows"] == {"d01_camelsh": 10000}
    assert mk._per(cfg["n_windows"], "d02_aqs") == 5000 and mk._per(cfg["n_windows"], "d08_ett@ETTm1") == "all"
    assert mk._per(cfg["split"], "d10_finance") == [0.8, 1.0]


def fake_build(cfg, model, refs):
    """What build_units.build returns for a control: per (set, mask) the model's tasks, two shards here."""
    bu_tasks = cfg["model_tasks"][model]
    units = []
    for ds in cfg["datasets"]:
        for tag in TAGS:
            for s in cfg["blocks"][0]["seeds"]:
                mid = mk.mask_id(tag, s)
                for task in bu_tasks:
                    if task == "tfc" and tag == "M0":
                        continue
                    for shard in (0, 1):
                        units.append({"run_id": cfg["run_id"], "config_id": f"{KIND[task]}|{ds}|{mid}|{model}",
                                      "shard_id": shard, "cost": 1.0,
                                      "payload": {"model": model, "task": task, "taus": cfg["taus"], "L": 1, "H": 1}})
    refs.setdefault("windows", {})["x"] = [[0, 1]]
    return units


def test_units_expand_per_training_seed_and_match_one_scoring_task(rendered, tmp_path):
    _, cfg, specs, _ = rendered
    written = []
    counts = mk.write_units(cfg, build=fake_build, write_refs=lambda c, r: written.append(r), units_dir=tmp_path)
    assert len(written) == len(mk.CONTROLS)
    score = [t for spec in specs.values() for t in spec["tasks"] if "units" in t]
    train_out = {t["name"]: t["command"][t["command"].index("--out") + 1]
                 for spec in specs.values() for t in spec["tasks"] if "command" in t}
    import json

    for m in mk.CONTROLS:
        units = json.loads((tmp_path / f"R031c_S3_{m}.json").read_text(encoding="utf-8"))
        base = fake_build(cfg, m, {})
        assert counts[m] == len(units) == 3 * len(base)
        mine = [t for t in score if t["units"].endswith(f"R031c_S3_{m}.json")]
        pats = [(re.compile(t["match"]), t) for t in mine]
        for u in units:
            ckpt = u["payload"]["model_kwargs"]["checkpoint"]
            assert ckpt.startswith("${MNARFM_RUN_OUT}/controls/" + m + "/")
            assert u["config_id"].rsplit("|", 1)[1] in {f"{m}@t{k}" for k in mk.TRAIN_SEEDS}
            assert u["payload"]["taus"] == ([0.5] if m == "saits" else mk.TAUS)
            hits = [t for p, t in pats if p.search(u["config_id"])]
            assert len(hits) == 1, (u["config_id"], [t["name"] for t in hits])
            assert train_out[hits[0]["after"][0]] == ckpt.replace("${MNARFM_RUN_OUT}", "{out}")
        assert all(any(p.search(u["config_id"]) for u in units) for p, _ in pats)  # no scoring task without units
    with pytest.raises(ValueError):
        mk.expand_units([{"config_id": "tfcmc|d02_aqs|M2a-up_b1_m30_s0|grud", "payload": {}}], "grud")
    with pytest.raises(ValueError):  # a forecaster has no two-sided checkpoint
        mk.expand_units([{"config_id": "tnowretro|d02_aqs|M2a-up_b1_m30_s0|grud", "payload": {}}], "grud")


def test_geometry_follows_the_main_grid():
    prim = {"datasets": ["d01_camelsh"], "mechanisms": [{"name": "M2a", "direction": "up", "b": 1.0}], "rates": [0.3],
            "seeds": [0], "n_windows": {"d01_camelsh": 10000}}
    main = {"run_id": "R031_S3", "window_seed": "W", "gap_seed": "G", "unit_seed": "U", "blocks": [prim],
            "n_windows": {"default": 5000, "d08_ett": "all", "d09_weather": "all", "d10_finance": "all", "d12_skab": "all"},
            "tnow_onsets": {"default": 800}, "L": {"default": 512, "d06_sepsis": 48, "d07_cgm": 288,
                                                   "d10_finance": 256, "d12_skab": 600}}
    cfg = mk.scoring_config(main)
    assert (cfg["window_seed"], cfg["gap_seed"], cfg["unit_seed"]) == ("W", "G", "U")
    assert mk._per(cfg["tnow_onsets"], "d02_aqs") == 800 and mk._per(cfg["L"], "d10_finance") == 256
    assert mk.geometry_mismatches(cfg, main) == []
    assert mk.geometry_mismatches(cfg, {**main, "window_seed": "other"})
    assert mk.geometry_mismatches(cfg, {**main, "blocks": [{**prim, "n_windows": {"d01_camelsh": 12000}}]})
    assert cfg["blocks"][0]["n_windows"] == {"d01_camelsh": 10000}


def test_cost_estimate(rendered):
    _, _, _, est = rendered
    assert est["seed1"]["total"] > est["seed2"]["total"] == est["seed3"]["total"] > 0
    assert all(v["train"] > 0 and v["score"] >= 0 for v in est["seed2"]["models"].values())


def test_committed_files_are_current_and_match_the_main_grid(rendered):
    files, cfg, _, _ = rendered
    main = mk.find_main_config()
    if main is not None:
        assert mk.geometry_mismatches(cfg, yaml.safe_load(main.read_text(encoding="utf-8"))) == []
    for p, text in files.items():
        assert p.is_file() and p.read_text(encoding="utf-8") == text, f"{p}: run scripts/make_s3_controls.py"
