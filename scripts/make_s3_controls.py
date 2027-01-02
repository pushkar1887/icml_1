"""S3 trained controls (plan.md §7.4; §19 G2 decisions 9 and 12): the scoring config, the scheduler specs and the units.

    python scripts/make_s3_controls.py                 # laptop: configs/v2/S3_controls.yaml + configs/sched/S3_controls_seed{1,2,3}.yaml
    python scripts/make_s3_controls.py units           # where the data are (prepare / server): units/v2/R031c_S3_<model>.json

What runs (decision 9: SAITS, DMM imputers; GRU-D, ChannelTokenFormer forecasters; <= 50 epochs, patience 15; 3
training seeds, seed by seed; Pushkar 2027-01-02: ONE 10-trial search per (set, control), on training seed 1 and the
M0b family, its settings reused by every family, seed and track; one checkpoint per set x mask family x training seed, scored on every mask seed; decision 12: mask seeds 0-2):

* cells: the 12 S3 sets x the 8 primary families at m = 30% (M0, M0b, M2a up / down / polar and M2b up / down /
  two-sided at b = 1; §7.4 "every direction", Q22) x training seeds 1-3 = 288 cells (the 2026-12-28 row). D8 is its
  primary view ETTm1 at H = 96 (decision 6). D10 holds two split groups (exchange, stock): one control is trained over
  both (``--source exchange,stock``: each group with its own splits and calibrated masks, windows drawn from the
  pooled candidates; every control normalises each window by its own observed moments, so the scales do not mix) and
  scored on the main grid's ``d10_finance`` units, whose rows are reported per source (decision 3).
* training (``scripts/train_control.py``): the set's calibration split, validation on its val split (D6 / D7 by their
  patient groups, D7 on the first 80% of each patient so no trained period is scored; D12 the anomaly-free recordings,
  80 / 20 in time, as R027); 2,000 training and 300 validation windows (R026-R027g), ``--window-seed 0`` shared by the
  training seeds; masks generated on those spans from the family's test-mask json (``--masks-from``,
  ``mnarfm.train_masks``: same mechanism, rate and parameters, calibrated on the training span; stream
  ``--mask-seed 0``, shared by the training seeds as in R027g, so the training seeds differ by initialisation and batch
  order only).
* tracks: an imputer has a fixed width, so it has two checkpoints per cell: ``causal`` (width L + H; T-now
  forecast-into-gap) and ``retro`` (width L + H + H, ``--retro-only``; the two-sided T-now track). A forecaster has one
  (``causal``; T-fc and T-now). The one search per (set, control) runs on the M0b causal fit at training seed 1 (M0b is
  neutral toward every MNAR direction, so the tuned settings favour none); its best trial is the M0b seed-1 model
  (decision 9: no refit), and every other fit of that (set, control) reads its settings (``--hp-from``).
* tasks where the control applies (§4.6 / §7.4 roster): imputers T-now (causal) and T-now two-sided; forecasters T-fc
  and T-now. T-fc arms: H1's four-arm decomposition (B4-full, B0-m0, B0-m0b, B0-offedge, B0-mnar) on every family that
  runs T-fc (plain M0 has no T-fc unit, build_units). SAITS is a point imputer: its units ask for the 0.5 level only.
* windows and gaps: the main grid's (same data files, L, H, stride, split, window / gap / unit seeds and counts), so
  the controls are scored on the TSFMs' targets. ``--main-config`` (default: the ``configs/v2/S3_*.yaml`` whose run
  id is R031_S3, if present) supplies them; without it the generator uses its fallback values and says so.

Checkpoints and units. The training command writes ``{out}/controls/<model>/<set>/<family>/t<k>/<track>/`` (the
scheduler substitutes ``{out}``, the absolute run folder). Units are built before that folder exists, so their
``model_kwargs.checkpoint`` is ``${MNARFM_RUN_OUT}/controls/...`` (expanded when the checkpoint is loaded,
``mnarfm.controls.base.resolve_checkpoint``): the scheduler exports MNARFM_RUN_OUT = {out} to scoring workers. A
unit's config id ends in ``<model>@t<k>``, so its rows name the training seed and one regex per scoring task selects
exactly the units of one checkpoint. ``units`` calls ``build_units.build`` once per model on the scoring config and
expands each unit into the three training seeds (no change to build_units.py).
"""

from __future__ import annotations

import argparse
import copy
import functools
import importlib.util
import os
import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "R031c_S3"
MAIN_RUN_ID = "R031_S3"
CONFIG = ROOT / "configs" / "v2" / "S3_controls.yaml"
SCHED_DIR = ROOT / "configs" / "sched"
UNITS_DIR = "units/v2"
SPEC_OUT = "S3"  # the S3 run folder (spec ``out``), shared by the three seed specs (seeds 2-3 read seed 1's search)
RUN_OUT_VAR = "${MNARFM_RUN_OUT}"  # mnarfm.controls.base.RUN_OUT_ENV

CONTROLS = ["ctf", "saits", "grud", "dmm"]  # fastest first (decision 11), by decision 9's GPU-h per cell
IMPUTERS = ("saits", "dmm")
TRACKS = {"saits": ("causal", "retro"), "dmm": ("causal", "retro"), "grud": ("causal",), "ctf": ("causal",)}
MODEL_TASKS = {"saits": ["tnow", "tnow_retro"], "dmm": ["tnow", "tnow_retro"], "grud": ["tfc", "tnow"],
               "ctf": ["tfc", "tnow"]}
TAUS_OVERRIDE = {"saits": [0.5]}  # point imputer: predict_quantiles / impute_quantiles refuse other levels
TRAIN_SEEDS = [1, 2, 3]
SEARCH_SEED = 1
SEARCH_FAMILY = {"name": "M0b"}  # one search per (set, control) on this family (Pushkar, 2027-01-02)
N_TRIALS = 10
EPOCHS, PATIENCE = 50, 15
N_TRAIN, N_VAL = 2000, 300
TRAIN_MASK_SEED = 0
TRAIN_WINDOW_SEED = 0
RATE = 0.3
MASK_SEEDS = [0, 1, 2]
TAUS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
FAMILIES = ([{"name": "M0"}, {"name": "M0b"}] + [{"name": "M2a", "direction": d, "b": 1.0} for d in ("up", "down", "polar")]
            + [{"name": "M2b", "direction": t, "b": 1.0} for t in ("up", "down", "two-sided")])
CORE_ARMS = ["B4-full", "B0-m0", "B0-m0b", "B0-offedge", "B0-mnar"]  # A, B, C, C', D (tasks.py)
# training sets: label (a dataset or a view of build_units) -> file, splits, source
SETS = {
    "d01_camelsh": {"file": "d01_camelsh", "split": "calibration", "val": "val"},
    "d02_aqs": {"file": "d02_aqs", "split": "calibration", "val": "val"},
    "d03_coops": {"file": "d03_coops", "split": "calibration", "val": "val"},
    "d04_wind": {"file": "d04_wind", "split": "calibration", "val": "val"},
    "d05_penmanshiel": {"file": "d05_penmanshiel", "split": "calibration", "val": "val"},
    "d06_sepsis": {"file": "d06_sepsis", "split": "calibration", "val": "val"},  # patient groups
    "d07_cgm": {"file": "d07_cgm", "split": "0,0.8", "val": "0,0.8"},  # patient groups; S3 scores the last 20%
    "d08_ett@ETTm1": {"file": "d08_ett", "split": "calibration", "val": "val", "source": "ETTm1"},
    "d09_weather": {"file": "d09_weather", "split": "calibration", "val": "val"},
    # two split groups of different scale (exchange rates, stock): one control over both, each group with its own
    # splits and calibrated masks (train_control.py --source a,b); the units are the main grid's d10_finance units
    "d10_finance": {"file": "d10_finance", "split": "calibration", "val": "val", "source": "exchange,stock"},
    "d11_pemsbay": {"file": "d11_pemsbay", "split": "calibration", "val": "val"},
    "d12_skab": {"file": "d12_skab", "split": "0,0.8", "val": "0.8,1"},  # anomaly-free recordings (R027)
}
N_SETS = 12
# G2 decision 9 (§19 2026-12-28, from R027g): T4 GPU-h per cell at <= 50 epochs / patience 15, with 2,000 training
# windows and 1,000 causal + 1,000 two-sided inference windows; inference s per 1,000 windows from R026 / R026b
CELL_GPU_H = {"dmm": 0.72, "grud": 0.47, "saits": 0.29, "ctf": 0.03}
INFER_S_PER_1000 = {"dmm": {"causal": 241.6, "retro": 248.7}, "saits": {"causal": 9.4, "retro": 10.0},
                    "grud": {"causal": 1.9}, "ctf": {"causal": 0.21}}
GEOMETRY_KEYS = ("window_seed", "gap_seed", "unit_seed", "L", "H", "stride", "split", "n_windows", "tnow_onsets",
                 "taus", "shard_size", "unit_refs", "mask_span", "entity_prefix")


@functools.lru_cache(maxsize=None)
def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def v2():
    return _load("mnarfm_make_v2_configs", ROOT / "scripts" / "make_v2_configs.py")


def family_tag(mech: dict) -> str:
    """'M2a-up_b1', 'M0', ... : the mask id without rate and seed (make_masks.mask_id)."""
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    mm = _load("mnarfm_make_masks", ROOT / "scripts" / "make_masks.py")
    return mm.mask_id(mech, RATE, 0).rsplit("_m", 1)[0]


def mask_id(tag: str, seed: int) -> str:
    return f"{tag}_m{int(round(RATE * 100))}_s{seed}"


def base_of(ds: str) -> str:
    return ds.split("@", 1)[0]


def fs(ds: str) -> str:
    return ds.replace("@", "-")


# ---- geometry and seeds ----------------------------------------------------------------------------------------
def find_main_config() -> Path | None:
    for p in sorted((ROOT / "configs" / "v2").glob("S3*.yaml")):
        try:
            if (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("run_id") == MAIN_RUN_ID:
                return p
        except yaml.YAMLError:
            continue
    return None


def _per(v, ds):
    """build_units.per_ds: one value or a {dataset: value, default: value} map; a view falls back to its file."""
    if isinstance(v, dict):
        for k in (ds, base_of(ds)):
            if k in v:
                return v[k]
        return v.get("default")
    return v


def fallback_geometry() -> dict:
    """The S3 values as decided (make_v2_configs' L / H / split / spans; G2 decision 2: 5,000 T-fc windows or every
    window, D1 10,000 on the primary block; 1,000 T-now gaps per mask) and S3 seeds of their own."""
    t = v2()
    sets = list(SETS)
    n_windows = {"default": 5000, **{d: "all" for d in sets if t.N_WINDOWS.get(base_of(d)) == "all"}}
    H = {d: (96 if d == "d08_ett@ETTm1" else t._per(t.H, base_of(d))) for d in sets}
    return {"window_seed": "V2-S3", "gap_seed": "V2-S3", "unit_seed": "V2-S3",
            "L": {"default": 512, **{d: t._per(t.L, base_of(d)) for d in sets}}, "H": {"default": 24, **H},
            "stride": {"default": 24, **H}, "split": {"default": "test", **{d: t._per(t.SPLIT, base_of(d)) for d in sets}},
            "n_windows": n_windows, "tnow_onsets": {"default": 1000}, "taus": TAUS, "shard_size": 250, "unit_refs": True,
            "mask_span": {d: t.MASK_SPAN[d] for d in sets if d in t.MASK_SPAN},
            "entity_prefix": {d: t.ENTITY_PREFIX[d] for d in sets if d in t.ENTITY_PREFIX},
            # build_units: a block's own n_windows = a nested superset of the set's sample (D1's primary T-fc block)
            "block_n_windows": {"d01_camelsh": 10000}}


def primary_block(main_cfg: dict) -> dict | None:
    """The main grid's block holding H1's primary masks (M2a up at b = 1, m = 30%), whose windows the controls share."""
    for blk in main_cfg.get("blocks") or []:
        mechs = blk.get("mechanisms", main_cfg.get("mechanisms", []))
        rates = blk.get("rates", main_cfg.get("rates", []))
        if 0.3 in rates and any(m.get("name") == "M2a" and m.get("direction") == "up" and float(m.get("b", 1.5)) == 1.0
                                for m in mechs) and "tfc" in blk.get("tasks", ["tfc", "tnow"]):
            return blk
    return None


def geometry(main_cfg: dict | None) -> dict:
    """Per-set geometry and seeds: the main grid's where it has them, else the fallback."""
    fb = fallback_geometry()
    if main_cfg is None:
        return fb
    blk = primary_block(main_cfg)
    out = {"block_n_windows": {d: n for d, n in ((blk or {}).get("n_windows") or {}).items() if d in SETS}}
    for k in GEOMETRY_KEYS:
        if k not in main_cfg:
            out[k] = fb[k]
        elif k in ("mask_span", "entity_prefix"):
            out[k] = {d: v for d, v in main_cfg[k].items() if d in SETS}
        elif isinstance(main_cfg[k], dict):
            out[k] = {"default": main_cfg[k].get("default", _per(fb[k], "default")),
                      **{d: _per(main_cfg[k], d) for d in SETS if _per(main_cfg[k], d) is not None}}
        else:
            out[k] = main_cfg[k]
    return out


def geometry_mismatches(cfg: dict, main_cfg: dict) -> list[str]:
    """Keys whose per-set value differs from the main grid's (then the controls would not see the TSFMs' windows)."""
    bad = []
    blk = primary_block(main_cfg)
    ours = (cfg["blocks"][0].get("n_windows") or {})
    theirs = {d: n for d, n in ((blk or {}).get("n_windows") or {}).items() if d in SETS}
    if ours != theirs:
        bad.append(f"primary block n_windows: controls {ours!r} vs main {theirs!r}")
    for k in GEOMETRY_KEYS:
        if k not in main_cfg:
            continue
        for d in SETS:
            a, b = _per(cfg.get(k), d), _per(main_cfg[k], d)
            if k in ("mask_span", "entity_prefix"):
                a, b = (cfg.get(k) or {}).get(d), (main_cfg.get(k) or {}).get(d)
            elif not isinstance(main_cfg[k], dict):
                a, b = cfg.get(k), main_cfg[k]
            if a != b:
                bad.append(f"{k}[{d}]: controls {a!r} vs main {b!r}")
    return bad


# ---- the scoring config (build_units) ----------------------------------------------------------------------------
def scoring_config(main_cfg: dict | None = None) -> dict:
    g = geometry(main_cfg)
    tags = [family_tag(m) for m in FAMILIES]
    cfg = {"run_id": RUN_ID, "data_dir": "data/processed/v2", "mask_dir": "data/masks/v2", "units_dir": UNITS_DIR,
           **{k: g[k] for k in ("window_seed", "gap_seed", "unit_seed", "L", "H", "stride", "split", "n_windows",
                                "tnow_onsets", "taus", "shard_size", "unit_refs")},
           "b4_shared": False,  # B4-full depends on the family's checkpoint: it stays inside each per-mask unit
           "mask_span": g["mask_span"], "entity_prefix": g["entity_prefix"],
           "model_tasks": {m: MODEL_TASKS[m] for m in CONTROLS},
           "datasets": list(SETS),
           "blocks": [{"name": "controls primary m30", "datasets": list(SETS), "mechanisms": FAMILIES, "rates": [RATE],
                       "seeds": MASK_SEEDS, "models": list(CONTROLS), "tasks": ["tfc", "tnow", "tnow_retro"],
                       **({"n_windows": g["block_n_windows"]} if g["block_n_windows"] else {}),
                       "arms": {t: list(CORE_ARMS) for t in tags if t != "M0"}}],
           # read by this script only (build_units ignores unknown keys): how the checkpoints are trained
           "controls": {"training_seeds": TRAIN_SEEDS, "search_seed": SEARCH_SEED, "search_family": family_tag(SEARCH_FAMILY), "n_trials": N_TRIALS,
                        "epochs": EPOCHS, "patience": PATIENCE, "n_train": N_TRAIN, "n_val": N_VAL,
                        "train_mask_seed": TRAIN_MASK_SEED, "train_window_seed": TRAIN_WINDOW_SEED,
                        "tracks": {m: list(TRACKS[m]) for m in CONTROLS}, "taus_override": TAUS_OVERRIDE,
                        "sets": SETS, "checkpoint_root": f"{RUN_OUT_VAR}/controls"}}
    return cfg


# ---- training commands and scheduler specs ---------------------------------------------------------------------
def ckpt_rel(model: str, ds: str, tag: str, k: int, track: str) -> str:
    return f"controls/{model}/{fs(ds)}/{tag}/t{k}/{track}"


def train_name(model: str, ds: str, tag: str, k: int, track: str) -> str:
    return f"train/{model}{'-retro' if track == 'retro' else ''}/{ds}/{tag}/t{k}"


def score_name(model: str, ds: str, tag: str, k: int, track: str) -> str:
    return f"score/{model}{'-retro' if track == 'retro' else ''}/{ds}/{tag}/t{k}"


def train_command(cfg: dict, model: str, ds: str, tag: str, k: int, track: str) -> list[str]:
    s = SETS[ds]
    L, H = _per(cfg["L"], ds), _per(cfg["H"], ds)
    cmd = ["scripts/train_control.py", "--model", model, "--data", f"{cfg['data_dir']}/{s['file']}.parquet",
           "--masks-from", f"{cfg['mask_dir']}/{s['file']}/{mask_id(tag, 0)}.parquet",
           "--mask-seed", str(TRAIN_MASK_SEED), "--split", s["split"], "--val-split", s["val"]]
    if s.get("source"):
        cmd += ["--source", s["source"]]
    cmd += ["--L", str(L), "--H", str(H), "--n-train", str(N_TRAIN), "--n-val", str(N_VAL), "--seed", str(k),
            "--window-seed", str(TRAIN_WINDOW_SEED)]
    if track == "retro":
        cmd += ["--retro-only"]
    if is_search(tag, k, track):
        cmd += ["--search", "--n-trials", str(N_TRIALS)]
    else:  # the (set, control)'s one search: every family, seed and track reads its settings
        cmd += ["--hp-from", "{out}/" + search_rel(model, ds) + "/search.json"]
    cmd += ["--device", "cuda", "--hp", f"epochs={EPOCHS}", f"patience={PATIENCE}",
            "--out", "{out}/" + ckpt_rel(model, ds, tag, k, track)]
    return cmd


def is_search(tag: str, k: int, track: str) -> bool:
    return tag == family_tag(SEARCH_FAMILY) and k == SEARCH_SEED and track == "causal"


def search_rel(model: str, ds: str) -> str:
    return ckpt_rel(model, ds, family_tag(SEARCH_FAMILY), SEARCH_SEED, "causal")


def score_match(model: str, ds: str, tag: str, k: int, track: str) -> str:
    kinds = "tnowretro" if track == "retro" else "(tfc|tnow)"
    return rf"^{kinds}\|{re.escape(ds)}\|{re.escape(tag)}_m{int(round(RATE * 100))}_s[0-9]+\|{re.escape(model)}@t{k}$"


def sched_spec(cfg: dict, k: int) -> dict:
    tags = [family_tag(m) for m in FAMILIES]
    cells = [(m, ds, tag) for m in CONTROLS for ds in SETS for tag in tags]
    train, score = [], []
    for m, ds, tag in cells:
        for track in TRACKS[m]:
            name = train_name(m, ds, tag, k, track)
            t = {"name": name, "family": "controls", "command": train_command(cfg, m, ds, tag, k, track),
                 "done": "{out}/" + ckpt_rel(m, ds, tag, k, track) + "/weights.pt"}
            if k == SEARCH_SEED and not is_search(tag, k, track):  # needs the (set, control)'s search settings
                t["after"] = [train_name(m, ds, family_tag(SEARCH_FAMILY), SEARCH_SEED, "causal")]
            train.append(t)
            score.append({"name": score_name(m, ds, tag, k, track), "units": f"{UNITS_DIR}/{RUN_ID}_{m}.json",
                          "match": score_match(m, ds, tag, k, track), "after": [name]})
    return {"name": f"S3_controls_seed{k}", "out": SPEC_OUT, "tasks": train + score}


# ---- cost (estimate, T4 GPU-h) -----------------------------------------------------------------------------------
def estimate(cfg: dict) -> dict:
    """Expected T4 GPU-h per spec and model from decision 9's per-cell rates [estimate]. Training = the rate minus its
    1,000 + 1,000 inference windows; an imputer's causal and two-sided fits take half each (R026b: equal s / epoch);
    seed 1 runs the search: 1 + N_TRIALS causal fits (random trials priced as the defaults). Scoring = the S3 units:
    T-fc windows x arms x mask seeds and T-now gaps x mask seeds ("all" priced as 5,000 windows; gaps at the cap)."""
    n_fam = len(FAMILIES)
    n_tfc_fam = n_fam - 1  # plain M0 has no T-fc unit
    out = {}
    for k in TRAIN_SEEDS:
        per = {}
        for m in CONTROLS:
            infer = sum(INFER_S_PER_1000[m].values()) / 3600  # 1,000 windows per track
            train = CELL_GPU_H[m] - infer
            extra = N_TRIALS if k == SEARCH_SEED else 0  # one search per (set, control): 10 extra causal fits
            causal = n_fam + extra  # fits per set
            t_set = train * ((causal + n_fam) / 2 if m in IMPUTERS else causal)
            s = 0.0
            for ds in SETS:
                nw = (cfg["blocks"][0].get("n_windows") or {}).get(ds) or _per(cfg["n_windows"], ds)
                nw = 5000 if nw == "all" else int(nw)
                ng = int(_per(cfg["tnow_onsets"], ds))
                rate = INFER_S_PER_1000[m]
                sec = ng * len(MASK_SEEDS) * n_fam * rate["causal"] / 1000
                if "tfc" in MODEL_TASKS[m]:
                    sec += nw * len(CORE_ARMS) * len(MASK_SEEDS) * n_tfc_fam * rate["causal"] / 1000
                if "retro" in rate:
                    sec += ng * len(MASK_SEEDS) * n_fam * rate["retro"] / 1000
                s += sec / 3600
            per[m] = {"train": round(t_set * len(SETS), 1), "score": round(s, 1)}
        out[f"seed{k}"] = {"models": per, "total": round(sum(v["train"] + v["score"] for v in per.values()), 1)}
    return out


# ---- units (needs the data: run where ``ensure`` works) ----------------------------------------------------------
def expand_units(units: list[dict], model: str) -> list[dict]:
    """One build_units unit -> one per training seed, with the checkpoint of its (set, family, seed, track)."""
    out = []
    for u in units:
        kind, ds, mid, m = u["config_id"].split("|")
        if m != model or kind not in ("tfc", "tnow", "tnowretro"):
            raise ValueError(f"unexpected unit {u['config_id']} for {model} (MC/MV/B4shared/leak units do not apply)")
        tag = mid.rsplit("_m", 1)[0]
        track = "retro" if kind == "tnowretro" else "causal"
        if track not in TRACKS[model]:
            raise ValueError(f"{u['config_id']}: {model} has no {track} checkpoint")
        for k in TRAIN_SEEDS:
            v = copy.deepcopy(u)
            v["config_id"] = f"{kind}|{ds}|{mid}|{model}@t{k}"
            v["payload"]["model_kwargs"] = {"checkpoint": f"{RUN_OUT_VAR}/{ckpt_rel(model, ds, tag, k, track)}"}
            if model in TAUS_OVERRIDE:
                v["payload"]["taus"] = list(TAUS_OVERRIDE[model])
            out.append(v)
    return out


def write_units(cfg: dict, build=None, write_refs=None, units_dir: Path | None = None) -> dict:
    """build_units.build per model -> expanded units files; the windows / onsets files via build_units.write_refs."""
    if build is None or write_refs is None:
        bu = _load("mnarfm_build_units", ROOT / "scripts" / "build_units.py")
        build, write_refs = build or bu.build, write_refs or bu.write_refs
    udir = Path(units_dir or ROOT / UNITS_DIR)
    udir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for m in CONTROLS:
        refs: dict = {}
        units = expand_units(build(cfg, m, refs), m)
        if refs:
            write_refs(cfg, refs)
        keys = [(u["run_id"], u["config_id"], u["shard_id"]) for u in units]
        if len(keys) != len(set(keys)):
            raise SystemExit(f"{m}: a (run_id, config_id, shard) repeats")
        (udir / f"{RUN_ID}_{m}.json").write_text(json.dumps(units), encoding="utf-8")
        counts[m] = len(units)
        print(f"{udir / f'{RUN_ID}_{m}.json'}: {len(units)} units", file=sys.stderr)
    return counts


# ---- files ----------------------------------------------------------------------------------------------------------
class _NoAlias(yaml.SafeDumper):
    """No &id anchors for shared lists (the split of the two D10 views)."""

    def ignore_aliases(self, data):
        return True


def dump(obj, **kw) -> str:
    return yaml.dump(obj, Dumper=_NoAlias, sort_keys=False, **kw)


HEADER = ("# Generated by scripts/make_s3_controls.py (S3 trained controls; plan.md §7.4, §19 G2 decisions 9 and 12). "
          "Do not edit by hand: change the generator and regenerate.\n")


def render(main_path: Path | None = None):
    """(files {path: text}, scoring config, main config or None, cost estimate)."""
    main_cfg = yaml.safe_load(main_path.read_text(encoding="utf-8")) if main_path else None
    cfg = scoring_config(main_cfg)
    src = f"# Geometry and seeds: {main_path.relative_to(ROOT).as_posix() if main_path else 'fallback values (no R031_S3 main config found)'}\n"
    est = estimate(cfg)
    cost = "".join(f"#   seed {k[4:]}: {v['total']} T4 GPU-h (" + ", ".join(
        f"{m} {c['train']} train + {c['score']} score" for m, c in v["models"].items()) + ")\n" for k, v in est.items())
    files = {CONFIG: HEADER + src + dump(cfg, width=120)}
    for k in TRAIN_SEEDS:
        spec = sched_spec(cfg, k)
        n_tr = sum(1 for t in spec["tasks"] if "command" in t)
        head = (HEADER + src + f"# Training seed {k}: {n_tr} training tasks, then {len(spec['tasks']) - n_tr} scoring tasks "
                f"(units {UNITS_DIR}/{RUN_ID}_<model>.json, built by `make_s3_controls.py units`).\n"
                f"# Expected cost [estimate from decision 9's rates]: {est[f'seed{k}']['total']} T4 GPU-h\n")
        files[SCHED_DIR / f"S3_controls_seed{k}.yaml"] = head + dump(spec, width=1000,
                                                                              default_flow_style=None)
    return files, cfg, main_cfg, est


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="?", default="configs", choices=["configs", "units"])
    ap.add_argument("--main-config", default=None, help="the main S3 grid config (default: configs/v2/S3_*.yaml with "
                                                          f"run_id {MAIN_RUN_ID}, if any)")
    a = ap.parse_args(argv)
    main_path = Path(a.main_config).resolve() if a.main_config else find_main_config()
    if a.what == "units":
        os.chdir(ROOT)  # build_units reads data_dir / mask_dir and writes the refs files relative to the repository
        cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
        write_units(cfg)
        return 0
    files, cfg, main_cfg, est = render(main_path)
    if main_cfg is not None:
        bad = geometry_mismatches(cfg, main_cfg)
        if bad:
            raise SystemExit("controls geometry differs from the main grid:\n  " + "\n  ".join(bad))
    else:
        print("no R031_S3 main config found: fallback geometry and seeds (regenerate once it exists)", file=sys.stderr)
    for p, text in files.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        print(f"wrote {p.relative_to(ROOT).as_posix()}", file=sys.stderr)
    for k, v in est.items():
        print(f"{k}: {v['total']} T4 GPU-h {v['models']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
