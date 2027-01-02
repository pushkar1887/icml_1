"""Write the S3 grid (plan.md §11 S3 row; gate G2 closed by Pushkar 2027-01-02, §19). Masks come from the frozen V2 bank
(R018b); nothing new is masked.

    python scripts/make_s3_configs.py             # configs/v2/S3.yaml (R031_S3), configs/v2/S3_tabpfn.yaml (R031t_S3) and
                                                  # the lab server's scheduler specs configs/sched/S3_seed{0,1,2}.yaml
    python scripts/make_s3_configs.py --project   # also the GPU-h projection per block, model and executor (no data read)
    python scripts/make_s3_configs.py --l22       # after prepare.yml built the units: units/v2/<run>_<model>_l22.json

The grid is the S2 pilot's blocks (scripts/make_s2_configs.py, R024) at S3 scale on all 12 sets (D8 as both views), plus
the H13 holdout / fresh files (R027 block B's six files) and L22 leak units (R027's rule). Decisions encoded (plan.md §19
unless named):
* mask seeds 0, 1, 2 on every block (decision 12; §7.3 "Seeds"); M1 is deterministic and exists at seed 0 only (bank);
* S3's window / gap / unit seeds are "V2": the seeds of the bank configs (make_v2_configs.py), whose mask diagnostics
  (empty contexts, tail shares, the S0 stress labels) were computed on exactly these windows; S2 ("V2-S2") and R027
  ("V2-R027") drew their own "independently of S3's ("V2")" (make_s2_configs.py);
* windows: 5,000 or the set's cap, D8 every window; D1's primary T-fc block 10,000 (a nested superset of D1's 5,000;
  build_units ``n_windows`` in a block), D1's other blocks 5,000 (decisions 2 revised and 2b);
* T-now: ceil(5,000 / 3) = 1,667 onsets per mask, i.e. "H2 onsets stay at 5,000 pooled over seeds" (decision 12);
  s2_precision.py counts its target onsets pooled over the mask seeds; TabPFN-TS 500 per mask (decision 13);
* models: the 7 forecasting TSFMs, TS-ICL (T-now and two-sided only), the four causal classical baselines and
  linear-interp (two-sided only); MC: Chronos-2, t0, TS-ICL (§2.3 input modes; decision 7 removed Moirai 2.0; R027_MC);
  MV: Chronos-2 and t0 jointly (R027_MV), with TiRex, Sundial and Moirai 2.0 as the channel-independent references named
  by §2.3 and decision 7; B4-full once per window (decision 8, ``b4_shared``);
* Sundial's B0-LI arms are dropped: its own missing path is tasks.interp_fill (models/sundial.py), so they would repeat
  B0 exactly (V1 S3 did the same: configs/v1/S3_b1.yaml);
* H13: the nine primary masks (m = 30%) on the six holdout / fresh files (decision 10a dropped D11's fresh period), the
  arms its endpoints need (H2a/H2b: T-now; H1a and H3: A, B, C, D) (§2.4 H13);
* the exploratory T-fc dose response (S3 row; §2.3 "T-now and T-fc on every set"; H2c's note; §12.3; the cut list is
  suspended, §11.3): M2a up / down / polar, m 10% and 30%, every b of {0, 0.5, 1, 1.5, 3, inf} not run with T-fc arms
  elsewhere, arms A (shared), B, D as the b = 1.5 anchors, every T-fc model, last in each seed (orchestrator 2027-01-02);
* seasonal naive: one cycle of the physical period, D3 the lunar day (25 h), D12 season = H (no cycle; SEASON_NOTE);
* run order (decision 11, §19 2027-01-02): seed by seed; within a seed L22 units first, then the primary block on every
  set, then the other blocks (BLOCK_ORDER); within a block the fastest model first (rates in configs/v2/S3_executors.yaml,
  which also says which executor runs which model: moving a model is one line there, then rerun this script and
  scripts/s3_kaggle_parts.py).
"""

from __future__ import annotations

import argparse
import contextlib
import io as io_
import json
import math
import re
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import make_s2_configs as s2  # noqa: E402
from make_masks import mask_id  # noqa: E402

OUT = ROOT / "configs" / "v2" / "S3.yaml"
OUT_TABPFN = ROOT / "configs" / "v2" / "S3_tabpfn.yaml"
EXECUTORS = ROOT / "configs" / "v2" / "S3_executors.yaml"
SCHED = ROOT / "configs" / "sched"
RUN_ID, RUN_TABPFN = "R031_S3", "R031t_S3"
SEED = "V2"
MASK_SEEDS = [0, 1, 2]
TNOW_ONSETS = math.ceil(5000 / len(MASK_SEEDS))  # 1,667 per mask: 5,000 pooled over the three seeds
TABPFN_ONSETS = 500
D1_PRIMARY_WINDOWS = 10000
INF = s2.INF

SETS = list(s2.R027_SETS)  # the 12 sets, D8 as both views (ETTm1 at H = 96 primary, ETTh1 at H = 24 beside it)
HOLDOUTS = list(s2.R027_HOLDOUTS)
TSFM_FC = ["chronos2", "tirex", "timesfm2.5", "moirai2", "sundial", "t0", "chronos3-small"]
TSICL = "ts-icl"
CLASSICAL = list(s2.R027_CLASSICAL)
RETRO = "linear-interp"
U_MODELS = TSFM_FC + [TSICL] + CLASSICAL
MC_MODELS = ["chronos2", "t0", TSICL]
MV_MODELS = ["chronos2", "t0", "tirex", "sundial", "moirai2"]
MODELS = U_MODELS + [RETRO]
TFC_MODELS = TSFM_FC + CLASSICAL  # every model of the grid with a T-fc path (TS-ICL and linear-interp have none)
HOLDOUT_ARMS = ["B4-full", "B0-m0", "B0-m0b", "B0-mnar"]  # A, B, C, D (H1a = D - C; H3: D vs B and D vs C)
TFC_SWEEP_ARMS = list(s2.ANCHOR_ARMS["M2a-up"])  # A (shared), B, D: the b = 1.5 anchors' arms (orchestrator 2027-01-02)
# seasonal naive: one cycle of the set's physical period at its sampling rate (a day; D10 a business week). D3 the lunar
# day, 25 h (calibration-period autocorrelation, median of the 30 stations: 0.93 at 25 h against 0.87 at 24 h; 28 of 30
# stations higher at 25). D12 has no cycle, so season = H (60): a last-window repeat, labelled as such in tables.
S3_SEASON = {**s2.R027_SEASON, "d03_coops": 25, "d03_coops_holdout": 25, "d12_skab": s2.v2._per(s2.v2.H, "d12_skab")}
SEASON_NOTE = """\
# seasonal-naive seasons (orchestrator 2027-01-02): one cycle of the set's physical period at its sampling rate (a day; D10
# a business week). D3 and its holdout: 25 h, the lunar day: on D3's calibration period the median over the 30 stations of
# the lag-k autocorrelation is 0.93 at 25 h against 0.87 at 24 h (0.87 at 12 h), and 28 of 30 stations are higher at 25 h
# than at 24 h. D12: no cycle (1 s valve runs: its anomaly-free recordings share no autocorrelation peak, and Current,
# Pressure and Voltage have lag-1 autocorrelation <= 0.11), so season = H = 60: D12's seasonal-naive rows are a last-window
# repeat and are labelled as such in tables.
"""
# priority of the blocks within one seed (decision 11 fixes "primary first"; then the confirmatory classes of §2.3: m = 10%,
# the H2c sweep, H13's independent data, H12's MC / MV; then the reproduction, the robustness rows and, last, the
# exploratory T-fc dose response; orchestrator 2027-01-02)
BLOCK_ORDER = ["primary", "m10", "sweep", "holdouts", "mc", "mv", "anchors", "durations", "other", "tfcsweep"]


def _blk(key: str, name: str, datasets, mechanisms, rates, seeds, models, tasks, **kw) -> dict:
    return {"key": key, "name": name, "datasets": list(datasets), "mechanisms": mechanisms, "rates": rates,
            "seeds": seeds, "models": list(models), "tasks": tasks, **kw}


def main_blocks() -> list[dict]:
    tag, CORE, S = s2.tag, s2.CORE, MASK_SEEDS
    panel_sets = [d for d in SETS if d in s2.PANELS]
    mv_sets = [d for d in SETS if d in s2.MV_SETS]
    hold_arms = {tag(m): HOLDOUT_ARMS for m in s2.PRIMARY if m["name"] != "M0"}
    m10_sweep = [s2.m2a(d, b) for b in (0.0, 0.5, 1.5, 3.0, INF) for d in s2.DIRS + ["balanced"]]
    out = [
        _blk("primary", "P1 primary m30", SETS, s2.PRIMARY, [0.3], S, MODELS, ["tfc", "tnow", "tnow_retro"],
             arms=s2.P1_ARMS, tnow_arms=s2.P1_TNOW, n_windows={"d01_camelsh": D1_PRIMARY_WINDOWS}),
        _blk("m10", "P1b primary m10", SETS, s2.PRIMARY, [0.1], S, U_MODELS, ["tfc", "tnow"],
             arms={tag(m): CORE for m in s2.PRIMARY if m["name"] != "M0"}),
        # H2c (§2.4): T-now at m in {10, 30}%, b in {0, 0.5, 1, 1.5, 3, inf}; b = 1 is in P1 / P1b, b = 1.5 at m = 30% in
        # the anchors for up / down / polar
        _blk("sweep", "P4 b sweep m30 (T-now)", SETS, s2.SWEEP + [s2.m2a("balanced", 1.5)], [0.3], S, U_MODELS, ["tnow"]),
        _blk("sweep", "P4 b sweep m10 (T-now)", SETS, m10_sweep, [0.1], S, U_MODELS, ["tnow"]),
        _blk("holdouts", "H13 holdout / fresh files", HOLDOUTS, s2.PRIMARY, [0.3], S, U_MODELS, ["tfc", "tnow"],
             arms=hold_arms),
        _blk("mc", "P5 MC", panel_sets, s2.MC_MECHS, [0.3], S, MC_MODELS, ["tfc", "tnow"],
             arms={tag(m): s2.MC_TFC for m in s2.MC_MECHS}, tnow_arms={tag(m): s2.MC_TNOW for m in s2.MC_MECHS}),
        _blk("mv", "P6 MV", mv_sets, [s2.m2a(d, 1.0) for d in s2.DIRS], [0.3], S, MV_MODELS, ["tfc"], mode="MV",
             arms={tag(s2.m2a(d, 1.0)): s2.MV_ARMS for d in s2.DIRS}),
        _blk("anchors", "P4b b = 1.5 anchors", SETS, s2.ANCHORS, [0.3], S, U_MODELS, ["tfc", "tnow"],
             arms=s2.ANCHOR_ARMS),
    ]
    for has_native in (True, False):  # the duration list depends on an empirical (native-gap) pool
        group = [d for d in SETS if (s2.base_name(d) in s2.v2.DUR_SPAN) == has_native]
        mechs = s2.durations(group[0])
        out.append(_blk("durations", "P2 durations" + (" (+ empirical)" if has_native else ""), group, mechs, [0.3], S,
                        U_MODELS, ["tfc", "tnow"], arms={tag(m): CORE for m in mechs}))
    robust = [m for m in s2.ROBUST if m["name"] != "M1"]
    m1 = [m for m in s2.ROBUST if m["name"] == "M1"]
    p3_arms = ["B4-full", "B0-m0", "B0-m0b", "B0-mnar"]
    out.append(_blk("other", "P3 other mechanisms", SETS, robust, [0.3], S, U_MODELS, ["tfc", "tnow"],
                    arms={tag(m): p3_arms for m in robust}))
    out.append(_blk("other", "P3 M1 (deterministic: seed 0)", SETS, m1, [0.3], [0], U_MODELS, ["tfc", "tnow"],
                    arms={tag(m): p3_arms for m in m1}))
    # exploratory T-fc dose response (S3 row, §2.3 strengths, H2c note, §12.3; orchestrator 2027-01-02): M2a up / down /
    # polar at every b in {0, 0.5, 1, 1.5, 3, inf} that no other block runs with T-fc arms (b = 1 is in P1 / P1b, b = 1.5
    # at m = 30% in the anchors), every T-fc model, the anchors' arms; its T-now is in the sweep above. Two build blocks,
    # one per rate (b = 1.5 only at m = 10%), one block key and one spec task per model
    for rate, bs in ((0.3, (0.0, 0.5, 3.0, INF)), (0.1, (0.0, 0.5, 1.5, 3.0, INF))):
        mechs = [s2.m2a(d, b) for b in bs for d in s2.DIRS]
        out.append(_blk("tfcsweep", f"T-fc b sweep (exploratory) m{int(rate * 100)}", SETS, mechs, [rate], S, TFC_MODELS,
                        ["tfc"], arms={tag(m): TFC_SWEEP_ARMS for m in mechs}))
    return out


def _common(run_id: str, n_onsets: int) -> dict:
    cfg = s2._r027_common(run_id, SEED, SETS + HOLDOUTS, {"default": 5000, "d08_ett@ETTh1": "all",
                                                           "d08_ett@ETTm1": "all"}, {"default": n_onsets})
    cfg["model_kwargs"] = {"seasonal-naive": {"season": {**{d: s2.v2._per(S3_SEASON, d) for d in SETS + HOLDOUTS},
                                                         "default": 24}}}
    return cfg


def config() -> dict:
    cfg = _common(RUN_ID, TNOW_ONSETS)
    cfg["unit_refs"] = "per_dataset"  # one onsets file would be ~72 MB (> 50 MB, rule 9): one file per set (build_units)
    cfg["model_tasks"] = {TSICL: ["tnow", "tnow_retro"], RETRO: ["tnow_retro"]}
    cfg["arms_drop"] = {"sundial": ["B0LI-mnar", "B0LI-m0", "B0LI-m0b"]}
    cfg["blocks"] = main_blocks()
    return cfg


def config_tabpfn() -> dict:
    """Decision 13: the 9 primary masks (b = 1, m = 30%), 3 mask seeds, all 12 sets, 500 gaps per mask, the ``mnar``
    history (T-now's default arm) and the two-sided track; nothing else."""
    cfg = _common(RUN_TABPFN, TABPFN_ONSETS)
    cfg["datasets"] = list(SETS)
    cfg["model_tasks"] = {"tabpfn-ts": ["tnow", "tnow_retro"]}
    cfg.pop("model_kwargs")
    cfg.pop("panels")  # no MC / MV arm: D3's panel would only fetch its shadow file
    cfg["blocks"] = [_blk("primary", "TabPFN-TS primary m30", SETS, s2.PRIMARY, [0.3], MASK_SEEDS, ["tabpfn-ts"],
                          ["tnow", "tnow_retro"])]
    return cfg


def missing_masks(cfg: dict) -> tuple[int, list[str]]:
    """(pairs checked, masks absent from the frozen bank): every (dataset, mask) the config names needs its json in git."""
    n, missing = 0, []
    for b in cfg["blocks"]:
        for ds in b["datasets"]:
            for mech in b["mechanisms"]:
                for m in b["rates"]:
                    for s in b["seeds"]:
                        p = ROOT / cfg["mask_dir"] / s2.base_name(ds) / f"{mask_id(mech, m, s)}.json"
                        n += 1
                        if not p.exists():
                            missing.append(str(p.relative_to(ROOT)).replace("\\", "/"))
    return n, sorted(set(missing))


# --- executors, files and the scheduler specs ----------------------------------------------------------------------------
def load_executors(path: Path = EXECUTORS) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def per_ds(v, ds):
    return v.get(ds, v.get(ds.split("@", 1)[0], v.get("default"))) if isinstance(v, dict) else v


def rate(ex: dict, executor: str, model: str, kind: str, ds: str) -> float | None:
    """Seconds per 1,000 listed window-arm passes (configs/v2/S3_executors.yaml); a leak unit uses its inner kind."""
    r = ((ex.get("rates") or {}).get(executor) or {}).get(model) or {}
    v = r.get(kind)
    return None if v is None else float(per_ds(v, ds))


def speed_key(ex: dict, executor: str, model: str) -> float:
    r = ((ex.get("rates") or {}).get(executor) or {}).get(model) or {}
    vals = [per_ds(r[k], "default") for k in ("tfc", "tnow", "tnowretro") if k in r]
    return float(vals[0]) if vals else float("inf")


def stem(model: str) -> str:
    return model.replace(".", "")  # prepare.yml: units/v2/<RUN_ID>_${m//./}.json


def units_file(run_id: str, model: str) -> str:
    return f"units/v2/{run_id}_{stem(model)}.json"


def l22_file(run_id: str, model: str) -> str:
    return f"units/v2/{run_id}_{stem(model)}_l22.json"


def kinds_of(cfg: dict, blk: dict, model: str) -> list[str]:
    """The config_id kinds a block gives a model (build_units: TASK_OF and the plain / ``+`` split of the arms)."""
    allowed = set((cfg.get("model_tasks") or {}).get(model, ["tfc", "tnow"]))
    tasks = [t for t in blk.get("tasks", ["tfc", "tnow"]) if t in allowed]
    tags = {mask_id(m, 0.3, 0).rsplit("_m", 1)[0] for m in blk["mechanisms"]}
    out = []
    if "tfc" in tasks:
        if blk.get("mode") == "MV":
            out.append("tfcmv")
        else:
            arms = [(blk.get("arms") or {}).get(t) for t in tags]
            if any(a is None or any("+" not in x for x in a) for a in arms):
                out.append("tfc")
            if any(a and any("+" in x for x in a) for a in arms):
                out.append("tfcmc")
    if "tnow" in tasks:
        arms = [(blk.get("tnow_arms") or {}).get(t) for t in tags]
        if any(a is None or any("+" not in x for x in a) for a in arms):
            out.append("tnow")
        if any(a and any("+" in x for x in a) for a in arms):
            out.append("tnowmc")
    if "tnow_retro" in tasks:
        out.append("tnowretro")
    return out


def _alt(items) -> str:
    return "(?:" + "|".join(re.escape(x) for x in sorted(set(items))) + ")"


def block_regex(cfg: dict, key: str, seed: int, model: str | None) -> str | None:
    """A ``re.search`` pattern on config_id selecting the units of every block ``key`` at mask seed ``seed`` (and, at
    seed 0, the set's B4shared units in the block that owns its windows: primary for the 12 sets, holdouts for theirs).
    ``model`` None matches any model (used to classify units); else only that model's ids."""
    alts, b4_sets = [], set()
    for blk in cfg["blocks"]:
        if blk["key"] != key or (model is not None and model not in blk["models"]):
            continue
        kinds = kinds_of(cfg, blk, model) if model is not None else sorted(
            {k for m in blk["models"] for k in kinds_of(cfg, blk, m)})
        if "tfc" in kinds and key in ("primary", "holdouts") and seed == 0:
            b4_sets |= set(blk["datasets"])
        if seed not in blk["seeds"] or not kinds:
            continue
        tags = [mask_id(mech, m, seed) for mech in blk["mechanisms"] for m in blk["rates"]]
        alts.append(f"{_alt(kinds)}\\|{_alt(blk['datasets'])}\\|{_alt(tags)}")
    if b4_sets and cfg.get("b4_shared"):
        alts.append(f"tfc\\|{_alt(b4_sets)}\\|B4shared")
    if not alts:
        return None
    tail = re.escape(model) if model is not None else "[^|]+"
    return f"^(?:{'|'.join(alts)})\\|{tail}$"


LEAK_REGEX = r"^leak\|[^|]+\|[^|]+\|{model}$"


def seed_of(config_id: str) -> int:
    """Mask seed of a unit: its mask tag's _s<k>; B4shared and L22 units run with seed 0."""
    kind, _, mid, _ = config_id.split("|", 3)
    if mid == "B4shared" or kind == "leak":
        return 0
    return int(re.search(r"_s(\d+)$", mid).group(1))


def block_classifier(cfg: dict):
    """config_id -> block key ("l22" for leak units), from the same patterns as the specs (any model); raises if no
    block, or more than one, matches."""
    seeds = sorted({s for b in cfg["blocks"] for s in b["seeds"]})
    pats = {(k, s): re.compile(rx) for k in BLOCK_ORDER for s in seeds if (rx := block_regex(cfg, k, s, None))}

    def block_of(config_id: str) -> str:
        if config_id.startswith("leak|"):
            return "l22"
        s = seed_of(config_id)
        hits = [k for (k, s2_), p in pats.items() if s2_ == s and p.search(config_id)]
        if len(hits) != 1:
            raise ValueError(f"{config_id}: matches blocks {hits}")
        return hits[0]
    return block_of


def scheduler_models(cfg: dict, ex: dict) -> list[str]:
    """Models of this config that run under the scheduler, fastest first (the executor's rates)."""
    names = {e for e, spec in ex["executors"].items() if spec.get("kind") == "scheduler"}
    grid = {m for b in cfg["blocks"] for m in b["models"]}
    ms = [m for m, e in ex["models"].items() if e in names and m in grid]
    return sorted(ms, key=lambda m: (speed_key(ex, ex["models"][m], m), m))


def spec(cfg: dict, ex: dict, seed: int) -> dict:
    """One seed's scheduler spec (scripts/sched.py): tasks in priority order, each a units file and a config_id regex."""
    ms = scheduler_models(cfg, ex)
    tasks = []
    if seed == 0:
        tasks += [{"name": f"l22/{m}", "units": l22_file(cfg["run_id"], m), "match": LEAK_REGEX.format(model=re.escape(m))}
                  for m in ms]
    for key in BLOCK_ORDER:
        for m in ms:
            rx = block_regex(cfg, key, seed, m)
            if rx:
                tasks.append({"name": f"{key}/{m}", "units": units_file(cfg["run_id"], m), "match": rx})
    out = {e: s for e, s in ex["executors"].items() if s.get("kind") == "scheduler"}
    return {"name": f"S3_seed{seed}", "out": next(iter(out.values())).get("out", "S3"), "tasks": tasks}


# --- data-free unit build (projection, tests) ---------------------------------------------------------------------------
def load_caps() -> dict:
    caps = {}
    for f in ("results/v2/tables/S2/R024/caps.csv", "results/v2/tables/S2/R027/caps.csv"):
        for line in (ROOT / f).read_text(encoding="utf-8").splitlines()[1:]:
            ds, cap = line.split(",")[:2]
            caps[ds] = int(cap)
    return caps


def onset_estimate() -> callable:
    """Onsets a mask offers (a T-now cap above this draws all of them): R024's count where it stayed below R024's cap
    (1,000 on the pilot sets, 300 on the others; then it is every onset the mask has, seed 0-2 minimum), else unknown
    (returns None: the caller's cap). An upper bound on sets with few gaps (D6, D7, D8, D10, D12, the holdouts)."""
    pilot = {"d01_camelsh", "d02_aqs", "d05_penmanshiel", "d08_ett", "d11_pemsbay"}
    seen = {}
    for f, tag_at in (("units/v2/R024_S2_onsets.json", None), ("units/v2/R024b_S2_onsets.json", "@ETTh1")):
        for k, v in json.loads((ROOT / f).read_text(encoding="utf-8")).items():
            if k.endswith("#panel"):
                continue
            m = re.match(r"data/masks/v2/([^/]+)/(.+)_s\d+\.parquet(@\w+)?$", k)
            base, tg, view = m.group(1), m.group(2), m.group(3) or tag_at or ""
            cap = 1000 if base in pilot else 300
            if len(v) < cap:
                key = (base + (view if base == "d08_ett" else ""), tg)
                seen[key] = min(seen.get(key, len(v)), len(v))

    def est(ds: str, mid: str):
        tg = re.sub(r"_s\d+$", "", mid)
        for key in ((ds, tg), (ds.split("@")[0], tg)):
            if key in seen:
                return seen[key]
        return None
    return est


@contextlib.contextmanager
def dry_build(caps: dict, onsets=None, default_cap: int = 5000):
    """``build_units.build`` without data: loaders patched, everything else real (config ids, arms, shards, refs keys).
    A set offers ``caps[ds]`` eligible windows; a mask offers ``onsets(ds, mask_id)`` onsets (None: as many as asked)."""
    import build_units as bu
    from mnarfm.windows import Window

    state = {}
    real_filter, real_panel = bu.entity_filter, bu.panel_map

    def entity_filter(cfg, ds, meta_path):
        state["ds"] = ds
        return real_filter(cfg, ds, meta_path)

    def load_series(path):
        meta = json.loads(Path(path).with_suffix(".json").read_text(encoding="utf-8"))
        return [np.zeros(2) for _ in range(int(meta["n_entities"]))]

    def sample_windows(ys, L, H, split, stride, n_windows, seed, min_target_obs=1.0, entities=None):
        ents = list(range(len(ys))) if entities is None else list(entities)
        cap = caps.get(state["ds"], default_cap)
        cands = [Window(ents[k % len(ents)], 10**7 + k, L, H) for k in range(cap)]
        return cands if n_windows is None else cands[: int(n_windows)]

    def gap_onsets(rec, ys, L, split, cap, seed, entities=None, ctx_lo=0):
        ents = list(range(len(ys))) if entities is None else list(entities)
        avail = onsets(state["ds"], seed[1]) if onsets else None
        n = int(cap) if avail is None else min(int(cap), int(avail))
        return [[ents[k % len(ents)], 10**7 + k, 1] for k in range(n)]

    def panel_map(cfg, ds, ys, meta_path):
        spec = (cfg.get("panels") or {}).get(ds)
        if spec is not None and spec["kind"] == "nearest":
            k, n = int(spec.get("k", 7)), len(ys)
            return {"file": None, "of": {str(e): [(e + j) % n for j in range(1, k + 1)] for e in range(n)}}
        return real_panel(cfg, ds, ys, meta_path)

    with contextlib.ExitStack() as st:
        st.enter_context(contextlib.redirect_stderr(io_.StringIO()))  # build's per-set window counts
        for name, fn in (("ensure", lambda *a, **k: None), ("ensure_mask", lambda *a, **k: None),
                         ("entity_filter", entity_filter), ("sample_windows", sample_windows),
                         ("gap_onsets", gap_onsets), ("panel_map", panel_map)):
            st.enter_context(mock.patch.object(bu, name, fn))
        st.enter_context(mock.patch.object(bu.io, "load_series", load_series))
        st.enter_context(mock.patch.object(bu.io, "load_mask", lambda p, ys: [np.ones(2, bool) for _ in ys]))
        yield bu


def leak_units(units: list[dict], model: str) -> list[dict]:
    """L22 (§5.4; R027's rule, scripts/make_r027_extra_units.py): the shard-0 U-mode T-fc, T-now and two-sided units of
    mask M2a-up (b = 1, m = 30%, seed 0), each run three times; TabPFN-TS only on R027's four sets."""
    import make_r027_extra_units as r027

    return r027.leak_units(units, model)


def passes(unit: dict) -> int:
    """Listed window-arm passes of a unit without reading its refs file (s2_precision.unit_passes' count)."""
    kind, p = unit["config_id"].split("|")[0], unit["payload"]
    reps = 1
    if kind == "leak":
        kind, reps = p["inner_task"].replace("_", ""), 3
    spec_ = p["windows"] if "windows" in p else p["onsets"]
    n = spec_["hi"] - spec_["lo"] if isinstance(spec_, dict) else len(spec_)
    n_arms = 1 if kind == "tnowretro" else len(p["arms"]) if "arms" in p else \
        {"tfc": 6, "tfcmc": 6, "tfcmv": 3, "tnow": 1, "tnowmc": 1}[kind]
    return n * n_arms * reps


def unit_seconds(unit: dict, ex: dict, executor: str) -> float:
    """Worker-seconds of a unit at the executor's rates (a leak unit at its inner task's rate)."""
    kind, ds, _, model = unit["config_id"].split("|", 3)
    if kind == "leak":
        kind = unit["payload"]["inner_task"].replace("_", "")
    r = rate(ex, executor, model, kind, ds)
    if r is None:
        raise KeyError(f"no {executor} rate for {model} {kind} (configs/v2/S3_executors.yaml)")
    return passes(unit) * r / 1000


def dry_units(cfg: dict, models=None, caps=None, onsets=None) -> dict[str, list[dict]]:
    """{model: units (incl. L22)} of ``cfg`` built without data."""
    caps = load_caps() if caps is None else caps
    out = {}
    with dry_build(caps, onsets) as bu:
        for m in models or sorted({m for b in cfg["blocks"] for m in b["models"]}):
            refs = {}
            us = bu.build(cfg, m, refs)
            out[m] = us + leak_units(us, m)
            out.setdefault("_refs", {})[m] = refs
    return out


# --- projection ---------------------------------------------------------------------------------------------------------
def projection(cfg: dict, ex: dict, units: dict) -> list[dict]:
    """Rows (block, model, executor, units, passes, T4-equivalent GPU-h, executor GPU-h)."""
    rows, block_of = [], block_classifier(cfg)
    for model, us in units.items():
        if model.startswith("_"):
            continue
        executor = ex["models"][model]
        agg = {}
        for u in us:
            b = block_of(u["config_id"])
            a = agg.setdefault(b, [0, 0, 0.0, 0.0])
            a[0] += 1
            a[1] += passes(u)
            a[2] += unit_seconds(u, ex, "kaggle") / 3600
            own = executor if executor in (ex.get("rates") or {}) else "kaggle"
            try:
                a[3] += unit_seconds(u, ex, own) / 3600
            except KeyError:
                a[3] += unit_seconds(u, ex, "kaggle") / 3600
        for b, (n, p, t4, own) in agg.items():
            rows.append({"block": b, "model": model, "executor": executor, "units": n, "passes": p, "t4_gpu_h": t4,
                         "own_gpu_h": own})
    return rows


def _table(rows, by, val="t4_gpu_h", scale=1.0) -> str:
    acc = {}
    for r in rows:
        k = r[by]
        acc[k] = acc.get(k, 0.0) + r[val] * scale
    w = max(len(str(k)) for k in acc)
    return "\n".join(f"  {k:<{w}}  {v:9.1f}" for k, v in sorted(acc.items(), key=lambda kv: -kv[1]))


def _matrix(rows, scale) -> str:
    blocks = [b for b in BLOCK_ORDER + ["l22"] if any(r["block"] == b for r in rows)]
    models = sorted({r["model"] for r in rows}, key=lambda m: -sum(r["t4_gpu_h"] for r in rows if r["model"] == m))
    cell = {(r["block"], r["model"]): r["t4_gpu_h"] * scale for r in rows}
    head = f"  {'model':<15}" + "".join(f"{b:>10}" for b in blocks) + f"{'total':>10}"
    lines = [head]
    for m in models:
        vals = [cell.get((b, m), 0.0) for b in blocks]
        lines.append(f"  {m:<15}" + "".join(f"{v:10.1f}" for v in vals) + f"{sum(vals):10.1f}")
    tot = [sum(cell.get((b, m), 0.0) for m in models) for b in blocks]
    lines.append(f"  {'total':<15}" + "".join(f"{v:10.1f}" for v in tot) + f"{sum(tot):10.1f}")
    return "\n".join(lines)


def grid_table(cfg: dict, units: dict) -> str:
    """Per block: sets, masks (mechanism x rate), seeds, config kinds, models, units and listed window-arm passes."""
    block_of = block_classifier(cfg)
    acc = {}
    for m, us in units.items():
        if m.startswith("_"):
            continue
        for u in us:
            a = acc.setdefault(block_of(u["config_id"]), {"units": 0, "passes": 0, "models": set(), "kinds": set()})
            a["units"] += 1
            a["passes"] += passes(u)
            a["models"].add(m)
            a["kinds"].add(u["config_id"].split("|")[0] + ("(B4)" if "|B4shared|" in u["config_id"] else ""))
    lines = [f"  {'block':<10}{'sets':>5}{'masks':>7}{'seeds':>6}{'models':>7}{'units':>10}{'window-arms':>14}  kinds"]
    for k in BLOCK_ORDER + ["l22"]:
        if k not in acc:
            continue
        bl = [b for b in cfg["blocks"] if b["key"] == k]
        sets = len({d for b in bl for d in b["datasets"]})
        masks = len({(mask_id(mech, r, 0).rsplit("_s", 1)[0]) for b in bl for mech in b["mechanisms"] for r in b["rates"]})
        seeds = "/".join(str(len(b["seeds"])) for b in bl) if bl else "1"
        a = acc[k]
        lines.append(f"  {k:<10}{sets or '':>5}{masks or '':>7}{seeds:>6}{len(a['models']):>7}{a['units']:>10,}"
                     f"{a['passes']:>14,}  {','.join(sorted(a['kinds']))}")
    return "\n".join(lines)


def print_projection(cfg: dict, cfg_t: dict, ex: dict) -> None:
    import build_units as bu

    est = onset_estimate()
    units = dry_units(cfg, onsets=est)
    tab = dry_units(cfg_t, onsets=est)
    sess = ex["kaggle"]["startup"] / ex["kaggle"]["workers"]  # session-h per worker-h on a T4 x2 Kaggle session
    main_rows = projection(cfg, ex, units)
    rows = main_rows + [{**r, "block": "tabpfn " + r["block"]} for r in projection(cfg_t, ex, tab)]
    print("\nProjection, T4-equivalent session-h (GPU-h / 2 x 1.05), listed arms, onsets an upper bound on small sets.")
    print(" R031_S3 blocks (units and passes: every model; onsets as estimated):\n" + grid_table(cfg, units))
    print(" R031t_S3:\n" + grid_table(cfg_t, tab))
    print(" R031_S3 block x model:\n" + _matrix(main_rows, sess))
    print(" by executor (all runs, T4 rates):\n" + _table(rows, "executor", scale=sess))
    tsfm = [r for r in main_rows if r["model"] in TSFM_FC + [TSICL]]
    print(f" the 8 TSFMs (s3_budget.py --decided's scope): {sum(r['t4_gpu_h'] for r in tsfm) * sess:.0f} session-h "
          f"(of which holdouts {sum(r['t4_gpu_h'] for r in tsfm if r['block'] == 'holdouts') * sess:.0f}, "
          f"L22 {sum(r['t4_gpu_h'] for r in tsfm if r['block'] == 'l22') * sess:.0f})")
    by_kind = {}
    for m in TSFM_FC + [TSICL]:
        for u in units[m]:
            k = u["config_id"].split("|")[0]
            k = "B4shared" if "|B4shared|" in u["config_id"] else k
            by_kind[k] = by_kind.get(k, 0.0) + unit_seconds(u, ex, "kaggle") / 3600 * sess
    print(" the 8 TSFMs by kind: " + ", ".join(f"{k} {v:.0f}" for k, v in sorted(by_kind.items(), key=lambda kv: -kv[1])))
    sizes = {m: len(json.dumps(us)) / 1e6 for m, us in units.items() if not m.startswith("_")}
    print(f" largest units file ~{max(sizes.values()):.0f} MB ({max(sizes, key=sizes.get)}; the limit is 50 MB)")
    srv = [r for r in rows if r["executor"] == "server"]
    print(f" server: {sum(r['own_gpu_h'] for r in srv):.0f} GPU-h at R029 rates (one worker per GPU; "
          f"T4-equivalent {sum(r['t4_gpu_h'] for r in srv):.0f} GPU-h)")
    tnow = ("tnow", "tnowmc", "tnowretro")
    t_now_h = sum(unit_seconds(u, ex, "kaggle") for m, us in units.items() if not m.startswith("_") for u in us
                  if u["config_id"].split("|")[0] in tnow or (u["config_id"].startswith("leak|")
                                                               and u["payload"]["inner_task"] != "tfc")) / 3600 * sess
    print(f" T-now share (all R031_S3 models): {t_now_h:.0f} session-h at {TNOW_ONSETS} onsets per mask; scales about "
          f"linearly with the onset count where a mask has enough gaps (x{1000 / TNOW_ONSETS:.2f} at 1,000, "
          f"x{5000 / TNOW_ONSETS:.2f} at 5,000)")
    for name, us in (("R031_S3", units), ("R031t_S3", tab)):
        refs = us["_refs"]
        n_on = {k: len(v) for r in refs.values() for k, v in r.get("onsets", {}).items()}
        n_w = {k: len(v) for r in refs.values() for k, v in r.get("windows", {}).items()}
        n_units = {m: len(u) for m, u in us.items() if not m.startswith("_")}
        per_set = {}
        for k, v in n_on.items():
            d = bu.ref_dataset("onsets", k)
            per_set[d] = per_set.get(d, 0) + v
        big = max(per_set.values()) * 13.5 / 1e6 if per_set else 0
        print(f" {name}: units per model {n_units}; onsets {sum(n_on.values()):,} in {len(n_on)} lists "
              f"(~{sum(n_on.values()) * 13.5 / 1e6:.0f} MB in one file at R024's 13.5 bytes each; largest per-set "
              f"file ~{big:.1f} MB); windows {sum(n_w.values()):,}")
    try:  # Kaggle parts of the projected units (scripts/s3_kaggle_parts.py's plan; families.yaml needed)
        import s3_kaggle_parts as kp
        from mnarfm.families import load as load_families

        fams = load_families()
        for c, us in ((cfg, units), (cfg_t, tab)):
            kag = {m: u for m, u in us.items() if not m.startswith("_") and
                   ex["executors"].get(ex["models"][m], {}).get("kind") == "kaggle"}
            parts = kp.plan(c, ex, kag, fams, MASK_SEEDS)
            summ = {}
            for p in parts:
                key = (p["seed"], p["family"])
                n, h = summ.get(key, (0, 0.0))
                summ[key] = (n + 1, h + p["session_h"])
            print(f" Kaggle parts {c['run_id']} (<= {ex['kaggle']['max_session_h']} session-h each): " +
                  "; ".join(f"seed {s} {f} {n} parts {h:.1f} h" for (s, f), (n, h) in sorted(summ.items())))
    except FileNotFoundError as e:
        print(f" Kaggle parts: skipped ({e})")


# --- L22 units after the build -----------------------------------------------------------------------------------------
def write_l22(cfg: dict) -> None:
    """units/v2/<run>_<model>_l22.json from the built units (prepare.yml), one per model of the config."""
    for m in sorted({m for b in cfg["blocks"] for m in b["models"]}):
        p = ROOT / units_file(cfg["run_id"], m)
        if not p.exists():
            raise SystemExit(f"{p.relative_to(ROOT)} missing: build the units (prepare.yml) first")
        us = leak_units(json.loads(p.read_text(encoding="utf-8")), m)
        keys = [(u["config_id"], u["shard_id"]) for u in us]
        assert len(keys) == len(set(keys)), m
        out = ROOT / l22_file(cfg["run_id"], m)
        out.write_text(json.dumps(us), encoding="utf-8")
        print(f"{out.relative_to(ROOT)}: {len(us)} L22 units", file=sys.stderr)


# --- writing ------------------------------------------------------------------------------------------------------------
class _NoAlias(yaml.SafeDumper):
    def ignore_aliases(self, data):
        return True


def dump(obj) -> str:
    return yaml.dump(obj, Dumper=_NoAlias, sort_keys=False, width=120)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", action="store_true", help="print the GPU-h projection (no data read)")
    ap.add_argument("--l22", action="store_true", help="write the L22 units from the built units files")
    a = ap.parse_args()
    cfg, cfg_t, ex = config(), config_tabpfn(), load_executors()
    if a.l22:
        write_l22(cfg)
        write_l22(cfg_t)
        return
    missing = []
    for out, c, what in ((OUT, cfg, "S3 grid, R031_S3"), (OUT_TABPFN, cfg_t, "S3 TabPFN-TS, R031t_S3; decision 13")):
        n, miss = missing_masks(c)
        missing += miss
        head = (f"# Generated by scripts/make_s3_configs.py ({what}; plan.md §11 S3, §19 G2 decisions). Do not edit by "
                "hand.\n")
        text = head + dump(c)
        if "model_kwargs" in c:  # the seasons' reasons, above the key they explain
            assert text.count("\nmodel_kwargs:\n") == 1
            text = text.replace("\nmodel_kwargs:\n", "\n" + SEASON_NOTE + "model_kwargs:\n")
        out.write_text(text, encoding="utf-8")
        print(f"{out.relative_to(ROOT)}: {len(c['blocks'])} blocks, {n} (dataset, mask) pairs, {len(miss)} not in the bank",
              file=sys.stderr)
    SCHED.mkdir(parents=True, exist_ok=True)
    for seed in MASK_SEEDS:
        sp = spec(cfg, ex, seed)
        p = SCHED / f"S3_seed{seed}.yaml"
        p.write_text(f"# Generated by scripts/make_s3_configs.py from configs/v2/S3.yaml and configs/v2/S3_executors.yaml "
                     f"(decision 11: seed by seed, primary block first, fastest model first). Do not edit by hand.\n"
                     + dump(sp), encoding="utf-8")
        print(f"{p.relative_to(ROOT)}: {len(sp['tasks'])} tasks", file=sys.stderr)
    if missing:
        print(f"{len(missing)} masks are not in the bank (generate them on Actions before the units):", file=sys.stderr)
        for m in missing[:40]:
            print("  " + m, file=sys.stderr)
    if a.project:
        print_projection(cfg, cfg_t, ex)


if __name__ == "__main__":
    main()
