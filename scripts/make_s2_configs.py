"""Write the S2 pilot config (plan.md §11 S2 row, §11.1 G2; run R024). Masks come from the frozen V2 bank (R018b);
nothing new is masked.

    python scripts/make_s2_configs.py          # -> configs/v2/S2_pilot.yaml (checks every mask json exists)

What the pilot runs (Pushkar 2026-12-14, Q19: D1, D2, D5, D8, D11 x Chronos-2, TiRex, TimesFM 2.5; every new arm end to
end; reduced checks on the other seven sets). It measures precision, failure rates, empty contexts and cost for G2;
it scores no hypothesis and picks no configuration.

  P  pilot sets (1,000 T-fc windows and <= 1,000 T-now gaps per mask; D8 every window, both resolutions)
     P1 primary, m = 30%, seeds 0-2: M0, M0b, M2a up / down / polar / balanced and M2b up / down / two-sided at b = 1.
        T-fc arms A, B, C, C', D (H1's four-arm decomposition; under M0b, D vs C is the placebo), B0-LI on M2a / M2b,
        OS-in (OS-mnar) and the scale-only oracle (OS-scale-mnar) on M2a. T-now: fixed target with full / m0 / m0b /
        mnar histories (H4d) on M2a / M2b; the retrospective track (two-sided linear interpolation) on every mask.
     P1b the same masks at m = 10% (S3's secondary rate), arms A-D and C', T-now mnar.
     P2 durations, m = 30%, seed 0: M0b and M2b (three triggers) with mean 6 and 96, empirical durations where the set
        has native gaps (R5), and M2b at b = inf (geometric and empirical; R19).
     P3 robustness, m = 30%, seed 0: M0c (V2 fix) and M0c-chain (V1's, stress test), M2c, M3, M5, M1 (three sides).
     P4 b sweep, T-now only, m = 30%, seed 0: M2a up / down / polar / balanced at b in {0, 0.5, 3, inf} (H2c's grid with
        P1's b = 1); P4b the focused b = 1.5 reproduction anchors (Q20): M2a three directions arms A, B, D; M2b-up with C.
     P5 MC on the pilot panels (D5, D11), Chronos-2: + recorded / M4b / M4 / shuffled / shifted / irrelevant channels
        (H12 with the R24 controls), T-fc and T-now. P6 MV on D5, D11: joint and channel-independent (every model; the
        univariate ones give the channel-independent reference).
  R  reduced checks on D3, D4, D6, D7, D9, D10, D12: P1-P4 at seed 0 with 300 windows / gaps; MC on D3, D9, D12;
     MV on D9, D12 (D3's panel is a covariate file, not jointly forecast).
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import make_v2_configs as v2  # noqa: E402
from make_masks import mask_id  # noqa: E402

OUT = ROOT / "configs" / "v2" / "S2_pilot.yaml"
RUN_ID = "R024_S2"
MODELS = ["chronos2", "tirex", "timesfm2.5"]
MC_MODELS = ["chronos2"]  # of the pilot models only Chronos-2 reads other channels (§2.3)
PILOT = ["d01_camelsh", "d02_aqs", "d05_penmanshiel", "d08_ett@ETTh1", "d08_ett@ETTm1", "d11_pemsbay"]
REDUCED = ["d03_coops", "d04_wind", "d06_sepsis", "d07_cgm", "d09_weather", "d10_finance", "d12_skab"]
PANELS = {"d03_coops": {"kind": "shadow", "file": "d03_coops_shadow"}, "d05_penmanshiel": {"kind": "group"},
          "d09_weather": {"kind": "group"}, "d11_pemsbay": {"kind": "nearest", "k": 7, "period": "calibration"},
          "d12_skab": {"kind": "group"}}
MV_SETS = {"d05_penmanshiel", "d09_weather", "d11_pemsbay", "d12_skab"}  # channels of one file, forecast jointly
INF = "inf"

CORE = ["B4-full", "B0-m0", "B0-m0b", "B0-offedge", "B0-mnar"]  # A, B, C, C', D
LI = ["B0LI-mnar", "B0LI-m0"]
OS = ["OS-mnar", "OS-scale-mnar"]
H4D = ["full", "m0", "m0b", "mnar"]
MC_TFC = ["B4-full+rec", "B0-m0+rec", "B0-mnar+rec", "B0-mnar+m4b", "B0-mnar+m4", "B0-mnar+shuf", "B0-mnar+shift",
          "B0-mnar+irr"]
MC_TNOW = ["mnar+rec", "m0+rec", "mnar+m4b", "mnar+m4", "mnar+shuf"]
MV_ARMS = ["MV-full", "MV-m0", "MV-mnar", "MV-full-ci", "MV-m0-ci", "MV-mnar-ci"]
DIRS = ["up", "down", "polar"]
TRIG = ["up", "down", "two-sided"]


def base_name(ds: str) -> str:
    return ds.split("@", 1)[0]  # a dataset view d08_ett@ETTm1 reads d08_ett's series and masks


def m2a(d, b):
    return {"name": "M2a", "direction": d, "b": b}


def m2b(t, b, **kw):
    return {"name": "M2b", "direction": t, "b": b, **kw}


def tag(mech) -> str:
    return mask_id(mech, 0.3, 0).rsplit("_m", 1)[0]


PRIMARY = [{"name": "M0"}, {"name": "M0b"}] + [m2a(d, 1.0) for d in DIRS + ["balanced"]] + [m2b(t, 1.0) for t in TRIG]
P1_ARMS = {**{tag(m2a(d, 1.0)): CORE + LI + OS for d in DIRS + ["balanced"]},
           **{tag(m2b(t, 1.0)): CORE + LI for t in TRIG}, "M0b": CORE}
P1_TNOW = {**{tag(m2a(d, 1.0)): H4D for d in DIRS + ["balanced"]}, **{tag(m2b(t, 1.0)): H4D for t in TRIG}}


def durations(ds: str) -> list[dict]:
    mechs = [{"name": "M0b", "mean_dur": md} for md in (6, 96)] + [m2b(t, 1.0, mean_dur=md) for md in (6, 96) for t in TRIG]
    mechs += [m2b(t, INF) for t in TRIG]
    if base_name(ds) in v2.DUR_SPAN:
        mechs += [{"name": "M0b", "dur": "empirical"}] + [m2b(t, b, dur="empirical") for b in (1.0, INF) for t in TRIG]
    return mechs


ROBUST = [{"name": "M0c"}, {"name": "M0c-chain"}, {"name": "M2c"}, {"name": "M3"}, {"name": "M5"}] + [
    {"name": "M1", "side": s} for s in ("up", "down", "two-sided")]
SWEEP = [m2a(d, b) for b in (0.0, 0.5, 3.0, INF) for d in DIRS + ["balanced"]]
ANCHORS = [{"name": "M2a", "direction": d} for d in DIRS] + [{"name": "M2b", "direction": "up"}]  # b = 1.5 defaults
ANCHOR_ARMS = {**{tag({"name": "M2a", "direction": d}): ["B4-full", "B0-m0", "B0-mnar"] for d in DIRS},
               "M2b-up": ["B4-full", "B0-m0", "B0-m0b", "B0-mnar"]}
MC_MECHS = [m2a(d, 1.0) for d in DIRS] + [m2b("up", 1.0)]


def blocks_for(sets: list[str], seeds: list[int], label: str) -> list[dict]:
    """The P1-P6 grid on ``sets`` (one group of datasets sharing the per-dataset durations list)."""
    out = [
        {"name": f"{label}1 primary m30", "datasets": sets, "mechanisms": PRIMARY, "rates": [0.3], "seeds": seeds,
         "tasks": ["tfc", "tnow", "tnow_retro"], "arms": P1_ARMS, "tnow_arms": P1_TNOW},
        {"name": f"{label}4 b sweep (T-now)", "datasets": sets, "mechanisms": SWEEP, "rates": [0.3], "seeds": [0],
         "tasks": ["tnow"]},
        {"name": f"{label}4b b = 1.5 anchors", "datasets": sets, "mechanisms": ANCHORS, "rates": [0.3], "seeds": [0],
         "arms": ANCHOR_ARMS},
        {"name": f"{label}3 robustness", "datasets": sets, "mechanisms": ROBUST, "rates": [0.3], "seeds": [0],
         "arms": {tag(m): ["B4-full", "B0-m0", "B0-m0b", "B0-mnar"] for m in ROBUST}},
    ]
    if label == "P":
        out.insert(1, {"name": "P1b primary m10", "datasets": sets, "mechanisms": PRIMARY, "rates": [0.1], "seeds": seeds,
                       "arms": {tag(m): CORE for m in PRIMARY if m["name"] != "M0"}})
    # durations: the list depends on whether the set has native gaps (empirical pool)
    for has_native in (True, False):
        group = [d for d in sets if (base_name(d) in v2.DUR_SPAN) == has_native]
        if not group:
            continue
        mechs = durations(group[0])
        out.append({"name": f"{label}2 durations" + (" (+ empirical)" if has_native else ""), "datasets": group,
                    "mechanisms": mechs, "rates": [0.3], "seeds": [0], "arms": {tag(m): CORE for m in mechs}})
    mc_sets = [d for d in sets if d in PANELS]
    if mc_sets:
        out.append({"name": f"{label}5 MC", "datasets": mc_sets, "mechanisms": MC_MECHS, "rates": [0.3], "seeds": seeds,
                    "models": MC_MODELS, "tasks": ["tfc", "tnow"], "arms": {tag(m): MC_TFC for m in MC_MECHS},
                    "tnow_arms": {tag(m): MC_TNOW for m in MC_MECHS}})
    mv_sets = [d for d in sets if d in MV_SETS]
    if mv_sets:
        mv_mechs = [m2a(d, 1.0) for d in DIRS]
        out.append({"name": f"{label}6 MV", "datasets": mv_sets, "mechanisms": mv_mechs, "rates": [0.3], "seeds": seeds,
                    "mode": "MV", "tasks": ["tfc"], "arms": {tag(m): MV_ARMS for m in mv_mechs}})
    return out


def config() -> dict:
    allsets = PILOT + REDUCED
    per = lambda table: {**{d: table[base_name(d)] for d in allsets if base_name(d) in table}}  # noqa: E731
    L = {"default": 512, **{d: v2.L[d] for d in REDUCED if d in v2.L}}
    H = {"default": 24, **{d: v2._per(v2.H, d) for d in PILOT + REDUCED if "@" not in d},
         "d08_ett@ETTh1": 24, "d08_ett@ETTm1": 96}
    n_windows = {"default": 1000, "d08_ett@ETTh1": "all", "d08_ett@ETTm1": "all", **{d: 300 for d in REDUCED}}
    onsets = {"default": 1000, **{d: 300 for d in REDUCED}}
    cfg = {
        "run_id": RUN_ID, "data_dir": "data/processed/v2", "mask_dir": "data/masks/v2", "units_dir": "units/v2",
        # S2's own seeds: pilot windows and matched arms are drawn independently of S3's ("V2")
        "window_seed": "V2-S2", "gap_seed": "V2-S2", "unit_seed": "V2-S2",
        "L": L, "H": H, "stride": dict(H),
        "split": {"default": "test", **{d: v2.SPLIT[base_name(d)] for d in allsets if base_name(d) in v2.SPLIT}},
        "n_windows": n_windows, "tnow_onsets": onsets,
        "taus": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], "shard_size": 250, "unit_refs": True, "b4_seeds": [0],
        "mask_span": per(v2.MASK_SPAN), "entity_prefix": per(v2.ENTITY_PREFIX),
        "panels": PANELS, "model_tasks": {"linear-interp": ["tnow_retro"]},
        "datasets": allsets,
        "blocks": blocks_for(PILOT, [0, 1, 2], "P") + blocks_for(REDUCED, [0], "R"),
    }
    for b in cfg["blocks"]:
        b.pop("name")  # make_masks / build_units do not read block names (kept in the docstring)
    return cfg


def etth1_tnow_rerun() -> dict:
    """R024b: R024's T-now and retro units of d08_ett@ETTh1, rebuilt. In R024 both D8 views stored their onsets under
    the one shared mask path, so ETTm1's replaced ETTh1's and every ETTh1 T-now unit forecast ETTm1 gaps (fixed in
    build_units.onset_key). Same blocks, masks, arms and seeds (the explicit "V2-S2" seeds, so the onsets are those
    R024 should have drawn); T-fc is dropped (R024's ETTh1 T-fc is correct). A block without ``tasks`` runs T-fc and
    T-now (build_units' default), so every pilot block that holds ETTh1 contributes its T-now part."""
    cfg = config()
    ds = "d08_ett@ETTh1"
    out = []
    for b in cfg["blocks"]:
        tasks = [t for t in b.get("tasks", ["tfc", "tnow"]) if t != "tfc"]
        if ds in b["datasets"] and tasks:
            out.append({**b, "datasets": [ds], "tasks": tasks})
    return {**cfg, "run_id": "R024b_S2", "datasets": [ds], "blocks": out}


# --- R027: S3 readiness check (G2 review, Pushkar 2026-12-26: blocks A-E approved) ------------------------------------
# Not a pilot: no precision, no hypothesis. Every model that S3 runs, on every dataset and every data file S3 reads,
# through every arm it supports, on the code S3 will run (G2 decisions 5, 7, 8 applied), with the L22 leakage check.
# Masks: the mechanism only changes the gap pattern a model sees, and the arms are defined by the mask family, not the
# direction (R024 ran every direction on all 12 sets), so four masks cover every arm and gap pattern: M0 (arm B), M0b
# (C, placebo), M2a-up (D, OS, B0-LI), M2b-up (C', long outages); plus one S0-labelled stress mask on D1, D6 and D8
# (empty contexts).
R027_SETS = ["d01_camelsh", "d02_aqs", "d03_coops", "d04_wind", "d05_penmanshiel", "d06_sepsis", "d07_cgm",
             "d08_ett@ETTh1", "d08_ett@ETTm1", "d09_weather", "d10_finance", "d11_pemsbay", "d12_skab"]
R027_HOLDOUTS = ["d01_camelsh_post", "d02_aqs_holdout", "d03_coops_holdout", "d04_wind_holdout", "d09_weather_2025",
                 "d10_fx_fresh"]
R027_NEW = ["moirai2", "sundial", "t0", "chronos3-small", "ts-icl", "tabpfn-ts"]  # never run on real data in V2
R027_CLASSICAL = ["locf", "seasonal-naive", "ar-kalman", "naive-gaussian"]  # never run in V2 (block D)
R027_TSFMS = ["chronos2", "tirex", "timesfm2.5", "moirai2", "sundial", "t0", "chronos3-small", "ts-icl"]  # block B
R027_MC = ["t0", "ts-icl"]  # past-only covariates (Moirai 2.0 out: G2 decision 7; Chronos-2 ran MC in R024)
R027_MV = ["t0"]  # joint panels (Chronos-2 ran MV in R024)
R027_CORE = ["B4-full", "B0-m0", "B0-m0b", "B0-offedge", "B0-mnar"]  # B4-full leaves per-mask units (b4_shared)
R027_MECHS = [{"name": "M0"}, {"name": "M0b"}, m2a("up", 1.0), m2b("up", 1.0)]
R027_STRESS = {"d01_camelsh": m2b("up", INF), "d06_sepsis": {"name": "M0b", "dur": "empirical"},
               "d08_ett@ETTh1": m2b("down", INF), "d08_ett@ETTm1": m2b("down", INF)}
# seasonal naive: one day at the set's sampling rate (D10: a business week; D12 has no cycle, 60 s is a placeholder;
# the S3 seasons are fixed in the §19 row that fixes S3's grid)
R027_SEASON = {"default": 24, "d05_penmanshiel": 144, "d07_cgm": 288, "d08_ett@ETTm1": 96, "d09_weather": 144,
               "d10_finance": 5, "d10_fx_fresh": 5, "d11_pemsbay": 288, "d12_skab": 60, "d09_weather_2025": 144}


def _r027_common(run_id: str, seed: str, sets: list[str], n_windows, onsets) -> dict:
    parent = lambda d: v2.HOLDOUTS.get(base_name(d), base_name(d))  # noqa: E731  (a holdout reads its parent's geometry)
    L = {"default": 512, **{d: v2._per(v2.L, parent(d)) for d in sets}}
    H = {"default": 24, **{d: v2._per(v2.H, parent(d)) for d in sets if "@" not in d},
         "d08_ett@ETTh1": 24, "d08_ett@ETTm1": 96}
    split = {"default": "test", **{d: v2.SPLIT[base_name(d)] for d in sets if base_name(d) in v2.SPLIT},
             **{d: [0.0, 1.0] for d in sets if d in v2.HOLDOUTS}}  # holdouts: the whole file is unseen (H13)
    return {
        "run_id": run_id, "data_dir": "data/processed/v2", "mask_dir": "data/masks/v2", "units_dir": "units/v2",
        "window_seed": seed, "gap_seed": seed, "unit_seed": seed,  # independent of S2's and S3's draws
        "L": L, "H": H, "stride": dict(H), "split": split, "n_windows": n_windows, "tnow_onsets": onsets,
        "taus": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], "shard_size": 250, "unit_refs": True,
        "b4_shared": True,  # G2 decision 8
        "mask_span": {d: v2.MASK_SPAN[base_name(d)] for d in sets if base_name(d) in v2.MASK_SPAN},
        "entity_prefix": {d: v2.ENTITY_PREFIX[base_name(d)] for d in sets if base_name(d) in v2.ENTITY_PREFIX},
        "panels": {d: PANELS[d] for d in sets if d in PANELS},
        "model_tasks": {"ts-icl": ["tnow", "tnow_retro"], "tabpfn-ts": ["tnow", "tnow_retro"]},
        "model_kwargs": {"seasonal-naive": {"season": {d: v2._per(R027_SEASON, d) for d in sets} | {"default": 24}}},
        "datasets": sets,
    }


def r027_config() -> dict:
    """Blocks A (the six models never run on real data, all 12 sets, every arm), B (all eight TSFMs on the six
    holdout / fresh files), D (classical baselines, as A). L22 leak units and block E (controls) are added after the
    build by ``scripts/make_r027_extra_units.py``."""
    sets = R027_SETS + R027_HOLDOUTS
    n_w = {"default": 64, **{d: 32 for d in R027_HOLDOUTS}}
    cfg = _r027_common("R027_S2", "V2-R027", sets, n_w, dict(n_w))
    a_models = R027_NEW + R027_CLASSICAL
    up, out = tag(m2a("up", 1.0)), tag(m2b("up", 1.0))
    arms = {up: R027_CORE + LI + OS, out: R027_CORE + LI, "M0b": R027_CORE}
    tnow = {up: H4D, out: H4D}
    blocks = [
        {"name": "A1 core masks", "datasets": R027_SETS, "mechanisms": R027_MECHS, "rates": [0.3], "seeds": [0],
         "models": a_models, "tasks": ["tfc", "tnow", "tnow_retro"], "arms": arms, "tnow_arms": tnow},
        {"name": "B holdout / fresh", "datasets": R027_HOLDOUTS, "mechanisms": [{"name": "M0"}, m2a("up", 1.0)],
         "rates": [0.3], "seeds": [0], "models": R027_TSFMS, "tasks": ["tfc", "tnow"],
         "arms": {up: R027_CORE}},
        {"name": "A3 MC", "datasets": [d for d in R027_SETS if d in PANELS], "mechanisms": [m2a("up", 1.0)],
         "rates": [0.3], "seeds": [0], "models": R027_MC, "tasks": ["tfc", "tnow"],
         "arms": {up: MC_TFC}, "tnow_arms": {up: MC_TNOW}},
        {"name": "A4 MV", "datasets": [d for d in R027_SETS if d in MV_SETS], "mechanisms": [m2a("up", 1.0)],
         "rates": [0.3], "seeds": [0], "models": R027_MV, "mode": "MV", "tasks": ["tfc"],
         "arms": {up: MV_ARMS}},
    ]
    for ds, mech in R027_STRESS.items():  # one stress mask per set (views of one file share theirs)
        blocks.append({"name": f"A2 stress {ds}", "datasets": [ds], "mechanisms": [mech], "rates": [0.3],
                       "seeds": [0], "models": a_models, "tasks": ["tfc", "tnow"], "arms": {tag(mech): R027_CORE}})
    cfg["blocks"] = blocks
    for b in cfg["blocks"]:
        b.pop("name")
    return cfg


def r027c_config() -> dict:
    """Block C: throughput and peak memory of the five TSFMs not timed in V2, at 1,000 windows (ETTm1: all 798) on three
    geometries: D11 (L 512, H 12), ETTm1 (H 96: Moirai's recursive decode, Sundial's long generation), D6 (L 48)."""
    sets = ["d11_pemsbay", "d08_ett@ETTm1", "d06_sepsis"]
    cfg = _r027_common("R027c_S2", "V2-R027c", sets, {"default": 1000, "d08_ett@ETTm1": "all"}, {"default": 1000})
    cfg["blocks"] = [{"datasets": sets, "mechanisms": [{"name": "M0b"}, m2a("up", 1.0)], "rates": [0.3], "seeds": [0],
                      "models": ["moirai2", "sundial", "t0", "chronos3-small", "ts-icl"], "tasks": ["tfc", "tnow"],
                      "arms": {tag(m2a("up", 1.0)): R027_CORE, "M0b": R027_CORE},
                      "tnow_arms": {tag(m2a("up", 1.0)): H4D}}]
    return cfg


def check_masks(cfg: dict) -> int:
    """Every mask the config names must exist in the frozen bank (its json is in git)."""
    n, missing = 0, []
    for b in cfg["blocks"]:
        for ds in b["datasets"]:
            for mech in b["mechanisms"]:
                for m in b["rates"]:
                    for s in b["seeds"]:
                        p = ROOT / cfg["mask_dir"] / base_name(ds) / f"{mask_id(mech, m, s)}.json"
                        n += 1
                        if not p.exists():
                            missing.append(str(p.relative_to(ROOT)))
    if missing:
        raise SystemExit(f"{len(missing)} masks not in the bank, e.g. {missing[:5]}")
    return n


def main():
    class NoAlias(yaml.SafeDumper):
        def ignore_aliases(self, data):
            return True

    for out, cfg, what in ((OUT, config(), "S2 pilot, R024"),
                           (OUT.with_name("S2_R024b.yaml"), etth1_tnow_rerun(), "R024b: ETTh1 T-now rebuilt"),
                           (OUT.with_name("S2_R027.yaml"), r027_config(), "R027: S3 readiness, blocks A, B, D"),
                           (OUT.with_name("S2_R027c.yaml"), r027c_config(), "R027c: S3 readiness, block C timing")):
        n = check_masks(cfg)
        header = f"# Generated by scripts/make_s2_configs.py ({what}; plan.md §11 S2, §11.1 G2). Do not edit by hand.\n"
        out.write_text(header + yaml.dump(cfg, Dumper=NoAlias, sort_keys=False, width=120), encoding="utf-8")
        print(f"{out.relative_to(ROOT)}: {len(cfg['blocks'])} blocks, {n} (dataset, mask) pairs, all in the bank",
              file=sys.stderr)


if __name__ == "__main__":
    main()
