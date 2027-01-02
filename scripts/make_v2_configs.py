"""Write the V2 mask-bank configs (plan.md §5.2, §11 S0 row; hypothesis set v3.1, frozen 2026-12-14).

    python scripts/make_v2_configs.py            # -> configs/v2/S0_masks_<dataset>_<part>.yaml

The mask grid of every V2 stage is defined here, once, and generated once (prepare.yml) before any model runs:

  A primary     seeds 0-4, m 30% and 10%: M0, M0b; M2a up / down / polar at b = 1 (V2's confirmatory strength) and
                b = 1.5 (V1's, the focused reproduction, Q20); M2a balanced at b = 1; M2b up / down / two-sided at b = 1
                and 1.5 (geometric durations, mean 24)
  B strength    seeds 0-2, m 30% and 10%: M2a up / down / polar / balanced at b = 0, 0.5, 3, inf (with A: the H2c
                sweep b in {0, 0.5, 1, 1.5, 3, inf}); balanced at 1.5; M1 up / down / two-sided (deterministic, seed 0)
  C durations   seeds 0-2, m 30%: M0b/M0c/M2c/M3 and M2b (three triggers, b = 1) with mean 6 and 96 (R22); M2b at b = inf
                (geometric 24); on sets with native gaps, empirical durations (R5, Toye-inspired R19): M0b and M2b
                (three triggers) at b = 1 and b = inf plus M0c/M2c/M3, pool = native gaps on the calibration period shorter than L
  D robustness  seeds 0-2, m 30% and 10%: M0c (V2 definition), M0c-chain (V1's, stress test), M2c, M3, M5
  E rate sweep  seeds 0-2, m 5% and 50%: M0, M2a up / down / polar at b = 1
  F prospective seeds 0-2, m 30% (R21): M0c on every set with a calibration period; on D1, D2, D5, D10 also M2a
                up / down / polar and M2b up at b = 1

Seeds 0-4 for the primary grid, 0-2 elsewhere (plan.md §7.3). Tier R masks are made on the test span (mask_span);
every V2 mask goes to the release masks-v2 (json with its file hash in git). Diagnostics windows (mask_diagnostics.py)
use the plan's L / H (§9.2) and V1 S3's window counts; the S3 counts are set at G2 and do not change any mask.
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "configs" / "v2"
INF = "inf"

TIER_R = ["d01_camelsh", "d02_aqs", "d03_coops", "d04_wind", "d05_penmanshiel", "d06_sepsis", "d07_cgm"]
TIER_B = ["d08_ett", "d09_weather", "d10_finance", "d11_pemsbay", "d12_skab"]
L = {"default": 512, "d06_sepsis": 48, "d07_cgm": 288, "d10_finance": 256, "d12_skab": 600}
H = {"default": 24, "d05_penmanshiel": 36, "d06_sepsis": 6, "d07_cgm": 12, "d08_ett": 96, "d09_weather": 96,
     "d10_finance": 30, "d11_pemsbay": 12, "d12_skab": 60}
SPLIT = {"default": "test", "d06_sepsis": [0.0, 1.0], "d07_cgm": [0.8, 1.0], "d08_ett": [0.8, 1.0],
         "d09_weather": [0.8, 1.0], "d10_finance": [0.8, 1.0], "d11_pemsbay": [0.8, 1.0], "d12_skab": [0.0, 1.0]}
MASK_SPAN = {d: "test" for d in ["d01_camelsh", "d02_aqs", "d03_coops", "d04_wind", "d05_penmanshiel"]}
CALIB_SPAN = {"d01_camelsh": "calibration", "d02_aqs": "calibration", "d03_coops": "calibration",
              "d04_wind": "calibration", "d05_penmanshiel": "calibration", "d07_cgm": [0.0, 0.7],
              "d08_ett": [0.0, 0.6], "d09_weather": "calibration", "d10_finance": [0.0, 0.7],
              "d11_pemsbay": "calibration"}
DUR_SPAN = {"d01_camelsh": "calibration", "d02_aqs": "calibration", "d03_coops": "calibration",
            "d04_wind": "calibration", "d05_penmanshiel": "calibration", "d06_sepsis": "all", "d07_cgm": [0.0, 0.8],
            "d09_weather": "calibration", "d11_pemsbay": "calibration"}  # sets with native gaps
ENTITY_PREFIX = {"d12_skab": "valve1/", "d06_sepsis": "test/"}
N_WINDOWS = {"default": 5000, "d08_ett": "all", "d09_weather": "all", "d10_finance": "all", "d12_skab": "all"}
PROSP_FULL = ["d01_camelsh", "d02_aqs", "d05_penmanshiel", "d10_finance"]
# D1 is large (8.8 M points in its test span; a scattered 30% mask is ~4-5 MB): one config (one release tar) per block
SPLIT_BY_BLOCK = {"d01_camelsh"}


def _per(v: dict, ds: str):
    return v.get(ds, v.get("default"))


def m2a(d, b):
    return {"name": "M2a", "direction": d, "b": b}


def m2b(d, b, **kw):
    return {"name": "M2b", "direction": d, "b": b, **kw}


DIRS = ["up", "down", "polar"]
TRIG = ["up", "down", "two-sided"]
OTHER_OUTAGES = ("M0b", "M0c", "M2c", "M3")


def blocks_for(ds: str) -> dict[str, list[dict]]:
    out = {
        "A": [{"mechanisms": [{"name": "M0"}, {"name": "M0b"}] + [m2a(d, b) for b in (1.0, 1.5) for d in DIRS]
               + [m2a("balanced", 1.0)] + [m2b(t, b) for b in (1.0, 1.5) for t in TRIG],
               "rates": [0.3, 0.1], "seeds": [0, 1, 2, 3, 4]}],
        "B": [{"mechanisms": [m2a(d, b) for b in (0.0, 0.5, 3.0, INF) for d in DIRS + ["balanced"]] + [m2a("balanced", 1.5)],
               "rates": [0.3, 0.1], "seeds": [0, 1, 2]},
              {"mechanisms": [{"name": "M1", "side": s} for s in ("up", "down", "two-sided")], "rates": [0.3, 0.1],
               "seeds": [0]}],
        "C": [{"mechanisms": [{"name": name, "mean_dur": md} for name in OTHER_OUTAGES for md in (6, 96)]
               + [m2b(t, 1.0, mean_dur=md) for md in (6, 96) for t in TRIG] + [m2b(t, INF) for t in TRIG],
               "rates": [0.3], "seeds": [0, 1, 2]}],
        "D": [{"mechanisms": [{"name": "M0c"}, {"name": "M0c-chain"}, {"name": "M2c"}, {"name": "M3"}, {"name": "M5"}],
               "rates": [0.3, 0.1], "seeds": [0, 1, 2]}],
        "E": [{"mechanisms": [{"name": "M0"}] + [m2a(d, 1.0) for d in DIRS], "rates": [0.05, 0.5], "seeds": [0, 1, 2]}],
    }
    if ds in DUR_SPAN:
        out["C"].append({"mechanisms": [{"name": name, "dur": "empirical"} for name in OTHER_OUTAGES]
                         + [m2b(t, b, dur="empirical") for b in (1.0, INF) for t in TRIG],
                         "rates": [0.3], "seeds": [0, 1, 2]})
    if ds in CALIB_SPAN:
        mechs = [{"name": "M0c", "calib": "prosp"}]
        if ds in PROSP_FULL:
            mechs += [{**m2a(d, 1.0), "calib": "prosp"} for d in DIRS] + [{**m2b("up", 1.0), "calib": "prosp"}]
        out["F"] = [{"mechanisms": mechs, "rates": [0.3], "seeds": [0, 1, 2]}]
    return out


def config(ds: str, part: str, blks: list[dict]) -> dict:
    run_id = f"R018_masks_{ds}" + (f"_{part}" if part else "")
    cfg = {"run_id": run_id, "data_dir": "data/processed/v2", "mask_dir": "data/masks/v2",
           "units_dir": "units/v2", "window_seed": "V2", "gap_seed": "V2", "unit_seed": "V2",
           "L": _per(L, ds), "H": _per(H, ds), "split": _per(SPLIT, ds), "stride": _per(H, ds),
           "n_windows": _per(N_WINDOWS, ds), "taus": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
           "shard_size": 250, "tnow_onsets": 1000, "mask_release": [ds], "datasets": [ds]}
    for key, table in (("mask_span", MASK_SPAN), ("calib_span", CALIB_SPAN), ("dur_span", DUR_SPAN),
                       ("entity_prefix", ENTITY_PREFIX)):
        if ds in table:
            cfg[key] = {ds: table[ds]}
    if ds in DUR_SPAN:
        cfg["dur_pool_max"] = {ds: _per(L, ds)}
    if ds == "d06_sepsis":
        cfg["dur_entity_prefix"] = {ds: "calibration/"}
    if ds == "d08_ett":
        # One underlying mask, two disjoint diagnostics views at the same physical horizon.
        cfg["diagnostic_views"] = {ds: [f"{ds}@ETTh1", f"{ds}@ETTm1"]}
        cfg["H"] = {"default": 96, f"{ds}@ETTh1": 24}
        cfg["stride"] = dict(cfg["H"])
    cfg["blocks"] = blks
    return cfg


def count(cfg: dict) -> int:
    return sum(len(b["mechanisms"]) * len(b["rates"]) * len(b["seeds"]) for b in cfg["blocks"])


# H13 (plan.md §2.4, §9.2; Q18): Tier R temporal holdouts and the Tier B fresh-period replicates. Each is its own
# dataset file, masked on the whole holdout with the endpoints' mechanisms (H2a/H2b, H1a, H3): the primary grid at
# V2's confirmatory b = 1, seeds 0-4, m 30% and 10%. Windows score the whole holdout (the models never saw it).
HOLDOUTS = {"d01_camelsh_post": "d01_camelsh", "d02_aqs_holdout": "d02_aqs", "d03_coops_holdout": "d03_coops",
            "d04_wind_holdout": "d04_wind", "d09_weather_2025": "d09_weather", "d10_fx_fresh": "d10_finance"}


def holdout_config(ds: str) -> dict:
    parent = HOLDOUTS[ds]
    mechs = ([{"name": "M0"}, {"name": "M0b"}] + [m2a(d, 1.0) for d in DIRS] + [m2a("balanced", 1.0)]
             + [m2b(t, 1.0) for t in TRIG])
    cfg = config(parent, "", [{"mechanisms": mechs, "rates": [0.3, 0.1], "seeds": [0, 1, 2, 3, 4]}])
    cfg = {k: v for k, v in cfg.items() if k not in ("mask_span", "calib_span", "dur_span", "dur_pool_max",
                                                        "dur_entity_prefix", "diagnostic_views")}
    # d10_fx_fresh was rebuilt in the parent's orientation (§19 2027-01-02): its masks get their own run id, so the
    # release tar R018's masks (and R027's records) name is never overwritten
    run = "R030_masks" if ds == "d10_fx_fresh" else "R018_masks"
    cfg.update(run_id=f"{run}_{ds}", datasets=[ds], mask_release=[ds], split=[0.0, 1.0],
               L=_per(L, parent), H=_per(H, parent), stride=_per(H, parent), n_windows=5000)
    cfg["blocks"] = [{**b, "datasets": [ds]} for b in cfg["blocks"]]
    return cfg


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    total = 0
    header = ("# Generated by scripts/make_v2_configs.py (V2 mask bank, plan.md §5.2; hypothesis set v3.1). "
              "Do not edit by hand: change the generator and regenerate.\n")
    for ds in TIER_R + TIER_B:
        bl = blocks_for(ds)
        parts = {k: v for k, v in bl.items()} if ds in SPLIT_BY_BLOCK else {"": [b for v in bl.values() for b in v]}
        for part, blks in parts.items():
            cfg = config(ds, part, blks)
            name = f"S0_masks_{ds}" + (f"_{part}" if part else "") + ".yaml"
            (OUT / name).write_text(header + yaml.safe_dump(cfg, sort_keys=False, width=120), encoding="utf-8")
            total += count(cfg)
            print(f"{name}: {count(cfg)} masks", file=sys.stderr)
    for ds in HOLDOUTS:
        cfg = holdout_config(ds)
        name = f"S0_masks_{ds}.yaml"
        (OUT / name).write_text(header + yaml.safe_dump(cfg, sort_keys=False, width=120), encoding="utf-8")
        total += count(cfg)
        print(f"{name}: {count(cfg)} masks", file=sys.stderr)
    print(f"total {total} masks", file=sys.stderr)


if __name__ == "__main__":
    main()
