"""R027 (S3 readiness check, plan.md §20 R027, §19 2026-12-26): one units file per Kaggle kernel, from the units that
``prepare.yml`` built for ``configs/v2/S2_R027.yaml`` (run R027_S2) and ``S2_R027c.yaml`` (run R027c_S2), plus
* **L22 leak units** (``tasks.leak_check_task``): for every model and data file, the shard-0 U-mode T-fc, T-now and
  two-sided units of mask M2a-up (b = 1, m = 30%, seed 0), each run three times (original, targets replaced, targets
  and mask-hidden context replaced); TabPFN-TS (one fit per window) only on four sets;
* **block E** (``controls.timing.control_timing_task``): the six trained controls on D2, D5 (training masks generated
  on the fly, ``masks_from``: the Tier R bank covers the test span only), D6, ETTm1 and D12 (bank masks cover the
  training spans) for 2 epochs under M0b and M2a-up, both tracks; and convergence runs (<= 60 epochs, patience 8) on
  D11 and D2 under M2a-up.

    python scripts/make_r027_extra_units.py      # after the two prepare.yml runs have committed their units

Writes ``units/v2/R027_<kernel>.json`` (the kernel slug is ``mnarfm-r027-<kernel>``; TabPFN-TS goes to the notebook
holding its licence secret, ``kaggle_ops.py push --slug``). Checks that no (run_id, config_id, shard) repeats within a file (the runner's output path).
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UDIR = ROOT / "units" / "v2"
TASK_OF = {"tfc": "tfc", "tnow": "tnow", "tnowretro": "tnow_retro"}
LEAK_SHARD = {"tfc": 0, "tnow": 1, "tnowretro": 2}
LEAK_MASK = "M2a-up_b1_m30_s0"
LEAK_ONLY = {"tabpfn-ts": {"d02_aqs", "d06_sepsis", "d11_pemsbay", "d12_skab"}}  # 1 window/s: four sets suffice
CLASSICAL = ["locf", "seasonal-naive", "ar-kalman", "naive-gaussian"]
# kernel -> models whose R027_S2 (and R027c_S2) units it runs; one model family (pip extra) per kernel
KERNELS = {"tabpfn-ts": ["tabpfn-ts"], "sundial": ["sundial"], "moirai2": ["moirai2"], "t0": ["t0"],
           "chronos3-small": ["chronos3-small"], "ts-icl": ["ts-icl"], "chronos2": ["chronos2", *CLASSICAL],
           "tirex": ["tirex"], "timesfm25": ["timesfm2.5"]}
CONTROLS = ["saits", "brits", "csdi", "grud", "dmm", "ctf"]
# block E sets: (dataset label, file, L, H, train split, val split, source, mask key)
E_SETS = [("d02_aqs", "d02_aqs", 512, 24, "calibration", "val", None, "masks_from"),
          ("d05_penmanshiel", "d05_penmanshiel", 512, 36, "calibration", "val", None, "masks_from"),
          ("d06_sepsis", "d06_sepsis", 48, 6, "calibration", "val", None, "mask"),
          ("d08_ett@ETTm1", "d08_ett", 512, 96, "calibration", "val", "ETTm1", "mask"),
          ("d12_skab", "d12_skab", 600, 60, [0.0, 0.8], [0.8, 1.0], None, "mask")]  # anomaly-free recordings
CONV_SETS = [("d11_pemsbay", "d11_pemsbay", 512, 12, "calibration", "val", None, "mask"),
             ("d02_aqs", "d02_aqs", 512, 24, "calibration", "val", None, "masks_from")]


def stem(model: str) -> str:
    return model.replace(".", "")  # prepare.yml: units/v2/<RUN_ID>_${m//./}.json


def load(run: str, model: str) -> list[dict]:
    p = UDIR / f"{run}_{stem(model)}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


def leak_units(units: list[dict], model: str) -> list[dict]:
    out = []
    for u in units:
        kind, ds, mid, _ = u["config_id"].split("|")
        p = u["payload"]
        if (kind not in TASK_OF or mid != LEAK_MASK or u["shard_id"] != 0 or "covariates" in p
                or p.get("mode") == "MV" or (model in LEAK_ONLY and ds not in LEAK_ONLY[model])):
            continue
        # config_id keeps four fields (the pipeline check reads the model as the last one); the inner task is the shard
        out.append({"run_id": u["run_id"], "config_id": f"leak|{ds}|{mid}|{model}", "shard_id": LEAK_SHARD[kind],
                    "cost": 3 * u["cost"], "payload": {**copy.deepcopy(p), "task": "leak_check",
                                                       "inner_task": TASK_OF[kind]}})
    return out


def control_unit(run, label, file, L, H, tr, va, source, key, mid, control, **kw) -> dict:
    mpath = f"data/masks/v2/{file}/{mid}.parquet"
    payload = {"model": "controls", "task": "control_timing", "dataset": f"data/processed/v2/{file}.parquet",
               "mask": mpath, "train_split": tr, "val_split": va, "L": L, "H": H, "retro_after": H,
               "controls": [control], "seed": 0, "window_seed": 0, **kw}
    if key == "masks_from":
        payload["masks_from"] = mpath
    if source:
        payload["source"] = source
    return {"run_id": run, "config_id": f"control_timing|{label}|{mid}|{control}", "shard_id": 0,
            "cost": float(kw.get("epochs", 1)), "payload": payload}


def block_e() -> tuple[list[dict], list[dict]]:
    compat = [control_unit("R027e_S2", *s, mid, c, n_train=500, n_val=100, n_infer=100, epochs=2)
              for s in E_SETS for mid in ("M0b_m30_s0", LEAK_MASK) for c in CONTROLS]
    conv = [control_unit("R027f_S2", *s, LEAK_MASK, c, n_train=2000, n_val=300, n_infer=50, epochs=60, patience=8,
                         **({"batch_size": 64} if c == "brits" else {}))  # BRITS: top of its search space (R026b)
            for s in CONV_SETS for c in CONTROLS]
    return compat, conv


# R027g (G2 decision 9: Pushkar asked for convergence curves, training seeds, patience and checkpoint reuse before he
# decides the control settings): every control on D11 and D2, training seeds 0 and 1 (same windows and masks), up to
# 100 epochs with patience 20 so the curves run well past R027f's 60-epoch cap; per-epoch history and truth-scored
# validation WQL are recorded (controls/timing.py). One unit per (set, control, seed); the seed is the shard. The
# estimated GPU-h is the unit cost, so the runner balances the two GPUs of a kernel.
CURVE_COST = {"brits": 6.0, "csdi": 1.6, "dmm": 1.9, "grud": 1.2, "saits": 0.7, "ctf": 0.05}
CURVE_KERNELS = {"curves-brits1": [("d11_pemsbay", "brits")], "curves-brits2": [("d02_aqs", "brits")],
                 "curves-fast": [(d, c) for d in ("d11_pemsbay", "d02_aqs") for c in ("csdi", "saits", "ctf")],
                 "curves-mid": [(d, c) for d in ("d11_pemsbay", "d02_aqs") for c in ("dmm", "grud")]}


def block_e_curves() -> dict[str, list[dict]]:
    sets = {s[0]: s for s in CONV_SETS}
    out = {}
    for kernel, cells in CURVE_KERNELS.items():
        units = []
        for ds, c in cells:
            for seed in (0, 1):
                u = control_unit("R027g_S2", *sets[ds], LEAK_MASK, c, n_train=2000, n_val=300,
                                 n_infer=100 if c == "csdi" else 300, epochs=100, patience=20, seed=seed,
                                 **({"batch_size": 64} if c == "brits" else {}))
                units.append({**u, "shard_id": seed, "cost": CURVE_COST[c]})
        out[kernel] = units
    return out


def write(name: str, units: list[dict]) -> None:
    keys = [(u["run_id"], u["config_id"], u["shard_id"]) for u in units]  # the runner's output path
    if len(keys) != len(set(keys)):
        raise SystemExit(f"{name}: a (run_id, config_id, shard) repeats")
    p = UDIR / f"R027_{name}.json"
    p.write_text(json.dumps(units), encoding="utf-8")
    kinds = {}
    for u in units:
        kinds[u["config_id"].split("|")[0]] = kinds.get(u["config_id"].split("|")[0], 0) + 1
    print(f"{p.relative_to(ROOT)}: {len(units)} units {kinds}", file=sys.stderr)


def main() -> None:
    missing = []
    for kernel, models in KERNELS.items():
        units = []
        for m in models:
            base = load("R027_S2", m)
            if not base:
                missing.append(m)
            units += base + load("R027c_S2", m) + leak_units(base, m)
        write(kernel, units)
    compat, conv = block_e()
    write("controls-compat", compat)
    write("controls-conv", conv)
    for kernel, units in block_e_curves().items():
        write(f"controls-{kernel}", units)
    if missing:
        raise SystemExit(f"no R027_S2 units for {missing}: run prepare.yml for configs/v2/S2_R027.yaml first")


if __name__ == "__main__":
    main()
