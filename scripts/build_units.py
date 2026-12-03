"""Build the work units of one stage config for one model (T-fc + T-now). CPU only.

    python scripts/build_units.py --config configs/S2_probe.yaml --model chronos2 --out units/R001_chronos2.json

Windows are shared by all masks of a dataset (matched-target design, plan.md §7.1). T-fc runs on the
MNAR masks (the matched M0 arm is built inside the task, L18); T-now runs on every mask, M0 included.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mnarfm import io  # noqa: E402
from mnarfm.masks import rng_for  # noqa: E402
from mnarfm.windows import sample_windows  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_masks import mask_id  # noqa: E402


def per_ds(v, ds):
    """A config value may be one number or a {dataset: number} map (plan.md §9.2 sets L and H per dataset)."""
    return v[ds] if isinstance(v, dict) else v


def gap_onsets(rec, ys, L, split, cap, seed):
    out = []
    for e, (r, y) in enumerate(zip(rec, ys)):
        miss = ~r & np.isfinite(y)
        d = np.diff(np.concatenate([[0], miss.astype(np.int8), [0]]))
        starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        lo, hi = int(split[0] * len(y)), int(split[1] * len(y))
        for s, t in zip(starts, ends):
            if s >= L and lo <= s < hi:  # full context available; onset in the test portion
                out.append([e, int(s), int(t - s)])
    if len(out) > cap:
        idx = np.sort(rng_for(seed, "onsets").choice(len(out), cap, replace=False))
        out = [out[i] for i in idx]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    units, n_shard = [], cfg["shard_size"]
    for ds in cfg["datasets"]:
        L, H = per_ds(cfg["L"], ds), per_ds(cfg["H"], ds)
        common = {"model": a.model, "L": L, "H": H, "taus": cfg["taus"]}
        dpath = f"{cfg['data_dir']}/{ds}.parquet"
        ys = io.load_series(dpath)
        wins = sample_windows(ys, L, H, cfg["split"], per_ds(cfg["stride"], ds), cfg["n_windows"][ds], seed=cfg["run_id"])
        wl = [[w.entity, w.origin] for w in wins]
        for mech in cfg["mechanisms"]:
            for m in cfg["rates"]:
                for seed in cfg["seeds"]:
                    mid = mask_id(mech, m, seed)
                    mpath = f"{cfg['mask_dir']}/{ds}/{mid}.parquet"
                    if mech["name"] != "M0":
                        for k in range(0, len(wl), n_shard):
                            units.append({"run_id": cfg["run_id"], "config_id": f"tfc|{ds}|{mid}|{a.model}",
                                          "shard_id": k // n_shard, "cost": 6.0,
                                          "payload": {**common, "task": "tfc", "dataset": dpath, "mask": mpath,
                                                      "windows": wl[k : k + n_shard]}})
                    rec = io.load_mask(mpath, ys)
                    ons = gap_onsets(rec, ys, L, cfg["split"], per_ds(cfg["tnow_onsets"], ds), seed=(cfg["run_id"], mid))
                    for k in range(0, len(ons), n_shard):
                        units.append({"run_id": cfg["run_id"], "config_id": f"tnow|{ds}|{mid}|{a.model}",
                                      "shard_id": k // n_shard, "cost": 1.0,
                                      "payload": {**common, "task": "tnow", "dataset": dpath, "mask": mpath,
                                                  "onsets": ons[k : k + n_shard]}})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(units))
    print(f"{len(units)} units -> {a.out}")


if __name__ == "__main__":
    main()
