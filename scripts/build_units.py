"""Build the work units of one stage config for one model (T-fc + T-now). CPU only.

    python scripts/build_units.py --config configs/S2_probe.yaml --model chronos2 --out units/R001_chronos2.json
    python scripts/build_units.py --config configs/S3_b1.yaml --model sundial --out units/R009_S3_b1_sundial.json --parts 2

Windows are shared by all masks of a dataset (matched-target design, plan.md §7.1). T-fc runs on every
mask except plain M0 (its matched M0 arm is built inside the task, L18; M0b runs T-fc because its own
matched-M0 arm measures the pure hole-shape effect); T-now runs on every mask, M0 included.

Per-dataset config values may be one value or a ``{dataset: value, default: value}`` map: L, H, stride,
split, n_windows (``all`` keeps every eligible window), tnow_onsets. Optional keys:
* ``entity_prefix: {dataset: "valve1/"}``: only entities whose name starts with the prefix (datasets split
  by entity, e.g. D12; the names come from the dataset's json meta);
* ``arms: {mechanism tag: [arm, ...]}``: T-fc arms per mechanism (default: every arm of ``tasks.tfc_task``);
* ``b4_seeds: [0]``: the mask-independent B4-full arm runs only for these seeds (it is identical across
  masks of one window, so repeating it wastes GPU time);
* ``arms_drop: {model: [arm, ...]}``: arms that duplicate another arm for that model.
``--parts N`` writes N unit files (``<out stem>_p1.json`` ...) with balanced cost, for slow models that
are split across Kaggle accounts.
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
    """A config value may be one value or a {dataset: value} map with an optional "default" key."""
    if isinstance(v, dict):
        return v[ds] if ds in v else v["default"]
    return v


def gap_onsets(rec, ys, L, split, cap, seed, entities=None):
    out = []
    allowed = None if entities is None else set(entities)
    for e, (r, y) in enumerate(zip(rec, ys)):
        if allowed is not None and e not in allowed:
            continue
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


def entity_filter(cfg, ds, meta_path):
    prefix = (cfg.get("entity_prefix") or {}).get(ds)
    if prefix is None:
        return None
    names = json.loads(Path(meta_path).read_text())["entities"]
    keep = [i for i, n in enumerate(names) if str(n).startswith(prefix)]
    if not keep:
        raise ValueError(f"{ds}: no entity starts with {prefix!r}")
    return keep


def tfc_arms(cfg, tag, seed, model):
    arms = (cfg.get("arms") or {}).get(tag)
    if arms is None:
        return None  # tasks.tfc_task default
    b4 = cfg.get("b4_seeds")
    if b4 is not None and seed not in b4:
        arms = [a for a in arms if a != "B4-full"]
    drop = set((cfg.get("arms_drop") or {}).get(model, []))  # e.g. Sundial: its B0 path *is* linear interpolation
    return [a for a in arms if a not in drop]


def build(cfg, model):
    units, n_shard = [], cfg["shard_size"]
    for ds in cfg["datasets"]:
        L, H = per_ds(cfg["L"], ds), per_ds(cfg["H"], ds)
        split = per_ds(cfg["split"], ds)
        common = {"model": model, "L": L, "H": H, "taus": cfg["taus"]}
        dpath = f"{cfg['data_dir']}/{ds}.parquet"
        ys = io.load_series(dpath)
        ents = entity_filter(cfg, ds, Path(dpath).with_suffix(".json"))
        nw = per_ds(cfg["n_windows"], ds)
        wins = sample_windows(ys, L, H, split, per_ds(cfg["stride"], ds), None if nw == "all" else int(nw),
                              seed=cfg.get("window_seed", cfg["run_id"]), entities=ents)
        wl = [[w.entity, w.origin] for w in wins]
        print(f"{ds}: {len(wl)} T-fc windows", file=sys.stderr)
        for mech in cfg["mechanisms"]:
            for m in cfg["rates"]:
                for seed in cfg["seeds"]:
                    mid = mask_id(mech, m, seed)
                    tag = mid.rsplit("_m", 1)[0]
                    mpath = f"{cfg['mask_dir']}/{ds}/{mid}.parquet"
                    if mech["name"] != "M0":
                        arms = tfc_arms(cfg, tag, seed, model)
                        for k in range(0, len(wl), n_shard):
                            payload = {**common, "task": "tfc", "dataset": dpath, "mask": mpath, "windows": wl[k : k + n_shard]}
                            if arms is not None:
                                payload["arms"] = arms
                            units.append({"run_id": cfg["run_id"], "config_id": f"tfc|{ds}|{mid}|{model}",
                                          "shard_id": k // n_shard, "cost": float(len(arms or [0] * 6)),
                                          "payload": payload})
                    rec = io.load_mask(mpath, ys)
                    ons = gap_onsets(rec, ys, L, split, per_ds(cfg["tnow_onsets"], ds), seed=(cfg["run_id"], mid),
                                     entities=ents)
                    for k in range(0, len(ons), n_shard):
                        units.append({"run_id": cfg["run_id"], "config_id": f"tnow|{ds}|{mid}|{model}",
                                      "shard_id": k // n_shard, "cost": 1.0,
                                      "payload": {**common, "task": "tnow", "dataset": dpath, "mask": mpath,
                                                  "onsets": ons[k : k + n_shard]}})
    return units


def split_parts(units, n):
    """Greedy longest-processing-time split into n parts of near-equal total cost."""
    parts, load = [[] for _ in range(n)], [0.0] * n
    for u in sorted(units, key=lambda u: -u["cost"]):
        i = int(np.argmin(load))
        parts[i].append(u)
        load[i] += u["cost"]
    return parts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", type=int, default=1)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    units = build(cfg, a.model)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.parts == 1:
        out.write_text(json.dumps(units))
        print(f"{len(units)} units -> {out}")
        return
    for i, part in enumerate(split_parts(units, a.parts), 1):
        p = out.with_name(f"{out.stem}_p{i}.json")
        p.write_text(json.dumps(part))
        print(f"{len(part)} units (cost {sum(u['cost'] for u in part):.0f}) -> {p}")


if __name__ == "__main__":
    main()
