"""Build the work units of one stage config for one model (T-fc + T-now). CPU only.

    python scripts/build_units.py --config configs/v1/S2_probe.yaml --model chronos2 --out units/v1/R001_chronos2.json
    python scripts/build_units.py --config configs/v1/S3_b1.yaml --model sundial --out units/v1/R009_S3_b1_sundial.json --parts 2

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
* ``arms_drop: {model: [arm, ...]}``: arms that duplicate another arm for that model;
* ``blocks`` (see make_masks.py): several grids in one run; a block may also set ``arms`` (per tag, over the
  top level), ``tasks`` ([tfc], [tnow] or both) and ``models`` (only these models get the block's units);
* ``model_tasks: {model: [tnow]}``: tasks a model runs at all (imputation FMs: T-now only);
* ``split: {dataset: test}``: a named split of the dataset's json ``split_index`` (absolute grid indices);
* ``mask_span`` (make_masks.py): T-now contexts must lie inside the span the masks exist on;
* Seeds (plan.md §17 Q23): ``window_seed`` (which forecast windows), ``gap_seed`` (which T-now gaps when they are
  subsampled) and ``unit_seed`` (matched arms inside a unit, carried as the payload's ``seed_key``). A V1 config may
  omit them (the run ID is used, as in V1); a config whose ``data_dir`` is a V2+ campaign folder must set all three,
  so that no evaluated sample depends on the run ID.
* ``unit_refs: true``: windows and onsets go to one shared file per run (``<units_dir>/<run_id>_windows.json``,
  ``<units_dir>/<run_id>_onsets.json``; ``units_dir`` defaults to ``units``, v2 configs set ``units/v2``) and units point into them; S3 batch 2 has ~8k units per model.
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
from mnarfm.data import ensure, ensure_mask  # noqa: E402
from mnarfm.masks import rng_for  # noqa: E402
from mnarfm.windows import sample_windows, split_bounds  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_masks import blocks, mask_id, skipped, span_of  # noqa: E402


def per_ds(v, ds):
    """A config value may be one value or a {dataset: value} map with an optional "default" key."""
    if isinstance(v, dict):
        return v[ds] if ds in v else v["default"]
    return v


def resolve_split(cfg, ds, meta_path):
    """Fractions as given, or a named split resolved to absolute indices from the dataset's json."""
    split = per_ds(cfg["split"], ds)
    if isinstance(split, str):
        return {"index": json.loads(Path(meta_path).read_text())["split_index"][split]}
    return split


def gap_onsets(rec, ys, L, split, cap, seed, entities=None, ctx_lo=0):
    """Gap onsets in the split with a full context; ``ctx_lo`` (a mask span's start) bounds the context."""
    out = []
    allowed = None if entities is None else set(entities)
    for e, (r, y) in enumerate(zip(rec, ys)):
        if allowed is not None and e not in allowed:
            continue
        miss = ~r & np.isfinite(y)
        d = np.diff(np.concatenate([[0], miss.astype(np.int8), [0]]))
        starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        lo, hi = split_bounds(split, len(y))
        for s, t in zip(starts, ends):
            if s - L >= ctx_lo and lo <= s < hi:  # full context available; onset in the test portion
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


def _model_blocks(cfg, model):
    """(block, tasks) pairs this model runs, block arms merged over the top-level arms."""
    allowed = set((cfg.get("model_tasks") or {}).get(model, ["tfc", "tnow"]))
    out = []
    for blk in blocks(cfg):
        if "models" in blk and model not in blk["models"]:
            continue
        tasks = [t for t in blk.get("tasks", ["tfc", "tnow"]) if t in allowed]
        if tasks:
            top = {k: v for k, v in cfg.items() if k != "blocks"}  # b4_seeds, arms_drop, ... unless the block sets them
            out.append(({**top, **blk, "arms": {**(cfg.get("arms") or {}), **(blk.get("arms") or {})}}, tasks))
    return out


SEED_KEYS = ("window_seed", "gap_seed", "unit_seed")


def check_seeds(cfg):
    """A V2+ config (its data_dir is a campaign folder other than v1) must name every seed explicitly."""
    from mnarfm.data import campaign

    if campaign(Path(cfg["data_dir"])) == "v1":
        return
    missing = [k for k in SEED_KEYS if k not in cfg]
    if missing:
        raise ValueError(f"{cfg['run_id']}: a {campaign(Path(cfg['data_dir']))} config must set {missing} "
                         "(seeds must not depend on the run ID; plan.md §17 Q23)")


def build(cfg, model, refs=None):
    """Units of one model. ``refs`` (dict, filled here) collects windows and onsets when ``unit_refs`` is set."""
    check_seeds(cfg)
    units, n_shard, run = [], cfg["shard_size"], cfg["run_id"]
    use_refs = bool(cfg.get("unit_refs")) and refs is not None
    udir = cfg.get("units_dir", "units")
    wref, oref = f"{udir}/{run}_windows.json", f"{udir}/{run}_onsets.json"
    mblocks = _model_blocks(cfg, model)
    datasets = list(dict.fromkeys(ds for blk, _ in mblocks for ds in blk["datasets"]))
    for ds in datasets:
        L, H = per_ds(cfg["L"], ds), per_ds(cfg["H"], ds)
        common = {"model": model, "L": L, "H": H, "taus": cfg["taus"],
                  **({"seed_key": cfg["unit_seed"]} if "unit_seed" in cfg else {})}
        dpath = f"{cfg['data_dir']}/{ds}.parquet"
        ensure(dpath)
        ys = io.load_series(dpath)
        meta_path = Path(dpath).with_suffix(".json")
        split = resolve_split(cfg, ds, meta_path)
        span = span_of(cfg, ds)
        ents = entity_filter(cfg, ds, meta_path)
        nw = per_ds(cfg["n_windows"], ds)
        wins = sample_windows(ys, L, H, split, per_ds(cfg["stride"], ds), None if nw == "all" else int(nw),
                              seed=cfg.get("window_seed", run), entities=ents)
        wl = [[w.entity, w.origin] for w in wins]
        if use_refs:
            refs.setdefault("windows", {})[ds] = wl
        print(f"{ds}: {len(wl)} T-fc windows", file=sys.stderr)
        for blk, tasks in mblocks:
            if ds not in blk["datasets"]:
                continue
            for mech in blk["mechanisms"]:
                for m in blk["rates"]:
                    for seed in blk["seeds"]:
                        mid = mask_id(mech, m, seed)
                        if mid in skipped(cfg, ds):
                            continue
                        tag = mid.rsplit("_m", 1)[0]
                        mpath = f"{cfg['mask_dir']}/{ds}/{mid}.parquet"
                        if "tfc" in tasks and mech["name"] != "M0":
                            arms = tfc_arms(blk, tag, seed, model)
                            for k in range(0, len(wl), n_shard):
                                chunk = wl[k : k + n_shard]
                                win = {"ref": wref, "key": ds, "lo": k, "hi": k + len(chunk)} if use_refs else chunk
                                payload = {**common, "task": "tfc", "dataset": dpath, "mask": mpath, "windows": win}
                                if arms is not None:
                                    payload["arms"] = arms
                                units.append({"run_id": run, "config_id": f"tfc|{ds}|{mid}|{model}",
                                              "shard_id": k // n_shard, "cost": len(chunk) * len(arms or [0] * 6) / 100,
                                              "payload": payload})
                        if "tnow" not in tasks:
                            continue
                        ensure_mask(mpath)
                        rec = io.load_mask(mpath, ys)
                        ons = gap_onsets(rec, ys, L, split, per_ds(cfg["tnow_onsets"], ds), seed=(cfg.get("gap_seed", run), mid),
                                         entities=ents, ctx_lo=0 if span is None else span[0])
                        if use_refs:
                            refs.setdefault("onsets", {})[mpath] = ons
                        for k in range(0, len(ons), n_shard):
                            chunk = ons[k : k + n_shard]
                            on = {"ref": oref, "key": mpath, "lo": k, "hi": k + len(chunk)} if use_refs else chunk
                            units.append({"run_id": run, "config_id": f"tnow|{ds}|{mid}|{model}",
                                          "shard_id": k // n_shard, "cost": len(chunk) / 100,
                                          "payload": {**common, "task": "tnow", "dataset": dpath, "mask": mpath,
                                                      "onsets": on}})
    keys = [(u["config_id"], u["shard_id"]) for u in units]
    if len(keys) != len(set(keys)):
        raise ValueError(f"{model}: two blocks give the same (config, shard); a mask may appear once per task")
    return units


def write_refs(cfg, refs):
    """Merge this model's windows and onsets into the run's shared files (identical for every model)."""
    run = cfg["run_id"]
    for kind in ("windows", "onsets"):
        if kind not in refs:
            continue
        p = Path(cfg.get("units_dir", "units")) / f"{run}_{kind}.json"
        old = json.loads(p.read_text()) if p.exists() else {}
        for k, v in refs[kind].items():
            if k in old and old[k] != v:
                raise RuntimeError(f"{p}: {kind} of {k} differ between models (they must be model-independent)")
            old[k] = v
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(old, separators=(",", ":")))


def split_parts(units, n):
    """Greedy longest-processing-time split into n parts of near-equal total cost; each part keeps the
    file order (dataset, mask, shard), so a worker's mask cache is not thrashed."""
    parts, load = [[] for _ in range(n)], [0.0] * n
    order = sorted(range(len(units)), key=lambda i: -units[i]["cost"])
    for i in order:
        j = int(np.argmin(load))
        parts[j].append(i)
        load[j] += units[i]["cost"]
    return [[units[i] for i in sorted(p)] for p in parts]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", type=int, default=1)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    refs = {}
    units = build(cfg, a.model, refs)
    if refs:
        write_refs(cfg, refs)
    if not units:
        sys.exit(f"{a.model}: no units in {a.config}")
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
