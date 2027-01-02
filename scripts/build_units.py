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
* ``b4_shared: true`` (G2 decision 8, from R027 on): B4-full leaves every per-mask T-fc unit and runs once per window
  in units ``tfc|<dataset>|B4shared|<model>`` (arms ``[B4-full]``, the set's ``M0_m30_s0`` path as a placeholder mask);
  ``aggregate_v2.broadcast_shared_b4`` copies those rows into every mask tag;
* ``arms_drop: {model: [arm, ...]}``: arms that duplicate another arm for that model;
* ``blocks`` (see make_masks.py): several grids in one run; a block may also set ``arms`` (per tag, over the
  top level), ``tasks`` ([tfc], [tnow] or both) and ``models`` (only these models get the block's units);
* a block's own ``n_windows: {dataset: n}`` (S3, G2 decision 2 revised: D1's primary T-fc block at 10,000 windows, its
  other blocks at the set's 5,000): that block's U-mode T-fc units on that dataset use a nested superset of the set's
  sample, i.e. the set's windows plus a seeded draw of the others (``superset_windows``), under the ref key
  ``<dataset>#n<n>``; B4shared then runs over the largest list the model uses. Read from every block of the config, so
  the shared windows file stays model-independent; n below the set's own count, MC arms and MV blocks are refused;
* ``model_tasks: {model: [tnow]}``: tasks a model runs at all (imputation FMs: T-now only);
* ``split: {dataset: test}``: a named split of the dataset's json ``split_index`` (absolute grid indices);
* ``mask_span`` (make_masks.py): T-now contexts must lie inside the span the masks exist on;
* Seeds (plan.md §17 Q23): ``window_seed`` (which forecast windows), ``gap_seed`` (which T-now gaps when they are
  subsampled) and ``unit_seed`` (matched arms inside a unit, carried as the payload's ``seed_key``). A V1 config may
  omit them (the run ID is used, as in V1); a config whose ``data_dir`` is a V2+ campaign folder must set all three,
  so that no evaluated sample depends on the run ID.
* ``unit_refs: true``: windows and onsets go to one shared file per run (``<units_dir>/<run_id>_windows.json``,
  ``<units_dir>/<run_id>_onsets.json``; ``units_dir`` defaults to ``units``, v2 configs set ``units/v2``) and units point into them; S3 batch 2 has ~8k units per model.
V2 keys (plan.md §2.3, §7.1; S0 2026-12-14):
* ``panels: {dataset: spec}`` — the channels an MC/MV unit reads besides its target: ``{kind: group}`` (the other
  entities whose name shares the prefix before the last "/", or the whole set when names have none: D5, D9, D12's
  file, D8's resolution), ``{kind: nearest, k: 7, period: calibration}`` (the k entities most correlated with the
  target on that period, D11), ``{kind: shadow, file: d03_coops_shadow}`` (the same entity in a covariate file, D3).
  ``cov_shift: {dataset: steps}`` sets the time-misaligned control (default 4·L).
* T-fc arms with a ``+`` (``B0-mnar+rec`` ...) get ``payload["covariates"]``; a block with ``mode: MV`` builds MV units
  (``payload["panel"]``, arms ``MV-full`` / ``MV-m0`` / ``MV-mnar`` [+ ``-ci``]).
* ``tnow_arms: {tag: [arm, ...]}`` (default ``[mnar]``): fixed-target histories (H4d) and MC arms for T-now.
* ``tasks`` may include ``tnow_retro`` (the two-sided track; ``retro_after`` steps after the gap, default H).
* ``model_kwargs: {model: {kwarg: value or {dataset: value}}}``: constructor arguments (e.g. seasonal-naive's season,
  a trained control's checkpoint).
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


def base_of(ds: str) -> str:
    """A dataset *view* ``<file>@<group>`` (e.g. ``d08_ett@ETTm1``) reads ``<file>``'s series and masks, restricted to
    entities named ``<group>/...``, with its own window geometry (R14: ETTm1 at H = 96, ETTh1 at H = 24)."""
    return ds.split("@", 1)[0]


def per_ds(v, ds):
    """A config value may be one value or a {dataset: value} map with an optional "default" key; a view falls back
    to its file's entry."""
    if isinstance(v, dict):
        for k in (ds, base_of(ds)):
            if k in v:
                return v[k]
        return v["default"]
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


def _put_ref(refs: dict, kind: str, key: str, value: list) -> None:
    """One shared-file entry; a second, different list under the same key is an error, not an overwrite (R024: D8's
    two views share one mask file, and ETTm1's onsets silently replaced ETTh1's under the bare mask path)."""
    old = refs.setdefault(kind, {}).get(key)
    if old is not None and old != value:
        raise ValueError(f"two different {kind} lists under one key {key!r}")
    refs[kind][key] = value


def onset_key(mpath: str, ds: str) -> str:
    """Key of a mask's onsets in the run's onsets file: the mask path, plus the view for a dataset view, whose
    entity filter gives it onsets of its own on the shared mask (``d08_ett@ETTh1`` and ``@ETTm1``)."""
    return f"{mpath}@{ds.split('@', 1)[1]}" if "@" in ds else mpath


def entity_filter(cfg, ds, meta_path):
    prefix = (cfg.get("entity_prefix") or {}).get(ds)
    if prefix is None and "@" in ds:
        prefix = ds.split("@", 1)[1] + "/"
    if prefix is None:
        return None
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    names = meta.get("entities") or meta.get("entity_names")
    keep = [i for i, n in enumerate(names) if str(n).startswith(prefix)]
    if not keep:
        raise ValueError(f"{ds}: no entity starts with {prefix!r}")
    return keep


def block_window_counts(cfg, ds) -> list[int]:
    """The window counts blocks set for ``ds`` with their own ``n_windows: {dataset: n}``, over every block of the config
    (not only the model's), so the run's shared windows file does not depend on the model being built."""
    out = set()
    for raw in cfg.get("blocks") or []:
        own = raw.get("n_windows")
        if own is None:
            continue
        if not isinstance(own, dict) or "default" in own:
            raise ValueError("a block's n_windows is a {dataset: n} map without a default (it extends named sets only)")
        if ds in own:
            out.add(int(own[ds]))
    return sorted(out)


def superset_windows(base: list, cands: list, n: int, seed) -> list:
    """``n`` windows that contain ``base`` (a block's larger sample; S3: D1's primary T-fc block at 10,000 windows over
    the set's 5,000): ``base`` plus a seeded draw from the other eligible windows ``cands``, in ``sample_windows``'
    (entity, origin) order. Every window of the set's sample is in the larger list, so the other blocks' windows are a
    subset of the large block's and their contrasts stay paired with it."""
    have = {tuple(w) for w in base}
    rest = [list(w) for w in cands if tuple(w) not in have]
    k = max(0, min(int(n) - len(base), len(rest)))
    pick = np.sort(rng_for(seed, "windows-superset", int(n)).choice(len(rest), k, replace=False)) if k else []
    return sorted([list(w) for w in base] + [rest[i] for i in pick])


def _prefix(name: str) -> str:
    return name.rsplit("/", 1)[0] if "/" in name else ""


def panel_map(cfg, ds, ys, meta_path) -> dict | None:
    """{"file": covariate series path or None, "of": {entity: [channels]}} for the dataset's panel spec, or None."""
    spec = (cfg.get("panels") or {}).get(ds)
    if spec is None:
        return None
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    names = [str(n) for n in (meta.get("entity_names") or meta.get("entities") or range(len(ys)))]
    kind = spec["kind"]
    if kind == "group":
        of = {str(e): [c for c in range(len(ys)) if c != e and _prefix(names[c]) == _prefix(names[e])] for e in range(len(ys))}
        return {"file": None, "of": of}
    if kind == "shadow":
        f = str(Path(cfg["data_dir"]) / f"{spec['file']}.parquet")
        ensure(f)
        return {"file": f, "of": {str(e): [e] for e in range(len(ys))}}
    if kind == "nearest":
        k = int(spec.get("k", 7))
        lo, hi = json.loads(Path(meta_path).read_text(encoding="utf-8"))["split_index"][spec.get("period", "calibration")]
        X = np.stack([np.asarray(y[lo:hi], float) for y in ys])
        X = (X - np.nanmean(X, axis=1, keepdims=True)) / np.nanstd(X, axis=1, keepdims=True)
        ok = np.isfinite(X)
        Z = np.where(ok, X, 0.0)
        corr = (Z @ Z.T) / np.maximum(ok.astype(float) @ ok.T.astype(float), 1.0)
        np.fill_diagonal(corr, -np.inf)
        return {"file": None, "of": {str(e): [int(c) for c in np.argsort(-corr[e], kind="stable")[:k]] for e in range(len(ys))}}
    raise ValueError(f"{ds}: panel kind {kind!r}: group, nearest or shadow")


def _restrict(pm: dict, entities) -> dict:
    return {**{k: v for k, v in pm.items() if k != "of"}, "of": {str(e): pm["of"][str(e)] for e in sorted(set(entities))}}


def model_kwargs(cfg, model, ds) -> dict | None:
    kw = (cfg.get("model_kwargs") or {}).get(model)
    return None if not kw else {k: per_ds(v, ds) for k, v in kw.items()}


TFC_DEFAULT_ARMS = ["B0-mnar", "B0-m0", "B4-full", "B0LI-mnar", "B0LI-m0", "OS-mnar"]  # tasks.tfc_task's default


def tfc_arms(cfg, tag, seed, model):
    arms = (cfg.get("arms") or {}).get(tag)
    if arms is None:
        if not cfg.get("b4_shared"):
            return None  # tasks.tfc_task default
        arms = list(TFC_DEFAULT_ARMS)
    b4 = cfg.get("b4_seeds")
    if cfg.get("b4_shared") or (b4 is not None and seed not in b4):  # b4_shared: one B4-full pass per window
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
        tasks = [t for t in blk.get("tasks", ["tfc", "tnow"]) if t in allowed]  # tnow_retro only where model_tasks names it
        if tasks:
            top = {k: v for k, v in cfg.items() if k != "blocks"}  # b4_seeds, arms_drop, ... unless the block sets them
            out.append(({**top, **blk, "arms": {**(cfg.get("arms") or {}), **(blk.get("arms") or {})},
                         "block_n_windows": blk.get("n_windows") or {}}, tasks))  # the block's own, not the top level's
    return out


SEED_KEYS = ("window_seed", "gap_seed", "unit_seed")
TASK_OF = {"tfc": "tfc", "tfcmc": "tfc", "tfcmv": "tfc", "tnow": "tnow", "tnowmc": "tnow", "tnowretro": "tnow_retro"}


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
    mblocks = _model_blocks(cfg, model)
    datasets = list(dict.fromkeys(ds for blk, _ in mblocks for ds in blk["datasets"]))
    for ds in datasets:
        wref, oref = ref_file(cfg, "windows", ds), ref_file(cfg, "onsets", ds)
        L, H = per_ds(cfg["L"], ds), per_ds(cfg["H"], ds)
        common = {"model": model, "L": L, "H": H, "taus": cfg["taus"],
                  **({"seed_key": cfg["unit_seed"]} if "unit_seed" in cfg else {})}
        mkw = model_kwargs(cfg, model, ds)
        if mkw:
            common["model_kwargs"] = mkw
        dpath = f"{cfg['data_dir']}/{base_of(ds)}.parquet"
        ensure(dpath)
        ys = io.load_series(dpath)
        meta_path = Path(dpath).with_suffix(".json")
        split = resolve_split(cfg, ds, meta_path)
        span = span_of(cfg, base_of(ds))
        ents = entity_filter(cfg, ds, meta_path)
        nw = per_ds(cfg["n_windows"], ds)
        wins = sample_windows(ys, L, H, split, per_ds(cfg["stride"], ds), None if nw == "all" else int(nw),
                              seed=cfg.get("window_seed", run), entities=ents)
        wl = [[w.entity, w.origin] for w in wins]
        ext, all_w = {}, None  # a block's own n_windows -> (ref key, nested superset of wl)
        for n in block_window_counts(cfg, ds):
            if n < len(wl):
                raise ValueError(f"{ds}: a block's n_windows ({n}) is below the set's sample ({len(wl)}); only a larger,"
                                 " nested sample is supported")
            if all_w is None:
                all_w = [[w.entity, w.origin] for w in sample_windows(ys, L, H, split, per_ds(cfg["stride"], ds), None,
                                                                      seed=cfg.get("window_seed", run), entities=ents)]
            big = superset_windows(wl, all_w, n, seed=(cfg.get("window_seed", run), ds))
            ext[n] = (ds, wl) if len(big) == len(wl) else (f"{ds}#n{n}", big)
            if use_refs and ext[n][0] != ds:
                _put_ref(refs, "windows", ext[n][0], big)
        pm = panel_map(cfg, ds, ys, meta_path)
        if pm is not None:
            pm["shift"] = int(per_ds(cfg.get("cov_shift", {"default": 4 * L}), ds))
        wl_panel = [w for w in wl if pm is not None and pm["of"][str(w[0])]]  # MC/MV: targets with partner channels
        if use_refs:
            _put_ref(refs, "windows", ds, wl)
            if pm is not None:
                _put_ref(refs, "windows", f"{ds}#panel", wl_panel)
        print(f"{ds}: {len(wl)} T-fc windows", file=sys.stderr)
        runs_tfc = any(ds in blk["datasets"] and "tfc" in tasks and blk.get("mode") != "MV" for blk, tasks in mblocks)
        if cfg.get("b4_shared") and runs_tfc:
            # G2 decision 8 (§19 2026-12-26): B4-full (the complete context) does not depend on the mask, so it runs once
            # per window in its own unit and aggregate_v2.broadcast_shared_b4 gives it to every mask tag; no contrast then
            # mixes two B4 passes (R024: TimesFM 2.5's B4-full differed across tags at float level). The mask path is
            # only a valid file for the task's loader: B4-full reads every eligible point.
            b4_mask = f"{cfg['mask_dir']}/{base_of(ds)}/{mask_id({'name': 'M0'}, 0.3, 0)}.parquet"
            n_b4 = max((blk["block_n_windows"].get(ds) or 0 for blk, tasks in mblocks
                        if ds in blk["datasets"] and "tfc" in tasks and blk.get("mode") != "MV"), default=0)
            b4_key, b4_wl = ext[n_b4] if n_b4 else (ds, wl)  # the largest list this model's T-fc blocks use
            for k in range(0, len(b4_wl), n_shard):
                chunk = b4_wl[k : k + n_shard]
                it = {"ref": wref, "key": b4_key, "lo": k, "hi": k + len(chunk)} if use_refs else chunk
                units.append({"run_id": run, "config_id": f"tfc|{ds}|B4shared|{model}", "shard_id": k // n_shard,
                              "cost": len(chunk) / 100, "payload": {**common, "task": "tfc", "dataset": dpath,
                                                                    "mask": b4_mask, "windows": it, "arms": ["B4-full"]}})
        for blk, tasks in mblocks:
            if ds not in blk["datasets"]:
                continue
            for mech in blk["mechanisms"]:
                for m in blk["rates"]:
                    for seed in blk["seeds"]:
                        mid = mask_id(mech, m, seed)
                        if mid in skipped(cfg, base_of(ds)):
                            continue
                        tag = mid.rsplit("_m", 1)[0]
                        mpath = f"{cfg['mask_dir']}/{base_of(ds)}/{mid}.parquet"
                        mv = blk.get("mode") == "MV"

                        def emit(kind, items, ref_file, ref_key, payload_extra, n_arms, ents_of):
                            for k in range(0, len(items), n_shard):
                                chunk = items[k : k + n_shard]
                                it = {"ref": ref_file, "key": ref_key, "lo": k, "hi": k + len(chunk)} if use_refs else chunk
                                key = "windows" if kind.startswith("tfc") else "onsets"
                                payload = {**common, "task": TASK_OF[kind], "dataset": dpath, "mask": mpath, key: it,
                                           **payload_extra(chunk)}
                                units.append({"run_id": run, "config_id": f"{kind}|{ds}|{mid}|{model}",
                                              "shard_id": k // n_shard, "cost": len(chunk) * n_arms / 100, "payload": payload})

                        if "tfc" in tasks and (mech["name"] != "M0" or mv):
                            arms = tfc_arms(blk, tag, seed, model)
                            bn = blk["block_n_windows"].get(ds)
                            if bn and (mv or any("+" in a for a in arms or [])):
                                raise ValueError(f"{ds}: a block's own n_windows applies to U-mode T-fc only (MC / MV "
                                                 "use the set's panel windows)")
                            wkey, wlist = ext[bn] if bn else (ds, wl)
                            if mv:
                                if pm is None:
                                    raise ValueError(f"{ds}: MV units need panels[{ds!r}] in the config")
                                mv_arms = arms or ["MV-full", "MV-m0", "MV-mnar"]
                                emit("tfcmv", wl_panel, wref, f"{ds}#panel",
                                     lambda ch: {"arms": mv_arms, "mode": "MV", "panel": _restrict(pm, [e for e, _ in ch])},
                                     len(mv_arms), None)
                            else:
                                plain = None if arms is None else [a for a in arms if "+" not in a]
                                mc = [] if arms is None else [a for a in arms if "+" in a]
                                if mc and pm is None:
                                    raise ValueError(f"{ds}: MC arms need panels[{ds!r}] in the config")
                                if plain is None or plain:
                                    emit("tfc", wlist, wref, wkey, lambda ch: {} if plain is None else {"arms": plain},
                                         len(plain or [0] * 6), None)
                                if mc:
                                    emit("tfcmc", wl_panel, wref, f"{ds}#panel",
                                         lambda ch: {"arms": mc, "covariates": _restrict(pm, [e for e, _ in ch])}, len(mc), None)
                        if "tnow" not in tasks and "tnow_retro" not in tasks:
                            continue
                        ensure_mask(mpath)
                        rec = io.load_mask(mpath, ys)
                        ons = gap_onsets(rec, ys, L, split, per_ds(cfg["tnow_onsets"], ds), seed=(cfg.get("gap_seed", run), mid),
                                         entities=ents, ctx_lo=0 if span is None else span[0])
                        t_arms = (blk.get("tnow_arms") or {}).get(tag)
                        t_plain = None if t_arms is None else [a for a in t_arms if "+" not in a]
                        t_mc = [] if t_arms is None else [a for a in t_arms if "+" in a]
                        if t_mc and pm is None:
                            raise ValueError(f"{ds}: MC T-now arms need panels[{ds!r}] in the config")
                        ons_panel = [o for o in ons if pm is not None and pm["of"][str(o[0])]]
                        okey = onset_key(mpath, ds)
                        if use_refs:
                            _put_ref(refs, "onsets", okey, ons)
                            if t_mc:
                                _put_ref(refs, "onsets", f"{okey}#panel", ons_panel)
                        if "tnow" in tasks and (t_plain is None or t_plain):
                            emit("tnow", ons, oref, okey, lambda ch: {} if t_plain is None else {"arms": t_plain},
                                 len(t_plain or [0]), None)
                        if "tnow" in tasks and t_mc:
                            emit("tnowmc", ons_panel, oref, f"{okey}#panel",
                                 lambda ch: {"arms": t_mc, "covariates": _restrict(pm, [e for e, _, _ in ch])}, len(t_mc), None)
                        if "tnow_retro" in tasks:
                            ra = int(per_ds(blk.get("retro_after", H), ds))
                            emit("tnowretro", ons, oref, okey, lambda ch: {"retro_after": ra}, 1, None)
    keys = [(u["config_id"], u["shard_id"]) for u in units]
    if len(keys) != len(set(keys)):
        raise ValueError(f"{model}: two blocks give the same (config, shard); a mask may appear once per task")
    return units


def ref_file(cfg, kind: str, ds: str) -> str:
    """The shared ``kind`` file (windows / onsets) a unit of dataset ``ds`` points into: ``<run>_<kind>.json``, or with
    ``unit_refs: per_dataset`` one file per dataset (view) ``<run>_<kind>_<ds>.json`` (S3: 1,667 onsets per mask over
    ~3,400 masks is ~72 MB in one file, above the 50 MB per-file limit of plan.md rule 9 and prepare.yml)."""
    udir, run = cfg.get("units_dir", "units"), cfg["run_id"]
    return f"{udir}/{run}_{kind}_{ds}.json" if cfg.get("unit_refs") == "per_dataset" else f"{udir}/{run}_{kind}.json"


def ref_dataset(kind: str, key: str) -> str:
    """The dataset (view) of a shared-file key: windows ``<ds>[#...]``; onsets ``<mask_dir>/<file>/<id>.parquet[@view]
    [#panel]`` (onset_key)."""
    k = key.split("#", 1)[0]
    if kind == "windows":
        return k
    path, _, view = k.partition(".parquet")
    return Path(path).parent.name + view


def write_refs(cfg, refs):
    """Merge this model's windows and onsets into the run's shared files (identical for every model)."""
    files = {}
    for kind in ("windows", "onsets"):
        for k, v in (refs.get(kind) or {}).items():
            files.setdefault((kind, ref_file(cfg, kind, ref_dataset(kind, k))), {})[k] = v
    for (kind, f), entries in files.items():
        p = Path(f)
        old = json.loads(p.read_text()) if p.exists() else {}
        for k, v in entries.items():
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
