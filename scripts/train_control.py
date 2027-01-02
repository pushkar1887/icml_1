"""Train one trained control (plan.md §7.4) on masked windows of one dataset / one mask file.

    python scripts/train_control.py --model saits --data data/processed/v2/d02_aqs.parquet \
        --mask <calibration-mask> --val-mask <validation-mask> --split calibration --val-split val \
        --L 512 --H 24 --n-train 2000 --n-val 300 --seed 0 [--search] --out data/tmp/controls/d02_aqs_M2a-up_saits_s0

Models: saits brits csdi grud dmm ctf (``mnarfm.controls``). The series are masked by the mask file (NaN = not
recorded) before the windows are cut, so ``fit`` receives only recorded values: there is no truth anywhere in this
script's training path. ``--masks-from <test mask>`` (instead of ``--mask``) generates the training and validation masks
on the fly from that mask's json (``mnarfm.train_masks``; for banks that hold test-span masks only). Windows: ``windows.sample_windows`` inside the split (fractions ``a,b`` or a name from the
dataset json's ``split_index``, as ``build_units.resolve_split``); every window is L + H wide: the forecasters read
[:L] as context and [L:] as target, the imputers' causal track needs the same width (use ``--retro-only`` for
width L + H + retro_after, default retro_after=H, matching tasks.py). Window positions use ``--window-seed`` (default 0), so the three
model seeds of a cell train on the same windows. ``--entities`` restricts the pool; ``--channels e0,e1,...`` makes
panel windows: target = entity e0, covariates = the other listed entities at the same time stamps (MC mode).

Weights are written under ``data/tmp/`` (git-ignored), a Kaggle output folder or a run folder outside the repository; any
other place inside the repository is refused. ``--search`` runs the authors' defaults + ``--n-trials`` random trials
scored by the validation loss; the best trial's fit is the final model (G2 decision 9: no refit; ``search.json`` holds
every trial). ``--hp-from <search.json>`` trains with that search's best hyper-parameters (decision 9: the search runs
on training seed 1, seeds 2-3 reuse its settings); budget keys given with ``--hp`` (epochs, patience) still apply.

Worker contract (S3 scheduler, plan.md §12; Pushkar's rules: save progress, resume, never redo finished work):
* progress goes to ``<out>/ckpt/`` (every epoch of a fit_loop control; every trial of a search, see
  ``mnarfm.controls.base``); a restarted command resumes from it, a PyPOTS fit (SAITS) restarts from epoch 1;
* ``search.json``, ``run.json``, ``config.json`` and last ``weights.pt`` are written atomically: ``weights.pt`` is the
  done marker. If it exists the command exits 0 at once (idempotent); ``<out>/ckpt/`` is removed after it is written;
* exit 0 = done; exit 75 = CUDA out of memory (nothing final written, progress kept: retry later; batch sizes never
  change because of memory pressure); any other non-zero exit = failure;
* ``MNARFM_TORCH_THREADS=<k>`` (set by the scheduler) -> ``torch.set_num_threads(k)``.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mnarfm import io  # noqa: E402
from mnarfm.train_masks import masks_like  # noqa: E402
from mnarfm.windows import apply_mask, sample_windows, split_bounds  # noqa: E402

FAMILY_KEYS = ("mechanism", "direction", "side", "m", "b", "dur", "mean_dur", "link", "calib")
EXIT_OOM = 75  # worker contract: CUDA out of memory, nothing final written, retry later
DONE = "weights.pt"  # written last (atomically): the done marker


def resolve_split(spec: str, meta_path: Path, source=None):
    """``"a,b"`` -> fractions; a name -> ``{"index": [s, t]}`` from the dataset json (build_units.resolve_split)."""
    if "," in spec:
        a, b = (float(x) for x in spec.split(","))
        if not 0 <= a < b <= 1:
            raise ValueError("invalid split fractions")
        return [a, b]
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    if spec in meta.get("entity_split", {}):
        return [0.0, 1.0]
    idx = meta.get("split_index", {})
    if source:
        idx = idx[source]
    if spec not in idx or isinstance(idx[spec], dict):
        raise ValueError(f"undefined split {spec!r}: select a source or use explicit fractions")
    return {"index": idx[spec]}


def _partition(meta, ys, split, role, entities, channels, source):
    """Restrict the calibration and validation populations without renumbering the entities."""
    names = meta.get("entities", [])
    candidates = set(range(len(ys)))
    idx = meta.get("split_index", {})
    if source:
        idx = idx[source]
        candidates &= {i for i, name in enumerate(names) if name.startswith(source + "/")}
    if any(isinstance(v, dict) for v in idx.values()):
        raise ValueError("multi-source datasets require --source")
    groups = meta.get("entity_split", {})
    if groups:
        allowed = set(groups[role])
        candidates &= {i for i, name in enumerate(names) if name in allowed}
    if meta.get("name") == "d12_skab":
        candidates &= {i for i, r in enumerate(meta["roles"]) if r["role"] == "calibration"}
    if channels is not None:
        if entities is not None or len(set(channels)) != len(channels) or len(channels) < 2:
            raise ValueError("provide distinct aligned MC channels instead of --entities")
        if groups or not set(channels) <= candidates or len({len(ys[i]) for i in channels}) != 1:
            raise ValueError("MC channels must belong to a single aligned panel")
        if meta.get("roles") and len({meta["roles"][i]["file"] for i in channels}) != 1:
            raise ValueError("MC channels must belong to the same recording")
        entities = [channels[0]]
    if entities is not None:
        if not set(entities) <= candidates:
            raise ValueError(f"invalid {role} entities or held-out data requested")
        candidates = set(entities)
    if not candidates:
        raise ValueError(f"empty {role} entity partition")
    for e in candidates:
        lo, hi = split_bounds(split, len(ys[e]))
        s, t = idx.get(role, (0, len(ys[e])))
        if not 0 <= s <= lo < hi <= t or ("test" in idx and hi > idx["test"][0]):
            raise ValueError(f"outside declared {role} split")
    return sorted(candidates)


def _mask(path, data, ys, split, entities):
    p = Path(path)
    spec = io.load_mask_meta(p)
    if spec.get("dataset") != data.stem or not spec.get("mechanism"):
        raise ValueError(f"{p}: missing or incompatible dataset and mechanism metadata")
    if not p.is_file() or spec.get("file_sha256") != io.file_sha256(p):
        raise ValueError(f"{p}: mask file absent or checksum mismatch")
    if "span" in spec:
        start, end = spec["span"]
        if any(lo < start or hi > end for lo, hi in (split_bounds(split, len(ys[e])) for e in entities)):
            raise ValueError(f"{p}: mask span does not cover requested split")
    return io.load_mask(p, ys), {k: spec.get(k) for k in FAMILY_KEYS}


def generated_masks(path, data, ys, splits, ents, seed):
    """``--masks-from``: (recorded, diagnostics) per role "train" / "val" and the family of the test mask. ``splits`` and
    ``ents`` are dicts by role. Empirical durations come from the training span for both roles."""
    spec = io.load_mask_meta(path)
    if spec.get("dataset") != data.stem or not spec.get("mechanism"):
        raise ValueError(f"{path}: missing or incompatible dataset and mechanism metadata")
    recs, diags = {}, {}
    for role in ("train", "val"):
        recs[role], diags[role] = masks_like(path, ys, ents[role], splits[role], role, seed,
                                             dur_split=splits["train"], dur_entities=ents["train"])
    return recs, diags, {k: spec.get(k) for k in FAMILY_KEYS}


def check_out(out: Path) -> Path:
    out = out.resolve()
    inside = out == ROOT or ROOT in out.parents
    if inside and (ROOT / "data" / "tmp") not in [out, *out.parents]:
        raise SystemExit(f"--out {out} is inside the repository outside data/tmp/: weights never go in git")
    return out


def cut_windows(ys, rec, wins, hi_off: int, channels):
    """Masked windows (NaN = not recorded) of every sampled window: [origin - L, origin + hi_off) of the target entity
    (and of the covariate entities, at the same indices). Shape (N, W) or (N, W, C)."""
    out = []
    for w in wins:
        a, b = w.origin - w.L, w.origin + hi_off
        ents = [w.entity] if channels is None else list(channels)
        out.append(np.stack([apply_mask(ys[e][a:b], rec[e][a:b]) for e in ents], axis=-1))
    arr = np.asarray(out, np.float64)
    return arr[..., 0] if channels is None else arr


def torch_threads() -> int | None:
    """Honour ``MNARFM_TORCH_THREADS`` (the scheduler's CPU share per worker)."""
    k = os.environ.get("MNARFM_TORCH_THREADS")
    if not k:
        return None
    import torch

    torch.set_num_threads(int(k))
    return int(k)


def hp_from_search(path, model: str, cli_hp: dict) -> dict:
    """The best hyper-parameters of a finished search (``search.json``), with the ``--hp`` budget keys on top. A
    ``--hp`` value for a searched key that differs from the search's choice is refused (which one would apply?)."""
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"--hp-from {p}: no such file (the training-seed-1 search of this cell must finish first)")
    s = json.loads(p.read_text(encoding="utf-8"))
    if s.get("model") != model:
        raise SystemExit(f"--hp-from {p} is a {s.get('model')} search, not {model}")
    best, space = dict(s["best_hp"]), set(s.get("search_space", {}))
    clash = sorted(k for k in cli_hp if k in space and cli_hp[k] != best.get(k))
    if clash:
        raise SystemExit(f"--hp sets searched keys {clash} that differ from {p}'s best trial")
    return {**best, **cli_hp}


def _fit(ctrl, tr, va, seed, L, H, ckpt):
    """``ctrl.fit`` with its progress folder when the control supports one (duck-typed controls may not)."""
    if "ckpt_dir" in inspect.signature(ctrl.fit).parameters:
        return ctrl.fit(tr, va, seed=seed, L=L, H=H, ckpt_dir=ckpt)
    return ctrl.fit(tr, va, seed=seed, L=L, H=H)


def parse_hp(items):
    hp = {}
    for it in items or []:
        k, v = it.split("=", 1)
        try:
            hp[k] = json.loads(v)
        except json.JSONDecodeError:
            hp[k] = v
    return hp


def build_parser() -> argparse.ArgumentParser:
    """The command line (also used by scripts/make_s3_controls.py's tests to check the scheduler's commands)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["saits", "brits", "csdi", "grud", "dmm", "ctf"])
    ap.add_argument("--data", required=True, help="series parquet (io.load_series)")
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--mask", help="mask parquet (io.load_mask)")
    source.add_argument("--masks-from", help="test mask: generate train and val masks from its json (train_masks)")
    ap.add_argument("--mask-seed", type=int, default=0, help="random stream of the --masks-from masks")
    ap.add_argument("--split", required=True, help="training split: a name in the dataset json split_index, or 'a,b'")
    ap.add_argument("--val-split", required=True, help="validation split, same forms")
    ap.add_argument("--L", type=int, required=True)
    ap.add_argument("--H", type=int, required=True)
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-val", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0, help="model seed (initialisation, batches, masks drawn in training)")
    ap.add_argument("--window-seed", type=int, default=0, help="which windows (shared by the model seeds of a cell)")
    ap.add_argument("--stride", type=int, default=None, help="origin stride (default H)")
    ap.add_argument("--min-target-obs", type=float, default=1.0, help="raw target coverage a window needs (windows.py)")
    ap.add_argument("--entities", default=None, help="comma list of entity indices to draw windows from")
    ap.add_argument("--channels", default=None, help="e0,e1,...: target entity e0 + covariate entities (MC mode)")
    ap.add_argument("--val-mask", help="separate val mask of the same family, default --mask")
    ap.add_argument("--val-entities", help="validation indices if different from --entities")
    ap.add_argument("--source", help="D8/D10 split group, e.g. ETTm1 or exchange; 'exchange,stock' pools both groups "
                                     "(each with its own splits and masks; windows drawn from the pooled candidates)")
    ap.add_argument("--retro-only", action="store_true", help="imputers: retrospective track only")
    ap.add_argument("--retro-after", type=int, help="right context, defaults to H for --retro-only")
    ap.add_argument("--search", action="store_true", help="authors' defaults + --n-trials random trials on validation loss")
    ap.add_argument("--n-trials", type=int, default=10)
    ap.add_argument("--hp", nargs="*", default=None, help="hyper-parameter overrides key=value (json values)")
    ap.add_argument("--hp-from", default=None, help="search.json of a finished search: train with its best settings")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--repo-path", default=None, help="clone of DMM / ChannelTokenFormer (default third_party/)")
    ap.add_argument("--out", required=True)
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    if a.masks_from and a.val_mask:
        ap.error("--val-mask not allowed with --masks-from")
    if a.search and a.hp_from:
        ap.error("--search and --hp-from exclude each other")

    out = check_out(Path(a.out))
    if (out / DONE).is_file():  # idempotent: the done marker exists, nothing to do
        print(f"{out / DONE} exists: done already", flush=True)
        return 0
    torch_threads()

    from mnarfm.controls import IMPUTERS, get_control
    from mnarfm.controls.base import atomic_write_text, is_oom

    data = Path(a.data)
    ys = io.load_series(data)
    meta_path = data.with_suffix(".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    ents = None if a.entities is None else [int(x) for x in a.entities.split(",")]
    channels = None if a.channels is None else [int(x) for x in a.channels.split(",")]
    val_ents = ents if a.val_entities is None else [int(x) for x in a.val_entities.split(",")]
    stride = a.stride or a.H
    retro_only = a.retro_only
    if retro_only and a.model not in IMPUTERS:
        raise SystemExit("--retro-only is for the imputers (saits brits csdi dmm)")
    if a.retro_after is not None and (not retro_only or a.retro_after < 0):
        raise ValueError("--retro-after needs --retro-only and a nonnegative value")
    if min(a.L, a.H, stride, a.n_train, a.n_val) < 1:
        raise ValueError("window dimensions and counts must be positive")
    right = (a.H if a.retro_after is None else a.retro_after) if retro_only else 0
    hi_off = a.H + right
    sources = [None] if not a.source else a.source.split(",")
    multi = len(sources) > 1
    if multi and (ents is not None or channels is not None or a.val_entities):
        raise SystemExit("several --source values: --entities / --val-entities / --channels are not supported")

    def windows(sp, n, seed, entities, r):
        wins = sample_windows(ys, a.L, hi_off, sp, stride, n, seed, min_target_obs=a.min_target_obs, entities=entities)
        if not wins:
            raise SystemExit(f"no window in split {sp!r} (L={a.L}, H={a.H}, min_target_obs={a.min_target_obs})")
        if not any((np.isfinite(ys[w.entity][w.origin-a.L:w.origin]) &
                    ~r[w.entity][w.origin-a.L:w.origin]).any() for w in wins):
            raise ValueError(f"no induced target-channel missingness in sampled contexts for split {sp}")
        return wins

    def one_source(src):
        """Splits, entities, masks and windows of one split group (all windows of it when several are pooled)."""
        sp_tr = resolve_split(a.split, meta_path, src)
        sp_va = resolve_split(a.val_split, meta_path, src)
        e_tr = _partition(meta, ys, sp_tr, "calibration", ents, channels, src)
        e_va = _partition(meta, ys, sp_va, "val", val_ents, channels, src)
        for e in set(e_tr).intersection(e_va):
            if split_bounds(sp_tr, len(ys[e]))[1] > split_bounds(sp_va, len(ys[e]))[0]:
                raise ValueError("training and validation must be chronological and non-overlapping")
        diag = None
        if a.masks_from:  # MC mode: the covariate channels are masked as well
            recs, diag, fam = generated_masks(a.masks_from, data, ys, {"train": sp_tr, "val": sp_va},
                                              {"train": channels or e_tr, "val": channels or e_va}, a.mask_seed)
            r_tr, r_va = recs["train"], recs["val"]
            for role, d in diag.items():
                print(f"{src + ' ' if src else ''}{role} mask like {d['mask_like']}: realised m = {d['realised_m']:.4f}, L17 "
                      f"{'pass' if d['l17_pass'] else 'FAIL'} ({d['l17_rule']})", flush=True)
        else:
            r_tr, fam = _mask(a.mask, data, ys, sp_tr, e_tr)
            r_va, val_fam = _mask(a.val_mask or a.mask, data, ys, sp_va, e_va)
            if fam != val_fam:
                raise ValueError("training and validation need the same mask family")
        w_tr = windows(sp_tr, None if multi else a.n_train, a.window_seed, e_tr, r_tr)
        w_va = windows(sp_va, None if multi else a.n_val, a.window_seed + 1, e_va, r_va)
        return {"sp_tr": sp_tr, "sp_va": sp_va, "ents": e_tr, "val_ents": e_va, "rec": r_tr, "val_rec": r_va,
                "family": fam, "diag": diag, "wtr": w_tr, "wva": w_va}

    parts = [one_source(src) for src in sources]
    if not multi:
        p0 = parts[0]
        sp_tr, sp_va, ents, val_ents, rec, val_rec = (p0[k] for k in ("sp_tr", "sp_va", "ents", "val_ents", "rec", "val_rec"))
        family, mask_diag, wtr, wva = p0["family"], p0["diag"], p0["wtr"], p0["wva"]
    else:  # D10 (exchange + stock): one control over both groups, each with its own splits and calibrated masks
        if len({json.dumps(p["family"], sort_keys=True, default=str) for p in parts}) != 1:
            raise ValueError("the sources disagree on the mask family")
        rec, val_rec = list(parts[0]["rec"]), list(parts[0]["val_rec"])
        for p in parts[1:]:
            for e in p["ents"]:
                rec[e] = p["rec"][e]
            for e in p["val_ents"]:
                val_rec[e] = p["val_rec"][e]

        def pooled(key, n, stream):
            wins = [w for p in parts for w in p[key]]
            if len(wins) > n:  # one seeded draw over the pooled candidates, in (source, entity, origin) order
                idx = np.sort(np.random.default_rng([a.window_seed, 29, stream]).choice(len(wins), n, replace=False))
                wins = [wins[i] for i in idx]
            return wins

        wtr, wva = pooled("wtr", a.n_train, 0), pooled("wva", a.n_val, 1)
        sp_tr = {src: p["sp_tr"] for src, p in zip(sources, parts)}
        sp_va = {src: p["sp_va"] for src, p in zip(sources, parts)}
        ents = [e for p in parts for e in p["ents"]]
        val_ents = [e for p in parts for e in p["val_ents"]]
        family = parts[0]["family"]
        mask_diag = {src: p["diag"] for src, p in zip(sources, parts)} if a.masks_from else None
    tr = cut_windows(ys, rec, wtr, hi_off, channels)
    va = cut_windows(ys, val_rec, wva, hi_off, channels)
    H_fit = None if retro_only else a.H
    print(f"{a.model}: train {tr.shape} (recorded {np.isfinite(tr).mean():.3f}), val {va.shape} "
          f"(recorded {np.isfinite(va).mean():.3f})", flush=True)

    kw = parse_hp(a.hp)
    if a.hp_from:
        kw = hp_from_search(a.hp_from, a.model, kw)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "ckpt"
    search = None
    t0 = time.time()
    try:
        ctrl = get_control(a.model, device=a.device, repo_path=a.repo_path, **kw)
        if a.device.startswith("cuda") and ctrl.device.type != "cuda":
            raise RuntimeError("requested GPU unavailable, refusing silent CPU training")
        if a.search:
            search = ctrl.search(tr, va, n_trials=a.n_trials, seed=a.seed, L=a.L, H=H_fit, ckpt_dir=ckpt / "search")
            atomic_write_text(out / "search.json", json.dumps(search, indent=1, default=str))
            print(f"search: best trial {search['best_trial']} val "
                  f"{search['trials'][search['best_trial']]['val_loss']:.5f} (default {search['default_val_loss']:.5f}"
                  f"; {search['resumed_trials']} trials resumed)", flush=True)
        if search is not None and getattr(ctrl, "fitted", False):
            log = ctrl.train_log  # the best trial's fit is the model (decision 9)
        else:
            log = _fit(ctrl, tr, va, a.seed, a.L, H_fit, ckpt / "fit")
    except Exception as e:
        if is_oom(e):
            print(f"CUDA out of memory ({type(e).__name__}: {str(e)[:300]}); nothing final written, progress kept in "
                  f"{ckpt}; exit {EXIT_OOM}", flush=True)
            return EXIT_OOM
        raise
    run = {"model": a.model, "data": str(data), "mask": a.mask, "split": a.split, "val_split": a.val_split,
           "split_resolved": {"train": sp_tr, "val": sp_va}, "L": a.L, "H": a.H, "retro_only": retro_only,
           "n_train": len(wtr), "n_val": len(wva), "seed": a.seed, "window_seed": a.window_seed, "stride": stride,
           "entities": ents, "channels": channels, "min_target_obs": a.min_target_obs, "searched": a.search,
           "val_entities": val_ents, "val_mask": a.val_mask or a.mask, "source": a.source, "retro_after": right,
           "hp": ctrl.hp, "best_val_loss": log["best_val_loss"], "epochs_run": log["epochs_run"],
           "total_seconds": round(time.time() - t0, 1), "device": str(ctrl.device),
           "train_window_origins_head": [[w.entity, w.origin] for w in wtr[:20]], "hp_from": a.hp_from,
           "resumed_from_epoch": log.get("resumed_from_epoch"),
           "search_resumed_trials": None if search is None else search["resumed_trials"]}
    if mask_diag:
        run.update(masks_from=a.masks_from, mask_seed=a.mask_seed, mask_family=family, train_masks=mask_diag)
    atomic_write_text(out / "run.json", json.dumps(run, indent=1, default=str))
    ctrl.save(out)  # config.json, then weights.pt (the done marker) last
    shutil.rmtree(ckpt, ignore_errors=True)
    print(f"saved {out} (best val {log['best_val_loss']:.5f}, {log['epochs_run']} epochs, {run['total_seconds']} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
