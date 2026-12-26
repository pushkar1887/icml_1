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

Weights are written under ``data/tmp/`` (git-ignored) or a Kaggle output folder; any other place inside the repository is
refused. ``--search`` runs the authors' defaults + ``--n-trials`` random trials scored by the validation loss and trains
the final model with the best hyper-parameters (``search.json`` holds every trial).
"""

from __future__ import annotations

import argparse
import json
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


def parse_hp(items):
    hp = {}
    for it in items or []:
        k, v = it.split("=", 1)
        try:
            hp[k] = json.loads(v)
        except json.JSONDecodeError:
            hp[k] = v
    return hp


def main(argv=None) -> int:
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
    ap.add_argument("--source", help="D8/D10 split group, e.g. ETTm1 or exchange")
    ap.add_argument("--retro-only", action="store_true", help="imputers: retrospective track only")
    ap.add_argument("--retro-after", type=int, help="right context, defaults to H for --retro-only")
    ap.add_argument("--search", action="store_true", help="authors' defaults + --n-trials random trials on validation loss")
    ap.add_argument("--n-trials", type=int, default=10)
    ap.add_argument("--hp", nargs="*", default=None, help="hyper-parameter overrides key=value (json values)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--repo-path", default=None, help="clone of DMM / ChannelTokenFormer (default third_party/)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.masks_from and a.val_mask:
        ap.error("--val-mask not allowed with --masks-from")

    from mnarfm.controls import IMPUTERS, get_control

    out = check_out(Path(a.out))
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
    sp_tr = resolve_split(a.split, meta_path, a.source)
    sp_va = resolve_split(a.val_split, meta_path, a.source)
    ents = _partition(meta, ys, sp_tr, "calibration", ents, channels, a.source)
    val_ents = _partition(meta, ys, sp_va, "val", val_ents, channels, a.source)
    for e in set(ents).intersection(val_ents):
        if split_bounds(sp_tr, len(ys[e]))[1] > split_bounds(sp_va, len(ys[e]))[0]:
            raise ValueError("training and validation must be chronological and non-overlapping")
    mask_diag = None
    if a.masks_from:  # MC mode: the covariate channels are masked as well
        recs, mask_diag, family = generated_masks(
            a.masks_from, data, ys, {"train": sp_tr, "val": sp_va},
            {"train": channels or ents, "val": channels or val_ents}, a.mask_seed)
        rec, val_rec = recs["train"], recs["val"]
        for role, d in mask_diag.items():
            print(f"{role} mask like {d['mask_like']}: realised m = {d['realised_m']:.4f}, L17 "
                  f"{'pass' if d['l17_pass'] else 'FAIL'} ({d['l17_rule']})", flush=True)
    else:
        rec, family = _mask(a.mask, data, ys, sp_tr, ents)
        val_rec, val_family = _mask(a.val_mask or a.mask, data, ys, sp_va, val_ents)
        if family != val_family:
            raise ValueError("training and validation need the same mask family")

    def windows(sp, n, seed, entities, r):
        wins = sample_windows(ys, a.L, hi_off, sp, stride, n, seed, min_target_obs=a.min_target_obs, entities=entities)
        if not wins:
            raise SystemExit(f"no window in split {sp!r} (L={a.L}, H={a.H}, min_target_obs={a.min_target_obs})")
        if not any((np.isfinite(ys[w.entity][w.origin-a.L:w.origin]) &
                    ~r[w.entity][w.origin-a.L:w.origin]).any() for w in wins):
            raise ValueError(f"no induced target-channel missingness in sampled contexts for split {sp}")
        return wins

    wtr = windows(sp_tr, a.n_train, a.window_seed, ents, rec)
    wva = windows(sp_va, a.n_val, a.window_seed + 1, val_ents, val_rec)
    tr = cut_windows(ys, rec, wtr, hi_off, channels)
    va = cut_windows(ys, val_rec, wva, hi_off, channels)
    H_fit = None if retro_only else a.H
    print(f"{a.model}: train {tr.shape} (recorded {np.isfinite(tr).mean():.3f}), val {va.shape} "
          f"(recorded {np.isfinite(va).mean():.3f})", flush=True)

    kw = parse_hp(a.hp)
    ctrl = get_control(a.model, device=a.device, repo_path=a.repo_path, **kw)
    if a.device.startswith("cuda") and ctrl.device.type != "cuda":
        raise RuntimeError("requested GPU unavailable, refusing silent CPU training")
    out.mkdir(parents=True, exist_ok=True)
    search = None
    t0 = time.time()
    if a.search:
        search = ctrl.search(tr, va, n_trials=a.n_trials, seed=a.seed, L=a.L, H=H_fit)
        (out / "search.json").write_text(json.dumps(search, indent=1, default=str), encoding="utf-8")
        print(f"search: best trial {search['best_trial']} val {search['trials'][search['best_trial']]['val_loss']:.5f} "
              f"(default {search['default_val_loss']:.5f})", flush=True)
    log = ctrl.fit(tr, va, seed=a.seed, L=a.L, H=H_fit)
    ctrl.save(out)
    run = {"model": a.model, "data": str(data), "mask": a.mask, "split": a.split, "val_split": a.val_split,
           "split_resolved": {"train": sp_tr, "val": sp_va}, "L": a.L, "H": a.H, "retro_only": retro_only,
           "n_train": len(wtr), "n_val": len(wva), "seed": a.seed, "window_seed": a.window_seed, "stride": stride,
           "entities": ents, "channels": channels, "min_target_obs": a.min_target_obs, "searched": a.search,
           "val_entities": val_ents, "val_mask": a.val_mask or a.mask, "source": a.source, "retro_after": right,
           "hp": ctrl.hp, "best_val_loss": log["best_val_loss"], "epochs_run": log["epochs_run"],
           "total_seconds": round(time.time() - t0, 1), "device": str(ctrl.device),
           "train_window_origins_head": [[w.entity, w.origin] for w in wtr[:20]]}
    if mask_diag:
        run.update(masks_from=a.masks_from, mask_seed=a.mask_seed, mask_family=family, train_masks=mask_diag)
    (out / "run.json").write_text(json.dumps(run, indent=1, default=str), encoding="utf-8")
    print(f"saved {out} (best val {log['best_val_loss']:.5f}, {log['epochs_run']} epochs, {run['total_seconds']} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
