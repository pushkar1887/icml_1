"""Generate masks ONCE per (dataset, mechanism, rate, seed) and store them (plan.md §5.2, §10).

    python scripts/make_masks.py --config configs/S2_probe.yaml

A config lists one grid (``datasets``, ``mechanisms``, ``rates``, ``seeds``) or several ``blocks``, each with
its own grid (keys missing in a block fall back to the top level). Optional:
* ``mask_span: {dataset: split name}``: the mechanism is calibrated (L17), standardised and stored on that split
  of the dataset's json ``split_index`` only (Tier R: the scored period, so the realised rate holds where the
  windows are; run starts are stored on the full grid);
* ``mask_release: [dataset, ...]``: prepare.yml moves these masks to the ``masks-v1`` release (json in git);
* ``skip_masks: {dataset: [mask_id, ...]}``: masks that cannot meet L17, replaced by another seed.
* ``calib_span: {dataset: split name}``: the earlier calibration period for mechanisms with ``calib: prosp`` (R21):
  statistics and intercept are frozen there and applied unchanged to the mask span (plan.md §5.2).
* ``dur_span: {dataset: split name | "all"}``: where the native-gap pool for ``dur: empirical`` comes from (R5; the
  calibration period, so the durations are not read from the scored period). ``dur_max`` (a mechanism key, in the id)
  truncates the durations.
A mask whose json exists is never remade (a release mask has only its json in git).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mnarfm import io, masks  # noqa: E402

GRID_KEYS = ("datasets", "mechanisms", "rates", "seeds")


# Defaults of every generating parameter (masks.py signatures). A mask id names each parameter that differs from
# its default, so every distinct mask has a distinct id, and the S3 ids (all defaults) are unchanged. Before
# 2026-12-13 the id carried only name/direction/side, and make_masks skips existing files, so a b-sweep would
# have silently reused the b = 1.5 masks (plan.md §11.2 R20).
ID_DEFAULTS = {
    "b": {"M2a": 1.5, "M2b": 1.5, "M0c": 1.5, "M0c-chain": 1.5, "M5": 1.5, "M2c": 1.0, "M3": 3.0, "M4": 1.5},
    "link": "logistic", "mean_dur": 24, "dur": "geometric", "dur_max": None, "calib": "retro",
    "c": 2.0, "k": 24, "thr": 1.0, "corr": 0.6, "persistence": 0.95, "smooth": 24,
}
ID_ORDER = ("link", "b", "dur", "mean_dur", "dur_max", "calib", "c", "k", "thr", "corr", "persistence", "smooth")
ID_PREFIX = {"mean_dur": "dur", "dur_max": "dmax"}


def _fmt(v) -> str:
    """0.5 -> '0p5', 3.0 -> '3', 'inf' / inf -> 'inf'; strings pass through."""
    if isinstance(v, str):
        return v
    if v == float("inf"):
        return "inf"
    return (f"{float(v):g}").replace(".", "p").replace("-", "m")


def mask_id(mech: dict, m: float, seed: int) -> str:
    tag = mech["name"] + (f"-{mech['direction']}" if "direction" in mech else "") + (f"-{mech['side']}" if "side" in mech else "")
    extra = []
    for k in ID_ORDER:
        if k not in mech:
            continue
        d = ID_DEFAULTS[k].get(mech["name"]) if isinstance(ID_DEFAULTS[k], dict) else ID_DEFAULTS[k]
        if d is None or mech[k] != d:
            if k in ("link", "dur", "calib"):  # named choices: the value itself (probit, empirical, prosp)
                extra.append(_fmt(mech[k]))
            else:  # numbers: a short key and the value (b0p5, dur96, c3)
                extra.append(ID_PREFIX.get(k, k) + _fmt(mech[k]))
    known = {"name", "direction", "side", *ID_ORDER}
    unknown = sorted(set(mech) - known)
    if unknown:  # a parameter the id cannot name would make two different masks share a file
        raise ValueError(f"mask_id: parameters {unknown} are not encoded in the id; add them to ID_ORDER")
    return "_".join([tag, *extra, f"m{int(round(m * 100)):02d}", f"s{seed}"])


def mech_params(mech: dict) -> dict:
    return {k: v for k, v in mech.items() if k != "name"}


def blocks(cfg: dict) -> list[dict]:
    """The config's grids: its ``blocks`` (each completed from the top level), or one block of the top level."""
    raw = cfg.get("blocks") or [{}]
    return [{**{k: cfg[k] for k in GRID_KEYS if k in cfg}, **b} for b in raw]


def skipped(cfg: dict, ds: str) -> set:
    """``skip_masks: {dataset: [mask_id, ...]}``: masks that cannot meet L17 (their seed's random stream has no
    intercept within tolerance) and are replaced by another seed in the config; never made, never run."""
    return set((cfg.get("skip_masks") or {}).get(ds, []))


def _named_span(cfg: dict, ds: str, name) -> tuple[int, int] | None:
    if name is None or name == "all":
        return None
    meta = json.loads((Path(cfg["data_dir"]) / f"{ds}.json").read_text(encoding="utf-8"))
    if name not in (meta.get("split_index") or {}):
        raise ValueError(f"{ds}: no split {name!r} in its json split_index {sorted(meta.get('split_index') or {})}")
    lo, hi = meta["split_index"][name]
    return int(lo), int(hi)


def span_of(cfg: dict, ds: str) -> tuple[int, int] | None:
    """Absolute [start, end) of the dataset's mask span, or None (whole series)."""
    return _named_span(cfg, ds, (cfg.get("mask_span") or {}).get(ds))


def _slice(ys, span):
    return ys if span is None else [y[span[0] : span[1]] for y in ys]


def period_slices(cfg: dict, ds: str, ys_full, spec) -> list:
    """Per-series slices of a period: a split name of the dataset's json (absolute indices), ``"all"``, or fractions
    ``[a, b]`` of each series' own length (sets split by fraction, e.g. D10)."""
    if isinstance(spec, (list, tuple)):
        a, b = float(spec[0]), float(spec[1])
        return [y[int(a * len(y)) : int(b * len(y))] for y in ys_full]
    return _slice(ys_full, _named_span(cfg, ds, spec))


def calib_slices(cfg: dict, ds: str, ys_full) -> list:
    """The earlier calibration period of every series (``calib_span``), for ``calib: prosp``."""
    spec = (cfg.get("calib_span") or {}).get(ds)
    if spec is None:
        raise ValueError(f"{ds}: a mechanism with calib: prosp needs calib_span[{ds!r}] in the config")
    return period_slices(cfg, ds, ys_full, spec)


def duration_pool(cfg: dict, ds: str, ys_full):
    """Native gap lengths on ``dur_span`` (for ``dur: empirical``) and a record of the rule. ``dur_pool_max: {dataset:
    n}`` keeps only native gaps shorter than n steps (V2: the context length L, so an outage never spans a whole
    context by construction; the excluded share is recorded; plan.md §5.2, §19 2026-12-14)."""
    spec = (cfg.get("dur_span") or {}).get(ds)
    if spec is None:
        raise ValueError(f"{ds}: a mechanism with dur: empirical needs dur_span[{ds!r}] (a split name, 'all' or [a, b])")
    # D6 splits patients rather than time. Never infer outage lengths from validation or test patients.
    prefix = (cfg.get("dur_entity_prefix") or {}).get(ds)
    if ds == "d06_sepsis" and prefix != "calibration/":
        raise ValueError("d06_sepsis: empirical durations require dur_entity_prefix = calibration/")
    if prefix is not None:
        names = json.loads((Path(cfg["data_dir"]) / f"{ds}.json").read_text(encoding="utf-8"))["entities"]
        if len(names) != len(ys_full):
            raise ValueError(f"{ds}: metadata and series do not align")
        ys_full = [y for y, name in zip(ys_full, names) if name.startswith(prefix)]
    pool = masks.native_gap_lengths(period_slices(cfg, ds, ys_full, spec))
    cap = (cfg.get("dur_pool_max") or {}).get(ds)
    rule = {"dur_span": spec, "native_gaps": int(pool.size)}
    if prefix is not None:
        rule.update(dur_entity_prefix=prefix, dur_entities=len(ys_full))
    if cap is not None:
        keep = pool < int(cap)
        rule.update(dur_pool_max=int(cap), excluded_share=float(1 - keep.mean()) if pool.size else 0.0)
        pool = pool[keep]
    if pool.size == 0:
        raise ValueError(f"{ds}: no native gaps on {spec!r} (below dur_pool_max); empirical durations are undefined here")
    return pool, rule


def check_rebuild(dpath):
    """Q23: require explicit review of disagreements before making any V2 reference masks."""
    p = Path(dpath)
    if p.parent.name != "v2" or not (p.parent.parent / "v1" / p.with_suffix(".json").name).is_file():
        return
    meta = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
    comparison = meta.get("reference_comparison") or {}
    if not (comparison.get("values_equal") and comparison.get("spec_equal")):
        if not comparison.get("reviewed_difference", "").strip():
            raise ValueError(f"{p.stem}: Q23 comparison absent or differs, review and document before masking")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    from mnarfm.data import ensure

    loaded = {}
    for blk in blocks(cfg):
        # a dataset view <file>@<group> (build_units.base_of, e.g. d08_ett@ETTm1) reads its file's masks
        for ds in dict.fromkeys(d.split("@", 1)[0] for d in blk["datasets"]):
            for mech in blk["mechanisms"]:
                for m in blk["rates"]:
                    for seed in blk["seeds"]:
                        mid = mask_id(mech, m, seed)
                        path = Path(cfg["mask_dir"]) / ds / f"{mid}.parquet"
                        if mid in skipped(cfg, ds) or path.exists() or path.with_suffix(".json").exists():
                            continue
                        if ds not in loaded:
                            dpath = Path(cfg["data_dir"]) / f"{ds}.parquet"
                            check_rebuild(dpath)
                            ensure(dpath)
                            ys_full = io.load_series(dpath)
                            span = span_of(cfg, ds)
                            loaded = {ds: (_slice(ys_full, span), span, ys_full)}
                        ys, span, ys_full = loaded[ds]
                        t0 = time.time()
                        params = mech_params(mech)
                        extra = {} if span is None else {"span": list(span)}
                        if params.get("calib", "retro") == "prosp":
                            params["calib_ys"] = calib_slices(cfg, ds, ys_full)
                            extra["calib_span"] = cfg["calib_span"][ds]
                        if params.get("dur") == "empirical":
                            params["dur_pool"], extra["dur_pool_rule"] = duration_pool(cfg, ds, ys_full)
                        mk = masks.make_masks(ys, mech["name"], m, seed=seed, **params)
                        io.save_mask(mk, ys, path, {"dataset": ds, "mechanism": mech["name"], "m": m, "seed": seed,
                                                    **mech_params(mech), **extra}, offset=0 if span is None else span[0])
                        pooled = sum((~x.recorded & x.eligible).sum() for x in mk) / sum(x.eligible.sum() for x in mk)
                        if params.get("calib", "retro") == "prosp":  # the rate is allowed to drift (R21); reported
                            flag = f"  [prospective: calibration-period rate {mk[0].params['calib_rate']:.4f}]"
                        elif mech["name"] == "M0c-chain":  # §5.2 stress-only, never a rate-matched control
                            flag = f"  [stress only: L17 pass={abs(pooled - m) < 0.005}]"
                        else:
                            ok, rule = masks.l17_check(mk, m)
                            flag = "" if ok else f"  [L17 FAIL: {rule}]"
                        print(f"{ds} {mid}: pooled realised m = {pooled:.4f}{flag} ({time.time() - t0:.0f} s, "
                              f"{path.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
