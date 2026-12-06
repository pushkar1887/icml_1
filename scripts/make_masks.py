"""Generate masks ONCE per (dataset, mechanism, rate, seed) and store them (plan.md §5.2, §10).

    python scripts/make_masks.py --config configs/S2_probe.yaml

A config lists one grid (``datasets``, ``mechanisms``, ``rates``, ``seeds``) or several ``blocks``, each with
its own grid (keys missing in a block fall back to the top level). Optional:
* ``mask_span: {dataset: split name}``: the mechanism is calibrated (L17), standardised and stored on that split
  of the dataset's json ``split_index`` only (Tier R: the scored period, so the realised rate holds where the
  windows are; run starts are stored on the full grid);
* ``mask_release: [dataset, ...]``: prepare.yml moves these masks to the ``masks-v1`` release (json in git);
* ``skip_masks: {dataset: [mask_id, ...]}``: masks that cannot meet L17, replaced by another seed.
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


def mask_id(mech: dict, m: float, seed: int) -> str:
    tag = mech["name"] + (f"-{mech['direction']}" if "direction" in mech else "") + (f"-{mech['side']}" if "side" in mech else "")
    return f"{tag}_m{int(round(m * 100)):02d}_s{seed}"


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


def span_of(cfg: dict, ds: str) -> tuple[int, int] | None:
    """Absolute [start, end) of the dataset's mask span, or None (whole series)."""
    name = (cfg.get("mask_span") or {}).get(ds)
    if name is None:
        return None
    meta = json.loads((Path(cfg["data_dir"]) / f"{ds}.json").read_text())
    lo, hi = meta["split_index"][name]
    return int(lo), int(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    from mnarfm.data import ensure

    loaded = {}
    for blk in blocks(cfg):
        for ds in blk["datasets"]:
            for mech in blk["mechanisms"]:
                for m in blk["rates"]:
                    for seed in blk["seeds"]:
                        mid = mask_id(mech, m, seed)
                        path = Path(cfg["mask_dir"]) / ds / f"{mid}.parquet"
                        if mid in skipped(cfg, ds) or path.exists() or path.with_suffix(".json").exists():
                            continue
                        if ds not in loaded:
                            dpath = Path(cfg["data_dir"]) / f"{ds}.parquet"
                            ensure(dpath)
                            ys = io.load_series(dpath)
                            span = span_of(cfg, ds)
                            loaded = {ds: (ys if span is None else [y[span[0] : span[1]] for y in ys], span)}
                        ys, span = loaded[ds]
                        t0 = time.time()
                        mk = masks.make_masks(ys, mech["name"], m, seed=seed, **mech_params(mech))
                        extra = {} if span is None else {"span": list(span)}
                        io.save_mask(mk, ys, path, {"dataset": ds, "mechanism": mech["name"], "m": m, "seed": seed,
                                                    **mech_params(mech), **extra}, offset=0 if span is None else span[0])
                        pooled = sum((~x.recorded & x.eligible).sum() for x in mk) / sum(x.eligible.sum() for x in mk)
                        flag = "" if abs(pooled - m) < 0.005 else "  [L17 FAIL]"
                        print(f"{ds} {mid}: pooled realised m = {pooled:.4f}{flag} ({time.time() - t0:.0f} s, "
                              f"{path.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
