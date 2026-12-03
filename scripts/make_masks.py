"""Generate masks ONCE per (dataset, mechanism, rate, seed) and store them (plan.md §5.2, §10).

    python scripts/make_masks.py --config configs/S2_probe.yaml
"""

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mnarfm import io, masks  # noqa: E402


def mask_id(mech: dict, m: float, seed: int) -> str:
    tag = mech["name"] + (f"-{mech['direction']}" if "direction" in mech else "") + (f"-{mech['side']}" if "side" in mech else "")
    return f"{tag}_m{int(round(m * 100)):02d}_s{seed}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    for ds in cfg["datasets"]:
        ys = io.load_series(Path(cfg["data_dir"]) / f"{ds}.parquet")
        for mech in cfg["mechanisms"]:
            params = {k: v for k, v in mech.items() if k != "name"}
            for m in cfg["rates"]:
                for seed in cfg["seeds"]:
                    mid = mask_id(mech, m, seed)
                    path = Path(cfg["mask_dir"]) / ds / f"{mid}.parquet"
                    if path.exists():
                        continue
                    mk = masks.make_masks(ys, mech["name"], m, seed=seed, **params)
                    io.save_mask(mk, ys, path, {"dataset": ds, "mechanism": mech["name"], "m": m, "seed": seed, **params})
                    pooled = sum((~x.recorded & x.eligible).sum() for x in mk) / sum(x.eligible.sum() for x in mk)
                    flag = "" if abs(pooled - m) < 0.005 else "  [L17 FAIL]"
                    print(f"{ds} {mid}: pooled realised m = {pooled:.4f}{flag}")


if __name__ == "__main__":
    main()
