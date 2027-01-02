"""Per-seed Kaggle part files for the S3 models that run on Kaggle (G2 decision 11, plan.md §19 2027-01-02).

    python scripts/s3_kaggle_parts.py --dry-run            # print the parts of every seed, write nothing
    python scripts/s3_kaggle_parts.py --seed 0             # write units/v2/<run>_s0_<family>_p<i>.json

After prepare.yml built the units (units/v2/<run>_<model>.json) and ``make_s3_configs.py --l22`` wrote the L22 units
(<run>_<model>_l22.json). Which model runs where is configs/v2/S3_executors.yaml (models of an executor of kind
"kaggle"); one model family (pip extra, configs/families.yaml) per kernel (§8.4 environment rule, §12.6).

Per run, seed, executor and family: the units of that mask seed (B4shared and L22 units count as seed 0) in priority order
(L22 first, then make_s3_configs.BLOCK_ORDER: the primary block on every set first; within a block the fastest model
first; file order inside), cut into the fewest consecutive parts of near-equal cost that each stay at or below
``kaggle.max_session_h`` (4.5, §12.3) at the executor file's rates: session-h = worker-s / 3600 / workers x startup.
This generalises V1's Sundial split (one slow model over several kernels) to every Kaggle model and seed. Each part is
suggested an account (the least-loaded one of the executor's accounts, in part order).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import make_s3_configs as s3  # noqa: E402


def session_h(seconds: float, ex: dict) -> float:
    k = ex["kaggle"]
    return seconds / 3600 / k["workers"] * k["startup"]


def ordered(units: list[dict], cfg: dict, ex: dict, executor: str) -> list[dict]:
    """Priority order: L22, then the blocks of BLOCK_ORDER; within a block the fastest model; file order inside."""
    block_of = s3.block_classifier(cfg)
    rank = {b: i for i, b in enumerate(["l22"] + s3.BLOCK_ORDER)}

    def key(iu):
        i, u = iu
        model = u["config_id"].rsplit("|", 1)[1]
        return rank[block_of(u["config_id"])], s3.speed_key(ex, executor, model), model, i
    return [u for _, u in sorted(enumerate(units), key=key)]


def cut(units: list[dict], cost: list[float], cap: float) -> list[list[dict]]:
    """The fewest consecutive parts of near-equal cost with every part <= cap (same unit order)."""
    if not units:
        return []
    if max(cost) > cap:
        raise ValueError(f"one unit costs {max(cost):.2f} session-h, above the cap {cap}")
    total = sum(cost)
    n = max(1, math.ceil(total / cap))
    while True:
        parts, sizes, acc, k = [[]], [0.0], 0.0, 1
        for u, c in zip(units, cost):
            if parts[-1] and acc + c / 2 > k * total / n:  # boundary at k/n of the total, at the nearest unit edge
                parts.append([])
                sizes.append(0.0)
                k += 1
            parts[-1].append(u)
            sizes[-1] += c
            acc += c
        if max(sizes) <= cap + 1e-9:
            return parts
        n += 1


def family_of(model: str, fams: dict) -> str:
    from mnarfm.families import family_of as fo

    return fo(model, fams)


def load_units(run_id: str, model: str) -> list[dict]:
    out = []
    for f in (s3.units_file(run_id, model), s3.l22_file(run_id, model)):
        p = ROOT / f
        if p.exists():
            out += json.loads(p.read_text(encoding="utf-8"))
        elif f.endswith("_l22.json"):
            print(f"warning: {f} missing (make_s3_configs.py --l22): no L22 units for {model}", file=sys.stderr)
        else:
            raise SystemExit(f"{f} missing: build the units first (prepare.yml)")
    return out


def plan(cfg: dict, ex: dict, units_of: dict[str, list[dict]], fams: dict, seeds) -> list[dict]:
    """Parts [{run_id, seed, executor, family, index, units, session_h, account}] for the Kaggle models in units_of."""
    cap = float(ex["kaggle"]["max_session_h"])
    kaggle = {e for e, s in ex["executors"].items() if s.get("kind") == "kaggle"}
    out = []
    for executor in sorted(kaggle):
        accounts = ex["executors"][executor].get("accounts") or [executor]
        models = [m for m in units_of if ex["models"].get(m) == executor]
        load = {a: 0.0 for a in accounts}
        for seed in seeds:
            by_fam = {}
            for m in models:
                by_fam.setdefault(family_of(m, fams), []).extend(u for u in units_of[m] if s3.seed_of(u["config_id"]) == seed)
            for fam in sorted(by_fam):
                us = ordered(by_fam[fam], cfg, ex, "kaggle")
                cost = [session_h(s3.unit_seconds(u, ex, "kaggle"), ex) for u in us]
                idx = {id(u): c for u, c in zip(us, cost)}
                for i, part in enumerate(cut(us, cost, cap), 1):
                    h = sum(idx[id(u)] for u in part)
                    acct = min(accounts, key=lambda a: (load[a], accounts.index(a)))
                    load[acct] += h
                    out.append({"run_id": cfg["run_id"], "seed": seed, "executor": executor, "family": fam, "index": i,
                                "units": part, "session_h": h, "account": acct})
    return out


def part_file(p: dict) -> str:
    return f"units/v2/{p['run_id']}_s{p['seed']}_{p['family']}_p{p['index']}.json"


def check(parts: list[dict], units_of: dict[str, list[dict]], seeds, cap: float) -> None:
    """Every unit of the planned seeds is in exactly one part; no part is above the cap."""
    seen = {}
    for p in parts:
        assert p["session_h"] <= cap + 1e-9, (part_file(p), p["session_h"])
        for u in p["units"]:
            k = (u["run_id"], u["config_id"], u["shard_id"])
            assert k not in seen, f"{k} in {seen[k]} and {part_file(p)}"
            seen[k] = part_file(p)
    want = {(u["run_id"], u["config_id"], u["shard_id"]) for us in units_of.values() for u in us
            if s3.seed_of(u["config_id"]) in seeds}
    assert set(seen) == want, f"{len(want - set(seen))} units in no part, {len(set(seen) - want)} extra"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", default="all", help="0, 1, 2 or all")
    ap.add_argument("--dry-run", action="store_true", help="print the parts, write nothing")
    a = ap.parse_args()
    from mnarfm.families import load as load_families

    ex, fams = s3.load_executors(), load_families()
    seeds = s3.MASK_SEEDS if a.seed == "all" else [int(a.seed)]
    cap = float(ex["kaggle"]["max_session_h"])
    for cfg in (s3.config(), s3.config_tabpfn()):
        grid = {m for b in cfg["blocks"] for m in b["models"]}
        kaggle = {e for e, s in ex["executors"].items() if s.get("kind") == "kaggle"}
        units_of = {m: load_units(cfg["run_id"], m) for m in sorted(grid) if ex["models"].get(m) in kaggle}
        parts = plan(cfg, ex, units_of, fams, seeds)
        check(parts, units_of, seeds, cap)
        for p in parts:
            f = part_file(p)
            print(f"{f}: {len(p['units'])} units, {p['session_h']:.2f} session-h, account {p['account']}")
            if not a.dry_run:
                (ROOT / f).write_text(json.dumps(p["units"]), encoding="utf-8")
        tot = sum(p["session_h"] for p in parts)
        print(f"{cfg['run_id']}: {len(parts)} parts, {tot:.1f} session-h{' (dry run)' if a.dry_run else ''}",
              file=sys.stderr)


if __name__ == "__main__":
    main()
