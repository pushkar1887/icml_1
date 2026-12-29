"""S3 TSFM budget projected from R024's measured units (plan.md §20 G2, item 3). A planning estimate, not a measurement.

    python scripts/s3_budget.py

Reads committed files only (units/v2/R024_S2_*.json, results/v2/tables/S2/R024/precision/cost.csv and caps.csv).
GPU-s of a pilot unit = its window-arm passes x the measured rate of its (model, set, task) in R024's cost table.
S3 = sum over pilot units x window factor (5,000 or the cap, per set) x seed factor (per block: S3 seeds / pilot seeds)
x model factor (per task kind: the 8 S3 TSFMs' summed rate / the 3 pilot models'). The five models S2 did not run
take V1's rate ratio to Chronos-2 (§12.2) times Chronos-2's V2 rate; ``model_scale`` 1.4 brackets them (V2 measured
TimesFM 2.5 at 1.45x its V1 rate). Session-h = GPU-h / 2 (T4x2) x 1.05 (start-up).
"""
import glob
import importlib.util
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("sp", ROOT / "scripts" / "s2_precision.py")
sp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sp)

cost = pd.read_csv(ROOT / "results/v2/tables/S2/R024/precision/cost.csv")
rate = {(r.model, r.dataset, r.kind): r.s_per_1000 / 1000 for r in cost.itertuples()}
caps = pd.read_csv(ROOT / "results/v2/tables/S2/R024/caps.csv").set_index("dataset")

rows = []
for f in glob.glob(str(ROOT / "units/v2/R024_S2_*.json")):
    if f.endswith(("onsets.json", "windows.json")):
        continue
    for u in json.loads(Path(f).read_text(encoding="utf-8")):
        kind, ds, mask, model = u["config_id"].split("|", 3)
        seed = int(re.search(r"_s(\d+)$", mask).group(1))
        tag = re.sub(r"_s\d+$", "", mask)
        rows.append({"kind": kind, "ds": ds, "tag": tag, "seed": seed, "model": model,
                     "wa": sp.unit_passes(u), "gpu_s": sp.unit_passes(u) * rate[(model, ds, kind)]})
U = pd.DataFrame(rows)


def block(tag):
    if re.fullmatch(r"(M0|M0b|M2a-(up|down|polar|balanced)_b1|M2b-(up|down|two-sided)_b1)_m30", tag):
        return "primary m30"
    if tag.endswith("_m10"):
        return "secondary m10"
    if re.search(r"_b(0|0p5|3|inf)_m30$", tag) and "empirical" not in tag:
        return "b sweep"
    if re.fullmatch(r"M2[ab]-(up|down|polar)_m30", tag):
        return "b=1.5 anchors"
    if "dur" in tag or "empirical" in tag:
        return "durations"
    return "other mechanisms"


U["block"] = U.tag.map(block)
pilot_seeds = U.groupby(["ds", "block"]).seed.nunique()

# S3 mask seeds per block: (lean, full). G2 decision 12 (Pushkar, 2026-12-30): at most 3 mask seeds on every block
# ("keep both 3 only"); G2's projection used S3_SEEDS_G2.
S3_SEEDS = {"primary m30": (3, 3), "secondary m10": (3, 3), "b=1.5 anchors": (3, 3),
            "other mechanisms": (1, 3), "b sweep": (1, 3), "durations": (1, 3)}
S3_SEEDS_G2 = {"primary m30": (5, 5), "secondary m10": (5, 5), "b=1.5 anchors": (3, 5),
               "other mechanisms": (1, 5), "b sweep": (1, 3), "durations": (1, 3)}
PILOT_W = {"d01_camelsh": 1000, "d02_aqs": 1000, "d05_penmanshiel": 1000, "d11_pemsbay": 1000}


def window_factor(ds, w_s3):
    cap = caps.loc[ds, "cap"]
    pilot = PILOT_W.get(ds, cap if ds.startswith("d08") else 300)
    return min(w_s3.get(ds, 5000), cap) / pilot


# model factors per task kind (rates per 1,000 window-arms; unmeasured = V1 ratio to Chronos-2 x 3.9, Â§12.2)
measured = {"chronos2": 3.9, "timesfm2.5": 8.3, "tirex": 11.1}
unmeasured = {"moirai2": 0.3 * 3.9, "sundial": 11.5 * 3.9, "t0": 0.95 * 3.9, "chronos3s": 5.3 * 3.9}
tsicl = 5.0 * 3.9  # T-now only (V1)
# R027 block C measured the five on D11 (L 512, H 12; GPU-s per 1,000 window-arms, T-fc; TS-ICL T-now): use them with
# --measured (results/v2/tables/S2/R027/block_c_cost.csv)
R027_RATES = {"moirai2": 1.37, "sundial": 39.8, "t0": 4.23, "chronos3s": 17.5}
R027_TSICL = 16.0
s3 = sum(measured.values())


def model_factors(ms):  # ms scales the unmeasured rates only (V2 measured TimesFM at 1.45x its V1 rate)
    um = ms * sum(unmeasured.values())
    return {"tfc": (s3 + um) / s3, "tnow": (s3 + um + ms * tsicl) / s3,
            "tfcmc": 2.0, "tnowmc": 2.0, "tfcmv": 1.0, "tnowretro": 1.0}  # MC: Chronos-2 + t0; MV as pilot


MODEL = model_factors(1.0)


def project(w_s3, scen, model_scale=1.0):
    out = U.copy()
    out["seeds_p"] = [pilot_seeds[(d, b)] for d, b in zip(out.ds, out.block)]
    out["seeds_s3"] = out.block.map(lambda b: S3_SEEDS[b][scen])
    # B4-full runs at seed 0 only in both stages; its share is inside each unit, so the seed factor is approximate
    out["f"] = (out.ds.map(lambda d: window_factor(d, w_s3)) * out.seeds_s3 / out.seeds_p
                * out.kind.map(model_factors(model_scale)))
    out["s3_gpu_h"] = out.gpu_s * out.f / 3600
    return out


def d1_report(measured_rates: bool = True, sizes=(5000, 10000, 44000, 50000)) -> None:
    """G2 decision 2 (Pushkar, 2026-12-27): D1 at 44,000-50,000 windows for the primary H1 experiments; the cost of
    extending the increase to D1's secondary T-fc experiments is computed separately, before any extension."""
    global unmeasured, tsicl
    if measured_rates:
        unmeasured, tsicl = dict(R027_RATES), R027_TSICL
    d1 = U[(U.ds == "d01_camelsh") & U.kind.str.startswith("tfc")]
    print("D1 T-fc session-h by block (8 TSFM rates; T-fc models only), lean / full seeds:")
    rows = []
    for w in sizes:
        for scen, lab in ((0, "lean"), (1, "full")):
            p = project({"d01_camelsh": w}, scen, 1.0)
            p = p[p.index.isin(d1.index)]
            for blk, g in p.groupby("block"):
                rows.append({"windows": w, "grid": lab, "block": blk, "session_h": g.s3_gpu_h.sum() / 2 * 1.05})
    t = pd.DataFrame(rows).pivot_table(index="block", columns=["grid", "windows"], values="session_h", aggfunc="sum")
    print(t.round(1).to_string())
    print("\nincrement over 5,000 windows, primary block only (H1 primary):")
    for scen in ("lean", "full"):
        for w in sizes[1:]:
            print(f"  {scen} {w}: +{t.loc['primary m30', (scen, w)] - t.loc['primary m30', (scen, 5000)]:.0f} session-h")
    sec = [b for b in t.index if b != "primary m30"]
    print("increment if every secondary T-fc block also took the increase:")
    for scen in ("lean", "full"):
        for w in sizes[1:]:
            print(f"  {scen} {w}: +{(t.loc[sec, (scen, w)] - t.loc[sec, (scen, 5000)]).sum():.0f} session-h")


def decided_report() -> None:
    """The grid G2 fixed: R027's measured rates, 5,000 windows or the cap, D1 10,000 on the primary block only
    (decisions 2 and 2b), mask seeds S3_SEEDS (decision 12) against G2's S3_SEEDS_G2. TSFMs only."""
    global unmeasured, tsicl, S3_SEEDS
    unmeasured, tsicl = dict(R027_RATES), R027_TSICL
    decided = S3_SEEDS
    for name, seeds in (("3 mask seeds (decided)", decided), ("G2 seeds (3-5)", S3_SEEDS_G2)):
        S3_SEEDS = seeds
        for scen, lab in ((0, "lean"), (1, "full")):
            base = project({}, scen, 1.0)
            d1 = project({"d01_camelsh": 10000}, scen, 1.0)
            prim = (base.ds == "d01_camelsh") & (base.block == "primary m30") & base.kind.str.startswith("tfc")
            gpu = base.s3_gpu_h.sum() + d1.loc[prim, "s3_gpu_h"].sum() - base.loc[prim, "s3_gpu_h"].sum()
            pb = base[base.block == "primary m30"].s3_gpu_h.sum() + d1.loc[prim, "s3_gpu_h"].sum() - base.loc[prim, "s3_gpu_h"].sum()
            print(f"[{name}] [{lab}] S3 TSFM {gpu / 2 * 1.05:,.0f} session-h (primary block {pb / 2 * 1.05:,.0f})")
    S3_SEEDS = decided


if __name__ == "__main__" and "--decided" in sys.argv:
    decided_report()
    sys.exit()

if __name__ == "__main__" and "--d1" in sys.argv:
    d1_report()
    sys.exit()

if __name__ == "__main__":
    print("pilot GPU-h by block:\n", (U.groupby("block").gpu_s.sum() / 3600).round(2).to_string())
    print("pilot GPU-h total", round(U.gpu_s.sum() / 3600, 2), "| model factors", {k: round(v, 2) for k, v in MODEL.items()})
    plans = {"5,000 / cap": {}, "D1 50k, D11 8.5k": {"d01_camelsh": 50000, "d11_pemsbay": 8500}}
    for name, w in plans.items():
        for scen, lab in ((0, "lean"), (1, "full")):
            for ms in (1.0, 1.4):
                p = project(w, scen, ms)
                tot = p.s3_gpu_h.sum()
                print(f"\n[{name}] [{lab}] unmeasured-rate scale x{ms}: S3 TSFM {tot:,.0f} GPU-h = {tot / 2 * 1.05:,.0f} session-h")
                if ms == 1.0:
                    print((p.groupby("block").s3_gpu_h.sum()).round(0).to_string())
                    print((p.groupby("ds").s3_gpu_h.sum()).round(0).to_string())
