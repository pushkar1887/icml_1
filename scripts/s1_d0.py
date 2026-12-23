"""S1 on D0: numbers before proofs (plan.md §11 S1 row; checks defined in src/mnarfm/s1).

    python scripts/s1_d0.py ar1 --phi 0.9 --law gauss --out results/v2/tables/S1/parts [--quick]
    python scripts/s1_d0.py var      --out ... [--quick]
    python scripts/s1_d0.py m3       --out ... [--quick]
    python scripts/s1_d0.py coverage --out ... [--quick]

What each block does, in order:

ar1       one AR(1) (φ, innovation law). For every mask cell (direction × strength b × rate m × link):
            1. make the mask with the production generator (mnarfm.masks), statistics fixed at the known 0 / 1;
            2. compute the exact population values on the grid (s1.exact);
            3. find the T-now targets (gap onsets with a full context, first H points of each gap);
            4. run the three reference predictors on them: full-history, gap-blind, MNAR-aware oracle;
            5. compare measured with exact (check rows) and store the cell's numbers;
          then the shape checks over b (L20 / H2c dose, H4c history term) and H4d's arms for the references.
var       D0-VAR (H12): ρ ∈ {0.3, 0.5, 0.7, 0.9}, the selection-term shrink factor (1 − ρ²), Kalman references.
m3        generative M3 (latent regime): T1 with the induced recording probability.
coverage  the production bootstrap's coverage on D0 panels with a known truth.

Outputs in --out: ``cells_<block>.csv`` (one row per cell, every measured and exact number), ``checks_<block>.csv``
(one row per check: predicted | measured | s.e. | tolerance | pass) and ``meta_<block>.json`` (sizes, timing).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

try:
    from mnarfm import masks
except ImportError:  # run without PYTHONPATH=src
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from mnarfm import masks
from mnarfm import windows
from mnarfm.s1 import coverage as cov
from mnarfm.s1 import exact, regime
from mnarfm.s1 import references as ref
from mnarfm.s1 import selection as sel
from mnarfm.s1 import var as d0var
from mnarfm.s1.ar1 import AR1, Grid
from mnarfm.s1.checks import TOL, Checks, jackknife_mean, jackknife_moments, spearman

SEED = 20261223  # S1 V2 seed (frozen before the run)
L, H = 512, 24  # D0's context and horizon (plan.md §9.2)
FINE_STEP = 0.0125  # grid step for b = ∞ cells, whose thresholds sit on cell edges (see cell_grid)
SIZES = {  # series, length, onsets per cell, onsets for the H4d arms
    "full": dict(S=400, T=4096, cap=30000, cap_h4d=4000, var_S=200, m3_S=200, cov_R=1000),
    "quick": dict(S=16, T=2048, cap=3000, cap_h4d=600, var_S=16, m3_S=16, cov_R=40),
}


def cell_grid(grid: Grid, cell: sel.Cell, params: dict) -> Grid:
    """The grid for one mask cell. Finite b: the AR(1)'s standard grid. b = ∞: a grid 4× finer with the mask's
    threshold(s) on cell edges, so no cell straddles a threshold (exceedance shares jump at a threshold, and with
    t₃ / GPD at small φ the hidden region can be a few cells wide; found in R020's first run)."""
    if not np.isinf(cell.b):
        return grid
    return Grid(grid.proc, max_step=FINE_STEP, anchors=sel.thresholds(cell, params))


def b_label(b: float) -> str:
    return "inf" if np.isinf(b) else f"{b:g}"


def ar1_cells(law: str, quick: bool) -> list[sel.Cell]:
    """Logistic M2a in four directions × the b sweep × m ∈ {10, 30}%; probit (b / 1.702) up and down, Gaussian only."""
    bs = (0.0, 1.0, float("inf")) if quick else sel.B_SWEEP
    dirs = ("up", "polar") if quick else ("up", "down", "polar", "balanced")
    ms = (0.3,) if quick else (0.1, 0.3)
    cells = [sel.Cell(d, b, m) for m in ms for d in dirs for b in bs]
    if law == "gauss":
        pb = (1.0,) if quick else (0.5, 1.0, 1.5, 3.0)
        cells += [sel.Cell(d, b / sel.PROBIT_SCALE, m, "probit") for m in ms for d in ("up", "down") for b in pb]
    return cells


# ======================================================================================== block: ar1
def run_ar1(phi: float, law: str, sz: dict, quick: bool) -> tuple[list[dict], Checks, dict]:
    proc = AR1(phi, law)
    grid = Grid(proc)
    S = sz["S"]
    y = proc.simulate(S, sz["T"], masks.rng_for(SEED, "s1-series", phi, law))
    crps_tab = ref.InnovationCRPS(proc.innov)
    q10, q90 = (float(v) for v in proc.innov.ppf([0.1, 0.9]))
    case0 = f"phi={phi:g},{law}"
    ck, rows = Checks(), []
    for cell in ar1_cells(law, quick):
        t0 = time.time()
        case = f"{case0},{cell.tag}"
        mseed = (SEED, "s1-mask", phi, law, cell.m)
        # 1. the mask, from the production generator
        rec, prm = sel.make_mask(y, cell, mseed)
        n_l21 = sel.l21_mismatches(y, rec, cell, prm, mseed)
        g = cell_grid(grid, cell, prm)
        D = sel.p_missing_cells(g, cell, prm)
        # 2. exact population values
        pop = exact.population(g, D, H, q10, q90)
        # 3. T-now targets (onsets whose first kernel row would fall off the grid are excluded and counted)
        tg = ref.tnow_targets(rec, L, H, cap=sz["cap"], rng=masks.rng_for(SEED, "s1-onsets", phi, law, cell.tag))
        tg, n_unsafe = ref.safe_onsets(tg, y, g, H)
        te = tg.te
        # 4. the three references on the targets; the full-history predictor also on every masked point
        fh = ref.full_history(y, te, tg.t, g, crps_tab)
        gr = ref.gap_references(y, tg, g, D)
        gb, orc = gr["gb"], gr["or"]
        es, ts = np.nonzero(~rec[:, 1:])
        ts = ts + 1
        fh_all = ref.full_history(y, es, ts, g, crps_tab)
        # 5. the cell's numbers (jackknife s.e. over series) and its checks
        J = lambda v, ser=te: jackknife_mean(v, ser, S)  # noqa: E731
        m_hat = float((~rec).mean())
        row = {"phi": phi, "law": law, "direction": cell.direction, "b": b_label(cell.b), "b_num": cell.b,
               "m": cell.m, "link": cell.link, "tag": cell.tag, "m_realised": m_hat,
               "m_expected": prm.get("expected_m", np.nan), "m_sd": prm.get("sd_m", np.nan), "l21_mismatches": n_l21,
               "n_masked": int(es.size), "n_onsets": int(tg.e.size), "n_targets": int(len(tg)),
               "n_onsets_excluded": n_unsafe, "grid_points": g.n, "grid_step": g.dy,
               "gb_mean_discretisation": gr["gb_mean_discretisation"], **{f"exact_{k}": v for k, v in pop.items()}}
        row["t1_all"], row["t1_all_se"] = jackknife_mean(fh_all["err"], es, S)
        row["above_fh_all"], row["above_fh_all_se"] = jackknife_mean(fh_all["above90"], es, S)
        row["below_fh_all"], row["below_fh_all_se"] = jackknife_mean(fh_all["below10"], es, S)
        row["high_share"], row["high_share_se"] = jackknife_mean(y[es, ts] > 0, es, S)
        er, tr = np.nonzero(rec)
        rec_mom = jackknife_moments(y[er, tr], er, S)  # L4: moments of the recorded values
        mis_mom = jackknife_moments(y[~rec], np.nonzero(~rec)[0], S)
        row.update({"rec_mean": rec_mom["mean"], "rec_mean_se": rec_mom["mean_se"], "rec_var": rec_mom["var"],
                    "rec_var_se": rec_mom["var_se"], "mis_mean": mis_mom["mean"], "mis_mean_se": mis_mom["mean_se"],
                    "n_points": int(rec.size)})
        for name, p in (("fh", fh), ("gb", gb), ("or", orc)):
            for q in ("err", "err50", "crps", "above90", "below10", "z2"):
                row[f"{name}_{q}"], row[f"{name}_{q}_se"] = J(p[q])
        row["hist"], row["hist_se"] = J(gb["err"] - fh["err"])  # H4c history term
        row["crps_gb_minus_or"], row["crps_gb_minus_or_se"] = J(gb["crps"] - orc["crps"])
        _ar1_cell_checks(ck, case, cell, row, prm, phi, law)
        row["seconds"] = round(time.time() - t0, 2)
        rows.append(row)
        print(f"  {case:48s} m={m_hat:.4f} n={len(tg):6d} fh {row['fh_err']:+.4f} gb {row['gb_err']:+.4f} "
              f"(ex {pop['bias_gb']:+.4f}) or {row['or_err']:+.4f} hist {row['hist']:+.4f} {row['seconds']:.1f}s",
              flush=True)
    _ar1_shape_checks(ck, case0, pd.DataFrame(rows), phi)
    _h4d_reference_arms(ck, case0, proc, grid, y, sz, quick)
    return rows, ck, {"grid_points": grid.n, "dy": grid.dy, "S": S, "T": sz["T"]}


def _ar1_cell_checks(ck: Checks, case: str, cell: sel.Cell, r: dict, prm: dict, phi: float, law: str):
    tb, ts = TOL["bias"], TOL["share"]
    # L17: realised rate within 4 sd of its Poisson-binomial law, and the law's mean at the target
    sdm = max(r["m_sd"], 1e-12)
    ck.add("L17_rate", case, "m realised vs E[m] (4 sd; b = ∞: the one tie point)", r["m_expected"], r["m_realised"],
           sdm, 4 * sdm + 1.5 / r["n_points"])
    ck.add("L21_coupling", case, "points with r ≠ (u < p)", 0, r["l21_mismatches"], 0, 0, kind="eq")
    # T1 on every masked point, and the three biases on the scored targets
    ck.add("T1_all", case, "full-history bias, all masked points", r["exact_t1_all"], r["t1_all"], r["t1_all_se"], tb)
    ck.add("T1_scored", case, "full-history bias, scored targets", r["exact_bias_fh"], r["fh_err"], r["fh_err_se"], tb)
    ck.add("gapblind_bias", case, "gap-blind bias", r["exact_bias_gb"], r["gb_err"], r["gb_err_se"], tb)
    ck.add("oracle_bias", case, "MNAR-oracle bias", 0.0, r["or_err"], r["or_err_se"], tb)
    ck.add("disc_gapblind", case, "max |grid mean − φ^j a|", 0.0, r["gb_mean_discretisation"], 0, TOL["disc"])
    # tails: exceedance shares of each predictor's 0.1 / 0.9 quantiles on masked points
    ck.add("fh_exceed", case, "full-history share > q0.9 (all masked)", r["exact_above_fh"], r["above_fh_all"],
           r["above_fh_all_se"], ts)
    ck.add("fh_exceed", case, "full-history share < q0.1 (all masked)", r["exact_below_fh"], r["below_fh_all"],
           r["below_fh_all_se"], ts)
    ck.add("gapblind_exceed", case, "gap-blind share > q0.9", r["exact_above_gb"], r["gb_above90"], r["gb_above90_se"], ts)
    ck.add("gapblind_exceed", case, "gap-blind share < q0.1", r["exact_below_gb"], r["gb_below10"], r["gb_below10_se"], ts)
    ck.add("oracle_exceed", case, "oracle share > q0.9", 0.1, r["or_above90"], r["or_above90_se"], ts)
    ck.add("oracle_exceed", case, "oracle share < q0.1", 0.1, r["or_below10"], r["or_below10_se"], ts)
    if law != "t3":  # t3's variance lives in rare huge values the grid truncates: the z² mean is not a usable check
        ck.add("oracle_z2", case, "oracle mean (y − mean)²/var", 1.0, r["or_z2"], r["or_z2_se"], TOL["z2"])
    # CRPS: the oracle is the Bayes predictor, never worse; identical to the gap-blind one when b = 0
    d, dse = r["crps_gb_minus_or"], r["crps_gb_minus_or_se"]
    if cell.b == 0:
        ck.add("oracle_crps", case, "CRPS gap-blind − oracle (b = 0: identical)", 0.0, d, dse, TOL["zero"])
    else:
        ck.add("oracle_crps", case, "CRPS gap-blind − oracle ≥ 0 (2 s.e.)", 0.0, d, dse, 2.0, kind="ge")
        ck.add("oracle_beats", case, "CRPS gap-blind − oracle > 0 (z > 3)", 0.0, d, dse, -3.0, kind="ge",
               note="strictly better: z > 3")
    if phi == 0:
        ck.add("H4c_sanity_phi0", case, "history term at φ = 0", 0.0, r["hist"], r["hist_se"], TOL["zero"] + 1e-3,
               note="both predictors equal 0 when φ = 0; the tolerance covers the grid's innovation mean")
    if cell.direction in ("polar", "balanced"):
        ck.add("polar_share", case, "share of masked points above the mean", r["exact_high_share"], r["high_share"],
               r["high_share_se"], TOL["high_share"])
    if cell.link == "probit" and law == "gauss":  # L4: probit–Gaussian closed form on the marginal N(0, 1)
        from mnarfm import theory

        # masks: P(r = 0 | y) = Φ(a + b·s(y)), so P(r = 1 | y) = Φ(−a − b·y) (up) or Φ(−a + b·y) (down)
        beta = cell.b if cell.direction == "up" else -cell.b
        th = theory.probit_selection_moments(-prm["a"], beta)
        ck.add("L4_probit", case, "recorded-value mean", th["mean_rec"], r["rec_mean"], r["rec_mean_se"], tb)
        ck.add("L4_probit", case, "recorded-value variance", th["var_rec"], r["rec_var"], r["rec_var_se"], tb)
        ck.add("L4_probit", case, "missing-value mean", th["mean_mis"], r["mis_mean"], r["mis_mean_se"], tb)


def _ar1_shape_checks(ck: Checks, case0: str, df: pd.DataFrame, phi: float):
    """Over the b sweep: L20 / H2c's expected shape (the selection term and the gap-blind distortion grow with b) and
    H4c's history term (grows with b when φ > 0). Up / down on |signed bias|; polar / balanced on U + L (the excess
    exceedance over the same cell at b = 0)."""
    lg = df[df.link == "logistic"]
    for (d, m), g in lg.groupby(["direction", "m"]):
        g = g.sort_values("b_num")
        bnum = np.where(np.isinf(g.b_num), 1e9, g.b_num)
        b0 = g[g.b_num == 0]
        if b0.empty:
            continue
        if d in ("up", "down"):
            sel_t, gbt, hist = g["fh_err"].abs(), g["gb_err"].abs(), g["hist"].abs()
        else:  # two-tail: U + L relative to b = 0
            base = lambda p: float(b0[f"{p}_above90"].iloc[0] + b0[f"{p}_below10"].iloc[0])  # noqa: E731
            sel_t = g.fh_above90 + g.fh_below10 - base("fh")
            gbt = g.gb_above90 + g.gb_below10 - base("gb")
            hist = gbt - sel_t
        case = f"{case0},M2a-{d}_m{int(round(100 * m))}"
        for name, v in (("L20_dose_fh", sel_t), ("H2c_dose_gb", gbt)):
            for with0 in (True, False):
                keep = np.ones(len(g), bool) if with0 else (g.b_num.values > 0)
                rho = spearman(bnum[keep], np.asarray(v)[keep])
                ck.add(name, case, f"Spearman ρ with b ({'with' if with0 else 'without'} b = 0)", 0.9, rho, 0, 0.0,
                       kind="ge")
        if phi > 0:
            keep = g.b_num.values > 0
            ck.add("H4c_history_b", case, "Spearman ρ of the history term with b (b > 0)", 0.9,
                   spearman(bnum[keep], np.asarray(hist)[keep]), 0, 0.0, kind="ge")
    # logistic vs probit at matched scale (probit slope = logistic slope / 1.702): exact T1 terms, no sampling
    pr = df[df.link == "probit"]
    for _, p in pr.iterrows():
        b_logit = p.b_num * sel.PROBIT_SCALE
        match = lg[(lg.direction == p.direction) & (lg.m == p.m) & np.isclose(lg.b_num, b_logit)]
        if len(match):
            ck.add("logit_vs_probit", f"{case0},{p.direction}_b{b_logit:g}_m{int(round(100 * p.m))}",
                   "exact T1 term, probit(b/1.702) vs logistic(b)", match.exact_t1_all.iloc[0], p.exact_t1_all, 0,
                   TOL["bias"])


def _h4d_reference_arms(ck: Checks, case0: str, proc: AR1, grid: Grid, y: np.ndarray, sz: dict, quick: bool):
    """H4d (fixed target, different histories) for the references, with the production arm functions.

    For an AR(1) the references use only the last recorded value. The onset's previous point is recorded in the
    full (A), shape-matched (C) and MNAR (D) contexts — C keeps the right edge by construction — so the references'
    forecasts are identical there and D − C = 0 exactly; any D − C of a TSFM on D0 is the network reading the selected
    context. Only the random-points arm B (matched M0) can remove that point."""
    phi = proc.phi
    for cell in [sel.Cell(d, b, m) for m in ((0.3,) if quick else (0.1, 0.3)) for d in ("up", "down", "polar")
                 for b in ((1.0,) if quick else (1.0, float("inf")))]:
        mseed = (SEED, "s1-mask", phi, proc.law, cell.m)
        rec, prm = sel.make_mask(y, cell, mseed)
        g = cell_grid(grid, cell, prm)
        D = sel.p_missing_cells(g, cell, prm)
        tg = ref.tnow_targets(rec, L, H, cap=sz["cap_h4d"], rng=masks.rng_for(SEED, "s1-h4d", phi, proc.law, cell.tag))
        key = (SEED, cell.tag)
        lost_c, pre_b = 0, np.zeros(tg.e.size, np.int64)
        for i, (e, o) in enumerate(zip(tg.e, tg.o)):
            r = rec[e, o - L : o]
            el = np.ones(L, bool)
            c_arm = windows.matched_blocks_context(r, el, seed=key, window_key=("tnow", int(e), int(o)))
            lost_c += int(not c_arm[-1])
            b_arm = windows.matched_m0_context(r, el, seed=key, window_key=("tnow", int(e), int(o)))
            pre_b[i] = L - 1 - np.flatnonzero(b_arm)[-1] if b_arm.any() else L
        case = f"{case0},{cell.tag}"
        ck.add("H4d_markov", case, "onsets whose C context loses the point before the onset", 0, lost_c, 0, 0, kind="eq",
               note="0 ⇒ the references' C and D forecasts are identical (D − C = 0 exactly)")
        ok = ref.safe_mask(tg, y, g) & ref.safe_mask(tg, y, g, pre=pre_b)
        tg, pre_b = ref.select(tg, ok, H), pre_b[ok]
        crps_d = ref.gap_references(y, tg, g, D)["gb"]["crps"]
        crps_b = ref.gap_references(y, tg, g, D, pre=pre_b)["gb"]["crps"]
        dlt, se = jackknife_mean(crps_b - crps_d, tg.te, y.shape[0])
        lost = f"{int((pre_b > 0).sum())} of {pre_b.size} B contexts lose it"
        if phi == 0:  # the past carries no information: the arms cannot differ
            ck.add("H4d_m0_arm", case, "gap-blind CRPS, arm B − arm D (φ = 0: identical)", 0.0, dlt, se, TOL["zero"],
                   note=lost)
        else:
            ck.add("H4d_m0_arm", case, "gap-blind CRPS, arm B − arm D (losing the onset's neighbour)", 0.0, dlt, se,
                   2.0, kind="ge", note=lost)


# ======================================================================================== block: var
def run_var(sz: dict, quick: bool) -> tuple[list[dict], Checks, dict]:
    from mnarfm.data.d00_var import pair

    phi, S, T = 0.9, sz["var_S"], 4096 if not quick else 2048
    grid = Grid(AR1(phi, "gauss"))
    q10, q90 = (float(v) for v in AR1(phi, "gauss").innov.ppf([0.1, 0.9]))
    ck, rows = Checks(), []
    bs = (1.0, float("inf")) if quick else (0.5, 1.0, 1.5, 3.0, float("inf"))
    for rho in d0var.RHOS:
        Y, X = map(np.stack, zip(*[pair(T, phi, rho, masks.rng_for(SEED, "s1-var", rho, i)) for i in range(S)]))
        for cell in [sel.Cell(d, b, m) for m in ((0.3,) if quick else (0.1, 0.3)) for d in ("up", "down") for b in bs]:
            case = f"rho={rho:g},{cell.tag}"
            rec, prm = sel.make_mask(Y, cell, (SEED, "s1-var-y", rho, cell.m))
            recx, prmx = sel.make_mask(X, cell, (SEED, "s1-var-x", rho, cell.m))
            pop = exact.population(grid, sel.p_missing_cells(grid, cell, prm), H, q10, q90)
            es, ts = np.nonzero(~rec[:, 1:])
            ts = ts + 1
            tg = ref.tnow_targets(rec, L, H, cap=sz["cap"], rng=masks.rng_for(SEED, "s1-var-on", rho, cell.tag))
            te, tt, first = tg.te, tg.t, tg.k == 0
            yt = Y[te, tt]
            fh_u_all = phi * Y[es, ts - 1] - Y[es, ts]
            fh_mc_all = d0var.full_history_mc(Y, X, phi, rho, es, ts) - Y[es, ts]
            km_mc, _ = d0var.kalman_nowcast(Y, rec, X, np.ones_like(rec), phi, rho)
            km_mv, _ = d0var.kalman_nowcast(Y, rec, X, recx, phi, rho)
            gb_u = phi ** (tg.k + 1) * Y[te, tg.o[tg.onset] - 1] - yt
            fh_mc = d0var.full_history_mc(Y, X, phi, rho, te, tt) - yt
            J = lambda v, ser=te: jackknife_mean(v, ser, S)  # noqa: E731
            r = {"rho": rho, "direction": cell.direction, "b": b_label(cell.b), "m": cell.m, "tag": cell.tag,
                 "factor": 1 - rho**2, "exact_t1_U": pop["t1_all"], "exact_t1_MC": (1 - rho**2) * pop["t1_all"],
                 "m_y": float((~rec).mean()), "m_x": float((~recx).mean())}
            r["t1_U"], r["t1_U_se"] = jackknife_mean(fh_u_all, es, S)
            r["t1_MC"], r["t1_MC_se"] = jackknife_mean(fh_mc_all, es, S)
            r["ratio_fh"], r["ratio_fh_se"] = _ratio_jk(fh_mc_all, fh_u_all, es, S)
            r["kal_U"], _ = J(gb_u)
            r["kal_MC"], _ = J(km_mc[te, tt] - yt)
            r["kal_MV"], _ = J(km_mv[te, tt] - yt)
            r["ratio_kal_MC"], r["ratio_kal_MC_se"] = _ratio_jk(km_mc[te, tt] - yt, gb_u, te, S)
            r["ratio_kal_MV"], r["ratio_kal_MV_se"] = _ratio_jk(km_mv[te, tt] - yt, gb_u, te, S)
            r["ratio_kal_MC_first"], r["ratio_kal_MC_first_se"] = _ratio_jk((km_mc[te, tt] - yt)[first], gb_u[first],
                                                                            te[first], S)
            r["max_first_kalman_vs_fh"] = float(np.abs(km_mc[te, tt][first] - (fh_mc + yt)[first]).max())
            f = 1 - rho**2
            ck.add("VAR_rates", case, "target mask m (law)", prm["expected_m"], r["m_y"], prm["sd_m"],
                   4 * prm["sd_m"] + 1e-9)
            ck.add("T1_all", case, "U: full-history bias, all masked", pop["t1_all"], r["t1_U"], r["t1_U_se"], TOL["bias"])
            ck.add("VAR_T1_exact", case, "MC/U selection-term ratio = 1 − ρ² (Stein)", f, r["ratio_fh"], r["ratio_fh_se"],
                   TOL["ratio"])
            ck.add("VAR_kalman_first", case, "first gap point: max |Kalman(MC) − full-history(MC)|", 0.0,
                   r["max_first_kalman_vs_fh"], 0, 1e-8)
            ck.add("VAR_kalman_all", case, "Kalman MC/U bias ratio vs 1 − ρ² (all scored points)", f, r["ratio_kal_MC"],
                   r["ratio_kal_MC_se"], TOL["ratio"], note="exact only on first gap points; later points add history")
            rows.append(r)
            print(f"  {case:34s} ratio fh {r['ratio_fh']:.3f} (1-rho^2 {f:.3f}) Kalman MC {r['ratio_kal_MC']:.3f} "
                  f"MV {r['ratio_kal_MV']:.3f} first {r['ratio_kal_MC_first']:.3f}", flush=True)
    return rows, ck, {"phi": phi, "S": S, "T": T}


def _ratio_jk(num, den, series, n_series, groups=20):
    """mean(num)/mean(den) over the same points, with a delete-one-group jackknife s.e."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    G = min(groups, n_series)
    grp = (np.asarray(series) * G) // n_series
    sn, sd = np.bincount(grp, weights=num, minlength=G), np.bincount(grp, weights=den, minlength=G)
    est = sn.sum() / sd.sum()
    loo = (sn.sum() - sn) / (sd.sum() - sd)
    return float(est), float(np.sqrt((G - 1) / G * ((loo - loo.mean()) ** 2).sum()))


# ======================================================================================== block: m3
def run_m3(sz: dict, quick: bool) -> tuple[list[dict], Checks, dict]:
    S, T = sz["m3_S"], 4096 if not quick else 2048
    y, s = regime.simulate(S, T, masks.rng_for(SEED, "s1-m3"))
    ck, rows = Checks(), []
    for m in ((0.3,) if quick else (0.1, 0.3)):
        for b in ((0.0, 3.0) if quick else (0.0, 1.0, 3.0)):
            case = f"M3-generative_b{b:g}_m{int(round(100 * m))}"
            a = regime.calibrate(s, m, b)
            q = np.array([expit(a), expit(a + b)])
            p_t = q[s]
            u = masks.rng_for(SEED, "s1-m3-u", m).random(y.shape)  # one uniform per point, shared across b (L21)
            miss = u < p_t
            hf = regime.hamilton(y, q)
            es, ts = np.nonzero(miss[:, 1:])
            ts = ts + 1
            err = hf["pred"][es, ts] - y[es, ts]
            meas, meas_se = jackknife_mean(err, es, S)
            ee, tt = np.nonzero(np.ones((S, T - 1), bool))
            tt = tt + 1
            pred, pred_se = _ratio_jk(hf["cov"][ee, tt], hf["pmis"][ee, tt], ee, S)
            exp_m, sd_m = float(p_t.mean()), float(np.sqrt((p_t * (1 - p_t)).sum()) / p_t.size)
            ck.add("M3_rate", case, "m realised vs E[m] (4 sd)", exp_m, float(miss.mean()), sd_m, 4 * sd_m + 1e-9)
            ck.add("M3_T1", case, "E[ŷ − y | missing] = E_h Cov(y, π | h) / m", pred, meas, float(np.hypot(meas_se, pred_se)),
                   TOL["bias"])
            rows.append({"b": b, "m": m, "a": a, "m_realised": float(miss.mean()), "t1_predicted": pred,
                         "t1_measured": meas, "se": meas_se, "share_regime1_missing": float(s[miss].mean())})
            print(f"  {case:28s} T1 measured {meas:+.4f} +- {meas_se:.4f}  predicted {pred:+.4f}", flush=True)
    return rows, ck, {"S": S, "T": T}


# ======================================================================================== block: coverage
def run_coverage(sz: dict, quick: bool) -> tuple[list[dict], Checks, dict]:
    a = cov.population_intercept()
    truth = cov.truths(a)
    R = sz["cov_R"]
    reps = []
    for kind in cov.PANELS:
        t0 = time.time()
        for rep in range(R):
            reps.append(cov.one_replicate(kind, rep, a, truth, SEED))
        print(f"  {kind}: {R} replicates in {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(reps)
    ck, rows = Checks(), []
    se = np.sqrt(0.95 * 0.05 / R)
    for kind, g in df.groupby("kind"):
        for stat in ("mean", "ratio"):
            c = float(g[f"{stat}_covered"].mean())
            width = float((g[f"{stat}_hi"] - g[f"{stat}_lo"]).mean())
            ct = float(g[f"{stat}_t_covered"].mean())
            width_t = float((g[f"{stat}_t_hi"] - g[f"{stat}_t_lo"]).mean())
            rows.append({"kind": kind, "statistic": stat, "truth": truth[stat], "units": int(g["units"].iloc[0]),
                         "coverage": c, "binomial_se": se, "mean_width": width, "coverage_t": ct,
                         "mean_width_t": width_t, "mean_estimate": float(g[f"{stat}_est"].mean()), "replicates": R})
            ck.add("coverage", f"{kind},{stat}", "95% CI coverage ≥ 95% − 3 s.e. (production percentile)", 0.95, c,
                   se, 3.0, kind="ge", note=f"mean width {width:.4f}; over-coverage is conservative, not a failure")
            ck.add("coverage_t", f"{kind},{stat}", "95% CI coverage ≥ 95% − 3 s.e. (t-corrected candidate)", 0.95,
                   ct, se, 3.0, kind="ge", note=f"mean width {width_t:.4f}; G = {int(g['units'].iloc[0])} units")
    return rows, ck, {"R": R, "truth": truth, "intercept": a, "replicates": df.to_dict(orient="list")}


# ======================================================================================== main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("block", choices=["ar1", "var", "m3", "coverage"])
    ap.add_argument("--phi", type=float)
    ap.add_argument("--law", choices=["gauss", "t3", "gpd"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    sz = SIZES["quick" if a.quick else "full"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.block == "ar1":
        name = f"ar1_phi{a.phi:g}_{a.law}"
        print(f"S1 {name} ({'quick' if a.quick else 'full'})", flush=True)
        rows, ck, meta = run_ar1(a.phi, a.law, sz, a.quick)
    else:
        name = a.block
        print(f"S1 {name} ({'quick' if a.quick else 'full'})", flush=True)
        rows, ck, meta = {"var": run_var, "m3": run_m3, "coverage": run_coverage}[a.block](sz, a.quick)
    pd.DataFrame(rows).to_csv(out / f"cells_{name}.csv", index=False)
    chk = pd.DataFrame(ck.rows)
    chk.insert(0, "block", name)
    chk.to_csv(out / f"checks_{name}.csv", index=False)
    meta.update({"block": name, "mode": "quick" if a.quick else "full", "seconds": round(time.time() - t0, 1),
                 "seed": SEED, "numpy": np.__version__})
    (out / f"meta_{name}.json").write_text(json.dumps(meta, default=float))
    bad = chk[(chk.priority == "MUST") & (chk.verdict == "fail")]
    low = int(((chk.priority == "MUST") & (chk.verdict == "low-power")).sum())
    print(f"{name}: {len(chk)} checks, {int(chk.passed.sum())} pass; MUST failures (bug signal): {len(bad)}; "
          f"MUST low-power: {low} ({time.time() - t0:.0f}s)", flush=True)
    if len(bad):
        print(bad[["check", "case", "quantity", "predicted", "measured", "mc_se", "tolerance"]].to_string(), flush=True)


if __name__ == "__main__":
    main()
