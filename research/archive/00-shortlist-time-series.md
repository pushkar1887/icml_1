---
title: "ICML 2027 time-series idea shortlist: base papers, gaps, limitations"
type: shortlist
created: 2026-12-01
updated: 2026-12-01
tags: [time-series, icml-2027, shortlist]
status: draft
author: mixed
---

# ICML 2027 time-series shortlist

## Hard constraint first

ICML 2027 full-paper deadline: **22 Jan 2027 AoE** (ICML blog). Abstract deadline is reported as
14 Jan 2027 (mldeadlines.com, citing the official Dates page). **Verify on icml.cc/Conferences/2027/Dates.**
From 1 Dec 2026 that is ~6.5 weeks to the abstract and ~7.5 weeks to the PDF. Every ranking below is
conditioned on that. An idea that needs new data collection or a fragile theorem is not viable on this clock.

## Common thread across your three folders

All three are the same meta-problem: **the observation process is not the data-generating process, and
the gap between them is informative.** Gong 2015: you see the process at the wrong frequency. Back2Future:
you see a provisional value that later changes. Toye/Simpson: you see nothing exactly when the value is
most extreme. That framing is useful for the intro of whichever one you pick, but do not try to unify all
three in one paper. That is a thesis, not an 8-page ICML submission.

---

## Direction A — Calibrated forecasting when the target itself gets revised  (RECOMMENDED)

**Folder:** `recent_papers/2_revised_forecasts` | **Base:** Back2Future (Kamarthi, Rodríguez, Prakash, ICLR 2022)

### Draft problem statement
Each target y_t is released as a sequence of vintages y_t^(1), y_t^(2), …, converging to a final y_t^(∞)
(epidemic backfill, GDP/payroll revisions). Online conformal methods (ACI, conformal PID, AcMCP) update
on whatever label they are fed, so their long-run coverage guarantee holds **with respect to the
provisional vintage, not the final value**. If revisions are systematic (backfill counts only grow), the
gap does not average out. Goal: prediction intervals with provable long-run coverage w.r.t. the final (or
any user-chosen) vintage, issued in real time using only provisional data, plus anytime-valid comparison
of forecasters under revisions.

### Base and recent papers (what each does, where it stops)

| Paper | What it does | Limitation that opens the gap |
|---|---|---|
| Kamarthi et al., ICLR 2022 (Back2Future) | GNN + RNN refines point forecasts using cross-signal backfill patterns; 6.65–11.24% MAE gain on COVID models | Point forecasts only. Their own future-work line: "how backfill can affect uncertainty calibration". Assumes temporally uniform revision history across features. |
| Tang, Rumack, Wilder, Rosenfeld, PLoS Comp Bio 2025 (Delphi-RF) | Nonparametric quantile regression forecasting the finalized value from all revisions so far; 10–100x faster | Quantiles are model-based; no finite-sample or long-run coverage guarantee. Not coupled to downstream forecast intervals. |
| Kuang, arXiv 2607.05882 (v3 Nov 2026) | Turns a first-release point forecast into a predictive distribution for a later release; sharp bounds, dependence-robust intervals | Econometric, small-sample (49 completed pairs for PCE). Not online, no adaptive guarantee under drift. Strong related-work anchor: decomposes error = initial error + revision. |
| Gonçalves, McCracken, Yao, St. Louis Fed WP 2025-020 | Out-of-sample predictability tests remain valid under annual benchmark revisions (periodic covariance stationarity) | Hypothesis testing for nested models only; no UQ; asymptotic. |
| Arnold, Gavrilopoulos, Schulz, Ziegel, JRSS-B 2026 | Sequential model confidence sets via e-processes; time-uniform coverage | Losses are computed on outcomes assumed final. Revisions are not handled. |

### Competitor check (done 1 Dec 2026)
- El Halabi & Brandt, arXiv 2609.07251 (Sep 2026): ACI under **fixed** delay τ. No revisions, no vintages.
- Wang & Hyndman, arXiv 2410.13115 (v3 Nov 2026): AcMCP, multi-step, delayed feedback set by horizon h. No revisions.
- arXiv 2501.18363: online CP under **uniform** label noise; biased-gradient analysis. Closest technically, but the noise there is i.i.d. and never resolves. Revisions are structured, temporally resolving, often one-signed noise.
- Einbinder et al. arXiv 2209.14295; Sesia et al. JRSS-B 2025: offline CP with noisy calibration labels.
- No paper found that gives coverage guarantees w.r.t. the final vintage. **Not yet checked: ICLR 2027 OpenReview submissions.** Do this before committing.

### Why it is a real gap, stated precisely
ACI: α_{t+1} = α_t + γ(α − err_t). Its guarantee |T⁻¹ Σ err_t − α| ≤ (max(α_1, 1−α_1) + γ)/(γT) holds for
*whatever* err_t is fed. Feed err_t^(v) from a provisional vintage and true miscoverage is off by the
flip rate T⁻¹ Σ (err_t^(∞) − err_t^(v)). Under one-signed backfill this flip rate is systematic.

### Method sketch (enough for a paper only if all three pieces land)
1. **Retroactive-correction ACI.** When vintage v+1 of y_s arrives, apply correction γ(err_s^(v) − err_s^(v+1)).
   Corrections telescope; bound on final-value miscoverage is O((1/γ + N_open)/T), with N_open the number of
   not-yet-finalized targets. This alone is too thin for ICML. It is the warm-up result.
2. **Lower bound / impossibility.** Without a revision model, any procedure that uses only provisional labels
   has finite-horizon coverage error ≥ f(revision magnitude, revision horizon). This is what makes the paper
   non-trivial.
3. **Revision-aware score.** Conformalize against a predicted final value (Delphi-RF-style revision forecaster)
   with the guarantee holding regardless of revision-model quality; show it is narrower than 1.
4. (Stretch) Anytime-valid model comparison under revisions: extend Arnold et al.'s e-processes.
   Directly answers B2F's "rectify evaluation" claim with a guarantee.

### Data (all public, no collection needed)
Delphi Epidata API (COVIDcast signals with `issue` dates, full as-of history); CDC NHSN hospital admissions /
FluSight target-data vintages; ALFRED and Philadelphia Fed Real-Time Data Set (GDP, payrolls, PCE).

### ICML fit / feasibility / reviewer attack
- Fit: high. Conformal + online learning + anytime-valid inference are central ICML topics.
- Feasibility in 7 weeks: high. CPU-scale experiments. Theory is tractable OGD-with-corrected-gradients.
- First reviewer objection: "this is delayed feedback." Answer with the flip-rate experiment: naive
  provisional ACI vs. wait-until-final ACI vs. yours on Delphi data, exact coverage gaps, per signal.
- Second objection: "incremental over ACI." Answer only exists if piece 2 (lower bound) is real.

### Smallest meaningful first experiment (week 1)
Run standard ACI on 3 Delphi COVIDcast signals using as-of-issue labels. Report coverage w.r.t. final
values. If the gap is < 1 pp, this direction dies. If it is 5–15 pp, you have your Figure 1.

---

## Direction B — Peaks during outages: tail-informative missingness  (STRONG, MORE RISK)

**Folder:** `recent_papers/3_peaks_during_outages` | **Base:** Toye, Celik, Kleinberg (CHIL 2025)

### Draft problem statement
Sensors fail *because* of the extreme: tide gauges in hurricanes, stream gauges in floods, CGM at
compression/extremes. Missingness probability rises with the value in the upper tail. Every deep imputer
is scored on RMSE/MAE, which hides tail suppression. Every EVT-with-missing method assumes non-informative
missingness. Goal: identify and estimate peak magnitudes and tail parameters (return levels) when outages
are caused by the extremes themselves.

### Base and recent papers

| Paper | What it does | Limitation that opens the gap |
|---|---|---|
| Toye et al., CHIL 2025 | 12 imputers × MCAR/MAR/NMAR × 5–30% on Loop CGM and All of Us HR; linear interpolation wins everywhere; MCAR accuracy does not predict MAR/NMAR accuracy | NMAR is simulated by masking, not real outages. Metrics are RMSE/bias, not tail. Smooth signals favor linear interpolation. |
| Simpson & Northrop 2026 (R pkg `evmiss`) | GEV for block maxima adjusted for the missing proportion per block | Assumes non-informative missingness and i.i.d. Explicit future work: "river flow gauges being damaged by fast-running water". |
| McVittie & Murphy, arXiv 2506.15970 | GEV block maxima with censoring likelihoods; MCAR/MAR/MNAR simulations; Atlantic Canada wave surges | Univariate, parametric. No temporal model, no borrowing from neighbor stations. |
| Sunesh, Ma, Nilol, arXiv 2601.01480 | MNAR linear dynamical system (EKF + RTS, Bernoulli-logistic dropout) for traffic blackouts | Gain is small (4.264 → 4.177 mph RMSE, CI [−0.182, −0.002]). Linear-Gaussian. No ground-truth mechanism. Not tail-focused. |
| Cai et al., IJCAI 2025 (DMM) | Identifiability of missingness mechanism via latent-variable model + normalizing flows | No extremes focus. Evaluated on RMSE/MAE. |
| Sim et al., arXiv 2605.25439 (PRDIM) | Diffusion imputation for MNAR with a pattern recognizer guiding sampling | Mechanism is logistic, monotone in value, not tail-specific. RMSE/MAE/MRE only. |

### The core theoretical hook (closed form, check it yourself)
Exceedances Y > u ~ GPD(σ, ξ), density ~ y^{−1/ξ−1}. If the probability of being *observed* decays as
1 − π(y) ~ y^{−c}, the observed tail density is ~ y^{−(1/ξ + c)−1}, so
**ξ_obs = ξ / (1 + cξ)**. The observed tail is lighter, return levels are underestimated, and (ξ, c)
are **not separately identifiable from the observed series alone**. With a shadow variable Z (neighbor
gauge: Z depends on Y, Z ⫫ M | Y; Miao & Tchetgen Tchetgen 2016) they become identifiable.
Non-identifiability plus identification with an auxiliary signal is exactly the theorem shape ICML accepts.

### Method sketch
Selection model p(y | context) · p(m | y) with a GPD tail head above threshold u and a learned
missingness link in the exceedance. Spatio-temporal neural backbone (e.g., CSDI or SAITS) uses neighbor
stations as shadow variables. Trained on the selection likelihood. Evaluated on tail metrics: return-level
error, quantile score at 0.99/0.999, peak-magnitude error inside outages. Not RMSE alone.

### Data
NOAA CO-OPS tide gauges (documented failures during hurricanes); USGS NWIS stream gauges (the USGS peak-flow
file carries qualification codes for estimated peaks when gauges fail, a possible proxy ground truth;
**verify codes before relying on them**); Seattle loop + METR-LA (to compare directly with Sunesh).

### ICML fit / feasibility / reviewer attack
- Fit: medium-high. EVT + MNAR identifiability + deep imputation is under-occupied in ML venues.
- Feasibility in 7 weeks: medium. Theory is short. Data engineering (NOAA/USGS alignment, outage labeling)
  is the bottleneck.
- First reviewer objection: "semi-synthetic only, and the shadow-variable assumption is untestable."
  You need at least one real outage set with proxy ground truth.
- Must beat `evmiss` and McVittie's censored GEV on their own data, or stats reviewers will sink it.

### Smallest meaningful first experiment (week 1)
Simulate GPD exceedances with c ∈ {0, 0.5, 1, 2}; run SAITS, CSDI, linear interpolation, `evmiss`. Show
ξ̂ bias and 100-year return-level bias versus c. If every method is biased in the direction the formula
predicts, that is Figure 1.

---

## Direction C — Adaptive measurement for causal discovery under subsampling  (NOT RECOMMENDED FOR THIS CYCLE)

**Folder:** `recent_papers/1_adaptive_measurements` | **Base:** Gong, Zhang, Schölkopf, Tao, Geiger (ICML 2015)

### Draft problem statement
Causal VAR dynamics live at a causal frequency; data are subsampled. All identifiability results assume a
fixed, exogenous sampling schedule. Two open questions: (i) design: under a measurement budget, which
schedules make the causal-frequency graph identifiable and minimize estimation error; (ii) adaptivity:
when the decision to measure depends on observed values (event-triggered), what breaks?

### Base and recent papers

| Paper | What it does | Limitation |
|---|---|---|
| Gong et al., ICML 2015 | Identifiable VAR at causal frequency from k-subsampled data under non-Gaussian noise; EM and VI | Fixed known k, linear, cost explodes with dimension and k (their stated future work). Gaussian case unidentifiable. |
| Aguilar, Muñoz, Azaele, PRX 16, 031015 (2026) | Path-based Monte Carlo inference; sampling frequency governs model distinguishability; sharp resolution limits | Mechanistic SDE model selection, not causal structure. Physics venue. |
| Dozzi, Oomen, González, IFAC 2026 (arXiv 2605.13120) | D-optimal non-uniform sampling for continuous-time system identification | LTI frequency response, not multivariate causal graphs. |
| Jiang & Estrada Gómez, Technometrics 2025 | Adaptive sampling for online monitoring of partially observed networks | Change detection, not structure learning. |
| Chen, Huang, Wang, Hao, Cai, Neural Networks 2026 | Identifiability for nonstationary subsampled series, local-to-global constraint-based | Fixed subsampling schedule. |
| Liu et al., NeurIPS 2023; Tank, Fox, Shojaie, Biometrika 2019; Li et al. arXiv 2507.03310 | Proxy-variable identifiability; SVAR subsampled + mixed-frequency; irregular sampling (ReTimeCausal) | All assume sampling is non-informative (2507.03310 explicitly assumes MCAR/MAR). |

### [FLAG] why not this cycle
The obvious "designed schedule" result is nearly trivial: observe gaps k1, k2 with gcd(k1, k2) = 1. Then
A^{k1} and A^{k2} pin down A = (A^{k1})^a (A^{k2})^{−b} via Bezout (A invertible), even for Gaussian noise.
Tank et al. 2019's mixed-frequency results already sit close to this. The non-trivial versions (sequential
design with guarantees, or a negative result showing constraint-based CI tests break under event-triggered
sampling while likelihood methods survive by sequential ignorability) need real theory, and there is no
real dataset with ground-truth causal-frequency graphs. In 7 weeks this ends as synthetic-only, and
causal-discovery reviewers reject that. Park it for NeurIPS 2027 (May deadline) if you still want it.

---

## Ranking for ICML 2027

| | A: Revisions × online UQ | B: Extremes × informative outages | C: Adaptive sampling × causal |
|---|---|---|---|
| Gap verified | Yes (pending ICLR 2027 OpenReview check) | Yes (named as future work by Simpson 2026) | Partial; easy version near-trivial |
| Theory difficulty | Medium | Medium (closed-form hook exists) | High |
| Data ready | Yes, public APIs | Partial, needs engineering | Synthetic only |
| 7-week feasibility | High | Medium | Low |
| ICML fit | High | Medium-high | Medium |

**Recommendation: A**, with B as the backup if A's week-1 coverage-gap experiment shows < 1 pp.

## What was not verified
- ICML 2027 abstract date (only secondary sources).
- ICLR 2027 OpenReview submissions (public since Oct 2026) not searched for A or B competitors.
- arXiv summaries of 2609.07251, 2605.25439, 2507.03310, 2410.13115 came partly from truncated full-text reads.
- USGS peak-flow qualification codes (Direction B data) not checked.

## Next step
Pick one direction. Then a design doc goes to `input/ideas/<slug>-design.md` following the
brainstorming-research template, and after approval it goes to writing-research-plan.
