---
title: "Can online conformal prediction guarantee coverage of the final value when the target is revised after first release?"
type: design
created: 2026-12-02
updated: 2026-12-02
tags: [time-series, conformal-prediction, online-learning, data-revisions, nowcasting, icml-2027]
status: draft
author: mixed
---

# When the Truth Gets Revised: Online Conformal Prediction under Data Revisions

Working titles: "When the Truth Gets Revised: Online Conformal Prediction under Data Revisions" /
"Coverage of What? Online Conformal Prediction with Revised Labels".

## Problem statement (draft, for the abstract)

Online conformal methods (ACI, conformal PID, DtACI, decaying-step OCP) issue prediction intervals for
time series with long-run coverage guarantees that need no distributional assumptions. Those guarantees
hold for whatever label the method is fed. In public health and macroeconomics, the label is a
*vintage*: a provisional value that is revised for weeks (epidemic backfill) or years (GDP benchmark
revisions) before it settles. An interval method fed provisional labels guarantees coverage of the
provisional value, not of the quantity decision-makers care about. Waiting for final values restores
the guarantee but makes the method react to distribution shifts only after the finalization lag. We
formalize online conformal prediction with revised labels, show that never revisiting provisional
feedback can miss nominal coverage by a constant that does not vanish with T, give a re-integration
update that recovers long-run coverage of final values while reacting to provisional information
immediately, and give a bounded-revision variant whose coverage of final values holds at every time T.
The guarantees need no model of the revision process. Experiments use public vintage data (COVID-19
and influenza surveillance, US GDP and payrolls) and published forecasts, with no model training.

## Research question

RQ: In the online setting where each target is revealed as a sequence of vintages, (i) how far does
the coverage of existing online conformal methods drift from nominal with respect to the final value,
and (ii) which update rules guarantee coverage of the final value while keeping adaptivity to shifts?

Falsifiable form: on real vintage data, standard ACI fed first releases has final-value coverage that
differs from nominal by at least 2 percentage points on at least half the signals studied. If not, the
paper's motivation fails (kill criterion, see Risks).

## Relevance / state of the field (positioning only)

| Work | What it covers | What it leaves open (our gap) |
|---|---|---|
| Gibbs & Candès, NeurIPS 2021 (ACI); Gibbs & Candès, arXiv 2208.08401 (DtACI) | Long-run coverage under arbitrary shift | Assumes the fed label is the true label |
| Angelopoulos, Candès, Tibshirani, NeurIPS 2023 (conformal PID) | PID control of quantiles; COVID-19 death forecasting case study | The COVID experiment does not mention revisions, backfill or which truth vintage was used (full HTML read, 2 Dec 2026). Its own case study is exposed to the problem. |
| Angelopoulos, Barber, Bates, ICML 2024 (decaying step sizes) | Coverage + convergence of the threshold | Same label assumption |
| Wang & Hyndman, arXiv 2410.13115 (AcMCP); El Halabi & Brandt, arXiv 2609.07251 | Online CP with **fixed** feedback delay h or τ | Delay only. A label, once seen, never changes |
| arXiv 2410.08852 (Intermittent Quantile Tracking) | Labels missing at random | Labels absent, not provisional |
| arXiv 2501.18363 (noise-robust online CP) | Uniform label noise, never resolved | Revision noise is structured, one-signed, and resolves over time |
| Bar-On & Mansour, arXiv 2405.16843 (bandits with evolving observations) | Regret vs. true losses when feedback is overwritten; bound in revision accuracy Λ | Regret, not coverage. No quantile tracking. Closest theory neighbour, must be cited and contrasted |
| Esposito et al., arXiv 2305.19036 (ICML 2023); Vernade, György, Mann, ICML 2020 | Delayed bandits with intermediate observations | Regret for action selection, not coverage |
| Liu, de Paula, Tamer, arXiv 2501.10117 | Conformal sets with interval-censored outcomes | Offline. Our bounded-revision variant is its online counterpart |
| Kamarthi, Rodríguez, Prakash, ICLR 2022 (Back2Future) | Refines point forecasts using backfill dynamics | Point forecasts; lists uncertainty calibration as future work |
| Tang, Rumack, Wilder, Rosenfeld, PLoS Comp Bio 2025 (Delphi-RF) | Quantile forecasts of the finalized value | Model-based quantiles, no coverage guarantee. Usable as the revision model inside our method |
| Kuang, arXiv 2607.05882 | Predictive distributions for later releases from first-release forecasts | Econometric, offline, small samples |

Not yet read, must check before writing related work: arXiv 2604.17984 (online CP with adversarial
semi-bandit feedback) and arXiv 2607.26577 (online CP coverage + efficiency under coarser feedback).
ICLR 2027 submissions were not found by search on 2 Dec 2026.

## Method

Setting. Score s_t(y) ∈ [0, B] (e.g., |y − ŷ_t| / σ̂_t). Interval C_t = {y : s_t(y) ≤ q_t}.
Vintage k of target t, y_t^(k), becomes available at the end of step t+k−1. Final value y_t^(∞),
finalization lag at most D (if revisions never stop, use a user-chosen horizon vintage).
err_t^(k) = 1{s_t(y_t^(k)) > q_t}.

Results to prove (statements are targets; proofs are sketches until written out):

1. **Naive fails by a non-vanishing amount.** ACI fed err^(1) satisfies |T⁻¹Σ err^(1) − α| ≤ (B+γ)/(γT),
   so final miscoverage = α + F_T + O(1/T), with flip rate F_T = T⁻¹Σ(err^(∞) − err^(1)). Construct a
   one-signed backfill process with F_T ≥ c > 0 for all T.
2. **Re-integration recovers final coverage.** Update q_{t+1} = q_1 + γ Σ_{s≤t}(err_s^(latest at t) − α),
   i.e., ACI plus a correction γ(err_s^(new) − err_s^(old)) whenever a vintage flips a past target's
   status. Sketch: the sum telescopes. Pending targets number at most D, which keeps iterates in
   [−γ(D+1), B+γ(D+1)]. This gives |T⁻¹Σ err^(∞) − α| ≤ (B + 2γ(D+1))/(γT) + U_T/T, where U_T ≤ D
   counts targets not yet final at T.
3. **Lag versus bias.** Waiting for final values has the same long-run rate but reacts to shifts D steps
   late. Re-integration reacts immediately, with transient error controlled by unresolved flips. Target
   form: local-window or strongly-adaptive bound with a Λ-type revision-accuracy term (as in Bar-On &
   Mansour) for re-integration, versus a D·(shift) term for waiting.
4. **Bounded revisions give a guarantee at every T.** If y_t^(∞) ∈ [L_t^(k), U_t^(k)] is known (e.g.,
   monotone backfill with a historical maximum ratio), feeding err^+ = 1{[L,U] ⊄ C_t} gives
   Σ err^(∞) ≤ Σ err^+ ≤ αT + O(B/γ) for every T, with no U_T term. Cost: width.
5. **Revision-powered variant.** Feed a predicted final error p̂_t (from a revision model such as
   Delphi-RF), then correct to the true err^(∞) later. The long-run guarantee holds whatever the model's
   quality. Transient error shrinks as the model improves.
6. **Lower bound.** Without assumptions on revisions, no online procedure beats Ω(D/T) final-coverage
   error, and any procedure that never revisits can have Ω(1) error.

## Data sources

All public, all small. No model training: base forecasts are published ensembles or one-line baselines.

| Data | Vintage access | Base forecaster | Size |
|---|---|---|---|
| Delphi COVIDcast signals with heavy backfill (claims-based doctor visits, JHU-CSSE deaths, HHS admissions) | Epidata API `as_of` / `issues`; V4 is being replaced by `epidata_archive()` in V5, so check the docs | Simple quantile AR, plus COVID-19 Forecast Hub ensemble for deaths | < 100 MB |
| CDC NHSN influenza admissions (FluSight) | Hub `target-data` git history / hubverse S3 archive. Whether an `as_of` column exists is not confirmed | FluSight ensemble | < 50 MB |
| US GDP growth, nonfarm payrolls | ALFRED; Philadelphia Fed Real-Time Data Set | SPF median forecast | < 10 MB |
| Synthetic backfill | Generated | AR forecaster | n/a |

## Output target

☐ Book chapter ☐ Journal article ☐ Grant proposal ☐ Talk ☒ Other: ICML 2027 main track
(full paper 22 Jan 2027 AoE; abstract reported as 14 Jan 2027, verify on icml.cc).

## Expected results

Positive: on real vintages, naive online CP misses final-value coverage by several points on most
signals. Re-integration and the bounded variant restore nominal final coverage. Re-integration beats
waiting on local coverage after regime changes (Delta, Omicron, flu-season onsets), and the gap grows
with the finalization lag.

Null: if real-time forecasters are already centred near final values and revisions rarely flip
coverage, the naive gap is small. Then the paper becomes a short theoretical note and is not ICML-sized.

Synthetic evidence so far (experiments/sim_revision_aci.py, 50–100 seeds, CPU seconds; nominal 90%):
- Backfill with 25% mean under-count, forecaster centred on provisional data: naive final coverage
  28.8%; oracle, waiting and re-integration 88.7%.
- 8% mean under-count: naive 73.1% versus 89.6%.
- Local coverage in the 30 steps after a level shift, re-integration minus waiting (paired, 100 seeds):
  +0.4 pp at D=4, +2.4 at D=8, +7.0 at D=16, +10.6 at D=26 (s.e. ≤ 0.6 pp). The gap grows with
  finalization lag, as result 3 predicts.

Caveat: the forecaster in the simulation was chosen to be centred on provisional data. Real forecasters
may sit closer to final values. Only the real-data audit settles the size of the effect.

## Compute and run budget

- No GPU. No neural training. Every method is O(T·D) scalar updates.
- Main grid: 4 data sources × 6 methods (naive, wait, re-integration, bounded, revision-powered, oracle)
  × 5 step sizes × ≤ 51 locations ≈ 6,000 runs of length ≤ 1,000. Minutes on a laptop.
- Baselines re-run on top: ACI, DtACI, conformal PID, decaying-step OCP, each in naive and wait modes.
- Synthetic: 2 revision processes × 5 magnitudes × 4 lags × 100 seeds.

## Ethical / methodological risks

- Data are public, aggregate, with no personal information.
- R1 (kill risk): the real-data gap is small. Kill criterion: final-vs-provisional coverage difference
  < 2 pp on every signal in week 1, then switch to the backup (tail-informative outages, see shortlist).
- R2 (reviewer risk): "the algorithm is a few lines." Defence: the contribution is the setting, the
  audit of existing methods, the guarantees and the lower bound. Results 3–4 must be real theorems,
  not remarks.
- R3 (scoop risk): read arXiv 2604.17984 and 2607.26577 in full. Set alerts for "conformal" with
  "revision", "vintage" or "backfill".
- R4 (data risk): the Delphi API is migrating V4 → V5. COVID-19 Forecast Hub truth vintages may need
  rebuilding from git history.
- R5 (validity): "final" is ill-defined for GDP. Fix a horizon vintage per series in advance and report
  sensitivity to that choice.

## Feasibility

About 7 weeks to 22 Jan 2027. One person. Laptop CPU. Python with numpy and pandas, plus `epidatpy` or
`epidatr` for Delphi.

| Week | Dates | Deliverable |
|---|---|---|
| 1 | 2–8 Dec | Real-data audit on 3 Delphi signals + FluSight: go/no-go |
| 2 | 9–15 Dec | Written proofs of results 1, 2, 4; lower bound 6 |
| 3 | 16–22 Dec | Full experiments E1–E3; attempt result 3 |
| 4 | 23–29 Dec | Revision-powered variant (5) + ablations; GDP/payrolls |
| 5 | 30 Dec–5 Jan | Full draft |
| 6 | 6–14 Jan | Abstract submission; simulated peer review; fix |
| 7 | 15–22 Jan | Appendix proofs, code release, submit |

## Scope boundaries (what is NOT investigated)

Not investigated: building a better forecaster or nowcaster; conditional or multivariate coverage;
revision forecasting as an end in itself; causal questions about why data are revised.

## Next step

After approval: run the week-1 audit on real vintages, then hand off to writing-research-plan for
`input/ideas/revision-aware-online-conformal-plan.md`.
