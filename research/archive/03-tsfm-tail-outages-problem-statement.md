---
title: "Problem statement: do time-series foundation models under-predict extremes when sensors fail because values are extreme?"
type: problem-statement
created: 2026-12-03
updated: 2026-12-03
tags: [time-series, foundation-models, mnar, extremes, missing-data, shadow-variable, icml-2027]
status: draft
author: mixed
---

# Blind at the peak: time-series foundation models under value-dependent sensor outages

Working titles: "Blind at the Peak: Time-Series Foundation Models When Sensors Fail at the Extremes" /
"Missing When It Matters: Tail-Informative Outages and Time-Series Foundation Models".

Status: draft for approval. Planning only; nothing has been run. Citations were checked against
OpenAlex/arXiv on 3 Dec 2026 (section 9). Evidence details and quotes are in
`02-subarea1-mnar-outages-reading.md`.

---

## 1. Problem statement (abstract-length draft)

Time-series foundation models (TSFMs) such as Chronos-2, TimesFM 2.5 and TiRex are used zero-shot to
forecast and fill in sensor data, including where the cost of error sits in the extremes: river and
tide gauges in floods and storm surges, air-quality monitors in wildfire smoke, glucose monitors at
dangerous highs and lows. In these settings sensors tend to fail when the value is extreme, so
whether a value is missing depends on the value itself (missing not at random, MNAR). Published tests
of TSFMs under missing data mask values independently of their size and report average errors. The
one TSFM study of environmental extremes removes the outage windows from its evaluation. How TSFMs
behave when data vanish at the peaks is therefore unknown.

We study this tail-informative outage setting. We (i) show that value-dependent outages make the
recorded tail lighter than the true tail, so a model conditioned on recorded data should under-predict
extremes; (ii) show that the true tail cannot be recovered from the target series alone when failures
are stochastic, but can be when an always-recorded neighbouring channel acts as a shadow variable;
(iii) measure the under-prediction of current TSFMs with a matched design that holds the prediction
targets and the missing rate fixed and changes only the outage mechanism, scored with tail metrics;
and (iv) correct it by giving a channel-mixing TSFM the shadow channel [scope of (iv) depends on
decision D1, section 7].

## 2. Research question

**Main question.** When sensor outages are caused by extreme values, how much do TSFMs under-predict
the extremes, and under what conditions can the bias be identified and corrected?

- **RQ1 (measurement).** With the same targets and the same missing rate, does replacing random
  masking with value-dependent masking in the context degrade TSFM tail accuracy, and is the error
  biased downward?
- **RQ2 (identification).** For which outage mechanisms is the true tail recoverable from the target
  series alone, and does a shadow channel restore recoverability when it is not?
- **RQ3 (correction).** Does giving a TSFM the shadow channel (first zero-shot as a covariate, then
  with a tail-aware fine-tune) recover the lost tail accuracy?

## 3. Hypotheses and kill criterion

Fix these numbers before the probe runs, so the result cannot move the goalposts. The thresholds are
proposals.

| # | Hypothesis | Confirmed if |
|---|---|---|
| H1 | Value-dependent outages hurt tail accuracy more than random outages at the same rate | For ≥ 3 of 4 TSFMs on ≥ 2 of 3 datasets, 0.99 pinball loss on the same targets is higher under MNAR-tail masks than MCAR masks; paired station-cluster bootstrap 95% CI excludes 0 |
| H2 | The error is a downward bias | Signed peak error (predicted − true peak) is negative under MNAR and more negative than under MCAR |
| H3 | Average metrics hide it | Relative increase in RMSE over all points is smaller than the relative increase in 0.99 pinball loss |
| H4 | The shadow channel helps | Adding the shadow channel recovers ≥ 50% of the MNAR − MCAR gap in 0.99 pinball loss |
| E1 | Exploratory: model rankings change | Rankings under MCAR vs MNAR reported; no threshold (only 4–6 models) |

**Kill criterion.** If H1 fails at realistic outage rates (5–20%), meaning the CI includes 0 for most
model–dataset pairs, the measurement story is dead. The theory alone is a short note, not an ICML
paper. Fall back to sub-area 2 (`revision-aware-online-conformal-design.md`).

## 4. Setting (short formal version)

**Objects.**
- y_t: target sensor series.
- r_t: record indicator (1 = recorded).
- z_t: neighbour (shadow) series.
- x_t: other covariates.

**Outage mechanisms.** The evaluation covers several, not only the one a method assumes, which avoids
circular evaluation.

| Code | Mechanism | Recoverable from y alone? |
|---|---|---|
| M0 | MCAR points: each value dropped with probability ρ | Yes (matched-rate control) |
| M0b | MCAR blocks: random contiguous blocks at the same rate | Yes (current TSFM practice) |
| M1 | Known-threshold censoring: missing when y_t > L, L known | Yes. Missing values are known to exceed L, so this is censoring (censored likelihood; compare McVittie & Murphy's hard-censored GEV) |
| M2 | Stochastic self-masking: P(r_t = 0 \| y_t) rises with y_t (logistic, power-law, quantile-based), with persistence because repairs take time | No (to prove; consistent with Molenberghs et al. 2008) |
| M3 | Latent-state outages: failure depends on an unobserved state linked to extremes (as in Sunesh et al.) | No in general |
| M-real | Real outages with proxy truth, where a dataset allows it | n/a |

**Tasks.**
- **T1, outage nowcasting:** the sensor is dark now. Predict y during the outage, including its peak,
  from the target's history and, optionally, the shadow channel recorded during the outage. This maps
  onto Chronos-2's known-future covariates.
- **T2, post-outage forecasting:** forecast the next h steps from a context that contains outages.

**Matched-target principle.** Compare mechanisms on the same prediction targets at the same missing
rate, changing only the mask in the context.

A naive comparison of "error inside outages, MNAR vs MCAR" is confounded. MNAR outages sit on peaks,
which are harder to predict anyway, so it would measure "peaks are hard", not "value-dependent outages
hurt". Two concrete forms:
- T2: identical forecast windows. The context is masked by M0 vs M2.
- T1: identical current-outage windows. The earlier history is masked by M0 vs M2, so the comparison
  isolates whether the model has seen past extremes.

**Shadow condition** (Miao & Tchetgen Tchetgen 2016), with our extra requirement:
- z is associated with y.
- z is independent of r given y and the history.
- z is itself recorded during the target's outages.

## 5. Intended contributions

**C1. Benchmark protocol and audit.**
- Mechanisms M0–M3 at matched rates, the matched-target design, and tail metrics:
  - 0.95 and 0.99 pinball loss
  - signed peak error inside outages
  - exceedance recall/F1 at fixed thresholds
  - return-level bias
- 4–6 TSFMs, plus classical baselines: linear interpolation, LOCF, censored GEV, `evmiss`.
- Inference only.

**C2. Theory.**
- (a) **Tail lightening.**
  - For a regularly varying tail with index ξ and recording probability decaying as y^(−c), the
    recorded tail index is ξ/(1 + cξ). This is checked for a pure Pareto tail with pure power-law
    selection; the general regularly varying case is still to prove.
  - Conjecture: selection that decays faster than any power, such as the logistic self-masking used
    by not-MIWAE and PRDIM, moves the recorded tail into the light-tailed (Gumbel) domain.
- (b) **Non-recoverability under M2 from y alone:** two different (ξ, c) pairs give the same recorded
  distribution.
- (c) **Recoverability with a shadow channel:** extend Miao & Tchetgen Tchetgen (2016) to the tail
  parameters.

**C3. Method.**
- Step 1, zero training: give Chronos-2 the shadow channel as a covariate.
- Step 2: tail-aware LoRA fine-tune with a GPD tail head trained on the selection likelihood. Fits a
  16 GB T4.

**Viability.**
- C1 alone is a workshop paper.
- C1 + C2 is the minimum ICML-viable paper.
- C1 + C2 + C3 step 1 is the recommended scope.
- C3 step 2 is a stretch.

## 6. Gap evidence this statement rests on

Paper counts come from the 20 papers read for sub-area 1. The list is not exhaustive. Run one more
search the week before submission.

| Gap | Evidence | Source status |
|---|---|---|
| G1. No TSFM tested with value-dependent outages | **Random-masking tests:**<br>MOMENT (ICML 2024): random 8-step blocks<br>Le Naour et al. (TMLR 2026): random points and blocks<br>TS-ICL (2026): random points and blocks<br>Simeone (ERCOT, 2026): random removal ≤ 20%<br>Varverakis et al. (Future Internet 2026): Chronos-2, TimesFM-2.5, TiRex under random points and blocks; their limitations say value-conditional missingness is not evaluated<br><br>**No missing-data test:** Chronos-2 report (2025)<br><br>**Untested by own admission:** Shabanpour et al. (arXiv 2611.31575) use uniform random failures and say outages correlated with hard conditions are untested | Read in full, or full text via fetch (Varverakis, Shabanpour on 3 Dec) |
| G2. No tail metric under MNAR | **Average error only:** not-MIWAE, GINA, DMM, PRDIM, Toye et al. and Sunesh et al. report RMSE/MAE/MSE. Varverakis et al. report ΔRMSE and 80% interval coverage<br><br>**Tail quantities but no ML:** the EVT papers (Simpson & Northrop; McVittie & Murphy) | Read |
| G3. MNAR "handled" without identification | **No identifiability conditions:** not-MIWAE, PRDIM<br>**Claims the mechanism can be chosen:** DMM claims model selection can pick it, which Molenberghs et al. (2008) rule out for observed data alone<br>**Needs auxiliaries:** GINA states its algorithm needs auxiliary variables<br>**Never applied here:** shadow-variable identification (Miao & Tchetgen Tchetgen 2016) has not been used for time-series extremes or TSFMs in what we read | Read; GINA limitation via summary, verify |
| G4. EVT names the problem but has no learned models | **Simpson & Northrop (Environmetrics 2026):** assume i.i.d. data and non-informative missingness; name gauges damaged by fast water as the open hard case<br>**McVittie & Murphy (Environmetrics 2025):** handle missing top block maxima, but univariate, parametric, no neighbours, no time dependence | Read |
| G5. The TSFM extreme-event benchmark drops the outages | Huang et al. (2026, wildfire PM2.5): split series at gaps over 2 h and do not interpolate, so windows where monitors failed are never scored | Read via fetch |
| Support | **Random-masking results don't transfer:** Toye et al. (CHIL 2025) show MCAR results do not predict MAR/NMAR results<br>**Only real-blackout model:** Sunesh et al. (2026) has real blackouts but no TSFMs, a linear-Gaussian model and a ~2% gain | Read |

## 7. Assumptions to check, and open decisions

**Assumptions that could break the paper:**
- **A1. The shadow survives the extreme.**
  - Shabanpour et al. note real outages can be spatially clustered. A neighbouring gauge of the same
    kind may fail in the same flood.
  - Prefer a shadow of a different kind: radar rainfall upstream of a river gauge, satellite aerosol
    for PM2.5, a backup instrument on a different power supply.
- **A2. Ground truth inside real outages is unknowable.**
  - Semi-synthetic data (fully recorded real series with M0–M3 masks) is the main evidence.
  - Real outages are used only where proxy truth exists.
- **A3. Data availability is unverified.** Candidates: NOAA CO-OPS tide gauges, USGS stream gauges,
  EPA/PurpleAir PM2.5 with satellite aerosol, CGM datasets.
- **A4. Pretraining leakage.** Some benchmark series are in TSFM pretraining corpora. Build a leakage
  table per model.
- **A5. How each TSFM takes missing input.**
  - Chronos-2 builds a mask feature and zero-fills.
  - Check TimesFM 2.5, TiRex, Moirai 2 and Toto. If a model needs pre-imputed input, the test measures
    the imputer, not the TSFM. Report the input pipeline per model.

**Open decisions:**
- **D1.** Second pillar beyond the audit: theory (C2), method (C3), or both. This decides the scope of
  (iv) in section 1.
- **D2.** Datasets (2–3, at least one with real outages and proxy truth).
- **D3.** Model list (4–6 TSFMs that accept missing context).

## 8. Scope boundaries

Not investigated:
- pretraining a new TSFM
- random whole-channel dropout (sub-area 3)
- data revisions (sub-area 2)
- anomaly detection
- irregular timestamps
- why sensors physically fail

## 9. References (checked 3 Dec 2026)

| Reference | Identifier | Check |
|---|---|---|
| Rubin, "Inference and Missing Data", Biometrika 1976 | 10.1093/biomet/63.3.581 | verified |
| Molenberghs, Beunckens, Sotto, Kenward, "Every MNAR Model Has an MAR Counterpart with Equal Fit", JRSS-B 2008 | 10.1111/j.1467-9868.2007.00640.x | verified |
| Miao & Tchetgen Tchetgen, "On varieties of doubly robust estimators under MNAR with a shadow variable", Biometrika 2016 | 10.1093/biomet/asw016 | verified |
| Ipsen, Mattei, Frellsen, not-MIWAE, ICLR 2021 | arXiv 2006.12871 | verified |
| Ma & Zhang, GINA, NeurIPS 2021 | arXiv 2110.14708 | verified |
| Cai et al., "Causal View of Time Series Imputation", IJCAI 2025 | 10.24963/ijcai.2025/532 | verified |
| Toye, Celik, Kleinberg, "Benchmarking Missing Data Imputation Methods for Time Series Using Real-World Test Cases", CHIL 2025 | PMLR 287 | verified (title, authors, year) |
| Sunesh et al., "Modeling Information Blackouts in Missing Not-At-Random Time Series", 2026 | arXiv 2601.01480; 10.5281/zenodo.18184111 | verified |
| Simpson & Northrop, "Accounting for Missing Data When Modelling Block Maxima", Environmetrics 2026 | 10.1002/env.70075 | verified |
| McVittie & Murphy, "Estimating Extreme Wave Surges in the Presence of Missing Data", Environmetrics 2025 | 10.1002/env.70036; arXiv 2506.15970 | verified |
| Le Naour et al., "Are Time-Indexed Foundation Models the Future of Time Series Imputation?", TMLR 2026 | arXiv 2511.05980 | verified |
| Huang et al., "Evaluating the Generalizability of Foundation Models for Extreme Environmental Events: Case Study of California Wildfire PM2.5", 2026 | arXiv 2607.07951; 10.21203/rs.3.rs-10412882/v1 | verified |
| Goswami et al., MOMENT, ICML 2024 | arXiv 2402.03885 | verified |
| Ansari et al., Chronos-2, 2025 | arXiv 2510.15821 | verified |
| Du et al., TSI-Bench, 2024 | arXiv 2406.12747 | verified |
| Varverakis, Michael, Trihinas, "Evaluating the Robustness of Zero-Shot Time Series Models Against Data Degradation in Industrial Sensor Streams", Future Internet 2026 | 10.3390/fi18100550 | found in OpenAlex; full text read via fetch |
| Shabanpour et al., "Latent Channel Completion for Forecasting in Sensor Networks with Failed Detectors", 2026 | arXiv 2611.31575 | found in OpenAlex; full text read via fetch |

Not re-checked today: PRDIM (arXiv 2605.25439), TS-ICL (arXiv 2606.05878), Simeone (arXiv
2602.10848), Miao et al. (arXiv 1509.02556), Coles (2001).

## 10. Next step

1. Approve or edit this statement, and decide D1.
2. Then write the design-doc sections one at a time (method, data, risks) into
   `input/ideas/tsfm-tail-outages-design.md`.
3. Then the research plan.

The probe notebook comes after the design is approved. Given the deadline (22 Jan 2027) and the two
recent papers naming this gap, it should run within about a week of approval.
