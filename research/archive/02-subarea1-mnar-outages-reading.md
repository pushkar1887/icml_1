---
title: "Sub-area 1 reading file: TSFMs when data vanish because values are extreme"
type: reading-notes
created: 2026-12-02
updated: 2026-12-02
tags: [time-series, foundation-models, mnar, extremes, missing-data, icml-2027]
status: draft
author: mixed
---

# Sub-area 1: TSFMs under tail-informative outages

Question this file serves: when sensors fail *because* the value is extreme (flood gauges, tide gauges
in storms, CGM at glucose extremes, PM2.5 monitors in wildfire smoke), what do time-series foundation
models do, and how should they be evaluated and fixed?

Quote marking: **[read]** = verbatim from text I read in full; **[summary]** = from an automated summary
of a part of the paper I did not read, so verify before citing.

---

## 1. Base papers (tiered)

### Tier A: read these first, they define the gap

| # | Paper | Venue | Role |
|---|---|---|---|
| A1 | Toye, Celik, Kleinberg, "Benchmarking Missing Data Imputation Methods for Time Series Using Real-World Test Cases" | CHIL 2025 (PMLR 287) | Shows MCAR results do not predict MAR/NMAR results. Local PDF |
| A2 | Sunesh, Ma, Nilol, "Modeling Information Blackouts in MNAR Time Series Data", arXiv 2601.01480 | preprint 2026 | Only paper with real outages + a state-dependent missingness model. Local PDF |
| A3 | Simpson & Northrop, "Accounting for missing data when modelling block maxima" (R pkg `evmiss`) | 2026 (journal not stated in PDF) | EVT with missing data, names informative missingness as future work. Local PDF |
| A4 | McVittie & Murphy, "Estimating Extreme Wave Surges in the Presence of Missing Data", arXiv 2506.15970 | preprint 2025 | Only paper that simulates "top maxima missing". Local PDF |
| A5 | Le Naour et al., "Are Time-Indexed Foundation Models the Future of Time Series Imputation?", arXiv 2511.05980 | TMLR 2026 | State of the art for zero-shot FM imputation, MCAR only |
| A6 | Huang et al., "Evaluating the Generalizability of Foundation Models for Extreme Environmental Events: California Wildfire PM2.5", arXiv 2607.07951 | preprint 2026 | Closest TSFM-on-extremes paper. Cuts gaps out entirely |

### Tier B: missing-data theory and deep MNAR methods

| # | Paper | Venue | Role |
|---|---|---|---|
| B1 | Rubin, "Inference and Missing Data" | Biometrika 1976 | MCAR/MAR/MNAR definitions |
| B2 | Miao & Tchetgen Tchetgen, "On varieties of doubly robust estimators under MNAR with a shadow variable" | Biometrika 2016 | Identification via a shadow variable: the tool that makes your theory work |
| B3 | Miao, Liu, Tchetgen Tchetgen, Geng, arXiv 1509.02556 | preprint | Shadow-variable identification and efficiency theory |
| B4 | Molenberghs, Beunckens, Sotto, Kenward, "Every missingness not at random model has a missingness at random counterpart with equal fit" | JRSS-B 2008 (from memory; verify) | Why MNAR is untestable from observed data alone. Use it against the papers below |
| B5 | Ipsen, Mattei, Frellsen, "not-MIWAE", arXiv 2006.12871 | ICLR 2021 | Deep MNAR via explicit mask model |
| B6 | Ma & Zhang, "Identifiable Generative Models for MNAR Data Imputation" (GINA), arXiv 2110.14708 | NeurIPS 2021 | Identifiability needs auxiliary variables |
| B7 | Cai et al., "Causal View of Time Series Imputation: Identification Results on Missing Mechanism" (DMM), arXiv 2505.07180 | IJCAI 2025 | MNAR identifiability for time series with latent states. Local PDF |
| B8 | Sim et al., PRDIM, arXiv 2605.25439 | preprint 2026 | Diffusion imputation for MNAR |
| B9 | Chen, Xu, Wang, Yang, "Deep Generative Imputation Model for MNAR Data" | CIKM 2023 | Additional deep-MNAR baseline |

### Tier C: imputation benchmarks, TSFMs, EVT

| # | Paper | Venue | Role |
|---|---|---|---|
| C1 | Du et al., TSI-Bench, arXiv 2406.12747 | preprint 2024 | Standard TS imputation benchmark (PyPOTS / PyGrinder) |
| C2 | Wang et al., "Deep Learning for Multivariate TS Imputation: A Survey" | IJCAI 2025 | Survey |
| C3 | Tashiro et al., CSDI (NeurIPS 2021); Du, Côté, Liu, SAITS (ESWA 2023); Cao et al., BRITS (NeurIPS 2018) | — | Standard deep imputers you must run as baselines |
| C4 | Goswami et al., MOMENT, arXiv 2402.03885 | ICML 2024 | TSFM with imputation head |
| C5 | Ansari et al., "Chronos-2: From Univariate to Universal Forecasting", arXiv 2510.15821 | tech report 2025 | Handles NaN via a mask feature. Group attention over channels: the natural vehicle for a shadow variable |
| C6 | Le Naour et al., TS-ICL, arXiv 2606.05878 | preprint 2026 | In-context TSFM for imputation + forecasting |
| C7 | Adler et al., "Beyond Accuracy: Are TSFMs Well-Calibrated?", arXiv 2510.16060 | ICLR 2026 | Calibration only on clean data |
| C8 | Simeone, ERCOT TSFM benchmark, arXiv 2602.10848 | preprint 2026 | Reports MASE during extreme load events |
| C9 | Porto Brasil, "Multiple Imputation Methods under Extreme Values", arXiv 2602.04751 | preprint 2026 | MCAR + separate outlier contamination |
| C10 | Coles, *An Introduction to Statistical Modeling of Extreme Values* | Springer 2001 | GEV/GPD reference |

Could not read: the Scientific Reports 2026 ICU imputation benchmark (s41598-026-39035-z). The page
redirected to a login. Get the PDF yourself.

---

## 2. Paper by paper: what they did, their stated limits, the gap they leave

**A1 Toye et al. (CHIL 2025).**
- NMAR is simulated by thresholds on the target. Loop: "CGM values below 70 mg/dL or above 150 mg/dL".
  All of Us: "HR thresholds below 60 bpm or above 100 bpm" **[read]**.
- Metrics: RMSE, bias, EmpSE.
- Stated limits **[read]**:
  - "we used the most pervasive metric for evaluation (RMSE)".
  - "we used default parameters for the deep learning methods".
  - "future work is needed to understand how these imputed values may impact the results of downstream
    tasks".
  - "the ranking of methods varies for other types of time series".
- Gap left: no TSFMs, no tail metric, no downstream forecasting. Linear interpolation won everywhere,
  which says more about smooth CGM/HR signals and untuned deep models than about the methods.

**A2 Sunesh et al. (2026).**
- EKF+RTS linear dynamical system with a Bernoulli-logistic missingness channel on the latent state.
  Real Seattle blackouts plus controlled state-dependent blackouts on METR-LA.
- Pooled RMSE gain is 4.264 → 4.177 mph. Detector-cluster bootstrap CI [−0.182, −0.002] **[read]**.
- Stated limits **[read]**:
  - "Seattle provides real blackouts but no ground-truth causal missingness mechanism".
  - "the LDS is linear-Gaussian and the missingness channel is logistic".
  - "the current model does not incorporate incidents, weather, maintenance records, or detector-health
    covariates".
- Gap left: no TSFMs, only 9 neural baselines. Missingness depends on congestion state, not on
  extremes. The effect size is tiny.

**A3 Simpson & Northrop (2026).**
- GEV likelihood adjusted for the proportion missing per block.
- Stated limits **[read]**:
  - "the underlying data are independent and identically distributed and that the missingness is
    non-informative".
  - "It is easy to imagine situations where the most extreme events are the ones that are the hardest
    to reliably record, e.g., river flow gauges being damaged by fast-running water".
  - "A more interesting question comes from studying the inter-exceedance times under temporal
    dependence".
- Gap left: informative missingness, temporal dependence, any learned model.

**A4 McVittie & Murphy (2025).**
- Scenario III: "a known number of the higher order statistics of that block are missing", with
  "approximately 25% of the largest observations are missing" **[read]**. Hard- and soft-censored GEV
  likelihoods.
- Gap left: univariate and parametric, no neighbouring stations, no temporal model, no ML comparison.

**A5 Le Naour et al. (TMLR 2026).**
- 33 datasets, about 1.3M windows. Random 50/70% pointwise masking plus 2–4 day blocks.
- Stated limit **[summary]**: TabPFN-TS "inference times remain a significant limitation".
- Gap left: no value-dependent missingness, no tail metric.

**A6 Huang et al. (wildfire PM2.5, 2026).**
- Zero-shot TimesFM, Chronos-2, Moirai-2, Time-MoE, plus LoRA-tuned Chronos-2 and Time-MoE.
  Exceedance F1 at AQI thresholds.
- Gaps handled by cutting: "we deliberately avoided interpolation" **[read via fetch]**. Series are
  split at gaps over 2 hours, and windows never span a gap.
- Stated limits **[summary]**: "All models here receive only the univariate PM2.5 channel";
  "Our evaluation treats each station independently".
- Gap left: see [FLAG] 5 below. The evaluation excludes exactly the windows where monitors failed.

**B5 not-MIWAE (ICLR 2021).**
- UCI: "when the feature value is higher than the feature mean it is set to missing". SVHN: logistic
  self-masking with W=−50, b=0.75 **[read via fetch]**.
- RMSE and log-likelihood. No identifiability guarantee stated.

**B6 GINA (NeurIPS 2021).**
- Self-masking at zero on synthetic data. Yahoo! R3 (real MNAR train, MCAR test).
- Stated limit **[summary]**: "The main limitation of our proposed practical algorithm is the need for
  auxiliary variables". That limitation is your opening: a neighbouring sensor *is* the auxiliary
  variable.

**B7 Cai et al. DMM (IJCAI 2025).**
- Synthetic MAR/MNAR masks on ETT, Exchange, Weather at ratios 0.2/0.4/0.6. 3 seeds.
- Claim **[read]**: "model selection can be effectively used when the missing data mechanism is
  unknown". See [FLAG] 4.
- Limitations are in their appendices E and G, which I did not read.

**B8 PRDIM (2026).**
- Logistic self-masking "adapted from not-MIWAE", W=5, b=0.8 for time series. RMSE/MAE/MRE.
- No formal identifiability conditions. Stated limit **[summary]**: "additional inference cost due to
  gradient-based pattern guidance".

**C1 TSI-Bench (2024).**
- Point / subsequence / block masks via PyGrinder. The authors say they "deviate from the traditional
  categories" of Rubin mechanisms **[read via fetch]**. MAE/MSE/MRE.
- Gap left: no value dependence at all. This benchmark is what the deep imputation literature tunes on.

**C4 MOMENT (ICML 2024).** Imputation evaluated by "Randomly mask contiguous sub-sequences of length 8",
masking ratios 12.5–50% **[read via fetch]**. MSE/MAE.

**C5 Chronos-2 (2025).** "Any missing values in V are excluded when computing μd and σd". Missing
values are replaced with zeros after building a mask feature **[read via fetch]**. No missingness
robustness evaluation found.

**C7 Adler et al. (ICLR 2026).** Stated limits **[summary]**: "only considered TSFMs for zero-shot
univariate time series"; open question "how distribution shift and non-stationarity may affect the
calibration".

---

## 3. What they commonly get wrong

**[FLAG] 1. Random masking passed off as "robustness to missing data."**
- Evidence: MOMENT, Le Naour et al., TS-ICL, the ERCOT benchmark and TSI-Bench all mask independently
  of the value.
- Consequence: Toye et al. show that MCAR accuracy does not predict MAR/NMAR accuracy, so none of
  these robustness claims transfer to sensors that fail during extremes.
- Fix for your paper: generate outages as a function of the value (or latent state), concentrated in
  the upper tail. Report the same models under MCAR at the *same missing rate* as a matched control.

**[FLAG] 2. Average-error metrics on a tail problem.**
- Evidence: every MNAR paper here (not-MIWAE, GINA, PRDIM, DMM, Toye) reports RMSE/MAE/MSE. None of
  the 18 reports quantile loss at 0.99, peak-magnitude error inside the outage, or return-level bias.
  Only the EVT papers report tail quantities (GEV parameters, return levels), and they use no ML.
- Consequence: a method that flattens every peak can win on RMSE.
- Fix: report peak error inside outage windows, pinball loss at q ∈ {0.95, 0.99}, exceedance
  F1 / recall at fixed thresholds, and the bias of the 100-event return level.

**[FLAG] 3. Circular evaluation: test masks drawn from the model's own missingness family.**
- Evidence: not-MIWAE assumes a logistic self-masking model and tests on logistic self-masking. PRDIM's
  masks are "adapted from not-MIWAE". DMM's advantage is shown when "a correct missing mechanism is
  used".
- Consequence: the reported gain partly measures "the mask model matches the generator", not
  robustness.
- Fix: test under several mechanism families the model does not assume (threshold, logistic, quantile,
  latent-state, real outages), and report the mismatched cells.

**[FLAG] 4. MNAR "handled" without an identification argument.**
- Evidence: PRDIM and not-MIWAE state no identifiability conditions. DMM claims model selection can pick
  the mechanism when it is unknown. Molenberghs et al. (2008) show every MNAR model has an MAR
  counterpart with identical observed-data fit, so observed data alone cannot pick the mechanism.
- Consequence: any claim of "learning the MNAR mechanism" from the series alone will be attacked by a
  statistics reviewer, and they will be right.
- Fix: an auxiliary or shadow variable (GINA's stated need; Miao & Tchetgen Tchetgen 2016). In sensor
  networks that is a neighbouring station or a covariate that is correlated with the value but not with
  the failure. State the assumption explicitly and test sensitivity to it.

**[FLAG] 5. Evaluations that silently drop the outage windows.**
- Evidence: Huang et al. split series at gaps and never evaluate across them. The ERCOT benchmark and
  Chronos-2 never inject structured gaps.
- Consequence: if monitors fail at peak smoke, the reported exceedance F1 is computed on a sample with
  the worst extremes removed. That is selection bias in the benchmark itself, and it inflates TSFM
  tail performance.
- Fix: make the outage windows the evaluation target. Use proxy truth from a co-located or neighbouring
  instrument where one exists.

**[FLAG] 6. Fully observed benchmark datasets with synthetic masks, some of them in TSFM pretraining.**
- Evidence: DMM uses ETT, Exchange, Weather. MOMENT uses ETT, Electricity, Weather. not-MIWAE uses UCI
  and SVHN.
- Consequence: no real outages, and for TSFMs a leakage risk (Meyer et al. 2025, via Hyndman: only 6%
  of 401 datasets were never seen by any of 22 TSFMs).
- Fix: at least one dataset with real outages during extremes, and a leakage table listing which
  datasets are in each TSFM's pretraining corpus.

**[FLAG] 7. Imputation scored in isolation.**
- Evidence: Toye et al. say so themselves.
- Consequence: nobody knows whether a TSFM forecast from a context with tail-informative gaps is biased
  downwards.
- Fix: score both imputation (inside the gap) and the forecast made from the gappy context.

**[FLAG] 8. Weak baselines and thin statistics.**
- Evidence: Toye uses default hyperparameters for deep models. Linear interpolation is missing from
  many deep-imputation comparisons. DMM uses 3 seeds. Sunesh's gain is 2% with a CI that nearly touches
  zero.
- Fix: include linear interpolation, LOCF, `evmiss` and censored-GEV baselines. Use ≥5 seeds and a
  station-cluster bootstrap for CIs.

**9. The two communities don't read each other.** EVT papers (Simpson, McVittie) assume i.i.d. data,
univariate series and no learned models. ML papers ignore EVT entirely. The paper that bridges them,
with a GPD tail inside a TSFM-based imputer/forecaster plus a shadow-variable identification result,
is the one nobody has written.

---

## 4. Gaps worth a paper (ranked)

1. **Audit (cheapest; ICML needs it paired with 2 or 3).** Chronos-2, TimesFM 2.5, Moirai 2, TiRex,
   Toto, MOMENT, TabPFN-TS / TS-ICL under value-dependent, tail-concentrated outages versus MCAR at the
   same rate, scored on tail metrics. Kaggle-feasible: inference only.
2. **Theory.**
   - Exceedances Y > u ~ GPD(σ, ξ), with observation probability decaying as y^(−c), have an observed
     tail index ξ/(1+cξ), so the observed tail is lighter.
   - (ξ, c) are not identifiable from the series alone (consistent with Molenberghs et al.).
   - They are identifiable with a shadow variable (neighbouring channel).
   - Derive this yourself and check it before relying on it.
3. **Method.** Selection-aware fine-tuning of a channel-mixing TSFM (Chronos-2 group attention), with
   neighbouring stations as shadow variables and a GPD tail head trained on the selection likelihood.
   LoRA on models up to ~200M parameters fits a 16 GB T4.
4. **Data.** One real outage dataset with proxy truth: tide gauges with backup sensors, stream gauges
   with high-water-mark peak estimates, or co-located air monitors. Whether such data are available is
   unverified. Check NOAA CO-OPS and USGS documentation first.

---

## 5. TSFM interpretability groups (for the alternative direction)

| Group | Paper | Venue |
|---|---|---|
| Anthony Bao, Venkata Hasith Vattikuti, Jeff Lai, William Gilpin | "Universal Redundancies in Time Series Foundation Models" | ICML 2026 (spotlight) |
| Khalid Oublal, Quentin Bouniot, Qi Gan, Stéphan Clémençon, Zeynep Akata | "TimeSAE: Causal Sparse Decoding for Faithful Explanations of Black-Box Time Series Models" | ICML 2026 |
| Anurag Mishra | "Dissecting Chronos: Sparse Autoencoders Reveal Causal Feature Hierarchies in TSFMs", arXiv 2603.10071 | preprint 2026 |
| Baoxi Liu, Yi Xie | "TSAE: Structured Sparse Autoencoders for Interpreting Time-Series Forecasting Models", arXiv 2610.04925 | preprint 2026 |
| Alper Yildirim | "Superposition Is Not Necessary", arXiv 2605.05151 | preprint 2026 |
| Muhan Yeo, Bong Gyun Kang, HyunGi Kim, Sungroh Yoon | "Temporal Island Sparse Autoencoders for Interpreting Clinical Time-Series Models", arXiv 2611.03420 | preprint 2026 |
| Michał Wiliński, Mononito Goswami, Willa Potosnak, Nina Żukowska, Artur Dubrawski | "Exploring Representations and Interventions in TSFMs" | ICML 2025 |
| Michael Widener, Kausik Lakkaraju, John Aydin, Biplav Srivastava | "On Identifying Why and When FMs Perform Well on TS Forecasting..." | AAAI Symposium 2025 |
| GitHub user DanKush5 | TSFM-Lens toolkit (SAEs across 7 TSFMs) | code only, author identity unknown |

Six of these groups published in 2026, two of them at ICML 2026.
