# When Missingness Is Information — time-series foundation models under MNAR

> **This is the single living document for the project.** Every decision, design choice, experiment
> and result goes here. Older notes are frozen in `research/archive/` and are never edited.
> Humans and coding agents (Claude, Codex, Gemini) read this file first. See §0 for the rules.

| Field | Value |
|---|---|
| Project codename | `mnarfm` (was `blindpeak` until 2026-12-03, when the scope widened from peaks to all MNAR; §19) |
| Paper title (working) | *When Missingness Is Information: Diagnosing and Correcting MNAR in Time-Series Foundation Models* |
| Alternative title | *The Missingness Blind Spot of Time-Series Foundation Models* |
| Proposed method | **TILT**: a training-free selection tilt of any frozen TSFM's predictive distribution (§6) |
| Target venue | ICML 2027 main track. Full paper due **2027-01-22 AoE**; abstract around **2027-01-14** (verify on icml.cc) |
| Code repository | https://github.com/pushkar1887/icml_1 (currently **public**, see Q4) |
| Current stage | **S0 Setup**. Nothing has been run yet |
| Last updated | 2026-12-03 |
| Next action | Pushkar: add the six Kaggle credentials as GitHub Actions secrets (names in §12.5) and decide Q4. Agent: build S0 (CI, data jobs on GitHub Actions, Kaggle launcher) |
| Background reports | `research/reports/TSFM outage study datasets and models.md` (models, D1–D3, Kaggle limits; checked 2026-12-03). Paper PDFs: `papers/` (local only, see §13) |
| Owner | Pushkar (decisions); agents (code and runs) |

---

## Contents

0. [Rules for humans and agents](#0-rules-for-humans-and-agents)
1. [Problem statement](#1-problem-statement)
2. [Research questions, hypotheses, kill rule](#2-research-questions-hypotheses-kill-rule)
3. [Contributions](#3-contributions)
4. [Evidence, gaps, and what we take from each paper](#4-evidence-gaps-and-what-we-take-from-each-paper)
5. [Setting, mechanism taxonomy, theory](#5-setting-mechanism-taxonomy-theory)
6. [Method: TILT](#6-method-tilt)
7. [Evaluation protocol](#7-evaluation-protocol)
8. [Models and baselines](#8-models-and-baselines)
9. [Datasets, splits, real-MNAR evidence, leakage](#9-datasets)
10. [Pipeline flow (GitHub Actions + Kaggle)](#10-pipeline-flow)
11. [Experiments in stages](#11-experiments-in-stages)
12. [Compute, storage, where to run](#12-compute-storage-where-to-run)
13. [Repository layout and naming](#13-repository-layout-and-naming)
14. [Timeline to the deadline](#14-timeline)
15. [Risks and mitigations](#15-risks-and-mitigations)
16. [Scope boundaries](#16-scope-boundaries)
17. [Open decisions](#17-open-decisions)
18. [References](#18-references)
19. [Decision log](#19-decision-log)
20. [Run log](#20-run-log)

---

## 0. Rules for humans and agents

1. **One file.** `plan.md` is the source of truth. Do not create new planning `.md` files. Research
   background lives in `research/`, which is read-only except for new deep-research reports.
2. **Stable IDs.** Hypotheses `H1…`, contributions `C1…`, theory results `T1…`, stages `S0…`,
   mechanisms `M0…`, tasks `T-now`/`T-fc`/`T-sel`, datasets `D0…`, method variants `B0…`, risks `K1…`,
   decisions `Q1…`, runs `R001…`, Kaggle accounts `A1…A6`. Use these IDs in code comments, commit
   messages and the run log.
3. **Every run is logged.** After any run (GitHub Actions, Kaggle or laptop), add an entry to §20 using
   the template. This includes failed and killed runs. A run that isn't logged didn't happen.
4. **Thresholds are frozen.** The numbers in §2 were fixed before any data were seen. Changing them
   needs a dated entry in §19 with the reason.
5. **No silent changes.** If code deviates from §5–§12, update the section and log it in §19.
6. **Truth labels.** Mark claims as **[verified]** (checked against a source or a run),
   **[to prove]** (theory not yet written), **[to verify]** (fact not yet checked) or
   **[provisional]** (a choice not yet confirmed).
7. **The laptop is not a data store.** No raw data and no model weights on the laptop. CPU jobs run on
   GitHub Actions, GPU jobs on Kaggle (§12). The project folder stays under 5 GB.
8. **Credentials** live only in GitHub Actions secrets and outside the repo. Never in code, notebooks,
   logs or this file. Kaggle accounts are A1–A6 here (= Pushkar's A–F). The username mapping is in
   `configs/kaggle_accounts.local.yaml`, which is git-ignored because the repo is public.
9. **Never** commit `data/`, model weights, paper PDFs (the repo is public) or credentials.

---

## 1. Problem statement

### Plain-language version

Foundation models for time series (Chronos-2, TimesFM, TiRex, Moirai and others) are used to fill in
and forecast sensor, clinical and financial data. Real data often go missing **because of the value
itself**:
- river gauges are destroyed at flood peaks;
- anemometers break in hurricanes;
- glucose sensors only report "LO" or "HI" outside their range;
- wind turbines shut down in storms;
- doctors order tests when a patient looks sick;
- markets halt in crashes.

This is called *missing not at random* (MNAR). The models treat a gap as "no information", which is
only correct when data are missing for reasons unrelated to the values (MCAR/MAR). Every published
robustness test of these models deletes data at random. So nobody knows how wrong they are under MNAR,
why, or how to fix them without retraining.

We measure this across 8 domains, explain it with theory, and fix it. The key idea: a foundation model
has learned what *complete* series look like. Comparing what it expects with what was actually
recorded shows which values tend to go missing. **The pretrained model itself supplies the extra
information that MNAR normally lacks.** Extremes are the most damaging case and get their own
analysis, but the scope is MNAR in general.

### Abstract-length version

Time-series foundation models (TSFMs) are used zero-shot to impute and forecast data in which values
often go missing because of what they are: sensors fail at floods and storms, instruments censor
out-of-range readings, clinicians measure when values look abnormal. This is missing-not-at-random
(MNAR) missingness. Published TSFM robustness tests mask values independently of their size, so the
behaviour of TSFMs under MNAR is unknown.

We make four contributions.
- **(i)** A benchmark of 11 temporal missingness mechanisms with identification status labelled,
  12 datasets from 8 domains (7 with recorded real-world MNAR), 6 TSFMs and specialised MNAR methods.
  It uses a matched-target design that separates the effect of the mechanism from the missing rate.
- **(ii)** Theory explaining the failures:
  - any predictor that treats gaps as uninformative has an irreducible bias
    `−Cov(y, π(y,h) | h) / P(r=0 | h)`;
  - value-dependent gaps also corrupt the context statistics that TSFMs normalise by;
  - they lighten the recorded tail beyond what fixed quantile grids can represent.
- **(iii)** Identification: a frozen TSFM's predictive distribution, used as the full-data prior,
  identifies the missingness mechanism without auxiliary variables. The error of the resulting
  correction grows only linearly with the TSFM's own error, amplified by the inverse missing rate.
  Partial trust in the prior gives sharp bounds instead.
- **(iv)** TILT is a training-free correction that tilts any TSFM's predictive distribution by an
  estimated selection function and propagates the result to forecasts. It recovers most of the
  MNAR–MCAR gap, and theory says in advance where it should fail.

---

## 2. Research questions, hypotheses, kill rule

**Main question.** When values go missing because of what they are, how and why do TSFMs fail, and
when can a frozen TSFM be corrected without retraining?

| ID | Question |
|---|---|
| RQ1 (measure) | At matched missing rates and targets, does MNAR context hurt TSFM forecasts more than MCAR context, and are TSFM imputations of MNAR gaps biased? |
| RQ2 (explain) | Which failure modes cause it: selection bias (T1), normalisation contamination (T2), tail and quantile-grid truncation (T3)? |
| RQ3 (identify) | When can a frozen TSFM's prior, a lag, an external shadow or a known threshold identify the mechanism, and when is nothing enough (T4–T7)? |
| RQ4 (correct) | Does TILT recover the gap without retraining, across mechanisms and domains? |
| RQ5 (robustness) | How does the correction degrade when the mechanism family or the TSFM prior is wrong (T5, T6)? |
| RQ6 (downstream) | Does MNAR bias in the context propagate into forecasts after the gap, and does correcting the context fix them? |

**Hypotheses.** These thresholds are frozen (rule 4). They replace the peak-only H1–H5 of the earlier
plan, which were never tested (§19, 2026-12-03).

| ID | Hypothesis | Confirmed if | Tested in |
|---|---|---|---|
| H1 | MNAR context hurts forecasts beyond the missing rate | For ≥ 4 of the 6 core TSFMs (§8.1) on ≥ 8 of 12 real datasets, WQL on the same forecast targets is higher under M2a-up than under M0 at ρ = 30% (matched per window); paired entity-cluster bootstrap 95% CI excludes 0 | S2, S3 |
| H2 | TSFM imputations of MNAR gaps are biased in the direction theory predicts | Under M2a-up, mean signed error on masked points is < 0 for ≥ 5 of 6 TSFMs on ≥ 8 of 12 datasets (CI excludes 0). Across all configs, the measured bias regressed on the T1-predicted bias has slope in [0.7, 1.3] and R² ≥ 0.5 | S1, S3 |
| H3 | Average metrics hide the damage in the tail | On D1–D5, the relative increase in MAE (all points) is < half the relative increase in 0.9 pinball loss on extreme windows | S3 |
| H4 | Normalisation contamination is a real TSFM-specific cause | For the scale-normalising TSFMs, replacing the context scale by the full-data scale (oracle intervention) removes ≥ 30% of the M2a-up − M0 WQL gap on ≥ 6 of 12 datasets | S3 |
| H5 | Identification theory predicts which correction works | TILT with the TSFM prior (B2) removes ≥ 50% of the gap under M1, M2a, M2b but < 25% under M3 (latent). The lag-shadow route (B2-lag) removes ≥ 50% under M2a but < 25% under M2c | S4 |
| H6 | TILT recovers the gap without retraining | For Chronos-2 and ≥ 2 other TSFMs, TILT (B2) removes ≥ 50% of the M2a-up − M0 WQL gap (T-fc) and ≥ 50% of the absolute imputation bias (T-now) on ≥ 8 of 12 datasets, while changing WQL under M0 by < 2% | S4 |
| H7 | The stability bound describes real behaviour | Across configs, the sign of (TILT gain over B0) is predicted by the T5 criterion in ≥ 75% of cases | S4, S6 |
| E1 | Exploratory | Model rankings under M0 vs MNAR (Kendall τ) | S3 |
| E2 | Exploratory | Does TimesFM 2.5's input interpolation hurt more than mask-aware models under MNAR? | S3 |
| E3 | Exploratory | TILT vs specialised MNAR imputers trained per dataset (not-MIWAE, PRDIM, DMM) on the PRDIM-protocol track | S6 |
| E4 | Exploratory | Do the real-MNAR cases (D1–D7) show the same direction as the semi-synthetic results? | S5 |

**Kill rule (checked in S2).** If H1 fails in the probe (CI includes 0 for most model–dataset pairs at
ρ = 30%) **and** the T-now bias is negligible (< 5% of the series' IQR), MNAR does not matter for TSFMs
in practice, and theory alone is not an ICML paper. Stop and switch to the backup project
(`research/archive/backup-revisions/revision-aware-online-conformal-design.md`).

If H1 fails but H2 holds, the paper continues as an imputation + correction paper. T-fc becomes
secondary.

---

## 3. Contributions

Decided 2026-12-03 (Q1): **all three pillars.**

| ID | Contribution | What exactly | Why reviewers care |
|---|---|---|---|
| C1 | Benchmark + audit | 11 temporal mechanisms (§5.2) with identification status; 12 datasets from 8 domains with 7 real-MNAR cases (§9); matched-target forecasting + calibration-based imputation metrics; 6 TSFMs, 3 imputation FMs, specialised MNAR methods; leakage table; released code and masks | First MNAR evidence for TSFMs; fixes evaluation flaws in prior work (§4.3) |
| C2 | Theory | T1 blind-spot bias; T2 normalisation contamination; T3 tail lightening and grid truncation; **T4 identification by a pretrained prior; T5 stability bound; T6 sharp partial identification under bounded prior trust**; T7 lag/shadow routes and an over-identification test | Turns "models fail" into "why, and exactly when a fix is possible" |
| C3 | Method: TILT | Training-free selection tilt of any frozen TSFM + tail completion + multiple-imputation propagation to forecasts; shadow and LoRA variants as extensions | A practical fix whose success and failure cases the theory predicts |

C1 alone would be a datasets-track paper. C1 + C2 is the minimum for the ICML main track; C1 + C2 + C3
is the target.

---

## 4. Evidence, gaps, and what we take from each paper

### 4.1 Evidence matrix

28 papers, each coded on six properties. ✓ = yes, ◐ = partial, ✗ = no. PDFs are in `papers/` (local);
identifiers in §18.

**No paper is ✓ on both "value-dependent" and "zero-shot TSFM tested".** That empty cell is the
paper. ImputeLLM is the nearest miss: a fine-tuned GPT-2 imputer for HVAC tested under MNAR, with no
identification and no TSFM.

| Paper | How gaps are made | Value-dependent | Zero-shot TSFM tested | Identification theory | Multi-domain | Real MNAR |
|---|---|:-:|:-:|:-:|:-:|:-:|
| **TSFM and foundation-model imputation papers** | | | | | | |
| MOMENT, ICML 2024 | random length-8 blocks | ✗ | ✓ | ✗ | ✓ | ✗ |
| Chronos-2 report 2025 / extended 2026 | none (mask meta-feature only) | ✗ | ✓ | ✗ | ✓ | ✗ |
| Le Naour et al. (MoTM), TMLR 2026 | 50/70% points, 2–4 one-day blocks | ✗ | ✓ | ✗ | ✓ (33 sets) | ✗ |
| TS-ICL, 2026 (NeurIPS 2026 per Pushkar's notes, venue [to verify]) | same as MoTM | ✗ | ✓ | ✗ | ✓ | ✗ |
| SensorFault-Bench, NeurIPS 2026 E&D [verified] | 8 faults; "MissingData" = shared gaps, value-independent | ✗ | ✓ (Chronos-2) | ✗ | ◐ (4 sets) | ✗ |
| Varverakis et al., Future Internet 2026 | random points/blocks on SKAB | ✗ | ✓ | ✗ | ✗ | ✗ |
| TimeDiT, 2024 (ICLR 2025 submission) | random; physics guidance at inference | ✗ | ✓ | ✗ | ◐ | ✗ |
| Huang et al. (PM2.5), 2026 | gaps cut out | ✗ | ✓ | ✗ | ✗ | ✗ |
| Simeone (ERCOT); BITS; Adler et al. 2026 | random / native / none | ✗ | ✓ | ✗ | ✗ | ◐ |
| ImputeLLM, Applied Energy 2026 [verified exists] | MCAR/MAR/MNAR, HVAC | ✓ | ✗ (fine-tuned GPT-2) | ✗ | ◐ | ✗ |
| TabImpute, 2025–26 | 11 patterns incl. 9 MNAR, tabular | ✓ | ✗ (tabular FM) | ✗ | ✓ (42 sets) | ✗ |
| **Deep MNAR methods** | | | | | | |
| not-MIWAE, ICLR 2021 | self-masking (logistic) | ✓ | ✗ | ✗ | ✓ | ✗ |
| GINA, NeurIPS 2021 | self-masking | ✓ | ✗ | ✓ | ◐ | ✓ (Yahoo R3) |
| PRDIM, 2026 | logistic self-masking; EM + pattern recogniser | ✓ | ✗ | ✗ | ✓ (10 sets, 3 modalities) | ✗ |
| Cai et al. (DMM), IJCAI 2025 | synthetic MAR/MNAR, latent causes | ✓ | ✗ | ✓ | ◐ | ✗ |
| LIFTS, 2026 | latent-driven informative observation | ✓ | ✗ | ✓ | ✗ | ◐ (PhysioNet 2019) |
| Sunesh et al. (Information Blackouts), 2026 | latent-state blackouts | ✓ | ✗ | ✗ | ✗ | ✓ (traffic) |
| Islam et al., AAAI 2025 (partial blackout) | random feature blackouts | ✗ | ✗ | ✗ | ◐ | ✗ |
| Toye et al., CHIL 2025 | thresholds at both tails | ✓ | ✗ | ✗ | ✗ | ✗ |
| **Statistical identification papers** | | | | | | |
| Miao et al. (shadow variables), 2015/2016 | theory | ✓ | ✗ | ✓ | — | — |
| Mohan & Pearl, JASA 2021 | theory (m-graphs) | ✓ | ✗ | ✓ | — | — |
| Nabi et al., ICML 2020 | theory (full-law identification) | ✓ | ✗ | ✓ | — | — |
| Sportisse et al. 2020 (PPCA, low-rank) | self-masking + low rank | ✓ | ✗ | ✓ | ◐ | ✗ |
| Le Morvan et al. (NeuMiss), NeurIPS 2020 | Gaussian self-masking | ✓ | ✗ | ✓ | ✗ | ✗ |
| Chen et al., 2026 (AI measurements as weak shadows) | cross-sectional | ✓ | ✗ (AI predictions as shadows) | ✓ (partial ID) | ✗ | ✓ |
| **Extreme-value papers** | | | | | | |
| Simpson & Northrop 2026; McVittie & Murphy 2025 | non-informative / maxima removed | ◐ | ✗ | ✗ | ✗ | ◐ |

Unverified items from Pushkar's ChatGPT notes: COIN (ICLR 2027 submission, imputation + TSFMs in
finance) and "The Future of Power Forecasting" (Sci. Rep. 2026). Neither was found in arXiv or OpenAlex
on 2026-12-03. **Check both in week 1 (S0)**; if COIN exists and tests MNAR, it is the closest
competitor.

### 4.2 The gaps

| ID | Gap | Evidence | Our answer |
|---|---|---|---|
| G1 | No zero-shot TSFM has been tested under value-dependent or state-dependent missingness | Every TSFM paper above masks independently of value. SensorFault-Bench's MissingData uses shared, value-independent gaps with forward filling. Varverakis et al. and Shabanpour et al. state value-conditional failures are untested | C1 |
| G2 | No account of *why* TSFMs fail under MNAR | MNAR papers report RMSE/MAE only. No paper separates selection bias, normalisation contamination and quantile-grid truncation | C2 (T1–T3) |
| G3 | MNAR methods either lack identification or need a model trained on the target data | not-MIWAE, PRDIM: no identification. GINA, DMM, LIFTS: identification, but each trains a dataset-specific generative model. Nabi et al. prove self-masking is not identified from the missing-data graph alone | C2 (T4–T6): the pretrained prior is the extra information |
| G4 | No training-free MNAR correction for frozen foundation models | TimeDiT's inference-time guidance is for physics constraints, not selection. TabImpute pretrains on mechanisms (MCAR-pretrained works best). COIN (unverified) selects between imputers | C3 (TILT) |
| G5 | Evaluation flaws (§4.3) make MNAR effects invisible | RMSE-only scoring; mechanisms confounded with targets; outage windows dropped (Huang et al.) | C1 protocol |
| G6 | Real MNAR is rarely tested, and never across domains | Sunesh: traffic only. GINA: recommendation only. LIFTS: ICU only. Most papers have none | 7 real-MNAR datasets (D1–D7) |

### 4.3 Common errors in prior work, and what we do instead

| # | Error | Who | Our countermeasure |
|---|---|---|---|
| E1 | "Robust to missing data" means random masking | MOMENT, MoTM, TS-ICL, SensorFault-Bench, Varverakis | 11 mechanisms vs matched-rate M0 |
| E2 | Average-error metrics only | All MNAR papers; TabImpute ranks by RMSE | Signed bias, PIT calibration, tail metrics, alongside MAE/RMSE |
| E3 | Circular evaluation: test masks come from the method's own selection family | not-MIWAE, PRDIM | Every method is tested on mechanisms it does not assume; a mismatch matrix is reported |
| E4 | MNAR claimed without identification | not-MIWAE, PRDIM | Every mechanism is labelled with what identifies it (§5.2); T4–T7 |
| E5 | Outage windows dropped from scoring | Huang et al. | Gaps are the evaluation target (T-now) |
| E6 | Benchmarks possibly in TSFM pretraining | DMM, MOMENT, MoTM | Leakage table; real-MNAR sets (D1–D7) not in any itemised corpus; post-release period |
| E7 | Imputation scored in isolation | Toye (self-admitted) | Both T-now and T-fc (after-gap forecasting) |
| E8 | Few seeds, weak baselines | DMM (3 seeds), Toye | 3–5 mask seeds, entity-cluster bootstrap, trained mask-aware baselines (GRU-D) |
| E9 | MNAR-vs-MCAR comparison confounded by target difficulty | Any naive audit | Matched-target design for T-fc; calibration-based comparison for T-now (§7.1) |
| E10 | Known-threshold censoring treated as unsolvable | Easy to overclaim | M1 labelled "identified by threshold"; claims restricted accordingly |
| E11 | Duplicate sources counted as independent datasets | Common (ETTh1/ETTm1; Weather/Jena) | Counted once (§9.5) |

### 4.4 Which paper we use for what

| Paper | Role | Used in |
|---|---|---|
| Rubin 1976; Little & Rubin | MCAR/MAR/MNAR definitions | §5.1 |
| Mohan & Pearl 2021; Nabi et al. 2020 | Graph criteria; self-masking is not identified from the graph alone | §5.2 identification column; T4 motivation |
| Miao et al. 2015/2016 | Shadow-variable identification, doubly robust estimators | T7, B2-shadow |
| Chen et al. 2026 (weak shadow) | Partial identification with AI predictions; Γ-sensitivity | T6 design; **closest conceptual neighbour, must cite and differentiate** |
| Sportisse et al. 2020 (×2) | Low-rank identification; SIR within EM | Multichannel pivot idea; TILT sampling step |
| NeuMiss (Le Morvan et al. 2020) | Closed-form Bayes predictor under Gaussian self-masking | D0 analytic oracle in S1 |
| not-MIWAE; GINA; PRDIM; DMM; LIFTS | Deep MNAR methods | Baselines (§8.3), related work |
| Sunesh et al. 2026 | Latent-state blackouts, real traffic blackouts | M3 design |
| TabImpute | 11-pattern mechanism taxonomy | §5.2 breadth |
| MoTM (TMLR 2026); TS-ICL | Zero-shot imputation protocol, 33-dataset benchmark | T-now protocol; imputation-FM baselines |
| SensorFault-Bench | TSFM fault robustness (value-independent) | Positioning; D5 (Penmanshiel) and D8 (ETTh1) overlap for comparability |
| Varverakis et al. 2026 | TSFMs on SKAB under random degradation | D12 protocol (L = 600, H = 60) |
| Chronos-2, TimesFM, TiRex, Moirai, Toto, t0 | Models under audit | §8 |
| TimeDiT | Inference-time guidance of a pretrained diffusion TSFM | Novelty positioning for TILT |
| Toye et al. CHIL 2025 | MCAR results don't transfer to MNAR; linear interpolation is strong | Motivation, LI baseline |
| Simpson & Northrop 2026; McVittie & Murphy 2025; Coles 2001 | EVT with missing data; GPD | T3, TILT-tail |
| Huang et al. 2026 | TSFMs on PM2.5 with outages removed | G5; D2 revisits their setting |
| Meyer et al. 2025 | Pretraining overlap table | §9.4 |

### 4.5 The maths in the MNAR papers, and how we use it

Read from the PDFs on 2026-12-03. The last column records what made each paper strong, so we copy the
pattern, not just the result.

| Paper | Key maths (as stated in the paper) | What we reuse | How they made the most of it |
|---|---|---|---|
| **Miao et al. (arXiv 1509.02556)** | *Assumption 1:* shadow `Z ⊥ R \| (X,Y)` and `Z` not independent of `Y` given `R=1, X`. *Odds-ratio factorisation:* `f(Y \| R=0,X,Z) = OR(X,Y) f(Y \| R=1,X,Z) / E{OR \| R=1,X,Z}`. *Integral equation:* `E{OR~(X,Y) \| R=1,X,Z} = f(Z \| R=0,X)/f(Z \| R=1,X)`. *Condition 1* (completeness) gives a unique solution (*Thm 1*). *Thm 2*: doubly robust estimation; *Thm 3*: efficient influence function | T7c and B2-shadow: moment conditions `E[(r/π_φ − 1) g(z,h)] = 0`; a doubly robust estimate of `E[y \| r=0]` | A full chain: identification, then estimation, then efficiency. **We copy the chain:** T4 (identification), TILT (estimator), T5 (error bound) |
| **Mohan & Pearl (JASA 2021)** | m-graphs; recoverability criteria; a self-masking edge `X → R_X` blocks nonparametric recovery | Draw the m-graph of each mechanism in §5.2 and use it to justify each identification label | One graphical language covers every mechanism. We use it for the taxonomy figure |
| **Nabi et al. (ICML 2020)** | *Thm 1–2*: the full law is identified **iff** there is no self-censoring edge `X_i → R_i` and no colluder `X_j → R_i ← R_j` (sound and complete). Odds-ratio parameterisation of `p(R \| X)` | Our self-masking mechanisms violate "no self-censoring", which proves extra information is *necessary*. The cross-channel mechanism M4 is a colluder structure | An iff (sound + complete) result. **We aim for an iff in T6:** point identification iff Γ = 1 within the class |
| **not-MIWAE (ICLR 2021)** | Joint model `p(x)p(s \| x)` with logistic self-masking `p(s_j=1 \| x_j) = σ(−W_j(x_j − b_j))`. Importance-weighted bound `log p(x_o,s) ≥ E[log (1/K) Σ_k p(x_o \| z_k) p(s \| x_o, x_m,k) p(z_k)/q(z_k, x_m,k \| x_o)]` | TILT's observed-data likelihood has the same form, with the frozen TSFM in place of the trained decoder. Monte Carlo integral over the TSFM's predictive | A drop-in recipe (any deep latent variable model + a missing model), shown with simple 2-D pictures plus wrong-mechanism experiments. We copy the drop-in framing ("any TSFM") |
| **GINA (NeurIPS 2021)** | *Prop 1*: ML solutions equal the truth under A1–A3 (identifiable generative model). *Prop 3*: identifiability under data–model mismatch. Built on iVAE identifiability (*Thm 1*) | The structure "observed-data ML has a unique solution", and a misspecification result next to the main result (our T5) | Theory, then a **real MNAR dataset with an unbiased test set** (Yahoo R3 has an MCAR test set). For us: D5 met-mast wind gives a real selection curve; D7 has known censoring thresholds |
| **Sportisse et al., PPCA-MNAR (2020)** | *Prop 1*: self-masked variables `P(M_m=1 \| Y) = F_m(φ0 + φ1 Y_m)` with MCAR pivots; *Lemma 2*: pivot regressions identify the mean and variance (*Props 4–5*) | Other channels as "pivots": in multichannel sensors the always-recorded channels act like shadows. Feeds TILT-shadow and the D4/D5 design | Closed-form estimators with consistency |
| **Sportisse et al., low-rank MNAR (2020)** | Joint model of `(Y, M)` with logistic self-masking; EM with sampling-importance-resampling (SIR) | The SIR step **is** TILT's tilt: reweight the TSFM's samples by `1 − π(y)` | Simple algorithm, honest simulations |
| **NeuMiss (NeurIPS 2020)** | *Prop 2.1*: Bayes predictor under MCAR/MAR is linear in observed values plus a mask-dependent shift. *Prop 2.2*: closed form under **Gaussian self-masking** `P(M_k=1 \| X_k) = K_k exp(−(X_k − μ̃_k)²/2σ̃_k²)` | Analytic oracle for D0 tests of T1 and TILT in the Gaussian case | Architecture derived from the theory (Neumann series). Theory drives design |
| **Chen et al. (arXiv 2602.16061)** | *Assumption 1*: weak shadow `F ⊥ R \| (Y,X)`, where F are AI-generated measurements. *Thm 1*: sharp identification region by a linear program; point ID iff a matrix has full column rank. *Assumption 2 / Thm 2*: Γ-bounded violation gives sharp bounds | T6 uses the same Γ-sensitivity idea, but our object is a **prior over the full series**, not a shadow measurement. Our targets are imputation and forecasting, not a population mean | Point identification shown as a special case of sharp partial identification. **We copy this framing for T4 + T6** |
| **PRDIM (arXiv 2605.25439)** | EM over `p(X)p(M \| X)`. A "pattern recogniser" (discriminator) approximates `p(M \| X)`; diffusion backbone ~164K parameters + 17K recogniser | A classifier-based estimate of `π` (our density-ratio variant of TILT step 1); the PRDIM-protocol track for direct comparison | Breadth: 10 datasets, 3 modalities, in/out-of-sample, ablation, efficiency, EM analysis, 5 runs |
| **DMM (IJCAI 2025)** | Latent-cause identification under MAR and MNAR (*Thm 1*: linear-independence conditions in the style of iVAE) | Mechanism-mismatch experiments (MAR model on MNAR data and the reverse); mixed mechanisms | Theory + mismatch matrix |
| **LIFTS (arXiv 2610.03916)** | Latent-driven informative observation; full-law identification for a structural subclass; PhysioNet 2019 | D6 uses the same data for comparability; M3/M5 design | Identification + a real clinical application |
| **TabImpute** | Patterns: MCAR, Col-MAR, Self-MNAR, Censoring, Block-MNAR, Latent-MNAR, NN-MNAR, Polarisation, Soft-Polarisation, Clustering, Two-Phase | Breadth of §5.2 (11 temporal mechanisms) | One benchmark with 42 datasets × 11 patterns; reports that the MCAR-pretrained model wins on 8/11 patterns |
| **MoTM / TS-ICL** | Zero-shot imputation; NMAE + CRPS; 33 datasets, ~1.3M windows | T-now metrics (NMAE, CRPS) for comparability | Scale and breadth |

**Design rules we take from these papers:**
1. Pair every identification result with an estimator and a failure case (Miao, Nabi, GINA, Chen).
2. Aim for iff / sharp statements (Nabi, Chen).
3. Put a misspecification result next to the main result (GINA Prop 3, Chen Thm 2).
4. Show breadth, but keep a clean controlled core (PRDIM, TabImpute, MoTM for breadth; NeuMiss/D0 for
   control).
5. Find at least one real MNAR case with a reference that is not itself selected (GINA's Yahoo R3).
6. Give a simple drop-in recipe (not-MIWAE): TILT must work on any TSFM in a few lines.

---

## 5. Setting, mechanism taxonomy, theory

### 5.1 Notation

| Symbol | Meaning |
|---|---|
| `y_t` | True value at time t (always exists); multichannel `y_t^j` |
| `r_t` | Record indicator: 1 = recorded, 0 = missing |
| `h_t` | History available before t (recorded values + mask) |
| `p(y_t \| h_t)` | Full-data conditional: the law of the next value had nothing been selected |
| `q(y_t \| h_t)` | A TSFM's predictive distribution (quantile grid, completed to a density, §6) |
| `π(y, h)` | Recording probability `P(r_t = 1 \| y_t = y, h_t = h)` |
| `ρ(h)` | `P(r_t = 1 \| h_t = h)`, the local recording rate |
| `z_t` | Shadow: an always-recorded auxiliary series (rainfall, tide prediction, pressure, other channels) |
| `Γ ≥ 1` | Prior-trust parameter: `p/q ∈ [1/Γ, Γ]` |

### 5.2 Mechanism taxonomy

All synthetic mechanisms are calibrated to the same missing rate ρ: main 10% and 30%; sweep 5% and 50%.
"Up" means high values go missing, "down" means low values go missing, "polar" means both tails go
missing.

| ID | Class | Mechanism | Definition (`r_t = 0` = missing) | Real-world example | What identifies it |
|---|---|---|---|---|---|
| M0 | Ignorable | MCAR points | `r_t ~ Bernoulli(1−ρ)` i.i.d. | packet loss | ignorable (control) |
| M0b | Ignorable | MCAR blocks | random contiguous blocks, matched rate | maintenance (current TSFM practice) | ignorable (control) |
| M0c | Ignorable | MAR-history | onset probability depends on the last *recorded* value | operator switches the sensor off after a recorded alarm | ignorable (tests that TSFMs handle MAR) |
| M1 | Censoring | Known-threshold censoring, up / down / two-sided | `r_t = 0` iff `y_t > U` (or `< L`); the bound is known | CGM "HI/LO", gauge range | the known threshold (censored likelihood) |
| M2a | Self-masking | Memoryless stochastic self-masking, up / down / polar | `P(r_t=0 \| y_t) = σ(a + b·ỹ_t)` (ỹ standardised; quadratic in ỹ for polar) | saturation, high-value dropout | TSFM prior (T4); lag shadow (T7a) |
| M2b | Self-masking | Triggered outage + repair time | onset hazard `σ(a + b·ỹ_t)` while recording; duration geometric/log-normal, independent of y | gauge destroyed at the flood peak; turbine storm shutdown | TSFM prior; pre-onset value (T7a) |
| M2c | Self-masking with memory | Stress accumulation | onset hazard depends on `y_t` **and** recent *true* values (exceedances in the last k steps) | damage after long high flow | TSFM prior (if the prior is right); external shadow; **not** the lag (T7b) |
| M3 | Latent | Latent-state blackout | onset depends on a hidden regime `s_t` correlated with y (as in Sunesh et al.) | traffic incidents, storms | not identified in general → Γ-bounds (T6) |
| M4 | Cross-channel | Colluder structure | `r_t^j` depends on `y_t^k` of another channel that can also be missing | anemometer fails in high wind while the gust channel also drops | not identified by the graph (Nabi Thm 1); TSFM prior / external shadow |
| M5 | Informative sampling | Observe-when-abnormal | `P(r_t=1)` increases with `\|y_t − normal\|` (the missing values are the *normal* ones) | clinical labs, inspections | TSFM prior; lag |
| M-real | Real | Recorded real-world gaps | D1–D7 (§9.3) | — | case by case |

**Primary mechanisms:** M2a-up for T-now; M2a-up and M2b for T-fc. These go in the headline figures;
the others go in the full table.

Masks are generated **once** and stored (§10). They are never regenerated inside model environments.

### 5.3 Theory results to prove (C2)

Status codes: `idea` → `sketch` → `written` → `checked numerically (S1)`. The main paper carries T1,
T4 + T5 (one theorem) and T6; the rest go in the appendix.

| ID | Statement (informal) | Status | Tool | Numerical check (S1) |
|---|---|---|---|---|
| T1 | **Blind-spot bias.** Any predictor that uses the full-data conditional for missing points (the best a "gap = no information" TSFM can do) has mean error `E[y \| r=0,h] − E[y \| h] = −Cov(y, π(y,h) \| h) / (1 − ρ(h))`. The PIT of missing points under the true `p(y \| h)` has density `(1 − π(F⁻¹(u), h))/(1 − ρ(h))` on [0, 1]. More pretraining cannot remove it | sketch (elementary) | Bayes' rule | Predicted vs measured bias and PIT histograms on D0 (H2) |
| T2 | **Normalisation contamination.** TSFMs scale the context by statistics of recorded values. Under M2a-up the recorded scale is `E[\|y\|π]/E[π] < E\|y\|`; for a scale-equivariant forecaster the forecast inherits the factor ŝ/s. First-order relative bias ≈ `Cov(\|y\|, π)/(E\|y\| · Eπ)` | sketch | Delta method | Oracle-scale intervention (H4) |
| T3 | **Tail lightening and grid truncation.** Under power-law selection the recorded tail index is `ξ/(1 + cξ)`; under logistic selection the recorded tail is light (Gumbel domain). A model whose top quantile is `τ_max` cannot put the posterior mass of missing points above `q_τmax`, and under M2a-up that mass is large | sketch (Pareto case exact) | Karamata; von Mises | Hill estimates; posterior mass above q0.9 |
| T4 | **A pretrained prior identifies the mechanism.** If `q(y \| h) = p(y \| h)` and positivity holds, then `π(y,h) = ρ(h) · p(y \| r=1,h) / q(y \| h)` and `p(y \| r=0,h) = [q(y \| h) − ρ(h) p(y \| r=1,h)]/(1 − ρ(h))`. So the full law is identified with no shadow and no parametric selection model. Parametric version: the observed-data likelihood (§6.2) with q plugged in identifies φ under an injectivity condition | written (nonparametric); parametric **[to prove]** | Bayes; Nabi's odds-ratio parameterisation | Recovery of π on D0 |
| T5 | **Stability.** If q ≠ p and no clipping is active, the TILT posterior satisfies `p̂(y \| r=0,h) − p(y \| r=0,h) = (q(y \| h) − p(y \| h))/(1 − ρ(h))`, so `TV(p̂₀, p₀) = TV(q, p)/(1 − ρ(h))`. **TILT beats the "gap = no information" predictor iff `TV(q,p)/(1−ρ) < TV(q, p₀)`.** Clipping (π̂ > 1) adds a term bounded by the clipped mass, and is itself a detectable symptom of prior misfit | written (unclipped); clipped **[to prove]** | Direct algebra | Inject controlled prior error on D0 (H7) |
| T6 | **Partial identification under bounded trust.** If `p/q ∈ [1/Γ, Γ]`, the sharp bounds on `E[y \| r=0,h]` (and on quantiles) are attained by a single-threshold tilt of q, computable in O(n log n). Γ = 1 recovers T4; Γ → ∞ gives Manski bounds. Target: point identification iff Γ = 1 within the class | idea | LP duality; marginal-sensitivity-model bounds (Dorn & Guo 2022, citation **[to verify]**); Chen et al. 2026 | Bound coverage on D0 |
| T7 | **Other routes and a test.** (a) Under M2a with Markov y, the lag `y_{t−1}` is a valid shadow (Miao et al. Assumption 1 + completeness). (b) Under M2c it is not: two (p, π) pairs give the same recorded law. (c) An external shadow z identifies π under M2a–M2c. (d) With both a TSFM prior and a shadow, the model is over-identified, which gives a Hansen-type test of the prior | idea / sketch | Miao et al. 2015; construction as in Molenberghs et al. 2008 | GMM recovery with lag vs shadow (H5) |
| T8 | **IPW-GPD consistency** for TILT-tail fitted on history exceedances with weights `1/π̂` | idea (stretch) | M-estimation with estimated nuisance | S4 |

**Why T4 + T5 matter.** Nabi et al. show that self-masking cannot be identified from the
missing-data graph alone; some outside information is needed. Classical answers are a shadow variable
(Miao), a parametric family (Heckman, not-MIWAE) or a low-rank structure (Sportisse). **We add a new
source: a foundation model pretrained on complete series.** The price is the assumption q ≈ p, so T5
measures exactly how much it costs when that assumption is wrong, and T6 says what remains if the
prior is only partly trusted.

**A subtlety to handle in the proofs and code.** The TSFM conditions on the *recorded* history, and
under MNAR the recorded history is itself selected. T4/T5 are stated for the full history. TILT handles
the gap by iterating (§6.2 step 3): impute the history, then re-condition. Whether 2–3 passes are
enough is checked numerically in S1. A convergence proof is a stretch goal.

---

## 6. Method: TILT

### 6.1 Idea in one paragraph

A frozen TSFM gives `q(y_t | h_t)`, its belief about the next value if nothing were hidden. Recorded
values are draws from `q` thinned by the unknown recording probability π. Comparing the two estimates π
(T4). Once π is known, the distribution of a *missing* value is the TSFM's belief tilted towards the
values that tend to go missing: `p̂(y | r=0, h) ∝ (1 − π̂(y,h)) · q(y | h)`. Forecasts after a gap
come from re-running the TSFM on contexts completed with draws from this tilted distribution. No
weights change. The extra cost is a small CPU fit plus K extra forward passes for forecasting.

### 6.2 Algorithm

| Step | What | Where | Cost |
|---|---|---|---|
| 0. Predictive density | Turn the TSFM quantile grid into a CDF (monotone spline). **TILT-tail:** complete the tails beyond the grid with a GPD fitted to the top and bottom quantiles, because most TSFMs stop at 0.9 (T3) | Kaggle (the TSFM pass) | One forward pass per target |
| 1. Selection fit | Maximise `ℓ(φ) = Σ_{r_t=1} log π_φ(y_t, h_t) + Σ_{r_t=0} log ∫ (1 − π_φ(y, h_t)) q(y \| h_t) dy` (256-point quadrature). Outage mechanisms use the onset-hazard version (only onset times enter). Families: logistic-linear in ỹ (up/down), logistic-quadratic (polar), monotone spline. Fit on the **calibration split** from recorded values and masks only (never the truth). Choose the family by observed-data likelihood (AIC) | GitHub Actions CPU | Seconds per dataset |
| 2. Tilt (T-now) | `p̂(y_t \| r_t=0, h_t) ∝ (1 − π̂(y_t, h_t)) q(y_t \| h_t)`: reweight the grid or resample. For M2b-type gaps, tilt the onset step, then propagate by re-conditioning the TSFM on the sampled onset value | Kaggle (the CPU part is trivial) | ~0 for pointwise; +1 pass per draw for outages |
| 3. Propagate (T-fc) | Draw K completed contexts (K = 4–8) from step 2. Re-run the TSFM on each (this also corrects its normalisation, T2). Mix the predictive CDFs. Optionally iterate steps 1–3 once with completed histories | Kaggle | K extra passes |
| 4. Diagnostics | (a) Γ-bounds (T6) reported as intervals. (b) Share of grid points with π̂ > 1 before clipping (a prior-misfit flag, T5). (c) If a shadow exists: estimate φ by shadow GMM as well, and run the over-identification test (T7d) | CPU | Seconds |

```
 context y_{1:t} (NaN where r=0) ──▶ frozen TSFM (any) ──▶ quantile grid q_τ(h_t)
                                                    │
                          step 0: spline CDF + GPD tail completion (TILT-tail)
                                                    ▼
                         q(y | h_t) on a 256-point grid, for recorded and missing t
                                                    │
   recorded values + mask ──▶ step 1: fit π_φ(y,h) by observed-data likelihood (CPU)
                                                    │
                    step 2: tilt  p̂(y | r=0,h) ∝ (1 − π̂(y,h)) · q(y | h)   ──▶ T-now output
                                                    │
                 step 3: K completed contexts ──▶ TSFM ×K ──▶ mixed forecast  ──▶ T-fc output
                                                    │
                    step 4: Γ-bounds, π̂>1 flag, shadow over-identification test
```

### 6.3 Method ladder (also the ablation)

| ID | Variant | Training | Tests |
|---|---|---|---|
| B0 | Zero-shot TSFM, NaN in context ("gap = no information") | none | The audit baseline (C1) |
| B0-LI | TSFM on a linearly interpolated context | none | The impute-then-forecast practice |
| B1 | Tilt with the **true** π (oracle selection) | none | Upper bound for the tilt itself |
| B2 | **TILT** (π estimated with the TSFM prior) | none (CPU fit) | Main method (H6) |
| B2-tail | B2 + GPD tail completion | none | Does T3 matter? |
| B2-shadow | B2 with the shadow as a Chronos-2 covariate, and/or π from shadow GMM | none | Extra information; over-identification test |
| B2-lag | π from lag-shadow GMM only, no TSFM prior | none | H5: works under M2a, fails under M2c |
| B3 | TILT-LoRA: Chronos-2 LoRA with an IPW-weighted loss + GPD head (old ShadowTail) | GPU (T4, fp32) | Does training add anything beyond the tilt? Cut if B2 suffices (Q8) |
| B4 | Oracle: TSFM on the true complete context | none | Upper bound for T-fc (semi-synthetic only) |
| Ablations | −tail completion; −history iteration; K = 1; misspecified π family (fit "up" when the truth is polar); π fitted on test context (transductive, label-free) vs calibration split | — | Which part matters |

### 6.4 Novelty risks and positioning

- **"The Bayes correction `p* ∝ p_θ · p(M | X)` is not new."** That is true and we say so. The
  contribution is:
  - (i) the identification argument, that a pretrained prior is enough (T4);
  - (ii) the stability and partial-identification theory (T5, T6);
  - (iii) the TSFM-specific failure modes (T2, T3) and their fixes (re-conditioning, tail completion);
  - (iv) evidence across 8 domains.
- **TimeDiT** guides a pretrained diffusion TSFM at inference. TILT works on *any* TSFM (including
  quantile-only models), needs no sampler, and comes with identification theory.
- **Chen et al. 2026** use AI predictions as weak shadows for a cross-sectional mean. We use the TSFM
  as the full-data prior for sequences, and target imputation and forecasting. Their LP view informs
  T6.
- **PRDIM** estimates `p(M | X)` with a discriminator inside a trained diffusion model. TILT trains
  nothing on the target domain.
- **If the prior is badly wrong** on some domain, T5 predicts that TILT fails there. That is a result,
  not a bug: we report where (H7) and fall back to B2-shadow where a shadow exists.

---

## 7. Evaluation protocol

### 7.1 Tasks and the matched-target design

| ID | Task | Input | Predict | Scored on |
|---|---|---|---|---|
| T-now | Imputation / nowcasting inside gaps | Context with gaps (forecast-into-gap for forecasting TSFMs; two-sided for imputation FMs) | Values at masked points | Masked points |
| T-fc | Forecasting after an MNAR context | Context of length L with mask (context only) | Next H steps | Fixed forecast windows |
| T-sel | Selection recovery (semi-synthetic) | Same as T-now | π̂(y) | L1 distance to the true π on a grid |

**Matched-target rule (T-fc).** Mechanisms are compared on identical forecast origins and windows. The
context mask is drawn by the MNAR mechanism; M0 then drops the **same number** of points uniformly in
the same context. Only the mechanism differs, not the rate and not the targets.

**Why T-now needs a different comparison.** In imputation the targets *are* the masked points, so MNAR
and MCAR score different points (MNAR hides harder ones). The clean test is calibration: under M0 the
masked points are a random sample, so a good model's PIT is uniform. Under MNAR, T1 predicts the exact
PIT distortion and bias. We compare predicted vs measured (H2) rather than raw MNAR-vs-MCAR error.

Windows are stratified into **extreme** (the target window contains `y > q_0.99` of that entity) and
**normal**; results are reported for both.

### 7.2 Metrics

**Quantile constraint [verified]:** only Chronos-2 and t0 output quantiles above 0.9. The shared grid
across all TSFMs is 0.1–0.9.

| Task | Metric | Why |
|---|---|---|
| T-fc | WQL on the 0.1–0.9 grid (all models); MASE | Primary (H1) |
| T-fc | 0.9 pinball loss on extreme windows; signed peak error; 80% interval coverage | Tail (H3) |
| T-now | MAE, RMSE, NMAE | Comparability with PRDIM, DMM, MoTM, TS-ICL |
| T-now | Mean signed error on masked points; PIT KS distance; 80% interval coverage; CRPS (grid) | Bias and calibration (H2) |
| T-now | Same metrics on the subset of masked points above the training q0.95 | Extremes |
| T-sel | L1(π̂, π) on a 101-point grid; sign recovery of b | T4 check |
| All | GPU-seconds per 1,000 windows | Cost |

### 7.3 Statistics

- **Seeds:** 3 mask seeds for the full grid; 5 for the primary configs (M0, M2a-up, M2b at ρ = 30%).
- **Pairing:** metrics are computed per entity (station, patient, turbine, series), then as paired
  differences on the same targets.
- **CIs:** 95% CI by **entity-cluster bootstrap** (B = 2000). Spatially close entities are blocked
  (HUC-4 basin, county, coast segment, wind farm).
- **Multiple comparisons:** Holm correction across models within each hypothesis. Effect sizes are
  reported as relative % with CIs.
- **Ranking stability:** Kendall τ (E1).

### 7.4 Baselines

| Group | Baselines | Tasks |
|---|---|---|
| Simple | Linear interpolation + seasonal naive; LOCF; mean | T-now, T-fc |
| Classic deep imputers (trained per dataset) | SAITS, BRITS, CSDI via PyPOTS | T-now |
| MNAR specialists (trained per dataset) | not-MIWAE; PRDIM (if code is available); DMM (if code is available) | T-now (PRDIM-protocol track: D0, D8, D10, D11) |
| Trained mask-aware forecaster (**required**) | GRU-D (uses the mask and time since the last observation, so it can *learn* informative missingness). Plus an LSTM with shadow input on D1–D4 | T-fc |
| EVT | Per-entity censored GPD (M1-aware) | T-now tail |
| Foundation models | §8.1 TSFMs zero-shot; §8.2 imputation FMs | both |

---

## 8. Models and baselines

Inclusion rules (unchanged):
1. The model accepts missing context natively, or we document exactly how it fills gaps.
2. It outputs quantiles or samples.
3. It runs on a Kaggle T4/P100.
4. The licence allows research use.

Status: **chosen by Claude under Pushkar's delegation (2026-12-03); Pushkar may veto (Q3).**

### 8.1 Core forecasting TSFMs (the "6 core TSFMs" in H1)

| Model | Missing input | Covariates | Quantiles | Licence | Environment notes | Role |
|---|---|---|---|---|---|---|
| **Chronos-2** (`amazon/chronos-2`) | Native NaN mask | Past + known-future | 0.01–0.99 | Apache-2.0 | fp32 on T4; LoRA via `pipeline.fit(finetune_mode="lora")` (chronos-forecasting ≥ 2.2.0) | Audit; B2-shadow; B3 backbone |
| **TimesFM 2.5** (200M) | Accepts NaN but **linearly interpolates** before the model | XReg (JAX) | 0.1–0.9 | Apache-2.0 | Disable `torch.compile` on P100 | Audit; "interpolate-then-forecast" family (E2) |
| **TiRex** (~35M) | Native NaN | none | 0.1–0.9 | Research use free | `backend="torch"` on T4 | Audit (small, fast) |
| **t0-gamma** | Native NaN | Past + known-future (fill future NaN first) | 0.01–0.99 | Apache-2.0 | Not yet tested on T4 | Audit; second covariate model |
| **Moirai 2.0** | Native NaN | Past dynamic | 0.1–0.9 | CC-BY-NC (research OK) | Pins `torch<2.5`, so it needs its own notebook | Audit |
| **Toto 2.0** **[provisional]** | Native NaN | none | 0.1–0.9 | Apache-2.0 **[to verify]** | Needs Python ≥ 3.12 (use a uv venv in the notebook). **Fallback: Sundial on a linearly interpolated context** | Audit |
| Chronos-Bolt-base (optional) | Native NaN | none | 0.1–0.9 | Apache-2.0 | Cheap | Same-family ablation |

### 8.2 Imputation-native foundation models (T-now)

| Model | Why | Status |
|---|---|---|
| TS-ICL (27M, time-indexed) | SOTA zero-shot imputation per its paper | Weights and code availability **[to verify in S0]** |
| MoTM | TMLR 2026 imputation FM | Code **[to verify in S0]** |
| TabPFN-TS | Time-indexed regression baseline used by MoTM/TS-ICL | Weights non-commercial (research OK); run locally on the GPU only, never in cloud mode |

### 8.3 MNAR specialists and classic imputers

- **not-MIWAE:** official code (PyTorch port if needed).
- **PRDIM and DMM:** code availability **[to verify in S0]**. If code is unavailable they are cut, and
  the PRDIM-protocol track compares against PRDIM's *reported* numbers.
- **SAITS, BRITS, CSDI:** via PyPOTS.
- **GRU-D.**

### 8.4 Excluded, and why

| Model | Reason |
|---|---|
| MOMENT | Forecasting needs a trained head; patch-level masking (one NaN hides 8 steps); point output |
| Time-MoE | Needs pre-imputed input and gives point forecasts (Sundial is the one impute-first fallback) |
| TimesFM 3.0, TiRex-2 | Non-commercial weights / no T4 support. Revisit for the camera-ready |
| GPT-2-based imputers (ImputeLLM) | Not a TSFM; cited as related work |

**Environment rule:** one Kaggle notebook environment per model family. Pin exact versions in
`notebooks/kaggle/<model>.ipynb` and record them in `env.json` for every run.

---

## 9. Datasets

Status: **chosen by Claude under Pushkar's delegation (2026-12-03); Pushkar may veto (Q2).**

How many and why:
- **12 real datasets + 1 synthetic, across 8 domains.** That matches the breadth of PRDIM (10 sets)
  and DMM (6–7), and covers the domains Pushkar asked for (weather, finance, health, industry).
- Every dataset is a **small subset** (tens of entities, ~1,000 test windows), to keep compute inside
  the Kaggle budget.
- The differentiator is **Tier R**: 7 datasets with real-world MNAR (D1–D7), which no competitor has.
- **Tier B** (D8–D12) are standard benchmarks, so reviewers can compare with PRDIM, DMM, MoTM,
  SensorFault-Bench and Varverakis et al.

### 9.1 Choice

| ID | Tier | Domain | Dataset | Subset used | Freq | Raw → processed | Licence / access | Real MNAR in the data | Shadow (always recorded) | Comparable to |
|---|---|---|---|---|---|---|---|---|---|---|
| D0 | — | Synthetic | AR(p), VAR(8), GARCH(1,1)-t, regime-switching; Gaussian and GPD innovations | 2,000 series × 4,096 steps | — | generated, ~0.1 GB | ours | known π for every M | synthetic z, corr 0.3/0.5/0.7/0.9 | NeuMiss oracle; DMM synthetic |
| D1 | R | Hydrology | CAMELSH hourly streamflow (Tran et al. 2025) + USGS Water Data API for 2025–26 | 200 basins | 1 h | ~2–5 GB → ~0.3 GB | CC BY 4.0 [verified] | yes: gauge loss at flood peaks (Nolichucky 03465500, Helene 2024) | basin precipitation | — |
| D2 | R | Air quality | EPA AQS hourly PM2.5 (88101), California 2017–2025 | 60 monitors | 1 h | 0.5 GB → 0.05 GB | US public domain | yes: null codes AV/AN/BK on smoke days | HRRR-Smoke (only if non-assimilating, K10); distant monitors | Huang et al. 2026 |
| D3 | R | Coastal | NOAA CO-OPS water level, Gulf/Atlantic | 30 stations | 1 h | 0.1 GB → 0.03 GB | US public domain | yes: Sandy Hook (Sandy 2012), Naples (Ian 2022) | astronomical tide prediction | — |
| D4 | R | Weather | NOAA ISD/ASOS hourly wind speed + pressure, hurricane coast | 40 stations | 1 h | ~1 GB → 0.05 GB | US public domain | likely: anemometer failures at peak wind **[to verify cases in S0]** | sea-level pressure; neighbouring stations | — |
| D5 | R | Industry / energy | Penmanshiel wind-farm SCADA (Zenodo) | 14 turbines (WT08 first) | 10 min | 3.6 GB (runner only) → 0.1 GB | CC BY 4.0 [verified] | likely: gaps and downtime at high wind **[to verify in S0]**; met-mast wind gives a real selection curve | met-mast / neighbour-turbine wind | SensorFault-Bench (same turbine, WT08) |
| D6 | R | Health (ICU) | PhysioNet 2019 Sepsis Challenge | 3,000 patients; HR, MAP, SBP, Resp, SpO2, Temp | 1 h | ~0.1 GB → 0.02 GB | Open Access [verified]; exact licence **[to verify]** | yes: informative clinical sampling (M5-like), no ground truth | other vitals | LIFTS (same data) |
| D7 | R | Health (glucose) | Open CGM with LO/HI censoring. Candidate: Shanghai T1DM/T2DM (Zhao et al., Sci Data 2023) **[to verify licence and LO/HI coding]** | ~100 patients | 15 min | < 0.1 GB | CC BY 4.0 **[to verify]** | yes: range censoring (real M1) + signal loss | meal/insulin logs if present | — |
| D8 | B | Energy | ETTh1 + ETTm1 (one source, two resolutions, counted once) | 7 channels | 1 h / 15 min | 13 MB | ETDataset licence **[to verify]** | no | other channels | PRDIM (ETTm1), DMM, SensorFault-Bench (ETTh1) |
| D9 | B | Weather | Weather (Jena 2020, 21 variables) | 21 channels | 10 min | 7 MB | public benchmark | no | other channels | DMM, TimeDiT, MoTM |
| D10 | B | Finance | Exchange (8 FX, daily 1990–2016) + STOCK (GOOG daily 2004–2019) | 8 + 6 channels | 1 day | < 1 MB each | public benchmarks **[to verify]** | no (finance MNAR = halts, stale quotes → semi-synthetic M2b) | other currencies / OHLC | PRDIM (STOCK), DMM (Exchange) |
| D11 | B | Traffic | PEMS-BAY | 50 of 325 sensors | 5 min | 86 MB → 15 MB | Caltrans PeMS, public | partly (detector failures) | neighbouring sensors | PRDIM, MoTM |
| D12 | B | Industry | SKAB (valve1 + anomaly-free) | 8 sensors | 1 s | 34 MB repo | GPL-3.0 [verified] | no | other channels | Varverakis et al. 2026 |

### 9.2 Splits and windows

| ID | Split (calibration / val / test) | Entity split for trained baselines | L | H | Test windows (T-fc / T-now) |
|---|---|---|---|---|---|
| D0 | series 70/10/20 | same | 512 | 24 | 500 / 500 |
| D1 | 1990–2014 / 2015–2019 / 2020–2024; post-release 2025-11 → 2026-10 | 60/20/20 by HUC-4 | 512 | 24 | 500 / 500 |
| D2 | 2017–2022 / 2023 / 2024–2025 (incl. Jan 2025 LA fires) | 60/20/20 by county/air basin | 512 | 24 | 500 / 500 |
| D3 | 1996–2016 / 2017–2020 / 2021–2025 | evaluation only | 512 | 24 | 500 / 500 |
| D4 | 2000–2016 / 2017–2019 / 2020–2025 **[provisional]** | 60/20/20 by coast segment | 512 | 24 | 500 / 500 |
| D5 | per turbine 70/10/20, chronological | 10/2/2 turbines | 512 | 36 (6 h) | 500 / 500 |
| D6 | patients 70/10/20 | same | whole stay ≤ 72 h | 6 | 500 / 500 |
| D7 | patients 70/10/20 | same | 288 (3 days) | 4 (1 h) | 500 / 500 |
| D8 | standard 12/4/4 months | — | 512 | 24 (h1) / 96 (m1) | 500 / 500 |
| D9 | 70/10/20 | — | 512 | 96 | 500 / 500 |
| D10 | 70/10/20 | — | 256 | 30 | 300 / 300 |
| D11 | 70/10/20 | — | 512 | 12 | 500 / 500 |
| D12 | anomaly-free = calibration; valve1 = test | — | 600 | 60 | 300 / 300 |

Rules:
- **Zero-shot models (B0–B2)** use only the test portion. **TILT's π** is fitted on the calibration
  portion from recorded values + masks only (no truth). The transductive variant is an ablation.
- **Trained baselines** train on train entities × calibration period, select on val, and report on
  test.
- **Semi-synthetic scoring** needs truth, so windows that contain *real* gaps are excluded from
  semi-synthetic scoring and analysed separately in S5.
- **PRDIM-protocol track:** D8 (ETTm1), D10 (STOCK), D11 (PEMS-BAY) with PRDIM's windows (24 × 7
  etc.) and mechanism, for direct comparison with their reported numbers.
- **Pilot size:** 100 windows per dataset. L and the window counts are revisited after S2.

### 9.3 Real-MNAR evidence plan (S5)

| ID | Question | Reference that is not itself selected |
|---|---|---|
| D1 | Do gauge gaps start at flood peaks? TILT nowcast vs proxy truth | USGS high-water marks; neighbouring gauges; NWS peak estimates |
| D2 | Do null-coded hours cluster at high smoke? Logistic regression of onset on smoke | HRRR-Smoke; distant monitors |
| D3 | Hurricane gauge failures | STN high-water marks |
| D4 | Anemometer failures at peak wind | Pressure-implied wind; neighbours |
| D5 | **Real selection curve:** P(record missing \| met-mast wind) vs TILT's π̂ from turbine data + TSFM prior | Met mast (records during turbine gaps) |
| D6 | Is TILT's π̂ clinically sensible (sicker = measured more)? | Outcome labels (sepsis) as an indirect check |
| D7 | Real known-threshold censoring (M1) | LO/HI flags give the bound |

### 9.4 Leakage control

- **Tier R (D1–D7)** are in no itemised pretraining corpus as far as we have checked (Chronos-2 table,
  GIFT-Eval/LOTSA, Meyer et al. CSV). **[re-check D4–D7 in S0]**
- **Tier B (D8–D12)** may be in some corpora; ETT, Weather and traffic appear in several.
  - MNAR-vs-MCAR is a paired comparison on the same data, so contamination affects both arms equally.
  - But a model that memorised the series could fill gaps from memory, which would make the MNAR damage
    look *smaller*.
  - So Tier R is the primary evidence, and Tier B is for comparability.
- **Protocol:**
  1. Publish a dataset × model leakage table (extend Meyer et al.'s CSV).
  2. Repeat H1 on the D1–D3 post-release period (after Nov 2025).
  3. Flag t0 (released ~Sept 2026) as "possibly seen" for all pre-2026 data.

### 9.5 Not used, and why

| Dataset | Reason |
|---|---|
| **MIMIC-IV, HiRID** (suggested in the ChatGPT notes) | Credentialed PhysioNet access with a data use agreement. The data cannot be put on Kaggle/GitHub or given to cloud AI tools, and they need 75–130 GB installed. **[FLAG]** PhysioNet 2019 (open, used by LIFTS) replaces them |
| Electricity (ECL) | In Chronos and TimesFM training corpora; energy is already covered by D8 and D5 |
| Jena Weather | Same station and year as D9 Weather (duplicate) |
| ETTh2/ETTm2 | Same family as D8; add only if time allows |
| METR-LA | Second traffic set; optional |
| PurpleAir; GOES AOD; GESLA 4.1; Caravan | Licence; the shadow fails in smoke; 69 GB; daily only (unchanged from before) |

---

## 10. Pipeline flow

```
 GitHub repo (code + plan.md) ──push──▶ GitHub Actions (CPU; free for public repos)
   ├─ ci.yml        : pytest on every push (masks, metrics, windows, TILT maths)
   ├─ data-<D>.yml  : manual. Download raw ON THE RUNNER → clean → Parquet
   │                  └─▶ Kaggle dataset `mnarfm-data` (owner A1, shared with A2–A6)
   ├─ masks.yml     : generate masks ONCE (mechanism × rate × seed) → Kaggle `mnarfm-masks`
   │                  + GitHub Release `masks-v1` (public, small)
   ├─ theory.yml    : S1 simulations on D0 → results/tables + Release
   ├─ select.yml    : TILT step 1 (fit π on calibration splits) → Kaggle `mnarfm-selection`
   └─ launch.yml    : manual, matrix over accounts A1–A6: `kaggle kernels push` a launcher
                                  ▼
 Kaggle notebook (GPU T4×2/P100, account A_k)
   pip install "git+https://github.com/pushkar1887/icml_1@<commit>"
   mounts mnarfm-data, mnarfm-masks (+ weights cache) → runs configs →
   writes quantiles + metrics_window.parquet after EACH config (resumable)
                                  ▼
 collect.yml (manual or scheduled): `kaggle kernels output` → window metrics → Release `R###`
   → aggregate (bootstrap CIs) → results/tables/*.csv committed → agent writes the §20 entry
                                  ▼
 Laptop: edits code and plan.md; reads results/tables and figures only
```

All randomness comes from `seed` in the config. Rerunning a run ID reproduces it exactly.

---

## 11. Experiments in stages

Each stage has a gate. Do not start the next stage until the gate result is logged in §20.

| Stage | Goal | What runs | Where | Approx time | Want / expect | If yes → / if no → |
|---|---|---|---|---|---|---|
| **S0** Setup | Working pipeline, data, checks | Package skeleton + tests; `ci.yml`; data jobs for **Tier B + D0 first** (small, fast), then Tier R; Kaggle launcher on A1 with Chronos-2; secrets; S0 checks (below) | Actions + 1 Kaggle session | 3 days | CI green; one Kaggle run end-to-end; ≥ 6 datasets processed | → S1, S2 / fix |
| **S1** Theory checks | Numbers before proofs | D0: T1 predicted vs measured bias and PIT; T2 scale bias; T3 Hill + grid-truncated mass; T4 π recovery; T5 with injected prior error; T6 bound coverage; T7 lag vs shadow GMM; history-iteration convergence | Actions CPU | 1–2 days (parallel with S2) | Formulas within Monte Carlo error | → write proofs / adjust statements |
| **S2** Probe (**kill gate**) | Is the effect real? | D8 (ETTh1), D11 (PEMS-BAY), D9 (or D1 if ready); Chronos-2 + TiRex; T-fc M0 vs M2a-up and M2b at ρ = 30%; T-now bias; 3 seeds; 500 windows; **measures throughput** | Kaggle A1 | 2–4 GPU-h | H1 CI excludes 0 for both models on ≥ 2 of 3 datasets; T-now bias sign as T1 predicts | → S3 / **kill rule** (§2) |
| **S3** Full audit | C1 (H1–H4, E1, E2) | 6 TSFMs × 12 datasets × 11 mechanisms × ρ ∈ {10, 30}% × 3 seeds (5 for primary) × T-fc + T-now; imputation FMs on T-now; oracle-scale intervention (H4); rate sweep 5/50% for M0 and M2a-up | Kaggle A2–A5 in parallel | 40–70 session-h (recompute after S2) | Damage grows with selection strength; bias matches T1; normalisation explains part of it | → S4 / reframe as "effect only in X" |
| **S4** Method | C3 (H5–H7) | π fits (Actions); B1, B2, B2-tail, B2-lag, B2-shadow; Γ-bounds; ablations; B3 LoRA only if B2 leaves a gap | Actions + Kaggle | 15–30 GPU-h | B2 removes ≥ 50% of the gap; failures exactly where T5/T7 say | → S5 / analyse which step fails |
| **S5** Real MNAR | External validity (E4) | §9.3 analyses for D1–D7 | Actions + Kaggle | 5–10 GPU-h | Same direction as semi-synthetic; D5 π̂ matches the met-mast curve | → S6 / report as a limitation |
| **S6** Baselines + robustness | Reviewer questions | PyPOTS imputers; GRU-D; not-MIWAE/PRDIM/DMM (PRDIM-protocol track, E3); L sweep {256, 512, 2048}; ρ sweep; π-family misspecification; mechanism-mismatch matrix; leakage split; post-release period | Kaggle A6 + others | 35–60 GPU-h | Conclusions stable | → write up |
| **S7** Write | Paper | Figures, tables, appendix proofs, code + mask release | Laptop | 10 days | Full draft by 2027-01-12 | → submit |

**S0 checks:**
- whether COIN and the power-forecasting paper exist;
- code availability for TS-ICL, MoTM, PRDIM, DMM;
- D4 failure cases;
- D5 missingness vs wind;
- D7 dataset choice;
- D6/D8/D10 licences;
- K10 shadow validity;
- whether the Kaggle API can select the T4×2 accelerator;
- which kaggle client version reads KGAT tokens (A4–A6).

**Cut list (pre-declared, in order).** If the schedule slips, cut these first: D7 → D4 → Toto 2.0 →
PRDIM/DMM baselines → B3 LoRA → M4 → the ρ = 50% sweep. Anything not running by **Dec 30** is cut.

---

## 12. Compute, storage, where to run

### 12.1 Resources

| Resource | Limits | Use |
|---|---|---|
| Laptop (D:, 41 GB free on 2026-12-03) | Project folder < 5 GB (rule 7) | Code, `plan.md`, papers (~100 MB), aggregated tables/figures, < 1 GB debug samples |
| GitHub Actions (public repo) | Standard Linux runner ≈ 4 vCPU / 16 GB RAM / ~14 GB free SSD; 6 h per job; ~20 concurrent jobs; minutes free for public repos **[re-check GitHub docs in S0]** | CI, downloads, preprocessing, masks, S1, TILT step 1, bootstrap/aggregation, figures |
| GitHub Releases | ≤ 2 GiB per file; public | Masks, per-run window metrics, figures |
| Kaggle, 6 accounts A1–A6, all verified reachable 2026-12-03 (§19) | 30 GPU-h/week each (≈ 180 h/week total); 12 h sessions; 2×T4 or P100; 29 GB RAM; 20 GB output; datasets 200 GB private, shareable; internet on | All GPU work: TSFM inference, TILT re-runs, deep baselines, LoRA |

### 12.2 Throughput assumptions (S2 replaces these with measurements)

fev-bench on one A10G, seconds per 100 series:

| Model | Seconds / 100 series |
|---|---|
| TiRex | 0.2 |
| Chronos-Bolt | 0.3 |
| Moirai 2.0 | 0.4 |
| Chronos-2 | 0.8 |
| TimesFM 2.5 | 1.9 |
| Toto 1.0 | 22.3 |

Working assumption: T4 ≈ 0.4× A10G at L = 512. That gives ~50 forecasts/s for Chronos-2, ~25 for
TimesFM 2.5 and ~100 for TiRex.

### 12.3 Budget

| Stage | Workload | Where | Hours |
|---|---|---|---|
| S0 data + CI | 13 data jobs, tests | Actions | ~15–25 runner-h (free) |
| S1 theory | D0 simulations | Actions | ~5–10 runner-h (free) |
| S2 probe | 3 datasets × 2 models × 3 mechanisms × 3 seeds × 500 windows × 2 tasks | Kaggle A1 | 2–4 GPU-h |
| S3 audit | 12 datasets × ~1,000 windows × ~20 configs × 3 seeds × 6 models × 2 tasks ≈ 4–5M forecasts (+ imputation FMs) | Kaggle A2–A5 | 40–70 |
| S4 method | K = 4–8 re-runs for 3 TSFMs on primary mechanisms; ablations; optional LoRA | Kaggle + Actions | 15–30 |
| S5 real MNAR | §9.3 | Kaggle + Actions | 5–10 |
| S6 baselines + robustness | PyPOTS (12 sets × 3 models), GRU-D, MNAR specialists, sweeps | Kaggle A6 + others | 35–60 |
| **Total GPU** | | | **~100–175 session-h** |

**Capacity:** ~180 session-h per week, so the GPU work fits in weeks 2–5 with slack. The laptop is
needed only for editing and reading results.

### 12.4 Storage map

| Item | Size | Where | On the laptop? |
|---|---|---|---|
| Raw downloads (Penmanshiel 3.6 GB, CAMELSH subset 2–5 GB, AQS 0.5 GB, ISD ~1 GB, others small) | ~8–10 GB, streamed per dataset | GitHub runner (deleted after each job) | **No** |
| Processed Parquet (all datasets, float32, zstd) | ~1–2 GB | Kaggle dataset `mnarfm-data` (A1, shared) | No (debug samples < 1 GB only) |
| Masks (index files) | ~0.2–0.5 GB | Kaggle `mnarfm-masks` + GitHub Release | No |
| Model weights | ~3–5 GB (6 TSFMs) | Downloaded from Hugging Face inside Kaggle sessions; cached as Kaggle dataset `mnarfm-weights` | **No** |
| Predictions (quantiles per window) | ~4–8 GB total | Kaggle kernel outputs (20 GB cap each) | No |
| Window-level metrics per run | ~10–50 MB per run | GitHub Release `R###` | Optional |
| Aggregated tables, figures | < 100 MB | git (`results/tables`, `results/figures`) | Yes |
| Paper PDFs | ~100 MB | `papers/` (git-ignored, public repo) | Yes |
| **Laptop total** | **< 2 GB** | | |

### 12.5 Job orchestration and credentials

- **Two kinds of Kaggle credentials (verified by Pushkar 2026-12-03):**
  - A1–A3 have classic JSON keys (username + key).
  - A4–A6 have new KGAT access tokens (Bearer only). kaggle CLI 1.7.4.5 cannot read these, so the
    workflows must install a newer kaggle client that accepts them, or call the Kaggle REST API with a
    Bearer header **[to verify which in S0]**.
- **GitHub Actions secrets** (Pushkar sets them in GitHub → Settings → Secrets and variables →
  Actions; agents never read or print keys):
  - A1–A3: `KAGGLE_USERNAME_A1 … _A3` and `KAGGLE_KEY_A1 … _A3`.
  - A4–A6: `KAGGLE_API_TOKEN_A4 … _A6`.
  - Actions cannot read the laptop's credential files, so these secrets are required for automation.
- **Data ownership:** A1 owns `mnarfm-data`, `mnarfm-masks`, `mnarfm-weights` and shares them
  (read-only) with A2–A6.
- **Kaggle job rules:**
  - One notebook = one model family × a list of configs.
  - It writes `metrics_window.parquet` after **each** config and skips configs already done, so a
    session timeout loses at most one config.
  - It records the installed commit hash in `env.json`.

### 12.6 Kaggle account allocation (proposal, Q5)

| Account | Credential | Jobs |
|---|---|---|
| A1 | JSON key | Owns datasets; S0 smoke tests; S2 probe; S5 |
| A2 | JSON key | S3: Chronos-2 + t0 (+ TILT re-runs for Chronos-2) |
| A3 | JSON key | S3: TimesFM 2.5 + TiRex (+ TILT re-runs) |
| A4 | KGAT token | S3: Moirai 2.0 (own environment) |
| A5 | KGAT token | S3: Toto 2.0 / Sundial + imputation FMs (TS-ICL, MoTM, TabPFN-TS) |
| A6 | KGAT token | S6: PyPOTS imputers, GRU-D, MNAR specialists, B3 LoRA |

If KGAT automation fails in S0, A4–A6 run the same notebooks by "Save & Run All" in the browser.

---

## 13. Repository layout and naming

```
icml_1/  (local: D:\icml\)
├── plan.md                  ← THIS FILE: single source of truth
├── AGENTS.md                ← short entry point for Codex / Gemini / Claude → read plan.md
├── .gitignore               ← data/, weights, credentials, PDFs, *.local.*, c/ are ignored
├── .github/workflows/       ← ci.yml, data-<D>.yml, masks.yml, theory.yml, select.yml, launch.yml, collect.yml
├── src/mnarfm/              ← python package
│   ├── data/                ← one loader per dataset: d00_synthetic.py, d01_camelsh.py … d12_skab.py
│   ├── masks.py             ← M0–M5 generators (deterministic, rate-matched)
│   ├── windows.py           ← origins, strata, matched-target pairing
│   ├── models/              ← one wrapper per TSFM / imputer, common interface
│   ├── metrics.py           ← WQL, pinball, PIT, bias, coverage, peak error
│   ├── tilt/                ← density.py (grid → CDF + GPD tail), selection.py (step 1),
│   │                          posterior.py (step 2), propagate.py (step 3), bounds.py (T6)
│   ├── shadow.py            ← shadow / lag GMM, over-identification test (T7)
│   └── theory_checks.py     ← S1 simulations
├── configs/                 ← one YAML per run family; kaggle_accounts.local.yaml (git-ignored)
├── scripts/                 ← entry points (prepare_d01.py, make_masks.py, run_eval.py, fit_selection.py, aggregate.py)
├── notebooks/kaggle/        ← thin launchers: install the package at a commit, call scripts, save outputs
├── tests/                   ← unit tests (masks, metrics, windows, tilt)
├── papers/                  ← PDFs, local only (git-ignored)
│   ├── mnar-theory/         ← Miao, Mohan–Pearl, Nabi, not-MIWAE, GINA, Sportisse ×2, NeuMiss, Chen, IPI
│   ├── mnar-timeseries/     ← PRDIM, partial blackout, LIFTS, TabImpute
│   ├── tsfm-missingness/    ← MoTM (TMLR), TS-ICL, SensorFault-Bench, Chronos-2 extended, TimeDiT
│   ├── outages-extremes/    ← Simpson, McVittie, Sunesh (Blackouts), Cai (DMM), Toye
│   └── other-directions/    ← directions we did not pick
├── research/                ← background only; frozen (archive/, reports/, research_notes/)
├── data/                    ← NOT in git; normally empty on the laptop
├── results/
│   ├── runs/<run_id>/       ← NOT in git (lives in Releases / Kaggle)
│   ├── tables/              ← aggregated csv used by the paper (in git)
│   └── figures/             ← pdf/png (in git)
└── paper/                   ← LaTeX (main + appendix proofs)
```

Not part of this project (left untouched, git-ignored): `c/`, which holds `base_papers/motif_transfer/`
and `input/` from another project.

**Run ID format:** `R<3-digit number>_<stage>_<dataset>_<what>`, e.g.
`R004_S2_D08-D11_probe-chronos2-tirex_M0-M2a-M2b_r30`. Numbers increase and are never reused.

**Config naming:** `configs/<stage>_<dataset>_<what>.yaml`. Every run stores a copy of its resolved
config.

**Dataset file naming:** `d<2-digit id>_<short name>`, e.g. `d05_penmanshiel`.

---

## 14. Timeline

Today is 2026-12-03. The deadline is 2027-01-22. That is 7 weeks.

| Week | Dates | Milestone |
|---|---|---|
| 1 | Dec 3–9 | S0 (CI, Tier B + D0 data, Kaggle launcher, S0 checks); S1 on Actions; **S2 probe and kill decision by Dec 9** (Tier B makes this possible early) |
| 2 | Dec 10–16 | Tier R data (D1–D7) on Actions; S3 audit on Tier B; T1, T4, T5 written |
| 3 | Dec 17–23 | S3 on Tier R; S4 TILT on Tier B; T6 written |
| 4 | Dec 24–30 | S4 complete; S5 real MNAR; S6 baselines start. **Cut date Dec 30** (§11 cut list) |
| 5 | Dec 31–Jan 6 | S6 robustness; all figures; draft sections 1–5 |
| 6 | Jan 7–14 | Full draft; abstract submission; simulated review; re-run the competitor search |
| 7 | Jan 15–22 | Fixes, appendix proofs, code + mask release, submit |

---

## 15. Risks and mitigations

| ID | Risk | Likelihood | Mitigation |
|---|---|---|---|
| K1 | Effect too small (kill) | Low–Medium | S2 kill gate in week 1; H2 fallback (imputation paper); backup project ready |
| K2 | Someone publishes first (COIN, SensorFault follow-ups, the LIFTS/Blackouts groups) | Medium | Move fast; verify COIN in week 1; arXiv at submission |
| K3 | TSFM prior too wrong on some domains, so TILT fails there | Medium | Predicted by T5 and reported (H7); B2-shadow fallback; Γ-bounds |
| K4 | Scope creep: 12 datasets × 11 mechanisms × 6 models | **High** | Tier B first; small subsets; cut list with a fixed date (§11) |
| K5 | Theory harder than planned (T6 iff, T4 parametric, history iteration) | Medium | T1/T4/T5 are elementary and go first; the T6 iff and the convergence proof are stretch goals |
| K6 | Pretraining leakage in Tier B | Medium | Tier R is the primary evidence; leakage table; post-release period |
| K7 | Data access blocked or licence unclear (D4, D6, D7, D8, D10) | Medium | S0 checks; 7 Tier R + 5 Tier B leaves slack; cut D7/D4 first |
| K8 | Kaggle session limits / T4 precision | Low–Med | Checkpoint per config; fp32 on T4 |
| K9 | Forking paths / p-hacking | Low | Frozen thresholds (§2); every run logged (§20) |
| K10 | Shadow invalid because it is built from the target (NWM assimilation; HRRR-Smoke assimilation) | Medium | S0 check; non-assimilating products only; precipitation fallback |
| K11 | Package conflicts (Moirai torch < 2.5; Toto Python ≥ 3.12; TimesFM compile) | High for those models | One notebook per family; Sundial fallback for Toto |
| K12 | USGS old WaterServices shut down 2027-02-22; slowed from mid-Nov 2026 | Certain | New Water Data API only; D1 download in week 2 at the latest |
| K13 | Kaggle API cannot select T4×2, or KGAT tokens don't work in automation (A4–A6) | Medium | S0 check; fall back to "Save & Run All" on prepared notebooks |
| K14 | Public repo: idea visible before submission; double-blind link | Medium | Q4: make the repo private until submission, or accept the risk; anonymised mirror for review |
| K15 | GitHub runner disk (~14 GB) too small for some raw downloads | Low–Med | Stream per year/station; delete raw after processing; add a free-disk-space step |

---

## 16. Scope boundaries

Not investigated:
- pretraining a new TSFM;
- irregular timestamps (D6 is gridded hourly);
- anomaly detection;
- causal discovery;
- data revisions (backup project);
- new deep imputation architectures (TILT is an inference-time method);
- physical causes of sensor failure.

---

## 17. Open decisions

| ID | Decision | Status |
|---|---|---|
| Q1 | Pillars | **Decided 2026-12-03: all three** |
| Q2 | Datasets D0–D12 (§9) | **Chosen by Claude under delegation (2026-12-03); Pushkar may veto** |
| Q3 | Models (§8) | **Chosen by Claude under delegation (2026-12-03); Pushkar may veto** |
| Q4 | Repo visibility | Repo created **public** at github.com/pushkar1887/icml_1. **[FLAG]** Recommend private until submission (scoop risk, double-blind). Public gives unlimited free Actions minutes; private gives 2,000 min/month on the Free plan. Pushkar decides |
| Q5 | Kaggle allocation (§12.6) | Access to all six accounts verified 2026-12-03 (§19). Allocation proposed; Pushkar adds GitHub secrets |
| Q6 | Title and method name (TILT) | Working names; final by week 5 |
| Q7 | D7 CGM dataset | S0 check: Shanghai T1DM/T2DM vs other open CGM sets |
| Q8 | Keep B3 (TILT-LoRA)? | Decide after S4 B2 results |

---

## 18. References

Checked against arXiv/OpenAlex on 2026-12-03 unless marked otherwise. PDFs are in `papers/` (local).

| Reference | Identifier | Check |
|---|---|---|
| Rubin, "Inference and Missing Data", Biometrika 1976 | 10.1093/biomet/63.3.581 | verified |
| Molenberghs et al., JRSS-B 2008 | 10.1111/j.1467-9868.2007.00640.x | verified |
| Miao & Tchetgen Tchetgen, Biometrika 2016 | 10.1093/biomet/asw016 | verified |
| Miao, Liu, Li, Tchetgen Tchetgen, shadow-variable identification, DR, efficiency | arXiv 1509.02556 | verified (PDF) |
| Mohan & Pearl, "Graphical Models for Processing Missing Data", JASA 2021 | arXiv 1801.03583 | verified (PDF) |
| Nabi, Bhattacharya, Shpitser, "Full Law Identification…", ICML 2020 | arXiv 2004.04872 | verified (PDF) |
| Ipsen, Mattei, Frellsen, not-MIWAE, ICLR 2021 | arXiv 2006.12871 | verified (PDF) |
| Ma & Zhang, GINA, NeurIPS 2021 | arXiv 2110.14708 | verified (PDF) |
| Sportisse, Boyer, Josse, PPCA with MNAR | arXiv 1906.02493 | verified (PDF) |
| Sportisse, Boyer, Josse, low-rank MNAR imputation | arXiv 1812.11409 | verified (PDF) |
| Le Morvan et al., NeuMiss, NeurIPS 2020 | arXiv 2007.01627 | verified (PDF) |
| Chen et al., AI-generated measurements as weak shadows, 2026 | arXiv 2602.16061 | verified (PDF) |
| Zhao et al., Imputation-Powered Inference, 2025 | arXiv 2509.13778 | verified (PDF); read in S1 |
| Sim et al., PRDIM, 2026 | arXiv 2605.25439 | verified (PDF) |
| Cai et al., DMM, IJCAI 2025 | arXiv 2505.07180; 10.24963/ijcai.2025/532 | verified |
| Wu et al., LIFTS, 2026 | arXiv 2610.03916 | verified (PDF) |
| Sunesh et al., Information Blackouts, 2026 | arXiv 2601.01480 | verified |
| Islam et al., partial-blackout diffusion, AAAI 2025 | arXiv 2503.01737 | verified (PDF) |
| Feitelberg et al., TabImpute, 2025–26 | arXiv 2510.02625 | verified (PDF) |
| Le Naour et al., time-indexed FMs for imputation (MoTM), TMLR 2026 | arXiv 2511.05980 | verified (PDF) |
| Le Naour et al., TS-ICL, 2026 | arXiv 2606.05878 | verified (PDF); NeurIPS venue [to verify] |
| Windmann et al., SensorFault-Bench, NeurIPS 2026 E&D | arXiv 2605.10822 | verified (PDF) |
| Ansari et al., Chronos-2 (report 2025; extended 2026) | arXiv 2510.15821; 2610.41956 | verified |
| Cao et al., TimeDiT | arXiv 2409.02322 | verified (PDF) |
| ImputeLLM, Applied Energy 2026 | 10.1016/j.apenergy.2026.127822 | verified (OpenAlex) |
| COIN (ICLR 2027 submission); "Future of Power Forecasting" (Sci. Rep. 2026) | — | **not found; check in S0** |
| Zhao et al., Chinese diabetes datasets (Shanghai T1DM/T2DM), Sci Data 2023 | 10.1038/s41597-023-01940-7 | verified (OpenAlex) |
| Toye, Celik, Kleinberg, CHIL 2025 | PMLR 287 | verified |
| Simpson & Northrop, Environmetrics 2026 | 10.1002/env.70075 | verified |
| McVittie & Murphy, Environmetrics 2025 | 10.1002/env.70036 | verified |
| Varverakis, Michael, Trihinas, Future Internet 2026 | 10.3390/fi18100550 | verified |
| Shabanpour et al., 2026 | arXiv 2611.31575 | verified |
| Huang et al., 2026 | arXiv 2607.07951 | verified |
| Goswami et al., MOMENT, ICML 2024 | arXiv 2402.03885 | verified |
| Du et al., TSI-Bench | arXiv 2406.12747 | verified |
| Che et al., GRU-D, Sci. Rep. 2018 | — | [to verify] |
| Dorn & Guo, sharp bounds under the marginal sensitivity model, JASA 2022 | — | [to verify] |
| Coles 2001, *Statistical Modeling of Extreme Values* | — | not re-checked |
| Tran et al., CAMELSH, 2025 | see verification report | from report |
| Meyer et al., TSFM pretraining overlap | arXiv 2510.13654 | from report |
| The Forecasting Company, t0 | arXiv 2609.24559 | found in OpenAlex |
| Adler et al., ICLR 2026; Simeone 2026; Porto Brasil 2026; Yan et al. (BITS) 2026 | arXiv 2510.16060; 2602.10848; 2602.04751; 2609.33303 | not re-checked |
| Penmanshiel wind farm data (Zenodo 5946808), CC BY 4.0 | Zenodo record | verified |
| SKAB (waico/SKAB), GPL-3.0 | GitHub | verified |
| PhysioNet 2019 Sepsis Challenge; PhysioNet 2012 (open access) | physionet.org | verified (access) |

---

## 19. Decision log

Newest last. Each entry gives the date, the decision, the reason and who decided.

| Date | Decision | Reason | By |
|---|---|---|---|
| 2026-12-02 | Domain: TSFMs under realistic observation processes; sub-area 1 (value-dependent outages) | Verified gap; fits Kaggle compute | Pushkar |
| 2026-12-03 | Commit to all three pillars (audit + theory + method) | ICML needs a strong contribution | Pushkar |
| 2026-12-03 | Merge notes into `plan.md`; archive older notes; no new planning files | One source of truth | Pushkar |
| 2026-12-03 | Correct the claim "the tail is not identifiable from the series alone": it depends on failure dynamics | The pre-outage value can act as a shadow (now T7a/b) | Claude |
| 2026-12-03 | H1/H5 primary metric 0.99 → 0.9 pinball (peak-only plan) | Only Chronos-2 and t0 output > 0.9 | Claude |
| 2026-12-03 | Trained baseline required; masks stored as files | Trained LSTMs beat zero-shot TSFMs in recent studies; RNG streams differ across environments | Claude |
| 2026-12-03 | Kaggle accounts A–F (= A1–A6) verified reachable: A1–A3 JSON credentials; A4–A6 KGAT tokens (Bearer only, since CLI 1.7.4.5 cannot read them). Credentials live outside the repo; keys never written to plan.md. Usernames moved to `configs/kaggle_accounts.local.yaml` (git-ignored) because the repo is public | Needed to split Kaggle jobs across accounts (Q5) | Pushkar (confirmed); usernames moved by Claude |
| 2026-12-03 | **Scope widened from peaks to all temporal MNAR.** Extremes stay as the most damaging case (H3, T3, TILT-tail) | Pushkar: "why limit to peaks, not whole MNAR". A general frame + mechanism taxonomy + identification theory is a stronger ICML paper; peaks alone risked a narrow-application verdict | Pushkar (asked), Claude (designed) |
| 2026-12-03 | Codename `blindpeak` → `mnarfm`; package `src/blindpeak` → `src/mnarfm` | Name matches the new scope; no code existed yet | Claude |
| 2026-12-03 | **Hypotheses replaced** (old peak-only H1–H5 → new H1–H7, E1–E4) before any data were seen | Scope change; rule 4 | Claude |
| 2026-12-03 | Method changed from ShadowTail (needs a shadow + fine-tuning) to **TILT** (training-free; the TSFM prior identifies π). ShadowTail survives as B2-shadow and B3 | Works for every dataset, not just those with shadows; the new identification result (T4–T6) is the stronger contribution | Claude |
| 2026-12-03 | Datasets: 12 real (8 domains; Tier R D1–D7 + Tier B D8–D12) + synthetic D0, small subsets | Pushkar: "extend to weather, finance, health, industry; multiple but small sets; you decide" | Claude (delegated) |
| 2026-12-03 | Rejected from the ChatGPT list: MIMIC-IV, HiRID (credentialed DUA, 75–130 GB), Electricity (pretraining leakage), Jena Weather (duplicate of Weather), ETTh2/m2 (same family) | Licence, leakage, duplication | Claude |
| 2026-12-03 | Models: 6 core TSFMs (Chronos-2, TimesFM 2.5, TiRex, t0, Moirai 2.0, Toto 2.0 with a Sundial fallback) + imputation FMs (TS-ICL, MoTM, TabPFN-TS) + MNAR specialists | Pushkar asked for more models; the ChatGPT notes suggested 6 TSFMs | Claude (delegated) |
| 2026-12-03 | Compute policy: the laptop holds no raw data or weights; CPU on GitHub Actions; GPU on 6 Kaggle accounts; data on Kaggle Datasets; masks/metrics on GitHub Releases | Pushkar: minimise local downloads; use GitHub and Kaggle | Pushkar |
| 2026-12-03 | Repo pushed to github.com/pushkar1887/icml_1 (public). PDFs, data, weights, credentials, `*.local.*` and `c/` are git-ignored | Pushkar asked to upload; PDFs are copyrighted and the repo is public | Pushkar (upload), Claude (ignore rules) |

---

## 20. Run log

**Template.** Copy it for every run, newest at the bottom, and add a row to the index.

```
### R### — <short title>
- Date / stage / who: 2026-12-xx / S? / Pushkar or agent name
- Where: GitHub Actions (workflow + run URL) | Kaggle account A? (GPU type) | laptop
- How: command or notebook path + git commit hash
- Config: configs/<file>.yaml (key params: datasets, models, mechanisms, rate, seeds, L, H)
- Runtime / cost: wall time, GPU-hours
- Outputs: Release R### / Kaggle output / results/tables/...
- Result: key numbers (with CIs)
- What it means: which hypothesis or gate it supports or refutes; decision taken
- Problems / surprises:
- Next:
```

**Index**

| Run | Date | Stage | What | Where | Outcome |
|---|---|---|---|---|---|
| — | — | — | No runs yet | — | — |
