# When Missingness Is Information: Time-Series Foundation Models under MNAR

**Project report for mentor review** · Pushkar · 12 December 2026

| | |
|---|---|
| Working title | *When Missingness Is Information: Diagnosing and Correcting MNAR in Time-Series Foundation Models* |
| Target venue | ICML 2027 main track (abstract ≈ 14 Jan 2027, full paper 22 Jan 2027) |
| Current stage | Full audit (S3) finished on 10 Dec 2026; next is a review gate to choose the framing and the correction method |
| Code | https://github.com/pushkar1887/icml_1 (public) |

---

## 1. Problem

Time-series foundation models (TSFMs) such as Chronos-2, TimesFM, TiRex and Moirai are used zero-shot
to fill in and forecast sensor, clinical and financial data. In real data, values often go missing
**because of the value itself**:

- river gauges are destroyed at flood peaks;
- anemometers break in hurricanes;
- glucose sensors only report "LO" or "HI" outside their range;
- wind turbines shut down in storms;
- doctors order tests when a patient looks sick;
- markets halt in crashes.

This is **missing not at random (MNAR)**. A TSFM treats a gap as "no information", which is only
correct when data go missing for reasons unrelated to the values (MCAR or MAR). Under MNAR the gap
itself carries information: a missing river reading is more likely to be a high one.

Every published robustness test of these models deletes data at random. So nobody knows how wrong
TSFMs are under MNAR, why, or whether a frozen model can be corrected without retraining. This
project measures the effect across 8 domains, explains it with theory, and prepares a training-free
correction.

---

## 2. Prior work: key papers

| Group | Paper (venue) | What it does | What we take from it |
|---|---|---|---|
| TSFM and FM imputation | MOMENT (ICML 2024) | Tests a TSFM on random length-8 gaps | Shows current practice: random masking only |
| | MoTM (TMLR 2026) | Zero-shot imputation FM, 33 datasets, random gaps | Imputation protocol; baseline |
| | TS-ICL (NeurIPS 2026) | Zero-shot imputation FM, same protocol as MoTM | Imputation protocol; baseline (run) |
| | SensorFault-Bench (NeurIPS 2026 E&D) | 8 sensor faults on Chronos-2; gaps are value-independent | Positioning; shared turbine (D5) and ETTh1 (D8) |
| Deep MNAR methods | not-MIWAE (ICLR 2021) | VAE with a self-masking model | Baseline |
| | GINA (NeurIPS 2021) | Identifiable generative model under MNAR | Structure of an identification result |
| | DMM (IJCAI 2025) | MNAR time-series imputation with latent causes | Baseline |
| Identification theory | Mohan & Pearl (JASA 2021); Nabi et al. (ICML 2020) | Graph criteria; self-masking cannot be identified from the graph alone | Why outside information is needed |
| | Miao et al. (2015/2016) | Shadow variables identify MNAR | Alternative identification route |
| Closest neighbours | ImputeLLM (Applied Energy 2026) | Fine-tuned GPT-2 imputer tested under MNAR (HVAC) | Nearest miss: MNAR, but not a zero-shot TSFM and no identification |
| | Chen et al. (2026) | AI predictions used as weak shadows for partial identification | Closest idea conceptually; must cite and differentiate |

Main baselines are taken from peer-reviewed work only; preprints appear as secondary rows.

**The key observation from the literature (28 papers coded):** no paper tests zero-shot TSFMs under
value-dependent missingness. That empty cell is this project.

---

## 3. Gaps

| ID | Gap | Our answer |
|---|---|---|
| G1 | No zero-shot TSFM has been tested under value-dependent missingness | Audit of 8 models under 11 missingness mechanisms |
| G2 | No account of *why* TSFMs fail under MNAR | Theory separating three failure causes (§5) |
| G3 | MNAR methods either lack identification or need a model trained on the target data | A pretrained TSFM as the extra information (§5) |
| G4 | No training-free MNAR correction for frozen foundation models | Correction method (to be decided at the review gate) |
| G5 | Evaluation flaws make MNAR effects invisible | Matched-target protocol (§9) |
| G6 | Real MNAR is rarely tested, never across domains | 7 datasets with recorded real-world MNAR (§6) |

**Evaluation errors in prior work, and what we do instead**

| Error in prior work | Our countermeasure |
|---|---|
| "Robust to missing data" means random masking | 11 mechanisms, each compared with random masking at the same rate |
| Average-error metrics only (RMSE, MAE) | Signed bias, calibration and tail metrics alongside the averages |
| Outage windows dropped from scoring | The gaps themselves are scored |
| MNAR vs MCAR confounded by target difficulty | Matched targets: same forecast windows, same number of hidden points |

---

## 4. Research questions and hypotheses

**Main question.** When values go missing because of what they are, how and why do TSFMs fail, and
when can a frozen TSFM be corrected without retraining?

| ID | Question |
|---|---|
| RQ1 (measure) | At matched missing rates and targets, does MNAR context hurt forecasts more than random gaps, and are imputations of MNAR gaps biased? |
| RQ2 (explain) | Which failure modes cause it: selection bias, normalisation contamination, or tail truncation? |
| RQ3 (identify) | When can a frozen TSFM's prior (or a lag, a shadow variable, a known threshold) identify the mechanism? |
| RQ4 (correct) | Can the gap be recovered without retraining, across mechanisms and domains? |
| RQ5 (robustness) | How does a correction degrade when the mechanism or the TSFM prior is wrong? |
| RQ6 (downstream) | Does bias inside the gaps carry into forecasts after the gap? |

**Hypotheses**

| ID | Hypothesis | What it would show |
|---|---|---|
| H1 | MNAR context hurts forecasts more than random gaps at the same missing rate | The *mechanism* matters, not just how much is missing |
| H2 | TSFM imputations of MNAR gaps are biased in the direction the theory predicts | Theory T1 explains the failure, not just describes it |
| H3 | Average metrics hide the damage in the tail | Standard benchmarks under-report the problem |
| H4 | Distorted normalisation statistics are a real, TSFM-specific cause | A cause specific to how TSFMs scale their input |
| H5–H7 | Correction hypotheses | Pending the choice of correction method |

Thresholds for each hypothesis were frozen before the runs.

---

## 5. Theory (brief)

**Missingness mechanisms studied.** All are calibrated to the same missing rate (main: 10% and 30%).

| Class | Mechanism | Real-world example |
|---|---|---|
| Random (control) | M0 random points, M0b random blocks, M0c depends on the last recorded value | Packet loss, maintenance |
| Censoring | M1: values beyond a known threshold are hidden | Glucose sensor "HI/LO" |
| Self-masking | M2a: high (or low) values are more likely to be hidden; M2b: a high value triggers an outage that lasts a while; M2c: damage builds up over time | Gauge destroyed at the flood peak; turbine storm shutdown |
| Latent | M3: a hidden regime causes both the values and the gaps | Traffic incidents, storms |
| Informative sampling | M5: values are recorded when they look abnormal | Clinical lab tests |
| Real | Gaps recorded in the data themselves | Datasets D1–D7 |

**Why models fail: three theorems**

- **T1, blind-spot bias.** Any model that treats a gap as "no information" has a bias that more
  pretraining cannot remove. Its size is set by how strongly the value drives its own missingness:
  `bias = −Cov(y, π(y,h) | h) / P(missing | h)`, where π is the probability that a value is recorded.
  When high values are hidden, the model fills them in too low.
- **T2, normalisation contamination.** TSFMs scale their input by statistics of the recorded values.
  If high values are hidden, the recorded scale is too small, and the forecast inherits the error.
- **T3, tail lightening.** The recorded tail looks lighter than the true tail, and models with a fixed
  top quantile cannot put enough probability where the hidden values are.

**Identification (T4–T6).** MNAR is normally not identifiable without outside information. A pretrained
TSFM supplies it: the model has learned what *complete* series look like, so comparing what it expects
with what was actually recorded reveals which values tend to go missing. T5 bounds the cost when the
model's prior is wrong; T6 gives bounds when it is only partly trusted.

T1–T5 were checked numerically on synthetic data before any real experiment; proofs are still to be
written.

---

## 6. Datasets

13 datasets: 1 synthetic and 12 real, across 8 domains. Each is a small subset (tens of entities) to fit
the compute budget.

- **Tier R (D1–D7): real-world MNAR.** These are the differentiator; no competing paper has them.
- **Tier B (D8–D12): standard benchmarks**, so results can be compared with prior work.
- **D0: synthetic**, where the true mechanism is known, used to check the theory.

| ID | Tier | Domain | Dataset | Size used | Real MNAR in the data |
|---|---|---|---|---|---|
| D0 | — | Synthetic | AR, VAR, GARCH, regime-switching series | 2,000 series | Known by construction |
| D1 | R | Hydrology | CAMELSH hourly streamflow + USGS | 200 basins | Gauges lost at flood peaks (e.g. Hurricane Helene 2024) |
| D2 | R | Air quality | EPA AQS hourly PM2.5, California | 60 monitors | Readings missing on wildfire smoke days |
| D3 | R | Coastal | NOAA water level, Gulf/Atlantic | 30 stations | Gauges lost in storm surges (Sandy 2012, Ian 2022) |
| D4 | R | Weather | NOAA hourly wind and pressure, hurricane coast | 40 stations | Anemometers fail at peak wind |
| D5 | R | Wind energy | Penmanshiel wind-farm SCADA | 14 turbines | Storm shutdowns and downtime |
| D6 | R | Health (ICU) | PhysioNet 2019 Sepsis | 3,000 patients | Vitals measured when the patient looks sick |
| D7 | R | Health (glucose) | AZT1D continuous glucose monitoring | 25 patients | Sensor LO/HI range limits |
| D8 | B | Energy | ETTh1 + ETTm1 | 7 channels | No |
| D9 | B | Weather | Jena Weather | 21 channels | No |
| D10 | B | Finance | Exchange rates + GOOG stock | 8 + 6 channels | No (halts simulated) |
| D11 | B | Traffic | PEMS-BAY | 50 sensors | Partly (detector failures) |
| D12 | B | Industry | SKAB valve sensors | 8 sensors | No |

**Leakage control.** Datasets that may appear in the models' pretraining are flagged. Tier R is built
from raw sources with recent test periods, and D1 includes a period after the models were released.

---

## 7. Models

**Inclusion rules:** the model accepts missing input natively (or we document how it fills gaps),
outputs quantiles or samples, runs on a Kaggle T4 GPU, and its licence allows research use.

| Model | Peer-reviewed family? | How it handles missing input | Role |
|---|---|---|---|
| Chronos-2 | No (tech report; Chronos family TMLR 2024) | Mask + statistics from recorded values only | Core |
| TimesFM 2.5 | Yes (family ICML 2024) | Linearly interpolates gaps before the model | Core |
| TiRex | Yes (NeurIPS 2025) | Gaps set to 0 + mask | Core |
| Moirai 2.0 | Yes (family ICML 2024) | Running-mean fill + mask | Core |
| Sundial | Yes (ICML 2025) | No missing-value support; we interpolate first | Core |
| t0 | No (2026 preprint) | Mask + raw zeros | Core |
| Chronos-3 | No (released Dec 2026) | Mask + statistics from recorded values | Extra row |
| TS-ICL | Yes (NeurIPS 2026) | Drops missing points from its context | Imputation FM (gap filling only) |

How a model handles missing input matters here: interpolating, zero-filling and masking each react
differently when the hidden values are systematically high.

**Excluded:** MOMENT (needs a trained head; hides 8 steps per missing point), Time-MoE (needs pre-filled
input; point forecasts only), TimesFM 3.0 and TiRex-2 (non-commercial weights or no T4 support).

---

## 8. Baselines

Main baselines are peer-reviewed only; preprints are secondary rows.

| Group | Methods | Task | Status |
|---|---|---|---|
| Simple | Linear interpolation, seasonal naive, last value carried forward, mean | Both | Run (linear interpolation since S2) |
| Imputation foundation models | TS-ICL (NeurIPS 2026); MoTM (TMLR 2026) | Gap filling | TS-ICL run; MoTM reported numbers only (weights not public) |
| MNAR specialists (trained per dataset) | not-MIWAE, DMM, GINA, DiffPuter; PRDIM (secondary) | Gap filling | Planned (S6); PRDIM reported numbers only (no code) |
| Time-series imputers (trained per dataset) | SAITS, BRITS, CSDI, ImputeFormer | Gap filling | Planned (S6) |
| Trained forecasters with missing input | GRU-D, ChannelTokenFormer | Forecasting | Planned (S6) |
| Impute-then-forecast | Best imputer → same TSFM | Forecasting | Planned (S6) |
| Extreme-value | Per-entity censored GPD | Tail of gaps | Planned |

**Reference points** (the same TSFM, not other methods):

- the TSFM as-is, the main thing being audited;
- the TSFM given the full, unmasked context: an oracle that shows how much damage there is to fix;
- the TSFM under random gaps at the same rate: the control that every MNAR result is compared with.

**Fairness:** trained baselines use the same data split and the same mask files, the authors' default
settings plus a small tuning search, and 3 seeds.

---

## 9. Evaluation setup

**Two tasks**

| Task | What the model does | Scored on |
|---|---|---|
| T-now (gap filling) | Fills in the hidden values inside the context | The hidden points |
| T-fc (forecasting) | Forecasts the next steps after a context with gaps | Fixed forecast windows |

**Matched-target design (the core of the protocol).** For forecasting, the MNAR mask and the random
mask hide the *same number* of points in the *same* context, and both are scored on the *same*
forecast windows. Only the mechanism differs, not the missing rate and not the targets. For gap
filling, MNAR hides harder points by definition, so raw errors are not comparable; instead we check
calibration, where the theory predicts the exact distortion.

**Metrics**

| Question | Metrics |
|---|---|
| Accuracy | Weighted quantile loss (WQL), MAE, RMSE |
| Bias and calibration | Mean signed error on hidden points, PIT (calibration of the predictive distribution), 80% interval coverage |
| Tail | 0.9 quantile loss on extreme windows |

**Statistics.** Paired comparisons on identical targets; 95% confidence intervals from a bootstrap that
resamples whole entities (stations, patients, turbines) or blocks of time for single-series datasets;
3–5 mask seeds; Holm correction across models.

---

## 10. Stages and progress

| Stage | Goal | Where it is |
|---|---|---|
| S0 Setup | Pipeline, datasets, every model running on Kaggle | Done (4 Dec) |
| S1 Theory checks | Check T1–T5 numerically on synthetic data | Done (4 Dec) |
| S2 Probe | Is the effect real, on 3 datasets? | Done (4 Dec) |
| G2a Short review | Settle window counts and comparisons for the full audit | Done (5 Dec) |
| S3 Full audit | 12 datasets × 8 models × 11 mechanisms | Done (10 Dec) |
| **G2b Review** | **Choose the framing and the correction method** | **Now** |
| S4 Method | Build and test the correction | Not started |
| S5 Real MNAR | Analyse the recorded gaps in D1–D7 | Not started |
| S6 Baselines + robustness | Trained baselines, sensitivity sweeps | Not started |
| S7 Write | Figures, proofs, paper | Not started |

**Compute.** GPU work runs on Kaggle (6 accounts, 2 × T4 per session, 30 GPU-h per account per week);
CPU work runs on GitHub Actions. The full audit took about 127 Kaggle session-hours.

**Timeline.** Anything not running by 30 Dec is cut (pre-declared cut order: D7 → D4 → secondary
models → trained MNAR baselines first). Full draft by 12 Jan 2027, abstract ≈ 14 Jan, paper 22 Jan.

---

## 11. Findings so far

**Imputations are biased low, everywhere.** When high values are hidden, every model fills them in too
low: on all 12 datasets, for all 6 core models and TS-ICL. On three benchmark datasets (D8, D9, D11) the bias is
0.07–0.18 standard deviations; on streamflow (D1) 0.14–0.23; on the industrial valve data (D12) about
0.7. The theory (T1) predicts the direction and which settings are worse, but it under-predicts the size
by a factor of about 1.3–1.7. Part of the remainder comes from the recorded history before the gap,
which is itself selected.

**Forecasts after MNAR gaps are worse on most datasets, but not all.** On 8 of 12 datasets (all seven
real-MNAR sets and D12), at least 4 of the 6 core models forecast worse after an MNAR context than after
random gaps at the same rate. On the four public benchmarks D8–D11 the effect is weak or absent. The
pattern depends on *which* values are informative: on traffic (D11), hiding high speeds (free flow)
does not hurt, while hiding low speeds (congestion) hurts by 23–44% for all six models. On streamflow,
hiding high flows hurts by 22–39%. One possible explanation, noticed after the fact and not yet tested:
the public benchmarks may be in the models' pretraining data, so memorised series could fill the gaps.

**Averages hide the damage in the tail.** On the datasets where this was computed (D1–D5), average error (MAE) rises by
2–33%, while the 0.9 quantile loss on extreme windows rises by 16–178%.

**Normalisation is a minor cause.** Replacing the distorted scale with the true scale removes only a
small share of the damage (at most about 12% for Moirai; for TiRex it makes things worse). The main
cause is the selection bias itself (T1), not how TSFMs normalise their input.

**Model rankings stay largely the same.** Ranking the models under random gaps and under MNAR gives
Kendall τ of 0.60–1.00, so MNAR hurts all models rather than reordering them.

**A correction has room to work.** An idealised correction that knows the true missingness mechanism
removes 40–69% (mean 51%) of the gap-filling bias on three benchmark datasets (D8, D9, D11). This is an upper bound for
what a practical, training-free correction could achieve.
