# Blind at the Peak — time-series foundation models when sensors fail at the extremes

> **This is the single living document for the project.** Every decision, design choice, experiment
> and result goes here. Older notes are frozen in `research/archive/` and are never edited.
> Humans and coding agents (Claude, Codex, Gemini) read this file first. See §0 for the rules.

| Field | Value |
|---|---|
| Project codename | `blindpeak` |
| Paper title (working) | *Blind at the Peak: Time-Series Foundation Models When Sensors Fail at the Extremes* |
| Proposed method name | **ShadowTail** |
| Target venue | ICML 2027 main track. Full paper due **2027-01-22 AoE**; abstract around **2027-01-14** (verify on icml.cc) |
| Current stage | **S0 Setup**. Nothing has been run yet |
| Last updated | 2026-12-03 |
| Next action | Pushkar approves §8 models + §9 datasets (Q2, Q3), then build the S0 pipeline |
| Verification report | `research/reports/TSFM outage study datasets and models.md` (models, datasets, leakage, Kaggle limits; checked 2026-12-03) |
| Owner | Pushkar (decisions); agents (code and runs) |

---

## Contents

0. [Rules for humans and agents](#0-rules-for-humans-and-agents)
1. [Problem statement](#1-problem-statement)
2. [Research questions, hypotheses, kill rule](#2-research-questions-hypotheses-kill-rule)
3. [Contributions](#3-contributions)
4. [Evidence and gaps](#4-evidence-and-gaps)
5. [Setting and theory](#5-setting-and-theory)
6. [Method: ShadowTail (idea and architecture)](#6-method-shadowtail)
7. [Evaluation protocol: tasks, metrics, statistics, baselines](#7-evaluation-protocol)
8. [Models](#8-models)
9. [Datasets, shadow signals, splits, leakage control](#9-datasets)
10. [Pipeline flow](#10-pipeline-flow)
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
   mechanisms `M0…`, tasks `T-now`/`T-fc`, datasets `D0…`, risks `K1…`, decisions `Q1…`, runs `R001…`.
   Refer to these IDs in code comments, commit messages and the run log.
3. **Every run is logged.** After any run (local or Kaggle), add an entry to §20 using the template.
   This includes failed and killed runs. A run that isn't logged didn't happen.
4. **Thresholds are frozen.** The numbers in §2 were fixed before any data were seen. Changing them
   needs a dated entry in §19 with the reason.
5. **No silent changes.** If code deviates from §5–§12, update the section and log the decision in §19.
6. **Truth labels.** Mark claims as **[verified]** (checked against a source or a run),
   **[to prove]** (theory not yet written), or **[provisional]** (a choice not yet confirmed).
7. **Never** commit `data/` or model weights. Never put credentials in code or in this file.

---

## 1. Problem statement

### Plain-language version

Foundation models for time series (Chronos-2, TimesFM, TiRex and others) are used to forecast and
fill in sensor data. In the places where errors matter most, such as floods, storm surges, wildfire
smoke and dangerous glucose levels, sensors tend to break exactly when values are extreme. The data
that survive look calmer than reality. Every published robustness test of these models deletes data
at random and scores average error, so nobody knows how badly they under-predict the extremes when
the peaks are what went missing. We measure this, explain it with theory, and fix it using a second,
always-recorded signal (a "shadow"), such as rainfall for a river gauge.

### Abstract-length version

Time-series foundation models (TSFMs) such as Chronos-2, TimesFM 2.5 and TiRex are used zero-shot to
forecast and fill in sensor data, including where the cost of error sits in the extremes: river and
tide gauges in floods and storm surges, air-quality monitors in wildfire smoke. In these settings
sensors tend to fail when the value is extreme, so whether a value is missing depends on the value
itself (missing not at random, MNAR). Published tests of TSFMs under missing data mask values
independently of their size and report average errors, and the one TSFM study of environmental
extremes removes the outage windows from its evaluation. How TSFMs behave when data vanish at the
peaks is unknown.

We study this tail-informative outage setting.
- **(i)** Value-dependent outages make the recorded tail lighter than the true tail. Under power-law
  selection the tail index shrinks from ξ to ξ/(1+cξ); under faster-decaying selection the recorded
  tail becomes light.
- **(ii)** Whether the true tail can be recovered from the series itself depends on the failure
  dynamics:
  - If failure depends only on the current value, lagged values act as a shadow variable and recovery
    is possible.
  - If failure also depends on recent history, for example damage from a long high-flow period, it is
    not possible.
  - An always-recorded external shadow restores recovery in both cases.
- **(iii)** We measure the under-prediction of current TSFMs with a matched design that holds the
  prediction targets and the missing rate fixed and changes only the outage mechanism, scored with
  tail metrics.
- **(iv)** We propose ShadowTail. It gives a channel-mixing TSFM the shadow channel and fits a
  generalized Pareto tail with inverse-probability weights estimated from the shadow, which recovers
  the lost tail accuracy.

---

## 2. Research questions, hypotheses, kill rule

**Main question.** When sensor outages are caused by extreme values, how much do TSFMs under-predict
the extremes, and when can that bias be identified and corrected?

| ID | Question |
|---|---|
| RQ1 (measure) | With the same targets and the same missing rate, does value-dependent masking of the context degrade TSFM tail accuracy compared with random masking, and is the error a downward bias? |
| RQ2 (identify) | For which outage dynamics is the true tail recoverable from the target series alone, and does an external shadow restore recoverability when it is not? |
| RQ3 (correct) | Does ShadowTail recover the lost tail accuracy, and which part of it (shadow input, IPW, GPD head) is responsible? |

**Hypotheses.** These thresholds are frozen; see rule 4.

| ID | Hypothesis | Confirmed if | Tested in |
|---|---|---|---|
| H1 | Value-dependent outages hurt tail accuracy more than random outages at the same rate | For ≥ 3 of the 4 core TSFMs (§8) on ≥ 2 of 3 datasets, **0.9 pinball loss on extreme windows** (same targets) is higher under M2b than M0 at 10% missing; paired station-cluster bootstrap 95% CI excludes 0. (0.9, not 0.99, because only 2 of 4 models output 0.99; see §7.2 and the §19 entry of 2026-12-03) | S2, S3 |
| H2 | The error is a downward bias | Mean signed peak error (pred − true) is negative under M2b and more negative than under M0 (CI excludes 0) | S3 |
| H3 | Average metrics hide it | Relative increase in RMSE (all points) < half the relative increase in 0.9 pinball loss on extreme windows | S3 |
| H4 | Theory predicts which fix works | A lag-only correction removes ≥ 50% of the gap under M2a/M2b but < 25% under M2c; an external-shadow correction removes ≥ 50% under all three | S4 |
| H5 | ShadowTail recovers the gap | ShadowTail (B3) recovers ≥ 50% of the M2b−M0 gap in Chronos-2's 0.9 pinball loss on extreme windows on ≥ 2 datasets, without raising RMSE on clean data by > 5%; 0.99 pinball reported as secondary | S4 |
| E1 | Exploratory | Model rankings under M0 vs M2b (Kendall τ reported; no threshold, only 4–6 models) | S3 |
| E2 | Exploratory | Does TimesFM 2.5's input interpolation flatten peaks more than mask-aware models? | S3 |

**Kill rule (checked in S2).** If H1 fails at realistic outage rates (5–20%), meaning the CI includes
0 for most model–dataset pairs in the probe, the measurement story is dead and theory alone is not an
ICML paper. Stop and switch to the backup project
(`research/archive/backup-revisions/revision-aware-online-conformal-design.md`).

---

## 3. Contributions

Decided 2026-12-03 (Q1): **all three pillars.**

| ID | Contribution | What exactly | Why reviewers care |
|---|---|---|---|
| C1 | Audit + benchmark protocol | Outage mechanisms M0–M3 at matched rates, the matched-target design, tail metrics, 4–6 TSFMs on 3 datasets, a leakage table, released code | First evidence on TSFMs under value-dependent outages; fixes three evaluation flaws in prior work (§4.3) |
| C2 | Theory | T1 tail lightening; T2 light-tail collapse; T3 when the series alone suffices (lag shadow) and when it does not; T4 identification with an external shadow; T5 consistency of the IPW-GPD estimator | Turns "models fail" into "why they fail and when it is fixable" |
| C3 | Method: ShadowTail | Shadow channel as a covariate + shadow-estimated selection model + IPW-weighted GPD tail head, LoRA on Chronos-2; a training-free variant too | Theory-derived fix with a clean ablation ladder |

C1 alone would be a workshop paper. C1 + C2 is the minimum viable ICML paper; C1 + C2 + C3 is the
target.

---

## 4. Evidence and gaps

### 4.1 Evidence matrix

There are 20 papers, each coded on five properties. ✓ = yes, ◐ = partial, ✗ = no.

**The two key columns ("Depends on value" and "TSFM tested") are never both ✓.** That empty cell is
the paper.

| Paper | How gaps are made | Depends on value | Gaps at extremes | Tail metric | TSFM tested | Real outages |
|---|---|:-:|:-:|:-:|:-:|:-:|
| **TSFM papers** | | | | | | |
| MOMENT, ICML 2024 | random length-8 blocks | ✗ | ✗ | ✗ | ✓ | ✗ |
| Chronos-2, 2025 report | no robustness test | ✗ | ✗ | ✗ | ✓ | ✗ |
| Le Naour et al., TMLR 2026 | random points, 2–4 day blocks | ✗ | ✗ | ✗ | ✓ | ✗ |
| TS-ICL, 2026 | random points and blocks | ✗ | ✗ | ✗ | ✓ | ✗ |
| Adler et al., ICLR 2026 | none | ✗ | ✗ | ✗ | ✓ | ✗ |
| Simeone (ERCOT), 2026 | random, ≤ 20% | ✗ | ✗ | ◐ | ✓ | ✗ |
| BITS, 2026 | native gaps only | ✗ | ✗ | ✗ | ✓ | ◐ |
| Huang et al. (PM2.5), 2026 | gaps cut out | ✗ | ✗ | ◐ | ✓ | ✗ |
| Varverakis et al., Future Internet 2026 | random points/blocks, spikes | ✗ | ✗ | ✗ | ✓ | ✗ |
| **Missing-data papers** | | | | | | |
| not-MIWAE, ICLR 2021 | hide values above mean | ✓ | ✓ | ✗ | ✗ | ✗ |
| GINA, NeurIPS 2021 | self-masking at zero | ✓ | ✗ | ✗ | ✗ | ◐ |
| PRDIM, 2026 | logistic self-masking | ✓ | ✓ | ✗ | ✗ | ✗ |
| Cai et al. (DMM), IJCAI 2025 | synthetic MAR/MNAR | ✓ | ✗ | ✗ | ✗ | ✗ |
| Sunesh et al., 2026 | state-dependent blackouts | ✓ | ✗ | ◐ | ✗ | ✓ |
| TSI-Bench, 2024 | point, subsequence, block | ✗ | ✗ | ✗ | ✗ | ✗ |
| Toye et al., CHIL 2025 | thresholds at both tails | ✓ | ✓ | ✗ | ✗ | ✗ |
| Shabanpour et al., arXiv 2611.31575 | uniform random channel failure | ✗ | ✗ | ✗ | ✗ | ✗ |
| **Extreme-value statistics papers** | | | | | | |
| Simpson & Northrop, Environmetrics 2026 | assumes non-informative | ✗ | ✗ | ✓ | ✗ | ✓ |
| McVittie & Murphy, Environmetrics 2025 | top ~25% of maxima removed in simulation | ✓ | ✓ | ✓ | ✗ | ◐ |
| Porto Brasil, 2026 | MCAR only | ✗ | ✗ | ◐ | ✗ | ✗ |

Notes:
- McVittie & Murphy use real wave data but delete maxima deliberately, so "real outages" is ◐.
- Coverage is 20 papers, not exhaustive. Re-run the competitor search in the week before submission
  (§14).

### 4.2 The gaps

| ID | Gap | Evidence (details in `research/archive/02-subarea1-mnar-outages-reading.md`) | Our answer |
|---|---|---|---|
| G1 | No TSFM has been tested with value-dependent outages | **Random masking only:** MOMENT, Le Naour et al., TS-ICL, Simeone, Varverakis et al. Varverakis et al. test Chronos-2, TimesFM-2.5 and TiRex, and their limitations state that value-conditional missingness was not evaluated.<br>**No test at all:** the Chronos-2 report.<br>**Admitted as open:** Shabanpour et al. say outages correlated with hard conditions are untested | C1 audit |
| G2 | No tail metric under MNAR | **Average error only:** not-MIWAE, GINA, DMM, PRDIM, Toye, Sunesh. Varverakis et al. report ΔRMSE and 80% interval coverage.<br>**Tail quantities but no ML:** the EVT papers | C1 metrics (§7.2) |
| G3 | MNAR "handled" without identification | **No identifiability conditions:** not-MIWAE, PRDIM.<br>**Claims the mechanism can be picked by fit:** DMM, which Molenberghs et al. 2008 show is impossible from observed data alone.<br>**Needs auxiliaries:** GINA says it needs auxiliary variables.<br>**Unused here:** shadow-variable identification (Miao & Tchetgen Tchetgen 2016) has never been applied to time-series extremes or TSFMs | C2 (T3, T4) |
| G4 | EVT knows the problem but has no learned models | Simpson & Northrop assume non-informative missingness and name gauge damage in fast water as the open case. McVittie & Murphy are univariate and parametric, with no neighbours and no time dependence | C2 + C3 (GPD head inside a TSFM) |
| G5 | The TSFM extreme benchmark drops outages | Huang et al. split series at gaps longer than 2 h and do not interpolate, so failed-monitor windows are never scored | C1 (score inside outages; D2 revisits their setting) |

### 4.3 Common errors in prior work, and what we do instead

| # | Error | Who | Our countermeasure |
|---|---|---|---|
| E1 | "Robust to missing data" = random masking | MOMENT, Le Naour, TS-ICL, ERCOT, Varverakis | Mechanisms M1–M3 vs matched-rate M0 |
| E2 | Average-error metrics on a tail problem | All MNAR papers | Pinball 0.95/0.99, signed peak error, exceedance recall/F1, return-level bias |
| E3 | Circular evaluation (test masks come from the model's own selection family) | not-MIWAE, PRDIM | Every method is tested on mechanisms it does not assume; mismatch cells are reported |
| E4 | MNAR claimed without identification | not-MIWAE, PRDIM, DMM | Explicit assumptions (T3, T4) and a sensitivity analysis |
| E5 | Outage windows dropped from scoring | Huang et al. | Outage windows are the evaluation target |
| E6 | Fully observed benchmarks with synthetic masks that may be in TSFM pretraining | DMM, MOMENT | Leakage table plus test periods after model release (§9.4) |
| E7 | Imputation scored in isolation | Toye (self-admitted) | Score both nowcasting inside the outage and forecasts after it |
| E8 | Few seeds, weak baselines | DMM (3 seeds), Toye (untuned) | 5 mask seeds, station-cluster bootstrap, linear interpolation and censored-EVT baselines |
| E9 | Naive MNAR-vs-MCAR comparison is confounded (peaks are hard anyway) | Would affect any audit | Matched-target design (§7.1) |
| E10 | Known-threshold outages treated as unsolvable | Easy to overclaim | M1 is classified as censoring (solvable); claims are restricted to stochastic failure |

### 4.4 Which paper we use for what

| Paper | Role | Used in |
|---|---|---|
| Rubin 1976 | MCAR/MAR/MNAR definitions | §5.1 |
| Molenberghs et al. 2008 (JRSS-B) | Observed data cannot identify MNAR without extra structure | T3; critique of DMM |
| Miao & Tchetgen Tchetgen 2016 (Biometrika); Miao et al. arXiv 1509.02556 | Shadow-variable identification and estimating equations | T3, T4, ShadowTail stage A |
| Coles 2001 | GPD/GEV, return levels, threshold choice | §7.2 metrics, GPD head |
| Toye et al. CHIL 2025 | MCAR results don't transfer to MNAR; threshold-MNAR design; linear interpolation is a strong baseline | Motivation, M1 design, baseline |
| Sunesh et al. 2026 | Real blackouts; latent-state MNAR | M3 design, related work |
| Simpson & Northrop 2026 | EVT with missingness; names informative missingness as open | Motivation, EVT baseline |
| McVittie & Murphy 2025 | Censored-GEV likelihood for missing maxima | M1-aware baseline |
| Le Naour et al. TMLR 2026; TS-ICL 2026 | Foundation-model imputation state of the art (MCAR) | G1 evidence, optional baseline (TabPFN-TS) |
| Huang et al. 2026 | TSFMs on wildfire PM2.5, outages removed | G5 evidence; D2 revisits their setting |
| Varverakis et al. 2026 | Closest competitor: TSFMs under random degradation | G1 evidence; positioning |
| Shabanpour et al. 2026 | Random channel failures; correlated outages untested | G1 evidence; watch for follow-ups |
| MOMENT, Chronos-2, TimesFM, TiRex, Moirai, Toto | Models under audit | §8 |
| not-MIWAE, GINA, PRDIM, DMM, Chen et al. CIKM 2023 | Deep MNAR methods | G3 critique; not-MIWAE as an optional baseline |
| TSI-Bench / PyPOTS (SAITS, BRITS, CSDI) | Standard imputation baselines and tooling | §7.4 |
| Adler et al. ICLR 2026 | TSFM calibration on clean data only | Related work (calibration at extremes is open) |
| Meyer et al. 2025 (via Hyndman) | Pretraining overlap across TSFMs | §9.4 leakage protocol (citation to verify) |

---

## 5. Setting and theory

### 5.1 Notation

| Symbol | Meaning |
|---|---|
| `y_t` | Target sensor value at time t (true value, always exists) |
| `r_t` | Record indicator: 1 = recorded, 0 = missing |
| `h_t` | Recorded history before t |
| `z_t` | Shadow series. External (rainfall, satellite aerosol, …) or internal (lag `y_{t-1}`) |
| `π(y, h)` | Recording probability `P(r_t = 1 \| y_t = y, h_t = h)` |
| `ξ` | Tail index of `y` (bigger = heavier extremes); `ξ_obs` = tail index of recorded values |
| `u` | High threshold for exceedances (e.g. station 0.95 quantile) |

### 5.2 Outage mechanisms

All mechanisms are calibrated to the same overall missing rate ρ (5%, 10%, 20%).

| ID | Name | Definition | Recoverable from the target series alone? |
|---|---|---|---|
| M0 | MCAR points | Each `r_t = 0` independently with probability ρ | Yes (control) |
| M0b | MCAR blocks | Random contiguous blocks, matched rate (current TSFM practice) | Yes (control) |
| M1 | Known-threshold censoring | `r_t = 0` iff `y_t > L`, with L known | Yes: missing values are known to exceed L (censoring) |
| M2a | Memoryless self-masking | `P(r_t = 0) = 1 − π(y_t)`, independent across t, with π decreasing (logistic or power-law) | Yes, via the lag shadow `y_{t-1}` (T3a) **[to prove]** |
| M2b | Triggered outage with repair time | Onset with probability `1 − π(y_t)` while recorded; duration ~ geometric or log-normal, independent of y | Yes, via the pre-onset value (T3a) **[to prove]** |
| M2c | Stress-accumulation failure | Onset probability depends on `y_t` **and** recent history (e.g. hours above u in the last k steps) | **No** (T3b); needs an external shadow **[to prove]** |
| M3 | Latent-state outages | Failure depends on an unobserved state correlated with extremes (as in Sunesh et al.) | No in general |
| M-real | Real outages | Recorded failures in D2/D3, scored against proxy truth | n/a |

**Primary mechanism for H1–H3: M2b.** It is the most realistic: the sensor breaks at a peak and
stays down until repaired.

### 5.3 Theory results to prove (C2)

Status codes: `idea` → `sketch` → `written` → `checked numerically (S1)`.

| ID | Statement (informal) | Status | Tool | Numerical check |
|---|---|---|---|---|
| T1 | **Tail lightening.** If y has a regularly varying density with tail index ξ and π(y) is regularly varying with index −c, then recorded values have tail index `ξ_obs = ξ/(1 + cξ)`. Corollary: the recorded 1/p return level under-estimates the true one by a factor growing like `p^{-(ξ − ξ_obs)}` | sketch (exact for pure Pareto + power-law selection) | Karamata, products of regularly varying functions | S1: simulate Pareto/GPD + selection; Hill estimator vs formula |
| T2 | **Light-tail collapse.** If π decays faster than any power (e.g. logistic, as used by not-MIWAE/PRDIM), the recorded tail is in the Gumbel domain (`ξ_obs = 0`) whatever ξ is | idea | von Mises conditions | S1: Hill → 0 |
| T3a | **The series can be its own shadow.** Under M2a/M2b, if failure depends only on the current value, the pre-outage value `y_{t-1}` satisfies the shadow condition (associated with `y_t`; independent of `r_t` given `y_t`), so π and the tail are identified under a completeness condition | idea | Miao & Tchetgen Tchetgen 2016 | S1: GMM with the lag recovers c |
| T3b | **…but not always.** Under M2c the lag is no longer a valid shadow; there exist two (ξ, π) pairs with identical recorded-data laws | idea | Construction as in Molenberghs et al. 2008 | S1: two parameter sets, same recorded law |
| T4 | **External shadow restores identification.** If `z ⊥ r \| y, h` and `p(y \| z, h)` is complete, then π and the full law of y (including ξ) are identified, under M2a–M2c | idea | Miao & Tchetgen Tchetgen 2016; Miao et al. 2015 | S1: GMM with z recovers (ξ, c) |
| T5 | **IPW-GPD consistency.** The GPD fitted to recorded exceedances with weights `1/π̂` is consistent for (σ, ξ) when π̂ is consistent | idea | M-estimation with an estimated nuisance | S1 + S4 |

Stretch: extend T1/T4 to stationary β-mixing series with an extremal index.

---

## 6. Method: ShadowTail

### 6.1 Idea in one paragraph

The theory says three things. Outages bias the recorded tail downward (T1/T2). A shadow signal makes
the bias identifiable (T3/T4). Once the recording probability π is known, inverse-probability
weighting removes the bias in the tail fit (T5). ShadowTail implements exactly that:
- **Stage A:** estimate π from recorded data plus the shadow (a tiny problem, solved on CPU).
- **Stage B:** fine-tune a channel-mixing TSFM that sees the shadow channel, with an extreme-value
  (GPD) output head trained under IPW weights.

### 6.2 Architecture

```
            target y (NaN in outages) + record mask r      shadow z (always recorded,
                         │                                  past AND during outage/horizon)
                         ▼                                              │
   ┌──────────────────────────────────────────────────────────────┐   │
   │ Chronos-2 backbone (frozen weights + LoRA adapters)           │◀──┘ as covariate channel
   │ group attention mixes the target and shadow channels          │     (known-future covariate)
   └──────────────────────────────────────────────────────────────┘
                 │ hidden states for target horizon tokens
        ┌────────┴──────────────────────┐
        ▼                               ▼
  native quantile head            GPD tail head (new, small MLP)
  q_τ for τ ≤ 0.90                σ_t = softplus(·), ξ_t = 0.5·tanh(·)
  (threshold u_t := q_0.90)       tail quantiles: q_τ = u_t + σ_t/ξ_t · [((1−τ)/0.1)^(−ξ_t) − 1]
        └────────────┬──────────────────┘
                     ▼
        spliced predictive quantiles (0.05 … 0.995)

  Training loss (recorded target points only, as in real deployment):
     L = Σ_i  w_i · [ pinball(q_τ ≤ 0.9) + 1{y_i > u_i} · GPD_NLL(y_i − u_i; σ_i, ξ_i) ]
     w_i = min(1/π̂(y_i, h_i), w_max)          ← π̂ from Stage A

  Stage A (CPU, before training): estimate π_θ by shadow-variable GMM
     moment conditions: E[ (r_t / π_θ(y_t, h_t) − 1) · g(z_t, h_t) ] = 0,  g = (1, z, z², …)
```

Exact LoRA target modules, rank and learning rate are set after model checks (§8) and the S4 pilot.

### 6.3 Method ladder (also the ablation)

| ID | Variant | Training | Tests |
|---|---|---|---|
| B0 | Zero-shot TSFM, target only | none | The audit baseline (C1) |
| B1 | Zero-shot Chronos-2 + shadow as covariate | none | Does information alone fix it? |
| B2 | B1 + training-free tail recalibration: IPW-GPD fitted to recorded exceedances, replacing quantiles above 0.9 | CPU only | Does the theory-based correction work without fine-tuning? |
| B2-lag | B2 using the lag shadow instead of the external shadow | CPU only | H4: works under M2a/M2b, fails under M2c |
| B3 | **ShadowTail** (LoRA + GPD head + IPW) | GPU (T4) | Full method (H5) |
| B3−IPW / B3−GPD / B3−shadow | B3 with one component removed | GPU | Which part matters |
| B4 | Oracle: B3 trained on true values including outages | GPU | Upper bound (semi-synthetic only) |

### 6.4 Known risk to the method's novelty

If the shadow is very strong (e.g. rainfall predicts flow almost perfectly), B1 may close most of the
gap and the IPW/GPD parts look unnecessary. We control this with a **shadow-strength sweep**: add
noise to z so that corr(y, z) is 0.9, 0.7, 0.5 or 0.3. The theory predicts that IPW and GPD matter
more as the shadow weakens. This is a result either way.

---

## 7. Evaluation protocol

### 7.1 Tasks and the matched-target design

| ID | Task | Input | Predict | Scored on |
|---|---|---|---|---|
| T-now | Outage nowcasting | Context up to outage onset t0 (earlier history masked by the same mechanism) + shadow during the outage | y over the outage `[t0, t1]` | Outage windows |
| T-fc | Forecasting after outages | Context of length L with outages (mask on the context only) | Next H steps | Fixed forecast windows |

**Matched-target rule.** Comparisons between mechanisms use the same targets and the same missing
count per window. Only the context mask changes.
- **T-fc:** identical forecast origins and windows for every mechanism. The context mask is drawn by
  M2x, then M0 drops the **same number** of points uniformly in the same context. Matching is per
  window, not just globally.
- **T-now:** identical outage windows `[t0, t1]` from M2x. The comparison varies only how the earlier
  history is masked: (a) by M2x, (b) by M0 at the same count, (c) not masked. (a) − (b) isolates the
  effect of losing past extremes.

Forecast origins are stratified into **extreme windows** (the target window contains `y > q_0.99` of
that station) and **normal windows**. Results are reported for both.

### 7.2 Metrics

**Constraint [verified]:** only Chronos-2 and t0 output quantiles above 0.9 (21 levels, 0.01–0.99).
TiRex, TimesFM 2.5, Moirai 2.0 and Toto 2.0 stop at 0.9. Chronos-Bolt silently returns its 0.9 value
when asked for 0.95/0.99. Therefore:
- the **shared** tail metric across all models is 0.9 pinball loss on extreme windows, plus signed
  peak error;
- 0.95/0.99 metrics are reported only for models that output them natively (Chronos-2, t0,
  ShadowTail).

The fact that most TSFMs cannot express a 0.99 quantile is itself a finding, and motivates the GPD
head.

| Metric | Definition | Why |
|---|---|---|
| Pinball loss at τ = 0.9 (all models) and τ ∈ {0.95, 0.99} (models that output them) | `ρ_τ(y − q_τ)`, averaged over targets in extreme / normal windows | Primary tail metric (H1) |
| Tail coverage | Fraction of `y ≤ q_τ`, which should be ≈ τ | Calibration at extremes |
| Signed peak error | `max_t q_0.5,t − max_t y_t` within the window | Direction of bias (H2) |
| Exceedance recall / F1 | Detect `y > u_s` (station threshold, e.g. q_0.99 or the official flood stage) using `q_0.5 > u_s` | Operational alarm quality |
| Return-level bias | GPD fitted to predictions vs truth; bias of the 1/p level | Links to T1 |
| MAE, RMSE, WQL/CRPS | Standard average metrics | H3: show they hide the effect |

### 7.3 Statistics

- 5 mask seeds per configuration.
- Metrics computed per station, then paired differences (mechanism A − B) on the same targets.
- 95% CI by **station-cluster bootstrap** (B = 2000), resampling stations. Spatially nearby stations
  are blocked by basin/region (D1) or county (D2).
- Report mean ± CI. Use Holm correction when claiming significance across models.

### 7.4 Baselines

| Group | Baselines |
|---|---|
| Simple | Linear interpolation + seasonal naive; LOCF |
| Trained recurrent (**required**) | LSTM with the shadow (precipitation / smoke / tide) as input, trained per dataset on train stations × train years (NeuralHydrology-style for D1). Every 2025–2026 streamflow and wildfire-PM2.5 study reviewed found trained LSTMs ahead of zero-shot TSFMs, so reviewers will ask for this |
| EVT | Per-station censored GPD/GEV (M1-aware, as in McVittie & Murphy) |
| Deep imputers (T-now) | SAITS, BRITS via PyPOTS; CSDI if time allows |
| Deep MNAR | not-MIWAE (optional; only if time allows) |
| TSFMs | §8 list, zero-shot |

---

## 8. Models

Facts checked on 2026-12-03 from repos, model cards and configs; sources are in the verification
report. Status: **proposed, awaiting Pushkar's OK (Q3).**

**Inclusion rules:**
1. The model accepts missing context natively, or we document exactly how it fills gaps.
2. It outputs quantiles (≥ 0.9) or samples.
3. It runs on a Kaggle T4/P100.
4. The licence allows research use.

### 8.1 Core audit set (the "4 core TSFMs" in H1)

| Model | How it sees missing input | Covariates | Quantiles | Licence | Fine-tuning | T4 notes | Role |
|---|---|---|---|---|---|---|---|
| **Chronos-2** (`amazon/chronos-2`) | Native NaN mask | Past + known-future (`past_covariates`, `future_covariates`) | 0.01–0.99 (21 levels) | Apache-2.0 | Official LoRA: `pipeline.fit(finetune_mode="lora")` (chronos-forecasting ≥ 2.2.0) | No bf16 on T4, so it trains in fp32; use a smaller batch | Audit + **ShadowTail backbone** + B1 |
| **t0-gamma** (The Forecasting Company) | Native NaN | Past + known-future (a NaN in a future covariate is read as 0, so fill first) | 0.01–0.99 | Apache-2.0 | LoRA notebook provided | Not yet tested | Audit + second covariate model for B1 |
| **TiRex** (NX-AI, ~35M) | Native NaN | None | 0.1–0.9 | Free for research (commercial limit over €100M revenue) | No official path | Fast CUDA kernels need Ampere; use `backend="torch"` | Audit (small, fast, strong) |
| **TimesFM 2.5** (Google, 200M) | Accepts NaN but **fills it by linear interpolation**; the model never sees the gap | XReg only (separate linear model, needs JAX) | 0.1–0.9 | Apache-2.0 | Official LoRA example (PEFT) | `torch.compile` default may fail on P100; disable it | Audit; represents the "interpolate-then-forecast" family |

### 8.2 Optional (add in S3 if the environment works)

| Model | Why optional |
|---|---|
| Moirai 2.0 | Native NaN; 0.1–0.9; licence CC-BY-NC (research OK); package pins `torch<2.5`, so it needs a separate notebook environment |
| Toto 2.0 | Native NaN; 0.1–0.9; needs Python ≥ 3.12 and an unusual torch pin; no fine-tuning |
| Chronos-Bolt-base | Native NaN, cheap; but 0.1–0.9 only and the same family as Chronos-2 |

### 8.3 Excluded, and why

| Model | Reason |
|---|---|
| MOMENT | Forecasting needs a trained head (not zero-shot); patch-level masking (one NaN hides 8 steps); point output |
| Sundial, Time-MoE | Need pre-imputed input (we would be testing the imputer) |
| TabPFN-TS | Drops NaN rows; default weights are non-commercial; cloud mode sends data off-machine |
| TimesFM 3.0, TiRex-2 | 3.0 has non-commercial weights; TiRex-2 cannot use T4/P100. Revisit for the camera-ready |

**Environment rule:** one Kaggle notebook environment per model family. Pin exact versions in
`notebooks/kaggle/<model>.ipynb` and record them in `env.json` for every run.

---

## 9. Datasets

Facts checked on 2026-12-03; sources are in the verification report. Status: **proposed, awaiting
Pushkar's OK (Q2).**

### 9.1 Choice

| ID | Dataset | Role | Shadow z (always recorded) | Real outages + proxy truth | Why |
|---|---|---|---|---|---|
| D0 | Synthetic AR processes with GPD innovations | S1 theory checks | Synthetic, controlled corr(y, z) | n/a | Known ξ, π, c |
| **D1** | **CAMELSH**: hourly US streamflow, 9,008 basins (5,767 with observed flow), 1980–2024, CC BY 4.0 (Tran et al. 2025). Recent data 2025–2026 from the new USGS Water Data API | **Main** semi-synthetic benchmark; theory-predicted experiments (H4); shadow-strength sweep | Basin precipitation (hourly forcing); National Water Model simulated flow as a second shadow, **only if it is the open-loop product** (K10) | Case study: Nolichucky River at Embreeville TN (USGS 03465500) destroyed at the Helene peak 2024-09-27; French Broad at Asheville (03451500) survived as a control; Harvey 2017 (2,123 high-water marks) | Heavy-tailed floods, thousands of gauges, rainfall is a natural external shadow, licence is clean |
| **D2** | **EPA AQS hourly PM2.5** (parameter 88101), California, 2017–2025; per-year national zips of 32–75 MB. AQS API null-reason codes (AV power failure, AN malfunction, BK logger offline) | Semi-synthetic + **real outage analysis**: do recorded gaps cluster at smoke peaks? Revisits Huang et al. (G5) | HRRR-Smoke modelled near-surface smoke (public archive) for fire seasons; NOAA HMS smoke polygons (daily); distant monitors on other power grids | Camp Fire 2018 (CARB: a Paradise monitor stopped when power was cut); null-coded hours from the API | Direct test of the G5 flaw; real outage causes are recorded |
| **D3** | **NOAA CO-OPS hourly water levels**, ~40 Gulf/Atlantic stations, 1996–2025 (`noaa_coops`, 1 year per request) | Light semi-synthetic + real-outage case study | Astronomical tide prediction (always available) + distant gauges | Sandy Hook NJ 8531680 (Sandy 2012, failed before the peak), Naples FL 8725110 (Ian 2022, "incomplete data"); proxy truth from USGS STN high-water marks / NWS peak estimates; Cedar Key (Helene 2024) survived as a control | Documented failures at surge peaks |

**Not used, and why:**
- PurpleAir as a shadow or as truth: derived data can't be published freely under its licence.
- GOES AOD as a shadow: thick smoke is flagged as cloud, so it also drops out at extremes.
- GESLA 4.1: 69 GB unzipped; CO-OPS is enough.
- Caravan: daily only. CAMELS-US daily is the fallback if CAMELSH access fails.

### 9.2 Splits

| | D1 CAMELSH (hourly) | D2 AQS PM2.5 (hourly) | D3 CO-OPS (hourly) |
|---|---|---|---|
| Stations used | ~600 basins: stratified by region and tail heaviness, ≥ 90% flow completeness in test years | All CA FEM/FRM monitors with ≥ 75% completeness (~100–170; count in S0) | ~40 Gulf/Atlantic stations |
| Calibration / train | 1990–2014 | 2017–2022 (incl. Camp 2018, August Complex 2020) | 1996–2016 |
| Validation | 2015–2019 | 2023 | 2017–2020 |
| Test (audit + method) | 2020–2024 | 2024–2025 (incl. Jan 2025 LA fires) | 2021–2025 (Ian 2022, Helene/Milton 2024) |
| Post-release test (leakage control) | 2025-11 → 2026-10 via USGS API | 2025-11 → 2026-10 (if extremes occur) | 2025-11 → 2026-10 |
| Station split for ShadowTail (B3) | 60/20/20, grouped by HUC-4 subregion | 60/20/20, grouped by county/air basin | Not trained on D3 (evaluation only) |
| Resolution / L / H | 1 h / L = 2048 / H = 24 | 1 h / L = 2048 / H = 24 | 1 h / L = 2048 / H = 24 |
| Forecast-origin stride | 7 days; keep every extreme window + an equal random sample of normal windows | same | same |

Rules:
- **Zero-shot models (B0, B1)** use only the test period.
- **Stage A and B2** fit on the calibration years.
- **ShadowTail (B3)** trains on train-stations × train-years, selects on val × val, and reports
  test-stations × test-years.
- **Semi-synthetic scoring** needs truth, so windows containing *real* gaps are excluded from
  semi-synthetic scoring and analysed separately in S5. This is stated explicitly so it is not
  confused with the G5 flaw.
- L and the stride are revisited after S2 measures throughput.

### 9.3 Leakage control

What was checked on 2026-12-03:
- **D1–D3 are not in any itemised pretraining corpus.** Checked: model cards, the Chronos-2 training
  table, GIFT-Eval Pretrain/LOTSA, and Meyer et al. (arXiv 2510.13654), whose dataset × model table
  is public on GitHub (DAG-UPB/rethinking-tsfm-evaluation).
- **Similar data were seen:**
  - KDD Cup 2018 air quality (Chronos-2 train split); Beijing air quality (TiRex, Toto, Sundial,
    MOMENT, Moirai)
  - Saugeen river flow (MOMENT, Moirai 1.x, Sundial, Toto)
  - ERA5/CMIP6 (GIFT-Eval Pretrain, Sundial, Toto, Moirai)
- **Unknown:** Toto's and Moirai 2.0's private corpora can't be checked.
- **Share of fev-bench tasks seen in training:** TimesFM-2.5 10%, TiRex 1%, Chronos-2 0%.

Protocol:
1. Publish a leakage table: dataset × model × {in corpus, similar domain, unknown}, extending the
   Meyer et al. CSV (check its licence first).
2. Post-release test period: data after the models' release dates (Aug–Oct 2025). t0 was released
   around Sept 2026, so it is flagged "possibly seen" for all pre-2026 data.
3. Report main results on the regular test period and repeat H1 on the post-release period.

---

## 10. Pipeline flow

```
 raw download ──▶ data/raw/<D>/ (never edited)
        │  scripts/prepare_<D>.py
        ▼
 data/processed/<D>/series.parquet   (station_id, ts, y, z_*, qc_flag, recorded_real)
 data/processed/<D>/stations.parquet (lat, lon, region, thresholds q95/q99, splits)
        │  src/blindpeak/masks.py  (mechanism, rate, seed) → mask generated ONCE locally
        ▼
 data/processed/<D>/masks/<mechanism>_r<rate>_s<seed>.parquet  (indices of masked points; small)
        │  shipped with the data, so every model and environment sees identical gaps
        ▼
 window builder (origins, L, H, strata)  ──▶ model wrappers (src/blindpeak/models/*)
        │                                     same interface: predict_quantiles(context, mask, covariates)
        ▼
 per-window predictions (quantiles) ──▶ metrics (src/blindpeak/metrics.py)
        ▼
 results/runs/<run_id>/metrics_window.parquet  + config.yaml + env.json + log.txt
        │  scripts/aggregate.py
        ▼
 results/tables/*.csv  ──▶ results/figures/*.pdf ──▶ paper/
```

All randomness comes from `seed` in the config. Rerunning a run ID reproduces it exactly.

---

## 11. Experiments in stages

Each stage has a gate. Do not start the next stage until the gate result is logged in §20.

| Stage | Goal | What runs | Where | Approx time | Want / expect | If yes → / if no → |
|---|---|---|---|---|---|---|
| **S0** Setup | A working pipeline with tests | Downloaders (CAMELSH per-basin, USGS Water Data API, AQS zips + API null codes, CO-OPS); **shadow-validity checks** (is the NWM product open-loop? does HRRR-Smoke assimilate surface PM2.5?); processed parquet; mask generators M0–M3 (unit tests: rate matching, determinism); metrics (toy-case tests); Chronos-2 wrapper; Kaggle environment per model | Local CPU + 1 Kaggle session | 2–3 days | All tests pass; Chronos-2 runs end-to-end on 10 basins on a T4 | → S1 / fix |
| **S1** Theory checks | Numerical evidence for T1–T5 before writing proofs | D0 simulations: Hill estimates vs `ξ/(1+cξ)`; logistic → Gumbel; GMM recovery with lag vs external shadow under M2a/b/c | Local CPU | 1 day | Formula within Monte Carlo error; lag GMM recovers c under M2a/b, fails under M2c | → write proofs / adjust statements before proving |
| **S2** Probe (**kill gate**) | Is the effect real? | D1 subset (~100 stations), Chronos-2 + TiRex, T-fc, M0 vs M2b at 10%, 3 seeds; **also measures throughput** | Kaggle T4 | 2–4 GPU-h | ≥ 15% higher 0.9 pinball loss on extreme windows under M2b (both models); CI excludes 0 | → S3 / **kill rule** (§2) |
| **S3** Full audit | C1 results (H1–H3, E1) | 4 core models (+ optional §8.2) × D1, D2, D3 × M0, M0b, M1, M2a, M2b, M2c, M3 at 10% (rate sweep 5/20% for M0, M2b) × 5 seeds × T-fc, T-now | Kaggle 2× T4, parallel across accounts | 60–110 session-h (recompute after S2) | Effect grows with selection strength and tail heaviness; RMSE barely moves; TimesFM's interpolation flattens peaks most | → S4 / reframe as "effect only in X" |
| **S4** Method | C3 results (H4, H5) | Stage A GMM (CPU); B1, B2, B2-lag zero-shot; B3 LoRA; ablations; shadow-strength sweep | CPU + Kaggle T4 | 20–40 GPU-h | B2/B3 recover ≥ 50% of the gap; B2-lag fails exactly under M2c | → S5 / analyse which component fails |
| **S5** Real outages | External validity | D2 real monitor outages, D3 hurricane gauges, scored against proxy truth | Kaggle T4 | 5–10 GPU-h | Same direction as the semi-synthetic results | → S6 / report as a limitation |
| **S6** Robustness | Answer reviewer questions in advance | Context length, threshold choice, π family misspecified, shadow also fails (clustered outages), leakage split | Kaggle T4 | 15–25 GPU-h | Conclusions stable | → write up |
| **S7** Write | Paper | Figures, tables, proofs in the appendix, code release | Local | 10 days | Full draft by 2027-01-12 | → submit |

---

## 12. Compute, storage, where to run

### 12.1 Kaggle limits [verified on kaggle.com/docs, 2026-12-03]

| Limit | Value |
|---|---|
| GPU quota | 30 GPU-hours per week per account ("sometimes higher") |
| Session | 12 h maximum, including "Save & Run All" background runs; interactive sessions stop after 20 min idle |
| Hardware | 1× P100 **or** 2× T4 (16 GB each), 29 GB RAM, 4 CPU cores |
| Output | 20 GB persisted in `/kaggle/working` |
| Datasets | Up to 200 GB each, 200 GB private total; can be shared with collaborators |
| Internet | On by default |

**Use 2× T4 sessions** and run two model processes in parallel, one per GPU. That doubles throughput
per quota hour.

### 12.2 Throughput assumptions (to be replaced by S2 measurements)

No published T4 numbers exist. fev-bench on one A10G, in seconds per 100 series:

| Model | Seconds / 100 series |
|---|---|
| TiRex | 0.2 |
| Chronos-Bolt | 0.3 |
| Moirai 2.0 | 0.4 |
| Chronos-2 | 0.8 |
| TimesFM 2.5 | 1.9 |
| Toto 1.0 | 22.3 |

Our working assumption: T4 ≈ 0.4× A10G, and L = 2048 costs about 2× fev's typical context. That
gives roughly 20–60 forecasts/s per T4 for Chronos-2, ~10 for TimesFM 2.5 and ~50–100 for TiRex
(torch backend). **S2 replaces these guesses with measurements.**

### 12.3 Budget

| Stage | Workload | GPU session-hours (2× T4) |
|---|---|---|
| S2 probe | 100 basins × 2 models × M0/M2b × 3 seeds × T-fc | 2–4 |
| S3 audit | D1: ~600 basins × ~60k windows/config × ~40 configs × 4 models × 2 tasks; D2, D3 smaller | 60–110 |
| S4 method | B1 zero-shot (2 models) + ShadowTail LoRA (fp32 on T4, ~5 training runs incl. ablations) + shadow sweep | 25–40 |
| Baselines | LSTM with shadow input (3 datasets × 5 seeds), SAITS/BRITS for T-now | 8–15 |
| S5 real outages | D1 Helene/Harvey, D2 null-coded outages, D3 Sandy/Ian | 5–10 |
| S6 robustness | Context length, threshold, π misspecification, shadow-fails, post-release split | 15–25 |
| **Total** | | **~120–205 session-hours** |

**Capacity:** 6 accounts × 30 h ≈ 180 session-hours per week. So S3 fits in about one week of
parallel runs, and the total fits in weeks 2–5 with slack. CPU work (S0, S1, Stage A, B2,
aggregation) runs on the laptop, about 20–30 h in total.

### 12.4 Storage

| Item | Size (estimate) | Where |
|---|---|---|
| D1 CAMELSH raw | Unknown until download (whole package may be tens of GB). Download per-basin files only for ~600 basins | `data/raw/d1/` (local) |
| D1 recent USGS (2025–26) | ~0.1 GB | `data/raw/d1_usgs_recent/` |
| D2 AQS zips 2017–2025 | ~0.5 GB raw; CA subset < 0.1 GB | `data/raw/d2/` |
| D2 HRRR-Smoke points | Download fire seasons only, extract monitor-point values; ~10–30 GB transfer, < 0.1 GB stored | `data/raw/d2_hrrr/` (points only) |
| D3 CO-OPS hourly | ~0.1 GB | `data/raw/d3/` |
| Processed (all) | 1–3 GB (Parquet zstd, float32) | `data/processed/` + private Kaggle dataset `blindpeak-data` |
| Model weights | ~2–3 GB | Private Kaggle dataset `blindpeak-weights` (download once from HF) |
| Results | < 10 GB total | `results/runs/` (local copy of every Kaggle output) |
| **Laptop disk needed** | **~40–60 GB free to be safe** | `D:\icml\data`, `D:\icml\results` |

Masks **are stored** as index files (`data/processed/<D>/masks/`, tens of MB in total). NumPy does
not guarantee identical random streams across versions, and model environments differ (§8), so
regenerating per environment could give different gaps. Upload subsetted Parquet to Kaggle, not
vendor zips (Kaggle unpacks archives on upload).

**Where things run:**

| Work | Where | Why |
|---|---|---|
| Downloads, preprocessing, mask/metric tests, S1, Stage A, B2, aggregation, plots | Local laptop (CPU) | No GPU needed; fast iteration |
| TSFM inference (S2, S3, S5, S6), LoRA (S4), deep imputers | Kaggle notebooks (T4/P100) | Free GPU |
| Code + `plan.md` + aggregated tables | Git repo (private GitHub, see Q4) | Versioned; agents can read it |
| Processed data + model weights | Private Kaggle datasets `blindpeak-data`, `blindpeak-weights`, shared across accounts | Avoids re-downloading in every session |

**Kaggle job rules:**
- One notebook handles one model × one dataset × a list of configs.
- It writes `metrics_window.parquet` after **each** config and skips configs already done, so a
  session timeout loses at most one config.
- Download outputs to `results/runs/` locally and log in §20.

---

## 13. Repository layout and naming

```
D:\icml\
├── plan.md                  ← THIS FILE: single source of truth
├── AGENTS.md                ← short entry point for Codex / Gemini / Claude → read plan.md
├── papers/
│   ├── outages-extremes/    ← PDFs for this project (Simpson, McVittie, Sunesh, Cai, Toye)
│   └── other-directions/    ← PDFs from directions we did not pick
├── research/                ← background only; frozen
│   ├── archive/             ← superseded notes (00–03) + backup-revisions/ (backup project)
│   ├── reports/             ← deep-research reports (dataset/model verification)
│   └── research_notes/      ← raw notes behind those reports
├── src/blindpeak/           ← python package
│   ├── data/                ← loaders per dataset (d1_streamflow.py, d2_pm25.py, d3_tides.py)
│   ├── masks.py             ← M0–M3 generators (deterministic, rate-matched)
│   ├── windows.py           ← origins, strata, matched-target pairing
│   ├── models/              ← one wrapper per TSFM, common interface
│   ├── metrics.py           ← pinball, coverage, peak error, exceedance F1, return level
│   ├── shadow.py            ← Stage A GMM, IPW weights
│   ├── shadowtail.py        ← GPD head + LoRA training (B3)
│   └── theory_checks.py     ← S1 simulations
├── configs/                 ← one YAML per run family (s2_probe.yaml, s3_audit_d1.yaml, …)
├── scripts/                 ← entry points (prepare_d1.py, run_eval.py, train_shadowtail.py, aggregate.py)
├── notebooks/kaggle/        ← thin launchers: install the package, call scripts, save outputs
├── tests/                   ← unit tests (masks, metrics, windows)
├── data/                    ← NOT in git: raw/, processed/
├── results/
│   ├── runs/<run_id>/       ← config.yaml, env.json, metrics_window.parquet, log.txt
│   ├── tables/              ← aggregated csv used by the paper
│   └── figures/             ← pdf/png
└── paper/                   ← LaTeX (main + appendix proofs)
```

Not part of this project (left untouched): `base_papers/motif_transfer/`, `input/` (other ideas and
data).

**Run ID format:** `R<3-digit number>_<stage>_<dataset>_<what>`, e.g.
`R004_S2_D1_probe-chronos2-tirex_M0-M2b_r10`. Numbers increase and are never reused.

**Config naming:** `configs/<stage>_<dataset>_<what>.yaml`. Every run stores a copy of its resolved
config.

---

## 14. Timeline

Today is 2026-12-03. The deadline is 2027-01-22. That is 7 weeks.

| Week | Dates | Milestone |
|---|---|---|
| 1 | Dec 3–9 | Data checks done; S0 pipeline; S1 theory checks; **S2 probe and kill decision by Dec 9** |
| 2 | Dec 10–16 | S3 audit on D1; T1, T3 written |
| 3 | Dec 17–23 | S3 on D2 (+D3); S4 B1/B2/B2-lag; T4 written |
| 4 | Dec 24–30 | S4 B3 ShadowTail + ablations; S5 real outages; T5 written |
| 5 | Dec 31–Jan 6 | S6 robustness; all figures; draft sections 1–5 |
| 6 | Jan 7–14 | Full draft; abstract submission; simulated review; re-run the competitor search |
| 7 | Jan 15–22 | Fixes, appendix proofs, code release, submit |

---

## 15. Risks and mitigations

| ID | Risk | Likelihood | Mitigation |
|---|---|---|---|
| K1 | Effect too small (kill) | Medium | S2 kill gate in week 1; backup project ready |
| K2 | Someone publishes first (two groups named this gap in late 2026) | Medium | Move fast; probe in week 1; post to arXiv at submission |
| K3 | Shadow too strong, so the method looks trivial | Medium | Shadow-strength sweep (§6.4) |
| K4 | Shadow fails together with the target (clustered outages) | Medium | Use a different kind of shadow (rainfall, satellite); ablation "shadow also fails" (S6) |
| K5 | Theory harder than planned | Medium | Prove for Pareto/logistic families first; general regular variation as a stretch |
| K6 | Pretraining leakage inflates zero-shot results | Medium | Leakage table; post-release test period |
| K7 | Data access blocked (API changes, paywalls) | Medium | Verify in week 1; at least two datasets without access barriers |
| K8 | Kaggle session limits / T4 precision issues | Low–Med | Checkpoint per config; fp16/fp32 tested in S0 |
| K9 | Forking paths / p-hacking | Low | Frozen thresholds (§2), all runs logged (§20) |
| K10 | Shadow invalid because it is built from the target gauge (e.g. an NWM product that assimilates USGS flow; a smoke model that assimilates monitor PM2.5) | Medium | Check in S0; use only open-loop / non-assimilating products; precipitation as the fallback shadow |
| K11 | Package conflicts (Moirai pins torch < 2.5; Toto 2.0 needs Python ≥ 3.12; TimesFM `torch.compile`) | High for optional models | Separate notebook per model family; core set avoids the worst conflicts |
| K12 | USGS old WaterServices shut down 2027-02-22; slowed from mid-Nov 2026 | Certain | Use only the new Water Data API (`dataretrieval.waterdata`); download everything in week 1 |
| K13 | Kaggle quota or availability changes | Low | 12-h checkpointed jobs; a budget re-plan after S2 |

---

## 16. Scope boundaries

Not investigated:
- pretraining a new TSFM
- random whole-channel dropout
- data revisions (backup project)
- anomaly detection
- irregular timestamps
- why sensors physically fail
- new deep imputation architectures

---

## 17. Open decisions

| ID | Decision | Status |
|---|---|---|
| Q1 | Pillars beyond the audit | **Decided 2026-12-03: all three** |
| Q2 | Datasets D1 CAMELSH, D2 EPA AQS PM2.5, D3 NOAA CO-OPS (§9) | Verified and proposed; **awaiting Pushkar's OK** |
| Q3 | Core models Chronos-2, t0-gamma, TiRex, TimesFM 2.5 (+ optional Moirai 2.0, Toto 2.0) (§8) | Verified and proposed; **awaiting Pushkar's OK** |
| Q4 | Create a git repo + private GitHub remote for code and `plan.md` | Open (recommended yes) |
| Q5 | Which Kaggle account runs which job family (accounts A1–A6) | Open |

---

## 18. References

Checked against OpenAlex/arXiv on 2026-12-03 unless marked otherwise.

| Reference | Identifier | Check |
|---|---|---|
| Rubin, "Inference and Missing Data", Biometrika 1976 | 10.1093/biomet/63.3.581 | verified |
| Molenberghs, Beunckens, Sotto, Kenward, JRSS-B 2008 | 10.1111/j.1467-9868.2007.00640.x | verified |
| Miao & Tchetgen Tchetgen, Biometrika 2016 | 10.1093/biomet/asw016 | verified |
| Miao, Liu, Tchetgen Tchetgen, Geng (shadow variable) | arXiv 1509.02556 | not re-checked |
| Coles, *An Introduction to Statistical Modeling of Extreme Values*, Springer 2001 | — | not re-checked |
| Ipsen, Mattei, Frellsen, not-MIWAE, ICLR 2021 | arXiv 2006.12871 | verified |
| Ma & Zhang, GINA, NeurIPS 2021 | arXiv 2110.14708 | verified |
| Cai et al., DMM, IJCAI 2025 | 10.24963/ijcai.2025/532 | verified |
| Sim et al., PRDIM, 2026 | arXiv 2605.25439 | not re-checked |
| Chen, Xu, Wang, Yang, CIKM 2023 | 10.1145/3583780.3614835 | not re-checked |
| Toye, Celik, Kleinberg, CHIL 2025 | PMLR 287 | verified |
| Sunesh et al., 2026 | arXiv 2601.01480 | verified |
| Simpson & Northrop, Environmetrics 2026 | 10.1002/env.70075 | verified |
| McVittie & Murphy, Environmetrics 2025 | 10.1002/env.70036 | verified |
| Le Naour et al., TMLR 2026 | arXiv 2511.05980 | verified |
| Le Naour et al., TS-ICL, 2026 | arXiv 2606.05878 | not re-checked |
| Huang et al., 2026 | arXiv 2607.07951 | verified |
| Varverakis, Michael, Trihinas, Future Internet 2026 | 10.3390/fi18100550 | found in OpenAlex; full text read |
| Shabanpour et al., 2026 | arXiv 2611.31575 | found in OpenAlex; full text read |
| Goswami et al., MOMENT, ICML 2024 | arXiv 2402.03885 | verified |
| Ansari et al., Chronos-2, 2025 | arXiv 2510.15821 | verified |
| Du et al., TSI-Bench, 2024 | arXiv 2406.12747 | verified |
| Adler et al., ICLR 2026 | arXiv 2510.16060 | not re-checked |
| Simeone, ERCOT TSFM benchmark, 2026 | arXiv 2602.10848 | not re-checked |
| Porto Brasil, 2026 | arXiv 2602.04751 | not re-checked |
| Yan et al., BITS, 2026 | arXiv 2609.33303 | not re-checked |
| Tran et al., CAMELSH (hourly CAMELS extension), 2025 | see verification report | from report |
| Addor et al., CAMELS, HESS 2017 | — | from report |
| Meyer et al., TSFM pretraining overlap (401 datasets, 22 models) | arXiv 2510.13654 | from report |
| Sun & Sun, TSFMs on 531 CAMELS basins, Machine Learning: Earth 2026 | see verification report | from report |
| The Forecasting Company, t0 | arXiv 2609.24559 | found in OpenAlex |
| fev-bench; GIFT-Eval | see verification report | from report |

---

## 19. Decision log

Newest last. Each entry gives the date, the decision, the reason and who decided.

| Date | Decision | Reason | By |
|---|---|---|---|
| 2026-12-02 | Domain: TSFMs under realistic observation processes; sub-area 1 (value-dependent outages) | Verified gap; fits Kaggle compute | Pushkar |
| 2026-12-03 | Commit to all three pillars (audit + theory + method) | ICML needs a strong contribution | Pushkar |
| 2026-12-03 | Merge notes into `plan.md`; archive older notes; no new planning files | One source of truth | Pushkar |
| 2026-12-03 | Correct the earlier claim "the tail is not identifiable from the series alone": it depends on failure dynamics (T3a vs T3b) | In a time series the pre-outage value can act as a shadow; the original claim was too broad | Claude (flagged for review) |
| 2026-12-03 | Primary mechanism for H1–H3 is M2b (triggered outage with repair time) | Most realistic | Claude (proposed) |
| 2026-12-03 | H1/H5 primary metric changed from 0.99 to **0.9 pinball loss on extreme windows**; 0.99 kept as secondary | Only Chronos-2 and t0 output quantiles above 0.9. Changed before any data were seen | Claude (proposed) |
| 2026-12-03 | Core models: Chronos-2, t0-gamma, TiRex, TimesFM 2.5. Excluded: MOMENT, Sundial, Time-MoE, TabPFN-TS | Missing-input handling, quantile range, T4 compatibility, licence (§8) | Claude (proposed; awaiting Q3) |
| 2026-12-03 | Datasets: D1 CAMELSH hourly, D2 EPA AQS PM2.5 California, D3 NOAA CO-OPS. PurpleAir and GOES AOD rejected as shadows | Licence (PurpleAir); the shadow itself fails in thick smoke (GOES) | Claude (proposed; awaiting Q2) |
| 2026-12-03 | Add a trained LSTM baseline (with shadow input); store masks as files instead of regenerating them | Verification report: trained LSTMs beat zero-shot TSFMs in recent hydrology/PM2.5 studies; RNG streams differ across environments | Claude (proposed) |

---

## 20. Run log

**Template.** Copy it for every run, newest at the bottom, and add a row to the index.

```
### R### — <short title>
- Date / stage / who: 2026-12-xx / S? / Pushkar or agent name
- Where: local CPU | Kaggle account A? (GPU type) | other
- How: command or notebook path + git commit hash
- Config: configs/<file>.yaml (key params: dataset, models, mechanisms, rate, seeds, L, H)
- Runtime / cost: wall time, GPU-hours
- Outputs: results/runs/R###_.../
- Result: key numbers (with CIs)
- What it means: which hypothesis or gate it supports or refutes; decision taken
- Problems / surprises:
- Next:
```

**Index**

| Run | Date | Stage | What | Where | Outcome |
|---|---|---|---|---|---|
| — | — | — | No runs yet | — | — |
