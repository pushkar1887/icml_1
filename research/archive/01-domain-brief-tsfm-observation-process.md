---
title: "Domain brief: time-series foundation models under realistic observation processes"
type: domain-brief
created: 2026-12-02
updated: 2026-12-02
tags: [time-series, foundation-models, missing-data, data-revisions, robustness, icml-2027]
status: draft
author: mixed
---

# Domain: time-series foundation models (TSFMs) under realistic observation processes

**One-line definition.** TSFMs (Chronos-2, TimesFM 2.5, Moirai 2, TiRex, Toto, Sundial) are pretrained
and benchmarked on clean, regularly sampled, final-version data. Deployed data are none of those things:
sensors fail when values are extreme, numbers are revised after release, channels drop out, and sampling
rates change. This domain asks what the gap between how the data were *observed* and how they were
*generated* does to TSFMs, and how to fix it.

## Why this domain is strong for ICML 2027

1. **TSFMs are centre stage at ICML.**
   - ICML 2026 had ConFlux as an oral in the "Time Series Modeling & Sampling" session.
   - Bao, Vattikuti, Lai, Gilpin, "Universal Redundancies in TSFMs" (ICML 2026, PMLR v306) was a
     spotlight.
   - Wiliński et al., "Exploring Representations and Interventions in TSFMs" (ICML 2025, PMLR v267).
   - An ICML 2026 position paper argued "TSFMs Require Explicit Domain-Level Benchmarks".
   - NeurIPS 2025 had Toto (Cohen et al.) and the BERT2S workshop on TSFMs.
2. **The gap is verified, not assumed.** On 2 Dec 2026 I read the full text of six recent TSFM papers
   (list below). **None simulates value-dependent (MNAR) missingness, data revisions / real-time
   vintages, or structured sensor dropout.** Every injected gap is random pointwise masking or a
   fixed-length block that is independent of the values.
3. **It fits your compute.** The useful work is zero-shot inference plus light fine-tuning of models
   with 5M–500M parameters. That runs on a 16 GB T4/P100. You do not need to pretrain a new TSFM, and
   you should not try (see the compute line below).
4. **It absorbs your earlier reading.** Your three folders (outages during peaks, revised forecasts,
   subsampled/adaptive measurement) are three sub-areas of this domain. Nothing you read is wasted.

## What the recent papers simulate (read 2 Dec 2026)

| Paper | Venue | Imperfection simulated | Absent | Stated limitation (their words, some via extracted summary) |
|---|---|---|---|---|
| Adler et al., "Beyond Accuracy: Are TSFMs Well-Calibrated?" arXiv 2510.16060 | ICLR 2026 | None | All missingness, irregularity, revisions | "only considered TSFMs for zero-shot univariate time series"; open: "how distribution shift and non-stationarity may affect the calibration" |
| Le Naour et al., "Are Time-Indexed FMs the Future of TS Imputation?" arXiv 2511.05980 | TMLR 2026 | Random pointwise 50/70%; 2–4 day blocks | MNAR, dropout, revisions | TabPFN-TS "inference times remain a significant limitation" |
| Le Naour et al., TS-ICL, arXiv 2606.05878 | preprint | Random pointwise 5–95%; contiguous blocks 12–168 steps | MNAR, dropout, revisions, rate changes | "higher inference cost than ... Chronos-2". Trained on 4×H100 for 5–9 days |
| Yan et al., BITS, arXiv 2609.33303 | preprint | Native irregularity only, none injected | All injected types | "cannot exhaustively represent all real-world irregular scenarios". Finds zero-shot TSFMs trail specialised irregular models |
| Simeone, ERCOT TSFM benchmark, arXiv 2602.10848 | preprint | Random removal ≤ 20%, linear-interpolated | Structure, MNAR, revisions | single grid (ERCOT), zero-shot only |
| Stępka et al., Scale-Invariant Training for TSFMs, arXiv 2610.07324 | preprint | None (drops windows < 90% observed) | All | "practical invariance may be approximate" |

Not readable on 2 Dec: Wan et al., "Forecast Collapse in TSFMs" (arXiv 2608.14106; only the abstract
loaded) and IBM's FlowState (sampling-rate-invariant TSFM; arXiv API refused). Read both yourself.

## The map: five sub-areas, ranked by opportunity

| # | Sub-area | Crowding | Base papers to start from | Where the gap probably is |
|---|---|---|---|---|
| 1 | **Informative (MNAR) outages: data vanish because the value is extreme** | Low for TSFMs | Toye et al. CHIL 2025; Simpson & Northrop 2026; McVittie & Murphy arXiv 2506.15970; Sunesh et al. arXiv 2601.01480; Cai et al. IJCAI 2025; Sim et al. (PRDIM) arXiv 2605.25439 | Do TSFMs suppress peaks when the context has outages at the extremes? Every TSFM imputation result is MCAR + RMSE, which hides tails |
| 2 | **Real-time vintages: TSFMs fed provisional, later-revised context** | Very low | Kamarthi et al. (Back2Future) ICLR 2022; Tang et al. (Delphi-RF) PLoS CB 2025; Kuang arXiv 2607.05882; Gonçalves et al. 2025 | Zero-shot TSFMs forecasting epidemic or macro series from backfilled context. Revision-aware context correction or calibration. Yesterday's conformal direction lives here |
| 3 | **Structured channel / sensor dropout in multivariate TSFMs** | Low–medium | Chronos-2 (multivariate + covariates); ConFlux ICML 2026; Moirai; "Impute On-Demand" arXiv 2607.23503 (deep imputers assume fixed input dimension) | What happens when whole channels disappear at inference? Group-attention TSFMs vs. channel-independent ones |
| 4 | **Sampling-rate shift and subsampling** | Medium | FlowState (IBM); Stępka et al. arXiv 2610.07324; Gong et al. ICML 2015; Tank et al. Biometrika 2019 | Behaviour at frequencies outside the pretraining mix; aggregation vs. subsampling; causal-frequency mismatch (Gong) for TSFMs |
| 5 | Irregular timestamps (new irregular TSFM) | **High, avoid as a model paper** | TS-ICL; MoTM arXiv 2507.13207; QiYao-I arXiv 2610.06936; BITS | Model building is taken by groups with H100 clusters. Only evaluation-side gaps remain |

My read: **1 and 2 are the strongest**. Each has a verified absence in the TSFM literature, a
statistical theory base reviewers respect, and public data. Sub-area 3 is a solid backup.

## How to find the gap yourself (protocol)

For every paper you read, fill in this one row. Do not skip a column.

| Column | Question | Red flag that signals a gap |
|---|---|---|
| Mechanism | How is the imperfection simulated? | Random masking only. Missingness independent of values |
| Models | Which TSFMs are evaluated? | Missing the current generation (Chronos-2, TimesFM 2.5, TiRex, Moirai 2, Toto) |
| Metric | What is reported? | RMSE/MAE/MASE only. No tail metric (quantile loss at 0.99, peak error, return level) |
| Data version | Which version of the target is the ground truth? | "Latest" data used for both context and truth (ignores real-time vintages) |
| Leakage | Is the test set in the pretraining corpus? | Not discussed (Meyer et al. 2025: 6% of 401 datasets were never seen by any of 22 TSFMs) |
| Stated limits | What do the authors say they did not do? | Copy the sentence. That is a gap someone already admitted |

Then **probe before believing**: one Kaggle notebook, 2–3 TSFMs zero-shot, one dataset, the realistic
imperfection versus random masking of the same rate. If the ranking or the error does not change, there
is no paper there. Move on.

## Compute line for Kaggle (16 GB T4/P100 sessions)

| Feasible | Not feasible |
|---|---|
| Zero-shot inference: ~6 TSFMs × ~30 datasets × several imperfection settings (a few GPU-hours each) | Pretraining a TSFM from scratch (TS-ICL: 4×H100 for 5–9 days; Stępka et al.: ~166 H200-hours for small models) |
| Fine-tuning or LoRA on models ≤ ~200M (Chronos-Bolt small/base, TiRex, Moirai-2 small, TimesFM 2.5 200M) with a missingness-aware objective | Full fine-tuning of 500M+ models at long context |
| Sparse probes / adapters on frozen TSFM embeddings | Large-scale sweeps across every GIFT-Eval config at full context |
| Sessions with checkpointing. Design every job to resume, because sessions are time-capped | |

Check your accounts' current weekly GPU quota and session cap on Kaggle before planning; I did not verify them.

## Data that fits (all public, small)

| Sub-area | Data |
|---|---|
| 1 MNAR outages | NOAA CO-OPS tide gauges (failures in hurricanes); USGS NWIS stream gauges; PeMS / Seattle loop detectors (Sunesh used Seattle); air-quality monitors (Simpson used Plymouth) |
| 2 Vintages | Delphi Epidata (`as_of` / `issues`, migrating to V5 `epidata_archive`); FluSight hub target-data history; ALFRED; Philadelphia Fed real-time data set |
| 3 Channel dropout | PeMS-BAY / METR-LA, electricity, Jena climate, LargeST subsets |
| 4 Sampling rate | GIFT-Eval multi-frequency series; resample high-frequency series yourself |

## Alternatives if this domain does not grab you

- **Mechanistic interpretability of TSFMs.** Strong and light on compute, but filling fast:
  "Dissecting Chronos" arXiv 2603.10071 (sparse autoencoders on Chronos-T5-Large), TimeSAE arXiv
  2601.09776, TSAE arXiv 2610.04925, "Superposition Is Not Necessary" arXiv 2605.05151, Bao et al.
  ICML 2026, Wiliński et al. ICML 2025. You would be racing several groups.
- **TSFM calibration.** Adler et al. (ICLR 2026) found TSFMs are mostly well calibrated in clean,
  univariate, zero-shot settings. What remains open: calibration at extreme quantiles and under
  shift, which links back to sub-area 1.

## Next step

Read sub-area 1 and sub-area 2 papers with the protocol table, run one probe notebook per sub-area,
then pick one. Bring the filled tables back and the design doc gets written from your gaps.
