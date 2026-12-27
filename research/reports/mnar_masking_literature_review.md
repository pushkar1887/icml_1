# How the papers in `papers/` build MNAR data, and how we should build ours

Date: 2026-12-13. Scope: every MNAR-relevant PDF in `papers/` (24 files: `mnar-theory/` 10,
`mnar-timeseries/` 4, `outages-extremes/` 5, `tsfm-missingness/` 5). `papers/other-directions/` was
excluded (causal subsampling, backfill and data revisions; no missingness mechanisms).
Purpose: back every synthetic mask in the paper with a published recipe and a theorem, so the
"synthetic masking is arbitrary" attack has a written answer. Input to G2b (plan.md §11.1–§11.2).

**Method.** Text extracted with `pdftotext -layout` (poppler). Four Sonnet readers each extracted
mechanisms, equations, parameters, rate control, theory and citations from a disjoint set of papers.
Claude checked at least one claim per paper against the extracted text. Line numbers ("l.") refer to
that `pdftotext -layout` output and can be reproduced. Tags follow plan.md §0 rule 6: **[verified]**
means read in the PDF text; **[to verify]** means not found in the PDF or garbled in extraction.

---

## 1. Bottom line

1. **Masking real, fully observed data with a synthetic MNAR mechanism is the standard published
   design**, because MNAR cannot be tested from observed data, so the only way to have ground truth is
   to inject the mechanism. Peer-reviewed papers in the folder that do exactly this:
   - not-MIWAE (ICLR 2021) on UCI;
   - Sportisse et al. (Stat. Comput. 2020; NeurIPS 2020) on TraumaBase;
   - Toye et al. (CHIL 2025) on CGM and heart rate;
   - Cai et al. / DMM (IJCAI 2025) on ETT, Exchange and Weather.

   Preprints doing the same: PRDIM (ETT, STOCK, PEMS-Bay), TabImpute (42 OpenML tables), Chen et al.
   (real ratings), Zhao & Candès (ACS census).
2. **One family dominates: logistic self-masking** `P(r=0 | y) = σ(a + b·y)`, used by not-MIWAE,
   Sportisse ×2, Miao et al., PRDIM, TabImpute and LIFTS (latent version). Its hard-threshold limit,
   quantile censoring, is the second most common (not-MIWAE UCI, GINA, TabImpute, Toye, McVittie).
   Probit and Gaussian-bump self-masking appear in NeuMiss and Sportisse.
3. **Our M2a is that family**, with the intercept calibrated to a target rate (as TabImpute and LIFTS
   do) and values standardised before masking (as not-MIWAE does). The S3 masks do not need to be
   redone.
4. **What published practice lacks, and reviewers will still ask for:**
   - **Rate and strength are confounded.** Only one paper (Sunesh et al., preprint) varies strength at
     fixed rate.
   - **Durations are seldom realistic.** Only Toye et al. draws gap lengths from native gaps.
   - **Parameters and realised rates often go unreported.** This holds for NeuMiss, GINA, TabImpute and
     the DMM main text.
   - **Sign conventions are fragile.** PRDIM's eq. 50 contradicts its own text.

   Doing these four things better than the papers is cheap and closes most attacks.
5. **Recommendation (§6): keep S3 and add a dose-response design inside the same family.** At fixed m,
   take b ∈ {0, 0.5, 1, 1.5, 3, ∞}:
   - b = 0 is M0 and b = ∞ is M1 censoring. Both already ran in S3 at 10% and 30% on all 12 sets, so a
     three-point curve exists now from re-aggregation alone.
   - M2b gets native-gap durations; its b = ∞ endpoint is Toye's peer-reviewed NMAR protocol.
   - Empirical b̂ from shadows (D3 tide, D5 neighbours) shows where real data sit on the curve.

---

## 2. Attacks a reviewer will make, and the published answer

| # | Attack | Answer, with the papers that support it |
|---|---|---|
| A1 | "Synthetic masks are unrealistic; test on real MNAR" | Real MNAR has no ground truth: X ⫫ R_X claims are untestable (Mohan & Pearl Thm 4); "Assumption 1 is not directly testable" (Chen et al., right after Assumption 1); Seattle blackouts give no mechanism ground truth (Sunesh §4.8); no widely adopted MAR-vs-MNAR test exists (McVittie & Murphy). So semi-synthetic is the identification-safe design, and it is the one used by all the papers in §1.1. We add real-gap **triangulation** (R4), never "validation" |
| A2 | "You chose a mechanism that makes TSFMs look bad" | We use the published families unchanged and trace the whole family at fixed m (b from 0 to ∞). The endpoints are MCAR and quantile censoring, both standard. The headline is a dose-response, not one hand-picked mask |
| A3 | "Missing rate and selection strength are confounded" | The intercept is calibrated to the target m (TabImpute App. A.3, Self-MNAR; LIFTS simulation section; NeuMiss calibrates its MAR intercept the same way), so b varies alone. Among the folder papers only Sunesh et al. sweep strength at fixed rate ({0, 0.4, 0.8, 1.2}) |
| A4 | "b = 1.5 is arbitrary" | Published slopes run from mild (Miao: logit slope 0.3 per unit of Y) through TabImpute \|β\| ∈ {1, 2}, Sportisse φ₁ = 3 ("cutoff effect") and PRDIM W = 5, to near-hard (not-MIWAE SVHN W = −50 on [0, 1]). The sweep covers that range. b = 1.5 per full-data SD is an odds ratio of e^1.5 ≈ 4.5 per SD. Empirical b̂ from shadows (R4) anchors it |
| A5 | "Sensors do not fail point by point" | M2b is a triggered outage. Toye et al. (CHIL 2025) is the peer-reviewed precedent: missingness is triggered by the target's value, and gap durations are sampled from the native-gap distribution. Our b = ∞ endpoint with native durations reproduces it |
| A6 | "MNAR here is not identifiable, so the comparison is meaningless" | That is the reason to test it. Self-censoring y → r is exactly the structure for which the full law is provably not identified (Nabi et al. Thm 1–2, sound and complete; Mohan & Pearl Thm 3, Ex. 6). Each mask carries its m-graph and identification label (R9) |
| A7 | "Results depend on undocumented mask choices" | We publish one spec table: equation, parameters, calibration and realised rate per dataset (§7). The papers that leave these out (NeuMiss, GINA, TabImpute, the DMM main text) and PRDIM's sign slip show why it matters |
| A8 | "Circular: the method assumes the mechanism it is tested on" | Mismatch matrix (plan §4.3 E3). Counter-examples in the folder: LIFTS simulates from its own model class; not-MIWAE's best results assume "self-masking known" |
| A9 | "Standardising with full-data statistics leaks the truth" | The mask generator is the data-generating process, so it may read true values. not-MIWAE standardises before masking. The audited model never sees those statistics; it sees only the recorded context |
| A10 | "'MNAR' is just a label" | TimeDiT calls a position mask "MNAR" without any value dependence. We state `P(r=0 \| y)` explicitly for every mechanism |

---

## 3. The mechanism families in the papers

Convention used here: **r = 1 means recorded**, and "up" means high values go missing. Papers use
different conventions (Ipsen: s = 1 observed; Mohan & Pearl: R = 1 masked; PRDIM: M = 1 observed), so
each formula below is rewritten into ours.

### 3.1 Logistic self-masking: `P(r=0 | y) = σ(a + b·y)`

| Paper (venue as printed) | Exact form and parameters | Variables masked | Rate control | Strength varied? |
|---|---|---|---|---|
| **not-MIWAE** (ICLR 2021) | SVHN: `Pr(s=1\|x) = σ(W(x − b))` with s = 1 observed, W = −50, b = 0.75 ("mimics a clipping process"), eq. 11 [verified l.487–493] | all pixels, one shared mechanism | fixed parameters | no |
| **Sportisse, low-rank** (Stat. Comput. 30(6) 2020, per Ipsen's bibliography; PDF is arXiv) | `p(M=0\|y) = 1/(1+e^{−φ₁(y−φ₂)})` with M = 0 missing, eq. 14. φ = (3, 0); bivariate (3, 0), (2, 1), "chosen to mimic a cutoff effect" [verified l.592, 618] | 1 of 4, 2 of 50, 10 of 20 variables | parameters chosen for an expected 50% / 20% / 25% | no |
| **Sportisse, PPCA** (NeurIPS 33 2020, per Ipsen's bibliography; PDF "under review") | `P(Ω=1\|Y) = F_m(φ₀ + φ₁ Y_m)`, eq. 4, F logistic or probit [verified l.136–138]; values of φ not printed [to verify] | 7 of 10 (3 MCAR "pivot" variables) | parameters picked for 35% overall; sweep 10/30/50% | rate only |
| **Miao et al.** (arXiv v3; published 2024 in ACM/JMS J. Data Sci. per Chen's bibliography) | `OR(X,Y) = exp(−0.3Y)`, so `logit P(R=1\|X,Y) = baseline(X) + 0.3Y` (low values go missing) [verified l.575–601; the logit form is derived via their eq. 2] | outcome Y | baseline intercept 0.5; 40–45% missing | no |
| PRDIM (preprint) | `p(M=1\|X) = σ(W(X − b))`, W = 5, b = 0.8, eq. 50 [verified l.1370–1377]. **Sign slip:** M = 1 is *observed* (l.89), so the formula hides *low* values, while the text says high values are hidden | every entry | fixed; realised 13–44%, differing across splits | no |
| TabImpute (preprint) | `P(M=0\|X) = σ(βX + β₀)`, β drawn from {−2, −1, 1, 2} [verified l.1225–1231] | designated target columns | **β₀ calibrated to the target proportion** | no (β random) |
| LIFTS (preprint) | latent version: `O_t ~ Bern(ε + (1−ε)σ(W Z_t + b))`, ε = 0.1 keeps positivity [verified l.1055–1062] | all channels, given the latent state | **b calibrated** to an observation rate of 0.2 / 0.5 / 0.8 | no |
| **Ours, M2a** | `P(r=0\|ỹ) = σ(a + b·s(ỹ))`, s = ỹ (up), −ỹ (down), ỹ² − 1 (polar); b = 1.5; ỹ uses full-data per-series mean and std; a bisected on the pooled calibration set (`masks.py:139`) | target series | **a calibrated to m** (L17 gate ±0.5 pp) | S3: no (R2 proposes it) |

The canonical recipe sources the folder papers cite are **not in the folder**:
- PRDIM follows **Muzellec et al., ICML 2020** (MissingOT) and **Jarrett et al., ICML 2022**
  (HyperImpute) for its MNAR procedures [verified PRDIM l.1380–1381].
- TabImpute cites **Mohan, AAAI Symposium 2018** and **Sportisse et al., NeurIPS 2020** for
  self-masking [verified TabImpute l.778].
- NeuMiss cites **Kim & Ying, Statistica Sinica 2018** for logistic and probit self-masking [verified
  NeuMiss l.667].

Add these PDFs and read their exact definitions before citing them (§8).

### 3.2 Hard-threshold self-masking and quantile censoring (the b → ∞ limit)

| Paper | Rule | Rate control |
|---|---|---|
| **not-MIWAE** (ICLR 2021), UCI | in half of the features, values above the feature mean are set to missing; cutoffs mean + {0, 0.25, 0.5, 0.75, 1.0} SD; data standardised first [verified l.416–419, 874, 1110–1115] | via the cutoff |
| **GINA** (NeurIPS 2021) | `X_i` missing if `X_i > 0`; a latent-dependent variant is missing if `g(X_i, Z) > 0` with random linear g [verified l.484–488] | none reported |
| **Toye et al.** (CHIL 2025, PMLR 287) | missingness triggered by the target value: CGM < 70 or > 150 mg/dL; HR < 60 or > 100 bpm (clinical reference ranges); contiguous gaps with durations sampled from native gaps [verified l.184–196] | 5–30% in steps of 5; the trigger probability is not stated [to verify] |
| McVittie & Murphy (arXiv) | scenario III: the largest order statistics of each block are removed (about 25% in Fig. 1) [verified l.466–470] | top fraction per block |
| TabImpute (preprint) | Censor-MNAR: left or right censoring at q = 0.25 of the *observed* column; Pol-MNAR: middle values missing, `L < X < H` | quantile |
| PRDIM (preprint) | quantile MNAR "following HyperImpute and MissingOT"; q not stated | quantile |
| **Ours, M1** | `r = 0` iff ỹ > U (up), ỹ < L (down) or both; U, L are pooled full-data quantiles, so the rate is exactly m (`masks.py:152`) | exact |

### 3.3 Other value-dependent shapes

| Shape | Papers | Our mechanism |
|---|---|---|
| Probit self-masking | Sportisse ×2 (probit variant); NeuMiss (parameters not printed) | M2a with `link="probit"`; Heckman closed forms (L4) |
| Gaussian-bump self-masking `P(M=1\|X) = K exp(−(X−μ̃)²/2σ̃²)` | **NeuMiss** (NeurIPS 2020) Assumption 4; Bayes predictor in closed form (Prop 2.2) [verified l.184–189] | not built; an exact D0 oracle (R1-iii) |
| Both tails missing (polar) | Toye (two-sided thresholds) | M2a-polar, M1 two-sided |
| Abnormal values recorded, normal ones missing | TabImpute Pol-MNAR and Soft-Pol (hard and soft); Chen et al. U-shaped response `P(R=1\|Y)` = .90, .60, .25, .20, .55, .90 [verified] | M5 |
| Latent-state dependence | LIFTS (above); GINA latent-dependent; TabImpute Latent-MNAR `σ(uᵢᵀvⱼ + bᵢ + cⱼ)`; Sunesh state-dependent blackouts | M3 |
| History (lagged) dependence | **DMM** (IJCAI 2025): missing cause c_t depends on x_{t−1}^o and x_{t−1}^m; the simulator is in its appendix only [to verify, arXiv:2505.07180] | M2c (true history), M0c (recorded history, MAR) |
| Multivariate MNAR | Sportisse PPCA eq. 57: `P(Ω_im \| Y_im, Y_ik, Y_iℓ)`; TabImpute NN-MNAR | M4 (never run) |

### 3.4 Temporal structure (gaps, not points)

| Paper | Gap rule | Value-dependent? |
|---|---|---|
| **Toye** (CHIL 2025) | trigger, then a duration drawn from the empirical native-gap distribution (Loop 21.95 ± 20.80 min) | yes (NMAR) |
| **Le Naour et al.** (TMLR 2026) | 50% / 70% random points; 2 or 4 whole days removed | no |
| TS-ICL (arXiv; NeurIPS per plan §4.6) | random points; 1–2 blocks of 1/15 of the window; training blocks 12–168 | no |
| **SensorFault-Bench** (NeurIPS 2026 E&D) | one shared gap of up to half the window, forward-filled, no mask | no |
| SADI (AAAI 2025 per plan; PDF prints only the copyright line) | 2 blocks of 10 or 30 steps over a varying number of features | no |
| Sunesh (preprint) | blackouts injected "as a function of the underlying traffic state"; rule not printed | yes |
| **Ours, M2b** | onset hazard `σ(a + b·ỹ_t)` while recording; geometric(1/24) durations, independent of y | yes |

**Rate control across papers:** calibrated intercept in TabImpute, LIFTS, NeuMiss (MAR) and ours;
fixed parameters, so the rate falls where it falls, in PRDIM (realised 2.7–43.9%), Sportisse low-rank,
not-MIWAE and GINA. **Realised rate reported:** PRDIM, Sportisse PPCA and ours; most others do not.

---

## 4. The theory behind each mechanism

| Our mechanism | m-graph | Identification status, from the folder papers | Extra information that identifies it |
|---|---|---|---|
| M0, M0b | R ⫫ Y | ignorable (Rubin 1976) | — |
| M0c (MAR history) | R depends on recorded history | recoverable (Mohan & Pearl Cor. 2) | — |
| **M2a, M2b** (self-masking) | y → r | **full law not identified, sound and complete** (Nabi et al. ICML 2020 Thm 1–2: no self-censoring edge, no colluder); marginal not recoverable (Mohan & Pearl Thm 3, Ex. 6). Target laws can still be identified (Nabi, after Thm 4) | a shadow Z ⫫ R given (X, Y) with completeness (Miao et al. Assumption 1, Condition 1, Thm 1); a parametric F that is **strictly monotone**, such as logistic, with MCAR pivot variables (Sportisse PPCA Prop 1); an identifiable generative model (GINA Prop 1, worked example: logistic self-masking ANOVA); the TSFM prior (our T4); otherwise only bounds (Chen et al. Prop 1, Thm 1–2) |
| M2a-polar, M5 (non-monotone π) | y → r | as above | **Sportisse's Prop 1 does not cover these** (F must be strictly monotone). Chen's bounds and our nonparametric T4 do. Say this explicitly |
| **M1** (known threshold) | y → r, deterministic | **outside the graph theorems:** positivity fails (Nabi needs `p(R\|X) > ε`; Mohan & Pearl Def. 1 needs strictly positive laws) | the known threshold, through a censored (Tobit) likelihood. McVittie treats missing maxima as right-censored |
| M2c | y_{t−k:t} → r | self-censoring, so not identified | the TSFM prior or an external shadow; **not** the lag (our T7b) |
| M3 (latent blackout) | y ↔ r through a shared latent | **not identified:** a colluding path (Nabi Lemma 3, Thm 4; the proof gives an explicit counterexample) | equivalence-class identification in a linear-logistic latent model under a rank condition (LIFTS Lemma 6, preprint); otherwise Γ-bounds (our T6) |
| M4 | y_k → r_j plus self-masking | not identified because of the self-censoring edge (Nabi Thm 1) | — |

**Untestability, quoted for the paper:** Mohan & Pearl Thm 4 (claims X ⫫ R_X | ... are untestable);
Chen et al. ("Assumption 1 is not directly testable"); Zhao & Candès (Rubin-MAR is untestable);
McVittie & Murphy (no widely adopted MAR-vs-MNAR test); SensorFault-Bench (transfer "requires separate
validation against recorded fault episodes"). So **we never claim a real dataset is MNAR** (R9).

**Exact closed forms we can check against (laws):**
- probit–Gaussian selection moments (Heckman 1979; our L4);
- the Gaussian-bump Bayes predictor (NeuMiss Prop 2.2);
- worst-case bounds under any Y-dependent mask: width `(M−1)·P(R=0)` for Y ∈ {1..M} (Chen et al.
  Prop 1).

---

## 5. Our masks against the published practice

| Mechanism | Closest peer-reviewed precedent | Where we already match or exceed it | Gap a reviewer can use |
|---|---|---|---|
| M0 / M0b | Le Naour (TMLR), Toye (MCAR) | matched counts (L18); M0b pattern-matched to M2b | — |
| **M2a** | not-MIWAE, Sportisse ×2 (logistic); NeuMiss (probit); TabImpute and LIFTS (calibrated intercept, preprints) | intercept calibrated to m; standardised first; realised rate gated (L17); up/down/polar | **one slope (b = 1.5) with no stated reason**; no sweep |
| **M1** | not-MIWAE UCI, GINA, Toye | rate exact; known bound stored | — (label it "identified by the threshold") |
| **M2b** | Toye (trigger + native durations) | value-triggered onset | **geometric(24) durations are not data-grounded** (24 s on SKAB, 24 days on Exchange); no direct precedent |
| M3 | Nabi Lemma 3 (theory); LIFTS, Sunesh (preprints) | calibrated rate | strength not swept (Sunesh does) |
| M5 | TabImpute Pol/Soft-Pol; Chen U-shape (preprints) | — | no peer-reviewed simulation precedent in the folder; cite the theory only |
| M2c, M0c | DMM (IJCAI 2025): lagged MNAR | — | DMM's simulator is appendix-only [to verify] |

**Pooled calibration (method note).** We calibrate one intercept per dataset on the pooled,
per-series-standardised calibration set. TabImpute and LIFTS calibrate per column. With per-series
standardisation the two agree on average, but the per-entity rate spreads with each series' shape:
heavy-tailed series lose more under "up". Report the per-entity realised-rate distribution beside the
pooled rate (§7).

---

## 6. Recommendation: the strongest design we can defend

### Option A (recommended): one family, swept from MCAR to censoring

1. **Strength sweep at fixed m** (upgrade of R2). M2a-up/down/polar with b ∈ {0, 0.5, 1, 1.5, 3, ∞},
   intercept calibrated to m ∈ {10%, 30%}.
   - **b = 0 is M0 exactly** (an exact check: Δ = 0 within noise).
   - **b = ∞ is M1:** M1-up and M1-down are exactly the limits of M2a-up and M2a-down.
     - Limit: with a calibrated, a(b)/b → −q₁₋ₘ, so `σ(a + bỹ) → 𝟙{ỹ > q₁₋ₘ}` for continuous ỹ.
     - M2a-polar's limit cuts \|ỹ\| at one threshold. M1 two-sided puts m/2 in each tail. The two agree
       only for symmetric ỹ, so on skewed sets (D1, D2) report the polar limit as its own row, or call
       M1 two-sided a neighbour rather than the endpoint.
   - **Why the curve should rise (law, not hope).** Among all selection functions with missing rate m,
     the upper-quantile threshold maximises `E[y | r = 0]` (the bathtub principle). So the T1 shift of
     a gap-blind predictor is largest at b = ∞, and for logistic selection on most unimodal laws it
     grows with b. A TSFM curve that falls with b would be a finding about the model, not the masks.
   - **Already run in S3 for all 12 sets at 10% and 30%:** b = 0 (M0), b = 1.5 (M2a), b = ∞ (M1). A
     three-point dose-response curve therefore needs **0 GPU-h** (re-aggregation). New GPU is needed
     only for b ∈ {0.5, 1, 3}, which is less than R2's 25–35 h because two of its five points exist.
   - Headline: "TSFM damage as a function of selection strength at fixed missing rate", with the
     published endpoints marked.
   - Report b also as an odds ratio per SD (e^b) and as Heckman's δ = β/√(1+β²) for the probit twin
     (logistic slope ≈ 1.7 × probit slope).
2. **Outages with data-grounded durations** (upgrade of R5).
   - M2b and M0b draw durations from each set's native-gap distribution (Toye's protocol), with
     geometric(24) kept as the controlled row.
   - Add **b = ∞ for M2b:** onset iff ỹ_t crosses the calibrated threshold. With native durations this
     **reproduces Toye et al.'s NMAR protocol** inside our family, a literal peer-reviewed precedent.
   - For D7 (CGM), use Toye's clinical thresholds (70 / 150 mg/dL) as a named variant.
3. **Where real data sit on the curve** (part of R4, CPU only).
   - Fit logistic onset models on the always-recorded shadow: D3's astronomical tide prediction and
     D5's neighbour-turbine wind, split by status code.
   - Report b̂ with a CI and mark it on the sweep. Answers A1 and A4 without claiming real data are
     MNAR.
4. **Keep everything in S3.** The S3 masks are the published family with calibrated rates; nothing
   needs regenerating. The frozen H1–H4 verdicts stand.

### Option B (minimum, 0 GPU)

Re-aggregate the existing three-point curve (M0, M2a b = 1.5, M1) per direction and rate, add the
§7 documentation and the R9 theory text. This answers A2, A3 (partly), A6, A7 and A10. It leaves A4
(why b = 1.5) and A5 (durations) open.

### Option C (maximum)

Option A plus:
- a random-slope robustness row in TabImpute's style (b drawn per entity from {1, 2} on the ỹ
  scale);
- an M3 latent-strength sweep in Sunesh's style;
- a NeuMiss Gaussian-bump row on D0 as an exact oracle (already part of R1).

### What not to do

- **Do not switch to fixed-parameter masks** (PRDIM style). The realised rate then drifts across
  datasets and splits (PRDIM: 14–44%), which reintroduces the rate confound.
- **Do not replace logistic by deterministic censoring as the primary mechanism.** It violates
  positivity, takes the mechanism outside Nabi's and Mohan & Pearl's theorems, and makes the TILT
  likelihood degenerate. Keep it as the b = ∞ endpoint.
- **Do not call a position mask "MNAR"** (TimeDiT), and do not call any real dataset "MNAR"; call it
  "consistent with value-dependent missingness" at most.

---

## 7. Writing rules for the paper (no compute)

1. **One convention, stated once:** r = 1 recorded; `P(r=0 | ỹ)`; "up" means high values missing.
   PRDIM's eq. 50 shows how easily the sign flips.
2. **Mask specification table (appendix), one row per mechanism:**
   - equation and link;
   - b, the calibrated a (per dataset and rate), durations;
   - realised m, pooled and the per-entity 5th–95th percentile;
   - m-graph;
   - identification status with its theorem (§4);
   - the precedent paper (§3).

   The published papers mostly omit the parameter and realised-rate columns.
3. **Cite by role:**
   - family: not-MIWAE, Sportisse ×2, NeuMiss;
   - temporal protocol: Toye;
   - identification: Nabi, Mohan & Pearl, Miao;
   - bounds: Chen;
   - TSFM missingness protocols we extend: Le Naour (TMLR), SensorFault-Bench.
4. **Scope paragraph modelled on SensorFault-Bench's limitations:** the masks are controlled stress
   tests grounded in documented failure modes (D1–D4 events, plan §9), with triangulation on real gaps.
   Transfer to a deployment needs validation against recorded episodes.

---

## 8. Open items

- **Add to `papers/` and read** (cited by folder papers as the masking-recipe sources; not checked
  here):
  - Muzellec et al., ICML 2020;
  - Jarrett et al., HyperImpute, ICML 2022;
  - Mohan, "On handling self-masking and other hard missing data problems", AAAI Symposium 2018;
  - Kim & Ying, Statistica Sinica 2018.

  These would give the strongest single citation for "logistic self-masking with an intercept
  calibrated to the rate" [to verify their exact definitions].
- **Venues not printed on the local PDFs:**
  - Sportisse ×2 (venues from Ipsen's bibliography);
  - Mohan & Pearl (local copy arXiv 1801.03583v2; JASA 2021 [to verify]);
  - Miao et al. (published 2024 per Chen's bibliography);
  - TS-ICL;
  - SADI (copyright line only);
  - Simpson & Northrop.
- **Not printed in the papers:**
  - Toye's trigger probability and rate control;
  - Sunesh's injection rule;
  - DMM's simulator (appendix);
  - TabImpute's Block-MNAR formula;
  - NeuMiss's and Sportisse PPCA's parameter values.

  Do not describe these as specifics in our paper.
- **Garbled in text extraction, to re-read in the PDF before quoting:**
  - Sportisse PPCA Prop 1 condition (6);
  - the Greek symbols in Miao's simulation means;
  - Chen's Assumption 2 parameter.

---

## Appendix: venue status of the 24 papers

| Status | Papers |
|---|---|
| Peer-reviewed, printed on the PDF | not-MIWAE (ICLR 2021); GINA (NeurIPS 2021); NeuMiss (NeurIPS 2020); Nabi et al. (ICML 2020, PMLR 119); Cai et al. / DMM (IJCAI-25, pp. 4779–4787); Toye et al. (CHIL 2025, PMLR 287); Le Naour et al. (TMLR 01/2026); SensorFault-Bench (NeurIPS 2026 E&D footer) |
| Peer-reviewed according to another paper's bibliography | Sportisse low-rank (Stat. Comput. 30(6) 2020); Sportisse PPCA (NeurIPS 33 2020); Miao et al. (2024); Mohan & Pearl (JASA 2021 [to verify]) |
| Preprint or unverified | PRDIM; TabImpute; LIFTS; Sunesh et al.; Chen et al.; Zhao & Candès ("submitted to NeurIPS 2025"); McVittie & Murphy; Simpson & Northrop; TS-ICL (PDF prints no venue; plan §4.6 records the NeurIPS poster); Chronos-2 (extended); TimeDiT; SADI (AAAI per plan; PDF prints only the copyright line) |
