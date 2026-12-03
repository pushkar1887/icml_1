# TSFM capabilities for a missing-sensor (NaN-in-context) forecasting/imputation study on Kaggle T4/P100

Research date: 3 December 2026. Method: shallow clones of each official GitHub repo (HEAD commits noted below), Hugging Face model-card / `config.json` / Hub-API reads, and arXiv abstract pages. "Verified" means read directly in the cited file or page on 3 Dec 2026. "Uncertain" means not found in a primary source or sources conflict. Code citations point to the default branch, so line positions may drift after these commits.

Repo HEADs read: chronos-forecasting `1224faf` (2026-10-05; package `__version__ = 2.3.3.dev0`, latest release v2.3.2 on 2026-09-08); timesfm `918df02` (2026-11-13; pyproject version 3.0.2); tirex `10269ae` (2026-11-13; tirex-ts 1.4.2); tirex-2 `2148b89` (2026-12-01; tirex-2 0.5.0); uni2ts `cfd46d4` (2026-06-02; uni2ts 2.0.0); toto `1d3e1c9` (2026-10-26); moment `38f7310` (2026-02-10; momentfm 0.1.5); Sundial `3ef03b8` (2025-09-12); tabpfn-time-series `05a4ef4` (2026-12-02; v1.4.0); Time-MoE `915bfda` (2026-03-22); tfc-t0 `a83ca76` (2026-11-09; tfc-t0 0.6.1).

## Objective: one row per model (summary matrix)

### Takeaway
Only Chronos-2 and t0 (The Forecasting Company, 2026) meet all three needs at once. Both pass a per-timestep observed mask to the network (NaN means missing), both take known-future covariates, and both natively output the 0.95 and 0.99 quantiles (21 levels, 0.01 to 0.99). Chronos-2 is also the only one with an official `fit(..., finetune_mode="lora")` API. Most other models (Chronos-Bolt, TimesFM 2.5/3.0, TiRex, TiRex-2, Moirai 2.0, Toto 2.0, TabPFN-TS default) were trained on, or only return, quantiles 0.1 to 0.9, so 0.95 and 0.99 have to be extrapolated or come from samples. TiRex-2 cannot use a T4 or P100 GPU at all.

### Cited Findings
Summary table. Every cell is backed by a cited finding in the sections below. NC = non-commercial. "mask" = an observed-value indicator is fed to the network.

| Model (HF ID) | Params | License | NaN in context | Covariates | Native quantiles | Max context / horizon | Official FT |
|---|---|---|---|---|---|---|---|
| Chronos-2 (`amazon/chronos-2`; also `autogluon/chronos-2-small`, `autogluon/chronos-2-synth`) | 120M (small 28M) | Apache-2.0 | Native mask, auto-built from NaN | Multivariate + past-only + known-future (real & categorical) via group attention | 21 levels 0.01–0.99 | 8192 / 1024 (64×16 patches; longer horizons are rolled out with a warning) | `pipeline.fit()` full or LoRA |
| Chronos-Bolt (`amazon/chronos-bolt-small`, `-base`) | 48M / 205M | Apache-2.0 | Native mask, auto-built from NaN | None natively (AutoGluon covariate regressors) | 9 levels 0.1–0.9; requests outside the range are clamped | 2048 / 64 | Via AutoGluon only |
| TimesFM 2.5 (`google/timesfm-2.5-200m-pytorch`, `-flax`, `-transformers`) | 200M (+30M optional quantile head; 231.3M tensors) | Apache-2.0 | Leading NaN stripped, internal NaN **linearly interpolated** before the model; no mask | XReg (linear model on dynamic/static covariates, needs JAX); no native multivariate | 9 levels 0.1–0.9 | context+horizon ≤ 16384; quantile head up to 1k horizon | LoRA example (HF Transformers + PEFT) |
| TiRex (`NX-AI/TiRex`) | 35M | NXAI community license (free unless > €100M revenue and used in a commercial product) | Native mask (NaN→0 + mask concatenated) | None (univariate) | 9 levels 0.1–0.9 | Not documented (benchmarks use 2048) | None (contact vendor) |
| Moirai 2.0 (`Salesforce/moirai-2.0-R-small`, the only size) | 11.4M | CC-BY-NC-4.0 (research only) | Observed mask + causal-mean fill of values | Multivariate target, `feat_dynamic_real` (known future), `past_feat_dynamic_real` | 9 levels 0.1–0.9 | Not documented (`max_seq_len` 512 tokens × patch 16) | uni2ts fine-tune module (Moirai-2 recipe not documented) |
| Toto 1.0 (`Datadog/Toto-Open-Base-1.0`) | 151M | Apache-2.0 | `padding_mask` marks valid values for the scaler; NaN semantics **not documented** | Multivariate; exogenous with `future_exogenous_variables` (added Feb 2026) | Samples (Student-T mixture), so any quantile | Not documented (example 4096) | Fine-tuning tutorial (Feb 2026) |
| MOMENT (`AutonLab/MOMENT-1-small`/`-base`/`-large`) | 37.9M / 113.5M / 346.4M | MIT | `mask` → mask tokens replace any patch with a masked step (patch-granular); `input_mask` for padding | Channels treated independently; no covariates | Point only | Fixed 512 | Forecast head **must** be trained; LoRA flag in tutorial |
| Sundial (`thuml/sundial-base-128m`) | 128M | Apache-2.0 | None (mask hard-coded to ones; must impute) | None | Samples (`num_samples`) | 2880 context (card) | "Coming soon" (not released) |
| TabPFN-TS (`tabpfn-time-series`; default weights `Prior-Labs/tabpfn_3_5`) | not stated | Code Apache-2.0; TabPFN-3.5 weights **NC** | NaN-target rows **dropped** | Known-future covariates only (past-only and static dropped); multivariate split into univariate | User-specified list passed to TabPFN (default 0.1–0.9) | `max_context_length` default 32768 | None (in-context) |
| Time-MoE (`Maple728/TimeMoE-50M`, `-200M`) | 50M / 200M active (113M / 453M total) | Apache-2.0 | None (user normalizes; NaN unsupported) | None | Point only | context+prediction ≤ 4096 | Full FT script (`main.py`) |
| **2026:** TimesFM 3.0 (`google/timesfm-3.0-pytorch`) | 330.7M tensors | **NC** (`timesfm-non-commercial-license-v1.0`) | Linear interpolation (targets and covariates) | Native multivariate + past-only + past-and-future covariates | 9 levels 0.1–0.9 | 15360 context | None found |
| **2026:** TiRex-2 (`NX-AI/TiRex-2`) | 38.4M uni + 44.1M multivariate | Apache-2.0 | Native mask (`x_mask`) | Multivariate + past + future-known | 9 levels 0.1–0.9 | 2048 / 320 (ONNX doc) | Not in open release (PRO only) |
| **2026:** Toto 2.0 (`Datadog/Toto-2.0-4m` … `-2.5B`) | 4M–2.5B | Apache-2.0 | Native `target_mask` (concatenated to patch) | Multivariate; **no** exogenous yet | 9 levels 0.1–0.9 | Variable (not documented) | Not yet |
| **2026:** t0 (`theforecastingcompany/t0-alpha`, `-beta`, `-gamma`) | gamma 255.6M tensors | Apache-2.0 | Native: NaN = MISSING; separate PAD mask | Past covariates (in context) + known-future covariates; multivariate via `group_ids` | 21 levels 0.01–0.99 (+ tail extrapolation) | horizon 1024 per pass (autoregressive beyond); max context not found | `forward()` for FT + LoRA walkthrough notebook |

Sources for the table are the per-question findings below.

### Inferences
- For an "outage plus neighbouring sensor or rainfall known during the outage" design, Chronos-2 is the primary candidate. A neighbour or rainfall series goes in as `past_covariates` plus `future_covariates`, NaNs in the target's context are masked natively, and 0.95/0.99 come straight from trained quantile heads. t0-gamma is the closest second, and TiRex-2 is a third, but TiRex-2 runs CPU-only on Kaggle's T4/P100.
- TimesFM 2.5 and 3.0 accept NaN in the input API, but they interpolate it away linearly. During an extreme event the model therefore sees a straight line across the gap, not a "missing" signal. This is a meaningful experimental contrast with the mask-based models.
- Models with samples (Toto 1.0, Sundial) can give 0.99 empirically, but with the default 256 samples (Toto) or 20 (Sundial example), 0.99 estimates are noisy (only about 2–3 samples lie above the 0.99 level at 256).

### Gaps
- No model card or repo reports T4- or P100-specific speed or memory figures.
- I did not read the GIFT-Eval leaderboard Space (it is a dynamic Gradio app). Vendor claims conflict: TimesFM 3.0 says "#1 among all foundation models" ([timesfm README](https://github.com/google-research/timesfm)), while the Toto 2.0 card says Toto-2.0-2.5B is "#1 foundation model on every benchmark" ([Toto-2.0-22m card](https://huggingface.co/Datadog/Toto-2.0-22m)).

## Q1. Exact HF model IDs, parameter counts, licenses, package name and install command

### Takeaway
All 10 requested models plus four 2026 additions have public weights. Moirai 2.0, TimesFM 3.0 and TabPFN-3.5 (TabPFN-TS's default checkpoint) are non-commercial. TiRex uses a revenue-threshold community license. All others are Apache-2.0 or MIT.

### Cited Findings
**Chronos-2 / Chronos-Bolt (Amazon)**
- Model list: `amazon/chronos-2` 120M, `autogluon/chronos-2-synth` 120M, `autogluon/chronos-2-small` 28M; `amazon/chronos-bolt-tiny` 9M, `-mini` 21M, `-small` 48M, `-base` 205M. License Apache-2.0. Install `pip install chronos-forecasting` — verified, [chronos-forecasting README](https://github.com/amazon-science/chronos-forecasting)
- The Chronos-2 card says "120M-parameter, encoder-only" and gives the install as `pip install "chronos-forecasting>=2.0"`, license apache-2.0. The card was last updated 5 Jun 2026 — verified, [HF amazon/chronos-2](https://huggingface.co/amazon/chronos-2)
- Releases: v2.3.0 (2026-06-18), v2.3.1 (2026-07-02), v2.3.2 (2026-09-08) — verified via GitHub API, [releases](https://github.com/amazon-science/chronos-forecasting/releases)
- Dependencies: `torch>=2.2,<3`, `transformers>=4.41,<6`, `accelerate>=1.1.0,<2`; optional `peft>=0.18.1,<1` — verified, [pyproject.toml](https://github.com/amazon-science/chronos-forecasting/blob/main/pyproject.toml)

**TimesFM 2.5 (Google)**
- 2.5 "uses 200M parameters, down from 500M" (released 15 Sep 2025). Install `pip install timesfm[torch]`. Weights up to 2.5 "remain `Apache-2.0`" — verified, [timesfm README](https://github.com/google-research/timesfm)
- HF IDs: `google/timesfm-2.5-200m-pytorch` (DEFAULT_REPO_ID in torch code), `google/timesfm-2.5-200m-flax`, and `google/timesfm-2.5-200m-transformers` (the HF Transformers class `TimesFm2_5ModelForPrediction`) — verified, [timesfm_2p5_torch.py](https://github.com/google-research/timesfm/blob/master/src/timesfm/timesfm_2p5/timesfm_2p5_torch.py), [finetuning README](https://github.com/google-research/timesfm/blob/master/timesfm-forecasting/examples/finetuning/README.md)
- The Hub API reports 231,289,280 tensor params and license apache-2.0 for both `-pytorch` and `-transformers` (200M backbone plus the optional 30M quantile head) — verified, [HF google/timesfm-2.5-200m-pytorch](https://huggingface.co/google/timesfm-2.5-200m-pytorch)
- Covariates (XReg) need extra `timesfm[xreg]` (jax + scikit-learn) or `xreg-cuda` (`jax[cuda12]`) — verified, [timesfm pyproject.toml](https://github.com/google-research/timesfm/blob/master/pyproject.toml)
- Version conflict: the README says "Updated PyPI to `timesfm=2.0.2`" (2 Jul 2026), but repo pyproject is `version = "3.0.2"` — **uncertain** which PyPI version is current, [README](https://github.com/google-research/timesfm); [pyproject](https://github.com/google-research/timesfm/blob/master/pyproject.toml)

**TiRex (NX-AI)**
- `NX-AI/TiRex`, "a 35M parameter pre-trained time series forecasting model based on xLSTM". Install `pip install tirex-ts` (CUDA kernels: `pip install "tirex-ts[cuda,gluonts,hfdataset]"`) — verified, [HF NX-AI/TiRex](https://huggingface.co/NX-AI/TiRex)
- License "nx-ai-community-license". A commercial license is required only if the licensee's revenue exceeds €100,000,000 **and** it incorporates TiRex into a commercial product or service — verified, [TiRex LICENSE](https://huggingface.co/NX-AI/TiRex/blob/main/LICENSE)

**Moirai 2.0 (Salesforce)**
- `Salesforce/moirai-2.0-R-small`, 11.4M params, license cc-by-nc-4.0. The card says "This release is for research purposes only". Install: clone uni2ts, then `pip install -e '.[notebook]'` — verified, [HF moirai-2.0-R-small](https://huggingface.co/Salesforce/moirai-2.0-R-small)
- The Hub search lists only the `-R-small` size of Moirai 2.0 — verified, [HF search](https://huggingface.co/models?search=moirai-2). It was released Aug 2025 — verified, [uni2ts README](https://github.com/SalesforceAIResearch/uni2ts)
- uni2ts pins `torch>=2.1,<2.5`, `gluonts~=0.14.3` — verified, [uni2ts pyproject.toml](https://github.com/SalesforceAIResearch/uni2ts/blob/main/pyproject.toml)

**Toto 1.0 (Datadog)**
- `Datadog/Toto-Open-Base-1.0`, 151M params, apache-2.0. Install `pip install toto-ts` — verified, [HF Toto-Open-Base-1.0](https://huggingface.co/Datadog/Toto-Open-Base-1.0), [toto README](https://github.com/DataDog/toto)
- The repo now calls Toto 1.0 "Legacy". It "is still the right choice if you need **fine-tuning** or **exogenous variable** support" — verified, [toto README](https://github.com/DataDog/toto)

**MOMENT (AutonLab/CMU)**
- `AutonLab/MOMENT-1-small`, `-base`, `-large`. License MIT. Install `pip install momentfm` (v0.1.5; `torch>=2.0.1`, `transformers>=4.54.1`) — verified, [moment README](https://github.com/moment-timeseries-foundation-model/moment), [pyproject](https://github.com/moment-timeseries-foundation-model/moment/blob/main/pyproject.toml)
- Hub API tensor counts: small 37,901,512; base 113,481,608; large 346,368,520; license mit; last modified 2025-03-26 — verified via Hub API, [HF MOMENT-1-large](https://huggingface.co/AutonLab/MOMENT-1-large)

**Sundial (THUML)**
- `thuml/sundial-base-128m`, Apache-2.0, loaded with `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)`. The README says `pip install transformers==4.40.1` — verified, [Sundial README](https://github.com/thuml/Sundial). The card adds "Use this version and Python 3.10 for stable compatibility" — verified, [HF sundial-base-128m](https://huggingface.co/thuml/sundial-base-128m)
- Hub API: 128,329,680 params. The GitHub repo was last updated 2025-09-12, so it is **possibly stale** — verified via API/git

**TabPFN-TS (Prior Labs)**
- `pip install tabpfn-time-series` (v1.4.0, needs `tabpfn>=9.2.0`). Since v1.3.0 (15 Sep 2026) the defaults use TabPFN-3.5 — verified, [tabpfn-time-series README](https://github.com/PriorLabs/tabpfn-time-series), [pyproject](https://github.com/PriorLabs/tabpfn-time-series/blob/main/pyproject.toml)
- The package code is Apache-2.0 (repo LICENSE). The TabPFN-3.5 weights use `tabpfn-3-5-license-v1.0`, granted "for your non-commercial and non-production use". The license explicitly lists Kaggle-hosted "Data Science Competitions" and academic research as Non-Commercial Purposes — verified, [TabPFN-3.5 LICENSE](https://huggingface.co/Prior-Labs/tabpfn_3_5/blob/main/LICENSE)
- "In `LOCAL` mode `tabpfn` downloads its default checkpoint automatically on first init — accept the license at ux.priorlabs.ai first" — verified, [README](https://github.com/PriorLabs/tabpfn-time-series)

**Time-MoE**
- `Maple728/TimeMoE-50M` (base) and `Maple728/TimeMoE-200M` (large), Apache-2.0 — verified, [Time-MoE README](https://github.com/Time-MoE/Time-MoE). Hub tensor totals are 113,352,192 and 453,196,800, which matches 50M/200M *activated* MoE params — verified via Hub API, [HF TimeMoE-200M](https://huggingface.co/Maple728/TimeMoE-200M)
- Dependency conflict: the README says "Time-MoE requires `transformers==4.40.1`", but requirements.txt (after the Mar 2026 commit "Support transformers == 4.57.0") says `transformers>=4.57.0` — conflict, [README](https://github.com/Time-MoE/Time-MoE); [requirements.txt](https://github.com/Time-MoE/Time-MoE/blob/main/requirements.txt)

**2026 additions**
- TimesFM 3.0: `google/timesfm-3.0-pytorch` (created 2026-08-24; Hub reports 330,710,976 params). The weights are under `timesfm-non-commercial-license-v1.0`: "Commercial or production use of downloaded / self-hosted weights is **not permitted**" — verified, [timesfm README](https://github.com/google-research/timesfm), [HF timesfm-3.0-pytorch](https://huggingface.co/google/timesfm-3.0-pytorch)
- TiRex-2: `NX-AI/TiRex-2` (created 2026-06-16), Apache-2.0, `pip install tirex-2` (Python ≥3.11, `torch>=2.8.0`). It "activates 38.4M parameters in univariate mode and an additional 44.1M parameters for multivariate forecasting". Accepted as a NeurIPS 2026 Oral — verified, [tirex-2 README](https://github.com/NX-AI/tirex-2), [pyproject](https://github.com/NX-AI/tirex-2/blob/main/pyproject.toml)
- Toto 2.0 (Apr 2026): `Datadog/Toto-2.0-4m`, `-22m`, `-313m`, `-1B`, `-2.5B`, all apache-2.0. Install `pip install toto-models` (umbrella package that depends on `toto-2`; Python ≥3.12) — verified, [toto README](https://github.com/DataDog/toto), [toto_models/pyproject.toml](https://github.com/DataDog/toto/blob/main/toto_models/pyproject.toml)
- t0 (The Forecasting Company): `theforecastingcompany/t0-alpha` (2026-06-09), `t0-beta` (2026-09-16), `t0-gamma` (2026-10-12), plus ONNX fp16/int8 variants. Apache-2.0. Install `pip install "tfc-t0[torch]>=0.6.0"`. "t0-alpha, t0-beta and t0-gamma are public and download without authentication" — verified, [tfc-t0 README](https://github.com/theforecastingcompany/tfc-t0), [HF t0-gamma](https://huggingface.co/theforecastingcompany/t0-gamma)
- t0-gamma has 255,614,293 tensor params (Hub API). The search summary of the arXiv report says t0-alpha is 102M and t0-beta 256M — gamma verified via Hub API; alpha/beta **uncertain** (from a search snippet of [arXiv 2609.24559](https://arxiv.org/abs/2609.24559))

### Inferences
- For a publishable academic study, all licenses permit research use. If the study's output feeds an operational (commercial) system, avoid Moirai 2.0, TimesFM 3.0 and TabPFN-3.5.

### Gaps
- I did not read TabPFN-3.5's parameter count.
- The PyPI "current version" for timesfm is ambiguous (see conflict above).

## Q2. How does each model handle missing values (NaN) in the context?

### Takeaway
There are three regimes:
- **Native observed-mask:** Chronos-2, Chronos-Bolt, TiRex, TiRex-2, Moirai 2.0, Toto 2.0, t0, and MOMENT (patch-level).
- **Silent interpolation before the network:** TimesFM 2.5 and 3.0.
- **Drop rows or user must impute:** TabPFN-TS drops rows. Sundial, Time-MoE and (likely) Toto 1.0 need the user to impute first.

### Cited Findings
- **Chronos-2**: the context mask is built from NaNs when not given: `else torch.isnan(context).logical_not().to(context.dtype)`. Missing values are zeroed, and a patch is attended only if any value in it is observed: "attention_mask = 1 if at least one item in the patch is observed". The docstring says "If missing, the context_mask will be automatically constructed based on the NaN values in context." The same NaN-to-mask logic applies to `future_covariates` (NaN = unknown future value) — verified, [chronos2/model.py](https://github.com/amazon-science/chronos-forecasting/blob/main/src/chronos/chronos2/model.py)
- **Chronos-Bolt**: same pattern, `mask = ... torch.isnan(context).logical_not()`, with `nanmean`-based scaling — verified, [chronos_bolt.py](https://github.com/amazon-science/chronos-forecasting/blob/main/src/chronos/chronos_bolt.py)
- **TimesFM 2.5**: `value = linear_interpolation(strip_leading_nans(np.array(each_input)))`. The helper's docstring reads "Performs linear interpolation to fill NaN values". The only mask passed to the model marks left padding, not missingness — verified, [timesfm_2p5_base.py](https://github.com/google-research/timesfm/blob/master/src/timesfm/timesfm_2p5/timesfm_2p5_base.py)
- **TimesFM 3.0**: same approach. `target_clean = linear_interpolation(target_clean)`, also applied to past-only and past-future covariate arrays after leading-NaN trimming — verified, [timesfm3_forecaster.py](https://github.com/google-research/timesfm/blob/master/src/timesfm3/torch/timesfm3_forecaster.py)
- **TiRex**: `input_mask` defaults to `torch.isnan(input_token).logical_not()`. Then `input_token = torch.nan_to_num(input_token, nan=self.config.nan_mask_value)` (value 0), and the model input is `torch.cat((input_token, input_mask), dim=2)` — verified, [tirex/models/tirex.py](https://github.com/NX-AI/tirex/blob/main/src/tirex/models/tirex.py)
- **TiRex-2**: "embed the tokens with the 'is-present' indication (i.e., x_mask)": `x_mask = (~torch.isnan(x))`, then `torch.cat((x, x_mask), dim=-1)`. The ONNX doc says "Use NaN for missing values" — verified, [tirex2.py](https://github.com/NX-AI/tirex-2/blob/main/src/tirex2/model/tirex2.py), [docs/how-to/onnx.md](https://github.com/NX-AI/tirex-2/blob/main/docs/how-to/onnx.md)
- **Moirai 2.0**: `past_observed_target = [~np.isnan(x) ...]` (and the same for both covariate types). NaN values are then filled with `CausalMeanImputation()`, commented "check and use the same imputation strategy as pretraining". The module's input projection is `input_dims=patch_size * 2` (values + mask) — verified, [moirai2/forecast.py](https://github.com/SalesforceAIResearch/uni2ts/blob/main/src/uni2ts/model/moirai2/forecast.py), [moirai2/module.py](https://github.com/SalesforceAIResearch/uni2ts/blob/main/src/uni2ts/model/moirai2/module.py). The card mentions "a new patch token embedding which includes missing value information" — verified, [HF card](https://huggingface.co/Salesforce/moirai-2.0-R-small)
- **Toto 1.0**: `padding_mask` docstring: "If padding_mask[..., i] is True, then series[..., i] is _NOT_ padding; i.e., it's a valid value". The backbone passes it to the scaler (`padding_mask=input_padding_mask`). I found no explicit NaN handling or missing-value documentation — verified for code. Whether NaNs in `series` are safe is **uncertain**. [toto/data/util/dataset.py](https://github.com/DataDog/toto/blob/main/toto/data/util/dataset.py), [toto/model/backbone.py](https://github.com/DataDog/toto/blob/main/toto/model/backbone.py)
- **Toto 2.0**: the scaler uses `target_mask & cpm_mask`, and the missing indicator `(~(target_mask & cpm_mask))` is concatenated to each patch before projection. The README says "`has_missing_values=False` (when your context has no gaps) enables Flash Attention kernels... Leave as `True` (default) if `target_mask` contains any `False` entries". The quick-start notebook covers "handle missing values" — verified, [toto2/model.py](https://github.com/DataDog/toto/blob/main/toto2/toto2/model.py), [toto README](https://github.com/DataDog/toto)
- **MOMENT**: the imputation tutorial says the `mask` "denotes masked or unobserved values. We employ mask tokens to replace all patches containing any masked time step". `input_mask` is for padding ("you can provide an input mask with zeros in the padded locations"). `input_mask` has shape `(batch_size, seq_len)`, so it is shared across channels — verified, [imputation.ipynb](https://github.com/moment-timeseries-foundation-model/moment/blob/main/tutorials/imputation.ipynb), [momentfm/models/moment.py](https://github.com/moment-timeseries-foundation-model/moment/blob/main/momentfm/models/moment.py)
- **Sundial**: the patch embedding builds `mask = torch.ones_like(x)` (only left-pad zeros), and generation normalizes with `inputs.mean(...)`/`inputs.std(...)`, which have no NaN guard. So there is no missing-value path — verified code, [modeling_sundial.py](https://huggingface.co/thuml/sundial-base-128m/blob/main/modeling_sundial.py), [ts_generation_mixin.py](https://huggingface.co/thuml/sundial-base-128m/blob/main/ts_generation_mixin.py)
- **TabPFN-TS**: `_handle_missing_values`, with strategy "If a series has ≤1 valid values: fill NaNs with 0; Otherwise: drop rows with NaN targets" — verified, [pipeline.py](https://github.com/PriorLabs/tabpfn-time-series/blob/main/tabpfn_time_series/pipeline.py)
- **Time-MoE**: the README examples normalize with `seqs.mean`/`seqs.std` before calling the model. The modeling code has `loss_masks` for training only and no NaN handling at inference — verified, [Time-MoE README](https://github.com/Time-MoE/Time-MoE), [modeling_time_moe.py](https://github.com/Time-MoE/Time-MoE/blob/main/time_moe/models/modeling_time_moe.py)
- **t0**: "NaN marks a missing observation unless `mask` says otherwise". `mask` values are "`MISSING` for an absent observation, `PAD` for a cell that only pads". "Only all-`PAD` patches are left unattended". The search summary of the arXiv report says missing values are "flagged in the mask and their slot filled with zero" and excluded from the loss — code verified, [t0/forecaster.py](https://github.com/theforecastingcompany/tfc-t0/blob/main/t0/forecaster.py); paper detail per a search snippet of [arXiv 2609.24559](https://arxiv.org/abs/2609.24559)

### Inferences
- Under Chronos-2, a fully-NaN patch of 16 steps drops out of attention entirely. Under t0, a fully-MISSING patch is still attended as a "missing" token (only all-PAD patches are skipped). This is a design difference worth reporting in an outage study.
- TimesFM's linear interpolation means long outages look like ramps. This should hurt most when the outage brackets a peak (the "extremes" regime).
- MOMENT masks at the patch level (8 steps per patch in MOMENT-1, per the paper; patch length not re-verified here). One NaN therefore hides a whole patch, and `input_mask` cannot differ per channel.

### Gaps
- Toto 1.0's behaviour with raw NaN in `series` is undocumented. Test empirically, or set `padding_mask=False` at NaNs and fill them.
- None of the Chronos-2, TiRex, or Moirai 2.0 papers was checked for a reported robustness-to-missingness evaluation.

## Q3. Multivariate input and covariates: past-only vs known-future, and the API

### Takeaway
Chronos-2, t0, TiRex-2 and TimesFM 3.0 natively support both past-only and known-future covariates. Moirai 2.0 supports both through GluonTS-style fields, and Toto 1.0 supports known-future exogenous variables. TimesFM 2.5 only has the external linear XReg. TabPFN-TS uses known-future covariates only. TiRex, Chronos-Bolt, Sundial, Time-MoE and MOMENT have none.

### Cited Findings
- **Chronos-2 API (confirmed)**: `predict()` accepts a list of dicts with `target` (1-d or 2-d for multivariate), `past_covariates` ("past-only covariates or past values of known future covariates") and `future_covariates` ("future values of known future covariates ... length equal to the `prediction_length`"). Categorical covariates must be numpy string arrays. A `predict_df` path takes `future_df` — verified, [chronos2/pipeline.py](https://github.com/amazon-science/chronos-forecasting/blob/main/src/chronos/chronos2/pipeline.py), [README](https://github.com/amazon-science/chronos-forecasting)
- **Chronos-2 group attention**: at model level, `group_ids` groups series. "[1, 1, 1] ... the first two time series are known covariates and the third one needs to be forecasted". "The above setup subsumes tasks with past-only covariates" — verified, [chronos2/model.py](https://github.com/amazon-science/chronos-forecasting/blob/main/src/chronos/chronos2/model.py). The paper abstract says "Chronos-2 employs a group attention mechanism that facilitates in-context learning" across "targets and covariates" — verified, [arXiv 2510.15821](https://arxiv.org/abs/2510.15821)
- The Chronos-2 card lists past-only and known-future real/categorical covariates, and says Chronos and Chronos-Bolt lack native future-covariate support — verified, [HF amazon/chronos-2](https://huggingface.co/amazon/chronos-2)
- **Chronos-Bolt**: covariates only through AutoGluon "covariate regressors" — verified, [HF chronos-bolt-base](https://huggingface.co/amazon/chronos-bolt-base)
- **TimesFM 2.5**: `forecast_with_covariates(inputs, dynamic_numerical_covariates, dynamic_categorical_covariates, static_numerical_covariates, static_categorical_covariates, xreg_mode="xreg + timesfm" | "timesfm + xreg", ridge=...)`. It needs `return_backcast=True` in the compiled config. XReg "first fits an XReg model on the targets, then uses TimesFM to forecast the residuals" (a linear model, not in-context attention) — verified, [timesfm_2p5_base.py](https://github.com/google-research/timesfm/blob/master/src/timesfm/timesfm_2p5/timesfm_2p5_base.py)
- **TimesFM 3.0**: "native **multivariate time-series forecasting**, flexible **covariate support** (both past-only and past-and-future covariates)". The code has `past_only_covariates` (length = context) and `past_future_covariates` (length = context + horizon) — verified, [README](https://github.com/google-research/timesfm), [timesfm3_forecaster.py](https://github.com/google-research/timesfm/blob/master/src/timesfm3/torch/timesfm3_forecaster.py)
- **TiRex**: univariate only. The card points to TiRex-2 for "native multivariate forecasting and past/future-known covariates" — verified, [HF NX-AI/TiRex](https://huggingface.co/NX-AI/TiRex)
- **TiRex-2**: `TimeseriesType(target, past_covariates, future_covariates)`. Past covariates have shape `(num_past_covariates, context_length)`, future-known ones `(num_future_covariates, context_length + prediction_length)` — verified, [docs/how-to/covariates.md](https://github.com/NX-AI/tirex-2/blob/main/docs/how-to/covariates.md)
- **Moirai 2.0**: `Moirai2Forecast` takes `target_dim`, `feat_dynamic_real_dim` (known over context+horizon, with `observed_feat_dynamic_real`) and `past_feat_dynamic_real_dim` (past-only) — verified, [moirai2/forecast.py](https://github.com/SalesforceAIResearch/uni2ts/blob/main/src/uni2ts/model/moirai2/forecast.py)
- **Toto 1.0**: "[Feb 2026] Exogenous covariate support added to Toto 1.0 for fine-tuning and inference". The forecaster takes `future_exogenous_variables`, and "Exogenous variables MUST be placed at the END of the variates/channels dimension" — verified, [toto README](https://github.com/DataDog/toto), [toto/inference/forecaster.py](https://github.com/DataDog/toto/blob/main/toto/inference/forecaster.py)
- **Toto 2.0**: multivariate via alternating time/variate attention. "Fine-tuning and exogenous variable (EV) support are planned for a future 2.0 release but not yet available" — verified, [toto README](https://github.com/DataDog/toto)
- **TabPFN-TS**: known dynamic covariates are used ("Future values must be supplied in `future_df`"). "**Past dynamic** covariates (e.g. weather observations) ... Dropped". Multivariate targets "are decomposed into N independent univariate forecasts" — verified, [tabpfn-time-series README](https://github.com/PriorLabs/tabpfn-time-series)
- **t0**: "Anything you know over the **past** goes in `context`". Known-future covariates go in `future_covariates` `[B, F, context + horizon]`. "NaN over the horizon is read as 0." `group_ids` gives joint multivariate forecasting, but "Cannot be combined with `future_covariates`". Constant-in-context covariates are dropped unless `drop_constant_covariates=False` — verified, [tfc-t0 README](https://github.com/theforecastingcompany/tfc-t0), [t0/forecaster.py](https://github.com/theforecastingcompany/tfc-t0/blob/main/t0/forecaster.py)
- **Sundial, Time-MoE, MOMENT**: none of their READMEs documents covariate inputs. Time-MoE lists "Enable fine-tuning of Time-MoE for forecasting with dynamic features" as an open TODO — verified, [Time-MoE README](https://github.com/Time-MoE/Time-MoE), [Sundial README](https://github.com/thuml/Sundial), [MOMENT README](https://github.com/moment-timeseries-foundation-model/moment)

### Inferences
- For "rainfall known during outage" (a known-future covariate), Chronos-2's `future_covariates` and t0's `future_covariates` are the direct mechanisms.
- For "neighbour sensor observed during the outage window", treat the neighbour as known-future too: in a reconstruction framing its values over the outage are known.
- With t0, a NaN in a future covariate becomes 0 rather than "unknown". Covariate gaps must therefore be handled before calling it. With Chronos-2, NaN in `future_covariates` flips that row to a forecast target.

### Gaps
- I did not verify how Moirai 2.0's in-model handling of `feat_dynamic_real` behaves zero-shot. There is no documented accuracy gain for covariates.

## Q4. Output type: fixed quantile levels, samples, or point; does it reach 0.99?

### Takeaway
Only Chronos-2 and t0 natively output 0.95 and 0.99 (21 trained levels from 0.01 to 0.99). Toto 1.0 and Sundial output samples. Chronos-Bolt, TimesFM 2.5/3.0, TiRex, TiRex-2, Moirai 2.0 and Toto 2.0 are trained on 0.1–0.9 only. MOMENT and Time-MoE are point-only.

### Cited Findings
- **Chronos-2** config `quantiles`: [0.01, 0.05, 0.1, 0.15, ..., 0.9, 0.95, 0.99] (21 levels). `predict_quantiles` defaults to 0.1–0.9 but returns any subset of training levels without interpolation — verified, [HF chronos-2 config.json](https://huggingface.co/amazon/chronos-2/blob/main/config.json), [chronos2/pipeline.py](https://github.com/amazon-science/chronos-forecasting/blob/main/src/chronos/chronos2/pipeline.py)
- **Chronos-Bolt** small/base config `quantiles`: [0.1, ..., 0.9]. For levels outside this range, the code warns: "Quantile predictions will be set to the minimum/maximum levels at which Chronos-Bolt was trained on. This may significantly affect the quality of the predictions." — verified, [chronos-bolt-small config](https://huggingface.co/amazon/chronos-bolt-small/blob/main/config.json), [chronos_bolt.py](https://github.com/amazon-science/chronos-forecasting/blob/main/src/chronos/chronos_bolt.py)
- **TimesFM 2.5**: "The 9 quantiles that the TimesFM 2.5 model was trained to output", `DEFAULT_QUANTILES = (0.1, ..., 0.9)`. `output_quantiles` "Must be a subset of DEFAULT_QUANTILES". The optional `use_continuous_quantile_head` exists "to avoid quantile collapsing" — verified, [configs.py](https://github.com/google-research/timesfm/blob/master/src/timesfm/configs.py)
- **TimesFM 3.0**: default `quantiles` [0.1 ... 0.9]. The README example says "point predictions + 9 quantiles: 0.1 to 0.9" — verified, [timesfm3_forecaster.py](https://github.com/google-research/timesfm/blob/master/src/timesfm3/torch/timesfm3_forecaster.py), [README](https://github.com/google-research/timesfm)
- **TiRex**: `trained_quantiles = [0.1, ..., 0.9]` with an assertion "Only the following quantile_levels are supported" — verified, [tirex/util.py](https://github.com/NX-AI/tirex/blob/main/src/tirex/util.py)
- **TiRex-2**: config `quantiles` [0.1 ... 0.9]. "each forecast is of shape (n_targets, 9 quantiles, prediction_length)" — verified, [HF TiRex-2 config.json](https://huggingface.co/NX-AI/TiRex-2/blob/main/config.json), [tirex-2 README](https://github.com/NX-AI/tirex-2)
- **Moirai 2.0**: config `quantile_levels` [0.1 ... 0.9] — verified, [HF moirai-2.0-R-small config.json](https://huggingface.co/Salesforce/moirai-2.0-R-small/blob/main/config.json)
- **Toto 1.0**: Student-T mixture (`k_components: 24`). The API exposes `.samples`, `.median`, `.quantile(q)`, with an example of `num_samples=256` — verified, [HF Toto-Open-Base-1.0 config](https://huggingface.co/Datadog/Toto-Open-Base-1.0/blob/main/config.json), [toto README](https://github.com/DataDog/toto)
- **Toto 2.0**: "Returns quantiles of shape (9, batch, n_variates, horizon) # Quantile levels: [0.1, 0.2, ..., 0.9]" — verified, [toto README](https://github.com/DataDog/toto)
- **MOMENT**: the forecasting head "is a randomly initilized linear layer which maps MOMENT's embeddings to the forecasting horizon". Output is a point forecast or reconstruction — verified, [forecasting.ipynb](https://github.com/moment-timeseries-foundation-model/moment/blob/main/tutorials/forecasting.ipynb)
- **Sundial**: "Not only the mean or quantiles, you can get any statistical predictions with a set of generated samples" (`model.generate(..., num_samples=...)`) — verified, [Sundial README](https://github.com/thuml/Sundial)
- **TabPFN-TS**: `DEFAULT_QUANTILE_CONFIG = [0.1, ..., 0.9]`. A user-supplied `quantiles` list is passed through to the TabPFN regressor's `output_type="main"` quantile output — verified, [defaults.py](https://github.com/PriorLabs/tabpfn-time-series/blob/main/tabpfn_time_series/defaults.py), [tabpfn_adapter.py](https://github.com/PriorLabs/tabpfn-time-series/blob/main/tabpfn_time_series/worker/model_adapters/tabpfn_adapter.py)
- **Time-MoE**: autoregressive point forecasts via `model.generate(...)` — verified, [Time-MoE README](https://github.com/Time-MoE/Time-MoE)
- **t0-gamma**: config `quantile_levels` [0.01, 0.05, ..., 0.95, 0.99]. "Levels between the trained ones are interpolated. Levels beyond them are extrapolated with exponential tails." — verified, [HF t0-gamma config.json](https://huggingface.co/theforecastingcompany/t0-gamma/blob/main/config.json), [t0/forecaster.py](https://github.com/theforecastingcompany/tfc-t0/blob/main/t0/forecaster.py)

### Inferences
- For the 0.95/0.99 tail-scoring part of the study, models limited to 0.1–0.9 need a stated extrapolation rule (for example, a parametric tail fitted to the 0.1–0.9 spread). Otherwise their 0.99 scores reflect clamping (Chronos-Bolt) or are not available.
- This is a confound that should be reported separately from missing-data robustness.

### Gaps
- I did not verify whether TabPFN-3.5's quantiles at 0.99 are well-calibrated.
- I did not confirm whether t0-alpha and t0-beta share gamma's 21-level config (only gamma's config was read).

## Q5. Maximum context length and maximum prediction length

### Takeaway
Context limits range from 512 (MOMENT, fixed) to about 16k (TimesFM 2.5 context+horizon ≤ 16384; TimesFM 3.0 context 15360) and 32768 (TabPFN-TS default slice). Chronos-2 allows 8192 context with a 1024-step single-pass horizon.

### Cited Findings
- **Chronos-2**: `context_length: 8192`, `max_output_patches: 64`, `output_patch_size: 16`, so 1024 steps per pass. Longer contexts are truncated: "truncate context if it's longer than model's context length". Requests beyond `max_output_patches` trigger a warning (the pipeline's `prediction_length > model_prediction_length` branch) — verified, [config.json](https://huggingface.co/amazon/chronos-2/blob/main/config.json), [model.py](https://github.com/amazon-science/chronos-forecasting/blob/main/src/chronos/chronos2/model.py), [pipeline.py](https://github.com/amazon-science/chronos-forecasting/blob/main/src/chronos/chronos2/pipeline.py). The card states 8192 and 1024 — verified, [HF card](https://huggingface.co/amazon/chronos-2)
- **Chronos-Bolt**: `context_length: 2048`, `prediction_length: 64`. There is a warning when `prediction_length > self.model_prediction_length` — verified, [chronos-bolt-base config](https://huggingface.co/amazon/chronos-bolt-base/blob/main/config.json), [chronos_bolt.py](https://github.com/amazon-science/chronos-forecasting/blob/main/src/chronos/chronos_bolt.py)
- **TimesFM 2.5**: `context_limit = 16384`. The compile step raises an error if `max_context + max_horizon > context_limit`. The README says "supports up to 16k context length" and "continuous quantile forecast up to 1k horizon via an optional 30M quantile head" — verified, [timesfm_2p5_base.py](https://github.com/google-research/timesfm/blob/master/src/timesfm/timesfm_2p5/timesfm_2p5_base.py), [timesfm_2p5_torch.py](https://github.com/google-research/timesfm/blob/master/src/timesfm/timesfm_2p5/timesfm_2p5_torch.py), [README](https://github.com/google-research/timesfm)
- **TimesFM 3.0**: `_MAX_CONTEXT_LENGTH = 15360`, input patch 32, output patch 64 — verified, [timesfm3_forecaster.py](https://github.com/google-research/timesfm/blob/master/src/timesfm3/torch/timesfm3_forecaster.py)
- **TiRex**: the max context is not stated in the README or card. The repo benchmark uses `--context_lengths 2048` — max **uncertain**, [tirex benchmark](https://github.com/NX-AI/tirex/blob/main/benchmark/benchmark.py)
- **TiRex-2**: `context_len: 2048`, `future_len: 320`. Shorter contexts "are left-padded with NaN, as in training". The ONNX guide says "`prediction_length` can be at most 320" — verified, [HF TiRex-2 config.json](https://huggingface.co/NX-AI/TiRex-2/blob/main/config.json), [docs/how-to/forecasting.md](https://github.com/NX-AI/tirex-2/blob/main/docs/how-to/forecasting.md), [onnx.md](https://github.com/NX-AI/tirex-2/blob/main/docs/how-to/onnx.md)
- **Moirai 2.0**: config `max_seq_len: 512`, `patch_size: 16`, `num_predict_token: 4`. Context is a user hyperparameter (`context_length`). The card gives no explicit maximum — **uncertain**, [config.json](https://huggingface.co/Salesforce/moirai-2.0-R-small/blob/main/config.json)
- **Toto 1.0 / 2.0**: "Supports variable prediction horizons and context lengths". The 1.0 example uses a 4096-step context and a 336-step horizon. For 2.0, `decode_block_size` 768 is recommended for "horizons ≳1000" — verified (no hard max documented), [toto README](https://github.com/DataDog/toto)
- **MOMENT**: "An input time series of length $T=512$ timesteps" — verified, [imputation.ipynb](https://github.com/moment-timeseries-foundation-model/moment/blob/main/tutorials/imputation.ipynb)
- **Sundial**: "Context Length: up to 2880" — verified, [HF sundial-base-128m](https://huggingface.co/thuml/sundial-base-128m). Config: `output_token_lens: [720]`, `max_position_embeddings: 10000` — verified, [config.json](https://huggingface.co/thuml/sundial-base-128m/blob/main/config.json)
- **Time-MoE**: "the maximum sequence length for Time-MoE is **4096** ... recommended that **the sum of `context_length` and `prediction_length` does not exceed 4096**" — verified, [Time-MoE README](https://github.com/Time-MoE/Time-MoE)
- **TabPFN-TS**: `max_context_length: int = 32768`, docstring "lower to 4096 for fastest inference at a small accuracy cost" — verified, [pipeline.py](https://github.com/PriorLabs/tabpfn-time-series/blob/main/tabpfn_time_series/pipeline.py)
- **t0**: `DEFAULT_MAX_HORIZON = 1024`, "continuing auto-regressively past `max_horizon`" — verified, [t0/forecaster.py](https://github.com/theforecastingcompany/tfc-t0/blob/main/t0/forecaster.py)

### Inferences
- For multi-day outages in 15-minute or hourly sensor data, Chronos-2 (8192) and TimesFM 2.5 (about 16k) can hold weeks of context. MOMENT's fixed 512 window is the tightest constraint.

### Gaps
- Max context is undocumented for TiRex, Moirai 2.0, Toto 1.0/2.0 and t0.

## Q6. Officially supported fine-tuning path (LoRA/PEFT) and reported GPU memory

### Takeaway
Chronos-2 has the cleanest official LoRA path (`Chronos2Pipeline.fit(finetune_mode="lora")`). TimesFM 2.5 has an official LoRA example through HF Transformers + PEFT, and t0 ships a LoRA notebook. No official source reports fine-tuning GPU memory for a 16 GB card.

### Cited Findings
- **Chronos-2**: signature `fit(inputs, prediction_length, validation_inputs=None, finetune_mode: Literal["full","lora"]="full", lora_config=None, context_length=None, learning_rate=1e-6, num_steps=1000, batch_size=256, ...)` returns a new pipeline. "When finetune_mode="lora", we recommend using a higher value of the learning rate, such as 1e-5". The default LoRA config is `r=8, lora_alpha=16` with targets `self_attention.q/k/v/o`, `output_patch_embedding.output_layer`, and more. Without `peft` installed, it falls back to full fine-tuning with a warning. The docstring says "When fine-tuning with covariates, we recommend building the inputs with the `chronos.chronos2.preprocess` helpers" — verified, [chronos2/pipeline.py](https://github.com/amazon-science/chronos-forecasting/blob/main/src/chronos/chronos2/pipeline.py)
- **Chronos-Bolt**: there is no `fit` in the chronos package (only `chronos2/pipeline.py` defines `def fit`). "AutoGluon offers effortless **fine-tuning** of Chronos models" — verified, [HF chronos-bolt-base](https://huggingface.co/amazon/chronos-bolt-base)
- **TimesFM 2.5**: "Parameter-efficient fine-tuning of TimesFM 2.5 using **HuggingFace Transformers** and **PEFT (LoRA)**". With `target_modules="all-linear"` and `r=4` this "adds only ~0.6% trainable parameters (~1.4M out of ~232M)". Install `pip install transformers accelerate peft pandas pyarrow scikit-learn`. "**Do not** normalise your data externally" — verified, [finetuning README](https://github.com/google-research/timesfm/blob/master/timesfm-forecasting/examples/finetuning/README.md) (added 9 Apr 2026 per [README](https://github.com/google-research/timesfm))
- **TimesFM 3.0**: no fine-tuning path found in the repo or README — gap
- **TiRex**: "If you are interested in models fine-tuned on your data or with different pretraining, please contact us" — verified, [tirex README](https://github.com/NX-AI/tirex). **TiRex-2**: fine-tuning is listed among "TiRex-2 PRO" features — verified, [tirex-2 README](https://github.com/NX-AI/tirex-2)
- **Moirai**: "Aug 2025: Enhanced the fine-tuning module and added examples for running on LSF benchmark" (examples are under `project/moirai-1/`) — verified, [uni2ts README](https://github.com/SalesforceAIResearch/uni2ts). A Moirai-2-specific fine-tune recipe was not found — **uncertain**
- **Toto 1.0**: "[Feb 2026] Fine-tuning support added to Toto 1.0 (training script, configs, and tutorial notebook)" plus a "Fine-tuning Tutorial ... with or without exogenous covariates". **Toto 2.0**: not yet — verified, [toto README](https://github.com/DataDog/toto)
- **MOMENT**: "**The forecasting head is randomly initialized, so it must be trained on your data.**" — verified, [forecasting.ipynb](https://github.com/moment-timeseries-foundation-model/moment/blob/main/tutorials/forecasting.ipynb). The PTB-XL tutorial says "The code also supports LoRA ... simply add a flag" (`--lora`) — verified, [ptbxl_classification.ipynb](https://github.com/moment-timeseries-foundation-model/moment/blob/main/tutorials/ptbxl_classification.ipynb). "All these experiments can be reproduced on a single NVIDIA A6000 GPU with 48 GiB RAM" — verified, [MOMENT README](https://github.com/moment-timeseries-foundation-model/moment)
- **Sundial**: "Code for fine-tuning is on its way and will be available soon!" (the repo has been unchanged since 2025-09-12) — verified, [Sundial README](https://github.com/thuml/Sundial)
- **Time-MoE**: full fine-tuning via `python main.py -d <data_path>` (jsonl `sequence` format). `torch_dist_run.py` covers single- or multi-GPU — verified, [Time-MoE README](https://github.com/Time-MoE/Time-MoE)
- **t0**: "`forward` takes the same `TimeSeries` and runs a single differentiable pass over it ... That is the entry point for fine-tuning". The CHANGELOG lists "a LoRA fine-tuning walkthrough" notebook — verified, [tfc-t0 README](https://github.com/theforecastingcompany/tfc-t0), [CHANGELOG.md](https://github.com/theforecastingcompany/tfc-t0/blob/main/CHANGELOG.md)

### Inferences
- For the "LoRA fine-tune one model" arm, Chronos-2 is the lowest-risk choice: one official API call, covariate-aware, and the same quantile head as zero-shot. Its default `batch_size=256` was likely sized for larger GPUs; expect to reduce it on a 16 GB T4, especially since bf16 is disabled there (see Q8).

### Gaps
- No official GPU-memory numbers exist for LoRA fine-tuning on 16 GB cards for any model.

## Q7. Reported inference speed / memory figures

### Takeaway
Vendors report figures only for A10G or A100 GPUs (or Apple CPUs). I found no T4 or P100 numbers.

### Cited Findings
- Chronos-2: "delivering over 300 time series forecasts per second on a single A10G GPU" — verified, [HF amazon/chronos-2](https://huggingface.co/amazon/chronos-2)
- Chronos-Bolt: claimed "up to 250 times faster and 20 times more memory-efficient than the original Chronos models of the same size" — verified, [chronos-forecasting README](https://github.com/amazon-science/chronos-forecasting). The Bolt card says "Chronos-Bolt (Base) also surpasses the original Chronos (Large) model in terms of the forecasting accuracy while being over 600 times faster" — verified, [HF chronos-bolt-base](https://huggingface.co/amazon/chronos-bolt-base)
- Toto 2.0 table (single A100, batch 8, 1024-step single-pass forecast): 4m is 16 MB fp32 at about 3.8 ms; 22m is 84 MB at about 5.0 ms; 313m is 1.2 GB at about 15.4 ms; 1B is 3.9 GB at about 20.9 ms; 2.5B is 9.1 GB at about 36.2 ms — verified, [HF Toto-2.0-22m](https://huggingface.co/Datadog/Toto-2.0-22m)
- Sundial: inference times range from 249 ms (lookback 672, forecast 16) to 949 ms (lookback 2880, forecast 720, 20 samples). The two sources disagree on hardware: the GitHub README labels it "Apple M1 Pro CPU (16 GB)", while the HF card says "Hardware: A100-40G GPU" — conflict between [Sundial README](https://github.com/thuml/Sundial) and [HF card](https://huggingface.co/thuml/sundial-base-128m)
- t0: BENCHMARKS.md reports Apple-MLX latencies, for example about 10.7–14.6 ms for batch 1, context 512, horizon 64 — verified, [BENCHMARKS.md](https://github.com/theforecastingcompany/tfc-t0/blob/main/BENCHMARKS.md) (not GPU-relevant)
- Toto 1.0: "For optimal inference speed, it's recommended to install xformers and flash-attention". No figures are given — verified, [toto README](https://github.com/DataDog/toto)

### Inferences
- Weight sizes are small (≤ about 1.4 GB fp32 for everything except Toto-2.0-1B/2.5B and TimesFM 3.0), so all models should fit on a 16 GB card for zero-shot inference. Batch size and context will set peak memory. This is inferred from parameter counts, not measured.

### Gaps
- No T4 or P100 throughput or memory figures for any model. TiRex has a benchmark script, but I extracted no numbers from it ([tirex/benchmark](https://github.com/NX-AI/tirex/tree/main/benchmark)).

## Q8. Known issues on Kaggle T4/P100 (bf16, flash-attention, compute capability, torch/transformers pins)

### Takeaway
The biggest blockers:
- TiRex-2 cannot use T4/P100 GPUs at all.
- TiRex's fast CUDA kernels need compute capability ≥ 8.0, so use `backend="torch"`.
- Moirai's uni2ts pins `torch<2.5`.
- Sundial pins `transformers==4.40.1`.
- Toto 2.0 needs Python ≥3.12 and its pyproject pins `torch>=2.14.0`.
- Chronos-2 fine-tuning silently drops to fp32 on pre-Ampere GPUs.

### Cited Findings
- **Chronos-2 fit**: `tf32=has_sm80 and not use_cpu`, `bf16=has_sm80 and not use_cpu`, `optim="adamw_torch_fused"`. So bf16 and tf32 are enabled only on sm80+ GPUs; T4 (sm75) and P100 (sm60) train in fp32 — verified, [chronos2/pipeline.py](https://github.com/amazon-science/chronos-forecasting/blob/main/src/chronos/chronos2/pipeline.py). The weights are stored as `torch_dtype: float32` — verified, [config.json](https://huggingface.co/amazon/chronos-2/blob/main/config.json)
- **TiRex**: "The CUDA kernels require GPU hardware that support CUDA compute capability 8.0 or later". `load_model(..., backend="torch" | "cuda")` "Defaults to cuda when xlstm is installed, else torch", with an automatic switch to torch when xlstm is missing. `compile=True` "only works with the torch backend". "TiRex is currently only tested on Linux and MacOS" — verified, [tirex README](https://github.com/NX-AI/tirex), [tirex/base.py](https://github.com/NX-AI/tirex/blob/main/src/tirex/base.py), [HF card](https://huggingface.co/NX-AI/TiRex)
- **TiRex-2**: "TiRex-2 runs on NVIDIA GPUs with compute capability 8.0 (Ampere) or newer. Older cards — Turing (7.5), Volta (7.0) and earlier — cannot run `device="cuda"`; use `device="cpu"` instead." On Linux, Triton compiles the recurrence kernels on first use and a C compiler (gcc) is needed — verified, [tirex-2 docs/faq.md](https://github.com/NX-AI/tirex-2/blob/main/docs/faq.md)
- **TimesFM 2.5 (torch)**: `torch_compile: bool = True` by default, which wraps `self.model.forward = torch.compile(...)`. Attention uses `F.scaled_dot_product_attention` — verified, [timesfm_2p5_torch.py](https://github.com/google-research/timesfm/blob/master/src/timesfm/timesfm_2p5/timesfm_2p5_torch.py), [torch/transformer.py](https://github.com/google-research/timesfm/blob/master/src/timesfm/torch/transformer.py). XReg needs JAX (`xreg` / `xreg-cuda` extras) — verified, [pyproject.toml](https://github.com/google-research/timesfm/blob/master/pyproject.toml)
- **Moirai 2.0 / uni2ts**: `"torch>=2.1,<2.5"` — verified, [uni2ts pyproject.toml](https://github.com/SalesforceAIResearch/uni2ts/blob/main/pyproject.toml)
- **Toto 1.0**: `from_pretrained` turns off memory-efficient attention when xFormers is absent (`if not XFORMERS_AVAILABLE ...: config["use_memory_efficient_attention"] = False`), so xFormers is optional. The repo's `requirements.txt` pins `torch==2.7.0` (for editable installs) — verified, [toto/model/toto.py](https://github.com/DataDog/toto/blob/main/toto/model/toto.py), [requirements.txt](https://github.com/DataDog/toto/blob/main/requirements.txt)
- **Toto 2.0**: "Python 3.12+, PyTorch 2.5+, CUDA-capable device (Ampere generation or newer recommended for optimal performance)" per the README, but `toto2/pyproject.toml` lists `"torch>=2.14.0"` — conflict between [toto README](https://github.com/DataDog/toto) and [toto2/pyproject.toml](https://github.com/DataDog/toto/blob/main/toto2/pyproject.toml). With gaps present, `has_missing_values=True` disables the Flash-Attention fast path — verified, [README](https://github.com/DataDog/toto)
- **Sundial**: `pip install transformers==4.40.1 # Use this version and Python 3.10 for stable compatibility`, plus `trust_remote_code=True` — verified, [HF sundial-base-128m](https://huggingface.co/thuml/sundial-base-128m)
- **Time-MoE**: flash-attn is "[Optional but **recommended**]" (`pip install flash-attn==2.6.3`). The transformers pin conflicts between the README (`==4.40.1`) and requirements.txt (`>=4.57.0`) — verified, [Time-MoE README](https://github.com/Time-MoE/Time-MoE), [requirements.txt](https://github.com/Time-MoE/Time-MoE/blob/main/requirements.txt)
- **TabPFN-TS**: the README's Getting Started comment says "uses the cloud client by default — no GPU needed", but the code default is `tabpfn_mode: TabPFNMode = TabPFNMode.LOCAL` ("Default: TabPFNMode.LOCAL") — conflict between [README](https://github.com/PriorLabs/tabpfn-time-series) and [pipeline.py](https://github.com/PriorLabs/tabpfn-time-series/blob/main/tabpfn_time_series/pipeline.py). CLIENT mode sends data to Prior Labs' cloud API. Anonymous telemetry is on by default (`TABPFN_DISABLE_TELEMETRY=1` disables it) — verified, [README](https://github.com/PriorLabs/tabpfn-time-series)
- **t0**: `requires-python >=3.11`, torch extra `torch>=2.4` — verified, [tfc-t0 pyproject.toml](https://github.com/theforecastingcompany/tfc-t0/blob/main/pyproject.toml)
- **MOMENT**: `torch>=2.0.1`, `transformers>=4.54.1`, `requires-python >=3.10`. No GPU-specific notes — verified, [pyproject.toml](https://github.com/moment-timeseries-foundation-model/moment/blob/main/pyproject.toml)

### Inferences
- T4 is a Turing (sm75) GPU, so every "Ampere-or-newer" requirement above excludes it. This follows from the TiRex-2 FAQ's mapping of Turing to 7.5; I did not separately verify the T4 to Turing mapping on NVIDIA's site.
- P100 is Pascal (sm60) and is even more restricted. torch.compile (TimesFM 2.5's default) and Triton-based kernels may fail on P100; pass `torch_compile=False` if compilation errors. This is unverified and based on general knowledge that Triton targets sm70+.
- FlashAttention-2 (Time-MoE's `flash-attn==2.6.3`, Toto's optional flash path) generally requires Ampere+, so expect to run Time-MoE and Toto with default eager/SDPA attention on T4. This is unverified here.
- Kaggle images ship a recent torch/transformers. uni2ts's `torch<2.5` pin and Sundial's `transformers==4.40.1` pin will force downgrades or isolated environments. I did not verify Kaggle's current image versions (Python, torch, transformers).
- For TabPFN-TS on Kaggle, explicitly set `TabPFNMode.LOCAL` and accept the TabPFN-3.5 license at ux.priorlabs.ai. CLIENT mode would send study data to a third-party API.

### Gaps
- Current Kaggle image versions (Python, torch, transformers, CUDA) were not checked.
- No official T4 or P100 compatibility statements exist for Chronos-2, TimesFM, Moirai, MOMENT, Sundial or t0.

## Q9. Other widely used open TSFMs released in 2026 with native missing-value or covariate handling

### Takeaway
Four 2026 releases are directly relevant:
- **TimesFM 3.0** (Aug 2026): native multivariate and covariates, NaNs interpolated, non-commercial weights.
- **TiRex-2** (Jun 2026; NeurIPS 2026 Oral): Apache-2.0, native mask and covariates, no pre-Ampere GPU support.
- **Toto 2.0** (Apr 2026): Apache-2.0, 4M–2.5B params, native `target_mask`, no covariates yet.
- **t0** (alpha Jun, beta Sep, gamma Oct 2026; The Forecasting Company): Apache-2.0, native NaN mask, known-future covariates, 0.01–0.99 quantiles, LoRA notebook.

Chronos-2-small (28M, `autogluon/chronos-2-small`) is a lighter variant within the Chronos-2 family.

### Cited Findings
- TimesFM 3.0, "out" August 2026, "native support for past-only and past-and-future dynamic covariates". The README claims rank #1 on fev-bench, the TIME benchmark, and GIFT-Eval among foundation models — vendor claim, [timesfm README](https://github.com/google-research/timesfm)
- TiRex-2 "forecasts one or many target variates directly from their history, optionally conditioned on past and future-known covariates ... all zero-shot" — verified, [tirex-2 README](https://github.com/NX-AI/tirex-2)
- Toto 2.0 "[Apr 2026] ... five model sizes from 4m to 2.5B parameters". Technical report [arXiv 2605.20119](https://arxiv.org/abs/2605.20119) — verified, [toto README](https://github.com/DataDog/toto)
- t0 "produces probabilistic forecasts using historical and known-future covariates" — verified, [tfc-t0 README](https://github.com/theforecastingcompany/tfc-t0). Per the search snippet of its report, known-future covariates raise skill "by 6.3 percentage points across 30 tasks" — **uncertain** (search summary only; abstract not fetched), [arXiv 2609.24559](https://arxiv.org/abs/2609.24559)
- `autogluon/chronos-2-small` has 28M params — verified, [chronos-forecasting README](https://github.com/amazon-science/chronos-forecasting)
- TimeH2O (H2O.ai) was found in search. It is described as having open weights under an "H2O Model Non-Commercial License" and being trained with missing values. Not verified: I did not open the primary page, [H2O blog](https://h2o.ai/blog/2026/timeh2o-foundation-models)
- TS-ICL ([arXiv 2606.05878](https://arxiv.org/abs/2606.05878)) claims state-of-the-art imputation. Weight availability is not verified — **uncertain**

### Inferences
- If the study wants a second mask-native model with 0.99 quantiles and LoRA, t0-gamma is the most comparable alternative to Chronos-2.
- TiRex-2 is worth including as a CPU-run baseline. It has 2048 context and a 320 horizon, and its small active parameter count makes CPU inference plausible; CPU speed was not measured.

### Gaps
- t0's maximum context length and its model-card benchmark numbers were not extracted.
- TimeH2O and TS-ICL licenses and weights were not verified.
- I did not check for other 2026 releases (for example, newer Moirai, Sundial or IBM Granite TTM versions). Neither the uni2ts nor the Sundial repo shows a 2026 model release.
