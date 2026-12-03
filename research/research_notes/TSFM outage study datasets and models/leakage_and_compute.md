# TSFM pretraining-data leakage risk and Kaggle compute limits (as of 3 Dec 2026)

Legend: **[V]** = verified by reading the primary source (paper, model card, repo file, official docs, or raw data file) in this session. **[U]** = uncertain: from a search snippet, a secondary source, or a page that could not be fully read. Where I computed something myself it is under "Inferences", not "Cited Findings".

## A1. What pretraining corpora did each model use?

### Takeaway
Most of the models draw on the same two public pools: the **Chronos training datasets** (`autogluon/chronos_datasets`) and **GIFT-Eval Pretrain** (a leakage-filtered subset of Salesforce's LOTSA). On top of that, each adds synthetic data and sometimes private data (Datadog observability data for Toto, Salesforce operational data for Moirai 2.0). MOMENT (Time-series Pile) and Sundial (TimeBench, which includes ERA5) differ from the rest. TabPFN-TS is the only one whose prior is purely synthetic.

### Cited Findings
**Chronos-2 (amazon/chronos-2, 120M; small 28M)**
- [V] Trained on a "Subset of Chronos Datasets (excluding test portion of datasets that overlap with GIFT-Eval)", a "Subset of GIFT-Eval Pretrain", and "Synthetic univariate and multivariate data". — [Chronos-2 HF card](https://huggingface.co/amazon/chronos-2)
- [V] Technical report (Ansari et al., arXiv 2510.15821, Oct 2025), Table 6, lists every real univariate training dataset: Electricity, **KDD Cup (2018)** (1H, 1D; 270 series; Nature), M4 (Daily/Hourly/Monthly/Weekly), Mexico City Bikes, Pedestrian Counts, Solar, Taxi, Uber TLC, **USHCN**, **Weatherbench**, Wiki, Wind Farms, **Temperature-Rain**, London Smart Meters, Alibaba/Azure/Borg cloud traces, LargeST, Q-Traffic, Buildings 900K. Beijing/China Air Quality, ERA5, CMIP6, Subseasonal and Saugeen are **not** listed. — [Chronos-2 report](https://arxiv.org/html/2510.15821v1)
- [V] Multivariate training data is entirely synthetic: "multivariatizers" applied to AR, ETS, TSI and KernelSynth base series, plus the TSI and TCM generators. — [Chronos-2 report](https://arxiv.org/html/2510.15821v1)
- [V] Leakage statements: fev-bench: "None of these datasets or tasks were seen by Chronos-2 during training". GIFT-Eval: "did not overlap with the test portions of any GIFT-Eval task" but "does include partial overlap with the training portions of some GIFT-Eval datasets". — [Chronos-2 report](https://arxiv.org/html/2510.15821v1)
- [U] Search results surfaced another arXiv ID, "Chronos-2: A foundation model for multivariate time series forecasting" (arxiv.org/pdf/2610.41956). I could not confirm that it is an official Amazon report. Treat it as unverified. — [search result](https://arxiv.org/pdf/2610.41956)

**Chronos-Bolt (amazon/chronos-bolt-*)**
- [V] T5 encoder-decoder "trained on nearly 100 billion time series observations". The card does not list the corpus. It states the models had "no prior exposure" to the 27 Chronos Benchmark II datasets. The card's `new_version` field points to amazon/chronos-2. — [Chronos-Bolt base card](https://huggingface.co/amazon/chronos-bolt-base)
- [V] The original Chronos's dataset-level exposure is in the Meyer et al. lineage CSV. Chronos = P (pretraining) on Brazilian Cities Temperature, USHCN, Weatherbench (Daily/Hourly/Weekly), and Wind Farms. Chronos = T/T (in-domain train/test) on KDD Cup 2018 and Temperature Rain. Chronos = ZS on Weather (Australia). It has no entry for Saugeen. — [Meyer et al. lineage CSV](https://github.com/DAG-UPB/rethinking-tsfm-evaluation/blob/main/lineage-analysis/Time-Series-Foundation-Models-Lineage.csv)

**TimesFM 2.5 (google/timesfm-2.5-200m-pytorch)**
- [V] Pretrained on GiftEvalPretrain, Wikimedia Pageviews ("cutoff Nov 2023"), Google Trends top queries ("cutoff EoY 2022"), and synthetic/augmented data. The card makes no statement about GIFT-Eval leakage. — [TimesFM 2.5 card](https://huggingface.co/google/timesfm-2.5-200m-pytorch)
- [V] 200M parameters (down from 500M in 2.0). Context up to 16k. Optional 30M quantile head gives continuous quantiles up to a 1k horizon. — [TimesFM GitHub README](https://github.com/google-research/timesfm)
- [V] Version context: TimesFM **3.0** is now the latest checkpoint. Its weights are under a separate **non-commercial** license, while weights up to 2.5 remain Apache-2.0. — [TimesFM GitHub README](https://github.com/google-research/timesfm)

**TiRex (NX-AI/TiRex, 35M, xLSTM)**
- [V] HF card metadata lists training datasets `autogluon/chronos_datasets` and `Salesforce/GiftEvalPretrain`. — [TiRex HF card](https://huggingface.co/NX-AI/TiRex)
- [U] The TiRex-1.1-gifteval card says it uses a subset of GiftEvalPretrain plus synthetic data, "cleaned to remove overlap with the GIFT-Eval test set" (from a search summary; I did not open the card). — [TiRex-1.1-gifteval card](https://huggingface.co/NX-AI/TiRex-1.1-gifteval)
- [V] Lineage CSV (TiRex column): P on Beijing Air Quality, China Air Quality, Subseasonal, Subseasonal Precipitation, USHCN, Weatherbench, Brazilian Cities Temperature. T/T on KDD Cup 2018 and Temperature Rain. ZS on Saugeen and Jena Weather. — [lineage CSV](https://github.com/DAG-UPB/rethinking-tsfm-evaluation/blob/main/lineage-analysis/Time-Series-Foundation-Models-Lineage.csv)

**Moirai 2.0 (Salesforce/moirai-2.0-R-small)**
- [V] Pretrained on a "Subset of GIFT-Eval Pretrain, and Train datasets (Non-leaking historical context)", "Mixup data generated from non-leaking subsets of Chronos Dataset", synthetic data, and "Internal Salesforce operational data". The card also notes a filter that removes non-forecastable, low-quality series. — [Moirai 2.0 HF card](https://huggingface.co/Salesforce/moirai-2.0-R-small)
- [U] The paper (arXiv 2511.11698) reports about 36M series and about 295B observations in total. GIFT-Eval Pretrain contributes 3.25M series / 230B observations, and the GIFT-Eval TrainTest train split contributes 144K series. Chronos-Mixup and KernelSynth are also included (from a search summary of the paper). — [Moirai 2.0 paper](https://arxiv.org/html/2511.11698v3)
- [V] Moirai 1.x was trained on full LOTSA. LOTSA includes `saugeenday`, `kdd_cup_2018_with_missing`, `temperature_rain_with_missing`, `us_births`, `beijing_air_quality`, `china_air_quality`, `era5_1989…2018`, `cmip6_1850…2010`, `subseasonal`, `subseasonal_precip`, `oikolab_weather`, `weather`. — [LOTSA dataset file tree](https://huggingface.co/datasets/Salesforce/lotsa_data)

**GIFT-Eval Pretrain (the shared pool)**
- [V] Contains `beijing_air_quality`, `china_air_quality`, `era5_1989` … `era5_2018` (30 yearly folders), `cmip6_1850` … `cmip6_2010`, `subseasonal`, `subseasonal_precip`, `oikolab_weather`, `weather`, `wind_power`, `solar_power`, and others. It does **not** contain `saugeenday`, `kdd_cup_2018`, `temperature_rain`, `us_births`, `hospital`, `M4`, `car_parts`, `covid_deaths`, `restaurant`, `hierarchical_sales`. Those are LOTSA datasets withheld because they appear in GIFT-Eval test. — [GiftEvalPretrain file tree](https://huggingface.co/datasets/Salesforce/GiftEvalPretrain); compare [LOTSA tree](https://huggingface.co/datasets/Salesforce/lotsa_data)
- [V] GIFT-Eval describes GiftEvalPretrain as "a non-leaking pretraining dataset". — [GIFT-Eval README](https://github.com/SalesforceAIResearch/gift-eval)

**Toto 1.0 (Datadog/Toto-Open-Base-1.0, 151M)**
- [V] Training data: "~1 trillion points from Datadog internal systems (no customer data)", public GIFT-Eval Pretrain and Chronos datasets, and synthetic data at "~1/3 of training data". The card says "over 2 trillion time series data points" overall. — [Toto HF card](https://huggingface.co/Datadog/Toto-Open-Base-1.0)
- [V] Lineage CSV (Toto column): P on ERA5 (ClimateLearn), CMIP6, Beijing/China Air Quality, Subseasonal, USHCN, Weatherbench, Oikolab Weather. T/T on Saugeen, KDD Cup 2018, Temperature Rain, Jena Weather. — [lineage CSV](https://github.com/DAG-UPB/rethinking-tsfm-evaluation/blob/main/lineage-analysis/Time-Series-Foundation-Models-Lineage.csv)
- [V] **Toto 2.0** (4M to 2.5B parameters) now exists. Per the repo, "Fine-tuning and exogenous variable (EV) support are planned for a future 2.0 release but not yet available". Toto 1.0 gained fine-tuning support in Feb 2026. — [Toto GitHub](https://github.com/DataDog/toto)

**MOMENT (AutonLab/MOMENT-1-*)**
- [V] Pretrained on the Time-series Pile (`AutonLab/Timeseries-PILE`). — [MOMENT HF card](https://huggingface.co/AutonLab/MOMENT-1-large); [MOMENT GitHub](https://github.com/moment-timeseries-foundation-model/moment)
- [V] Lineage CSV (MOMENT column): 212 datasets marked P, mostly UCR archive, plus Monash datasets including **Saugeen** (P), **KDD Cup 2018** (P), Temperature Rain (P), Sunspot (P), Weather (Australia) (P), Wind Farms/Wind Power (P). — [lineage CSV](https://github.com/DAG-UPB/rethinking-tsfm-evaluation/blob/main/lineage-analysis/Time-Series-Foundation-Models-Lineage.csv)
- [V] Training compute: NVIDIA RTX A6000, 404 GPU hours. — [MOMENT HF card](https://huggingface.co/AutonLab/MOMENT-1-large)

**Sundial (thuml/sundial-base-128m)**
- [V] Card metadata lists datasets `thuml/UTSD`, `Salesforce/lotsa_data`, `autogluon/chronos_datasets`. The model is "pre-trained on 1 trillion time points with 128M parameters". — [Sundial HF card](https://huggingface.co/thuml/sundial-base-128m)
- [V] TimeBench includes "substantial meteorological data" citing ERA5. Synthetic data is a small share (0.05%, KernelSynth). The paper states "All evaluated datasets are excluded from the pre-training dataset". — [Sundial paper](https://arxiv.org/html/2502.00816)
- [U] The TimeBench table bibliography cites ERA5-Land (from a truncated WebFetch read of the paper). — [Sundial paper](https://arxiv.org/html/2502.00816)
- [V] Lineage CSV (Sundial column): P on six ERA5 rows, CMIP6, Beijing/China Air Quality, Subseasonal, USHCN, Weatherbench. T/T on Saugeen, KDD Cup 2018, Temperature Rain, Oikolab Weather. — [lineage CSV](https://github.com/DAG-UPB/rethinking-tsfm-evaluation/blob/main/lineage-analysis/Time-Series-Foundation-Models-Lineage.csv)

**TabPFN-TS**
- [V] Since v1.3.0 (15 Sep 2026) the package defaults to **TabPFN-3.5**, "a tabular foundation model pretrained purely on synthetic data". A fine-tuned "TabPFN-TS-3" checkpoint also exists. The default engine is the cloud `tabpfn-client` (CLIENT mode). LOCAL mode requires accepting a license at ux.priorlabs.ai. — [tabpfn-time-series GitHub](https://github.com/PriorLabs/tabpfn-time-series)

### Inferences
- Any model trained on "GIFT-Eval Pretrain" (TimesFM 2.5, TiRex, Moirai 2.0, Toto, and Chronos-2 for a subset) may have seen ERA5 (1989–2018), CMIP6, Beijing/China air quality and subseasonal climate data. For Chronos-2, Table 6 rules these out. For the other models, "subset" is not itemised, so exposure is possible, not confirmed.
- The Meyer CSV's "Moirai" column describes Moirai 1.x (LOTSA), not Moirai 2.0. The CSV has no TimesFM 2.5 or Moirai 2.0 column. Its "Chronos-2" column holds only 4 ZS entries and its "TabPFN-TS" column is empty, so for these models rely on the model cards and reports above, not the CSV.

### Gaps
- Which exact GiftEvalPretrain subsets TimesFM 2.5, TiRex and Moirai 2.0 used is not published at dataset level in the sources I read.
- Chronos-Bolt's training corpus is not itemised on its card. I assume, but have not verified, that it matches the original Chronos corpus.
- Toto's and Moirai 2.0's private data cannot be audited.
- Sundial TimeBench's full table (Table 4 / Figure 3 domain ratios) was truncated in my read.

## A2. Do the corpora include CAMELS/Caravan/USGS streamflow, Monash river flow (Saugeen), air quality/PM2.5, tide/sea level, or ERA5/reanalysis?

### Takeaway
- **Streamflow (CAMELS / Caravan / USGS):** no corpus lists them. **Tide/sea level (NOAA CO-OPS):** no corpus lists them. **EPA AQS California PM2.5:** none of the specific stations appear.
- **Air quality in general:** several models did see it, through KDD Cup 2018 (Beijing/London air quality), Beijing Air Quality and China Air Quality.
- **Saugeen river flow:** seen by MOMENT, Moirai 1.x, Sundial and Toto (in-domain train/test). It is excluded from GIFT-Eval Pretrain.
- **ERA5 / reanalysis:** widely present (Sundial, Toto, Moirai, GIFT-Eval Pretrain). This creates an indirect, temporal-overlap leakage pathway, because Caravan's forcings are ERA5-Land.

### Cited Findings
- [V] The 401-dataset lineage CSV contains no rows for CAMELS, Caravan, USGS, NWIS, streamflow, hydrology, tide or sea level. A regex search for river|stream|hydro|flow|sea|tide|usgs|water returned only Saugeen (Monash) among hydrology-like datasets. — [lineage CSV](https://github.com/DAG-UPB/rethinking-tsfm-evaluation/blob/main/lineage-analysis/Time-Series-Foundation-Models-Lineage.csv)
- [V] Meyer et al.'s paper text does not mention CAMELS, Caravan, streamflow, hydrology, KDD Cup 2018, Beijing PM2.5, sea level, tide or ERA5. — [Meyer et al. v3](https://arxiv.org/html/2510.13654v3)
- [V] Saugeen (Monash, "Nature") exposure per the CSV: TimesFM (1.0) = ZS; Moirai = T/T; Moirai-MoE = T/T; MOMENT = P; Sundial = T/T; TiRex = ZS; Toto = T/T; GIFT-Eval = ZS (test). No Chronos entry. — [lineage CSV](https://github.com/DAG-UPB/rethinking-tsfm-evaluation/blob/main/lineage-analysis/Time-Series-Foundation-Models-Lineage.csv)
- [V] KDD Cup 2018 (Monash, air quality) exposure per the CSV: Chronos = T/T; Moirai = T/T; MOMENT = P; Sundial = T/T; TiRex = T/T; Toto = T/T; GIFT-Eval = ZS. Chronos-2's Table 6 also lists KDD Cup (2018) as training data. — [lineage CSV](https://github.com/DAG-UPB/rethinking-tsfm-evaluation/blob/main/lineage-analysis/Time-Series-Foundation-Models-Lineage.csv); [Chronos-2 report](https://arxiv.org/html/2510.15821v1)
- [V] Beijing Air Quality and China Air Quality (LOTSA "Others") are P for Moirai, Moirai-MoE, Sundial, TiRex, Toto and GIFT-Eval Pretrain. — [lineage CSV](https://github.com/DAG-UPB/rethinking-tsfm-evaluation/blob/main/lineage-analysis/Time-Series-Foundation-Models-Lineage.csv); [GiftEvalPretrain tree](https://huggingface.co/datasets/Salesforce/GiftEvalPretrain)
- [V] ERA5 exposure per the CSV:
  - ERA5 (ClimateLearn) is P for Moirai, Moirai-MoE, Sundial, Toto and GIFT-Eval Pretrain.
  - ERA5 (Muñoz-Sabater et al., 2021, i.e. ERA5-Land) rows are P for Sundial.
  - CMIP6 is P for Moirai, Sundial, Toto and GIFT-Eval Pretrain.
  - Weatherbench is P for Chronos, Sundial, TiRex and Toto.
  - [lineage CSV](https://github.com/DAG-UPB/rethinking-tsfm-evaluation/blob/main/lineage-analysis/Time-Series-Foundation-Models-Lineage.csv)
- [V] GIFT-Eval Pretrain's ERA5 folders cover years 1989–2018. — [GiftEvalPretrain tree](https://huggingface.co/datasets/Salesforce/GiftEvalPretrain)
- [V] Caravan (Kratzert et al., 2023, *Scientific Data*) covers 6,830 catchments. It replaced the original CAMELS forcings with ERA5-Land reanalysis, and its streamflow records start no earlier than 1981 to match ERA5-Land. — [Caravan paper](https://www.nature.com/articles/s41597-023-01975-w)
- [V] fev-bench's only air-quality task is UCI Air Quality, from an Italian city (Vito et al., 2008), hourly and daily. — [fev-bench v5](https://arxiv.org/html/2509.26468v5); [fev_datasets tree](https://huggingface.co/datasets/autogluon/fev_datasets)
- [V] Prior hydrology evidence: He et al. (arXiv 2511.11849) evaluated Chronos-Bolt-base and Sundial-base-128m zero-shot on CAMELS-US (671 catchments; 137-catchment validation set). An LSTM with exogenous inputs got streamflow RMSE 0.0161, against 0.0238 for Chronos-Bolt and 0.0252 for Sundial. — [He et al.](https://arxiv.org/html/2511.11849v1)

**Leakage table (study domain × model)**

Key: "none listed" means no matching dataset in the model's card, report or the Meyer CSV. It does not prove absence: private and "subset" data are unauditable.

| Model | CAMELS/Caravan/USGS streamflow | Saugeen river (Monash) | Air quality / PM2.5 | Tide / sea level | ERA5 / reanalysis / climate |
|---|---|---|---|---|---|
| Chronos-2 | none listed [V] | not in Table 6 [V] | KDD Cup 2018 (train portion) [V] | none listed [V] | Weatherbench, USHCN, Temperature-Rain [V]; no ERA5/CMIP6 [V] |
| Chronos-Bolt | none listed (corpus not itemised) [U] | none (Chronos column) [V] | Chronos: KDD Cup 2018 T/T [V] | none listed [U] | Chronos: Weatherbench, USHCN P [V] |
| TimesFM 2.5 | none listed [V] | not in GiftEvalPretrain [V] | possible via GiftEvalPretrain (Beijing/China AQ) [U] | none listed [V] | possible via GiftEvalPretrain (ERA5 1989–2018, CMIP6) [U] |
| TiRex | none listed [V] | ZS only [V] | Beijing/China AQ P; KDD Cup 2018 T/T [V] | none listed [V] | Weatherbench, Subseasonal, USHCN P [V]; ERA5 not marked [V] |
| Moirai 2.0 | none listed; internal Salesforce ops data unknown [V] | possible via GIFT-Eval train split [U] | possible via GiftEvalPretrain and KDD train split [U] | none listed [V] | possible via GiftEvalPretrain subset [U] |
| Toto 1.0 | none listed; Datadog internal data unknown [V] | T/T [V] | Beijing/China AQ P; KDD T/T [V] | none listed [V] | ERA5, CMIP6, Weatherbench P [V] |
| MOMENT | none listed [V] | P [V] | KDD Cup 2018 P [V] | none listed [V] | none marked [V] |
| Sundial | none listed [V] | T/T [V] | Beijing/China AQ P; KDD T/T [V] | none listed [V] | ERA5 (incl. ERA5-Land rows) P [V] |
| TabPFN-TS | n/a: synthetic prior [V] | n/a [V] | n/a [V] | n/a [V] | n/a [V] |

### Inferences
- **Direct leakage risk for the three target domains is low** for USGS/CAMELS/Caravan streamflow, EPA AQS California PM2.5 and NOAA CO-OPS water levels. None appear in any itemised corpus.
- **Domain familiarity is uneven across models.** Models that saw KDD Cup 2018 or Beijing/China AQ (hourly PM2.5 and other pollutants) have seen hourly PM2.5 dynamics: Chronos-2, Chronos, TiRex, Toto, Sundial, MOMENT, Moirai. That can advantage them on the PM2.5 task without any series being duplicated. This is the "familiarity" effect described in arXiv 2609.10357 (see A3).
- **Indirect leakage pathway for streamflow covariates.** Caravan forcings are ERA5-Land. Sundial's TimeBench includes ERA5-Land rows, and GIFT-Eval Pretrain contains ERA5 for 1989–2018, which overlaps CAMELS/Caravan periods. If the study feeds Caravan ERA5-Land covariates, or evaluates on historical periods, correlated reanalysis series from the same dates may have been in pretraining. This is Meyer et al.'s "temporal overlap of correlated train and test series" case.
- **Mitigation.** Choose test windows after the latest model release. USGS NWIS, EPA AQS and NOAA CO-OPS all publish recent data, so this is feasible. Approximate release dates: Chronos-2 on 20 Oct 2025 per the [Chronos README](https://github.com/amazon-science/chronos-forecasting); TimesFM 2.5 in Sept 2025 per the [TimesFM README](https://github.com/google-research/timesfm); Moirai-2.0-R-small in Aug 2025 per the [uni2ts README](https://github.com/SalesforceAIResearch/uni2ts). Note that a temporal hold-out removes window memorisation, not domain familiarity.
- If the study cites Saugeen or other Monash river-flow series as a "hydrology sanity check", MOMENT, Sundial, Toto and Moirai 1.x results there are contaminated.

### Gaps
- No source states whether Datadog or Salesforce internal data contain any environmental sensor series. Presumably not, but this is unverifiable.
- I did not verify which ERA5 variables are in GIFT-Eval Pretrain or TimeBench. In particular I did not check for runoff variables, which would matter most for streamflow.
- Coverage of NOAA tide data in UTSD (a Sundial source) was not checked.

## A3. Meyer et al. (2025/2026) on TSFM pretraining overlap: citation, method, reusable table

### Takeaway
The paper is Meyer, Kaltenpoth, Zalipski & Müller (Paderborn University), arXiv:2510.13654. It covers 22 TSFMs and 401 datasets, and finds that only 6% of the datasets were never used in any model's pretraining or fine-tuning. A **machine-readable dataset × model lineage CSV is public on GitHub** and can be reused directly. It already has columns for Chronos, Chronos-2, TimesFM, Moirai, MOMENT, Sundial, TabPFN-TS, TiRex, Toto and Gift-Eval.

### Cited Findings
- [V] Citation: Marcel Meyer, Sascha Kaltenpoth, Kevin Zalipski, Oliver Müller, "Rethinking Evaluation in the Era of Time Series Foundation Models: (Un)known Information Leakage Challenges", arXiv:2510.13654 (v3 revised 25 Feb 2026). No venue is listed. v1 was titled "Time Series Foundation Models: Benchmarking Challenges and Requirements", and v2 "Challenges and Requirements for Benchmarking…". — [arXiv v3](https://arxiv.org/html/2510.13654v3); [v1](https://arxiv.org/html/2510.13654v1)
- [V] Method: 22 TSFMs from TMLR, ICML, NeurIPS, ICLR, WWW and their workshops, through Jan 2026. "For each model, every dataset was categorized into one of three roles": pre-training (P), train/test (T/T) or zero-shot (ZS). Categorisation sometimes required reading the paper, appendix or source code. — [arXiv v3](https://arxiv.org/html/2510.13654v3)
- [V] Headline: "Only 6% of these 401 datasets have never appeared in any model's pre-training or fine-tuning corpus." Two leakage types: "(1) train-test sample overlaps arising from the multi-purpose reuse of datasets and (2) temporal overlap of correlated train and test series." — [arXiv v3](https://arxiv.org/html/2510.13654v3)
- [V] The 22 models in Table 1: ForecastPFN, GPT4TS, Lag-Llama, LLMTime, Time-LLM, Chronos, TimesFM, Moirai, MOMENT, Timer, UniTime, TinyTimeMixer, Time-MoE, Moirai-MoE, VisionTS, LightGTS, Sundial, TimesFM-ICL, ROSE, FlowState, TiRex, Toto. Chronos-2, TimesFM 2.5 and Moirai 2.0 are not in Table 1. — [arXiv v3](https://arxiv.org/html/2510.13654v3)
- [V] Reusable table: repo [DAG-UPB/rethinking-tsfm-evaluation](https://github.com/DAG-UPB/rethinking-tsfm-evaluation), file `lineage-analysis/Time-Series-Foundation-Models-Lineage.csv`. It has 401 data rows. Columns: Dataset, Source, Domain, Frequency, then one column per model (Chronos, TimesFM, Moirai, Moirai-MoE, Time-GPT, ForecastPFN, MOMENT, Lag-Llama, GPT4TS, Timer, VisionTS, TTM, LLMTime, Time-LMM, UniTime, Time-MoE, Chronos-2, Flowstate, LightGTS, Sundial, TabPFN-TS, Time-MoE2, TinyTimeMixer, TiRex, Toto, YingLong, Gift-Eval, Flowstate(T), TimesFM-ICL, ROSE). Cell values are P, T/T, ZS, "possible P" or "P/ZS". — [lineage CSV](https://github.com/DAG-UPB/rethinking-tsfm-evaluation/blob/main/lineage-analysis/Time-Series-Foundation-Models-Lineage.csv)
- [V] Non-empty cell counts per model in the CSV: MOMENT P=212, T/T=16, ZS=6; Toto P=94, T/T=59, ZS=6; Sundial P=86, T/T=35, ZS=6; Moirai P=64, T/T=34, ZS=10; TiRex P=49, T/T=15, ZS=43; TimesFM P=20, ZS=25; Chronos P=13, T/T=15, ZS=28; Chronos-2 ZS=4; TabPFN-TS none. — computed from the [lineage CSV](https://github.com/DAG-UPB/rethinking-tsfm-evaluation/blob/main/lineage-analysis/Time-Series-Foundation-Models-Lineage.csv)
- [V] Caveat in the CSV: the Frequency column is "W" for many rows where the true frequency differs, so it looks like a placeholder. — [lineage CSV](https://github.com/DAG-UPB/rethinking-tsfm-evaluation/blob/main/lineage-analysis/Time-Series-Foundation-Models-Lineage.csv)
- [U] Rob Hyndman's post "Evaluating time series foundation model claims" summarises Meyer et al. as a 2025 study (401 datasets, 22 models, 6% never used). It recommends rolling-origin evaluation on one's own data rather than relying on leaderboards. This is from search snippets only: the page sits behind a bot-check and I could not read it. — [Hyndman, Hyndsight](https://fpp.robjhyndman.com/hyndsight/foundation_models.html)
- [V] Related: Naser Moghadasi & Ghaderi, "A Later Test Set Is Not a New Domain: Pretraining Familiarity Survives a Contamination-Free Hold-Out" (arXiv 2609.10357, 9 Sep 2026). With test data published after every model's release, pretrained models still win 5 of 7 series groups, and the advantage tracks corpus familiarity. TimesFM outranks Chronos by −0.53 ranks on Wikipedia versus −0.09 elsewhere. The authors argue for "domain hold-outs defined relative to disclosed pretraining corpora". — [arXiv 2609.10357](https://arxiv.org/abs/2609.10357)

### Inferences
- The lineage CSV can be forked and extended with rows for CAMELS-US, Caravan, EPA AQS and NOAA CO-OPS (all empty) and columns for TimesFM 2.5 and Moirai 2.0 (filled from the cards above). That gives a citable leakage table built on an existing published artifact.
- Cite as Meyer et al. (2025) for arXiv v1 (Oct 2025), or note v3 (2026). Some later papers cite it as 2026.

### Gaps
- The repository licence for the CSV was not checked. Check it before redistributing.
- I could not confirm the exact wording or date of Hyndman's post.

## A4. Do GIFT-Eval and fev-bench include hydrology or air-quality series, and do they publish leakage notes?

### Takeaway
GIFT-Eval's test set includes one river-flow series (Saugeen) and one air-quality dataset (KDD Cup 2018). fev-bench includes UCI Air Quality but no hydrology. Neither has tide data. Both track leakage explicitly: GIFT-Eval with a binary "TestData Leakage" column and a "zero-shot" model type; fev-bench with self-reported per-task overlap, imputation of leaky results and a "Leakage (%)" column.

### Cited Findings
- [V] GIFT-Eval test/train-test datasets: LOOP_SEATTLE, M_DENSE, SZ_TAXI, bitbrains (2), bizitobs (3), car_parts, covid_deaths, electricity, ett1/ett2, hierarchical_sales, hospital, **jena_weather**, **kdd_cup_2018_with_missing**, m4 (6), restaurant, **saugeenday**, solar, **temperature_rain_with_missing**, us_births. — [GiftEval dataset tree](https://huggingface.co/datasets/Salesforce/GiftEval)
- [V] GIFT-Eval leaderboard: added "TestData Leakage", "a binary indicator specifying whether any test data was present in the training set". The "zero-shot" model type requires no test leakage **and** no use of any GIFT-Eval training split. The "pretrained" type may include GIFT-Eval train splits. Submissions declare `"testdata_leakage": "Yes" | "No"`. — [GIFT-Eval README](https://github.com/SalesforceAIResearch/gift-eval)
- [U] The original GIFT-Eval paper found that leakage from pretraining "can boost performance on the corresponding test sets", more so at longer horizons. It retrained Moirai on GIFT-Eval Pretrain to control for this (search snippet of the paper). — [GIFT-Eval paper](https://arxiv.org/pdf/2410.10393)
- [V] fev-bench (Shchur et al., arXiv 2509.26468; v5 revised 4 Nov 2026): 100 tasks in seven domains (Energy, Nature, Cloud, Mobility, Econ, Health, Retail). Weather/environment tasks are **UCI Air Quality** (H, D), Jena Weather and Solar with Weather. There are no hydrology, sea-level or tide tasks. — [fev-bench v5](https://arxiv.org/html/2509.26468v5); [fev_datasets tree](https://huggingface.co/datasets/autogluon/fev_datasets)
- [V] fev-bench leakage protocol: "contributors must report, for each model–task pair, whether any part of the dataset" was used in training. For affected tasks, "we discard the submitted results on the affected tasks and impute them with the scores of the strongest fully zero-shot univariate model at release time". — [fev-bench v5](https://arxiv.org/html/2509.26468v5)
- [V] fev-bench "Leakage (%)" column: Moirai-2.0 = 28, TimesFM-2.5 = 10, FlowState = 8, Toto-1.0 = 8, TiRex = 1, Chronos-2 = 0, Chronos-Bolt = 0, TabPFN-TS = 0. — [fev-bench v5](https://arxiv.org/html/2509.26468v5)

### Inferences
- Results on Saugeen or KDD Cup 2018 from GIFT-Eval cannot serve as clean hydrology or air-quality priors for Moirai, MOMENT, Sundial or Toto.
- The fev-bench Leakage (%) figures are useful as a model-level contamination prior in the paper's discussion. Moirai 2.0 has the highest self-reported overlap.

### Gaps
- I did not read the current GIFT-Eval leaderboard's per-model TestData Leakage values. The Space is JS-rendered and I did not open it.

## B1. Kaggle limits in late 2026

### Takeaway
Kaggle's official docs, read live on 3 Dec 2026, give:
- **Weekly GPU quota:** 30 hours, "or sometimes higher".
- **Session length:** 12 h for CPU/GPU sessions and for Save & Run All; 9 h for TPU.
- **GPUs:** P100 (16 GB) or 2× T4.
- **Memory and CPU:** 29 GB RAM and 4 CPU cores on GPU machines.
- **Disk:** 20 GB auto-saved in /kaggle/working.
- **Datasets:** 200 GB per dataset and 200 GB of private datasets in total, with view/edit collaborator sharing.

**Critical:** Kaggle's Terms forbid one person from operating more than one account.

### Cited Findings
- [V] "12 hours execution time for CPU and GPU notebook sessions and 9 hours for TPU notebook sessions". — [Kaggle Notebooks docs](https://www.kaggle.com/docs/notebooks)
- [V] Hardware per docs:
  - CPU session: 4 CPU cores, 30 GB RAM.
  - P100: "1 Nvidia Tesla P100 GPU, 4 CPU cores, 29 Gigabytes of RAM".
  - T4 x2: "2 Nvidia Tesla T4 GPUs, 4 CPU cores, 29 Gigabytes of RAM".
  - TPU: a TPU v3-8 option and a "TPU 1VM" with 96 CPU cores and 330 GB RAM.
  - "Free GPU availability is limited: in busy times, you might be placed in a queue."
  - [Kaggle Notebooks docs](https://www.kaggle.com/docs/notebooks)
- [V] Disk: "20 Gigabytes of auto-saved disk space (/kaggle/working)" and "Up to 20 GBs of output from a Notebook may be saved to disk in /kaggle/working". The docs also list "Additional scratchpad disk space (outside /kaggle/working) that will not be saved outside of the current session", with **no size stated**. — [Kaggle Notebooks docs](https://www.kaggle.com/docs/notebooks)
- [V] Weekly GPU quota: "The quota resets weekly and is 30 hours or sometimes higher depending on demand and resources". — [Kaggle Efficient GPU Usage docs](https://www.kaggle.com/docs/efficient-gpu-usage)
- [V] Colab Pro and Pro+ subscribers "will get 15 and 30 hours of extra GPU hours per week respectively on Kaggle". This is described as a limited-time promotion. — [Kaggle Notebooks docs](https://www.kaggle.com/docs/notebooks)
- [V] Interactive idle timeout: "20 minutes of idle time". Save & Run All "creates a new session with a completely clean state and runs your notebook from top to bottom", and "the entire Notebook must execute within 12 hours (9 hours for TPU notebooks)". Scheduled runs (daily/weekly/monthly) are also offered. — [Kaggle Notebooks docs](https://www.kaggle.com/docs/notebooks)
- [V] Internet: "make sure 'Internet' is enabled in the Settings pane (it will be by default if it's a new notebook)". — [Kaggle Notebooks docs](https://www.kaggle.com/docs/notebooks)
- [V] Docker images are updated "about every two weeks", so package versions drift between runs. — [Kaggle Notebooks docs](https://www.kaggle.com/docs/notebooks)
- [V] Datasets: "200GB per dataset limit", "200GB max private datasets", and "A max of 50 top-level files". Archives are uncompressed on upload. Datasets can be created from local files, remote URLs, GitHub repos or notebook outputs. — [Kaggle Datasets docs](https://www.kaggle.com/docs/datasets)
- [V] Sharing: private datasets are "visible only to you and your collaborators". Collaborators get "Can view" or "Can edit". Organization-owned datasets add all org members as editors. Notebooks are private by default, with separate sharing (Options > Sharing). — [Kaggle Datasets docs](https://www.kaggle.com/docs/datasets)
- [V] **Multiple accounts:** "You also may not have, control, or operate under more than one active Kaggle account or Kaggle User ID". Violations may lead to "banning your user account" (Terms effective 22 June 2025). — [Kaggle Terms of Use](https://www.kaggle.com/terms)
- [U] Kaggle product updates: session limit raised from 9 h to 12 h for CPU/GPU, and a "floating" quota that can exceed 30 h (search snippets). — [Kaggle product update](https://www.kaggle.com/product-feedback/302908); [floating quota post](https://www.kaggle.com/product-feedback/173129)

### Inferences
- **Account policy.** "Several Kaggle accounts" is only ToS-compliant if each account belongs to a different team member who runs their own notebooks. Pooling one person's multiple accounts risks bans. Share inputs via one private dataset (or a Kaggle Organization) with collaborators, and share code via notebook collaborators.
- **Weekly budget.** About 30 GPU-h per account per week, so N members give about 30·N GPU-h/week. Each job must fit in 12 h, so checkpoint and shard long runs. Count the T4 x2 as 2 independent 16 GB GPUs. Quota is consumed per session, not per GPU, so running two shards in parallel on the two T4s roughly doubles throughput per quota hour (my inference).
- **Disk.** Keep raw CAMELS/Caravan/AQS/CO-OPS extracts as private datasets (200 GB cap) rather than in /kaggle/working (20 GB). Write forecasts as compact parquet.
- **Reproducibility.** Pin package versions with a pip freeze or Dependency Manager, because images update biweekly.

### Gaps
- No official figure for /kaggle/temp (scratch) size or for the maximum number of concurrent GPU sessions per account.
- Whether phone verification is still required for GPU or internet was not stated in the docs I read.
- The docs pages carry no "last updated" date (Terms: effective 22 June 2025).

## B2. Reported inference throughput / latency (T4-class GPU or CPU)

### Takeaway
I found **no published T4 or P100 numbers** for any of these models. The best comparable source is fev-bench's runtime table on a single A10G (24 GB). Chronos-Bolt, TiRex, Moirai-2.0, Chronos-2 and TimesFM-2.5 are all fast (≤2 s per 100 series end-to-end). Toto-1.0 is about 10–100× slower, and TabPFN-TS slower still. Plan to benchmark on Kaggle hardware.

### Cited Findings
- [V] fev-bench v5, hardware "single NVIDIA A10G GPU with 24GB RAM". Median end-to-end runtime (training plus inference across all evaluation windows), normalised to 100 series per task:
  - Chronos-2: 0.8 s
  - Chronos-Bolt: 0.3 s
  - TimesFM-2.5: 1.9 s
  - TiRex: 0.2 s
  - Moirai-2.0: 0.4 s
  - Toto-1.0: 22.3 s
  - TabPFN-TS: 109.4 s
  - [fev-bench v5](https://arxiv.org/html/2509.26468v5)
- [V] The Chronos-2 report (v1) gives older, differently normalised fev-bench median runtimes (s): Chronos-2 3.6, TiRex 1.4, TimesFM-2.5 16.9, Toto-1.0 90.7, TabPFN-TS 305.5. — [Chronos-2 report](https://arxiv.org/html/2510.15821v1)
- [V] Chronos-2 throughput: about 300 series/s on one A10G, for a batch of 1,024 series with context 2,048 and horizon 64. The 28M small model gives "nearly 2× faster inference". CPU inference is supported. — [Chronos-2 report](https://arxiv.org/html/2510.15821v1); [Chronos-2 card](https://huggingface.co/amazon/chronos-2)
- [V] Chronos-Bolt: "up to 250 times faster and 20 times more memory-efficient than the original Chronos models of the same size". Bolt-Base is "over 600 times faster" than Chronos-Large. It can be deployed on CPU or GPU. — [Chronos-Bolt card](https://huggingface.co/amazon/chronos-bolt-base)
- [V] Sundial on an Apple M1 Pro CPU (16 GB), from the repo table:
  - context 672, horizon 16, 1 sample: 249 ms
  - context 2,880, horizon 16: 510 ms
  - context 2,880, horizon 720: 510 ms
  - context 2,880, horizon 1,440: 789 ms
  - context 2,880, horizon 720, 20 samples: 949 ms
  - [Sundial GitHub](https://github.com/thuml/Sundial)
- [V] Toto: install xFormers and flash-attention "for optimal speed and reduced memory usage". `toto.compile()` is optional. The study takes the median over 256 samples for point forecasts. — [Toto card](https://huggingface.co/Datadog/Toto-Open-Base-1.0). For Toto 2.0, `has_missing_values=False` enables Flash Attention kernels. — [Toto GitHub](https://github.com/DataDog/toto)
- [V] TimesFM 2.5 card gives no hardware or speed figures. The example uses `torch_compile=True`, and QKV fusion was added "for speed optimization". — [TimesFM 2.5 card](https://huggingface.co/google/timesfm-2.5-200m-pytorch)
- [U] On DGX Spark (not T4), with context 512 and horizon 96, warm median latency was 86.0 ms for TimesFM 2.5 and 6.5 ms for Chronos-2 (blog; seen in search snippet only). — [classmethod blog](https://dev.classmethod.jp/en/articles/dgx-spark-timeseries-fm-3-bench/)

### Inferences
- Model sizes are all small for a 16 GB GPU: Chronos-2 120M, TimesFM 2.5 200M (+30M head), TiRex 35M, Toto 151M, Sundial 128M. In fp32, weights alone are about 0.14–0.9 GB (parameters × 4 bytes), so memory is dominated by batch × context activations, not weights. Inference on T4 should be throughput-bound, not memory-bound (my arithmetic, not a published figure).
- **Budget sketch.** Total runtime ≈ (number of series × number of rolling windows ÷ throughput) per model. Toto-1.0 (sampling-based, 256 samples) and TabPFN-TS dominate cost. Benchmark each model once on a T4 with a fixed batch before allocating quota; A10G→T4 slowdown factors are not published.
- TabPFN-TS in its default CLIENT mode sends data to Prior Labs' cloud API. Its runtime then depends on the API rather than Kaggle GPUs, and it needs internet enabled.

### Gaps
- No T4 or P100 throughput figures for Chronos-2, Chronos-Bolt, TimesFM 2.5, TiRex, Moirai 2.0 or Toto were found in model cards, papers or blogs.
- GIFT-Eval publishes no runtime table.

## B3. Reported memory/time for fine-tuning Chronos-2 (full or LoRA)

### Takeaway
LoRA fine-tuning has been officially supported since chronos-forecasting v2.2.0 (8 Dec 2025), via `Chronos2Pipeline.fit(..., finetune_mode="lora")`. Defaults are r=8 and alpha=16 on the attention projections plus the output layer, with 1,000 steps and batch 256. **No official memory or wall-time figures are published.**

### Cited Findings
- [V] Release history: v2.1.0 (21 Nov 2025) changed the default fine-tuning LR and removed the "experimental" label, and "strongly recommend[s] upgrading" for fine-tuning. v2.2.0 (8 Dec 2025) added "Support for low-rank adaption (LoRA) fine-tuning". v2.2.1 updated the quick-start notebook with a LoRA example. v2.3.0 (18 Jun 2026): "Fine-tuning with `Chronos2Pipeline.fit()` now supports larger-than-memory datasets". v2.3.2 (8 Sep 2026) fixed LoRA adapter loading with peft>=0.20. — [chronos-forecasting releases](https://github.com/amazon-science/chronos-forecasting/releases)
- [V] `fit()` signature defaults: `learning_rate=1e-6`, `num_steps=1000`, `batch_size=256`, context length defaults to the model's 2048. Default LoRA config: `LoraConfig(r=8, lora_alpha=16, target_modules=["self_attention.q","self_attention.v","self_attention.k","self_attention.o","output_patch_embedding.output_layer"])`. HF Trainer settings: `optim="adamw_torch_fused"`, linear LR schedule, no warmup, `gradient_accumulation_steps=1`, `save_strategy="no"`. — [chronos2/pipeline.py](https://github.com/amazon-science/chronos-forecasting/blob/main/src/chronos/chronos2/pipeline.py) (last commit to file 14 Aug 2026)
- [V] Quick-start notebook guidance: learning rate "default: 1e-6, we recommend a higher learning rate such as 1e-5 for LoRA". The worked examples use `num_steps=1000, batch_size=32` with `learning_rate=1e-5` (full) and `1e-4` (LoRA). Caution: "fine-tuning may not improve over zero-shot (and may even worsen accuracy sometimes)" with limited data. The notebook sets `CUDA_VISIBLE_DEVICES="0"` ("Use only 1 GPU"). — [chronos-2-quickstart.ipynb](https://github.com/amazon-science/chronos-forecasting/blob/main/notebooks/chronos-2-quickstart.ipynb)
- [V] The Chronos-2 technical report describes no LoRA or full fine-tuning experiments. The only extra stage is long-context post-training (2048→8192). — [Chronos-2 report](https://arxiv.org/html/2510.15821v1)
- [V] For comparison, TimesFM 2.5 has an official LoRA fine-tuning example (HF Transformers + PEFT) in `timesfm-forecasting/examples/finetuning/`. TiRex offers no public fine-tuning ("please contact us"). Toto 1.0 has had fine-tuning since Feb 2026. — [TimesFM README](https://github.com/google-research/timesfm); [TiRex GitHub](https://github.com/NX-AI/tirex); [Toto GitHub](https://github.com/DataDog/toto)

### Inferences
- **Memory estimate (my arithmetic, not published).** Chronos-2 has 120M parameters. Full fine-tuning in fp32 with AdamW needs about 16 bytes/param for weights, gradients and two Adam moments, about 1.9 GB before activations. LoRA (r=8) adds only a tiny trainable set. With batch 32–256 and context 2048, activations dominate. On a 16 GB T4, start at batch 32 (the notebook's value) and increase, or reduce context length.
- **Time.** Unknown on T4. A 1,000-step run should be measured in a short pilot (e.g., 100 steps) before committing quota.

### Gaps
- No official or community-reported GPU memory or wall-clock figures for Chronos-2 full or LoRA fine-tuning on any GPU were found.

## B4. T4-specific constraints (bf16, fp16)

### Takeaway
T4 (Turing, compute capability 7.5) and P100 (Pascal, SM 6.0) lack native bf16. Chronos-2's `fit()` automatically disables bf16 and TF32 below SM 8.0, so it trains in **fp32** on Kaggle GPUs. TiRex's custom sLSTM CUDA kernels **require compute capability ≥ 8.0**, so on Kaggle it must run without the `[cuda]` extra. Avoid the `torch_dtype=torch.bfloat16` used in Chronos-Bolt's example on T4/P100.

### Cited Findings
- [V] Chronos-2 fine-tuning: `has_sm80 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8`, then `tf32=has_sm80 and not use_cpu` and `bf16=has_sm80 and not use_cpu`. Inference casts context and covariates to `torch.float32`. — [chronos2/pipeline.py](https://github.com/amazon-science/chronos-forecasting/blob/main/src/chronos/chronos2/pipeline.py)
- [V] TiRex: "The CUDA kernels require GPU hardware that support CUDA compute capability 8.0 or later." They are compiled on first load and used automatically when the `xlstm` package is installed (`pip install "tirex-ts[cuda,…]"`). The plain `pip install tirex-ts` does not install them. TiRex is "currently only tested on Linux and MacOS". — [TiRex GitHub](https://github.com/NX-AI/tirex); [TiRex card](https://huggingface.co/NX-AI/TiRex)
- [V] The Chronos-Bolt card's example loads with `torch_dtype=torch.bfloat16` and `device_map="cuda"`. — [Chronos-Bolt card](https://huggingface.co/amazon/chronos-bolt-base)
- [V] TimesFM 2.5 checkpoint tensors are F32. — [TimesFM 2.5 card](https://huggingface.co/google/timesfm-2.5-200m-pytorch)
- [U] Community reports say bf16 compute needs compute capability ≥ 8.0 (Ampere). On a T4, `torch.cuda.is_bf16_supported()` can return True via software emulation that runs about 4× slower, so the advice is to check compute capability directly and use fp16 or fp32. — [PyTorch forum](https://discuss.pytorch.org/t/current-cuda-device-does-not-support-bfloat16-please-switch-dtype-to-float16/201564); [bf16-on-T4 blog](https://earino.github.io/applied-deep-learning/site/blog/05_bf16_on_t4.html)
- [U] BF16 CUDA GEMM ops were reported unsupported on P100 (SM_60) under CUDA 11.3. — [PyTorch issue #57773](https://github.com/pytorch/pytorch/issues/57773)
- [U] T4 compute capability is 7.5 (Dell MLPerf note, via search snippet). — [Dell KB](https://www.dell.com/support/kbdoc/en-us/000132094/deep-learning-performance-on-t4-gpus-with-mlperf-benchmarks)

### Inferences
- **Default to fp32 for every model on Kaggle.** All are ≤200M parameters, so fp32 fits easily, and it avoids fp16 overflow in scaled inputs and attention. Streamflow peaks and PM2.5 spikes produce large raw values, though these models scale inputs internally.
- If speed matters, test fp16 autocast per model against fp32 on a small validation set before adopting it. I found no published fp16 validation for these models on Turing.
- TiRex timings from fev-bench (A10G, SM 8.6) likely used the CUDA kernels. Kaggle T4/P100 runs fall back to the non-kernel path, so expect different, probably slower, speed. Treat TiRex runtime on Kaggle as unmeasured.
- On P100, fp16 has no tensor cores, so fp32 is the sensible choice there too. This comes from general architecture knowledge and is not verified in this session.

### Gaps
- I found no source documenting fp16 numerical behaviour (NaNs or accuracy drift) for Chronos-2, Chronos-Bolt, TimesFM 2.5, Moirai 2.0, Toto or Sundial on T4.
- The NVIDIA CUDA-GPUs compute-capability table was not fetched directly. The T4 7.5 and P100 6.0 values come from secondary sources.
