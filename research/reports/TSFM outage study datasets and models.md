# Chronos-2 and t0 anchor the outage benchmark

Fourteen open time-series foundation models (TSFMs) were reviewed. Only **Chronos-2** and **t0-gamma** do all three things the study needs: they turn NaNs in the context into an observed-mask, they accept a known-future covariate (the always-recorded shadow signal), and they output trained **0.95 and 0.99 quantiles**. Chronos-2 also has the only one-call LoRA fine-tuning API, so it should be both the primary model and the fine-tuning arm. Four models supply the contrasts that make missing-data handling an experimental factor: TimesFM 2.5 silently interpolates gaps, Chronos-Bolt and TiRex mask gaps but are univariate and stop at the 0.9 quantile, and Moirai 2.0 masks gaps and takes covariates under a non-commercial licence. Trained LSTM/BiLSTM baselines are also required, because every 2025–2026 streamflow and wildfire-PM2.5 benchmark reviewed found them ahead of zero-shot TSFMs. The data should come from three domains where sensors are documented to have failed at the peak. For rivers, use CAMELSH hourly streamflow plus the new USGS Water Data API; the Embreeville, TN gauge went null at 88,200 ft³/s in Hurricane Helene. For wildfire PM2.5, use EPA AQS hourly data with AQS null-reason codes; the Paradise monitor died when PG&E cut power during the Camp Fire. For tides, use NOAA CO-OPS water levels with astronomical predictions as a shadow that is never missing; the Sandy Hook gauge failed before Hurricane Sandy's crest. No itemised pretraining corpus contains these target series, so direct leakage is low. The real risks are domain familiarity (most models saw KDD Cup 2018 air-quality data) and overlap with ERA5 reanalysis in hydrology covariates. The design fits in roughly **100–175 T4 GPU-hours**, about four to six Kaggle account-weeks, if Toto and TabPFN-TS run only on subsamples, everything runs in fp32, and TiRex-2 is dropped because its GPU path needs Ampere. The binding date belongs to USGS, not ICML: legacy WaterServices shuts down on **22 February 2027**, so the river pipeline must target the new API now.

## Only Chronos-2 and t0 mask gaps, take shadows and reach 0.99

The three requirements of an outage study each cut through the field differently.

The first is how a model treats NaNs in its context, and there are three regimes. **Native masking** is the most common. Chronos-2 builds its context mask from NaNs (`torch.isnan(context).logical_not()`) and attends to a patch only if at least one value in it is observed ([chronos2/model.py](https://github.com/amazon-science/chronos-forecasting/blob/main/src/chronos/chronos2/model.py)). Chronos-Bolt, TiRex, TiRex-2, Moirai 2.0, Toto 2.0 and t0 likewise feed the network an observed or missing indicator. **Interpolation before the network** is the TimesFM regime. TimesFM 2.5 strips leading NaNs and **linearly interpolates** the rest before the model sees them ([timesfm_2p5_base.py](https://github.com/google-research/timesfm/blob/master/src/timesfm/timesfm_2p5/timesfm_2p5_base.py)). TimesFM 3.0 does the same to targets and covariates ([timesfm3_forecaster.py](https://github.com/google-research/timesfm/blob/master/src/timesfm3/torch/timesfm3_forecaster.py)). A multi-hour outage that brackets a flood peak therefore reaches TimesFM as a straight ramp, not as a "missing" signal. **Dropping rows or demanding imputation** is the third regime. TabPFN-TS drops rows whose target is NaN ([pipeline.py](https://github.com/PriorLabs/tabpfn-time-series/blob/main/tabpfn_time_series/pipeline.py)). Sundial hard-codes its mask to ones and normalises with an unguarded mean, so the user must impute first ([modeling_sundial.py](https://huggingface.co/thuml/sundial-base-128m/blob/main/modeling_sundial.py)). Each package fixes its regime internally, so the study should treat the regime as the independent variable it is.

The second requirement, trained tail quantiles, splits the field more sharply still. Chronos-2 trains **21 levels from 0.01 to 0.99** ([config.json](https://huggingface.co/amazon/chronos-2/blob/main/config.json)). t0-gamma trains the same 21 levels and extrapolates beyond them with exponential tails ([t0-gamma config](https://huggingface.co/theforecastingcompany/t0-gamma/blob/main/config.json); [t0/forecaster.py](https://github.com/theforecastingcompany/tfc-t0/blob/main/t0/forecaster.py)). Chronos-Bolt clamps any level outside 0.1–0.9 and warns that this "may significantly affect the quality of the predictions" ([chronos_bolt.py](https://github.com/amazon-science/chronos-forecasting/blob/main/src/chronos/chronos_bolt.py)). TimesFM 2.5 only returns subsets of its nine trained levels from 0.1 to 0.9 ([configs.py](https://github.com/google-research/timesfm/blob/master/src/timesfm/configs.py)), and TiRex, TiRex-2, Moirai 2.0 and Toto 2.0 are trained on the same nine levels. Toto 1.0 returns samples, and its default of 256 leaves only two or three samples above the 0.99 level ([Toto README](https://github.com/DataDog/toto)). Every other model's 0.95/0.99 score therefore measures a declared extrapolation rule rather than the network, and those tail metrics belong in a separate table from the missing-data results.

The third requirement is covariate handling, and the details decide how the shadow signal is fed in. Chronos-2 takes `past_covariates` and `future_covariates` (real or categorical). A NaN inside `future_covariates` turns that row into a forecast target ([chronos2/pipeline.py](https://github.com/amazon-science/chronos-forecasting/blob/main/src/chronos/chronos2/pipeline.py)). t0 reads a NaN over the horizon as zero, so gaps in the shadow must be filled before calling it. Its multivariate `group_ids` also cannot be combined with `future_covariates` ([tfc-t0 README](https://github.com/theforecastingcompany/tfc-t0)). The two core models also disagree on fully missing patches. t0 still attends to such a patch as a MISSING token, whereas Chronos-2 removes an all-NaN 16-step patch from attention entirely, a reportable mechanistic contrast. TimesFM 2.5 handles covariates only through XReg, a linear ridge model fitted outside the network that requires JAX ([timesfm_2p5_base.py](https://github.com/google-research/timesfm/blob/master/src/timesfm/timesfm_2p5/timesfm_2p5_base.py)).

| Model (HF ID, size) | Licence | NaN in context | Covariates | Max native quantile | Fine-tuning path | Kaggle T4/P100 issues | Role |
|---|---|---|---|---|---|---|---|
| **Chronos-2** `amazon/chronos-2` (120M); `autogluon/chronos-2-small` (28M) | Apache-2.0 | Native mask built from NaN; all-NaN patch leaves attention | Past-only and known-future, real and categorical; multivariate via group attention | **0.99** (21 levels) | `pipeline.fit()` full or LoRA (r=8, α=16) | `fit()` disables bf16/TF32 below SM 8.0, so trains in fp32; default batch 256, start at 32 | Primary + LoRA arm |
| **t0-gamma** `theforecastingcompany/t0-gamma` (255.6M tensors) | Apache-2.0 | NaN = MISSING token (still attended); PAD separate | Past in context; known-future covariates (NaN read as 0) | **0.99** (21 levels + tails) | `forward()` + LoRA notebook | None documented; Python ≥3.11, torch ≥2.4 | Second mask-native model |
| **TimesFM 2.5** `google/timesfm-2.5-200m-pytorch` (200M + 30M head) | Apache-2.0 | Interior NaN linearly interpolated; no mask | XReg linear covariates (JAX) | 0.9 | Official LoRA via Transformers + PEFT | `torch_compile=True` by default; F32 weights | Interpolation contrast |
| **Chronos-Bolt** `amazon/chronos-bolt-base` (205M) / `-small` (48M) | Apache-2.0 | Native mask | None (AutoGluon regressors only) | 0.9 (clamped beyond) | AutoGluon only | Card example loads bfloat16; use fp32 | Univariate mask baseline |
| **TiRex** `NX-AI/TiRex` (35M) | NXAI community (free below €100M revenue) | Native mask (NaN→0 + mask channel) | None | 0.9 (asserted) | None public | CUDA kernels need SM ≥8.0, so use `backend="torch"` | Fast univariate mask baseline |
| **Moirai 2.0** `Salesforce/moirai-2.0-R-small` (11.4M) | CC-BY-NC-4.0 | Observed mask + causal-mean fill | Known-future and past-only dynamic reals | 0.9 | uni2ts module; no Moirai-2 recipe | uni2ts pins torch <2.5; needs separate env | Mask + covariate contrast |
| **Toto 1.0** `Datadog/Toto-Open-Base-1.0` (151M) | Apache-2.0 | `padding_mask` for scaler; NaN semantics undocumented | Multivariate + future exogenous (Feb 2026) | Samples (256 default) | Fine-tuning tutorial (Feb 2026) | xFormers optional; ~28× Chronos-2 runtime | Subsample only |
| **MOMENT** `AutonLab/MOMENT-1-large` (346M) | MIT | Patch-level mask tokens, shared across channels | None | Point only | Head must be trained; LoRA flag | Fixed 512 context | Optional imputation baseline |
| **TiRex-2** `NX-AI/TiRex-2` (38.4M + 44.1M) | Apache-2.0 | Native `x_mask` | Multivariate, past and future-known | 0.9 | Paid PRO tier only | **Cannot run `device="cuda"` below SM 8.0** | CPU-only optional |
| **TimesFM 3.0** `google/timesfm-3.0-pytorch` (331M) | Non-commercial | Linear interpolation | Native multivariate and covariates | 0.9 | None found | None documented | Skip: same regime as 2.5 |
| **Toto 2.0** `Datadog/Toto-2.0-*` (4M–2.5B) | Apache-2.0 | Native `target_mask` | Multivariate, no exogenous | 0.9 | Not yet | Python ≥3.12; pyproject torch ≥2.14 conflicts with README | Skip |
| **Sundial** `thuml/sundial-base-128m` (128M) | Apache-2.0 | None; must impute | None | Samples | "Coming soon" since 2025 | Pins transformers 4.40.1, Python 3.10 | Skip |
| **TabPFN-TS** (TabPFN-3.5 weights) | Code Apache-2.0; weights NC | NaN-target rows dropped | Known-future only | User list (default 0.1–0.9) | None | README says cloud client by default; telemetry on | Skip or tiny subsample |
| **Time-MoE** `Maple728/TimeMoE-200M` | Apache-2.0 | Unsupported | None | Point only | Full fine-tuning script | flash-attn recommended; transformers pin conflict | Skip |

Table sources: [Chronos-2 card](https://huggingface.co/amazon/chronos-2), [chronos-forecasting README](https://github.com/amazon-science/chronos-forecasting), [TimesFM README](https://github.com/google-research/timesfm), [TimesFM LoRA example](https://github.com/google-research/timesfm/blob/master/timesfm-forecasting/examples/finetuning/README.md), [TiRex licence](https://huggingface.co/NX-AI/TiRex/blob/main/LICENSE), [TiRex README](https://github.com/NX-AI/tirex), [TiRex-2 FAQ](https://github.com/NX-AI/tirex-2/blob/main/docs/faq.md), [Moirai 2.0 card](https://huggingface.co/Salesforce/moirai-2.0-R-small), [uni2ts pyproject](https://github.com/SalesforceAIResearch/uni2ts/blob/main/pyproject.toml), [Toto README](https://github.com/DataDog/toto), [Toto 2.0 pyproject](https://github.com/DataDog/toto/blob/main/toto2/pyproject.toml), [MOMENT forecasting tutorial](https://github.com/moment-timeseries-foundation-model/moment/blob/main/tutorials/forecasting.ipynb), [Sundial README](https://github.com/thuml/Sundial), [TabPFN-TS README](https://github.com/PriorLabs/tabpfn-time-series), [TabPFN-3.5 licence](https://huggingface.co/Prior-Labs/tabpfn_3_5/blob/main/LICENSE), [Time-MoE README](https://github.com/Time-MoE/Time-MoE), [t0 CHANGELOG](https://github.com/theforecastingcompany/tfc-t0/blob/main/CHANGELOG.md) and [t0 pyproject](https://github.com/theforecastingcompany/tfc-t0/blob/main/pyproject.toml).

The recommended roster follows from the table. **Tier 1 runs on every domain:** Chronos-2 (zero-shot and LoRA), t0-gamma, TimesFM 2.5, Chronos-Bolt-base, TiRex on the torch backend, and Moirai 2.0. **Tier 2 runs on a subsample:** Toto 1.0 as the sample-based model, and optionally MOMENT as a masked-reconstruction imputer. Every other model is dropped:

| Dropped model | Reason |
|---|---|
| TiRex-2 | CPU-only on Kaggle |
| Toto 2.0 | No covariates; install conflict |
| Sundial | No NaN path |
| Time-MoE | No NaN path; already covered in the closest wildfire paper |
| TimesFM 3.0 | Non-commercial and adds no new missingness regime |
| TabPFN-TS | Non-commercial weights and slow |

If TabPFN-TS is used at all, set LOCAL mode explicitly. Its README says the cloud client is the default, which would send study data to Prior Labs, even though the code default is LOCAL ([TabPFN-TS README](https://github.com/PriorLabs/tabpfn-time-series)).

Trained baselines are not optional:

- **Wildfire PM2.5.** Huang et al. found a BiLSTM best on every metric, and no foundation model beat the trained recurrent baselines ([arXiv 2607.07951](https://arxiv.org/abs/2607.07951)).
- **CAMELS streamflow, daily 1-day-ahead NSE (Nash–Sutcliffe efficiency).** The LSTM scored a median **0.593** against **0.564** for zero-shot Sundial ([Sun & Sun 2026](https://iopscience.iop.org/article/10.1088/3049-4753/ae4982)).
- **CAMELS-US streamflow, a non-peer-reviewed multi-archive study.** The LSTM scored a median **0.729**, ahead of zero-shot TimesFM at **0.707** ([Zhu & Liu](https://github.com/zechariahyue/hydro-foundation-model)).

The same CAMELS study also explains why the LoRA arm matters: a fine-tuned multivariate TTM reached 0.753.

## Three domains each pair clean truth with documented failures

Each domain needs three ingredients:

- long, near-complete records, so value-dependent masks can be injected where truth is known;
- a shadow signal that keeps recording when the target sensor fails;
- real outages at extremes, with an independent proxy for the missing peak.

No single source provides all three, so each domain combines a bulk archive, a live API and an event-survey source.

### River gauges: CAMELSH for truth, the new USGS API for real failures

**CAMELSH** is the backbone. It covers 9,008 catchments with hourly NLDAS-2 and ERA5-Land forcing from 1980 to 2024. It includes observed hourly streamflow **and water level at 5,767 gauges**, plus National Water Model v2.1/v3.0 retrospective simulations at 8,664 sites. It is licensed CC BY 4.0 and codes missing values as NaN ([Zenodo 16763144](https://zenodo.org/records/16763144)). The NWM simulation is driven by forcing rather than by the gauge, which makes it the cleanest never-missing shadow. It is calibrated against gauges, however, so it is not truth. The record runs through 2024 and so includes Helene.

The other bulk archives each fill a narrower role:

- **CAMELS-US daily** (671 basins, 1980–2014) is the cheap synthetic-truth set: its forcing+flow zip is 3.4 GB of a 14.6 GB package ([Zenodo 15529996](https://zenodo.org/records/15529996)).
- **Caravan v1.6** adds global breadth, with a 24.8 GB netCDF, ERA5-Land forcing and MultiMet precipitation products. But it is daily, carries no failure causes, and takes its US basins from CAMELS-US, so the two are not independent test sets ([Zenodo 15529786](https://zenodo.org/records/15529786); [Caravan GitHub](https://github.com/kratzert/Caravan)).
- **The hourly CAMELS-US files** of Gauch et al. are 37.5 GB ([Zenodo 4072701](https://zenodo.org/records/4072701)). Sub-daily US flow is gappy: a 2026 study using USGS instantaneous values at 3-hour resolution kept only 225 of 531 CAMELS basins after its missing-data cut ([Sun & Sun 2026](https://iopscience.iop.org/article/10.1088/3049-4753/ae4982)).

Real outages come from the **USGS Water Data API**, and its timing matters. Legacy WaterServices is in its final retirement campaign. USGS planned to degrade it intentionally from 16 November 2026, and it will be **decommissioned on 22 February 2027** ([WDFN Fall 2026 newsletter](https://content.govdelivery.com/accounts/USDOIGS/bulletins/42f4818)). The replacement endpoints are `/continuous`, `/daily` and `/peaks`. `/continuous` returns at most three years per request, and missing data come back as null, with conditions in a `qualifier` field ([USGS migration guide](https://api.waterdata.usgs.gov/docs/ogcapi/migration)). In Python, access is through `dataretrieval.waterdata`, since the README no longer lists the old `nwis` module ([dataretrieval-python](https://github.com/DOI-USGS/dataretrieval-python)). No numeric rate limit is published ([USGS API keys](https://api.waterdata.usgs.gov/docs/ogcapi/keys/)). Bulk history should therefore come from CAMELSH, with the API reserved for event windows.

Helene gives a clean failed/survived pair, read directly from the live API. **Failed:** the Nolichucky River at Embreeville (USGS-03465500) rose to **88,200 ft³/s at 15:15Z on 27 September 2024**. After that the record turned null with qualifier `RATINGDEV`, interleaved with runs of missing timestamps ([API query](https://api.waterdata.usgs.gov/ogcapi/v0/collections/continuous/items?monitoring_location_id=USGS-03465500&parameter_code=00060&time=2024-09-26T00:00:00Z/2024-10-05T00:00:00Z&f=json&limit=1000)). USGS later confirmed the gauge "completely destroyed" ([USGS Water Alert](https://water.usgs.gov/alerts/item_2024-10-01_08:46:43.html)). **Survived:** the French Broad at Asheville (USGS-03451500) recorded through a 113,000 ft³/s peak with no gaps ([API query](https://api.waterdata.usgs.gov/ogcapi/v0/collections/continuous/items?monitoring_location_id=USGS-03451500&parameter_code=00060&time=2024-09-27T00:00:00Z/2024-09-28T12:00:00Z&f=json&limit=500)). The meaning of `RATINGDEV` is not documented anywhere I could find.

Proxy truth arrives slowly. The `/peaks` collection carries annual maxima with estimate flags, but Embreeville still had **zero WY2024 peak records as of 3 December 2026** ([API query](https://api.waterdata.usgs.gov/ogcapi/v0/collections/peaks/items?monitoring_location_id=USGS-03465500&water_year=2024&f=json)). Older floods with finalised indirect peaks are better real-outage cases. For Harvey, for example, USGS surveyed 2,123 high-water marks ([USGS SIR 2018-5070](https://pubs.usgs.gov/publication/sir20185070)).

| Source | Coverage and size | Licence | Access route (Dec 2026) | Shadow candidates | Real outages / proxy truth |
|---|---|---|---|---|---|
| CAMELSH | 9,008 basins; hourly flow + level at 5,767 gauges, 1980–2024; NWM archive 3.4 GB (forcing/flow archive sizes not retrieved) | CC BY 4.0 | Zenodo 16763144 + sibling records | NLDAS-2 / ERA5-Land forcing; NWM retrospective | NaN gaps of mixed, uncoded cause |
| CAMELS-US v1.2 | 671 basins, daily 1980–2014; forcing+flow zip 3.4 GB | CC BY 4.0 | Zenodo 15529996 | Daymet, NLDAS, Maurer precipitation | None labelled; completeness unpublished |
| CAMELS-US hourly (Gauch et al.) | 516 basins; 37.5 GB (NetCDF 19.5 GB) | CC BY 4.0 | Zenodo 4072701 | NLDAS hourly | Gaps uncoded; sub-daily USGS flow is gappy |
| Caravan v1.6 | Global daily; 6,830 core basins + extensions | CC BY 4.0 (code BSD-3) | Zenodo 15529786 / CSV 15530021 | ERA5-Land; MultiMet | No causes; ERA5 leakage pathway |
| USGS `/continuous`, `/peaks` | All USGS gauges, 15-min; ≤3 yr per request | US federal (public-domain status not verified) | `dataretrieval.waterdata`; api.data.gov key | Upstream gauges via NLDI (may fail together); gage height shares the sensor | Nulls + qualifiers + missing timestamps; annual peaks with estimate codes |

Two shadow candidates are weaker than they look. Gage height comes from the same stilling well as discharge, so it usually fails at the same moment. Upstream gauges found through the `nldi` module can fail in the same flood ([dataretrieval-python](https://github.com/DOI-USGS/dataretrieval-python)). Basin precipitation and the NWM simulation are the shadows whose failure is truly independent of the gauge.

### Wildfire PM2.5: AQS null codes label power-loss outages

The bulk source is EPA's **pre-generated hourly 88101 (FRM/FEM) files** (`hourly_88101_YYYY.zip`). For 2017–2025 they run to **32–75 MB zipped and 4.3–9.5 million national rows per year**. They were last refreshed on 25 June 2026 and are updated twice a year, because agencies have up to six months to report ([AirData downloads](https://aqs.epa.gov/aqsweb/airdata/download_files.html)). The 24 columns include a `Qualifier` field carrying wildfire exceptional-event flags such as RT/IT, and a `Method Code` field. EPA advises excluding the original Teledyne T640 codes 236/238 in favour of the corrected 736/738 ([EPA data advisory](https://aqs.epa.gov/aqsweb/airdata/Data_Advisory_PM25_88101_Pregen_Files.pdf)). The file documentation never says whether missing hours appear as rows ([FileFormats](https://aqs.epa.gov/aqsweb/airdata/FileFormats.html)).

The **AQS Data Mart API** is therefore the route to labelled real outages. Its `sampleData` service "returns null samples", within limits of 10 requests per minute and one year per request ([AQS API](https://aqs.epa.gov/aqsweb/documents/data_api.html)). Its null-reason codes include **AV (power failure)**, AN (machine malfunction), BK (logger down) and BB (site unreachable). None covers fire, evacuation or saturation ([AQS qualifier codes](https://aqs.epa.gov/aqsweb/documents/codetables/qualifiers.html)).

The failure mechanism is on the record. During the Camp Fire, CARB states, "the PM monitor at the Paradise-Theater site ceased operations when Pacific Gas and Electric Company (PG&E) cut power to the area on November 8" ([CARB Camp Fire report](https://ww2.arb.ca.gov/sites/default/files/2021-07/Camp_Fire_report_July2021.pdf)). Instrument limits compound it. EPA excluded T640 readings above 35 µg/m³ from its smoke reference because of nonlinear bias, while some communities sat above 800 µg/m³ for hours ([Barkjohn et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9784900/)).

The closest prior TSFM work avoided the problem. Huang et al. used 79 monitors from CARB's AQMIS for 2013–2025, but split every record into segments at gaps longer than two hours, so **outage hours were never scored** ([arXiv 2607.07951](https://arxiv.org/html/2607.07951)). No public US wildfire PM2.5 benchmark with labelled real outages was found. AQI-36 has real missingness, but it is Beijing urban pollution with no cause labels ([BRITS](https://arxiv.org/pdf/1805.10572)).

| Source | Coverage and size | Licence | Access route (Dec 2026) | Shadow role | Real outages / proxy truth |
|---|---|---|---|---|---|
| AQS hourly 88101 / 88502 files | National, 2017–2025; 88101 4.3–9.5 M rows/yr | Not stated; data "available to anyone" | aqs.epa.gov/aqsweb/airdata | Target | Qualifier RT/IT wildfire flags; null-row presence undocumented |
| AQS Data Mart API `sampleData` | Same monitors | Same | Email key; ≤10 req/min, 1 yr/request | Target | Null samples with AV/AN/BK/BB codes |
| HRRR-Smoke archive | Hourly model smoke, >96% of hours/yr 2019–2023 | NOAA public | rapidrefresh.noaa.gov/hrrr | **Best independent shadow** | n/a |
| GOES-16/18 ABI AOD and ADP | 2 km, 10-min, since Dec 2017 | Free (NODD) | AWS S3, no account | Shadow that also fails at extremes | n/a |
| NOAA HMS smoke polygons | Daily shapefiles (5–52 KB/day in Sept 2020) | NOAA | satepsanone.nesdis.noaa.gov | Daily light/medium/heavy mask | n/a |
| PurpleAir | ~35,000 sensors | Grantback licence; redistribution needs written permission | Paid points API, 1 M free points | Different failure process | Neighbour proxy near failed monitors |
| White et al. 2026 reanalysis | California, 3 km hourly, 2018–2023 | Data on request | Corresponding author | n/a | Proxy-truth surface |

Table sources: [White et al. 2026 (OSTI)](https://www.osti.gov/pages/servlets/purl/3029936) for HRRR-Smoke coverage and the reanalysis; [NCEI GOES AOD metadata](https://www.ncei.noaa.gov/metadata/geoportal/rest/metadata/item/gov.noaa.ncdc:C01511/html) and [NOAA STAR data info](https://www.star.nesdis.noaa.gov/atmospheric-composition-training/satellite_data.php) for GOES; [HMS archive](https://satepsanone.nesdis.noaa.gov/pub/FIRE/web/HMS/Smoke_Polygons/Shapefile/2020/09/) for HMS; [HAQAST PurpleAir guide](https://haqast.wisc.edu/wp-content/uploads/sites/688/2026/09/PA_for_researchers_onepager.pdf) and [PurpleAir API](https://community.purpleair.com/t/about-the-purpleair-api/7145) for PurpleAir.

Shadow choice matters most in this domain:

- **GOES** retrieves aerosol only in daytime and clear sky, tops out at AOD 5, and can flag thick smoke as cloud. The satellite therefore drops out at extremes too, through an optical failure rather than a power failure ([GOES-R PUG Vol. 5](https://satepsanone.nesdis.noaa.gov/pub/GASP/documentations/GOESR/PUG-L2+-vol5_aod_adp.pdf)).
- **PurpleAir** degrades gradually rather than going null: a quadratic correction applies above roughly 570–611 µg/m³ raw ([Barkjohn et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9784900/)). But it runs on household power, and its licence blocks redistribution. A 2026 California reanalysis stated that its PurpleAir data "are not publicly available" for that reason ([White et al. 2026](https://www.osti.gov/pages/servlets/purl/3029936)). PurpleAir should therefore enter as a neighbour signal released by sensor ID, not as redistributed data.
- **HRRR-Smoke** is the only shadow that never fails because of the PM level, so it should be the default covariate.

### Tide gauges: astronomical predictions are the one perfect shadow

NOAA CO-OPS serves 6-minute `water_level` and hourly `hourly_height` data through a keyless REST API. Requests are capped at one month for 6-minute data and one year for hourly data, and heavy use is throttled with no published limit ([CO-OPS Data API](https://api.tidesandcurrents.noaa.gov/api/prod/)). The Apache-2.0 `noaa_coops` package splits long ranges automatically and records failed blocks in `df.attrs["missing_blocks"]` ([noaa_coops](https://github.com/GClunies/noaa_coops)).

The `predictions` product is the ideal shadow. It is computed rather than measured, so it exists even when the gauge is under water, and observed minus predicted gives the surge residual. Most stations do carry a backup bubbler, but the API exposes no backup-sensor selector ([CO-OPS inundation info](https://tidesandcurrents.noaa.gov/inundationdb/index.html)).

CO-OPS quality control is itself value-dependent. Verified data flag values as I ("inferred") or T ("max/min expected water level exceeded"), and preliminary data carry L and R ([CO-OPS response help](https://api.tidesandcurrents.noaa.gov/api/prod/responseHelp.html)). A storm peak can therefore be flagged, or quietly reconstructed in the verified record. Each event needs a check comparing the preliminary and verified downloads.

Three storms supply real outages:

- **Sandy (2012):** at Sandy Hook (8531680), "the gauge failed when the surge crested to 2.61 m", before the peak water levels were reached. A USGS high-water mark nearby gives proxy truth ([Forbes et al. 2014](https://www.mdpi.com/2077-1312/2/2/437)).
- **Ian (2022):** Naples Pier is reported at 6.18 ft MHHW with "Incomplete Data" ([NWS Miami Ian summary](https://www.weather.gov/media/mfl/news/HurricaneIanSummary.pdf)). USGS deployed more than 250 storm-tide sensors for this storm ([USGS](https://www.usgs.gov/news/featured-story/usgs-determines-extent-hurricane-induced-flooding-which-can-help-communities)).
- **Katrina (2005):** most NOS and USGS gauges near landfall were destroyed ([USGS](https://www.usgs.gov/news/recalling-storm-preparing-future)).

Helene provides the control. Cedar Key recorded a record 9.30 ft MHHW with no incomplete-data marker ([NWS Tampa Bay Helene summary](https://www.weather.gov/media/tbw/TropicalEventSummary/PSHTBW_2024AL09_Helene_Summary.pdf)), which makes it ideal for injecting synthetic outages where truth is known.

| Source | Coverage and size | Licence | Access route (Dec 2026) | Shadow candidates | Real outages / proxy truth |
|---|---|---|---|---|---|
| NOAA CO-OPS Data API | NWLON stations; 6-min (1 month/request), hourly (1 yr/request) | Not stated on the services page | Keyless REST; `noaa_coops` | **Astronomical predictions**; neighbour gauges; station met (fails together) | Sandy Hook (Sandy), Naples (Ian); flags I/T/L/R |
| GESLA-4.1 | July 2026; 7.94 GB zip / 69 GB unzipped (v4.0: 6,474 records, 127,623 station-years) | Free for research; some providers non-commercial | Direct links or UHSLC ERDDAP | Neighbour gauges | QC 0–5; QC 3/4 may hold true peaks |
| UHSLC Fast Delivery / Research Quality | Global hourly and daily | Not verified | OPeNDAP / ERDDAP | Neighbour gauges | Fill −32767 |
| USGS STN sensors and HWMs | Event-only (Ian >250 sensors; Michael 522 HWMs at 331 sites) | Not verified | STN Data Portal CSV; STN Web Services JSON | n/a | **Proxy truth** for missing peaks, with HWM quality grades |
| Canadian tides.gc.ca | Saint John, Yarmouth, Port-aux-Basques hourly to 2023 | Not verified | tides.gc.ca | Astronomical tide fit | ~11–12% missing in gap years; not MCAR |

Table sources: [GESLA downloads](https://gesla787883612.wordpress.com/downloads/), [GESLA format](https://gesla787883612.wordpress.com/format/), [GESLA licence](https://gesla787883612.wordpress.com/license/), [UHSLC OPeNDAP](https://uhslc.soest.hawaii.edu/opendap/fast/daily/d022.nc.das), [STN Web Services](https://stn.wim.usgs.gov/STNServices/Documentation/HWM/FilteredHWMs), [USGS OFR 2019-1059](https://pubs.usgs.gov/publication/ofr20191059) and [McVittie & Murphy](https://arxiv.org/html/2506.15970v1).

Two candidate fourth domains were rejected. Seattle loop detectors have real blackouts, but their study's authors note "no ground-truth causal missingness mechanism" ([Sunesh et al.](https://arxiv.org/html/2601.01480)). ERCOT during Winter Storm Uri is a case of load-shedding censoring, not sensor loss ([EIA](https://www.eia.gov/todayinenergy/detail.php?id=51278)). Neither has the shadow-plus-proxy-truth structure that the three water and air domains offer.

## Target series are absent from pretraining, but familiarity is not

Direct leakage is low. The Meyer et al. lineage file maps 401 datasets against the corpora of 22 published TSFMs. It has **no rows for CAMELS, Caravan, USGS, streamflow or tide/sea level** ([lineage CSV](https://github.com/DAG-UPB/rethinking-tsfm-evaluation/blob/main/lineage-analysis/Time-Series-Foundation-Models-Lineage.csv)). No model card or report reviewed names EPA AQS California stations. The same paper found that **only 6% of the 401 datasets were never used** in any model's pretraining or fine-tuning ([Meyer et al.](https://arxiv.org/html/2510.13654v3)), so the study's three domains are unusually clean.

Two indirect pathways remain. The first is familiarity with air-quality dynamics. KDD Cup 2018 appears in Chronos-2's own training table ([Chronos-2 report](https://arxiv.org/html/2510.15821v1)), and Beijing and China air-quality data sit inside GIFT-Eval Pretrain ([GiftEvalPretrain](https://huggingface.co/datasets/Salesforce/GiftEvalPretrain)). Most models have therefore seen hourly PM2.5 dynamics, though none has seen California monitors. The second pathway is reanalysis. Caravan's forcings are ERA5-Land ([Caravan paper](https://www.nature.com/articles/s41597-023-01975-w)), GIFT-Eval Pretrain contains ERA5 for 1989–2018, and Sundial's corpus includes ERA5-Land rows. Feeding reanalysis covariates for those years risks what Meyer et al. call "temporal overlap of correlated train and test series".

| Model | Streamflow (CAMELS / Caravan / USGS) | Saugeen river (Monash) | Air quality / PM2.5 | Tide / sea level | ERA5 / reanalysis | fev-bench self-reported leakage |
|---|---|---|---|---|---|---|
| Chronos-2 | None listed | Not in training table | KDD Cup 2018 (train portion) | None listed | Weatherbench, USHCN, Temperature-Rain; **no ERA5/CMIP6** | 0% |
| Chronos-Bolt | Corpus not itemised | None | KDD Cup 2018 (Chronos lineage) | None listed | Weatherbench, USHCN | 0% |
| TimesFM 2.5 | None listed | Excluded from GiftEvalPretrain | Possible via GiftEvalPretrain | None listed | Possible (ERA5 1989–2018, CMIP6) | 10% |
| TiRex | None listed | Zero-shot only | Beijing/China AQ pretrain; KDD train/test | None listed | Weatherbench, Subseasonal, USHCN | 1% |
| Moirai 2.0 | None listed; internal Salesforce data unauditable | Possible via GIFT-Eval train split | Possible | None listed | Possible via GiftEvalPretrain | **28%** |
| Toto 1.0 | None listed; Datadog internal data unauditable | Train/test | Beijing/China AQ pretrain; KDD train/test | None listed | ERA5, CMIP6, Weatherbench | 8% |
| MOMENT | None listed | Pretrain | KDD Cup 2018 pretrain | None listed | None marked | n/a |
| Sundial | None listed | Train/test | Beijing/China AQ pretrain; KDD train/test | None listed (UTSD unchecked) | ERA5 incl. ERA5-Land rows | n/a |
| TabPFN-TS | Synthetic prior only | n/a | n/a | n/a | n/a | 0% |
| t0, TimesFM 3.0 | Not audited | Not audited | Not audited | Not audited | Not audited | n/a |

Table sources: per-model exposure comes from the [lineage CSV](https://github.com/DAG-UPB/rethinking-tsfm-evaluation/blob/main/lineage-analysis/Time-Series-Foundation-Models-Lineage.csv), the [Chronos-2 report](https://arxiv.org/html/2510.15821v1), the [TimesFM 2.5 card](https://huggingface.co/google/timesfm-2.5-200m-pytorch), the [Moirai 2.0 card](https://huggingface.co/Salesforce/moirai-2.0-R-small), the [Toto card](https://huggingface.co/Datadog/Toto-Open-Base-1.0), the [Sundial paper](https://arxiv.org/html/2502.00816) and the [LOTSA tree](https://huggingface.co/datasets/Salesforce/lotsa_data). The leakage percentages come from [fev-bench v5](https://arxiv.org/html/2509.26468v5). They measure each vendor's overlap with fev-bench tasks, not with this study's domains, so treat them as a model-level hygiene prior; Moirai 2.0's 28% is the outlier.

**Chronos-2 has the cleanest provenance.** It is the only model whose real training data are fully itemised, its table excludes ERA5, CMIP6 and Saugeen, and its multivariate training data are entirely synthetic ([Chronos-2 report](https://arxiv.org/html/2510.15821v1)). The two 2026 additions, t0 and TimesFM 3.0, were not audited in this research. The paper should describe their corpora as undisclosed at dataset level, not as clean.

The Saugeen river series must not serve as a hydrology sanity check. MOMENT saw it in pretraining, and Sundial and Toto saw it as train/test data. Holding out by time alone does not cure familiarity either. Naser Moghadasi & Ghaderi tested on data published after every model's release, and pretrained models still won 5 of 7 series groups, with the advantage tracking corpus familiarity ([arXiv 2609.10357](https://arxiv.org/abs/2609.10357)).

The practical move is to fork the Meyer lineage CSV and extend it. Add rows for CAMELSH, Caravan, EPA AQS and NOAA CO-OPS, add columns for TimesFM 2.5, Moirai 2.0 and t0, and record which reanalysis years each covariate spans. The result is a citable leakage appendix built on a published artifact.

## Freeze masks and snapshots, not just raw downloads

Split first by place and event, then by time.

- **Region folds (LoRA arm).** Partition basins, monitors and tide stations into regional folds. Fine-tune Chronos-2 on all but one fold and test on the held-out region. Fine-tuning, not zero-shot use, is what closed the gap to LSTMs in hydrology ([Sun & Sun 2026](https://iopscience.iop.org/article/10.1088/3049-4753/ae4982)).
- **Events.** For PM2.5, use leave-one-incident-out, as Huang et al. did, for direct comparability ([arXiv 2607.07951](https://arxiv.org/html/2607.07951)). Unlike that paper, keep every window that spans a gap. For rivers and tides, hold out whole named storms.
- **Time.** When hydrology runs use ERA5-family covariates, put the test years at **2019–2024**. That is after GIFT-Eval Pretrain's 1989–2018 ERA5 window and within CAMELSH's span ([GiftEvalPretrain](https://huggingface.co/datasets/Salesforce/GiftEvalPretrain)). Keep calibration and fine-tuning years earlier.
- **Optional post-release slice.** Data from November 2025 onward, pulled through the live APIs, postdates the Chronos-2 release of 20 October 2025 and the TimesFM 2.5 and Moirai 2.0 releases of September and August 2025 ([Chronos README](https://github.com/amazon-science/chronos-forecasting); [TimesFM README](https://github.com/google-research/timesfm); [uni2ts README](https://github.com/SalesforceAIResearch/uni2ts)). Label this slice as removing memorisation, not familiarity.
- **Mask thresholds.** The value thresholds that drive synthetic MNAR masks should be station-specific quantiles of the calibration period. That way the definition of "extreme" never sees test years.
- **Real-outage events are test-only.** Embreeville and the Harvey gauges, Paradise in the Camp Fire, and Sandy Hook and Naples are never used for tuning. Surviving gauges in the same storms, such as Asheville and Cedar Key, serve as matched controls.

Snapshots must be frozen because the sources keep revising history. Embreeville's Helene record was still "Provisional" more than two years after the event ([API query](https://api.waterdata.usgs.gov/ogcapi/v0/collections/continuous/items?monitoring_location_id=USGS-03465500&parameter_code=00060&time=2024-09-26T00:00:00Z/2024-10-05T00:00:00Z&f=json&limit=1000)). CO-OPS verifies data monthly and can fill a missing peak with an inferred value ([CO-OPS Data API](https://api.tidesandcurrents.noaa.gov/api/prod/)). EPA retroactively rewrote T640 PM2.5 data back to 2017 in August 2024 ([EPA data advisory](https://aqs.epa.gov/aqsweb/airdata/Data_Advisory_PM25_88101_Pregen_Files.pdf)). Every pull should record its retrieval date and its approval or verification status, and the study should publish the snapshot itself. The API surface is also moving. USGS will keep the OGC v0 endpoint until at least June 2027 and then redirect it to v1, with breaking changes for CSV output ([WDFN Fall 2026 newsletter](https://content.govdelivery.com/accounts/USDOIGS/bulletins/42f4818)). Released code should therefore request JSON from v1.

Every source encodes a missing value differently, so the storage format has to normalise missingness without losing its cause.

| Source | How a missing value appears | Cause or quality field to keep |
|---|---|---|
| CAMELSH | NaN ([Zenodo](https://zenodo.org/records/16763144)) | None |
| USGS Water Data API | Null value and/or absent timestamp ([migration guide](https://api.waterdata.usgs.gov/docs/ogcapi/migration)) | `qualifier` (e.g., RATINGDEV), `approval_status` |
| AQS Data Mart API | Null sample ([AQS API](https://aqs.epa.gov/aqsweb/documents/data_api.html)) | Null-reason code (AV, AN, BK, BB…) |
| AQS pre-generated files | Undocumented ([FileFormats](https://aqs.epa.gov/aqsweb/airdata/FileFormats.html)) | `Qualifier` (highest-ranking only), `Method Code` |
| NOAA CO-OPS | Undocumented ([response help](https://api.tidesandcurrents.noaa.gov/api/prod/responseHelp.html)) | Flags I, F, R, T/L; quality p/v |
| GESLA | −99.9999 with QC 5 ([GESLA format](https://gesla787883612.wordpress.com/format/)) | QC 0–5 and use flag |
| UHSLC | −32767 ([UHSLC](https://uhslc.soest.hawaii.edu/opendap/fast/daily/d022.nc.das)) | Fast Delivery vs Research Quality |

The recommended canonical format is one long Parquet table per domain. Each row holds:

- series ID and UTC timestamp;
- a float32 value, with NaN for missing;
- an observed flag;
- a small integer cause code mapped from the source fields above;
- a verification-status field;
- the aligned shadow columns.

A **separate mask table** records series, window, mechanism, threshold, seed, start and end. With it, every model on every teammate's account sees byte-identical outages.

Kaggle's dataset rules then shape the upload ([Kaggle Datasets docs](https://www.kaggle.com/docs/datasets)). Archives are uncompressed on upload, so a raw GESLA-4.1 upload would expand to 69 GB. A dataset may have at most 50 top-level files, and private datasets are capped at 200 GB in total. Upload pre-subsetted, partitioned Parquet folders rather than vendor zips, and extract GOES AOD only at monitor pixels rather than archiving whole CONUS scenes.

## About 100–175 T4-hours covers the study if slow models are rationed

| Resource | Kaggle limit (docs read 3 Dec 2026) | Design implication |
|---|---|---|
| GPU quota | 30 h per week per account, "or sometimes higher" ([efficient GPU usage](https://www.kaggle.com/docs/efficient-gpu-usage)) | Budget 30 GPU-h × team members per week |
| Session length | 12 h CPU/GPU; Save & Run All must finish within 12 h ([Notebooks docs](https://www.kaggle.com/docs/notebooks)) | Checkpoint and shard every job |
| Idle timeout | 20 min interactive | Run long jobs as Save & Run All |
| GPU machines | 1× P100 or 2× T4, 4 CPU cores, 29 GB RAM | Two shards per T4 session; fp32 |
| CPU machines | 4 cores, 30 GB RAM | Data prep; TiRex-2 if kept |
| Disk | 20 GB auto-saved `/kaggle/working`; scratch size unstated | Write compact Parquet outputs |
| Datasets | 200 GB per dataset, 200 GB private total, 50 top-level files | One shared, partitioned input dataset |
| Images | Docker image updated about every two weeks | Pin versions; separate env for uni2ts |
| Availability | Free GPUs can queue at busy times | Keep schedule slack |
| Accounts | "You also may not have, control, or operate under more than one active Kaggle account" ([Terms](https://www.kaggle.com/terms)) | One account per real team member |

The account rule sets the compute ceiling. Kaggle's terms forbid one person from running several accounts and allow a ban for violations. Capacity therefore grows only with real collaborators, who share one private dataset as view or edit collaborators ([Kaggle Datasets docs](https://www.kaggle.com/docs/datasets)).

No vendor publishes T4 or P100 throughput for any of these models. The best anchor is fev-bench's runtime per 100 series on a single A10G ([fev-bench v5](https://arxiv.org/html/2509.26468v5)):

| Model | fev-bench runtime per 100 series (A10G) |
|---|---|
| TiRex | 0.2 s |
| Chronos-Bolt | 0.3 s |
| Moirai-2.0 | 0.4 s |
| Chronos-2 | 0.8 s |
| TimesFM-2.5 | 1.9 s |
| Toto-1.0 | 22.3 s |
| TabPFN-TS | 109.4 s |

Chronos-2 delivers over 300 series per second on that GPU ([Chronos-2 card](https://huggingface.co/amazon/chronos-2)). Toto and TabPFN-TS are one to two orders of magnitude slower than everything else, which alone forces them onto subsamples. TiRex's fev-bench speed probably relied on CUDA kernels that Kaggle's GPUs cannot run, so its Kaggle runtime is unknown ([TiRex README](https://github.com/NX-AI/tirex)).

The budget below is an estimate, not a measurement. It assumes about 300,000 masked windows per model per pass across the three domains. It also assumes a T4 is 2–4× slower than an A10G, a placeholder to replace after a pilot, and it applies the fev-bench speed ratios.

| Work item | Assumption | T4 GPU-hours |
|---|---|---|
| Throughput and memory pilot | 1–2 h for each of ~8 models | 10–15 |
| Tier-1 zero-shot (6 models) | 4 passes (shadow on/off × two context lengths); t0 assumed TimesFM-like | 30–50 |
| Toto 1.0 | 10% subsample, 256 samples | 10–15 |
| TabPFN-TS | ≤2% subsample, or omit | 0–5 |
| Chronos-2 LoRA | 3 domains × 5 regional folds × 1–2 h | 15–30 |
| Optional t0 or TimesFM 2.5 LoRA | 3 domains × 1 fold | 5–10 |
| LSTM/BiLSTM baselines | Per domain and fold | 10–15 |
| Reruns, seeds, rebuttal reserve | ~25% | 20–35 |
| **Total** | | **~100–175** |

At 30 hours per account-week, three collaborators clear this in about two weeks. Running a separate shard on each of the two T4s in a session should roughly double throughput per quota-hour. That is my inference about how the quota is metered, not documented behaviour.

Fine-tuning runs in fp32 on these GPUs. Chronos-2's `fit()` disables bf16 and TF32 whenever compute capability is below 8.0. Its defaults are 1,000 steps at batch 256, while the official notebook uses batch 32 and a 1e-4 learning rate for LoRA ([chronos2/pipeline.py](https://github.com/amazon-science/chronos-forecasting/blob/main/src/chronos/chronos2/pipeline.py); [quick-start notebook](https://github.com/amazon-science/chronos-forecasting/blob/main/notebooks/chronos-2-quickstart.ipynb)). No official memory figures exist. Full AdamW state for 120M parameters is about 1.9 GB before activations, so context length and batch size, not weights, set the peak on a 16 GB card. Every model in the recommended roster is at most about 350M parameters. Running all of them in fp32 is therefore cheap, and it avoids the slow software-emulated bf16 that a T4 can silently fall back to ([PyTorch forum](https://discuss.pytorch.org/t/current-cuda-device-does-not-support-bfloat16-please-switch-dtype-to-float16/201564)). Kaggle refreshes its image about every two weeks ([Notebooks docs](https://www.kaggle.com/docs/notebooks)). Environments should therefore be pinned per model, with an isolated environment for uni2ts's `torch<2.5` requirement ([uni2ts pyproject](https://github.com/SalesforceAIResearch/uni2ts/blob/main/pyproject.toml)).

## Conclusion

The study's central variable, how a model treats a missing peak, is fixed by each package's preprocessing rather than learned. TimesFM draws a ramp across the gap, TabPFN-TS deletes the rows and Moirai fills a causal mean. Chronos-2 and t0 even disagree about whether a fully missing patch deserves attention. A credible paper therefore needs two input conditions: raw NaNs, and one common, explicitly imputed input given to every model. Comparing the two separates architectural robustness from API convenience, which no existing TSFM benchmark has done.

The research also changes what "always-recorded shadow" means. Every observed shadow has its own way of failing at the extreme. GOES reads thick smoke as cloud, upstream gauges drown in the same flood, station barometers share the tide gauge's power, and PurpleAir sits on the same grid. The shadows that truly never fail because of the extreme are all computed or modelled: astronomical tide, NWM retrospective flow and HRRR-Smoke. Ranking shadows by how independently they fail is itself a publishable contribution. Because proxy truth for recent outages lags by years, real-outage scoring should centre on events from 2005 to 2022. The schedule is set less by GPU-hours than by the USGS migration, after which no legacy WaterServices access will exist.
