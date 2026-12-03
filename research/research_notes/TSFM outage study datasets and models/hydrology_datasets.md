# Hydrology (river/stream gauge) datasets for a study of value-dependent sensor outages at extremes

Research date: 3 December 2026. Verification labels used throughout:
- **[Verified]**: read directly on the cited page in this session.
- **[Verified-snippet]**: seen only in a search-engine summary of the cited page, because the full page could not be fetched (403/404/TLS error). Treat with moderate confidence.
- **[Verified-API]**: obtained by querying the live USGS Water Data API in this session (Dec 2026).
- **[Uncertain]**: inference, or a conflict between sources. Anything recalled from memory without a source is in the Gaps sections.

---

## Q1. CAMELS-US (Newman et al. 2015 / Addor et al. 2017): variables, span, resolution, completeness, size, license, download, hourly versions

### Takeaway
CAMELS-US has 671 HCDN-2009 basins with daily USGS streamflow and three basin-averaged daily forcing products (Daymet and NLDAS for 1980–2014, Maurer for 1980–2008). It is licensed CC BY 4.0 and the full package is about 14.6 GB (Zenodo mirror). The forcing+observed-flow zip alone is 3.4 GB. There are two hourly options. The NeuralHydrology "CAMELS-US hourly" data (Gauch et al. 2021) covers 516 basins, NLDAS hourly forcing plus USGS IV-derived hourly flow, 37.5 GB, CC BY 4.0. CAMELSH (Tran et al. 2025) covers 9,008 basins with hourly NLDAS-2/ERA5-Land forcing for 1980–2024, observed hourly flow and water level at 5,767 gauges, and National Water Model retrospective simulations. CAMELSH is also CC BY 4.0. I could not verify the streamflow completeness statistics for CAMELS-US.

### Cited Findings
**CAMELS-US daily (time series v1.2 + attributes v2.0)**
- [Verified] Title "CAMELS: Catchment Attributes and MEteorology for Large-sample Studies", version 1.2, published 24 June 2022 on Zenodo in the NSF NCAR community. 671 basins from the USGS HCDN-2009 conterminous-US subset. — [Zenodo record 15529996](https://zenodo.org/records/15529996)
- [Verified] Forcing periods: Daymet and NLDAS 1 Jan 1980 – 31 Dec 2014. Maurer et al. (2002) 1 Jan 1980 – 31 Dec 2008. Temporal resolution 1 day. Streamflow is from USGS. (The fetched text of the streamflow-period sentence was garbled, reading "1 January to 31 December 2014". The surrounding pages describe flow and forcing records as 1980–2014.) — [Zenodo 15529996](https://zenodo.org/records/15529996); [NCAR hydrology CAMELS_timeseries page](https://ncar.github.io/hydrology/datasets/CAMELS_timeseries)
- [Verified] File list and sizes on the Zenodo mirror, 14.6 GB total: `basin_timeseries_v1p2_metForcing_obsFlow.zip` 3.4 GB (forcings + observed flow, which is the file this study needs); `basin_timeseries_v1p2_modelOutput_daymet.zip` 4.2 GB; `..._modelOutput_maurer.zip` 3.1 GB; `..._modelOutput_nldas.zip` 3.8 GB; `basin_set_full_res.zip` 45.2 MB; `camels_{clim,geol,hydro,name,soil,topo,vege}.txt` (each ≤123 kB); `camels_attributes_v2.0.pdf/.xlsx`; `readme.txt`. — [Zenodo 15529996](https://zenodo.org/records/15529996)
- [Verified] License: Creative Commons Attribution 4.0 International (CC BY 4.0). — [Zenodo 15529996](https://zenodo.org/records/15529996)
- [Verified] Catchment attributes are a separate dataset (DOI 10.5065/D6G73C3Q) covering the same 671 catchments. — [Zenodo 15529996](https://zenodo.org/records/15529996)
- [Verified] NCAR's hydrology page describes the time-series package as ASCII, about 15 GB compressed and about 130 GB uncompressed. It gives version 1.2 (released 2014, last updated March 2016) and a download link of https://ral.ucar.edu/solutions/products/camels. — [NCAR CAMELS_timeseries](https://ncar.github.io/hydrology/datasets/CAMELS_timeseries)
- [Verified-snippet] The official NCAR GDEX landing page is https://gdex.ucar.edu/dataset/camels.html. It lists "15 Files, 13.56 GB Total", offers download via a ZIP of all files or Wget/Curl scripts, gives the license as CC BY 4.0, and gives the dataset DOI as 10.5065/D6MW2F4D (Newman et al. 2014). A separate GDEX attributes record shows "28.74 TB Total", which looks like a metadata error. A direct fetch of the GDEX page failed with a TLS certificate error. — [GDEX CAMELS](https://gdex.ucar.edu/dataset/camels.html)
- [Uncertain] Size conflict: GDEX says 13.56 GB, Zenodo says 14.6 GB, NCAR GitHub says ~15 GB compressed. The difference may be GB vs GiB or a different file set. Use Zenodo's per-file sizes for planning. — sources above

**CAMELS-US hourly (NeuralHydrology / Gauch et al. 2021)**
- [Verified] Zenodo record 4072701, "Data for 'Rainfall-Runoff Prediction at Multiple Timescales with a Single Long Short-Term Memory Network'" by Gauch, Kratzert, Klotz, Nearing, Lin and Hochreiter, published 15 Oct 2020. It contains hourly NLDAS forcings and USGS streamflow. Files: `nldas_hourly_csv.tar.gz` 17.0 GB, `usgs-streamflow-nldas_hourly.nc` 19.5 GB (the combined NetCDF the authors recommend), `usgs_streamflow_csv.tar.gz` 1.0 GB, README. Total 37.5 GB. License CC BY 4.0. The record does not state the time period or basin count. — [Zenodo 4072701](https://zenodo.org/records/4072701)
- [Verified-snippet] 516 of the 531 commonly used CAMELS basins have hourly gauge data, retrieved from the USGS NWIS Instantaneous Values REST API and averaged to hourly and daily steps. Forcings are hourly NLDAS-2. — [Gauch et al. 2021, HESS 25, 2045](https://hess.copernicus.org/articles/25/2045/2021/); [NeuralHydrology dataset post](https://neuralhydrology.github.io/post/datasets/camels-us-hourly-nldas-and-streamflow/)
- [Verified] Completeness of the hourly data is limited. Sun & Sun (2026) used USGS IV streamflow at 3-hour resolution for water years 2006–2020 and kept only **225 of 531** CAMELS basins after their missing-data cutoff. — [Sun & Sun 2026, Machine Learning: Earth](https://iopscience.iop.org/article/10.1088/3049-4753/ae4982)

**CAMELSH (hourly, Tran et al. 2025)**
- [Verified] Zenodo record 16763144 (v7, 14 Aug 2025; the page says a newer version exists) is titled "CAMELSH: A Large-Sample Hourly Hydrometeorological Dataset and Attributes at Watershed-Scale for Contiguous United States". It covers 9,008 catchments and runs 1980-01-01 to 2024-12-31 in UTC. Contents: 11 NLDAS-2 (and ERA5-Land) meteorological variables; 439 GAGES-II and 195 HydroATLAS attributes; hourly observed streamflow **and water level** at 5,767 gauges in the latest version (earlier versions had 3,166, then 5,188); NWM v2.1 (1980–2020) and v3.0 (1980–2023) retrospective simulated streamflow at 8,664 locations; CNRFC stage forecasts at 68 locations. Missing values are NaN. Gauges were included only if they had more than 365 days of record. License CC BY 4.0. This record holds only `NWM.7z` (3.4 GB) and `CNRFC_nc.7z` (67.4 MB). The forcing and observed-flow archives are in separate Zenodo records whose sizes were not retrieved. — [Zenodo 16763144](https://zenodo.org/records/16763144)
- [Verified-snippet] Published in *Scientific Data* (2025), article 1307, doi:10.1038/s41597-025-05612-6, by Tran, Xu, Nguyen, Kim and Ivanov. — [PNNL publication page](https://www.pnnl.gov/publications/camelsh-large-sample-hourly-hydrometeorological-dataset-and-attributes-watershed-scale)

### Inferences
- For synthetic value-dependent outages, the daily CAMELS-US forcing+flow zip (3.4 GB, 671 basins × 35 years) is the cheapest ground-truth set. Basin-averaged Daymet/NLDAS/Maurer precipitation is a natural "shadow" series: it is recorded whatever the stream gauge does. Gridded precipitation is itself built from rain gauges, though, so it is not perfectly independent of flood-time instrument failures.
- For sub-daily extremes, where outages actually happen at the flood peak, CAMELSH is the stronger choice. It is hourly, runs through 2024 (so it covers Helene in Sept 2024), and includes water level and NWM simulated flow, which gives a second "shadow" and also a model-based proxy truth. Its NaN gaps are a mix of real outages and other gaps, so they can serve as a real-outage pool that needs case-by-case checks.
- HCDN-2009 basins are minimally disturbed headwater basins, so CAMELS rarely provides nested upstream/downstream gauge pairs. An "upstream gauge" shadow would probably need NWIS plus NLDI navigation. Not verified.

### Gaps
- I could not find the fraction of missing daily streamflow in CAMELS-US. My unverified recollection is that missing flow is coded -999 and the files carry USGS-style flags (A, A:e, M), with the HCDN-2009 selection requiring long, near-complete records. Check the readme in `basin_timeseries_v1p2_metForcing_obsFlow.zip`.
- The exact time span of the Gauch et al. hourly data was not stated on Zenodo. My unverified recollection is NLDAS from 1979 and test periods ending 2018.
- The sizes of CAMELSH's forcing and observed-flow archives, and the details of its newest version (after v7), were not retrieved.

---

## Q2. Caravan (Kratzert et al. 2023) and extensions: basins, variables, size, license, download

### Takeaway
Caravan v1.6 (Zenodo, 27 May 2025) is a global CC BY 4.0 dataset of daily streamflow, ERA5-Land-derived forcings (1950–2023 since v1.4) and catchment attributes. The netCDF bundle is 24.8 GB, and a CSV version is in a separate record. The core had 6,830 basins at publication. v1.4 added 9,130 gauges. Core plus community extensions totals 22,372 catchments, of which 1,589 are duplicates (per GRDC-Caravan, 2025).

### Cited Findings
- [Verified] Version 1.6, published 27 May 2025, DOI 10.5281/zenodo.15529786. License CC BY 4.0. Files: `Caravan-nc.tar.gz` 24.8 GB and `Caravan-code.zip` 4.2 MB (total 24.8 GB). The CSV version is at Zenodo record 15530021. — [Zenodo 15529786](https://zenodo.org/records/15529786)
- [Verified] Version history: v0.4 (Dec 2022) had 6,830 basins. v1.4 (16 Apr 2024) added 9,130 gauges that had been excluded by area thresholds (<100 km² or >2,000 km²), extended forcing to 1950–2023, and added CSV/netCDF-only downloads. v1.5 (16 Jan 2025) added FAO Penman-Monteith PET. v1.6 updated CAMELS-AUS to v2 (561 basins, streamflow through 2022). Source datasets named on the page include CAMELS (US), CAMELS-AUS v2, HYSETS and LamaH. — [Zenodo 15529786](https://zenodo.org/records/15529786)
- [Verified] The GitHub repository is code under BSD-3-Clause. Dataset and source-data licenses are listed in the licenses folder of Zenodo record 14673536. The **Caravan MultiMet** extension adds CPC, IMERG v07 Early and CHIRPS nowcasts, plus ECMWF IFS HRES, GraphCast and CHIRPS-GEFS forecasts and ERA5-Land, for all Caravan basins. MultiMet is in UTC, whereas original Caravan data are shifted to local time. — [kratzert/Caravan GitHub](https://github.com/kratzert/Caravan)
- [Verified-snippet] GRDC-Caravan (Färber et al., ESSD 17, 4613–4625, 19 Sep 2025) adds 5,356 catchments in 25 countries for 1950–2023, CC BY 4.0, Zenodo 10.5281/zenodo.15349031. Caravan core plus extensions totals 22,372 catchments (1,589 duplicates between core and extensions). — [ESSD GRDC-Caravan](https://essd.copernicus.org/articles/17/4613/2025/)
- [Verified-snippet] Original paper: Kratzert et al. 2023, *Scientific Data*, doi 10.1038/s41597-023-01975-w, with 6,830 basins. — [Nature Sci Data](https://www.nature.com/articles/s41597-023-01975-w.pdf)

### Inferences
- Caravan provides an always-recorded shadow series (ERA5-Land precipitation, and multiple precipitation products via MultiMet) for every basin. Its forcings are reanalysis, so they are fully independent of whether a stream gauge failed.
- Caravan is daily only and harmonised across sources. Gaps in its streamflow inherit each source dataset's QC, so it cannot be used to identify *why* a value is missing (equipment vs. ice vs. rating). For real-outage analysis, USGS IV/DV with qualifiers is required.
- The US portion of Caravan comes from CAMELS-US and HYSETS, so CAMELS-US and Caravan-US are not independent test sets.

### Gaps
- The exact current core basin count after v1.4 and v1.6 was not stated on the Zenodo page. Simply adding 6,830 + 9,130 is unverified, because v1.6 also changed CAMELS-AUS.
- Streamflow units in Caravan (my recollection is mm/day) and the exact ERA5-Land variable list were not verified in this session.
- I did not get a full list of the other community extensions (e.g., Caravan-DK, CAMELS-DE in Caravan format) or their sizes.

---

## Q3. USGS NWIS instantaneous values: Python access, rate limits, and NWIS → Water Data APIs migration status (late 2026)

### Takeaway
As of 3 Dec 2026, legacy WaterServices (waterservices.usgs.gov: iv, dv, site, stat, peak) is still running but in its final retirement campaign (Nov 2026 – Feb 2027), with planned intentional degradation from 16 Nov 2026 and **final decommission on 22 Feb 2027**. New code should use the OGC Water Data APIs at api.waterdata.usgs.gov (`/continuous` for 15-min IV, `/daily`, `/peaks`, etc.) through `dataretrieval`'s `waterdata` module (`get_continuous`, `get_daily`, `get_peaks`). An api.data.gov key is strongly recommended. I found no published numeric rate limit. `/continuous` returns at most 3 years per request.

### Cited Findings
**Migration timeline (Fall 2026 newsletter, dated 20 Oct 2026)**
- [Verified] "Campaign 3" is the final NWISWeb decommission, expected to run **November 2026 through February 2027**. It retires the remaining NWISWeb pages, NWISMapper and WaterServices. "After February 2027, there will no longer be any access to legacy NWISWeb, NWISMapper, or WaterServices." — [WDFN Newsletter Fall 2026 (GovDelivery, 20 Oct 2026)](https://content.govdelivery.com/accounts/USDOIGS/bulletins/42f4818)
- [Verified] WaterServices (IV, DV, Site, Statistics, peaks) "will be decommissioned on February 22nd, 2027". Before then, its performance will be **intentionally degraded** to alert automated users, and moving before **November 16** avoids these impacts. The legacy peaks pages redirect from 11 Jan 2027, and /uv real-time pages redirect after decommissioning on 16 Feb 2027. — [WDFN Newsletter Fall 2026](https://content.govdelivery.com/accounts/USDOIGS/bulletins/42f4818)
- [Verified] Replacement APIs are at api.waterdata.usgs.gov/ogcapi/v0 (original release, announced May 2025) and /ogcapi/v1/. **v0 remains until at least June 2027**, then redirects to v1, with breaking changes for CSV (`?f=csv`), `/time-series-metadata` and `/field-measurements`. The Labs Observations API returns 301 redirects from 19 Oct 2026 and will error after 1 Feb 2027. — [WDFN Newsletter Fall 2026](https://content.govdelivery.com/accounts/USDOIGS/bulletins/42f4818)
- [Verified-snippet] Earlier USGS messaging conflicts somewhat. A Winter 2026 newsletter said the APIs "are scheduled for decommissioning in early 2027". The USGS Water Data APIs page said there would be no intentional degradation before August 2026, and that code using `waterservices.usgs.gov`, R `readNWIS()` or the Python `dataretrieval` **nwis module** must be migrated. — [USGS MD-DE-DC Winter 2026 newsletter](https://www.usgs.gov/centers/md-de-dc-water/news/winter-2026-newsletter-flow); [USGS Water Data APIs](https://www.usgs.gov/tools/usgs-water-data-apis); [WDFN blog, decommission tag](https://waterdata.usgs.gov/blog/tags/decommission)
- [Uncertain] I did not confirm that the planned degradation has actually started (it was scheduled from 16 Nov 2026). The direct fetch of the USGS APIs page returned no content.

**Endpoint mapping and limits**
- [Verified] Legacy → new mapping: `/iv` latest → `/latest-continuous`; `/iv` historical → `/continuous`; `/dv` → `/daily` (`/latest-daily`); `/site` → `/monitoring-locations` (+ `/time-series-metadata`); `/gwlevels` and `/measurements` → `/field-measurements` (+ `/channel-measurements`); `/peak` → `/peaks`; `/stats` → statistics API; qwdata → samples-data API. `/continuous` allows **"three years of data at a time"**, and the docs recommend one query per year. Approval status is now an `approval_status` field ("Approved"/"Provisional"), other qualifiers go in a `qualifier` field, and **missing data are returned as null** rather than legacy noDataValue codes. Peak codes are replaced by descriptive strings (e.g., MAXDAILYMEAN for code 1, REVISED for R). — [USGS "Migrating to modernized APIs"](https://api.waterdata.usgs.gov/docs/ogcapi/migration)
- [Verified] API keys are passed as an `api_key=` query parameter or an `X-Api-Key` header. Responses carry `X-RateLimit-Limit`/`X-RateLimit-Remaining` headers, and exceeding the limit returns HTTP 429. The page gives **no numeric limits**; `X-RateLimit-Limit: 1000` appears only as an example. For custom limits, contact wdfn@usgs.gov. — [USGS API keys docs](https://api.waterdata.usgs.gov/docs/ogcapi/keys/)
- [Verified-snippet] One USGS developer guide says a key raises the limit "up to 1,000 requests per hour". Keys are managed by api.data.gov, and limits apply per IP per hour. — search results for [api.waterdata.usgs.gov docs](https://api.waterdata.usgs.gov/docs) and [agents guide](https://api.waterdata.usgs.gov/docs/agents/) (pages not fully fetched)

**Python: dataretrieval**
- [Verified] The `dataretrieval-python` README lists modules `waterdata` (USGS Water Data APIs), `ngwmn`, `wqp`, `nldi` and `nwdc`. The README no longer lists an `nwis` module. `waterdata` functions include `get_continuous` (instantaneous), `get_daily`, `get_peaks`, `get_field_measurements`, `get_monitoring_locations`, `get_latest_daily`, `get_latest_continuous`, `get_ratings` and `get_samples`. The API key is read from `configure()`, then the `API_USGS_PAT` environment variable, then `~/.dataretrieval/config.toml`. Concurrency defaults to 32 (`API_USGS_CONCURRENT`). The server URL limit is about 8 KB, and each sub-request counts against an hourly limit. Install with `pip install dataretrieval` or `conda install -c conda-forge dataretrieval`. — [DOI-USGS/dataretrieval-python](https://github.com/DOI-USGS/dataretrieval-python)
- [Verified] An `nldi` module exists, so it is possible to navigate upstream/downstream along the network to find "upstream gauge" shadows. — [dataretrieval-python](https://github.com/DOI-USGS/dataretrieval-python)

**Live API check (shows how outages look in the new API)**
- [Verified-API] `GET https://api.waterdata.usgs.gov/ogcapi/v0/collections/continuous/items?monitoring_location_id=USGS-03465500&parameter_code=00060&time=2024-09-26T00:00:00Z/2024-10-05T00:00:00Z&f=json` returns 15-min discharge for Nolichucky River at Embreeville, TN, which was destroyed in Helene. Discharge rises to **88,200 ft³/s at 2024-09-27T15:15Z**. From 15:30Z on, records are **null with `qualifier: ["RATINGDEV"]`**, interleaved with runs of missing timestamps (15:45–22:45Z, 23:15Z–04:45Z next day), and nulls continue through at least 2024-09-28T14:30Z. All records are "Provisional". Only the first ~100k of ~380k characters of the response were read. — [API query](https://api.waterdata.usgs.gov/ogcapi/v0/collections/continuous/items?monitoring_location_id=USGS-03465500&parameter_code=00060&time=2024-09-26T00:00:00Z/2024-10-05T00:00:00Z&f=json&limit=1000)
- [Verified-API] French Broad River at Asheville, NC (USGS-03451500), 2024-09-27 00:00 → 09-28 12:00Z, has 146 records with **no gaps**, all "Approved" and no qualifiers. The peak of 113,000 ft³/s at an off-grid timestamp 21:38Z is inserted into the continuous series. — [API query](https://api.waterdata.usgs.gov/ogcapi/v0/collections/continuous/items?monitoring_location_id=USGS-03451500&parameter_code=00060&time=2024-09-27T00:00:00Z/2024-09-28T12:00:00Z&f=json&limit=500)

### Inferences
- Any pipeline built now should target `dataretrieval.waterdata` / OGC v1. Anything that uses `waterservices.usgs.gov` or `dataretrieval.nwis` will stop working on 22 Feb 2027 and may already be degraded.
- Pulling 15-min IV for many gauges over decades is rate-limit bound. With a 3-year cap per request, one query per year is recommended, so 1,000 gauges × 30 years is about 30,000 requests. At roughly 1,000 requests/hour with a key (unconfirmed), that is about 30 hours. CAMELSH (hourly, pre-packaged) or the Gauch et al. hourly files are much cheaper starting points.
- In the new API a real outage shows up as null values (often with a qualifier string such as RATINGDEV) and/or as missing timestamps, so both need to be detected.

### Gaps
- No official numeric rate limit is published for keyless or keyed use. The api.data.gov default (my recollection is 1,000/hour per key, with very low DEMO_KEY limits) was not verified.
- `RATINGDEV` is not defined anywhere I could find. It probably corresponds to legacy status "Rat" (rating being developed), but this is inferred, not verified.
- The license of the dataretrieval package was not named on the README. My recollection is CC0/public domain as USGS software, not verified. Likewise, I did not verify a page stating that USGS data are public domain.
- I did not check how far back `/continuous` data go nationally. The legacy IV service historically held data from about 2007 onward, but this is unverified.

---

## Q4. Evidence that stream gauges fail during floods, and how such periods are coded

### Takeaway
There is strong primary evidence that gauges fail at flood peaks. In Hurricane Helene (Sept 2024), USGS confirmed gauges completely destroyed (e.g., Nolichucky River at Embreeville, TN, 03465500), stilling wells unusable, intermittent transmission, and crest-stage gauges overtopped or destroyed. It also planned to flag high-water marks to support indirect peak measurements. The live API shows the Embreeville record going null at about 88,200 cfs on the rising limb. Legacy NWIS used status codes (Eqp, Ice, Fld, Bkw, Mnt, Dis, etc.) in place of values. The new API returns nulls plus qualifier strings.

### Cited Findings
- [Verified] USGS alert (1 Oct 2024, East Tennessee post-Helene): **Nolichucky River at Embreeville, TN (03465500)** was "confirmed completely destroyed" on 30 Sep 2024, with no repair timeline. **Nolichucky River below Nolichucky Dam (03466500)** data were offline because the stilling well needed repair, and a radar gauge retrofit was planned. **Doe River at Elizabethton (03485500)** had intermittent transmission. **Crest-stage gauges** at Pigeon River at Newport (03461500), French Broad near Newport (03455000) and Big Limestone Creek (03466208) were overtopped or destroyed, and survey work was needed to verify peaks. A team was to flag **high-water marks to support indirect measurements**. — [USGS Water Alert, 2024-10-01](https://water.usgs.gov/alerts/item_2024-10-01_08:46:43.html)
- [Verified-snippet] USGS estimated that 10–20 gauges in Asheville and upstate South Carolina were damaged or inundated. Helene and Milton damaged or destroyed gauges in FL, GA, NC, SC and TN. At least 34 new flood records were set, and the provisional data "will be verified or revised". Repairs were funded by disaster supplemental appropriations (P.L. 118-158) in FY2025. — [USGS news release](https://www.usgs.gov/news/national-news-release/usgs-collecting-flood-data-and-repairing-streamgages-damaged-hurricane); [USGS hurricane equipment repair](https://www.usgs.gov/supplemental-appropriations-for-disaster-recovery-activities/hurricane-equipment-streamgage-repair); [USGS image: streamgage damaged by Helene](https://www.usgs.gov/media/images/streamgage-damaged-hurricane-helene)
- [Verified-API] The Embreeville 15-min discharge goes null (qualifier RATINGDEV) after 88,200 ft³/s at 2024-09-27T15:15Z, with missing timestamps afterwards. The record is still "Provisional" more than two years later. See Q3 for the query. — [API query](https://api.waterdata.usgs.gov/ogcapi/v0/collections/continuous/items?monitoring_location_id=USGS-03465500&parameter_code=00060&time=2024-09-26T00:00:00Z/2024-10-05T00:00:00Z&f=json&limit=1000)
- [Verified-snippet] Hurricane Harvey (2017): USGS SIR 2018-5070 analysed 74 gauges with ≥15 years of record "with no large gaps" and found new peaks of record at 40 of them. Field crews surveyed **2,123 high-water marks** and produced 19 inundation maps. Early response notes describe crews "repairing devices that were damaged by the storm". The USGS Texas hurricane-response page lists "determining peak discharge from indirect measurements" as a capability. I did not find a count of destroyed gauges for Harvey. — [USGS SIR 2018-5070](https://pubs.usgs.gov/publication/sir20185070) (403 on fetch); [USGS post-Harvey assessment](https://www.usgs.gov/centers/oklahoma-texas-water-science-center/science/post-hurricane-harvey-assessment); [Hurricane response science in Texas](https://www.usgs.gov/centers/tx-water/science/hurricane-response-activities-texas)
- [Verified-snippet] Legacy NWIS IV/DV **status codes**, shown in place of a value: **Eqp** = equipment malfunction; **Ice** = ice affected; **Ssn** = parameter monitored seasonally; **Bkw** = backwater; plus Dry, **Fld** (flood damage), **Mnt** (maintenance), Tst (artificial test condition). The help page now 301-redirects to api.waterdata.usgs.gov, and its items endpoint returned 404. — [USGS IV/DV status codes (search snippet)](https://help.waterdata.usgs.gov/codes-and-parameters/instantaneous-and-daily-value-status-codes)
- [Verified] In the new APIs, missing data are null, approval is `approval_status` (Approved/Provisional), and other conditions go in `qualifier`. The schema example value for `qualifier` is "Ice", and the descriptions mention "if values were estimated". — [Migration guide](https://api.waterdata.usgs.gov/docs/ogcapi/migration); [peaks schema](https://api.waterdata.usgs.gov/ogcapi/v0/collections/peaks/schema?f=json)

### Inferences
- Value-dependent failure at the peak is well documented, so it is a realistic MNAR mechanism. The Embreeville record is a clean real example: the series dies on the rising limb, the gauge is physically destroyed, and the WY2024 annual peak is (so far) absent. It can serve as a case study and, with the HWM-based indirect peak once published, as a proxy-truth example.
- Not every gauge failed. The Asheville gauge (03451500) kept recording through a 113,000 cfs peak. This gives within-event contrasts: failed vs. surviving gauges in the same storm.
- To label real outages from a modern API pull, combine (a) null values, (b) missing timestamps, and (c) qualifier strings. To separate flood-caused failures from ice or maintenance, use the qualifier and the season.

### Gaps
- I could not retrieve the full current list of IV qualification codes from the new API (e.g., ESTIMATED, EQUIPMENT, RATINGDEV, ICE). The legacy uv_rmk_cd page redirects and then returns 404. My unverified recollection of the legacy IV qualifiers is: e = estimated, A = approved, P = provisional, < / > = actual value less/greater than shown, plus status codes such as Dis, Rat, ***, ZFl and Pr.
- I found no systematic national statistic on how often gauges fail during floods (e.g., the percentage of gauges losing data at peak). This may need to be computed from the data.
- No count of Harvey-destroyed gauges was found.

---

## Q5. USGS Peak Streamflow file as "proxy truth" for peaks inside real outages

### Takeaway
The Peak Streamflow dataset (`/peaks` in the new API; legacy `nwis/peak`) is maintained separately from the continuous record. It covers continuous **and partial-record (crest-stage)** sites and includes historic and opportunistic peaks. Qualification codes flag estimated values (discharge code 2, gage-height code 5), values known to be higher than reported (8), values below the minimum recordable (4), and hurricane/ice-jam/debris causes (9). There is **no explicit "indirect measurement" code**. Indirect (HWM-based) peaks are not distinguishable by code. A gage height that is not the annual maximum is flagged (gage-height code 2), but I found no "gage height missing" code. Peaks for destroyed gauges may take years to appear: Embreeville has no WY2024 peak as of Dec 2026.

### Cited Findings
- [Verified] Legacy peak discharge codes (`peak_cd`): **1** maximum daily average; **2** estimate; **3** affected by dam failure; **4** less than indicated value (minimum recordable discharge); **5** affected to unknown degree by regulation/diversion; **6** affected by regulation/diversion; **7** historic peak; **8** actual value greater than indicated; **9** due to snowmelt, hurricane, ice-jam or debris-dam breakup; **A** year unknown/not exact; **Bd** day unknown/not exact; **Bm** month unknown/not exact; **C** affected by urbanization/mining/agriculture/channelization etc.; **F** supplied by another agency; **O** opportunistic value not from systematic data collection; **R** revised. The fetched page did not list D or E. — [NWIS peak help](https://nwis.waterdata.usgs.gov/nwis/peak?help)
- [Verified] Gage-height codes (`gage_ht_cd`): **1** backwater; **2** not the maximum for the year; **3** different site/datum; **4** below minimum recordable elevation; **5** estimate; **6** datum changed during year; **7** debris, mud or hyperconcentrated flow; **8** tidally affected; plus Bm, Bd, F, R. The page covers "continuous and partial-record gaging stations". Annual peaks are maximum instantaneous flows for the Oct–Sep water year. — [NWIS peak help](https://nwis.waterdata.usgs.gov/nwis/peak?help)
- [Verified] In the new `/peaks` collection the legacy codes become descriptive strings (e.g., MAXDAILYMEAN = code 1, REVISED = R). Fields: `time`, `water_year`, `year`, `month`, `day`, `time_of_day` (null if unknown), `value`, `unit_of_measure`, `parameter_code` (00060 discharge, 00065 gage height), `peak_since` ("represents the peak value ... since the year contained in peak_since") and `qualifier`. The schema publishes no enumerated qualifier list. — [Migration guide](https://api.waterdata.usgs.gov/docs/ogcapi/migration); [peaks schema](https://api.waterdata.usgs.gov/ogcapi/v0/collections/peaks/schema?f=json)
- [Verified-API] USGS-03465500 (Embreeville, destroyed in Helene): the `/peaks` query for `water_year=2024` returned **0 records** as of 3 Dec 2026. The site's peak history otherwise reaches back to 1901, including a 1901 record of 120,000 cfs with qualifier `["DAYUNKNOWN","HISTORIC"]` and a 1977 record of 110,000 cfs with `peak_since: 1901`. — [API query WY2024](https://api.waterdata.usgs.gov/ogcapi/v0/collections/peaks/items?monitoring_location_id=USGS-03465500&water_year=2024&f=json); [API query all](https://api.waterdata.usgs.gov/ogcapi/v0/collections/peaks/items?monitoring_location_id=USGS-03465500&f=json&limit=200)
- [Verified-API] USGS-03451500 (French Broad at Asheville) WY2024 peak: 113,000 ft³/s and 24.82 ft at 2024-09-27 21:38Z, qualifier `EVENT`, last modified 2026-05-06. — [API query](https://api.waterdata.usgs.gov/ogcapi/v0/collections/peaks/items?monitoring_location_id=USGS-03451500&water_year=2024&f=json)
- [Verified] USGS planned HWM flagging "to support indirect measurements at streamgages" and survey work to verify peaks at crest-stage gauges that were overtopped or destroyed after Helene. — [USGS Water Alert 2024-10-01](https://water.usgs.gov/alerts/item_2024-10-01_08:46:43.html)
- [Verified-snippet] Harvey: 2,123 HWMs were surveyed and used with gauge peaks to build inundation maps. — [USGS SIR 2018-5070](https://pubs.usgs.gov/publication/sir20185070)

### Inferences
- The peak file can serve as proxy truth for the *maximum* inside a real outage window. It gives one number per water year: magnitude, often time of day, and sometimes an estimate flag. It does not give the hydrograph shape. A suitable evaluation is "does the imputed/forecast series' max within the gap match the peak-file value (and timing)?"
- Code 2 (estimate) and code 8 (greater than) are the main markers of peaks obtained when the gauge did not record normally. Indirect measurements are not flagged by code, so identifying them needs the field-measurements (`/field-measurements`) or channel-measurements records, or event reports. This is unverified.
- `EVENT` is most likely the new string for legacy code 9 (snowmelt/hurricane/ice-jam/debris). This is inferred from Helene being a hurricane and is not documented in any source I found.
- Latency matters: for a 2024 event at a destroyed gauge, the annual peak was still not published about 26 months later. Studies wanting proxy truth should use older events (e.g., Harvey 2017, the 2019 Midwest floods), where indirect peaks are more likely to be finalized.

### Gaps
- I found no explicit statement that the peak file contains peaks for years when the continuous record has gaps. This is implied by the separate dataset, the inclusion of crest-stage/partial-record sites, and the code 2 "estimate" flag, but not stated.
- Codes D (base discharge changed) and E (only annual maximum peak available) are, by my unverified recollection, part of the historical code list. They were not shown on the fetched page.
- The complete mapping from legacy codes to new strings (e.g., which string is code 2 "ESTIMATED"?) was not retrieved. The codes page and the WDFN peak blog returned 404/403.
- No "gage height missing" code was found. In practice, a missing gage height is probably just a blank field (unverified).

---

## Q6. Use of CAMELS/Caravan streamflow in TSFM evaluation (GIFT-Eval, FEV, Chronos/TimesFM papers), 2025–2026

### Takeaway
The main general TSFM benchmarks do **not** use CAMELS or Caravan. GIFT-Eval's only hydrology series appears to be the single Saugeen River daily-flow series (Monash archive), and I could not confirm any hydrology data in FEV/fev-bench. Hydrology-specific TSFM evaluations on CAMELS do exist in 2025–2026. The peer-reviewed one is Sun & Sun (2026, *Machine Learning: Earth*): MOIRAI, Chronos-Bolt, TTM and Sundial on 531 CAMELS basins, daily and 3-hourly, where zero-shot Sundial approaches but does not beat a trained LSTM. A HESS 2025 benchmark, an arXiv preprint (He et al. 2025) and a submitted multi-archive TimesFM/Chronos study (Zhu & Liu) all report trained LSTMs, or LSTMs with exogenous forcing, still ahead.

### Cited Findings
- [Verified] **Sun, A.Y. & Sun, A.A. (2026)**, "Zero-shot forecasting of streamflow using time series foundation models: are we there yet?", *Machine Learning: Earth* 2(1) 010501, published 20 Mar 2026, DOI 10.1088/3049-4753/ae4982, CC BY 4.0, code at github.com/dialuser/tsfm_study. Models: MOIRAI, Chronos-Bolt, TTM, Sundial (TimesFM not evaluated). Data: CAMELS 531 basins, daily NLDAS + flow (test WY1996–2005), and 3-hourly USGS IV for WY2006–2020 (225 basins after the missing-data cutoff). Daily zero-shot 1-day-ahead median NSE: LSTM 0.593, Sundial 0.564, Chronos 0.495, TTM 0.437, MOIRAI 0.258. 3H 1-day-ahead: LSTM 0.984 vs Sundial 0.967. Multivariate finetuned TTM with static attributes reached 0.753, versus LSTM 0.74 from prior work. — [IOPscience](https://iopscience.iop.org/article/10.1088/3049-4753/ae4982)
- [Verified] **Zhu & Liu (submitted to Environmental Research Letters, 2026)**, "Yesterday's flow is hard to beat: a foundation model improves next-day streamflow forecasts…". Models: TimesFM-1.0-200m, Chronos-T5-large and zero-shot PatchTST, against persistence, AR(2) and a global LSTM. Data: 6,569 basins (CAMELS-US 671, CAMELS-BR 3,836, CAMELS-CL 394, CAMELS-AUS 560, LamaH-CE 880, CAMELS-IND 228). Setup: 1-day horizon, 512-day context, last 5 years. CAMELS-US median NSE: TimesFM 0.707, Chronos 0.661, persistence 0.585, LSTM 0.729. Zero-shot skill tracks lag-1 autocorrelation (Spearman ρ ≈ 0.85). MIT license, not peer-reviewed. — [GitHub zechariahyue/hydro-foundation-model](https://github.com/zechariahyue/hydro-foundation-model)
- [Verified] **He, Fox, Jafari, Chen & Fox (arXiv 2511.11849, Nov 2025)**, "Leveraging Exogenous Signals for Hydrology Time Series Forecasting": CAMELS-US, 671 basins, six time-series streams and 30 static features. Models with comprehensive known exogenous inputs outperform more limited approaches, including foundation models. — [arXiv 2511.11849](https://arxiv.org/abs/2511.11849)
- [Verified-snippet] **HESS 29, 6811–6828 (2025)**, "From RNNs to Transformers: benchmarking deep learning architectures for hydrologic prediction": 11 Transformer variants vs LSTM on CAMELS (LSTM best, KGE 0.80). Pretrained LLMs and time-series attention models were tested zero-shot on 7 random CAMELS basins. — [HESS 29, 6811](https://hess.copernicus.org/articles/29/6811/2025/)
- [Verified-snippet] GIFT-Eval (23 datasets, ~144k series, 7 domains) includes "saugeenday" in the Nature domain. It is a single daily mean-flow series for the Saugeen River at Walkerton, 1915–1979, used at daily, weekly and monthly frequencies (daily 23,741 obs, horizon 30). — [GIFT-Eval arXiv 2410.10393](https://arxiv.org/pdf/2410.10393); [HF Salesforce/GiftEval](https://huggingface.co/datasets/Salesforce/GiftEval/raw/main/README.md); [Monash Saugeen Zenodo](https://zenodo.org/record/3903238)
- [Verified-snippet] HydroGEM (arXiv 2512.14106) is described as "a self-supervised zero-shot hybrid TCN-Transformer foundation model for continental-scale streamflow quality control". It may be relevant to detecting and repairing gauge anomalies, but only the title was seen. — [arXiv 2512.14106](https://arxiv.org/pdf/2512.14106)

### Inferences
- There is clear room for a TSFM paper on outage-robust streamflow forecasting and imputation. Existing TSFM–hydrology work evaluates forecasting skill on complete records and does not study MNAR gaps at extremes.
- Because GIFT-Eval/FEV contain at most one river series, CAMELS/Caravan are effectively out-of-benchmark for TSFMs. Pretraining-corpus leakage still needs checking for each model (see Gaps).
- The finding that zero-shot skill tracks lag-1 autocorrelation (Zhu & Liu) suggests TSFMs will struggle most at flashy, low-memory flood peaks, which is exactly where value-dependent outages occur.

### Gaps
- I could not confirm whether fev-bench includes Saugeen or any other hydrology task.
- I did not check whether CAMELS, Caravan or Saugeen are in the pretraining corpora of Chronos/Chronos-2, TimesFM, Moirai (LOTSA) or Sundial. This is needed to rule out leakage.
- A search result attributed a hydrology/ungauged-basin discussion to the Chronos-2 paper under an arXiv ID I could not reconcile (2610.41956), so it was not used.

---

## Q7. Shadow series options and overall comparison for the outage study

### Takeaway
The best combination is: (1) CAMELS-US daily or CAMELSH hourly for synthetic MNAR injection with known truth and always-recorded forcing; (2) CAMELSH or USGS `/continuous` for real outages, with NWM retrospective simulation and NLDAS/ERA5-Land precipitation as shadows; (3) USGS `/peaks` plus HWM/indirect-measurement reports for proxy truth on older events. Caravan adds global breadth and multiple precipitation shadows (MultiMet), but only at daily resolution and without failure-cause metadata.

### Cited Findings
| Dataset / route | Basins | Resolution / span | Shadow series available | Size | License | Access | Status |
|---|---|---|---|---|---|---|---|
| CAMELS-US v1.2 | 671 | daily; 1980–2014 (Maurer to 2008) | Daymet, NLDAS, Maurer precip/temp; model outputs | 14.6 GB total; forcing+flow zip 3.4 GB | CC BY 4.0 | Zenodo 15529996 / GDEX | [Verified] [Zenodo](https://zenodo.org/records/15529996) |
| CAMELS-US hourly (Gauch et al.) | 516 (per paper) | hourly; period not stated on Zenodo | NLDAS hourly | 37.5 GB (NetCDF 19.5 GB) | CC BY 4.0 | Zenodo 4072701; NeuralHydrology | [Verified] [Zenodo](https://zenodo.org/records/4072701) |
| CAMELSH | 9,008 total; 5,767 with observed hourly flow/level | hourly; 1980–2024 | NLDAS-2, ERA5-Land; NWM 2.1/3.0 retro sim at 8,664 sites | NWM part 3.4 GB; other parts unknown | CC BY 4.0 | Zenodo (multiple records) | [Verified] [Zenodo](https://zenodo.org/records/16763144) |
| Caravan v1.6 | 6,830 (paper) + 9,130 (v1.4); 22,372 incl. extensions | daily; forcing 1950–2023 | ERA5-Land; MultiMet (CPC, IMERG, CHIRPS, forecasts) | nc 24.8 GB; CSV separate | CC BY 4.0 (data), BSD-3 (code) | Zenodo 15529786 / 15530021 | [Verified] [Zenodo](https://zenodo.org/records/15529786) |
| GRDC-Caravan | 5,356 | daily; 1950–2023 | ERA5-Land | unknown | CC BY 4.0 | Zenodo 15349031 | [Verified-snippet] [ESSD](https://essd.copernicus.org/articles/17/4613/2025/) |
| USGS Water Data API `/continuous` | all USGS gauges | 15-min; ≤3 yr per request | gage height (00065, same instrument); upstream gauges via NLDI | n/a (API) | USGS (public domain, unverified) | `dataretrieval.waterdata.get_continuous` | [Verified] [migration](https://api.waterdata.usgs.gov/docs/ogcapi/migration) |
| USGS `/peaks` | all peak sites incl. crest-stage | annual max | n/a (proxy truth) | n/a | as above | `dataretrieval.waterdata.get_peaks` | [Verified] [NWIS peak help](https://nwis.waterdata.usgs.gov/nwis/peak?help) |
| Legacy WaterServices / `dataretrieval.nwis` | — | — | — | — | — | — | Retiring; decommission 22 Feb 2027 [Verified] [Fall 2026 newsletter](https://content.govdelivery.com/accounts/USDOIGS/bulletins/42f4818) |

### Inferences
- Gage height (00065) is a poor shadow for real outages. It comes from the same sensor/stilling well, so it usually fails at the same time. Discharge can also be withheld while stage is present (e.g., a rating-limited "RATINGDEV" null), so stage could be informative in those specific cases. This is unverified for Embreeville.
- The NWM retrospective in CAMELSH is a model-based "shadow" that is never missing. It is driven by forcing, not by the gauge, so it fits the "related to flow but not causing failure" requirement. It is not truth, and NWM is calibrated against gauges.
- The upstream-gauge shadow is most practical through NWIS + NLDI. Upstream gauges may fail in the same flood (correlated outages), which should be considered in the design.

### Gaps
- No per-dataset completeness statistics (percentage of missing daily/hourly flow) were found for CAMELS-US, Caravan or CAMELSH. These need to be computed after download.
- I did not verify the total download size of CAMELSH's forcing and observed-streamflow archives, or of GRDC-Caravan.
- The public-domain status of USGS data and of the dataretrieval package was not verified from a primary page in this session.
