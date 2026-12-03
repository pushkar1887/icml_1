# Coastal water-level (tide gauge) datasets and other real-outage-at-extremes datasets for a study of value-dependent sensor outages

Evidence legend used throughout: **[VERIFIED]** = read on the fetched primary page/PDF at the URL given; **[SNIPPET]** = seen only in a search-engine result summary/snippet for that URL (page not fetched or fetch failed), so treat as likely but unconfirmed; **[UNCERTAIN]** = conflicting or weakly sourced. Research date: 3 Dec 2026. Note: nhc.noaa.gov (Tropical Cyclone Reports) and usgs.gov / stn.wim.usgs.gov returned HTTP 403 or empty pages to the fetch tool, so NHC TCR text and USGS STN pages could not be read directly; this is the main limitation of these notes.

## Q1. NOAA CO-OPS water-level data: API, resolution, limits, Python access, licence, backup sensors (and "shadow" signals)

### Takeaway
CO-OPS offers 6-minute (`water_level`), hourly (`hourly_height`), 1-minute and high/low water levels plus astronomical `predictions` and station meteorology through a free, keyless REST API (JSON/CSV/XML), with per-request caps (1 month for 6-min, 1 year for hourly) and unquantified throttling; the `noaa_coops` Python package chunks long ranges automatically. Most stations have a backup bubbler/pressure sensor, but the public Data API exposes no sensor selector, and I found no published separate backup-sensor series. Verified data carry an "inferred" flag (I) and a "max/min expected level exceeded" flag, which are directly useful for labelling gap-filled and extreme values.

### Cited Findings
**API, products, resolution, limits**
- [VERIFIED] Data API base URL `https://api.tidesandcurrents.noaa.gov/api/prod/`. Water-level products: `water_level` (6-minute, preliminary or verified), `hourly_height` (verified hourly), `high_low` (verified), `daily_mean` (Great Lakes only), `daily_max_min`, `monthly_mean`, `one_minute_water_level` (preliminary), `predictions`, `air_gap`. "Datum is mandatory for water level data products, except Air Gap." — [CO-OPS Data API docs](https://api.tidesandcurrents.noaa.gov/api/prod/)
- [VERIFIED] Max range per request: 1-minute "Data length is limited to 4 days"; 6-minute "Data length is limited to 1 month"; hourly 1 year; high/low 1 year; daily mean and daily max/min 10 years; monthly mean 200 years; predictions 10 years for hilo, 1 year for other intervals. — [CO-OPS Data API docs](https://api.tidesandcurrents.noaa.gov/api/prod/); same 6-min/hourly/high-low/monthly limits restated on [CO-OPS Web Services info](https://tidesandcurrents.noaa.gov/web_services_info.html)
- [VERIFIED] Prediction intervals available: `h`, 1, 5, 6, 10, 15, 30, 60 min, or `hilo` (subordinate stations: hilo only). Meteorological data default to 6-minute, `interval=h` gives hourly. — [CO-OPS Data API docs](https://api.tidesandcurrents.noaa.gov/api/prod/)
- [VERIFIED] Datums: CRD, IGLD, LWD, MHHW, MHW, MTL, MSL, MLW, MLLW, NAVD, STND (some station-limited). Units metric/english. Time zones `gmt`, `lst`, `lst_ldt`. Formats xml/json/csv. — [CO-OPS Data API docs](https://api.tidesandcurrents.noaa.gov/api/prod/)
- [VERIFIED] Rate limits: no numeric limit is published; the docs say CO-OPS throttles heavy query volume and recommend "sleep statements" between successive calls. The `application` parameter is optional ("This is not a required parameter") but recommended for log tracing. — [CO-OPS Data API docs](https://api.tidesandcurrents.noaa.gov/api/prod/)
- [VERIFIED] "Data is verified on a monthly basis for the past month." — [CO-OPS Data API docs](https://api.tidesandcurrents.noaa.gov/api/prod/)
- [VERIFIED] Companion services: Metadata API `https://api.tidesandcurrents.noaa.gov/mdapi/prod/` (station details incl. "built-in sensors") and Derived Product API `https://api.tidesandcurrents.noaa.gov/dpapi/prod/` (top ten water levels, yearly inundation statistics, extreme water levels, sea level trends). — [CO-OPS Web Services info](https://tidesandcurrents.noaa.gov/web_services_info.html)

**Response flags (useful for labelling outages/gap-fills/extremes)**
- [VERIFIED] Preliminary 6-min fields: `t`, `v`, `s` (sigma of 1-second samples), `f` = O (count of 1-s samples outside 3-sigma), F (flat tolerance exceeded), R (rate-of-change tolerance exceeded), L ("either the maximum or minimum expected water level height limit was exceeded"), `q` = p/v. — [CO-OPS API response help](https://api.tidesandcurrents.noaa.gov/api/prod/responseHelp.html)
- [VERIFIED] Verified 6-min flags: I ("the water level value has been inferred"), F, R, T (max/min expected height exceeded). Hourly height has I and L flags. Daily max/min product includes `pcComplete6Min` = (number of 6-min obs / 240) x 100 and `pcCompleteHourly`. The page does not describe how missing values appear and does not mention backup sensors. — [CO-OPS API response help](https://api.tidesandcurrents.noaa.gov/api/prod/responseHelp.html)

**Backup sensors**
- [VERIFIED] "Most stations have redundant (backup) sensors" (Single Orifice Bubbler strain-gauge sensor); "These backup sensors can be used to disseminate real-time water level information if the primary sensor is no longer measuring reliable data." Primary sensors are typically acoustic or microwave. — [CO-OPS Coastal Inundation Dashboard/DB info](https://tidesandcurrents.noaa.gov/inundationdb/index.html)
- [VERIFIED] The Data API documents no water-level sensor ID or backup-sensor selection parameter (only `bin` for currents). — [CO-OPS Data API docs](https://api.tidesandcurrents.noaa.gov/api/prod/)
- [SNIPPET] CO-OPS measurement specification (updated 12/2025) lists a single-orifice bubbler backup with a Paroscientific 6000-30G or strain-gauge sensor, and says a microwave-radar backup needs an approved waiver if the primary is also microwave radar. Primary/backup data are typically 6-min or 3-min averages with outlier rejection. — [CO-OPS Measurement Spec](https://tidesandcurrents.noaa.gov/publications/CO-OPS_Measurement_Spec.pdf); [Measurement Spec Nov 2015](https://tidesandcurrents.noaa.gov/publications/CO-OPS_Measurement_Spec_Nov_2015.pdf)

**Python access**
- [VERIFIED] `noaa_coops` (GitHub GClunies/noaa_coops): "A Python wrapper for the NOAA CO-OPS Tides & Currents Data and Metadata APIs", returns pandas DataFrames; "Multi-month and multi-year ranges are automatically split into per-product blocks sized to NOAA's documented maximum range"; failed blocks give a partial DataFrame, a `RuntimeWarning`, and `df.attrs["missing_blocks"]`; supports Python 3.11–3.13; Apache-2.0 licence; example `Station(id="9447130").get_data(product="water_level", datum="MLLW", ...)`. — [noaa_coops GitHub](https://github.com/GClunies/noaa_coops)

**Licence**
- [UNCERTAIN] The CO-OPS web-services page contains only a footer "Disclaimer" link and no licence/terms text; I did not verify a licence statement. — [CO-OPS Web Services info](https://tidesandcurrents.noaa.gov/web_services_info.html)

### Inferences
- For synthetic outages with known truth (objective 1): 6-min verified `water_level` at long-record NWLON stations needs 12 requests per station-year (1-month cap); `hourly_height` needs 1 request per year. Use `noaa_coops` with a `sleep` and an `application=` tag.
- "Shadow" signal (objective 3): the `predictions` product (astronomical tide, available at 6-min/hourly for harmonic stations) is computed, not measured, so it is always available even when the gauge is down; observed minus predicted gives the non-tidal residual (surge). Station `air_pressure`/`wind` products are measured at the same station, so they may fail at the same time and are not a clean shadow.
- The L/T flag ("max/min expected water level height limit exceeded") and R flag (rate-of-change) are triggered exactly by extreme surges, so QC itself is a value-dependent mechanism: real extreme values may be flagged, and in verified data may be replaced or marked as inferred (I). This should be checked per storm before treating flagged points as outages or as truth.
- Because backup data are not exposed as a separate series, a verified record with I=1 around a storm peak may contain backup-sensor or otherwise inferred values; the "missing" peak in preliminary data may be partly reconstructed in verified data. This needs per-event checking (comparing preliminary vs verified downloads).

### Gaps
- No published numeric rate limit found.
- Could not confirm whether CO-OPS publishes the backup-sensor (B1/bubbler) series separately anywhere (e.g., on station pages or by request); the Data API does not.
- Could not verify an explicit CO-OPS licence/terms statement (US federal data are usually public domain, but this was not confirmed on a CO-OPS page).
- How missing 6-min values are represented in API output (empty `v`, omitted rows) is not documented on the response-help page.
- Wind/pressure reanalysis (e.g., ERA5) as a shadow signal was not researched here.

## Q2. Documented tide-gauge failures during storm-surge peaks (Ian, Michael, Katrina, Sandy, Helene, Milton) and proxy truth

### Takeaway
The best-documented real "outage at the extreme" cases are Hurricane Sandy 2012 at Sandy Hook, NJ (gauge failed before peak; NWS estimated peak ~14.0–14.5 ft MLLW; USGS high-water marks nearby), Hurricane Ian 2022 at Naples Pier, FL (station went offline, record marked "Incomplete Data" at 6.18 ft MHHW; dense USGS storm-tide sensor and high-water-mark coverage), and Hurricane Katrina 2005 (most NOS/USGS gauges near landfall failed or were destroyed; peaks known only from high-water-mark surveys). For Michael, Helene and Milton I found no confirmed NOAA gauge failure at the peak; Helene set a Cedar Key record of 9.30 ft MHHW with the gauge reporting.

### Cited Findings
**Hurricane Ian (2022)**
- [VERIFIED] NWS Miami post-tropical cyclone report, "Highest NOAA Tide Gauge Observations": "Naples Pier # MHHW 6.18", with "# Incomplete Data"; Naples Pier marine wind (56/70 mph) also marked incomplete. The report also notes "It is unlikely that the point-based observations provided in this report sampled the peak values for the event." — [NWS MFL Hurricane Ian Summary (PDF)](https://www.weather.gov/media/mfl/news/HurricaneIanSummary.pdf)
- [SNIPPET] NOAA CO-OPS story map: CO-OPS "lost connection with the water level station on Naples Pier during Hurricane Ian"; 8725520 Fort Myers, FL (est. 1965) reached 7.26 ft above MHHW, a new station record surpassing Hurricane Gabrielle (2001). — [NOAA "Extreme Water Levels During Hurricane Ian" story map](https://storymaps.arcgis.com/stories/477c5a7b18e846778d40cab404f8fb7c)
- [SNIPPET; page now returns 404] NOS update: water levels at Naples reached 6.18 ft above high tide before the station went offline; also attributes the 7.26 ft record (previous 3.35 ft, Gabrielle 2001) to "Cape Coral". — [NOS update (404 when fetched)](https://oceanservice.noaa.gov/aa-updates/hurricane-ian-101422.html)
- [SNIPPET, UNCERTAIN] Guy Carpenter commentary: Naples gauge measured 7.1 ft before failing at 1 pm EDT, surge likely higher afterward; conflicts with NOAA's 6.18 ft MHHW (datum not stated). — [Guy Carpenter Ian note](https://guycarp.com/insights/2022/09/Hurricane-Ian-9-29/Hurricane-Ian-9-29.html)
- [SNIPPET] No evidence found that Fort Myers 8725520 failed; one report gives 7.94 ft above MSL (different datum from 7.26 ft MHHW). — [Spectrum News](https://spectrumlocalnews.com/tampa/weather/2022/10/13/updated-report-on-ian)
- [SNIPPET] Proxy truth: USGS deployed "more than 250 water level sensors" along Gulf/Atlantic coasts for Ian — [USGS feature](https://www.usgs.gov/news/featured-story/usgs-determines-extent-hurricane-induced-flooding-which-can-help-communities); USGS teams made "more than 300 high water marks" after Ian — [AOL/USA Today article](https://www.aol.com/high-hurricane-ian-storm-surge-093000109.html); NCEI noted some communities may have seen surge up to 12 ft — [NCEI Sept 2022 report](https://ncei.noaa.gov/access/monitoring/monthly-report/national/202209/supplemental/page-5)
- [Not accessible] NHC TCR AL092022 (Ian) — fetch returned HTTP 403. — [NHC TCR Ian](https://www.nhc.noaa.gov/data/tcr/AL092022_Ian.pdf)

**Hurricane Sandy (2012)**
- [VERIFIED] Forbes, Rhome, Mattocks & Taylor (J. Mar. Sci. Eng. 2014, 2(2), 437–476): "at Sandy Hook, NJ the gauge failed when the surge crested to 2.61 m (8.57 ft)"; "The tide gauge at Sandy Hook failed before the peak water levels were reached." (NOAA station 8531680). A USGS high-water mark of 2.71 m (8.9 ft) above ground level was measured at the US Coast Guard Station, Sandy Hook. — [Forbes et al. 2014, JMSE](https://www.mdpi.com/2077-1312/2/2/437)
- [SNIPPET, UNCERTAIN on exact value] Last recorded value: 13.23 ft MLLW (≈ 4.03 m; 8.01 ft MHHW per the JMSE paper's record table) vs 13.31 ft MLLW (Wikipedia, before pier collapse). NWS Mount Holly estimated peak 14.4 ft MLLW, "probably between 14.0 and 14.5 ft"; gauge went down shortly before 0000 UTC 30 Oct 2012, about an hour before actual high water. — [NWS PHI Sandy report](https://www.weather.gov/media/phi/reports/Sandy_for_Web.pdf); [NWS Monmouth guide](https://www.weather.gov/media/phi/monmou.pdf); [Wikipedia, Effects of Sandy in NJ](https://www.wikipedia.org/wiki/Effects_of_Hurricane_Sandy_in_New_Jersey)
- [SNIPPET] USGS NY Water Science Center archived Sandy storm-tide page (sensor data index). — [USGS NY Sandy index](https://ny.water.usgs.gov/archived_files/sandyindex.html)

**Hurricane Katrina (2005)**
- [SNIPPET] IPET Vol. IV appendices: most gauges "failed prior to the peak", leaving little measured data capturing peak conditions. — [IPET Vol IV appendices](https://biotech.law.lsu.edu/katrina/ipet/FINAL%20Vol%20IV%20The%20Storm%20-%20appendices.pdf)
- [SNIPPET] Fitzpatrick (2007): "all tide gauges failed at the peak of the storm" in the severely impacted regions; 17 USGS gauges in the impact region functioned during tropical-storm-force conditions. — [Fitzpatrick 2007](https://biotech.law.lsu.edu/katrina/reports/Fitzpatrick2007.pdf)
- [SNIPPET] USGS: Katrina "destroyed most of the USGS and NOS gauges" near landfall. — [USGS "Recalling the storm"](https://www.usgs.gov/news/recalling-storm-preparing-future)
- [SNIPPET] CO-OPS 2005 season report: the NOAA Dauphin Island gauge "continued to operate and provide critical real-time storm tide information throughout the hurricane." — [CO-OPS 2005 Hurricane Season](https://tidesandcurrents.noaa.gov/publications/COOPS_NOAA_2005_Hurricane_Season.pdf)
- [SNIPPET] Proxy truth from surveys (Fritz et al.): surge >6 m at Shell Beach, LA; 7–10 m along ~60 km of the Mississippi coast (high-water marks, not gauges). — [Georgia Tech Katrina publication](https://www.katrina.gatech.edu/publications/2008_katrina.pdf)
- [Not readable] CO-OPS "Hurricane Katrina 2005 Preliminary Water Levels Report" (station table) exists but its PDF text could not be extracted. — [CO-OPS Katrina preliminary report](https://www.tidesandcurrents.noaa.gov/publications/HurricaneKatrina2005PreliminaryWaterLevelsReport.pdf)

**Hurricane Michael (2018)**
- [SNIPPET, UNCERTAIN] No confirmed NOAA gauge failure found. Weather Underground: Panama City peaked at 5.31 ft above MHHW (2nd highest; record 5.72 ft, Opal 1995); Apalachicola surge 8.53 ft; "high water mark of 20.6 ft above mean sea level" at a storm-tide sensor on Mexico Beach Pier. — [Weather Underground Cat 6](https://www.wunderground.com/cat6/Hurricane-Michael-Brought-Water-Levels-Over-20-High-Coast)
- [SNIPPET] NOAA navigation response team "investigated a tide gauge" for CO-OPS in Panama City (outcome not stated). — [NOS 2018 annual report, Michael](https://oceanservice.noaa.gov/annualreport/2018/hurricane-michael.html)
- [SNIPPET] USGS OFR 2019-1059 (Byrne 2019): 522 high-water marks recovered/surveyed at 331 sites from Seaside to Cedar Key, FL, plus storm-tide sensor/real-time gauge peaks. — [USGS OFR 2019-1059](https://pubs.usgs.gov/publication/ofr20191059); [PDF](https://pubs.usgs.gov/of/2019/1059/ofr20191059.pdf)
- [Not accessible] NHC TCR AL142018 (Michael) — HTTP 403. — [NHC TCR Michael](https://www.nhc.noaa.gov/data/tcr/AL142018_Michael.pdf)

**Hurricane Helene (2024)**
- [VERIFIED] NWS Tampa Bay post-tropical report, "Highest NOAA Tide Gage Observations" (ft above MHHW): Cedar Key 9.30, East Bay 7.20, Old Port Tampa 6.83, Clearwater Beach 6.67, St. Petersburg 6.31, Port Manatee 6.04, Fort Myers 5.12; no incomplete-data markers on these; "record high water levels were recorded at numerous tidal gauges". Cedar Key NOS also gave lowest pressure 980.2 mb. — [NWS TBW Helene summary (PDF)](https://www.weather.gov/media/tbw/TropicalEventSummary/PSHTBW_2024AL09_Helene_Summary.pdf)
- [SNIPPET] Cedar Key previous record 6.89 ft (Idalia 2023), records back to 1914 — [Local10](https://local10.com/news/local/2024/09/27/helene-rapidly-strengthens-through-landfall-hits-as-strongest-hurricane-on-record-for-floridas-big-bend); Big Bend has few gauges and higher uncertainty — [WUSF 2025](https://www.wusf.org/environment/2025-06-14/storm-surge-frequency-is-rising-but-big-bend-still-a-black-box)

**Hurricane Milton (2024)**
- [SNIPPET] No gauge failure found. Fort Myers gauge rose to 5.26 ft (vs 5.12 ft in Helene) — [AccuWeather](https://www.accuweather.com/en/hurricane/deadly-and-destructive-hurricane-milton-by-the-numbers/1702670); a gauge near Tampa recorded an abrupt ~5 ft drop ("reverse surge") — [ABC News](https://abcnews.go.com/US/wireStory/miltons-reverse-surge-sucked-water-flood-fearing-tampa-114701402). NHC TCR not read. — [NHC TCR Milton](https://www.nhc.noaa.gov/data/tcr/AL142024_Milton.pdf)

### Inferences
- Strongest real-failure test cases with a proxy for the missing peak: (a) Sandy Hook 8531680 in Sandy (gauge record stops ~1 h before high water; NWS estimate + USGS HWMs + nearby surviving gauges such as The Battery as neighbours); (b) Naples 8725110 in Ian (record incomplete; USGS storm-tide sensors and HWMs in Collier County as proxy); (c) Katrina gauges (many failures, but proxy truth is only sparse HWMs, so the peak is poorly constrained).
- Helene and Milton look like "gauge survived" controls: real records exist at the extremes, so synthetic outages can be injected there with known truth.
- Proxy truth from USGS sensors/HWMs is a different instrument at a different location (and HWMs give only a peak, no time series), so the evaluation would need to compare peak magnitude, not full trajectories.

### Gaps
- NHC Tropical Cyclone Reports (Ian, Michael, Milton, Sandy, Katrina) could not be read (403); they are the authoritative listing of which gauges failed and the estimated peaks. Recommend downloading them manually.
- Station-level Katrina failure list (e.g., Bay Waveland, Shell Beach, Grand Isle, Pilots Station) not extracted.
- Whether Michael caused any NOAA gauge outage at Panama City/Apalachicola is unresolved.
- Exact Sandy Hook last value (13.23 vs 13.31 ft MLLW) unresolved.

## Q3. USGS Short-Term Network (STN) / Flood Event Viewer: storm-tide sensors and high-water marks

### Takeaway
The Flood Event Viewer (FEV) is the front end to the USGS STN database of event-specific deployments (storm-tide/water-level sensors, barometric sensors, rapid-deployment gauges, high-water marks, peak summaries); bulk data come from the STN Data Portal as CSV and from STN Web Services (JSON/GeoJSON). Coverage per event is large (Ian: >250 sensors and >300 HWMs; Michael: 522 HWMs at 331 sites). USGS pages blocked automated fetching, so details are from search snippets.

### Cited Findings
- [SNIPPET] FEV is the public front end of the STN database; data viewable/downloadable from FEV are from STN; FEV relies on STN Web Services, which USGS encourages developers to use. — [USGS FEV page](https://www.usgs.gov/mission-areas/water-resources/science/usgs-flood-event-viewer-providing-hurricane-and-flood-response); [FEV app](https://doi-fev.wim.usgs.gov)
- [SNIPPET] STN Flood Event Data Download portal offers sensor, high-water-mark and peak-summary data types, filterable by event and state, CSV output, and a "Get REST URLs" option. — [STN Data Portal](https://stn.wim.usgs.gov/STNDataPortal) (fetch returned 403)
- [SNIPPET] STN Web Services `FilteredHWMs` endpoint takes Event, EventType, EventStatus, States, County, HWMType, HWMQuality, HWMEnvironment, SurveyComplete, StillWater; JSON and `.geojson` responses. — [STN Web Services: FilteredHWMs](https://stn.wim.usgs.gov/STNServices/Documentation/HWM/FilteredHWMs)
- [SNIPPET] SWaTH network: pre-surveyed brackets from Maine to North Carolina where storm-tide sensors can be installed quickly before storms. — [USGS SWaTH](https://www.usgs.gov/special-topic/floods/science/surge-wave-and-tide-hydrodynamics-swath-network)
- [SNIPPET] Event coverage examples: Ian ">250 water level sensors" (USGS feature) — [USGS](https://www.usgs.gov/news/featured-story/usgs-determines-extent-hurricane-induced-flooding-which-can-help-communities); Michael 522 HWMs from 331 sites — [USGS OFR 2019-1059](https://pubs.usgs.gov/publication/ofr20191059).

### Inferences
- STN storm-tide sensors are deployed only for named events, so they give short (days-long) high-rate series around the peak, which is good for proxy truth at the peak but useless as a long training context.
- HWMs carry quality grades (HWMQuality filter) that can be used to weight proxy-truth uncertainty.

### Gaps
- Sensor sampling interval (often stated as 30 s for storm-tide sensors) not verified.
- Licence/public-domain status, data approval status, and earliest event covered in STN not verified.
- Instruments/sensor-file endpoints in STN Web Services not found.

## Q4. GESLA-3 / GESLA-4 and UHSLC: coverage, resolution, size, licence, gap flagging

### Takeaway
GESLA is now at version 4.1 (July 2026; 7.94 GB zipped / 69 GB unzipped), after GESLA-4.0 (July 2025; 6,474 records, 127,623 station-years) and GESLA-3 (Nov 2021; ~5,119 records, 91,021 years; 6.15 GB / 38.72 GB). Files hold hourly or higher-frequency sea level with per-value QC flags (0–5) and a use flag; missing values are -99.9999 with QC flag 5. It is free for research; some providers restrict consultancy use. UHSLC provides Fast Delivery (basic QC, 1–2 months latency) and Research Quality hourly/daily data with _FillValue -32767.

### Cited Findings
- [VERIFIED] GESLA home: current release GESLA-4 (Version 4.0) with 6,474 records totalling 127,623 years of data, from over 40 providers; aims at records "hourly or more frequent"; GESLA is an official GLOSS dataset. — [GESLA website](https://gesla787883612.wordpress.com/)
- [VERIFIED] Downloads: direct links (zip + metadata CSV + KML, hosted on iCloud), no registration mentioned. Version 4.1 (July 2026) 7.94 GB zip / 69 GB unzipped, also downloadable "via an API" on a UHSLC ERDDAP server; Version 4.0 (July 2025) 6.8 GB / 50.7 GB; Version 3.0 (Nov 2021) 6.15 GB / 38.72 GB. Python and MATLAB reading scripts on GitHub. — [GESLA Downloads](https://gesla787883612.wordpress.com/downloads/)
- [UNCERTAIN] Home page calls 4.0 current while the Downloads page lists 4.1 (July 2026); record counts for 4.1 not found. — [GESLA website](https://gesla787883612.wordpress.com/); [GESLA Downloads](https://gesla787883612.wordpress.com/downloads/)
- [VERIFIED] Format: 41 header lines (site, code, country, contributor, lat/lon, start/end, number of years, time zone hours, datum, instrument, precision, null value, gauge type, overall record quality); columns date, time, observed sea level (m), QC flag, use flag. QC flags: 0 no QC, 1 correct, 2 interpolated, 3 doubtful, 4 isolated spike or wrong value, 5 missing. Use flag 1 for QC 0/1/2, 0 for QC 3/4/5. Null value -99.9999 with QC 5. — [GESLA Format](https://gesla787883612.wordpress.com/format/)
- [VERIFIED] Licence: "The entire GESLA-3 dataset can be freely used for research"; consultancy is restricted for CMEMS, UZ and CV records (must contact owners); data fall under several licences, "some of which are non-commercial, by-attribution, or a combination"; redistribution not addressed. — [GESLA License](https://gesla787883612.wordpress.com/license/)
- [SNIPPET] GESLA-3 paper: Haigh et al. 2023, "GESLA Version 3: A major update to the global higher-frequency sea-level dataset", Geoscience Data Journal 10(3):293–314, doi:10.1002/gdj3.174; 91,021 years from 5,119 records (preprint); an EGU22 presentation gives 5,199 records (coastal 4,159, river 768, lake 192). — [Ifremer Archimer](https://archimer.ifremer.fr/doc/00838/94994); [EGU22 presentation](https://presentations.copernicus.org/EGU22/EGU22-9778_presentation-h594860.pdf)
- [SNIPPET] UHSLC: Fast Delivery released within 1–2 months with basic QC for level shifts and outliers; Research Quality replaces FD as available. — [UHSLC data info](https://uhslc.soest.hawaii.edu/datainfo/) (page content not rendered on fetch)
- [SNIPPET] UHSLC daily FD netCDF files are hybrids (RQ up to `last_rq_date`, FD after); sea_level `_FillValue` -32767. — [UHSLC OPeNDAP d022](https://uhslc.soest.hawaii.edu/opendap/fast/daily/d022.nc.das); [d023 info](https://uhslc.soest.hawaii.edu/opendap/fast/daily/d023.nc.info)
- [SNIPPET] UHSLC hourly FD on ERDDAP (sea level in mm). — [EMODnet Physics ERDDAP](https://erddap.emodnet-physics.eu/erddap/tabledap/UHSLC_global_hourly_fast.html); [PacIOOS ERDDAP metadata](https://pae-paha.pacioos.hawaii.edu/erddap/metadata/fgdc/xml/uhslc_global_hourly_fast_fgdc.xml)

### Inferences
- GESLA gives globally diverse long records for synthetic-outage experiments; its per-value QC flags let one separate provider-flagged "doubtful/spike" values (QC 3/4), which may include genuine storm peaks, from true missing values (QC 5).
- For US stations, GESLA largely duplicates CO-OPS; for non-US real-outage cases (e.g., Canadian Atlantic stations used by McVittie & Murphy), GESLA or national agencies are needed.

### Gaps
- UHSLC station counts, licence/citation terms not verified.
- Whether GESLA QC flags storm-surge peaks as doubtful (QC 3) systematically is unknown.
- GESLA-4.1 record counts not found.

## Q5. McVittie & Murphy (arXiv 2506.15970): which surge dataset with missing maxima?

### Takeaway
The paper uses public hourly water levels from the Canadian tides site (tides.gc.ca) at three Atlantic Canada stations (Saint John 1941–2023, Yarmouth 1965–2023, Port-aux-Basques 1959–2023), de-tides them to a surge series, and models annual block maxima under missingness (~11–12% missing within affected years; Little's test rejects MCAR). It motivates value-dependent loss (power loss/flooding of instruments) but does not test that gaps coincide with surges.

### Cited Findings
- [VERIFIED] Title "Estimating Extreme Wave Surges in the Presence of Missing Data", James H. McVittie and Orla A. Murphy; arXiv v1 19 June 2025; stat.ME (cross-list stat.AP); arXiv lists no journal reference; licence CC BY-NC-ND 4.0. Abstract: "the observed block maxima may not correspond to the true block maxima", biasing GEV estimates. — [arXiv 2506.15970](https://arxiv.org/abs/2506.15970)
- [VERIFIED] Data: hourly water levels from https://www.tides.gc.ca/ ("Hourly water levels are measured at several locations along the Eastern coast of Canada"); surge = observed minus fitted tidal component. Stations: Saint John (#65) 1941–2023 (83 y), Yarmouth (#365) 1965–2023 (59 y), Port-aux-Basques (#665) 1959–2023 (64 y). Years with missing data: 60, 45, 56; mean proportion missing in those years 12.11%, 12.02%, 10.67%. Little's test: "no evidence that the missing data mechanisms were MCAR". Motivation: "The loss of power and flooding of the measurement apparati can result in gaps in the observed data series." — [arXiv 2506.15970 HTML](https://arxiv.org/html/2506.15970v1)

### Inferences
- The dataset is Canadian Hydrographic Service (Fisheries and Oceans Canada) data served via tides.gc.ca; the agency is not named in the paper.
- This is a direct precedent for "missing maxima" in surge extremes, but its evidence of value dependence is indirect (non-MCAR test only).

### Gaps
- Environmetrics publication (as stated in the brief) not confirmed: the arXiv page shows no journal reference.
- The paper does not report whether specific gaps coincide with known storms.

## Q6. Other candidate domains with real outages at extremes (CGM, traffic loops, grid during extreme events)

### Takeaway
Traffic (Seattle loop data via Sunesh et al.) is the most accessible candidate with real blackouts and an explicit MNAR framing, but the authors themselves say there is no ground truth for the missingness mechanism. OhioT1DM CGM data need an institutional request (and possibly a DUA), and evidence of value-dependent CGM dropout was not found. ERCOT Winter Storm Uri is a censoring case (served load below true demand because of load shedding), not sensor missingness.

### Cited Findings
**Traffic loop detectors**
- [VERIFIED] Sunesh, Ma, Nilol (NYU), "Modeling Information Blackouts in Missing Not-At-Random Time Series Data", arXiv 2601.01480 (v1 4 Jan 2026; v3 1 Sep 2026): MNAR latent state-space model (EKF + RTS smoothing, approximate EM); on Seattle blackout windows pooled imputation RMSE 4.177 vs 4.264 mph (MNAR vs MAR); second of 10 models vs 9 neural baselines; 6.34% lower 30-min forecast RMSE under simulated state-dependent dropout. — [arXiv 2601.01480](https://arxiv.org/abs/2601.01480)
- [VERIFIED] Data: "Seattle Inductive Loop Detector dataset (2015)" (Z. Cui GitHub), 147 detectors, 5-minute speeds, "roughly 5% missing readings"; blackouts = "contiguous intervals of missing readings lasting from minutes to hours"; 300 windows from a 441-window pool. Predicted latent state raises next-step missingness ROC-AUC from 0.685 to 0.784, but "does not prove that every real blackout is MNAR" and "Seattle provides real blackouts but no ground-truth causal missingness mechanism." — [arXiv 2601.01480 HTML](https://arxiv.org/html/2601.01480)
- [VERIFIED] Seattle Loop Data repo: inductive loop detectors on I-5, I-405, I-90, SR-520; 5-minute interval; files `speed_matrix_2015` (pickle), adjacency and reachability matrices, milepost list; volume/occupancy matrices added Jan 2021; Google Drive download; "This dataset should only be used for research"; no missing-data handling described. — [Seattle-Loop-Data GitHub](https://github.com/zhiyongc/Seattle-Loop-Data)

**Continuous glucose monitors**
- [VERIFIED] OhioT1DM: 12 people with T1D on pumps + CGM, 8 weeks each, CGM every 5 minutes, plus finger-sticks, insulin, self-reported meals/exercise/sleep/work/stress/illness, fitness-band data. Access: email razvan.bunescu@charlotte.edu from an institutional account, subject "OhioT1DM Request", with researcher and institution details; encrypted archive + password; "allow one week for processing". — [OhioT1DM dataset page (Charlotte)](https://webpages.charlotte.edu/rbunescu/data/ohiot1dm/OhioT1DM-dataset.html)
- [SNIPPET, conflicts with above] Another Charlotte page says the Ohio University server hosting the data was taken down in May 2024 for security reasons, and a signed DUA must be emailed to an Ohio University technology coordinator. — [Bunescu OhioT1DM page](https://webpages.charlotte.edu/rbunescu/ohiot1dm.html)
- [SNIPPET] A DUA is required to keep use research-only; data de-identified under HIPAA Safe Harbor. — [PMC article](https://pmc.ncbi.nlm.nih.gov/articles/PMC7881904)

**Electricity grid, ERCOT Winter Storm Uri (Feb 2021)**
- [VERIFIED] EIA: "When power outages occur, customers may want to consume more electricity but are unable to, resulting in lower actual demand"; Feb 2021 actual demand was below forecast; peak actual demand 69,215 MWh in Feb 2021 (charts from EIA Hourly Electric Grid Monitor). — [EIA Today in Energy 51278](https://www.eia.gov/todayinenergy/detail.php?id=51278)
- [SNIPPET] ERCOT lost almost half its generation capacity, leading to ~20 GW of load shed. — [S&P Global](https://www.spglobal.com/commodity-insights/en/news-research/latest-news/electric-power/022421-ercot-lost-almost-half-of-generation-capacity-in-storm-causing-20-gw-load-shed)
- [SNIPPET] ERCOT normally keeps generator outage data confidential for 60 days; its March 2021 public release was unusual. — [Power Magazine](https://www.powermag.com/ercot-lists-generators-forced-offline-during-texas-extreme-cold-event)

### Inferences
- Traffic: congestion-linked loop failures would be the cleanest analogue, but Sunesh et al. give only indirect evidence (ROC-AUC 0.784); real blackouts have no held-out truth, so synthetic masking is still needed for scoring.
- Grid/Uri: the recorded load series is right-censored by load shedding (observed = served, not demand), so it tests "under-prediction because the recorded value is capped" rather than "missing because extreme". It can still serve as a value-dependent observation case, with weather (temperature) as a shadow signal.
- CGM: plausible value-dependent mechanisms exist (sensor range limits, compression lows), but I found no source here to confirm them for OhioT1DM.

### Gaps
- No source found quantifying whether Seattle loop outages cluster in congestion.
- No source found on CGM dropout depending on glucose level, or CGM reporting range limits, in OhioT1DM.
- ERCOT hourly load archive URL/format and telemetry gaps during Uri not verified; the 70.5-hour load-shed duration seen in one snippet could not be traced to a primary source.
