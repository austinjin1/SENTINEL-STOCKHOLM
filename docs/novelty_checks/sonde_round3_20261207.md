# Novelty check: SENTINEL-Sonde round 3 (M1-H3). Hourly, weather-driven, multi-site water-quality forecasting from diel signatures

**Date:** 2026-12-07.
**Form:** rule FIC.5 of `docs/plans/round3/LEAD_RULINGS_ROUND3_20261207_part2.md`.
**Written by:** the M1 workstream (AI-assisted). The searching and page reading were done by one helper agent in this
session, under ruling A6 (only opened sources support a conclusion).
**Written before any validation number exists** on any M1-H3 cell or arm (`docs/preregistration/sonde_round3_amendment.md`
§0).
**Used by:** `docs/preregistration/sonde_round3_route.md`, which fixes one route per labelled cell at the stamp (FIC.1,
FIC.2).

Tags:
- **[F]** the page (abstract or full text) was opened and read this session;
- **[S]** title or search snippet only;
- **[U]** could not be opened or verified.

Only [F] items support a verdict.

## 1. The task under test (three cells, judged separately)

| Item | Definition |
|---|---|
| Forecast | Probabilistic forecasts (19 quantiles, CRPS) of **hourly** in-situ values of (1) dissolved oxygen, (2) water temperature, (3) specific conductance |
| Leads | **+6, +12, +24, +48, +72 h** from 00:00 local time |
| Sites | **Many monitoring stations, including stations unseen in training** (spatial hold-out of 644 locked USGS new sites) |
| Drivers | **NWP forecasts (GEFSv12)** as known-future inputs, together with **each station's own diel signatures**: the observed diel cycles of DO, temperature and conductance over the last 14 days |
| Comparison | Persistence-type references, a tuned GBM given the same inputs, and published designs; median per-site CRPS skill with a cluster bootstrap |

**"Same task under comparable evaluation"** here means:
- the same target resolution (hourly or sub-daily);
- lead-time forecasting driven by weather *forecasts* (not simulation or nowcasting with observed drivers);
- multi-site, including a test at unseen sites;
- probabilistic or at least lead-time skill evaluation.

## 2. How the search was done

**Phase 2 (this file):**
- One engine: the session's WebSearch tool, standard mode. All 23 queries ran on 2026-12-07; the shared search budget
  had refilled.
- Each query returned 10 links: 230 screened, about 60 unique.
- OpenAlex, Crossref, arXiv and Semantic Scholar keyword APIs were **not** used.

Queries (verbatim):

| # | Query |
|---|---|
| 1 | "hourly dissolved oxygen forecasting" weather forecast multiple stations |
| 2 | "sub-daily dissolved oxygen" forecast deep learning numerical weather prediction |
| 3 | "diel dissolved oxygen" forecasting machine learning rivers |
| 4 | "hourly stream temperature" forecast "weather forecast" OR NWP |
| 5 | "river water temperature" hourly forecast GEFS OR ECMWF OR GFS LSTM |
| 6 | "specific conductance" forecast hourly machine learning road salt OR chloride |
| 7 | "electrical conductivity" river forecasting weather forecast deep learning multi-site |
| 8 | "high-frequency water quality" forecasting "weather forecasts" LSTM |
| 9 | "continuous water quality" USGS forecasting deep learning multiple sites |
| 10 | hypoxia hourly forecast river machine learning weather forecast |
| 11 | "water quality" forecasting foundation model covariates (Chronos OR TimesFM) |
| 12 | "diel cycle" OR "diel amplitude" dissolved oxygen predictor forecasting model stream metabolism neural network |
| 13 | hindcast forecast LSTM "water temperature" OR "dissolved oxygen" "encoder-decoder" numerical weather prediction forecasts rivers |
| 14 | "stream temperature" OR "water temperature" forecast hourly "National Water Model" OR HRRR machine learning rivers lead time |
| 15 | "dissolved oxygen" forecast ungauged OR unmonitored OR unseen sites deep learning hourly rivers spatial transfer |
| 16 | "multi-timescale" OR "multi-frequency" LSTM "water quality" OR "water temperature" OR "dissolved oxygen" hourly daily |
| 17 | NEON ecological forecasting challenge streams rivers water temperature dissolved oxygen forecasts synthesis NOAA GEFS |
| 18 | "hourly water temperature" river forecasting LSTM multi-step lead time sites |
| 19 | "state handoff" OR "hand-off" OR "hindcast-forecast" LSTM "water quality" OR "stream temperature" OR "dissolved oxygen" |
| 20 | Chronos OR TimesFM OR "time series foundation model" "dissolved oxygen" OR "water temperature" OR "conductivity" forecasting sensor |
| 21 | "specific conductance" OR "electrical conductivity" "15-minute" OR hourly forecast LSTM river sensor uncertainty multi-step |
| 22 | LSTM forecast dissolved oxygen "diel range" OR "daily amplitude" OR "diel variation" input features high-frequency sensor river |
| 23 | "sub-daily" OR "hourly" "water quality" forecast "unseen" OR "ungauged" OR "spatial cross-validation" stations deep learning weather forecasts 2025 OR 2026 |

**Opened and read [F]:**
- Jian et al. (EGU26-16124); Gachloo et al. 2024; Cerqueira et al. 2024 (full text); Olsson et al. 2025 (full text);
  Padrón et al. 2025 (HESS page); Corona et al. (EGU26-15643); Karahan et al. 2026;
- Smith et al. 2024 and Fanelli et al. 2025 (usgs.gov pages); LakeFM (abstract and HTML); Shi et al. 2025; Zou et al.
  2020 (AGRIS record);
- the CIROH "NEXT" project page; arXiv 2606.02791.

**Opened, but no abstract on the record [U]:** Wade et al. 2024; Diamond et al. 2021; Yu et al. 2024.

**Failed:** pubs.usgs.gov (403, twice; usgs.gov copies used instead); ciroh.ua.edu/?p=1036 (404).

**Phase 1** (same session, earlier the same day; its search budget ran out after 4 queries, then direct fetches).
Items reused here, all [F]:
- Zwart et al. 2023 (*JAWRA* and *Front. Water*); Sadler et al. 2024; Karbasi et al. 2024; Liu et al. 2025;
  Kemper et al. 2025;
- Nearing et al. 2024; Gauch et al. 2021 and 2025; Konold et al. 2026;
- MF-LSTM (Acuña Espinoza et al. 2025) and MF²LSTM (EGUsphere-2026-4885);
- the TIME benchmark; HydroFM.

**Code opened by M1 itself** (2026-12-07):
- NeuralHydrology 1.13.0 `HandoffForecastLSTM`;
- Hy2DL `MF2LSTM` (`eduardoAcunaEspinoza/Hy2DL` at `d328bcb9…`).

sha256 for both are in the amendment §14.1.

## 3. Closest prior art, and why it is not the same task

### 3.1 Dissolved oxygen

| Prior art | What it does | Why it is not the same task |
|---|---|---|
| **Cerqueira et al. 2024**, "Forecasting ocean hypoxia in salmonid fish farms", *Front. Aquac.* 3, https://doi.org/10.3389/faquc.2024.1365123 [F] | Hourly-median DO; direct 1–24 h forecasts. LightGBM, turned into a hypoxia probability through a Normal CDF. 14 farms / 112 cages. Wind, air temperature and radiation were tried and dropped; the final model uses oxygen only. Temporal hold-out; event recall 60–85 %. | Marine net-pens, not rivers. No NWP in the final model. ≤ 24 h. **No unseen-site test.** No CRPS. Data private; code not stated. |
| Jian, Xu & Qin, EGU26-16124 (EGU 2026 abstract) [F] | Hourly estuarine DO, 48 h ahead; TimeMixer encoder–decoder vs LSTM | One estuary; point forecasts; meteorology not stated to be forecasts; no unseen-site test; abstract only (not peer-reviewed) |
| Gachloo et al. 2024, *Water* 16:1998, https://doi.org/10.3390/w16141998 [F] | Neuse estuary DO up to 2 weeks; RNN best | Drivers are **observed** future meteorology and discharge (perfect forecast); resolution not stated; station-specific models |
| Olsson et al. 2025, *Ecol. Appl.* 35:e70004, https://doi.org/10.1002/eap.70004 [F] | NEON Forecasting Challenge synthesis: **daily** mean DO and temperature at 7 lakes, 1–30 days, CRPS; a 31-member GEFS forecast was supplied to teams | Daily, lakes, no unseen-site test |
| LakeFM (Neog et al., KDD 2026), arXiv 2606.11268 [F] | Lake foundation model; 17 variables incl. DO; irregular low-frequency data; 14-day horizon; zero-shot on 6 unseen lakes with **observed** drivers | Not sub-daily; no NWP; lakes |
| Sadler et al. 2024, *Hydrol. Process.* 38:e15270, https://doi.org/10.1002/hyp.15270 [F] | Process-guided multi-task daily DO min/mean/max, Delaware River Basin | Estimation, not lead-time forecasting; daily |

### 3.2 Water temperature

| Prior art | What it does | Why it is not the same task |
|---|---|---|
| **Padrón, Zappa, Bernhard & Bogner 2025**, "Extended-range forecasting of stream water temperature with deep-learning models", *HESS* 29:1685–1702, https://doi.org/10.5194/hess-29-1685-2025 [F] | **Daily-maximum** water temperature at **54 Swiss stations**, driven by the **ECMWF extended-range ensemble** (51 members, downscaled and bias-corrected), leads **1–32 days**. TFT, LSTM encoder–decoder and NHITS vs ARX, RF and MLP. **CRPS**: TFT 0.70 °C on average (0.38 at day 1 to 0.90 at day 32); **new stations** 0.83 °C, **ungauged** 1.29 °C. Run operationally. Scripts: https://doi.org/10.3929/ethz-b-000718530 (DOI read on the opened HESS page; the code record itself not yet opened). | **The closest prior art, and its evaluation design is comparable**: multi-site, NWP ensemble, CRPS, new and ungauged stations. It differs in **target resolution (daily maximum, not hourly)**, **leads (days 1–32, not +6–72 h)** and **inputs (no sub-daily or diel signatures)**. See §4 for the consequence. |
| Zwart et al. 2023, *Front. Water* 5:1184992, https://doi.org/10.3389/frwa.2023.1184992 [F] | Daily-max temperature, 70 Delaware River Basin segments, GEFSv12, 0–7 days, LSTM / RGCN ± ensemble Kalman filter, ungaged segments; day-ahead CRPS 0.83 °C gaged, 2.02 °C ungaged. Data: USGS release https://doi.org/10.5066/P9NVEA4V | Daily; one basin; no hourly target, no diel inputs |
| Zwart et al. 2023, *JAWRA* 59(2):317, https://doi.org/10.1111/1752-1688.13093 [F] | Process-guided LSTM + data assimilation, 7-day daily-max temperature | Daily |
| Corona et al., EGU26-15643 (abstract) [F] | Message-passing LSTM, daily temperature at ungaged reaches | Daily; no NWP named; abstract only |
| CIROH "NEXT" project page (Colorado School of Mines) [F] | River temperature forecasts from National Weather Service forecasts (example given: 1–10 days); NextGen-compatible | Resolution not stated; **no publication or code yet**. Recorded as **ongoing work and a scooping risk** (§5). |
| Wade et al. 2024, *Environ. Model. Softw.* 171:105866 [U] | Hourly water temperature inside the National Water Model framework; a snippet suggests retrospective forcings [S] | Not verifiable from the opened record; supports nothing (A6) |

### 3.3 Specific conductance

| Prior art | What it does | Why it is not the same task |
|---|---|---|
| **Karahan, Vandenbruwaene & Verwaeren 2026**, "Uncertainty-Aware Forecasting for Salinisation Monitoring in a River System", Proc. 16th HIC (IAHR), https://doi.org/10.64697/iahr.proc.hic2026.177 [F] | EC at 15-min resolution, one-step and **4-h** multi-step forecasts; LSTM with quantile regression and MC dropout; **2 sites** | 2 sites; ≤ 4 h; no NWP stated; no unseen-site test; code not stated |
| Smith et al. 2024, *ES&T*, https://doi.org/10.1021/acs.est.4c05004 [F] | Daily SC estimation at unmonitored Delaware River Basin reaches; random forest KGE 0.67 vs RGCN 0.64 | Estimation, not forecasting; daily |
| Fanelli et al. 2025, *Environ. Monit. Assess.*, https://doi.org/10.1007/s10661-025-14485-6 [F] | Hourly chloride estimated from SC at 82 sites, 2020–2022 | Retrospective estimation, not forecasting |
| Karbasi et al. 2024, *Sci. Rep.*, https://doi.org/10.1038/s41598-024-65837-0 [F] | Daily EC, 2 rivers, up to 10 days, lagged inputs only | Daily; no NWP; 2 sites |

### 3.4 Diel signatures used as predictors in forecasting

**None found.**
- Cerqueira 2024 [F]: its 24 hourly lags carry the diel cycle implicitly; no explicit diel features.
- Sadler 2024 [F]: predicts metabolism and gas exchange as daily *outputs*, not as forecast inputs.
- Padrón 2025 [F]: observed water and air temperature dominate its skill.
- Diamond et al. 2021, *Ecol. Indic.* 131:108233: the diel DO range as a metabolism proxy [S]; record without abstract
  [U]; supports nothing.

### 3.5 Hindcast→forecast and multi-frequency designs for water quality

- **Correction to the phase-1 sweep**, which reported "none found" for hand-off designs in water quality. An
  encoder–decoder (hindcast→forecast) water-quality model driven by NWP **does exist at daily resolution**: Padrón
  2025 (an LSTM encoder–decoder; TFT with NWP as known-future inputs) [F].
- No Nearing-style learned state-transfer network for water quality was found.
- **Hourly + daily in one water-quality model: none found.**
  - Shi et al. 2025, *Processes* 13:1726 [F]: 4-hourly vs daily data in separate models, one lake site, not lead-time
    forecasting.
  - Zou et al. 2020, *Environ. Sci. Pollut. Res.* 27:16853 [F, AGRIS record]: a multi-time-scale BiLSTM whose
    resolutions the record does not state.
  - MF-LSTM (Acuña Espinoza et al. 2025, *HESS* 29:1749, https://doi.org/10.5194/hess-29-1749-2025) and MF²LSTM
    (EGUsphere-2026-4885) [F] are streamflow models.

## 4. Verdict per cell

| Cell | Verdict | Consequence for the route (route file §1) |
|---|---|---|
| **Hourly DO** | **No published method for the exact task found.** The nearest (Cerqueira 2024) is marine, ≤ 24 h, without NWP or an unseen-site test, and its code is not public. | First-in-class route available |
| **Hourly SC** | **No published method for the exact task found.** The nearest (Karahan 2026) covers 2 sites, ≤ 4 h, without NWP or an unseen-site test. | First-in-class route available |
| **Hourly water temperature** | **No published method for the exact hourly, +6–72 h task found. But a published daily analogue under comparable evaluation exists, with public code: Padrón et al. 2025.** Novelty here rests only on the hourly target, the diel-signature inputs, the short leads and the US network with GEFS. | Under FIC.2 (a task is never redefined to escape a strong baseline), the conservative route is **SOTA**, with Padrón 2025's TFT and LSTM encoder–decoder as **mandatory published comparators**, re-run on our split. The route file decides this. |
| Diel signatures as forecast predictors | None found | Supports the signature claim for all three cells (route file §2) |
| Hand-off / multi-frequency for water quality | A daily encoder–decoder exists (Padrón 2025); no hourly + daily water-quality model found | SONDE-HX's novelty is the hourly decoder, multi-resolution hindcast, diel signatures and multi-variable coupling, **not** "the first hindcast→forecast model for water quality" |

## 5. Limits

- **One search engine.** Its result summaries are machine-generated and can mislabel. One hit ("BloomNet", hourly
  algal-bloom forecasts up to 72 h) pointed to arXiv 2606.02791, which is an unrelated streamflow paper, so "BloomNet"
  is [U].
- **Databases not searched:** Scopus, Web of Science, Google Scholar and CNKI. The Chinese-language DO forecasting
  literature is large.
- **Source quality:** EGU abstracts are not peer-reviewed, and late-2026 preprints may not be indexed yet.
- **What "none found" means:** not found by these 23 queries plus the phase-1 citation screening. It is not proof of
  absence.
- **Scooping risk:** the CIROH "NEXT" project (river temperature from NWS forecasts) is ongoing work. If it publishes
  an hourly multi-site forecaster before the M1-H3 look, FIC.2 still fixes our route at the stamp. The claim's
  write-up must cite it.
- **Before any claim is written,** the search is re-run in a bibliographic database (Scopus or Google Scholar) and any
  new item is reported. This cannot change the route (FIC.2), but it can change the claim's wording.

## 6. Exact URLs opened (from the helper's own fetch calls; nothing else counts as opened)

| Item | URL(s) opened | Notes |
|---|---|---|
| Jian et al., EGU26-16124 | https://meetingorganizer.copernicus.org/EGU26/EGU26-16124.html | |
| Corona et al., EGU26-15643 | https://meetingorganizer.copernicus.org/EGU26/EGU26-15643.html | |
| CIROH "NEXT" project | https://ciroh.ua.edu/?p=3891 | https://ciroh.ua.edu/?p=1036 returned 404 |
| LakeFM | https://arxiv.org/abs/2606.11268 ; https://arxiv.org/html/2606.11268v1 | |
| Padrón et al. 2025 | https://hess.copernicus.org/articles/29/1685/2025/ | **The code record doi:10.3929/ethz-b-000718530 was NOT opened.** Its DOI was read in the paper's code-availability text. |
| Cerqueira et al. 2024 | https://www.frontiersin.org/articles/10.3389/faquc.2024.1365123/full | |
| Gachloo et al. 2024 | https://par.nsf.gov/biblio/10558390 | NSF PAGES record; DOI 10.3390/w16141998 read there; MDPI page not opened |
| Olsson et al. 2025 | https://pmc.ncbi.nlm.nih.gov/articles/PMC11816007/ ; https://api.crossref.org/works/10.1002/eap.70004 | |
| Karahan et al. 2026 | http://www.iahr.org/library/infor?pid=40700 | Redirected from https://www.iahr.org/library/info?pid=40700 |
| Smith et al. 2024 | https://www.usgs.gov/publications/predictive-understanding-stream-salinization-a-developed-watershed-using-machine | pubs.usgs.gov returned 403 |
| Fanelli et al. 2025 | https://www.usgs.gov/publications/regional-high-frequency-monitoring-revealed-chloride-concentrations-exceedance | pubs.usgs.gov returned 403 |
| Shi et al. 2025 | https://www.mdpi.com/2227-9717/13/6/1726 | |
| Zou et al. 2020 | https://agris.fao.org/search/en/records/65de9df76eef00c2cea0b269 | Record only |
| Zwart et al. 2023, *Front. Water* | https://www.frontiersin.org/articles/10.3389/frwa.2023.1184992/full ; https://api.crossref.org/works/10.3389/frwa.2023.1184992 | DOI 10.3389/frwa.2023.1184992 |
| Sadler et al. 2024, *Hydrol. Process.* | https://api.crossref.org/works/10.1002/hyp.15270 | DOI 10.1002/hyp.15270. Data/code release doi:10.5066/P13T6EYN seen in its references, not opened. |
| MF-LSTM (Acuña Espinoza et al. 2025) | https://hess.copernicus.org/articles/29/1749/2025/ | |
| MF²LSTM | https://egusphere.copernicus.org/preprints/2026/egusphere-2026-4885/ | |
| arXiv 2606.02791 ("BloomNet" mislabel) | https://arxiv.org/abs/2606.02791 | Unrelated streamflow paper |
| Records without abstract ([U]) | https://par.nsf.gov/biblio/10554087 ; https://par.nsf.gov/biblio/10357636 ; https://par.nsf.gov/biblio/10584670 | Content unverified; support nothing |
