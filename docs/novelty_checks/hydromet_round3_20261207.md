# Novelty check: SENTINEL-Hydro (M6) round 3, δ-A2S-T zero-shot England transfer

**Date:** 2026-12-07. **Written by** the M6 workstream agent (AI-assisted).

**Form:** lead rulings part 2, FIC.5 (`docs/plans/round3/LEAD_RULINGS_ROUND3_20261207_part2.md`, sha256 `33054bba…6545`). This file lists the queries, the databases and the date; the closest prior art, with links; and why that prior art is not the same task under comparable evaluation.

**Tags (rule A6):**

| Tag | Meaning | Usable to support a route |
|---|---|---|
| **[F]** | Opened by me on 2026-12-07 | Yes |
| **[H]** | Opened on 2026-12-07 by the M6 literature helper, not re-opened by me | No; it supports nothing on its own |
| **[UNVERIFIED]** | Seen only in a search result, or the page refused access | No |

## 1. What is being checked

**The task.** Estimate **daily** river water temperature at **unmonitored reaches in England** with models fitted **only on US data**: zero-shot, cross-country transfer.
- Inputs are weather forcings, catchment attributes and the calendar only.
- The forcing product changes between training and test: gridMET in the US, ERA5-Land in England.
- Scored cells: daily mean temperature, as median per-station KGE and as a group-balanced estimand, and RMSE of daily mean and 7-DADMax inside forcing-defined heat-wave windows (round-3 amendment `hydromet_round3_amendment.md` §3).

**The candidate, C1 δ-A2S-T.** A differentiable air2stream (Toffolon & Piccolroaz 2015 form, as implemented in M6's frozen code).
- Its **thermal-inertia parameters** (a1–a3, a5, a6, and a4 for flow-modulated inertia) are **learned end to end from catchment attributes** across all US training reaches, by one neural network.
- There is **no per-site calibration**.
- Its only weather driver is air temperature, optionally with a discharge estimate made from forcings.

**Two claims are checked:**
- **(A) Task:** no published method evaluates zero-shot, cross-country transfer of daily river water temperature to England, or from one country to another.
- **(B) Signature and method:** no published method learns air2stream's thermal-inertia parameters end to end from catchment attributes across many sites, or uses such learned thermal inertia for prediction at unmonitored reaches.

## 2. Queries, databases, date

**My queries** (all 2026-12-07; WebSearch tool; general web index, US):
1. `differentiable air2stream neural network parameter learning catchment attributes stream temperature`
2. `stream water temperature model trained in United States transferred to Europe zero-shot ungauged`
3. `air2stream parameters regionalization ungauged rivers machine learning`
4. `daily river water temperature model England unmonitored sites machine learning`
5. `hybrid differentiable river temperature model thermal inertia learned parameters prediction in ungauged regions`

**Pages I then opened directly** (WebFetch):
- arXiv: 2511.13469 and 2503.09947;
- USGS Publications Warehouse, record 70251923;
- Copernicus Meeting Organizer, EGU26-13760;
- Copernicus HESS, 27:2357;
- MDPI *Water*, 18:2757;
- INRS institutional repository, espace 16441 (PDF pp. 1–3);
- gov.uk, the EA report SC220018/R1 (PDF pp. 1–6);
- Copernicus CDS, ERA5-Land time series.

**Not accessible to me:**
- Wiley/AGU (doi:10.1029/2024WR039053, HTTP 403);
- the NOAA Institutional Repository (record 63584, HTTP 403).

**The helper's sweep**, the same day, ran at least three differently worded searches for each of:
- (a) a diel observation operator;
- (b) differentiable air2stream parameter learning;
- (c) multi-forcing training for stream temperature;
- (d) a differentiable Streeter–Phelps model.

Its query strings were not recorded, and its verdicts are tagged [H]: "(b): none found; zero-shot US-to-Europe stream-temperature transfer: none found".

**Not searched:** Web of Science, Scopus, Google Scholar (no access), and non-English literature. The verdict is therefore "none found, as of 2026-12-07, in the sources searched", which is what §15.1 requires and no more.

## 3. Closest prior art, and why it is not the same task under comparable evaluation

| # | Work | What it does | Why it is not this task or method |
|---|---|---|---|
| 1 | **Rahmani, Appling, Feng, Lawson, Shen (2023)**, "Identifying structural priors in a hybrid differentiable model for stream water temperature modeling", *WRR* 59(12), doi:10.1029/2023WR034420. https://pubs.usgs.gov/publication/70251923 **[F]** | A differentiable SNTEMP/PRMS-type model. Neural networks freely estimate water-source fractions (groundwater, subsurface, surface). 415 US basin outlets. It compares structural priors | The network estimates source fractions inside a PRMS-based core that needs PRMS fluxes (US-only). The record mentions **no transfer to unmonitored basins or to another region**. It is not air2stream, and its attribute-to-parameter mapping is not the subject. **Closest prior art for (B)**; different core, no cross-country evaluation |
| 2 | **Li, Shi, Kong, White, Zhu, Sun, Qu, Yang (2026)**, "A Differentiable Physics-Informed Neural Network (DPINN) for National-Scale River Temperature Modelling", EGU26-13760. https://meetingorganizer.copernicus.org/EGU26/EGU26-13760.html **[F]** (abstract) | A 0-D heat advection–dispersion equation, with heat-exchange terms from a neural network. 78 CONUS sites, 1980–2020. MAE 0.68 °C, against 0.79 (MLP) and 0.93 (LSTM); it "outperformed" air2stream | Abstract only. **No holdout design stated**; it says it "can be applied to data from a single site". Transfer is asserted as potential, **not tested**; there is nothing outside the US. Its network estimates heat-exchange processes, not air2stream's thermal-inertia parameters learned from attributes |
| 3 | **Hani, St-Hilaire, Ouarda**, "Regional stream temperature modeling in pristine Atlantic salmon rivers: A hybrid deterministic–Machine Learning approach", INRS preprint. https://espace.inrs.ca/16441/1/P4650_PP.pdf **[F]** (pp. 1–3; the year and venue are not on those pages) | CEQUEAU thermal parameters are **calibrated per site and then regionalised by SVR** from climatic and watershed characteristics. North-eastern Canada and USA. Leave-one-out mean regional RMSE 1.89 °C, "especially in ungauged regions where flow measurements are available" | **Two-step** (calibrate, then regress), not end-to-end parameter learning. CEQUEAU, not air2stream. **Within-region** leave-one-out, not zero-shot to another country or forcing product. Uses flow measurements. **Closest prior art for regionalising thermal-model parameters** |
| 4 | **Luo, Qiu, Yu, Xie, Jia (2025)**, "GREAT: Generalizable Representation Enhancement via Auxiliary Transformations for Zero-Shot Environmental Prediction", arXiv:2511.13469. https://arxiv.org/abs/2511.13469 **[F]** (abstract) | Learned data augmentation for neural networks, tested on stream temperature in six eastern-US watersheds in "zero-shot" (unseen-region) scenarios | **Within the eastern US**: no cross-country transfer and no change of forcing product. No physics core or learned physical parameters. It uses the phrase "zero-shot" for unseen watersheds, which is why claim (A) is worded as *cross-country* zero-shot |
| 5 | **Willard, Ciulla, Weierbach, Kumar, Varadharajan (2024)**, arXiv:2410.19865 [R2: opened in round 2; status "submitted to WRR" per the helper] | Top-down LSTM for prediction in unmonitored basins across CONUS (median RMSE 1.43 °C) | In-country PUB with no physics core. Its method class is kept as the applicable baseline R-TDc (amendment §6) |
| 6 | **Environment Agency (2025)**, *Water temperature projections for England's rivers*, SC220018/R1 (Finney, Charlton, England, Khamis, Masters, Hannah). https://assets.publishing.service.gov.uk/media/67975defcfd3deafa04fde4b/Water_temperature_projections_for_England_s_rivers_-_report.pdf **[F]** (pp. 1–6) | A national England model of **monthly mean daytime** river temperature from mostly working-day spot samples. 641 training sites; validated at 3,441 sites | **Monthly, daytime**, fitted on England data. Not daily, not zero-shot, not transfer. The executive summary says daily data would be future work |
| 7 | **Feng, Beck, Lawson, Shen (2023)**, *HESS* 27:2357. https://hess.copernicus.org/articles/27/2357/2023/ **[F]** | Differentiable process models for **streamflow** in ungauged regions: PUR median NSE 0.59–0.62 against LSTM 0.55. δ lost in region 4 | Streamflow, not temperature. It is supporting evidence that δ models transfer in PUR, not prior art for this task |
| 8 | **Tan, Yi, Ma, Shan (2026)**, *Water* 18(21):2757, doi:10.3390/w18212757. https://www.mdpi.com/2073-4441/18/21/2757 **[F]** | A daily-DO Transformer on ERA5-Land, HydroATLAS, land cover and population. 403 stations worldwide; 50 held out (16 in Western Europe; median NSE 0.57) | It is the **DO** task, with held-out stations *inside* the training domain. That makes it a **published method for the DO cells** (SOTA route, R-DOT), not for the temperature cells |
| — | Chang, Schwenk & Solander (2025), *WRR* 61(6), doi:10.1029/2024WR039053 **[UNVERIFIED]**: Wiley returned 403 to me; [H] reported a physics-informed LSTM for Alaska on ERA5-Land, applied to ungauged basins | — | Supports nothing (A6). If it is ever verified, it would be in-region (Alaska), not cross-country |
| — | Siddik et al. (2025), *J. Hydrol.* 666:134780; Saadi et al. (2026), *HESS* 30:3623 (regional LSTM, Garonne, France) **[UNVERIFIED]**, search results only | — | Supports nothing (A6). As described, both are in-country or in-region |

## 4. Verdict, dated 2026-12-07

- **(A) Task: none found.** No published method was found that is evaluated on zero-shot, cross-country transfer of daily river water temperature (US → England, or any country pair) under a change of forcing product. The nearest "zero-shot" work (#4) is within the eastern US. The nearest England work (#6) is monthly and in-country.
- **(B) Signature and method: none found.** No published method learns air2stream's thermal-inertia parameters end to end from catchment attributes across many reaches, or uses learned thermal inertia for prediction at unmonitored reaches.
  - Closest: #1 (differentiable, but a different core, network-estimated source fractions, no transfer) and #3 (two-step SVR regionalisation of CEQUEAU, within region).
- **Consequence under FIC.1:** the temperature cells of the round-3 England zero-shot family qualify for the **first-in-class route**, if this check holds at the stamp.
- **The DO cells do not.** A published method exists for daily DO at stations whose DO was withheld (#8). They stay on the **SOTA route**, with that method as the mandatory comparator.
- **The bar against baselines is unchanged (FIC.3):**
  - the tuned GBM given the same inputs (G1c, G2c, G1c-Ta);
  - the same core with kNN regionalisation (Pc);
  - R-TDc, kept as an applicable baseline;
  - the matched ensemble control whenever an ensemble is credited.
- **This check is re-run immediately before the freeze**, with the same queries plus any new ones, and dated.
  - Prior art found **before** any validation number on the track exists goes to the lead for a re-ruling of the route.
  - Prior art found **after** that point cannot switch the route (FIC.2). It can only withdraw the first-in-class wording, which leaves the cell with no label route, and it is reported.
