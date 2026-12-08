# Novelty check: SENTINEL-Biota round 3 (M5-F France block), FIC.5 form

**Date:** 2026-12-07. **By:** the M5 workstream (AI-assisted), with one helper agent for the literature sweep. **For:**
round-3 rulings part 2, FIC.1 and FIC.5 (route of each labelled cell). The route file is
`docs/preregistration/bioassess_round3_route.md`.

## 1. The task checked

Infer **continuous river water chemistry** from the **joint benthic macroinvertebrate + benthic diatom assemblage**
of one sampling occasion.

- **Targets:** pH, log10 conductivity, log10 chloride, log10 nitrate-N, log10 ammonium-N, log10 orthophosphate-P,
  each as a ±30-day median. Also the prior-365-day means of pH, orthophosphate-P, ammonium-N, nitrate-N, BOD5 and
  DO saturation.
- **Evaluation:** leave-region-out × time-out (French department groups; test 2023–2025, never trained on), with
  cluster-bootstrap paired CIs. Also zero-shot transfer from a model trained in England only (track F-Z).
- **Candidate:** a set-attention model over both assemblages' present taxa, with lineage-shared taxon embeddings and
  multi-target heads (SENTINEL-Biota, arm BioSet-MA).

## 2. Queries, databases and dates

**Tags.**
- **[M5]:** opened by the M5 workstream on 2026-12-07.
- **[helper]:** opened by the sweep agent on 2026-12-07.
- **[11-09]:** found by the 2026-11-09 check and not re-opened.

**M5, 2026-12-07, general web search (WebSearch):**
1. `combining benthic diatoms and macroinvertebrates to predict nutrient concentrations water chemistry model`
2. `multi-assemblage inference model diatoms invertebrates jointly predict stream phosphorus nitrogen conductivity
   machine learning`
3. `diatomées macroinvertébrés combinés prédiction paramètres physico-chimiques cours d'eau modèle`

**Helper, 2026-12-07.** Questions Q1–Q6 of the sweep brief:
- Q1: continuous chemistry from invertebrate and/or diatom assemblages, 2024–2026, including eDNA;
- Q2: French random-forest diagnostic tools on Naïades data;
- Q3: MEMLM code and follow-ups;
- Q4: (a) set or attention encoders over assemblages → abiotic variables; (b) joint diatom + invertebrate models;
  (c) trait- or phylogeny-conditioned taxon embeddings; (d) TabPFN retrieval hybrids; (e) region context from
  unlabelled target samples;
- Q5: TabPFN releases and licences;
- Q6: other open paired datasets.

The helper's WebSearch budget ran out partway. It continued with direct DOI, Crossref, Europe PMC, OpenCitations,
bioRxiv, GitHub and Zenodo lookups. The exact query strings were not retained; the question list is the record.

**2026-11-09 check** (`docs/novelty_checks/bioassess_2026-11-09.md`): nine queries (listed there) on bio.infer,
ML-from-invertebrates, set transformers for assemblages, diatom transfer functions, Juggins and Telford, NLA, and EA
RIVPACS.

**Databases and services reached:**
- general web search;
- Crossref API;
- publisher landing pages: Elsevier, Wiley, Springer, CSIRO, Schweizerbart, Copernicus;
- GitHub, Zenodo, arXiv, Hugging Face;
- Europe PMC, OpenCitations, bioRxiv.

**Not reached:**
- Scopus and Web of Science (institutional access only; agents handle no credentials);
- Google Scholar (no programmatic access);
- HAL, which refused automated fetches;
- Wiley and bioRxiv full texts (403).

**A human Scopus/Scholar pass is still owed before any "first-in-class" wording leaves the repository**, as stated on
2026-11-09.

## 3. Closest prior art, and why it is not the same task under comparable evaluation

| # | Work (link) | What it does | Why it is not this task under comparable evaluation | Opened by |
|---|---|---|---|---|
| 1 | Mendes, Calapez, Elias, Almeida & Feio 2014, *Mar. Freshw. Res.* 65(7):612–623, https://doi.org/10.1071/MF13135 | Diatoms and macroinvertebrates combined before modelling (RIVPACS) or after it (BEAST), 23 Portuguese test sites | Output is a **stream-quality class** (deviation from reference), not continuous chemistry. No leave-region-out chemistry evaluation | [M5] (Crossref abstract) |
| 2 | Feio, Almeida, Craveiro & Calado 2007, *Fundam. Appl. Limnol.* 169(3):247–258, https://doi.org/10.1127/1863-9135/2007/0169-0247 | **Separate** diatom and invertebrate predictive models, 43 sites, central Portugal | Classifies sites into **reference groups**. Chemistry is a predictor, not a target | [M5] (publisher page) |
| 3 | Waite, Pan & Edwards 2020, *Ecol. Indic.* 112:106047, https://doi.org/10.1016/j.ecolind.2019.106047 | Gradient-forest models of diatom, invertebrate and fish turnover along an urban gradient, 82 US streams | **Forward direction** (stressors → assemblage turnover), one model per assemblage. No inference of chemistry, and no validation design stated | [M5] (repository page) |
| 4 | Yuan, Mitchell, Pilgrim & Smucker 2024, *Sci. Total Environ.* 952:176032, https://doi.org/10.1016/j.scitotenv.2024.176032 | Random forest on **diatom** rbcL ASV presence/absence → ln NOx, ln dissolved P; NRSA, about 1,000 sites | **One assemblage** (diatom eDNA). Out-of-bag RMSE only; **no spatial blocking**. Not joint, not leave-region-out | Bibliographic [M5] (Crossref); content [helper] |
| 5 | Sun, Holden & Birks 2024, *Clim. Past* 20:2373–2398, https://doi.org/10.5194/cp-20-2373-2024; code doi:10.5281/zenodo.13138593 | MEMLM: stacked RF + extremely randomised trees + LightGBM transfer functions; MEMLMe/MEMLMc add GloVe taxon embeddings | **One assemblage at a time** (palaeo training sets); **random 5-fold CV**, which the authors say can overstate skill. The closest published learned-taxon-embedding method, so it **stays a comparator** | [M5] (article page, Zenodo, GitHub) |
| 6 | Larras et al. 2017, *Sci. Total Environ.* 586:1101–1112, https://doi.org/10.1016/j.scitotenv.2017.02.096; Mondy & Usseglio-Polatera 2013, *Sci. Total Environ.* 461–462:750–760, https://doi.org/10.1016/j.scitotenv.2013.05.072 | French random-forest diagnostic tools (diatoms; invertebrate traits) | **Impairment probability per pressure class**, one group per tool. No continuous chemistry; no public code | Bibliographic [M5]; AUC figures [helper] |
| 7 | Alric et al. 2021, *Sci. Total Environ.* 762:143915 | Applies the diatom, invertebrate and fish diagnostic tools at 312 sites | Compares **separate** group tools' pressure diagnoses. Not joint, not chemistry | [helper] (abstract) |
| 8 | Warren et al. 2026, *Water Res.* 300:125959, https://doi.org/10.1016/j.watres.2026.125959 | River **biofilm 16S bacteria** → nitrate-N and TON, XGBoost, English sites | Not benthic fauna or diatoms. **Sample-level random split** | Bibliographic [M5]; numbers [helper] |
| 9 | Leblanc et al. 2024, *Appl. Veg. Sci.* 27:e12802, https://doi.org/10.1111/avsc.12802 | Transformers over vegetation-plot species composition → EUNIS habitat class, spatial k-fold CV | Plants → **habitat class**. Not benthic assemblages → chemistry | [M5] (Crossref abstract) |
| 10 | Soininen et al. 2019, *Ecography* 42:346–353, https://doi.org/10.1111/ecog.03828 | Diatom boosted-tree niche models calibrated in the US, tested in France and elsewhere | **Forward niche models** of one assemblage. Relevant only as evidence that cross-region transfer is hard (F-Z) | [M5] (Crossref abstract) |
| 11 | Yuan 2007, *J. Stat. Softw.* 22(3), https://doi.org/10.18637/jss.v022.i03 (bio.infer) | ML inference of environment from **invertebrates** | One assemblage; no leave-region-out evaluation. **Stays a comparator**, run itself | DOI-checked 2026-11-10; package run in M5-X |
| 12 | ANN bioindication of chemistry from invertebrates, Central Germany (51 sites), https://link.springer.com/article/10.1023/A:1011433529239 | Invertebrates → conductivity, nutrients, pH | One assemblage, single region, small. **[11-09, UNVERIFIED]**; it supports nothing here and is listed because it is closer prior art for the single-assemblage task | [11-09] |

## 4. Finding

- **No published method was found that infers continuous water chemistry from the joint macroinvertebrate + diatom
  assemblage.**
- **No published method was found for any benthic-assemblage chemistry inference evaluated leave-region-out ×
  time-out** (also true on 2026-11-09).
- Joint or combined use of the two assemblages is published only for **quality classification** (rows 1, 2, 7) or in
  the **forward** direction (row 3).

**Route consequence (FIC.1):** **first-in-class** for every labelled cell whose candidate reads both assemblages. The
cells are listed in the route file.

**What the route removes, and what it does not (FIC.3).**
- It **removes no comparator.** The published single-assemblage transfer functions can run on our inputs and stay
  applicable baselines (rows 5, 11; with WA-PLS2 and kNN-MAT, each in invertebrate, diatom and two-assemblage
  variants).
- The tuned GBM given the same inputs and the same new signal (`lgbm_full_tuned_2a`) and the matched baseline-only
  ensembles stay mandatory.

**Not claimed as novel:**
- inferring environment from assemblages;
- set or transformer encoders over species assemblages (row 9 and the 2026-11-09 check);
- learned taxon embeddings in transfer functions (row 5);
- retrieval-augmented tabular in-context learning;
- test-time adaptation from unlabelled target samples.

**Limits.**
- The check is a web-reachable search, not a database search.
- Rows 4, 6, 7 and 8 rest on the helper's reading for content beyond the bibliographic record.
- A paper behind HAL or a paywall could change the finding. The human Scopus/Scholar pass is owed (section 2).
