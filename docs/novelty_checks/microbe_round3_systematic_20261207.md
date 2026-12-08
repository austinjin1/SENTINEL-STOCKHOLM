# Novelty check, database part — M3 SENTINEL-Microbe round 3 (form FIC.5)

**Date of searches:** 2026-12-07; the UTC time of every call is in the evidence files.
**Author:** M3.

**Why this file.** Lead rulings `docs/preregistration/microbe_round3_lead_rulings.md` M3 require the database part of
the round-3 novelty check, owed by `docs/novelty_checks/microbe_round3_20261207.md` (stamped, row `4df0147dcb8a`).
It must be in a new dated file and come **before the England ids freeze**. The coordinator's instruction of
2026-12-07 names the free APIs of OpenAlex, Europe PMC, PubMed, Crossref and Semantic Scholar.

**What it decides.** Whether a published cross-network method exists for H3's task. If one does, the H3 route reverts
to SOTA with that method as a mandatory comparator, before any England label exists.

## 1. Databases, access and limitations

| Database | Access used | Retrieval |
|---|---|---|
| OpenAlex | `api.openalex.org/works?search=` | top 25 by relevance |
| Europe PMC (includes PubMed/MEDLINE, PMC and preprints) | REST `search`, `resultType=core` (abstracts) | top 25 |
| PubMed | NCBI E-utilities `esearch` (field-tagged `[tiab]` boolean) + `esummary` | up to 25 PMIDs |
| Crossref | `api.crossref.org/works?query.bibliographic=` | top 25 by relevance |
| Semantic Scholar | Graph API `paper/search` | top 25 |

**Limitations, stated:**
- **Scopus and Web of Science were not searched.** There is no subscription or API key; the coordinator ruled that
  none is needed.
- Google Scholar has no API and was not searched.
- Retrieval is the top 25 records of each API's relevance ranking per query, not an exhaustive export.
- Crossref's free-text ranking is broad; its counts are matches of any term.
- One person (M3) screened the records.
- Semantic Scholar throttled the first pass (HTTP 429 on all six calls). §3 reports the retry.

**Code and evidence.**
- Script: `scripts/adhoc/microbe_novelty_api_search.py`, sha256 `7eec2a77d68a3e90665835ad4a9e9a94ff00918f2c620ccd8fc3599d2501b440`.
  Metadata only: no data or label file is fetched, and no contact details are sent.
- Evidence JSON, each with the exact request URL, the UTC time, the reported count and the records:

  | File | Run | sha256 |
  |---|---|---|
  | `docs/novelty_checks/evidence/microbe_round3_api_search_20261207_final4.json` | OpenAlex, Europe PMC, PubMed and Crossref, run with the script above | `9086f0150d24c6a096a20690df032671bd50e46394b5b476cc1e89219b5e22d2` |
  | `docs/novelty_checks/evidence/microbe_round3_api_search_20261207.json` | First pass, all five APIs, by the script before its retry options were added | `44058b3d4a1f0ef22a1c0471ecc2405c31d7d2031874b19be9ecebafc8345ac3` |
  | `docs/novelty_checks/evidence/microbe_round3_api_search_20261207_s2retry.json` | Semantic Scholar retry (§3) | listed in §3 |

  The first pass used the same query functions as the final run, and the four APIs above returned identical counts
  in both.

## 2. Exact queries

**Free text (OpenAlex, Europe PMC, Crossref, Semantic Scholar):**

| Id | Query |
|---|---|
| Q1 | `16S water chemistry prediction transfer between countries river stream lake` |
| Q2 | `bacterial community machine learning predict water quality river nitrate phosphorus` |
| Q3 | `amplicon sequence variants random forest XGBoost predict nutrients river water` |
| Q4 | `river biofilm 16S rRNA nitrate machine learning indicator` |
| Q5 | `NEON aquatic 16S surface water chemistry` |
| Q6 | `metabarcoding bacteria water quality spatial validation transferability independent dataset` |

**PubMed (field-tagged):**

| Id | Term |
|---|---|
| Q1 | `(16S[tiab]) AND (water chemistry[tiab] OR water quality[tiab] OR nitrate[tiab] OR phosphorus[tiab] OR conductivity[tiab]) AND (transfer*[tiab] OR independent dataset[tiab] OR another country[tiab] OR cross-region*[tiab]) AND (river*[tiab] OR stream*[tiab] OR lake*[tiab])` |
| Q2 | `(bacterial community[tiab] OR microbial community[tiab] OR microbiome[tiab]) AND (machine learning[tiab] OR random forest[tiab] OR gradient boosting[tiab]) AND (water quality[tiab] OR nitrate[tiab] OR phosphorus[tiab]) AND (river*[tiab] OR stream*[tiab])` |
| Q3 | `(amplicon sequence variant*[tiab]) AND (random forest[tiab] OR XGBoost[tiab] OR gradient boosting[tiab]) AND (nutrient*[tiab] OR nitrate[tiab] OR water quality[tiab])` |
| Q4 | `(biofilm*[tiab]) AND (16S[tiab]) AND (nitrate[tiab] OR nitrogen[tiab]) AND (machine learning[tiab] OR random forest[tiab] OR indicator*[tiab]) AND (river*[tiab] OR stream*[tiab])` |
| Q5 | `(NEON[tiab] OR National Ecological Observatory Network[tiab]) AND (16S[tiab]) AND (stream*[tiab] OR surface water[tiab] OR aquatic[tiab])` |
| Q6 | `(metabarcoding[tiab] OR eDNA[tiab]) AND (bacteri*[tiab]) AND (water quality[tiab]) AND (transferab*[tiab] OR spatial validation[tiab] OR independent dataset[tiab] OR leave-one*[tiab])` |

## 3. Counts and screening

**Reported counts** (top 25 kept per call; the number flagged by the screen in brackets):

| Query | OpenAlex | Europe PMC | PubMed | Crossref |
|---|---|---|---|---|
| Q1 | 874 (3) | 106 (1) | 24 (all screened) | 404,372 (0) |
| Q2 | 3,048 (4) | 119 (4) | 10 | 891,027 (1) |
| Q3 | 33 (5) | 19 (0) | 5 | 119,634 (0) |
| Q4 | 353 (9) | 50 (4) | 4 | 3,670,482 (1) |
| Q5 | 152 (3) | 18 (2) | 2 | 6,551,969 (0) |
| Q6 | 1,527 (1) | 3 (1) | 0 | 5,211,522 (0) |

80 unique records were screened by M3: the flagged records plus every PubMed record.

**Screening rule.** A record is flagged when its title or abstract matches all three of these term groups (fixed in
the script before the run):
- community: `16s|bacteri|microbi|amplicon|metabarcod|edna`;
- modelling: `predict|machine learning|random forest|xgboost|boosting|model`;
- chemistry: `nitrat|phosph|nitrogen|conductiv|chemi|water quality|nutrient|salin|ph`.

All PubMed titles were screened in addition, because `esummary` returns no abstract. M3 then read every flagged title,
and the abstracts of the closest records.

## 4. Closest prior art found by this pass, and why none is the same task under comparable evaluation

The first check's items (Warren 2026, Thorpe 2026, Hermans 2024, Bell 2026, Fontaine 2023, Crump 2026, Wu 2026,
LaBrie 2026) were retrieved again here: Warren 2026 and Thorpe 2026 through PubMed and OpenAlex, LaBrie 2026
through OpenAlex. The new items:

| Record | Read | What it does | Why it is not the same task under comparable evaluation |
|---|---|---|---|
| "Application of Environmental DNA Metabarcoding for Predicting Anthropogenic Pollution in Rivers", *Environ. Sci. Technol.* 2018, doi:10.1021/acs.est.8b03869 | abstract [M3, OpenAlex record] | eDNA metabarcoding (bacteria, protists, metazoa) to predict the **pollution status** of rivers in one river system | The target is a pollution status, not water-chemistry values. One network; no transfer to another network. |
| "Developing Indicators of Nutrient Pollution in Streams Using 16S rRNA Gene Metabarcoding of Periphyton-Associated Bacteria", *Water* 2022, doi:10.3390/w14152361 | title [M3] | Indicator taxa along TN/TP gradients in one stream set | Indicator development, not prediction under transfer |
| "Machine learning approach identifies water sample source based on microbial abundance", *Water Res.* 2021, doi:10.1016/j.watres.2021.117185 | title [M3] | Classifies the **source** of a water sample | Source classification, not chemistry |
| "Microcystis abundance is predictable through ambient bacterial communities", *J. Environ. Manage.* 2024, doi:10.1016/j.jenvman.2024.122128 | title [M3] | Predicts a cyanobacterial abundance in one system | Not chemistry; one system |
| "Interpretable Machine Learning Reveals Integrated Water Chemistry and Parameter-Specific Nonlinear Responses Shaping Legionella and Mycobacterium…", bioRxiv 2026, doi:10.64898/2026.04.23.26351579 | abstract [M3] | Chemistry → pathogen occurrence in drinking-water systems | The reverse direction; drinking water |
| "Statistical Analysis and Modeling of Microbial Communities in Aquatic Ecosystems", thesis 2025 (OpenAlex W7236978790) | abstract [M3] | Bacterial bioindicators to classify river **ecological status**; boreal lakes | Status classification; no chemistry transfer |

**Semantic Scholar: unavailable in practice.** Every call returned HTTP 429 (rate limit), with no records, in both
passes:
- the first pass, 2026-12-07T22:34Z onward;
- a retry with 10 s spacing and 2 back-off retries per query (20 s, 40 s), 2026-12-07T22:42Z onward.

The retry is in `docs/novelty_checks/evidence/microbe_round3_api_search_20261207_s2retry.json` (sha256
`605919da4c984ec13e6f71eacc9db3aa1b97b6868daf069d288120d05bea305b`). This is stated as a limitation beside Scopus and
Web of Science. Semantic Scholar's coverage overlaps OpenAlex and Crossref heavily, and both of those were searched.

## 5. Finding

**No record was found of a community (16S/ASV/eDNA) → water-chemistry model that is trained on one national network
and evaluated on another.** The H3 route therefore **stays first-in-class**, scoped to the task as stamped, and does
not revert to SOTA under ruling M3. The Warren et al. 2026 recipe stays a mandatory comparator in both genus versions,
together with the tuned GBM twins (lead ruling M2).

If a cross-network record appears before the ids freeze (for example in the Scopus or Web of Science that were not
searched), ruling M3 applies, and this file gets a dated successor.
