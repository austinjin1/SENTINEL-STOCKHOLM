# Novelty check, lead pass: SENTINEL-Biota round 3 (M5-F), 2026-12-15

**Date:** 2026-12-15. **By:** the lead (AI-assisted), no helper agent; every query below was issued by the lead
and its result read by the lead.

**What this discharges.** It is the pass owed in three places:
- `docs/preregistration/bioassess_round3_amendment.md` §9: "The human Scopus/Scholar novelty pass is done before
  any first-in-class wording";
- `docs/preregistration/bioassess_f_protocol.md` §13 item 12: "A dedicated novelty search for BioSet-MA and the
  hybrid is still owed before any 'novel' wording";
- `docs/novelty_checks/bioassess_round3_20261207.md` §2 and §4 Limits: "A human Scopus/Scholar pass is still owed
  before any 'first-in-class' wording leaves the repository".

**What it does NOT discharge, stated first.** This is **not** the human Scopus / Web of Science / Google Scholar
pass. The lead is an AI agent with no institutional credentials and handles none. **Scopus, Web of Science and
Google Scholar remain unreached.** The obligation above is therefore **partly open**, and §5 states exactly what
is left and gives the query list for it.

No French test row has been read. The freeze candidate is not written. This pass is dated before both.

## 1. What is checked

The two claims that carry novelty wording, quoted from the amendment:

- **FIC.4 / S1.** "The joint benthic macroinvertebrate + benthic diatom assemblage of one sampling occasion, read
  as two sets of present taxa with lineage-shared embeddings. No published chemistry inference has used it."
- **§13 item 12.** Whether **BioSet-MA** and the **hybrid** may be called novel as methods.

## 2. Databases reached, and the two that the 2026-12-07 check could not reach

| Service | 2026-12-07 | This pass |
|---|---|---|
| General web search | reached | reached (fresh, extended mode) |
| Crossref | reached | not re-opened |
| **OpenAlex** | **not used** | **reached** (REST API, no credentials, no contact details sent) |
| **HAL** | **refused automated fetches** | **reached** (REST API; see the validation note) |
| Scopus, Web of Science | not reached | **still not reached** |
| Google Scholar | not reached | **still not reached** |

**HAL validation note (method integrity).** The lead's first four HAL queries used accented multi-term boolean
strings and returned `numFound: 0`, including for a query whose own superset had returned 1. A zero from a
misformed query is not evidence of absence, so the lead did not record those zeros as findings. The endpoint was
re-tested with single terms (`diatomées` → 986; `macroinvertébrés` → 366) and the working field syntax
(`text:`, `title_t:`) was then used for every query reported below.

**Queries, verbatim.**

OpenAlex (`api.openalex.org/works?search=`):
1. `joint diatom macroinvertebrate assemblage predict water chemistry nutrient concentration` (817)
2. `set transformer attention species assemblage presence predict environmental variables` (820)
3. `learned taxon embeddings transfer function paleolimnology machine learning` (3)
4. `macroinvertebrate community infer continuous nutrient concentration river machine learning regression` (287)
5. `transferability biomonitoring model trained one country applied another river invertebrate zero-shot` (32)
6. `multi-task deep learning missing labels predict multiple water quality variables biological community` (15964)
7. `phylogeny-informed species embeddings neural network shared taxonomic hierarchy ecology prediction` (265)
8. `attention over present taxa set encoder biomonitoring water quality inference` (180)

HAL (`api.archives-ouvertes.fr/search/`):
9. `text:diatom AND text:macroinvertebrate` (11, all 11 read)
10. `text:(diatom OR macroinvertebrate) AND text:("machine learning" OR "random forest" OR "deep learning") AND text:(nitrate OR phosphorus OR conductivity)` (1)
11. `diatomées AND macroinvertébrés AND (physico-chimie OR nutriments) AND prédiction` (1)

Web search (extended):
12. `predict river water chemistry nitrate phosphorus from benthic macroinvertebrate and diatom assemblage deep learning 2026`
13. `Júcar basin nitrate random forest XGBoost IPS IBMWP biological indices predictors surface water nitrate prediction`
14. `set attention neural network over species presence lists multi-target heads shared taxon embeddings ecology environmental inference architecture`

## 3. New prior-art rows (numbering continues the 2026-12-07 table)

| # | Work | What it does | Why it is not this task | How read |
|---|---|---|---|---|
| **13** | **Dorado Guerra, Corzo, Paredes-Arquiola & Pérez-Martín 2022, *Environ. Res. Commun.*, https://doi.org/10.1088/2515-7620/acabb7** (Júcar RB, Spain) | **RF and XGBoost predict continuous nitrate concentration** at 159 stations from 19 inputs that include **both** the IPS diatom index **and** the IBMWP macroinvertebrate index. r = 0.93 / 0.92 | **The nearest miss, and it is new.** Its biological inputs are **two scalar biotic index values**, not the assemblages: no taxon composition enters the model, so the S1 signature is absent. Its 19 inputs also include **nitrogen and phosphorus concentrations, DRS, pH and groundwater nitrate** — chemistry predicting chemistry. One analyte. **Random 70/30 split**, and the variable ranking puts **location at 87 % of nitrate variability**, which a leave-region-out design exists to forbid | Full abstract, OpenAlex |
| 14 | Pereira et al. 2021, *Ecol. Indic.* 128:107834, https://doi.org/10.1016/j.ecolind.2021.107834 | Periphytic diatom **and** macroinvertebrate assemblages, 52 Brazilian savanna stream stretches; NMDS ordination and TITAN thresholds | Joint in sampling, but the **direction is forward and descriptive**: nitrate, phosphate and conductivity are the **drivers**, not the targets. No predictive model, no held-out evaluation | Full abstract, OpenAlex |
| 15 | MIOSTONE — "Modeling microbiome-trait associations with taxonomy-adaptive neural networks", *Microbiome* 2025, https://doi.org/10.1186/s40168-025-02080-3 | Neural network that **encodes the taxonomy** and lets the data decide the scale at which a taxonomic group explains a host trait | Human gut microbiome → host trait. Different domain and target. The closest published **taxonomy-encoding** network, so it is named in §4 as published art the project does not claim | Full abstract, OpenAlex |
| 16 | STEM-LM, bioRxiv 2026, https://www.biorxiv.org/content/10.64898/2026.05.13.724718v2.full | Masked-language-model over sites: a site's **species embeddings attend to one another**, with cross-attention over neighbouring sites and learned environmental-group embeddings | **Species-distribution direction** (outputs per-species presence probabilities). Not chemistry inference. Preprint, not peer reviewed. The closest published **architecture** | Preprint page |
| 17 | Chen, Xue, Fink & Chen, "Deep Multi-Species Embedding", IJCAI 2017 | **Shared species embeddings** in a common space with environmental covariates | No attention; species-distribution direction. The foundation of shared taxon embeddings, which this project does not claim | Paper PDF |

Also opened and judged not prior art for either claim: CISO (*Methods Ecol. Evol.* 2026, SDM conditioned on
incomplete species observations), "Learning the syntax of plant assemblages" (*Nat. Plants* 2025), MATANet
(species image recognition), and the three HAL multi-stressor / trait-syndrome papers (2020, 2022), all forward
direction or other outputs.

## 4. Finding

**The FIC.4 / S1 finding of 2026-12-07 stands, on the two newly reached databases as well: no published method
infers continuous river water chemistry from the joint macroinvertebrate + diatom assemblage composition, and
none is evaluated leave-region-out × time-out.**

Two tightenings follow, and both bind the claim wording.

**T-1. The novelty is the assemblage, not "using both groups".** Row 13 uses information from both assemblages to
predict a continuous chemistry target, and it is published. The boundary that survives is **composition**: row 13
reads two index *values*, this project reads the *present taxa* of both assemblages. Any wording that says the
project is first to use both assemblages, or first to infer chemistry from biology, is **too broad and is barred**.
Admissible wording names the assemblage composition.

**T-2. BioSet-MA may not be called a novel architecture.** Every component is published separately: attention over
species within a site (row 16; Leblanc et al. 2024, row 9 of the 2026-12-07 table), shared species embeddings
(row 17; MEMLM, row 5), taxonomy- and lineage-conditioned networks (row 15), and multi-target decoders over
incomplete labels (MTEC; CISO). **§13 item 12 is answered: no, not as a method.** First-in-class wording for
M5-F is admissible only on the **task + signature + evaluation** axis, which is what the amendment's §1.3 label
sentences actually assert. The hybrid is likewise not claimed as a novel method; retrieval-augmented tabular
in-context learning was already on the not-claimed list.

**Nothing is removed from the comparator table.** Row 13 cannot be run as a comparator here: it needs IPS and
IBMWP index values and chemistry predictors that the stamped input sets do not contain, and adding them would
change the stamped design after development results are known. It is reported as prior art and as the reason for
T-1, not as a baseline. The mandatory comparators are unchanged.

## 5. What is still owed, and the exact list for it

The credentialed pass is **not** done. It needs Scopus, Web of Science and Google Scholar, run by a person with
institutional access. Run these six, 2015–2026, and read titles and abstracts:

1. `(diatom* OR "benthic algae") AND (macroinvertebrate* OR "benthic fauna") AND (nitrate OR phosphorus OR conductivity OR "water chemistry") AND (predict* OR infer* OR "transfer function")`
2. `("species composition" OR assemblage OR "taxon list") AND ("machine learning" OR "neural network" OR transformer) AND ("water chemistry" OR nutrient*) AND river*`
3. `("leave-one-region-out" OR "spatial block" OR "spatial cross-validation") AND (macroinvertebrate* OR diatom*) AND predict*`
4. `("taxon embedding*" OR "species embedding*" OR "phylogen* embedding*") AND (regression OR inference) AND (environment* OR chemistry)`
5. `(zero-shot OR "cross-country" OR transferab*) AND (macroinvertebrate* OR diatom*) AND model AND (chemistry OR nutrient*)`
6. `("multi-target" OR "multi-task") AND ("incomplete labels" OR "missing targets") AND (biomonitoring OR assemblage) AND water`

**If that pass finds a method that infers chemistry from assemblage composition under a spatially blocked
design, the first-in-class wording is withdrawn.** It is withdrawn whatever the look showed; the look does not
decide novelty.

## 6. Limits

- Scopus, Web of Science and Google Scholar unreached (§5). This is the governing limit.
- Rows 13, 14, 15 rest on full published abstracts; rows 16 and 17 on the preprint and paper pages. No paywalled
  full text was read.
- Row 16 is a preprint and is cited as such.
- OpenAlex and HAL are indexes, not full-text search of every publisher.
- The counts in §2 are result counts for the query as issued, not counts of relevant work.
