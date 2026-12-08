# Novelty check — M3 SENTINEL-Microbe, round 3 (form FIC.5)

**Date of searches:** 2026-12-07.
**Author:** M3.
**Rules:** lead rulings part 2, FIC.5 and A6. Only sources that someone opened support a statement here.
**Who opened each source:**
- **[M3]**: opened by M3 today.
- **[helper]**: opened today by M3's literature sub-agent, as stated in its report.
- **[UNVERIFIED]**: a search result or snippet only.

**Databases and tools.**
- General web search (the WebSearch tool; US results). It was used by M3 and by the helper; the helper's shared
  quota of about 200 calls ran out part-way, so "none found" is not exhaustive.
- Direct page fetches: the Crossref and bioRxiv APIs, NORA (NERC), the KL Krems repository, the Zenodo and ENA
  APIs, arXiv, PLOS and GitHub.
- **Not searched:** Scopus, Web of Science, and PubMed as a systematic query (no access). The amendment's rule 18
  therefore still applies: no "first-in-class" *wording* leaves the repository until a systematic database search is
  recorded. This file fixes the **route**, not the wording.

---

## Claim C1 — NEON → England transfer of 16S → river water chemistry (track H3; every England head)

**Claim.** A model trained on one national network's 16S communities and same-visit chemistry (NEON, USA; V4V5,
harmonised to the V4 window) predicts river chemistry from another national network's 16S communities (England's EA
river biofilms; V4) with **no** training row from the second network. It is scored by rank skill per determinand.

**Queries.**
- Helper, Q5a:
  - "microbial community 16S predict water chemistry transferability across regions leave-one-region-out stream
    lake";
  - "microbiome biomonitoring model trained in one country tested in another river bacteria 16S water quality
    transferability spatial cross-validation".
- M3:
  - "bacterial 16S community model trained in one country tested in another river water chemistry prediction
    transferability";
  - "Communications Biology 2023 Danube bacterial amplicon sequence variants globally distributed genera biological
    status assessment river".

**Closest prior art, and why it is not the same task under comparable evaluation.**

| Work | Opened | What it does | Why it is not the same task or evaluation |
|---|---|---|---|
| Warren et al. 2026, *Water Research* 300:125959 (doi:10.1016/j.watres.2026.125959; accepted manuscript nora.nerc.ac.uk/id/eprint/541561) | [M3] PDF text and Crossref | RF and XGB on SILVA genera of 1,574 English biofilm samples → nitrate-N and TON. Test R² 0.596–0.654. | One network. A **random 70/30 split** with the same sites on both sides (547 sites visited twice). Two N targets. No training on another network. |
| Thorpe et al. 2026, *Global Change Biology* 32:e70809 (doi:10.1111/gcb.70809) | [M3] Crossref; [helper] NORA PDF | National description of English river biofilms (envfit, TITAN, networks) | No predictive model |
| Bell et al. 2026, bioRxiv doi:10.64898/2026.01.25.701552 | [M3] abstract via the bioRxiv API | Baltic seawater 16S/18S → physicochemistry; RF ≈ more complex ML; transfer to independent datasets with "mixed success" | **Marine**, one sea region. The transfer is between campaigns, not between national freshwater networks. |
| Hermans et al. 2024, *Environmental Microbiome* 19:45 (doi:10.1186/s40793-024-00588-z) | [M3] | New Zealand stream biofilms at 204 sites; RF; stream N R² 0.02 | One network; random site-stratified 80/20 split |
| Fontaine et al. 2023, *Communications Biology* 6:862 (doi:10.1038/s42003-023-05237-8) | [M3] repository record (KL Krems) | Danube plankton ASVs → **biological status class**; upstream → downstream prediction | The target is a status class, not chemistry. One river; no second network. |
| Crump et al. 2026, *ISME Communications* 6:ycag029 | [helper] | Leave-one-watershed-out over 4 US watersheds | The target is **beta diversity**, not chemistry |
| Wu et al. 2026, *Microorganisms* 14:1185 (doi:10.3390/microorganisms14061185) | [M3] | Urban vs rural rivers across China (421 sites); a meta-analysis | **No predictive model**: descriptive only |

**Finding.** No prior art was found for 16S → river chemistry trained on one national network and tested on another.
**Route for H3: first-in-class (§15.1).** The published *method* that is closest (the Warren recipe) stays a mandatory
comparator under H3's stamped criteria and the part-1 tightenings (FIC.3; D1). That is stricter than the route
requires.

---

## Claim C2 — ASV (window) sequence information for unseen taxa at cross-network transfer (R3-A)

**Claim.** Reads whose exact window never occurs in the training network contribute to a chemistry prediction
through a response learned as a smooth function of their DNA sequence. The function is trained under simulated
vocabulary loss: clustered vocabulary dropout.

**Queries.**
- Helper, Q3/Q5b:
  - "contrastive learning 16S rRNA variable regions positive pairs same gene region-invariant embedding";
  - "16S rRNA hypervariable region agnostic embedding full-length contrastive learning amplicon different primers
    representation";
  - "Micro16S github Bishop Herbold 16S embeddings triplet loss region invariance".
- Plus the helper's Q3 sweep of set and transformer models over ASVs.

**Closest prior art.**

| Work | Opened | What it does | Why it is not the same |
|---|---|---|---|
| Yoo & Rosen 2025, arXiv 2508.11075 | [M3] abstract | Abundance-aware set transformer over sequence embeddings | **Classification**. The baselines are pooling variants. Unseen taxa at transfer are not evaluated, and there is no chemistry. |
| Pope et al. 2025, *PLoS Comput Biol* 21:e1011353 | [M3] | ASV-token transformer pretrained on 18,480 American Gut samples. RF is best in-domain; the transformer is better cross-study. | Host phenotype (IBD), not chemistry. Tokens are ASV identities with learned embeddings, not a sequence-content response for unseen ASVs. |
| SetBERT, *Bioinformatics* 2025 (btaf370) | [helper] | Set model over DNA sequences | Classification; no taxon-table baseline |
| Micro16S, bioRxiv doi:10.64898/2026.03.21.713432 | [helper] abstract | Phylogeny-supervised, region-invariant 16S embeddings; classical ML beat it on six tasks | Classification; no transfer of chemistry. This is prior art for R3-C, which is NO-GO. |
| Tataru & David 2020, *PLoS Comput Biol* 16:e1007859 | [helper] | Co-occurrence embeddings; cross-study gain | Host phenotype; identity-based embeddings |
| Janssen et al. 2018, *mSystems* 3:e00021-18 | [helper] | Fragment insertion merges V2 and V4 studies on one tree | No predictive model |

**Finding.** Sequence-embedding set models exist and are **not** claimed. Giving unseen taxa a response by sequence
in a cross-network chemistry transfer, trained under vocabulary dropout, was not found.

**Route for R3-A: none.** R3-A is a new round-3 family and is descriptive under A3 (part-2 D1: at icc 1.0 the 22
England groups give MDE(Δρ) ≥ 0.195, above the committed 0.10). The finding is kept for wording only.

---

## Claim C3 — NEON aquatic 16S → co-located chemistry (H-M3, H-GEO; context)

**Queries** (helper, Q5d). Four, including "NEON surface water microbe 16S 'DP1.20141' OR 'DP1.20282' study water
chemistry nutrients random forest prediction". The earlier passes of 2026-10-24 and 2026-11-10 are in
`docs/novelty_checks/microbe.md`.

**Closest.** LaBrie et al. 2026, *L&O Letters* (doi:10.1002/lol2.70149) [UNVERIFIED: the page returned 403]. It runs
in the reverse direction, from chemistry to benthic communities at 23 NEON streams. Its Zenodo record 15490674
[helper] holds 170 NEON surface-water 16S samples.

**Finding.** None found. This is unchanged from the earlier passes.

## Claim C4 — 16S → dissolved CH4 / N2O / CO2 (GAS-3; not fitted; Test-B only)

**Closest.** Wang et al. 2024, *Communications Earth & Environment* 5:784 [helper]. It fits RF on **sediment** 16S
→ surface-water gas concentrations at 20 Dongting Lake sites × 2 seasons, with no validation design stated.

**Finding.** The general task has prior art. Water-column 16S under leave-one-domain-out was not found. Any GAS-3
route is fixed in its own amendment, and this check is re-run then.
