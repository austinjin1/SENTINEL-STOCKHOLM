# SENTINEL-Biota (registry `bioassess`): round-3 route of every labelled cell (rule FIC)

**Status: DRAFT, stamped together with `bioassess_round3_amendment.md`** (round-3 rulings part 2, FIC.1). Written
2026-12-07 by the M5 workstream (AI-assisted). Per FIC.2, the route of a cell is fixed at the stamp and never changes
afterwards. No validation number exists on any of these cells.

**Basis.** The dated novelty check `docs/novelty_checks/bioassess_round3_20261207.md` (FIC.5) found:
- no published method that infers continuous water chemistry from the **joint** macroinvertebrate + diatom
  assemblage;
- no published benthic-assemblage chemistry inference evaluated leave-region-out × time-out.

The route is therefore **first-in-class** (RESEARCH_PLAN §15.1) for every labelled cell below, because every
candidate reads both assemblages.

**What the route changes, and what it does not (FIC.3).**
- **It removes no comparator.** The published single-assemblage methods run on our inputs and stay applicable
  baselines: WA-PLS2 and kNN-MAT (invertebrate, diatom and two-assemblage variants), MEMLM and MEMLMc (authors' code),
  bio.infer 1.3.6, and TabPFN 2.5 / 3.5 (comparators only, rulings C2).
- **Still mandatory:**
  - the tuned GBM given the same inputs **and the same new signal**, `lgbm_full_tuned_2a`;
  - `lgbm_full_tuned`;
  - the matched baseline-only ensembles;
  - decision-table row 1 of the amendment (§1.3).

## 1. The cells

A cell is one track × target × co-primary metric (pooled R², `r2_anomaly`) × candidate.
- At most 3 × 6 × 2 × 2 = 72 cells.
- The final target list of each track is fixed at G4 from availability masks by the stamped replacement rule. A
  replacement target inherits its track's route.
- Whether a cell is confirmatory or descriptive is fixed at G4 by the amendment's §4 (rule A3 per cell, rulings D1).
  Its route is fixed now.

| Track | Targets (listed; replacements in stamped order) | Candidates | Route |
|---|---|---|---|
| **F-A**: France 2023–25, leave-region-out × time-out, ±30-day median | pH; log10 conductivity; log10 chloride; log10 nitrate-N; log10 ammonium-N; log10 orthophosphate-P. Replacements: log10 total P, log10 suspended solids, DO saturation, log10 BOD5 | C-single = #2 `ma_full` or #3 `ma_full_rc` (stamped selection score; #3 only if it passes G7). C-ens = #6 `ens_f` (BioSet-MA member #2 or #3) | **First-in-class** |
| **F-T**: same rows, prior-365-day mean, ≥ 6 analyses | pH; log10 orthophosphate-P; log10 ammonium-N; log10 nitrate-N; log10 BOD5; DO saturation. Replacements: log10 conductivity, log10 chloride, log10 total P, log10 suspended solids | As F-A (one fit serves both windows) | **First-in-class** |
| **F-Z**: same rows, zero French labels in any fit or selection | The F-A list (F-A and F-Z always share one list) | C-single = #7 `ma_zs` (both assemblages, England-trained). C-ens = #8 `ens_zs` | **First-in-class** |

## 2. Signature, why a tuned GBM given the same inputs cannot exploit it, and the switch

### 2.1 F-A and F-T, C-single (BioSet-MA #2 / #3)

**Signature S1: the joint benthic assemblage of one sampling occasion.**
- It is read as two sets of present taxa: invertebrates (up to 150 tokens) and diatoms (up to 100). Each taxon
  carries its abundance features, its modality and its lineage (genus → phylum).
- The two groups respond to water chemistry on different time constants. Benthic diatoms track nutrients and pH over
  weeks. Invertebrates integrate oxygen, organic and ionic stress over months.
- Their **joint configuration** is the signature. No published chemistry inference has used it (novelty check, §3–4).
- For F-T the same signature is read as a record of **chronic** (prior-365-day) exposure.

**Why a tuned GBM given the same inputs cannot exploit it.** This is the falsifiable claim of the cell. The GBM gets
exactly the same signal: `lgbm_full_tuned_2a` receives both Hellinger blocks, the context and pool prevalence, on every
training row. If it matches the candidate, row 1 fails and the cell earns no label. The GBM receives the signal as a
fixed vector of about 2,000+ independent per-taxon columns, which costs it four things:
1. **No sharing across taxa.** A taxon that is rare in the training rows earns few splits and carries little signal.
   The candidate's lineage-sum embedding lets rare species borrow their genus' and family's learned effect.
2. **Cross-assemblage interactions only through axis-aligned splits.** A diatom nutrient indicator read *together
   with* organic-pollution-tolerant invertebrates must be assembled split by split on individual sparse columns, and
   depth and data limit that. Self-attention over the union of present taxa composes such interactions directly.
3. **One model per target.** For example, conductivity is labelled on 24,517 of the 48,356 labelled UK rows
   (`0747afcf4afa`, `64b3dc9940fc`). The GBM learns each target from its own rows only. The candidate learns one
   representation from every labelled row across about 15 analytes and both windows. The GBM variant with
   out-of-fold auxiliary predictions recovers part of this, and is offered under parity.
4. **Diatom-only training rows** reach the GBM only as missing-invertebrate branches, not as evidence for a shared
   representation.

**Switches.**

| Switch | What it removes | When it runs |
|---|---|---|
| **#1 `ma_inv`** (the signature switch) | The diatom set; otherwise identical | Development, seed 0, all folds; and at the look, seed 0, descriptive |
| #4′ `ma_full_noattn` | Taxon–taxon attention (supporting mechanism 2) | Development and look, seed 0 |
| #9 `ma_full_st` | Multi-target / multi-window sharing (supporting mechanism 3) | Development only, F-A only |

**The signature sentence.** A first-in-class label (if row 1 is met) says "using the joint invertebrate + diatom
signature" only if, at the look, C-single − #1 > 0 with a paired CI lower bound above 0 on that cell. Otherwise the
label reads "first-in-class …; the contribution of the second assemblage was not shown". The route itself does not
change (FIC.2).

### 2.2 F-Z, C-single (#7 `ma_zs`)

**Signature S1, carried across networks zero-shot.** The joint assemblage, learned on England's taxa and protocols,
is read on French taxa through shared lineage. An unknown-source token covers the French network. A region token is
built from the **unlabelled** French test-region communities: input-only, the same for every model, disclosed.

**Why a tuned GBM given the same inputs cannot exploit it.** These are the claims; the bar is as in 2.1.
- A GBM trained on England has **no column for a French taxon absent from the English training rows**, so that
  taxon's information is lost. The candidate maps it to its genus or family embedding.
- The GBM cannot condition on the unlabelled target-region community set except through the fixed region-descriptor
  columns it is also given (PCA-20 of the region's mean profile).

**Switches.**

| Switch | What it removes | When it runs |
|---|---|---|
| **#10 `ma_zs_inv`** (new; the signature switch) | The diatom set; otherwise #7 | UK design, seed 0; and at the look, seed 0, descriptive |
| `ma_zs_noregion` | The region token | UK design; already stored |

The signature sentence follows the rule of 2.1, with #10 in place of #1.

### 2.3 C-ens cells (`ens_f` on F-A / F-T; `ens_zs` on F-Z)

**Signature.** S1, carried by the ensemble's one novel member: BioSet-MA #2 or #3 (stamped member rule, restricted
to the two configurations that read both assemblages), or #7.

**Why a tuned GBM cannot exploit it.** As in 2.1 / 2.2 for the member. The ensemble's other members are baselines.

**Switches.** `fxr_noset` (`fzr_noset`) removes the novel member. `fxr_swap` (`fzr_swap`) replaces it with the best
non-member single baseline.

**Label.** "First-in-class as ensemble (M5-F, track, metric)", **only next to both matched controls**: paired CI
lower bound above 0 against each (A5 / X8). The signature sentence additionally needs the member's own switch (#1 or
#10) to pass, as in 2.1.

## 3. What this file fixes, and what it leaves to the amendment

**Fixed now, never changed after any validation number (FIC.2):**
- the route of every cell (first-in-class);
- the signature;
- the switch of each candidate;
- the candidate restriction to two-assemblage configurations.

**In the amendment:**
- comparators, parity and row caps (§3);
- the A3 committed effect and the per-cell MDE rule (§4);
- the family and Holm (§1);
- compute (§7).

**Human pass.** The route rests on a web-reachable novelty check. The human Scopus/Scholar pass is owed before any
"first-in-class" wording leaves the repository.
