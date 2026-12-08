# SENTINEL-Biota (registry `bioassess`): round-3 amendment to the M5-F France protocol

**Status: DRAFT for the lead's stamp, revision 2.** Written 2026-12-07 by the M5 workstream (AI-assisted), under the
lead's round-3 GO (`docs/plans/round3/LEAD_RULINGS_ROUND3_20261207.md`, sections A and B) and **rulings part 2**
(`LEAD_RULINGS_ROUND3_20261207_part2.md`: C2, FIC, D1, D2, G4). The file is not stamped.

**It is stamped together with the route file** `docs/preregistration/bioassess_round3_route.md` (FIC.1). That file
fixes the **first-in-class** route of every labelled cell, the ecological signature, and the switch-off ablations. It
rests on the dated novelty check `docs/novelty_checks/bioassess_round3_20261207.md` (FIC.5).

**No validation number on any new arm is computed before the lead's stamp of this file.** The new arms are:
- configurations #1–#4′, #6–#10 on French or UK development rows;
- `lgbm_full_tuned` and `lgbm_full_tuned_2a` on French or UK development rows;
- MEMLM and MEMLMc from the authors' code;
- the rule comparators `fxr_noset` and `fxr_swap`;
- the TabPFN-2.5 and 3.5 comparators.

BioPFN (#5) is **dropped** (C2).

**Running now under existing stamps, touching no new arm** (rulings B, M5 "NOW"):
- the French physico-chemistry pull (gate G2 row `d2a5980b16df`) and the G3 counts that follow it;
- the post-hoc parity check K-GBM on the **spent** M5-X development design (experiment
  `bioassess_round3/parity_kgbm`). It is descriptive, never a re-claim, and its outcome does not change this text.

**Relation to the stamped M5-F files.** This file amends, by new dated entries (lead clarification L4), these stamped
files:
- `bioassess_f_protocol.md` (sha256 `480c765f…`);
- `bioassess_f_lead_rulings.md` (`8d96e3c0…`);
- `bioassess_f_deviations.md` (`25bfdaa2…`).

None of them is edited. Where they and this file differ, this file governs from its stamp on. **Unchanged:**
- the reserved block and the lock (`bioassess_f_lock.json`), the codes, folds G1–G8 and the merge rule;
- pairing, label rules §6.3 and the co-primary metrics (pooled R² and `r2_anomaly`);
- the one-sided Holm rule and decision-table rows 1–5 (with rulings §2.2);
- the single-look machinery (`ftestlook.py`, deviations D-1..D-5);
- gates G0–G11, except as amended in §1, §5 and §7.

**Stamp procedure (proposed).**
1. The lead re-reads this file, records its sha256, and writes rulings in a separate file.
2. Both files are set to mode 0444.
3. One registry row is logged: workstream `bioassess`, experiment `bioassess_f/round3_amendment`, `extra.sha256`
   naming both files.
4. `ftrack` then gains `assert_round3_stamped()`, required by every French or UK development entry point (§8 step 1).

---

## 0. State at writing (counts and records only)

- **Biology:** French biology is on disk and locked. Lock: 31,584 operation keys (G2 row). Test block: **10,725
  invertebrate operations, 6,458 stations, 6,043 one-km location clusters**. 9,585 operations (89.4 %) have a diatom
  operation at the same station within ±90 days. These counts come from the lock keys and station metadata only, as
  in the round-3 plan §1.4.
- **Chemistry:** the pull started 2026-12-07 16:09 EST (`scripts/data/bioassess_f_pull_chem.py`; registry row
  `4fb75d154d6f`; 11,597 stations; 96 `station_pc` and 4,872 `analyse_pc` blocks). No French chemistry value has
  been read. G3 runs on completion (`scripts/eval/bioassess_f_g3.py`, counts only).
- **UK-design predictions:** the 15 references, #7, #8, both #8 members and `ma_zs_noregion` are stored, unscored, as
  703 files. Content hash `f4a6913ef5503aab3ae09f39d056729dbeb2735790b1cabbc34bb75c9ca6b1be`; newest file
  2026-11-11 19:31.
- **No French development number exists.**
- **Licences recorded on 2026-12-07** in `docs/licenses.md`:
  - **MEMLM code** (Zenodo, CC BY 4.0);
  - **TabPFN v2 weights:** verified permissive, with its Section 10 obligations (§6.3);
  - **TabPFN-2.5 / 3.5:** comparators only, not downloaded.

## 1. Candidates and the confirmatory family (rulings B: P1, ensemble and P2 GO; part 2: C2, FIC)

**1.1 Two confirmatory candidates per track.**

| Track | C-single (novel model) | C-ens (ensemble, second candidate) |
|---|---|---|
| F-A, F-T | The **two-assemblage** BioSet-MA configuration with the higher stamped selection score (protocol §9.5; ties as stamped): #2 `ma_full`, or #3 `ma_full_rc` (eligible only if it passes G7). #1 `ma_inv` is the signature switch only (route file §2.1). #5 is dropped (C2) | #6 `ens_f` = mean(one BioSet-MA member, RF[c+ctx], TabPFN v2; §6.3). The member rule is as stamped but **restricted to #2 / #3** |
| F-Z | #7 `ma_zs`, fixed (P2; no choice between #7 and #8) | #8 `ens_zs`, as stamped |

- The switches #1, #4′, #9 and #10 (§2) are never candidates. The FIC route needs the candidate to read both
  assemblages.
- **G6, amended:** the "best single comparator" now includes `lgbm_full_tuned` (§3). If G6 fires on F-A, C-single
  has no candidate on F-A or F-T, and those cells leave the family.
- The new F-Z kill rule is in §5.

**1.2 The family.**
- Up to 3 tracks × 6 targets × 2 co-primary metrics × 2 candidates = **72 tests**, Holm at α = 0.05.
- Only cells that are confirmatory under §4 (A3) and pass the stamped 650-cluster floor enter. The realised family
  size *m* is the number of entering cells, fixed at G4 from masks and never changed afterwards (rulings §2.2).
- One-sided rule as stamped: p = the two-sided paired location-cluster bootstrap p (B = 10,000) if Δ > 0, else 1.
- **The M5-F scorer `scripts/eval/bioassess_f_final.py` does not exist yet** (`ftestlook.SCORING_ENTRY` names it).
  It must carry unit tests showing that:
  - a cell with Δ ≤ 0 is never Holm-rejected;
  - no "First-in-class" or "Above" label is issued with Δ ≤ 0 (the review W8 check, done for M5 and M5-X on
    2026-12-07).

**1.3 Decision table.**
- Rows 1–5 as stamped, applied per candidate. Row 1 needs every listed comparator beaten (§3).
- **Route** (FIC.1, fixed in the route file): **first-in-class** for every labelled cell.
- **C-single** labels read "First-in-class (M5-F, track, metric), SENTINEL-Biota (arm BioSet-MA), single model".
- **C-ens** is labelled "First-in-class as ensemble (M5-F, track, metric)" only if row 1 holds **and** its paired CI
  lower bound is above 0 against both matched controls `fxr_noset` and `fxr_swap` (§3.4; A5 / X8).
- **The signature sentence** ("using the joint invertebrate + diatom signature") is added only if the candidate beats
  its signature switch at the look (#1, or #10 for F-Z; paired CI lower bound > 0 on that cell; route file §2).
  Otherwise the label says the second assemblage's contribution was not shown.
- Every label carries the stamped disclosure sentences. C-ens labels also carry the TabPFN v2 attribution of §6.3
  wherever its Section 10 applies.

## 2. What is novel, what a tuned GBM cannot use, and the switches (A4; FIC.4)

**Ecological signature (FIC.4): S1, the joint benthic macroinvertebrate + diatom assemblage of one sampling
occasion**, read as two sets of present taxa with lineage-shared embeddings. No published chemistry inference has used
it (novelty check). The per-cell table of route, signature, why a tuned GBM cannot exploit it, and switch is the route
file.

**Claim, P1.** At France scale (about 260–300k training rows per fold including the UK), the candidate extracts
chemistry signal that `lgbm_full_tuned` cannot, though that GBM gets every training row and identical blocks. The
candidate's three features:
- attention over the **present taxa of two benthic assemblages**;
- **lineage-shared** taxon embeddings;
- one representation **shared across about 15 analytes and two time windows**, trained on incomplete multi-target
  labels.

Evidence that motivated it, post hoc and descriptive, on the spent M5-X X-U block:
- BioSet alone had a higher test `r2_anomaly` point estimate than every non-SENTINEL comparator on 5 of 6 targets
  (rows in `M5_results_backlog.md` entry 1).
- It trained one multi-target model on the 48,356 UK rows that carry any target (`64b3dc9940fc`). Each per-target
  comparator used only its own target's rows (23,665–48,011 for the "same" variants; `9cae0551629a` …
  `ab5948a31741`).
- The 60k comparator cap never bound (rulings part 2, **D2**, erratum to A4; round-3 plan §3.6, corrected).

**Claim, P2 (F-Z).** Lineage-shared embeddings, an unknown-source token and an episodic region token let a UK-trained
model use French taxa that have no UK column, and adapt to an unseen network from its unlabelled communities.

**Switches.** Seed 0, all folds, reported whatever they show. The signature switches #1 and #10 also run **at the
look** (seed 0, descriptive) for the signature-sentence rule of §1.3:

| Configuration | Switches off | Rule (the wording changes, not eligibility) |
|---|---|---|
| **#1 `ma_inv`** (stamped; now the **F-A / F-T signature switch**, not a candidate) | The diatom modality (S1) | **K-DIA:** #1 ≥ #2 − 0.002 on the selection score → the "two assemblages" claim is withdrawn on development; the look rule of §1.3 decides the label sentence |
| **#10 `ma_zs_inv`** (new; the **F-Z signature switch**) | The diatom modality of #7 (UK-trained, otherwise identical) | As K-DIA on the UK-design score; the look rule of §1.3 |
| **#4′ `ma_full_noattn`** (replaces #4 `ma_full_coh`, which has produced no number, so protocol §9.3 allows it) | Taxon–taxon attention | **K-ATT:** #4′ ≥ #2 − 0.002 → the attention claim is withdrawn |
| **#9 `ma_full_st`** (new) | Multi-target and multi-window sharing | **K-MT:** #9 ≥ #2 − 0.002 on the F-A selection score → the sharing claim is withdrawn |
| #3 `ma_full_rc` (stamped) | Region context | G7 as stamped |
| `ma_zs_noregion` (stored, UK design) | Region context in F-Z | Reported next to #7 |

- **#4′ specification.** #2 with each modality encoder's two self-attention blocks replaced by a per-token two-layer
  MLP of the same width (GELU). Pooling is the abundance-weighted mean ⊕ the unweighted mean of the token states
  (DeepSets). The fusion layer over modality vectors, tokens, heads, data and training recipe are all unchanged. The
  parameter count is within ±15 % of #2 (widen the MLP if needed), and it is recorded.
- **#9 specification.** #2 with heads and loss restricted to the six F-A primary ±30-day targets (no auxiliary
  analyte, no prior-365-day window). It is scored on F-A only.
- **Configuration cap: 8 → 9:**
  - #5 `pfn_hybrid` is dropped (C2). It never produced a number, so it is not counted (protocol §9.3).
  - #4 is replaced by #4′.
  - #9 and #10 are added.
  - The nine counted configurations: #1, #2, #3, #4′, #6, #7, #8, #9, #10.
- **Code changes after the stamp** (M5's own modules; nothing shared):
  - `ftrack.CONFIGS` and `CONFIG_CAP`;
  - `HOLM_FAMILY` 36 → 72 (asserted by `ftestlook`);
  - the 5 references to `ma_full_coh`;
  - removal of `pfn_hybrid` from the runners.

## 3. Comparators and mechanical parity (A4, A5)

**3.1 Rows: no row cap the candidate does not share** (A4 parity rule; it stands as corrected by D2. In M5-X the
60k cap never bound; in France, French plus UK labelled rows can exceed it).

| Comparator | Rows |
|---|---|
| LightGBM (yaml) and `lgbm_full_tuned` | Every labelled training row of the fold's pool |
| RF and multi-output RF | Every labelled training row. Each tree draws a bootstrap of min(n, 60,000) rows (`max_samples`). This is a per-tree sample size, not a row cap: the forest draws from all rows. It replaces the stamped 60,000-row subsample. Disclosed |
| MEMLM and MEMLMc (authors' code, §3.3) | Every labelled training row, at published settings |
| WA-PLS2, kNN-MAT (every assemblage variant), bio.infer, index regressions | Every labelled training row, as stamped |
| TabPFN | §6 (context limit by method design, disclosed) |

**3.2 Parity log (A4).** For every fold, track and target, the scorer and the development runner assert and log, for
each comparator against the candidate:
- the training-row count;
- the column-block list: community, diatom, context, pool prevalence, auxiliary out-of-fold features;
- the label-construction id.

Any difference other than the declared method limits stops the run.

**3.3 New named comparators.**
- **`lgbm_full_tuned`: the strongest simple baseline (A5).** LightGBM 4.7.0 on all rows. 24 settings: the yaml `gbm`
  setting, plus 23 seeded draws (seed 20261207) over:
  - `num_leaves` {31, 63, 127, 255};
  - `learning_rate` {0.02, 0.05};
  - `min_child_samples` {10, 20, 50, 100};
  - `colsample_bytree` {0.1, 0.2, 0.3, 0.5};
  - `subsample` {0.7, 0.8, 1.0};
  - `reg_lambda` {0, 1, 10};
  - objective {L2, Huber}.

  Tuning, per target × window, on the fold's training rows only:
  - inner 3-fold CV grouped by fold group;
  - early stopping on L2 (100 rounds, at most 5,000 trees);
  - selection by mean inner L2;
  - refit on all training rows with n_trees = round(1.1 × the mean best iteration).

  Input variants are as stamped for item-6 learners (diatom block, context, pool prevalence, auxiliary out-of-fold
  features), chosen per target on French development, seed 0. The 24 tuning settings are counted on the comparator
  side. The same specification already runs in the K-GBM check (`scripts/eval/bioassess_r3_parity_kgbm.py`).
- **`lgbm_full_tuned_2a`: the tuned GBM given the same inputs and the same new signal (FIC.3).**
  - It is `lgbm_full_tuned` with the input set **fixed** to the two-assemblage block: invertebrate and diatom
    Hellinger features (diatom features missing where no diatom operation is attached), plus the context and
    pool-prevalence columns the candidate receives. It is not chosen per target.
  - Same tuning; F-Z version trained on UK rows only.
  - It is a listed comparator of every cell, so the candidate must beat the GBM that sees S1.
- **MEMLM from the authors' code.** Zenodo record 13138593 v1.0.0, archive sha256 `b6c55497…28dd42`, CC BY 4.0,
  recorded in `docs/licenses.md` on 2026-12-07.
  - The archive is untrusted third-party code. It is read before use, run with `python -I` from a separate
    directory, and never imported into `sentinel`.
  - Our existing reimplementation is kept only if its predictions correlate r ≥ 0.95 with the authors' code on one
    UK-design fold for every target. Otherwise the authors' code is the comparator of record.
  - Input form (raw abundance or Hellinger): the lead's D-4 ruling stands.
  - This replaces the stamped sentence "no fidelity check against the authors' results is possible": the code now
    exists and has been opened.
- **MEMLMc.** The published GloVe taxon-embedding variant (raw abundance + GloVe summary), run from the same archive
  at its published settings. Added under ruling B, M5 ("after its licence is verified and recorded"): the licence was
  verified (Zenodo metadata `cc-by-4.0`, opened 2026-12-07) and recorded (`docs/licenses.md`, sha256 `e44cdba8…`).
  It is the closest published learned-taxon-embedding method, so it is a listed comparator for every C-single cell.
- **Cost gate (MEMLM and MEMLMc).** Both are measured on one UK-design fold and target first. The measured
  six-thread job-hours for all cells go to the lead **before any candidate validation number**. Lead ruling D-4
  stands: never a cheaper tree count under the MEMLM name. If the lead rules the cost out, the comparator is "not
  compared, with reason: cost" (ruled before any candidate number), and WA-PLS2, kNN-MAT and bio.infer remain the
  published comparators of record.

**3.4 Matched controls for C-ens (A5 / X8)**, the analogue of M5-X v11 item 1, defined by rule from the frozen
`ens_f` / `ens_zs`:
- `fxr_noset` (`fzr_noset` for F-Z) = the mean of the ensemble's baseline members (leave-BioSet-MA-out);
- `fxr_swap` (`fzr_swap`) = those members plus the best listed single baseline that is not a member, by
  development selection score (likely `lgbm_full_tuned`).

Both are listed comparators and also the X8 controls of §1.3.

**3.5 Not compared, with reason** (recorded in the comparator table before any candidate number):
- the French random-forest diagnostic tools (Mondy & Usseglio-Polatera 2013, *Sci. Total Environ.*
  461–462:750–760; Larras et al. 2017, *Sci. Total Environ.* 586:1101–1112; bibliographic records opened
  2026-12-07): they predict impairment probability per pressure class, not continuous chemistry, and have no
  re-runnable code;
- GJAM, as stamped.

TabPFN-2.5 and 3.5 **are** compared, as comparators only (§6.1, C2).

**3.6 A5 and FIC.3 summary.** The route of every cell is first-in-class (route file). No published method exists for
the exact task, so the route removes no comparator. The published **single-assemblage** methods that run on our inputs
remain applicable baselines, so the bar is not lowered:

| Role | Comparators |
|---|---|
| Published methods re-run from code we opened (applicable baselines) | WA-PLS2, kNN-MAT, MEMLM, MEMLMc, bio.infer 1.3.6, and TabPFN v2, 2.5 and 3.5 (§6) |
| Tuned GBM with the same inputs and the same new signal | `lgbm_full_tuned_2a`, and `lgbm_full_tuned` (variant chosen on development) |
| Matched baseline-only ensembles | `fxr_noset`, `fxr_swap` and the stamped baseline ensembles (§8 item 7, now with `lgbm_full_tuned` eligible for "the three strongest singles") |

Every C-single cell must beat all of these, row 1. Every C-ens cell must beat all of them **and** both matched controls.

## 4. Committed effect (A3) and planning power at icc = 1.0 (written before any power table)

**4.1 Committed effect: Δ = 0.02,** in pooled R² and in `r2_anomaly`, for every track and target. Justification:
- **(i) It is the stamped smallest effect of interest** of M5-F (protocol §10), fixed 2026-11-10 before any French
  data existed.
- **(ii) Spreads already measured in this project.**
  - The ensemble gains that earned M5's Test A labels were +0.0128 to +0.0239 pooled R² (`f4cff5c4203f`,
    `f2bdd7fa8b7d`, `5abdb6ddf0c2`). Those correspond to 1.5–2.2 % RMSE (`bioassess_test_results.md`).
  - The M5-X labelled cells beat their matched controls by +0.0186 to +0.0540 `r2_anomaly` (rows in
    `M5_results_backlog.md`).
  - 0.02 is the size of the smallest gain this project has labelled: about 2 % RMSE.
- **(iii) Published gap.** Machine-learning transfer functions beat WA-PLS by 6 % RMSEP (SWAP pH) to 22–50 % (larger
  sets), under random CV only (Sun, Holden & Birks 2024, [opened M5]). Random CV overstates skill under spatial
  autocorrelation (Telford & Birks), so the smaller, blocked, project-measured spread anchors the commitment.

**4.2 A2 balanced estimand: none declared.** France is an existing reserved block (reserved 2026-11-10), and A2
applies to new round-3 blocks only, so the stamped row-weighted estimand is kept. Inference is the stamped paired
cluster bootstrap over 1-km location clusters, B = 10,000.

**4.3 Planning MDE at icc = 1.0.** Computed at G4 from availability masks only, in `power_f_v1.json`, by a script that
logs it.

MDE(t, k, μ) = M(72) × SE_anchor(t) × √(2,149 / n(t, k))

- M(72) = z(1 − 0.05/144) + z(0.80) = 4.233. The maximum family size is used, which is conservative.
- **n(t, k)** = the number of test location clusters with a label for target *t* in track *k* under the stamped
  pairing and window rules. Each cluster counts once: icc = 1.0, so the units are the sample size.
- **SE_anchor(t)** = (CI high − CI low) / 3.92 of the realised M5-X X-U confirmatory row for the same analyte. This is
  a cluster-bootstrap SE at 2,149 clusters:

  | Analyte | Row |
  |---|---|
  | pH | `4e68012cf38c` |
  | conductivity | `938518145c42` |
  | chloride | `9d8e98fa29b0` |
  | nitrate-N | `222a5f5f336c` |
  | ammonium-N | `5794448dd2b4` |
  | orthophosphate-P | `d7a178c7a610` |

  Targets with no X-U analogue take the largest of these six anchors (conservative): total P, suspended solids, DO
  saturation, BOD5, and the prior-365-day statistics of BOD5 and DO. The other prior-365-day statistics use their
  analyte's anchor.
- The same anchor serves both co-primary metrics. No pooled-R² anchor exists on a comparable block without new
  computation on spent test rows.

**Rule (A3, applied per cell as rulings part 2 D1 and G4 direct).**
- A cell (track × target × metric) with MDE > 0.02 is **descriptive only**. It is scored and reported, never labelled.
- A track with no confirmatory cell is descriptive.
- The cell's route (first-in-class) is unaffected: descriptive cells keep their route and carry no label.
- **Sensitivity, reported and never decisive:** the anchor inflated by √(3.78 / r(t)), where r(t) is French test
  operations per labelled cluster. This allows for X-U's 3.78 rows per cluster against France's fewer.

**4.4 What this implies (illustration only; nothing is fixed until G4).** With 1-km clusters, 6,043 test clusters
before pairing, and the anchors above:
- **At 50 % pairing** (about 3,000 clusters), only ammonium and orthophosphate fall at or below 0.02. MDE ≈ 0.019 for
  both; conductivity ≈ 0.027, nitrate ≈ 0.023, pH ≈ 0.030, chloride ≈ 0.046.
- **At 100 % pairing**, four do: orthophosphate, ammonium, nitrate and conductivity.
- **The A3 rule will probably shrink the family to a few nutrient cells.** That is the honest consequence of
  committing 0.02 at icc = 1.0.

## 5. P2, zero-shot F-Z (rulings B: GO)

- **Candidate:** #7 `ma_zs`, as stamped:
  - trained on the UK allowed rows only, with no coordinates;
  - pool prevalence from the UK pool only;
  - source-token dropout;
  - region context from unlabelled French test-region inputs at prediction, disclosed and identical for all models.
- **C-ens:** #8 `ens_zs`, with `fzr_noset` / `fzr_swap` (§3.4).
- **Selection:** none; §1.1 replaces the "higher of #7 and #8" rule.
- **New kill rule.** If #7 is more than 0.02 below the best single UK-design comparator, on the stamped selection score
  over the final F-Z targets, on ≥ 2/3 of those targets, there is no C-single on F-Z. The UK-design scores are computed
  after G4 from the stored predictions (protocol §9.5).
- **The stamped F-Z label conditions stand:**
  - the transfer condition (the candidate's own CI > 0);
  - the asymmetry sentence (comparators chosen on French development labels);
  - the coordinate-using and coordinate-free comparator input sets.
- **Comparators:** add `lgbm_full_tuned` and `lgbm_full_tuned_2a` trained on UK rows only (§3.3), plus MEMLM and
  MEMLMc on UK rows (cost gate).
- **Signature switch:** #10 `ma_zs_inv` (§2; route file §2.2), on the UK design (seed 0) and at the look (seed 0,
  descriptive).
- **Optional ablation `ma_zs_flat`** (lineage off; about 10 GPU-h on the 19-fold UK design). It is added only by a
  dated entry stamped before it produces any number; it is not in the cap of 9.

## 6. TabPFN, under the user's decision of 2026-12-07 (rulings part 2, C2)

**6.1 TabPFN-2.5 and TabPFN-3.5: comparators only.**
- They are listed comparators for every cell, each on [community] and [community + context], with the input variant
  chosen per target on French development, seed 0, as for the other item-6 learners. Their weights are under
  non-commercial licences (`docs/licenses.md`). No SENTINEL model, no ensemble credited to SENTINEL and no Console
  feature uses them.
- **Environment.** A separate environment with a newer `tabpfn` package, never `sentinel2`. Its `tabpfn` 2.2.1 and
  package versions are pinned in the frozen M5 and M5-X records, and changing them would break their re-verification.
  Setting up the environment is a lead / infra action.
- **Credentials.** Licence acceptance and the token (`TABPFN_TOKEN`) are provisioned by a human, never by an agent.
- **Context size.** Fixed per release by a VRAM test on UK rows (home GPUs 6–7, jobs ≤ 2 h), before any French number.
  It is the method's limit and is disclosed; under A4 it is the only allowed comparator row cap, because it is the
  method's own.
- **Precondition.** No French development fit of a TabPFN-2.5 or 3.5 comparator, and no candidate validation number
  on any track, before the environment and token exist. Until then the comparator table is incomplete (G5). If they
  cannot be provided, the lead rules before any candidate number; there is no silent omission.

**6.2 BioPFN (#5 `pfn_hybrid`): dropped** (C2). It never produced a number and is not counted. Its hybrid controls go
with it.

**6.3 TabPFN v2: an ensemble member, its licence verified permissive and recorded** (the C2 condition).
- **The licence.** Weights `Prior-Labs/TabPFN-v2-reg`, Hugging Face commit `4972a65a…`, sha256 `2ab5a07d…736`. The
  licence is the Prior Labs License v1.1, "a derivative of the Apache 2.0 license" whose only change is an added
  Section 10 (attribution). It has no non-commercial or field-of-use restriction. The model card and `LICENSE.txt`
  were opened on 2026-12-07 and the row is recorded in `docs/licenses.md`.
- **So:** TabPFN v2 2.2.1 stays a member of `ens_f` / `ens_zs` (as stamped) and a listed comparator. Its context cap
  is 10,000 rows (v2's documented limit) if the VRAM test passes, otherwise 6,000; disclosed as the method's limit.
- **Section 10 obligations, binding if an ensemble with a v2 member is ever distributed or made available** (Console,
  SENTINEL-Bench); internal benchmarking is exempt:
  - a copy of the licence;
  - "Built with PriorLabs-TabPFN" on related websites, UIs and documentation;
  - "TabPFN" at the **beginning of the distributed model's name**.
- **Lead's option at the stamp, only then:** replace the v2 member of `ens_f` / `ens_zs` (and of `fxr_noset` /
  `fxr_swap`) by `lgbm_full_tuned`, if the naming clause is unacceptable for a SENTINEL-credited ensemble. The default
  in this file is to keep v2.
- v2 is loaded through `sentinel/models/chemtox/tabpfn_model.load_tabpfn`, the scikit-learn compatibility shim.
  Loading was checked on 2026-12-07.

## 7. Compute (A8)

- **GPUs:** home GPUs **6 and 7**, through `sentinel/core/gpu.py` with `--min-free-mb`. Any idle GPU may be borrowed
  for under 2 h. Never a GPU with another user's process.
- **At most 2 h per job, no exceptions.** BioSet-MA fits run as resumable chunks of ≤ 100 min (protocol §9.1). The
  look is chunked (`ftestlook` units). Data pulls and CPU workers restart in ≤ 100-minute chunks with a maximum chunk
  count.
- **CPU:** ≤ 6 threads per job, ≤ 4 concurrent M5 CPU jobs.
- **G10, amended:**
  - stop and report at 70 GPU-h of BioSet-MA family development (including #10 on the UK design, about 10 GPU-h);
  - stop and report at 1,100 six-thread job-hours of comparator development;
  - stop and report at 1.5 × the look budget written in the freeze candidate.
- **The look adds** the signature switches #1 and #10 and the switch #4′, seed 0, descriptive: about 12–20 GPU-h.
  TabPFN-2.5 / 3.5 run on GPU inside their separate environment, under the same lock helper and job limits.
- **Disk:** floor 60 GB, M5-F data cap 5 GB (as stamped). The MEMLM archive is 6.3 MB.

## 8. Order of work after the stamp

1. **Code, with tests, no numbers:**
   - `assert_round3_stamped()`;
   - the configuration and Holm constants;
   - #4′, #9 and #10, and the removal of #5;
   - `lgbm_full_tuned`, `lgbm_full_tuned_2a`, the RF `max_samples` change and the rule comparators;
   - the MEMLM / MEMLMc wrapper;
   - the parity log;
   - `scripts/eval/bioassess_f_final.py`, with the sign-rule tests and the signature-sentence rule (§1.3).
2. **Lead / infra, in parallel:** the separate TabPFN-2.5 / 3.5 environment, plus the human-provisioned token (§6.1).
3. **G3** (counts) → **G4** (the lead's stamp of the split file, the codes tabulation and `power_f_v1.json` computed
   by §4.3).
4. **MEMLM / MEMLMc** fidelity and cost probe → the lead's cost ruling.
5. **Comparator development table per track (G5).** French development, seed 0, including TabPFN v2, 2.5 and 3.5.
6. **Candidates and switches** (#1, #2, #3, #4′, #9; #7 and #10 scored on the UK design), then seeds 1–2 of the
   confirmatory candidates and members.
7. **Freeze candidate** → independent pre-test review → commit and push (the user's standing OK, part 2 C1) → lead
   FREEZE → single look (chunked). The human Scopus/Scholar novelty pass is done before any first-in-class wording
   leaves the repository.

## 9. Pinned files (sha256 and mode at writing, 2026-12-07, revision 2)

`pfn_hybrid.py` stays pinned below only as the state of the code when #5 was dropped; nothing will run it.

| File | sha256 | Mode |
|---|---|---|
| `docs/preregistration/bioassess_f_protocol.md` | `480c765fb3f783b2d441f6aaeec6e6d263d42b9ccf15b2515fe23f9ef1ef099e` | 444 |
| `docs/preregistration/bioassess_f_lead_rulings.md` | `8d96e3c04ccf4c7beb0e22beff5c6733a50a079140219a9420431bbeecefb3bf` | 444 |
| `docs/preregistration/bioassess_f_deviations.md` | `25bfdaa2f2cea1c639c1d1be241eef05bbcfa29e1c125d7baa6e6d6df5d93775` | 444 |
| `docs/preregistration/bioassess_f_lock.json` | `671e54ba3e4cfb3ae5ecde529331ecec6643ed42741128a1130732c3a192e316` | 444 |
| `docs/preregistration/bioassess_f_codes.json` | `5a881722d0e0b603a1812c29e51b0b235700df27f98c0de6542c4d6637bb7348` | 444 |
| `docs/preregistration/bioassess_f_comparators.md` (writable; round-3 settings live here, §3) | `d6bbfde4d6b6934894bfc7eb0c2d7f7777b234c4d05831c554e003aba72fbe53` | 664 |
| `docs/preregistration/bioassess_f_doc_fetch_log.md` (writable; post-stamp append, plan §3.4) | `531745ba3cd7731f6e3c11ef3b4fbacb32f29091c58ea8fa6635d86ad1d600a7` | 664 |
| `docs/plans/round3/ROUND3_BRIEF.md` | `945273c0af98eff07d40229eb721eecc8625b53d10d6f5241c2260281ad50b10` | 664 |
| `docs/plans/round3/LEAD_RULINGS_ROUND3_20261207.md` | `d27480bd9ca6631da200f2227b362c9f95c590e92a8344e53e9328739e9bd928` | 664 |
| `docs/plans/round3/LEAD_RULINGS_ROUND3_20261207_part2.md` | `33054bbac5b0a8604919ef5cdd1bc7c8bdd9d213033452612c81ec650a646545` | 444 |
| `docs/preregistration/bioassess_round3_route.md` (stamped together with this file) | `2d6c19e3c248c14b762286a79f9efb14a69ea3bb077e90a0f4b2da9f1ae50559` | 664 |
| `docs/novelty_checks/bioassess_round3_20261207.md` (FIC.5) | `be554ffd00639d2039a539455ba50e0e0da396bde0cc00776c7177753f6b1fa7` | 664 |
| `docs/plans/round3/M5_round3_plan.md` (with the 2026-12-07 cap correction) | `0c4eab70d35ab4a8837936f9769b8c160464a4d6e2a6d0ce8d722e6b65199594` | 664 |
| `docs/plans/round3/M5X_lead_record_corrections.md` | `2bed2362aeb6b98d5146d41834bb79142e4bb6285d287ac0f2d0b04d2de4f291` | 664 |
| `docs/plans/round3/M5_results_backlog.md` | `dda06250d6a73e0fda7ca627b2d708f32f157d0bff2ec64e09c8b471e9f936aa` | 664 |
| `docs/licenses.md` (MEMLM and TabPFN rows added 2026-12-07) | `12ed35f10d8cca9a30e2d4590bbe6e5e65a3b11981fbc86e9769a1cb3d267096` | 664 |
| `~/.cache/tabpfn/tabpfn-v2-regressor.ckpt` (TabPFN v2 weights, Hugging Face commit `4972a65a…`) | `2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736` | 664 |
| `sentinel/models/bioassess/ftrack.py` | `3468551a77f48f265a6db8426b4a25126ca0d0e35ad873ffabe98809dab25732` | 664 |
| `sentinel/models/bioassess/fdev.py` | `d3d710d13700898fdddc07088a3244e02894dca90ce041fc850aa0549024596a` | 664 |
| `sentinel/models/bioassess/fdata.py` | `c2ee447740373c663a3a4ac00054cf6714a4162c00bc7a7e9a7eb741f50a22bb` | 664 |
| `sentinel/models/bioassess/bioset_ma.py` | `3629f101b3d87a2f01817e7b6b1b51584ee2ea26f1665d0b89f50255606604a7` | 664 |
| `sentinel/models/bioassess/pfn_hybrid.py` | `ffeefb14d0ef74a1fcb17f68698154a40560f9c6238b2e2acaa7c8bcc1b80de2` | 664 |
| `sentinel/models/bioassess/ftestlook.py` | `871f4a7473ac75427714d8cf6aa3e8ab506ab6ca97a5af35f38a98a1dcce1633` | 664 |
| `sentinel/models/bioassess/fevents.py` | `04473be0f1db60433882a1b4fa59ec25aef19c7ce2bfab091e47ec4a65f1c4bd` | 664 |
| `sentinel/models/bioassess/xdev.py` | `85fd05f9d670b3483b0f669ed07da6ca756ff740215d969243f456d11a0abe89` | 664 |
| `sentinel/models/bioassess/data.py` | `a09d9e9daeccaa1508555d9943e0613c76f404103f84c1028930c0b79d122853` | 444 |
| `sentinel/models/bioassess/evaluate.py` | `a2071dfa1bf37a2b428404d54db0728f512febe57f79eff0cf90a21a36df96d8` | 444 |
| `sentinel/eval/events.py` | `4279d2427d777405ce1cb140cab995567a8086fee5fd4776950e4de1065954ae` | 444 |
| `sentinel/core/gpu.py` (live; differs from the M5 / M5-X frozen copies `a2c79b40…`, infra only, rulings B) | `2a10c92c2c19f720849b022f9a86cfb897f73e98dddfbf24a301ee12d84fa1de` | 444 |
| `configs/bioassess/baselines.yaml` | `bfc4e86b99f045540cdaf5c5af18cac6db3fb3cd1288a3534df3559f8059011a` | 444 |
| `configs/bioassess/bioset.yaml` | `e7ceb31d0755d0a1e9a357279833da445cb4b96d9d712a403412c9f000730806` | 444 |
| `scripts/data/bioassess_f_pull.py` | `1de26486ae21e16dadf3e3d3b00faf5e78f1183f8acd0ed771dee6f4b5c30e2d` | 664 |
| `scripts/data/bioassess_f_pull_chem.py` | `a78a28f697acec9a74ee1193674ffafa27eacab94d754d4c0103e73c28791a94` | 664 |
| `scripts/data/bioassess_f_pull_chem_loop.sh` | `60edef59bd15e15f00e329205633a69e32817355a1a4a1612f080d21a606cf2d` | 755 |
| `scripts/eval/bioassess_f_g3.py` | `fb41e23d6e2b40cb21585c87c825abb0fa4cd7653f36728febf024098ebdcadc` | 664 |
| `scripts/eval/bioassess_f_ukdev.py` | `50642480630e394ba4fd2c380cfd80ee4f387531e2436fe8926432066e0b546d` | 664 |
| `scripts/eval/bioassess_r3_parity_kgbm.py` | `3db53e61593def95a674ea89570f2aff4dcba582e4e9d2f84379b62a3de242f0` | 664 |
| `scripts/eval/bioassess_r3_parity_kgbm_loop.sh` | `a12fc216cd47f7908df64d291150b9b1014052b5291ccace4c126d1920bf1192` | 755 |
| `scripts/eval/bioassess_r3_cap_counts.py` | `a04952532f01fc6cfe0dfb8d2d0200a51661874bd425c79e093ea08575228778` | 664 |
| `sentinel_data/raw/memlm_zenodo_13138593/MEMLM-v1.0.0.zip` | `b6c55497857449b0a6d38f6d75b751b77bff7f1ce6cc75d36f1384f32728dd42` | 444 |
| UK-design stored predictions, `sentinel_runs/bioassess/f_track/ukdev/pred/` (703 files, content hash) | `f4a6913ef5503aab3ae09f39d056729dbeb2735790b1cabbc34bb75c9ca6b1be` | — |

## 10. Registry rows this file relies on

| What | Rows |
|---|---|
| M5-F stamp, pull, deviations and gates | `f87159c7dc1d`, `09ffb9f65ff0`, `1be86917490c`, `d2a5980b16df` |
| Step-C start | `4fb75d154d6f` |
| Cap counts | `3f15c0c43c03` … `64b3dc9940fc` (experiment `bioassess_round3/cap_counts`) |
| M5-X anchors and evidence | `4e68012cf38c`, `938518145c42`, `9d8e98fa29b0`, `222a5f5f336c`, `5794448dd2b4`, `d7a178c7a610`, and the rows of `M5_results_backlog.md` entry 1 |
| M5 Test A | `f2bdd7fa8b7d`, `5abdb6ddf0c2`, `f4cff5c4203f` |

## 11. What this file does not do

- It reads no French label value, and it adds no French or UK development number.
- It does not change the lock, the folds, the labels, the metrics or the look.
- It does not re-open M5 or M5-X, and makes no claim from the K-GBM check.
- It does not let any SENTINEL model, credited ensemble or Console feature depend on non-commercial weights (C2).
- It does not use SPEAR without a recorded licence.
- It does not change a route after any validation number (FIC.2).
- It does not edit any stamped or frozen file.
