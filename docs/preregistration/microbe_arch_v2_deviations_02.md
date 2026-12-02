# M3 architecture round v2 — deviations file 02: the added EA family (track H3) under design A

**Date:** 2026-11-14 (written 07:30 UTC, after lead authorisation of 2026-11-14 to draft it; log E35, E36)
**Author:** M3 (SENTINEL-Microbe)
**Status:** DRAFT, proposed. Not in force until the lead stamps it with a registry row of experiment
`microbe/prereg_snapshot` whose `extra.sha256` maps `docs/preregistration/microbe_arch_v2_deviations_02.md` to this
file's sha256 and whose `extra.written_by` is "lead" (rulings L3, D11). Until that row exists **nothing in §5 runs:
no ENA pull, no Zenodo fetch, no label download, no file acquired.** Once stamped the file is never edited; a
correction is file 03.

**Releases:** EA

(Key `EA` only. This file does **not** release H4 — see §4.1 — and does not touch D2, GAS, slot #6 or slot #8.)

---

## 0. The power limit, first

H3 compares NEON-trained models on England river-biofilm samples by Spearman ρ against the EA 3-month-mean
chemistry, with a cluster bootstrap over the 22 anonymised letter groups (M3E §4; amendment §9.3). Its power is
set by the number of groups and by how strongly samples cluster within a group, neither of which an architecture
can change. Label-free arithmetic (counts from `ea_partition.json`: 1,643 grouped runs, 22 groups of 14–135 runs,
size-weighted mean group 86 runs; about 1,620 runs link by id, E4), SE(ρ) = (1 − ρ²)/√(n_eff − 3) at ρ = 0.2,
Holm over 8 determinands (two-sided α = 0.00625, z = 2.73) at power 0.8 (z = 0.84), paired SE(Δρ) = SE(ρ)·√(2(1 − r))
where r is the correlation between the two models' ranks:

| intra-group correlation (ICC) | design effect | n_eff | SE(ρ) | MDE Δρ, r = 0.8 | MDE Δρ, r = 0.5 | smallest ρ detectable against 0 |
|---|---|---|---|---|---|---|
| 0.02 | 2.7 | 598 | 0.039 | **0.09** | 0.14 | 0.14 |
| 0.05 | 5.3 | 307 | 0.055 | **0.12** | 0.20 | 0.21 |
| 0.10 | 9.5 | 170 | 0.074 | **0.17** | 0.27 | 0.28 |
| 0.20 | 18.1 | 90 | 0.103 | **0.23** | 0.37 | 0.38 |

The amendment's §9.5 figure, "minimum detectable Δρ about 0.07–0.25", is the r = 0.8 column of this table over
ICC 0.02–0.20; the r = 0.5 column is 0.14–0.37. The ICC is unknown now and is **bounded label-free before any
label is opened**, from the group clustering of the models' own predictions (§5.3).

**What H3 can show at this power.**
- Whether NEON-trained models **transfer at all** to a second national network: a per-determinand ρ of about
  0.2–0.3 or more is detectable against zero. A transfer failure (ρ near 0 with a narrow interval) is also a
  clear result.
- A **large** advantage or disadvantage of a NEON-frozen SENTINEL model against the published genus-abundance
  recipe (Warren et al.) or the tier-0 references: Δρ of roughly 0.1–0.25 or more, depending on ICC.

**What H3 cannot show.**
- It cannot separate SENTINEL candidates from one another. On NEON development the leading ten configurations
  sit within 0.022 of mean R² (E35); differences of that size translate to Δρ far below any row of the table.
- It cannot support a SOTA label on a determinand whose Δρ against **every** comparator (ruling B3) is below the
  realised MDE. A Δρ interval such as [−0.10, +0.30] is reported as **"not separable at this power"**, never as a
  tie, a win or a loss.
- It does **not** enlarge the development set and does **not** move the NEON development ceiling: EA labels are
  evaluation data only (M3E §6; ruling I-01: EA-dev labels are never scored in any look; H4, the only design that
  trains on EA rows, is not run — §4.1). H3 measures whether the ceiling is portable; it does not raise it.

**Pre-declared consequence of the power limit (fixed here, before any label exists).** For each added
determinand the ids freeze (§5.3) records the label-free MDE(Δρ) at the bounded ICC and r = 0.8. A determinand
whose MDE(Δρ) exceeds **0.20** is **descriptive for every Δρ comparison** and leaves the Holm family before the
label file is downloaded; its ρ against zero is still reported with its interval. If fewer than 2 determinands
remain confirmatory, the added family is reported as descriptive in full and H3 makes no comparative claim. This
judgement is made from counts and predictions alone and is checkable from `microbe_ea_ids.json`.

---

## 1. Why this file exists: the motivation, with its numbers

The stamp of 2026-11-10 (row `421854a9d225`) did not release the added EA family (§9) or H4 (§10); ruling §4 of
`microbe_arch_v2_lead_rulings.md` says each needs a reviewed and stamped deviations file that "restates §9.3–§9.6
and §10 for design A with the thresholds and power of section 2.5", plus an M3E single-look guard with the
campaign rule-7 hardening, independently reviewed. This file is that restatement for H3. H4 is not proposed (§4.1).

**The reason to run H3 now is not "more data". It is that the NEON development task is saturated at a ceiling
that is between-region contrast, and only a new set of regions can test whether what the models learned is
portable.** The evidence (log E35, registry rows of `microbe_phase1_cv` and `microbe_arch_v2_cv`, split
`neon_dev/lodo_cv`, parsed `experiment` field, superseded rows dropped):

- 45 configurations have a full 8-target development table on family P. The top ten span **0.3026–0.3250
  (0.022 wide)** and include linear, tree, in-context-transformer and set-network families.
- Per-target bootstrap CI half-widths are **0.09–0.21**; per-target top-five spreads are **0.014–0.052**, inside
  one half-width on every target; the per-target winner is a **different model on each of the eight targets**,
  seven distinct models of five unrelated families.
- **`r2_region_median` is negative for every leading model** — Ens[V4-Ridge+V4-XGB] −0.37, V4-XGB[cap 3,000]
  −0.40, V4-XGB[+DOY+location] −0.44, V4-MR −0.45, TabPFNv2[V4-CLR] −0.49, XGB[genus-CLR] −0.54 — and on family
  G likewise (−0.29 to −0.54 for every model above 0.30). Within a held-out region no model beats that region's
  own mean; `r2_anomaly` is 0.18–0.22. **The pooled 0.32 is between-region contrast, not within-region skill.**
- Adding 517 events of the same network (`lodo_x001`) moved the tables by +0.01.
- Family G (GEO-8) shows the same shape: after lanes f and g, V4-MR 0.376, V4-XGB[cap 3,000] 0.370,
  XGB[genus-CLR]-Stack 0.357, TabPFNv2[genus-CLR] 0.353, RF[V4-CLR] 0.351, V4-XGB 0.346, Ridge[genus-CLR] 0.346,
  XGB[genus-CLR] 0.345 — eight models of four families inside 0.03.

This finding sits alongside two independent ones of the same family found in the same week by other
workstreams (lead message of 2026-11-14, recorded as given): SENTINEL-Hydro's residual diagnostic found
**S = 0.73 of its error variance common to three unrelated model families** (neural, GBM, physics making the same
errors; the shared part time-varying; static catchment attributes cannot reach it, cross-validated R² negative);
SENTINEL-Lite found that **its ensembling step moves scores by more than the gaps it ranks arms by** (a 1.523-point
swing against a median adjacent gap of 0.297; six of nine arms change position under a defensible alternative
unit). Three workstreams have independently shown that the differences this project has been selecting on are
smaller than the noise in how it measures them. The project owner's directive for a saturated task is to enlarge
or harden the dataset, not to tune against it.

**What H3 is, in that light.** A second national network (ENA PRJEB90117: 1,649 EA/UKCEH river-biofilm V4 runs,
2021–2023, 22 letter groups), different country, different matrix (benthic biofilm, not water-column filtrate),
different label (3-month means, not same-visit grabs). If the models learned between-region contrast inside NEON,
H3 asks whether that contrast is a general community→chemistry mapping that carries to regions of another
country, or a NEON-specific one. Either answer is informative. **What H3 is not:** a route to a higher development
score, a second chance for slot #6, or a licence for another architecture arm (§3).

**NEON RELEASE-2027 (Test-B, 2025 events)** is pre-registered (§7.6; protocol §10.5), arrives on its own (~January
2027), costs no compute and roughly doubles unseen-test power. It adds **no new domain**, so it does not move the
development ceiling and must not be mistaken for the fix.

---

## 2. Disclosures carried into this file

- **E4, repeated here as the lead instructed (E8).** On 2026-11-10 at 15:41:08 UTC, before the rulings file
  existed, M3 streamed the authors' GitHub file `Example_data/filtered_metadata_normal.csv` from `curl` into a
  Python process run with `-I`, kept the first three fields of each row (`ANON_ID`, year, date), printed the row
  count (1,620), four (id, year, date) triples and the count of `ANON_ID` values among the 1,649 ENA
  `sample_title` values (1,620 of 1,620). That file also carries the label columns (3-month-mean TON / nitrate);
  its bytes passed through the process once; no label value was printed, stored, summarised or used, then or
  since. The file was not written to disk. Since the rulings, the only contact with an EA label file has been the
  header check of `water_chem.csv` under L4 (E8: 19 column names, no data row kept).
- **Carried from M3E:** labels are 3-month means at the WIMS point the authors used, not same-visit; matrix shift
  (biofilm vs filtrate); EA has no coordinates, no elevation and no stable site id (ids anonymised per year); the
  letter group is presumed an EA area code and that is an undocumented assumption (M3E §2.5; ruling I-07 applies
  to H4 wording and is adopted for H3 as well: no geographic claim is attached to the letter groups).
- **Licences** (`docs/licenses.md` rows 13–16): ENA data INSDC public; `water_chem.csv` CC BY 4.0 (record
  metadata, `microbe_arch_v2_evidence/zenodo_18668846.json`); the GitHub derived table has no licence and is
  **not used** here — H3 takes TON from `water_chem.csv` (column `TN_oxidised`) as well, a declared deviation from
  M3E §2.1/§2.4 (ruling "H4 label source" extended to H3, so that one label file serves one look).
- The 98 grouped runs dated on or after 2023-10-01 stay in the partition under lead ruling 4b (E3).

---

## 3. What this file does not do

- **Slot #6 is not reopened.** The D1 gate failed on both conditions (rows `0dd1bce4203f`, superseded by the
  format-only correction `f24d408cb4fe`); NicheInvert-S is a clean architectural negative with a diagnosed
  mechanism (variance collapse: SD(pred)/SD(obs) 0.25–0.50 on seven of eight targets; E35). H3 does not score it
  as a candidate (§4.3) and nothing in H3 can rescue or re-evaluate it.
- **No architecture arm is added or licensed.** The models H3 scores are the NEON-frozen M\* and M\*_GEO of the
  §11.1 selection and already-stamped entries; the cap stays 8; slot #8 stays "not run" (E33).
- **No hypothesis, Holm denominator, split, scorer or kill rule of the NEON tracks changes.**
- **No EA row ever enters fitting, tuning, calibration or model selection** (M3E §3; §6).

---

## 4. Restatement of amendment §9.3–§9.6 and §10 under design A (rulings I-01, I-02, A2, I-07, B10, I-08, OQ7, OQ8, B8)

### 4.1 Design A as it applies, and why H4 is not run
- Ruling I-01 rejects designs B and C: EA-dev labels are never scored in any look. Design A is one look on
  EA-test if H4 runs, otherwise "the registered M3E analysis on all 22 groups, unchanged".
- Ruling A2 / OQ6: after the header check, H4 is not run if the label file carries no site key. **The header
  check (E8, `ea_water_chem_header.json`, sha256 `920f90fe…2cdb03`) found 19 columns: one empty name, then
  chemistry determinands and `Water_temp`. There is no site key and no date key.** H4 is therefore **not run** and
  is reported as not run (A2). This file does not propose it, releases no `H4` key, and the label-free ASV files
  of the Zenodo record are **not downloaded** (they served the H4 comparator only).
- Hence **one look, `M3E/test`, on all 22 letter groups**, in which the registered TON analysis and the 8 added
  determinands are scored once, together, under one lead-written freeze `FREEZE_microbe_ea.json`. The choice
  "H4 not run; 22 groups" is recorded in `microbe_ea_ids.json` before any label file is on disk (I-01).
- The §10 text (H4) is therefore not restated beyond this section; §10.2's partition is still written into the
  ids file (it is label-free and already drawn) so that a later file could use it without redrawing.

### 4.2 Determinands and heads (§9.2, unchanged)
| EA determinand (3-month mean; `water_chem.csv` column) | NEON-trained head | Head's family |
|---|---|---|
| total phosphorus (`TP`) | `log_tp` | primary |
| dissolved organic carbon (`DOC`) | `log_doc` | primary |
| conductivity at 25 °C (`Conductivity`) | `log_sc` | primary |
| dissolved oxygen, mg/L (`DO`) | `do` | primary |
| pH (`pH`) | `ph` | GEO |
| chloride (`Chloride`) | `log_cl` | GEO |
| dissolved oxygen, % saturation (`DO_sat`) | `do_sat` | GEO |
| ammoniacal nitrogen as N (`Ammoniacal_N`) | `log_nh4` | GEO |

These 8 form one added Holm family. TON (`TN_oxidised`) → `log_no3` is the registered M3E analysis with its own
registered rule; `Nitrate_N`, `Nitrite_N`, `Orthophosphate`, `SiO2`, the alkalinity columns, `Ammonia_N_unionised`
and `Water_temp` are descriptive only. DO saturation is scored directly against the EA value (no elevation).
Transforms are the NEON heads' (log10 with the protocol floors); the column mapping above is fixed now and
checked against the header file at the ids freeze.

### 4.3 Models (§9.3 under ruling B8; EA model list at most 5, fixed in the EA freeze)
- **Primary model per head:** the NEON-frozen model of that head's family — M\* for the four primary heads,
  M\*_GEO for the four GEO heads — in its EA form: community descriptors off (M3E §3: depth and platform differ),
  context reduced to day of year, a +QMP model replaced by its non-QMP parent (EA has no qPCR).
- **Secondary SENTINEL models, at most three** (list ≤ 5 in all, no spare — B8): `xgb_v4mr` (EA taxonomy by the
  exact-window mapping of M3E §3) where it is not already M\*_GEO; the 150-bp view of V4-XGB; and the §11.1
  runner-up if it is of a different family than M\*. A slot that duplicates another stays empty.
- **Declared change from §9.3: NicheInvert-S is removed from the EA list.** Reason: slot #6 failed its
  pre-declared gate by 0.09–0.25 on every target; a secondary EA score of a failed arm supports no stamped claim
  (B3) and costs one Holm comparison per determinand. The lead may restore it; if restored it is secondary and
  descriptive.
- **Comparators, all trained on NEON only:** the Warren et al. recipe (RF and XGB on genus-level relative
  abundance) under ruling OQ8 — Table 1 hyperparameters with a page reference if they can be transcribed,
  otherwise the full published search space at the published budget; a reduced 60-draw search may be run and
  reported but is not "the published method" and cannot be the comparator behind a label; RF/XGB[genus-CLR], the
  stronger of tuned and untuned as frozen for NEON; tier-0 GlobalMean (NEON training mean) and Ridge[DOY]. EA genus
  labels by exact match of the EA window to the RDP genus of NEON sequences with the same window (read-weighted
  majority; unmatched = unassigned).
- All models are fitted once on all NEON development events of their track (plus the .001 2017–18 rows if the
  track is `lodo_x001`) **after the NEON freeze** and predict every EA sample once. No EA row enters any fit.

### 4.4 Metric and claim (§9.3; M3E §4)
- Primary metric Spearman ρ; secondary pooled R² and group-centred R² (the within-group version is reported
  beside every pooled figure — campaign rule of 2026-11-14, from E35).
- Paired Δρ and ΔR², SENTINEL − comparator, letter-group cluster bootstrap (B = 2,000); a row bootstrap is
  reported but supports no claim (B10 extended to H3: ids are anonymised per year, so a site can recur under
  different ids and rows cannot be clustered).
- **Claim per determinand:** Δρ > 0 against **every** applicable comparator with the group-cluster CI excluding 0,
  Holm over the confirmatory determinands of the added family (§0 fixes which are confirmatory). A label is
  scoped to the track and determinand ("SOTA on NEON → England rank skill for chloride"). Per ruling B4, a
  stochastic candidate must exceed each comparator in each of seeds 0–2.
- Every report states the power limit of §0, the realised MDE per determinand, and the I-02 deviations.
- **Every H3 number travels with this sentence (lead ruling of 2026-11-14, binding):** *H3 tests whether the NEON
  ceiling is portable to a second national network; it adds no development rows and cannot move the development
  ceiling.* H3 is stamped as an evaluation-only transfer test and is never reported as satisfying the project
  owner's directive to enlarge or harden the dataset.

### 4.5 Thresholds and kill rules (§9.6 restated; design-A thresholds of rulings §2.5 noted)
- Fewer than **90 %** of the grouped ENA runs link to the id column of `water_chem.csv` → the added family is not
  run; the registered TON analysis proceeds unchanged. (Counts only, from the I-08 count-only script.)
- A determinand with **< 500** linked labelled samples in the scored block, or **< 10** letter groups with ≥ 10
  samples, is descriptive and leaves the Holm family. Decided from counts, fixed in the EA freeze.
- The design-A thresholds of rulings §2.5 (≥ 300 linked labelled EA-test samples, ≥ 5 EA-test groups with ≥ 20)
  were written for a 7-group EA-test look; with H4 not run and 22 groups scored, the §9.6 thresholds above are
  the stricter ones and apply.
- No frozen NEON model for a head's family (for example GEO not frozen) → that head is descriptive.
- The MDE rule of §0 (MDE(Δρ) > 0.20 → descriptive; < 2 confirmatory → no comparative claim).
- Ruling I-02: scoring TON on fewer than 22 groups, any added comparator and any changed model list are
  deviations from M3E §2.5, §3 and §4 and are declared in every report. Here: 22 groups (no deviation on count);
  the Warren comparators and the list of §4.3 are declared deviations.
- **Firewall:** EA labels, EA-derived tables and EA predictions never leave M3 (M3E §6). M5-X's England track uses
  WIMS independently; the two never exchange rows.

---

## 5. Order of operations after the stamp, with the control at each step

Nothing below starts before the lead's stamp row of this file exists. Steps are sequential; each is logged in
`microbe_arch_v2_log.md` with time, sha256 and counts before the next begins.

### 5.1 Precondition — the M3E single-look guard (code and tests; may be written before the stamp)
`sentinel/models/microbe/testlook.py` has no M3E mode today (checked 2026-11-14: no `M3E`, `FREEZE_microbe_ea`
or EA path in it or in `scripts/eval/microbe_final.py`). Before any EA label is downloaded, an M3E guard with the
campaign rule-7 hardening must exist — its own lead-written `FREEZE_microbe_ea.json`; O_EXCL claim tied to
pid/host; sealed predictions checked against the registry; access closed at sealing; rescore refused;
import-closure code hash covering the EA scorer; data pins for the processed EA units and the label file — with
unit tests, and be **independently reviewed** (rulings §4). Its sha256 and the review verdict go in the log.

### 5.2 Label-free read stream (`scripts/data/download_ea_biofilm.py`; M3E §2.3) — after the stamp and I-11
- ENA R1 reads of the 1,649 runs streamed one run at a time; harmonised 230-bp V4 window after the 515F core,
  EE ≤ 1.0, no N, exact-window dereplication, singletons dropped, ≥ 1,000 retained reads per sample; two views
  (230 bp, first 150 bp); each FASTQ deleted after processing; `df` every 50 runs; stored ≤ 5 GB (expected
  < 0.3 GB). **No chemistry file is touched.**
- Volume: 204.4 M R1 reads (ENA `read_count`, median 119 k per run) ≈ 25–37 GB streamed and discarded. Disk at
  writing: 156 GB free (floor 60 GB; I-11: the stream stops at 60 GB free and is not restarted until the lead
  says so). CPU ≤ 6 threads, one job.
- **Expected wall and bound (declared):** the five runs processed on 2026-11-10 (`processed/ea_biofilm/_parts`,
  13:18–13:19 EST) give ~15 s per run → ~7 h for 1,649 runs; bound 1.5× = **10.5 h**, enforced by a per-job
  watchdog of the kind armed on lanes f and g (E35), after which it stops and reports. Progress: one line per
  50 runs.
- Output: `processed/ea_biofilm/{samples,tokens,sequences}.parquet`, manifest, datasheet (its EA datasheet text
  corrected per rulings §2.5 "H4 label source" — the labels are `water_chem.csv`, not the GitHub table).

### 5.3 The ids freeze — `docs/preregistration/microbe_ea_ids.json`, before any label download
Written once, sha256 logged, mode 0444. Contents, all label-free:
- the ENA run ids passing §2.3, per letter group; the §10.2 partition copied from `ea_partition.json` (EA-dev
  15 groups / 1,094 runs; EA-test 7 groups / 549 runs) with the statement **"H4 not run (ruling A2/OQ6: no site
  key in the header, E8); design A with 22 groups scored"**;
- realised n per group and in total; the six titles in neither partition (`Blank17`–`Blank21`, `D6300`) excluded;
- the **ICC bound**: for each frozen model and head, the between-group share of variance of its EA predictions
  (predictions are label-free), and the resulting design effect, n_eff, SE(ρ) and MDE(Δρ) at r = 0.8 per
  determinand (§0 table recomputed with the realised numbers); the list of confirmatory vs descriptive
  determinands under the §0 rule;
- the fixed column mapping of §4.2 checked against `ea_water_chem_header.json`;
- the EA model list of §4.3 as frozen (≤ 5) and the comparator list.
The NEON freeze (`FREEZE_microbe.json`, lead-written; §11.2 candidate due 2026-11-30) must precede this step,
because the EA predictions that bound the ICC come from the frozen models.

### 5.4 Label download — only after 5.3 is logged
- `water_chem.csv` from Zenodo record 18668846 into its own empty directory outside the repository; size must be
  **309,159 bytes** and md5 **`39cf8a63480a8b1e872e329cc7839a6e`** (pinned 2026-11-10; mismatch → stop, report);
  sha256 computed at download and written into `FREEZE_microbe_ea.json` (OQ7). Read only by the scorer under the
  open claim, with `python -I`; join by sample id only, never by row order.
- Then the **count-only script** (ruling I-08): one hashed script, approved by the lead in writing beforehand (as
  L4 for the header check), run once with `-I`; it emits the number of linked ids and, per determinand, the
  number of non-empty cells per letter group — no value, range, mean, quantile or censoring share. Its output is
  pinned in the EA freeze and decides the §4.5 thresholds.
- Never downloaded: `correlations.csv`, `envfit.csv`, `titan_all.csv` (ASV-against-chemistry analyses; label
  leakage); not needed and not downloaded: the ASV count/taxonomy files, `modules.csv`, `core.csv`,
  `diversity.csv`, `functions_ASVs.csv`.

### 5.5 The look
`M3E/test`, once, under `FREEZE_microbe_ea.json` and the §5.1 guard, after the NEON look `M3/test` has sealed its
predictions (the EA predictions are made by the same frozen models). Primary and GEO heads, TON and the added
family are sealed together. Outputs: registry rows (workstream `M3-microbe`, experiment to be named in the EA
freeze, split `ea_england/m3e_test`), one results file, and the report wording of §4.4 with the §0 limit stated.

### 5.6 Cost
CPU only: the read stream (~7 h, bound 10.5 h, 1 job); unit-table build and EA genus mapping (< 1 h); the frozen
models' predictions on ~1,620 samples (minutes); comparator fits on NEON (Warren recipe at the published budget
is the heaviest item and is sized before it runs, with its own declared bound). No GPU. Disk < 1 GB kept.

---

## 6. What the lead can check in this file
- §0's table reproduces from the counts in `ea_partition.json` and the stated formulas (no label needed).
- §4.1's "no site key" is read directly from `ea_water_chem_header.json` (E8).
- §4.2's columns are a subset of the 19 names in that file.
- Nothing in §5 has started: `raw/ea_biofilm/_stream` is empty; `processed/ea_biofilm/_parts` holds the five
  parts of 2026-11-10 only; no `microbe_ea_ids.json`, no `water_chem.csv`, no `FREEZE_microbe_ea.json` exists
  under the repository or the data root (checked 2026-11-14 07:2x UTC).
- The `EA` key is not released by this file's existence: `stamp.release_status("EA")` lists it under
  `declared_in` only, with `released = False`, until a lead row carries this file's sha256.
