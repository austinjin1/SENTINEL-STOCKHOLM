# Independent review: M5 SENTINEL-Biota round 3, code-pin entries addenda 10–15 (and 16)

**Date:** 2026-12-08, 16:56–17:28 EST (every time below is from `date` on the host).

**Reviewer:** the independent reviewer of the addendum_01 review and of the addenda 02–09 re-checks, commissioned again
by the lead.
- **Read-only.** I edited only this file, wrote no registry row and fitted nothing.
- **Tests.** Mutation tests ran in scratch copies of the pinned tree; the live repository was never modified. Every
  test ran under the CPU rule: 4 threads, `nice -n 15`, one run at a time.
- **Running jobs were not touched.** Two UK passes were running under addendum_13. The post-G4 run and the MEMLM
  lanes under addendum_16 started at 17:24:55–17:24:59, during this review.
- **Four parallel read-only sub-reviews.** I split the code among four (decision code and B2; comparators and
  parity; MEMLM and bio.infer; data path, G4 and launchers). I re-verified in code every finding of theirs that is
  listed here as Medium or above.

**No French label value was read.** I read only the following:
- code, logs, registry rows and the G4 materials;
- method-code **counts** of the unlocked biology (`taxons_unlocked`, dated 2007–2021), for item A1;
- M5-X registry rows that were already registered, for the anchor check.

**Entries:**

| Entry | sha256 | Row | Registered (UTC) | Files |
|---|---|---|---|---|
| addendum_10 | `4530d1a7…` | `34980758fc4d` | 08:31:06 | 128 |
| addendum_11 | `e73fc371…` | `51d3b3f98f60` | 08:56:47 | 134 |
| addendum_12 | `ea7b5653…` | `3987ef5a918c` | 09:08:53 | 143 |
| addendum_13 | `b8d50e5a…` | `e0aeda50a4ed` | 13:18:10 | 154 |
| addendum_14 | `a31b8f1d…` | `6169faacfc22` | 21:42:24 | 164 |
| addendum_15 | `9cf4e536…` | `37ca2e209062` | 21:54:43 | 173 |
| addendum_16 | `f9b2d4654139090f53867b67f654bffa2dac675e9dc68eccf58e2617e567e4a1` | `3e081e9db43b` | 22:24:29 | 178 |

**Integrity**
- **Rows.** Each row's `extra.files` equals its entry's table. Each `codepin_sha256` equals the entry's hash. Every
  row has `pre_review = true`.
- **Current pins.** All 173 addendum_15 pins and all 178 addendum_16 pins match the files on disk, checked at 17:24
  EST.
- **Earlier pins.** The addenda 10–13 pins no longer match: later entries changed pinned files, as designed.
- **Addendum_16** is addendum_15 with the following differences:
  - `fdesign.py` changed;
  - two launchers, the registration script and `test_bioassess_r3_a16.py` added;
  - the addendum_15 entry document pinned.
- **The addendum_16 files I tested** (staged at 17:10–17:12) are byte-identical to the registered files.

## Verdict

**FAIL for candidate numbers. French fits: HOLD until item A1 is ruled. The look is not ready.**

No integrity breach was found:
- No French label was read before G4.
- No French fit has run.
- No candidate validation number exists in the registry, the logs or `pred/`.
- The code gates of B2 hold and are tested (§4).

There are three reasons for this verdict.
- **A1 (French fits).** The protocol fixes the list of eligible field-protocol method codes at G4. That list does not
  exist, and the code admits every method code, including lake protocols.
  - The rows of every French fit depend on it. That includes the BioSet-MA GPU fits that `bioassess_r3_postg4_16.sh`
    starts right after its chunk plan.
  - A1 needs only SANDRE documentation and counts, no label, so it can be settled now. Settling it after the fits
    means refitting everything.
- **B1–B3 (candidate numbers).** G5 can open while the comparator side is incomplete:
  - MEMLM, the comparator of record on the confirmatory cells, never reaches the development table;
  - the combination and tuned-GBM variants are dropped from the table;
  - the region-offset model is built on the base variants.
  All three favour BioSet-MA, and the tests pass with all three present.
- **C1–C6 (the look).** Missing look-side rules and records.

## 1. What I verified independently

**G4 (row `71ea17f96594`, written by the lead at 21:45:16Z = 16:45:16 EST).**
- The sha256 of the split, the codes, `power_f_v1.json` and addendum_14 equal the files on disk.
- **The power file reproduces exactly.** I recomputed all 36 cells with MDE = 4.233 × SE × √(2,149 / n) and the rule
  n ≥ 650 with MDE ≤ 0.02. The result is 12 confirmatory cells: nitrate-N and ammonium-N on F-A, F-T and F-Z, two
  metrics each.
  - F-T nitrate-N is the closest, at MDE 0.0199.
  - BOD5 and DO saturation take the largest anchor, as amendment §4.3 L292 requires.
  - The counts equal the G3 outcome of addendum_14.
- **Anchors (deviation 02).**
  - All 10 anchor SEs, stamped and replacement, reproduce as (CI high − CI low) / 3.92 of their rows.
  - For pH, conductivity, nitrate-N and orthophosphate-P, the replacement development row is the highest
    non-TabPFN `is_baseline` X-U row by `r2_anomaly` (seed `s0`): `280091f877ae`, `f4d10ce01ea7`, `68f5eaf98e26`
    and `37cbabe253ae`.
  - The same-continent/multi-source variant is the one chosen per (block, target), per `bioassess_x_protocol.md`
    L306–313. The maximum row is therefore the comparator's chosen variant, and its test row is the right anchor.
  - The replacement was ruled with both effect tables in view, but before any French result. It does not tilt the
    French numbers.

**Timeline and state.**
- **Chemistry extraction.**
  - Before G4, only the `codes` extraction ran (16:16:57–16:19:46), with no result column.
  - The `full` extraction ran after G4, at 16:48:36–16:56 under addendum_14. The postg4_14 log and file mtimes show
    this.
- **The labelled design** failed at 17:08:32 (the UK-only `KeyError` that addendum_16 fixes). It wrote no design.
- **French outputs at 17:28.** `fdev_r3/` held only `design_inputs.pkl` (08:42) and the F-Z checkpoints (05:08,
  trained on UK rows only). There was no `pred/` directory, labelled design or chunk plan. `postg4_16` was at its
  labelled-design step, and all 178 addendum_16 pins still matched.
- **French timing rows** (`bioassess_f/fdev_r3/*_timing`, 10:10–10:22Z, addendum_11) ran on UK allowed rows
  (`--time-only` loads the F-Z design; split "UK allowed rows (timing only)"). They are not French fits.
- **Registry.** No `bioassess_f/*` row has a score metric since 2026-12-07, and no candidate model has an `r2` or
  `r2_anomaly` row.

**The two UK passes running under addendum_13** (w1 pid 1305613, x2 pid 1310336, started 16:11:50 and 16:14:32).
- Their pin no longer matches the disk: addendum_14 rewrote `bioassess_f_ukdev.py` and `bioset_ma.py` at 16:38:35.
- I diffed the addendum_13 copies (`round3/a13_stage/`) against the current files. The changes are additive (the
  `ma_zs_flat` ablation; the lineage flag defaults to on), and `bioset_ma` is imported at start. These passes
  therefore run addendum_13 code.
- Their rows must be read as addendum_13. The addendum_15 text says w1 runs under addendum_14; that is not so (D2).

**Tests.**
- The 16 test files pinned by addendum_15: 205 passed, 0 failed, 0 skipped (16:59:15–17:05:11).
- The ledger was unchanged during the run (130 rows). One registry row appeared, M3's `microbe_round3/code_pin` at
  22:00:15Z, which is not from the tests.
- Addendum_16: `test_bioassess_r3_a16.py`, `test_bioassess_f_fdev_runner.py` and `test_bioassess_f_labels.py` give
  18 passed on the registered files.

## 2. Findings that block French fits

**A1. High. The eligible method codes were never fixed. The code admits every code, lake protocols included.**
- **The rules:**
  - Protocol §3 L204–207: "The list of eligible `code_methode` values is fixed at G4 from the SANDRE method reference
    and from the number of operations per code."
  - §6.3 L404–409: the list is added to `bioassess_f_codes.json` with the code tabulation, and the lead stamps the
    file at G4.
  - Lead rulings §2.3 rule 1: a code is eligible "if its SANDRE record names a standard macroinvertebrate stream
    protocol … an absent or unknown code stays eligible under the 'unknown' protocol token".
- **What G4 stamped.**
  - It stamped `bioassess_f_codes.json` "as G2" (sha `5a881722…`, last written 2026-11-14).
  - `round3/g4/codes_tabulation.json` covers the chemistry codes only. It is mode 0664 and is cited only in the G4
    row's notes.
- **The code.** `ffrance.operations` (`ffrance.py:127–131`) keeps every method code as the token `fr:<code>` and labels
  a missing code `fr:other` (not "unknown"). Nothing filters by code.
- **What the unlocked biology holds** (sampling events since 2007, method counts only):

  | Support | Code | Protocol | Events |
  |---|---|---|---|
  | Invertebrates | 1497 | *Indice Macroinvertébrés Lacustres*, a **lake** protocol | 38 |
  | Diatoms | 1536, 1019, 1498 | Phytobenthos *en plans d'eau*, **lake** protocols | 130 |
  | Invertebrates | 726 | *Protocole expérimental d'échantillonnage en cours d'eau* | 1,075 |
  | Invertebrates | 0 | *Méthode inconnue* | 36,044 |

  - The lake protocols are ineligible by rule 1.
  - Code 726 needs a ruling.
  - Code 0 is eligible as "unknown".
- **Fix:**
  1. a dated lead entry listing the eligible codes (from SANDRE and counts; no label is needed);
  2. a filter in `ffrance.operations`, plus the "unknown" token;
  3. a rebuild of `design_inputs.pkl`;
  4. then launch.
- **Urgency.** `bioassess_r3_postg4_16.sh` was at its labelled-design step at 17:25. Its GPU lanes, the BioSet-MA
  fits on French rows, start after the chunk plan. **The lead should decide before those lanes start whether to
  pause it.**

**A2. Medium. `wapls2_dia` and `knn_mat_dia` drop the diatom-only rows.**
- Lead rulings §2.3 (`bioassess_f_lead_rulings.md:106–110`) say variant (i) is "fitted on … all labelled training rows
  that have a diatom sample (**diatom-only rows included**)".
- `fdev.fit_predict` first restricts to rows with an invertebrate list (`fdev.py:961–962`), then keeps rows with a
  diatom sample (`:1029–1031`).
- The 08:51Z line (3) states the narrower rule, but the comparator table says the rulings win where they differ
  (`bioassess_f_comparators.md:9–10`).
- These two references are in the first batch of `postg4_16` (`REFS_FA`).
- Fix: fit `_dia` on every labelled pool row with a diatom sample.

**A3. Medium. The `+aux` cache crosses pools, and carries the UK-only targets into France-only models.**
- `aux_features` (`bioassess_f_fdev.py:397–409`) keys the block by base and unit. It reuses the block whenever its
  index is a superset of the rows, and `fit_predict` uses every column of it (`fdev.py:1091–1094`).
- **On F-A and F-T.** A combination `…+aux@fr` (France-only pool) reuses the France + UK block of `…+aux`, which runs
  first. That block includes out-of-fold predictions of TON and alkalinity fitted on UK labels, and every other
  auxiliary target fitted with UK rows.
- **On F-Z.** `+aux` can reuse a `+aux@nrsa` block.
- Fix: key the block by track, pool and flags, and require an exact index match.

**A4. Medium. The NRSA non-detects are dropped, which biases the `@nrsa` labels upward.**
- `nrsa_rows` transforms `chemistry_wide` directly (`fdesign.py:147–149`), and NRSA non-detects are NaN there
  (`bio_nars.py:21`).
- M5's own NRSA rule fills the detection limit, then floors (`data.py:96–112`). The French rule keeps censored
  results at their reported value.
- The lost low values are nitrate-N and ammonium-N, the confirmatory targets.
- Fix: fill `detection_limit_canonical`, then floor.

**A5. Medium. The "best two single changes" can be no pair at all.**
- `parse_variant` adds `+dia` to `+dionly` (`fdev.py:511–514`). When `+dionly` and `+dia` rank first and second,
  `variant_plan` (`bioassess_f_fdev.py:958–961`) plans `+dia+dionly`, which is the same model as `+dionly`.
- The next distinct pair, for example `+dionly+prev`, is never tried.
- Fix: treat `+dia` and `+dionly` as one dimension in the pair search.

**A6. Medium (operational). A MEMLM pass can hit the 115-min kill and stall both lanes.**
- **The cause.**
  - `cmd_run` sets its 100-minute deadline after the design load and checks it only before a unit
    (`bioassess_f_memlm_fdev.py:209–237`).
  - A unit takes roughly 12–33 minutes at 4 threads.
  - The lanes run under `timeout -k 120 6900`. x2 already hit this kill at 14:23.
- **On a kill:**
  - exit 124 ends the lane as "FAILED" (`bioassess_r3_memlm_lanes_16.sh` `mrun`);
  - its claimed item stays claimed, so the other lane waits on it forever;
  - an `.npz` left without its `.cost.json` is refused on every later pass as R7 (`:145–149`);
  - the unreaped child's CPU never reaches the ledger.
- Fix: start a unit only if the elapsed time plus the longest unit so far fits (or use `--max-minutes 60`); treat 124
  as resumable; write unit outputs to a temporary file and rename them.

**A7. Medium (provenance). The artefacts the French fits reuse are not pinned.**
- **Unpinned:**
  - `$RUNS/bioassess/f_track/fdev_r3/design_inputs.pkl`, built at 08:42 under addendum_13 and reused by the
    labelled-design step (`bioassess_f_fdev.py:232–234`);
  - the F-Z #7 and #10 checkpoints, fitted under addendum_11 and reused by the post-G4 GPU lanes;
  - `sentinel/core/gpu.py`.
- I found no code change since addendum_13 that makes `design_inputs.pkl` stale. Only `bioset_ma.py` changed after
  addendum_11, and the changes are additive. But no pin proves either point.
- Fix: pin them in the next entry. The rebuild that A1 requires settles `design_inputs.pkl`.

## 3. Findings that block candidate numbers

**B1. High. MEMLM never reaches the development table, G6 or the swap pool.**
- **Why.**
  - `stored()` returns a model only if it has *every* final target (`bioassess_f_fdev.py:740`), and the table loads
    every model through it (`:879`).
  - MEMLM is stored on the confirmatory targets only, two of six (`bioassess_f_memlm_fdev.py:187–193`;
    `confirmatory_targets`).
  - G5 checks MEMLM only on those targets (`:767–768`), so the gate opens while `memlm_authors` is absent from
    `fdev_table_*`.
- **The effect.** MEMLM is missing from:
  - G6's best single comparator (`:1131`). R12 says every labelled cell "still faces the authors'-code MEMLM";
  - `listed_singles` (`:782`), which picks the `fxr_swap` and `fzr_swap` partners exactly on the confirmatory
    targets;
  - `--log-registry`.
- Two sub-reviews found this independently. A third found the same root cause for the variants (B2).
- **Fix.**
  - Load and score each model on the targets it holds.
  - Count only `memlm_authors` as the comparator, never `__proportion` or `__hellinger`.
  - Add a test that `table --candidates` has `memlm_authors` rows.
- **Not yet coded:** the per-target comparator choice for the confirmatory test, here or in `bioassess_f_final.py`.

**B2. High. Combination and tuned-GBM variants never reach the table.**
- **Why.**
  - `planrun` runs each planned entry on its planned targets only (`bioassess_r3_postg4_14.sh` and `_16.sh`,
    `… "$m" 60 "$ts"` → `refs --targets`).
  - G5 accepts this (`:764`), but `stage_table` drops any model without every final target (`:740`, `:879`).
- **The effect.**
  - No combination can be chosen.
  - `lgbm_full_tuned` is always its base.
  - The `tuned` phase never sees a combination (`:968`).
  - Nothing of this reaches `bens_top3`, the swap pool or G6.
- This also wastes the `variant-plan` runs of `postg4_16`, which should not run before the fix.
- Fix: per-target loading, and per-target choice among the variants that list the target.

**B3. High. The region-offset model is built on the base variants.**
- **Why.**
  - `baseline_ensembles` records family names as members (`:841–843`).
  - `stage_region_offset` refits those names, which are the bare bases (`predict_unit(a, m, …)`, `:1051`), and reads
    their stored predictions (`:1061`).
  - Existing outputs are skipped (`:1028`), so a stale model also passes.
- **The effect.**
  - The region-offset comparator is weaker than the rule's "strongest baseline ensemble in its chosen variants".
  - It is G7's bar for #3 (`:1126`).
- **Fix.**
  - Write the chosen variant per member and target into the spec.
  - Store the spec's hash in each sidecar and check it in G5.
- **Note for the fix.** Refitting `+rd` members out of fold would reach `region_descriptors` with UK rows
  (`fold = "UK"`), and `split["k_of"]` would then raise (`:420–422`).

**B4. Medium. `stored()` checks the columns of the joined frame, not of each unit's file (`:739–740`).**
- **Why this matters now.** The two MEMLM lanes of addendum_16 take different targets of the same form or track.
  Both read-modify-write the same `pred/<track>/memlm_authors{,__<form>}/seed0/<unit>.parquet` without a lock
  (`bioassess_f_memlm_fdev.py:187–193`).
- **The effect.**
  - A collision can drop one unit's column.
  - G5 then still passes, and that unit's MEMLM rows are filled with the training mean (`:797–798`).
  - Nothing re-runs the item, so the loss is silent.
- Fix: check columns per file (as `bioassess_f_ukdev.py` `complete()` does), and write under a lock, to a temporary
  file, then `os.replace`.

**B5. Medium. The variant plan is never checked against the current table, and the launchers ignore worker exits.**
- `missing_references` checks only `phases == {combos, tuned}` (`:762`).
- `postg4_14` and `postg4_16` ignore the refs loops' exit codes.
- A plan built from a partial table therefore opens G5 once the late single changes are stored.
- Fix:
  - G5 recomputes the plan from the current references table and requires the stored plan to match.
  - The launcher stops on a non-zero worker exit.

**B6. Medium. `bens_top3` is ranked on pooled R², but the stamped lead rulings define the metric differently.**
- The code ranks on pooled R² (`:841`). That follows the comparator table §6, the 13:05Z line (5) and the lead's
  interpretation.
- The stamped lead rulings §2.3 (`bioassess_f_lead_rulings.md:99–101`) define "the three strongest single baselines"
  by "the highest per-target mean of the two co-primary metrics".
- The comparator table itself says the rulings win where they differ.
- This choice sets the strongest baseline ensemble, which feeds the region-offset model and G7.
- No test pins the metric: mutation M16 survived.
- Fix: a dated lead line that supersedes §2.3 for this item, or a switch to the selection score.

**B7. Medium. MEMLM's diatom-trained and two-assemblage variants are missing.**
- Rulings §2.3 give "WA-PLS2 and kNN-MAT, **and MEMLM if it is implemented**" two further variants.
- The authors'-code wrapper is invertebrate-only.
- Fix: implement both variants, or get a dated lead line ("not compared: cost").

**B8. Medium. bio.infer silently predicts the training mean.**
- `bioassess_x_bioinfer.R:140–151` sets every row that `mlsolve` does not infer to the training mean. When no name
  matches, that is every row.
- `n_inferred` and `n_mean_filled` reach only `pred_info.csv`. The table's `n_missing_filled` does not count them
  (`:797`).
- A constant bio.infer would be tabled and used as a listed comparator and swap candidate with no flag.
- Fix: carry the fill counts into the table and the claim text, and flag or refuse when `n_taxa_modelled == 0`.

**B9. Low. The D-4 result is not registered.**
- `choose-form` writes only `chosen_form_memlm.json` (`:277–281`). It opens no ledger `Process` and logs no row.
- The D-4 line (`bioassess_f_comparators.md:112`) requires "both results and both CPU-hour measurements are
  registered … before any paired comparison".

**B10. Low. G6's comparator set includes the fixed B1 members.**
- The set is every non-candidate row (`:1131`), so it includes `f_rf_member` and `f_lgbm_member`.
- `fz_kill_rule` likewise counts the `b2_*` members (`bioassess_f_ukdev.py:356–366`).
- This is stricter on BioSet-MA than the ruled definition.
- Fix: use an explicit comparator list.

**B11. Low.** The French `table --candidates --track F-Z` does not require `fz_kill_rule.json`. Protocol §9.4 L734
scores #7 and #8 on French rows "after C-FZ is fixed".

**B12. Info. The tie and threshold rules are correct, but no test pins them.**
- Surviving mutations: G6 margin 0.02 → 0.03 (M9); the K-DIA tie band (M15); `COMBINE_GAIN` 0.01 → 0 (M17); D-4 tie
  to Hellinger (M22); the G5 plan checks (M6, M7).
- The ⌈4n/6⌉ scaling (M8) is untested for n ≠ 6. With n = 6, as G3 gives, it equals the stamped 4.

**B13. Info. Two points for the lead to confirm.**
- **G6 and #9.** G6 takes "best BioSet-MA single" over #1–#4′ (`SINGLE_MA`, `:1084`). This is the stamped "#1–#4"
  read literally, with #9 excluded. A strong switch (#1, #4′, never candidates) can keep G6 from firing for #2 and #3.
- **The UK design's G5.** The UK-design candidate table (`bioassess_f_ukdev.py --candidates`) gates on the UK-design
  references only (`:394–399`), not on the French runner's F-Z G5. That is consistent with protocol §9.4 (C-FZ first,
  on the UK design). The lead should confirm that the UK design is its own G5 unit.

## 4. Findings that block the look

**C1. Medium. The K rules default to "claim stands" when a switch is missing.**
- `sel[k].get("ma_inv", -np.inf) >= two - TIE` (`:1144–1147`).
- `decide` does not require #1, #3, #4′ and #9.
- Fix: refuse, or report the rule as not evaluable and withdraw the claim.

**C2. Medium. #10's K rule is not implemented.**
- The rule is amendment §2 L135: "as K-DIA on the UK-design score".
- Nothing computes it. `bioassess_f_ukdev.py` writes only `fz_kill_rule.json`.

**C3. Low.** The ruled disclosure "best of the comparators actually run" (05:48Z (3)) is not written. `out["g6"]` and
`fz_kill_rule` name no comparator per target.

**C4. Low. The ruled sentences never reach a label.**
- `CLAIM_TEXTS` (N-3 and M-1) match the rulings word for word; a one-character change is caught (M21).
- But nothing reads them. `bioassess_f_final.py:200–206` builds the label without them.
- `NOT_COMPARED` lacks MEMLM's "not compared: cost" for descriptive cells (ruling 1; 05:48Z (3)).

**C5. Low. The family size *m* is recorded nowhere.**
- The power file has 12 confirmatory (track, target, metric) cells, so *m* = 24 with two candidates.
- Amendment §1.1 says the C-single cells "leave the family" if G6 fires. §1.2 and rulings §2.2 say *m* is "fixed at
  G4 … never changed".
- `family_pvalues` pads absent cells with p = 1 and refuses a realised family above *m*, so either error is
  conservative.
- Fix: record *m* and the G6 rule before the look.

**C6. Low. Deviation entry 02 is not stamped.**
- `bioassess_round3_deviations_02.md` has no lead stamp row. Ruling N-2 requires one "before its FREEZE".
- The G4 row stamps the power file that implements it.

**C7. Info.**
- `bioassess_f_final.py` still refuses to run (`:252–253`).
- The MEMLM wrapper runs the development design at seed 0 only. The 05:04Z line requires the look's seeds.
- The D-4 tie is exact equality (`:276`), while §9.5 uses 0.002. State this in a dated line.

## 5. Not blocking (operational, provenance, documentation)

**D1. Medium (lead's CPU rule). The CPU-slot counter undercounts.**
- `n_cpu` (`postg4_14`, `postg4_16`, the lane launchers) counts loop shells and a fixed list of python steps.
- It misses `bioassess_f_ukdev.py refs` passes whose loop shell is gone. Two such passes run now (parent PID 1).
- "A job stops above 80" (addendum_15) is implemented nowhere.

**D2. Low. The addendum_13 passes are mislabelled.** The w1 and x2 passes run addendum_13 code (§1), and their rows
must be read as addendum_13. Addendum_15's sentence putting w1 under addendum_14 should be corrected in the next
entry.

**D3. Low. Two smaller parity gaps.**
- RF and multi-output RF `+prev` carry no missing indicator for a pool under 10 (`fdev.py:309, 390`). The candidate
  has a per-token flag.
- The F-Z families never receive the source and protocol tokens or the diatom offset. #7 uses them.

**D4. Low. `nrsa_rows` bypasses the hold-out guard at read time.**
- It reads every survey's `chemistry_wide`, hold-out surveys included, before reindexing to the development visits
  (`fdesign.py:120–122`).
- No hold-out value is used, but the `HoldoutAccessError` guard is bypassed. Read with a visit filter.

**D5. Low.** The 21 G3 count rows carry no `pre_review` flag or code pin, and `bioassess_f_g3.py` has no code-pin
guard.

**D6. Low.** `assert_g4` hashes only the split and the codes (`ftrack.py:739–742`), and `confirmatory_targets` reads
`power_f_v1.json` unverified. The file is 0444 and is protected by the addendum_15/16 pins; add it to `assert_g4`
anyway.

**D7. Low. Older launchers.**
- The superseded launchers (`postg4.sh`, `_13`, `cpu_queue_14.sh`) are still executable and accept any pin.
- `combine` and `report` in `cpu_queue_10`, `_11` and `_13` run without `timeout -k`.

**D8. Info. Minor issues.**
- `itis_coverage.json` counts NRSA names as "uk".
- The `refs` refusal calls TabPFN "deferred by the lead"; it is banned.
- `ftestlook.py:93` comments 36 where `HOLM_FAMILY` is 72.

## 6. Addendum_16 (the coordinator's three checks)

**(1) The UK-only targets stay missing on French rows and never become French labels or raw features: confirmed,
with one exception (A3).**
- **The fix.** `build_dev` reindexes the French labels to `Y_COLUMNS` (`fdesign.py:208–211`). French rows of the
  inputs design carry no label, so TON and alkalinity stay NaN on every French row.
- **What is unchanged.** UK rows, the other French columns and the units. The report lists the four columns under
  `no_french_label_rule`.
- **The test** `test_a16_build_dev_leaves_the_uk_only_targets_missing_on_french_rows` catches both "no reindex"
  (`KeyError`) and "filled with 0" (N1, N2).
- **Not raw inputs.** No featurizer reads a label column as an input.
- **Where they enter, by protocol.** TON and alkalinity are auxiliary targets (§6.4; `AUX_ANALYTES`,
  `fdev.py:769–770`). They enter:
  - as training outputs on UK rows (BioSet-MA and the multi-output RF);
  - through `+aux` as out-of-fold predictions fitted on UK labels.
  Both are protocol-sanctioned.
- **The exception.** The `+aux` cache (A3) can carry those UK-fitted columns into a France-only `+aux@fr` model.

**(2) The shared MEMLM queue cannot fit a cell twice: confirmed.**
- **Exclusive claims.** Each work item is claimed with an atomic `mkdir`: F-A (form, target); `choose-form`; F-T
  target; one F-Z item.
  - `test_a16_claims_are_exclusive` races two lanes and catches `mkdir -p` (N3).
  - A second launcher start is refused by the marker directory.
- **Resumed passes skip finished work:** stored cells (`bioassess_f_memlm_fdev.py:222–226`), and units whose output
  exists for the same inputs (`:141–149`).
- **Order.** `choose-form` runs once, with the code pin, after every F-A item is done. Only the chosen form runs on
  F-T and F-Z.
- **Remaining issues:**
  - the lanes share prediction files (B4);
  - a lane killed at 115 minutes leaves its item claimed and the other lane waiting (A6);
  - M2 waits for "w1 done", which nothing will write unless w1 is resumed. Lane M1 then does every item alone.

**(3) The new post-G4 launcher enforces the gates: confirmed for G4, the code pin and B2.**
- **G4.** The labelled design asserts G4 (`build_dev`, `french_labels`), and every F-A/F-T stage needs the labelled
  design.
- **The chemistry skip** relies on `EXTRACT_full.json`. Only the G4-gated extractor writes it, and it did so at
  16:49–16:56.
- **The code pin.** Every step passes `--codepin-sha`, and `guard()` refuses a changed pin.
- **B2.** No `--candidates`, `decide` or look step is in the launcher.
- **x2** resumes after the references, with `KILL_MIN=175` and one unit per pass (M-4).
- **Carried over from postg4_14:**
  - exits are ignored (B5);
  - the CPU counter undercounts (D1);
  - the variant-plan and region-offset stages still have B2/B3. They create no candidate number, but they waste
    compute until fixed.

## 7. Tests and mutation probes

**Addendum_15 tree** (`scratchpad/recheck/tree15.pristine`, 160 pinned repository files, hashes checked).
- 28 single-point mutations, each run against its covering tests (17:10–17:21). **19 killed, 9 survived.** The tree
  was restored and verified after each run.
- **Killed:**
  - the UK candidates' G4, G5 and cost checks (M1–M3);
  - the French table's G4 and G5 (M27, M4);
  - G5's MEMLM requirement (M5);
  - candidates read without `--candidates` (M24);
  - `ma_` tabled without `--candidates` (M26);
  - G6 counting ensembles (M10);
  - C-single ignoring G7 (M11);
  - the ens_f member's G7 on either track (M12);
  - the 0.002 tie (M13);
  - G7 without the region offset (M14);
  - the tuned proxy taking `+aux` (M18);
  - the F-Z kill threshold (M19);
  - NRSA off F-Z (M20);
  - the N-3 text (M21);
  - the MEMLMc refusal (M23);
  - `+rd` before G4 (M29).
- **Survived:** M6, M7, M8, M9, M15, M16, M17, M22 (see B12; M8 is equivalent at n = 6). M25 (`refs` accepts TabPFN
  names) is equivalent: TabPFN names are still refused as not implemented, and `fit_predict` refuses them too.

**Addendum_16:** 18 passed. Three mutations, all killed (N1–N3).

## 8. Against the lead's rulings

| Ruling | Status |
|---|---|
| No TabPFN anywhere (`e84863dd805e`) and rev1 (`646092e919b2`) | **Holds.** No TabPFN spec, member, partner, reference or anchor; `fit_predict`, `refs` and the UK table refuse it; `ENSEMBLES = {}`. The withdrawn safeguard sentence appears in no code. N-2: anchors replaced (deviation 02, verified in §1). N-3: stored verbatim, but no label uses it yet (C4) |
| MEMLMc ruling (`16cb265461d0`) | **M-1 holds:** MEMLMc is refused before any I/O, absent from G5 and named in `NOT_COMPARED`. **M-2 holds in code:** the authors' code is AST-identical to archive cell 0 apart from the two documented edits; final + 5 folds; `LinearRegression` stacker; seed 0; 4 threads; one ledger entry per unit. But B1 keeps MEMLM out of the table. **M-4 holds:** `KILL_MIN` is capped at 175 and only x2 uses it |
| G4 (`71ea17f96594`), power a14 | **Holds.** Six confirmatory track-target cells; the power file reproduces; the anchors follow the stamped rule without TabPFN |
| 08:51Z interpretations | **G7 per track: holds** (M11, M12 killed). **G6 at ⌈4n/6⌉: coded, untested for n ≠ 6.** **`bens_top3` on pooled R²: coded,** but in conflict with rulings §2.3 (B6) |
| B2 (as amended by T-2) | **Code gates hold and are tested.** The substance of G5 is incomplete: B1–B5 |

## 9. Fix order

1. **Before the GPU lanes of `postg4_16`:** A1, then A7 (the rebuild).
2. **Before the stage that uses each:**
   - A2 (first reference batch);
   - A4 (F-Z `@nrsa`);
   - A3, A5 and B2 (combinations and the tuned phase);
   - B3 (region-offset);
   - A6 and B4 (MEMLM lanes).
3. **Before any `table --candidates`:** B1–B8, then a re-check.
4. **Before the FREEZE:** C1–C7.
