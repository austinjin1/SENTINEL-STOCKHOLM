# Independent re-check: M5 SENTINEL-Biota round 3, code-pin entry addendum_18 (stage B)

**Date:** 2026-12-08, 19:32–19:56 EST. Times are from `date` on the host.

**Reviewer:** the independent reviewer of `bioassess_addenda10_15_review_20261208.md` and of the stage-A re-checks.
- Read-only: only this file was written. No registry row was written, and nothing was fitted.
- Tests and mutations ran in scratch copies (`tree18`, `tree18.mut`, `tree18.mutrerun`, `tree18.smut`), under the
  CPU rule (4 threads, `nice -n 15`, one run at a time).
- No French label value was read.

**Entry:** addendum_18, sha256 `e343c0ac814279e019f873f62ead6372504ee40df1be693de0a44865a2fe64ca`, row `df8b52c8e1d2`
(00:31:57Z), 241 files.
- `extra.files` equals the table, `codepin_sha256` equals the entry's hash, and `pre_review` is true.
- Every pin matched at 19:32.
- Changes against addendum_17c:
  - the French runner, the MEMLM runner and the UK runner;
  - the addendum_11 and addendum_14 tests;
  - added: `test_bioassess_r3_a18.py`, `postg4_18`, `memlm_lanes_18`, the registrar, and three lead documents (B7,
    B7a, the A1 erratum).
- Lead rows: B7 `3e6181336374`, B7a `0ac9b177fc94`, B13 `4d664e2ba7ab`, B13a `5643a442022a`, A1 erratum
  `d0588dd8bdd9`. All are written by the lead, with matching hashes.

## Verdict: **PASS** for the code pinned by addendum_18, with two conditions (§4)

**1. The pin is broken (it does not cover the current file).** At 19:52:32 EST, `scripts/eval/bioassess_f_fdev.py` was
**edited in place in the repository**. The edit adds `oof_pool`, the fix of the @nrsa residual below, labelled
"addendum_18a". At 19:54:41 the addendum_18 pin no longer held for that file.
- This verdict covers the addendum_18-pinned code (my copy `tree18`), not the edited file.
- Every process started after the edit refuses at `guard()` ("pinned files changed"). So no new pass of the French
  runner or the MEMLM lanes can start under addendum_18 until a new entry is registered. The refusal is the pin
  working as designed; it is not a leak.
- The change must come as a registered entry (addendum_18a), installed at registration as before, not edited in place
  while loops run under the old pin.

**2. Test pollution of the real registry (R18-1, Medium).** Addendum_18 made `choose-form` register its D-4 rows (B9).
The older test `test_bioassess_f_memlm_fdev.py::test_choose_form_takes_the_stronger_form_by_its_own_score` calls
`cmd_choose_form` **without** patching `log_result`.
- So every run of that test appends two fake D-4 rows to the registry of the tree it runs in.
- M5's repository test run at 19:26:25 EST appended two to the **real** registry:
  - `6e47c0fede64` and `cfbaca1789d8`;
  - experiment `bioassess_f/fdev_r3/memlm/memlm/d4`, metric `mean_selection_score`;
  - target `ph__pm30d`, values −0.0993 / 1.0, code pin `ffff…`, CPU 0.0.
- My full-suite run reproduced this in its scratch registry.
- **Fix:**
  - patch `registry.log_result` (or point the registry at `tmp_path`) in that test before any further repository test
    run;
  - the lead records the two rows as test artefacts.
- No gate reads them. The real D-4 choice is in `chosen_form_memlm.json`, which does not exist yet, and the real rows
  will carry the stage-B pin and the F-A confirmatory targets.

**No candidate number exists.** No table, variant plan, decision or candidate-table file exists. The registry holds no
French score row apart from the two leaked test rows.

## 1. Per item

| Item | Verdict | Evidence |
|---|---|---|
| **B1** MEMLM reaches the table, G6 and the swap pool | **PASS** | `stored_targets` / `load_references`: each model is loaded and scored on the targets every unit's file holds. MEMLM (on its confirmatory targets) enters `fdev_table_*`, `g6_comparators`, `listed_singles` (the `memlm` family) and `--log-registry`. `FORM_NAME_RE` keeps the D-4 per-form records out (Q1 killed). Test: `table --candidates` has `memlm_authors` rows. |
| **B2** combinations and tuned variants reach the table | **PASS** | Per-target choice among the variants that hold the target (`chosen_families`, the table's `chosen`, `listed_singles`). Q2 (all-targets loading again) killed. |
| **B3** region-offset on the chosen variants | **PASS** (residual Low, §3) | The spec names each member's chosen variant. Every sidecar records `spec_sha256`. A unit is skipped only for the current spec, and G5 refuses a stale one. Out-of-fold refits predict every held-out pool row with its own pseudo-region's context (`te_regions`), so there is no `KeyError: 'UK'`. Q3 and Q5 killed. **S3 (Low):** Q4 survived. The G5 call site `region_offset_stale` is untested: the test checks the function, not `table --candidates`' refusal. |
| **B4** per-file column check | **PASS** | `stored()` checks every unit's file (Q6 killed). The MEMLM file lock came in addendum_17. |
| **B5** G5 re-derives the plan | **PASS** | `check_plan` recomputes both phases from the stored reference predictions (no candidate read) before any candidate is loaded, and refuses on a difference (Q7 killed). M6 and M7 killed by the B12 pins. |
| **B6** `bens_top3` on the selection score | **PASS** | Lead ruling `ecbe4739dc25`. Ranked on the mean of pooled R² and `r2_anomaly`, ties by name (Q8 killed). |
| **B7 / B7a** MEMLM's diatom variants | **PASS** | See the table below. |
| **B8** bio.infer's fills | **PASS** | `bioinfer_flags` sums `n_mean_filled` per target from the sidecars. These go to the table (`bioinfer_n_mean_filled`), the registry rows and one claim sentence per target. A unit with `n_taxa_modelled == 0` is refused: its rows go missing and are counted in `n_missing_filled`. A target refused on every unit is dropped (Q13 killed). |
| **B9** D-4 registered | **PASS (code)**; **R18-1** above | `choose-form` opens a ledger process and logs one row per form (mean selection score, job-hours, chosen). `d4_choice` keeps `proportion` on a tie (Q14 and Q18 killed). |
| **B10** explicit comparator lists | **PASS** | `g6_comparators` keeps the listed singles and every variant, including `lgbm_full_tuned_2a` and MEMLM's three variants. It drops the fixed members, controls, ensembles, region-offset models, candidates and D-4 records (checked by name; Q15 killed). The UK kill rule uses `UK_SINGLES` (the UK references without #8's members). |
| **B11** F-Z after the kill rule | **PASS** | `table --candidates --track F-Z` refuses without `fz_kill_rule.json` (Q16 killed). |
| **B12** pins | **PASS** | Killed: M6, M7, M9, M15, M17, and Q8 / Q18 for the changed M16 / M22 code. **Info:** M8 ("need = 4") still survives. ⌈4n/6⌉ equals 4 at both n = 5 (the pin's case) and n = 6 (the stamped n), so the scaling is untested where it matters (n ∉ {5, 6}). It cannot matter at the stamped n = 6. |
| **S1** `+aux` exact-row reuse | **PASS** | The a17 survivor P8 is now killed by `test_a18_s1_…`. |
| **S2** MEMLM lock under concurrency | **PASS** | The a17 survivor P13 is now killed by `test_a18_s2_…` in 3 of 3 runs. |
| **"A candidates run writes no reference product"** | **PASS (code)** | Guarded by `if not a.candidates`. **S4 (Low):** Q17 survived, so no test pins it. |
| **Switchover** | **PASS** | The passes that started under 17b run code this entry leaves unchanged. The refs stage gains only `te_regions=None` (off). The `ma` stage is unchanged. MEMLM's invertebrate path has unchanged inputs: its guard test passes on both trees. `postg4_18` skips the labelled design, chunk plan and stored F-Z predictions, waits for each 17b pass of the same fit, and stops after the references. |
| **Launchers** | **PASS** | `memlm_lanes_18`: one atomic claim per item. The invertebrate items and D-4 come first. Variant items wait for their fallback. Passes are 90 minutes, and exit 124 is resumed. |

**B7 / B7a against rulings §2.3, as you listed them:**

| Check | Verdict | Evidence |
|---|---|---|
| `dia` uses every pool row with a diatom sample, diatom-only rows included | **PASS** | `variant_rows` dia = `has_dia` (Q10 killed) |
| `2a` uses the rows with both assemblages | **PASS** | `has_inv & has_dia` |
| Both run only in the chosen D-4 form, after `choose-form` | **PASS** | `cmd_run` refuses `v != inv` unless `chosen_form_memlm.json` holds that form. Before `choose-form` the file does not exist (Q11 killed). |
| The per-row invertebrate fallback refuses until that variant is stored | **PASS** | It refuses until `memlm_authors` holds the target on the unit, then fills every other scored row from it (Q12 killed) |
| The variant is chosen per target by the selection score | **PASS** | `FAMILIES["memlm"]` in `listed_singles` and the table's `chosen` |
| G5 refuses every French candidate table until all three MEMLM variants exist on every confirmatory cell of every track | **PASS** | `memlm_missing_all` loops over every track (Q9 killed) |
| The F-MA table names `wapls2_dia`, `knn_mat_dia`, `memlm_authors_dia` | **PASS** | `DIATOM_TRAINED`; `named_diatom_trained` in `fdev_table_F-MA.csv`, written by the references run |
| Diatom blocks per modality: D-4 form, taxa in ≥ 10 labelled training rows, two count descriptors | **PASS** | `prepare` per `MODS[variant]` |

F-Z's `2a` has training rows: 8,086 UK invertebrate rows carry an attached diatom sample (14,019 are diatom-only).

## 2. B13a (row `5643a442022a`)

- **The French F-Z G5 requires all five tuned variants: confirmed.** `REQUIRED_REFS["F-Z"]` holds
  `lgbm_full_tuned__community`, `__coords`, `__nocoords`, `lgbm_full_tuned_2a__coords` and `__nocoords`.
  `table --candidates --track F-Z` calls `missing_references`, which requires each of them on every unit's file and
  every final target, before any candidate is read. The UK-design list stays at nocoords, as ruled.
- **"Every F-Z confirmatory comparison is against the strongest comparator over the full French F-Z set": not yet
  verifiable.** The per-target comparator choice for the confirmatory test is not coded: `bioassess_f_final.py` still
  stops with "not implemented yet". The full French F-Z set is in the development table:
  - the required references, including the five tuned variants;
  - every item-6 variant;
  - MEMLM's three variants;
  - `bens_top3__coords` and `bens_top3__nocoords`;
  - both region-offset models.

  **Requirement for the look-stage entry:** choose the strongest over that whole set per target, and test it.

## 3. The @nrsa region-offset residual (Low)

**Yes, a current `@nrsa` variant can be chosen as a member.**
- F-Z's `bens_top3__coords` pool is RF, LightGBM, multi-output RF and tuned GBM on coords. `__nocoords` covers the same
  learners on community and nocoords.
- Each family's member is its chosen variant per target, and the F-Z single changes include 9 `@nrsa` variants: RF,
  LightGBM and multi-output RF on community, coords and nocoords. Combinations, and a tuned GBM on an `@nrsa` proxy
  choice, can carry `@nrsa` too.
- Under the addendum_18 code, such a member's out-of-fold refits use the UK-only pool, while its stored predictions
  come from UK + NRSA.
- The in-place edit of 19:52 (`oof_pool`: the NRSA rows added to each refit pool of an `@nrsa` member) addresses this.
  It reads correctly: NRSA rows are training-only, never held out or scored. It will be re-checked as addendum_18a.

## 4. Conditions

1. **Pin.** Register the 19:52 change as addendum_18a, with its test, and relaunch under it. Until then, every new
   pass refuses.
2. **R18-1.** Fix the older `choose-form` test so it cannot write to the registry. The lead records `6e47c0fede64` and
   `cfbaca1789d8` as test artefacts.

**Low, open:** S3 (G5's stale region-offset refusal is untested), S4 (the candidates run's no-write rule is untested),
and M8 (the ⌈4n/6⌉ scaling, Info).

**Before the look:** C1–C6, and the per-target confirmatory comparator choice over the full set (§2).

## 5. Tests

- **New and changed test files on tree18:** 43 passed and 1 skipped. The skipped test needs the M5-X registry rows,
  which the scratch tree lacks.
- **Reverting each changed source file to its 17c version:** the French runner (14 failures), the MEMLM runner (4) and
  the UK runner (1). 3 of 3 covered.
- **Full pinned suite on tree18:** 250 passed and 1 skipped. One failure, the stamp-row test, needs the real registry
  and passes on it. Together that is the 252 M5 reports.
- **Targeted stage-B mutations:** 18 run, 16 killed. Q4 and Q17 survived (S3, S4).
- **The review's earlier probes, re-run with the a18 tests:**
  - 11 killed: M6, M7, M9, M11–M15, M17, and P8, P13;
  - 1 survived: M8 (Info);
  - 3 not applicable after the code changes: M10, M16, M22, covered instead by Q15, Q8 and Q18.
