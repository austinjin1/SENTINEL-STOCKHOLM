# SENTINEL-Orbit: review of the M2S wiring package (lead rulings of 2026-12-14)

- **Reviewer:** independent reviewer (AI-assisted).
- **Date:** 2026-12-14, 05:22 EST, from `date`.
- **Rules applied:** the lead rulings of 2026-12-14, as M2 relayed them: §1.6 flags from a pinned keys-only file, the R-6 last clause, R-9c, R-18b, E1, Q1 rule (b), Q-B, Q-C, Q-D, Q1b, Q5, the omissions and the four NOTES. They are checked against the stamped texts of R-6, R-9c and R-18b (`orbit_arch_v2_lead_rulings.md`) and against amendment §1.6.

## Under review

The verdict applies to exactly these bytes. I checked every sha on disk before and after the review.

| File | sha256 | Tests |
|---|---|---|
| `scripts/eval/orbitv2_test_s.py` (was `04c7638a…`; diffed against it) | `5c392710ed0f748295eda0d2840cbbd374d7d01f6820f58864a5e58810810e25` | `tests/test_orbit_v2_test_s.py` `61071798…`: **16 passed** |
| `sentinel/models/orbit_v2/lookextra.py` (new) | `155fb8f0f971566ee7922fd5a7403ad0c0bc0a3e20b6ec8eecd6d2cbb8d24f03` | `tests/test_orbit_v2_lookextra.py` `d6d0ec53…`: **15 passed** |
| `sentinel/models/orbit_v2/testcells.py` (was `e0952d2c…`; diffed against it) | `2efc82bb34399aec72561af1c1e1d0dde2f53bb48a98c07d5ce58e0b77e557f8` | (tested through the split-report tests) |
| `scripts/data/orbitv2_split_report_dev_v5m.py` | `0466ff0412c61149ccd181d5779e7c54f683323966bbe78b6a4553b9c24c451f` | `tests/test_orbit_v2_split_report.py` `86d7cdb9…`: **34 passed** |
| `scripts/data/orbitv2_dev_v5m_manifest.py` | `7eed19acc297e6278af90ff2192e33e8856bf3ae13067e50e745acc72bddeb61` | none (read only) |
| `scripts/eval/orbitv2_conformal.py` | `4ea15c1073070b3fbf301310daa8d82f10e74e566c714b252e51df08c8802fdf` | `tests/test_orbitv2_conformal.py` `6923644c…`: **11 passed** |

**Confirmed unchanged on disk:**
- `looks.py` `bbc1e445…`, `devm.py` `d2b11a5a…`, `m7keys.py` `99c94712…`;
- the lock script `33de275c…`, the lock record `48de012b…`, and the id lists `0ff374d7…` / `d82c47e4…`;
- all 51 files of the comparator code pin `b472c113eef3`: each was re-hashed against the pin row's `extra.sha256`, with 0 mismatches. None of the six files under review is among the 51.

`looks.V2_GLOBS` puts `lookextra.py` and the new scripts into `scoring_code_sha256`. The flag file and the report have not been written yet: neither file exists under `docs/preregistration/`.

**How I checked.**
- **Reading:** the full code of all six files. I also read the call paths into `claims.py`, `looks.py`, `context.py`, `pipeline.py` and `core/manifest.py`.
- **Tests:** run in a fresh scratch copy of the repo, with an empty data root, `PYTHONPYCACHEPREFIX` set, nice 15, 4 threads and `CUDA_VISIBLE_DEVICES=`, one file at a time.
- **Mutations:** 37 of my own, on the scratch copies (table below).
- **Synthetic check:** one check of `v1_parity` (F-2).
- **Counts:** I recomputed the shrink arithmetic from M2's dry-run record `m2s_counts/dryrun3.json`, which holds counts only.
- **What I did not do:** run any script on real data, use `--write`, create a claim marker, write a registry row, or edit any file other than my review files.

## Verdict: PASS WITH FIXES

- **F-1** must be fixed before the freeze candidate is written.
- **F-2 and F-3** must be fixed before the look.
- **F-4** is recommended.

Nothing in the package reads a protected value before the claim. The real look cannot fall back to the computed scene flag.

## Findings

**F-1 (Medium; required before the freeze candidate). R-18b is per endpoint, and the entry is per target.**
- **What R-18b says:** "an endpoint whose binding MDE80 exceeds **the arm's** validation gain against any claim comparator is called under-powered".
- **What an endpoint is:** in `claims.py` an endpoint is (target, arm), and `ARMS = ("v1", "v2")` for H1-S, H2-S and small_lakes. v1 and v2 have different validation gains.
- **What the code does:**
  - `lookextra.under_powered` reads `freeze["under_powered"]` as {family: {target: {under_powered, mde80: {cmp}, val_gain: {cmp}}}}, so there is one flag per target;
  - the report lists under-powered targets, not endpoints;
  - the dry-run filler uses the same shape.
- **Why it matters:** with this shape the freeze builder must either collapse the two arms or pick one arm. Neither is R-18b's wording.
- **Required fix:**
  - key the entry by arm: {family: {target: {arm: {...}}}}, or name each gain `arm|comparator`;
  - validate it per (target, arm) against the families' arms;
  - report the list as (target, arm) pairs;
  - add a test where v1 is under-powered and v2 is not for the same target.
- **Timing:** the producer of the entry is not in this package, so the shape must be fixed before the candidate is written.
- The consistency check itself is sound: MDE80 > gain for any comparator ⇔ flag. Mutants X2 and X6 were killed.

**F-2 (Low; required before the look). v1 parity can pass with no value compared.**
- **What is refused today:** `v1_parity` refuses zero common rows (mutant L7 killed) and refuses a finiteness mismatch.
- **The gap:** when the common rows exist but a column is non-finite on both sides, `d` is empty and the max |Δ| is set to 0.0. That column passes with nothing compared.
- **Confirmed on synthetic data:** 2 common rows, all six columns NaN on both sides, and `v1_parity` returned `n_over_tolerance = 0` for every column.
- **Required fix:**
  - refuse when any parity column has zero finite compared pairs;
  - record the number of finite pairs per column;
  - add a test.

**F-3 (Low; required before the look). Four claim-path lines have no test that fails without them.**
The code is correct on reading. Each mutant below survived the full test file.

| Mutant | Line | Test to add |
|---|---|---|
| **L5** | `fam[name]["labels"] = list(kept[name])` deleted. R-6 then sets the endpoint label to False, but the label stays in `summary.labels`, `n_labels` and the registry `labels` row. | The look test only spies that `r6_labels` is called; the synthetic world produces no label. Force one label and a scene-disjoint diff ≥ 0. Assert that it leaves summary labels, `n_labels` and the registry row, and that it appears in `r6_labels_removed`. |
| **L8** | The R-9c sensitivity computed on `scene_disjoint` instead of `scene_disjoint_r9c`. | Give the two flags different rows and assert the n of the `sensitivity_r9c` rows. |
| **L10** | The 0/1 check in `read_scene_flags` removed. A value of 2 then becomes True silently. | A flag file with a 2 is refused. |
| **S1** | `floor(exp_rows)` replaced by `round(exp_rows)`. | A case with a fractional part ≥ 0.5. |

**F-4 (Low; recommended). The flag's cell is not matched to the row's cell.**
`scene_flags_for` maps flags by row_id only and never uses the flag file's `cell` column. A lake row could take a non-lake id's flag only if the lock lists were wrong, and the lock checks exclude that, so the risk is small. Still, comparing `cell` with the row's Test-S cell inside the claim costs one line.

**I-1 (Information). The R-6 context part.**
- **The wording:** R-6 says "their context chips", meaning the context chips of the R-6 rows.
- **What the code takes:** the whole dev_v5m context cache.
- **Why the two agree in practice:**
  - the dry run records that all 34,972 cache chips are referenced by some dev row's `cidx`;
  - `context.py` never takes a buffer-excluded chip;
  - the "referenced by rows only" alternative gives the same chl-a counts (3,018 / 5,497).
- **What remains:** the only possible difference is a chip referenced solely by buffer or protected rows. Such a chip would make the set larger, which is the conservative direction.
- **Suggestion:** one count line in the report would close it: chips referenced only by rows outside `r6_dev_mask`.

**I-2 (Information). Checks for the freeze review.** The look checks the flag file against `weights_sha256["scene_flags"]`. It does not tie the freeze's `test_s_primary_cell`, or the flag sha, to the written split report (`scene_flags.sha256`). That belongs to the freeze builder and the lead stamp. Check it at the freeze review.

**I-3 (Information, for the lead). Survival rates.**
- The validation label-survival rate of AquaCorr chl-a is **0.075**; WQP is 0.918.
- The binding chl-a count, **2,820 rows / 171 blocks / 559 water bodies**, therefore comes almost entirely from WQP rows. The upper bound is 5,497.
- This follows rule (b) as ruled; the low AquaCorr rate is the input that drives it.

**I-4 (Information). Recomputed shrink arithmetic.**
- From `dryrun3.json` I recomputed every (stratum, subset, target): rows = ⌊Σ n_src·rate + 1e-9⌋, and units = min(A, ⌊B + 1e-9⌋). There were 0 inconsistencies.
- The 1e-9 is a float guard. It can only matter when the product lies within 1e-9 below an integer.

**I-5 (Information). Mutant X5 is equivalent.** `claims.endpoint` returns empty `pairs` when an endpoint is not evaluable, so it survives.

**I-6 (Information).**
- `orbitv2_conformal.py --write` checks that the file does not exist, then calls `write_text`, not `O_EXCL`. This is harmless with one writer.
- `DEFAULT_SCRATCH` is a session scratch path.

## M2's questions

1. **No protected value is read before the claim.**
   - In the look, the only new reads before the claim are:
     - the flag CSV (row_id, cell and two 0/1 keys-derived flags; the columns must match exactly);
     - the conformal JSON, which is fitted on validation rows;
     - `FREEZE_orbit.json`.
   - In the split report:
     - every Test-S table read goes through `read_keys`, which refuses any label-like column;
     - the validation labels are read with a `role == "val"` row filter and a check after the read (S8 killed);
     - the report records `test_s_value_columns_read: []`.
   - The flag file holds keys-derived flags only.
2. **The real look cannot fall back to the computed flag.**
   - `check_artifacts` refuses a freeze without `artifacts.scene_flags` unless the freeze sha is the dry run's `dryrun:` sha. A real freeze carries its file sha, from `LK.load_freeze`.
   - It refuses a sha mismatch or a missing `weights_sha256` entry.
   - Inside the claim, an unflagged row is refused.
   - Mutants L1, L2 and L3 were killed.
   - The computed branch runs only when the flags are None, which only the dry run allows, and it is labelled `dry_run_only`.
3. **R-6 is applied as worded.**
   - `r6_labels` keeps a label only if the scene-disjoint endpoint exists, is evaluable, and has diff < 0 against every claim comparator of the primary endpoint. A missing endpoint or comparator removes the label, which is the strictest reading. X1 was killed.
   - The rule is a no-op when the primary cell is the scene-disjoint subset.
   - Removed labels set the endpoint label to False and are listed in `r6_labels_removed`.
   - The label scope reads "scenes shared with training".
   - The wiring of the removal into the summary is untested (F-3, L5).
   - The §1.6 rule (R-6 set, chl-a cell, 60 % / 80 % in exact integers) was checked: S6, S7, S11, S12 and S13 were all killed.
4. **E1 ordering holds.**
   - `build_registration` runs before `write_scores`, before any print, and before `require_no_scores` / `register_scores`.
   - A non-finite value or CI bound becomes a declared skip and gets no metric row.
   - `write` refuses a second call and writes the rows, then exactly one `n_skipped_cells` row, last.
   - Mutants X3, X4 and L12 were killed.
5. **Parity on zero common rows is refused.** Rows that are all non-finite still pass (F-2). The comparison against the stored file is not self-referential (L11 killed).
6. **The split-report shrink matches the rulings.**
   - Rule (b): rows = ⌊Σ_source count × rate⌋.
   - Q-B: units = the smaller of (A) ⌊upper × unit rate⌋ and (B) ⌊expected units with ≥ 1 surviving row⌋.
   - Q-C: the smaller of the in-lake rate and the stratum rate; a missing rate falls back to the other, and two missing rates give 0.
   - Q-D: the validation cell is val × not buffer × 2015-06-23..2023-12-31. That equals valxany, because tblocks train + val cover ≤ 2023.
   - The numerator is a subset of the denominator.
   - Mutants S2, S3, S4 and S9 were killed. S1 survived (F-3).
   - Q1b: no Test-S censoring or context flag is read; context availability is estimated from validation shares.
7. **The flag file matches the lock ids exactly.**
   - `scene_flags()` requires the set of row ids per cell to equal the lock list, with no duplicate. S5 was killed.
   - Ids are sorted, and `--write` re-hashes the written file against the recorded sha.
   - Dry run: 19,975 rows = 11,291 + 8,684.
8. **The conformal fit uses validation rows only.**
   - `load_rows` subsets to the look's `dry_cells` (val × train/val tblocks × not buffer).
   - `require_validation` refuses any other role, tblock, protected row or buffer row.
   - `valxany_lake` must equal the look's dry cell, and the cells must equal v1's dev_v5 masks on kept rows.
   - The calibration cell per target is v1's `CAL_CELL`.
   - Mutants C1–C5 were killed.

**The other items:**
- **(f)** The v1 checkpoint list must equal FREEZE_orbit.json's, order included (L4 killed).
- **(g)** `artifacts.conformal` is hash-checked by the same loop as the flags. Its test passes.
- **(h)** Q5 holds: 1e-4 for v1 and v1@s0..s4; `V1_STORED_DEVICE = None`; the count, max and p99.9 are reported; any exceedance is refused (L6 killed).
- **(i)** The four NOTES are present and match the M2 backlog text.
- **Manifest script:**
  - it reads hashes only;
  - it checks the build's recorded table, pixels and features hashes and the context-store pin;
  - it refuses to overwrite;
  - all nine files are below `write_manifest`'s 2 GiB hash limit, so every entry gets a sha256.
- **testcells:**
  - the ISO8601 fix is right and S10 was killed;
  - `reference_scenes` is marked SUPERSEDED, and the report never calls it.

## Mutations (37)

| Result | Mutants |
|---|---|
| **Killed (32)** | L1, L2, L3, L4, L6, L7, L9, L11, L12; X1, X2, X3, X4, X6; S2–S13; C1–C5; T1 |
| **Survived (5)** | L5, L8, L10 and S1 (F-3); X5 (equivalent, I-5) |

Mutant T1 is the testrows date predicate; see the testrows review, addendum 1.

## Where the evidence is

All under the scratchpad `atlas/`:

| What | Files |
|---|---|
| Scratch tree | `tree7/` |
| Test logs | `test_orbit_v2_*.log`, `test_orbitv2_conformal.log`, `tr2_tests.log` |
| Mutation harness and results | `mutate_m2s.py`, `lmut2.txt`, `lmut3.txt`, `lmut4.txt` |
| F-2 check | `parity_nan_check.py` |

---

## Addendum 1 (2026-12-14, 05:49 EST, from `date`): re-check of F-1 to F-4

**Under review.**

| File | sha256 | Tests |
|---|---|---|
| `sentinel/models/orbit_v2/lookextra.py` (was `155fb8f0…`) | `a21ef0947d3bb0725eb1f85658014a62a10959b977e63f3973c8ac1c94147728` | `tests/test_orbit_v2_lookextra.py` `19f0d5c4…`: **17 passed** |
| `scripts/eval/orbitv2_test_s.py` (was `5c392710…`) | `d45b0e30341c93bd23d02a05d31901047c207a29c5d4a1a9d42ecdcda71babbb` | `tests/test_orbit_v2_test_s.py` `8a46bfc6…`: **19 passed** |
| — | — | `tests/test_orbit_v2_split_report.py` `62acb663…`: **35 passed** |

- **Unchanged:** split report `0466ff04…`, manifest `7eed19ac…`, conformal `4ea15c10…`, testcells `2efc82bb…`, testrows `30f0685b…`, and looks, devm, m7keys and the lock files.
- **How I tested:** in a fresh scratch tree, one file at a time.
- **What the diff touches:** only the four fixes.

### Verdict on the re-check: PASS. F-1 to F-4 are closed.

- **F-1 closed.**
  - `under_powered` now reads {family: {target: {arm: {…}}}}. Each (target, arm) is checked against its own MDE80 and the arm's gain.
  - It returns `[[target, arm], …]` and refuses a per-target entry.
  - The dry-run default is keyed by `CL.FAMILIES[f]["arms"]`.
- **F-2 closed.** `v1_parity` records `n_finite_pairs` and refuses a column with no finite pair.
- **F-3 closed.** The four survivors now have tests that fail without them.
- **F-4 closed.**
  - `scene_flags_for` takes each row's cell from the look's cell masks, whose keys are `LK.CELLS`, the flag file's cell names.
  - It refuses a row whose flag names another cell.

**Mutations: all 9 killed.**

| Mutant | Killed by |
|---|---|
| F1a: per-target entry accepted | `r18b_refuses_missing_inconsistent_or_per_target_entries[freeze5]` |
| F1b: arm dropped from the output | `r18b_is_per_endpoint_target_and_arm` |
| F2: no-finite refusal removed | `v1_parity_refuses_a_column_with_no_finite_pair` |
| F4: cell check removed | `scene_flag_file_refuses_another_cell_and_a_non_binary_flag` |
| L5: R-6 label withdrawal not applied | `an_r6_withdrawn_label_leaves_every_label_output` |
| L8: R-9c run on the scene flag | `real_look_on_synthetic_test_rows_runs_once` |
| L10: flag 0/1 check removed | `scene_flag_file_refuses_another_cell_and_a_non_binary_flag` |
| S1: round instead of floor | `shrink_floors_a_fractional_part_of_half_or_more` |

**R-1 (Low; residual of F-1; must land before or with the freeze candidate).**
- **What is missing:** `under_powered` checks each entry it is given. It does not check that the entry is complete: every family target × every arm in `claims.FAMILIES`, with no unknown arm.
- **Why it matters:** a freeze that leaves out v2 for a target would report nothing for that endpoint.
- **Fix:** add the completeness check either in the look (`set(entry) == {(t, a) for t in fam targets for a in fam arms}`) or in the freeze builder. Otherwise I will check it at the freeze review.

**Caveat on the mutation run:** a time-out stopped one mutation run while the L10 mutant was applied, so the harness's restore did not run. I restored the scratch file by hand, checked it is back at `d45b0e30`, and re-ran L10 alone, where it was killed. The repo file was never touched; it is `d45b0e30` on disk.
