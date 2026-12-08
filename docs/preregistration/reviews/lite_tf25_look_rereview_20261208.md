# SENTINEL-Lite (M7): focused re-review of the TF25 look path (pin 18), with the full §23.10 scope

**Reviewer:** independent reviewer (AI-assisted). This follows my FAIL of pin 13
(`lite_tf25_look_review_20261208.md`, sha256 `ff66f5da…`).
**Date:** 2026-12-08, 16:03–16:40 EST.

**Under review:**
- **Code-pin entry 18**, `lite_r3dec_codepin_18.json`:
  - sha256 `412e7a5d0f68dd6fc5587621993cc688e412ab236a37b1b8650c1af9bb0df4b2`, row `0156350ad2d7`;
  - 98 files (76 code, 22 data).
- **FREEZE candidate**, `FREEZE_lite_tf25_candidate.json`:
  - sha256 `760b0b150b0d5ecde72ceb5d282c4f52b62a613585598820420b4f37cf832d5e`, row `891a5ad8e849`;
  - 176 pinned files; `code_sha256` `005c0eb7391f1fb7…` (67 code files).
- **Rows on pin 18:**
  - rehearse-predict `871b9af32daf`;
  - rehearse-score `499349942266`;
  - label-free checks `279c4dd149d1`.
- **Rulings and records:**
  - F5 exclusion `8d00597f6318` (D23-13);
  - censored clearing (D23-14, accepted by the lead);
  - no TabPFN `e84863dd805e` (`LEAD_RULING_NO_TABPFN_20261208.md`, `56d12cb6…`);
  - closure imports (D23-15).
- **Scope (lead ruling on F19).** The look path; the D3 re-implementation check (P2a/P2b, P3a/P3b); the nested S8
  cross-fit; and the other look scripts.

**How I worked (read-only):**
- I edited no file except this one, wrote no registry row, ran no look subcommand, fitted nothing and used no GPU.
- **No TF25 label value was read, and no TF25 data file was opened.** TF25 files were hashed only.
- I read the counts-only label-free report (`label_free_checks.json`). It holds presence-based step counts and no
  value.
- Probes and 78 mutants ran in scratch copies, with scratch `SENTINEL_DATA`, `SENTINEL_RUNS` and an empty scratch
  registry.
- Python ran with `-B` and 4 threads; pytest ran under `nice -n 15`, one run at a time, on targeted files.
- I read the HydroVision paper (arXiv:2509.01882 v2, HTML) and CyFi's documentation and `cyfi/config.py` (main),
  through public pages, on 2026-12-08.

---

## 0. Verdict: **PASS WITH FIXES — not yet freezable**

**Pin 18 fixes F1–F17 in code.**
- Each fix of a code defect has a test that fails on the pin-13 code. I ran the new tests against an exact pin-13
  copy: 20 failed and 11 errored (§2).
- The scoring crash is gone: FNU and SSC are scored as on validation.
- Scoring is bound to the FREEZE. Every refusal I listed now runs before the claim, including the refits'
  reproduction.
- The F5 exclusion is applied (44 scored water bodies removed). Environment, device, closure, authorisation and
  freeze binding are enforced.
- Both rehearsals pass on pin 18, and the label-free checks pass.
- **The mutation set was re-run: 78 mutants, 56 killed, 22 survive.** On pin 13, 24 of my 33 mutants survived.
  - Every guard the brief named now has a killing test: claim before load, labels only after the seal, rescore
    refusal, the S2 refusal, the exclusions and the refit tolerance.
  - The survivors are listed under R2. The direct-WQP-read mutant (M2b) and the redundant lock check (M3d) are also
    noted there.

**Four items remain.** All are small.
- R1, R2 and R8 block the FREEZE, and each needs a test that **fails on the pin-18 copy**.
- R3 blocks only the write-up.
- **R1 — High.** The signal protection that F4 added does not hold.
  - `signals_blocked()` masks signals in the main thread only. This process has 7–17 OS threads, and every protected
    section releases the GIL. A SIGTERM therefore runs its handler *inside* the "blocked" section.
  - `claim()` and `start_scoring()` also run outside the `try` that records failures.
  - Demonstrated: a SIGTERM during the claim row write leaves `TEST_LOOK.json` and **no registry row and no abort
    record** (§3, R1). That is the outcome F4 was raised to prevent.
- **R2 — Medium.** Several guards that the fixes rely on are still unprotected by any test (§4). Among them are the
  closure checks of F2 and F8, `predict`'s own pin check, the post-claim validation identity, and the population of
  the paired comparisons.
- **R3 — Medium (before the write-up, not the FREEZE).** The D3 deviation lists are incomplete for both
  re-implementations (§5).
- **R8 — Medium (blocking unless the lead rules otherwise).** The revised no-TabPFN ruling (rev1, row
  `646092e919b2`) was stamped at 16:08 EST, during this review. Pin 18 predates it, and it is not implemented.
  - The new sentence (N-3) is already planned as D23-16.
  - N-2's replacement of TabPFN as the strongest *simple* baseline (Secchi and TSS) is not planned (§3, R8).

**After R1, R2 and R8.**
- R1 and R8 change look code, so a new pin, a new rehearsal and a new candidate follow.
- A focused check of those diffs is enough; a full re-review is not needed. The check confirms:
  - the new tests fail on pin 18;
  - nothing else changed;
  - the rehearsals on the new pin pass.

---

## 1. What was verified

| Check | Result |
|---|---|
| Pins | **Pin 18: 98/98 files match. Candidate: 176/176.** `code_sha256` recomputes. All 67 closure files are pinned by the candidate; 61 of them are also in pin 18 with identical hashes (R4). Rechecked at the end (§8). |
| The look is unused | 0 `lite_r3dec/tf25_test*` rows; 0 authorisation rows; no `FREEZE_lite_tf25.json`; no `sentinel_runs/lite/tf25_look/`. The rehearsal wrote its `tf25_test_*` rows to a JSONL file, not to the registry. |
| Targeted tests, real repository | **68 passed**: the three TF25 files (67) and `test_wqp_v2_columns.py` (1). |
| New tests on the pin-13 code | 20 failed, 11 errors, 36 passed. The 36 cover guards that were already correct on pin 13; they kill those guards' mutants on pin 18 (§4). |
| Rehearse-predict `871b9af32daf` | See the rehearsal detail below. |
| Rehearse-score `499349942266` | 92 rows planned, validated and written to JSONL; 0 skips; artefacts anchored. Only FNU was exercised (R6). |
| Label-free checks `279c4dd149d1` | Pass on presence data at the TF25 sites only. Before D23-14 they found 38 censored results carrying a value: Secchi 15, TSS 17, chl-a 6. |
| D23-14 convention | Matches the frozen code. `wqp_surface_samples` takes the median of non-missing values and sets `censored` only when the value is NaN and a result is censored (`matchups.py:600-635`). `lite.data` notes that every national censored result had a NaN value. A test covers the clearing and the mixed sample. |
| F5 exclusion | See the F5 detail below. |
| No-TabPFN ruling | See the no-TabPFN detail below. |
| Selection | See the selection detail below. |
| Per-seed rows (inputs of S) | Two saved prediction files re-scored independently through the frozen scorer: `context_free` seed 0 and `r3dec_cf_mt` seed 0 reproduce the registered Secchi, turbidity and TSS values exactly. The file sha `230f8ed5…` matches the row. |
| chmod list | **The 103 writable pinned files are exactly the 103 on `M7_tf25_chmod_list_20261208.md`**, with no omission or extra. `freeze` refuses while any pinned file is writable (`lite_tf25_look.py:853-856`); test `test_freeze_binds_the_reviewed_candidate_and_read_only_pins`; mutant N8 killed. Note: all 79 directories holding pinned files are writable, so a 0444 file can still be replaced. `verify_pins` in `predict` and `score` catches any change. |

**Rehearse-predict detail (`871b9af32daf`).**
- All 59 required refit cells pass; all 100 reproduction cells have |Δ| = 0.0. The S8 nested anchor is exact on both
  blocks.
- The post-"claim" validation identity holds, and `r3dec_cf` seed 0 equals its saved predictions (0.0).
- 53 prediction files were written (no S10). The run is on GPU 9 and records its environment.

**F5 exclusion detail.**
- The exclusion list `bfec5eae…` is rebuilt from keys and roles, and the TF25 partition into water bodies is
  reproduced exactly.
- 129 TF25 water bodies hold a reserved row: 43 `test_n`, 57 `test_time_n`, 30 `test_p2`.
- 54 of them are the lock's own `dropped_reserved`, an independent consistency check, and 31 are `dropped_m2`.
- **44 scored water bodies are now excluded:** 33 `known_tf25` and 11 `dev_tf25`.
- Chips: dev 274 → 246, known 985 → 783. The primary stratum and `spent4` are unchanged.

**No-TabPFN detail.**
- S10, X8 and the TabPFN checkpoint are gone from the look and the closure, and `no_tabpfn()` refuses an import.
- The fixed comparators are Secchi P3b-1e-4; turbidity S8 and P3a-3e-4; TSS P3b-1e-4, so the Holm family has 4
  tests.
- I ranked every national-validation comparator per target. **TabPFN was the strongest only for Secchi**: for chl-a,
  P3b-3e-4 scores 0.4465 against S10's 0.4213. So `TABPFN_STRONGEST = ("secchi",)` is complete, and Secchi rows
  carry the ruling's sentence.

**Selection detail.**
- Without S10: `r3dec_cf` passes the fence on Secchi and turbidity, and `r3dec_cf_mt` on Secchi.
- S ties (|ΔS| 0.0117 ≤ 0.0316), so `r3dec_cf` is selected.
- With the stamped fixed set, S10 included, the selection is the same. The candidate records both.

## 2. F1–F17: the fix, a test that fails on pin 13, and the mutants

"Pin 13" means the new test run against an exact copy of the pin-13 code. AttributeError failures count as failing
there; the mutants in §4 test each guard on its own.

| # | Fix in pin 18 | Test (pin-13 result) | Mutants (pin 18) |
|---|---|---|---|
| F1 | `tf25_stats.metric_target` / `population_mask` (`:49-67`) apply validation's alias (FNU → turbidity, SSC → TSS, all classes, MdSA) in `score_table` (`lite_tf25_look.py:442-464`), `comparisons` and `row_compare` (`:101-106`) | `test_fnu_and_ssc_are_scored_as_validation` ×2 (failed); `test_score_end_to_end_scores_fnu_and_ssc_as_validation` (error) | N1, N2 killed |
| F2 | `score` checks the environment, pins and closure before `check_sealed` (`:911-917`). `main` verifies the FREEZE's own pin (`:951-954`, `check_frozen_pin` `:376-381`). `look_pairs` is hash-checked (`tf25_look.py:211-215`). | `test_score_checks_pins_before_reading_labels` (error) | M10b killed; **M11b, N13 survive (R2)** |
| F3 | Label-free checks before the FREEZE (`tf25_precheck.py`). `SCORING.lock` plus a `score_started` row (`tf25_look.py:608-622`). Rows are planned and validated, and non-finite values become skips (`:547-608`). `SCORE_FAILED` record; `check_sealed` refusals. | `test_score_failure_after_lock_is_recorded_and_not_retryable` (error); `test_planned_rows_skip_non_finite_values` (failed); `test_scoring_lock_and_failure_record` (failed) | M3a/b/c, N3, N5, N6, N6b killed; M3d survives (redundant with the started row) |
| F4 | `install_handlers` before the claim; `except BaseException` → `mark_aborted` (`:892-908`); `signals_blocked` (`tf25_look.py:117-124`) | `test_claim_comes_before_any_tf25_load_and_failures_abort` (error); `test_signal_after_the_claim_leaves_an_abort_record[15]` and `[2]` (failed); `test_signals_blocked_defers_delivery` (failed) | M14, M14b, M14c, N4 killed. **The protection is incomplete: R1.** |
| F5 | `look_rows` drops the reserved water bodies from a hash-pinned list (`tf25_look.py:128-132`, `:151`) | `test_look_rows_strata_exclusion_s2_and_dt`, `test_exclusion_list_is_hash_checked` (error) | M5a–M5d killed |
| F6 | `precheck` (`:262-288`) and the refits with their reproduction run before the claim (`lite_tf25_look.py:879-891`). The S9 list is checked in `base_inputs`. After the claim, the validation identity is enforced (`:245-256`, `:333-335`). | `test_reproduction_failure_refuses_before_the_claim` (error) | M6b killed; **M6f, N14, N15, N15b, N17 survive (R2)** |
| F7 | `environment` and `verify_environment` (`tf25_look.py:292-338`): python, CUDA, cuDNN, 10 packages, GPU 9 by UUID and driver; checked before the claim and before scoring | `test_environment_and_device_check` (failed) | M25, M25b killed; **N16, N16b survive (R2)** |
| F8 | `RUNTIME_MODULES` (`lite_tf25_look.py:103-112`); `candidate` refuses when the rehearsal's runtime closure has a module outside the code closure (`:775-778`); `lite/export.py` and `runlog.py` are now pinned | none; the candidate check is operational (it found 5 modules, D23-15) | **M11, M11c survive (R2)** |
| F9 | 39 new or rewritten tests | §4 | §4 |
| F10 | `require_authorisation` needs the lead's tool (`stamp_prereg.py`), `written_by: lead` and the FREEZE's sha (`tf25_look.py:481-490`). No `authorise` subcommand. `freeze --expect-candidate` (`:849-850`). | `test_authorisation_is_lead_only` (failed); `test_no_authorise_subcommand_and_no_tabpfn` (failed); `test_freeze_binds_…` (error) | M12a/b/c, N9 killed |
| F11 | `check_reproduction` (`tf25_look.py:405-424`): presence and count per required refit (59 cells); tolerance; S8 nested exact (`np.array_equal`, `equal_nan`) | `test_reproduction_requires_presence_tolerance_and_exact_s8` (failed) | M6a, M6c, M6d, M6e killed |
| F12 | B = 10,000 for every comparison in every stratum; `ensemble_vs_fixed_not_credited`; every-seed rows; the row-weighted difference as its own row; `turb_ntru` note | `test_score_end_to_end_…` (error) | N20 survives (chl-a direction; R2) |
| F13 | `keys_counts` carries lake-population counts (Secchi primary: 212 chips in 169 water bodies, not 195); `n_groups` in every score row's `extra` | `test_score_end_to_end_…` (error) | — |
| F14 | `anchor_files` (`tf25_look.py:641-647`); `SCORED.json` and every row carry the artefact hashes | `test_anchor_files_hashes_and_freezes` (failed) | N7 killed |
| F15 | `freeze` refuses while a pinned file is writable; the chmod list matches exactly (§1) | `test_freeze_binds_…` (error) | N8 killed |
| F16 | Unchanged (Info). `score` still loads the national table. The label-free check now reads TF25 sites only (480,545 rows at 1,539 sites). | — | — |
| F17 | `s2_guard`, `feature_guard` (98/30/56 allowlist), `training_teacher` (`lite_tf25_look.py:158-162`) | `test_s2_guard_and_feature_guard` (failed); `test_teacher_reads_are_training_rows_only` (failed) | M4, M4b, N11, N12 killed |

## 3. New findings

### R1 — High (blocking). `signals_blocked()` does not hold signals, and `claim()` / `start_scoring()` run outside the recording `try`

**Where:**
- `tf25_look.py:117-124` (`signals_blocked` uses `pthread_sigmask` in the calling thread).
- `lite_tf25_look.py:892-894` (`TL.claim(fr)` before `try:`).
- `:918-921` (`TL.start_scoring(fr)` before `try:`).

**Why the mask does not hold.**
- `pthread_sigmask` masks only the main thread. During a protected section, 5–15 of this process's threads keep
  SIGTERM unblocked: the BLAS, OpenMP and CUDA threads (probe `probe_sigmask2.py`).
- The kernel delivers SIGTERM to one of them, and CPython flags it. When the main thread next re-takes the GIL, it
  runs the Python handler *inside* the section. That happens after any file write, `git` subprocess, hash or sleep.
- `probe_sigmask3.py`: `SystemExit` was raised inside `signals_blocked()` straight after a GIL-releasing call, in 3
  of 3 runs.
- The pin-18 test `test_signals_blocked_defers_delivery` passes only because nothing between its `os.kill` and its
  assertion releases the GIL.

**Effect.**
- `claim()` writes the marker, then the claim row (`log_result` runs `git` and hashes the package).
- `probe_claim_window.py` used the real `cmd_predict`, `claim` and `mark_aborted`, with the claim-row write slowed. A
  SIGTERM during that write ended the process (exit 143) with:
  - `TEST_LOOK.json` present;
  - **an empty registry: no claim row, no aborted row;**
  - no `ABORTED.json`.
- A re-run is refused by the marker. TF25 would be spent with no recorded outcome.
- The same mechanism hits `start_scoring()`: the lock is written but no `score_started` row and no `SCORE_FAILED`
  record follow. In `seal()` and the registration loop, failures are recorded (they sit inside the `try`), but the
  sections are not atomic.

**Fix.**
1. Defer with a flag, not a mask. Python handlers always run in the main thread, so:
   - inside a critical section, the handler records the signal and returns;
   - at the section's end, the recorded signal is raised (`SystemExit(128+s)`, or `KeyboardInterrupt` for SIGINT).
2. Enter the `try` first and call `claim()` inside it. The handler marks the look aborted only if this process wrote
   the marker: check its pid, host and FREEZE sha. Do the same for `start_scoring()` and the lock.
3. Add two tests that fail on pin 18:
   - SIGTERM inside `signals_blocked()` around a GIL-releasing call, with a second thread alive, must be deferred;
   - a child process signalled during a slowed claim-row write must leave an abort record.

### R2 — Medium (blocking). Guards that still have no killing test

The surviving mutants (§4) are mostly guards the fixes rely on:

| Mutant | Guard without a test |
|---|---|
| M11, M11b, M11c | The closure check, in `predict` and `score`, and its runtime imports (F2, F8) |
| M10c | `predict`'s `verify_pins` |
| N13 | `main` verifying the FREEZE's own pin |
| M6f | The post-claim validation identity |
| N14, N15, N15b | `precheck`: its call before the claim, scene coverage, band medians |
| N16, N16b | The environment checks in `predict` and `score` |
| M20c | The population mask of the paired comparisons (Secchi and chl-a lake-only) |
| N17 | The S9 target-list check |
| N20 | The every-seed direction for chl-a |
| M17 | The sample-key guard |
| M24 | The fence's "both fixed comparators" rule. The selection test no longer asserts `passes_on`. |
| N6b | `score`'s `BaseException` path. No test interrupts scoring. |
| N21, N22, N23 | Signal protection of the claim, the seal and the registration. R1's tests cover these. |

`tf25_precheck` (presence-only loading) has no test at all.

Also:
- **M2b**: a direct WQP read added to `predict` is not caught. Only `load_labels`'s own sealed-row check exists.
  - Optional: a `sys.addaudithook` that refuses any open of `wqp_discrete/` in the `predict` process.
- **M3d**: survives because the `score_started` row already refuses. That is benign.

**Fix.** Add one test per guard that fails on its mutant. Tests are pinned, so they go in the same new pin as R1.

### R4 — Low. Pin 18 does not list six modules of the look's closure

The six modules:
- `sentinel/data/sonde_splits.py`;
- `sentinel/models/lite/export.py`, `guard.py` and `splits.py`;
- `sentinel/models/sonde/__init__.py` and `sonde/guard.py`.

The FREEZE candidate pins all six, and `verify_pins` checks them before the claim and before scoring, so integrity
holds. But P3-1 asks the code pin itself to list every file a run uses. Fix: the pin tool takes the look's
`RUNTIME_MODULES` into its closure.

### R5 — Low. The presence frame keeps detection-limit values

**Where.** `tf25_precheck.py:49-61`.
- Only `value` is reduced to presence.
- `detection_limit` is a label-side number (`lim_*` in this project) and enters pandas for every TF25 window row.

**Status.** Nothing is output from it: the report is counts only, verified.

**Fix.** Reduce `detection_limit` to presence too, or drop it. The checks need only presence.

### R6 — Low. The score rehearsal exercised FNU only

`val_p2` holds only FNU labels. So the real-data rehearsal never ran:
- Secchi and chl-a (lake population);
- turbidity and TSS;
- the Holm-4 family;
- every-seed;
- `ensemble_vs_fixed`;
- chl-a balanced accuracy;
- the TabPFN sentence.

The synthetic end-to-end test covers all of them.

**Suggested.** A score rehearsal on `national_val` (validation labels) through `score_core`, writing to the
rehearsal namespace only.

### R8 — Medium (blocking unless the lead rules otherwise). The revised no-TabPFN ruling is not implemented

**What rev1 changes.** `LEAD_RULING_NO_TABPFN_20261208_rev1.md` (sha `4b4e7a2a…`, row `646092e919b2`, stamped 16:08
EST during this review):
- It keeps "no TabPFN anywhere" and withdraws the safeguard.
- **N-2:** a frozen strongest *simple* baseline that is a TabPFN model is replaced by the strongest non-TabPFN simple
  baseline, chosen by the same stamped rule from the same registered rows. The replacement is recorded in a
  deviations entry stamped before the FREEZE.
- **N-3:** a fixed label text. Its M7 line: "the Secchi sentence becomes the N-3 text".

**What pin 18 does, written before rev1.**
- It drops S10 without a replacement, so Secchi and TSS each keep only P3b-1e-4 and the carrier's Holm family has 4
  tests.
- It writes the withdrawn sentence (`tf25_look.py:350-352`).
- M7's D23-16 (appended 16:09 EST, no code changed) plans only the sentence, for pin 19.

**What N-2 would select.** By §23.7(a)'s rule (the strongest simple baseline, "a tuned GBM on the same data" in part
1; S1–S9, with S11 excluded as the attribution control), the registered national-validation rows give:

| Target | Strongest non-TabPFN simple baseline |
|---|---|
| Secchi | S5 `gbm_ctx`, 36.511 (`41d666b6c7a0`); S6 is next at 36.517 |
| TSS | S8, 90.373 (`6a6139dd97ba`) |
| Turbidity | unchanged: S8, 84.333 |

**Effect.** With these comparators the fence and the selection are unchanged:
- both arms pass on Secchi;
- `r3dec_cf` also passes on turbidity;
- S ties, so `r3dec_cf` is selected.

The Holm family returns to 6.

**Fix.** The lead says whether N-2 applies to M7's descriptive look. Its general text covers M7; its M7 line names
only the sentence.
- **If it applies:**
  - `FIXED` becomes Secchi {S5, P3b-1e-4}, turbidity {S8, P3a-3e-4}, TSS {S8, P3b-1e-4};
  - a deviations entry records the replacement with its rows;
  - the selection record and tests are updated.
- **Either way:** `TABPFN_SENTENCE` becomes N-3's text verbatim, with a test of the exact string.

### R7 — Info

1. **The authorisation `--file` path.** The authorisation key must be exactly
   `docs/preregistration/FREEZE_lite_tf25.json`, because `stamp_prereg.py` keys `extra.sha256` by the argument as
   given. Any other form is refused, which fails closed.
2. **Pinned-file directories are writable.** See §1. `verify_pins` covers this.
3. **The lead tool is writable.** `scripts/lead/stamp_prereg.py` is 0664.
4. **F18 is unchanged.** M2 buffer points are not dropped. This is not a violation.

## 4. Mutation set, re-run on pin 18

**Method.**
- 78 single-edit mutants on scratch copies (`probes/mutants18.py`): my original M1–M25, adapted, plus N1–N23 for the
  new guards.
- Each was run against the three TF25 test files with `-x`.

**Result: 56 killed, 22 survive** (`probes/mutation18_results.tsv`).

| # | Mutant | Result |
|---|---|---|
| 0 | M1a `claim()` removed from `predict` | killed |
| 1 | M1b `require_open_claim` removed from `load_look_inputs` | killed |
| 2 | M1c TF25 chips loaded before the claim | killed |
| 3 | M2a `score` skips `check_sealed` | killed |
| 4 | M2b `predict` reads WQP directly after the claim | **survives** |
| 5 | M2c `load_labels` sealed-row guard removed | killed |
| 6 | M3a rescore refusal (`SCORED.json` and rows) removed | killed |
| 7 | M3b rescore refusal by registry rows removed | killed |
| 8 | M3c rescore refusal by `SCORED.json` removed | killed |
| 9 | M3d `check_sealed` lock / failed-file refusal removed | **survives** (redundant) |
| 10 | M4 an S2 pairing id reaches the rows | killed |
| 11 | M4b `s2_guard` disabled | killed |
| 12 | M5a dropped strata kept | killed |
| 13 | M5b `STRATA` gains `dropped_m2` | killed |
| 14 | M5c F5 reserved exclusion removed | killed |
| 15 | M5d exclusion-list hash check removed | killed |
| 16 | M6a refit tolerance 0.01 → 1e9 | killed |
| 17 | M6b pre-claim reproduction failure no longer refuses | killed |
| 18 | M6c `check_reproduction` forced pass | killed |
| 19 | M6d S8 nested exactness not required | killed |
| 20 | M6e required-refit presence not required | killed |
| 21 | M6f post-claim validation identity not enforced | **survives** |
| 22 | M7 claim refusal on existing rows removed | killed |
| 23 | M8 seal-once refusal removed | killed |
| 24 | M9 `open_claim` pid/host binding removed | killed |
| 25 | M10 `verify_pins` never refuses | killed |
| 26 | M10b `score` does not verify pins | killed |
| 27 | M10c `predict` does not verify pins | **survives** |
| 28 | M11 `check_closure` never refuses | **survives** |
| 29 | M11b `score` does not check the closure | **survives** |
| 30 | M11c runtime modules not imported for the closure | **survives** |
| 31 | M12a authorisation: `written_by` not checked | killed |
| 32 | M12b authorisation: lead tool not checked | killed |
| 33 | M12c authorisation: FREEZE sha not checked | killed |
| 34 | M13 `load_frozen` accepts a candidate | killed |
| 35 | M14 abort record removed from `predict` | killed |
| 36 | M14b `predict` catches `Exception` only | killed |
| 37 | M14c signal handlers not installed before the claim | killed |
| 38 | M15 censored values not cleared (D23-14) | killed |
| 39 | M15b censored values not cleared and no consistency check | killed |
| 40 | M16 partition guard removed | killed |
| 41 | M17 sample-key guard removed | **survives** |
| 42 | M18 modified sealed file accepted | killed |
| 43 | M19 unlisted sealed files accepted | killed |
| 44 | M20 Secchi/chl-a population → every class | killed |
| 45 | M20c paired comparisons ignore the population | **survives** |
| 46 | M21 `dt_label_days` no longer from keys | killed |
| 47 | M22 A2 becomes row-weighted | killed |
| 48 | M23 tie rule → \|ΔS\| < 0.01 | killed |
| 49 | M24 fence: one fixed comparator suffices | **survives** |
| 50 | M25 GPU 9 not required | killed |
| 51 | M25b GPU UUID / name / driver not compared | killed |
| 52 | N1 FNU/SSC alias removed (F1) | killed |
| 53 | N2 `score_table` alias path removed (F1) | killed |
| 54 | N3 non-finite planned values not skipped (F3) | killed |
| 55 | N4 `signals_blocked` blocks nothing (F4) | killed |
| 56 | N5 scoring lock not taken (F3) | killed |
| 57 | N6 score failure not recorded (F3) | killed |
| 58 | N6b `score` catches `Exception` only | **survives** |
| 59 | N7 score artefacts not set 0444 (F14) | killed |
| 60 | N8 `freeze` accepts writable pins (F15) | killed |
| 61 | N9 `freeze` accepts any candidate (F10) | killed |
| 62 | N10 `no_tabpfn` guard disabled | killed |
| 63 | N11 feature allowlist disabled (F17) | killed |
| 64 | N12 teacher read allowed for look rows (F17) | killed |
| 65 | N13 `predict`/`score` verify the newest pin, not the FREEZE's (F2) | **survives** |
| 66 | N14 `precheck` not called before the claim (F6) | **survives** |
| 67 | N15 `precheck`: scene coverage not checked (F6) | **survives** |
| 68 | N15b `precheck`: band medians not checked (F6) | **survives** |
| 69 | N16 `predict` does not verify the environment (F7) | **survives** |
| 70 | N16b `score` does not verify the environment (F7) | **survives** |
| 71 | N17 S9 target-list check removed | **survives** |
| 72 | N18 TabPFN sentence dropped for Secchi | killed |
| 73 | N19 S10 back among the fixed comparators | killed |
| 74 | N20 every-seed direction for chl-a ignored | **survives** |
| 75 | N21 claim not signal-protected | **survives** (R1) |
| 76 | N22 seal not signal-protected | **survives** (R1) |
| 77 | N23 registration writes not signal-protected | **survives** (R1) |

## 5. D3: the re-implementations against their published recipes

**Rule (part 2, D3).** A faithful re-implementation counts as the published comparator only if:
- it follows the paper's architecture and training recipe;
- **every deviation is listed**;
- an independent reviewer checks it.

The arch-v2 rulings (Q7) already require the wording "CyFi-style" and "HydroVision-style re-implementation on NAIP",
with the differences listed in every table.

### P3a / P3b against HydroVision (Deshmukh, Wilchek, Batarseh; arXiv:2509.01882 v2, 3 Sep 2025)

**The paper's recipe:**
- DenseNet121 among four CNNs and a ViT, with ImageNet weights and **the last 10 layers unfrozen**.
- The head: global average pooling → **Dense 512 or 1024, ReLU, L2** → (dropout 0.3–0.5 in the search) →
  **one linear output**.
- **224×224 RGB**, normalised with the model's own preprocessing.
- Random horizontal flip only, and none for turbidity.
- **One model per parameter.**
- Adam or SGD, with learning rate (1e-5–1e-3) and batch size set by Bayesian search, and ReduceLROnPlateau.
- **At most 50 epochs, early stopping after 5 epochs without improvement, and the best checkpoint by validation
  loss.**
- 80/20 split. The loss is not stated.

**The re-implementation** (`nets.py:282-337`, amendment §5):
- the same backbone and ImageNet transfer;
- a 4-band stem (the NIR filter is the mean of the RGB filters);
- GAP → `Linear(1024 → 2 per target)` (μ and log σ²), with no hidden layer, dropout or L2;
- **all layers trained**, with a backbone learning rate;
- **one multi-target model** with an NTRU offset;
- 256-px NAIP chips;
- the candidate's crops and augmentation;
- β-NLL + Tobit on log10 targets;
- AdamW, heads 1e-3, backbone {1e-4, 3e-4}, batch 32;
- **a fixed 80 epochs with no early stopping**.

**Listed as deviations:** the 4-band stem, and the shared crops, augmentation, loss and epochs.

**Not listed:**
- the head (no hidden dense layer, no dropout or L2);
- full fine-tuning against 10 unfrozen layers;
- multi-output against one model per target;
- no early stopping, scheduler or Bayesian search;
- 256-px 4-band input against 224-px RGB.

### P2a / P2b against CyFi (Dorne et al. 2024; `drivendataorg/cyfi`, `cyfi/config.py`)

**CyFi's recipe:**
- **27 image features:** the means of 14 Sentinel-2 bands (including WVP and AOT); `percent_water`; `green95th` and
  `green5th`; green/red, green/blue and red/blue; green95th/blue and green5th/blue; NDVI from B04–B07; and
  `AOT_range`.
- Also `month`, `days_before_sample` and `land_cover`.
- Water pixels are SCL class 6.
- The **most recent image within the 30 days before (and including) the sample** is used, with under 5 % cloud.
- The box is 2,000 m.
- LightGBM (31 leaves, learning rate 0.1, feature fraction 0.6, early stopping at 100 rounds, 5-fold) on log
  density.

**P2a** (`tabular.py:106-132`): 30 features.
- Per-band mean, min, max, p05 and p95 for the 4 NAIP bands.
- B/R, G/R, B/G, NIR/R, NDVI and NDWI.
- Green p95/p05.
- Percent water, month and signed days.

**Listed:** the 154 m field, no land cover or AOT, and the frozen `GBM_PARAMS`.

**Not listed:**
- **the feature set itself**: min/max/p05/p95 on every band, and a different ratio set;
- **the water mask**: dark-NIR in place of SCL;
- **the timing**: an image on either side of the sample within ±1 d (Secchi ±7 d), against the latest image up to
  30 d *before* it.

**Assessment.**
- Both are reasonable NAIP adaptations, but under D3 neither deviation list is complete.
- No claim depends on them, because Lite is descriptive (L1).

**Fix (R3).** Before the write-up names P2a, P2b, P3a or P3b, complete each deviation table and keep the "-style"
wording.

## 6. The nested S8 cross-fit and the other look scripts

**S8 nested** (`r3dec.py:70-105`, `tabular.py:312-342`).
- The outer folds are water-body hashes. Each outer model is fitted on the inner folds only. Its first stage is
  inner out-of-fold (fold *k* is empty inside).
- Its teacher columns are GBMs trained on the inner rows' teacher μ, and predicted for every other row from the 98
  features. **No held-out or evaluation teacher value is used.**
- Evaluation anchors are the mean of the five outer models.
- No evaluation leakage was found, and reproduction is exact.
- Info: national and P2 training rows use different water-body id spaces. A physical water body shared by a national
  and a P2 training site could straddle outer folds. That could only make the 60 P2 rows' training anchors slightly
  optimistic.

**Other look scripts:**

| Script | Result |
|---|---|
| `lite_r3dec_train.py` `perseed` | Rows re-verified (§1) |
| `lite_r3dec_carrier.py` | The three ruled parity conditions at 1e-4 on every validation row; budgets with the anchor counted; latency labelled as a desktop proxy. Consistent with row `49b1225c9eff`. |
| `lite_tf25_reserved_exclusion.py` | Keys and roles only. The partition is reproduced, and 54 water bodies equal the lock's `dropped_reserved`. |
| `tf25_precheck.py` | R5 |
| `tf25.py` / `build_lite_tf25.py` | Keys only; strata as reviewed (F5 is handled in the look) |
| WaterMAE (`wmae.py`, `lite_r3dec_wmae*.py`) | Its corpus excludes every TF25 site of any stratum (dropped included) within 2 km, the Test-N, `test_time_n` and `test_p2` sites, and M2 test-role points. No WQP row is read. Not part of the look (it failed gate 2). |
| `lite_r3dec_determinism.py` and the refit-check scripts | Evidence only. Their checks are superseded by the look's own pre-claim reproduction and post-claim identity, and S10 is moot. Not re-reviewed line by line. |
| The D2/D3 descriptive-row script | Not in pin 18, so not reviewed |

## 7. Before the FREEZE

**Required (blocking), each with a test that fails on pin 18:**
- R1;
- R2;
- R8: the lead's ruling on N-2, and the N-3 sentence. Together with D23-16, these go into the same pin 19.

**Then:**
1. The new pin.
2. Both rehearsals on it.
3. The label-free run on it.
4. The new candidate.
5. A focused check of the R1, R2 and R8 diffs and the new candidate.
6. The chmod list, re-derived from the new candidate.
7. `freeze --expect-candidate <sha>`.

**Before the write-up:** R3 (D3 deviation tables), with "-style" wording. The D23-14 count is registered from the
anchored `label_report.json`, as the lead ruled.

**Recommended:** R4–R6.

## 8. Evidence and stability

**Evidence.** Everything is in
`/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/lite_tf25_rr/`:

| File | What it holds |
|---|---|
| `snap_start.json`, `snap_end.json` | sha256 of all pinned files at the start and the end |
| `p18/`, `p13new/` (pin-13 code with the new tests), `mut/` | The scratch trees |
| `p13_new_tests_outcome.txt` | Per-test results of the new tests on pin 13 |
| `probes/mutants18.py`, `run_mutants18.sh`, `mutation18_results.tsv` | The mutation set |
| `probes/probe_sigmask*.py`, `probe_claim_window.py` | R1 |
| `chmod_check.json` | The 103-file comparison |

**Stability.** Snapshots were taken at 16:05, 16:21, 16:30 and 16:34 EST.
- Every one of the 200 files compared kept its sha256, apart from the append-only deviations log:
  - pin 18's 98 files;
  - the candidate's 176 files;
  - the candidate, pin 18 and the governing texts.
- The deviations log gained D23-16 at 16:09 EST. It is a plan; no code changed.
- The lead stamped `LEAD_RULING_NO_TABPFN_20261208_rev1.md` at 16:08 EST (R8).
- The newest code pin stayed 18. The look stayed unused: no `tf25_test*` row, no authorisation row, no FREEZE, no
  look directory.
- The only repository file I wrote is this review.
