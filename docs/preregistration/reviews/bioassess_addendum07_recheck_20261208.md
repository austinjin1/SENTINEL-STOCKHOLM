# Independent re-check: M5 SENTINEL-Biota code-pin entry addendum_07 (fixes R1–R8)

**Date:** 2026-12-08, about 00:54–01:10 EST.

**Reviewer:** the independent reviewer of `bioassess_addendum01_review_20261207.md` and
`bioassess_addenda02_06_recheck_20261208.md`.
- The review was read-only: no file was edited except this one, no registry row was written and nothing was fitted.
- Tests ran under the CPU rule: 4 threads, `nice -n 15`, one run at a time.
- Mutation probes ran only in scratch copies of the code.

**Entry:** `docs/preregistration/bioassess_round3_addendum_07.md`.
- sha256 `42016d4601c9875fc695e26fab10b419e1b6f5e8c335a3ecabbd44774db10d80`;
- registry row `4c84c1c44713` (2026-12-08T05:51:16Z), pre-review;
- 108 files.

**Integrity:**
- The row's `extra.files` equals the entry's table, and all 108 pins match the files on disk.
- Ten files changed from addendum_06: `fdev.py`, `bioset_ma.py`, `bioassess_f_ukdev.py`, `bioassess_f_final.py`, the
  MEMLMc probe, the comparator table, and four test files. Three files were added: the addendum_06 text, my re-check,
  and the registrar.
- **The addendum_06 baseline is exact.** For the "fails on the addendum_06 code" checks I used a scratch copy taken at
  00:31 EST. All 100 of its repository-relative files match the addendum_06 pins by sha256.

## Verdict: **PASS WITH FIXES (nothing blocking)**

**The blocking item, R1, is resolved.**
- `lgbm_full_tuned_2a`'s pool prevalence is now fitted on the candidate's whole training pool, with the per-taxon
  leave-one-out kept.
- The parity check compares pool sizes.
- The new R1 test **fails on the exact addendum_06 code**.
- **No `_2a` unit has run**, under any entry. `lgbm_full_tuned_2a__*` may run under addendum_07.

**R3–R8** are fixed, and each fix is pinned by a test that fails when the fix is reverted. **R2's code was already
right** in addendum_06.

**Fixes before the stamp (not blocking development):**
- **R2′ (Low–Medium).** The new kNN test still does not catch any of the three regressions its docstring names: a
  threaded scikit-learn search, argpartition, or an unstable sort.
  - All three survive, because with only 12 tied rows they all return rows 0–9.
  - With 600 tied rows, all three fail the same assertion. I checked this directly.
- **R1′ (Low).** The new parity pool-size comparison has no negative test: disabling it passes all 150 tests. The
  runtime guard does exist in the runner.
- **B′ (Low, latent).** The TabPFN-2.5 / 3.5 worker records wall seconds only, not user + sys. The 05:48Z line says
  every unit records user + sys. No TabPFN unit can run until the weights exist.

**Info:**
- The `ma` fits no longer log an epoch count, but the count can still be recovered to within about ±2 epochs from the
  log timestamps (§4).
- Two consequences of the budget rule are recorded in §3.

## 1. R1: `_2a`'s pool prevalence (blocking): resolved

**Code** (`fdev.py`):
- `fit_predict` captures the fold's training ids before any label filter (`pool_ids = train_ids`, L757).
- For a specification with prevalence, it builds the pool exactly as BioSet-MA does: `MA.usable_ids(S, pool_ids,
  modalities)` (L829–833). For `_2a` the modalities are both assemblages, so this is #7's pool:
  `MA.usable_ids(S, dev.training_ids(g), ("invertebrate", "diatom"))`.
- It passes the pool as `FFeaturizer.fit(TB, lab, prevalence_ids=…)` and records `parity["prevalence_pool_rows"]`.
- `FFeaturizer.fit` refuses prevalence without a pool (L364–368).
- The per-taxon leave-one-out of `pool_prevalence_columns` is unchanged: the own sample leaves n, and leaves a taxon's
  count only if it lists the taxon.

**Parity:**
- The runner computes `n_pool_of_7 = len(MA.usable_ids(samples, tr, FD.MODALITIES))` and passes it to
  `parity_against_pool`.
- `parity_against_pool` raises if a `_2a` unit's `prevalence_pool_rows` differs (`fdev.py:610–612`;
  `bioassess_f_ukdev.py:163, 171–172`).
- Both sides call the same function on the same ids, so the comparison catches a reverted pool (the labelled rows),
  not a common error.

**Test** (`test_r1_2a_prevalence_is_built_on_the_candidate_pool_not_the_labelled_rows`).
- **Setup.** It runs on the toy design with half the pool unlabelled for the target. It spies on `FFeaturizer.fit`.
- **Checks.** It asserts that the `PoolPrevalence` keys equal the candidate pool's invertebrate and diatom samples,
  and that `prevalence_pool_rows == len(pool) > n_fit_rows`.
- **On the addendum_06 code it fails:** `AssertionError: invertebrate`, because the keys are the labelled rows' samples.
- **On scratch probes of addendum_07 it fails, killed:**
  - with the pool reverted to the labelled rows;
  - with the pool built on invertebrate rows only (`AssertionError: diatom`).
- **Gap, R1′.** If the pool-size comparison inside `parity_against_pool` is disabled, every test still passes. Add a
  negative case to `test_2a_carries_prevalence_…`: a mismatched `prevalence_pool_rows` must raise.

**No `_2a` unit has run:**
- `ukdev/pred_r3/` has no `lgbm_full_tuned_2a__*` directory, and neither has `pred_r3_superseded/`;
- no registry row names `_2a`;
- the CPU queue is still finishing the MEMLMc `final` unit under addendum_05. It reaches `_2a` only after the
  relaunch under addendum_07.

**Latent, for the French runner.** `n_pool_of_7` is the UK design's #7 pool. On French development, the `_2a`
comparison must be with the pool of #2 / #3 for the track: the same `usable_ids` of the same training ids.

## 2. R2–R8

| Item | Fix | Test fails when the fix is reverted? | Notes |
|---|---|---|---|
| R2 | — (the code already had a stable brute-force kNN) | **Not effective.** `test_r2_knn_ties_pick_the_lowest_training_indices` *passes* with each of: scikit-learn's threaded search inside `knn_distance_predict`; `np.argpartition`; an unstable `np.argsort`. With 12 tied rows all three return rows 0–9. I checked on synthetic ties: with 600 tied rows all three deviate (threaded scikit-learn gives a mean of 6.30, not 4.5) | **R2′:** enlarge the tie set to about 600 rows (or compare with an explicit lexsort reference). The static check bars `KNeighborsRegressor` only inside `fit_predict`, not inside `knn_distance_predict`. The code itself is correct and empirically thread-invariant (previous re-check) |
| R3 | `label_all` passes `m_fixed` to row 4 (`bioassess_f_final.py:226`); the realised count is still reported | Yes. `test_r3_row4_multiplier_uses_the_g4_fixed_family` fails on the addendum_06 code ("Competitive" ≠ "Inconclusive (underpowered)") and on a scratch revert | Correct (amendment §1.2) |
| R4 | (test) The closure test requires `ew_scoring.py`, `hazards.py` and `early_warning.py` in `scoring_code_files()` | Yes. The "relative imports only in `__init__.py`" probe that survived in the previous re-check is now killed | Correct |
| R5 | (test) `test_r5_table_refuses_candidates` calls `stage_table(candidates=True)` with `load_dev` rigged to fail, and expects `SystemExit` | Yes. The probe `if False and a.candidates:` (message kept) is now killed ("read before refusing") | Correct: it tests the behaviour |
| R6 | `select_columns` keeps `__pm30d` columns only, even from a joint F-A + F-T `primary` (`bioset_ma.py:95`) | Yes. The joint-list case fails on the addendum_06 code | Correct |
| R7 | The MEMLMc probe records a content digest of `in.npz`'s arrays in every unit's cost record. A unit refuses on a mismatch, except `glove`, which is rebuilt; a non-glove unit refuses if `glove` came from other inputs; `combine` refuses mixed or missing digests (`bioassess_r3_memlmc_probe.py:159–170, 266–283, 331–333`) | (no test; plumbing) | Correct. The probe restarts from `glove` under addendum_07; an engineer's watcher sets the pre-07 units aside (Info) |
| R8 | (test) `FF.SWITCH == ftrack.SWITCHES["signature"]` | Yes. A drifted copy is killed | Correct |

## 3. The lead's unit correction: comparator budget in (user + sys) / 6

**The rule** (comparator-table line 2026-12-08T05:48Z, item 2). Every job counts (user + sys CPU seconds) / 6 / 3,600
job-hours against the G10 budget of 1,100 six-thread job-hours (amendment L385). Wall time is not used. This matches
the correction.

**Code:**
- **UK `refs` units** record `cpu_seconds` (the `RUSAGE_SELF` user + sys delta across the unit's six target fits; every
  thread of the process is included), `threads`, wall `seconds`, and `six_thread_job_hours = cpu / 6 / 3600`
  (`bioassess_f_ukdev.py:150–152, 176–182`).
- **MEMLMc probe units** record the `RUSAGE_CHILDREN` user + sys of the waited-for runner and `six_thread_job_hours`;
  `combine` sums them.

**Info:**
- **Per-process overhead is not counted.** The per-unit figures leave out what each process spends outside its units:
  loading `design.pkl`, building `TaxonBlocks`, the pool computation. That is about a minute per pass.
- **No automatic stop.** No code tallies the 1,100 h. G10's "stop and report" stays a manual duty.
- **B′ (Low, latent).** The TabPFN-2.5 / 3.5 worker records wall seconds only (`bioassess_r3_tabpfn_next_worker.py:86`).
  The 05:48Z line says every unit records user + sys. Add `getrusage(RUSAGE_SELF)` to the worker's meta before its
  first unit, and have the lead state whether TabPFN GPU jobs count against this CPU budget.

## 4. R12 and the `ma` logging

**R12** (05:48Z, item 3). Under ruling 1, "the best single comparator" of G6 and of the F-Z reports means, on
descriptive targets, the best of the comparators actually run. Every G6 / F-Z report must say so. This is recorded as
stated. Labelled cells are unaffected: they all face the authors'-code MEMLM and MEMLMc. The G6 / F-Z report code does
not exist yet (French runner), so the disclosure duty carries to that entry.

**`ma` logging.** For a non-timing fit, the stage now logs "fit done, about X GPU-h" (X rounded to 0.25 h) and peak
VRAM (`bioassess_f_ukdev.py:281–293`):
- the training-log metrics drop `epochs` and `epoch_seconds`;
- the unit JSON drops `epochs`, `epoch_seconds`, `fit_seconds` and `chunks`, and keeps `gpu_hours_rounded_quarter` and
  `"scored": false`;
- timing runs still log their per-epoch time, which the chunk length needs.

This is implemented as the lead ruled. Two facts the lead should know (Info; B2 is unaffected, because neither is a
validation number):
- **The count is still recoverable from timestamps.** Every log line carries an `HH:MM:SS` timestamp. The gap between
  a unit's "featurized" line and its "fit done" line, divided by the registered per-epoch time, recovers the epoch
  count. On the addendum_06 logs, where the true count is printed, the estimate lands within −1.2 to +2.5 epochs: for
  example 28.3 against 28, 15.2 against 15, and 22.8 against 24. `TrainingRun` also records each area's
  `duration_min` (two decimals) next to `featurize_seconds`. If the early-stopping epoch should really be hidden, drop
  the timestamp from the per-area lines and record one `TrainingRun` per pass, or round its duration.
- **The disclosed exception is still running.** The three workers still running started under addendum_06 (g7a, g7b,
  g10). They keep logging epoch counts until their pass ends; watchers then relaunch them under addendum_07. Five #7 /
  #10 unit records already carry `epochs`, all unscored.

## 5. Tests and probes

**Live addendum_07 code:**
- files: the nine M5-F test files (`test_bioassess_f.py`, `_testlook`, `_ukdev`, `_final`, `test_bioassess_r3_next.py`,
  `_f_taxa`, `_f_g4`, `_f_france`, `_f_labels`);
- **150 collected, 150 passed**, exit 0.

**The addendum_07 tests on the exact addendum_06 code:**
- R1, R3 and R6 fail.
- R2, R4, R5 and R8 pass, as regression guards should.

**Probes on addendum_07** (baseline passes):
- 7 killed: R1 ×2, R3, R4, R5, R8 (R6 was shown on the addendum_06 code).
- 4 survived: R1′ (pool-size check off), and R2′ ×3 (threaded scikit-learn, argpartition, unstable sort).
