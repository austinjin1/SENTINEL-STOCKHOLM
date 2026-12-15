# Review: M1 SENTINEL-Sonde code-pin entry 22 (GBM-hourly unit selection, `--phase gbm --units`)

**Date:** 2026-12-14. Every time below is UTC and comes from `date -u` during the check:
- the check started at 16:52:01Z;
- the entry-21-code test run ran at 16:53:02Z;
- the full suite, the gates and the end-of-check pin comparison finished at 16:59:51Z;
- this file was written from 17:00:15Z.

**Reviewer:** the independent Claude agent of the earlier M1 reviews. The check was read-only:
- no file was edited except this one;
- no registry row was written;
- nothing was fitted. All runs were CPU unit tests with fakes. No data or booster file was read.
- **Disclosure:** at the end, my gate check (CPU, about 15 s) overlapped with the last test file of the suite, so two of my processes ran at once for under a minute. No result depends on it.

**Entry under check:**
- `docs/preregistration/sonde_round3_codepin_22.md`, sha256 `24d9b334…` (equal to `extra.file_sha256`);
- row `10f7c00eebe3` (16:51:35Z);
- supersedes entry 21 (`ee4f4f451b55`), which is stamped `1dd853a76509`.

**Lead scope:**
- `--units` brings S-1 forward by running fold-1 Q19 units in parallel lanes.
- Each unit keeps its own seed derivation, store directory and lock, and nothing else changes.
- Tests must show that the selected-unit path calls exactly the same per-unit code.

**Integrity:**
- The development gate passes on entry 22's 79 pins: 72 files, 2 dirs, 3 packages and 2 environment freezes. Every executed `sentinel` module is pinned, and the snapshot gate passes.
- No sonde row follows entry 22.
- At 16:59:51Z all 44 code pins matched the disk.

**The pin diff (21 → 22):**
- **Code:** `scripts/train/sonde_r3_cv.py` (`06df41ed…` → `c6175824…`) and the new `tests/test_sonde_r3_gbm_units.py`.
- **Data:** `sentinel_runs/sonde/round3/folds.json` is added.
  - This is mechanical: the code-pin script has listed `folds.json` in its data set since entry 17, and the folds were made at 09:44:58Z (row `8a8aa8c9239d`).
  - The entry's notes do not mention it. It is not a code change.
- **Unchanged:** `gbm_hourly.py`, `gbm_resume.py` and every other pin.

## Verdict: **PASS**

| Item | Entry 22 | Evidence | Status |
|---|---|---|---|
| **One per-unit code path** | `fit_gbm_unit` is the only per-unit call, for both paths. Its body is the entry-21 `GBMHourly.fit_var_lead(v, ld, fit_rows=…, es_rows=…, use="real", store_root=store, process=proc, config=config, log=log)`, argument for argument; I checked it against the entry-21 diff. | `test_selected_units_call_exactly_the_sequential_per_unit_code` compares every keyword argument of a lane's calls with the sequential run's calls for the same units. All are identical or the same object, except each run's own GPU process and logger. | **Done** |
| **Seeds, store and lock unchanged** | All three live inside `fit_var_lead` and `gbm_resume`, which are untouched:<ul><li>**seed:** `cfg.seed` and the booster parameters, independent of unit order;</li><li>**store:** `unit_dir(store_root, v, lead)`;</li><li>**lock:** `fcntl.flock` per unit directory. The kernel releases it if a lane dies, so there is no stale lock.</li></ul>A resumed or loaded booster whose rows, seed or settings differ is a hard `ResumeError`. | Code read. All ten cards are RTX 2080 Ti, so a lane's card is the same model as the sequential run's. | **Done.** See note 1. |
| **The lane path** | `gbm_units` validates the selection: the stamped order, or the units given (unknown units refused, duplicates dropped). A held unit is skipped (`UnitBusy`), nothing is predicted, and a `phase="units"` parity record holds `proc.summary()`. `ProcessBudgetReached` still exits 75, and `proc.finish()` still writes the GPU-hours row. | The tests cover parsing, skip and no prediction. | **Done** |
| **The sequential path** | It waits for a held unit instead of crashing; on entry 21 it raised `UnitBusy`. `proc.require_room` runs before each 60 s wait, so the budget exits 75. Once the lane finishes, the unit loads from the store. | The tests cover the wait, the budget check before waiting, and exit 75 when no room is left. | **Done.** See note 2. |
| **The tests fail on entry 21** | `tests/test_sonde_r3_gbm_units.py` (4 tests) | On the entry-21 driver (`06df41ed…`), 4/4 fail: no `gbm_units`; `phase_gbm` takes no units (×2); `UnitBusy: temp_c_mean\|6`. | **Done** |
| **Nothing else changed** | The `--units` CLI flag and `phase_gbm`'s new argument | Full diff against my hash-verified entry-21 copy | **Nothing undeclared** |

**Full suite on entry 22:** all **164** round-3 tests pass, across 19 files (gbm_units 4; the other 18 as at entry 21).

## Notes (not blocking)

1. **Byte identity on real data is M1's scratch check.** The unit tests use fakes, so they show that the same code runs, not that the boosters come out the same. That is M1's scratch byte check: one finished temperature unit, refitted through `--units` and compared byte for byte. I agree with the condition M1 set: lane outputs count only if that check matches.
2. **A waiting sequential process holds its GPU idle.** That wait counts toward its GPU wall time (S-4) while a lane works the same unit. It is cost only, but count the lanes' GPU-hours rows and the sequential row as they are; nothing is double-fitted.
3. **S-4 has two records of a lane's GPU time.** The `phase="units"` parity record repeats the GPU process summary that `proc.finish()` also writes as a registry row. S-4 should count one of them.

**Reviewer artefacts** (scratchpad, not pinned): outputs in `rv22_results/`.
