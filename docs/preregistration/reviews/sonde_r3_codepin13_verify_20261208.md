# Verification: M1 SENTINEL-Sonde code-pin entry 13 (advisories A1–A3 of the entry-12 re-check)

**Date:** 2026-12-08, about 07:00–07:10 UTC.

**Reviewer:** the independent Claude agent of the earlier M1 reviews. The verification was read-only.

**Why a separate file:** `sonde_r3_codepin12_recheck_20261208.md` is pinned by the lead's stamp of entries 11 and 12 (row `e7e154951b5a`) and is now 0444, so it is not appended to.

**Entry under check:**
- `docs/preregistration/sonde_round3_codepin_13.md`, sha256 `3c92d491…d994` (equal to `extra.file_sha256`);
- registry row `677a2d98f1c5` (07:01:50Z);
- it supersedes entry 12 (`9f13e340d3b6`).

**Integrity and environment:**
- The development gate passes on entry 13's 73 pins.
- Git HEAD is still `c0606d7`.
- The entry-12 copies of the two changed code files came from the code snapshot and driver copy of run `20261208T065252Z_cv_smoke_e12`. Both hash to entry 12's pins. That tree's 67 non-test files all match entry 12.
- Tests: 4 threads, `nice -n 15`, one file at a time.

## Verdict: **PASS**

| Item | Entry 13 | Evidence | Status |
|---|---|---|---|
| **A1** | `guard._is_project_line`: a line is dropped only if it starts with `-e ` and its egg name, the text after the last `#egg=` and before any `&`, is **exactly** `sentinel` (case-insensitive, `_` = `-`). | **Real sentinel2 freeze:** still exactly 1 line excluded (the project's); the pin re-computes to `19a9cedf…`; replacing the project's commit leaves it unchanged. **Probe:** an added `-e …#egg=sentinelhub` line now counts; a change to it changes the hash. **Test:** `test_freeze_filter_drops_only_the_projects_own_line` (sentinelhub and sentinelsat kept, other editables count). It **fails on entry 12's code** and passes on entry 13. | **Done** |
| **A2** | Tests for the two refusals | `test_reference_rows_the_candidate_lacks_are_refused` covers `align_reference`. `test_micro_batches_are_refused_for_an_own_loss_model` covers `accumulate` on the RNN-ED. Both pass on entry 13, and also on entry 12, as expected: they test refusals that already worked. | **Done** |
| **A3** | `sonde_r3_cv.SELECT_LATEST_MIN = 60`. In `phase_fit`, once both stages are done, a `padron*` arm whose segment has used more than 60 minutes logs and **exits 75** before the stage choice. | The next segment rebuilds, finds both stages DONE, so `train` returns at once, and runs the choice early. The 60 minutes count from the segment's start, build included, and training already stops within the 95-minute budget. A choice therefore starts within 60 minutes and costs minutes: two checkpoints on the calendar rows, about 5 % of the early-stopping rows. No job passes 2 h. No automated test; verified by reading the code. | **Done.** See the note. |
| **Diff** | Code: `guard.py` (A1), `sonde_r3_cv.py` (A3 constant and check), tests in cv, guard and padron. Dependencies, data, external pins and the verify map are unchanged; both environment hashes are unchanged. | A full `diff` of the two code files from entry 12 shows only these hunks. | **Nothing else changed** |

**Tests on entry 13:** all **118** round-3 tests pass: templates 6, score 7, guard 18, ensemble 4, nets 9, cv 7, chronos 4, padron 21, mf2lstm 11, gbm 12, review_fixes 4, sensor_mask 15.

**Note (Low, not blocking):** the A3 exit returns 75 without the `parity(…, status="budget", gpu_minutes=…)` record that the two stage exits write. That segment's GPU minutes are therefore missing from the parity log; the run log's `wall_min` still has them. Add the same record before the A3 exit so S-4's GPU-hour count stays complete.
