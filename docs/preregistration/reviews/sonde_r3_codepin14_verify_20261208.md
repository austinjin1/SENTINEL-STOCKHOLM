# Verification: M1 SENTINEL-Sonde code-pin entry 14 (the A3 exit's GPU-minutes record)

**Date:** 2026-12-08, about 07:10–07:15 UTC.

**Reviewer:** the independent Claude agent of the earlier M1 reviews. The verification was read-only.

**Entry under check:**
- `docs/preregistration/sonde_round3_codepin_14.md`, sha256 `48dacd9a…69ed` (equal to `extra.file_sha256`);
- registry row `eac6719c7518` (07:09:43Z);
- it supersedes entry 13 (`677a2d98f1c5`).

**Integrity:**
- The development gate passes on entry 14's 73 pins.
- Every executed `sentinel` module is pinned.

**How entry 13's driver was recovered:** I rebuilt entry 13's `sonde_r3_cv.py` from entry 12's hash-verified run copy plus the two A3 hunks. It hashes exactly to entry 13's pin, `7bd89aec…`, and the diff below is taken against it.

## Verdict: **PASS**

**The fix:**
- A new helper, `sonde_r3_cv.exit_resume(…)`, writes the parity record `phase="fit"`, `status`, `seed`, `targets`, `gpu_minutes` and `codepin_row`, then returns `EXIT_RESUME`. These are the same fields as the two former inline records.
- All three exit-75 paths of `phase_fit` now return through it:
  - stage 1 over budget (`status="budget"`);
  - stage 2 over budget (`status="budget"`);
  - the A3 exit before the Padrón stage choice (`status="budget_before_stage_choice"`).
- So S-4 counted from the parity log is complete.

**The test:** `test_every_resume_exit_writes_gpu_minutes`.
- It checks that the helper writes a parity record with the status and the GPU minutes (about 1.5 for 90 s), and returns 75.
- By inspecting the source, it checks that `phase_fit` has no bare `return EXIT_RESUME` and exactly three `return exit_resume(` calls, so all three exits are covered.
- It **fails on entry 13's code** and passes on entry 14.

**Nothing else changed:**
- Code: only `scripts/train/sonde_r3_cv.py` (the helper and the three exits) and `tests/test_sonde_r3_cv.py` (the new test).
- The full diff of the driver from entry 13 has no other hunk.
- Dependencies, data, external pins and the verify map are unchanged.

**Tests on entry 14:** all **119** round-3 tests pass (4 threads, `nice -n 15`, one file at a time): templates 6, score 7, guard 18, ensemble 4, nets 9, cv 8, chronos 4, padron 21, mf2lstm 11, gbm 12, review_fixes 4, sensor_mask 15.
