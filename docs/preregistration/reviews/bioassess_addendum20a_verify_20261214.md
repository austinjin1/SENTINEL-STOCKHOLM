# Independent verification: M5 SENTINEL-Biota round 3, code-pin entry addendum_20a

**Date:** 2026-12-14, 04:10–04:22 EST (times from `date` on the host).

**Reviewer:** the independent reviewer of addendum_20 (`bioassess_addendum20_review_20261209.md`).
- Read-only: only this file was written.
- Tests and mutations ran in scratch copies (`tree20a`, `tree20a.mut`) under the CPU rule.

**Entry:**
- sha256 `cd3e6b2e653e4f5b9498422eec02fa36fe82167dcfb28e17d75982ed46b8ae29`, row `ac79ba25e7ba` (09:09:05Z), 267 files.
- `extra.files` equals the table, the code pin equals the entry's hash, and `pre_review` is true.
- At 04:22, all 267 pins match.
- **New files only.** No pinned file of addendum_20 changed. The added files are:
  - `bioassess_r3_member_units_20b.sh` and `bioassess_r3_memlm_units_20b.sh`;
  - the registrar and `test_bioassess_r3_a20a.py`;
  - the addendum_20 document.
- The five new files are byte-identical to their `a20a_stage` copies.

## Verdict: **PASS**

It meets both conditions of the addendum_20 review, and the UK `b2_lgbm_zs` path is sound.

## 1. The addendum_20 conditions

| Condition | Verdict | Evidence |
|---|---|---|
| Decision rules tested again (M11–M13) | **PASS** | Re-running the review's own mutations with the a20a tests, all three are caught: M11 (C-single ignores G7), M12 (ens_f member on any track) and M13 (0.002 tie removed). The new tests are `test_a20a_decisions_*`. |
| V4: no dropped model in a swap pool | **PASS** | French: `pool_mean` added to `listed_singles` (V4) is caught. UK: the `fzr_swap` eligible list widened to every stored model (V4b) is caught. |
| V9: the done-marker re-check after a claim | **PASS** | Removing it from the pinned, running `memlm_units_20` (V9) is caught, as is removing it from the UK track of `member_units_20b` (V9uk). The test forces the race: a `mkdir` on PATH writes the done marker at the moment of the claim. |

## 2. The new launchers

**`memlm_units_20b`.** This is `memlm_units_20` with only the log prefix changed: `memlm_20b` where it wrote
`memlm_19`. It uses the same claim folder.

**`member_units_20b`.** The French tracks are unchanged. It adds:
- **The UK track for `b2_lgbm_zs`, one area per pass** (`bioassess_f_ukdev.py refs --models b2_lgbm_zs --areas <a>`).
  The UK runner is unchanged.
  - An area whose `<area>.parquet` and `.json` are both stored (w1's ten) is marked done without a pass. The paths
    match the runner's `pred_file` naming.
  - Areas write separate files, so different areas may run in parallel lanes.
  - A pass of the model over every area (w1's form) ends first.
  - Claims, takeover, the done re-check, CPU rules and modes are addendum_20's.
  - Exit 3 resumes. The first 124 of an area resumes; a second marks it failed, stops the lane and is reported.
  - The stored areas took 65–100 min each, so one area fits the 115-min kill.
- **The claim release.** A French model's claim is released once all its targets are stored. Without the release
  (mutation R1), a lane that had finished blocks the "failed items remain and no lane is working" stop; the test
  catches it.
- **An optional 4th argument** (`F` or `UK`, default all) limits a lane.

**The one-area pass is a property of the unchanged runner.** Each area is fitted on its own pool with seeded
settings. M5's bitwise test checks it.

## 3. Tests and state

- **`test_bioassess_r3_a20a.py`:** 15 passed.
- **Full pinned suite on tree20a:** 276 passed and 10 skipped (9 superseded; 1 needs the M5-X registry rows). One test
  failed only because the scratch copy has no registry; it passes on the real registry.
- **Mutations:** 8 of 8 caught (V4, V4b, V9, V9uk, R1, M11, M12, M13).
- **The real registry** still holds only the four superseded all-f rows.
- **No candidate number exists.**
