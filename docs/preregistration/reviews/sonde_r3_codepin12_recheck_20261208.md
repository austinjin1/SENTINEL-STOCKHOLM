# Static re-check: M1 SENTINEL-Sonde code-pin entry 12 against N1–N3 and L1 of the entry-11 re-check

**Date:** 2026-12-08, about 06:50–07:05 UTC.

**Reviewer:** the independent Claude agent of the earlier M1 reviews. The re-check was read-only:
- no file was edited except this one;
- no registry row was written;
- nothing was fitted.

**Entry under re-check:**
- `docs/preregistration/sonde_round3_codepin_12.md`, sha256 `556fcb62…3b3b` (equal to `extra.file_sha256`);
- registry row `9f13e340d3b6` (06:50:52Z), written by `scripts/data/sonde_r3_codepin.py`;
- it supersedes entry 11 (`d7dc1295bb62`).

**What was re-checked:**
- N1–N3 and L1 of `sonde_r3_codepin11_recheck_20261208.md`;
- lead rulings 03, S3-2 (`sonde_round3_lead_rulings_03.md`, stamp row `85a09ae3f44c`).

**Integrity:**
- The development gate passes on entry 12's **73 pins**: 66 files, 2 directories, 3 packages and 2 environments.
- Every executed `sentinel` module is pinned.
- No M1 row has been written since entry 11 except this entry's own. Git HEAD is still `c0606d7`.

**How the entry-11 code was recovered:**
- `guard.py`, `padron.py`, `train_hx.py` and the three test files were found in this session's shared scratchpad; each file's hash equals entry 11's pin.
- `sonde_r3_cv.py` was rebuilt by reverting entry 12's hunks. The result hashes to entry 11's pin, `bdae3305…`, which also proves the driver's diff has no other hunk.
- All 67 non-test files of that tree match entry 11.

**Tests:** 4 threads, `nice -n 15`, one file at a time.

---

## Verdict: **PASS**

**Every required item is fixed:**
- N1, N2, N3 (with the stage-2 length rule of rulings 03) and L1 are each fixed, and each has a test that **fails on entry 11's code**.
- **All 115 round-3 tests pass** on entry 12.
- The diff from entry 11 contains only these fixes.

**Nothing new blocks the stamp.** Section 3 has three advisory notes for the next entry.

**The non-Padrón arms are unaffected:**
- a single micro-batch has weight 1;
- the early-stopping rows are unchanged (`es_rows` only refactors);
- the stage choice applies to `padron*` arms only;
- the row alignment returns the reference unchanged when the rows are equal.

So the non-Padrón smoke can run under entry 12, as the entry says. No registered pre-review row is affected.

## 1. Items

| Item | Required | Entry 12 | Test failing on entry 11 | Status |
|---|---|---|---|---|
| **N2** | The freeze hash excludes only the project's editable line; every third-party line counts; a commit no longer changes it | `guard.freeze_for_pin` drops `-e` lines carrying `#egg=sentinel` or `SENTINEL-STOCKHOLM` before hashing. The `env` records note `excludes`. Checked on the real environments: exactly **1** line is excluded from sentinel2's freeze, the project's. sentinel2 pins `19a9cedf…` and sentinel_nh `d9ff3093…`; both re-compute equal now. Replacing the project's commit in the real freeze leaves the hash unchanged, while changing a third-party or another editable line changes it. | `test_environment_pin_ignores_the_projects_own_commit` | **Fixed.** See A1. |
| **N1** | Padrón files aligned to the reference's rows; a missing row only where the variable has no target; a missing scored row or an extra row refused | `sonde_r3_cv.align_reference`, called by `score_oof` and `score_point_oof`. With equal rows the reference is returned unchanged. Otherwise rows are aligned to the candidate's (`si`, `ti`), and absent rows get NaN forecasts, which are never scored or counted. **Checked synthetically:** a missing unscored row is accepted; a missing scored row is refused ("scored candidate rows are missing from the reference"); an extra reference row is refused ("the reference has rows the candidate lacks"). | `test_padron_files_align_on_the_reference_rows` | **Fixed.** The extra-row refusal is untested (A2). |
| **N3: choice** | Both checkpoints scored with real GEFS on the arm's own early-stopping rows; the choice recorded per fit; only for the comparator | After both stages, `phase_fit` runs `train_hx.select_stage(…, use="real")` for `padron*` arms only. It scores `stage1/best.pt` and `stage2/best.pt` on `es_rows(cfg)`, which for Padrón is the paper calendar, and keeps the lower loss (stage 1 on a tie). The winner is copied to `final/best.pt`. The losses, choice, row count and product are recorded in the parity log (`stage_choice`), `FIT_DONE.json` and the run log. `phase_predict` loads `final/` for Padrón and `stage2/` for every other arm. | `test_s3_2_keeps_the_better_stage` | **Fixed.** See A3. |
| **N3: length** | Stage 2 at the same proportion of the stage-1 budget: 67/45 from the shared 30/4 → 10/3 | `padron.SHARED_STAGES` = {30, 4, 10, 3}. **Checked against the amendment:** stage 2 "≤ 10 epochs, patience 3" is §3.1(7). Stage 1 (30, 4) is the stamped `train_v2` recipe, `TrainConfig` `max_epochs` 30 and `patience` 4, which SONDE-HX builds on. The test ties `SHARED_STAGES` to `HXTrainConfig`'s defaults. `PAPER_STAGE2` = round(200 × 10/30) = **67** and round(60 × 3/4) = **45**, computed, not typed. | `test_stage2_length_is_the_shared_proportion` | **Fixed** |
| **L1** | Micro-batches weighted by finite targets, so the summed gradient equals the 64-batch masked gradient; refused for own-loss models | `train_hx.accumulate` weights micro-batch *i* by `loss_weight` (Σ finite targets × target weight, the stamped `pinball` denominator) over the step total. Σ_i (W_i/W)·(Σ_i wℓ / W_i) = Σ wℓ / W, the exact full-batch masked mean. The test confirms equal gradients with missing targets (eval mode, so no dropout). It refuses more than one micro-batch for any model with `own_loss` (RNN-ED, MF2LSTM) and for SONDE-HX with daily heads; **checked synthetically**. | `test_micro_batches_give_the_full_batch_gradient` | **Fixed.** The refusal is untested (A2). |

**On entry 11's code, entry 12's tests fail as follows:**
- cv: 1 (N1);
- guard: 1 (N2);
- padron: 3 (N3 length, N3 choice, L1).

**On entry 12, by file:** templates 6, score 7, guard 17, ensemble 4, nets 9, cv 6, chronos 4, padron 20, mf2lstm 11, gbm 12, review_fixes 4, sensor_mask 15.

## 2. The diff from entry 11, and nothing else

**Code:**
- `sonde_r3_cv.py`:
  - the S3-2 block in `phase_fit`, with `stage_choice` in the parity log and `FIT_DONE`;
  - `phase_predict` loading `final/` for Padrón;
  - `align_reference` and its two call sites.
  - Proven exhaustive by the hash-exact reconstruction.
- `guard.py`: `freeze_for_pin` and the `env` record.
- `padron.py`: `SHARED_STAGES`, `PAPER_STAGE1` and `PAPER_STAGE2` (computed 67/45); D-P7 rewritten for S3-2, the old D-P7 renamed D-P7b.
- `train_hx.py`: `es_rows` (a refactor with the same behaviour), `loss_weight`, `accumulate` and `select_stage`.
- Tests: cv, guard and padron.

**Everything else:**
- Dependencies: unchanged (58).
- Data: only the sentinel2 environment hash changes (`67d1e65f…` → `19a9cedf…`), the intended effect of N2.
- External: unchanged.
- The code-pin script, `hx_data.py`, `nets_hx.py`, `sensor_mask.py` and the rest are unchanged.

**Nothing undeclared.**

## 3. Advisory notes (not required for the stamp)

- **A1. The N2 filter is broader than the project's line.**
  - It drops any `-e` line containing `#egg=sentinel` as a substring, or `SENTINEL-STOCKHOLM`.
  - So a future editable install such as `…#egg=sentinelhub` or `#egg=sentinelsat` would be silently excluded. I checked: such a line is not counted today.
  - No such line exists now; exactly one line is excluded.
  - Fix: match the project's line exactly, by the repository URL plus an exact `#egg=sentinel` fragment.
- **A2. Two refusals work but have no test:** the extra-reference-row parity error and the micro-batch refusal for own-loss models. Both were confirmed synthetically here.
- **A3. `select_stage` runs after both stages, outside the 95-minute per-call budget check.**
  - On a long calendar early-stopping set it could push one call past the 2-hour job limit.
  - Fix: check the remaining time before it, and exit 75 so the call resumes.
