# Static re-check: M1 SENTINEL-Sonde code-pin entry 11 against the required fixes of the entry-10 re-check

**Date:** 2026-12-08, about 06:40–07:05 UTC.

**Reviewer:** the independent Claude agent of the two earlier M1 reviews. The re-check was read-only:
- no file was edited except this one;
- no registry row was written;
- nothing was fitted.

**Entry under re-check:**
- `docs/preregistration/sonde_round3_codepin_11.md`, sha256 `29469284…78ee` (equal to `extra.file_sha256`);
- registry row `d7dc1295bb62` (06:34:56Z);
- it supersedes entry 10 (`9837428d653f`).

**What was re-checked:**
- R1–R5 of `sonde_r3_codepin10_recheck_20261208.md`, with rulings 02 (S2-2, S2-3);
- the diff from entry 10;
- lead rulings 03 (`docs/preregistration/sonde_round3_lead_rulings_03.md`, sha256 `3cb4a264…`, stamp row `85a09ae3f44c`, 06:39Z). They were written after entry 11 and are checked here for what they require of the code.

**Integrity:**
- The stamped development gate passes on entry 11 in my session. It checks all **73** pins: 66 files, 2 directory aggregates, 3 package aggregates and 2 environment freezes. It took 12 s.
- Every `sentinel` module the round-3 drivers execute is pinned, including the function-level `hydromet.physics` import.
- No M1 row has been written since entry 11 except the lead's rulings-03 stamp.

**How the entry-10 code was recovered:** from the code snapshot and driver copy of run `20261208T062441Z_cv_smoke_e10`. All 63 files that overlap entry 10's pins hash to them.

**Tests:** 4 threads, `nice -n 15`, one file at a time.

---

## Verdict: **PASS WITH FIXES**

**R1–R5 are done as required, each with tests.**
- The new tests fail on entry 10's code: cv 2, guard 3, padron 7.
- All **110** round-3 tests pass on entry 11.
- The diff from entry 10 contains only what R1–R5 need.

**Three new items stand in the way of the Padrón arms and of the environment pin's durability** (N1–N3 below). None affects SONDE-HX, GBM-hourly, R-NH-hourly, LSTM-hourly or MF-LSTM-NWP.
- Their code path is numerically unchanged from entry 10, as rulings 03 states:
  - with no micro-batch the loop runs one micro-batch with factor 1;
  - with no calendar rule the early-stopping subsample is the same 30,000 rows;
  - predictions are the same.
- No registered pre-review row is affected. No fold, CV, fit, score or scale-floor row exists, and the smoke runs write none.

## 1. R1–R5

| Item | Required | Entry 11 | Test failing on entry 10 | Status |
|---|---|---|---|---|
| **R1** | Full sentinel_nh freeze pinned, = `d9ff3093…` | New pin kind `env`: sha256 of `<python> -m pip freeze`, re-computed by the guard at every gate. sentinel_nh → `d9ff3093…`; the record file `pip_freeze_after_pyfc.txt` is also a data pin. sentinel2, the interpreter of every M1 run, → `67d1e65f…`. I re-computed both: they match. | `test_environment_pin` | **Done.** See N2. |
| **R2a** | P1 and P2 on the paper's recipe, early-stopping set not 5,000 rows | `PAPER_SCHEDULE`: batch 64, 30 batches per epoch, ≤ 200 epochs, patience 60, fp32. Early stopping: `es_issue_rule = "paper15"` (`train_hx.paper15`), with `es_max_samples` = None. | `test_table_s2_and_schedules_are_the_papers`, `test_paper_validation_calendar` | **Done** |
| **R2b** | P2 = Table S2's tuned values, top-of-range capacity | TFT P2: Table S2 plus hidden 128, hidden_continuous 32, 4 heads (`TOP_CAPACITY`). RNN-ED P2: hidden 128, 4 layers, confirmed by rulings 03, S3-1. | `test_table_s2_and_schedules_are_the_papers` | **Done** |
| **R2c** | D-P2 narrowing removed | `interface()` passes all `x_dyn` channels of days d − 13 … d at every encoder hour. The statics are `x_static` only. Memory: TFT micro-batches of 16 (P1) or 8 (P2), accumulated to 64. | `test_interface_alignment` | **Done.** The gradient claim is approximate; see L1. |
| **R2d** | Only scored rows predicted | `phase_predict` keeps, for Padrón arms, the rows where the arm's target is finite at some lead. | — | **Done, but it breaks scoring:** N1 |
| **R3** | Scorer treats the RNN-ED as point-only, with a test | `PadronRNNED.point_only`, `own_point` (B, 5, 1); there are no quantiles. `predict` returns `point`, and the out-of-fold file carries `pm`. `score_oof` raises `NotApplicable` for a point-only file. `score_point_oof` compares MAE and RMSE in original units against the candidate's median (level 0.50) and reports CRPS and intervals as "not applicable". | `test_point_only_reference_gets_point_metrics_and_no_crps`, `test_rnned_is_point_only` | **Done.** See N1. |
| **R4a** | Final-stage guard checks the dependency table | `require_round3(require_codefreeze=True)` now verifies the code freeze's own verify map, or that of the code-pin entry it names. It refuses if there is neither. | `test_final_stage_verifies_the_dependency_map`, `test_final_stage_needs_a_map` | **Done** |
| **R4b** | `hydromet/physics.py` pinned | `hydromet/physics.py` and `hydromet/__init__.py` are in the dependency table and the verify map (added to `IMPORTED`). My import trace finds no executed module unpinned. | — | **Done** |
| **R5** | Records | (a) the "pair" reading is recorded; (b) the log is corrected; (c) channel counts are 23 in `padron.py`; (d) the scale-floor row is written once per fold, configuration and seed (marker file); (f) the discharge and gage anomaly gap is declared; (g) gridMET is pinned by content sha256 (`cfbb6437…`) and the step-1 boosters by content aggregate (`e1f65756…`, equal to entry 08's), with no new size + mtime pin; (h) the DV-catalog label is fixed. (e) is accepted by rulings 03, S3-3. | — | **Done** |

## 2. New items

### N1 (Medium; before any Padrón score): the scored-rows saving breaks the scorers

**The cause:**
- `phase_predict` keeps a Padrón arm's rows only where its own target is finite (`sonde_r3_cv.py`, the `arm.startswith("padron")` block).
- Every other arm writes all out-of-fold rows.
- `score_oof` and `score_point_oof` then require identical `si` and `ti`.

**Demonstrated with a synthetic case** (no data):
- The candidate file has 400 rows, and the TFT and RNN-ED files have the 360 rows with a temperature target.
- `score_oof` raises "candidate and reference out-of-fold rows differ (parity)", and so does `score_point_oof`.
- The tests pass only because their files have identical rows.
- It is fail-safe, since no wrong number can come out, but every Padrón comparison would stop.

**Fix:**
- Align on the reference's rows (`si`, `ti`) for that variable. The rows the saving drops carry no target of that variable, so no scored row changes.
- Count the dropped rows (§2.8).
- Add a test with unequal row sets.

### N2 (Medium; fail-safe, but it breaks the gates on every commit): the sentinel2 freeze contains the git HEAD

**The cause:**
- sentinel2's `pip freeze` lists the project as `-e git+…/SENTINEL-STOCKHOLM.git@c0606d74…#egg=sentinel`, the current HEAD (the Orbit freeze commit).
- Any commit in the shared repository changes that line, and so the pinned freeze sha256. That includes any workstream's freeze commit, which the user's commit-at-each-freeze rule requires.

**The consequence:**
- After every commit, `require_development` and the final-stage check refuse all M1 runs until a new code-pin entry is registered.
- At the freeze, the commit-before-stamp order (A7, L5) makes the entry that the code-freeze stamp names stale.

**Fix:** hash the freeze without the project's own editable line, which the project's files already pin one by one; or normalise it.

**Minor, same function:**
- `env_freeze` inherits the caller's environment and runs pip without `-I`.
- A run with `PYTHONPATH` set, or with packages in the user site, would see a different freeze. It would refuse, so this is fail-safe.

### N3 (before any Padrón fit or prediction): rulings 03, S3-2

**What the ruling requires:**
- It keeps the shared stage-2 fine-tune for the Padrón arms.
- Each Padrón arm's final checkpoint is **the better of its stage-1 and stage-2 checkpoints**, judged on its own early-stopping rows.

**What entry 11 does:** `phase_predict` always loads `stage2/best.pt`. Entry 11 predates the ruling.

**Fix:**
- Implement the selection, scoring both checkpoints on the paper-calendar early-stopping rows with the **same product** (the real GEFS (re)forecasts, the scoring condition). Stage 1 early-stops on perfect prog and stage 2 on real GEFS, so their own early-stopping losses are not comparable.
- Record which checkpoint was chosen in the parity log.

**For the lead:** Padrón's stage 2 runs at most 67 paper-epochs with patience 45 (`PAPER_SCHEDULE`), about 129,000 rows. That is not the amendment's literal "≤ 10 epochs, patience 3" of 204,800-row epochs.

### L1 (Low): micro-batch accumulation is not exactly batch 64

**The cause:**
- Each micro-batch loss is a masked mean over its own finite targets, weighted by the micro-batch's share of **rows** (`train_hx.train`).
- When finite-target fractions differ between micro-batches, the sum is not the batch-of-64 masked mean.
- Dropout masks differ too, but only in distribution.

**Fix:** weight by finite-target counts, or reword "the same gradient as batch 64" in the docstring and log.

## 3. The diff from entry 10, and nothing else

**Code:**
- `train_hx.py`: R2's calendar rule, micro-batching and evaluation batch size; R3's point-only `predict`.
- `padron.py`: R2, R3 and R5c.
- `sonde_r3_cv.py`: R2d, R3's scorer, R5d's marker.
- `guard.py`: R1's `env` kind, R4a, R5g's content pins.
- `sonde_r3_codepin.py`: R1, R4b, R5g, R5h.
- `hx_data.py`: docstring only (R5f).
- Tests changed in cv, guard and padron.
- `sonde_r3_tier_manifest.py`, `sensor_mask.py`, `nets_hx.py`, `score_h3.py`, `gbm_hourly.py` and the rest are unchanged.

**Dependencies:** + `hydromet/__init__.py` and `hydromet/physics.py`.

**Data:** + the two environment freezes and the freeze record; gridMET and the DV catalog by sha256; the boosters by content aggregate.

**External:** unchanged.

**Nothing undeclared was found.**

**Rulings 03:**
- S3-1 matches entry 11's RNN-ED P2.
- S3-3 closes R5e.
- S3-2 needs N3.
