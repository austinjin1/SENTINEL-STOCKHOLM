# Second verification: M6 code-pin v8 (post-run) and v9

**Date.** 2026-12-08. Clock readings (`date`):
- first command: 18:26:03 EST;
- tests: 18:29:59 to 18:30:07;
- final re-verification of both entries: 18:41:56;
- immediately before writing: 18:43:19.

**Method.** Read-only throughout.
- What I ran: hashing, JSON and registry reads, `ps` and log reads, and light numpy reads of `pred_*.npz` and the JSON records (nice 10, 4 threads).
- Tests: the two prescribed files, run once with the prescribed command plus `-rs`, which only prints the skip reason.
- What I did not do: load data, fit, use a GPU or write to the registry.
- Restricted paths: nothing under `$DATA/raw/uk_ea` or `$DATA/processed/uk_ea_ecology` was opened. Neither v8 nor v9 lists either.

**Why this file name.** At 18:26:03 the commissioned path `reviews/hydromet_r3_codepin_v8postrun_v9_verify_20261208.md` did not exist. When I came to write, it held another reviewer's file: mtime 18:40:56, 0444 at 18:41:55, sha256 `48e315d0c3ce8a30…`. I left it untouched.
- Its E-1, C-2 and N-1 match my findings 1, 2 and 4. I reached those independently, before reading it.
- I re-ran none of its model-loading computations.

**Entries.**
- v8: `docs/preregistration/hydromet_round3_code_pins_v8.json`, sha256 `66f2f6d8f16305a5…`, row `b8906e315273`.
- v9: `docs/preregistration/hydromet_round3_code_pins_v9.json`, sha256 `12d8c788c6d4c348…`, row `569174653ad8`.

## Verdict: **PASS WITH FIXES**

**v8's post-run results hold.**
- The Pc-Q re-run has 0 cells outside [0, 45] °C, against 9,514 in the frozen archive.
- Donor counts, Q̂, sites and dates are unchanged.
- The supersession is consistent with the old record.
- The re-marked rows are the six re-run rows.

**v9's proofs hold as recorded.**
- Proof 1 is bitwise, over exactly the scored and early-stopping cells.
- Proof 3 matches the eager step exactly, with the exact step exercised.

**The fixes.**
- Before any England number from C1-B or C2: findings 1 and 2.
- Before K2 is final: finding 3.
- By erratum: finding 4.

None changes a K2 input.

## Findings

**1. High, for England only (not K2): the stable step bounds C1-B's Tw, but not its other low-θ amplifiers.**
- **The diel amplitude.**
  - It is computed as `a = softplus(·) × inv_delta` (`r3/a2s.py:62-65`), with `inv_delta = θ^−a4` and θ ≥ 1e-3 (`:109`).
  - Then `dmax = tw + amp` and `d7 = trailing7(dmax)` (`:111-112`).
  - d7 is a K2 endpoint and an England endpoint.
- **The exact step's target.** It moves Tw towards E = (a1 + a2·Ta + a5·s)/a3. E has no upper bound, because a3 ∈ (0, 1) (`models/hydromet/physics.py:63`).
- **The tests do not cover either.** v9's range test (`tests/test_hydromet_r3_a2s_stable_c1.py:55-63`) checks only `simulate`, which is Tw, and fixes a3 = 0.1, so E < 45 by construction.
- **Proof 3's own record shows the path.** The eager outputs of batch 1 and the low-θ batch 2 differ by 1,215.5 in dmax and 1,163.0 in amp, against 69.8 in tw.
- **US and K2 are not affected.** C1-B's registered scored and early-stopping predictions are in range in all six folds. My read gives maxima of tw 35.52, dmax 42.30, d7 41.18 and amp 9.25.
- **Fix.** A lead ruling on the amplitude, and on E, before any England number. One option is the inputs-only audit of k, θ^−a4 and the prediction range that the v8 review recommended.

**2. High, for the next entry (not K2): `a2s_stable_c1.installed()` is silently overridden by the pinned runner's `fast_integrators`.**
- `r3/fast.py:104-114` rebinds `r3.a2s.air2stream_q_simulate` to `_fast_a2s_q` without any check. That function calls the physics global, which is the frozen step (`:95-99`).
- `installed()` checks only on entry (`a2s_stable_c1.py:102-112`).
- The pinned C1-B runner enters `fast_integrators` around every training forward (`hydromet_r3_loro_b.py:188-190`), but not around the early-stopping or final predictions.
- **Consequence.** A wrapper that runs this runner inside `installed(fast=True)` would train with the frozen graphed step and predict with the stable one. Nothing would raise an error.
- **No result is affected:** v9 has no training wrapper.
- **Fix.** The entry that adopts the step for C1-B or C2 training must prove that the training forward calls the stable function, for example by asserting the bound name at the first step or by counting calls.

**3. Medium: K2's stamp gate is narrower than its description, and nothing ties K2's files to the counted hashes.**
- **The gate's scope.** `scripts/eval/hydromet_r3_k2_ready.py:83-91` requires a lead stamp only for:
  - the latest entry;
  - the entries of the G1c-Ta candidates and of the Pc-Q rows.
- **The description is wider.** v8's `for_the_reviewer` and `launch/k2_waiter_v2.sh:3-5` speak of "the entries it and its inputs were made under".
- **Inputs outside the gate.** Current K2 inputs made under other entries:

| Model | Rows | Entries |
|---|---|---|
| Pc | 6 | 1 under v2, 5 under v3 |
| R-TDc fixed | 6 | 5 under v3, 1 under v4 |
| R-TDc published | 6 | 2 under v4, 3 under v5, 1 under v6 |

  - Lead entry stamps exist only for v6 (`cd4a2c6b23c2`) and v7 (`8eeeebff0e64`).
  - v9 does not pin v2–v5's files unchanged: 10, 14, 11 and 11 files differ, for v2, v3, v4 and v5.
- **No hash binding.** Neither `k2_ready` nor K2 (`hydromet_r3_k2.py:40-47, 65-71`) compares each `pred_scored.npz` with the sha256 its status record holds (rows `b6b9332f5209` and `7f93856f7d8e`).
- **K2 can run without the gate.** K2 itself checks no stamp, and can be run directly.
- **Today the gate holds.** At 18:31:16, `logs/k2_ready.log` shows NO on condition 1 (v9 unstamped) and on condition 2 (v8 unstamped). The waiter cannot run K2 yet.
- **Fix:**
  - the lead accepts the Pc and R-TDc entries explicitly, or the description is narrowed;
  - the next `k2_ready` re-hashes each counted `pred_scored.npz` against its status record.

**4. Medium: proof 3's "graphed frozen" speed is not a per-step time.**
- **The defect.** The warm-up call passes the mode `graphed_frozen` (`fast_stable_equivalence.py:169`), but `step()` tests for `frozen_graphed` (`:118`).
  - So the warm-up ran the eager stable step.
  - The frozen graph was then captured inside the first timed step.
- **The effect.** The 0.7317 s/step in row `6f05216bffa0` and deviations 08, D45, includes that capture. For comparison, the K1 attempt-3 smoke (50 sites) recorded the frozen graphed step at a median of 0.0764 s/step, with 5.13 s of warm-up including capture.
- **What is unaffected:**
  - the graphed stable figure, 0.1276 (its graph was captured earlier);
  - the eager figure, 1.0222;
  - the conclusion against K1's 0.3 s limit;
  - `pass`, which does not depend on speed.
- **Fix:** an erratum in the next deviations entry.

**5. Low: the Pc-Q tombstone rows look like counted results.**
- **What they carry.** The six superseding rows reuse `M6R3/loro_dev_v1 pcq.<fold>_s0`, and carry the retired es_J_T as their value (R1: 0.862) with `pre_review` false (`hydromet_r3_supersede_pcq.py:134-146`).
- **The precedent differs.** chemtox's `superseded_*` rows carry `pre_review` true or none.
- **The effect.** These rows are what tripped `rows_counted_v2` (`:113-116`).
  - `k2_ready` and v3 filter on metric `es_J_T`, so they are safe.
  - Any other reader that treats `pre_review` = false as counted would read the frozen values.

**6. Low: proof 1's coverage and control.**
- **Coverage.** k covers exactly (n_scored + n_es) × T cells per fold:

| Fold | R1 | R2 | R3 | R4 | R5 | R6 |
|---|---|---|---|---|---|---|
| Cells | 2,740,836 | 2,331,756 | 1,928,520 | 3,407,052 | 3,342,768 | 3,810,288 |

  - Each count equals that product.
  - The maximum is 1.506191, with 0 cells above 2.
  - Fit sites are not included.
- **The ruling's 1.93.** It comes from the v8 review, whose text says its set included fit sites (line 103).
  - No registered record of 1.93 exists.
  - Neither figure covers the encoder noise during training.
- **The control.** The frozen re-prediction equals the registered files bitwise, which shows the inputs were rebuilt exactly.
- **What the proof cannot show.** No cell has k above 2, so proof 1 cannot show the exact branch running on real data. Proof 3 and the tests show that.

**7. Low: no test or record shows that the v9 graph-safe form's gradients are finite.**
- **By inspection, they are.** `a3_safe`, `exp(−0)` and the masked explicit branch keep both branches finite (`a2s_stable_c1.py:53-63`).
- **But nothing records it.**
  - Proof 3's `_close` treats two all-non-finite tensors as matching (`fast_stable_equivalence.py:64-74`), and its record has no gradient-finiteness flag.
  - The GPU test is opt-in and was skipped here.
  - The CPU finite-gradient test covers only v8's branching form (`test_hydromet_r3_a2sq_stable.py:93-100`).

**8. Low: calibrated Pc-Q donor values changed in places, and the stability check tolerates non-finite final cells.**
- **R2's differing sites.** 12 scored sites differ from the frozen run.
  - 10 of them first differ mid-series, at k > 2 events.
  - Sites 206 and 207 differ on 5,807 of 5,844 days from day 0, by at most 3.3e-4 °C. That is the mark of a changed donor parameter set.
- **What stayed the same.** Donor counts and the median calibration NSE are identical in all six folds.
- **So "same parameters" holds for the hyperparameters, not for every calibrated value.** This is the expected result of calibrating with the stable step.
- **The stability check's gap.** `pcq_stability_check.py:93-103` requires 0 finite cells out of range, but only counts non-finite ones.
  - Today non-finite tw is 0 in every fold.
  - d7's NaN pattern equals the frozen run's.

**9. Low: rows_counted v3, the queue worker and the records.**
- **v3** is unpinned: written 18:24:33, its row registered 18:25:09.
  - Its three relaxations are sound.
  - D43 omits the third: a stability row under a later entry.
  - The stability record holds no prediction hashes, so nothing ties the check to the files v3 counted. Today they match, and every prediction file predates both.
- **`cpu_queue_worker_v3.sh`:**
  - it cannot see an inherited runner's exit code, so it always re-queues the line (harmless);
  - it ignores the exit status of the validation run (`:39, 68, 114`);
  - it runs any `cmd` script named in the queue, with no pin check (`:79-86`).
- **Deviations entry 08.** Six code files cited it from 16:31 onward. The entry appeared at 18:27:59 and was stamped `5523b9d09aa0` at 18:28:44.

## What was verified

**1. Entry integrity**
- **v8:** all 181 listed sha256 match today. v7 → v8: 0 lost, 0 changed, 18 added, which equals `added_to_previous_entry`. `previous_entry_sha256` equals v7's sha256.
- **v9:** all 187 match. v8 → v9: 0 lost, 0 changed, 6 added. `previous_entry_sha256` equals v8's sha256.
- **The rows:**
  - `b8906e315273` records v8's sha256, supersedes `ac9431fafc3a` and is superseded by `569174653ad8`;
  - `569174653ad8` records v9's sha256 and is current.
- **Order of events:**
  - v8 was written at 16:31:06;
  - the supersede ran at 16:31:35, under v8;
  - the Pc-Q re-run started at 16:31:43;
  - v9 was written at 17:57:01, and proofs 1 and 3 ran under it.

**2. The integrator rule**
- **numpy** (`a2sq_stable.py:89-97`).
  - Where k ≤ 2, it evaluates the frozen line (`physics.py:126`) as the same expression, so every row is bitwise identical until its first step with k > 2.
  - Where k > 2, it takes E + (Tw − E)·e^−k, the exact one-day solution with the forcing held.
  - It then clips at 0.
- **torch** (`:109-127`). The same rule. `a3_safe` and the zero-k mask keep the unselected branch's forward and gradients finite.
- **v9's graph-safe form** (`a2s_stable_c1.py:43-65`) is tested bitwise against v8's form (`test_…_a2s_stable_c1.py:39-44`).
- **The scope of `installed()` in v8.**
  - It swaps only the physics global (`a2sq_stable.py:130-143`).
  - It is used only in the Pc-Q wrapper (`hydromet_r3_loro_pcq_stable.py:83-84`).
  - `Air2StreamQ.calibrate` (`physics.py:187, 201`) and `predict_full` (`:226`) call that global, and `PcQSchema` inherits both (`refs.py:89-94`). So calibration and prediction both use the stable step.
  - No C1-B process installs it.
- **Diagnostics.**
  - The stable prefix is `~logical_or.accumulate(k > 2)` (`:101`), which correctly excludes every cell from the first unstable step on.
  - Across 5 calls in each of the six folds: (a) is 0.0, (b) has 0 cells out of range or non-finite, and (c) is positive.

**3. Same physics, donors, θ and Q̂.** For all six folds:
- the Q̂ sha256 in `train_info`, in `qhat_info` and of the file itself are equal, and equal the C1-checked values;
- `pc_kwargs`, n_fit, n_es, n_scored and `pool_pins` are identical;
- sites, dates and NaN patterns are identical.

Candidates and donors, frozen = stable:

| Fold | R1 | R2 | R3 | R4 | R5 | R6 |
|---|---|---|---|---|---|---|
| Candidates | 969 | 929 | 1,106 | 946 | 1,079 | 843 |
| Donors | 958 | 920 | 1,094 | 934 | 1,067 | 839 |

The median calibration NSE is equal in every fold. Calibrated values: see finding 8.

**4. Stability, re-checked by my own numpy reads**
- **(b), the re-run's `pred_scored.npz` and `pred_es.npz`.**
  - 0 finite cells of tw or d7 lie outside [0, 45] °C, in every fold.
  - Non-finite tw is 0.
  - The largest values are 35.08 for tw and 35.78 for d7.
- **(c), the frozen archive.**
  - 9,514 finite cells lie out of range, in 5 folds: R1 and R3 in their early-stopping sites; R4, R5 and R6.
  - R2 has none.
  - The maximum is 1,080.94 °C.
  - The stability check's record counts 6 folds, because its (c) includes the calibration calls run with the stable parameters.
- **Records.** The record and row sha256 match (`fbf69dbf…`). Every integrator, wrapper and runner sha256 in `integrator.json` equals its pin.

**5. Supersede.**
- The old status record still hashes to `9936f889…`.
- In all six folds, the archived `pred_scored.npz` equals the old record's sha256 and the supersede row's.
- The archived `pred_es.npz` equals the supersede row's.
- Each supersede row retires the right row.

**6. rows_counted v2 and v3**
- **v2 refuses for three reasons:**
  - the entry row must be current (`:95-97`);
  - the stability row must be under the same entry (`:103-105`);
  - the tombstones count as current rows (`:113-116`).
- **v3 handles all three:**
  - it carries a superseded entry only when the latest verified entry pins every one of its files unchanged (`v3:103-118`);
  - it accepts a stability row under a later entry on the same condition (`:120-132`);
  - it filters on metric `es_J_T` (`:141`).
- **Can v3 count a row it should not?** Not under these checks.
  - The counted rows must cite the exact entry row.
  - v6's Pc-Q rows are superseded.
  - Only edge cases remain: stale `integrator.json`/`stability_diag.json` after a manual re-run, and finding 9.
- **The record.** It hashes to `7c24c194…` (= row). It lists the six re-run rows, and its prediction hashes equal disk.

**7. Proofs 1 and 3**
- **Proof 1.** Record `7051b542…` (= row).
  - 16 comparisons per fold, all bitwise, for both the stable run and the control.
  - Each `best.pt` and `pred_scored.npz` equals the counted record.
  - `predict_windowed` runs without `fast_integrators` (`r3/predict.py:34-52`), so the swap is really used.
  - Coverage: see finding 6.
- **Proof 3.** Record `b3fd5419…` (= row).
  - **Inputs and outputs differ between batches**, so the test is not vacuous.
  - **The exact step ran:** batch 1 had 711 cells with k > 2 (maximum 7.68), batch 2 had 8,538 (maximum 5,225.8). These k values come from the eager parameters, which equal the graphed ones after the Adam step.
  - **Eager and graphed match exactly:** the loss, the outputs and all 15 gradient tensors, with worst relative difference 0.0.
  - **One graph was cached.**
  - Speed: see finding 4.

**8. `k2_ready.py` and `k2_waiter_v2.sh`**
- **Through the waiter, K2 cannot run without the stamps for:**
  - the latest entry;
  - the entries of the G1c-Ta candidates and the Pc-Q rows.
  - Today v8 and v9 are unstamped, so the gate holds.
- **For the other inputs, and by running K2 directly, it can** (finding 3).

**9. Queue worker v3 and `cand_validate`**
- **The stop rule is strictly "above 80"**, compared as a decimal (`over80`, `:32`). Start uses `can_start` (`:33`).
- **Inherited runners:**
  - they are watched with the same rule (`:58-71`);
  - they are validated, then re-queued at the head;
  - the logs show w1, w2 and w3 inheriting and restarting the three fits;
  - the queue holds no duplicate lines.
- **`cand_validate.py` (`:36-55`)** removes, under `--fix`, any pair whose `.npz` does not load or has inconsistent shapes, or whose JSON is missing or unparseable.

**10. What K2 reads**
- K2 loads `loro/<model>/<fold>/s0/pred_scored.npz` by path. The archive lies outside those paths.
- The re-run's NaN pattern is unchanged, so K2's common-cell intersection is unchanged.
- C1-B's counted files are unchanged.
- **Not verified here:** the other review's model-based figures (E-1's d7 ≈ 2,559 °C; its fit-site k of 1.93).

**Tests.** `tests/test_hydromet_r3_a2sq_stable.py` and `tests/test_hydromet_r3_a2s_stable_c1.py`:
- 12 passed;
- 1 skipped: the GPU test, which needs `SENTINEL_GPU_TESTS=1`;
- exit code 0.
