# Re-check: M3 NEON fixes B-1 to B-5 under NEON pin `cdd7cd0b6970` (against `microbe_neon_delta_review_20261208.md`)

**Date:** 2026-12-08, 07:53–08:55Z (02:53–03:55 EST).
**Reviewer:** the independent Claude agent that wrote the NEON look-path and NEON delta reviews.
**Mode:** read-only.
- No file was edited except this one, and no registry row was written.
- Nothing was fitted on real data. Two read-only checks loaded real pinned states and predicted their own domain's development rows (B-2, B-4); their outputs went to scratch only.
- Synthetic states were fitted in scratch sandboxes only (runs, data and registry roots redirected).
- No NEON test-block row and no England label was read.
- Every run was one at a time, at 4 threads, `nice -n 15`, `python -B`, with no pytest cache.

**Lead text checked.** `microbe_round3_deviations_04_lead_rulings.md` D4-5 (sha256 `92f7644e…`, 0444). It is stamped together with deviations 04 (`21cfdfc6…`) by row `31f52418ff46` (07:52:40Z).
- B-3 is accepted as implemented.
- B-4 is accepted as 1e-5 + 128 float32 ulps per value, subject to this confirmation.

---

## Verdict: **PASS WITH FIXES: one blocking item (Y-1, in B-2). Do not freeze `cdd7cd0b6970`.**

- **B-1, B-3, B-4 and B-5 pass.**
  - Each is fixed as asked, or as the lead ruled in D4-5.
  - Each new test fails on the files of `42b79eca904d` (M3's log, which I reproduced independently for B-2 to B-5), and passes now.
- **B-2 has one blocking defect.**
  - The single writer and the development folds are right.
  - The value comparison is not. The claim's writers form seed means and ensembles from float32 predictions in float32. `rehearse_writers` rebuilds them in float64 and compares at `TOL_CLOSED` = 1e-9.
  - **On real pinned states** (D01, development rows), `rehearse_writers` refuses the frozen candidate `ens_ridge_v4clr+xgb_v4clr`, `xgb_clr`'s seed mean and `ens_ridge_clr+xgb_clr`: 9 frames, gaps of 4.8e-7 to 9.5e-7.
  - As pinned, `check_before_claim` would refuse the real NEON look on every attempt. That fails closed and burns nothing, but the look cannot be claimed.
- **Pins and diff pass.**
  - `download_ea_biofilm.py` has left the NEON pin. It sits in the England pin at its current hash.
  - Four test files are pinned.
  - Nothing else changed.
- **The pre-fit chain is confirmed as stated.** It refused at 07:43:20Z, restarted at 07:50:30Z, started its `P:reserve` job at 07:51:00Z and wrote its first state at 07:51:36Z. No extra state was written under a mismatched pin.
- **Nothing needs re-fitting.** The fix touches `prefit_look.py` and a test only, so it needs one more NEON pin row. R2 is unaffected.

### Blocking (fix before the FREEZE)

**Y-1 (High). B-2's comparison refuses correct frames. Make it float32-aware.**
- **Where:** `prefit_look.py:552`, in `rehearse_writers.compare`:
  `… np.max(np.abs(a[both] - b[both])) > TOL_CLOSED`.
- **Mechanism.**
  - XGB and ridge states predict float32 columns. `global_mean`, RF and WA-PLS predict float64.
  - `rehearse` concatenates every unit into one long table. With any float64 unit present, the `value` column is float64.
  - `_rehearsal_frames` and `seed_rule.combine` then rebuild each seed mean and each ensemble in float64.
  - The claim's writers form the same frames from the same float32 predictions in float32 arithmetic:
    - `seed_rule.combine`, through `write_p` and `geo_look.predict`;
    - the seed mean of each extra baseline, in `prefit_extra.predict_pinned_extra` (`:210`).
  - So the seed mean of a stochastic float32 model, and every frame of an ensemble of float32 members, differ by 0.5–7 float32 ulps. The member and seed predictions themselves are bitwise equal.
- **Evidence** (read-only; real pinned `P:timeout` states of D01; development rows; frozen-candidate models; `scratchpad/bfix/check_b2_real*.py`):

  | Units in the rehearsal | Table dtype | `rehearse_writers` |
  |---|---|---|
  | candidate, `xgb_clr`, `ens_ridge_clr+xgb_clr` | float32 | accepted, gap 0 |
  | the same plus the comparator `global_mean` | float64 | **refused**, 9 frames |

  - The refused frames: the candidate's mean and seeds 0–2 (gap 4.8e-7 to 8.0e-7), `xgb_clr`'s mean (9.5e-7) and `ens_ridge_clr+xgb_clr`'s mean and seeds (up to 9.5e-7, 6.7 ulps).
  - The real pre-claim rehearsal always holds float64 units:
    - `global_mean`, which is a P comparator and the G tier-0 reference of 6 targets;
    - the WA-PLS extra states;
    - the RF states.
  - So the real check is in the refused case.
- **Why the repo test passes.** `test_b2` uses `ens_ridge_clr+global_mean` and deterministic models only. A float32 member combined with a float64 member is summed in float64 on both sides, and no float32 seed mean is ever formed.
- **Fix.** In `compare`, replace the `TOL_CLOSED` test with the stamped B-4 bound, `not oof_gap(b, a)["ok"]`. That is, per value, 1e-5 + 128 float32 ulps of the expectation.
  - The writer's float32 error is a few ulps.
  - Every fault the check exists for is orders of magnitude larger: a wrong, shifted, swapped or dropped seed; a wrong member; a wrong baseline or wrong rows.
  - **Simulated** in a scratch overlay with only that line changed (`scratchpad/bfix/fixsim`):
    - the real D01 case above is **accepted** (16 frames);
    - the synthetic exercise below is **accepted** (22 frames, the GEO branch included);
    - all six writer mutants are **still refused**.
- **Regression test.** Add one with a stochastic float32 model and an ensemble of two float32 members, in a rehearsal that also holds a float64 predictor. It must fail on `cdd7cd0b6970`.
- **Do not fix this by changing the arithmetic in `prefit_extra.py`.** That file is now an R2 module for every extra state (B-3), so an edit voids their code tie.
- **Timing.** `prefit_look.py` is in the NEON scoring hash: `testlook.FROZEN_GLOBS` covers `sentinel/models/microbe/*.py`. A fix after the FREEZE therefore forces a new FREEZE.

### Recommended (non-blocking)

- **N-1 (Low). Test the GEO branch of `rehearse_writers` in the repo,** with Y-1's test. No repo test reaches it. I exercised it in scratch (B-2 below).
- **N-2 (Low). The B-3 test does not test the named row's tie on its own.**
  - The mutant that drops `rid == named` survives (MB3c).
  - Add a case: the FREEZE's row with a different `prefit_extra.py` and no extra unit under it must be refused.
- **N-3 (Low). B-5's claim-path resets have no test.**
  - The mutant that drops the reset at the start of `predict_and_seal` survives (MB5b).
  - I verified the resets by reading. A test is optional.
- **N-4 (Info). `niche._FOLD_CACHE` is not cleared by `reset_feature_caches`** (it was in my list).
  - It is used only by the niche models' fold fit, and no pinned NEON model is a niche model.
  - Its key also hashes the rows, labels and contexts.
  - Add it at the next pin for completeness.
- **N-5 (Info). B4 tier-0 families at s′ > 0.**
  - Under role keys, a target's comparator seeds are those of the model that fills its role.
  - On the frozen roles only `context_rf` (log_nh4) is stochastic among the tier-0 models, so each (tier0, s, s′ ∈ {1, 2}, unit) family holds log_nh4 alone.
  - Each such cell is required together with log_nh4's s′ = 0 cells, which sit in the 8-target family. B4 is therefore never less strict than the seed-mean Holm test over 8.
  - The genus families hold all 8 targets at every seed pair.
  - Replicating a deterministic comparator's seed 0 across s′, as `predict_baselines` already does for the baseline frames, would make every family 8 wide. Ruling B4 does not require it.
- **N-6 (Info). Headroom of the B-4 bound near zero.**
  - On the real ridge states so far, the binding term is the 1e-5 floor, at references near zero (worst share 0.47; see B-4).
  - There the error follows the size of the ridge's intermediate sums, not the result.
  - `prefit_look.py` changes for Y-1 anyway. If the lead wants more margin before the closure, a floor of about 3e-5 (the largest gap seen) is still far below any structural error. Not required.
- **N-7 (Info). Tests still unpinned:**
  - `test_microbe_prefit.py` (pre-fit equivalence);
  - `test_microbe_geo_look.py`;
  - `test_microbe_testlook.py`.

  Add them at the next pin. This is provenance only.
- **N-8 (Info). The main lanes record the pin of their process start.**
  - 49 units recorded under `42b79eca904d` were written between 07:30 and 08:20Z, after the tree changed at 07:25:48Z. See "Pre-fit chain" below.
  - Their processes loaded their code before the first edit, and every R2 module is identical in both pins. The record is true of the code that fitted them, and R2 accepts them. Disclosure only.
- **N-9 (Info). The B-2 exercise covers the 19 manifest domains only.**
  - A claim fold for any other domain would still first fail inside the claim (`prefit.predict_pinned`, "no pinned state").
  - No such fold is expected: the 19 LODO domains are D01–D19, and NEON's D20 has no aquatic site.

---

## Snapshot

- **NEON code-pin row `cdd7cd0b6970`** (`microbe_round3/code_pin`, 07:50:25Z):
  - `pre_review` true, `supersedes` `42b79eca904d`, and `fixes` names B-1..B-5;
  - 33 files, all equal to the working tree at 07:53Z and again at 08:52Z;
  - data pins unchanged: `microbe_wq` `c43a6855…`, `microbe_wq_geo_dev` `b0c8e11f…`.
- **Against `42b79eca904d`:**
  - **removed:** `scripts/data/download_ea_biofilm.py`;
  - **added:** `tests/test_microbe_prefit_look.py` (`1a18fc1e…`), `tests/test_microbe_ssb_scoring.py` (`f57fcdf0…`), `tests/test_microbe_prefit_extra.py` (`0f1a9558…`), `tests/microbe_synth.py` (`246b18c8…`);
  - **changed:**

    | File | Before | After |
    |---|---|---|
    | `prefit_look.py` | `6722acb7…` | `3c9b38ef…` |
    | `microbe_final.py` | `7a049f83…` | `f571dda5…` |
    | `geo_look.py` | `bbc6d29f…` | `570fbb01…` |
    | `seed_rule.py` | `146c1f67…` | `c9e6f918…` |
    | `microbe_code_pin.py` | `495fa9a0…` | `da91ba0e…` |
- **Unchanged against my delta snapshot:**
  - every R2 module: `prefit.py`, `baselines.py`, `features.py`, `v4mr.py`, `niche.py`, `dna.py`, `design.py`, `archv2.py`, `microbe_geo.py`, `wa.py`;
  - `prefit_extra.py`, `microbe_prefit.py`, `microbe_prefit_extra.py`, `microbe_prefit_close.py`, `microbe_freeze_candidate_v2.py`, `testlook.py`, deviations 02.
- **How the diff was read.** The `42b79eca904d` versions of all five changed files survive in my scratch copies (hash-checked), so every hunk was read as a unified diff.
- **State.** There is no FREEZE, no `PREFIT_CLOSED.json` and no `test_looks/`, and the registry holds 0 `M3/test` rows.

## B-1: pass

- **The fix.** `geo_look.py:237` keys the B4 references by role: `{role: …}` for `tier0` and `genus`, plus `strongest_simple_baseline`.
  - The seed-mean H-GEO Holm already runs per role over the 8 targets (`:207-213`).
  - `seed_rule.b4_check` forms its families by (comparator key, s, s′, unit), so each family now holds every GEO target of its role.
- **Before the fix,** log_nh4 against `context_rf` and log_uv254 against `context_ridge` were families of one at every seed pair.
- **The frozen roles** (`tier0_best_choice.json` and the candidate's `pass_refs`):
  - genus: `xgb_clr_tuned` ×4, `rf_clr_tuned` ×2, `xgb_clr` ×2, all stochastic;
  - tier-0: `global_mean` ×6, `context_rf` (log_nh4), `context_ridge` (log_uv254).

  So every genus family holds 8 targets. The tier-0 families hold 8 at s′ = 0 (N-5).
- **No consumer breaks.** No code reads `b4_seeds.by_ref` by model name (grep), so renaming the keys breaks nothing.
- **Tests.**
  - `test_b1_geo_b4_holm_families_are_keyed_by_role` fails on `42b79eca904d` (M3's log: `{('gref',), ('gref', 'gt0')}`). It passes now (run alone: exit 0, 154 s).
  - It checks the comparator keys per target. With role keys and `b4_check` unchanged, the family sizes follow.
  - The other four tests of the file are unchanged, and they pass.

## B-2: blocking (Y-1)

**What holds.**
- **One writer.**
  - `seed_rule.write_p` (`seed_rule.py:50-78`) is the P writing that `predict_and_seal` used to hold inline: every model's seed mean and seeds, the strongest simple baselines' mean and seeds, and the seeds record.
  - The claim calls it at `microbe_final.py:102`. `prefit_look.rehearse_writers` (`:514`) calls it before the claim.
  - The GEO half is `geo_look.predict` in both, and it is unchanged.
  - Read against the old inline code, `write_p` is the same loop, with the routes in the same order and the same files. The claim's `seeds.json` is unchanged.
- **Development folds.**
  - `dev_folds` (`:489`) makes one fold per manifest domain:
    - test: the domain's own development rows (`own_rows`, as the rehearsal predicts them);
    - train: `train_ids`, with the module's own argument order (`design, domain, route, track`).
  - The designs come from `development_designs`, which loads no holdout row.
  - The writers' temporary folder is removed afterwards. `geo_look.predict` writes only into it: frames and `geo_test_ids.json`, with no registry row and no seal.
- **The comparison with the rehearsal exists.**
  - `check` rebuilds every expected frame from the rehearsal's per-unit predictions, with `seed_rule.combine` and `prefit_extra.baseline_source`.
  - `compare` refuses a missing file, other rows or columns, a different NaN pattern, and different values.
  - A writer failure becomes `PrefitCheckError` before the claim.
- **The pre-claim order.** `microbe_final.main` runs `check_before_claim` (`:331`) before `TL.claim` (`:338`).

**What fails:** the value comparison (Y-1).

**GEO branch (no repo test; N-1).** I exercised it in scratch with synthetic states (`scratchpad/bfix/check_writers_geo.py`). The setup:
- a stochastic G candidate (`xgb_clr`);
- the tier-0 role filled by two models;
- a stochastic genus reference (`xgb_clr_tuned`);
- WA-PLS extra baselines in G and in P;
- a mixed-seed P ensemble (`ens_ridge_clr+xgb_clr`).

Results:
- **Pinned code:** the clean run is **refused**, for the Y-1 reason. The 6 frames are the P ensemble's mean and seeds, and the seed means of the two stochastic G models. Every member's per-seed frames match bitwise.
- **Y-1 fix simulated:** the clean run is accepted (22 frames). The writer emits exactly the development rows.
- **Mutants under the fix:** all six are refused:
  - G seed-1 shift;
  - G seed swap;
  - G extra-baseline shift;
  - GEO writer crash ("the GEO prediction half failed");
  - P mixed-ensemble seed-2 shift;
  - P extra-baseline shift.

## B-3: pass (ruling D4-5)

- **The fix.**
  - `FIT_MODULES` now includes `wa.py` (`prefit_look.py:43-48`). `archv2` imports `wa`, so every state's fit path loads it.
  - `EXTRA_FIT_MODULES = (prefit_extra.py,)` (`:51`) is checked for the FREEZE's row and for every row an extra unit records (`:268-279`).
- **Every row a unit records,** checked against the current files:

  | Row | Used by | `wa.py` | `prefit_extra.py` |
  |---|---|---|---|
  | `22a0c568f5a6` | main units only | equal | absent |
  | `9366f8852a47` | main units only | equal | absent |
  | `42b79eca904d` | main units | equal | equal |
  | `7d6c562847bd` | the 190 extra `P:timeout` units | equal | equal |
  | `cdd7cd0b6970` | the extra `P:reserve` units and the new main units | equal | equal |

  - The two rows without `prefit_extra.py` carry the "117 main units" of D4-5: 15 + 12 + 4 under `22a0c568f5a6`, and 47 + 39 under `9366f8852a47`.
  - The main fit and predict path never imports `prefit_extra.py` (grep), so R2 passes on today's manifests.
- **The closure's record.** Its `fit_modules` field now carries both hashes.
- **Tests.**
  - `test_b3` fails on `42b79eca904d` ("DID NOT RAISE").
  - Mutant MB3a (`wa.py` dropped) is caught. MB3b (extra rows unchecked) is caught.
  - MB3c (named row unchecked) survives (N-2).

## B-4: pass (ruling D4-5)

- **The bound.** `oof_gap` (`:429-443`) allows, per value, |Δ| ≤ 1e-5 + 128 · ulp32(|ref|).
  - ulp32 is `np.spacing` at the float32 magnitude of the reference.
  - Any value outside the bound fails R3.
  - `TOL_CLOSED` (1e-9) still governs the comparison with the closed rehearsal.
- **It is principled.**
  - The parquet schemas show which development OOF are stored in float32: ridge, `context_ridge` and every XGB model. The ridge ones were computed in float32 arithmetic.
  - RF, `global_mean` and WA-PLS are stored in float64.
  - The bound is 1e-5 absolute plus a relative term between 7.6e-6 and 1.5e-5 (128·2⁻²⁴ to 128·2⁻²³). That is close to the `1e-5 + 1e-5·|ref|` I proposed.
  - It applies per value, so no average can hide a value.
  - For float64 references it is looser than their storage precision. It is still about 1e-5 relative, which is orders of magnitude below the error a wrong state or a wrong feature table produces.
- **Measured on the real ridge-family states written so far.** This was read-only: 22 units of `ridge_v4clr`, `ridge_clr` and `context_ridge`, D01–D08 (`scratchpad/bfix/check_b4_real.py`).
  - All values are within the bound.
  - The worst share of the bound is **0.47**: D06 `ridge_v4clr`, at a `log_no3` reference of −0.078, where the 1e-5 floor binds.
  - The largest gap is **2.86e-5** (D06 `ridge_v4clr`). **The old absolute 1e-5 would have refused it at the closure**, so B-4 was needed.
  - `context_ridge` is bitwise. At |ref| ≥ 0.1, gaps reach up to 264 float32 ulps.
  - Worst share per domain: D01 0.17, D02 0.18, D03 0.29, D04 0.21, D05 0.35, D06 0.47, D07 0.35, D08 0.17 (N-6).
- **Does the closure's rehearsal report its figures across all 19 domains? Yes, as maxima, not per domain.** `microbe_prefit_close.py` is unchanged.
  - `PREFIT_CLOSED.json` → `rehearsal` stores the whole report except the libraries: `max_abs_diff_vs_oof`, `max_ulps_vs_oof`, `max_share_of_oof_bound`, `oof_gaps`, `units` and `values`.
  - Those figures cover every `timeout` unit with a development OOF, in all 19 domains. R1 makes the closure refuse with fewer domains.
  - The `microbe_round3/prefit_closed` registry row and the run metric carry only `max_abs_diff_vs_oof` and `oof_gaps`.
  - No figure is per domain, and the reserve route has no OOF.
  - **Read `max_share_of_oof_bound`; ≤ 1 passes.** `max_ulps_vs_oof` is dominated by references near zero (5.6e3 on D06 above), so it says nothing.
  - After the closure I can derive per-domain figures read-only from `prefit_rehearsal.parquet` (0444) and the OOF files, as the preview above does.
- **Tests.**
  - `test_b4` fails on `42b79eca904d` (a gap of 4.05e-5 refused).
  - Mutants MB4a (1024 ulps) and MB4b (absolute bound only) are caught.

## B-5: pass

- **The reset.** `reset_feature_caches` (`prefit_look.py:68-77`) clears:
  - `baselines._V4_CACHE` and `_SE_CACHE`;
  - `features._GC_CACHE`;
  - `niche._UT_CACHE`;
  - `v4mr._RC_CACHE`, `_X_CACHE`, `_STACK_CACHE` and `_MO_CACHE`.

  It lives in `prefit_look.py`, outside the R2 modules, which are byte-identical to my snapshot.
- **Where it is called.**
  - In `rehearse`, at every family (design) change (`:381`). The parts run in sorted order: G, P, P, extra G, extra P, extra P.
  - In `rehearse_writers`, before P, before GEO and at the end (`:575`, `:588`, `:596`).
  - At the end of `check_before_claim` (`:628`).
  - In `predict_and_seal`, before the holdout design is loaded (`microbe_final.py:88`) and before the GEO half (`:113`).
  - No fit module or pre-fit driver calls it.
- **Not cleared:** `niche._FOLD_CACHE` (N-4).
- **Tests.**
  - `test_b5` fails on `42b79eca904d`.
  - Mutant MB5a (no reset in `rehearse`) is caught.
  - MB5b (no reset at the claim's start) survives (N-3).

## Pins and the diff: pass

- **The stream script.** `download_ea_biofilm.py` is out of the NEON `CODE` list and pin, which is my D8. The England pin `7fd106a8af3b` holds it at the current hash, `72611621…`.
  - Separately, eight England files have moved off `7fd106a8af3b` since it was written, while the England fixes are in flight. That is outside this re-check.
- **Tests pinned:** the four files above. `test_microbe_prefit_extra.py` and `microbe_synth.py` are byte-identical to my delta-review copies.
- **Nothing else changed.** The pin diff, the five unified diffs and the snapshot hashes agree.
  - Every hunk belongs to B-1..B-5, to D8 and the test pinning (`microbe_code_pin.CODE`), or to the pin row's own fields (`fixes`, `supersedes`, the notes).
  - The one edit to an existing test widens the pins test to include `EXTRA_FIT_MODULES`. Nothing was weakened.

## Pre-fit chain: confirmed

The NEON R2 code changed first at 07:25:48Z (`geo_look.py`). The other edits followed: `seed_rule.py` at 07:35:59Z, `microbe_final.py` at 07:36:17Z, `prefit_look.py` at 07:39:00Z and `microbe_code_pin.py` at 07:44:11Z.

**The third slot** (`prefit_extra_now.sh`; `round3/prefit_extra.status` and `.log`):

| Time (Z) | Event |
|---|---|
| 07:21:57 | A `P:reserve` job ran for 5 s under `42b79eca904d` before M3 stopped the chain. The tree still equalled that pin. The job wrote only its lock: the manifest did not exist until 07:51:26Z. |
| 07:42:50 | The chain restarted. |
| 07:43:20 | The `P:timeout` job ended rc=1: "no microbe_round3/code_pin row matches the current files: register one first (P3-1)". The chain stopped before `P:reserve`. |
| 07:50:25 | `cdd7cd0b6970` was registered. |
| 07:50:30 | The chain restarted. The `P:timeout` job was a no-op (190/190, rc 0) and did not rewrite its manifest: it is still the 07:11:15Z file, with header `7d6c562847bd`. |
| 07:51:00 | The `P:reserve` job started (pid 773085). |
| 07:51:26 | The `P:reserve` manifest was created with `cdd7cd0b6970`. |
| 07:51:36 | The first state was written. By 08:39Z there were 99 extra `P:reserve` units, all under `cdd7cd0b6970`. |

No extra state file was written between 07:11:16Z and 07:51:30Z. No state was written under a mismatched pin.

**The main lanes (slots 1–2).** They check the pin once, at process start (`microbe_prefit.py:209-214`), by design.
- The jobs that started at 06:41:51Z (`P:reserve`) and 06:43:33Z (`P:timeout`) under `42b79eca904d` wrote **49 units after the tree changed**:
  - 07:30 to 08:20Z, in D05–D08;
  - `P:timeout` 24, `P:reserve` 25;
  - all record `42b79eca904d`.
- Their processes had loaded their code before the first edit, and every R2 module is identical in both pins (N-8).
- The new jobs run under `cdd7cd0b6970`. Their first units were written at 08:27:02Z (`P:timeout`) and 08:30:36Z (`P:reserve`).

## Tests, fail-before and mutations

**Targeted tests** (current tree):

| File | Result |
|---|---|
| `test_microbe_prefit_look.py` | 13 passed |
| `test_microbe_ssb_scoring.py` | 5 passed; the B-1 test re-run alone: exit 0 |
| `test_microbe_prefit_extra.py` | 8 passed (exit 0) |

**Fail-before and mutations** (`scratchpad/bfix/fb_mutate.py`). Each case is a scratch copy of the tree running `test_microbe_prefit_look.py`.

| Case | Change | Tests failing |
|---|---|---|
| FB | the four changed source files restored to `42b79eca904d` | b2, b3, b4, b5 (the other 9 pass), as in M3's log |
| M0 | none | none |
| MB3a | `wa.py` removed from `FIT_MODULES` | b3 |
| MB3b | extra units' rows not checked for `prefit_extra.py` | b3 |
| MB3c | the FREEZE's row not checked for `prefit_extra.py` | **none (survives, N-2)** |
| MB4a | 1024 ulps | b4 |
| MB4b | absolute 1e-5 only | b4 |
| MB5a | no reset in `rehearse` | b5 |
| MB5b | no reset at the claim's start | **none (survives, N-3)** |
| MB2a | `compare` does nothing | b2 |
| MB2b | baseline seed frames not compared | b2 |

B-1 fails before according to M3's log, and the old line keys the references by `v["ref"]`, which collapses the odd target's two roles into one key.

## Read-only checks on real states (scratch outputs only)

- **`check_b2_real.py` and `check_b2_real_gm.py`:** D01 `P:timeout` states of the candidate and three comparators. `rehearse` and `rehearse_writers` run on development rows. Results are in Y-1.
- **`fixsim_b2_real_gm.py`:** the same, against the Y-1 overlay. Accepted.
- **`check_b4_real.py`:** 22 ridge-family states, D01–D08, through `oof_gap`. Results are in B-4.

Each check loads states through their sha256 pin, predicts development rows only, writes nothing outside the scratchpad and fits nothing.

Scratchpad: `/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/bfix/`.
