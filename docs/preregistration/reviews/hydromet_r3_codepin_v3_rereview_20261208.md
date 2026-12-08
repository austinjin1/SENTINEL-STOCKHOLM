# Focused re-review: M6 SENTINEL-Hydro round-3 code-pin entry v3

**Date:** 2026-12-07, 23:47 to about 2026-12-08 00:05 EST.
**Reviewer:** the same independent reviewer as the v2 review (`hydromet_r3_codepin_v2_review_20261207.md`). The re-review was read-only, CPU only (`CUDA_VISIBLE_DEVICES=""`, as instructed), and run at nice 15 with 4 threads (host constraint). Nothing was fitted and nothing was registered.

**Entry:** `docs/preregistration/hydromet_round3_code_pins_v3.json`, sha256 `cc5501072307d87a8222415ae790e67d1adbba4b47523d7b594ff19301b69b02`, row `b559eb4b3a44`, 127 files. It supersedes `84f68781cb23`.
- **Its record:** `hydromet_round3_deviations_02.md` (`8451a36a…`). It is still mode 664, so it awaits the lead's stamp.
- **Hashes:** all 127 pinned hashes were re-verified at 23:48 EST and again after the test run (23:57 EST). All match.

## Verdict: **PASS WITH FIXES**

- **Fixed and independently re-derived:** findings F1–F8 and F10–F13 of the v2 review.
- **Required fixes:**
  - **R-A (item 7).** Record the GPU equivalence of the CUDA-graphed step on two **different** batches before any C1-B LORO-dev row counts. Better still, make `gates.py` require that record. The code is correct by inspection, and the one capture-time change is bitwise-neutral (verified on CPU). But no GPU equivalence artefact exists on disk, and the existing GPU checks reuse a single batch.
  - **R-B (F9).** The strace I/O audit cannot run on this host: strace 5.5 rejects `openat2`. Drop `openat2` from the filter, then run the audit before the freeze. It fails loudly, so nothing has been passed falsely.
- **Low and Info items** are listed at the end. None blocks development.

**Rows.**
- The only development row so far is Pc fold R1 under v2 (`92d5105f4e9f`). Its fit, early-stopping and scored sets are identical under the F1 fix, so it stands.
- No fold-R3 or fold-R4 row was written under v2.

## Item by item

| # | Check | Status | Evidence |
|---|---|---|---|
| 1 | F1 fold leak | **Fixed** | See §1 |
| 2 | F2 closure | **Fixed** | 73 sentinel modules pinned. My AST walk (imports at every level, package `__init__`s included) over all 28 pinned scripts and tests gives exactly the entry's `closure_ast`, and every module is pinned. The dynamic imports (`runlog.py`: `os`; the audit and pin writers: r3 modules) add nothing. `gso_mt/runner.py` and the five other v2 omissions are pinned |
| 3 | F3 K1 enforced | **Fixed** | `r3/gates.py:29-45` refuses C1-A (always), every non-candidate (free head A included), and c1_B / free_head_B without `k1_pass` and `grads_finite` in `smoke/k1_smoke_attempt3.json` citing row `17dbf830c768`. `hydromet_r3_loro.py:79` calls it before anything else and sends B to `hydromet_r3_loro_b.py`, so the old runner can no longer fit. `loro_b.py:85` calls it too. The queue `q_loro_s0.txt` is gone (0-byte `.deleted_F3`). No remaining queue names c1 or free_head. Tests: `test_hydromet_r3_gates.py` (5 pass) |
| 4 | F4 K2 scorer | **Fixed** | `r3/k2.py:24-33`: intersection of the observation and every model's prediction per endpoint, then the 60-day rule on the common cells. `:36-78`: six folds pooled, with the same cells and the same Var(obs) for every model. `:81-87`: strict ≤ against every comparator, the better R-TDc form, and the free head. NaN makes C1 STOP (conservative). `scripts/eval/hydromet_r3_k2.py:45-71` requires all 9 models × 6 folds at seed 0, checks each file's site order, and refuses if any provisional cell is present. I had measured 0 provisional cells (v2 review, F4) |
| 5 | F5 windowed prediction | **Fixed** | `r3/predict.py:21-54`: 730-day windows, stride 365. Every day from frame day 365 on is predicted once, from the last 365 days of its window, so each kept day has 365–729 days of context, as in training. Used for early stopping (`loro_b.py:198`) and for saved predictions (`:221`) of **both** C1-B and the free head B, in eval mode and without gradients. Tests: `test_hydromet_r3_predict.py` (7 pass, including T = 5,844) |
| 6 | F6 θ parity | **Fixed** | `schema_gbm.theta_from_qhat` (`:80-86`) calls the frozen `Air2StreamQ.set_qhat` itself, so θ = max(exp(log Q̂) − 0.01, 1e-3) / per-location mean, with non-finite θ → 1. `loro_b.py:122, 177` uses that one array for training and prediction. The NaN case is tested. I also checked the fold hygiene of Q̂: frozen `QStack.fit_oof(stop_on="fit_holdout")` (`gbm.py:159-213`) stops on held-out **fit** groups, trains on the other fit groups, never reads the early-stopping set, predicts region k and the early-stopping groups with the full model, and gives fit sites out-of-fold values. `fold_qhat` passes the fold's fit/early-stopping split from `loro.fold_sets` |
| 7 | K1 speed fix (CUDA graphs) | **Correct by inspection; evidence incomplete (R-A)** | See §7 |
| 8 | F7 mixed-sensor scan | **Fixed** | `hydromet_r3_us_pool.py:139-142` filters dates to the split's train block inside the scan. The 5 flags (`01467200`, `02129375`, `02304517`, `07144100`, `302309081333001`) equal my independent train-block re-derivation |
| 8 | F8 guard | **Fixed** | `guards.py:25` adds `processed/uk_ea_ecology`. Tested (`test_uk_ea_ecology_built_from_the_archive_is_refused`) |
| 8 | F9 strace audit | **Not runnable (R-B)** | `hydromet_r3_uk_ea_io_audit.py:91` passes `-e trace=open,openat,openat2,creat`. On this host `strace -f -qq -e trace=open,openat,openat2,creat true` exits 1 ("invalid system call 'openat2'"); without `openat2` it exits 0. `subprocess.run(check=True)` would raise, so no false pass is possible. The audit has not been run: there is no `uk_ea_io_audit/` and no registry row. The design is otherwise sound: `-f`, filenames printed in full, failed opens also caught, paths checked with the symlink-resolving guard, reader modules checked |
| 8 | F10 DO head | **Fixed** | `loro_b.py:222-228` runs the frozen `WeightedDOSatRatio` over the arm's windowed Tw. The ratio uses observed DO/DO_sat at fit and early-stopping sites (no region-k row), the same contract as Pc. Outputs are saved as `do_mean` / `do_min` |
| 8 | F11 non-finite guard | **Fixed** | `loro_b.py:182-197`: a non-finite loss or gradient norm skips the step and is counted, and more than 10 % of an epoch raises. `:213` refuses if there is no finite early-stopping J_T |
| 8 | F12 re-verify after the GPU wait | **Fixed in the v3 runners** | `loro_b.py:127`, `loro_pc_multi.py:90`, `loro_rtd.py:110`. Not in `k1_smoke_attempt3.py`, nor in the superseded single-fold `loro_pc.py` (Low) |
| 8 | F13 Pc ledger | **Fixed** | `loro_pc_multi.py:36-46, 92` counts a fold from its start time. Side effect (conservative): a fold that is killed and never re-run keeps accruing time, because it is counted to "now" |
| 9 | Tests | **Pass** | `tests/test_hydromet_r3_*.py`, CPU, nice 15, 4 threads: **51 passed, 2 skipped, 0 failed** (exit 0). Of these, 48 passed in v3-pinned files; 3 passed in `test_hydromet_r3_gbm_c.py`, written at 23:56 after v3 and **not** pinned. The 2 skips are the opt-in GPU equivalence tests (`test_hydromet_r3_fast.py:80`) |

## §1 F1, re-derived from the rebuilt `locations.parquet` (`8f2dde377151…`)

- **Order and changes.** The site order is the same as v2's table (`d3ea1ca220f4…`, archived in `superseded_20261207T2333_F1/`). Only `region` and `do_mixed_sensor` differ.
- **Region rule.** Every location's region equals the fold-file fold of its FINAL basin group. Every FINAL site's own fold equals its region. No kept basin group spans two regions.
- **Moved locations.** 109 kept locations moved, all from R3 to R4, all in group `0712`: 108 grab stations and 1 lever site. Twelve more moved that are dropped anyway (no reach within 1 km), so the total is 121, of which 109 are kept, matching the workstream's figure.
- **Fold sets** (fit / early-stopping / scored), against v2:

  | Fold | Fit | Early-stopping | Scored |
  |---|---|---|---|
  | R1 | identical | identical | identical |
  | R2 | identical | identical | identical |
  | R5 | identical | identical | identical |
  | R6 | identical | identical | identical |
  | R3 | 4,194 (changed) | 252, identical | 78, identical |
  | R4 | 3,924 (changed) | 257 (changed) | 326, identical |

  These are the figures the workstream reports.
- **No grab station (no location at all) is inside its own held-out region.** In every fold:
  - 0 training locations (fit and early-stopping) carry region k;
  - 0 basin groups are shared between training and scored sites;
  - 0 scored sites have a training location within 1 km.
  - `WQP:USGS-05549501` and the scored site `05549500` (93 m apart) are both R4 now.
- **Physical HUC2 (disclosure).** In fold R3's training set, 26 grab stations lie in HUC2 07, which is R3's HUC2 set. They belong to group `0712`, whose frozen fold is R4. The frozen fold file treats that group's FINAL sites the same way: 63 of its 152 FINAL sites are in HUC2 07, and all are assigned to R4. This is the leave-region-out design (groups go whole), not a leak.

## §7 The K1 speed fix: `r3/fast.py`

**What I verified:**
- **The frozen math is unchanged.**
  - `sentinel/models/hydromet/physics.py` (`6eab5a08…`) and `sentinel/hydromet_sota/physics.py` (`6818be34…`) are byte-identical to amendment §11.
  - `fast.py` captures the frozen functions themselves (`core` calls `PH.air2stream_simulate` / `PHQ.air2stream_q_simulate`).
  - Its one capture-time change swaps the frozen module's `np` for `_NPShim` (`asarray` of a tensor returns the tensor) and passes a float32 DOY tensor made by `_doy_tensor`, the frozen conversion itself. It is restored in `finally` (`fast.py:79-84`).
  - **CPU check** (`rev_m6_codepin_v3/shim_check.py`, S = 8, T = 730, both cores): output **and every parameter gradient are bitwise equal** to the eager call, `np` is restored, and `_doy_tensor` equals the frozen conversion exactly.
- **No state leaks across replays** (installed torch 2.7.1, `torch/cuda/graphs.py:417-442`):
  - `Graphed.forward` copies **every** user input (ta, θ, doy, each parameter) into its static buffer on every call, unless the caller passes that buffer itself. These callers never do: `batch_tensors`, `_doy_tensor`, the θ slice and the sigmoid-mapped parameters are fresh tensors every step.
  - Backward likewise copies the incoming gradients.
  - The outputs are detached views of the static output buffer. No downstream op saves `tw` for backward (`add`, `sub`, slicing, `isfinite`), and each step's backward runs before the next forward replay. One graphed call is made per forward, and early stopping and prediction run under `no_grad`, which `_fast_a2s` sends to the eager function (`fast.py:90`).
  - Parameters are graph **inputs**, not captured constants, so Adam updates are seen.
  - The cache key is (name, shape, device), with one shape, (256, 730).
  - The function contains no host sync.
- **K1 attempt 3** (`smoke/k1_smoke_attempt3.json`, entry v3, GPU 7, written 23:54):
  - c1_B: 0.0764 s/step, gradients finite → pass;
  - free_head_B: 0.0147 s/step → pass.
  - The ruling row is cited.

**What is not shown (R-A).**
- The lead's ruling R2 requires a test that the optimised step reproduces the eager loss and every gradient (rtol 1e-5). The test exists (`test_hydromet_r3_fast.py:80-92`), but it is opt-in GPU, so it was skipped here and is skipped in every default run.
- `scripts/eval/hydromet_r3_fast_equivalence.py` writes `smoke/fast_equivalence.json`, which **does not exist**. The "relative difference 0" in deviations D8 comes from an unrecorded development benchmark.
- Both checks compare a **single** batch: the test replays the same batch twice, and the script runs one call. They therefore cannot show empirically that inputs are refreshed. Only doy differs from the capture sample, which is a constant 100.0.
- I could not run the GPU comparison myself under the CPU-only instruction.

**Fix R-A, before any C1-B LORO-dev row counts** (it takes seconds on a card):
1. Capture on batch 1.
2. Take an Adam step.
3. Compare graphed and eager loss and every gradient on a **different** batch 2: new ta, θ, window end and DOY.
4. Record the result in `fast_equivalence.json`.
5. Have `gates.assert_k1_pass("c1", "B")` require it.

Until then, C1-B rows are pre-review rows that this condition would supersede if it failed.

## Low / Info

| ID | Where | Note |
|---|---|---|
| L1 | `r3/gates.py:36-44` | The gate trusts the K1 JSON's booleans. It does not check that the record was written by the pinned attempt-3 script under a registered entry. It could also check `code_pin_entry_sha256`, `attempt == 3` and `s_per_step_median <= 0.3` |
| L2 | `k1_smoke_attempt3.py:56-59`; `loro_pc.py:43-58` | No pin re-verification after the GPU wait. The single-fold Pc runner is superseded but still pinned and runnable |
| L3 | `scripts/eval/hydromet_r3_k2.py:65-68` | The `dates` axis of each prediction file is not checked against the pool frame. All writers save `pool.dates` (5,844 days), and a mismatch would fail on shape |
| L4 | `refs.py:49-55` | `PoolData.target_mask` still ignores `approved_only` (0 provisional cells, so harmless) |
| I1 | `hydromet_r3_us_pool.py:15-16` | The module docstring still describes the old HUC2 region rule. The code (`:103-117`) uses the group rule |
| I2 | v3 entry `pending_not_in_this_entry` | Stale. It still says the England daily tables were "never built" (D13: built, counts only) and puts the per-fold Q̂ builder in the "next entry", although `schema_gbm.py` and `hydromet_r3_qhat.py` are in v3 |
| I3 | Out of scope | `tests/test_hydromet_r3_gbm_c.py` and the G1c work it tests postdate v3 (23:56) and are not pinned. The GBM `max_rows_per_site` tuning ({1000, 3000, all}) and A4 grab-row parity belong to the next entry's review |
