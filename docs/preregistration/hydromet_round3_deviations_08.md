# M6 SENTINEL-Hydro, round 3: deviations and records, entry 08 (2026-12-08)

**Written by** the M6 workstream agent (AI-assisted). Append-only.

**Context:**
- Entry 07 is stamped (row `e8c9cd56dfca`).
- Code-pin v7 was re-stamped (row `8eeeebff0e64`, which supersedes `93de086ec460`) on the independent second review plus a lead erratum (`docs/preregistration/hydromet_r3_codepin_v7_stamp_erratum_20261208.md`).

## D39. Errata to entry 07

**(1) D37, the rebuilt srad** (a low finding of the second v7 review). D37 said the product `f_solar_cloud_ratio × f_solar_clearsky_wm2` equals `f_srad_wm2_m1` "wherever srad ≤ 1.2 × rso". Correct statement:
- it equals srad wherever **0 ≤ srad ≤ 1.2 × rso**;
- it is 0 where srad < 0;
- it is 1.2 × rso where srad > 1.2 × rso.

The share of pool cells where the clip binds was not reported. It is computed by `scripts/eval/hydromet_r3_srad_clip_share.py` (pinned in v8), queued as a CPU-queue line. Its row will be reported in entry 09.

**(2) D37, the v7 verification.** D37 recorded the verification of v7 as pending.
- The lead's first stamp (`93de086ec460`) cited `reviews/hydromet_r3_codepin_v7_verify_20261208.md`. That file was written at 16:07:12 but states times of 16:10 and 16:25 (finding F1 of `reviews/hydromet_r3_codepin_v7_verify_20261208_second.md`).
- v7 was re-stamped on the second review (PASS WITH FIXES, no blocking finding) plus the lead's erratum: row `8eeeebff0e64`.

## D40. Pc-Q's frozen integration runs away at low flow; K2 held

**The finding.** `reviews/hydromet_r3_v7_ops_verify_20261208.md`, section 3.
- The frozen `Air2StreamQ` scales each explicit daily step by θ^−a4.
- At low-flow sites θ falls to about 0.02. With a4 up to 2, the step grows by up to about 2,500×, and the recursion runs away.
- This gives physically impossible water temperatures in Pc-Q's LORO-dev predictions. Those cells are finite, so K2's common-cell intersection would keep them, making "C1 ≤ Pc-Q" vacuous. That would be anti-conservative.

**The hold.** The K2 waiter `launch/k2_waiter.sh` was started at 16:08:44 EST. It was stopped (PID 1290081) at 16:13:46 EST, before it ran K2. **K2 has never run**: there is no `M6R3/k2` row and no `k2/` directory.

**The lead's ruling, 2026-12-08** (quoted in part):
> *"Pc-Q is NOT scored as frozen."*
> *"Pc-Q is re-run on all six folds with a NUMERICALLY STABLE integration of the same Air2StreamQ equations, identical for every fold, as a wrapper with no pinned file edited […] the same physics, parameters, donors, θ assignment and Q̂."*

It required three tests:
- (a) where the frozen explicit scheme is stable, the outputs match the frozen code;
- (b) no prediction leaves the physical range on the R1–R6 inputs;
- (c) the test fails on the frozen integrator.

Then: register v8, supersede the six Pc-Q rows and status row `56af72d137a7`, re-run, re-mark, and have the reviewer verify v8 before K2.

## D41. The stable integration and code-pin v8

**The rule.** `sentinel/hydromet_sota/r3/a2sq_stable.py`. With k = a3·θ^−a4 and E = (a1 + a2·Ta + a5·season)/a3:
- the frozen explicit step is Tw[t] = E + (Tw[t−1] − E)(1 − k), stable only for k ≤ 2;
- where k ≤ 2, the stable scheme takes the frozen step as the same expression, so the outputs are bit-identical to the frozen code wherever every step so far is stable;
- where k > 2, it takes the exact one-day solution of the same linear equation, with the day's forcing held: Tw[t] = max(E + (Tw[t−1] − E)·e^−k, 0).
- Unchanged: the equations, the parameters, θ (clipped to [1e-3, 1e3]), the forcing, the start value and the clip at 0.
- `installed()` swaps it into `sentinel.hydromet_sota.physics` for the Pc-Q process only, so the calibration and the prediction both use it. C1-B was untouched in v8.

**The wrapper.** `scripts/train/hydromet_r3_loro_pcq_stable.py`.
- It verifies the entry, which must pin itself, the module and the pinned runner.
- It refuses a fold that still holds the frozen run.
- It writes `integrator.json` and `stability_diag.json` per fold. The latter holds the per-call checks (a), (b) and (c).
- It runs the pinned `scripts/train/hydromet_r3_loro_pcq.py` unchanged.

**Tests.** `tests/test_hydromet_r3_a2sq_stable.py`, 7 tests, all passing:
- (a), numpy and torch: bitwise on the stable prefix;
- (b) and (c): synthetic θ down to 1e-3;
- the exact step equals the limit of explicit sub-steps;
- finite gradients;
- installation and restoration;
- the diagnostics.

**Fixes from the second v7 review, also in v8:**
- **F2:** `scripts/eval/hydromet_r3_k2_ready.py` and `launch/k2_waiter_v2.sh`. K2 runs only when the lead has stamped the entry K2 verifies, and every entry its G1c-Ta and Pc-Q inputs were made under.
- **Lows:**
  - the counted-rows Q̂ check no longer passes on two missing values (`rows_counted_v2`);
  - the queue stop rule is strictly "load above 80", compared as a decimal (`launch/cpu_queue_worker_v3.sh`);
  - candidate files are validated after a stopped fit (`scripts/eval/hydromet_r3_cand_validate.py`);
  - the clip-share script.

**Registration.** v8 was registered at a safe point: the CPU queue paused, and no runner younger than 120 s.
- Row **`b8906e315273`**, written 2026-12-08T16:31:06-05:00.
- `docs/preregistration/hydromet_round3_code_pins_v8.json`, sha256 `66f2f6d8f16305a50a35189e3f88fd6fb25ea3eef29cd7fffd51b06ac440e7b3`, 181 files, 0444.
- v7 plus 18 additions; every v7 file unchanged.

**Workers.** The three CPU queue workers were switched to `cpu_queue_worker_v3.sh` at 16:33:14 EST. Each took over its running fit.

## D42. The frozen Pc-Q run is superseded

`scripts/eval/hydromet_r3_supersede_pcq.py --apply`, 16:31:36 EST, under v8.
- **Checks:** the status row's record sha256, and each fold's `pred_scored.npz` sha256 against that record.
- **Archive:** it moved the six fold directories to `$SENTINEL_RUNS/hydromet/round3/loro/_superseded/pcq_frozen_v6` and checked each moved file.
- **Rows:** seven, following the registry's convention: metric `superseded_<reason>`, value = the retired value, `supersedes` = the retired row.

The figures below are computed by the script from the frozen predictions themselves.

| Fold | Retired row | Superseding row | Scored tw > 45 °C (sites; max °C) | Early-stopping tw > 45 °C (sites; max °C) |
|---|---|---|---|---|
| R1_northeast | `db0076505174` | `b79075726afc` | 0 (0; 31.2) | 1247 (9; 1080.9) |
| R2_southeast | `8c71210949f5` | `8249ff54def0` | 0 (0; 33.1) | 0 (0; 30.0) |
| R3_midwest_greatlakes | `9c8fbf7df876` | `b16a436c173c` | 0 (0; 29.8) | 120 (1; 59.8) |
| R4_plains_texas | `0356bd9bac60` | `7b26b81a816c` | 417 (5; 119.4) | 909 (3; 363.1) |
| R5_southwest_basin | `9ccc2accac91` | `779af6b9331f` | 217 (4; 92.0) | 1566 (16; 525.8) |
| R6_pacific | `13c7f9a10ec0` | `56477ddb2f6c` | 723 (11; 672.5) | 0 (0; 31.9) |

Status row `56af72d137a7` is superseded by **`668ef0932b0f`**.

## D43. The Pc-Q re-run, its stability check and the re-marked rows

**The run.** `launch/pcq_stable_launch.sh` (pinned in v8): six single-fold jobs, four at a time, on GPUs 6–9 (the lead, 2026-12-08), through the lock helper with min free 10,000 MB.
- GPUs 6 and 7 were idle at 16:33:48 and held by M2's `orbitv3_comparators.py` at 16:39:57, so the first two folds took 8 and 9.
- Started 16:31:43 EST, finished 18:22:33 EST, all six folds rc 0.

| Fold | GPU | Card-hold min | Donors (frozen run: the same) | New row |
|---|---|---|---|---|
| R1_northeast | 8 | 37.4 | 958 of 969 | `5acf9ea08a2b` |
| R2_southeast | 9 | 33.5 | 920 of 929 | `1fb53f0461df` |
| R3_midwest_greatlakes | 6 | 38.4 | 1094 of 1106 | `76bbe729ccf1` |
| R4_plains_texas | 7 | 36.8 | 934 of 946 | `62a25fd77a34` |
| R5_southwest_basin | 8 | 39.6 | 1067 of 1079 | `50a19d857514` |
| R6_pacific | 7 | 34.5 | 839 of 843 | `b73511c6b88a` |

**Stability check: PASS.** `scripts/eval/hydromet_r3_pcq_stability_check.py`, row **`2bdb7a5f3842`**. Record `gates/pcq_stability_check.json`, sha256 `fbf69dbf1906f8fe5bb4f5e0ecf9a68faa454e58f08e10bc551d1503e5a03c94`. Output: "all_ok True: (a),(b) in every fold True; (c) frozen fails in 6 folds; final cells out of range 0".

| Fold | Steps with k > 2 | (a) max diff, stable prefix | (b) integrator max °C; cells out | Scored / early-stopping tw max °C | (c) frozen cells out of range |
|---|---|---|---|---|---|
| R1 | 65021 | 0.0 | 36.79; 0 | 31.22 / 33.22 | 15560 |
| R2 | 1102 | 0.0 | 39.45; 0 | 33.07 / 29.96 | 35 |
| R3 | 8188 | 0.0 | 39.86; 0 | 29.80 / 34.12 | 2478 |
| R4 | 55143 | 0.0 | 38.07; 0 | 34.71 / 32.80 | 15433 |
| R5 | 110516 | 0.0 | 38.07; 0 | 35.08 / 34.75 | 28191 |
| R6 | 157011 | 0.0 | 36.51; 0 | 32.88 / 30.27 | 32952 |

**Re-marking the rows.**
- **Why v2 failed.** The pinned `rows_counted_v2.py` refused for two reasons:
  - it required the entry row to be current, but v9 superseded v8 after the re-run;
  - it counted the `superseded_*` rows, which share the experiment and model, as current result rows.
- **The fix.** `scripts/eval/hydromet_r3_rows_counted_v3.py` fixes both.
  - It accepts a superseded entry only if the latest entry pins all that entry's files unchanged.
  - It counts only `es_J_T` result rows.
  - It was written after v9 and is unpinned, as the C1 check was. Its sha256 `ce613904101003b29130033bbea31bb825efdaaa3b25ae8d567f976921796ee7` is in its row. It goes into the next entry.
- **Result.** Status row **`7f93856f7d8e`**: 6 rows, the six new rows above. Record `gates/rows_counted_pcq_stable.json`, sha256 `7c24c19405e2ef2e45426dba3dc96e7146b7d41fc6794a5a187014aa7be08fe9`.

## D44. K4: the Pc line

Report only, under ruling (c). Card-hold minutes:
- Pc: 137.6.
- Frozen Pc-Q (superseded): 195.6.
- Stable Pc-Q: 220.1 (3.67 GPU-h).
- **The line in all: 553.3 min = 9.22 GPU-h.**
- The runner's K4 report lines are in `loro/pcq/k4_report.txt`. The runner counts only `loro/pc` and the current
  `loro/pcq`, so its lines leave out the superseded run's 195.6 min.

## D45. C1-B and C2 adopt the stable integration: code-pin v9

**The ruling.** Lead ruling **`d701cd1a5fce`** (`docs/preregistration/hydromet_round3_lead_ruling_c1b_stable_20261208.md`). C1-B, and C2 through it, adopt the same stable integration before any England number. v9 must show three things:
1. a bitwise LORO-dev re-prediction;
2. a range test down to θ = 10⁻³ that the frozen step fails;
3. CUDA-graph equivalence on two batches, with the speed recorded.

**v9.** Row **`569174653ad8`**, written 2026-12-08T17:57:01-05:00. `docs/preregistration/hydromet_round3_code_pins_v9.json`, sha256 `12d8c788c6d4c348445d59d9024cc8f70dca4d582517753dcd67a142075f53aa`, 187 files, 0444: v8 plus 6 files.
- It was registered at a safe point: the queue paused, and both remaining Pc-Q jobs past their post-lock pin checks.
- `sentinel/hydromet_sota/r3/a2s_stable_c1.py` puts the v8 rule into a graph-safe torch form: both steps every day, with `torch.where` picking one. `installed()` puts it into `r3.a2s.air2stream_q_simulate` (the name `DeltaA2S` calls), eager or CUDA-graphed.
- **Tests:** `tests/test_hydromet_r3_a2s_stable_c1.py`, 5 pass and 1 GPU test opt-in.
  - bitwise equal to v8's rule;
  - bitwise equal to the frozen code on the stable prefix;
  - **θ down to 1e-3 with a4 = 1.22: the stable step stays in range and the frozen step fails** (test 2);
  - `DeltaA2S` is unchanged where k ≤ 2.

**Proof 1, bitwise re-prediction: PASS.** `scripts/eval/hydromet_r3_c1b_stable_repredict.py`, row **`278fedc5360a`**, GPU 0, 2.3 min. Record `gates/c1b_stable_bitwise.json`, sha256 `7051b5425281150accac3a704bf64739fa7db738b56ec45e5e616b4570743cd7`.
- On all six folds the stable re-prediction is byte-identical to the registered `pred_scored.npz` and `pred_es.npz` for tw, dmax, d7 and amp. So is the frozen-step control.
- k on every integrated cell (all scored and early-stopping sites, all days): **k_max 1.506191372871399**, 0 cells above 2.
- Per fold: R1 1.442429, R2 1.441688, R3 1.335520, R4 0.883440, R5 1.059552, R6 1.506191.
- The ruling cites 1.93 from the reviewer's measure, whose cell set may differ. Both are below 2.

**Proof 3, CUDA-graph equivalence: PASS.** `scripts/eval/hydromet_r3_fast_stable_equivalence.py`, row **`6f05216bffa0`**, GPU 1. Record sha256 `b3fd54191c7ff4952360b5c21fed2c234ffe293403a94b337faa4002c468f356`.
- The R-A procedure: on both batches, loss, outputs and gradients match exactly (worst relative difference 0.0), and the parameters are equal after the Adam step.
- Non-vacuous: the inputs and the eager outputs differ between batches.
- The exact step ran in the replay: batch 1 had 711 cells with k > 2 (k_max 7.68); batch 2 had 8538 (k_max 5225.8).
- **Seconds per step:** graphed stable 0.1276, graphed frozen 0.7317, eager stable 1.0222. The graphed stable step is within K1's 0.3.

**Free head B.** Unchanged. `FreeHead.forward` (`r3/a2s.py`) runs a GRU with log θ as an input and calls no integrator. The lead noted it 2026-12-08.

**England k > 2 counts** (optional item 4). Not run. England θ needs England Q̂, which comes only with the full-pool fits after K2. No England value has been read.

## D46. Can the low-θ assignment reach England rows (T-E)?

Reported to the lead on 2026-12-08:
- **Same rule.** C1-B and free head B (`r3.schema_gbm.theta_from_qhat`) and Pc-Q all build θ with the frozen `Air2StreamQ.set_qhat`. No other arm uses θ.
- **Before v9.** C1-B integrated with the frozen explicit step, so an England cell with k > 2 would have run away.
- **After v9.** Under the ruling of D45, C1-B and C2 use the stable step for any England number; Pc-Q has it since v8. Free head B has no integrator.
- **Whether England θ falls that low** is unknown until England Q̂ exists.

## D47. Operations

- **GPU use:**
  - Pc-Q on 6–9 (jobs 16:31–18:22).
  - v9 proofs 1 and 3 on GPUs 0 and 1 (17:57–18:06).
  - All cards are released.
- **CPU queue.** It continues on three slots (D38 of entry 07), now with the v3 workers. The clip-share computation is queued as a `cmd` line.

## D48. K2: what remains

`launch/k2_waiter_v2.sh` (pinned) has run since 18:26:00 EST. It runs `scripts/eval/hydromet_r3_k2.py --register` once, when `scripts/eval/hydromet_r3_k2_ready.py` passes. Its first check reported NOT ready, for these reasons:
- no lead stamp yet of v9, the entry K2 verifies, nor of v8, which the Pc-Q rows were made under;
- the three GBM selections are not registered;
- 18 GBM inputs are missing.

**Still to come:**
- the reviewer's verification of v8 post-run and v9 (`reviews/hydromet_r3_codepin_v8postrun_v9_verify_20261208.md`, commissioned);
- the lead's stamps;
- the remaining GBM folds and selections.

K2 will be reported from its command output.
