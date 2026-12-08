# M6 SENTINEL-Hydro, round 3: deviations and records, entry 07 (2026-12-08)

**Written by** the M6 workstream agent (AI-assisted). Append-only.

**Context:**
- Entry 06 is stamped (row `cce7eb26de8b`).
- With condition C1 (row `01ab280d2773`) and the PASS of the v4–v6 re-check, the lead ruled that the C1-B, free-head-B and Pc-Q rows count.

## D34. Condition C2 met: the hook audit

- `scripts/eval/hydromet_r3_uk_ea_hook_audit.py --register` ran in the CPU chain from 05:54:09 to 06:06:17 EST, rc 0. The audit took 11.97 min.
- Registry row **`41c36a2872bc`**, verified under entry v6:
  - violations 0: the hook list and the strace list are both empty;
  - hook identity true; both canaries seen (Python and the pyarrow C++ reader);
  - no reader module imported; 59 `sentinel` modules loaded;
  - 15514 hook events, 4572 hook paths and 5464 traced paths.
- Record: `$SENTINEL_RUNS/hydromet/round3/uk_ea_hook_audit/hook_audit.json`, sha256 `a17354784cf61e4e176048f9e71168e0077db244969f28008630ea16fb22d197`.

## D35. The rows that count

The lead, 2026-12-08: *"Mark them accordingly, as your gate design provides."*

**The rule.** D31 (entry 06) and ruling D3-4: rows written with `pre_review = true` count once the C1 check row exists and the v4–v6 re-check has passed. The registry is append-only, so no row is rewritten. Instead, `scripts/eval/hydromet_r3_rows_counted.py` registers one status row that names the rows that count. The script was written after v6; it records its own sha256 and is pinned in v7 (D37).

**The script refuses unless every check below holds.**
- The C1 row is current, `all_ok` is true, its value is 6, and its record has the sha256 the row records.
- The lead's stamp rows `cd4a2c6b23c2` (v6, on the re-check PASS) and `cce7eb26de8b` (entry 06) are written by the lead, and every stamped file still has its stamped sha256.
- The entry row `52df55ada722` records entry v6.
- No runner of the arm is running.
- For each fold of the arm:
  - exactly one current row, seed 0, `pre_review = true`, verified under v6;
  - `DONE` and `pred_scored.npz` present, with the sha256 of `pred_scored.npz` (the file K2 reads) recorded;
  - the fold's Q̂ sha256 equal to the C1-checked one.

**Results.** Script sha256: `fa2a997e56f68cc1b2f17de5ee918dd5844b75845213aa3ec1aefc43f003aa13`.
- **C1-B and free head B:** status row **`b6b9332f5209`**, 12 rows. Record `$SENTINEL_RUNS/hydromet/round3/gates/rows_counted_c1_B+free_head_B.json`, sha256 `5253301bed20d8decf32e91b42630d63067ce68b980728f7ecb19160df640ebf`.
- **Pc-Q:** status row **`56af72d137a7`**, 6 rows. Record `$SENTINEL_RUNS/hydromet/round3/gates/rows_counted_pcq.json`, sha256 `9936f8896b931137a8abe48e8be3757df6916abc4084efff67f79a1c8b827c41`.

| Fold | C1-B | Free head B | Pc-Q |
|---|---|---|---|
| R1_northeast | `ba0dcd38baa6` | `d7b6f978f396` | `db0076505174` |
| R2_southeast | `e18c6b0bc396` | `2aca274fc160` | `8c71210949f5` |
| R3_midwest_greatlakes | `31c97dd66b23` | `a6836e3982b2` | `9c8fbf7df876` |
| R4_plains_texas | `1a37bf2203bf` | `82cdfd64427a` | `0356bd9bac60` |
| R5_southwest_basin | `7029c842349d` | `5472bd341a26` | `9ccc2accac91` |
| R6_pacific | `581e64c9dcb0` | `f3b955f09bed` | `13c7f9a10ec0` |

## D36. K4 report: the shared Pc line closes at 5.55 GPU-h

- **Pc-Q run.** It finished all six folds with rc 0, on one card (GPU 8), from 05:56:48 to 09:17:59 EST.
- **Card-hold minutes per fold** (each fold's `progress.json`):
  - R1 31.8, R2 29.8, R3 34.4, R4 32.0, R5 35.7, R6 31.9;
  - total 195.6 min = 3.26 GPU-h.
- **The line.** With Pc's 137.6 min (D33), the line totals 333.2 min = **5.55 GPU-h**.
  - D33 projected about 4.4 GPU-h, from Pc's folds at about 21 min.
  - Pc-Q's folds took between 29.8 and 35.7 min.
- **Ruling.** Ruling (i) of D33 stands. The lead, 2026-12-08: *"Pc-Q is 6/6 (status row 56af72d137a7), and the Pc line totals 5.55 GPU-h. This is a report only; record it in entry 07."*
- **GPUs.** GPUs 8 and 9 have been idle since Pc-Q ended (09:17:59 EST). Their release was reported to the lead right after, and the lead noted it.

## D37. G1c-Ta: the crash under v6, the lead's ruling, and code-pin v7

**What happened.**
- The CPU chain ran `scripts/train/hydromet_r3_loro_gbm.py --variant g1c_ta` on the six folds from 06:06:17 to 06:51:08 EST. Every fold exited rc 1 with `ValueError: 'f_srad_wm2_m1' is not in list` at `gso_mt/gbm_ref.py:249`, in the first derived candidate.
- **Cause.** The frozen round-2 `InstGBM` crosses the hour harmonics with `INTERACT = (f_tmax_c_m1, f_tmin_c_m1, f_srad_wm2_m1)`. D24 excludes `f_srad_wm2_*` from G1c-Ta. Only the derived form builds `InstGBM`.
- **Outputs.** No candidate file and no registry row was written.
- **CPU.** The six progress files record **0.982 core-h**. They are written at each fold's start, so the CPU from there to each crash was not recorded. The GBM K4 ledger sums these files.
- **Why it was missed.**
  - `tests/test_hydromet_r3_gbm_c.py` checks only the column list of `restrict_ta`.
  - The real-data smoke ran G2c only.
  - The v3 and v6 reviews did not exercise G1c-Ta's derived form.
  - This was the workstream's miss.

**Lead ruling, 2026-12-08** (quoted):
- *"G1c-Ta: option (A) is approved. srad is rebuilt as f_solar_cloud_ratio × f_solar_clearsky_wm2, both in G1c-Ta's stamped inputs, so the frozen recipe is kept and nothing outside D24 enters."*
- *"Register v7: v6 plus the new module, the wrapper runner and the test, with no pinned file edited."*
- *"Your reviewer quickly verifies v7. G1c-Ta fits may run pre_review meanwhile, but K2 counts only after that verify passes."*

The options were (B), hour × {tmax, tmin} only, and (C), the direct form only (3 of 9 candidates, which conflicts with ruling (a)).

**The fix, option (A).**
- `sentinel/hydromet_sota/r3/gbm_c_ta.py`, class `InstGBMTa`:
  - It is the frozen `InstGBM`, with the third interaction column set to `f_solar_cloud_ratio × f_solar_clearsky_wm2`.
  - It overrides `__init__`, `design`, `mean_over` and `fit`; `fit` only adds the `interaction` info key. Everything else is inherited.
  - The block keeps the frozen width (`N_EXTRA` = 17).
  - In `gso_mt/solar.py`, the clear-sky channel is `rso` and the cloud ratio is `clip(srad / rso, 0, 1.2)`. Both come from the same site-cell `srad_wm2` forcing as `f_srad_wm2_m1` (`gso_mt/data.py`, `load_v2_train`; lag-0 trailing one-day mean in `models/hydromet/features.py`).
  - The product therefore equals `f_srad_wm2_m1` wherever srad ≤ 1.2 × `rso`, up to float32 rounding, and is 1.2 × `rso` where the clip binds.
  - `installed()` puts the class into `gbm_ref` for one process and restores the frozen class on exit or on error. `GBMRef.fit` builds `InstGBM` through its module-global name, at `gbm_ref.py:408`, its only construction.
- `scripts/train/hydromet_r3_loro_gbm_ta.py`, the wrapper:
  - It verifies the entry, which must pin the wrapper, the module and the pinned runner.
  - It writes `inst_interaction.json` into each fold's directory: the class, the interaction, the module, wrapper and runner sha256, and the entry.
  - It installs `InstGBMTa`, then runs the pinned `scripts/train/hydromet_r3_loro_gbm.py` unchanged with `--variant g1c_ta`.
- `tests/test_hydromet_r3_gbm_c_ta.py`, five tests (all pass):
  - the v6 error is reproduced;
  - the rebuilt column equals `f_srad_wm2_m1` where the clip does not bind, and 1.2 × clear-sky where it does;
  - the production path (`gbm_c.fit_candidate` → frozen `GBMRef.fit`) runs under the swap, its members record the interaction, and the block width is kept;
  - `mean_over` agrees with `design`;
  - install and restore work.
- **Real-data smoke** (unpinned code, as every smoke; nothing registered or kept):
  - run from 08:37:26 to 08:45:23 EST on R2_southeast, ≤ 40 locations, candidates `derived_3000_0.5` and `direct_all`; rc 0;
  - both instantaneous members record the interaction; 78 columns, that is 61 features plus the frozen block of 17; 4 threads;
  - DO predictions are NaN on the smoke subset, as in the earlier G2c smoke on the same subset. The production G1c and G2c candidates have finite DO.

**Code-pin v7.**
- **Registration.** Registered at a safe point: the CPU queue was paused, and no runner was younger than 120 s.
  - Row **`ac9431fafc3a`**, written 2026-12-08T16:04:24-05:00.
  - Entry `docs/preregistration/hydromet_round3_code_pins_v7.json`, sha256 `384503b2195b57a3f4c79ab117c0457d79eed18a3d283f384dfd68e2f0c95263`, 163 files, 0444.
  - It supersedes v6 (row `52df55ada722`).
- **Contents.** v7 is v6 plus 15 files, with every v6 file unchanged: the registration script refuses otherwise.
- **Files beyond the three the ruling named.** Disclosed here; each is a new file, or a file that was unpinned until now:
  - the counted-rows script (D35) and the C1 check script (D31), both written after v6;
  - the CPU queue launchers (D38) and the one-off smoke holder;
  - entries 04–06 and the v6 re-check review;
  - `gso_mt/synthetic.py`, frozen round-2 code that enters the closure through the new test's imports.
- **Registration script.** The frozen `scripts/data/hydromet_r3_code_pins.py` cannot change. `scripts/data/hydromet_r3_code_pins_v7.py` loads its lists and helpers. Unlike the frozen script, its dry run writes nothing.
- **Existing rows and readers.** Rows made under v6 stay valid (`pins.row_of_entry`). The selection script and the K2 scorer verify the latest entry. That is now v7, and it pins their files unchanged.

**Runs under v7.**
- G1c-Ta R1 started at 16:04:50 EST in slot w3, and its wrapper verified v7. R2–R6 and the G1c-Ta selection are queued.
- Rows carry `pre_review = true`.
- K2 counts G1c-Ta only after the reviewer's verification of v7 passes: `docs/preregistration/reviews/hydromet_r3_codepin_v7_verify_20261208.md`, commissioned 2026-12-08 and pending when this entry was written.

## D38. CPU scheduling: a claim-based queue replaced the chain and the extra job

**Why.**
- The chain ran G1c-Ta, then G1c, then G2c R1 → R6. The extra job ran G2c R6 → R1.
- Nothing stopped both from fitting the same G2c fold when they met.

**The switch, 08:07 EST.**
- Stopped: the chain (PID 657593), the extra job (PID 854802) and `post_waiters.sh` (PID 659111). Its Pc-Q queueing had been done at 05:49. Its selection step waited for a `CPU CHAIN DONE` line that no longer comes.
- The two running fits finished as orphans and were resumed from their member caches by the queue: G1c R1 (PID 1009586) and G2c R5 (PID 1011484).

**The queue.**
- `$SENTINEL_RUNS/hydromet/round3/launch/q_cpu_gbm.txt`.
- A claimed line leaves the queue, so no two processes fit the same fold. rc 75 returns the line to the head.
- A variant's selection (`scripts/eval/hydromet_r3_gbm_select.py --register`) runs as a queue line once all six folds hold nine candidates and no line or runner of that variant remains.
- Every job runs at nice 10 with 4 threads.

**Workers.**
- `cpu_queue_worker.sh`: w1, the base slot, and w2, the extra slot, which starts below a 5-min load of 60 and stops above 80.
- `cpu_queue_worker_v2.sh`: w3, the third slot, started at 16:04:50 EST. It is identical except that the start threshold is an argument. `cpu_queue_worker.sh` was not edited while it ran.
- Lead ruling, 2026-12-08 (quoted): *"A third CPU slot is ALLOWED for the GBM queue, which is K2's critical path. Start a job only while the 5-min load is below 55, and stop it if the load passes 80, at nice 10 with 4 threads."*

**Smoke pause.** The G1c-Ta smoke (D37) ran in slot 1. The queue was paused from 08:08 to 08:45 EST, and the job count stayed within the CPU rule.

**State at 16:04 EST.**
- Complete, with nine candidates each: G1c R1 and G2c R3–R6.
- Running: G2c R1 and R2, and G1c-Ta R1.
- Queued: G1c R2–R6 and G1c-Ta R2–R6, then the three selections.
