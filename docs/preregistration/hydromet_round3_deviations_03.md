# M6 SENTINEL-Hydro, round 3: deviations and records, entry 03 (2026-12-08, code-pin v4)

**Written by** the M6 workstream agent (AI-assisted). Append-only.

**Context:**
- Entry 02 is stamped (row `0549a7e5be70`).
- This entry records the design choices of code-pin v4: the GBM references and Pc-Q.
- Items marked **for the lead** need a ruling before any of their numbers counts.

## D24. G1c, G2c and G1c-Ta (amendment §6; `round3_config.json` `comparators.simple`)

**Code:**
- `sentinel/hydromet_sota/r3/gbm_c.py`;
- `scripts/train/hydromet_r3_loro_gbm.py` (CPU, under `nice -n 10`);
- `scripts/eval/hydromet_r3_gbm_select.py`;
- the test `tests/test_hydromet_r3_gbm_c.py`.

**Recipe:**
- Unchanged from round 2: the frozen `gso_mt.gbm_ref.GBMRef`, its members, early stopping on the inner rows, refit on fit + inner rows with the member's iteration count, and prediction.
- The LightGBM settings are those of `configs/hydromet_sota/v2/gbm.yaml`, with 6 threads.

**Inputs** (the T-E substitutes of `schema_variant.yaml`):

| Variant | Dynamic inputs |
|---|---|
| G1c | The frozen causal features of the 11 site-cell channels, the 40 statics, the calendar harmonics and the 4 solar channels |
| G2c | G1c + the frozen physics inputs (prior-parameter Te from the site-cell forcing, its trailing means, DO saturation at Te) + the frozen stacks (log Q, T min, T max, DO max), cross-fitted inside the fold's fit sites |
| G1c-Ta | `f_tmean_c_*`, `f_tmax_c_*`, `f_tmin_c_*`, `f_tmean_anom_m30_m365`, `f_dosat_air_m7` (a function of trailing air temperature and elevation) and `f_solar_*`, plus statics and calendar. Precipitation, PET, the water balance, the API and the snow-bucket features are excluded |

**Rows:**
- The fold's `V2Train` (`r3.rtd.fold_v2`, grab form).
- The fold's early-stopping groups are the inner rows that stop every member.
- Time-less grab rows enter with missing hour features, as in round 2 (A4).

**Candidates per target, by lead ruling (a), 2026-12-08** (quoted): *"the FULL product, the round-2 grid points × row caps {1000, 3000, all}, plus your direct-form candidates at each cap. Under parity the comparator must not be under-tuned, and the conservative choice is the stronger GBM. Count every configuration in configs_tried."*
- Derived, at (max_rows_per_site, grab share) ∈ {(3000, 0.5), (3000, 0.25), (1000, 0.5), (1000, 0.25), (all, 0.5), (all, 0.25)}. The round-2 points come first, for the tie rule.
- Direct, at max_rows_per_site ∈ {3000, 1000, all}.
- That is 9 candidates per target and variant, all recorded as `configs_tried` in `selection.json` and in the selection rows.

**Selection** (amendment: "its round-2 grid re-selected per target on pooled LORO-dev at seed 0"):
- Per target, the lowest pooled six-fold MSE / Var(observation) on the cells every candidate predicts, with the 60-day rule after the intersection.
- Ties go to the earlier candidate (derived first, grid order), the round-2 tie rule.
- These scored rows are the ones K2 reads. Selecting on them favours the comparator, which is conservative for C1.

**K4, by lead rulings (b) and (c), 2026-12-08** (quoted):
- *"count actual CPU core-hours (process user + sys time in hours …), NOT wall-hours. Wall time inflates under host contention, which is not the job's cost. Report wall-hours beside it."*
- *"K4's automatic STOP applies to the candidate stages: C1, C2 and C3. For mandatory comparators and ablations (Pc, Pc-Q, R-TDc, the GBMs, the free head), exceeding twice the budget triggers a REPORT to me, not an automatic stop."*
- **So:** the GBM jobs record `cpu_h` (`resource.getrusage`, user + system of the process) and `wall_h` per fold. Past 90 CPU core-h they append to `loro/k4_report.txt` and continue.

**CPU policy** (lead, 2026-12-08, two messages):
- CPU-only jobs run under `nice -n 10`.
- Every python process runs with OMP / MKL / OpenBLAS / NUMEXPR at 4 threads and `torch.set_num_threads(4)`.
- pytest runs under `nice -n 15`, one at a time.
- Until host load is below 60, at most **one** CPU-only job runs.
- **Done at the time:**
  - the Q̂ jobs were reniced to 10 on all their threads;
  - the Q̂ R4–R6 job was paused (SIGSTOP), so that only Q̂ R1–R3 runs;
  - the GBM smoke was stopped;
  - every running M6 process (Q̂ and the GPU jobs) was confined to 4 cores (`taskset -a`).
- **In v4:**
  - the LightGBM jobs use 4 threads (the Q̂ `QStack` configuration included; the round-2 discharge-input jobs used 6, nothing else changes);
  - the runners set `torch.set_num_threads(4)`;
  - the v4 worker exports 4 threads.

## D25. Pc-Q (amendment §6: "Pc-Q is the flow-scaled pair with the fold's clean-stop Q̂")

- **Code:** `scripts/train/hydromet_r3_loro_pcq.py`. It runs the frozen `Air2StreamQ` (θ from its own `set_qhat`) and the frozen `WeightedDOSatRatio`, with donors over the schema statics (`refs.PcQSchema`), on Pc's folds, donor contract and outputs.
- **Q̂ checks:** provenance (clean stop), sha256 and site order.
- **K4, by lead ruling (c)** (quoted): *"Pc and Pc-Q share the §9 'Pc' line. Count GPU-h as card-hold time, the conservative measure, and report the total. About 3 GPU-h is acceptable."*
  - The Pc and Pc-Q runners count card-hold minutes over `loro/pc` and `loro/pcq` together.
  - Past 2 GPU-h they write a report and continue.
  - Pc fold R1 held its card for 0.49 h, including the v2 runner's in-GPU pool load.

## D26. Runners in v4 under ruling (c)

- **R-TDc:** the stop becomes a report.
- **The free head:** reports.
- **C1:** still stops at twice the "C1 and its ablation" line (12 GPU-h); the free head's minutes count towards that line.
- **Pc and Pc-Q:** the shared line, reporting.
- **Jobs that started under v3:**
  - Pc R2–R6 and the R-TDc queue keep v3's automatic stops at twice their lines (2 and 10.8 GPU-h), which they will not reach.
  - Their rows carry the entry they verified.
  - v4 is registered only once no v3 job is waiting on a pin check, so no row records v4 while it ran v3 code.

## D27. Code-pin v4 (row `2e58e7d02ebc`) and v5 (row `e66736aaf84b`)

**v4 supersedes v3.** It answers the re-review of v3 (`docs/preregistration/reviews/hydromet_r3_codepin_v3_rereview_20261208.md`, PASS WITH FIXES):

- **R-A:** `r3/gates.py` makes C1-B require the two-batch GPU equivalence record (`smoke/fast_equivalence.json`, passed). The record must be registered from its pinned script, and the row must carry the record's sha256.
- **R-B:** `sentinel/hydromet_sota/r3/iohook/sitecustomize.py` installs `sys.addaudithook` on `open` / `os.listdir` / `os.scandir` at interpreter start, through `PYTHONPATH`.
  - `scripts/eval/hydromet_r3_uk_ea_hook_audit.py` runs the fit path's loads with that hook and asserts that no path under `raw/uk_ea` (`wq` included) or `processed/uk_ea_ecology` was touched.
  - It keeps a syscall trace beside the hook for C/C++ readers. Its filter is `open,openat,creat`: strace 5.5 cannot trace `openat2`.
  - The hook is proved by `tests/test_hydromet_r3_iohook.py`.
  - The audit runs in the CPU chain (one CPU-only job at a time), before the freeze.
- **L1:** the K1 record is not trusted on its booleans alone. The gate requires attempt 3, finite gradients and s/step ≤ 0.3, and checks that the producing script is pinned unchanged by the record's code-pin entry and that the entry has its registry row.
- **L2:** the superseded single-fold Pc runner refuses to run.
- **L3:** the K2 scorer checks every prediction file's dates axis against the pool frame; the GBM selection now saves that axis.
- **L4:** `PoolData.target_mask(approved_only=True)` raises instead of ignoring the flag.
- **I1:** the pool builder's docstring states the group rule.
- **I2:** the entry's pending list is current.
- **Also in v4:**
  - the lead's rulings (a)–(c) and the CPU rule (D24–D26);
  - G1c / G2c / G1c-Ta (`r3/gbm_c.py`, its runner and the selection script);
  - Pc-Q (`scripts/train/hydromet_r3_loro_pcq.py`).

**v5 supersedes v4.**
- v4's equivalence script compared NaN-bearing outputs (7-DADMax is NaN on its first days) with a NaN tolerance. It raised before writing any record.
- v5 makes the comparison NaN-aware: identical finite pattern, tolerance on the finite cells. No other file changes.

**R-A result** (GPU 7, under v5; registry row `7cda7aefae20`, record sha256 `19587a55…`):
- **Batch 1 (capture):** loss, all four outputs and every gradient are identical to the eager step (worst relative difference 0).
- **Between batches:** both Adam optimisers stepped, and the parameters stayed identical.
- **Batch 2:** new air temperature, θ, window end and day-of-year, replayed with the updated parameters. It is identical again (worst relative difference 0).
- One captured graph served both batches.
- `gates.assert_k1_pass("c1", "B")` passes its full verification path. C1-A and the free head A are refused.

**Order of work:**
- v4 was registered only after every v3 job in flight had passed its pin check. The R-TDc queue was held meanwhile, so no v4 row ran v3 code.
- The R-TDc jobs that started under v3 (fixed R6, R4, R2, R1, R5) keep their v3 rows.
- The v3 worker loops were replaced by v4 workers: 4 threads, confined to 4 cores.

**Launchers added after v5** (they verify nothing themselves; each runner verifies its own entry and gates):
- `launch/c1b_feeder.sh` queues a fold's C1-B and free-head-B jobs when its Q̂ exists;
- `launch/c1b_worker_loop.sh` keeps a v4 worker on that queue.
- Both will be pinned in the next entry.
