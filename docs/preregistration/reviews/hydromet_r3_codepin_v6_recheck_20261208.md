# Static re-check: M6 SENTINEL-Hydro code-pins v4, v5 and v6

**Date:** 2026-12-08, 00:28–01:10 EST.
**Reviewer:** the same independent reviewer as the v2 review and the v3 re-review. The re-check was read-only, CPU only, and run at nice 15 with 4 threads, one run at a time. Nothing was fitted and nothing was registered.

**Entries:**

| Entry | sha256 | Registry row | Files |
|---|---|---|---|
| v4 | `bd4c8cc5…` | `2e58e7d02ebc` | — |
| v5 | `abe900f5…` | `e66736aaf84b` | — |
| **v6** | `0d3700466a835865a3618493607ab1b6d1f01faf2536e199a753913371d4766f` | `52df55ada722` | 148 |

All 148 v6 hashes match, re-verified at the start (00:30) and the end (01:05) of the re-check.

**Records read:**
- `hydromet_round3_deviations_03.md` (D24–D27) and its lead rulings (D3-1 to D3-5, row `c6a70e001620`);
- `hydromet_round3_deviations_04.md` (D28);
- `hydromet_round3_deviations_05.md` (D29). It was read only after my own derivation of item 9, and is compared at the end of §9.

## Verdict: **PASS**

- **The v3 fixes are confirmed on the code:**
  - both required fixes, R-A and R-B;
  - the lead's additions D3-5 (a) and (b);
  - the Low/Info items L1–L4 and I1–I2.
- **New code verified:** the GBM references (D24, D3-1), Pc-Q (D25) and the v3-code Q̂ path (item 9).
- **No pinned file needs a change.**

**Blocking items: none for the v6 stamp.** Two conditions remain. Both are procedural, both are already implied by the rulings, and neither needs a code change:
- **C1. Before any C1-B, free-head-B or Pc-Q LORO-dev row counts:**
  - once the two Q̂ jobs finish, confirm that all six `qhat/<fold>/s0/qhat_info.json` carry `code_pin_entry_sha256` = `cc5501072307…` (v3, row `b559eb4b3a44`);
  - and confirm that no fold was rebuilt.

  The consumers accept any self-consistent clean-stop artefact and do not check that all folds share one code state (§9).
- **C2. Before the freeze:** run `hydromet_r3_uk_ea_hook_audit.py --register` and require 0 violations, as ruled in D3-5 (b). It has not run yet: there is no `uk_ea_hook_audit/` directory and no registry row.

## 1. R-A plus D3-5 (a): the equivalence record and the gate

**The record.** `smoke/fast_equivalence.json` hashes to sha256 `00aec12ce571e8e9…` and is registered as row `09daf10e181e`:
- value 1.0;
- `extra.record_sha256` equals the file's sha;
- entry v6 (`52df55ada722`);
- `script_sha256` `92bcdfd63c2d…`, which equals the pinned and current script.

**What the record shows:**
- **Batch 2's inputs differ from batch 1's:** max |Δ air temperature| 30.40, max |Δθ| 7.54, and all 730 DOY cells differ.
- **Batch 2's eager outputs differ:** max |Δ| of 69.8 (Tw), 70.9 (daily max), 66.7 (7-DADMax) and 7.94 (amplitude). The eager loss is 1.688 on batch 1 and 1.505 on batch 2.
- **Graphed equals eager on both batches:** the loss, all four outputs and all 15 gradient tensors agree, with worst relative difference 0.
- **Parameters:** identical after the Adam step.
- **Graph cache:** `graph_cache_entries` = 1, so batch 2 was a replay of the batch-1 capture, not a new capture.

**The gate.**
- `r3/gates.py:97-99` refuses unless both `inputs_differ_between_batches` and `eager_outputs_differ_between_batches` are true.
- `:95-96` requires a pass, at least 2 batches, and equal parameters.
- `:100-106` requires a registered, non-superseded passing row whose `record_sha256` is the file's current sha, and the producer script pinned unchanged by the record's registered entry (`_producer_error`, `:40-55`).

**Run directly (runners' path, `verify=True`):**
- `assert_k1_pass("c1","B")` and `("free_head","B")` **pass**;
- C1-A is **refused** (dropped) and the free head A is **refused** (not a candidate);
- an old-style record (the current one minus the four D3-5 (a) fields, as in v5 row `7cda7aefae20`) is **refused** with `verify=False` and with `verify=True`.

A restored copy of the real old record (`19587a55…`) would also fail the producer check: its v5 entry pins script `7339679a…`, not the current `92bcdfd6…`.

**The record cannot be produced without running both batches.** In `hydromet_r3_fast_equivalence.py`:
- there is one code path and no skip option;
- `:121-140` runs eager then graphed on batch 1, steps both Adams, compares the parameters, then runs eager then graphed on batch 2;
- the "differ" fields (`:141-154`) are computed from the two eager runs' actual inputs and outputs;
- `pass` (`:156-159`) also needs `graph_cache_entries == 1`;
- the file is written after the loop, and its sha256 is the one registered (`:163-178`).

Short of forging a registry row by hand, a record that the gate accepts can only come from the pinned script running both batches.

**Info.** Row `09daf10e181e` does not mark `7cda7aefae20` as superseded. This is harmless, because the gate keys on the current file's sha.

## 2. R-B plus D3-5 (b): the I/O hook audit

**The three refusals are present.**

| Refusal | Code | Test |
|---|---|---|
| **Identity.** The probe imports `sitecustomize`; the parent's `check_identity` (`iohook/__init__.py:39-47`) refuses unless its realpath is the pinned `iohook/sitecustomize.py` and `_HOOK_INSTALLED` is true (set only after `sys.addaudithook`, `sitecustomize.py:42-43`) | `uk_ea_hook_audit.py:49-52, 126`. Under `-I`/`-E` the import fails or finds another file, so the run refuses (or `check=True` raises) | **Real** `-I` and `-E` child processes (`test_hydromet_r3_iohook.py:53-56`) |
| **Python canary.** Opened through Python (`:53`); it must appear in the hook log | `check_canaries` (`__init__.py:50-54`) | Unit test on synthetic lists (`:64-69`) |
| **C++ canary.** A parquet read through pyarrow's C++ reader (`:56`); it must appear in the strace log | `__init__.py:55-57` | Unit test on synthetic lists (`:70-71`) |

- The hook really logs: `:29-38` runs a real child that opens a file and lists a directory, and both appear in the log.
- **Low.** The "unregistered hook" refusal (`:59-61`) and both canary refusals are tested on synthetic inputs, not on real processes. The positive path (the canaries actually seen) is proven only when the audit itself runs, which is condition C2.
- The strace filter is now `open,openat,creat` (`:120`). I confirmed on this host that strace 5.5 accepts it, while it rejected `openat2`. The residual `openat2` gap stands as ruled.

**The audited loads are the fit path's loads.** The probe (`:48-83`) runs:
- `r3.pool.load_r3_pool`, which C1-B, Pc, Pc-Q and the K1 smoke use;
- `r3.rtd.load_r3_v2`, which R-TDc, the GBMs, the Q̂ builder, the GBM selection and K2 use;
- the R-TD recipe (`rtd.yaml`, fixed and published);
- the Q̂ LightGBM configuration (`baselines_ws_gbmbag.yaml`);
- the GBM configuration (`gbm.yaml`).

`load_r3_pool(subset=…)` first loads the full pinned pool, so its file opens are the runners'.

A grep of every fit-path module (`r3/{a2s,fast,gates,gbm_c,k2,loro,predict,refs,schema_gbm,train}.py`, `gso_mt/{gbm_ref,trainer,nets,criterion}.py`, `gbm.py`, `thermox/physics.py`, `physics.py`) finds no data read outside those loaders. The runners' other reads are M6 run artefacts under `$RUNS`: Q̂, the K1 and equivalence records, member caches and checkpoints.

## 3. L1–L4 and I1–I2

| Item | Status | Evidence |
|---|---|---|
| **L1** | ✓ | `gates.py:74-83` requires attempt 3, `k1_pass`, finite gradients, s/step ≤ 0.3, the ruling row, and the producer script pinned unchanged by a registered entry. The K1 attempt-3 script is unchanged since v3 (`f0421b79…`) |
| **L2** | ✓ | `hydromet_r3_loro_pc.py:35-36` raises `SystemExit` right after argument parsing |
| **L3** | ✓ | `hydromet_r3_k2.py:58, 69-70`: every prediction's dates axis must equal the pool frame |
| **L4** | ✓ | `refs.py:50-51` raises on `approved_only=True`. The v3→v6 diff of `refs.py` is exactly these 2 lines, proved below |
| **I1** | ✓ | The `hydromet_r3_us_pool.py` change v3→v6 is **docstring only** (lines 15-16), proved below. `locations.parquet` is unchanged (`8f2dde37…`) |
| **I2** | ✓ | v6's `pending_not_in_this_entry` is current: K2 is in the entry, C2 is next, R-DOT has no code, and the England daily tables are built (counts only) |

**How the proofs work.** Where no older copy exists, I rebuilt the earlier file bytes by reverting only the declared edit. A sha256 equal to the earlier entry's pin proves that the diff is exactly that edit:
- **v3→v6:** `refs.py`, `pins.py`, `schema_gbm.py` and `hydromet_r3_us_pool.py`;
- **v5→v6:** `gates.py`, `iohook/__init__.py` and `iohook/sitecustomize.py`.

## 4. D3-1: LightGBM thread counts

- **Candidate records and job:** `lgbm_threads` is in each candidate record (`hydromet_r3_loro_gbm.py:140`) and in the job configuration (`:101`).
- **Selection:** it must be single-valued, and the selection refuses otherwise (`hydromet_r3_gbm_select.py:61-64`). It is written into `selection.json` (`:67`) and the selection rows (`:90`).
- **K2 rows:** the rows of `g1c`, `g2c` and `g1c_ta` carry it (`hydromet_r3_k2.py:86-100`).

## 5. D24: G1c, G2c and G1c-Ta

**Inputs.**
- **G1c** is `schema_featureset`: 42 dynamic features (11 site-cell channels' frozen causal features, plus 4 solar), the 40 statics and calendar.
- **G1c-Ta** (`gbm_c.py:52-53, 62-64`). I derived its list from the frozen feature names. It keeps 17:
  - `f_tmean_c_m{1,3,7,14,30,60,90,365}`, `f_tmax_c_m{1,7}`, `f_tmin_c_m1`;
  - `f_tmean_anom_m30_m365`, `f_dosat_air_m7`;
  - the 4 `f_solar_*`.

  It drops:
  - precipitation (7), PET (2), P−PET (3), API (1), and the SWE proxy and melt;
  - and also srad, wind, VPD, RH and specific humidity.
- **G2c** (`:67-82`) adds two things:
  - the physics inputs at the pinned prior `te_prior: {shade: 0.3, wind_shelter: 0.6}` (`gbm.yaml`), which are not fitted to data;
  - stacks from the frozen `add_stacks`, i.e. `QStack.fit_oof` on the fold's `v2f.fit_idx` with the early-stopping sites as inner set (`gbm_ref.py:136-146`).

**Folds.** `rtd.fold_v2` (`rtd.py:93-110`) takes its sets from `loro.fold_sets` over `load_r3_v2`'s regions, which come from the F1-fixed `locations.parquet` (`8f2dde37…`). Region k is in no fit or inner set.

**Candidates.** 9 per target (`gbm_c.py:44-49`):
- 6 derived, the full product of caps {3000, 1000, all} × shares {0.5, 0.25}, with the round-2 points first;
- 3 direct.

**Selection** (`:108-136`; `gbm_select.py:48-65`). It uses only the pooled six-fold LORO-dev scored rows (train-block labels at `fold_sets` scored sites), on the intersection of every candidate, applies the 60-day rule after the intersection, and breaks ties towards the earlier candidate.

**England.** A grep of `gbm_c.py`, both GBM scripts, `rtd.py`, `schema_gbm.py`, `thermox/physics.py`, `gbm_ref.py` and the Pc-Q and C1-B runners finds no England path (`ea_*`, `hydromet_r3_ea`, ERA5, `uk_ea`).

## 6. D25: Pc-Q

`hydromet_r3_loro_pcq.py`:
- `:133` builds `refs.PcQSchema(attr_cols, qlog, …)`, which is the frozen `Air2StreamQ.__init__` → `set_qhat`, giving θ;
- `:136` uses the frozen `WeightedDOSatRatio`;
- Pc's folds, donor contract and outputs (`:132-144`);
- `_load_qhat` (`:108-118`) checks clean-stop provenance, `qhat_log.npy` sha256 against `qhat_info.json`, and site order against the pool.

**Info.** The Pc-Q registry row's `extra` does not carry `qhat_sha256`. It is in the run configuration and `train_info.json`; the C1-B row does carry it.

## 7. The diffs

**v4 → v5.** Exactly one file changed: `scripts/eval/hydromet_r3_fast_equivalence.py`, which D27 declares.

**v5 → v6.** 11 files changed and 5 were added:
- **Changed, D3-5 (a):** `fast_equivalence.py`, `gates.py`, `test_hydromet_r3_gates.py`.
- **Changed, D3-5 (b):** `hook_audit.py`, `iohook/__init__.py`, `iohook/sitecustomize.py`, `test_hydromet_r3_iohook.py`.
- **Changed, D3-1:** `loro_gbm.py`, `gbm_select.py`, `hydromet_r3_k2.py`.
- **Changed, the entry writer:** `hydromet_r3_code_pins.py`.
- **Added:** the stamped deviations 03 and its rulings, and the three launchers (`c1b_feeder.sh`, `c1b_worker_loop.sh`, `post_waiters.sh`). The launchers only queue runner command lines; every runner verifies its own entry and gates.

Nothing changed outside D27 and D28.

**Content-level proof.** For `gates.py` (+ the 3-line D3-5 (a) check), `iohook/__init__.py` (+ `HookNotLive`, `check_identity`, `check_canaries`) and `sitecustomize.py` (+ the two `_HOOK_INSTALLED` lines), the v5 bytes were rebuilt from v6 and match the v5 pins. The diffs are exactly the declared additions. For the other changed files no v4 or v5 copy exists anywhere I could find, so their current text was read and is consistent with D27 and D28.

**v6 closure.** An AST walk of all 34 pinned scripts and tests, following imports at every level, reaches 77 sentinel modules, all of them pinned. The entry's 78 add `iohook/sitecustomize.py`, which is loaded through `PYTHONPATH`. Nothing executed is unpinned.

## 8. Tests

`tests/test_hydromet_r3_*.py` was run as one run: CPU, nice 15, 4 threads (OMP, MKL, OpenBLAS, NumExpr and torch).

**Result: 62 passed, 2 skipped, 0 failed** (exit 0).
- All 13 r3 test files on disk are pinned in v6.
- The 2 skips are the opt-in GPU equivalence tests (`test_hydromet_r3_fast.py:80`). The registered two-batch record of §1 supersedes them in substance.

## 9. The Q̂ built by v3 code under option (A)

**The closure.** I derived it independently with an AST walk from `scripts/data/hydromet_r3_qhat.py`, following imports at every level: 67 files.

**What changed v3→v6 in it.** Exactly two files. Their v3 bytes were rebuilt and match the v3 pins:
- **`r3/schema_gbm.py`:** the only change is `qstack_config`'s LightGBM `n_jobs`, 6 → 4, plus a comment line (`:65-66`).
- **`r3/pins.py`:** only three appended functions (`entry_path_by_sha`, `row_of_entry`, `registered_record`). `verify_entry`, `registered` and `rel_of`, which the builder calls, are byte-identical.
- **So the only executed difference is `n_jobs`.**

**L4.**
- `refs.py`, which holds `PoolData` and the L4 change, is **not** in the Q̂ closure.
- No `target_mask` call exists anywhere on the Q̂ path (`gbm.py`, `rtd.py`, `schema_gbm.py`, `gbm_ref.py`, `loro.py`, the builder).
- The frozen `QStack.fit_oof` selects its rows with `_q_rows` (`gbm.py:111-122`), from finite `aux_q` cells and the block mask.
- So v3's silent `approved_only` cannot have touched Q̂.

**No fold mixes code states or thread counts.** This is verified for the two running jobs:
- **Start.** Jobs 641776 (R1–R3) and 641788 (R4–R6) started at 23:47:07–08 EST (`ps`). v3 was registered at 23:46:46; the v4 edits came at about 00:06.
- **Imports.** The two changed modules are imported at the builder's lines 33 and 46, before its data load (11.7 min).
- **The pause.** Job R4–R6 was stopped at 23:56:44, part-way through its load, and resumed at 00:11:24, after the v4 edits. Any module it first imported after resuming is byte-identical in v3 and v6. The in-memory `schema_gbm` and `pins` are v3, so all six folds fit with `n_jobs=6`.
- **Threads.** `taskset` confines the cores but does not change LightGBM's thread count.
- **Hygiene, re-checked.** `fit_oof(stop_on="fit_holdout")` stops on held-out fit groups. Region k and the early-stopping groups are only predicted.

**Acceptance by the consumers.**
- `hydromet_r3_loro_b.py:102-109, 131` and `hydromet_r3_loro_pcq.py:108-118` accept a fold by its own artefact: clean-stop provenance, sha256 against its `qhat_info.json`, and site order. They do not require the current entry, so the v3 artefacts are accepted.
- **Low (the reason for C1).** Nothing in code enforces that all six folds share one entry, and `qhat_info.json` does not record `n_jobs`. A fold rebuilt under v6 (`n_jobs=4`) would be accepted silently. At review time no artefact exists yet: the jobs are in their first folds. Condition C1 closes this without a code change.

**Compared with D29**, read after my own derivation. Its closure (67 files), its two changed files and its L4 finding agree with mine. Two minor misstatements:
- it says the jobs started at "23:44 EST"; the processes started at 23:47:07–08;
- the R4–R6 pause lasted 14.7 min, not "about 12".

It also does not mention that the pause fell mid-load, after the v4 edits. As shown above, this does not change the result.

## Low / Info

| ID | Note |
|---|---|
| L-a | The D3-5 (b) refusal tests for the unregistered hook and for both canaries use synthetic inputs. The real -I/-E identity refusal and the real logging test are processes |
| L-b | The Q̂ consumers do not check that all six folds share one entry or thread count (see C1) |
| I-a | The equivalence row `09daf10e181e` does not set `supersedes: 7cda7aefae20` |
| I-b | The Pc-Q registry row lacks `qhat_sha256` in `extra` |
| I-c | D29's start time and pause duration (§9) |
