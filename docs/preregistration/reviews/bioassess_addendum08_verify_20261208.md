# Verification: M5 SENTINEL-Biota code-pin entry addendum_08

**Date:** 2026-12-08, about 01:10–01:25 EST. **Reviewer:** the independent reviewer of addenda 01–07.
- The review was read-only. No file was edited except this one, no registry row was written and nothing was fitted.
- Tests ran under the CPU rule (4 threads, `nice -n 15`, one run at a time).
- Probes ran in scratch copies. The ledger was exercised only on scratch files; the real ledger still does not exist.

This is a separate file on purpose. addendum_08 pins `bioassess_addendum07_recheck_20261208.md`, so appending to it would
change a pinned hash and stop every addendum_08 job.

**Entry:** `docs/preregistration/bioassess_round3_addendum_08.md`.
- sha256 `37ced4d976c033289a683019096a44239f66eb2903d427ea424e54f5c630cd7c`;
- row `41da27421754` (06:09:29Z), pre-review, 114 files;
- the row's `extra.files` equals the table, and all 114 pins match.

## Verdict: **PASS**

Everything asked is in place. The notes in §2 are non-blocking: fold them into the next entry.

## 1. The five checks

**1. R2: met as specified.**
- `test_r2_knn_ties_pick_the_lowest_training_indices` uses 600 tied rows, k = 10, and requires the mean of rows 0–9.
- Probes on a scratch copy of addendum_08 are **killed**:
  - scikit-learn's default search (`algorithm="auto"`, `n_jobs=4`; on the test's 4-dimensional data it resolves to a
    kd-tree);
  - `np.argpartition`;
  - an unstable `np.argsort`.
- Residual: §2(a).

**2. R1 negative test: met.**
- `test_r1_negative_pool_size_mismatch_is_refused` accepts the matching pool (120). It refuses:
  - a pool one row off in either direction (119, 121);
  - a pool equal to the labelled rows (50 against 120);
  - a missing pool size (`None`).
- With the pool-size check in `parity_against_pool` disabled, the test fails ("DID NOT RAISE").

**3. TabPFN-2.5 / 3.5 worker: met.**
- Each unit's meta records `cpu_seconds` (the `RUSAGE_SELF` user + sys delta around fit and predict), `threads` (4),
  wall `seconds` and `six_thread_job_hours` (`bioassess_r3_tabpfn_next_worker.py`).
- The worker's start-up CPU reaches the driver's ledger through the waited child chain: the driver runs
  `subprocess.run` → the GPU lock helper → `subprocess.call` (`sentinel/core/gpu.py:273`) → the worker.

**4. The ledger (`fledger`): met.**
- **Start-up included.** The first entry counts from CPU zero (`includes_startup`), and this is tested.
- **Children count.** It uses `RUSAGE_SELF` + `RUSAGE_CHILDREN`. I checked it directly: after a two-level waited
  chain, like driver → lock helper → worker, an entry recorded 1.67 CPU-s for a grandchild that burned 1.5 s.
- **Closing.** I checked both paths:
  - on normal exit, `atexit` wrote a `close` row labelled `exit`;
  - on `timeout -s TERM`, the handler wrote a `close` row labelled `SIGTERM` (2.0 CPU-s), and the exit status was 124.
- **Stop.**
  - `check()` runs at every open and every entry.
  - At the limit it writes `STOP` and raises `LedgerStop`. Every later job then refuses at its open.
  - The limit defaults to 1,100. Only a `limit` row with `written_by == "lead"` changes it; an engineer's row is ignored
    (tested).
- **Placement.**
  - The UK `refs` stage opens the ledger and writes one entry per unit; the `table` stage opens it too (after the
    `--candidates` refusal, so the R5 test never touches the real ledger).
  - Every MEMLMc probe stage and every TabPFN driver stage open it.
  - BioSet-MA fits stay on their own 70 GPU-hour line.
- **Opening balance.**
  - It is written once: `--write` refuses if an `opening_balance` row exists. It has not been written yet.
  - Recomputed read-only, it is **16.19 six-thread job-hours** today: November UK units 10.21, round-3 UK units 1.39,
    superseded `knn_mat` 0.03, MEMLM probe 3.17, K-GBM 1.39, MEMLMc pre-R7 0.00.
  - **It is a defensible upper bound in aggregate.** The November TabPFN v2 units were GPU-bound, yet they are counted
    as 7.0 job-hours of five busy threads. That surplus is far larger than the work the balance omits (§2(c)).
- **Tests.** Disabling the stop is killed ("DID NOT RAISE LedgerStop"). So are these other mutations:
  - an entry that does not check;
  - a limit any writer may raise;
  - start-up excluded;
  - no STOP flag.

**5. All other pins are unchanged.**
- The 103 addendum_07 files outside the change set keep their addendum_07 hashes.
- The 5 changed files contain only the described changes:
  - the ledger lines in the UK runner, the MEMLMc probe and the TabPFN driver;
  - the worker's accounting;
  - the two tests.

**Tests** (live addendum_08 code): the ten M5-F test files, including `test_bioassess_f_ledger.py`. **154 collected,
154 passed**, exit 0.

## 2. Non-blocking notes (next entry)

**(a) R2 residual.** The 600-row test does not catch scikit-learn's **brute** search. On the real ~190-feature Hellinger
data, `auto` resolves to brute, and that was the actual pre-fix path.
- On exact constant-vector ties, brute returns rows 0–9 at every size I tried: 600–5,000 rows, 4–190 dimensions, 3–200
  queries.
- The pre-fix defect came from near-ties in its chunked distance arithmetic, which shift with the thread count.
- The real protection is the code: one stable sort over one distance matrix, which was identical across 1 and 4 BLAS
  threads in the earlier check.
- Cheap guard: extend the static check to the body of `knn_distance_predict`, banning `KNeighbors` and `argpartition`.

**(b) Ledger test gaps.** Removing the `RUSAGE_CHILDREN` term, the SIGTERM handler or the `atexit` close passes all tests.
The behaviour is right (verified above); add the three checks as tests.

**(c) Opening balance:**
- **Omissions.** It counts only units that wrote a record. It omits passes killed mid-unit: w1's `b2_lgbm_zs` unit
  (23:04–23:56, 6 threads, at most 0.87 job-hours) and w2's second unit (at most 0.13), plus the small MEMLMc `prepare`
  steps.
- **Order matters.** Write it:
  - **after** the MEMLMc pre-R7 units are moved into `pre_r7/`. Today `glove` (323 CPU-s) sits outside that folder,
    and the `final` unit is still running;
  - **before** the first ledger-enabled job. The script does not filter `pred_r3` units by code-pin, so ledger-era units
    would be counted twice.
- **Suggestion.** Filter by code-pin (≤ addendum_07) and add the killed passes from the loop logs. The effect is about
  2 job-hours or less against 1,100: immaterial.

**(d) Info:**
- A SIGTERM that lands while `_append` holds the `flock` would deadlock the handler, because it opens a new file
  description. `timeout` without `-k` would then hang. The window is microseconds: use `timeout -k 60` in the loops, or
  a re-entrancy guard.
- `parity_against_pool(..., n_pool_of_7=None)` skips the pool check. The runner always passes it.
