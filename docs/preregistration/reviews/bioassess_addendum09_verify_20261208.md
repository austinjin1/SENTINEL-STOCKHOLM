# Verification: M5 SENTINEL-Biota code-pin entry addendum_09

**Date:** 2026-12-08, about 02:50–03:05 EST. **Reviewer:** the independent reviewer of addenda 01–08.
- The review was read-only. No file was edited except this one, no registry row was written and nothing was fitted.
- Tests ran under the CPU rule (4 threads, `nice -n 15`, one run at a time).
- Probes ran in scratch copies, and the ledger experiments used scratch ledger files.

**Entry:** `docs/preregistration/bioassess_round3_addendum_09.md`.
- sha256 `fa7c1debfec1c403b64f3e1f4d0bfa1a5150e6759e1d416748cc6d2d1d922007`;
- row `14a378540725` (07:48:03Z), pre-review, 117 files;
- the row's `extra.files` equals the table, and all 117 pins match.
- **Base.** addendum_08 was stamped with 07 in lead row `30f41e86a82a` (06:18:57Z, `written_by: lead`).
- **Pre-change copy.** My scratch copy of the addendum_08 code matches all 109 of its repository-relative pins.

## Verdict: **PASS**

All five follow-ups are in place, and nothing else changed. The notes in §3 are Info only.

## 1. The five checks

**1. R2 residual: met.** In `test_r2_knn_ties_pick_the_lowest_training_indices`:
- **The check.** The AST of `knn_distance_predict` (docstring excluded by construction) may contain no `KNeighbors*` /
  `NearestNeighbors` name and no `argpartition`, and must contain `argsort(kind="stable")`.
- **Killed on a scratch copy of addendum_09** (each fails that test):
  - the **pre-addendum_03 search** itself, `KNeighborsRegressor(n_neighbors=10, weights="distance", n_jobs=…)` restored
    in `fit_predict`;
  - a **brute** scikit-learn search inside `knn_distance_predict`;
  - the default scikit-learn search inside it;
  - `argpartition`;
  - an unstable `argsort`.
- **The brute case** passes the 600-tie numeric part, as I reported for addendum_08. The AST check now catches it.

**2. Ledger tests: met.**
- **New tests:** a waited child burning 0.6 s must appear in the next entry; a normal exit writes a `close` row; a
  real SIGTERM writes a `close` row labelled `SIGTERM`, with exit code 143.
- **Mutation counts.** Each removal fails **exactly one** test, and a different one each time:

| Removed | Test that fails | Failure |
|---|---|---|
| `RUSAGE_CHILDREN` | `test_child_process_cpu_is_counted` | "0.001 >= 0.5" |
| the `atexit` registration | `test_normal_exit_writes_the_closing_entry` | 0 close rows |
| the SIGTERM handler | `test_sigterm_writes_the_closing_entry` | exit −15 |

**3. Opening balance: met.**
- **Written once.** One `opening_balance` row (18.381) is the first ledger row, and registry row `71cb6a75c634` was
  written at 06:58:39Z (01:58:39 EST). The script refuses a second balance.
- **Order: after the move.** The old MEMLMc units (`glove`, 00:06, and `final`, closed 01:56:31) were moved into
  `pre_r7/` at 01:58:31, eight seconds before the balance.
- **Order: before any ledger job.** The ledger directory was created by the balance itself. The first other row is the
  addendum_09 queue's `prepare` close at 02:49:03.
- **Reproducible.** The pinned addendum_09 `opening()`, re-run read-only today, reproduces the written row exactly
  (every item and 18.381).
- **Reconciliation with my 16.19.** My figure was a rounded 16.186. Adding the pre-R7 units (1.195: `final` 25,496
  CPU-s, `glove` 323 CPU-s) and the killed passes (1.0) gives 16.186 + 1.195 + 1.0 = **18.381**.
- **The killed-pass item agrees with the logs.** Measured from the loop logs: w1 `b2_lgbm_zs` 52.4 min at 6 threads
  (0.873), w2's second unit 7.5 min (0.124), w3 partials (0.018), and the `prepare` steps and guard-refused starts
  (about 0.02). That totals about 1.04. The aggregate upper bound holds: the GPU-bound November TabPFN v2 units alone
  are counted as 7.0 job-hours of busy CPU.
- **Nothing is counted twice:**
  - the balance holds only pre-ledger records;
  - the 177 round-3 UK units all predate it, and no UK unit has been written since (the queue is still on the MEMLMc
    probe);
  - the pre-R7 units are in `pre_r7/`, while the addendum_09 probe's units (for example the new `glove`, 02:53) are
    outside it and counted only by the ledger (row 2: 432.8 CPU-s, runner included);
  - the killed passes have no unit records.

**4. `timeout -k 120` and the SIGTERM write: met.**
- **Wrapping.** `timeout -k 120` wraps the job in all three loops: the UK refs loop (`bioassess_r3_ukdev_loop.sh:30`), the GPU fit loop
  (`bioassess_r3_ma_loop.sh:26`), and every MEMLMc probe step of the queue (`bioassess_r3_cpu_queue.sh:36`).
- **The SIGTERM close cannot deadlock.** It uses `_append(blocking=False)`: a non-blocking `flock`, retried for up to
  5 s, then a reported give-up.
- **Tested.** I sent SIGTERM to a process **while it held the ledger lock itself**, the old deadlock case. It printed
  "lock busy at SIGTERM", exited 143 after 5.1 s, and did not hang.

**5. `parity_against_pool`: met.**
- `n_pool_of_7` is now a required argument, and the `_2a` pool check always runs.
- Calling it without the size raises `TypeError` (tested).
- Restoring the optional argument is killed, and so is removing the check.

**Nothing else changed from addendum_08.**
- The eight changed files carry only the described edits:
  - the three loop scripts: the `timeout -k 120` line;
  - `fledger.py`: the non-blocking SIGTERM append;
  - `fdev.py`: the required argument;
  - `bioassess_r3_ledger.py`: the killed-pass item;
  - the two test files.
- The three added files are the addendum_08 text, my addendum_08 verification, and the registrar.
- The other 106 pins equal addendum_08's.

**Tests** (live addendum_09 code): the ten M5-F test files. **157 collected, 157 passed**, exit 0. The test run wrote
nothing to the real ledger; its only new row during the run came from the queue's MEMLMc `glove` unit.

## 2. Probe summary (scratch copy of addendum_09; baseline passes)

- **Killed (10):**
  - R2 ×5 (pre-addendum_03 search, brute, default, argpartition, unstable sort);
  - R1 ×2 (check removed, size optional);
  - ledger ×3 (one test each).
- **Survived (1):** an evasion probe, the next note.

## 3. Info (no action needed for the stamp)

**(a) Import aliases.** The R2 AST check reads `Name` / `Attribute` nodes only. A deliberate aliased import inside
`knn_distance_predict` (`from sklearn.neighbors import KNeighborsRegressor as _K`) passes it. Scanning the import
nodes' `alias.name` too, or banning imports inside the function, would close it.

**(b) Two queue steps without `timeout`.** The MEMLMc `combine` and `report` steps (`bioassess_r3_cpu_queue.sh:40–41`)
run without `timeout`. They take seconds and never receive SIGTERM, so the deadlock concern does not apply. The step-C
pull loop is not on the ledger line and bounds itself with `--max-minutes`.

**(c) The killed-pass comment.** The comment above the 1.0 item in `bioassess_r3_ledger.py` says "w2 about 20 min" (it
was 7.5) and mentions "glove steps" that are already recorded in `pre_r7/`. The item's value (1.0) matches the measured
about 1.04; only the comment is off.

**(d) Provenance of the balance row.** The balance was written at 01:58 by the script version later pinned in
addendum_09 (on disk since 01:19), before addendum_09 was registered. The `opening-balance` command checks only the
stamp gate, and its row carries no code-pin field. Since the pinned version reproduces the row exactly, this is
harmless. A future accounting row could record the script's sha256.
