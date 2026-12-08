# Verification: the two v7 scripts that make M6 rows count

**Date:** 2026-12-08. The times below come from command output only.
- **Earliest possible start:** 16:07:18 EST (`date` of my last v7 command). My first command for this check printed no time, so the start can only be bounded.
- **Written:** this file was first written at 16:11 EST (`ls`, minute precision).
- **Edits:** this line was edited at 16:13:56 EST (`stat`) and replaced at the `date` 16:25:12 EST that preceded this edit. The earlier "16:25–16:50" and "16:07–16:11" were estimates and are withdrawn. See `hydromet_r3_codepin_v7_verify_20261208_timing_note.md`.
**Reviewer:** the same independent reviewer as the v2, v3, v6 and v7 reviews. The check was read-only, CPU only, and run at nice 15 with 4 threads, one run at a time. Nothing was written to the registry or to `$SENTINEL_RUNS`.

**Context:**
- v7 is stamped (row `93de086ec460`).
- **Scripts under check:**
  - `scripts/eval/hydromet_r3_qhat_provenance_check.py`: sha256 `bae2af73…`, pinned by v7 with that sha256.
  - `scripts/eval/hydromet_r3_rows_counted.py`.
- **Rows under check:**
  - `01ab280d2773`: the C1 check.
  - `b6b9332f5209`: C1-B and the free head B counted.
  - `56af72d137a7`: Pc-Q counted.

## Verdict: **PASS** for both scripts and their three rows

There is one **blocking finding outside the two scripts, for K2**. Pc-Q's predictions blow up numerically at low-flow sites. See §3.

## 1. The Q̂ provenance check (row `01ab280d2773`)

**What the code checks, per fold (`:66-80`):**

| Check | Source | Lines |
|---|---|---|
| Entry v3 (sha256 and row) and a clean stop (`qhat_provenance` and `stop_on`) | `qhat_info.json`, which the builder writes at completion with the entry it verified at start | `:71-72` |
| `qhat_log.npy`'s sha256, recomputed and compared with `qhat_info.json` | the file itself | `:73-74` |
| Built once: exactly one `[qhat] <fold> done in` line across the two builder logs | the logs | `:75` |
| A single launch: exactly one Q̂ launch line in `round3_launches.log` | the log | `:63-64, 91` |

It also refuses while either builder PID is alive (`:58-60`). The DONE-marker birth-time test is non-informative on this filesystem (`stat %W` = 0, so null), as D31 discloses.

**Fresh re-derivation.** I re-implemented the checks and wrote nothing:
- **Row and record.** Row `01ab280d2773` has value 6 and `all_ok` true. Its record `qhat/provenance_check.json` still has the recorded sha256 `76da725e…`. The script on disk is the one that registered the row (`bae2af73…`), and v7 pins exactly that.
- **All six folds pass afresh:**
  - entry v3 (`cc550107…` / `b559eb4b3a44`);
  - clean stop, with 0 inner rows fitted or stopped on;
  - `qhat_log.npy` sha256 equal to `qhat_info.json`, to the row, and to the record;
  - best iterations equal to the record's.
- **Each fold's "done" line appears once, in its own job's log:** R1–R3 in `qhat_R1-R3.out`, R4–R6 in `qhat_R4-R6.out`.
- **Launches.** Exactly 1 launch line matches the script's pattern, out of 7 lines that mention Q̂. The other six are renice, pause and resume, the closure-check pause, and a GBM smoke launch.
- **Independent of `qhat_info.json`.** `logs/training_runs.jsonl` holds exactly two builder runs (`M6R3/qhat_clean_stop`), one per job, with the right three folds each. Both record entry v3 in their configuration.

**Low (design).**
- The script writes `provenance_check.json` even without `--register` (`:92-93`). A later dry run would overwrite the registered record, and if anything differed, the record would no longer match row `01ab280d2773`. That fails closed: `rows_counted` would then refuse. Do not re-run it except to supersede the row.
- PID reuse can only cause a false refusal.

## 2. `hydromet_r3_rows_counted.py` (rows `b6b9332f5209` and `56af72d137a7`)

**The status rows list exactly the rows that exist.** The registry holds exactly 18 `M6R3/loro_dev_v1` rows for these arms (6 `c1_B`, 6 `free_head_B` and 6 `pcq`). Every one is seed 0, `pre_review = true`, under entry v6 (`0d370046…` / `52df55ada722`), and not superseded.

| Status row | Arm | Rows listed |
|---|---|---|
| `b6b9332f5209` (value 12) | `c1_B` | `ba0dcd38baa6`, `e18c6b0bc396`, `31c97dd66b23`, `1a37bf2203bf`, `7029c842349d`, `581e64c9dcb0` (R1→R6) |
| | `free_head_B` | `d7b6f978f396`, `2aca274fc160`, `a6836e3982b2`, `82cdfd64427a`, `5472bd341a26`, `f3b955f09bed` |
| `56af72d137a7` (value 6) | `pcq` | `db0076505174`, `8c71210949f5`, `9c8fbf7df876`, `0356bd9bac60`, `9ccc2accac91`, `13c7f9a10ec0` |

- Re-running the script's own `check_conditions` and `check_arm` on today's registry returns exactly these lists.
- Both status records (`gates/rows_counted_*.json`) still have their recorded sha256.
- Every `pred_scored.npz` sha256 in them equals the file today, so the predictions K2 will read are the ones that were marked.

**Refusal paths, exercised on altered copies of the registry rows** (the functions are pure; nothing written). Each of these refuses with `SystemExit`:

| Group | Cases tested |
|---|---|
| C1 row | missing; superseded; `all_ok` false; value 5; record file altered |
| Each lead stamp, `cd4a2c6b23c2` and `cce7eb26de8b` | missing; superseded; not `written_by: lead` |
| Stamped files | a stamped file's sha256 changed |
| Pc-Q | 5 of 6 folds; a row superseded; two current rows for one fold; a row under entry v7 instead of v6; a Q̂ sha256 that is not the C1-checked one |

The code also requires:
- the v6 entry row to carry v6's sha256 (`:91-95`);
- the artefact directory, `DONE` and `pred_scored.npz` (`:112-116`);
- that no runner of the arm is running (`:134-136`).

## 3. Blocking for K2 (outside these scripts): Pc-Q is numerically degenerate at low-flow sites

The Pc-Q rows above are exactly the rows that exist, but their predictions include **physically impossible water temperatures**.

| Arm | Scored sites with Tw > 45 °C | Max (°C) | Cells (Tw, 7-DADMax) > 45 °C | Early-stopping sites with Tw > 45 °C |
|---|---|---|---|---|
| Pc | 0 | 35.7 | 0 | 0 |
| C1-B | 0 | 37.8 | 0 | 0 |
| Free head B | 0 | 36.0 | 0 | 0 |
| **Pc-Q** | **20 of 1,625** (R4: 5, R5: 4, R6: 11) | **672.5** | **2,357** | **29 of 1,380** (max 1,080.9) |

**This is why Pc-Q fold R1's early-stopping J_T is 0.862**, against 0.079 for Pc on the same fold. That fold's scored sites are fine; the blow-ups there are among its 180 early-stopping sites (9 of them).

**Mechanism.** The blown-up sites have extreme low-flow θ:

| Fold | Median minimum θ (blown-up / other sites) | Share of days with θ < 0.05 (blown-up / other) |
|---|---|---|
| R4 | 0.020 / 0.277 | 6.1 % / 0.1 % |
| R6 | 0.073 / 0.143 | 2.1 % / 0.3 % |

The frozen `Air2StreamQ` predicts a target with its donors' a4, and scales each increment by θ^(−a4). With a4 up to 2 and θ down to about 0.02, the increments grow by up to about 2,500×, and the recursion explodes. C1-B learns a4 per site with that site's own θ and shows no such values.

**Consequence.** These cells are finite, so the K2 scorer's common-cell intersection keeps them. Pc-Q's pooled J_T will then be dominated by them, and **the "C1 ≤ Pc-Q" condition of K2 becomes vacuous**. Pc-Q is the closest analogue of C1-B: the same flow-scaled core with kNN regionalisation, and an applicable baseline of the first-in-class route. This **favours C1**.

**What is needed.** K2 has not been computed. **A lead ruling is needed before K2 runs**, made without seeing any K2 number. The options include:
- accepting the frozen Pc-Q as it is, and stating that it is degenerate at low-flow sites;
- or a deviation that stabilises it identically for every fold, such as the same θ floor or scale cap for all flow-scaled models.

The two scripts verified here are not at fault. They certify provenance, not the validity of predictions.
