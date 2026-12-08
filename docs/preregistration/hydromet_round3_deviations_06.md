# M6 SENTINEL-Hydro, round 3: deviations and records, entry 06 (2026-12-08)

**Written by** the M6 workstream agent (AI-assisted). Append-only.

**Context:**
- Code-pin v6 is stamped on the PASS of the static re-check of v4–v6 (`docs/preregistration/reviews/hydromet_r3_codepin_v6_recheck_20261208.md`, lead row `cd4a2c6b23c2`), with two procedural conditions: C1 and C2.
- Entry 05 (D29) is stamped (row `0d0448b342d7`).

## D30. Erratum to D29

D29 gave the Q̂ jobs' start as 23:44 EST and the pause as "about 12 minutes". The records give:

- **Start:** 2026-12-07 **23:47:07** (R1–R3 job, PID 641776) and **23:47:08** (R4–R6 job, PID 641788), from `ps -o lstart`. The launch log line is 23:47:14 EST.
- **Pause** of the R4–R6 job: SIGSTOP at 23:56:44 EST and resumed at 00:11:24 EST (launch log), that is **14 min 40 s (14.7 min)**.

Nothing else in D29 changes.

## D31. Condition C1: the Q̂ provenance check (before any C1-B, free-head-B or Pc-Q row counts)

**The check:** `scripts/eval/hydromet_r3_qhat_provenance_check.py`. It was written after v6 and is not pinned by it, since no pinned file may change; its own sha256 is recorded in its row.
- It refuses while either Q̂ job runs.
- For each of the six folds it checks:
  - `qhat_info.json` names entry v3 (`cc550107…`, row `b559eb4b3a44`) and the clean stop;
  - `qhat_log.npy` has its recorded sha256, which is listed;
  - the fold was built once: one "done" line across the two builder logs, one Q̂ launch in the launch log, and a DONE marker whose birth time equals its modification time.
- It states that LightGBM `n_jobs = 6` comes from v3's code, as the reviewer verified (closure record sha256 `7ab5b11a…`); the artifacts do not record it.

**Result:** registry row **`01ab280d2773`**, value 6 of 6 folds, `all_ok` true.
- Record: `$SENTINEL_RUNS/hydromet/round3/qhat/provenance_check.json`, sha256 `76da725e75725ac444979074fd7e801c926376aee30c6c1c218f2b5a0a130683`.
- Check script sha256: `bae2af73433105f97418e865a7283253b7586d447895fbf22da0f2184aea6084`.
- `qhat_log.npy` sha256 per fold:
  - R1_northeast: `a93e661888d850d915416d9fbfc27781735fad4bf6b770b0bc9b94429b5c3b75`
  - R2_southeast: `ac6086edadae386013fc7370cecb5318e4088853b6aaf90e9191a08642e12dfe`
  - R3_midwest_greatlakes: `2b06085594c38c7d3157123906e1495d25028a7a39faee08d61332fb97b1c57c`
  - R4_plains_texas: `17d915d7e6fcaa85c349664e75a3139de7970876b808c3c9b49c325c0eca47d3`
  - R5_southwest_basin: `c7086ad634736d5d321b57d9e5e593a2a1b2d328297d4f9c6b5f221239f224aa`
  - R6_pacific: `d02c46161a71b317ff8d0857df8e5faadf59937de7a7db57a7a5ed594cf2edf4`
- **Built once:** every fold has exactly one "done" line in the builder logs, and the launch log records one Q̂ launch (1). The DONE-marker birth-time check returned null for every fold, because this filesystem does not record birth times (`stat %W` = 0). So "built once" rests on the builder logs, the single launch, and the builder's own rule of skipping a fold whose DONE marker exists.
- **`n_jobs`:** LightGBM `n_jobs = 6` comes from v3's code, as the reviewer verified; the artifacts do not record it.

**Rows before it exists:** C1-B, free-head-B and Pc-Q rows written before the check row carry `pre_review = true` and count only once the check row exists.

## D32. Condition C2 (before the freeze)

The hook audit (`scripts/eval/hydromet_r3_uk_ea_hook_audit.py --register`) runs in the CPU chain. It must find 0 violations; its row is reported when it lands.

## D33. K4 report: the shared "Pc" line passed twice its declared budget, and the lead's ruling

**The report** (ruling (c): comparators report, they are not stopped). Pc finished all six folds. Card-hold minutes, from each fold's `progress.json`:

| Fold | Card-hold minutes | Row | Entry |
|---|---|---|---|
| R1 | 29.4 (includes v2's in-GPU pool load) | `92d5105f4e9f` | v2 |
| R2 | 20.2 | `8fdc74b928b6` | v3 |
| R3 | 23.5 | `5907e984d206` | v3 |
| R4 | 21.4 | `4f75a3aecc4d` | v3 |
| R5 | 21.9 | `5b652530d660` | v3 |
| R6 | 21.1 | `4fec8ca829f5` | v3 |
| **Total** | **137.6 min = 2.29 GPU-h** | | |

- The line is declared at 1 GPU-h, with the report at 2.
- All six rows carry `pre_review = true`.
- The v3 runner's automatic stop (2 GPU-h, checked at fold start) did not trigger: the total before R6 started was 116.4 min.
- **Projection:** Pc-Q is about 21 min per fold, roughly 2.1 GPU-h, so the shared line ends near **4.4 GPU-h**.

**Lead ruling, 2026-12-08** (option (i), quoted): *"Pc-Q runs as is, for about 4.4 GPU-h on the shared Pc line. It is a mandatory K2 comparator, and a mandatory comparator runs in full. The cost is small against our capacity."*

Pc-Q is queued automatically once all six Q̂ exist. Its runner writes the K4 report line and continues.
