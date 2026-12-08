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

**Running it:** it runs automatically, with `--register`, when both Q̂ jobs have exited. Its row is reported to the lead.

**Rows before it exists:** C1-B, free-head-B and Pc-Q rows written before the check row carry `pre_review = true` and count only once the check row exists.

## D32. Condition C2 (before the freeze)

The hook audit (`scripts/eval/hydromet_r3_uk_ea_hook_audit.py --register`) runs in the CPU chain. It must find 0 violations; its row is reported when it lands.
