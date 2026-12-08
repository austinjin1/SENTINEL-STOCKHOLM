# M6 SENTINEL-Hydro, round 3: lead stamp and rulings on deviations entry 03 (2026-12-08)

**What is stamped.** `docs/preregistration/hydromet_round3_deviations_03.md` (sha256 `4623a73251c0f20f…`), entries D24–D27. The lead read it in full on 2026-12-08.

## Rulings

**D3-1. D24 is accepted** (G1c, G2c and G1c-Ta).
- **Candidates.** The 9 candidates per target and variant match lead ruling (a).
- **Selection.** It runs on pooled LORO-dev rows. That is development only, and it favours the comparator.
- **Threads.** The v4 LightGBM jobs run at 4 threads under the CPU rule. The "Recipe" line's "6 threads" describes round 2.
  - LightGBM's floating-point sums can change with the thread count. That is not a recipe change, and it is accepted.
  - Every GBM row records its thread count.

**D3-2. D25 is accepted** (Pc-Q), with the budget accounting of ruling (c).

**D3-3. D26 is accepted.**
- The runners stop or report as set by ruling (c).
- Jobs that started under v3 keep v3's stops.
- Every row carries the code-pin entry it verified.

**D3-4. D27: the registrations of v4 (`2e58e7d02ebc`) and v5 (`e66736aaf84b`) are accepted.**
- **Status of the fixes.** The fixes they list are recorded as the workstream's claim until the independent focused re-check confirms them on the code (round-3 lesson: a stamp records intent, not verification).
- **Rows until then.** C1-B rows stay `pre_review = true` until the re-check passes, and they are superseded if it fails.
- **Noted:** the R-A record (row `7cda7aefae20`, sha256 `19587a55…`).

**D3-5. Two additions to R-A and R-B, binding before any C1-B row counts (R-A) and before the freeze (R-B).**

(a) **R-A must not pass vacuously.** The equivalence record must show both of these:
- batch 2's inputs differ from batch 1's;
- the eager step's outputs on batch 2 differ from its outputs on batch 1.

Otherwise, agreement on batch 2 does not show that the graph's static inputs were refreshed. If the registered record does not carry this, it is re-run under a new code-pin entry, and gates.py requires the new record.

(b) **R-B must prove its own hook is live in the audited process.** The I/O audit refuses unless all three hold:
- **The pinned hook is the one that loaded.** `sitecustomize.__file__` is the pinned hook file, and its audit hook is registered. A run under `-I` or `-E`, which would skip `PYTHONPATH`, therefore refuses.
- **A Python-level canary is seen.** A canary file opened through Python appears in the hook log.
- **A C++-level canary is seen.** A canary parquet read through pyarrow's C++ reader appears in the strace log.

**A residual gap is recorded.** strace 5.5 cannot trace `openat2`. The C++ canary shows that the readers the fit path uses are traced.
