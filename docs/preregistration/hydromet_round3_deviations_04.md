# M6 SENTINEL-Hydro, round 3: deviations and records, entry 04 (2026-12-08, code-pin v6)

**Written by** the M6 workstream agent (AI-assisted). Append-only.

**Context:**
- Entry 03 is stamped with the lead's rulings D3-1 to D3-5 (`hydromet_round3_deviations_03_lead_rulings.md`, row `c6a70e001620`).
- This entry records code-pin v6, which carries those rulings.
- After v6 no pinned file is edited (lead instruction, 2026-12-08).

## D28. Code-pin v6 (row `52df55ada722`, sha256 `0d370046…`, 148 files; supersedes v5 `e66736aaf84b`)

**D3-5 (a), R-A must not pass vacuously.**
- `scripts/eval/hydromet_r3_fast_equivalence.py` now records, beside the graphed-versus-eager comparison on both batches:
  - the input differences between batch 1 and batch 2 (air temperature, θ, day-of-year);
  - the eager step's output and loss differences between them.
- The record passes only if every eager output (Tw, daily max, 7-DADMax, amplitude) differs between the two batches.
- `r3/gates.py` refuses a C1-B fit unless the registered record carries both "differ" fields as true. Tests cover each refusal.

**The re-run under v6** (GPU 7; registry row `09daf10e181e`, record sha256 `00aec12c…`):
- **Batch 2's inputs differ** from batch 1's.
- **The eager outputs differ:** maximum absolute differences of 69.8 (Tw), 70.9 (daily max), 66.7 (7-DADMax) and 7.9 (amplitude). The eager loss is 1.688 on batch 1 and 1.505 on batch 2.
- **The graphed step equals the eager step exactly on both batches:** loss, outputs and every gradient, worst relative difference 0.
- The parameters were identical after the Adam step.
- `gates.assert_k1_pass("c1", "B")` passes its full verification path with this record. The earlier record (`7cda7aefae20`) lacks the D3-5 (a) fields, and the gate now refuses it.

**D3-5 (b), R-B must prove its hook is live.** `scripts/eval/hydromet_r3_uk_ea_hook_audit.py` refuses unless all three hold:
- the probe's `sitecustomize` is the pinned hook file and its audit hook is registered (`_HOOK_INSTALLED`), so a run under `-I` or `-E` refuses;
- a Python canary file appears in the hook log;
- a parquet canary read through pyarrow's C++ reader appears in the syscall trace.

`tests/test_hydromet_r3_iohook.py` proves each refusal, including real `-I` and `-E` child processes. The residual gap stands as ruled: strace 5.5 cannot trace `openat2`.

**D3-1, thread counts.** Every GBM row records its LightGBM thread count:
- the candidate records and the job configuration;
- the selection (`lgbm_threads`, required to be a single value across candidates);
- the K2 rows of G1c, G2c and G1c-Ta.

**Also pinned:** the stamped records (deviations 03 and its rulings, the v3 re-review) and the running launchers (`c1b_feeder.sh`, `c1b_worker_loop.sh`, `post_waiters.sh`).

**Order of work:**
- v6 was registered at a safe point. The last R-TDc queue line was held and the C1-B feeder paused, until every v5 job in flight had passed its post-GPU pin check.
- They were released after registration, so no queued job verified a superseded entry.
