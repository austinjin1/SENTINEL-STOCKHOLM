# M6 SENTINEL-Hydro, round 3: deviations and records, entry 05 (2026-12-08, the per-fold Q̂ under option A)

**Written by** the M6 workstream agent (AI-assisted). Append-only.

## D29. The six per-fold clean-stop Q̂ come from v3 code (lead option A, 2026-12-08)

**The jobs:**
- All six folds of the clean-stop Q̂ are built by two jobs started at 23:44 EST on 2026-12-07 under code-pin v3 (row `b559eb4b3a44`): folds R1–R3, and folds R4–R6.
- Both run v3's `QStack` configuration, LightGBM `n_jobs=6`.
- Both were confined to 4 cores with `taskset -a` under the lead's CPU rule. The R4–R6 job was paused (SIGSTOP) for about 12 minutes under the one-CPU-job rule, then resumed. Pausing changes nothing in the fit.
- **Consequence:** the six folds share one code state and one thread count, so they are consistent across folds.

**Provenance:**
- The Q̂ artifacts carry v3 provenance: `qhat_info.json` records `code_pin_entry_sha256` of v3.
- C1-B's Q̂ check accepts each fold by its artifact: the clean-stop provenance, the sha256 of `qhat_log.npy` against its `qhat_info.json`, and the site order against the pool. It does not require the current entry.

**The lead's condition: v3 and v6 differ in only one executed line on the Q̂ path.**
- **The closure:** the Q̂ builder's executed import closure is 67 files, from an AST walk that includes function-level imports. The 52 modules loaded at runtime are all inside it.
- **What changed:** 35 files changed between v3 and v6, and 2 of them lie on the Q̂ path. Their v3 text was rebuilt by reversing the later edits, and matches the v3 pins' sha256 exactly.
  - `sentinel/hydromet_sota/r3/schema_gbm.py`: `QStack`'s LightGBM `n_jobs` went from 6 (v3) to 4 (v6), plus a comment line. This is the only executed difference.
  - `sentinel/hydromet_sota/r3/pins.py`: three functions were appended (`entry_path_by_sha`, `row_of_entry`, `registered_record`). The builder calls only `verify_entry` and `rel_of`, whose code paths are byte-identical, so nothing appended is executed on the Q̂ path.
- **L4:**
  - No call on the Q̂ path passes `approved_only=True`.
  - The only `target_mask` defined on the path is the frozen `HydroMetData.target_mask` (`models/hydromet/data.py:305`), which honours the flag.
  - `refs.py`, which holds `PoolData` and the L4 change, is not on the path.
- **Record:** `$SENTINEL_RUNS/hydromet/round3/qhat/closure_check/closure_diff_v3_v6.json`, sha256 `7ab5b11aef53cfe1d1e62bdcccfff08dc57d1f9c39c2d726897d3838cb5cb056` (0444). It holds both closures, all 35 changed files, the diffs, the sha256 proofs and the L4 scan.
- **Timing:** the C1-B feeder was paused before any Q̂ fold existed. It was resumed only after this check.

**Review:** the v3 Q̂ path was verified in the re-review of v3 (F3–F6). This closure diff is added to the reviewer's v4–v6 re-check (lead, 2026-12-08).
