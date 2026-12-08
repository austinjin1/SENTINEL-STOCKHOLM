# SENTINEL-Orbit v1 headline look (`M2/test`, `M2U/test`): independent re-review of the E1/E2 candidate

**Reviewer:** independent reviewer (AI-assisted), commissioned by the lead under lead rulings round 3 part 2, E2.
**Date:** 2026-12-07, 22:38–23:25 EST.
**Candidate under review:** `docs/preregistration/orbit_freeze_candidate.json`
- sha256 `23d9d5c4199b9bd171f81c4d79575e34cad1793724001bf39f2af54acd82b373`
- created 2026-12-07T22:34:07
- scoring code `8d253294989f72848729de9e8604abb23c0dfffa7ab74a9e084be41c28ca9cf9`, 58 frozen files

**Mode:** read-only. Nothing was edited except this file. No registry row was written and nothing was fitted. No test-block label value was read. All execution used `python -B` with `CUDA_VISIBLE_DEVICES=""`. The probes ran on development rows (dev_v5 val cell and the sealed 2026-11-14 dry-run predictions) and on synthetic tables. Each probe ran under an audit hook that refused any write outside the reviewer's scratchpad.

---

## 0. Verdict

### **FAIL** for candidate `23d9d5c4…`. Do not freeze it.

There is one blocking defect, B-1, and it is in the frozen scorer itself. Under a data condition that is plausible for the `testB_2026` cell, `register()` refuses the whole registration of `M2/test`. The refusal comes *after* the headline numbers have been printed and written to CSV. Crash recovery (`--rescore-from-saved`) runs the same frozen code and refuses again. The look could then be registered only by changing frozen code after its results had been seen. A single irreversible look cannot carry that risk.

The rest of the candidate passes:
- **E1:** mostly correct (§3.1).
- **E2:** correct and independently confirmed (§3.2).
- **The regeneration:** exactly as claimed (§3.3).
- **The binding row and the dry-run index row:** both correct (§3.3).
- **Leakage and fairness:** no leak found (§3.5).

The fix list is short (§4). The next candidate's re-review can be **focused**: the diff of the scoring code, the new tests, and the items in §4. It does not need a full re-review.

### Summary of findings

| ID | Severity | Item |
|---|---|---|
| **B-1** | **Blocking** | An undefined event-pair metric (NaN) makes `register()` refuse the entire look, after the results have been shown. Rescoring cannot recover. |
| F-2 | Medium (fix in the regeneration) | Label-floor skips of a target, stratum or event code are silent. They are not listed in `n_skipped_cells`. The descriptive E3 rows have **no floor**: with zero labelled rows they register `E3a_*_n_pos = 0.0` (n = 0) and declare nothing. That is a 0.0 row for a cell with no data, reproduced synthetically. |
| F-3 | Medium (governance, no code) | The E1 correction exists in no ruling file. Binding row `429b4e1606db` cites part 2, whose E1 text prescribes NaN rows. |
| F-4 | Medium (fix in the regeneration) | Three refusals can only fire after the claim, so each would burn the look. Nothing checks for them before the claim (side-table mtime fingerprint, artefact unpickling, hydrolakes manifest). |
| F-5 | Medium | The lake-assignment cache, which decides the role of every test row, is unpinned (0664). So is the manifest that names it. |
| F-6 | Medium | The third-party part of the runtime import closure (torch, sklearn, lightgbm, …) is unpinned, and the conda env is shared. |
| F-7 | Low–Medium | The BaseException window: lines 644–652 run after the claim but outside the `try`. SIGTERM before line 652, and SIGHUP at any time, are not recorded as aborts. |
| F-8 | Low–Medium | Registration writes one row at a time over about 90 s. An interrupt leaves the look half-registered, and rescoring then refuses permanently. |
| F-18 | Medium (fix in the regeneration) | `--n-boot` from the command line is honoured on the real look. It is not pinned by the freeze or recorded in the rows, while every `ci_method` hard-codes "B=2000". |
| F-9 … F-14 | Low | Rescore lock, pid reuse, 0664 artefacts, stale bytecode, new files under the v1 globs, and an empty-`res` crash. |
| F-15 … F-17 | Info | Power flag not registered; `n_skipped_cells` counts records, not cells; climatology's own BSS = 0.0. |
| P-1 | Pending, Medium | Plan §3.6 step 6 (keys-only count of cross-role pseudo-replicates for the v1 headline cells) has not been done. |
| **wqp_v2** | **PASS WITH FIXES** | See §5. W-1 and W-2 must be fixed before any consumer opts in. |

Orbit tests: **336 passed, 0 failed** (§3.6). The passing suite does not cover B-1.

---

## 1. What was checked, and how

| Check | Method | Result |
|---|---|---|
| Candidate sha | `sha256sum` | `23d9d5c4…b373` ✓ |
| Archived candidate | `sentinel_runs/orbit/round3/orbit_freeze_candidate_5a900f3efcde.json` | sha `5a900f3e…a6d8` ✓ |
| 58 frozen files | Own re-implementation of the hash over the candidate's list; `guard.frozen_files()` compared with the list | `8d253294…` ✓; lists identical ✓ |
| Old-to-new code delta | Recomputed the old hash `dd239bde…` from `git show HEAD:` of `orbit_test.py` and `guard.py` plus the current 43 other files | Exact match. **No other frozen file changed between the candidates.** |
| Data pins (10) | Own re-implementation over 16.2 GB | All 10 match: file count, bytes and content sha ✓ |
| Weights (16) | Own sha256 of every artefact | All 16 match ✓; all are mode 0664 (F-11) |
| Import closure | (a) the workstream's tool, `--runtime --artifacts`; (b) the reviewer's audit-hook probe in a fresh interpreter | See §3.2 |
| E1 on real (development) predictions | `score_sealed` + `register(log_result=collector)` on the sealed 11-14 dry run | See §3.1 |
| B-1 | Synthetic sealed cells: a zero-positive tier, and a single resampling unit | Both refused (§2) |
| Leakage | Code read of every prediction path; normalisation statistics recomputed from the fit cell; pixel parity between look time and the training cache | See §3.5 |
| M2U path | Track-U artefacts through `predict_cells` → `score_sealed` → `register` (collector) on 300 dev rows | Runs; every comparator key is present |
| Lake cache | All 50,308 cached point assignments recomputed from the pinned HydroLAKES | 50,307 identical; 1 boundary case (§2, F-5) |
| Chip shards | Full CRC read of all 317 shards (307,748 members) | None corrupt |
| Tests | `pytest -q -p no:cacheprovider tests/test_orbit*.py`; `tests/test_wqp_v2.py` | §3.6 |

---

## 2. Findings

### B-1 — Blocking. A NaN event-pair metric refuses the whole registration, after the results are displayed

**Where.**
- `scripts/eval/orbit_test.py:401-406`: `EV.compare_routes` results go into `evpairs` unchecked.
- `scripts/eval/orbit_test.py:547-554`: `register()` adds every event-pair row with `value=float(delta)` and `ci_low/ci_high=float(...)`. It applies **no finiteness filter**, unlike every other block of rows.
- `scripts/eval/orbit_test.py:555-560`: `_registrable` flags those rows, and the whole planned set is refused with `ValueError`.
- `scripts/eval/orbit_test.py:662-669`: before that, the CSVs are written and `res` / `pr` / E4a rows are **printed**.
- `scripts/eval/orbit_test.py:684`: then `register()` is called.

**Mechanism.**
- `M.auprc` returns NaN when a cell has no positive (`sentinel/eval/metrics.py:230`).
- `bootstrap.paired_bootstrap` then returns diff, CI and p all NaN (`sentinel/eval/bootstrap.py:73-75`).
- `events.compare_routes` returns NaN CIs when a cell has fewer than 2 resampling units (`sentinel/eval/events.py:658-661`).
- `_score_events` (`orbit_test.py:374`) only requires ≥ 20 labelled rows. It never checks for positives or units.

**Reproduced (synthetic tables only).** Script: scratchpad `rr/synth_events.py`. Each case is a sealed `testB_2026` cell with 22 chl-a rows, 11 water bodies and 8 blocks, and the event track marked `run`.
1. **Every value below 50 µg/L.** `register: 12 of 465 rows cannot be written, so nothing was registered; the first is SENTINEL/E4a_t50_delta_auprc_derived_vs_direct … value nan`.
2. **All rows in one water body and block.** `register: 72 of 505 rows cannot be written … E4a_delta_brier_derived_vs_direct … ci_low is not finite`.

In both cases **0 rows were written**.

**Why this is plausible at the real look.**
- **Size of the cell.** The counts-only `protected_cell_counts` from the dev_v5 build (`sentinel_runs/orbit/cache/dev_v5/info.json`) give `testxtest_b_lake` chl-a **22 rows, 11 water bodies, 8 blocks**.
- **The date filter removes none of them.** The 2026 matchup set was built with `--start 2026-01-01 --end 2026-09-30`; its manifest `s2_wqp_matchups_2026.json` gives `date_range` 2026-01-01..2026-09-30. That is the same window as the ≤ 2026-09-30 filter.
- **So the event track will score `testB_2026`.** 22 rows clears the 20-row floor at `orbit_test.py:374`.
- **Expected positives.** Protocol §11.1 projects the val-cell exceedance at ≥ 50 µg/L at ≈ 43/669 ≈ 6.4 %. P(no `E4a_t50` positive in 22 independent rows) ≈ 0.936²² ≈ 0.23.
- **Why the real risk is higher.** It rises with lake clustering (11 water bodies) and with winter months in Jan–Sep.
- **Which cells are safe.** The headline and pooled cells hold positives (protocol §11.1 projects ~43 rows ≥ 50 µg/L).
- **What one failure costs.** A single undefined tier in one secondary cell is enough to lose the **headline H1 registration** as well.

**Consequence.**
1. The look is sealed and its results are displayed.
2. No row is registered and no `SCORED.json` is written.
3. `--rescore-from-saved` (lines 638-639 → 660 → 684) re-runs the same frozen code and refuses again.
4. Registering then needs a scoring-code change, a new candidate and a new FREEZE **after the numbers were seen**. That is precisely the forking path the single-look design exists to prevent.

**Fix (scoring code, so the candidate is regenerated):**
1. A non-finite event-pair `diff`, `ci_low` or `ci_high` gets **no metric row**. It is listed in the single `n_skipped_cells` row, for example as kind `event_comparison_undefined`, with its reason: no positive, no negative, or fewer than 2 resampling units. This is the E1 treatment.
2. Apply the same rule to any row whose value is finite but whose CI is not. `register()` should only ever refuse on a genuine programming error, never on a data condition.
3. Build and validate the complete planned set **before** writing `scores/*.csv` or printing anything. If validation fails, nothing has been shown.
4. Tests through `score_sealed` with an event artefact, for these cells:
   - a zero-positive tier;
   - an all-positive tier;
   - a single water body;
   - a single role block.

   Each must register a full set with the declared skips listed.

### F-2 — Medium. Label-floor skips are silent: no row and no entry in `n_skipped_cells`

**Where.**
- `scripts/eval/orbit_test.py:263`: a target with fewer than 20 labelled rows in a cell.
- `scripts/eval/orbit_test.py:283`: a stratum with fewer than 20 labelled rows, for example `trackE_chla_ge50`, `smalllake_lt1km2`, or `unit=*` in `testB_2026`.
- `scripts/eval/orbit_test.py:374`: an event code with fewer than 20 labelled rows.

**Problem.**
- Each of these `continue`s without a record.
- Only the `ScoreFloorError` path is declared (lines 288-292).
- The `SKIP_METRIC` docstring (lines 427-428) claims every below-floor stratum is declared, "never silent".
- E1 (as corrected) says the one row "lists the skipped cells and their reasons". R-06 says "never silence".
- A reader of the irreversible record cannot tell a pre-registered absence from a forgotten one.
- Example: `testB_2026` TSS (≤ 9 rows) disappears without trace.

**The E3 case is worse.** The descriptive E3 block (`orbit_test.py:407-418`) has **no floor at all**.
- With **zero** labelled TSS or turbidity rows in a cell, `register()` writes `E3a_tss_n_pos = 0.0` and `E3a_turb_n_pos = 0.0` with `n = 0`, and `n_skipped_cells = 0`.
- I reproduced this on a synthetic cell (scratchpad `rr/synth_e3.py`): `[('E3a_tss_n_pos', 0.0, 0, …), ('E3a_turb_n_pos', 0.0, 0, …)]`.
- That is a 0.0 row for a computation that had no data, and nothing declares it. It is exactly what E1 forbids. A consumer reads it as "no sediment-plume event observed".
- With 1–19 rows, E3 registers AUPRC, AUROC and Brier below the project's own 20-row reporting floor (`evaluate.py:48-52`).
- At the real look, n = 0 is unlikely (`testB_2026` TSS ≤ 9 rows, turbidity ≤ 48), but n < 20 is likely for `testB_2026` TSS.

**Fix.**
- Add records of kinds `target_below_label_floor`, `stratum_below_label_floor` and `event_below_label_floor`, carrying `n_labelled`.
- Apply the same floor to E3. At the very least, n = 0 must become a declared skip with no row.
- Do it in the same regeneration as B-1.

### F-3 — Medium (governance; no code). The E1 correction is in no ruling file

**What the record says.**
- `LEAD_RULINGS_ROUND3_20261207_part2.md` E1 (sha `33054bba…`, 0444) prescribes "`value = NaN`, with an explicit `skipped: true` field".
- The code implements the correction instead: no row, and one `n_skipped_cells` row. That is the right design, because `log_result` refuses NaN (`sentinel/core/registry.py:118-119`).
- No file records the correction. Two files are silent on it:
  - part 3;
  - the orbit round-3 lead rulings (`orbit_round3_lead_rulings.md`, sha `9e177906…`, stamped 22:38).

**Where it is cited.**
- Binding row `429b4e1606db` cites part 2 by sha, and describes E1 as "no metric row …; one `n_skipped_cells` row".
- `M2_results_backlog.md` B-6 does the same.

**Why it matters.**
- This is the R-01 defect class: a row citing an authority that does not contain the ruling.
- The correction also silently supersedes protocol §9b item 8, "recorded as `event_track_run = 0`".
- It also changes R-06's `cell empty` row into a list entry.

**Fix.**
1. The lead writes the correction into a dated 0444 ruling file. It must name the §9b-8 and R-06 supersessions.
2. Do this before the FREEZE.
3. The next binding row cites it with its sha.

### F-4 — Medium. Post-claim refusals with no pre-claim check (a failure burns the look)

**The rule.** Rule 7 and protocol §9b-8 require every artefact and dependency to be verified **before** the claim. Three failure points are reached only after `TL.claim` (`orbit_test.py:641`). An exception there becomes `mark_aborted`, and the look is spent.

**(a) The wqp_surface side table's input fingerprint.**
- `sentinel/models/orbit/wqp_surface.py:295-299` (`load_side`, called from `apply`, line 327) compares `(size, mtime_ns)` of the 18 `wqp_discrete` input files.
- `verify_data_pins` checks **content**, not mtime.
- A `touch`, `cp` without `-p`, restore or rsync of identical bytes therefore passes the pins. It then fails inside `build_table`, after the claim.
- **Today the fingerprint matches.** I checked the 18 files against the meta file without loading the table.

**(b) Unpickling.**
- `fitted_baselines.pkl` is only hash-checked before the claim and unpickled after it (`orbit_test.py:137`).
- The five checkpoints are `torch.load`-ed only after the claim (`sentinel/events/orbit.py:93`).
- An environment change (F-6) that breaks unpickling burns the look.

**(c) The hydrolakes manifest.**
- `sentinel_data/manifests/hydrolakes.json` is first read after the claim (`sentinel/models/orbit/split.py:122`, via `build_table` → `SP.assign`).
- If it is missing or edited, an exception follows after the claim.

**(d) Chip shards. Checked: no problem today.**
- Shards that hold only protected chips have never been decoded by any pipeline, because the dev build drops protected rows before pixel extraction.
- I CRC-read all 317 shards of both stores (307,748 members). None is corrupt.

**Fix (fold into the regeneration).** Before `TL.claim`, run each of these and refuse on any failure:
1. the fingerprint check;
2. unpickling of `fitted_baselines`, main and track U;
3. `torch.load` of every checkpoint;
4. a one-row development prediction through `predict_cells`;
5. a read of the hydrolakes manifest.

**Also:** the lead chmods the 18 inputs, the side table and its meta 0444 at FREEZE.

### F-5 — Medium. The lake-assignment cache is an unpinned input that decides role, in-lake status and water body for every test row

**Where.**
- `sentinel/models/orbit/split.py:150` reads `sentinel_runs/orbit/cache/lake_assign_v3_a6f462455a18.parquet`:
  - sha256 `2f5b314435220f20c6d1aa37599b0aea31a77dd2885c9524d4971af4d8a4ffce`;
  - 50,308 keys;
  - mode 0664;
  - last written 2026-11-11 23:33, after the dev_v5 build.
- `split.py:166` rewrites it whenever any process assigns a new point.
- Its filename comes from the unpinned `manifests/hydrolakes.json` (line 122).

**Coverage.**
- It is in neither `DATA_PIN_SPECS` (`testlook.py:44-62`) nor the dev manifest (which lists only the 3 dev-cache files).
- `load_dev` cross-checks the cache only for **non-protected** rows.
- No check reaches the test rows' entries.

**Current state is correct.** I recomputed all 50,308 entries from the pinned HydroLAKES (scratchpad `rr/lakecache_check.py`):
- 50,307 are identical.
- 1 differs: `35.60167_-95.18167`. Recomputed from the 5-decimal key it lies 499.64 m from the lake, against a 500 m cap. This is a rounding boundary, not corruption.
- 0 mismatches in `near_*` fields or pour points.

**Fix.** Choose one:
- pin the cache and the manifest (support a `RUNS:` prefix in `_pin_root`);
- or have the look call `assign_lakes(use_cache=False)`.

At minimum, the lead chmods the cache 0444 and records its sha in the FREEZE record, with a pre-claim check.

### F-6 — Medium. The third-party part of the runtime closure is unpinned

**The gap.**
- The repository part of `sys.modules` is fully hashed (§3.2).
- The look also executes torch, numpy, pandas, scikit-learn, lightgbm, cloudpickle, scipy, pyarrow, geopandas, shapely and h5py.
- This affects scalers, logistic heads, LightGBM boosters, unpickling and numerics.
- None of these is pinned by version or by file hash.

**Why it matters now.**
- The `sentinel2` env is shared by every workstream. It was last changed on 2026-11-08, before the artefacts were made, so it is consistent today.
- Round 3 brings new installs, for example TabPFN for M5.
- E2 says "every module imported at look time". The workstream implemented the repository files only.

**Fix.**
- Record in the candidate the `importlib.metadata` versions of every distribution with a module in the look's `sys.modules` (or a hash of those modules' files), and verify them before the claim.
- At minimum: the lead records `pip freeze`'s sha at FREEZE, the env is frozen until both looks are sealed, and the sha is re-checked before the claim.

### F-7 — Low–Medium. The BaseException window around the claim

**Where.**
- The claim is at `orbit_test.py:641`. The `try` opens at line 653.
- In between, after the claim:
  - line 644 unpickles the events artefact a second time;
  - line 645 reads the conformal JSON;
  - lines 647-652 install the SIGTERM handler.

**Problem.**
- An exception, a `KeyboardInterrupt`, or SIGTERM in that window (default action) leaves a claim with no `ABORTED.json` and no `look_aborted` row.
- SIGHUP is never handled, for example a lost SSH terminal.

**Fix.**
- Install SIGTERM, SIGHUP and SIGINT handlers before the claim.
- Open the `try` immediately after `TL.claim`.
- Run the look under `nohup` or `setsid`.

### F-8 — Low–Medium. Half-registration on interrupt

**Where.**
- `register()` writes `planned` one row at a time (`orbit_test.py:561-562`).
- Each `log_result` runs 3 `git` subprocesses and hashes the whole package (`sentinel/core/registry.py:50-70`). The 11-14 dry run took about 90 s for 1,639 rows.
- The SIGTERM handler is still live during the loop and raises `SystemExit`.

**Problem.** A partial set makes `require_no_scores` refuse every rescore. The look then stays half-registered permanently.

**Fix.** Choose one:
- write the whole set as **one** locked append;
- or mask SIGINT, SIGTERM and SIGHUP during the loop with `signal.pthread_sigmask`.

Masking is the option that needs no change to the shared `registry.py`, which is 0444 under the lead's O8 shared-code freeze.

### F-18 — Medium. A scoring parameter of the irreversible look comes from the command line

**Where.**
- `scripts/eval/orbit_test.py:581` defines `--n-boot` (default `E.N_BOOT` = 2000).
- Line 660 passes `a.n_boot` to `score_sealed` on the **test** path too. No check refuses a non-default value.

**Why it matters.**
- The docstring says models, comparators and the blend "come only from the freeze, never from the command line". B is the one scoring input that does not.
- The registered rows hard-code `ci_method = "… (B=2000)"` (lines 511, 522, 531, 543, 552).
- `extra` (line 672) does not record `n_boot`.
- So a dry-run command line reused for the real look, for example with `--n-boot 200`, would permanently register CIs and p-values computed with B = 200 but labelled B = 2000. The same applies to a crash-recovery `--rescore-from-saved`.
- `--gpu` (lines 131-136, 582) similarly changes the inference device without any record of it. This is minor numerically.

**Fix.**
- On the non-dry-run path, refuse `--n-boot` ≠ `E.N_BOOT`, or take B from the freeze.
- Write `n_boot` and the device into `extra`.
- Build `ci_method` from the actual B.

### F-9 to F-14 — Low

- **F-9. Rescoring has no lock.**
  - `require_no_scores` is checked at lines 639 and 675, with minutes of scoring between.
  - Two `--rescore-from-saved` processes, or one alongside a still-running original, can both register.
  - The numbers would be identical but duplicated.
  - Fix: an O_EXCL `SCORING.lock`.
- **F-10. pid reuse.**
  - A claim that was never sealed or aborted (for example after SIGKILL) stays open for any later process with the same pid on the same host (`testlook.py:211`).
  - Fix: add the process start time from `/proc/self/stat` to the claim record.
- **F-11. Writable artefacts.**
  - All 16 weight artefacts and all pinned data are mode 0664. They are hash-checked before the claim and loaded after it (time-of-check to time-of-use).
  - Of the 58 frozen code files, the 25 shared ones are already 0444 (`SHARED_CODE_FREEZE_M2.md`, ruling O8). The 33 orbit-owned ones are still 0664, which is consistent with the fixes this review requires.
  - Fix: the lead chmods the artefacts, the data and the 33 files 0444 at FREEZE.
- **F-12. Stale bytecode.**
  - There are 334 `.pyc` files under `sentinel/` and `scripts/`.
  - `-B` stops writing them, not reading them. A `.pyc` whose header matches a source's mtime and size would run unhashed bytecode.
  - Fix: run the look with `PYTHONPYCACHEPREFIX=$(mktemp -d)`.
- **F-13. New files under the v1 globs.**
  - Any new file matching a v1 glob, such as a round-3 `scripts/train/orbit_*.py`, moves the code hash. I verified this by mutation.
  - The look then refuses. That fails closed, but it blocks the look and the message does not name the file.
  - Fix: a runbook rule that no new file goes under the v1 globs until both looks are sealed, plus a pre-claim diff of `guard.frozen_files()` against the FREEZE list.
- **F-14. Crash on an empty `res`.**
  - `main()` crashes at line 666 (`res[res.stratum == ...]` on a column-less frame) if every stratum is skipped. That happens after sealing and before registration.
  - Implausible for `M2/test`. Fix it together with B-1.

### F-15 to F-17 — Info

- **F-15. Power flag not registered.**
  - `power_flag` and `n_groups_pos` of event rows are never registered.
  - Event metrics for the underpowered `testB_2026` would appear without their flag (protocol §12.4 makes them descriptive).
  - Suggestion: add both to `extra`.
- **F-16. `n_skipped_cells` counts records.**
  - It counts skip **records** (cells, strata, models, comparisons, event tracks). An empty cell yields two records: `cell_empty` and `event_track_not_run`.
  - The name is fixed by E1, and the row's notes explain the count.
- **F-17. Climatology's own BSS.**
  - `E4a*_bss_vs_clim` for the climatology score under `cal` is 0.0 by construction: its skill against itself. There are 6 such rows in the dry-run set.
  - It is a true value, not a skip. It could be dropped.

### P-1 — Pending (Medium, leakage disclosure)

- Plan §3.6 step 6 has not been done: the keys-only count of v1 headline / Test-B rows that have a fit or inner row within 100 m on the same date (WQP↔WQP cross-role pseudo-replicates, plan §3.3c).
- `data.dedupe` never merges WQP↔WQP pairs.
- The buffer rule limits such pairs but does not exclude them (11 were found among dev rows).
- Required: complete the count and stamp the declared sensitivity before the claim. That sensitivity is computable from the sealed `row_id`s.

---

## 3. Check-by-check results

### 3.1 E1 and R-07 / R-08 / B-02 in the scorer

| Item | Result |
|---|---|
| `MIN_COMMON_ROWS = 20` | ✓ `sentinel/models/orbit/evaluate.py:47`. Enforced by `score_models` (lines 121-125) and before every paired comparison (`orbit_test.py:301`). |
| `ScoreFloorError` | ✓ `evaluate.py:80`. Raised at lines 122-125, caught per stratum at `orbit_test.py:288`. |
| Per-stratum containment | ✓ A thin stratum or comparison is skipped and recorded, and the look continues. Covered by tests. |
| All-or-nothing registration | ✓ Validated before the first write (`orbit_test.py:555-560`). **But** it turns one undefined event metric into total loss (B-1). |
| Skipped cells get no metric row | ✓ For R-06, R-07, R-08 and event-not-run. `SKIP_VALUE`, `mdsa_skipped`, `mdsa_diff_skipped_vs_*`, `cell_empty` and `event_track_run = 0` are all gone (see the git diff). |
| Exactly one `n_skipped_cells` row | ✓ On the sealed 2026-11-14 dry-run predictions (real development data), the E1 code produced **1,640** registrable rows.<br>• They match registered set 3 (1,639 rows) **key for key** (model, metric, split, target).<br>• They match it **value for value**: 0 mismatches. CIs were not compared, because they depend on the bootstrap.<br>• The only addition is one `SENTINEL:skips / n_skipped_cells` row (value 0.0, n = 0, empty list).<br>• There is no other `*skip*` metric, no `cell_empty`, and no `event_track_run` ≠ 1.<br>Script: scratchpad `rr/dry_parity.py`. |
| Nothing writes 0.0 for a skipped cell | ✓ for MdSA, the comparisons and the event track. In the dry-run set the only 0.0 values are true values: the count `n_skipped_cells = 0` and climatology's own BSS (F-17). **✗ one edge case:** an E3 event whose cell has zero labelled rows registers `E3a_*_n_pos = 0.0` with `n = 0` and declares nothing (F-2). |
| A path where a skipped or failed cell reads as a score | Below-floor models never reach `register` (`r.mdsa` NaN means the whole row is skipped). Interval rows of below-floor models are skipped with them. **Paths found:** the E3 zero-label `n_pos = 0.0` row (F-2), silent label-floor omissions (F-2), and the event-pair NaN refusal (B-1). |

### 3.2 E2: the import closure

**Frozen set.** `guard.LOOK_CLOSURE` (`sentinel/models/orbit/guard.py:61-64`) adds 12 files. The frozen set therefore contains:
- `sentinel/data/matchups.py`;
- `sentinel/core/paths.py`;
- `sentinel/core/registry.py`;
- `sentinel/models/sonde/guard.py`;
- `__init__` files, `manifest.py`, `gpu.py` and `sonde_splits.py`;
- plus `scripts/eval/orbit_look_closure.py`, which the glob adds.

All 12 closure files are clean against HEAD:
- 10 were last modified 2026-10-22 or 2026-10-24;
- `sonde/guard.py` on 2026-11-08;
- `gpu.py` on 2026-11-12 03:40, and it is reached only with `--gpu`.

Every one of these is older than the 11-14 dry run.

**The reviewer's own measurement.** A fresh interpreter with an audit hook did the following:
1. Imported `scripts/eval/orbit_test.py`. That gave **27** repository modules.
2. Ran the look's pre-claim checks.
3. Unpickled both events artefacts and both fitted-baseline artefacts.
4. Loaded development data through `PL.load_dev` and `D.load_dev(training=False)`.
5. Ran `D.extract_pixels`, track-U assignment, and `predict_cells` with the candidate's checkpoints.
6. Ran `score_sealed` and `register`, with a collector.

At the end, `sys.modules` held **39** repository files. **Every one is in the frozen set.**

**Comparison with other measurements.**

| Source | Files | Inside the frozen set? |
|---|---|---|
| Workstream tool, `--runtime --artifacts` | 40 (the extra is `gpu.py`) | All |
| Static walk | 41 | All |
| Reviewer's audit-hook probe | 39 | All |
| `NOT_FROZEN` `teacher.py` | Never loaded | n/a |

**Other observations.**
- No repository `.py` outside the frozen set was ever opened.
- The non-`.py` repository files read were:
  - `configs/orbit/satwq.yaml` and `configs/events/orbit.yaml` (frozen);
  - `orbit_split_v3.json` and `orbit_protocol.md` (frozen);
  - `orbit_track_u.json` (sha-checked in `load_freeze`);
  - the candidate (sha-checked);
  - `results/registry.jsonl`;
  - `sentinel.egg-info/entry_points.txt` (package metadata).
- `sentinel` resolves to this repository. The editable install maps to the same path.

**Mutation checks.**
- A 1-byte change to each of the **58/58** frozen files moves the hash.
- A new file under a glob moves the hash.
- An edit to `teacher.py` does not.

**Does the look refuse when a closure file differs?** Yes. `guard.load_freeze` raises on a `scoring_code_sha256` mismatch (`guard.py:123-124`), both before the claim (`orbit_test.py:608`) and again at protected-row access (`guard.py:162`).

**Open part:** third-party modules (F-6).

### 3.3 The regeneration and the binding

**Key-by-key diff, archived `5a900f3e…` against the new candidate.**
- Only `created`, `frozen_files` (+13, −0) and `scoring_code_sha256` differ.
- `data_pins`, `weights_sha256`, `comparators`, `selection`, `track_u`, `event_track`, `looks`, the artefact paths and the split, manifest and data-version keys are byte-identical as JSON.
- Key order is identical.

**Current data and weights.** I recomputed all 10 data pins and all 16 weights: they still match. The reconstruction of the old hash `dd239bde…` (§1) proves that the only code changes are the E1 change in `orbit_test.py` and the E2 change in `guard.py`, plus the 13 added files.

**Binding row `429b4e1606db`.**
- It supersedes `3c3cbefee051`, and nothing supersedes it.
- Selection `cd8afa764afb` is in `orbit_arch_v2/v1_selection`: model `satwq_v5_noaug_ssl3`, val chl-a MdSA 48.5325, not superseded.
- The selection matches the candidate's checkpoints, `satwq_v5_noaug_ssl3_s0…s4`.
- `candidate_sha256` is `23d9d5…` and `scoring_code_sha256` is `8d2532…`. The row was written at 22:35:14 EST, after the candidate (22:34:07).
- It was written from a script file. The script refuses unless the candidate, code and list match, and the selection is current.
- **One defect:** its E1 citation (F-3).

**Dry-run index row `864f3f1bc735`.**
- It names the three sets correctly.
- Set 3's scorer `2e992b89…` is HEAD's `orbit_test.py`, under the code hash `dd239bde…` (the archived candidate).
- It states truthfully that no dry run has run under the E1/E2 code. §3.1 closes that gap for registration only.

### 3.4 Single-look hardening (rule 7)

| Property | Status |
|---|---|
| Sealed registry row | ✓ `predictions_sealed` (`testlook.py:268-274`) |
| Rescore refused after scoring | ✓ `require_no_scores` and `check_sealed` → `SCORED.json`. Gaps: F-8 (a partial set blocks recovery) and F-9 (no lock). |
| Access closed at sealing | ✓ Markers **or** the append-only control rows (`testlook.py:213-216`) |
| Every artefact verified before the claim | Hashes ✓; functional checks ✗ (F-4); lake cache, hydrolakes manifest and environment unpinned (F-5, F-6); time-of-check to time-of-use (F-11) |
| BaseException aborts | ✓ Inside the `try`; window at lines 644-652 plus SIGHUP (F-7) |
| Claim tied to pid/host | ✓ (`testlook.py:173`, `211`). pid reuse noted (F-10). |
| Full import-closure code hash | ✓ for repository code; third-party not covered (F-6) |
| Could the look run twice? | No, short of deliberate tampering. It would need both the registry `look_claimed` row and the O_EXCL marker removed, or a different repository clone **and** a different `SENTINEL_RUNS`. |
| Could the look score partially? | Yes: B-1 (nothing registered), F-8 (half-registered), F-2 (silent omissions). The protocol-sanctioned path is an event-track exception becoming "not run" (§9b-8). |
| Could the look score with drifted code or data? | Repository code: no. Pinned data: no. Possible through the lake cache (F-5), the third-party environment (F-6), stale bytecode (F-12) and a command-line B (F-18). |

### 3.5 Leakage and fairness in the look path

- **Test rows before scoring.**
  - Training refuses protected rows (`guard.check_rows(training=True)`).
  - At look time, protected rows load only inside the open claim.
  - Only cell rows are written to the sealed predictions. Logs hold counts only.
- **Labels in prediction.**
  - No prediction path reads a label column.
  - `PL.make_set` builds `y`, but `predict_mixture` discards it (`sentinel/models/orbit/satwq.py:259-279`).
  - kNN reads coordinates only. GBM, index and MDN read features or bands only. Event heads read the embedding or features.
  - The model is per chip, with attention only within a chip's pixels, so there is no cross-row interaction.
- **Normalisation.**
  - For all 10 checkpoints (5 main, 5 track U), `ck["norm"]` equals statistics recomputed on the **fit cell only**: 21,236 rows for `base` and 15,749 for `track_u`. It does **not** equal statistics over all dev rows.
  - MDN `RobustScaler` and the MinMax y-scaler, the direct-head `StandardScaler`, the spectral-logistic `mu/sd`, Platt calibrators and conformal offsets are all frozen from fit or val, as pre-registered.
  - Nothing is fitted on test.
- **Comparators.**
  - They get the same rows and the same imagery and context as the candidate. The paired rows are the claim-common rows.
  - `mdn_official` is descriptive and never removes a claim row.
  - The SSL asymmetry is disclosed in protocol §11.6.
- **Pipeline parity.** Look-time `D.extract_pixels` reproduces the cached training pixels bit for bit: `refl`, `offsets`, `n_pix` and `n_water_win` on 60 val rows.
- **Track U.** The track-U artefacts run end to end on dev rows. Every comparator key (`#v6`, `#v1`, `#v14`, `#k32`, `#k4`, `mdn_b12[_5k_lin]`) exists in the track-U `fitted`.
- **Open item:** P-1.

### 3.6 Orbit tests

`pytest -q -p no:cacheprovider tests/test_orbit*.py` (19 files, run 22:59–23:22 EST on the reviewed code):

**336 passed, 0 failed, 0 errors** (exit code 0), with 21 warnings: `split.py` NaN-cast warnings and one PytestWarning.
- Pytest printed no summary line, because the repository's `addopts = -q` doubles the flag. The count is the dot count in the log.
- The run had no side effects:
  - the `test_looks` and `test_looks_dryrun` trees are identical before and after (tree hash `8251a71f…`);
  - no registry row came from the run.
- `tests/test_orbit_v3_devv6a.py` was created by the workstream at 23:05, during the run, so it is not included.
- The workstream's own post-regeneration run (`-k "orbit or wqp_v2"`) also passed: 339 tests.

`tests/test_wqp_v2.py`: **6 passed**.

Note: no test exercises `score_sealed` with an event artefact on a zero-positive or single-unit cell. That is the gap that let B-1 through.

---

## 4. Required before the next candidate, and runbook items for the FREEZE

### Code (one regeneration, then a focused re-review of the diff)

Every code fix below falls in orbit-owned files: `orbit_test.py`, `testlook.py`, `guard.py`, `split.py`. None requires lifting the lead's O8 shared-code freeze (`orbit_round3_lead_rulings.md` O8, stamped 22:38). This matches O7: the look waits until this re-review and the re-review of the fixes pass.

1. **B-1.**
   - Non-finite event pairs or CIs become declared skips.
   - Validate the set before any CSV or print.
   - Add tests for a zero-positive tier, an all-positive tier, a single water body and a single role block.
2. **F-2.**
   - Declare label-floor skips.
   - Give E3 the same floor, so there is no `n_pos = 0.0` row for a cell with no labels.
3. **F-4.** Add pre-claim functional checks:
   - the side-table fingerprint;
   - unpickling of `fitted_baselines`, main and track U;
   - `torch.load` of every checkpoint;
   - a one-row development prediction;
   - the hydrolakes manifest.
4. **F-5 and F-6.** Pin the lake-assignment cache (or bypass it), the hydrolakes manifest, and the third-party distribution versions. Verify them before the claim.
5. **F-7 and F-8.**
   - Install signal handlers before the claim.
   - Open the `try` immediately after the claim.
   - Register in one atomic append.
6. **F-18.**
   - Refuse a non-default `--n-boot` outside the dry run.
   - Record B and the device in `extra`.
   - Derive `ci_method` from the actual B.
7. *(Recommended, Low.)* F-9 lock, F-10 start time, F-14 guard, F-15 power flag in `extra`.

### Governance

1. **F-3.** The E1 correction goes into a dated 0444 ruling file, noting the §9b-8 and R-06 supersessions. Then a new binding row: selection ↔ new candidate ↔ new code sha, citing that file.
2. **P-1.** The keys-only cross-role count for the v1 cells, with its declared sensitivity stamped before the claim.
3. A dry run of the new code on the val cell (with `--register`, or with a collector) before the FREEZE.

### At the FREEZE (lead)

1. chmod 0444:
   - the candidate file itself;
   - the 16 artefacts;
   - the side table and its meta;
   - the 18 `wqp_discrete` inputs;
   - the lake cache;
   - `manifests/hydrolakes.json`;
   - `orbit_protocol.md` and `orbit_split_v3.json` (plan §3.1.3).
2. Freeze the conda env until both looks are sealed.
3. No new file under the v1 globs.
4. Run the look under `nohup`/`setsid` with `PYTHONPYCACHEPREFIX=$(mktemp -d)`.
5. Re-run the data-pin and fingerprint checks immediately before the claim.

---

## 5. `sentinel/data/wqp_v2.py` (E9) — separate verdict: **PASS WITH FIXES**

**Scope.** The module is sha `a1a665e8…`. Its tests are `tests/test_wqp_v2.py`, sha `840f65a1…`, **6 passed**.

**What holds.**
- **`_qc_rejects` and `_unmapped` are never read.** Only `variable=*/data.parquet` and `_stations.parquet` are opened (`wqp_v2.py:155-171`). The report lists the excluded sidecars.
- **Same-day duplicate stations are merged as documented.** The merge requires all of: a different station within 100 m (chord distance), the same variable, characteristic, unit and local date, and the same value, censoring flag and detection limit. Groups are transitive, rows without coordinates are untouched, and the smallest `site_id` (then `result_id`) is kept. The real harmonised tables carry `lat`/`lon`, so the merge is not a no-op on real data.
- **The pinned `load_wqp` is untouched.** `matchups.py` sha `e8d7ec66…` equals HEAD and equals the side-table meta's `matchups_py_sha256`. Its mtime is 2026-10-24.
- **The look is unaffected.** `wqp_v2` is not imported anywhere in the look's closure (§3.2) and is not in the frozen set, so it cannot move the v1 hash.

**Findings.**

**W-1. Medium. Selection by partition, not by characteristic.** This is a silent behaviour difference that would change matchups.
- v1's target `"chla"` selects the `WQP_TARGETS["chla"]` characteristic names across **every** file:
  - `variable=chla`: 1,274,507 rows;
  - `variable=chla_corrected`: 1,024,268 rows;
  - `variable=chla_uncorrected`: 539,839 rows.
- `load_wqp_v2(["chla"])` reads only `variable=chla`. That is **44.9 %** of v1's harmonised chl-a results, so a consumer that swaps v1 for v2 by name silently loses 55 % of chl-a.
- Turbidity is split across `turbidity_ntu`, `turbidity_fnu` and `turbidity_ntru`. Asking v2 for `"turbidity"` raises an error, so that case is loud.
- v2 also does not apply v1's characteristic filter.
- Line refs: `wqp_v2.py:136-162`. Counts are characteristic-name counts only.
- **Fix:** a `targets=` mode that mirrors v1's `WQP_TARGETS` selection over the harmonised partitions, or a hard guard plus a mapping table. Add a parity test against v1 minus the sidecars.

**W-2. Medium. Result-level de-duplication can change a station's daily median label.** (`wqp_v2.py:111-133`)
- When only one of a station's same-day replicates equals a neighbour's value, which row is dropped depends on `site_id` order.
- Synthetic case (scratchpad `rr/synth_wqpv2.py`): station A has {4.0, 10.0}; station B, 50 m away, has {4.0}.
  - If B's `site_id` sorts first, A loses its 4.0. A's daily median label moves from **7.0 to 10.0**.
  - If A's sorts first, B's sample is dropped, which is the intended behaviour.
- The rule is label-blind but not label-neutral.
- **Fix:** de-duplicate at the **sample** level. Aggregate per (site, date, characteristic, unit) first, then drop a station's whole sample only when it duplicates another station's sample. Alternatively merge the pair into one row with the median label, which is what plan §3.3(b) proposed.

**W-3. Low (needs a ruling). Identical values only.** v2 merges only identical-value duplicates. The plan proposed merging all same-date pairs ≤ 100 m apart into "one row, median label". The lead should confirm which reading E9 intends.

**W-4. Low. Fails open on missing columns.** If required columns are missing, de-duplication returns the rows unchanged and leaves only a note in the report (`wqp_v2.py:83-85`). It should raise when `dedupe=True`.

**W-5. Low. Memory.** `variables=None` reads every partition with all columns. That is several GB in memory. A sensible default column set is advisable.

**W-6. Low. Weak test.** `test_the_pinned_v1_loader_is_not_modified_by_importing_v2` asserts a truthy hexdigest, which is always true. It should pin `e8d7ec66…`.

**Verdict.** W-1 and W-2 must be fixed before any consumer (Atlas, Test-L, M7 TF25) opts in. W-3 needs the lead's reading.

---

## 6. Evidence (reviewer scratchpad; re-runnable, read-only)

All paths are under `/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/rr/`.

| File | Contents |
|---|---|
| `snap_start.txt` | sha256 of every reviewed file at the start of the review (unchanged at the end) |
| `frozen_file_sha256.json` | per-file sha256 of the 58 frozen files |
| `repin.py`, `repin_out.json` | data-pin and weight re-hash |
| `closure_tool.json` | the workstream's closure tool output |
| `probe_look.py`, `probe_out.json` | audit-hook closure probe, E1 on the dry run, pixel parity |
| `probe_m2u.py`, `probe_m2u_out.json` | track-U path |
| `norm_check.py` | normalisation statistics against the fit cell |
| `lakecache_check.py`, `lakecache_out.json` | lake-cache recomputation |
| `synth_events.py` | B-1 reproduction |
| `synth_e3.py` | F-2 reproduction (the E3 zero-label `n_pos = 0.0` row) |
| `dry_parity.py` | E1 registration of the 11-14 dry run against registered set 3 |
| `shard_crc_out.json` | full CRC read of every chip shard |
| `synth_wqpv2.py` | W-2 reproduction |
| `pytest_orbit.log` | the orbit test run |
