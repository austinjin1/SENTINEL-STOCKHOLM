# SENTINEL-Orbit: freeze of the arch-v2 comparator code (lead rulings 07, O27 condition 2)

**Reviewer:** independent reviewer (AI-assisted).
**Opened:** 2026-12-09, 00:31 EST (05:31Z). **Completed:** 2026-12-09, 00:36 EST (05:36Z). Both times are from `date`.

**Authority:** `docs/preregistration/orbit_round3_lead_rulings_07.md`, sha `3fa6a57b…`, stamp row `22141bfb0b65`.

**Cutoff:** 2026-12-09 05:05:00Z. This is when the arms' validation rows began (05:05:34Z).

## Verdict: PASS. One step is required before select or finalize runs (R-1).

- Every comparator fit, select and finalize file, and every configuration it reads, is byte-identical to its state before the cutoff.
- **No file changed after the cutoff.**
- No comparator select or finalize row exists.

## Scope: 51 files

**One script.** All of the arch-v2 comparator code is one script, `scripts/train/orbitv2_comparators.py` (sha `2a6dda7e…`):
- the fit stages `knn`, `desc`, `season`, `gbm_single`, `stack`, `gbm_stacked` and `mdn`;
- `select`;
- `finalize`.

**Its static import closure: 47 files.** I computed it with my own AST scan, which covers module- and function-level imports.
- It includes `sentinel/models/orbit_v2/comparators.py`, which holds:
  - the member lists;
  - the seeds: `GBM_MEMBER_SEEDS` (0, 1, 2) and `GBM_SELECTED_SEEDS` (0–8);
  - the MDN_B inputs and iteration counts;
  - the R-10 average (`average_log10`);
  - the R-11 chains (`ols_fit`);
  - the R-14b variants (`CENSORING`).
- The script's own constants are also in scope: `CLAIM`, `CHAINS` and `TRACK_N`.

**The configurations it reads: 4 files.** These are `configs/orbit_v2/a0.yaml`, `a1_c1.yaml`, `a1_c2.yaml` and `a1_c3.yaml`. `select` and `finalize` read the fit scheme from them (R-19, K-2). The script reads no other configuration file.

## Checks

**File times and HEAD.**
- For each of the 51 files, `mtime` and `ctime` are both **before** the cutoff. A content change always updates `ctime`, so none changed after it.
- The latest `ctime` is 2026-12-08 22:53Z: the base fill of the four arm files, verified in `orbit_v2_arm_baseblock_verify_20261208.md`.
- All 51 files are byte-identical to `HEAD` `81a0697`, which was committed 2026-12-09 00:05:54Z, before the cutoff.
- **Files changed after the cutoff: none.**

**The core definitions.**
- `orbit_v2/comparators.py` has `mtime = ctime = 2026-11-12 08:46Z`. It is unchanged since before the first comparator fit.
- `orbitv2_comparators.py` has `mtime = ctime = 2026-11-14 07:51Z`.

**The registry.**
- `orbit_v2_cmp_dev_v5m` holds 9 `cpu_hours` rows only, for the fit stages, from 2026-11-13 06:36Z to 2026-11-14 02:43Z.
- No select or finalize row exists.

## Information, not a breach

**The fit-time script differs slightly from the current one.**
- The fit stages ran with `orbitv2_comparators.py` `6570458c…` (git `3b195e0`, 2026-11-12).
- `select` and `finalize` will run with `2a6dda7e…` (git `92e528c`; file dated 2026-11-14 07:51Z).
- The diff is 25 lines added and 6 removed. It covers only:
  1. the `--v1-selection-row` gate: the row must be in `orbit_arch_v2/v1_selection`, not superseded, and of the same scheme (an R-10 hardening);
  2. `finalize`'s descriptive block, which is scored on each model's own rows (`compare=()`). The claim block is unchanged.
- Neither touches a member list, a seed, R-10, R-11 or R-14b.

**Other closure files changed after the first fit but before the cutoff:**
- `orbit_v2/arm.py` (11-14 07:02Z);
- `orbit/evaluate.py` (11-14 07:50Z);
- `orbit/guard.py` and `orbit/testlook.py` (12-08 04:34Z, v1-look changes);
- `orbit_v2/train.py` (12-08 12:56Z, the resume fix);
- the four arm files (12-08 22:53Z).

## R-1 (required before select or finalize). The ruling's "any change after that time is refused" is not yet mechanical.

**The gap.**
- `orbitv2_comparators.py` checks no code pin.
- It is in no code pin: the latest, `d48a0d370d66`, contains `orbit_v2/comparators.py` through the round-3 entries, but not the script.
- So a later edit would not be refused.

**The fix.**
- Pin the 51 files now. Their present map is the pre-cutoff state verified above.
- Before `select` and `finalize` read anything, refuse unless the files match that pin. `orbitv2_arm.py` now does exactly this.
- Failing that, the lead compares the 51 sha256 values against this review immediately before each run.

## Evidence

All of it is in the reviewer's scratchpad: `/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/atlas/`.

| What | Files |
|---|---|
| The closure | `closure_cmp_v2.json` |
| Per-file sha, mtime, ctime and HEAD status | `cmp_freeze_rows.json` |
