# Independent review: M5 SENTINEL-Biota round 3, code-pin entry addendum_20 (published comparators only)

**Dates:**
- Checks run 2026-12-09, 01:55–02:15 EST.
- The work stopped at an API usage limit. It was completed and re-verified 2026-12-14 at 04:07 EST.
- All times are from `date` on the host.

**Reviewer:** the independent reviewer of the round-3 entries since addendum_10.

**Method:**
- Read-only: only this file was written.
- Tests, mutations and probes ran in scratch copies (`tree20`, `tree20.mut`) under the CPU rule.
- No French label value was read.

**Entry:**
- sha256 `0a398ca657555e7f92162b1b4613a30a4eda5a28de6218fb405544a1383cd785`, row `d5ab966a4e74` (06:54:53Z), 262 files.
- `extra.files` equals the table, the code pin equals the entry's hash, and `pre_review` is true.
- All 262 pins matched on 2026-12-09, and still match on 2026-12-14.
- Its 218 repository files are byte-identical to `a20_stage`. The three orbit files that differ in staging are newer in
  the repository, so the staging copies were not installed. The two orbit files it pins were already pinned before.

**Rulings checked against:**
- `cd0b3e328877`: published-only;
- `da4d6bb7c3a4`: knock-on;
- the list the lead confirmed: MEMLM (inv, `dia`, `2a`), WA-PLS2 and kNN-MAT (each with `_dia`/`_2a`), and bio.infer.
  The index regressions, item-6 learners and multi-output RF are not published.

## Verdict: **PASS**, with two conditions before any `decide` or candidate table

Both are addressed in the staged addendum_20a. That entry must be registered and verified first.

## 1. Checklist

| Item | Verdict | Evidence |
|---|---|---|
| **Published list equals G5** | **PASS** | `PUBLISHED` holds exactly the confirmed list, with citations. `REQUIRED_REFS` per track = `PUBLISHED_REFS` (WA-PLS2, kNN-MAT, their `_dia`/`_2a`, bio.infer) plus that track's B1 members. MEMLM's three variants are required on every confirmatory cell of every track (`memlm_missing_all`). Nothing dropped is required: mutation V2 (a dropped reference added to G5) and V3 (bio.infer removed) are both caught. |
| **No non-published model in a confirmatory comparison or gate** | **PASS** (code); test gap V4 | G6 uses `g6_comparators` = published only (V1 caught). The F-Z kill rule uses `UK_SINGLES = (wapls2, knn_mat)` (V5 caught). The French swap pool `listed_singles` is published families plus bio.infer; the UK swap pool is `UK_SINGLES`. Every table row carries a `role`. Stored rows of dropped models are `descriptive`, and `variant-plan` / `region-offset` refuse. **V4** (a descriptive model added to the swap pool) is not caught by any a20 test: see condition 2. The per-target comparator for the confirmatory test is still not coded (`bioassess_f_final.py`). It belongs to the C stage and must pick over `PUBLISHED` only, with a test. |
| **G7 = #3 ≥ #2** | **PASS** | Mean development pooled R² per track, with no region-offset term (V8: a margin added is caught). |
| **C-ens, with the B1 members kept** | **PASS** | The members stay in `ENSEMBLE_MEMBERS`, as fixed parts of #6, #8 and the `fxr_*` / `fzr_*` controls, and are fitted only for those. The C-ens rule is unchanged. |
| **Label text** | **PASS** | `LABEL` = "best among the published methods for this task". Every table writes the comparator set in full (`comparator_set_text`), "Non-published baselines were not compared, by project decision.", N-3 (rev1) and M-1. V6 and V7 are caught. |
| **Launcher coverage** | **PASS** | `postg4_cpu_20` (c1: published + `f_rf_member`; cb: bio.infer; cz: published + `b2_rf_zs` + bio.infer) plus `member_units_20` (`f_lgbm_member`, `b2_lgbm_zs` on F-Z) equal the French G5 list exactly, with nothing extra. MEMLM is run by `memlm_units_20`. |
| **Claim-race fix in `memlm_units_20`** | **PASS** (code); test gap V9 | `memlm_units_20` is `memlm_units_19` with three fixes: a done-marker re-check after a successful claim; an owner-checked takeover that puts back anything else; and a vanished claim counted as held. My timing probes on `units_20` pass: a dead lane's claim is taken over only after its pass has ended, and the first item waits for passes of other pins. **But the a20 contention test does not distinguish the versions.** With `units_19` substituted it passed 3 of 3 runs, and removing the re-check (V9) is not caught. See condition 2. The live `units_19` run started each of its 5 cells once, with no takeover. |
| **Tuned members one target per pass** | **PASS** | `member_units_20` holds one (track, model) for all its targets, one target per pass, and resumes after 124. Per-target equivalence holds: the tuned fit takes seeded settings and `random_state=0` per call, and uses only that target's rows and labels. |

## 2. Conditions

1. **The decisions are untested (M11–M13).** M5 marked the addendum_11 decisions test superseded and skips it. Run
   against every addendum_20 test, three rules that were caught before now pass:
   - #3 eligible for C-single only where G7 passes (M11);
   - the ens_f member needing G7 on both tracks (M12);
   - the 0.002 tie rule (M13).

   The code is unchanged and correct, but the rules that pick the confirmatory candidate must be tested before any
   `decide`. M9 (G6 margin) and M15 (K-DIA band) are still caught.
2. **V4 and V9 are untested:**
   - no test shows that a descriptive model cannot enter the French or UK swap pool;
   - no test catches the loss of the done-marker re-check.

M5 reports that the staged addendum_20a restores all three and adds these tests, with 9 of 9 mutations caught. **I
will verify that entry when it is registered:** re-running M11–M13, V4 and V9 against it, and timing a race test that
fails on `units_19`.

## 3. Other findings

- **The UK-design `b2_lgbm_zs` (Medium, liveness).**
  - `member_units_20` calls the French runner only. The UK design's `b2_lgbm_zs` (#8's member, required by the UK G5,
    which the UK candidate table, the F-Z kill rule and so the French F-Z table wait on) still has 10 of 19 areas.
  - w1 stopped on exit 124 at 01:23 on 2026-12-09.
  - The staged addendum_20a adds a UK track to the member lanes, one area per pass. Verify it there.
- **Low, the takeover put-back.** If a takeover moves a live claim, it puts it back. If a third lane creates a fresh
  claim in that same instant, the put-back fails, and two lanes could hold one item. This is very narrow. A lock
  around the takeover would close it.
- **Not run.** M5's "3 of 3 failures against 19a's member launcher" was not re-run here: the run was stopped at the
  usage limit. It is not needed for the verdict.

## 4. Tests and state

- **Tests:**
  - New and changed tests: 80 passed and 10 skipped. Nine skips are superseded tests; the tenth needs the M5-X
    registry rows.
  - Reverting each changed runner fails tests (French runner 5, UK runner 1).
  - Full pinned suite: 261 passed and 10 skipped. One test fails only because the scratch copy has no registry; it
    passes on the real one.
  - M5's 266 likely includes the unpinned, withdrawn 19a test file.
- **Mutations:**
  - Targeted: V1–V3 and V5–V8 caught; V4 and V9 survive.
  - Re-run of the earlier probes: M9 and M15 caught; M11–M13 survive.
- **State on 2026-12-14:**
  - No candidate score row exists, and no table or decision file has been written.
  - The real registry still holds only the four superseded all-f rows.
  - MEMLM finished: 95 done markers, no failed marker.
  - The D-4 rows `83d82b184dee` (proportion, 0.2866) and `09cc43290d87` (hellinger, 0.2886, chosen) carry the
    addendum_20 pin and F-A's confirmatory targets.
