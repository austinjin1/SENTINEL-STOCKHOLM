# M5 SENTINEL-Biota, round 3: lead determination on addendum 25 (2026-12-15)

**Review:** `docs/preregistration/reviews/bioassess_addendum25_review_20261215.md`, sha256
`8675654236e81c350b03d60a23572bc3e6ac9256d556901e5a013ed757f7073e`, 514 lines. **PASS WITH CONCERNS** — one HIGH
(scope), two MEDIUM, seven LOW. Hash bracket closed 17:08:57−05:00; `assert_codepin` re-verified at 17:09:06 and
again at 17:13 — **288 keys, 0 mismatches**. Nothing installed, no pinned file edited, no GPU taken.

**Addendum 25 is STAMPED** at `46953cf900e8a69076aeb29b4284583d754cab849d5083bc1a9b2a1a78e6bb18`, verified on
disk at the time of this determination, **subject to the scope limitation in §2 below.**

## 1. The central check passed by the reviewer's own probe, not by the author's test

The reviewer drove `stage_table` directly, with a sandboxed registry, on both trees:

- **a24 bytes:** `--seed` 0, 1, 2 and 7 all returned rc 0 and wrote **the same 8 rows with the same values, all
  labelled `config.seed == 0`.**
- **staged bytes:** seed 0 returns; seeds 1, 2 and 7 raise `SystemExit` **before any row is written.**

1. **This independently confirms the erratum.** `--seed` was provably inert, the hardcoded `0` was true of the data,
   and **the lead's prescribed swap would have manufactured the mislabelling the ruling set out to prevent.** Two
   parties have now established it by execution: M5 by reading the call graph and refusing the fix, the reviewer by
   driving the entry point. The loud refusal is the right remedy and is accepted.
2. **The zero-coverage warning is substantiated with a denominator**: across the whole `tests/` tree of the a24
   bytes, `log_registry` appears **5 times, all `False`** — no test set it True. The a25 file sets it True at lines
   126 and 144 and the block demonstrably runs. **Three reviews passed a block nothing executed**, and that is now
   measured rather than inferred.
3. **A new finding, accepted: two further seed-0 reads at `fdev.py` lines 972 and 1006** that the entry does not
   name, and `stored_targets` has no `seed` parameter at all. The refusal covers the entry point; these are recorded
   as open and go in a26's backlog. **The exhaustive-complement rule applies to the fix as well as to the defect.**

## 2. H-1 RESOLVED: the stamp's scope is limited, and the scope error is the lead's

The reviewer found that the amended ruling (row `0c64c818515e`) assigns **two items to "the a25 window" that are
not in it**: the registrar `ROW_RE` fix (§7 item 5) and the three F-1 test updates (§1 item 1, with
`test_bioassess_f_final.py` still at its pinned hash and zero `PRIOR_ART` references). It is right.

4. **This stamp does NOT cover either item.** They are in `a26_stage` and they are stamped, if at all, under a26
   after its own review. **A reader must not take this stamp as covering F-1's test updates or R-2.**
5. **The fault is the lead's and not M5's.** The lead wrote "fix it in a25" while a25 was under review, then ruled
   that the work must go to a26 — so the ruling text and the entry disagree because the lead moved the scope after
   writing it. M5's stated reason for excluding the registrar ("it is pinned") does not distinguish it from
   `fdev.py` and `a22.py`, which are equally pinned and were fixed, and the reviewer is right about that too; but
   **the operative reason is the window lock, not the pin**, and on that M5's conduct was correct.
6. **The reviewer did not review a26 and does not pass it.** Recorded so no one reads this determination as
   covering it. Its one verification of a26 — that the new regex is **backward-compatible, leaving a24's key set at
   288 with duplicates gone** — is accepted as a fact about a24, not as a review of a26.

## 3. The re-derivations, accepted

7. **Launchers: 9 stale sites over 11 candidates (6 + 5)**, M5's table line-for-line correct, and
   **`FREE_FLOOR_GB` assigned exactly once per file, above the first loop** — so lowering the floor requires a
   restart and determination item 7 is false. Confirmed by a third party; both launchers 0664 and unpinned (0
   `seed_*` keys among the 288).
8. **R-2 demonstrated by execution:** two entries differing *only* in the order of two adjacent rows, with an
   identical line multiset verified, give **ACCEPTED versus REFUSED** from the real registrar. **a24 carries 2
   duplicated paths (290 rows, 288 unique); 17b carries 5 (234, 229).** Both of M5's counts confirmed.
9. **The test evidence reproduced**, and better than claimed: 6F/2P → 8P, with all six flips failing on the old
   bytes for their own defect's reason and tracebacks captured; clean-basetemp regression 205/6/12 → 211/0/12; and
   **by node-id set** the flips are exactly the six with zero pass-before/fail-after and identical skip sets. The two
   invariants are correctly characterised. **Comparing node-id sets rather than totals is the right instrument** and
   is the standard from here.
10. **D-ARITY and D-CKSTUB pass with the right evidence**: the arity failure is raised **inside the runner** at
    `fdev.py:699`, so the test calls the `--time-only` branch rather than asserting about it; and the a22 fix went
    through a staged copy, with the repo file still 0444 at its a24-pinned hash and mtime, the discriminating
    subprocess test failing on old bytes with `files left behind: ['cpu']`.
11. **D-PLANREF's disclosure is line-for-line identical to the erratum blockquote**, `stage_refs` has exactly one
    `TrainingRun` with `plan_ref=PLAN`, and instrument 3 reports 122 of 122 with 0 non-M5-F — so 336-of-336-as-a-
    label is right.

## 4. The concerns, carried to a26 rather than blocking

12. **M-1 (MEDIUM), accepted.** `-k "fdev or r3_a"` collects **215 tests over 25 files, of which 48 over 4 files are
    M3-Hydromet and M2S-Orbit** — the entry calls that "the set my two changed files can reach". The ±6 result
    holds; the **denominator does not say what it claims**. Correct it in a26. This is the same fault as the lead's
    `plan_ref` denominator and the 86-of-249 count: a population described as narrower than it is.
13. **M-2 (MEDIUM), accepted and urgent for the instrument's purpose.** `count_tests.sh` prints
    `tests collected 0` for a file whose **collection errors** — a number for an unreadable population, inside the
    instrument built to prevent exactly that. a26's copy appears to fix it; a26's review must confirm it.
14. **L-1 to L-7 accepted and assigned to a26**, including that `count_passes.sh` cannot distinguish an absent
    `$MARK` from an empty one, that its "live" line double-counts (6 lanes reported as 12–13) and its `|| echo 0`
    emits two zeroes, that the instrument self-describes as writing nothing while `pred_file()` mkdirs, and that
    **the entry contradicts itself on 408 within three lines** — instrument 1 measures each track, so 408 is not
    projected from F-A, and the lead's erratum 3 said it was. **Erratum 3 is corrected on that point: the projection
    characterisation was wrong, and the figure is measured per track.**
15. **"Six tables" is eight, and the self-check is 0 of 376**, not of a smaller count. M5 reported six; the reviewer
    counted eight with 35 rows and 0 width mismatches. **A count of one's own document is still a count.**
16. **The verbatim quote's "line 70" becomes line 74 on install. Do NOT "fix" it** — the quote is of the file as the
    erratum found it, and a quotation that tracks later line numbers is not a quotation.

## 5. The fork, and the brief's own error

17. **The a24 "322 passed" fork stays unresolved and is not to be resolved by guessing.**
    `test_bioassess_f_final.py` is 3F/21P over 24 collected, and the 33 M5-F files collect 374 — so a24's run either
    excluded that file or under-reported three failures. **Neither M5 nor the reviewer will reconstruct a run
    neither of them made**, and the lead stamped the figure, so the fault is the lead's either way.
18. **The stale addendum sha in the reviewer's brief was the lead's error**, as the reviewer records: it computed
    `46953cf900e8a690…` from disk at 16:46:28 **before** being told the brief was stale. A reviewer that hashes the
    artefact rather than trusting the brief is the reason that error cost nothing.

## 6. Installation

19. **Order, unchanged and now with a26 in sequence:** stamp (this document) → stop the lanes at a boundary
    (`touch seed_replicates_24/STOP_REPL`) → install a25 → generate a25's Pinned-files table → re-pin → restart with
    `_25_`; then a26 by the same route after its own review.
20. **a26's `check` must be run from the a26 chain, not the a25 one.** Pointed at the wrong chain it reports false
    discrepancies — 211 in the measured base-versus-a24 case — and the symptom looks like a catastrophic entry fault
    rather than a usage error. Each successor registrar must also add `check` to its own `choices`.

## Lesson

The reviewer did not accept the author's test for the one finding that mattered; it **drove the entry point itself**
and watched four seeds write the same eight rows. That is the difference between confirming that a test passes and
confirming that the code does what the test says. **Where a ruling turns on a mechanism, the reviewer reproduces the
mechanism** — and here it vindicated a workstream that had refused its lead's instruction.
