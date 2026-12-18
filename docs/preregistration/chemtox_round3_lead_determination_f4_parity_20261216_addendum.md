# Addendum to the F4 parity determination (stamp row `aa9f4ebced91`), 2026-12-18: the re-specification works, and two of the lead's figures were wrong

**MUT-F4-E2 is KILLED. The gate now does in production what four addenda claimed it did.** The implementer also
corrected two of the lead's own figures and closed a gap the determination's remedy would have walked into.

## 1. The determination's requirement is met, verified against runs

1. **Control first:** `MUT-F4-E2` — the production gate moved after the fit *and* the score — **survived 52 of 52
   on an untouched copy of the repository**. The determination's central finding reproduces.
2. **Against the staged tree it is KILLED**, by the AST test (gate is statement 11, fits statement 12) and by an
   instrumented run of `main()` with recorder fits. Four further mutants are also killed: realised-usage grouping
   deleted, `plan_arm` made arm-independent again, the drift refusal removed, and the withdrawn MDE constant
   restored under the `realised` key. **79 collected, 79 passed unmutated.**
3. **The gate derived all 36 arm×fold realised counts before any fit, and every one matches `extra.detail` from the
   actual fits** — the determination's §4 table exactly: 61,496 / 50,507 / 57,743 / 80,125 / 74,392 / 46,595 three
   times each, A0 at 10,289–10,621, A1 at the offered count, trident2 at 80,720–56,216. Gate cost 8–17 s per fold.
4. **A2, A3 and A4 form one realised-usage group in all six folds**, with
   `entries_checked == ["p1_ladder_A2","p1_ladder_A3","p1_ladder_A4"]`. The pinned `ARMS.assert_parity` now runs in
   production for the first time.
5. **`assert_parity_checked: []` can no longer read as a quiet pass.** When nothing was compared the report carries
   `assert_parity_not_run_because`, stating in words that it is not evidence parity held. That closes the defect the
   286 vacuous certifications represented, rather than only the mechanism behind it.

## 2. The lead's remedy was incomplete, and the implementer found the gap

6. **Clause 15 said "the construction key groups on realised usage". Taken literally that is wrong.** Grouping
   *purely* on realised usage merges A1 with A3 on any fold with no brackets to collapse, and the pinned feature
   check would then refuse the fold over A1's endpoint one-hots — **which are A1's declared construction, not a
   breach.** The determination's own correction of the review was that parity does not bind target construction,
   and its remedy would have re-created exactly that error one layer down.
7. **The implemented form is right: grouped by realised usage WITHIN what the declaration binds**
   (`declared_bound_label`). A2/A3/A4 still form one group driven by realised usage, and **coincidence cannot
   manufacture a refusal.** Recorded because the lead wrote the clause and the implementer had to fix it.

## 3. CORRECTION: the published comparator wins 6 of 6, not 5 of 6

8. **The lead has repeated "5 of 6" — to the project owner and in the implementer's own brief — and it is wrong.**
   Measured from the live rows of pin `948cc38bc323`, best micro-RMSE-exact per `(track, fold)`:

| cell | candidate `p1_ladder_A3` | `trident2_reimpl` | |
|---|---|---|---|
| T7x F0 | 1.4308 | **1.1818** | comparator better |
| T7x F1 | 1.4936 | **1.2679** | comparator better |
| T7x F2 | 1.5555 | **1.2695** | comparator better |
| T8x F0 | 1.1862 | **1.1012** | comparator better |
| T8x F1 | 1.2179 | **1.1289** | comparator better |
| T8x F2 | 1.3683 | **1.2091** | comparator better |

9. **The published comparator beats the in-house candidate on every cell, on best-config and on mean-config
   alike.** The error came from a compacted summary and was never re-measured; it made Toxin's position sound
   better than it is. **Nothing here supports a claim, and this work buys record integrity, not a label.**
10. **A3 carries two realised counts per fold across pins** — 32,663 under `16dda2aaa0f1`/`3d85eb90c9c8` and 61,496
    under `948cc38bc323`. That is a code change between pins, not a within-fold drift, and it is an argument for
    recording realised usage on the row, which the re-specification now does.

## 4. The MDE counts, and a seventh instrument-counts-itself

11. **304 live data rows carry `block_mde_icc1_realised` at the withdrawn 0.0479/0.0489** — 154 T7x and 150 T8x,
    exactly as erratum `0f1da0221289` §4 stated.
12. **A grep returns 305. The extra hit is the erratum row itself, quoting the key name.** Same shape as the
    `pgrep` self-match recorded in standing note `5571d47cb15e`: the instrument counted its own description of the
    thing it was counting.
13. **The fix keeps the key name and makes it true** — 0.0480/0.0491 read from `BLOCKS_X_DECLARED.json`, with the
    withdrawn pair written beside it as `block_mde_icc1_as_stamped_equal_k` and the file's sha256 carried. The
    annotation script is **staged and not run**; the lead runs it at install, as clause 13 of the erratum requires.

## 5. Standing and residual

14. **Code-pin 07 re-verified 55 of 55 after all work, zero chemtox registry rows written, no fit run, nothing in
    the repository modified.** Clause 18's PASS is intact and the staged files await install.
15. **Residual, disclosed by the implementer rather than found later:** `--arms` with fewer than two members of a
    declared group leaves the gate nothing to compare. That is structural for resumable runs, and each row records
    which arms the gate covered and why no pinned check ran. **A disclosed residual is a limitation; an undisclosed
    one is the 286 rows again.**
16. **Pin 07 remains PRE-REVIEW.** No final selection, no seeds-for-the-look, no FREEZE, no look. The three missing
    mandatory comparators are unchanged by this work.

## Lesson

**The lead found the defect, wrote the remedy, and the remedy contained the same error as the review it had
corrected.** Grouping on realised usage alone would have refused folds over A1's declared construction — the exact
confusion between *different use of the same rows* and *a different row set* that the determination spent a section
correcting. It was caught because the implementer tested the remedy against runs instead of implementing it as
written. **A ruling is a hypothesis about a fix, and the only thing that settles it is the thing it was written
about.**
