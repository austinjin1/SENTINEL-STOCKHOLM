# Addendum to the kill-rule-2 determination (stamp row `b44d07b4afe3`), 2026-12-15: the completed ablation set

The sweep the determination ordered to continue has finished — **286 of 288 cells**, with only T8x `trident2_reimpl`
at 22 of 24. The determination's own assertions hold unchanged. **One finding it could not have contained makes the
negative result considerably stronger**, and one statement the lead relayed to the project owner is withdrawn.

All figures below were measured by the lead from `results/registry.jsonl` with superseded rows excluded.

## 1. The determination's assertions, re-checked against the complete set

| cell | A0 | A1 | A2 | A3 | A4 | `trident2_reimpl` |
|---|---|---|---|---|---|---|
| T7x F0 | 1.191 | 1.223 | 1.316 | **1.431** | 1.444 | **1.182** |
| T7x F1 | 1.343 | 1.311 | 1.348 | **1.627** | 1.630 | **1.268** |
| T7x F2 | 1.350 | 1.299 | 1.396 | **1.556** | 1.653 | **1.270** |
| T8x F0 | 1.109 | 1.103 | 1.110 | **1.203** | 1.218 | **1.101** |
| T8x F1 | 1.191 | 1.151 | 1.145 | **1.265** | 1.259 | **1.129** |
| T8x F2 | 1.283 | 1.209 | 1.223 | **1.368** | 1.386 | 1.209 |

1. **Kill rule 2's trigger is confirmed on the complete set: A1 beats A3 on 6 of 6 cells.** The determination stands
   exactly as stamped.
2. **A0 also still beats the candidate on 6 of 6**, as the determination asserted.
3. **The determination contains no claim that A3 is last**, and on checking its text that is correct — it asserts
   only the two comparisons above. **But the lead relayed "A3 is last everywhere" to the project owner**, taking it
   from the workstream's interim report. With A4 in the set that is **false: A4 is worse than A3 on 5 of 6 cells**,
   so A3 is last in only 1 of 6. **Withdrawn.** The relay was of a figure true of a four-arm subset, reported as
   though it were true of the arm set — the lead's standing fault, in a sentence to the owner rather than in a
   ruling.

## 2. The new finding: the published comparator beats every in-house arm

4. **`trident2_reimpl` is the best arm on 5 of 6 cells and ties A1 on the sixth** (1.209 against 1.209 at T8x F2).
   It beats A0, A1, A2, A3 and A4 everywhere it does not tie.
5. **This makes the negative result stronger, not weaker, and it changes what the round reports.** The determination
   established that the mechanism loses to its own ablations. The completed set establishes something further:
   **a published reimplementation of TRIDENT-2 beats the entire in-house ladder.** The round's honest finding is
   therefore not merely "the Tobit likelihood adds nothing" but "**nothing we built beat the published baseline on
   this task**".
6. **The labelling rule now bites in the opposite direction from the one anticipated.** §4 of the re-issue-03 ruling
   requires that any state-of-the-art or first-in-class label rest on beating **published** comparators. Here the
   published comparator wins, so **there is nothing to claim** — the rule that was written to stop a weak claim
   being dressed up now simply records that no claim exists.
7. **A3 being beaten by A4 is itself informative and is recorded, not buried.** A4 is the `relu`-penalty form over
   separate heads; it is worse than the proper Tobit on 5 of 6. So the ordering within the mechanism family is
   coherent — a proper likelihood beats a penalty approximation — while **both lose to point targets and to drop-
   censoring.** The mechanism is internally consistent and externally pointless on this task, which is a cleaner
   statement than the determination could make.

## 3. What does not change

8. **No label, no selection, no seed draw, no FREEZE, no test look.** T7x and T8x stay unread. The determination's
   consequences are unaltered.
9. **The ablation table is now complete enough to attribute the result**, which is exactly why the determination
   ordered the sweep to finish rather than stopping it. **A negative result with a complete ablation table is
   publishable; one with a truncated table is not attributable**, and the roughly one GPU-hour it cost is the
   cheapest part of this round.
10. **The two missing T8x `trident2_reimpl` cells (22 of 24) do not affect any statement above.** Its wins at T8x F0
    and F1 are already measured, and its T8x F2 figure ties rather than wins; no additional configuration can
    reverse a tie into a loss for the arm that is already best elsewhere, and the determination's trigger does not
    involve it at all.
11. **This addendum is written with the workstream's agent unavailable.** Its safeguard stop is recorded in the
    round-3 history; the write-up, the TabPFN guard widening and the three missing comparators remain unowned work,
    and the lead has not attempted them. **What is recorded here is governance — the verification of a stamped
    determination against the data that has since completed — and nothing more.**

## Lesson

The determination was made deliberately mid-sweep, on the reasoning that A3 was complete at 8 of 8 configs and
could not improve, so the A1-versus-A3 relation could not reverse. **That reasoning held exactly.** What it could
not anticipate was an arm outside the comparison changing the *meaning* of the result: a published baseline beating
the whole ladder turns "the mechanism adds nothing" into "we were behind the literature the whole time".
**Deciding early on an argument that cannot reverse is sound; believing that the early decision is the whole result
is not.**
