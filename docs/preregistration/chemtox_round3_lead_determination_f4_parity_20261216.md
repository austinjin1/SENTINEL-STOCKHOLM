# M4 SENTINEL-Toxin, round 3: lead determination on the third review's F4 findings (2026-12-16)

**Source:** `docs/preregistration/reviews/chemtox_addendum07_third_review_20261215.md`, sha256
`5a69b0f28e14b0e113d63ec834fca93f8d52258a83b9d6cb30b4d7222d026096`, 39,016 bytes / 627 lines, presented at 0664,
verdict **FAIL**. Pin integrity PASS, 55 of 55 — **the drift has stopped**, which is what the third review was
commissioned to establish.

**The parity gate is functional and unreachable at once: its three comparisons work, and the production call site
gives it nothing to compare.** Two of the three CRITICAL findings are confirmed, the third is corrected, and the
lead found a sharper defect than any of them. Everything below was measured by the lead from the live registry and
the source, not taken from the review.

## 1. CONFIRMED: `ARMS.assert_parity` has not run once in production

1. **286 of 286 live gate reports carry `assert_parity_checked: []`.** Every one records **six target-construction
   groups of one arm each**, so `len(bound) >= 2` is never satisfied and the pinned authority is never called.
   The review's count is exact.
2. **The test proves the defect it was written to disprove.** `test_f4_the_gate_calls_the_PINNED_assert_parity`
   must execute `plans[1].target_construction = plans[0].target_construction` — **it manufactures the two-member
   group** — before the call it then asserts. A test that has to force its own precondition is reporting that the
   precondition does not occur.
3. **This is the fourth addendum to claim it is wired.** The module's header says the pinned check is *"called,
   never reimplemented"*; that is true of the code and false of every run.

## 2. CONFIRMED: the production call site makes the three comparisons tautological

4. **`plan_arm` is arm-independent in everything the gate compares.** It calls
   `H.feature_columns_for("xgboost_emb", block, emb_columns=emb_columns)` — **a literal, not `arm`** — takes
   `row_ids` from whatever frame it is handed, and takes `row_cap` from its caller.
5. **`chemtox_round3_p1x.py:271-273` hands every arm the same `tr`, the same `blk`, the same `emb_cols` and
   `row_cap=None`.** Row ids, columns and cap are therefore identical **by construction** across arms, and the three
   diffs cannot populate. The 286 "parity OK" certifications are **vacuous, not false**.

## 3. CORRECTED: the review's evidence for finding 1 is not a parity violation

6. **The review writes that "T7x fold F0 actually fitted A0 on 10,289 against the candidate's 61,496 — a 6.0×
   difference the gate exists to refuse." It is not.** `parity.py`'s own header states the opposite in terms:

   > *"Parity binds the inputs every arm receives: the same training rows, the same columns, the same cap. It does
   > **not** bind the target construction, because the ablations A0–A4 exist precisely to vary it — **A0 drops
   > bound-only observations by design**."*

   **A0 using a tenth of the rows is the ablation, not a breach.** The gate exists to refuse a different row-id
   *set*, column set or cap — not different *use* of the same set.
7. **And the gate is genuinely capable of failing**: `test_f4_parity_gate_refuses_a_different_row_cap_and_different_columns`
   trips both checks with a real `row_cap=10` and an added column, and the row-id check is tripped by a 40-row
   comparator against a 50-row candidate. **"No production configuration can trip the checks" is correct about the
   production call site and wrong as a statement about the gate.**
8. **The reviewer read the code and not the header, which is the error the lead made on `icc²` in this same
   session, in the same module's documentation, hours earlier.** Recorded beside the lead's own so that neither
   stands as the other's exception. The finding's *conclusion* — F4 does not do its job in production — survives on
   §2's evidence, which is sound; its stated proof does not.

## 4. THE LEAD'S FINDING: the grouping key splits arms that provably share their row usage

Observation counts actually fitted, from `extra.detail`, against the row-id set the gate certified for every arm:

| fold | gate certifies | A0 | A1 | **A2** | **A3** | **A4** | trident2 |
|---|---|---|---|---|---|---|---|
| T7x F0 | 85,638 | 10,289 (12.0 %) | 85,638 | **61,496** | **61,496** | **61,496** | 80,720 |
| T7x F1 | 69,150 | 9,120 (13.2 %) | 69,150 | **50,507** | **50,507** | **50,507** | 64,632 |
| T7x F2 | 78,116 | 11,879 (15.2 %) | 78,116 | **57,743** | **57,743** | **57,743** | 72,988 |
| T8x F0 | 112,435 | 10,485 (9.3 %) | 112,435 | **80,125** | **80,125** | **80,125** | 107,598 |
| T8x F1 | 105,433 | 11,300 (10.7 %) | 105,433 | **74,392** | **74,392** | **74,392** | 101,904 |
| T8x F2 | 60,920 | 10,621 (17.4 %) | 60,920 | **46,595** | **46,595** | **46,595** | 56,216 |

9. **A2, A3 and A4 fit on identical observation counts in all six folds — and sit in three singleton groups.**
   `interval_hinge`, `interval_tobit` and `interval_tobit_ordering_penalty` are three distinct strings describing
   three arms that demonstrably consume the same rows. **The grouping key is finer than the thing it groups**, so
   the one check that would have compared the candidate against its two nearest ablations is the one that never
   fires.
10. **This is why the remedy is not "call `assert_parity` anyway".** Forcing the call on singleton groups would
    raise `ArmError("fewer than two parity-bound entries")` on every fold. **The key must reflect realised row
    usage**, which is a design change to F4 and not a wiring fix. A2/A3/A4 would then form a real three-member
    group and the pinned authority would have something to authorise.

## 5. CONFIRMED: the proof test is positional and is satisfied inside the smoke block

11. **`test_f4_every_runner_calls_the_gate_before_fitting` compares `src.index("PAR.parity_gate(")` against
    `src.index("fit_ladder(")`.** Both are *first* occurrences: the gate at **p1x:198** and `fit_ladder(` at
    **p1x:203**, **both inside `if args.smoke:`**. The assertion is satisfied by the smoke path and says nothing
    whatever about the production loop.
12. **The test's own docstring reads "Greps the runners, because 'it is wired' has been claimed and been false."**
    It is the seventh text-search defect of this session and the only one written *because* of the failure mode it
    then reproduced. **A textual test cannot settle a question about order of execution, and this is the clearest
    demonstration of it the project has produced.**
13. **`MUT-F4-E2` surviving 59 of 59 is the consequence, not a separate finding.** Moving the production gate after
    the fit *and* the score leaves the smoke-path order intact, leaves the string in `parity.py` intact, and so
    leaves every test green. **The original defect, verbatim, is undetectable by the suite written to prevent it.**
    `MUT-F10-A` and `MUT-F10-B` survive for the same reason while `MUT-F10-C` — two words deleted from a *comment* —
    is killed. **Deleting F10's guard is invisible; deleting its comment is not.**

## 6. RULING

14. **No claim, label, gate decision or FREEZE may cite `parity_gate` as evidence that parity held.** The 286
    reports are vacuous certifications. They stay on the record as pre-review development rows — **nothing is
    rescored and nothing is withdrawn**, because no value in those rows depends on the gate — and the entry
    recording this determination is what a reader of them must find.
15. **F4 is RE-OPENED and must be re-specified, not re-wired:** `plan_arm` derives each arm's **realised** row
    usage; the construction key groups on realised usage so that A2/A3/A4 form one bound group; and the production
    loop is the thing under test.
16. **The proof test is replaced by a behavioural one** — the gate's call recorded against an instrumented fit, or
    an AST walk of the production loop. **No further textual proof of wiring is accepted in this project**, in any
    workstream.
17. **Addendum 07's review verdict FAIL stands and pin 07 remains PRE-REVIEW.** No final selection, no
    seeds-for-the-look, no FREEZE and no look. The three missing mandatory comparators and the hard-coded withdrawn
    MDEs (erratum 02 §4) are unchanged by this determination and are additional bars.
18. **The pin-integrity PASS is accepted and credited.** 55 of 55 hash-matching, re-verified at 16:28:54Z with both
    runners' own `validate_codepin`, and the transitive `chemtox_arch_v2_pins.json` intact at 34 of 34. **The two
    earlier reviews reviewed a moving tree; this one did not**, and that was the point of commissioning it.

## Lesson

**Three of the four defects here are the same defect: a test that asks the source what the program does.** The
textual proof of wiring, the comment-sensitive F10 guard test, and the lead's own case-sensitive searches are one
failure wearing three costumes — and the sharpest instance is a test whose docstring names the very claim it fails
to check. Against it, the two findings that held up were both measured against *runs*: 286 reports with an empty
field, and six folds of row counts that agree three-by-three where the code says they are distinct. **Ask the
registry what happened, not the file what it says.**
