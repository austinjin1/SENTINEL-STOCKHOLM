# Independent review: M5 SENTINEL-Biota round 3, STAGED code-pin entry addendum_24

**Date:** 2026-12-15, 06:45–07:35 EST (times from `date` on the host).

**Reviewer:** the independent reviewer of addenda 10–23. I wrote none of the code or documents under review.

**Read-only.** Only this file was written. Tests, mutations and probes ran in scratch copies (`tree24`, `tree24.mut2`) under the CPU rule, never on repository files. No registry row was written, nothing was fitted, no French test-block label was read, and no stamped file was touched.

**Governing records, read in full:** the lead's novelty pass (`35c783661ba2…`, stamp row `5aca0a17e7da`), the signature-clause ruling (`f361e3d1b751…`, row `123a88bd5ed9`) and **its erratum** (`8d325480e2d7…`, row `1eab9fdf3377`), which the brief did not mention and which directs the reviewer to treat the T-2 exemption as the primary attack surface.

**Object:** `sentinel_runs/bioassess/round3/a24_stage`, not yet installed. The seven staged files match M5's list byte for byte. The rebase is real: addendum_23 is row `788d1c08fe98` (282 files, pinning `final` `1812d5ce…` and the writer `0f43a52b…`) and is stamped `807ea5665787`; the staged tree builds on those bytes. 39 passed on my tree.

## Verdict: **PASS WITH CONDITIONS**

The wording change is sound and genuinely wording-only. Three conditions: one is a referral the ruling itself requires, one is a stamped record the entry does not carry, and one is a runtime guard no test reaches.

## 1. It really is wording only

The diff to `bioassess_f_final.py` touches two constants, adds three, adds `barred_hits`, and changes two f-strings. Nothing in the decision chain moves, and each guard I could think to loosen is pinned:

| Mutation | Verdict |
|---|---|
| **B8** the clause trigger loosened from `> 0` to `>= 0` | **killed** |
| **B9** SESOI widened 0.02 → 0.03 | **killed** |
| **B10** the region-unit minimum lowered 6 → 4 | **killed** |
| **B11** the F11 switch-identity refusal removed | **killed** |
| B1/B2 either clause reverted to the stamped original | killed |
| B3/B4 the prior-art sentence dropped from the SOTA or the first-in-class label | killed |
| B5 the DOI dropped from the sentence | killed |
| B12 the sentence moved after the claim suffix | killed |
| B6 the barred scan made case-sensitive | killed |
| B7 a phrase dropped from the barred list | killed |

The clause is still added only on `_finite(switch_ci_low) and switch_ci_low > 0`, and `SEEDS == (0, 1, 2)`, `ALPHA == 0.05` are unmoved. The new wording is strictly narrower than the stamped original, so it cannot make a label easier to earn, and the ruling's two strings are reproduced verbatim, including their trailing periods. The prior-art sentence matches the ruling's blockquote word for word and precedes the claim texts on every first-in-class and state-of-the-art label, earned clause or not.

## 2. The T-2 exemption, the primary attack surface

**Sound, and equality pinning is the right instrument.** It converts the exemption into two fixed strings rather than a pattern that could grow:

- the exempt fields are enumerated in one place, `T2_EXEMPT_FIELDS`, and the test pins that tuple by equality — **widening it by one field is killed (C2)**;
- they are **removed** from the scanned copy, not masked, so nothing can hide behind them;
- they are pinned by equality to `T2_PROHIBITION` and `BARRED_WORDING` — **filling the prohibition field with a claim while leaving the constants alone is killed (C3)**;
- a barred phrase planted in any other novelty field is caught, and the barred list is matched case-insensitively.

One residual, inherent to any exemption and acceptable: the *content* of `T2_PROHIBITION` is unscanned, so the prohibition sentence could in principle be rewritten into a claim and still satisfy equality. That requires editing the pinned file, which brings a new entry and this review again, and the test additionally asserts the sentence contains "NOT claimed as novel architectures". I would not spend a guard on it.

## 3. The stamped files are untouched, and the real protection is the pin

`bioassess_round3_route.md` (`2d6c19e3…`) and `bioassess_round3_amendment.md` (`40338044…`) are **code-pinned in the addendum_22 row** `f0e8bffb9171`, and their current hashes match, so `assert_codepin` — which every stage calls through `guard()` — enforces byte-identity on each run.

On M5's question whether the comparison can pass against an edited file: **the test alone can.** It asserts only that the clause is present in the collapsed text and that the mode is 0444, so an edit elsewhere in either file would pass it. That is not a defect, because byte-identity is enforced by the registry pin, but the test should not be read as establishing it. I confirmed the collapsed comparison is necessary rather than lax: in `route.md` the clause is genuinely line-wrapped and does not appear on any single line, so a literal grep misses it — the ruling's claim that both stamped files carry the clause verbatim is correct.

## 4. "Above, not robust" (M5's question 4)

**I agree with leaving the sentence off**, and so read T-1 the same way the lead does. T-1 bars wording that asserts priority; "Above, not robust" asserts that the candidate beat its comparator without meeting the robustness conditions, which is a performance statement, not a priority one. The amended C4 test restricts the assertion to First-in-class and SOTA, matching ruling item 4 exactly.

## 5. A second stamped string that T-2 reaches — refer it up

`docs/preregistration/bioassess_round3_amendment.md`, line 69, carries the table header:

> `| Track | C-single (novel model) | C-ens (ensemble, second candidate) |`

**"novel model" is the first phrase on the ruling's own barred list**, in a stamped governing file. It is not emitted in any label or in the candidate record, so a24's guards are not wrong and nothing it writes is affected. But ruling item 8 is explicit that a second clause reached by T-1 or T-2 is referred up and not fixed by M5. This is that case, and it should reach the lead before the freeze. M5's sweep missed it, I think because the phrase sits in a markdown table header rather than in prose or code.

## 6. The stamped erratum is not carried by the entry

The erratum (row `1eab9fdf3377`, 2026-12-15T12:18:40Z, sha `8d325480e2d768d33d8097ceaa95264b9d764c834a7384ce175264ad66add6dc`) is the authority for the exemption this entry introduces, and item 5 of the ruling is to be "read subject to" it. It is cited **nowhere**: not in the entry document, not in `NOVELTY_RECORDS`, not in `stamp_rows`, not in the tests. The candidate would therefore hash-pin the pass and the ruling but not the correction that makes its own T-2 guard lawful, and a changed erratum would pass unnoticed where a changed ruling would not.

The test currently pins its absence (`set(nb["records"]) == {pass, ruling}`), so adding it is a deliberate change to both the writer and that assertion.

## 7. Three runtime guards no test reaches

| Mutation | Verdict | Reading |
|---|---|---|
| **C1** the T-2 record scan in `build` disabled | **survives** | **A genuine gap.** The test reimplements the scan over `novelty_block()`'s output and never calls `build` — the same shape as the addendum_23 key-set test, which this entry's own docstring cites. The guard does work when reached: injecting "first to combine" into a non-exempt novelty field makes `build` refuse with the right message. One build-level test closes it. |
| **C5** the novelty records dropped from `artifacts` | **survives** | They are in the list, but nothing asserts it, so the docstring's "and in `artifacts`, so a changed novelty record fails `verify_artifacts`" is half-enforced. One assertion. |
| **C6** the four-string claim scan disabled | **survives** | **I would not require this one.** Its inputs are constants in the pinned file, which the test already asserts clean directly, so the guard is redundant belt against a state only a pinned-file edit can create. Unlike C1, whose input is assembled at runtime from many sources and can go wrong with no code edit. |

C2, C3 and C4 (the hash check on the novelty records) are killed.

## 8. A correction to my own first run

My first mutation run reported 15 kills that were **artefacts of my own harness**: it `chmod`ed the scratch tree writable, which made the 0444 assertion in `test_a24_the_stamped_route_and_amendment_files_are_not_edited` fail in every mutant regardless of the mutation. I noticed because every verdict named the same test, restored 0444 on the four stamped documents in the mutant tree and re-ran. Every verdict in this review is from the corrected run. It is the same class of error I have been reporting in others' tests, and it is worth recording as such.

## 9. Conditions

1. **Refer the amendment's "novel model" header up to the lead** (§5), under ruling item 8. Not a code change and not M5's to fix.
2. **Carry the erratum** (§6) in `NOVELTY_RECORDS` and `stamp_rows`, read item 5 subject to it in the entry, and adjust the assertion that currently pins its absence.
3. **Close C1 with a build-level test** (§7), and add the C5 assertion beside it.

Nothing in the wording change, the eligibility chain, the exemption's construction or the stamped-file handling needs to change.
