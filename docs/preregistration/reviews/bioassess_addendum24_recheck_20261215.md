# Independent re-check: M5 SENTINEL-Biota round 3, STAGED addendum_24, conditions 1–3

**Date:** 2026-12-15, 07:38–07:50 EST (times from `date` on the host).

**Reviewer:** the author of `bioassess_addendum24_review_20261215.md`. **That review is not edited here.** The lead stamped it at `70620e472d75c753…` in row `7c9dac30a036`, so appending to it would break the stamp; this re-check is a separate file, as the earlier verify files are.

**Scope,** as the lead's ruling (`bioassess_round3_lead_ruling_a24_review_20261215.md`, row `7c9dac30a036`) confines it: the erratum (my condition 2), the build-level scan and the artifacts assertion (my condition 3), and the referral (my condition 1). C6 is not required, on my reasoning, which the ruling accepts.

**Read-only.** Only this file was written. Tests and mutations ran in scratch copies under the CPU rule, with the mode bits of the mutated tree restored to 0444 on the five stamped documents — the harness fault from my first a24 run, now recorded as a standing rule in the ruling's §4.

**Bytes:** `final` unchanged at `c4265208…`; writer `e94383006f35a3…`; tests `fc33b2a0a1dee2…`; entry `60a0cfb7d06b6e…`. All match M5's list.

**Counts, M5's corrected ones, verified:** the a24 file holds **9** tests; on the stamped addendum_23 tree **8 fail and 1 passes**, and the one that passes is the stamped-file test, which asserts a property true of both trees. 41 passed on my tree across the three touched test files.

## Verdict: **PASS**

All three conditions are closed. One small addition is worth making, and one note on how a kill is obtained; neither blocks registration.

## 1. Condition 2, the erratum: closed

It is in `NOVELTY_RECORDS` at the stamped `8d325480e2d768d33d8097ceaa95264b9d764c834a7384ce175264ad66add6dc`, so it is hash-checked by `novelty_block` and enters `artifacts`; its row `1eab9fdf3377` is in `stamp_rows`; and the candidate now carries `t2_scan_exemption`, naming the two fields, the authority and the rule. The assertion that pinned its absence was changed in the same staging.

| Mutation | Verdict |
|---|---|
| **D1** the erratum dropped from `NOVELTY_RECORDS` | **killed** |
| **D2** its pinned sha altered | **killed** |
| **D3** its stamp row dropped | **killed** |

## 2. Condition 3, the build-level scan: closed

`test_a24_the_build_level_record_scan_refuses_a_barred_phrase` calls `build` and patches `novelty_block`, which is where `build` constructs that block — M5's own account of the bug in their first attempt (poisoning `candidates_block`, which `build` then overwrote, so the test passed while testing nothing) matches what the code does, and the fix is in the right place.

| Mutation | Verdict |
|---|---|
| **D4** the build-level record scan disabled (my C1) | **killed** (was surviving) |
| **D5** the novelty records dropped from `artifacts` (my C5) | **killed** (was surviving) |
| **D6** the exempt-field equality check disabled | **killed** |
| **D7** `T2_EXEMPT_FIELDS` widened by one field | **killed** |
| **D8** the referral record made to **quote** the barred parenthetical | **killed** |

**D8 is the positive control that matters.** It confirms M5's account: planting `"(novel model)"` into the referral record trips the record's own scan. Describing the parenthetical instead of reproducing it is therefore not stylistic — it is what keeps the record lawful under its own guard, and the guard is what caught M5 quoting it.

## 3. Condition 1, the referral: correctly recorded

I verified the record's factual claims against disk rather than reading them:

- `bioassess_round3_amendment.md` is pinned at `40338044…` and `bioassess_f_comparators.md` at `d65724d0…`, both in code-pin row `f0e8bffb9171`, and **both match the files on disk**. Neither is edited.
- The user's instruction at `bioassess_f_comparators.md:117` is unaltered.
- The record **names the location and describes** the amendment's parenthetical without reproducing it, as the ruling requires, and it carries the supersession, the eighteen-day precedence, the track-not-a-claim point, the scan scope and the lead's 27-hit sweep, citing row `7c9dac30a036`.
- The scan is not extended to stamped governing files, which is right for the erratum's own reason.

## 4. One addition worth making, and one note

**D9 survives: the scan can be narrowed outside the enumerated list.** Adding an inline `scanned["candidates"]["novelty"].pop("t2_stamped_descriptors", None)` to the scan removes the new referral block from scanning, and nothing fails. This is a different hole from D7: widening `T2_EXEMPT_FIELDS` is caught because the tuple is pinned by equality, but popping a third field inline bypasses the list altogether — the exact property the erratum's design turns on, "enumerated in one place, and nowhere else".

The fix is one word: add `"t2_stamped_descriptors"` to the loop that already poisons `fic4_s1_finding`, `withdrawal_condition` and `t1_mandatory_sentence` and expects a refusal. That asserts the scan's coverage of the new block behaviourally, and kills D9. It needs an edit to the pinned writer to exploit, so it is not a blocker.

**How D5 is killed.** By a source assertion, `assert "*(paths.REPO_ROOT / p for p in NOVELTY_RECORDS)," in src`, plus a real per-record hash check — not by executing `artifacts_block`. The comment above it describes a behavioural intent ("the real function is read with only its file list stubbed down to the novelty records, so the hashing is the real one") that the implementation does not carry out. The per-record hash check is real, and the records are independently checked in `novelty_block`, so the coverage is adequate; but for consistency with the standard applied to C1, the behavioural version is three lines: call the real `artifacts_block` with its file list stubbed to the novelty records and assert the three paths are keys of the result.

## 5. Conclusion

Conditions 1, 2 and 3 are closed, verified by my own mutations with the harness fault corrected. The entry now also states in terms that the stamped-file test checks presence and mode only and that the pin is the enforcement, which is what I asked for. The two items in §4 are improvements, not conditions: addendum_24 may be registered and the re-pin may proceed from these bytes.
