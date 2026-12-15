# M5 SENTINEL-Biota, round 3: lead ruling on re-check 2 of addendum_24 (2026-12-15)

**Source:** `docs/preregistration/reviews/bioassess_addendum24_recheck2_20261215.md`
(`f6598242aac064aee322ef4d8581dbffe28a78cefa90a4e365f6ed53432cd9e7`). **PASS on D9 and D5.** The window held: the
reviewer computed the four hashes at open (07:46:29), immediately before writing the verdict (07:51:33) and again
before sending (07:53:28), all three agreeing, and it recorded every time — the rule adopted in erratum row
`1f17ef176e16`, applied on its first use.

## 1. D9: the reviewer refuted M5's self-criticism, and it is right to

M5 reported that "the inline-pop direction is closed structurally by the `dropped` equality and is not exercised by
any test." The reviewer **tested that claim instead of accepting it**, applied the inline pop, and captured the
*full* failure list rather than the first line: **two tests fail**, both on the writer's own guard at
`bioassess_f_freeze_candidate.py:364`. Every test that builds an honest record exercises the guard, because an
over-popped copy makes the honest build refuse — the ordinary way an over-strict invariant is covered.

1. **The `scan_copy()` refactor is NOT required.** The property is covered. Adding a seam to a frozen, pinned writer
   for an already-covered property carries its own risk. M5's structural point — no named seam, so no *targeted*
   test is writable — is a correct account of why it could not write one; the inference that nothing covers it was
   wrong.
2. **Both agents acted correctly here and it is recorded.** M5 handed over the analysis rather than a conclusion,
   and refused to refactor a frozen file to win the point. The reviewer refused to accept a self-criticism at face
   value and checked it, and read the whole failure list rather than its first line. **An author's own account of
   its weakness is evidence to test, not a finding to adopt.**

## 2. D5 is closed behaviourally

`test_a24_artifacts_block_really_lists_the_novelty_records` calls the real `artifacts_block()` and asserts each
record is a key with its stamped sha. Dropping the records fails both the old source assertion and the new test.
Incidentally this proves `artifacts_block()` now succeeds against the live tree, so every artefact it requires
exists — including the three `look_comparators_<track>.json` that were absent when a21a was reviewed.

## 3. The three findings outside that scope

3. **(a) The entry is stale against the test file — BLOCKING, and it must be fixed before registration.** The entry
   says the test file "holds 9 tests" with "8 of the 9" failing on the a23 tree, and reports "320 passed, 10
   skipped". The file now holds **11** and M5's run on the frozen bytes reports **322**, because M5 added two tests
   at 07:43:00 after writing the entry at 07:39:05. The *reasoning* about the non-discriminating test survives and
   is kept; the counts do not describe the staged bytes and an entry may not misdescribe the bytes it registers.
   This is the same class of staleness as the reviewer's own earlier fault, from the same cause: **a figure written
   before the thing it counts stopped moving.**
4. **(b) The erratum must be added to the code pin — REQUIRED.** `bioassess_r3_register_codepin_24.py` adds only
   addendum_23, the signature-clause ruling and the novelty pass to `R.GOVERNANCE`. The erratum
   (`8d325480…`, row `1eab9fdf3377`) cannot be inherited, since it was stamped after a23 was registered. So
   `novelty_block` hash-checks it and it enters artifacts, but `assert_codepin` does not cover **the document that
   authorises the one permission this entry grants**, though it covers the ruling that document corrects. The lead's
   requirement was that it be hash-pinned like the pass and the ruling; in the code pin it is not. One line closes
   it.
5. **(c) The findings table numbering (7, 8, 9a, 9b, 9) is corrected while there.**
6. **The debris file is deleted before registration.** `a24_stage/cpu`, 2 bytes containing `ck`, mtime 07:50:19.
   The lead confirmed its size, content and mtime. Unpinned, absent from the registrar lists. The reviewer reported
   it because the window is a lock, which is the correct standard even for shell debris.

## 4. Scope: `M5_round3_plan.md`

7. **It is not in the reviewed set**, as the reviewer established from the pinned file lists of `f0e8bffb9171` (277
   files) and `788d1c08fe98` (282): the only `docs/plans/round3` entries pinned are the three `LEAD_RULING` files,
   and registrar_24 does not add it. The staging copy is byte-identical to the repository copy at
   `19931f223df8d071`. Its 07:39:19 change carries backlog items 7, 8 and 9 — the substring-scan lesson with its
   name-the-location corollary, "patch where the value is built", and "a test that passes on both trees
   discriminates nothing".
8. **No diff is available and that is a gap, not a finding.** The reviewer's newest prior copy is from 12-09, so the
   07:39:19 change cannot be verified against what preceded it. **M5 records the plan's sha in the entry's staging
   record** so that a future change is diffable. The plan is not promoted into the code pin this round: it is a
   working document, it governs no claim, and pinning it now would freeze a backlog that is meant to grow.

## 5. Order

9. A **fresh window** for (a), (b) and (c) and the debris deletion. Nothing else is touched. Then a third re-check
   confined to those, with the hashes computed immediately before the verdict as this one did. Then the lead
   recomputes all four shas against disk, re-pins `bioassess_f_final.py` and stamps addendum_24. Then the freeze
   candidate. The code is not installed while a replicate lane is mid-segment.
