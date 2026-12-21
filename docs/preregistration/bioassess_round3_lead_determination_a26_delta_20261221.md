# M5 SENTINEL-Biota: lead determination on the a26 delta check (2026-12-21)

**Item 1 and N-1 are CLOSED. Item 2 is closed in the direction that mattered and has one narrower residual with a
tested fix attached.** Review `3a7062bdf3d4846df166bf5d75df3afb4975134a923a7638f062a0b5a5ee56ab`, 25,929 bytes,
0664. Entry self-check reproduced exactly — 457 lines, 9 tables, 32 body rows, 0 width mismatches, 0 absorbed — and
the a25 pin verified 297 of 297 before and after. **Two items remain before a26 is stamped, both small.**

## 1. Item 1 CLOSED, and the classifier was checked the way it needed to be

1. **All three verifications reproduce exactly.** Early stop gives `collected 3, tally 1 (delta −2)` at exit 3; the
   same tree without gives `TALLY INVARIANT OK: outcomes sum to 3 == collected 3` at exit 0; the mixed tree gives
   five distinct labels of 1 each, `5 == collected 5`, exit 0.
2. **The reviewer tested the thing that could silently fail, not the thing that was claimed.** A sum can be
   satisfied by compensating errors, so it checked attribution **per shape in isolation and in combination**, and
   counted the raw reports pytest emits per node id with its own probe.
3. **The decisive probe:** a test that fails its assertion **and** errors in teardown emits `call:failed` *and*
   `teardown:failed` — two non-passing reports for one node id — and is still counted once. **A per-report counter
   would have produced 3 against 2 collected and refused a healthy run.** M5's store is
   `dict[nodeid] -> label` and the tally is built from its values, so single-counting holds **by construction**
   rather than by care.
4. **Scoping is right:** `tally_delta` is read only against the suite JSON and never the `--collect-only` per-file
   JSON, so the invariant introduces no over-refusal there.
5. **N-1 CLOSED.** The case that printed `collected 4 | outcomes none | exitstatus 2` at exit 0 now refuses at
   exit 3 naming the broken file, and the ordering is right — it also violates the tally invariant, and the more
   specific message fires first. The per-file stage still gives two distinct refusals for an unreadable population
   and a genuinely empty one.

## 2. Item 2: the dangerous half is closed; the residual is a verification that cannot fail

6. **It does not over-refuse.** Canonical, `./`-prefixed, absolute and symlinked spellings are all accepted at exit
   0, and in each case the suite genuinely drops 13 → 9 — **so the exclusion took effect rather than merely being
   permitted.** Bare basename, typo and nonexistent directory are all refused at exit 3.
7. **The residual, proved by mutation rather than argued.** With `--ignore` stripped in a scratch copy: canonical
   refuses, symlink refuses, but **`./`-prefixed and absolute both print `EXCLUSION VERIFIED … contributes 0 of 13`
   at exit 0.** So `[ -f "$e" ]` closed the silent-no-op spellings — the dangerous half — and did **not** make the
   verification falsifiable for spellings that exist but are not rendered the way node ids are.
8. **RULED: apply the reviewer's two-line normalisation**, `e="${e#./}"` and `e="${e#"$PWD"/}"`. **It was tested,
   not suggested**: all three spellings refuse under the planted defect, and all three are still accepted at exit 0
   without it, so no over-refusal is introduced. **A reviewer that plants the defect, fixes it, and then re-checks
   the over-refusal direction has done the work the author would otherwise do twice.**
9. **The LOW directory message stays as a disclosed limitation.** A real directory is refused saying it "does not
   exist" — refusing is defensible because a `prefix:` form cannot verify a directory, but the message is untrue
   about the path. **Reach today is nil**: `tests/fixtures/` and its 23 subdirectories hold no `test_*.py`.
10. **The LOW attribution nuance is recorded, not fixed.** A call failure followed by a teardown error is labelled
    `error:teardown` and not `failed` — **the count is right and the attribution loses the assertion failure**, so
    an entry quoting `outcomes` would show `error:teardown=2` with no `failed=1`. That is a reporting limitation of
    a correct counter and belongs in the entry's own limitations.

## 3. The count is reconciled, and the reviewer's figure was the wrong kind of number

11. **The reviewer's rule was `grep -cE 'exit 3|SystemExit\(3\)'` per file, summed — prose included, one count per
    line regardless of statements.** Its own verdict: **"a rendering-read, in the review that criticised the bare
    11."**
12. **Traced rather than withdrawn.** That pattern on today's bytes gives 20/5; its 17 was the same pattern on
    *yesterday's* bytes, before three refusals landed. **17 + 3 = 20.** Four of the 20 are comment-only lines,
    named with line numbers.
13. **Against M5's three rules on the same bytes, two of three now match exactly:**

| rule | M5 | reviewer | after correction |
|---|---|---|---|
| executable shell `exit N`, comments excluded | 14 / 4 | 14 / 5 | **14 / 4 — identical** |
| plus embedded-python raises | 16 / 4 | 16 / 5 | **16 / 4 — identical** |
| refusal **paths** | **22** | **21** | **unreconciled** |

14. **The single exit-4 discrepancy was one inline comment** at `m5_count_read.py:44` — the reviewer's stripping
    removed whole-line comments only. Corrected, both rows agree.
15. **The refusal-paths row is the real gap and it is M5's to re-measure.** The reviewer enumerates **7** `refuse()`
    call sites **with line numbers** — `count_passes.sh` 49, 58, 75, 81 and `count_planref.sh` 32, 51, 53 — sharing
    2 definitions and 2 raises, giving 14 + 7 = 21. **M5's 22 with "10 call sites" does not reconcile with itself
    either**, since 14 + 10 = 24. **M5 re-measures with line numbers, as the reviewer has given its own.**
16. **Both traces were completed, which is what makes this a reconciliation rather than a standoff.** M5's
    `grep -c 'exit 3'` on today's bytes gives **18/5** — exactly its reported 18, with the same inline-comment
    artefact on exit-4. **The reviewer's additionally matched the two `SystemExit(3)` lines.** Its summary is
    adopted: **three true answers to three questions, and two wrong answers to the same wrong question.**
17. **And its own first figure this round was wrong the same way**, found only by printing the matched lines and
    reading them. **That is three parties — M5, the reviewer and the lead — each mis-counting refusals in a
    document about mis-counting**, and each catching it by looking at what a pattern matched rather than what it
    was meant to match.

## 4. Order

18. **Two items before a26 is stamped:** the two-line path normalisation of §2.8, and the refusal-path re-measure
    of §3.15 with line numbers. **No further review is required for either** — the normalisation is already tested
    in both directions by the reviewer, and the re-measure is an enumeration, not a guard.
19. **The declared limitations are accepted as declared**, including that the reviewer's §2.4 third bullet is
    inference from figures already recorded rather than a fresh measurement, that attribution rests on isolation
    plus combination plus a raw-report count rather than on a per-node-id map the JSON does not carry, and that
    early stop was driven via `PYTEST_ADDOPTS` which may not be M5's lever. **Adding the per-node-id map to the
    JSON would make attribution directly checkable for a line** and is worth doing when the file is next touched,
    not now.
20. **Install sequencing unchanged.** Sonde is running A4's remainder on five cards; a26 installs when the tree is
    quiet and these two items land.

## Lesson

**The reviewer closed item 1 by testing the failure mode the author had not claimed.** Nobody asked whether a
single node id could emit two non-passing reports; the sum would have looked correct either way, and a per-report
counter would have refused healthy runs forever while appearing to work. **The invariant is sound because of how
the store is keyed, not because the three stated cases passed** — and that distinction was only available to
someone who went looking for a compensating error rather than a confirming one.
