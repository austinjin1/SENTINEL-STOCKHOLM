# M5 SENTINEL-Biota: lead determination on the B-1/B-2 re-review (2026-12-21)

**B-1 is CLOSED. B-2 is NOT, by one line.** Review `0450a25023997a5a3eaa48c359687cf70ce8684236bb07237e0dd4f053654434`,
35,577 bytes, 0664. a26 staged at `ff2e05a138f42b46…`; the a25 pin re-verified 297 of 297 before and after.
**A26 is not stamped**, and the remaining work is four narrow items, one of which closes two findings at once.

## 1. B-1 is closed

1. **The instrument now measures its own tree:** `24`, `8`, and `collected 425 | failed=3, passed=412, skipped=10`
   — summing to 425 — at exit 0.
2. **The regression that mattered holds.** A real file is **not** refused, while an empty file and a broken import
   give **two different refusals**. That was the point: the old form refused everything, so "it counts something"
   was never the test.

## 2. B-2 is NOT closed — one residual, and it is B-2(c)'s own shape

3. **`--ignore` does reach pytest**, closing three ways: 425 → 401, the victim contributing 0 of 401, 412 − 391 =
   21 passes + 3 failures = 24, and `exitstatus` 1 → 0 confirming all three failures were in the victim. **The
   guard's negative branch kills a planted mutant** — strip `--ignore` and it refuses with "4 of its tests are in
   the collected set", exit 3.
4. **The residual: `--exclude` paths get no `[ -f ]` validation, unlike named files.** A bare basename leaves the
   suite at its full count and still prints `EXCLUSION VERIFIED … contributes 0 of 12` at exit 0.
5. **That is B-2(c)'s shape on the exact spelling B-2(c) was about.** The original defect was an anchor that could
   never match a node id beginning `tests/`; the repair fixed the matching and left the *path* unvalidated, so a
   mis-spelled exclusion still reports success. **A guard that cannot distinguish "excluded nothing because the
   file contributes nothing" from "excluded nothing because the path does not exist" is reporting the wrong one.**

## 3. M5's two doubts, both answered, both better than the lead would have asked

6. **Doubt 1, the hook — a live hazard, inert here for measured reasons rather than luck.** Tested across six hook
   positions in twelve conditions. M5's history reproduces on a controlled population: `modifyitems` sees 12 where
   4, 6, 1 and 11 run. **`collection_finish` matched what actually ran in 11 of 12**, including `-k`, `-m`,
   `--deselect`, `--ignore`, a reordering plugin, a `modifyitems(trylast)` deselection and one *growing* the item
   list. It breaks in exactly one way: a plugin mutating `session.items` inside `collection_finish`, where M5's
   recorder runs first — hostile shrink records 12 and runs 10, grow records 12 and runs 13.
7. **The exposure is enumerated rather than dismissed: `anyio` is loaded and does mutate `session.items` in that
   hook.** It is inert because only `asyncio` is available, so its expansion is one-for-one, and the repository has
   no `anyio`-marked async test. **Two measured reasons, either of which could change.**
8. **Doubt 2, independence — the premise was slightly off in M5's favour, and the answer is split.** The two sides
   are separate `subprocess` invocations measuring **different quantities**, collected against executed, so they
   **can** disagree: 3 of 3 constructed cases did. **But 2 of 2 collection-level faults were invisible** — a
   `conftest` `collect_ignore` and a `conftest` `modifyitems` deletion each moved both sides identically, and the
   check said AGREE on a wrong number.
9. **So the cross-check is independent with respect to rendering — which is what B-1 was about — and with respect
   to collection-versus-execution divergence, and NOT independent with respect to collection itself.** No
   `conftest.py` exists in the repository, so there are zero instances today. **This is exactly the answer M5 asked
   for and could not give itself**, and it is more useful than a yes.

## 4. RULING: four items, and one assertion closes two of them

10. **Add the tally invariant: refuse unless the outcome tally sums to `n_collected`.** The reviewer verified it
    sound against a tree mixing pass, fail, skip, setup-error and teardown-error. **It closes N-1 and bounds doubt
    1 at the same time, and it would have refused the original 4,470 on its first run.** That is the item to do
    first.
11. **Validate `--exclude` paths with `[ -f ]`, as named files already are.** One line, and it closes B-2.
12. **Fix N-3, which is the worst of the minor findings.** `m5_count_plugin.py:12` and `verify_count_tests.py:9`
    both document `pytest_collection_modifyitems` as the hook in use — **the rejected one**. A reader auditing the
    hook from the prose audits the defect. **Documentation that describes the bug the code no longer has is worse
    than no documentation**, because it invites a correct implementation to be "fixed" back.
13. **Correct the stale §5 sentences.** "All 11 refusal paths now exit 3" measures as **17 exit-3 and 5 exit-4
    sites**, and the `count_tests.sh` row still says "no pass/fail summary" while omitting the new
    collection-error refusal — so the sentence contradicts the M-5 disposition two sections later and
    **understates its own fix**.
14. **N-2 needs no action** — `PYTEST_ADDOPTS` still reaches pytest but fails safe, and the reviewer says so.
15. **Re-review after these is a FOCUSED DELTA CHECK, not a third full pass:** the tally invariant and the `[ -f ]`
    validation only. The reviewer has now characterised the hook space and the independence question thoroughly
    enough that re-opening them would be re-work.

## 5. Instrument 4 is accepted

16. **It reproduces the lead's count on bytes the reviewer reconstructed itself** — `head -c 27559` →
    `46953cf900e8a690…`, then 376 lines, 8 tables, 35 body rows, 0 absorbed, with the per-table breakdown summing
    to 35.
17. **Against an independently written GFM oracle the splitter agrees on 9 of 10 rows**, including the exact
    `pgrep … \|\| echo 0` row that produced the original false positive, **while still counting a raw `||` as four
    cells — so the escape fix has not blunted it.** The positive control fires.
18. **The single disagreement is `\\|`** — an escaped backslash before a live separator — which under-counts, so it
    fails toward a false positive again, with **zero occurrences across all 32 addenda.** Accepted as a disclosed
    limitation, not a defect to fix.

## 6. The reviewer hit this entry's own fault class twice, and said so

19. **It read `sed`'s exit status through a pipe, and ran a confirmation `grep` that silently matched nothing
    because `$WORK` expanded in its command line.** It re-measured without the pipe and diffed rather than trusting
    the grep. **That is the fifth and sixth instance today of an instrument's own invocation corrupting its
    result**, and the first two reported by a reviewer against itself mid-review.
20. **Its wait-watcher was enumerated per standing note `ff1e7a106609`**, with the background-task notification as
    the second channel covering the silent-death direction. **The note is being used as intended within hours of
    being written.**

## Lesson

**The reviewer's best contribution was to answer a question in a way its author could not: "independent" turned out
to have three meanings, and the cross-check satisfies two of them.** Rendering, yes — which is what B-1 was about.
Collected-versus-executed, yes. Collection itself, no, and two constructed faults were invisible to it. **M5 asked
whether its check was genuinely independent and the honest answer was neither yes nor no but a decomposition** —
which is the only form of answer that tells you what the check still cannot see.
