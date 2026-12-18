# M5 SENTINEL-Biota, round 3: lead determination on the addendum 26 review (2026-12-18)

**The FAIL is accepted. Three blocking defects, all in §5 and §8, none in the pinned code, and all cheap to close.**
Review `982aa80b08dfeb0ae04869e2d3d035c09b3d313ad96c2bc25246db00baf4e1d7`, 36,404 bytes, 0664. Addendum 26 staged at
`9ea533c29f8d4406…`, 16,221 bytes, 229 lines — **not in the repository**, consistent with its own §8 "Nothing is
installed".

## 1. B-1 is confirmed by the lead's own run, and it is the session's defining defect

1. **`count_tests.sh` refuses every file in the repository tree.** The lead reproduced it directly:

```
$ pytest tests/test_bioassess_f_final.py --collect-only -q
tests/test_bioassess_f_final.py: 24
$ ... | grep -c "::"
0
```

2. **The cause is one line of configuration.** `pyproject.toml:61` sets `addopts = "-p no:cacheprovider -q"`, so a
   `-q` on the command line makes the effective verbosity **`-qq`**, under which `--collect-only` prints a
   file-and-count summary instead of node ids. The script counts `::` and gets **0 on a file collecting 24**.
3. **The instrument cannot produce a count in the tree it exists to measure**, which means **every test figure a26
   quotes was obtained somewhere else**. That is the blocking part: not that the number is wrong, but that the
   artefact cannot reproduce its own evidence.
4. **This is the same defect family as every text misread this session**, and the sharpest instance of it: a tool
   parsing another tool's human-readable output, where a configuration file thirty lines long silently changes the
   format. The repair is to count node ids from `--collect-only -q --no-header` with `-p no:cacheprovider` and an
   explicit `-v`, or better, to stop parsing prose and use pytest's own collection API.

## 2. B-2: the exclusion guard is dead code, and repairing it exposes a second fault

5. **`--exclude` is never passed to pytest**, and the suite total is identical with and without it — `5 passed`,
   of which 3 belong to the supposedly excluded file.
6. **Line 82's `${#EXCL[@]:-0}` is a bash `bad substitution`**, so lines 82–92 never execute and the script still
   **exits 0**. The refusal that §5 calls "the generalisation the lead asked for" is **unreachable**.
7. **Repairing that one token exposes the next fault rather than fixing the guard:** it then prints
   `EXCLUSION VERIFIED: … contributes 0 collected tests` about a file contributing 3 of the 5 it has just printed,
   because the anchor `^$(basename)::` can never match node ids that begin `tests/`. **§5's own defect, reproduced
   inside §5's fix** — the second time this project has shipped a fix carrying the bug it was written to close.

## 3. B-3: §8 describes a repository that no longer exists

8. **All three of its assertions are false today**: a24's 288-file pin now **raises** on `bioassess_f_fdev.py` and
   `test_bioassess_r3_a22.py`; those two are 0444 but at mtime 2026-12-16 11:19:40, not their originals; and the pin
   in force is a25's row **`ac39b1f52e14`, 297 files**. The install instruction is spent — a25 is stamped and
   installed and the lanes have drained (`loop.log:1650`, `2026-12-17T05:23:29 seed_repl end: done 408, failed 0`).
9. **All of it was true when written and none of it is now.** Ruling `c45f2cdefd78` item 3(a) makes a stale
   description blocking, so it blocks — but this is a **text refresh**, not a code change, and it is the cheapest
   of the three.

## 4. What is sound, measured rather than assumed

10. **F-1 is stronger than a26 claimed.** Both forbidden mutations are killed — the sentence moved into
    `claim_suffix()` and the sentence attached to "Above, not robust" — each failing exactly 1 of 25, the new
    guard. **a26 claimed only the first.** An author under-claiming its own guard is the opposite of this
    project's usual failure and is recorded as such.
11. **R-2 was tested end to end on the live path, not against a retyped regex.** Real `cmd_register --dry-run`
    through chain head `_25`, two copies of the genuine 297-row a25 entry differing only in row order: **the pinned
    base ACCEPTS a false hash when the duplicate comes first** and refuses when it comes last; the staged base
    refuses both and names the path and both hashes. Because the chain shares the base module as `R`, the fix
    reaches `register` for all 31 registrars.
12. **No source-text-grep test anywhere, and no TabPFN re-entry** — the single `tabpfn_v2` token is byte-identical
    to the pinned file, manifests are clean, and `test_no_tabpfn_repo_wide.py` passes 7. The reviewer checked the
    dependency declarations, which is where it nearly got re-armed before.
13. **`assert_codepin` 297 of 297, re-verified by the lead after all of today's work**, including after the Orbit
    pin was written.

## 5. The cross-workstream hazard the reviewer found, which is the lead's doing

14. **The reviewer reports that the working tree acquired concurrent Orbit modifications during its review** and
    warns that "a Biota install here would be an install into a tree another workstream is editing." **That is
    correct and it is the lead's fault**: five agents were launched into one working tree with no coordination
    rule.
15. **Measured, the hazard did not materialise.** The two pins share **17 files** — `sentinel/core/*`,
    `sentinel/eval/*`, `sentinel/data/sources/hydrolakes.py`, `sentinel/models/orbit/split.py` and the package
    `__init__` files — but **none of the six Orbit-touched files appears in the Biota pin**, and `assert_codepin`
    still passes 297 of 297.
16. **RULING, because next time it will not be luck.** Those 17 shared files are a standing hazard: an edit to
    `sentinel/core/` or `sentinel/eval/` by any workstream breaks every other workstream's pin silently, and the
    breakage surfaces only at that workstream's next fit. **No workstream edits a file inside the shared core
    without the lead announcing it to every workstream whose pin covers it**, which the lead establishes by
    intersecting the live pins rather than by assuming. This is the same rule as this morning's cache-deletion
    announcement duty, applied to code rather than to data.
17. **No Biota install proceeds while another workstream is mid-fit in the tree.** The Orbit arms are on cards 1
    and 3 for roughly 2.5 hours; a26's install waits for them regardless of whether the file sets intersect.

## 6. Non-blocking findings, accepted

18. **M-6: a26's "51 passed" is 53** — 25 + 10 + 10 + 8, where the a25 set alone is 18 and f_final plus a25 is 43.
    **Neither reading produces 51**, so the figure is not a mis-sum of a defensible grouping; it is unsourced.
19. **M-1: §4's split is 9-on-missing-API plus 1-on-the-defect, not "8 (one test hits both)".** The claimed overlap
    does not exist.
20. **M-2: the 408 wording is still wrong inside the instrument whose own output disproves it** — the reviewer ran
    it: 408 of 408, cross-check 408 == 408.
21. **M-3 and M-4: the three instruments and the new test file are in no pin.** Consistent with the a25 finding
    that a pin detects change rather than preventing it, and recorded for the same reason.
22. **M-5: a crash is reported as a refusal (exit 3) despite the comment claiming otherwise**, and **L-4: the
    `live:` line prints `0\n0`** because `pgrep` prints 0 *and* exits 1, so `|| echo 0` doubles it.

## 7. Declared limitations, and why declaring them matters

23. **The a26 registrar and the Pinned files table do not exist** — both are generated at install — so **the
    successor wiring is UNREVIEWED, not passed.** It must not be read as cleared by this review.
24. **L-1's "6 lanes as 12-13" is now unmeasurable**, the lanes having finished, and "Section 11" is not in
    `docs/`. **A declared limitation is cheap for the lead to close and an undeclared one is a static judgement
    wearing a dynamic one's authority** — the same point that made the Orbit dry-run limitation a 25-second fix
    this afternoon.

## 8. Order

25. **a26 is NOT stamped.** Fix B-1, B-2 and B-3; the first two are instrument defects and the third is a text
    refresh. Re-review is required for B-1 and B-2 because both are guards, and **a guard whose repair the author
    verifies with the same broken instrument is not verified at all.**
26. **Nothing in the pinned code is implicated.** `bioassess_f_final.py` stays `c4265208eae492c2` at 0444, the a25
    pin stands at 297 files, and no fit or lane result is affected.

## Lesson

**The addendum's test counts were honest and its instrument could not have produced them.** B-1 is not a wrong
number — it is an artefact that cannot reproduce its own evidence, defeated by a `-q` in a configuration file it
never reads. Across this session the same shape has now appeared in a matcher satisfied by its own comment, an AST
test defeated by its own docstring, a registrar reading a table header as data, two case-sensitive needles, a proof
test comparing source positions, and now a test counter parsing a verbosity-dependent summary. **Every one of them
asked a tool what another tool had printed.** The repair is never a better parser; it is to ask for the object
instead of its rendering.
