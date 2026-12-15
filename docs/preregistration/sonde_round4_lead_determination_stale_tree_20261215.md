# M1 SENTINEL-Sonde, round 4: lead determination on the reported test failures (2026-12-15)

**The carried item.** Since the round-3 close-out the lead has carried "M1 to report on the two failing test files,
`test_sonde_r3_prefetch` and `test_sonde_v2`", from a full-suite run inside an independent reviewer's tree. It has
sat on the round-4 list as a possible regression in pinned code.

**It is not a regression. The failures were measured against superseded code in a week-old tree.**

## 1. What M1 ran, read-only, in scratch copies on `/shared/data03`, CUDA hidden, nice 15, one pytest at a time

| Target | Result |
|---|---|
| Current repo, `tests/test_sonde_r3_prefetch.py` | **4/4 pass** |
| Current repo, `tests/test_sonde_v2.py` | **67/67 pass** |
| Current repo, the 8 reported failures + `test_hydromet_r4_rsdc.py` first | **10/10 pass** |
| Copy of the reviewer's tree, the 5 `test_sonde_v2` failures alone | 5/5 pass |
| Copy of the reviewer's tree, prefetch then those 5 | 9/9 pass |

`test_hydromet_r4_rsdc.py` sets `torch.use_deterministic_algorithms(True)` globally and never resets it — the only
such global setting among today's tests — and M1 checked it explicitly. **It is not the cause.**

## 2. The tree, verified by the lead from disk

`scratchpad/recheck/tree21`, directory dated **2026-12-08**, created for a bioassess mutation review (`mut21b.py`)
with the full suite appended at the end of that run. The lead compared it against the repository:

| File | tree21 | repository |
|---|---|---|
| `sentinel/models/sonde_r3/train_hx.py` | `8dbdbe29c8bd55f8` | **`0b7d91877187cbb3`** |
| `tests/test_sonde_r3_prefetch.py` | `68f70284b39a6459` | **`24a2da9bbdf04393`** |
| `sentinel/models/sonde_r4/` | **absent** | present |

So the prefetch result in that session exercised **entry-17-era code**, not the stamped state, and the tree predates
the round-4 module tree entirely.

## Determination

1. **The item is CLOSED as "no regression found in pinned round-3 or round-4 code."** It is not closed as "the
   failures are explained": M1 has not identified an interacting test, and says so.
2. **Nothing is re-pinned, reverted or amended on the strength of it.** No pinned file is touched, because nothing
   has been shown wrong with any pinned file.
3. **The confirmation run stands as the closing evidence.** M1 is running the current repository's whole suite in a
   scratch copy with `-rfE --tb=short` to
   `/shared/data03/bcheng/m1_scratch_tests_20261215/fullsuite_current.log`, about 1.5 h at nice 15, and will report
   any sonde failure **with its traceback**. Until that is clean, M1's round-4 entries rely on nothing these files
   cover. That condition is M1's own and the lead adopts it.
4. **This is the second stale-tree incident today**, after the a22 staging tree that predated a stamped fix. Both
   are the same fault: **a review tree is a claim about a state of the code, and it goes stale.** The standing rule
   is extended: **a reviewer's tree is rebased onto the current pin before any suite is run in it, and a suite run
   in a tree created for another purpose reports the tree's creation date and the shas of the files it exercised.**
   A tree created for a mutation review of one workstream is not evidence about another workstream's tests.
5. **A reporting defect is recorded separately.** The reviewer's harness (`mut21b.py:52`) printed only the **last 8
   `FAILED` lines**, with no tracebacks and no summary line, and two entries were truncated `RuntimeError`s. **So
   "8 failures" was never a count — it was a tail**, and the lead carried it as a count for a week. Same family as
   today's instrument faults: a figure reported in a form that cannot show whether it is complete. **A harness that
   truncates a failure list prints the summary line, or states that the list is truncated.**

## 3. What M1 did right

6. It reproduced nothing and said so, rather than producing an explanation to match the report. It ran the current
   tree first, then the reviewer's own tree, and found the discrepancy in the tree rather than in the code. It
   checked the plausible global-state culprit and cleared it with evidence. It stated plainly that it has not found
   the interacting test and that the truncated output cannot settle the question either way. And it gated its own
   round-4 entries on the confirmation run without being asked.
