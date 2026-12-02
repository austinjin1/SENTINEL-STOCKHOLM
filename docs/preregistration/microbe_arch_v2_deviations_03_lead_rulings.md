# SENTINEL-Microbe — lead stamp of deviations file 03 (the pre-look registry rows)

Written by the campaign lead, 2026-11-14 03:46 EST (time from `date` in the same command). **Deviations file 03
(`microbe_arch_v2_deviations_03.md`, sha256 `8bb00f7c6593301e13dd8f0d50a0f041c05e6896ee6a3401783cb38c60eaa4d1`, 77
lines) is STAMPED.** It **releases no key** — verified against every guard key, and the file says so itself. It
fixes the one design choice file 02 left to the guard code: the names and shape of the registry rows written
before the look.

## 1. What is fixed, and why it needed a governing text

Pre-look rows carry workstream `M3-microbe`, experiment `microbe_ea_test`, a split beginning `ea_england/`, and
**only** the four metrics `ids_frozen`, `power_bounded`, `label_pinned` and `counts_only`. The guard exempts
exactly those four plus `retracted` from its used-the-look check. **Before this file those names lived only in the
code**, so any other setup metric under a recognised name would have killed the claim permanently — the second
independent review's R7. A constant that decides whether an irreversible look can proceed belongs in a document,
not only in a tuple.

**Verified against the code rather than accepted**: `USED_METRICS`, `PRE_LOOK_METRICS`, `TEST_EXPERIMENTS` and
`SPLIT_PREFIXES` match §3 exactly; all three named tests exist; and `test_rows()` drops rows a later recognised
row supersedes, its docstring citing the campaign rule *never aggregate a retracted row* — the rule set for a
different workstream earlier tonight, arrived here independently.

## 2. The retraction rule, which is the subtle part

A row written in error is retracted by a **lead-written** row with metric `retracted` whose `supersedes` names it.
**A superseding row is judged by its own metric**: a scoring row that supersedes another scoring row is still a
scoring row and still closes the window, so **a retraction can never reopen scoring**. That sentence is what keeps
the mechanism from becoming an undo button for a spent look, and it is why only the lead may write one. The
erroneous row stands as written; the registry is append-only.

## 3. What is stated but not guaranteed

§2.4 names the guard's blind spots plainly: a row under another workstream, a row under an unlisted experiment
whose split does not match, and a scoring result logged under a pre-look name are **invisible to the guard**. The
lead supplied the live instance — two rows written for this workstream under `microbe` rather than `M3-microbe`,
found hours earlier. The mitigation is placed where it belongs: the driver must log scoring rows under the right
workstream, experiment, split and metric, **and its own review checks that**. The driver does not exist yet, so
this is a requirement on work not yet done, stated before it is done.

## 4. What this stamp does not authorise

No key, no acquisition, no look. File 02's order of operations binds unchanged: the M3E guard must pass its
independent re-review, then the label-free stream under its bound and the 60 GB floor, then the ids freeze, then
the label download, then one look. Nothing here changes a hypothesis, a family, a Holm denominator, the cap of 8,
a split, a scorer, or file 02 §0's power rule. A change to any constant in §3 needs **file 04**.

## 5. The process failure that produced this file, recorded on both sides

The workstream first added this content to file 02 — which was **stamped** — and the edit closed the EA release,
because the guard compares the current hash with the pinned one. It disclosed the change in the same message with
the new hash and an offer to revert; the revert was byte-exact and the release restored itself with no new row.
**My share: my ruling required the names in a governing document and did not say which**, and the workstream's
reading of file 02 as that document was reasonable. **The deeper fault was also mine** — my stamp procedure locked
the rulings file I write but never the artefact it pins, so three stamped files sat writable. All three are now
0444 and the stamp procedure locks both. The guard caught the edit and the disclosure rule made it a ten-minute
problem; **neither should have been needed.**

