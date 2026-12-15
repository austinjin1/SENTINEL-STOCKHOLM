# Independent re-check 3: M5 SENTINEL-Biota round 3, STAGED addendum_24, items (a), (b), (c)

**Window:** opened 08:21:35 EST, hashes recomputed 08:25:06 EST immediately before this verdict, 2026-12-15, both from `date` on the host. **Nothing moved in the window**, `cpu` included.

**Reviewer:** the author of the addendum_24 review (stamped `70620e47…`) and of re-checks 1 (stamped as written at `f5ad9ae5…`) and 2. None of the three is edited.

**Read-only.** Only this file was written. Tests and the registrar dry run ran against the staging tree read-only or in scratch copies, with the stamped documents at 0444 in any mutant tree.

## Bytes

Recomputed at 08:25:06 and identical to the window-open values at 08:21:35, and to M5's list:

| File | sha256 | mtime | |
|---|---|---|---|
| `scripts/eval/bioassess_f_final.py` | `c4265208eae492c2…` | 07:03:29 | unchanged |
| `scripts/eval/bioassess_f_freeze_candidate.py` | `8f50e371ab320844…` | 07:42:30 | unchanged |
| `tests/test_bioassess_r3_a24.py` | `eaa1253b68cebfe1…` | 07:43:00 | unchanged |
| `scripts/eval/bioassess_r3_register_codepin_24.py` | `29556e7a84c6f27a…` | 08:00:18 | changed, item (b) |
| `docs/preregistration/bioassess_round3_addendum_24.md` | `45d80593a1016716…` | 08:13:49 | changed, items (a) and (c) |

## Verdict: **PASS** on (a), (b) and (c). Two cosmetic observations, no conditions.

## (a) The entry's Tests section: corrected, and the failing-before claim is true

**Re-measured, not accepted.** I put the frozen `tests/test_bioassess_r3_a24.py` (`eaa1253b…`) into a copy of the stamped addendum_23 tree (`bioassess_f_final.py` at `1812d5ce…`, verified) and ran it: **10 failed, 1 passed**, and the one that passes is `test_a24_the_stamped_route_and_amendment_files_are_not_edited`. That is exactly what the entry now claims.

Every figure in the section matches the bytes it describes: 11 tests (the frozen file collects 11), 10 of 11 failing, "the eleventh could not have failed", 322 passed with 10 skipped. The non-discriminating-test reasoning the lead required is preserved word for word, re-expressed only in the new numbers. The added correction paragraph states both drafting times, names the two added tests with the condition each answers, and cites the frozen test file's sha.

**The suite derivation checks out, and my first count disagreeing with M5's was my error, not M5's.** Counting in my scratch tree I got 324 / 328 / 412 against M5's 328 / 332 / 416 — a uniform offset of 4. Counting in the staging tree itself I get **328, 332 and 416**, matching M5 exactly. The difference is `tests/test_bioassess_r3_a19a.py`, 4 tests, present in the staging tree and the repository but absent from my scratch lineage. So the M5-F set collects 332 and 322 passed + 10 skipped = 332, which is internally consistent.

## (b) The erratum in the code pin: closed

Read from the registrar, not from the message: `R.GOVERNANCE` now appends `bioassess_round3_lead_ruling_signature_clause_20261215_erratum.md` at line 31, with a comment recording that it was stamped after addendum_23 registered and so cannot be inherited.

I ran the dry run under the project interpreter with `PYTHONPATH` set to the staging tree:

- exit 0;
- the erratum appears at `8d325480e2d768d33d8097ceaa95264b9d764c834a7384ce175264ad66add6dc`, the stamped value;
- it appears **immediately after** the ruling it corrects (`f361e3d1b751…`), with the novelty pass (`35c783661ba2…`) on the next line;
- the entry is **byte-identical** afterwards, `45d80593a1016716…` before and after;
- the pin table holds 288 rows, consistent with addendum_23's 282 plus the registrar, the new test and the three governance documents.

## (c) The findings table: closed, and the four-cell rows were a real defect

- Every row of the findings table splits to **exactly three** cells, 9a and 9b included; before, those two had four, so a renderer would have dropped a column. M5 was right to fix this although it was not on the lead's list.
- The order is now 7, 8, 9, 9a, 9b: the three reviewer findings keep their numbers and the two consequences follow the row they belong to. The heading says which are the reviewer's and which M5 caught while closing them.
- **No text was altered beyond the merge.** The finding cell of each row is byte-identical to its previous version. The merged evidence cells preserve the substance of the four they replace: 9a's "the writer's build" and "the build-level scan test, plus `test_a24_nothing_m5f_emits_quotes_the_superseded_descriptor`" become "Caught by the writer's own build, before review; covered by the build-level scan test and `test_a24_nothing_m5f_emits_quotes_the_superseded_descriptor`" — the same mechanism and the same two tests, lightly rephrased for the join; 9b's keep the test name and add "which now patches `novelty_block`".

**Two cosmetic observations, neither a condition.**

1. The **changes** table still runs 1, 2, 3, **4a, 4**, 5, 6 — the same inserted-row ordering that was fixed in the findings table. Four cells throughout, so nothing is dropped; only the numbering reads oddly.
2. `tests/test_bioassess_r3_a19a.py` is in the tree and contributes 4 of the 332, although addendum_19a was withdrawn and the file is not pinned in the latest code-pin row. Pre-existing, outside this entry, and noted only because I checked the derivation.

## The `cpu` file: M5's account is right and my attribution was wrong

I verified the cause from the pinned bytes rather than the message. `tests/test_bioassess_r3_a22.py` line 292 stubs `_fit_unit` with `Path(a[11]).write_text("ck")`, and `_fit_unit`'s signature is `(a, run, D, cfg, name, g, guard_track, guard_g, primary, cols, ck, device, sha, seed, deadline)` — so index 10 is `ck` and index 11 is `device`, whose value in that test is the string `"cpu"`. Off by one: the stub writes a 2-byte file named `cpu` into the working directory. The same file sits in `a22_stage` (04:20:36) and `a23_stage` (04:49:26), each at the end of that tree's suite run, and it reappeared in `a24_stage` at 08:15:01 after deletion.

**My "shell debris" attribution was wrong** and I withdraw it; the deletion order rightly went with it. Its presence is the expected output of a stamped test, not a lock violation. It is a real if minor defect — a test writing into the working directory under a name taken from the wrong argument — and the fix belongs to the defects window the lead has reserved, not here.

## Conclusion

(a), (b) and (c) are closed on the bytes listed above, with the failing-before count re-measured, the dry run executed, and the table's cell structure and text checked row by row. Nothing in this window needs a further change before the lead's re-pin and stamp.
