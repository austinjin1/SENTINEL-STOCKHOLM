# Independent confirmation 4: addendum_24, the appended pinned-file table

**Window:** opened 08:52:17 EST, recomputed 08:54:25 EST, 2026-12-15, both from `date` on the host. Nothing in `a24_stage` moved during it. Read-only: only this file was written.

**Question, the only one in scope:** is the difference between the reviewed entry `45d80593a1016716b8c4c09fcef839326f965235cb433fd0bfeca542438cebf9` and the registered entry `c6a2dec2dd0015658826c1ee1406cfe0fbaa8b812b6ecbb39b1590a3397ced59` exactly the generated pinned-file table and nothing else?

**Answer: yes.** Five computations, each run by me against the files.

## 1. The byte-prefix proof, with a length I measured myself

The reviewed entry **survives untouched** as the staging copy, `a24_stage/docs/preregistration/bioassess_round3_addendum_24.md`: 15,024 bytes, `45d80593a1016716…`, mode 664, mtime 08:13:49. I measured that length from it, and took that many bytes from the front of the registered file:

```
head -c 15024 docs/preregistration/bioassess_round3_addendum_24.md | sha256sum
  -> 45d80593a1016716b8c4c09fcef839326f965235cb433fd0bfeca542438cebf9
```

identical to the reviewed sha. The registered file is 49,992 bytes, 402 lines, mode 444, mtime 08:49:12, so **34,968 bytes were appended and nothing before byte 15,024 moved**.

**I did not use the line-count form at any point**, so M5's correction of it changed nothing in this verdict. I measured the artefact that can still be seen, then checked the handed-over copy against it: M5's published `a24_entry_before_table.md` is 15,024 bytes, `45d80593…`, and `cmp` shows it byte-identical to the staging copy. That order matters — measure what survives, then verify the copy, not the reverse. For completeness I reproduced the withdrawn command: `head -100` of the registered file gives `8fc5eff28c69796a…`, which could never have matched, the pre-table entry being 112 lines.

## 2. The appended block is the table, and only the table

290 appended lines = **288 pin rows + 1 header + 1 separator**, with **zero** lines matching neither, by regex classification of every line. The block is byte-identical by `cmp` to the generated table M5 published separately (34,968 bytes).

## 3. All 288 rows recomputed against disk

Not a sample. Every path resolved through `sentinel.core.paths` (`$RUNS` → `/home/bcheng/STOCKHOLM/sentinel_runs`, `$DATA` → `/home/bcheng/STOCKHOLM/sentinel_data`) and hashed: **1.24 GB read, 288 verified, 0 mismatched, 0 missing, no duplicate paths inside the table.** Spot-named: the newly installed `scripts/eval/bioassess_f_final.py` is `c4265208eae492c2…` in the table and on disk; the erratum `8d325480e2d768d3…`; `tests/test_bioassess_r3_a24.py` `eaa1253b68cebfe1…`; `scripts/eval/bioassess_r3_register_codepin_24.py` `29556e7a84c6f27a…`.

## 4. The two governance rows: the mechanism, established not assumed

The entry carries table-shaped rows at lines 10–11 in its governance section. I loaded the registrar's own pattern rather than reasoning about it:

```python
ROW_RE = re.compile(r"^\|\s*`([^`]+)`\s*\|\s*`([0-9a-f]{64})`\s*\|")
```

It is **not end-anchored**, so the three-column governance rows **do** match: the pattern parses **290** rows across the whole entry. `cmd_register` builds `table` as a dict comprehension, which **collapses the duplicates to 288**, and each duplicated key carries exactly **one** distinct value, equal to its pinned-table row and to the file on disk. So the protection is the dict collapse plus agreeing values, **not** the regex excluding the rows.

**The latent fault this exposes is positional.** The comprehension iterates in file order, so the later occurrence wins: the generated table at the end of the file silently overrides a governance row's hash near the top. Today both agree, so nothing is affected. If they ever disagreed, the entry's prose would be overridden without a word. Recorded for the defects window as a registrar finding.

## 5. The registry row

`1d3a76707506`: `extra.codepin_sha256` = `c6a2dec2dd001565…`, which is `file_sha256` of the registered entry, and 288 files. The row's file map is **identical** to the table parsed out of the entry, and with §3 therefore equal to disk.

## My share of the three misses

In re-check 3 I ran `table --dry-run`, confirmed exit 0, confirmed the erratum was emitted at its stamped sha in the right position, and counted 288 rows **in the dry run's output**. I never checked that the entry's own `## Pinned files` section contained those rows: **I verified the generator and not the artefact — confirming a thing's description instead of the thing**, which is the same shape as the earlier fault of asserting an entry's contents without opening it. The registrar's own cross-check is the correct place for that to be caught, and it caught it. The entry now satisfies its own gate, which is the test that matters.

---

`bioassess_addendum24_recheck3_20261215.md`, sha `629c8ac1f5588ee8…`, is stamped together with this record and the entry, in the same row.
