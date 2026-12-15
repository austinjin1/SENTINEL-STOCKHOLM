# Independent re-review — M1 SENTINEL-Sonde round 4: the RQ4-1 counts guard, **revision 6** (2026-12-15)

**Reviewer:** independent reviewer (AI-assisted), reporting to the project lead. No workstream. Fifth pass, scoped.
**Scope:** the loop fix, the live backstop, the `short_block` fixture and the replaced stale comment. Nothing
previously passed was re-opened except where revision 6 disturbed it.
**Answers:** review 4 (`279de603efa1c81dcb58daced53789b8ac56d03c67b6b803f3f5416a19167e18`, FAIL) and brief revision 6
(`ce49f0a9aef874d28bec51bfbb65d7f37f76057d5c6a84fc77fcf22594648a46`).

## VERDICT: **PASS**. No blocking defect. Two minor items, neither affecting a number or a refusal.

**The loop fix is correct and I verified it at the real block's cardinality**: 729 pinned sites, manifest 665, 665
read, 64 recorded absences skipped, `n_read == n_expect`. **The backstop is genuinely live** — I killed mutant M20
myself, with two independent tests, and my own canary from review 3 now fires where it was silent. **The
revision-5 defect would be caught if it came back**: restoring the per-site refusal is killed by four tests. The
`short_block` fixture is the real block's shape in miniature and its four tests pass.

On the lead's harder question I probed three further shapes the suite does not express. Two are benign; the third
(§4, m-2) is not a gap in the suite but a change in **what the guard pins** — cardinality rather than identity — and
it wants one sentence of disclosure, not a code change.

**On the M20 erratum (`fe9b764f44c8`), briefly, because it bears on how I worked this pass.** The lead is right that
my instruments measured the code as it then stood and were not at fault. I would add the part that is mine: I
reported "7 of 8 routes blocked" without asking **why** each was blocked, and the answer in every case was the same
single line — the refusal that turned out to be the defect. An attack that enumerates routes measures the barrier;
it does not ask whether the barrier belongs there. I carried that question into this pass, and §4's m-2 is what it
found.

---

## 0. Provenance

**Hashes computed at 2026-12-15T18:54:45−05:00, immediately before this verdict was written**, identical to the
values measured at **18:47:52** and **18:48:15−05:00** before the review began.

| sha256 | mode | size | path |
|---|---|---|---|
| `f2c056c78d4632106b288a171f1f5bc0c6b8cb1dca37f4346cf08c3b98818709` | 0664 | 33,521 | `sentinel/data/newsite_counts.py` |
| `7525569a88b61fbdb45c169c2f08f19fd2785134a7b1949e3ea6c586ef96cd04` | 0664 | 52,792 | `tests/test_sonde_r4_newsite_counts.py` |
| `31d3ebaad41a4f2b22b55a6cea3a3d7f6a9a54c0680820d9db0b1b7625afe38c` | 0664 | 10,756 | `scripts/data/sonde_r4_newsite_counts.py` — **unchanged** |
| `ade15f6d3924c88bec62265e31ce669f564b674902e438b34968abfbf1f5becc` | 0444 | 16,999 | `sonde_round4_code_pins_v11.json` |
| `ce49f0a9aef874d28bec51bfbb65d7f37f76057d5c6a84fc77fcf22594648a46` | 0664 | 38,486 | brief revision 6 |

**On the brief's hash.** The value I was first given (`5ca4f04e8c2cfd55…`) did not match disk; I measured
`ce49f0a9aef874d2…` and the lead confirmed the first was stale, superseded by a §4a fix. I note it only because the
same class of thing — text that outlives the mechanism it describes — is the subject of m-1 below, and because the
§4a fix was itself found by **grepping for live references to a deleted refusal**, which is the right method and
which I confirmed independently (§3).

**Review tree.** `/shared/data03/bcheng/review5_m1_counts_20261215/tree`, rsync'd at **18:48**, rebased on pin v11;
the three artefacts re-hashed inside it and identical to the table. Every run printed the imported module's path and
sha256 and asserted the path lay inside the tree. The mutation workspace was restored and deleted.

**Hygiene.** No GPU; no lock file touched; 4 threads, `nice -n 10`; `/` at 83 GB. **The real tier was never read,
listed, stat'd or chmodded**; every probe built its own synthetic block under `/shared/data03/bcheng`, including the
729-site one. **§11: every Python ran as `python -B -I <file>.py`; no `python -c`, no stdin.**

---

## 1. The loop now skips a recorded absence — verified at the real cardinality

```python
                except FileNotFoundError:
                    # A pinned site with no hourly file is an EXPECTED state: the block holds 665 hourly files for
                    # 729 pinned sites BY RECORD, not by loss (lead ruling 37dae0dba6aa, erratum to M2). Skip it and
                    # let the end-of-run `n_read != n_expect` check be the guard …
                    continue
```

**Probe P1 — a synthetic block at the real block's cardinality**: 729 pinned sites, 665 hourly files, manifest
recording 665, i.e. 64 recorded absences. Denominator: 1 configuration, 729 sites.

```
  COMPLETED: n_pinned_sites=729 n_hourly_files_expected=665 n_files_read=665
  sites skipped = 64 (expected 64) | n_read == n_expect: True
  per_site_var covers 665 distinct sites
  expected_from: manifest.json n_files['hourly'] (lead ruling 37dae0dba6aa)
  ledger lines: 1
```

That is the configuration review 4 showed would spend the authorised run and return nothing. It now completes and
returns counts for exactly the 665 sites that have files.

**"Only the absences the manifest records" — stated precisely.** Per site, the loop cannot know whether an absence is
recorded; it skips **any** absence. The guarantee is **aggregate**, and it is made by three checks I verified
separately:

1. the first snapshot requires the by-name hourly count to **equal** the manifest's figure, in either direction
   (review 4 reproduced the over- and under-cases, and `test_a_file_missing_BEYOND_the_recorded_absences_is_still_refused`
   covers the shortfall on top of a recorded absence — I confirmed its refusal is the snapshot's: "found 1 hourly
   files for the 3 pinned sites, expected 2");
2. the two snapshots must be **equal as dicts**, not merely in count, so a change during the run is caught;
3. the end-of-run `n_read != n_expect` compares what was actually read against the manifest — §2.

So a recorded absence passes, and anything beyond it is refused before the ledger (1) or after the read (3). I regard
the aggregate formulation as the right one: a per-site declaration would require a list of 64 reserved site IDs
somewhere, which refusal 4 forbids and which ruling `2a80a710d784` already refused in the index-keyed form.

---

## 2. The backstop is live — the M20 kill verified, not read

This is the check whose unreachability produced the false equivalence, so I measured it four ways in my own scratch
copy. All anchors asserted to match exactly once before anything was mutated (`stale_anchors: []`); baseline 86
passed; the module restored and the workspace deleted; nothing chmodded writable.

| mutant | verdict | killed by |
|---|---|---|
| **MA — the backstop removed (`if n_read != n_expect:` → `if False:`)**, i.e. M20 | **KILLED** | `test_a_file_vanishing_between_the_snapshot_and_the_read_is_caught_by_the_live_backstop` **and** `test_f1_a_file_that_vanishes_only_during_the_loop_is_refused_not_skipped` (2 tests) |
| MB — the backstop always fires (`if True:`) | **KILLED** | 13 tests, so the statement executes on every run |
| **MC — the revision-5 defect restored** (refuse on a recorded absence instead of skipping) | **KILLED** | 4 tests, incl. `test_a_recorded_absence_is_skipped_and_the_run_completes` and `test_the_ledger_records_exactly_one_run_and_the_counts_came_back` |
| MD — canary only (record whenever the **condition** is true) | survived by construction | **the condition fired twice**: `condition true: 2 != 3` and `condition true: 1 != 2` |

**MD is the measured inverse of my review-3 finding.** The identical instrument was silent across all 65 tests then;
across the 86 tests now it fires twice. The condition is reachable, reached, and pinned by two tests from different
directions. **The equivalence claim is correctly withdrawn, and I agree with the withdrawal on evidence, not on
assertion.**

**MC matters as much as MA.** It is the regression test for the defect review 4 found: if anyone reinstates the
per-site refusal, four tests fail. That is what was missing before — the shape could not be expressed, so nothing
failed.

---

## 3. `short_block`, and the four tests

The fixture is the real block's shape in miniature: of the three pinned sites it deletes one hourly file and sets
`m["n_files"]["hourly"] = 2`, with the comment "BY RECORD, not by loss". All four tests pass in my rebased tree:

| test | what it pins |
|---|---|
| `test_a_recorded_absence_is_skipped_and_the_run_completes` | returns counts; `n_files_read == 2`, `n_pinned_sites == 3`, and `per_site_var` covers exactly the two present sites |
| `test_the_ledger_records_exactly_one_run_and_the_counts_came_back` | exactly one ledger line, and a second run refused with "already made under this authorisation" |
| `test_a_file_missing_BEYOND_the_recorded_absences_is_still_refused` | the snapshot refusal, matcher `r"found 1 hourly files for the 3 pinned sites, expected 2"` |
| `test_a_file_vanishing_between_the_snapshot_and_the_read_is_caught_by_the_live_backstop` | the backstop, matcher `r"read 1 hourly files but the sha-pinned site list expects 2"`, no alternation |

**No live code reference to the deleted refusal survives.** My own check, not M1's report: `grep -rn "has no hourly
file" --include=*.py` over the repo returns **nothing**. The only occurrences anywhere are in the brief and in my
four earlier reviews, where they are history on purpose. The updated
`test_f1_a_file_that_vanishes_only_during_the_loop_is_refused_not_skipped` now names the backstop instead, and its
comment records that the matcher I pressed for in review 2 "helped freeze the superseded refusal in place" — which is
accurate, and is the kind of thing a workstream does not usually write down about a reviewer's request.

---

## 4. The harder question: is `short_block` the only shape the suite cannot express?

I asked it the way the lead framed it — **why can't this happen?** — and tested three further shapes the fixtures do
not express. Denominator: 3 probes.

**P3 — the real block's other asymmetry: `dv` holds 499 files where `hourly` holds 665.** No fixture expresses a
tier with *fewer* files than hourly. Probed with 10 pinned sites, 7 hourly, **3 dv**: the run **completed**,
`n_files_read=7`, expectation 7. The snapshot stats all three tiers by name and `continue`s on absence, and only the
hourly count carries a floor, so a sparser `dv` changes nothing. **Benign — a negative result, reported as one.**

**P4 — a recorded absence that is also the null-HUC4 site.** This combination exists in no fixture and in no block
(the real null-HUC4 site has an hourly file). Probed: the pre-flight returns `n_without_huc4: 0` and permits it even
with no declaration, because the site has no hourly file and so never reaches the grouping; the run completes.
**Benign.**

**P2 — the one worth reporting (m-2). A composition swap passes every check.** With 5 pinned sites, 3 hourly files
and a manifest recording 3, I removed one present file and filled one recorded absence, keeping the count at 3. The
run **completed**: `n_files_read=3 expected=3`.

Why this is not a defect, and why it is still worth a sentence:

- **It is not a failure of refusal 8.** Both snapshots see the same post-swap state, so there is nothing to detect
  *during* the run, and refusal 8 is specified against "modification by this run". The amendment already says the
  snapshot "would not detect a content change preserving all three" and is "inadequate against a deliberate forgery";
  a swap requires write access to files at mode 000 under directories at 0300, which is that case.
- **But what the guard pins has changed, and the entry does not say so.** Under revisions 2–5 the expectation was
  `len(sites)`, so every pinned site had to be present and the *identity* of the contributing set was pinned as a
  by-product. Under the manifest re-bind the guard checks only the **cardinality**: any 665 of the 729 passes. The
  disclosure beside the counts row speaks to content ("mode, size or mtime") and not to composition, so a reader
  cannot currently tell that *which* 665 sites contributed is unverified by this guard.
- **Identity is bound elsewhere**, which is why the severity is low: `newsite_guard.content_sha256` pins the relative
  path and sha256 of every file in all three tiers, and the look's scorer verifies it under its claim — the division
  of labour ruling F1 set out, and which the counts row already says this check does not discharge.

**Recommendation:** one sentence in the entry and beside the counts row — the guard binds *how many* hourly files the
block holds, from the manifest, and not *which sites* they are; set membership remains with `content_sha256` at the
look. No code change; I would not hold the stamp for it.

---

## 5. The replaced comment, and the counts

**Scope item 4, confirmed.** The stale comment is gone and the replacement is accurate about both the mechanism and
its own history:

> THE LIVE GUARD on how many files were actually read (revision 6). … It was NOT live in revisions 2–5, when the loop
> raised on a missing file: `n_read` could then only equal `len(ordered)`, so the condition was unreachable and
> mutant "M20 read count not compared" survived as an equivalent mutant. **That equivalence claim is now withdrawn**
> … The stale comment here also asserted `len(ordered) == len(sites) == n_expect`, which is 729 == 729 == 665 and
> false.

**Counts corrected.** The brief now reads "**Tests: 86 of 86** (37 → 55 → 65 → 76 → 82 → 86 across the six
revisions)" in both headline places and "Tests 82 → 86 … 86 PASSED, 0 FAILED, 0 ERROR, 0 SKIPPED" in §4. My own
measurement, independently: **86 collected** (`--collect-only -q`) and **86 PASSED / 0 FAILED / 0 ERROR / 0
SKIPPED** counted from the `-rA` lines, exit 0, 9.07 s, **0 PytestWarnings**, **0 garbage trees before and after**.

**Pin v11, measured with the project's own functions:** 81 → 81, **0 added, 0 removed, exactly 2 of 81 shared keys
changed** — `sentinel/data/newsite_counts.py` (`876bfffd…` → `f2c056c7…`) and the test file (`c4574116…` →
`7525569a…`). **The driver genuinely did not move**: identical records in v10 and v11, and `pins.pin_of` measures it
on disk at `31d3ebaad41a…`, the pinned value. **0 of 81 pins mismatch or error.**
`verify_entry(must_pin=PINNED_FILES)` → entry sha `ade15f6d3924c88b…`, row **`d28d15edada6`**, 81 pins;
`latest_entry()` → v11.

---

## 6. Minor

**m-1 — the backstop's own message attributes the expectation to the wrong authority.** Line 540 reads:

```python
        raise CountsRefused(f"read {n_read} hourly files but the sha-pinned site list expects {n_expect}: refused")
```

Since revision 4 the expectation comes from `manifest.json`, not the site list. An operator debugging a 664-vs-665
refusal on stderr would go to the wrong file. It is the same stale-text class as C3 and as the brief's §4a, in the
one place a failing run is read first. **Two test matchers quote the phrase verbatim**
(`r"read 2 hourly files but the sha-pinned site list expects 3"` and the `short_block` equivalent), so the message
and both matchers should be corrected in one pass. Cosmetic, user-facing, three lines.

**m-2 — the guard now pins the count of hourly files, not which sites they are.** §4 above. One sentence of
disclosure recommended.

**Service note, carried from review 4 and still true.** The authorisation record on disk is still the superseded
revision-3 one, sha `9ad190485ad8223c…`, pinning `module_sha256 8ca16309…`. The module is now
`f2c056c78d4632106b288a171f1f5bc0c6b8cb1dca37f4346cf08c3b98818709` and the driver
`31d3ebaad41a4f2b22b55a6cea3a3d7f6a9a54c0680820d9db0b1b7625afe38c`; the new record also needs `g_definition =
"rows_ge30"`, `authorised_runs`, and `excluded_no_huc4 = {"n": 1, "state": "British Columbia"}`, without which the
pre-flight refuses. The stale record fails closed on the script sha, so nothing is armed.

---

## 7. What the lead should do

1. **Write the authorisation record.** On the evidence above I see nothing that should hold the counts row. Use the
   four shas and the `excluded_no_huc4` declaration in the service note; the current record is superseded.
2. **Take m-1 and m-2 as text fixes**, either now or in the entry that registers the counts row. Neither changes a
   refusal, a count or G.
3. **For the record.** Four reviews found four real blocking defects; this one found none, and I have tried to say so
   plainly rather than furnish a fifth. What changed between revision 5 and revision 6 is small — one `continue`, one
   fixture, one comment — but it converts a check that could not fire into the one that does the work, and it is the
   first revision where the suite can express the shape the real block has. **The guard still has not been run:** no
   usable authorisation record, no `$RUNS/sonde/round4/` directory, and **0 of 106,201 registry rows** match
   `sonde_r4/newsite_counts`, re-checked at 18:54:45 after all probing.

---

*Review staged at 0664, unstamped, not chmodded 0444. No workstream file was edited. Hashes in §0 computed at*
*2026-12-15T18:54:45−05:00, immediately before this verdict was written.*
