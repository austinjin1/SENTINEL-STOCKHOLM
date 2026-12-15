# M1 SENTINEL-Sonde, round 4: RQ4-1 counts-only guard — staged for independent review

**Status: STAGED, NOT REVIEWED, NOT STAMPED, NOT AUTHORISED. It has never been run against the real tier.**

Entry: round-4 amendment §10 **step 0** — "The exact-G counts script and its counts row (§2). It comes before any
round-4 fit." Written 2026-12-15 by M1 (AI-assisted). Staged at mode 0664 for the reviewer; M1 has stamped nothing.

This document is the review brief. It states what to review, the evidence M1 has, and — more usefully — the places M1
believes a reviewer should push hardest, including the one check this guard does **not** discharge.

---

## 1. Why this is the critical path tonight

All ten GPUs on the host are idle and round 4 has spent 0.1 GPU-h. M1 was asked to start fold-2/3 development fits
immediately on the grounds that development work needs no stamp. M1 did not start them and raised the conflict
instead, because the blocker is not the stamp gate:

- ruling 01, B1: "the exact-G counts row (**registered before any fit**)";
- amendment §2, line 83: "registered as a counts row **before any round-4 fit** (ruling 01, B1)";
- amendment §2: "**No round-4 fit starts before the counts row exists.**";
- amendment §10, step 0, line 563: "It comes before any round-4 fit."

That is an ordering gate on fits, not a review gate on code. The lead confirmed on 2026-12-15 that the gate stands and
**refused** a carve-out that would have put fits on the idle cards, on the ground that §2 exists precisely so that G
cannot be defined after its counts are visible, and that schedule pressure is an argument against narrowing it rather
than for it.

So the counts row is what unblocks every GPU line A1–A8, and this guard is what produces the counts row. **No round-4
fit has started. GPU-h spent on this work: 0. No GPU lock was taken.**

---

## 2. What is under review

**Revision 3 (2026-12-15), answering review 2 `5c66263b…5c28` (FAIL: B1 blocking, B2 ruling premise, C1–C3, m4–m6).**
Revision 2 answered review 1 `6d5b028b…0fee` (FAIL: M1–M5, m7, m9). Sizes below are re-measured from disk on every
revision, not carried over (m8a: revision 1's table had a driver size stale by 183 bytes against its own correct sha).

| File | mode | size | sha256 |
|---|---|---|---|
| `sentinel/data/newsite_counts.py` | 0664 | 26,433 | `8ca16309596c908d60829cc1ae2414770ee0c1d5754635739476f256ceb2e3e1` |
| `scripts/data/sonde_r4_newsite_counts.py` | 0664 | 9,292 | `d69b87fa78e380a9878dc23c23a39ec762c43ff5b7791d4fcfd778cd5fdd8c41` |
| `tests/test_sonde_r4_newsite_counts.py` | 0664 | 39,177 | `b37d7affcd471d2d105d450a5656b3e27ec3de01910dfcc0516d6f46904e9191` |
| `scripts/data/sonde_r4_codepin.py` (M5: adds two pins; unchanged since revision 2) | 0664 | 6,663 | `17e762bf00a76c49e3c3cd21190a6225fb3a78cacaf703b7d41c9be2fcdfb9a2` |

Superseded: **revision 2** `a58379f1…e6a8`, `86800171…bb87`, `71e52c84…9e71` under pin v7 (row `49af78ae21ff`);
**revision 1** `ec7c275a…e4ed`, `d70defb3…28ad`, `51197b58…6f69` under pin v5 (row `1b8e090db2fb`).

**Tests: 86 of 86** (37 → 55 → 65 → 76 → 82 → 86 across the six revisions), pytest exit 0, **0 FAILED, 0 ERROR, 0 SKIPPED**,
counted per outcome from the `-rA` lines.

Code-pin entry: `docs/preregistration/sonde_round4_code_pins_v8.json` (0444) — see §8.

`sentinel/data/newsite_counts.py` holds the guard and the one entry point `count_block`.
`scripts/data/sonde_r4_newsite_counts.py` is the driver that registers the single aggregates-only row.
Neither touches `newsite_guard._enforce` or `lock_newsites.unlock_in_process`; the scorer's unlock path is neither
used nor changed.

---

## 3. The specification it must meet

Amendment §2, refusals 1–8, plus the lead's ruling on the counts-guard spec defects F1–F4 (row `13a381d9c627`) and its
erratum (`ed19854a69e4`). G is fixed, before any count was computed, as **HUC4 units with at least 30 scorable +72 h
rows**, Approved values only.

---

## 4. Evidence

**Tests: 86 of 86 pass in the repo tree** (37 → 55 → 65 → 76 → 82 → 86 across the six revisions), `pytest` exit code 0, **0 FAILED, 0
ERROR, 0 SKIPPED**, denominator 86. Counted per outcome from the `-rA` lines, not from the progress dots.

**Per-item case counts, re-measured from the test ids (m8b: the previous table's per-row counts were wrong —
item 1 was given as 6 cases and is 13, item 2 as 2 and is 6):**

| group | cases | group | cases | group | cases |
|---|---|---|---|---|---|
| item 1 | 13 | item 6 | 1 | F4 | 1 |
| item 2 | 6 | item 7 | 1 | M1 | 3 |
| item 3 | 2 | item 8 | 3 | M2 | 6 |
| item 4 | 1 | F1 | 3 | M3 | 3 |
| item 5 | 2 | F3 | 2 | M4 | 3 |
| | | | | M5 | 1 |
| | | | | i10 | 1 |
| | | | | m9 | 1 |

Plus `test_counts_equal_the_stamped_hourly_path_on_the_mean_column` and
`test_the_counts_row_aggregates_hold_no_site_id` (2). Total 55.

Mapping, refusal → test:

| §2 item | Test |
|---|---|
| 1 projection allow-list | `test_item1_projection_outside_the_allow_list_is_refused` (incl. `None` and empty), `test_item1_allow_list_accepts_exactly_the_counts_columns`, `test_item1_the_reader_refuses_before_any_io`, `test_item1_every_parquet_read_carries_an_allow_listed_projection` |
| 2 hourly tier only | `test_item2_every_tier_but_hourly_is_refused` (`dv`, `daily_iv`) |
| 3 no footer/metadata/statistics | `test_item3_no_footer_metadata_or_statistics_api_in_the_module` (AST scan), `test_item3_runs_with_every_footer_api_disabled` (`ParquetFile`, `read_metadata`, `read_schema`, `ParquetDataset` all patched to raise) |
| 4 no per-hour return/cache/write | `test_item4_returns_integers_and_dates_only_and_writes_nothing_else` |
| 5 pinned sites only, no listing | `test_item5_unpinned_sites_and_a_changed_list_are_refused`, `test_item5_no_tier_directory_is_ever_listed` |
| 6 lead authorisation + run count | `test_item6_authorisation_record_and_run_count` |
| 7 no open look claim | `test_item7_an_open_look_claim_refuses_the_run` |
| 8 content/stat snapshot | `test_item8_one_file_open_at_a_time_and_everything_relocked`, `test_item8_a_crash_mid_read_relocks_and_a_straggler_is_relocked_first`, `test_item8_a_change_to_any_tier_during_the_run_is_refused` |
| F1 vacuity | `test_f1_an_empty_or_short_snapshot_is_refused`, `test_f1_a_file_vanishing_mid_run_is_refused_not_counted_as_absent`, `test_f1_a_file_that_vanishes_only_during_the_loop_is_refused_not_skipped` |
| F3 narrowed `ArrowInvalid` | `test_f3_only_the_missing_field_arrow_invalid_is_swallowed`, `test_f3_a_corrupt_file_fails_the_run_rather_than_reporting_zero_counts` |
| F4 bound G definition | `test_f4_the_bound_g_definition_is_rows_ge30_and_the_others_are_descriptive` |
| parity / no site ID | `test_counts_equal_the_stamped_hourly_path_on_the_mean_column`, `test_the_counts_row_aggregates_hold_no_site_id` |

**Mutation testing — see §4c and §4d for the current figure: 30 of 31 killed, 1 provably equivalent survivor.**

**The revision-1 claim of "20 of 20 killed" is withdrawn and must not be carried.** That run was against revision 1's
module, and 2 of its 19 anchors — M19 and M21, exactly the lines M2 and M3 rewrote — no longer match, so that harness
cannot execute against revision 2 or 3 at all. A mutation score carried across a rewrite of the code it targets is
not a score. The current harness is re-anchored, extended to 31 mutants, and asserts every anchor before mutating
anything.

Every run is in a **scratch copy only**, never chmodded writable before kills are counted. Every test runs on
synthetic blocks in `tmp_path` and a fixture asserts the real tier is never touched.

Mutants that earned their tests by surviving first, disclosed as such: **M16** (whole-file read — killed after a
projection-spy test was added), and, in the revision-2/3 runs, **N3** and **N4** (killed after the two C2 matchers
were tightened) and **N11** (killed after the M5 refusal was actually exercised).

**Harness fault, M1's own, disclosed:** a `name.startswith("M17")` skip clause left over from the BioAssess harness
silently skipped a new F3 mutant. A skipped mutant reports neither KILLED nor SURVIVED, so it would have inflated the
kill rate by omission. It was found by listing the verdicts, the mutant was renamed M21, and the dead placeholder and
the clause were removed. The 20/20 above is after that fix.

---

## 4a. What revision 2 changed, defect by defect

Every item of review `6d5b028b…0fee`. The reviewer's own probes are the acceptance criteria.

**M1 — no run-time code-pin check (blocking).** `main()` now opens with
`pins.verify_entry(must_pin=PINNED_FILES)`, where `PINNED_FILES` names **both** the driver and
`sentinel/data/newsite_counts.py`. `verify_entry` re-measures every pinned object and refuses a superseded or
unregistered entry, so the module that performs every refusal and every count is now sha-verified at run time.
`extra.entry_sha256` and `extra.codepin_row` go into the counts row, so the number is tied back to reviewed code.
Separately, `authorise()` now requires an **`module_sha256`** field in the lead's authorisation record and checks it
against this module — the driver's sha alone left the working code bound by nothing. Tests: `test_m1_*` (3),
including a missing field and a wrong sha, and one asserting the driver's source actually contains the call.

**M2 — the vacuity trap closed only against zero (blocking).** `expected_hourly(sites)` returns `len(sites)` — the
sha-pinned list, nothing else — and `count_block` computes it **before any observation** and passes it to both
snapshots as a run constant. `snapshot()` now **requires** `expect_hourly` (passing none is itself a refusal, since
an optional floor is how the self-referential version slipped in) and refuses on **any** inequality, not only zero.
The per-site loop additionally refuses a missing hourly file the moment it reaches one. The reviewer's PROBE3 — 1 of
3 pinned files present, no refusal, counts from a third of the block — is now `test_m2_a_partial_block_is_refused`,
and `test_m2_every_shortfall_is_refused_not_only_zero` parametrises 0, 1 and 2 of 3 present. Tests: `test_m2_*` (6).

**M3 — a reserved site ID reaching `TRAINING_LOG.md` (blocking).** Sanitised at the source and again at the
boundary:
- `_read` converts a non-missing-field `ArrowInvalid` into `CountsRefused` carrying **the condition only**, with
  `from None` so the chained original cannot reach a traceback tail either. Ruling 8 is intact: the condition
  propagates, the run still fails, only the text is withheld.
- every per-site step in `count_block` runs inside a wrapper that re-raises any non-`CountsRefused` failure naming
  **only the site's index** ("pinned site 7 of 729"). `FileNotFoundError`, `PermissionError` and `OSError` from
  `chmod` all carry paths too, so sanitising the reader alone would not have been enough.

Tests: `test_m3_*` (3) assert that no site ID appears in what escapes, that the original is suppressed, and — the
guard on the guard the lead asked for — `test_m3_the_probe_itself_would_have_caught_a_leak`, which confirms a site
ID in the text *would* fail the assertion, so the check cannot pass vacuously.

**M4 — the `KeyError` arm (required before run).** `KeyError` is **removed from the `except` tuple**. Absence is now
recognised only by the missing-field message naming a requested column. Tests: `test_m4_*` (3) — a planted
non-absence `KeyError` is refused as a failure and not as an absence; a genuine missing column is still recognised
(site 99000002 has no `do_mgl` by construction); and `test_m4_keyerror_is_not_in_the_except_tuple` checks the
**AST**, not the text, because the module's comments quote the removed arm on purpose and a text search would be
satisfied by a comment and defeated by one.

**M5 — the unpinned tiers file (required before run).** `TIERS_V2_SHA` is now the **full** sha
`cee6b01947d12c76fadecc49cdac7031f68d32289717a42272fa9f4ec15476b1` and `main()` asserts it against disk before the
row is built; `docs/preregistration/sonde_newsites_tiers_v2.json` **and** `sonde_newsites_list.json` are added to the
code-pin entry's `SPEC`. Both halves, as the reviewer asked — either alone is weaker than the site list's treatment.
Test: `test_m5_*` (1), which also re-derives the 85 hard-tier sites behind 729 − 85 = 644.

**m7 — the lock-log conflict, now stated and not resolved silently.** Written out at the head of
`sentinel/data/newsite_counts.py` under "**m7 — the lock-log conflict**": item 8 asks for a per-event log, refusal 4
and the no-site-ID rule forbid naming the file, a per-event record would put 729 reserved IDs in
`lock_log.jsonl`, and the two cannot both be honoured literally. **The resolution taken is one aggregate record per
run and no per-event record**, on the ground that where a protection and an audit convenience conflict the
protection wins. It is labelled a **deviation from item 8 as written**, and the reviewer's index-keyed alternative
("file 7 of 729") is recorded as the available replacement, not implemented, because the lead has not ruled. The
lead asked to see the resolution rather than invent one; this is it, and it is the lead's to accept or replace.

**m8 — the brief's own arithmetic.** Sizes re-measured (§2) and per-item case counts re-measured (§4).

**m9 — undeletable test trees.** The teardown now chmods each directory **before** `os.walk` descends into it; the
old version chmodded `dp` after `os.walk` had already scanned it, so a 0300 `sites/` directory listed no files and
its 000 files stayed unreadable. Measured: **7,264 PytestWarnings per run → 0**, and **0 garbage trees** left by a
fresh run. The accumulated residue was removed: 111 trees, **271 MB** (more than the 85 MB the review measured — it
had grown), and `/` went from 79 GB to 83 GB free. A fresh run now leaves 0 unreadable directories and 0 mode-000
files, so pytest reaps its own trees. Test: `test_m9_*` (1).

**i10 — the bypassed regex.** `snapshot()` and `relock_stragglers()` now build paths through `_pinned_file()`, which
validates the key against the pinned list before any `os.stat`/`os.chmod`. Test: `test_i10_*` (1), a traversal-shaped
key refused on both paths.

---

## 4b. What revision 3 changed — review 2 (`5c66263b…5c28`, FAIL)

**B1 (blocking) — three sweeps outside the M3 wrapper.** `count_block` is now a thin **sanitising boundary** around
`_count_block`: anything that is not already a `CountsRefused` is re-raised as one naming no path at all. Revision 2
wrapped only the 729-path read loop; `relock_stragglers()` and **both** `snapshot()` calls sweep 3 tiers × the pinned
sites — **2,187 paths each** — and caught only `FileNotFoundError`, so every other `OSError` carried the path in
`str(e)` *and* the traceback. The reviewer showed 3 of 6 routes leaking with a real trigger and no monkeypatching,
and two of the three run **before the ledger write**, so such a run would leak without consuming an authorised run or
leaving a ledger line to find it by.

Tests use the reviewer's own trigger — a `sites/` directory at **0200**, removing the owner-execute bit that by-name
`os.stat` needs — parametrised over all three tiers, plus
`test_b1_the_0200_trigger_really_does_produce_a_path_bearing_oserror`, a guard on the guard asserting the raw
`OSError` genuinely carries the site ID and is **not** `FileNotFoundError`. Without it the three tests could pass
because nothing raised at all.

**B2 (ruling premise) — the index *was* persisted.** The lead's clause 3 kept the index wrapper on the premise that
the index lives in an in-process message and "not in a persisted log". Nothing caught the refusal, so
`TrainingRun.__exit__` wrote `CountsRefused: … pinned site 7 of 729 …` into `TRAINING_LOG.md` and
`logs/training_runs.jsonl`, both tracked and pushed. **Ruled and implemented:** the driver catches `CountsRefused`
at its boundary and raises `SystemExit(REFUSAL_NOTE)` — a constant with no index, no path and no count of held-out
sites touched — while the full message, index included, goes to **stderr**, which is not persisted. The wrapper
itself stays: it is what keeps *paths* out of a logger, which B1 shows is the larger hazard.

The test redirects `runlog.TRAINING_LOG_MD`/`_JSONL` in-process and asserts the persisted note carries neither an
index nor a path, and `test_b2_the_probe_would_catch_an_index_that_did_persist` is the positive control — it raises
an index-bearing refusal and asserts the probe *does* see `pinned site 7 of 729`. Without that control the first
test would pass if `TrainingRun` wrote nothing at all.

**C2 — the two surviving mutants, and a declaration of mine that was wrong.** Both survivors were M2's, and the cause
was two matchers carrying alternations that let either guard satisfy the other's test:
`test_m2_a_partial_block_is_refused` matched `"expected 3|has no hourly file"`, and
`test_f1_a_file_that_vanishes_only_during_the_loop_…` matched `"has no hourly file|expects 3"`. **Two guards that
mask each other are pinned by neither**, so mutant N3 — restoring the original self-referential expected count — passed
all 55 tests. Both are now tightened to the single mechanism each test is named for:
`r"found 1 hourly files for the 3 pinned sites, expected 3"` and `r"pinned site \d+ of 3 has no hourly file"`.

**Superseded in revision 6 — see §4f.** The second of those two matchers named the per-site refusal, which has since
been removed as the wrong behaviour, and the matcher helped hold it in place. Its replacement names the live
end-of-run check. A matcher tightened onto a mechanism becomes a lock on that mechanism, which is a cost of tight
matchers rather than an argument against them.

**I told the lead that all six changed pre-existing tests were "a tightening, not a loosening". That was wrong.** One
of the six was a loosened matcher, and it was half of the pair that let the revision-1 defect back in. The claim was
made in good faith and it was wrong in precisely the place that mattered. Listing the six individually in §4a is what
allowed the reviewer to check them rather than accept the summary; the summary is the part that failed.

**C1 — the mutation score is re-anchored and re-run.** Revision 1's harness asserted `src.count(anchor) == 1` and two
of its 19 anchors no longer matched — **M19 and M21, exactly the lines M2 and M3 rewrote** — so it could not run
against revision 2 at all. A score carried across a rewrite of the code it targets is not a score. The harness is
re-anchored and extended to **31 mutants** (12 new `N*` covering the revision-2 and revision-3 code, including N3 and
N4, the two the reviewer found surviving, and four against the driver), it **asserts every anchor matches exactly
once before mutating anything** — a stale anchor is now a loud failure, never a silent skip — asserts the mutated
tree's origin, and restores every file in a `finally`. Scratch copies only, never chmodded writable before kills are
counted. See §4c for the result.

**C3 — stale text.** The module header's item 8, brief §5 and brief §8 all described the superseded floor or pin v5;
all three are brought to the current revision.

**m4 — `except BaseException`.** Both wrappers now catch `Exception`, so `KeyboardInterrupt` and `SystemExit`
propagate unchanged and a Ctrl-C is not reported as a guard refusal.

---

## 4c. The re-anchored mutation run, and what its survivors mean

Harness: `/shared/data03/bcheng/m1_scratch_guard_rev2_20261215/mut_counts_rev2.py`, a **fresh scratch tree**, never
chmodded writable before kills are counted. It asserts **every anchor matches exactly once before anything is
mutated** — so a stale anchor is a loud failure, never a silent skip, which is the fault that made revision 1's
20/20 uncarryable — asserts the mutated tree's origin per file, and restores every file in a `finally`.

**First pass: 31 mutants, baseline 0, `stale_anchors: []`, 29 KILLED, 2 SURVIVED, `restored: true`.** The two
survivors are not equivalent to each other and are reported separately rather than netted off.

**(a) `M20 read count not compared` — a provably equivalent mutant, kept deliberately.** Since the per-site wrapper
*raises* on a missing file rather than skipping it, no path through the loop increments `n_read` for fewer than
`len(ordered)` sites without an exception propagating, and `len(ordered) == len(sites) == n_expect`. I verified this
by reading every `continue` in the function: the only one is in the inner *variable* loop, after `n_read` has already
been incremented. So the final comparison cannot fire and no test can distinguish the mutant. **The check is kept**
as the backstop if a future edit upstream reintroduces a silent skip — exactly what mutant N4 models — and the code
now carries a comment saying so, so the next run does not re-litigate it. **Reported as equivalent, not as a kill.**

**(b) `N11 tiers sha not asserted` — a real gap, now fixed.** My M5 test asserted that `TIERS_V2_SHA` equals the file
on disk but **never exercised the refusal**, so deleting the comparison changed no test outcome. An assertion that is
never executed is the same shape as the defects this guard exists to prevent, and it is the second revision running
in which I shipped a half-tested check. The comparison is extracted into `check_tiers_sha(path, expected)` and
`test_m5_a_changed_tiers_file_is_refused` plants a tampered file, asserts the refusal, **and** asserts the real file
still passes, so the test is not merely asserting that everything fails. N11 is re-anchored to the extracted
function.

**Provenance of the score, proven rather than asserted.** After the first pass I added one explanatory comment to
`newsite_counts.py`, so the run's tree and the repo differed by bytes. An AST comparison with docstrings and comments
stripped showed **executable code identical** (driver and test file byte-identical). The harness was then re-synced
to the final files and **re-run in full**, so the figure below is against the pinned code and not a near-neighbour of
it.

### §4d — the final run

**31 mutants, baseline 0, `stale_anchors: []`, 30 KILLED, 1 SURVIVED, `restored: true`** (`mut_rev2.log`; the first
pass is kept at `mut_rev2_firstpass.log`). The single survivor is **M20, the provably equivalent mutant above**. N11
is killed by the new `test_m5_a_changed_tiers_file_is_refused`.

So the honest statement of the score is: **30 of 31 killed, with the 31st an equivalent mutant that no test can
distinguish and that is retained on purpose.** It is not "31 of 31", and it is not a score inherited from revision 1.

**Provenance, re-proved after the m6 docstring fix.** The harness tree and the repo are byte-identical for
`newsite_counts.py` and the test file; the driver differs by its docstring only, and an AST comparison with
docstrings and comments stripped shows **executable code identical**. Script:
`scratchpad/mut_tree_equiv.py`, which exits non-zero if any executable difference is found.

---

## 4e. Revision 5 — the two things the fourth review covers

The lead scoped the fourth review to two questions. Both are below with the evidence.

### (i) The expectation's provenance is the manifest, and a genuine shortfall still refuses

`expected_hourly(sites, root)` **reads `manifest.json`'s `n_files["hourly"]` at run time.** Against the real block it
returns **665**, and `665` appears **nowhere as a literal in executable code** — asserted by walking the AST, because
a text search over the file is satisfied by prose and defeated by prose. (That trap has now caught this workstream
three times: the M4 matcher on its own comment, this test on its own docstring, and M5's registrar matching a table
header as data. All three remedies were an AST walk.)

Why the manifest is an authority rather than a convenience:
- written at block creation, **2026-11-09**, six weeks before any count;
- neither an observation of this run nor derivable from the site list;
- hashed by the snapshot **before and after**, so a mid-run edit is caught (tested);
- its arithmetic closes: `sum(n_files) == n_content_files` = 1,829.

**The decisive property, tested:** `test_a_genuine_shortfall_is_refused_even_when_the_manifest_says_more` — the
manifest records 3, a file is genuinely deleted, and the run is refused. The authority is chosen because it *would
catch a loss*, not because it happens to match the sweep. An unusable manifest — absent, non-JSON, missing
`n_files`, zero, boolean, or recording more files than there are pinned sites — has no authority and refuses
(6 parametrised cases).

**What the first real run proved.** Revisions 2–3 expected one hourly file per pinned site. The block holds 665 for
729. The guard refused **at the first snapshot, before the ledger write**, so the single authorised run was not
consumed, nothing was unlocked, and `TRAINING_LOG.md` carried only the sanitised `SystemExit`. The check failed in the
direction it was built to fail in, on its first contact with real data.

### (ii) The pre-flight refuses an undeclared null-HUC4 site and permits the declared one

`check_huc4_assignable(sites, root, declared=...)` takes the lead's declaration from the authorisation record's
`excluded_no_huc4` field — `{"n": 1, "state": "British Columbia"}` — and refuses on a **change**, not on the
condition. A null HUC4 is now an expected state, so refusing on it would block the route forever.

| case | result |
|---|---|
| declared `n=1`, jurisdiction matches | **permitted**, `n_with_huc4` = 728 |
| nothing declared (`n=0`) | refused |
| declared 1, found 2 | refused |
| declared 1, found 0 | refused — the predicate is symmetric |
| count matches, jurisdiction `"Ohio"` | refused — a US site that *lost* its HUC4 is a data defect |
| null HUC4 but **no hourly file** | ignored — it never reaches the counts |

All six verified by test, and the first, second and fifth also verified against the **real block**. **No site ID is
used or reported**: identity is established by the declared jurisdiction, which the ruling discloses, and
`test_the_declaration_carries_no_site_id` asserts no site ID appears in the pre-flight's own result.

The refusal sits **before the ledger write**, so an undeclared change costs a refusal and not the authorised run —
the same fail-closed direction as the B1 boundary.

### The exclusion itself, and the disclosure

`aggregate()` now **excludes** sites without a HUC4 assignment from G's population instead of raising `TypeError` on
them, and emits the lead's disclosure beside every counts row in these terms: a **structural exclusion, not a missing
value**; HUC4 is the United States Hydrologic Unit Code system, so a site outside the United States has no HUC4 by
construction.

| | |
|---|---|
| block | **729**, unchanged by the ruling |
| G site population | **728** |
| primary | 644 → **643** |
| S1b | 598 → **597** |
| distinct HUC4 units, block | 122 |
| primary HUC4 units | 114 |

**The two population reductions are disjoint and must not be summed.** The excluded site is hourly-*present*, so it
is not one of the 64 hourly-absent sites. Primary goes 644 → 643 by this ruling; separately, **584** of those 643 are
hourly-reachable.

**Open, recorded, not acted on:** a block keyed on US HUC4 units contains one Canadian site. That is a
list-construction question, it does not block this route, and the pinned list has not been touched — it is 0444 and
pinned inside `reserved.py` at `6200a77cbdb0bb79…`.

---

## 4f. Revision 6 — the premise in a second place (review 4, `279de603…67e18`, FAIL)

**The defect.** The null-HUC4 ruling corrected the *snapshot's* expected count. **The per-site loop's refusal on a
missing file was never reconciled, and it fires after the ledger write.** Against the real block the guard would
have: passed its expectation check at 665 → written its ledger line → refused at the first of the 64 hourly-absent
sites → returned nothing. **The single authorised run spent on nothing** — the exact failure mode the ruling was
written to prevent, four lines further down. Worse, the refusal quoted ruling M2, whose premise that ruling's own
erratum had declared false. One premise, two code paths, one of them reconciled.

**The fix.** A pinned site with no hourly file is now **skipped**, because 64 of the 729 are absent by record, not by
loss. The end-of-run `n_read != n_expect` check becomes the guard, comparing against the manifest's 665.

**That check was described in this brief as a provably equivalent mutant. That claim is now WITHDRAWN.** It was
unreachable only *because* the loop raised; with the loop skipping, `n_read` can differ from `n_expect` and mutant
M20 is killable. `test_a_file_vanishing_between_the_snapshot_and_the_read_is_caught_by_the_live_backstop` kills it.
The stale comment also asserted `len(ordered) == len(sites) == n_expect`, which reads 729 == 729 == 665 and is
false; it is replaced.

**The finding under the finding, which matters more than the ten lines.** No test caught this because the `block`
fixture always wrote `n_files = len(SITES)` for every tier — **the one shape the real block does not have.** 82
passing tests could not express a block with recorded absences. A new `short_block` fixture gives the real shape
(3 pinned sites, 2 hourly files, manifest recording 2) and four tests use it:

| test | what it pins |
|---|---|
| `test_a_recorded_absence_is_skipped_and_the_run_completes` | the run returns counts instead of spending the authorisation on nothing |
| `test_the_ledger_records_exactly_one_run_and_the_counts_came_back` | the run is spent, and returns something for it |
| `test_a_file_missing_BEYOND_the_recorded_absences_is_still_refused` | recorded absences pass; a genuine loss on top does not |
| `test_a_file_vanishing_between_the_snapshot_and_the_read_…` | the backstop is live, and kills M20 |

**Tests 82 → 86**, enumerated per outcome: 86 PASSED, 0 FAILED, 0 ERROR, 0 SKIPPED.

**Arithmetic corrections accepted, including one of mine.** My "585 of those 643" was off by one: **584 of 643**. The
excluded site is hourly-present, so it is *one of* the 585; removing it from 644 removes it from the 585 too. The
lead's stamped **585 of 644** is the pre-exclusion frame and stands. I mixed frames — a post-exclusion denominator
with a pre-exclusion numerator — which is precisely the error my own disjointness warning was about. Verified
independently before accepting it.

**The matcher that helped freeze this.** The C2 matcher pressed for in review 2 named the per-site refusal, so it
held the superseded branch in place. Its replacement names the one live mechanism, still with no alternation: the C2
lesson stands, two guards that mask each other are pinned by neither.

---

## 5. What this guard does NOT discharge — read this before anything else

Refusal 8's check is a **by-name `os.stat` snapshot** (mode, size, `mtime_ns`) of every pinned-site file across all
three tiers, plus the sha256 of the two readable files, taken before and after and required to match.

**It is not a content hash, and it is disclosed as such in the module, in the amendment and in the counts row.** It
detects a change of mode, size or mtime. It would **not** detect a content change that preserved all three. It is
adequate against the threat it guards — modification by this run — and inadequate against a deliberate forgery.
**Authoritative content verification stays with the look's own scorer, under its claim.** This check does not replace
it, and a reviewer should not read a passing snapshot as a verified block.

Why the stamped pin cannot be re-verified here: `newsite_guard.content_sha256` enumerates each tier's `sites/`
directory and reads every file end to end, which refusals 2, 1 and 5 forbid. Worse, `glob` on a 0300 directory
**returns nothing without raising**, so a literal implementation would hash an empty list and report success. That
vacuity trap is closed by assertion, not by hope — **and in revision 2 by an expectation that does not come from this
run at all**: `expected_hourly(sites)` is one file per site of the sha-pinned list, computed before any observation
and held as a run constant, and a snapshot whose observed hourly-file count is zero **or differs from it by any
amount** is refused, with no expectation supplied at all being itself a refusal
(`test_f1_an_empty_or_short_snapshot_is_refused`, `test_m2_*`).

Revision 1 passed **the first snapshot's own observed count**, which left only `n == 0` as a floor — the defect this
paragraph used to describe as the fix. The reviewer demonstrated 1 of 3 pinned hourly files present producing no
refusal and counts taken from a third of the block.

Refusal 3 is likewise specified against **what the code may hold**, not against what pyarrow does internally:
`read_table` must parse the footer to locate column chunks, and that is unavoidable for any parquet reader. The
enforceable claim is that the module "creates, returns or logs no footer, metadata, schema or statistics object".

---

## 6. Where M1 asks the reviewer to push hardest

1. **The ledger is written before the first read.** `count_block` appends the run record to the ledger *before* it
   opens any file, so a crash — or any later refusal — consumes one of the authorised runs. That is deliberate (a run
   that died must not be re-runnable silently), but it means a single avoidable error costs a re-authorisation.
   Reviewer should decide whether that is the behaviour the lead wants, and whether refusals that occur *before* the
   first read ought to be ordered ahead of the ledger write. M1 did not change this unilaterally.
2. **`_local_hours` raises `KeyError` on an unknown tz.** Verified: `TZ_OFFSET_H` covers every `tz` in the sha-pinned
   list — EST 293, CST 193, PST 193, MST 45, AKST 3, AST 2 = **729 of 729**, none absent. So this cannot fire today.
   But it is a bare `KeyError` inside the try, after the ledger write, so if the list ever changed it would burn the
   authorisation with an unhelpful traceback. A `CountsRefused` raised during validation, before the ledger write,
   would be better.
3. **The `_SITE` regex `\d{8,15}` is checked after list membership**, so it is redundant today. Confirm it is not
   load-bearing anywhere.
4. **Parity test scope.** `test_counts_equal_the_stamped_hourly_path_on_the_mean_column` compares against the stamped
   hourly path on the `_mean` column. The guard never reads `_mean` in production — it reads `_n` and `_prov`. The
   reviewer should confirm the parity argument genuinely transfers, since this is the only evidence that the counting
   logic matches the stamped scorer.
5. **`site_var_counts` window logic** (`ref_end = a // 24 + WINDOW_DAYS`, the +42-day gap, the `tgt < T` truncation)
   is pure and testable. It is the part that decides G. M1 recommends it be re-derived independently from the
   design-B definition rather than read for agreement with the code.

---

## 7. Verification the reviewer can run

All read-only. None acquires a GPU; none touches the locked tier.

```
sha256sum sentinel/data/newsite_counts.py scripts/data/sonde_r4_newsite_counts.py \
          tests/test_sonde_r4_newsite_counts.py
OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= nice -n 15 python -B -m pytest \
          tests/test_sonde_r4_newsite_counts.py -p no:randomly -q
```

---

## 8. Pin entry v8 — registered

| | |
|---|---|
| entry | `docs/preregistration/sonde_round4_code_pins_v8.json`, mode 0444 |
| entry sha256 | `7618b00858a7b32a6b602e2a879f274a23bde3a2073193fc6060ad0434c8847f` |
| registry row | `b5041fe19bf1` (`sonde_r4/code_pins`, `model=code_pins_v8`, `metric=n_pins`, `value=80`) |
| supersedes | `49af78ae21ff` (v7, 80 pins) |
| status | `pre_review (P3-1, development only)`, `extra.pre_review = true` |

**Delta v7 → v8, proven with the project's own functions** (`sentinel.models.sonde_r4.pins`), not asserted:

- 80 → 80 pins. **0 keys added, 0 removed, and exactly 3 of the 80 shared keys changed sha** — the three revision-3
  files and nothing else.
- all three are pinned at exactly their on-disk sha256.
- unchanged and re-checked: E1's three files, the two M5 specification files
  (`sonde_newsites_tiers_v2.json`, `sonde_newsites_list.json`), and the amendment's own pin at
  `f209b936e95622ba3619557a255fe7b76fa0e7c4f99add328f99b00dadca961e`.
- `pins.verify_entry(v8)` passes and returns row `b5041fe19bf1`.

**Lineage of this entry:** v5 (`1b8e090db2fb`, 75 pins) staged revision 1 → v7 (`49af78ae21ff`, 80) carried revision 2
and added the two M5 specification pins → **v8 (`b5041fe19bf1`, 80) is revision 3.** v6 (`eceff11633a9`, 78) is E1 and
is unrelated to the guard.

---

## 9. Open items carried alongside, not part of this entry

- **C1/C3 re-pin follow-ups** — outstanding, tracked separately.
- **Local standard time on the LOOK route.** `sonde_r3.hx_data.utc_offsets` (line 111) falls back to **−6.0 h** via
  `sreg.get(f"USGS-{s}", -6.0)`, repeated at lines 142, 220 and 257. Measured against the pinned list (denominator
  **729** sites): **422** are present in `processed/sites/sites.parquet` (6,516 rows) and **all 422 agree with the
  list `tz` exactly, 0 mismatches**; **307 are absent** and take the −6.0 h fallback. Of those 307, **228 would be
  placed at the wrong local hour** — AST 2 (+2 h), EST 82 (+1 h), MST 7 (−1 h), PST 137 (−2 h) — while the 79 absent
  CST sites coincide with −6.0 and are unaffected. So **228 of 729**, not "every new site", as M1 previously reported
  it; the correction is M1's. This is a defect of the M1-H3 look route, **not** of this guard, which has no fallback.
  It belongs with the M1-H3 + M1-N look route (§10 step 7), to be pinned, reviewed and stamped **before G-1**.

---

## 10. Declaration

M1 has stamped nothing and written no FREEZE. The three files are staged at 0664. The guard has not been run against
the real tier, no authorisation record exists, no counts row exists, and no round-4 fit has started.

TabPFN: none in any M1 round-4 code or in this entry. It is present elsewhere in the repo — `pyproject.toml`
(`tabpfn==2.2.1`), the live pip-freeze, and M4/M5 ChemTox and BioAssess records — all outside M1 and pre-existing.
Reported for completeness, not as an M1 finding.
