# Independent re-review — M1 SENTINEL-Sonde round 4: the RQ4-1 exact-G counts guard, **revision 2** (2026-12-15)

**Reviewer:** independent reviewer (AI-assisted), reporting to the project lead. No workstream.
**Answers:** review 1 (`6d5b028bef513de54671abd3bed47a1bacaecdab11834dc774b5e9256e0e0fee`, FAIL: M1–M5, m7, m9) and brief
revision 2 (`63533c2e9e355aeeaed2bcdc7e095c8ad0ebd7a00269028e6a75c48d511c3882`), against amendment §2 refusals 1–8,
ruling `13a381d9c627` + erratum `ed19854a69e4`, and the m7 ruling `2a80a710d784`.

## VERDICT: **FAIL** — 1 blocking defect, 1 ruling premise that does not hold, 3 moderate, 4 minor.

**This is a much narrower FAIL than the first.** Of the seven items in review 1: **M1, M2, M4, M5, m8, m9 and i10 are
fixed and I verified each at the level of behaviour, not of signature**; **m7 is ruled** and my rejected alternative
stays withdrawn; and **M3 is three-quarters fixed** — the reader and the per-site loop are sanitised exactly as
specified, but two sweeps outside the loop are not, and a site path still escapes through them by a route that needs
no monkeypatching to trigger.

I am applying the same standard I applied to revision 1 rather than a softer one, because the schedule is now
shorter: revision 1 failed partly for a demonstrated path leak on the failure path, and the same leak is still
demonstrable here through a different function. The fix is about five lines in one place. Re-review should take
minutes.

The second item (**B2**) is not a code defect but a factual correction to clause 3 of tonight's m7 ruling: the index
in M1's M3 wrapper **is** persisted, which the ruling assumed it was not. I measured it. That is the lead's call, not
a defect I can grade.

---

## 0. Provenance

**Hashes computed at 2026-12-15T17:19:56−05:00, immediately before this verdict was written**, identical to the
values measured at **17:03:55−05:00** before the re-review began.

| sha256 | mode | size | path |
|---|---|---|---|
| `a58379f12cc5438788fd72710a4d2653b16ce232561d3e512631a0449691e6a8` | 0664 | 23,060 | `sentinel/data/newsite_counts.py` |
| `868001719203cbf65b3eeb5f9b29e0d9f5644a6af27c9e83d26a64ccd13ebb87` | 0664 | 7,195 | `scripts/data/sonde_r4_newsite_counts.py` |
| `71e52c84b2c8fc2fd0def2634394ca801a305071b209a724f41a3f0049709e71` | 0664 | 32,133 | `tests/test_sonde_r4_newsite_counts.py` |
| `17e762bf00a76c49e3c3cd21190a6225fb3a78cacaf703b7d41c9be2fcdfb9a2` | 0664 | 6,663 | `scripts/data/sonde_r4_codepin.py` |
| `d99533b7a6fff9b4ad64c790e6ab69da6dda343cba45f8c70101b8c844f5bec0` | 0444 | 16,150 | `docs/preregistration/sonde_round4_code_pins_v7.json` |
| `63533c2e9e355aeeaed2bcdc7e095c8ad0ebd7a00269028e6a75c48d511c3882` | 0664 | 20,480 | brief revision 2 |
| `e8ea4d7473acf49be75788e16585a7730ffe55c227929fde444c45a2d7c30bdf` | 0444 | 6,331 | `…lead_ruling_m7_lock_log_20261215.md` (row `2a80a710d784`) |
| `f209b936e95622ba3619557a255fe7b76fa0e7c4f99add328f99b00dadca961e` | 0444 | 38,594 | `sonde_round4_amendment.md` (unchanged) |

**Review tree.** `/shared/data03/bcheng/review2_m1_counts_20261215/tree`, rsync'd from the repo at **17:06**, i.e.
rebased on pin v7; all four artefacts re-hashed inside it and identical to the table. Every run asserted the imported
module's `__file__` lay inside that tree **and printed the module's sha256** before collecting a test. Mutation
workspaces (`tree.mut`, `tree.mut2`) were diffed back to the baseline and deleted; nothing was chmodded writable.

**Hygiene.** No GPU (`CUDA_VISIBLE_DEVICES=` on every call); no lock file touched; 4 threads, `nice -n 10`; `/` went
79 → **83 GB** free and stayed there. **The real tier was never read, listed, stat'd or chmodded**: no
`processed/sonde_newsites` path appears in any command I ran, and every probe built its own synthetic block under
`/shared/data03/bcheng`. The repo's `TRAINING_LOG.md` was not written by me (§3 B2's probe repointed
`runlog.TRAINING_LOG_MD` in-process to a temp file; the repo copy's 17:18 mtime is another workstream).

**Reviewer's own §11 compliance, disclosed.** I ran several **read-only** inspection commands as `python3 -B -I -c …`
and `python3 -B -I - <<'EOF'` (stdin) — both forbidden by §11 and logged in m7 ruling clause 8 as a recurring slip. A
reviewer who commits the rule he is reviewing should say so. No finding depends on them: the pin delta, the test
runs, every mutation run and every probe were file-based scripts run with `-B -I`, and each `-c`/stdin result
(registry rows, pin keys, anchor counts, list facts) is reproducible from a file-based script.

---

## 1. The seven items of review 1, verified

### M1 — run-time code pin. **FIXED.**

`main()` now opens with `entry_sha, _body, codepin_row = pins.verify_entry(must_pin=PINNED_FILES)` and
`PINNED_FILES = ("scripts/data/sonde_r4_newsite_counts.py", "sentinel/data/newsite_counts.py")`. Measured with the
project's own function: `pins.verify_entry(must_pin=PINNED_FILES)` returns entry sha `d99533b7a6ff…` and row
**`49af78ae21ff`**, 80 pins. The row goes into the counts row via `**pin`.

The second half is stronger than I asked for: `authorise()` now also requires `module_sha256` and checks it against
`_sha(Path(__file__).resolve())`, so the lead's record pins the module that does the work, not only the driver.
Mutants N9 (drop the `module_sha256` check) and N12 (drop `verify_entry`) are both killed.

**Service note for the stamp:** the authorisation record must now carry four fields, or the run refuses —
`script_sha256`, `module_sha256`, `g_definition` = `"rows_ge30"`, `authorised_runs` — at mode 0444. Also note that
`verify_entry` re-measures all 80 pinned objects, including two directory aggregates under `$RUNS`; in my run that
took about two minutes. Expect the counts run to hash before it starts. Not a defect.

### M2 — the vacuity trap. **FIXED, confirmed at the level of behaviour.**

`expected_hourly(sites)` returns `len(sites)`; `count_block` computes `n_expect = expected_hourly(sites)` **before**
`relock_stragglers` and before either snapshot, and passes it to both; `snapshot()` refuses when `expect_hourly is
None` and refuses on any inequality.

My PROBE3 re-run, parametrised over how many of 3 pinned hourly files exist (denominator 4 cases):

| present | result |
|---|---|
| 0 of 3 | **REFUSED** — "the snapshot found no hourly file for any pinned site: a check that passes by finding nothing is refused" |
| 1 of 3 | **REFUSED** — "the snapshot found 1 hourly files for the 3 pinned sites, expected 3: refused…" |
| 2 of 3 | **REFUSED** — "the snapshot found 2 hourly files for the 3 pinned sites, expected 3: refused…" |
| 3 of 3 | returns `n_files_read=3`, `n_hourly_files_expected=3`, `expected_from = "sha-pinned new-site list (lead ruling M2); never an observation of this run"` |

The old defect is dead: 1-of-3 used to return counts from a third of the block. And the floor is **not optional** —
`snapshot(root, sites)` on a *complete* block (so `n == 0` cannot mask it) refuses with "snapshot() requires
expect_hourly from expected_hourly(sites) (lead ruling M2)". The refusal that fires first on a partial block is the
ruled one (the snapshot's expected-count message), with the per-site index refusal as a second line.

One qualification, graded at **C2** below: the behaviour is right, but the *test suite* does not pin it.

### M3 — the path leak. **PARTIALLY FIXED: 3 of 6 routes closed; see B1.** Covered under §2.

### M4 — the `KeyError` arm. **FIXED.**

`KeyError` is out of the `except` tuple; the handler is `except pa.ArrowInvalid as e:` and absence is recognised only
by the missing-field message naming a requested column. Measured:

- a planted `KeyError("filesystem handler registry lookup failed")` from `read_table` → `CountsRefused: KeyError
  while reading pinned site 1 of 3…`, i.e. **refused as a failure, never as an absence**, with no site ID in the text;
- a **genuine** missing column still reads as absence: `("99000002", "do_mgl")` absent from `per_site_var` while
  `("99000002", "temp_c")` is present, 3 files read.

**The AST test is the right instrument and it bites.** `test_m4_keyerror_is_not_in_the_except_tuple` walks every
`ast.ExceptHandler`, collects the caught names via `ast.unparse`, asserts `"KeyError" not in caught` and that some
handler still catches `ArrowInvalid`, then separately asserts no `isinstance(…, KeyError)` survives among
`ast.Call` nodes. I confirmed it fails when the arm comes back: mutant **N8**, which restores both
`except (pa.ArrowInvalid, KeyError)` *and* `missing = isinstance(e, KeyError) or any(…)`, is **KILLED by that AST
test and by `test_m4_a_non_absence_KeyError_is_not_swallowed`** — two independent instruments, one static, one
behavioural.

### M5 — the tiers file. **FIXED.**

`TIERS_V2_SHA` is the full 64-character sha and `main()` asserts it against disk before the row is built. Both spec
files are now pinned (the `+2` of the v7 delta) at their on-disk shas:
`sonde_newsites_tiers_v2.json` → `cee6b01947d12c76fadecc49cdac7031f68d32289717a42272fa9f4ec15476b1`,
`sonde_newsites_list.json` → `6200a77cbdb0bb7963e6373a962374a764a6577bd7b945a42530a2b2e4e8b720`. Mutant N11
(truncate the sha back to a prefix) is killed by `test_m5_…`.

### m7 — the lock log. **RULED. My alternative stays withdrawn, and the lead's reasoning is correct.**

I checked the reasoning as invited, and it holds — with one correction that makes it **stronger**, not weaker.

`sonde_newsites_list.json` is git-tracked (`git ls-files` confirms; last touched in `0dfd3d2`), its sha256 is pinned
in code at `sentinel/data/reserved.py:24` (`NEWSITE_LIST_SHA256 = "6200a77cbdb0bb79…"`), and `reserved_ids()` returns
`frozenset(s["site_no"] for s in json.loads(raw)["sites"])` after refusing a changed sha. So the mapping from
position to site is published, pinned and load-bearing. An index-keyed log is a site-ID log with one join in the way.
**Correction to clause 2's figure:** the file holds **729** site entries, not 1,027 — `n_sites: 729` and `sites:
list of 729`, and all 729 are the reserved set (`reserved_ids()` is exactly that array). The join is therefore
**1 : 1**, not 729-of-1,027, and it is *order-independent*: `count_block` iterates `sorted(sites)`, so an attacker or
an auditor needs only the public file and `sorted()`, not the file's internal order. The ruling's conclusion stands
on firmer ground than the ruling states.

The deviation is disclosed where the ruling says it should be: `newsite_counts.py` carries a titled section
"**m7 — the lock-log conflict, and how it is resolved (stated here rather than left silent)**" naming both clauses,
the 729 IDs a per-event log would write, the resolution, and the sentence "**This is a deviation from item 8 as
written, and it is the lead's to accept or replace.**"

### m8 — the brief's arithmetic. **FIXED for sizes and per-item counts; two sections are still stale (C3).**

All four sizes in brief §2 match disk exactly. The per-item case table now adds to 55 and I reproduced the two it
corrects: item 1 is **13** (10 parametrised + 3) and item 2 is **6**.

### m9 — undeletable test trees. **FIXED, measured on my own run.**

The teardown now chmods `tmp_path`, then each directory in `dn` **before** `os.walk` descends. Measured in my rebased
tree: **0 PytestWarnings** in a 55-test run (was 7,264), **0 `garbage-*` trees before and 0 after** — my own review
run added none — and `/tmp/pytest-of-bcheng` is down to 104 KB. `/` is at 83 GB free, as the brief states.

### i10 — the bypassed regex. **FIXED.**

`snapshot()` and `relock_stragglers()` both build paths through `_pinned_file()`, which validates the key against the
pinned list and the tier before any `os.stat`/`os.chmod`. Mutant N10 (drop the validation) is killed by `test_i10_…`
and `test_item5_…`.

---

## 2. B1 — BLOCKING: `relock_stragglers()` and both `snapshot()` calls are outside the M3 wrapper

The M3 remedy is in two parts and the first part is exactly right. `_read` converts a non-missing-field
`ArrowInvalid` into `CountsRefused` carrying the condition only, `from None`; and every per-site step runs inside a
wrapper that re-raises anything else as `CountsRefused` naming only `f"pinned site {idx} of {len(ordered)}"`.

But `count_block` calls three functions over tier paths **outside** that wrapper — `relock_stragglers(root, sites)`
and `snapshot(...)` twice — and each catches only `FileNotFoundError` around its `os.stat`. Every other `OSError`
propagates with the path in it. Those three calls touch **3 tiers × 729 sites = 2,187 paths each**, versus 729 inside
the wrapper.

**Demonstrated with a real OS trigger, no monkeypatching:** set a tier's `sites/` directory to mode 0200, i.e. remove
the execute bit that by-name `os.stat` needs (the amendment records these directories at 0300; `X_OK` without `R_OK`
is precisely the property the whole snapshot design rests on, per erratum `ed19854a69e4`). Six routes tried,
denominator 6:

| route | where | result |
|---|---|---|
| C1 `relock_stragglers` → `os.stat` | **outside** | `PermissionError: [Errno 13] Permission denied: '…/hourly/sites/99000001.parquet'` — **site ID in `str(e)` and in the traceback** |
| C2 first `snapshot` → `os.stat` | **outside** | same — **site ID in `str(e)` and in the traceback** |
| C6 final `snapshot` → `os.stat` (mode dropped mid-run) | **outside** | same — **site ID in `str(e)` and in the traceback** |
| C3 `jit_unlock` → `os.chmod` EPERM | inside | `CountsRefused: PermissionError while reading pinned site 2 of 3…` — no ID anywhere |
| C4 pyarrow read error carrying the path | inside | `CountsRefused: parquet read error … NOT the missing-field case…` — no ID anywhere |
| C5 missing hourly file | inside | `CountsRefused: the snapshot found 2 hourly files for the 3 pinned sites, expected 3…` — no ID anywhere |

Three of six leak. The traceback carries the path as well as the message, so `TrainingRun`'s `traceback tail` would
persist it even if the message did not. And note where C1 and C2 sit: **before the ledger write**, so such a run
leaks without even consuming an authorised run or leaving a ledger line to find it by.

How reachable is an `OSError` that is not `FileNotFoundError`? It needs an ownership or mode anomaly, not a bug:
a `sites/` directory restored or left at any mode without owner-execute; a straggler file owned by another user, so
`chmod` returns EPERM — this is a shared host, and `/shared/data03/bcheng` is group-root; an interrupted
`lock_newsites.py`; EIO or ESTALE on a non-local mount. Low probability, and the consequence lands precisely when
something has already gone wrong, which per the lead's own standard is when the protection has to hold.

**Fix.** Wrap the three sweeps the way the loop is wrapped — or, simpler and less to get wrong, put the whole body of
`count_block` inside one sanitising boundary, with the per-site wrapper nested inside it for the index. Either way
the escaping exception must name no path. One test per sweep, with the 0200-directory trigger above, which needs no
monkeypatch.

---

## 3. B2 — the m7 ruling's clause-3 premise does not hold: the index **is** persisted

Ruling `2a80a710d784` clause 3 keeps M1's index wrapper on this ground:

> "There the index appears in an *exception message* raised and sanitised in-process, **not in a persisted log** …
> 'Pinned site 7 of 729' in a refusal is safe; the same string appended to a tracked file 729 times is not. **The
> same token is safe in one place and unsafe in another, and the difference is persistence.**"

The distinction is the right one. The factual premise is not met by the driver as pinned, because nothing catches the
refusal: `main()` calls `count_block` inside `with TrainingRun(...)`, `TrainingRun.__exit__` appends
`f"{exc_type.__name__}: {exc}"` plus an 800-character traceback tail to `TRAINING_LOG.md` and
`logs/training_runs.jsonl`, and returns False.

**Measured** (with `runlog.TRAINING_LOG_MD`/`_JSONL` repointed in-process to a temp file — the repo's log was not
written): raising the wrapper's own message inside a `TrainingRun` block produced, in `TRAINING_LOG.md`:

```
- **Notes**: CountsRefused: PermissionError while reading pinned site 7 of 729; the run is refused and the error …
```

and in `training_runs.jsonl`, `status: "❌ Failed"`, `notes[0]` with the same string. `TRAINING_LOG.md` is
git-tracked and pushed.

So, by the ruling's own evidentiary standard (clause 5: "the evidentiary content is 'this run touched these held-out
sites', and an index carries it exactly as well as an ID"), a failed counts run persists evidence of contact with one
specific held-out site, joinable 1 : 1 against a published, pinned list. The difference from the rejected proposal is
**magnitude and frequency — one index on failure versus 729 per run — not kind.**

I am not re-raising the index-keyed per-event log; it stays withdrawn. This is the converse: the *accepted* remedy
uses the same construct in a place the ruling believed was non-persistent. The lead should decide between

- accepting it explicitly, on the ground that one index on failure is the minimum needed to make a failure
  actionable and is 729× smaller than what was rejected — in which case clause 3's "not in a persisted log" should be
  corrected to "persisted only on failure, one index, accepted"; or
- closing it in the driver: catch `CountsRefused` in `main()` and exit with a message carrying no index (the index
  can go to stderr, which is not persisted), so that nothing index-bearing reaches `TrainingRun.notes`.

Either is a one-line change. What should not happen is the stamp resting on a premise that the code does not meet.

---

## 4. Moderate

**C1 — the mutation evidence in the brief is revision 1's, and the two stalest mutants are the two that matter.**
Brief §4 still reads "**Mutation testing: 20 of 20 mutants KILLED** … log `mut_counts5.log`". That log is from 10:50
and was run against revision 1 (`ec7c275a…`, 16,078 B). Of the **19 distinct anchor strings** in
`mut_counts.py` (20 mutants; M12 and M16 share one), **17 still match the revision-2 module exactly once and 2 do
not** — and the two are **M19** (`if expect_hourly is not None and n != expect_hourly:`) and **M21**
(`if not missing:\n            raise`), i.e. precisely the lines M2 and M3 rewrote. The harness asserts
`src.count(a) == 1` before mutating, so **it cannot run against revision 2 at all**. The brief should either rerun it
or label the 20/20 as revision-1 evidence; as written it reads as current.

My own run against revision 2, 12 mutants in my own scratch copy, mutated-module origin asserted on every run, file
restored and workspace deleted: **10 KILLED, 2 SURVIVED** (denominator 12). The ten killed cover M1 (×2), M2 (×2),
M3 (×3), M4 (the arm coming back), M5 and i10, each by a test named for that defect.

**C2 — the two survivors are both M2, and two alternation matchers are why.** `N3` (calibrate the expected count to
what the run observed — *the original M2 defect*) and `N4` (turn the per-site missing-file refusal back into
`continue`) each **survive all 55 tests**. The cause is that the two guards mask each other and the tests accept
either: `test_m2_a_partial_block_is_refused` matches `"expected 3|has no hourly file"`, and
`test_f1_a_file_that_vanishes_only_during_the_loop_is_refused_not_skipped` matches `"has no hourly file|expects 3"`.

I proved the diagnosis rather than asserting it. **Changing only those two matchers to the specific mechanism each
test is named for — no production-code change — leaves the baseline at 55/55 passing and KILLS both mutants**: N3 by
`test_m2_a_partial_block_is_refused`, N4 by `test_f1_a_file_that_vanishes_only_during_the_loop_…`. So the remedy is a
two-line test change, already shown to work.

To be exact about what this does and does not mean: the *behaviour* is correct — PROBE A shows every shortfall
refused, and the message proves the ruled mechanism is the one that fires first. What is missing is that the suite
pins it. Today either guard alone would pass the tests, so a later edit to `expected_hourly`'s call site would not be
caught. Given that this is the finding that failed revision 1, it should be the most tightly pinned line in the file.

**C3 — three stale texts that describe the defect rather than the fix.** §2's disclosures are text obligations, so
text that contradicts the code matters here more than usual.

1. `sentinel/data/newsite_counts.py` (`a58379f1…`), module header, item 8: "…the expected file list comes from the
   sha-pinned site list, and a snapshot whose observed hourly-file count is zero, **or differs from the first
   snapshot's**, is REFUSED." That is the self-referential floor the review failed. The code,
   `snapshot.__doc__` and `expected_hourly.__doc__` are all correct; only the header — what a stamping lead reads
   first — still says the old thing.
2. Brief §5 repeats the same sentence verbatim.
3. Brief **§8 is still titled "Pin entry v5 — registered"** and documents v5 (0444, 14,656 B, `54ff8e80…`, row
   `1b8e090db2fb`, 75 pins, superseding v4) in a brief whose artefacts are pinned by **v7**. The v7 facts are correct
   in the coordinator's message and in the registry; they are absent from the brief.

---

## 5. Minor

**m4 — `except BaseException` in the per-site wrapper** also catches `KeyboardInterrupt` and `SystemExit`, so a
Ctrl-C mid-run becomes `CountsRefused: KeyboardInterrupt while reading pinned site k of n` and `TrainingRun` records
"❌ Failed" rather than "⚠️ Interrupted". Catching `Exception` and re-raising the two bare would keep the sanitising
property and the distinction.

**m5 — the end-of-run count comparison is now unreachable.** With the loop refusing a missing file at its index,
`n_read` always equals `len(ordered)` = `n_expect`, so `if n_read != n_expect:` cannot fire; mutant N4 confirms it
(removing the loop refusal is what makes that branch fire). Harmless belt-and-braces — keep it — but the alternation
matcher in `test_f1_a_file_that_vanishes_only_during_the_loop_…` names a branch that can no longer run, which is part
of why C2 slipped through.

**m6 — the driver docstring is stale on the authorisation.** Line 6 still says the record pins "THIS file's sha256";
since M1 it must pin both files (`script_sha256` and `module_sha256`), and the module refuses without the second.

**m7 — the lead's list figure.** Recorded under §1/m7 above: 729 entries, all reserved, not 1,027 of which 729. The
correction strengthens the ruling.

---

## 6. The six changed pre-existing tests, audited one by one

The brief's claim is that every change is a tightening, not a loosening. I diffed revision 1
(`51197b5868c97d4f62f1fa2213ea0db4fd2de053d3c3a17797f4bbc954ad6f69`, preserved in my first review's scratch tree)
against revision 2 (`71e52c84b2c8fc2fd0def2634394ca801a305071b209a724f41a3f0049709e71`). Exactly six test functions
plus the fixture changed — no undisclosed edits, no deletions.

| # | test | change | verdict |
|---|---|---|---|
| 1 | fixture `block` | auth record gains `module_sha256`; teardown chmods dirs before the descent | **necessary + tightening**; the refusal it enables is asserted by `test_m1_*`, the teardown by `test_m9_*` |
| 2 | `test_item6_authorisation_record_and_run_count` | `re_auth` gains `module_sha256` | **necessary**; all four refusals and the 3-line ledger assertion unchanged |
| 3 | `test_item8_a_crash_mid_read_relocks_and_a_straggler_is_relocked_first` | `raises(RuntimeError, match="crash")` → `raises(CountsRefused, match="RuntimeError while reading pinned site")` | **faithful + slightly tighter**: it now also asserts the cause stays legible; the relock contract is unchanged, and mutant N5 (remove the wrapper) is killed by it |
| 4 | `test_f1_an_empty_or_short_snapshot_is_refused` | two `snapshot(root, sites)` calls gain `expect_hourly=NC.expected_hourly(sites)` | **necessary**; the zero branch still fires first under the monkeypatch, and the `n+1` mismatch case is retained — mutant N2 is killed by it |
| 5 | `test_f3_only_the_missing_field_arrow_invalid_is_swallowed` | expects `CountsRefused` not `ArrowInvalid`; **new** assertions that "magic bytes" and the site ID are absent and `__suppress_context__` is set; the planted message now embeds a path | **genuine tightening** — kills N6 and N7 |
| 6 | `test_f3_a_corrupt_file_fails_the_run_rather_than_reporting_zero_counts` | expects `CountsRefused`; **new** no-leak assertions | **genuine tightening** |
| 7 | `test_f1_a_file_that_vanishes_only_during_the_loop_is_refused_not_skipped` | matcher `"read 2 files but the snapshot found 3"` → `"has no hourly file|expects 3"` | **the one loosening.** It no longer pins which mechanism fired, and one of the two it names is now unreachable. This is half of C2, and tightening it to `"has no hourly file"` kills N4 |

So: six changed, five tightenings or necessary adaptations, **one loosened matcher** — plus a second alternation
introduced in the new `test_m2_a_partial_block_is_refused`. Both are C2, and both are two-line fixes with the kill
already demonstrated.

---

## 7. Evidence I reproduced

- **Tests: 55 collected, 55 passed, 0 failed, 0 errored, 0 skipped, 0 xfail/xpass**, pytest exit 0, 7.10 s. Both
  denominators measured independently: `--collect-only -q` → 55, and 55 `^PASSED` lines from `-rA`, counted per
  outcome rather than from progress dots. 0 PytestWarnings.
- **All three round-4 suites: 100 passed, 0 failed, 0 errored, 0 skipped** — 55 counts guard + 5
  `test_sonde_r4_stack.py` + 40 `test_sonde_r4_gbm_forecast.py`, exit 0, 24.45 s. One caveat in my own setup, not a
  defect: `test_the_real_s1_rows_are_live_and_hold_five_leads_each` reads `REPO_ROOT/results/registry.jsonl`, which
  my rsync had excluded; it passes once the registry is present. I note it so nobody reproduces my first run and
  reports a phantom failure.
- **Pin v7 delta, measured with `pins.pin_of` / `verify_entry`:** 78 → 80, **+2 added, 0 removed, exactly 4 of the 78
  shared keys changed** — the four being `newsite_counts.py`, the driver, the test file and `sonde_r4_codepin.py`,
  each from its revision-1 sha to its revision-2 sha as listed in §0. **All 80 pins re-measure correct: 0 of 80
  mismatch or error.** Registry row **`49af78ae21ff`** (`code_pins_v7`, `n_pins` 80, `pre_review` true, supersedes
  `eceff11633a9`), entry sha matching disk. `latest_entry()` → v7.
- **The guard still has not run:** no `sonde_round4_counts_authorisation.json`, no
  `$RUNS/sonde/round4/` directory, and **0 registry rows** matching `sonde_r4/newsite_counts`.
- **The amendment is unchanged** at `f209b936e956…`, its stamped revision-4 sha.

---

## 8. What the lead should do

1. **Do not stamp yet.** Fix **B1** (wrap the three sweeps, or the whole body, so no escaping exception carries a
   path; one test per sweep with the 0200-directory trigger). Decide **B2**. Both are small; B1 is about five lines.
2. **Close C2 while B1 is open** — it is two matchers, and I have shown both mutants die when they are tightened.
   The finding that failed revision 1 deserves a test that pins it rather than one its sibling guard can satisfy.
3. **Re-run the mutation harness against revision 2, or relabel the 20/20 as revision-1 evidence** (C1). Two of its
   anchors no longer exist, and they are the two covering M2's and M3's code.
4. **Correct the three stale texts** (C3), the module header first.
5. **Note for the record:** M2, M4, M5, M1, m8, m9 and i10 are genuinely fixed, each verified here by behaviour —
   PROBE3 is dead, the `KeyError` arm cannot return without two tests failing, the module is sha-bound at run time
   twice over, and a 55-test run now leaves nothing behind. The rebuild did what it said. What remains is one
   unwrapped boundary and one premise to reconcile, and the §2 gate still stands in the meantime: no authorisation,
   no ledger, no counts row, 0 rows.

---

*Review staged at 0664, unstamped, not chmodded 0444. No workstream file was edited. Hashes in §0 computed at*
*2026-12-15T17:19:56−05:00, immediately before this verdict was written.*
