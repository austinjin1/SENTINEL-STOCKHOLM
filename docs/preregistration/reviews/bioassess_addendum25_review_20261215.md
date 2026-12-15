# Independent review — M5 SENTINEL-Biota round-3 addendum_25 (the defects window)

**Reviewer:** independent; belongs to no workstream; reports to the project lead.
**Date:** 2026-12-15. **Hash bracket closed 2026-12-15T17:08:57-05:00 (22:08:57Z)**; `assert_codepin` re-verified
2026-12-15T17:09:06-05:00.
**Reviewed against:** `docs/preregistration/bioassess_round3_lead_ruling_f1_and_defects_errata_20261215.md`
(`8e88da7e53d222e2b9dff36e87ea9a333d09a37529efebddfc7d701e9897ba59`, stamp row `0c64c818515e`) — the **amended**
text, with the six errata applied and the withdrawn instructions treated as withdrawn.

## VERDICT: PASS WITH CONCERNS

The four defects are genuinely fixed and — for the first time in this sequence — **genuinely executed by tests**. I
verified by execution, not by reading, that every changed line runs under a test, and I reproduced the before/after
evidence in scratch copies. M5's correction of the lead's inverted D-TABLE-SEED mechanism is **right**, and I
confirmed the inversion independently by planting an inert `--seed`.

The concerns are not in the staged code. They are: **two items the amended ruling assigns to "the a25 window" are
not in the a25 staged set** (H-1); the regression's **stated denominator is not the set the sentence describes**
(M-1); and one counting instrument **reports a number when its population is unreadable** (M-2) — the exact fault
the instruments exist to prevent.

Nothing was installed. No 0444 or pinned file was edited. No GPU was acquired. The a24 pin passes for all 288 files
at close.

---

## 0. Hash bracket, both directions

Computed immediately before this verdict (17:08:57-05:00). All match the bytes I reviewed.

| File | sha256 | mode |
|---|---|---|
| `a25_stage/docs/preregistration/bioassess_round3_addendum_25.md` | `46953cf900e8a69076aeb29b4284583d754cab849d5083bc1a9b2a1a78e6bb18` | 0664 |
| `a25_stage/scripts/eval/bioassess_f_fdev.py` | `dc5ae105befadfc8d0802380d2b7264f01b9c0e1086212af3ce4491c0e10aaa0` | 0664 |
| `a25_stage/tests/test_bioassess_r3_a22.py` | `9e207d5bcaf3e9f86eedaed1ec94c11f5263aa634f974f2db8910e8a0c99d2d2` | 0664 |
| `a25_stage/tests/test_bioassess_r3_a25.py` | `9be9f01d655f9d71ca9f7ce9b2612faa8737b21be7ef3d825a70eb6735f3214b` | 0664 |
| `a25_stage/docs/plans/round3/M5_round3_plan.md` | `25600d56b9a68bd784a6367fa92767d7a3f9b6ca735d67b2bd7adda77671bb90` | 0664 |
| `fdev_r3/seed_replicates_25_20261215.sh` | `cee58ae2fd53314a4430940236cd70016137b8719be7a06992b80f15c2a81656` | 0664 |
| `fdev_r3/seed_gpu_25_20261215.sh` | `80679951a4e271b38e7447ebf8b8510ef6abe8d20fc67f46ad211c2986be9101` | 0664 |
| `fdev_r3/count_passes.sh` | `8548dedafa4ef0cb2019f35ee0f5d8f97a9ec2c38ad2395966ced029b2b8dc98` | 0664 |
| `fdev_r3/count_tests.sh` | `57494c1eb3d6fbe275e45445cc080234c27c2c56b0793dbffad27a013eaade8b` | 0664 |
| `fdev_r3/count_planref.sh` | `b638b33b66e069dbf4131829dd285e0a569eefc76a14fd64479307226b41d625` | 0664 |

Governing texts, verified from disk and against the short shas the entry quotes (the entry's three-column header
table is correct in all three):

| Record | sha256 on disk | entry quotes | mode |
|---|---|---|---|
| F-1 + six errata (row `0c64c818515e`) | `8e88da7e53d222e2b9dff36e87ea9a333d09a37529efebddfc7d701e9897ba59` | — | 0444 |
| defects ruling (row `932b1be59c03`) | `a56ee5c9e07628ec3e2b519abdc62327e577621df731d3263401b3e474d1765c` | `a56ee5c9e07628ec…` ✓ | 0444 |
| its erratum (row `4b04d6abeb86`) | `73a809b2dff963285bae05cd7d5c641fe3dde6366d36f4c81cfd7f19119f1f9b` | `73a809b2dff96328…` ✓ | 0444 |
| disk-floor determination (row `16249d84ccf0`) | `16249d84ccf01dcddff7b9f8bb4259541614a954f9cc2c9076b6c4f2ddaf3c10` | `16249d84ccf01dcd…` ✓ | 0444 |
| addendum_24 (the current pin) | `c6a2dec2dd0015658826c1ee1406cfe0fbaa8b812b6ecbb39b1590a3397ced59` | `c6a2dec2dd001565…` ✓ | 0444 |

Repo files that must not have moved, at close:

| File | sha256 (16) | mode | mtime | state |
|---|---|---|---|---|
| `scripts/eval/bioassess_f_fdev.py` | `ece1f538b74ad8d1` | 0444 | 2026-12-15 04:14:02 | a24 pin, untouched |
| `tests/test_bioassess_r3_a22.py` | `b11d42fefdd99046` | 0444 | 2026-12-15 04:14:15 | a24 pin, untouched |
| `scripts/eval/bioassess_f_final.py` | `c4265208eae492c2` | 0444 | 2026-12-15 07:03:29 | a24 pin, untouched |
| `tests/test_bioassess_f_final.py` | `7ac0ea54ec5c6c91` | 0664 | 2026-12-14 19:45:40 | a24 pin, **not updated** (see H-1b) |
| `scripts/eval/bioassess_r3_register_codepin.py` | `a6ea3ea6c6d92b6e` | 0664 | 2026-12-08 03:28:54 | a24 pin, **not fixed** (see H-1a) |

**`assert_codepin` at close: 288 pinned keys, 0 mismatches, PASSES** for entry sha `c6a2dec2dd001565…`. Disk on `/`
83 GB free (floor 65). 6 CPU `refs` lanes still live; I took no GPU and no lock.

### Brief-side erratum, recorded as the lead asked

The addendum_25 sha256 in my brief (`3462f0d6d1de2e91…`) was **stale**. I computed `46953cf900e8a690…` from disk at
16:46:28, **before** the coordinator's correction reached me, and reviewed those bytes (376 lines, 0664, mtime
16:45:25). The other four staged shas and all five `fdev_r3` script shas matched the brief exactly. **This is the
brief's fault, not the workstream's**, and is recorded only because the brief itself gated on exactly this class of
error.

### Method

Two scratch trees at `/shared/data03/bcheng/review_a25_20261215/`, cut from the working tree and **rebased on the
a24 pin** (`tree_a24` carries the pinned bytes verbatim; `tree_a25` carries the three staged files). The a25 test
file was placed in **both**, so it runs against old and new bytes. Nothing was installed; no scratch tree was
chmod'd writable before counting; the only repo write is this review. The repo's `HEAD` moved under me three times
during the review (other workstreams committing, `17d3d9e` → `95a796a`); none of the five files above moved, which
is why the bracket is recomputed at close.

---

## 1. D-TABLE-SEED — PASS, and the lead's mechanism was indeed backwards

**The read path, read from the code.** `stage_table` (line 1117) → `load_references` (921) → `stored_targets` (861)
→ `_unit_frames(track, model, units)` (842). **`stored_targets` has no `seed` parameter at all** and calls
`_unit_frames` with its default `seed=0`. I also found **two further seed-0 reads in the same stage** that the entry
does not name: `stage_table:1142` → `missing_references` → `stored(...)` at 1006 and `memlm_missing_all` →
`stored(...)` at 972, both at the default. The stage is seed-blind in **three** independent places, not one. The
only seed-parameterised read in the runner is `replicate_inventory:1525`, which is `replicates`, not `table`.

`--seed` is a **global** argparse argument (`main()`, `--seed`, `type=int`, `default=0`) available to every stage,
`table` included.

**The refusal fires — my own probe, not M5's test.** I drove `stage_table` directly in both trees with a sandboxed
registry and seed-0 predictions stored for 8 units × 2 models, outside the a25 test file
(`scratchpad/probe_seed.py`):

```
tree_a24 (a24 pinned bytes)
  seed=0: RETURNED rc=0; rows=8; config={"seed": 0, "track": "F-A"}; notes='Round 3, French development, seed 0. …'
  seed=1: RETURNED rc=0; rows=8; config={"seed": 0, "track": "F-A"}; notes='Round 3, French development, seed 0. …'
  seed=2: RETURNED rc=0; rows=8; config={"seed": 0, "track": "F-A"}; …
  seed=7: RETURNED rc=0; rows=8; config={"seed": 0, "track": "F-A"}; …
tree_a25 (staged bytes)
  seed=0: RETURNED rc=0; rows=8; config={"seed": 0, "track": "F-A"}; notes='Round 3, French development. PRE-REVIEW (P3-1).'
  seed=1: REFUSED SystemExit -> --seed 1: 'table' scores the stored seed-0 predictions only (…)
  seed=2: REFUSED SystemExit -> --seed 2: …
  seed=7: REFUSED SystemExit -> --seed 7: …
```

This settles three things at once.

1. **`--seed` was provably inert.** Seeds 0, 1, 2 and 7 all returned, all wrote the **same 8 rows with the same
   values**, all labelled `config.seed == 0`. The hardcoded `0` was **true of the data**, exactly as M5 says.
2. **The lead's prescribed fix would have manufactured the fault the lead described.** Because the data read is
   byte-identical across seeds, replacing the literal `0` with `seed` would have attached a seed-1 label to seed-0
   scores. **M5 was right to refuse to apply it.** This is the single most important finding of the review and it
   confirms the erratum.
3. **The refusal is not narrowly scoped.** It fires for 7 as well as 1 and 2, before `log_result` is reached, and
   with `--log-registry` unset as well as set — the whole stage is seed-blind, so refusing the whole stage is right.

**The zero-coverage gap is closed, and I verified the gap existed.** Enumerating `log_registry` over the entire
`tests/` tree of the a24 bytes: **5 occurrences, all `False`; zero tests set it `True`** (`test_bioassess_r3_a20a.py:399`,
`test_bioassess_f_fdev_runner.py:62`, `test_bioassess_f_ukdev.py:368`, `:511`, `test_bioassess_r3_a22.py:31`). The
`if a.log_registry:` block that held D-TABLE-SEED had **no coverage at all** — denominator: every test file in the
repository. That is why three reviews passed it. The a25 file sets `log_registry=True` at lines 126 and 144, and the
block demonstrably executes: on the a24 bytes the test fails on a **real row's** `notes` field, which only exists if
the block ran and wrote rows.

**Changed lines, each shown to execute:** 1127-1131 (the refusal — raises under test), 1216 (`config={"track":
a.track, "seed": seed}` — asserted on a written row), 1217 (the note — the a24 failure quotes it).

**Erratum 2 confirmed (the gate was misattributed).** `stage_replicates` (1529) calls `guard`, `assert_g4`,
`load_design`, `units_of`, `track_targets`, `replicate_inventory`, `write_text`, `log`. It calls **`stage_table`
never, `log_result` never, `TrainingRun` never**, writes no registry row, and takes no `--seed` (it enumerates
`(0,) + REPLICATE_SEEDS` itself). The manifests stage is independent of D-TABLE-SEED; the withdrawn gate is
correctly withdrawn, and keeping the gate on `table --log-registry` is where the defect actually lives.

## 2. D-ARITY — PASS, and the test calls the branch

By `ast`, on the a24 bytes: `_fit_unit` declares **15** parameters `(a, run, D, cfg, name, g, guard_track, guard_g,
primary, cols, ck, device, sha, seed, deadline)`; the call at **line 686 passes 15 positional**, the call at **line
699 passes 14 positional, 0 keyword**. `deadline` therefore lands in the `seed` slot and `deadline` is absent.
Masked by the `already logged` `continue` at **lines 692-694** — exactly as worded.

Staged: line 690 passes 15 positional; line **707 passes 13 positional + `seed=`, `deadline=` by name**. `seed` is
bound at `stage_ma:650` from `a.seed` and `stage_ma:652-653` refuses `seed and a.time_only`, so the comment's claim
that `seed` is provably 0 at the timing site is **true of the code**, not just asserted.

**The test takes the branch, it does not assert about it.** On the a24 bytes the failure is raised *inside the
runner*:

```
/…/tree_a24/scripts/eval/bioassess_f_fdev.py:699: TypeError: _recorder.<locals>._fit_unit() missing 1 required
positional argument: 'deadline'
```

The stub declaring the real fifteen parameters (rather than `*a, **k`) is what makes this possible; a `*a` stub
would have absorbed the fourteen-argument call silently. The second test binds **every** `_fit_unit` call site by
`ast` against `inspect.signature`, and on the a24 bytes fails from `inspect.py:3110` with `TypeError: missing a
required argument: 'deadline'` — its own defect's reason, not an unrelated error.

## 3. D-CKSTUB — PASS, and the route was proper

The repo's `tests/test_bioassess_r3_a22.py` is **0444, sha `b11d42fefdd99046`, mtime 2026-12-15 04:14:15** — the
a24-pinned value, **unchanged at close**. The correction exists only in the staged 0664 copy. **The file was not
edited in place under a live pin.** The staged diff is one line (`a[11]` → `a[10]`) plus four comment lines; nothing
else in that file moved.

The parameter list makes `ck` index 10 and `device` index 11, and `device` is the string `"cpu"` at that call. The
**discriminating** test is the subprocess one: run against the a24 bytes it fails with

```
AssertionError: the a22 stub wrote Path(a[11]) == Path('cpu') into the cwd instead of the checkpoint a[10];
files left behind: ['cpu']
```

— the observable consequence, by execution. M5's own statement that the *other* D-CKSTUB test passes on both trees
and "proves nothing about the a22 stub" is **accurate**: that test supplies its own `a[10]` stub, so it cannot
discriminate. Candid and correctly labelled.

## 4. D-PLANREF — PASS; the disclosure is verbatim and the "label" characterisation is right

`PLAN` is at **line 70** of the a24 bytes (matching the erratum) and line 74 of the staged file. The literal
`, seed 0` is removed; `French development design` is kept.

**Verbatim: confirmed line-for-line.** I extracted the blockquote from the erratum and from the addendum and
compared: **5 lines, line-for-line identical**, and identical after whitespace normalisation. No paraphrase.

**336 of 336 as a LABEL — confirmed.** `stage_refs` (346-646) contains exactly **one** `TrainingRun`, at line 381,
with `plan_ref=PLAN`; the runner has three `plan_ref` sites in total and **all three are the `PLAN` name**, never a
literal (which is what the a25 `ast` test pins). So every `refs` pass carries the string. Running instrument 3
myself at **16:52:59-05:00**: **122 of 122** M5-F `bioassess_f/fdev_r3` rows with `config.seed` in (1, 2) carry it,
against an all-workstream denominator of 285 seed-1/2 rows, of which **0** non-M5-F rows carry it. The rise 86 → 96
→ 122 across the day **is the rule behaving as stated**. And `config.seed` is correct on every one of those rows —
the filter that finds them *is* `config.seed in (1,2)`. So: a provenance pointer that is stale, over a seed field
that is right. **Disclosed, not corrupted. The characterisation holds.**

`stage_refs` touches none of `_fit_unit`, `stage_ma`, `stage_table`, and `main()` dispatches `refs` to `stage_refs`,
so the partition **0 / 0 / 0 / 336 of 336** across D-TABLE-SEED, D-ARITY, D-CKSTUB, D-PLANREF is correct.

## 5. The launchers — PASS. **Nine stale sites over a population of eleven. Denominator: 11.**

I re-derived the population myself with the entry's stated regex
(`68|65|M3|NEON|starv|[Ff]loor|FLOOR|[Dd]isk|DISK|look`) over the two `_24_` launchers:
**6 lines in `seed_replicates_24_20261215.sh`** (10, 11, 26, 113, 114, 139) and **5 in `seed_gpu_24_20261215.sh`**
(9, 19, 31, 34, 35) = **11 candidate lines**. M5's table is line-for-line correct, including both lines it marks
**correct** (gpu 31 interpolates the variable and asserts nothing; gpu 34 is the comparison itself). **9 stale, 2
correct, denominator 11** — not the lead's seven.

**`FREE_FLOOR_GB` is assigned exactly once per file and never inside a loop — confirmed mechanically.**
`seed_replicates_24` line 26 and `seed_gpu_24` line 19, both `: "${FREE_FLOOR_GB:=68}"`, are the *only* assignments
in either file, and both sit **above the first loop keyword** (replicates: first loop at line 74/82; gpu: line 32).
What is re-read per pass is **free space**, via `free_gb()` (`df`). **Lowering the floor therefore requires a
restart, and determination item 7 is false** — correctly withdrawn. The `_25_` comment now reads "FREE SPACE
re-read every pass; the floor is fixed", which is true. I also confirmed `below 60` is a **load-average** threshold
(`load1()` from `/proc/loadavg`), correctly outside a disk-floor population.

Both launchers are **0664 and unpinned**: **0** `seed_*` keys appear among the 288 pinned files. `MARK` is
`$LOGD/seed_replicates_24` in **both** files, so the 72 completed passes do resume as done. `bash -n` passes on all
five scripts. The `_24_` files are preserved as the evidence of what ran at floor 68.

## 6. R-2 — the finding is CONFIRMED BY EXECUTION, and the counts are right

**Both counts independently reproduced.** Applying the live `ROW_RE` to every line:

| Entry | lines matched | unique paths | silently duplicated paths |
|---|---|---|---|
| `addendum_24` (**pinned right now**) | 290 | 288 | **2** |
| `addendum_17b` | 234 | 229 | **5** |

a24's two are `docs/novelty_checks/bioassess_round3_lead_pass_20261215.md` and
`docs/preregistration/bioassess_round3_lead_ruling_signature_clause_20261215.md`, and I confirmed the cause: a24
lines **9-10** are a **three-column** `| Record | sha256 | Stamp row |` table whose first two cells are a backticked
path and a 64-hex sha, and `ROW_RE` — unanchored, unscoped — absorbs them as pinned-file rows. Both occurrences
carry identical hashes today, so the surviving value equals the dropped one. **That is a property of the data, not
of the check.**

**The override, demonstrated rather than described.** I built two entries from a24 that differ **only in the order
of two adjacent rows** — verified: the multiset of lines is identical, 403 lines each — one carrying a false hash
for `scripts/eval/bioassess_f_fdev.py` **before** the true row, one **after**, and ran the real registrar
(`bioassess_r3_register_codepin_24.py register --dry-run`, read-only) against each:

```
false hash FIRST : entry … sha256 1fc84e29…; 288 files; dry run, nothing written      <- ACCEPTED
false hash LAST  : refusing: hashes in the entry differ from the files: ['scripts/eval/bioassess_f_fdev.py']
control (a24)    : already registered: c6a2dec2dd001565…
```

Note the accepted entry reported **288 files** — the `set(table) != set(cur)` check passes because the key set is
unchanged, so nothing in the registrar notices the 289th row. **A false hash for a pinned file is accepted or
refused according to row order.** This is a live integrity hole in a stamped, currently-pinned artefact. M5's
finding is exactly as stated, and it is not latent.

**The fix the ruling orders is not in this window.** See H-1a.

## 7. The test evidence — REPRODUCED

**The a25 file, run on both trees** (`tree_a24`, `tree_a25`):

| Tree | Result |
|---|---|
| a24 pinned bytes | **6 failed, 2 passed** |
| staged bytes | **8 passed** |

**Each of the six fails on the OLD bytes for its own defect's reason** — all six tracebacks captured, denominator 6
of 6:

| Test | Failure on the a24 bytes, as measured |
|---|---|
| `…d_arity_the_time_only_branch_calls_fit_unit…` | `fdev.py:699: TypeError: _fit_unit() missing 1 required positional argument: 'deadline'` |
| `…d_arity_every_fit_unit_call_site_binds…` | `inspect.py:3110: TypeError: missing a required argument: 'deadline'` |
| `…d_table_seed_the_row_carries_the_seed…` | `AssertionError: Round 3, French development, seed 0. PRE-REVIEW (P3-1).` |
| `…d_table_seed_a_replicate_seed_is_refused…` | `Failed: DID NOT RAISE SystemExit` |
| `…d_planref_the_plan_string_states_no_seed` | `AssertionError: …§3, §5, §8 (French development design, seed 0)` |
| `…d_ckstub_the_a22_suite_leaves_no_cpu_file…` | `AssertionError: …files left behind: ['cpu']` |

Not one is an import error, a fixture error, or an unrelated failure. This matches the entry's table exactly.

**The two that pass on both trees are correctly characterised as invariants.** `…the_read_path_really_defaults_to_seed_zero`
exercises `stored` / `stored_targets` / `_unit_frames`, **none of which the staged diff touches** — so it cannot
discriminate, and M5's reading of it as the refusal's premise is right: if it fails, the refusal is the wrong
remedy. `…the_checkpoint_is_argument_ten…` supplies its own `a[10]` stub, so it cannot discriminate either. Neither
inflates the failing-before count. **Claim verified.**

**Targeted regression, both trees, private basetemp** (my first attempt was spoiled by a `/tmp` collision in my own
environment — 17 Orbit tests lost their `tmp_path` basedir mid-run; that was mine, not the entry's, and I discarded
it):

| Tree | Result | Clock |
|---|---|---|
| a24 pinned bytes | **205 passed, 6 failed, 12 skipped, 0 errors** | 17:01:05 → 17:04:37 (212 s) |
| staged bytes | **211 passed, 0 failed, 12 skipped, 0 errors** | 17:04:37 → 17:08:14 (217 s) |

205 + 6 = 211. I compared **node-id sets**, not totals, which is stronger than the entry's arithmetic:

* the set of tests passing on the new tree and not the old is **exactly the six defect tests**;
* the set passing on the old tree and not the new is **empty** — no test passes before and fails after;
* the skipped sets are **byte-identical**.

My totals differ from the entry's (206/6/11 → 212/0/11) by exactly one test that skips in my environment and passed
in M5's; the grand totals agree (217 and 223). **The substantive claim is reproduced.**

**Supporting denominators I verified:** `test_bioassess_f_final.py` collects **24** and is **3 failed / 21 passed**
on the pinned bytes, measured directly, with the three failures caused by the actual label text carrying the
prior-art sentence against an expected text built from `claim_suffix()`. The 33 M5-F test files (every
`tests/test_bioassess*.py` except `test_bioassess_x_dev.py` and the new a25 file) collect **374** — the entry's
figure, confirmed. `test_bioassess_x_dev.py` has **0** references to `bioassess_f_fdev` or `test_bioassess_r3_a22`
and imports neither; the 25 M5-X failures are structurally unreachable from this entry, as stated.

## 8. The entry's self-check — verified independently

* **Lines `ROW_RE` would absorb into the pinned set: 0.** Denominator: all **376** lines of the entry. The three
  full 64-hex values it carries are in prose (lines 4, 368, 369), not in row position; the governing-record table
  uses truncated shas and a non-path first cell. **The entry contributes nothing to any parse — confirmed.**
* **Table widths:** I find **8** markdown tables (not the six claimed), **35 rows**, and **0 rows whose cell count
  differs from its header's**. The property holds, at a larger denominator than claimed.

## 9. F-1 as ruled — the CODE is confirmed correct; the TEST UPDATE IS NOT IN THIS WINDOW

Confirmed by enumeration: `PRIOR_ART_SENTENCE` occurs **exactly three times** in `bioassess_f_final.py` — defined at
**line 87**, emitted at **line 301** (SOTA route) and **line 313** (first-in-class, single and ensemble). It is
**not** in `claim_suffix()` (line 204-207, which returns `LABEL`, `comparator_set_text()`, `CLAIM_TEXTS`,
`D4_DISCLOSURE`), and **not** in the `"Above, not robust"` branch (line 316). Both emitting lines read
`… {PRIOR_ART_SENTENCE} {claim_suffix()}`, so moving the sentence into `claim_suffix()` **would double it** on every
positive label — the lead's item 2 is right. **`claim_suffix()` still omits it: confirmed.**

**But there is nothing in this window to confirm about the test update.** See H-1b.

---

## Findings, graded

### H-1 (HIGH — blocking for the stamp, as a scope question, not a code defect)

**The amended ruling assigns two items to "the a25 window"; neither is in the a25 staged set.**

**(a) The registrar R-2 fix.** Ruling §7 item 5: "to be fixed in the a25 window with `ROW_RE` scoped to its section
and a three-cell requirement." No registrar is staged. The entry's §6 is headed "**REFERRED, not fixed**" and gives
as its reason that `bioassess_r3_register_codepin.py` "is **pinned** … so it is not edited". **That reason does not
distinguish it**: `bioassess_f_fdev.py` and `tests/test_bioassess_r3_a22.py` are equally pinned and were both fixed
in this window, correctly, via staged copies. The same route was available. Meanwhile R-2 is live in the entry
pinned right now, as §6 above demonstrates by execution.

**(b) The three stale F-1 tests.** Ruling §1 item 1: "**The code is correct and the three tests are stale.** They
are updated to expect the sentence, **in the a25 install window, under review**." `tests/test_bioassess_f_final.py`
is still at the a24-pinned `7ac0ea54ec5c6c91`, 0664, mtime 2026-12-14 19:45:40, with **zero** occurrences of
`PRIOR_ART` or `Dorado`, and **no staged copy exists in `a25_stage`**. The brief asked me to confirm the updates
"expect the sentence and do not double it"; there is nothing in this window to confirm.

**Mitigating, and the lead should weigh it.** The entry was finalised at 16:45:25 and discloses both items openly as
referred; the ruling that converted them into instructions carries stamp row `0c64c818515e`. M5 may not have held
the ruling when it closed the window. **And the work exists.** An `a26_stage` tree appeared *during* this review
(directory mtime 17:04:34; files written 16:55-17:07) holding, at my read of **17:08:06-05:00**:

| a26_stage file | sha256 | what I observed |
|---|---|---|
| `scripts/eval/bioassess_r3_register_codepin.py` | `e7e4a52b19bc6b97560cb9931f13816aabcf674e57664027755573d8dd486df9` | `ROW_RE` anchored `…\|\s*$` (a three-column row is no longer a pinned row), `PINNED_HEADING_RE` section scoping, and a loud refusal on a repeated path — all three elements the ruling demands |
| `tests/test_bioassess_f_final.py` | `6fe6f7e5a5d8f867cb732c76992ec301a52a272440802d335b96b0350978b820` | expects `PRIOR_ART_SENTENCE`, asserts `why.count(PRIOR_ART_SENTENCE) == 1` (so it cannot double), asserts it is **absent** from `claim_suffix()` and from "Above, not robust" |
| `tests/test_bioassess_r3_registrar.py`, three revised instruments | — | new registrar tests; instruments hardened (see M-2) |

**I did not review a26 and do not pass it** — those bytes were being written while I worked, and the hashes above
exist only so a later reviewer can tell whether it is reviewing the same bytes. I report it because it converts
H-1 from "ordered and not done" into "**ordered, done in the next window, and therefore a boundary question for the
lead**".

**One thing I did check, because it bears on the a24 pin:** re-parsing with the a26 regex *and* section scoping
leaves the key **set** unchanged — a24: 290 rows/288 unique → 288 rows/288 unique, **set identical**; 17b: 234/229 →
229/229, **set identical**. So the fix is backward-compatible and installing it does not break the existing pin.

**Recommendation.** Do not stamp addendum_25 as satisfying ruling §7 item 5 or §1 item 1 — it does not. Either
extend the window to carry both, or record in writing that both are deferred to a26 and that the a25 stamp is
silent on them. The one thing that must not happen is a stamp that reads as having covered them.

### M-1 (MEDIUM) — the regression's denominator is not the set the sentence describes

The entry calls `-k "fdev or r3_a"` "every test that touches the runner … **the set my two changed files can
reach**". Enumerated by `--collect-only` against the repository as it stands: **215 tests over 25 files**, of which
**48 tests over 4 files belong to other workstreams** and can reach neither changed file —

* `tests/test_orbit_r3_atlas_selection.py` (M2S-Orbit): **26**
* `tests/test_hydromet_r3_a2s.py` (M3-Hydromet): **9**
* `tests/test_hydromet_r3_a2sq_stable.py`: **7**
* `tests/test_hydromet_r3_a2s_stable_c1.py`: **6**

They match because their node ids contain the substring `r3_a`. So "212" is not the denominator the sentence claims;
roughly a fifth of it is foreign. The ±6 conclusion is unaffected — those 48 are identical on both trees — but
"**nothing else moves in either direction**" is a property of M5's particular run, not of the change: an
uncontrolled selection admits uncontrolled movement, and in my first run 18 of them did move for reasons having
nothing to do with the entry. This is the same fault class the lead made blocking today, appearing in the paragraph
the entry calls "the decisive regression check … so the comparison has a denominator". **Fix:** state the selection
as the files it actually collects, or narrow it (e.g. `-k "fdev or bioassess_r3_a"`), and compare node-id **sets**
rather than totals.

### M-2 (MEDIUM) — `count_tests.sh` reports a number when its population is unreadable

Demonstrated. Given a test file whose **collection errors**, the instrument prints:

```
tests/test_broken.py  sha256 47890588069ba809  tests collected 0
tests/test_ok.py      sha256 5f4995332ff62d9c  tests collected 3
tests/test_absent.py  MISSING
```

A zero from an uncollectable file is **indistinguishable from a zero from an empty file**. The count comes from
`grep -c '::'` on `--collect-only -q` output, and pytest's exit status is discarded. The instrument built to stop
counts being written from memory can itself print a silent, confident zero. (It does print `MISSING` for an absent
file, and the separate suite line happened to surface `1 error during collection` — a reader of the whole output
would notice; a reader who quotes the per-file line would not.) **Fix:** refuse unless pytest exits 0 or 5, and
print the exit code. *The a26 copy appears to do exactly this* — it carries `REFUSING: … exit 3` paths for a
missing tree, no named files, a missing file, a collection failure and an absent suite summary, and verifies
exclusions against collected node ids.

### L-1 (LOW) — `count_passes.sh` cannot distinguish an absent mark directory from an empty one

With `MARK=/…/no_such_mark` it prints `marks: done 0 | failed 0 | claims held 0`. `ls "$MARK" 2>/dev/null | grep -c`
yields 0 for a directory that does not exist. Same number, different world.

### L-2 (LOW) — `count_passes.sh`'s "live" line miscounts, three ways

1. **Double counting.** `pgrep -fc 'bioassess_f_fdev.py refs'` matches both the `timeout -k 120 6900 nice -n 10
   python …` wrapper **and** its python child. Six real lanes printed as **12-13**. I enumerated the matches: 6
   wrappers + 6 pythons + 1 unrelated shell.
2. **Observer contamination.** It also matched my own reviewing shell, whose command line contains the pattern.
3. **The `|| echo 0` idiom is wrong.** `pgrep -fc` prints `0` *and* exits 1 when nothing matches, so
   `$(pgrep -fc … || echo 0)` emits **two** zeroes. Demonstrated with a pattern assembled at runtime:
   `field=[0⏎0]`. And `pgrep -fc 'seed_replicates_2[45]…'` returns **8** for one launcher plus six workers.

None of this touches the population/stored/remaining figures the entry quotes, but the entry says "**Every count in
this entry came from one of them**", and these are counts.

### L-3 (LOW) — the entry contradicts itself on 408 within three lines

It says "Measured at 2026-12-15T16:07:46-05:00 by instrument 1, **by the runner's own functions**: population 408
(F-A 192, F-T 192, F-Z 24)" and then "the 408 total was a **projection** from F-A, because `init_F-T` and `init_F-Z`
were never written". Both cannot be true. I ran instrument 1: it computes **each track's** population from that
track's own `load_design` / `track_targets` / `units_of` —

```
F-A: population 192 = 2 seeds x 2 models x 6 targets x 8 units | stored 110 | remaining 82
F-T: population 192 = 2 seeds x 2 models x 6 targets x 8 units | stored 0   | remaining 192
F-Z: population 24  = 2 seeds x 2 models x 6 targets x 1 units | stored 0   | remaining 24
TOTAL population 408 | stored 110 | REMAINING 298   (17:02:44-05:00)
```

— not projected from F-A. The second clause is inherited from the lead's erratum 3 and the instrument the sentence
cites has superseded it. (The population is a *product of measured factors*, which is the definition of the
cross-product, not a projection.) Also note the figures move fast: 72/336 at 16:07:46, 110/298 at 17:02:44.

### L-4 (LOW) — `count_passes.sh` self-describes as writing nothing, and writes

Its header says "Read-only: it fits nothing and writes nothing." Its enumeration calls `R.pred_file(...)`, which does
`d.mkdir(parents=True, exist_ok=True)` — so it **creates** empty `pred/<track>/<model>/seed<N>/` directories under
`$RUNS` for combinations that have none. Nothing new is created today (the F-T and F-Z seed1/seed2 directories
already exist, mtime 2026-12-14 04:25), so the practical impact is nil; the self-description is still wrong.

### L-5 (LOW) — the launcher diffs are not quite "confined to the lines tabled"

The entry says "Each diff is confined to the lines tabled above and both pass `bash -n`." `bash -n` passes on all
five scripts. But the diffs also **add** non-functional lines: +3 header lines and +2 supersession lines in
`seed_replicates_25`, +2 and +2 in `seed_gpu_25`. Accuracy only; the additions are provenance comments and are
welcome.

### L-6 (LOW, informational) — the self-check says "six tables"; there are eight

35 rows across 8 tables, 0 width mismatches. The claim is true of more than it claims.

### L-7 (informational) — the verbatim disclosure carries a line number that installation makes stale

The quoted blockquote says `PLAN` is at "line 70", true of the a24 bytes and of the erratum; after installation
`PLAN` is at line 74. This is inherent to a verbatim requirement and should **not** be "fixed" by editing the quote.
Recorded so no later reader does.

---

## What I was asked not to resolve, and did not

**addendum_24's "every M5-F test file: 322 passed, 10 skipped".** I record the fork, not an answer. Measured and
settled: `test_bioassess_f_final.py` is **3 failed / 21 passed over 24 collected** on the a24 pinned bytes, and the
33 M5-F test files collect **374**. Therefore **any** run that included that file saw at least three failures. So
either a24's run **excluded** it — in which case "every M5-F test file" is false as written — **or** it included it
and three failures went unreported. Which, is a question about a run neither M5 nor I made, and I decline to guess
at the selection (374 collected against its 332).

## What I did not verify

The claim that no French test value has been read and no candidate number exists; the substance of the 25 M5-X
failures beyond their structural unreachability; the full 374-test M5-F suite result of 361/3/10 (I corroborated its
two load-bearing components — the 374 collection total over 33 files and the 3 failures in `test_bioassess_f_final.py` —
rather than re-running 453 s of suite under live lanes); and anything in `a26_stage`.

## Summary for the lead

**Pass the staged artefacts.** The four defects are fixed, the fixes are minimal and surgical (four hunks in the
runner, one line in the a22 stub), and — the point of this review — **every changed line is executed by a test that
fails on the old bytes for that defect's own reason**. The block that hid D-TABLE-SEED through three reviews had, I
confirm, literally zero coverage; it has coverage now. M5's refusal to apply the lead's inverted fix was correct and
I reproduced the inversion independently.

**Do not let the stamp imply more than the window contains.** Ruling §7 item 5 (registrar `ROW_RE`) and §1 item 1
(the three F-1 tests) are assigned to this window and are **not in it**. Both appear to be built in `a26_stage`,
which I did not review. Decide the boundary explicitly.

**Two instruments and one denominator need another pass** (M-1, M-2, L-1 to L-4). They are the machinery that is
supposed to stop the counting faults; three of the four weaknesses I found are in the counting code itself.

**State of the tree at close:** a24 pin verified, 288 of 288, `assert_codepin` passes; the five repo files that must
not have moved have not moved; 6 CPU `refs` lanes live; 83 GB free on `/`; no GPU taken; nothing installed; nothing
stamped.
