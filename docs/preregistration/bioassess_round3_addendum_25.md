# SENTINEL-Biota (registry `bioassess`): round-3 code-pin entry addendum_25 (pre-review)

It builds on addendum_24 (code-pin row `1d3a76707506`, 288 files, entry
`c6a2dec2dd0015658826c1ee1406cfe0fbaa8b812b6ecbb39b1590a3397ced59`) and closes the four defects the lead ruled on at
the GPU boundary, plus the disk-floor correction to the two launchers. It **re-pins**
`scripts/eval/bioassess_f_fdev.py` and `tests/test_bioassess_r3_a22.py`.

| Governing record | sha256 | Stamp row |
|---|---|---|
| lead ruling on the four fdev defects | `a56ee5c9e07628ec…` | `932b1be59c03` |
| its erratum | `73a809b2dff96328…` | `4b04d6abeb86` |
| lead determination on the disk floor | `16249d84ccf01dcd…` | `16249d84ccf0` |

**Code only, plus one disclosure.** No gate, threshold, family, estimand or committed effect moves. No French test
value has been read and no candidate number exists. One stage gains a **refusal**; nothing gains a result.

> The three governing records are cited by stamp row and short sha only, in the three-column form above. They are
> **not** reproduced as `| path | sha |` rows: see finding R-2 below, under which any such row anywhere in this
> document is silently absorbed into the pinned set.

## What the findings require

1. **D-ARITY** — the `--time-only` branch is fixed and a test calls it. (Ruling item 1.)
2. **D-TABLE-SEED** — fixed, with a test on the staged row's seed and the note. (Ruling item 2, a **hard gate**.)
   The ruling's *stated mechanism* is corrected below; the fix it implied would have caused the fault it described.
3. **D-PLANREF** — the string is corrected for rows written from now on, and the disclosure is carried **verbatim**.
   (Ruling item 3 as replaced by erratum §1.)
4. **D-CKSTUB** — `a[11]` becomes `a[10]`, via a staged copy, never an in-place edit of the 0444 pinned file.
   (Ruling item 4.)
5. **The disk floor returns to 65 GB** in both launchers, with the stale M3-look justification removed.
   (Determination item 4.)

## Changes

### 1. D-TABLE-SEED, and a correction to the ruling's stated mechanism

The ruling states the consequence as: "`table --seed 1` would log seed-1 replicates **as seed 0**". **That is the
mirror image of what the code does, and the fix it implies would have created the fault it names.**

`table` has **no seed-aware read path**. `load_references` → `stored_targets` → `_unit_frames(track, model, units,
seed=0)` all take the default, so the stage scores `pred/<track>/<model>/seed0` **whatever `--seed` says**. The
hardcoded `config={"track": a.track, "seed": 0}` was therefore **true of the data being scored**; what was broken is
that `--seed` was **silently inert**. Replacing the literal `0` with `seed`, as the ruling's sentence implies, would
have attached a **seed-1 label to seed-0 scores** — a real mislabelling where today there is none.

Asserted by execution, not by reading (`test_a25_d_table_seed_the_read_path_really_defaults_to_seed_zero`):
predictions stored only under seed 1 are invisible to `stored(...)`/`stored_targets(...)` at the default.

**The fix is a loud refusal**, the same remedy a22 applied to `predict_unit`:

```python
seed = int(getattr(a, "seed", 0))
if seed:
    raise SystemExit(f"--seed {seed}: 'table' scores the stored seed-0 predictions only …")
```

with `config={"track": a.track, "seed": seed}` and the seed removed from the note. With the refusal in place `seed`
is provably 0 at the log site, so `config.seed == --seed` holds **by construction and is true of the data**, and the
seed is stated in exactly one place — the field that means it.

**The gate's attribution is also corrected.** The ruling makes D-TABLE-SEED block "the replicate manifests stage".
`stage_replicates` does **not** call `stage_table`, takes **no** `--seed`, calls `log_result` **not at all** and
writes **no registry row**: it enumerates seeds itself through `replicate_inventory(..., seeds=(0, 1, 2))` and
writes `replicates_<track>.json`. **The manifests stage is independent of D-TABLE-SEED.** The gate as written rests
on a dependency that does not exist; it is kept as a gate on `table --log-registry`, which is where the defect lives.

### 2. D-ARITY

Line 699 passed **14 positional arguments to a 15-parameter function**, so `deadline` landed in the `seed` slot and
`deadline` was absent. a22 added `seed` and updated the fit call site at 686, not the timing one. It is masked in
production by the `already logged` `continue` at 692-694 and raises `TypeError` on the first newly timed
configuration. `seed` and `deadline` are now passed **by name**, so neither can shift again, and a second test binds
**every** `_fit_unit` call site by `ast` against the real signature.

### 3. D-PLANREF — the disclosure, carried verbatim

Reproduced exactly as erratum §1 words it, as a **rule** with an illustrative count carrying its measurement time:

> `PLAN` (`bioassess_f_fdev.py` line 70) ends "(French development design, seed 0)" and is passed as `plan_ref` by
> every `TrainingRun` in that runner. **Every** M5-F `bioassess_f/fdev_r3/*` row therefore carries a `plan_ref`
> reading "seed 0" whatever its actual seed, and the number of affected rows grows as replicates are written.
> `config.seed` is correct on those rows and governs; `plan_ref` points to the governing plan and is not a claim
> about the row's seed. Illustrative count: 86 such rows as of 2026-12-15T08:19:03, measured by the lead.

**The written rows are not rewritten.** The string is corrected for rows written after installation only.

Re-measured since, by instrument 3 (`count_planref.sh`), which prints the clock and the count in one command:
**96 of 96** M5-F `bioassess_f/fdev_r3` rows with `config.seed` in (1, 2) at **2026-12-15T16:21:17-05:00**
(`f_rf_member` 54, `f_lgbm_member` 24, `ma_full` 16, `ma_zs` 2), against the all-workstream denominator of 259
seed-1/2 rows, of which **0** non-M5-F rows carry the string. The rise from 86 to 96 **is the rule working as
stated**: the replicate lanes relaunched at 16:10:36 are writing more such rows, and they will keep doing so until
the fix is installed. This is why the disclosure states a rule and not a figure.

### 4. D-CKSTUB

`tests/test_bioassess_r3_a22.py` line 292 stubbed `_fit_unit` as `Path(a[11]).write_text("ck")`. The parameters are
`(a, run, D, cfg, name, g, guard_track, guard_g, primary, cols, ck, device, sha, seed, deadline)`, so the checkpoint
is `a[10]`; `a[11]` is `device`, whose value is the string `"cpu"`. The stub wrote a file named `cpu` into the cwd
and never touched the checkpoint — which is why that file reappeared after every suite run. Corrected to `a[10]` in
a **staged copy**; the 0444 pinned original is untouched and is replaced only at install.

No assertion is invalidated: the test asserts `seen["config"]["seed"] == seed` and the write is incidental.

### 5. The launchers — the exhaustive complement

The lead scoped this to 2 sites, then to 7. **It is 9, and 2 of the 11 candidate lines are correct as written.**

Population: every line of either launcher matching `68|65|M3|NEON|starv|[Ff]loor|FLOOR|[Dd]isk|DISK|look` — **11
lines**, 6 in `seed_replicates_24_20261215.sh` and 5 in `seed_gpu_24_20261215.sh`.

| File | Line | Verdict |
|---|---|---|
| `seed_replicates_24` | 10 | stale: literal 68 **and** M3 justification |
| `seed_replicates_24` | 11 | **FALSE**: "the floor is re-read before every pass, so lowering it needs no restart" |
| `seed_replicates_24` | 26 | stale: value 68 **and** M3 justification |
| `seed_replicates_24` | 113 | **FALSE comment**: "the lead's floor, re-read every pass" |
| `seed_replicates_24` | 114 | stale: M3 justification in the stop message |
| `seed_replicates_24` | 139 | stale: M3 justification in the start message |
| `seed_gpu_24` | 9 | stale: literal 68, M3 justification, **and** the same false re-read claim |
| `seed_gpu_24` | 19 | stale: value 68 |
| `seed_gpu_24` | 31 | **correct**: interpolates the variable, asserts nothing |
| `seed_gpu_24` | 34 | **correct**: the comparison itself, no text |
| `seed_gpu_24` | 35 | stale: M3 justification |

**The lead's "line 113 is the only true one" is wrong, and so is the determination's item 7** ("re-reading the floor
before each pass as the launcher already does"). Proof, mechanical: `FREE_FLOOR_GB` is **assigned exactly once per
file** — line 26 (replicates) and line 19 (gpu), both `: "${FREE_FLOOR_GB:=68}"`, neither inside any loop — and read
once per pass in the comparison. The only thing re-read per pass is **free space**, via `free_gb()` (`df`). So
**lowering the floor requires a restart**, and the determination's "lowering it needs no restart" is false. It
happened not to matter only because all four workers had already exited on the floor at 08:22-08:44.

Both launchers are **0664 and unpinned** (no `$RUNS/.../seed_*` key appears among the 288 pinned files), so no pin
breaks. They are nonetheless **not edited in place**: `_24_` is the evidence of what ran the first 72 passes at
floor 68, so the corrections go into **successors** `seed_replicates_25_20261215.sh` and `seed_gpu_25_20261215.sh`,
with `MARK` unchanged so the 72 completed passes resume as done. Each diff is confined to the lines tabled above and
both pass `bash -n`.

### 6. The two registrar findings — REFERRED, not fixed

`scripts/eval/bioassess_r3_register_codepin.py` is **pinned** (in `EXTRA_CODE` from codepin_02 onward, and present
among the 288), so it is not edited. Both findings are recorded here and referred.

**R-1. `table` only prints; the paste is manual.** `cmd_table` (line 78) `print`s the pinned-files table to stdout
and the author transcribes it into the entry by hand. `cmd_register` does re-check set equality and every hash, so a
bad paste is caught at registration — the finding is that there is no check **at the point of transcription**, and
the only thing standing between a mis-paste and a false entry is a later command nobody is obliged to run first. A
`--write` mode would close it.

**R-2. The duplicate-key positional silent override — and it is NOT latent.** Line 90 is
`table = {m.group(1): m.group(2) for line in text.splitlines() if (m := ROW_RE.match(line.strip()))}`. A path listed
**twice** silently keeps the **last** hash; `set(table) != set(cur)` passes because the key set is unchanged, and
`bad` compares only the survivor. Demonstrated read-only: with the wrong hash **first** the entry is **ACCEPTED**;
with the identical pair of rows in the opposite order it is **REFUSED**. The two differ only in row order, and both
contain a false hash for a pinned file.

This is reached in practice because **`ROW_RE` is not scoped to the "Pinned files" section** and requires only the
first two cells, so any table whose first two cells are a backticked path and a 64-hex sha is absorbed. Measured
over all 31 `bioassess_round3_addendum_*.md`: **2 files carry a duplicated path** — `addendum_17b` (5 paths) and
**`addendum_24`, the entry pinned right now** (2 paths: the novelty pass and the signature-clause ruling, which
appear both in its three-column header table at lines 10-11 and in the Pinned files table at lines 356-358).

**Today it is harmless**: in `addendum_24` both occurrences carry identical hashes, so the surviving value equals
the dropped one and no false hash is recorded. It is harmless **by luck of document order**, not by design — the
Pinned files table happens to come last. Update one table and not the other and the later one wins silently.
**This entry therefore cites its governing records in a three-column `| Record | sha256 | Stamp row |` form whose
first cell is not a path**, so it contributes no row to the parse.

## Scope kept narrow

Not touched: any 0444 or pinned file **in place**; `bioassess_f_final.py`; the freeze candidate; the registrar; the
stamped amendment's "novel model" header (superseded as a description by row `123a88bd5ed9`, not edited); the
faulty re-check file (preserved as written); the seven existing staging trees; `a24_stage`. No FREEZE is written and
nothing is stamped here.

## Tests

`tests/test_bioassess_r3_a25.py`, **8 tests**. Measured by instrument 2, not by recall.

Against the addendum_24 bytes (`bioassess_f_fdev.py` `ece1f538b74ad8d1…`, `test_bioassess_r3_a22.py`
`b11d42fefdd99046…`): **6 failed, 2 passed**, each failure for its own defect's reason —

| Test | Failure on the a24 bytes |
|---|---|
| `…d_arity_the_time_only_branch_calls_fit_unit_with_a_seed_and_a_deadline` | `TypeError: _fit_unit() missing 1 required positional argument: 'deadline'` |
| `…d_arity_every_fit_unit_call_site_binds_to_the_signature` | `TypeError: missing a required argument: 'deadline'` |
| `…d_table_seed_the_row_carries_the_seed_that_was_read_and_the_note_states_none` | note reads `Round 3, French development, seed 0.` |
| `…d_table_seed_a_replicate_seed_is_refused_because_table_reads_seed0_only` | `Failed: DID NOT RAISE SystemExit` |
| `…d_planref_the_plan_string_states_no_seed` | `PLAN` ends `…design, seed 0)` |
| `…d_ckstub_the_a22_suite_leaves_no_cpu_file_in_the_cwd` | `files left behind: ['cpu']` |

Against the staged bytes: **8 passed**.

**The 2 that pass on both trees are reported as what they are** (backlog rule 9), and neither inflates the
failing-before count:

* `…d_table_seed_the_read_path_really_defaults_to_seed_zero` — the **premise** of the refusal, an invariant that
  must keep holding. If it ever fails, the refusal is the wrong remedy and the seed must be threaded instead.
* `…d_ckstub_the_checkpoint_is_argument_ten_and_a_stub_writes_it_not_cpu` — pins the index the stub depends on. It
  passes on both trees because the runner's signature is unchanged, so it proves nothing about the a22 stub; the
  **discriminating** test for D-CKSTUB is the subprocess one above, which asserts the observable consequence.

**Two deliberate applications of the backlog.** The `_fit_unit` stub declares the real fifteen parameters instead of
`*a, **k`, because a `*a` stub **accepts the fourteen-argument call that is the defect** and the test would pass
over it (rule 4). The table test asserts on the kwargs handed to `log_result`, which is where the row's seed is
built, rather than on a re-implementation of the row (rule 8).

**Coverage gap recorded:** no test anywhere in the suite sets `log_registry=True` — grep over `tests/` returns zero
hits — so the entire `if a.log_registry:` block of `stage_table`, which is where D-TABLE-SEED lived, had **no
coverage at all**. That is why a hardcoded seed survived three reviews.

### The wider suite

**Targeted — every test that touches the runner** (`-k "fdev or r3_a"`, i.e. the fdev runner fixture and every
round-3 addendum test, which is the set my two changed files can reach). This is the decisive regression check, and
it was run on **both** trees so the comparison has a denominator:

| Tree | Result |
|---|---|
| addendum_24 bytes | **206 passed, 6 failed, 11 skipped** (16:30:38, 229 s) |
| staged bytes | **212 passed, 0 failed, 11 skipped** (16:26:32, 227 s) |

206 + 6 = 212: **exactly the six defect tests flip, and nothing else moves in either direction.**

**Full `-k bioassess` suite**, both trees, same selection:

| Tree | Result |
|---|---|
| addendum_24 bytes | **381 passed, 34 failed, 10 skipped** (16:26:01, 453 s) |
| staged bytes | **387 passed, 28 failed, 10 skipped** (16:17:13, 426 s) |

The delta is exactly **−6 failed / +6 passed**: the six a25 defect tests. **No test passes before and fails after.**

The 28 that fail on **both** trees split into two sets, and my first draft of this paragraph got it wrong by
attributing all 28 to M5-X — corrected here from the before-run, which is why the before-run was done:

* **25 in `tests/test_bioassess_x_dev.py` — M5-X, structurally unreachable from this entry.** That file has **zero**
  references to `bioassess_f_fdev` or `test_bioassess_r3_a22` (grep count 0 each) and imports
  `sentinel.models.bioassess.xdev` / `xbioset`, which this entry does not touch and which is the same symlinked
  bytes in both trees. **Referred to the lead for M5-X.**
* **3 in `tests/test_bioassess_f_final.py` — and these ARE M5-F. See finding F-1 below.**

### Finding F-1: three M5-F claim-text tests fail on the CURRENT PINNED bytes — REFERRED

`test_row1_first_in_class_single_and_ensemble`, `test_signature_sentence_needs_the_switch_beaten` and
`test_switch_identity_and_the_sota_route` fail **identically on both trees** (3 failed, 21 passed, measured on each
tree at 16:34:30), so they are untouched by this entry — but they are **not** another workstream's and they are not
noise.

**Cause, from the strings and not from the test name.** `FF.label_cell(...)` now **prepends the novelty prior-art
sentence** ("Published work has used biotic index values from both assemblages as predictors of a single analyte
(Dorado Guerra et al. 2022, 10.1088/2515-7620/acabb7); the claim here is about inference from the assemblage
composition itself, under leave-region-out × time-out evaluation.") to the claim text, while the tests expect
`"<prefix>; " + FF.claim_suffix()`, which does not contain it. Actual length 1570 characters against an expected
1295; first divergence at character 29, immediately after the prefix.

**Both files are pinned in row `1d3a76707506`.** `scripts/eval/bioassess_f_final.py` (`c4265208eae492c2`, 0444) has
mtime **2026-12-15 07:03**; `tests/test_bioassess_f_final.py` (`7ac0ea54ec5c6c91`, **0664**) has mtime
**2026-12-14 19:45** — the day before. **The code gained the sentence and the test was never updated.**

**Why this is referred and not fixed.** Which labels carry a prior-art sentence is a governance question, not a
coding one — ruling `932b1be59c03`'s neighbour at a24_review item 9 decided that *"Above, not robust" keeps no
prior-art sentence*, and whether the **SOTA** route keeps one is the same kind of decision. It is for the lead, not
for me, and `bioassess_f_final.py` is additionally the file that must not be replaced while a lane that can load it
is live. **No claim is affected today** — no French test value has been read and no candidate number exists — but
the pinned tests do not describe the claim text the pinned code would emit.

**It also bears on addendum_24's own test count, and the conclusion is bounded deliberately.** That entry states
"**Staging copy**, every M5-F test file: 322 passed, 10 skipped", reporting **no failures**.

Measured on the a24 pinned bytes at 2026-12-15T16:36:55 and 16:44:14, over **all 33 M5-F test files** (every
`tests/test_bioassess*.py` except `test_bioassess_x_dev.py`, which is M5-X, and except the new a25 file):
**374 collected — 361 passed, 3 failed, 10 skipped.** The 3 are the `f_final` failures above. For completeness, my
first glob (`test_bioassess_f*.py` + `test_bioassess_r3_a*.py`, 31 files) missed `test_bioassess_models.py` and
`test_bioassess_r3_next.py`, which add **46 tests, all passing**; the figures above include them.

**I cannot reconstruct addendum_24's exact selection** — 374 collected against its 332 — and I am not going to guess
at it. What the measurement does establish, without needing the selection, is this: `test_bioassess_f_final.py`
reports **3 failed, 21 passed** on those bytes, measured directly and twice. So **any** run that included that file
reported at least three failures. Therefore either addendum_24's run **excluded** it — in which case "every M5-F
test file" is false as written — **or** it included it and three failures went unreported. Both are the staleness
class that re-check 2 made blocking at item 3(a). Which of the two it is, is for the lead to establish from the run
it actually made; I report only what I measured.

Denominators, stated: "212" and "387" are tests whose nodeid matched the given `-k` expression in the staged tree;
"3856 deselected" are the non-`bioassess` tests of the repository; "3 failed, 21 passed" is the whole of
`test_bioassess_f_final.py`.

## What the addendum_24 cycle missed, and what now covers each

Recorded so the next entry is checked for these four rather than for whatever the last reviewer happened to look at.
All four were caught **after** a PASS verdict, by someone other than the author.

| # | Miss | Found by | Now covered by |
|---|---|---|---|
| 1 | `"novel model"` in the **stamped** amendment line 69, the first phrase on the T-2 barred list. My sweep missed it. | the reviewer, **by eye** | Ruling `123a88bd5ed9` supersedes the descriptor without editing the file; the scan's scope stays `claim_suffix`, label texts, label names and the candidate record, and is deliberately **not** extended to stamped governing files (they must be able to state the prohibition they impose). |
| 2 | The entry was **stale against its own test file** — "holds 9 tests", "8 of the 9", "320 passed", while the staged file held **11** and the suite reported **322**, because two tests were added at 07:43:00 after the entry was written at 07:39:05. **BLOCKING.** | the reviewer | **Backlog rule 11** and **instrument 2** (`count_tests.sh`), which prints the clock, each file's sha and its collected count in one command. Re-run it immediately before sending: a sha mismatch means the counts describe other bytes. |
| 3 | The **erratum was absent from the code pin**. It could not be inherited (stamped after a23 registered), so `novelty_block` hash-checked it but `assert_codepin` did not cover the document authorising the one permission the entry grants. **REQUIRED.** | the reviewer | Fixed in `registrar_24` line 31. General lesson: a document stamped **after** the parent entry registered is never inherited and must be added explicitly. |
| 4 | The findings-table **numbering** ran 7, 8, 9a, 9b, 9. | the reviewer | Corrected in a24. |

**Two further misses, by the lead's own review, found by me:** findings rows 9a and 9b each carried **four** cells in
a three-column table, so a renderer drops the evidence column (erratum §3 — the lead reviewed that change "as a
numbering fix only"). And the lead's bare D-PLANREF count, against the wrong denominator (erratum §§1-2).

**Two by the reviewer, self-reported:** it asserted a document's **content** without ever opening the document (true
by luck, not by verification — worse than a stale hash, which at least came from disk); and it did not **bracket**
its verdict, computing hashes at 07:37 and writing the verdict at 07:45 while three files moved in between. The rule
adopted from that — recompute hashes immediately before the verdict and record the time — was applied on its first
use in re-check 2 and is **requested again for this entry**.

## The 336 remaining passes: the partition

Measured at **2026-12-15T16:07:46-05:00** by instrument 1, by the runner's own functions: population **408**
(F-A 192, F-T 192, F-Z 24), stored **72**, **remaining 336**. Earlier figures of 337 and 340 both descend from the
superseded count of 71; the 408 total was a **projection** from F-A, because `init_F-T` and `init_F-Z` were never
written — F-T and F-Z have **never started**, and all 72 stored passes are **seed 1, F-A**.

Rule for the partition: a remaining pass is **dependent** on a defect iff that defect's code lies on the pass's
execution path. All 336 are `refs` passes (`stage_refs`), the launcher's only invocation.

| Defect | Where it lives | Reached by a `refs` pass? | Dependent passes |
|---|---|---|---|
| D-TABLE-SEED | `stage_table`, `--log-registry` block | no — `main()` dispatches `refs` to `stage_refs` | **0 of 336** |
| D-ARITY | `stage_ma`, inside `elif a.time_only:` | no — no `refs` pass enters `stage_ma` | **0 of 336** |
| D-CKSTUB | a test file | no — not imported by the runner | **0 of 336** |
| D-PLANREF | `PLAN`, passed by **every** `TrainingRun` | **yes** | **336 of 336** |

So 336 of 336 are independent of the three defects that can corrupt or crash, and 336 of 336 carry the D-PLANREF
string — as a provenance **label**, not a computed value, disclosed and not corrupted.

**Dependent, and still held:** `table --log-registry` and anything consuming its rows; any **new** `--time-only`
configuration (barred by ruling item 1). `replicates` is **not** among them, per §1 above.

**The order is forced, and it is why the passes ran before the fix rather than after.** `guard()` calls
`F.assert_codepin`, which verifies that *every* pinned file still carries its pinned sha — "a changed file therefore
needs a new code-pin entry before the next run". Installing any fix to `bioassess_f_fdev.py` makes **every**
remaining pass refuse until the lead re-pins. The passes therefore run under the a24 bytes or they do not run; each
one written before installation adds a row to the D-PLANREF disclosed set, exactly as the erratum anticipated.

## Install order, and the window

**The install window is closed again, and I closed it.** Ruling item 7 opens it when no lane that can load
`bioassess_f_final.py` is live. At 16:01 no lane was live and no GPU process existed; at 16:10:36 I launched six CPU
`refs` workers on the lead's instruction, and `bioassess_f_fdev.py` line 1550 loads `bioassess_f_final.py` at
runtime. Replacing either file now is the prohibited act. The order is therefore: review → lead stamps → **stop the
lanes at a pass boundary** (touch `seed_replicates_24/STOP_REPL`, or wait for the current passes to exit) → install
→ re-pin → restart with `seed_replicates_25_20261215.sh`.

**The Pinned files table is deliberately absent.** It is generated by `cmd_table` from the files **on disk**, so
producing it now would hash the unfixed runner. It is generated at install, after the lanes stop, together with
`bioassess_r3_register_codepin_25.py`.

## Staging record

Staged at `$RUNS/bioassess/round3/a25_stage`, **0664**, nothing stamped.

| File | sha256 (16) | Note |
|---|---|---|
| `scripts/eval/bioassess_f_fdev.py` | see report | fixed: D-ARITY, D-TABLE-SEED, D-PLANREF |
| `tests/test_bioassess_r3_a22.py` | see report | fixed: D-CKSTUB (`a[11]` → `a[10]`) |
| `tests/test_bioassess_r3_a25.py` | see report | new, 8 tests |

**The tree is LEAN** — 252 KB, holding only the changed and new files. The seven existing trees hold 2.7 GB, about
2.2 GB of it in seven 322 MB copies of `results/registry.jsonl` (determination §3). That copy records nothing this
entry changes, so it is omitted; the tree still records exactly what was staged.

**Not pinned, recorded so the next change is diffable** (re-recorded per re-check 2 item 7, whose predecessor sha is
in addendum_24's staging record): `docs/plans/round3/M5_round3_plan.md`, sha256
`25600d56b9a68bd784a6367fa92767d7a3f9b6ca735d67b2bd7adda77671bb90`, 1022 lines, mode 0644, identical in the staging
tree and the repository. Its predecessor was `19931f223df8d071f2d3b185796500ff0c385e81bb2867b29e9ca08bb7ed7cbc`
(984 lines), so this change **is** diffable, unlike the last one: it adds **backlog rules 10, 11 and 12** — the
review window as a lock, the measurement rule with its disclosure companion clause, and verifying a defect's
mechanism against the whole path with the every-call-site corollary.

**Counting instruments** (new, unpinned, 0664, in `$RUNS/bioassess/round3/fdev_r3/`): `count_passes.sh`,
`count_tests.sh`, `count_planref.sh`. Each prints the wall clock and its figures in **one** command's output and
names its denominator, per determination item 15. Every count in this entry came from one of them.

## Pinned files

| File | sha256 |
|---|---|
| `scripts/data/bioassess_f_extract_chemistry.py` | `5a3638919b08c9c06d94dcc044a29ccc71fe7d4be55289980da46af8b56b9d08` |
| `scripts/data/bioassess_f_extract_inputs.py` | `ba82d806f9c8cda4b971c14cf4614ade314e7d52ff2d0d32ee4c880c53563376` |
| `scripts/eval/bioassess_f_chunk_plan.py` | `129568e85ac57f4cab2ee2d0748276eaedb2016f425198814e0ea10cf8c659d0` |
| `scripts/eval/bioassess_f_fdev.py` | `dc5ae105befadfc8d0802380d2b7264f01b9c0e1086212af3ce4491c0e10aaa0` |
| `scripts/eval/bioassess_f_final.py` | `c4265208eae492c22475a4bdbc90b0e40d5da10f1dae05edac6e9e422d59eca9` |
| `scripts/eval/bioassess_f_g4.py` | `96c9973c330f52c6cfbe331d8b1ce4ba52bed348e18477cb99a5126f2b7c0fc4` |
| `scripts/eval/bioassess_f_memlm_fdev.py` | `37d1f198c8389c36ebc7b10e5722d9a3b2fdd82166f017d878e1d5842c350ae9` |
| `scripts/eval/bioassess_f_taxa_bprime.py` | `77e0d6f3d37075e3f6cdc7cdf75c7138cdcda4cda0bc0f47b3030c87b1babc06` |
| `scripts/eval/bioassess_f_taxa_match.py` | `59d9d9898022ca853b94ce2c3f5f5f8c7dee29271246e7916dc476f583c5f279` |
| `scripts/eval/bioassess_f_ukdev.py` | `d3496fab9712a31d0d428926756f4c4952e30236ea5bc0df1bc1dc8cb7bc01d0` |
| `scripts/eval/bioassess_r3_ledger.py` | `cad5ba998197b5fbbe6e74d62c93a5f1f8442005a57039d1bf3b8837b0b714f6` |
| `scripts/eval/bioassess_r3_memlm_dia_probe.py` | `347c9658a6e58908c744aaf20c903324eba9518fe7d6ec37699d7c1cb82f8356` |
| `scripts/eval/bioassess_r3_memlmc_probe.py` | `e6c7fd011b47cb2b2eea7e704034238d2e1f80d2e4c95100fc8b268630eb2570` |
| `scripts/eval/bioassess_r3_register_codepin.py` | `a6ea3ea6c6d92b6ee63357fda062f8ca5ced9b2c143e8ad42251ddcfb549f596` |
| `scripts/eval/bioassess_r3_register_codepin_02.py` | `1df73afaff7b99b1cb97eea4594e5a21c89ee94cabba00200a87b0e004c00def` |
| `scripts/eval/bioassess_r3_register_codepin_03.py` | `df816d0f2f1cd8985f7b71e267704b6b9972337df10ef5132b42df612933923d` |
| `scripts/eval/bioassess_r3_register_codepin_04.py` | `51e40a0bf5365ff4121368452e1bbb7df2dc7a95625771b22174711d7802943c` |
| `scripts/eval/bioassess_r3_register_codepin_05.py` | `dd47a7e8c3555560f4b571486c93208aee559001ed9c17d01cb3799edc77bdfb` |
| `scripts/eval/bioassess_r3_register_codepin_06.py` | `ada1e0f436dd1e0168eed4b42e55f450010f484aeba22e636d82570ac7ebb668` |
| `scripts/eval/bioassess_r3_register_codepin_07.py` | `5e3a0fd486498f177948dd60526404d26aa81e5e076d40d727c9869463b7efd6` |
| `scripts/eval/bioassess_r3_register_codepin_08.py` | `c55ea5529a73eaf83c4085489b7a0ac1fb54892c12321f3bfb56f4a119b2f862` |
| `scripts/eval/bioassess_r3_register_codepin_09.py` | `94eef1827494f138b22c49f846abb5d1c9e6581af5ab0e65847adc711c2e0d90` |
| `scripts/eval/bioassess_r3_register_codepin_10.py` | `7bbe88d8c7de7f1f5231cb15e55e928e8de6e70d6e62af1c2dd9ec417cfbff0a` |
| `scripts/eval/bioassess_r3_register_codepin_11.py` | `d9994e79d174b9d0e0605ca894db668442aa681df3054f0d3c0087448a60e5ec` |
| `scripts/eval/bioassess_r3_register_codepin_12.py` | `46a201c6a36e1ba4efd5015a7ab5202e5a605b5c98c11fd3c230e8e75c16f106` |
| `scripts/eval/bioassess_r3_register_codepin_13.py` | `dea8fdf777b29080f81536a97a17b957f9369d631c02ebb86947c5d2b0f61f1e` |
| `scripts/eval/bioassess_r3_register_codepin_14.py` | `0b8a097e983e6f5e8556b76fa8514ca7d178b20c0ee770e36d52f4cf513f1b6b` |
| `scripts/eval/bioassess_r3_register_codepin_15.py` | `685e3a1767a95459ff99da4498972b4afe80bf1dc8d8443dd0512951f09419c4` |
| `scripts/eval/bioassess_r3_register_codepin_16.py` | `d26b0cf1b8724d07192dbd0644e067f1020fc5f7ec04be7cc5b96c0cd48c79c7` |
| `scripts/eval/bioassess_r3_register_codepin_17.py` | `4d6a24948cde88e23a3bba5545baaacb0f17496d8dcd9ff5c76063141a5a8b2c` |
| `scripts/eval/bioassess_r3_register_codepin_17a.py` | `a3b86909f631dd1836de7aa013e334a8dd71964c37c4cdef085e6b062b1a870a` |
| `scripts/eval/bioassess_r3_register_codepin_17b.py` | `237843f10fa81ffbb3b9efd07dca000ecb97052d7aee20bf317ba4c46cbf770e` |
| `scripts/eval/bioassess_r3_register_codepin_17c.py` | `b4d75332c72a357885a55ee1e8eabfa4eb6b6b77bd0746609c1775cdcc351967` |
| `scripts/eval/bioassess_r3_register_codepin_18.py` | `1ad2afcf1cf998ee75fc674ed64de3305022ab48122e06f0f26dda1ea308bd95` |
| `scripts/eval/bioassess_r3_register_codepin_18a.py` | `0613a4e00b74155ea957bd8a7c0d39175d9acc3e4a4378311d9e3e4db2da3bc2` |
| `scripts/eval/bioassess_r3_register_codepin_19.py` | `e09b78dfe442ed6a92db90465bdd6ac37c0f45f8afb07788c6ea2fdf39873133` |
| `scripts/eval/bioassess_r3_register_codepin_20.py` | `9f1290572fbef216d6cdf320fb0a18a7ecaea602f924738ea034f1380d8e2dfc` |
| `scripts/eval/bioassess_r3_register_codepin_20a.py` | `ecced213c2ab88f5b96f17ec7e5e9697d9eb289cfdaa54bee7a730546ab5578c` |
| `scripts/eval/bioassess_r3_register_codepin_21.py` | `d44fd258a520034182120ec93a447fa2db198c9681b98ed8e155ca8c5439a5d5` |
| `scripts/eval/bioassess_r3_register_codepin_21a.py` | `b8cae53d63f88c926a03af55352a450545a936ce24a28c0dc933c557300b24b6` |
| `scripts/eval/bioassess_r3_register_codepin_22.py` | `568661d4d0c90d4a5efeea830cda44f1c20790a811df9baa96281ebf05118234` |
| `scripts/eval/bioassess_r3_register_codepin_23.py` | `11b4f566d8f447130a67ea2fb7410822e8d6d78c34c04b50ad5b8b50e275765a` |
| `scripts/eval/bioassess_r3_register_codepin_24.py` | `29556e7a84c6f27a2e993fe89fe3100a760fb9565c8bcf3a366dc43df42d7841` |
| `scripts/eval/bioassess_r3_register_codepin_25.py` | `c8d7defca29403610bc4f4aa6c5647786aafaf3f46a1c23423caf85fc61e3cff` |
| `scripts/eval/bioassess_r3_tabpfn_next.py` | `03b64a5ca35552ccaea3b0cbd944db07d47a68fbb8c70b8e2e6d5ffdf1759a25` |
| `sentinel/__init__.py` | `c56348c43d5fc13068b63471b47901b374fbff7db2ae6c4051f9ae65555d7071` |
| `sentinel/core/__init__.py` | `f22e86820ef1289b477789d882178801a63d8e336e74ac17bfaa27a0ef4ed8c0` |
| `sentinel/core/paths.py` | `9bbe6f726dfdd9d3879331de3b976c5780bb0bb27814fb48fd9171b8a6de20f3` |
| `sentinel/core/registry.py` | `8e1f1733a546b30189335403e3acfc61c9637301195c94f06dd17582a73605f7` |
| `sentinel/core/runlog.py` | `e31ef200946e35b5919691f1352c811eefdf35ad0a4232ec94280f69af087720` |
| `sentinel/core/seed.py` | `b4dc8bd4e26e39755e364df6927e61f3b1ac412a8d1eb7a9da279c38aa1a75f7` |
| `sentinel/data/__init__.py` | `f22e86820ef1289b477789d882178801a63d8e336e74ac17bfaa27a0ef4ed8c0` |
| `sentinel/data/bio_common.py` | `52ca11dcb74faaf5fa591db6af9d5ca7a88e8ef01180bb9b2052befd3e09b439` |
| `sentinel/data/bio_taxonomy.py` | `c9dff56ac3f438f6b5a06d1a1a4bb2b7646fe788dac8cced8a73deee2a88e796` |
| `sentinel/data/sources/__init__.py` | `f22e86820ef1289b477789d882178801a63d8e336e74ac17bfaa27a0ef4ed8c0` |
| `sentinel/data/sources/hydrolakes.py` | `99254a125eed97cc68163a3e4689f7de23fbf973c072ce966e8bafe90a8cef73` |
| `sentinel/eval/__init__.py` | `f22e86820ef1289b477789d882178801a63d8e336e74ac17bfaa27a0ef4ed8c0` |
| `sentinel/eval/bootstrap.py` | `024404c6f2def9efbef19fa42715acf9b5209efd114e11755c43929eb6948e68` |
| `sentinel/eval/early_warning.py` | `7bf7ba245a87584303e200bebfb837b9040eba63d8c8f4146e92fe1274675560` |
| `sentinel/eval/events.py` | `4279d2427d777405ce1cb140cab995567a8086fee5fd4776950e4de1065954ae` |
| `sentinel/eval/ew_scoring.py` | `2e477d1ed5124ee309e46cc8c2f3b0a11929c2aa900dd3e723aac106d14b6b7e` |
| `sentinel/eval/hazards.py` | `fb31fc04dd8012489b0c826b244a38e3cde4cc2b3a0fbac309924123814f0e61` |
| `sentinel/eval/metrics.py` | `02882bad06cedbec6dbac9c6f4b2c49920a0eb6d64bab8a0bddf4ba6fd1dd89d` |
| `sentinel/eval/splits.py` | `e94122c909a2ae9afa8b04c9165d50fed95d94f830e72cc7cd65b1208f7dbb95` |
| `sentinel/models/__init__.py` | `f22e86820ef1289b477789d882178801a63d8e336e74ac17bfaa27a0ef4ed8c0` |
| `sentinel/models/bioassess/__init__.py` | `1e4cb0ebf1c09ed203811b85e4e1f763fe51444377ca0f824ff1e767d5dc9bae` |
| `sentinel/models/bioassess/baselines.py` | `07611b77e723e6d679f11319490628b0b735ead7f72750655e5cc42ffd52b38a` |
| `sentinel/models/bioassess/bioset.py` | `909c8ca3851093464bb7d1c6e494e6684ff8ca7037ed7e5682f8a7eb577154d1` |
| `sentinel/models/bioassess/bioset_ma.py` | `b6b7d3e32994f66db97d690639dccc73c7776bb825c1ee9f568a335b3b5ac10f` |
| `sentinel/models/bioassess/cv.py` | `4acd3010291554b1766f3c2cba78ac978b493ef70efa6b923d42752e3f595ee9` |
| `sentinel/models/bioassess/data.py` | `a09d9e9daeccaa1508555d9943e0613c76f404103f84c1028930c0b79d122853` |
| `sentinel/models/bioassess/evaluate.py` | `a2071dfa1bf37a2b428404d54db0728f512febe57f79eff0cf90a21a36df96d8` |
| `sentinel/models/bioassess/fdata.py` | `c2ee447740373c663a3a4ac00054cf6714a4162c00bc7a7e9a7eb741f50a22bb` |
| `sentinel/models/bioassess/fdesign.py` | `1f6b284cecba08ead7984558a3aa2238db4fd469d1bcf58406fdc3f98b883913` |
| `sentinel/models/bioassess/fdev.py` | `cc3ecf8f4f59a04bbba376184b967b8e1f527677752833d68524b2cc8a3ac1b7` |
| `sentinel/models/bioassess/features.py` | `73840717838093739ff39fa23bb7df5650768cc25b3d817c097065c023e404dc` |
| `sentinel/models/bioassess/fevents.py` | `04473be0f1db60433882a1b4fa59ec25aef19c7ce2bfab091e47ec4a65f1c4bd` |
| `sentinel/models/bioassess/ffrance.py` | `083d32b21e15eae77a76daf7f1c5fe54f490457dc60bdfc4ec9aeedc42d99ef7` |
| `sentinel/models/bioassess/flabels.py` | `3b70020d0af2907891b24ceff409c104b452f7659cdeada266c1c431a153a4f4` |
| `sentinel/models/bioassess/fledger.py` | `9a17b6adb1b38eb2f6572d1954a68229c7b9ede041c664a279513b1dc9fcbc4d` |
| `sentinel/models/bioassess/fnext.py` | `2012c9375d92ff560f44c8bba633d5b9ab73a52cb2b4deafbdc4b942d57bf497` |
| `sentinel/models/bioassess/fregion.py` | `5508266b56d022dee06dcf3165396d8d9bf891886b198d9fdbf3db23dc4e983b` |
| `sentinel/models/bioassess/ftaxa.py` | `f0e9b25015cab3657a70e4b7c5b4e094c30d209519fc8c48167f26f942747dad` |
| `sentinel/models/bioassess/ftestlook.py` | `cd86f182aa53d88db386b282416671e9b39caddb561927e9edbd7b5b843fd7aa` |
| `sentinel/models/bioassess/ftrack.py` | `ab5667653e8f4c77b38ac0e3ae8736d324f54d8781f892d0862694591b67ea69` |
| `sentinel/models/bioassess/pfn_hybrid.py` | `ffeefb14d0ef74a1fcb17f68698154a40560f9c6238b2e2acaa7c8bcc1b80de2` |
| `sentinel/models/bioassess/splits.py` | `01348a865a87f2065dead08b639a314432b7eb7ec2b4c78ff14f9f8a8833da5a` |
| `sentinel/models/bioassess/uk.py` | `b88ef9dc60626c77a222bcc35f58c3fe5c5c3da73b7e3587c333f5ecda2f0029` |
| `sentinel/models/bioassess/xdata.py` | `b25a5079ebd0bd5e12d5d25b44d7f26a7e2d1043e6b195fb38045396c184f821` |
| `sentinel/models/bioassess/xdev.py` | `85fd05f9d670b3483b0f669ed07da6ca756ff740215d969243f456d11a0abe89` |
| `sentinel/models/bioassess/xtestlook.py` | `929e8ff0bdbf8570fbad2a40b2fa765aba2686d34679c318c50c455ca61e2d47` |
| `sentinel/models/bioassess/xtrack.py` | `9492791fcca75dd1937d96fbb72850edd92a50bd4eb6bf816a9ed4a0d910996e` |
| `sentinel/models/chemtox/__init__.py` | `1a8ee0efbce68705f18440f25632d287f753044c4dd1d1e542c4d812bfb7c888` |
| `sentinel/models/chemtox/evaluate.py` | `697a2ace62b8686047919321b762dd5dfff3944ab7af6fcc94f75a1c88ccb2f5` |
| `sentinel/models/chemtox/features.py` | `873dc040521521925bb4c2d26ff5a110b78663331e4ff8d09267770bfa4fdee5` |
| `sentinel/models/chemtox/tabpfn_model.py` | `d91bfdbf44087a95ac03f5efc7d47e11426ea5a0bc0e9b2a16d5e602cdea657f` |
| `sentinel/models/hydromet/__init__.py` | `382946932fc8af7d9bef62bf91276b03e01f5629d6958d86b9a28cc24c0915cd` |
| `sentinel/models/hydromet/physics.py` | `6eab5a085fa7a9bedbf0b596df9398c80153ce9d8eac4cd2d9cbc741b4892333` |
| `sentinel/models/orbit/__init__.py` | `94dece41f71b0853817f5c8ba9ea90efc458f60fc829591eb3171c700f61173a` |
| `sentinel/models/orbit/split.py` | `0f2604b1ef45a124b3702a3f394d7394a3e9757bf28c5a32a9fdc9f3386cfc6c` |
| `scripts/eval/bioassess_r3_ukdev_loop.sh` | `186e2fd34a8bd7d152bc55d81192c9d6e8b61bdaa8c1d7d53dbca49467fc2b46` |
| `scripts/eval/bioassess_r3_parity_kgbm.py` | `3db53e61593def95a674ea89570f2aff4dcba582e4e9d2f84379b62a3de242f0` |
| `configs/bioassess/baselines.yaml` | `bfc4e86b99f045540cdaf5c5af18cac6db3fb3cd1288a3534df3559f8059011a` |
| `configs/bioassess/bioset.yaml` | `e7ceb31d0755d0a1e9a357279833da445cb4b96d9d712a403412c9f000730806` |
| `scripts/data/bioassess_f_pull_chem.py` | `a78a28f697acec9a74ee1193674ffafa27eacab94d754d4c0103e73c28791a94` |
| `scripts/data/bioassess_f_pull_chem_loop.sh` | `60edef59bd15e15f00e329205633a69e32817355a1a4a1612f080d21a606cf2d` |
| `scripts/eval/bioassess_f_g3.py` | `58b3cae377db11aad4e1043efaa125bf5f9ab65c265db08f812ec83be8140a44` |
| `scripts/eval/bioassess_r3_tabpfn_next_worker.py` | `b7212637782e13bb72a8b7fed8497eb23eace014489d813c6a8fc37d76df24fd` |
| `scripts/eval/bioassess_r3_memlm_probe.py` | `8fb9bb6f7426a4b4d8ed12e5aca0910349e150e359784239fceadc447b6ed722` |
| `scripts/eval/bioassess_r3_cpu_queue.sh` | `c69ad5c497fdf125c4965caf132d1658ddda8289b9cc5dd2876faa4258f83dcc` |
| `scripts/eval/bioassess_r3_ma_loop.sh` | `8e0e1e3bf9f2ef99585a0e7e6e88ab2dbbd4ac10fcbdd6e0a6bf98cc61c221d8` |
| `scripts/eval/bioassess_r3_fdev_loop.sh` | `0f4a12b9e197e915258a8fd4d3b7fa1e280bd367677a89614f15164ee4f32070` |
| `scripts/eval/bioassess_r3_fma_loop.sh` | `8e7952cc6be52643dbec0c6e24b70691492f60d65fe3230ea61b67aa2d3dd15e` |
| `scripts/eval/bioassess_r3_cpu_queue_10.sh` | `9c6cbffb8ef5cd885504683bf5588db83eb079419d2ace283f11617bbe11bace` |
| `scripts/eval/bioassess_r3_gpu_queue_10.sh` | `e8cc939956d895ed87d95418ac75be84452270b1f48735db989e2bd362043d70` |
| `scripts/eval/bioassess_r3_cpu_queue_11.sh` | `0917bd6a983c95493bfa3ecbdb435e88d04a14ba4b3bc76eacb34e32615359d9` |
| `scripts/eval/bioassess_x_bioinfer.R` | `e5efd92b10ae45273ca7fcdbc77ccbc1dd97b124788a4fa7dca13ad41c9d39ea` |
| `scripts/eval/bioassess_r3_postg4.sh` | `d1536bf40a38e8c0d8be24633e18733483804d636bcfe4b28da11c6078eb2af3` |
| `scripts/eval/bioassess_r3_cpu_queue_13.sh` | `695782f2ffeaa52f5ea1e01d5eec621238da58353be44ab10bde1c28eaa84b2b` |
| `scripts/eval/bioassess_r3_postg4_13.sh` | `6fcdba761da05e350448b3c3beb7cb57574be1d6cd28af70fc7e3f0826f9fbd9` |
| `scripts/eval/bioassess_r3_cpu_queue_14.sh` | `1ddfb5d0e901bfc3e16541faffa5f50ce78108af2f8d8e120b80c1533b36c42b` |
| `scripts/eval/bioassess_r3_postg4_14.sh` | `65240c0a5af796f5441ed14907d94c103b3afd43f71978963a92c76d33ee1997` |
| `scripts/eval/bioassess_r3_ma_ablation_loop.sh` | `25f2345056cd2fb79c942da22e35c0bd07209f7db91602494275f392e32619f6` |
| `scripts/eval/bioassess_r3_memlm_lanes_15.sh` | `13c1be9bef24493720857881034c647f85659610044348e58e728711f5cc4001` |
| `scripts/eval/bioassess_r3_ablation_15.sh` | `1d1b1ab6dc5787fc0814509caab9ada435935378552c9b8cb8f746b9b4a01d4f` |
| `scripts/eval/bioassess_r3_ma_ablation_loop_15.sh` | `2178bc34fa032c200925a9c2bf625db73d2ba73122c25d76d88b22568e0fa3bc` |
| `scripts/eval/bioassess_r3_postg4_16.sh` | `bfc415ecebd96bd96d1b770bdf784ea748df752313c18570d6e5ff2e8e25e5d0` |
| `scripts/eval/bioassess_r3_memlm_lanes_16.sh` | `65ba50822887e5a03ae0d2d6463a331534395f197fe7d59344c1243b80e65d03` |
| `scripts/eval/bioassess_r3_rebuild_17.sh` | `7d15f73bba5a43fc4a169dcdc5c90b6554721011aca17f92db63f10865fea41c` |
| `scripts/eval/bioassess_r3_postg4_17.sh` | `727f7de090104efc84fdbcbdc58ba4dc2915fec95ddbfd68f704095bb9bd3e5f` |
| `scripts/eval/bioassess_r3_memlm_lanes_17.sh` | `18148ec998fa72c1b638351bf543e3e83df34907493574d202febd6a4f0c24f4` |
| `sentinel/core/gpu.py` | `2a10c92c2c19f720849b022f9a86cfb897f73e98dddfbf24a301ee12d84fa1de` |
| `scripts/eval/bioassess_r3_rebuild_17a.sh` | `d18a8384f1c9bf4495052dc9e8d59da8efa93cca743d41166efbb054495cab6f` |
| `scripts/eval/bioassess_r3_postg4_18.sh` | `e22d7834079d15470e600918060d3f6b86bf577e7753438cd790ecc76a218324` |
| `scripts/eval/bioassess_r3_memlm_lanes_18.sh` | `a6702dea752852232478b242058bd1b12b6cced9ce6fc47f8db6dea5151112a4` |
| `scripts/eval/bioassess_r3_cpu_rules_19.sh` | `234570cc4f8bd34b240afe08f1a544d829c6d9e1f7a4030319cf005073e508b1` |
| `scripts/eval/bioassess_r3_memlm_units_19.sh` | `94efcf9897c0454725cf5f46ee82f299564977d6fd4b9ceb848efb75b0e41f48` |
| `scripts/eval/bioassess_r3_postg4_cpu_19.sh` | `26ece9ced64d535863cf5a18b295b68d7a33effc3f4852695ed3abb6b3b56f5c` |
| `scripts/eval/bioassess_r3_postg4_cpu_20.sh` | `b92f895de76ddb2988225e8d73f045b6c4a376c39291f69ae9a2b1376beed614` |
| `scripts/eval/bioassess_r3_member_units_20.sh` | `23398917d0a73bb010a2e33205154cb24f6feca25383781a221b2d061fd7897c` |
| `scripts/eval/bioassess_r3_memlm_units_20.sh` | `899c932a0084a21663bbd28e5b2344f8859301ee2c234a443f031df289ac864e` |
| `scripts/eval/bioassess_r3_member_units_20b.sh` | `a380981bb863dee78925165c91d2032ef3d9a5ee95bbef0749c4f79099751c32` |
| `scripts/eval/bioassess_r3_memlm_units_20b.sh` | `781fd667bfab1f49f5ffd5b1376e51ac524578e0126d5b32db56d6f74c903c0c` |
| `scripts/eval/bioassess_f_freeze_candidate.py` | `8f50e371ab320844b60cacffac4314ff2900eec66a63a71cfa57c478a52eeb84` |
| `tests/test_bioassess_f.py` | `476c2ffd4a0dba81ef1ec2e0c6e6e4b03b043d58c72e556d2bd507f23e8a2d89` |
| `tests/test_bioassess_f_testlook.py` | `fd2f2398e3219839c577301a1119fc0030acc73fd4d4ed2c3478caf40bc4b4a6` |
| `tests/test_bioassess_f_ukdev.py` | `33b0b327c89745f35bb4881b55db388e72858540c953668c329509389d509e99` |
| `tests/test_bioassess_f_final.py` | `7ac0ea54ec5c6c917d40f95a337279b7284c3b158b25774d609488deb4d4a33d` |
| `tests/test_bioassess_r3_next.py` | `20d96a1987d52eeca8f8bd970782441947307a5f49f55d8142f68a5d4de7d958` |
| `tests/test_bioassess_f_taxa.py` | `4ae24300cf34798a0285c76fde2fe5b0c3ae5084d7efd1dfaa0e25484280d716` |
| `tests/test_bioassess_f_g4.py` | `c8329100387e2505dfd86e11f4c4339b1b91ff6c1e9948925c4aea261818cb8d` |
| `tests/test_bioassess_f_france.py` | `78e6c214d7d1345a6d055a27bc687b06d26f6ea4327d1c9518a35bc5271be3f5` |
| `tests/test_bioassess_f_labels.py` | `735b04cf4452a8778c8258137ac02b8c952e4f86d310bd3fa7e749c9489ff70f` |
| `tests/test_bioassess_f_ledger.py` | `106cfab7606c0b9c4755dd469c743b3bbcf1b6b5f8893a547ed93b8eeef9bf8e` |
| `tests/test_bioassess_f_fdev_runner.py` | `d05ab8c89f516329b801fee3be9d29fd7f8f518f78335cad9546d41cf17bc4f6` |
| `tests/test_bioassess_f_fdev_a11.py` | `4ca0030c9ed8903cae9e209a8afe32d33418b576d294dc593c9e5ac20c6377ef` |
| `tests/test_bioassess_f_memlm_fdev.py` | `06d4f59355635cea0ae047fba27ddd743ebfd5b25e6e39840b36ec604cb01b09` |
| `tests/test_bioassess_f_variants.py` | `371c7641b444f0020951a09291db58af325c5bbfd4a650b96bca1cbdb02fb5ac` |
| `tests/test_bioassess_r3_a14.py` | `127326df0d764d21a7104c403e240dde4e323f4fb2009ede013ecef0a07dbf22` |
| `tests/test_bioassess_r3_a15.py` | `02b24cec518a775cc571e8f762298ccc1736c8d27fd8033303f6885aa7143dac` |
| `tests/test_bioassess_r3_a16.py` | `990dc56ee751630f34472a839d3fb923ff7548ca0d87126add38d5e246f1485d` |
| `tests/test_bioassess_r3_a17.py` | `68af45c43c0dbde8a16aa89703148f4fd78978e02f12442a7f0339a3a482026b` |
| `tests/test_bioassess_r3_a17a.py` | `75fe9a5123261c7fca5db10ba8db35d0388e25a384b7e04772f3838955ec824b` |
| `tests/test_bioassess_r3_a17b.py` | `59abcf7246afbf85b8ae3208220d3118cc8268afe11dbd4c8632d9cab5346c83` |
| `tests/test_bioassess_r3_a17c.py` | `4186574dcf9bcae8b1979e91bd167adf44bceeb8f9b8f96335635b18be252b4b` |
| `tests/test_bioassess_r3_a18.py` | `fb46403c8a676609c5e0579e7d4dc92bd23484fb6916601509d3d2a2633ae7dc` |
| `tests/test_bioassess_r3_a18a.py` | `168f16736f4dbcc873055cd655f49c2e22ee54ca23ec1a61e52e9dd64c7b720a` |
| `tests/test_bioassess_r3_a19.py` | `e9e2f2009a62fb2474f89f20266bc379850920befcef153ab3d5ed53648069ec` |
| `tests/test_bioassess_r3_a20.py` | `dc170a2c980e9f44e3fcfe777ebb636c890700a6d251afed17b3000111676e22` |
| `tests/test_bioassess_r3_a20a.py` | `beb4eddb4f8167aa6a5cd906b7617598a54490d8381c6f8243a0f276b8b707f3` |
| `tests/test_bioassess_r3_a21.py` | `bfee3f15df5f9d2ca19a15b34e26a8ca6c920b0dcd4373875f5e592320eb12a7` |
| `tests/test_bioassess_r3_a21a.py` | `8e9ea7402a766d4e2bcb16ad77e776ec1e721aad4376527361654aefce124822` |
| `tests/test_bioassess_r3_a22.py` | `9e207d5bcaf3e9f86eedaed1ec94c11f5263aa634f974f2db8910e8a0c99d2d2` |
| `tests/test_bioassess_r3_a23.py` | `40354bb0cb010f07863d734a08738e15488b443bc70c69664fd518c581bec21a` |
| `tests/test_bioassess_r3_a24.py` | `eaa1253b68cebfe18276bb7212077c9db4f533ddbf7d807148252d80069c10de` |
| `tests/test_bioassess_r3_a25.py` | `9be9f01d655f9d71ca9f7ce9b2612faa8737b21be7ef3d825a70eb6735f3214b` |
| `docs/preregistration/bioassess_f_protocol.md` | `480c765fb3f783b2d441f6aaeec6e6d263d42b9ccf15b2515fe23f9ef1ef099e` |
| `docs/preregistration/bioassess_f_lead_rulings.md` | `8d96e3c04ccf4c7beb0e22beff5c6733a50a079140219a9420431bbeecefb3bf` |
| `docs/preregistration/bioassess_f_comparators.md` | `d65724d07bf69cd36a6b190a1e9bba7a09773dace68f42dd2c50838b53cb80a9` |
| `docs/preregistration/bioassess_round3_amendment.md` | `40338044b6451edcf766761ef12cc4ffad014a51f79b29ccecf2ec9b247498b8` |
| `docs/preregistration/bioassess_round3_route.md` | `2d6c19e3c248c14b762286a79f9efb14a69ea3bb077e90a0f4b2da9f1ae50559` |
| `docs/novelty_checks/bioassess_round3_20261207.md` | `be554ffd00639d2039a539455ba50e0e0da396bde0cc00776c7177753f6b1fa7` |
| `docs/preregistration/bioassess_round3_lead_rulings.md` | `661fcfb29210f9b7eb7d78d1d6e1693fd6279f7c831f00c3a259da90bd95b429` |
| `docs/plans/round3/LEAD_RULINGS_ROUND3_20261207_part3.md` | `bccfe345c9a5aaa219f574fc5b5e2ab9c0b5f05c06b8191361b56aea25a1ac68` |
| `docs/preregistration/bioassess_round3_addendum_01.md` | `6575ac924ce48fa9fe254561a44029489e1de1b1214612b90f55ae96b3c21d5d` |
| `docs/preregistration/bioassess_round3_addendum_02.md` | `ebb2d7875300fd817e7f6904765e6684f2b79dab1b53b69f13398a0329a128d1` |
| `docs/preregistration/bioassess_round3_deviations_01.md` | `448baeb8dc49160f99b965eaa151233a8dd87cb97c1ded65301d156b16be21f1` |
| `docs/preregistration/reviews/bioassess_addendum01_review_20261207.md` | `503cb711bc09bb1746af6f2a49cea1edcde96b5fb0d12a485f2e6d01dd324b1a` |
| `docs/preregistration/bioassess_round3_addendum_03.md` | `73972cad3a8a638b2a721a7deffd5d974767ce421a886b0990231ea819a833fa` |
| `docs/preregistration/bioassess_round3_addendum_04.md` | `493df3aee3acd41addcf1918b201f418e7e77963b068a6e57486e29f4298b667` |
| `docs/preregistration/bioassess_round3_addendum_05.md` | `7094c05946734d8d67c22e5645ef35eb83a3df6ec85b0942c1023f8a4424687d` |
| `docs/preregistration/bioassess_round3_addendum_06.md` | `2a037913e012dc128c12c769635aa507b31a362ca5f7eb6b6f2f2f474c09aa04` |
| `docs/preregistration/reviews/bioassess_addenda02_06_recheck_20261208.md` | `99e39ec09d3138341587f7a257694051ac17c9bb5ba2349eda5b2d5fac25b657` |
| `docs/preregistration/bioassess_round3_addendum_07.md` | `42016d4601c9875fc695e26fab10b419e1b6f5e8c335a3ecabbd44774db10d80` |
| `docs/preregistration/reviews/bioassess_addendum07_recheck_20261208.md` | `1a3ad2f6502ff49e909564c6895991f0b565129b76dcac6c7a67765bf785d79d` |
| `docs/preregistration/bioassess_round3_addendum_08.md` | `37ced4d976c033289a683019096a44239f66eb2903d427ea424e54f5c630cd7c` |
| `docs/preregistration/reviews/bioassess_addendum08_verify_20261208.md` | `facdbc0bfa4fdeeb816eee07db03ce2a7aeb7b977de62b857c637eb09a16b3bb` |
| `docs/preregistration/bioassess_round3_addendum_09.md` | `fa7c1debfec1c403b64f3e1f4d0bfa1a5150e6759e1d416748cc6d2d1d922007` |
| `docs/preregistration/bioassess_round3_lead_ruling_tabpfn_20261208.md` | `7249a1646ae7e72d028c3b1b3508ff288a7cae9dda875560c9dbecbbed2ca9e0` |
| `docs/preregistration/bioassess_round3_addendum_10.md` | `4530d1a781559550b4bba98d57338cfce274a5622998537f763f82e84f0bc483` |
| `docs/preregistration/bioassess_round3_addendum_11.md` | `e73fc3715c843af28e5b42bf69f7df541b21625cc5c38a9a646e7c10bab745fa` |
| `docs/preregistration/bioassess_round3_addendum_12.md` | `ea7b5653dbce4a428736fdbd2664c22aa9a25d3f656088cfea85be71361411ac` |
| `docs/plans/round3/LEAD_RULING_NO_TABPFN_20261208.md` | `56d12cb6d2b9bd86ec55be997b2b0f0717b9a2acc5e9d4ae4043bd7973326217` |
| `docs/preregistration/bioassess_round3_addendum_13.md` | `b8d50e5a6da92ad847f374c7036ff1f5c70c10b5327abe73fee64f67895a1327` |
| `docs/plans/round3/LEAD_RULING_NO_TABPFN_20261208_rev1.md` | `4b4e7a2a059db7c70d9c9d7f4a1d9b5a3612601a502c70986ef7680a07567e42` |
| `docs/preregistration/bioassess_round3_lead_ruling_memlmc_20261208.md` | `59b79e3295459b607ab4105569df33887fb012f29fb892bbd88008ac6edeb542` |
| `docs/preregistration/bioassess_round3_deviations_02.md` | `82cd97a03d7ddf802e8d913d1557b1539c9e830efac7ca7e880b4de2558f006e` |
| `docs/preregistration/bioassess_round3_addendum_14.md` | `a31b8f1ddeef6545118c9a72f39f1926c5b9c59556e360cff160e3d6cf60ec5f` |
| `docs/preregistration/bioassess_f_codes.json` | `0ff690c7db0c3402c0fba62eb899ff0c58194e305208065ee99d73c2baeeab04` |
| `docs/preregistration/bioassess_round3_addendum_15.md` | `9cf4e536bc8a2896c6cd250aa9fa348ef1961e455472ebf0536754a68fec1d87` |
| `docs/preregistration/bioassess_round3_addendum_16.md` | `f9b2d4654139090f53867b67f654bffa2dac675e9dc68eccf58e2617e567e4a1` |
| `docs/preregistration/reviews/bioassess_addenda10_15_review_20261208.md` | `5470501f8f64311aec4fbcbba66c85c8035436c3e3cc8940d2e561c554661b32` |
| `docs/preregistration/bioassess_round3_lead_ruling_methodcodes_20261208.md` | `fa88ffadc65131df01df593e6835151ceae91d5a78927bccf8b74f3dcc35b48e` |
| `docs/preregistration/bioassess_round3_lead_ruling_methodcodes_20261208a.md` | `40e6f50458641ec580c8cf910d9540dac784ab12018de220437ee63ad67a6893` |
| `docs/preregistration/bioassess_round3_lead_ruling_methodcodes_20261208b.md` | `d7f0fc0107e77e8543dd3ec711542ed709c3d6ea5c567e1a5b2a0411b467c006` |
| `docs/preregistration/bioassess_round3_lead_ruling_methodcodes_20261208c.md` | `772b5435766adb5ffd09890ea523004c244bf3992017a5b4268577e73632191d` |
| `docs/preregistration/bioassess_round3_lead_ruling_methodcodes_20261208d.md` | `b8714d379490243e8cbe490ca519453ff5a277cb687656971a94678b7b552af4` |
| `docs/preregistration/bioassess_round3_addendum_17.md` | `4c487506d5f889cadbfad3b61e29a206bb047f4c8d43bd822d539faa905bdd55` |
| `docs/preregistration/bioassess_round3_addendum_17a.md` | `5877ca84f37a89db27a8f8c097f641f244f0bc03a4ca3ffb62ffe4c38e8be3d3` |
| `docs/preregistration/bioassess_f_split.json` | `2eb3549a1b7d007843611d24d324fcc4cbfd97f49b4134189ee687082c503de3` |
| `docs/preregistration/power_f_v1.json` | `8cb39628b165d797fc859a7873e5f346d312a2b561b8f0c348861a69faa57ed5` |
| `docs/preregistration/bioassess_round3_addendum_17b.md` | `61d53b29c39052882a420393a6221f9eb8109f1cb40aa7dd53e5789e11b526d2` |
| `docs/preregistration/bioassess_round3_addendum_17c.md` | `349730dc726524d2afe994bb4ec5b6dfaaa76c4ded57c1c5ee2bf1e2ed8865b0` |
| `docs/preregistration/bioassess_round3_lead_ruling_b7_memlm_diatom_20261208.md` | `1d6d45d89ff86d3567b3ac19b11afb107b68474be67da6f2f9d2f637960c8845` |
| `docs/preregistration/bioassess_round3_lead_ruling_b7a_memlm_diatom_form_20261208.md` | `3450b2da26c8eb2c9dedd364f120b8f2d0ee478f44e16e4dd67d4cf6a48fba26` |
| `docs/preregistration/bioassess_round3_lead_ruling_methodcodes_20261208_erratum.md` | `877b7cf22f73c59125f5874c244e66033b65902d7d94f6eb343656f5556321c2` |
| `docs/preregistration/bioassess_round3_addendum_18.md` | `e343c0ac814279e019f873f62ead6372504ee40df1be693de0a44865a2fe64ca` |
| `docs/preregistration/bioassess_round3_lead_ruling_b13_20261208.md` | `10f59960dcc427da864c0e504c46b7bbfdad9c83afc076665bdabad043799c4d` |
| `docs/preregistration/bioassess_round3_lead_ruling_b13a_20261208.md` | `50ce2b334f8755da24209c77e4241a62c82e8203ec19255cdce67e5aef5f511d` |
| `docs/preregistration/reviews/bioassess_addendum18_recheck_20261208.md` | `027844d74f58cf2298d85009206724713a5dd632946dfa6a540809b0e8b93f54` |
| `docs/preregistration/bioassess_round3_lead_note_test_artefact_rows_20261209.md` | `84bacb627fe7f0588c45d3e5f9238d8744d3c9f27602a474e3062497df1eb831` |
| `docs/preregistration/bioassess_round3_addendum_18a.md` | `396f2d6f08dedcc6b1ab0bc036e34a9ea69d193e5a8ad0fb1f2c9a86d2e7c9c3` |
| `docs/preregistration/bioassess_round3_addendum_19.md` | `9c2a467185d7b512690ed1de3682fddf6e0f26c734441bc79a6c98170641ce30` |
| `docs/preregistration/bioassess_round3_lead_ruling_published_only_20261209.md` | `1c99ca7e4109bcc982e1d658276c847ee68f54264ae0c2bf9235ea87b5411638` |
| `docs/preregistration/bioassess_round3_lead_ruling_published_only_a_20261209.md` | `94bd792b738adc2abc6fbe9149be9610571b6df2ece6422d414e7c66077a141e` |
| `docs/preregistration/bioassess_round3_addendum_20.md` | `0a398ca657555e7f92162b1b4613a30a4eda5a28de6218fb405544a1383cd785` |
| `docs/preregistration/bioassess_round3_addendum_20a.md` | `cd3e6b2e653e4f5b9498422eec02fa36fe82167dcfb28e17d75982ed46b8ae29` |
| `docs/preregistration/bioassess_round3_addendum_21.md` | `f2da403457285737f83292e04bd4a3eb1e5e70d79d8828543208cf2877922b1f` |
| `docs/preregistration/bioassess_round3_lead_ruling_c7_d4_tie_20261215.md` | `136ed2192cb2569f54db49752d8e3e0536d525fd224ed827ba75dd025e6b3cff` |
| `docs/preregistration/bioassess_round3_addendum_21a.md` | `f4583ef2052ae794223894bd3cd34232d7d8cd61660a7af98549f056524aa36f` |
| `docs/preregistration/bioassess_round3_addendum_22.md` | `c13bd4dcb038f564d10e9885f3adc5131d788aa078a84788eadc803408249bbb` |
| `docs/preregistration/bioassess_round3_lead_ruling_fz_no3n_interaction_20261215.md` | `2193121f17ff2462247958d00ace12ba45562edcf73fa08f5518495f2ca9ac7e` |
| `docs/preregistration/bioassess_round3_addendum_23.md` | `46c7339e1df58f23f25c6928289481f9a706a35006eeb1e650608f5494e22386` |
| `docs/preregistration/bioassess_round3_lead_ruling_signature_clause_20261215.md` | `f361e3d1b7510aae3fcd29bdcd893c7c5bb1af4e3d8aedc30947b12993d6e5c5` |
| `docs/preregistration/bioassess_round3_lead_ruling_signature_clause_20261215_erratum.md` | `8d325480e2d768d33d8097ceaa95264b9d764c834a7384ce175264ad66add6dc` |
| `docs/novelty_checks/bioassess_round3_lead_pass_20261215.md` | `35c783661ba2048d95523d8f4d3adb3bf4a4af264fa9a718df13609f6e987a95` |
| `docs/preregistration/bioassess_round3_addendum_24.md` | `c6a2dec2dd0015658826c1ee1406cfe0fbaa8b812b6ecbb39b1590a3397ced59` |
| `docs/preregistration/bioassess_round3_lead_ruling_fdev_defects_20261215.md` | `a56ee5c9e07628ec3e2b519abdc62327e577621df731d3263401b3e474d1765c` |
| `docs/preregistration/bioassess_round3_lead_ruling_fdev_defects_20261215_erratum.md` | `73a809b2dff963285bae05cd7d5c641fe3dde6366d36f4c81cfd7f19119f1f9b` |
| `docs/preregistration/bioassess_round3_lead_determination_disk_floor_20261215.md` | `16249d84ccf01dcddff7b9f8bb4259541614a954f9cc2c9076b6c4f2ddaf3c10` |
| `docs/preregistration/bioassess_round3_lead_ruling_f1_and_defects_errata_20261215.md` | `8e88da7e53d222e2b9dff36e87ea9a333d09a37529efebddfc7d701e9897ba59` |
| `docs/preregistration/bioassess_round3_lead_determination_a25_stamp_20261215.md` | `8d3d0a2610b3f1c7fd8e79531e5b0485d5ee9ad1d3df79c9402059a102537470` |
| `docs/preregistration/reviews/bioassess_addendum25_review_20261215.md` | `8675654236e81c350b03d60a23572bc3e6ac9256d556901e5a013ed757f7073e` |
| `$RUNS/bioassess/f_track/ukdev/design.pkl` | `eb2cf3d78471825aed15ffdb0a1339261000ac509a783013f2dd40d13188ea27` |
| `$RUNS/bioassess/f_track/ukdev/folds.json` | `69a18764f685525b19e2b96c17c97dafad1723731c20d606a8dea3d2810bd54c` |
| `$RUNS/bioassess/round3/memlmc_authors/run_memlmc_authors.py` | `42fcfca725fefcd525221783d245ba01949ed40b6b87e1b716e6274de1a8a6d3` |
| `$RUNS/bioassess/round3/memlmc_authors/runner_edits.json` | `c81c34cfd51718a6ea2c04f12806d0d98bfdda98977204c81d5e106758cd3332` |
| `$DATA/raw/memlm_zenodo_13138593/MEMLM-v1.0.0.zip` | `b6c55497857449b0a6d38f6d75b751b77bff7f1ce6cc75d36f1384f32728dd42` |
| `$RUNS/bioassess/round3/memlm_authors/run_memlm_authors.py` | `d76eb4b7508bc3c0bfde7ddb4777116abe6a4acea407af38dbcc5c32af95f623` |
| `$RUNS/bioassess/round3/memlm_authors/runner_edits.json` | `66cde176f5c4f6a220b7d5941a7e9074f363142e9ec6e0a9b91669a78373cc02` |
| `$DATA/processed/nars_streams/visits.parquet` | `cbf1e2270b90b9cea744ca7fc5853326a629e01afb18a295265b000fb2e83a22` |
| `$DATA/processed/nars_streams/chemistry_wide.parquet` | `3febe1023fb9706085360cda3e767c12f6594ae87cd9bae82baf87f16040164c` |
| `$DATA/processed/nars_streams/chemistry_long.parquet` | `5b7df8edf2feb9fce2dbbf9cdb4f44913bde3cfb156bce166eb277a2e42c3a79` |
| `$DATA/processed/nars_streams/benthic_counts.parquet` | `a33e114dc3a06adac8e74b9fa660559cb7d0c7467ec7ad1a53eac4a885d5e114` |
| `$DATA/processed/taxonomy_harmonised/taxon_map.parquet` | `bff231fc5746555e04895ee5e694fdd9e302d70c3cd058c601789ac57756a885` |
| `$RUNS/bioassess/f_track/fdev_r3/ckpt/F-Z/ma_zs/seed0/all.pt` | `59e1ca511768cd98d9769e80961cf18a959a999aa274437fc6cff99bcfb32efc` |
| `$RUNS/bioassess/f_track/fdev_r3/ckpt/F-Z/ma_zs/seed0/all.pt.f_train_ids.json` | `3f5fac4bfb38941f0a64994d185dd119e33f0a019cb8d74075439d8357f982f3` |
| `$RUNS/bioassess/f_track/fdev_r3/ckpt/F-Z/ma_zs/seed0/all.json` | `406c6414983e327c5801de493397063965d3c087084dcf9ba04c9ae7f283ba3e` |
| `$RUNS/bioassess/f_track/fdev_r3/ckpt/F-Z/ma_zs_inv/seed0/all.pt` | `dde9d491b8d1f1e4e8e120d58e15376930e4d36d2d3c691aef79a8d67455261e` |
| `$RUNS/bioassess/f_track/fdev_r3/ckpt/F-Z/ma_zs_inv/seed0/all.pt.f_train_ids.json` | `fef1b5ad263f28f8d3246eb261bf8faeccecd2ffc7152302d18ea47f71d89a83` |
| `$RUNS/bioassess/f_track/fdev_r3/ckpt/F-Z/ma_zs_inv/seed0/all.json` | `248d060bf193b126e16a9be51a31b9e293a84af70bfa1c99c6f45df679756608` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_0.json` | `19d0fd19f22432470819553da320e600322f52c668a8ea454ad968511c2732a0` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_1009.json` | `fe151c3c3ef815964bd084798e6d283e032eaea428bfebebcaa4b27c35903d81` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_1019.json` | `aa605af9e0aff64bc70445ac1bf48c2916047e4bc7049fe71bc275161a53af9a` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_1021.json` | `ef5bd1c315ed3bbaaaf3bb5d0f7a9ec0aab329444048d707faf14e911fa24a14` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_1025.json` | `fbee41b149c4865ab1cf664516ed5e1e7e3d8d4fc44bf1eb210e7376006f0a54` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_1029.json` | `71457715cdc777bbdf8df3b7c85615ba60846c8716c6f526dfedc5f627cbc74a` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_1221.json` | `ca9c38e962045bea0fe47ed3c470ca5da51b013b96f5fc3c0434f2cfb53abd7f` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_1457.json` | `8ad6ce49d851e945bf27ac329b6dfafd926801946960717b711cda796fc5107e` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_1458.json` | `ae43369fa30c1d9a9586a978f239c322db80fae1538de79027233aebf184c6c7` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_1497.json` | `ddd03ef5715b6dcd4d58259a4f139d2cc77f88081f29c88bed4a675516699079` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_1498.json` | `986f57e15ce34bb22c7b56319aad262b3ad32518a4666a37d9b8061a10c1de31` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_1500.json` | `7c5b32a5b7514475b0a3ed11659b067251b3ab7eb29fcf3d354890ab0055f18b` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_1536.json` | `c018f7b42ba7540a76c1b667731368a44e46bc7086a9e8435081ac7813f929fc` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_206.json` | `985d37c9f1c979e58315f03f5a059b8adb29d80a50b040949dcc055690daa295` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_360.json` | `c513249c25c364ed478ae824a5bda3ee61edafa7c1b75fee0869af64f0af0b7e` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_387.json` | `64a59af99f8656918d9021baf8aa4e23c46f9841a9731e559d3e8e75c33359ce` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_471.json` | `422af75b04f1cb5493378b187573dd51ca818b8da134f6b84138acb788a4513d` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_598.json` | `c34f60a43372125cdc769296fb26ff4e56b717d3691cacc79dc78ee19c85f252` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_675.json` | `c816cfa14715e3c3df7a834e8467fcb0f114265a0bf98f9c4584fa1c96665e8c` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_704.json` | `514012638460939be95262ed65fd600ff693d5f0c131557d2c44196880e2052d` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_707.json` | `dc1214d321dae78018fb510b42e460a9781d34f2639f50a5ab28b112b544023e` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_726.json` | `0954667b47dae30afba658fac15db69e91cd7e36b6c6c4548920c5b829f7bdc0` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_734.json` | `f63e11046d83efdbf808f3776285aa699fd44d736748681d42fd9347e75c6444` |
| `$RUNS/bioassess/round3/g3/g3_counts.json` | `23c8ceedd0892fca0caeb581d17c7b9f63f47cbbdc5b4de78bafc8053779ee0d` |
| `$RUNS/bioassess/f_track/fdev_r3/design_inputs.pkl` | `109a89761256cf4e7d40a2468ffc010f67ba53b4857a180db5c505a5b8d1529a` |
| `$RUNS/bioassess/f_track/fdev_r3/design_inputs.json` | `02fc2249b6c554be553d64f5e9c88b06ebbfcce645d0b9e4c73bd32f2b858b9a` |
