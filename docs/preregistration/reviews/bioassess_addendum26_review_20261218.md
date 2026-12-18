# Independent review — SENTINEL-Biota (`bioassess`, M5) round-3 code-pin entry **addendum_26** (pre-review)

**Reviewer:** independent reviewer (not M5). **Date:** 2026-12-18. **Verdict: FAIL**, narrowly scoped — see §0.
**Method:** everything below was measured from disk, from `results/registry.jsonl`, or by execution, on this host,
CPU only, 4 threads, `nice 10`. Nothing in the repository was staged, installed, written, re-pinned or modified; the
only file this review creates is this file. Every mutation was applied to a scratch copy under the session scratchpad,
never to the repository tree, and each mutation was **proved to have applied** by sha256 before anything was run.

---

## 0. Verdict and its scope

**FAIL.** The blockers are confined to **§5 (the three counting instruments)** and to **§8's factual statements about
the repository**. Everything a26 actually *pins* — the registrar fix and the F-1 test updates — passed every check I
ran, including mutation testing on both guards, and §§1–4, 6 and 7 are accurate. **a26 with §5 corrected and §8
refreshed would pass.** I am stating that explicitly so the lead can close this cheaply rather than reworking the
entry: no part of the pinned code needs changing.

| Blocking | Where | One line |
|---|---|---|
| **B-1** | `instruments/count_tests.sh` | Refuses **every** file in the repository tree, reporting "collects ZERO tests" for a file that collects 24. The instrument cannot produce a count in the tree it exists to measure. |
| **B-2** | `instruments/count_tests.sh` | `--exclude` is never passed to pytest, and the block that claims to verify it is **dead code** (bash `bad substitution`). Repaired by hand, the check still cannot fail. §5's headline new refusal prints assurance it never obtained — the exact fault §5 says it fixes. |
| **B-3** | a26 §8 | §8's three factual assertions about the repository are all false on disk today (288 pinned files → 297; the a24 pin passes → it fails; `fdev`/`a22` at original mtimes → replaced 2026-12-16 11:19:40). Under row `c45f2cdefd78` item 3(a) a misdescription of the bytes is blocking. Text refresh only. |

Non-blocking concerns: M-1 to M-6, L-1 to L-6 (§6).

---

## 1. What was reviewed, and its hashes

**The entry is not in the repository.** `docs/preregistration/bioassess_round3_addendum_26.md` **does not exist** in
`/home/bcheng/STOCKHOLM/SENTINEL-STOCKHOLM`. It is staged at
`/home/bcheng/STOCKHOLM/sentinel_runs/bioassess/round3/a26_stage/`, consistent with §8 ("Nothing is installed"). The
brief's path is the post-install path. I reviewed the staged bytes.

**Entry, computed by me from disk:**

```
sha256  9ea533c29f8d44069ad0decd9def80a66ee8c86802d47c24f73c79f87b36f8aa
        /home/bcheng/STOCKHOLM/sentinel_runs/bioassess/round3/a26_stage/docs/preregistration/bioassess_round3_addendum_26.md
        16221 bytes, 229 lines, mode 0664, mtime 2026-12-15 17:13:54.151682563 -0500
```

**The seven staged files (sha256 computed by me; `repo` = the byte that is pinned today):**

| staged file | staged sha256 | repo / pinned sha256 |
|---|---|---|
| `docs/preregistration/bioassess_round3_addendum_26.md` | `9ea533c29f8d4406…` | absent |
| `instruments/count_passes.sh` | `1e8aab6c80e1bd3e…` | not pinned (live copy `8548dedafa4ef0cb…`) |
| `instruments/count_planref.sh` | `3900b0bb3643d960…` | not pinned (live copy `b638b33b66e069dbf…`) |
| `instruments/count_tests.sh` | `7ddbb58f9d36b748…` | not pinned (live copy `57494c1eb3d6fbe2…`) |
| `scripts/eval/bioassess_r3_register_codepin.py` | `e7e4a52b19bc6b97…` | `a6ea3ea6c6d92b6e…` |
| `tests/test_bioassess_f_final.py` | `6fe6f7e5a5d8f867…` | `7ac0ea54ec5c6c91…` |
| `tests/test_bioassess_r3_registrar.py` | `fd705375f79f0e35…` | absent (new file) |

Full-length staged hashes: `count_passes` `1e8aab6c80e1bd3e03f51bdce287580e7ee133966ba74c53f6a5792291be8426`;
`count_planref` `3900b0bb3643d9600faa5f3fd8f4fcb86d8d2a4862427dc078ad8f61b797155d`;
`count_tests` `7ddbb58f9d36b7489ee4072c2293955281d7af6a7ab023681d77ac42845804c0`;
registrar `e7e4a52b19bc6b97560cb9931f13816aabcf674e57664027755573d8dd486df9`;
`test_bioassess_f_final.py` `6fe6f7e5a5d8f867cb732c76992ec301a52a272440802d335b96b0350978b820`;
`test_bioassess_r3_registrar.py` `fd705375f79f0e3527f379522928ae834448d953d5ee275b46f99c928d334283`.

**State of the installed pin, re-verified with the repository's own verifier** (`ftrack.assert_codepin`, run twice,
before and after all scratch work):

```
assert_codepin PASSED for row ac39b1f52e14 (docs/preregistration/bioassess_round3_addendum_25.md)
  measured: 297 of 297 pinned files match; 0 mismatched
  entry sha256 on disk = 8d6511128aa35e743476bbbd6033592aa09dce364177ab33d284001d555364e0
  pre_review = True
```

The a25 stamp/pin hash gap (`46953cf900e8a690` vs `8d6511128aa35e74`) is not re-reported: erratum row
`3316986cf313` explains it and I confirmed the pin passes at the full-file hash.

---

## 2. What is right, measured not assumed

### 2.1 F-1 — the three stale tests, and a guard proved to bite twice

`scripts/eval/bioassess_f_final.py` is unchanged on both sides: `c4265208eae492c22475a4bdbc90b0e40d5da10f1dae05edac6e9e422d59eca9`,
mode `0444`. a26's line citations check out on disk: `PRIOR_ART_SENTENCE` at line 87, concatenation at lines 301 and
313.

Measured, same `bioassess_f_final.py` on both sides:

* repository test file (`7ac0ea54…`): **3 failed, 21 passed** — and the three are exactly the three a26 names:
  `test_row1_first_in_class_single_and_ensemble`, `test_signature_sentence_needs_the_switch_beaten`,
  `test_switch_identity_and_the_sota_route`.
* staged test file (`6fe6f7e5…`): **25 passed**.

**Mutation test 1 — the mutation a26 claims (`PRIOR_ART_SENTENCE` prepended inside `claim_suffix()`).** Applied to a
scratch copy only; proved applied: `c4265208eae492c2…` → `548d6938487b126b…`. Result: **1 of 25 failed**, and it was
the new guard `test_f1_prior_art_sentence_is_on_every_positive_label_once_and_on_no_negative_one`. a26's kill claim
is exact.

**Mutation test 2 — the other half, which a26 does not claim** (`PRIOR_ART_SENTENCE` added to the negative label
`"Above, not robust"`). Proved applied: `c4265208eae492c2…` → `272d408239b74603…`. Result: **1 of 25 failed**, the
same guard. So both prohibitions the ruling names are enforced, not just the one a26 exercised.

Scratch copy restored to `c4265208eae492c2…` afterwards and the 25 re-run green. The repository copy was never
touched and is still `0444` at `c4265208eae492c2`.

### 2.2 R-2 — demonstrated end-to-end on a real 297-row entry, through the real code path

I did not rely on a26's test, which reconstructs the old regex as a literal. I ran the **real `cmd_register --dry-run`**
(read-only: it returns before `TrainingRun`/`log_result`) of the pinned base registrar and of the staged base
registrar, through the live chain head `bioassess_r3_register_codepin_25.py`, over two scratch copies of the real
`bioassess_round3_addendum_25.md` that differ **only in the order of two adjacent rows** for
`sentinel/models/bioassess/ftrack.py`, one of which carries the false hash `000…0`:

```
PINNED base a6ea3ea6:
  wrong_first  -> ACCEPTED (returned 0)   "297 files; dry run, nothing written"   <-- a FALSE hash passed both checks
  wrong_last   -> REFUSED (hash)
STAGED base e7e4a52b:
  wrong_first  -> REFUSED: the entry lists a file more than once … ftrack.py (000000000000 then ab5667653e8f)
  wrong_last   -> REFUSED: the entry lists a file more than once … ftrack.py (ab5667653e8f then 000000000000)
```

R-2 is real, it is reachable on the entry that is pinned right now, and the fix closes it in both orders with a
message naming the path and both hashes.

**The fix reaches the whole chain.** I traced all 31 chain registrars: `_02` loads the base and every later one does
`R = _P.R`, so `R` is always the base module. `cmd_register` and `cmd_table` are therefore the base module's
functions for every chain member, and fixing `parse_entry_table` in the base fixes `register` for all of them. (`check`
is the exception — it is absent from their `choices`/dispatch; a26 §7 and §8 step 4 state this.)

### 2.3 R-2's population claims, re-measured over every addendum on disk

| a26 claim | measured |
|---|---|
| 2 files duplicate a path | **2** — `addendum_17b` and `addendum_24`, and no others |
| 17b: 5 paths, 24: 2 paths | **5** and **2**, and the specific paths a26 names are exactly the ones found |
| 11 addenda (01–11) have no `Pinned files` heading | **11**, and they are exactly 01–11 |
| the three-cell rule alone fixes both | **confirmed**: 17b 234→229 rows, 0 dupes; 24 290→288 rows, 0 dupes |
| a24 reads as exactly 288 rows under the new parser | **288** |
| "over all 31 addenda" | **32 on disk today** — see L-1 |

Additionally measured, and **not** claimed by a26: under the new parser **no** addendum (01 through 25) yields a
duplicate, so installing the loud refusal cannot break any already-registered entry. That is worth having in the
record.

### 2.4 R-1 — `check`, and its foot-gun

Measured exactly as a26 states:

* `check` on `addendum_24` **from the base registrar**: `288 rows; this script computes 77 files`, **211**
  discrepancies, exit 1. The figure 211 is exact.
* `check` on `addendum_24` **from the a24 chain**: `288 rows; this script computes 288 files`. (Today it then reports
  2 `CHANGED`, not `transcription OK` — see B-3; that is a25 having been installed since, not a parser fault, and it
  is `check` correctly hashing disk rather than trusting the entry.)

`diff_entry` compares the entry's table against hashes computed from disk — two genuinely different sources, not two
views of the same object.

### 2.5 The things this project keeps getting wrong — checked for specifically

* **A test that asks the source what the program does.** None. Both staged test files were swept
  case-insensitively for `read_text|readlines|open(|.index(|.find(|source|inspect.|getsource|ast.|splitlines`. Two
  hits, both legitimate: `entry.read_text()` reads an *addendum* (data under test), and `text.splitlines()` parses
  the *entry text* (the thing under test). No `inspect.getsource`, no string-index ordering proof, no grep of source
  to prove a call happens. **Clean.**
* **A guard inside its own enumeration.** The registrar is itself in the pinned set
  (`scripts/eval/bioassess_r3_register_codepin.py` is one of the 297), so a change to the verifier breaks the pin
  rather than hiding from it; `ftrack.py`, which holds `assert_codepin`, is likewise pinned. Neither excludes itself
  by a pattern. **Clean** — but see M-3 and M-4 for two files that sit *outside* the enumeration.
* **A hash mistaken for a guarantee about behaviour.** I did not take any pin as evidence of runnability. Every
  behavioural claim above was executed. I note that the registrar fix is the one place where a hash *is* the right
  instrument, and it is used correctly there.
* **An equivalence check whose two sides are the same object.** None found. The a24-table check reads the file; the
  two R-2 orderings are distinct files with a measured one-row difference; the mutation tests compare a measured
  pre-hash against a measured post-hash.
* **Case-sensitive needles.** Every text search in this review was run case-insensitively (`grep -niE`). Where I
  report something as absent I say what I searched for.
* **Counts asserted from a truncated printout.** Every count in this review is from a full enumeration, not a
  `head`/`tail` of one. The two instrument counts I quote are from the instruments' own complete output.
* **TabPFN re-entry.** Swept case-insensitively over all seven staged files for
  `tabpfn|tab_pfn|tab-pfn|prior.?data.?fitted|\bpfn`. **a26 introduces nothing.** The single `tabpfn_v2` token
  (`tests/test_bioassess_f_final.py:28`, in `LISTED`) is **byte-identical to the already-pinned file** at the same
  line, and the registrar's `NOTES` TabPFN text is **unchanged by the diff** (and is dead in the chain: `_14` onwards
  override `R.NOTES` with the "No TabPFN anywhere" note that row `ac39b1f52e14` actually carries). Dependency
  manifests checked: `pyproject.toml` and `requirements-v2.txt` carry only DO-NOT-RE-ADD comments citing row
  `e84863dd805e`; `requirements-tsfm.txt` has nothing. `tests/test_no_tabpfn_repo_wide.py`: **7 passed**, including
  its own positive controls. **No re-entry.**

### 2.6 Claims about other files, re-checked today

* `docs/plans/round3/M5_round3_plan.md` — `25600d56b9a68bd784a6367fa92767d7a3f9b6ca735d67b2bd7adda77671bb90`,
  **1022 lines**, byte-identical in `a25_stage` and the repository. §6's assertion holds today. §6's reasoning for
  writing the rule-10 rider here rather than in the plan is sound and I endorse it.
* a26 §"Why this entry exists separately" claims "**no `| path | sha |` row anywhere in this document**. Verified: 0
  lines of this file match the registrar's row pattern." **Confirmed by measurement**: 0 matches under the old
  pattern and 0 under the new one. The two 64-hex tokens in the file (lines 118 and 167) are in prose. This matters,
  because a26 has no `Pinned files` heading and would therefore be parsed whole.
* The three live instruments in `$RUNS/bioassess/round3/fdev_r3/` are untouched, mtimes 16:20:43–16:21:14 on
  2026-12-15, as §"Why this entry exists separately" says.
* **The replicate lanes have completed** — `loop.log:1650`, `2026-12-17T05:23:29-05:00 seed_repl end: done 408,
  failed 0`. I then ran the staged `count_passes.sh` against the live tree myself:
  `F-A 192 | F-T 192 | F-Z 24`, `TOTAL population 408 | stored 408 | REMAINING 0`,
  `CROSS-CHECK OK: done-marks 408 == stored 408 over the same enumeration`, exit 0. **408 is measured per track by
  this instrument, not projected from F-A** — which independently confirms the a25 stamp's correction and
  contradicts the staged instrument's own header (see M-2).

---

## 3. B-1 (BLOCKING) — `count_tests.sh` refuses every file in the repository tree

**Failure scenario.** Run the instrument the way §5 says to run it, on the tree it measures:

```
$ count_tests.sh /home/bcheng/STOCKHOLM/SENTINEL-STOCKHOLM tests/test_bioassess_f_final.py
=== M5-F test counts | CLOCK 2026-12-18T12:32:29-05:00 | tree /home/bcheng/STOCKHOLM/SENTINEL-STOCKHOLM ===
REFUSING: tests/test_bioassess_f_final.py collects ZERO tests — a typo, a collection error and an empty file are
          indistinguishable from a legitimate 0, so this is refused rather than printed.
EXIT=3
```

Ground truth for that same file, same interpreter, same moment: `tests/test_bioassess_f_final.py: 24`.

**Mechanism, isolated to a single variable.** Lines 63–64 run
`pytest "$f" --collect-only -q … | grep -c '::'`. The repository's `pyproject.toml` line 61 sets
`addopts = "-p no:cacheprovider -q"`, so the effective verbosity is `-qq`, under which `--collect-only` prints
`tests/foo.py: 10` instead of node ids. No line contains `::`, `n` is 0, and the zero-collection refusal fires. I
proved the cause by changing nothing else:

```
ct_tree, WITHOUT pyproject.toml :  tests/test_bioassess_alpha.py  sha256 849fb897e2ccbc8e  tests collected 2
ct_tree, WITH the repo pyproject:  REFUSING: tests/test_bioassess_alpha.py collects ZERO tests
```

**Why it is blocking, not cosmetic.** Backlog rule 11 makes these instruments the project's substitute for recall:
"to be used instead of recall". Instrument 2 cannot be used at all in the repository tree, so every test figure a26
quotes (25, 10, 51) was *not* produced by it. The pre-hardening live copy has the same `grep -c '::'`, which is the
real cause of the a25 review's M-2 symptom ("prints `tests collected 0`"); a26's hardening converted a false **0**
into a universal **refusal**, which is a strictly better failure mode but is not the fix. Note that the refusal is
*correct* where the population really is unreadable — on `a25_stage/tests/test_bioassess_r3_a25.py`, which has a
genuine `ModuleNotFoundError` at collection, it refuses for the right reason. The defect is the false positive, not
the guard.

**Cheap close:** count `^\S+::` node ids with an explicit `-p no:cacheprovider --no-header -q` *and* `-o addopts=`
(or parse the `tests/foo.py: N` form), and assert the two agree.

---

## 4. B-2 (BLOCKING) — the exclusion guard is dead code, and cannot fail even when revived

§5 claims: "an exclusion that a later argument overrides is an exclusion that reports assurance it never obtained …
The script now refuses that combination outright and **verifies every exclusion against the collected node ids**
rather than against the flag it passed." The §5 table lists "an exclusion that did not hold, verified against
collected node ids" as a refusal, and §5 says "**All 11 refusal paths now exit 3, verified by execution**."

**Failure scenario.** Tree with two files, `test_bioassess_alpha.py` (2 tests) and `test_bioassess_beta.py` (3
tests). The author excludes beta and counts alpha:

```
$ count_tests.sh "$PWD" --exclude tests/test_bioassess_beta.py tests/test_bioassess_alpha.py
  tests/test_bioassess_alpha.py  sha256 849fb897e2ccbc8e  tests collected 2
  --- suite (-k bioassess) ---
  5 passed in 0.01s                       <-- beta's 3 tests are still in the total
./count_tests.sh: line 82: ${#EXCL[@]:-0}: bad substitution
  SUITE MEASURED AT 2026-12-18T12:14:56-05:00
EXIT=0
```

Identical to the run with no `--exclude` at all (also `5 passed`). **Three separate faults:**

1. **`--exclude` is never passed to pytest.** `EXCL` is used only for the "both excluded and named explicitly"
   refusal and for the post-hoc check. No `--ignore`, `--deselect` or `-k` term is ever derived from it. The suite
   total therefore always includes the "excluded" file.
2. **Line 82 is a bash syntax error.** `${#EXCL[@]:-0}` is invalid in bash 5.0.17; the whole verification block
   (lines 82–92) **never executes**. So `EXCLUSION VERIFIED` never prints and the refusal at line 88 **can never
   fire** — one of the refusal paths §5 says were "verified by execution" is unreachable. The error goes to stderr
   and the script still exits **0**.
3. **Repaired by hand, the check still cannot fail.** I changed only `${#EXCL[@]:-0}` → `${#EXCL[@]}` in a scratch
   copy and re-ran the same case:

   ```
   5 passed in 0.01s
   EXCLUSION VERIFIED: tests/test_bioassess_beta.py contributes 0 collected tests
   EXIT=0
   ```

   It asserts "contributes 0 collected tests" about a file contributing 3 of the 5 it just printed. The anchor
   `grep -c "^$(basename "$e")::"` is matched against node ids that begin with `tests/`:
   `tests/test_bioassess_beta.py::test_bioassess_b1`. It can never match, so `hits` is always 0 and the guard always
   reports VERIFIED. (In the repository tree it would be doubly empty — `IDS` also greps for `::`, per B-1.)

**This is the fault the section exists to record, reproduced inside the fix.** A printed "EXCLUSION VERIFIED" is
worse than no line at all, because it is believed — §5's own words.

**Cheap close:** derive a `--ignore=` argument from `EXCL` and pass it to both pytest invocations; anchor the
verification on the full relative path (or on `(^|/)basename::`); and assert the suite total changes when an
exclusion is applied.

---

## 5. B-3 (BLOCKING) — §8 misdescribes the repository as it is today

§8 states three things, all measured false on disk now:

| §8 says | measured 2026-12-18 |
|---|---|
| "`assert_codepin` on a24 still passes for all 288 pinned files" | `assert_codepin` on the a24 pin (`c6a2dec2dd001565…`, row `1d3a76707506`) **raises**: `pinned files changed since the code-pin entry: scripts/eval/bioassess_f_fdev.py, tests/test_bioassess_r3_a22.py`. The pin in force is a25's row `ac39b1f52e14`, **297** files. |
| "`bioassess_f_fdev.py` and `test_bioassess_r3_a22.py` remain 0444 at their original mtimes" | both are `0444`, but mtime **2026-12-16 11:19:40** — they were replaced at the a25 install. |
| §2: "`check` reports `transcription OK`, exit 0. The fix does not disturb what is pinned today" | from the a24 chain, `check` now reports `transcription FAULTY: 2 discrepancy/ies` (`CHANGED` on exactly those two files). The parser is right; the sentence is stale. |

Also stale in §"Why this entry exists separately": "`a25_stage` was left frozen — **no file in it has an mtime after
16:45:25**". Measured: `a25_stage/scripts/eval/bioassess_r3_register_codepin_25.py` has mtime **2026-12-15
17:31:09**, i.e. after 16:45:25 and after a26's own mtime of 17:13:54. (That file is not in a25's reviewed set and is
byte-identical to the installed repo copy `c8d7defca294036…`, so the statement was true when written and the work it
describes is sound; the sentence is simply no longer a true statement about disk.)

Every one of these was true at 2026-12-15 17:13:54 and became false through events a26 could not know about. That is
exactly why it is blocking rather than forgivable: row `c45f2cdefd78` item 3(a) made a stale figure blocking because
"a figure written before the thing it counts stopped moving" is the fault, not dishonesty. The remedy is the same as
it was then — refresh the sentences before the stamp, and state each count with its measurement time.

**Attached to the same section: §8's INSTRUCTION TO WHOEVER RUNS THE INSTALL is spent.** Step 1 tells the installer
to stamp a25, stop the lanes at a boundary (`touch … STOP_REPL`), install, re-pin and "restart with
`seed_replicates_25_20261215.sh` … the stop costs only the in-flight passes, about six minutes each at present". a25
is stamped (row `ad83486dbc62`), installed and pinned (row `ac39b1f52e14`, 297 files), and the lanes finished at
2026-12-17T05:23:29 with `done 408, failed 0` and 0 remaining. An installer following step 1 literally would restart
a completed 408/408 run. Steps 2–4 remain correct and step 3's warning about running `check` from the matching chain
is, on my measurement, exactly right and worth keeping verbatim.

---

## 6. Non-blocking concerns

**M-1 (MEDIUM) — the failing-before split in §4 does not add up.** §4 says "**8 fail because the API is new** — 7 on
`no attribute 'parse_entry_table'`, 2 on `no attribute 'cmd_check'` (one test hits both)". Measured on the pinned
registrar, by failure reason and node id: **7** tests fail on `parse_entry_table` (lines 60, 69, 76, 84, 90, 100,
140), **2** on `cmd_check` (lines 165, 190), and these two sets are **disjoint** — no test hits both. The tenth,
`test_r2_the_old_pattern_really_did_absorb_the_header_table`, fails on a substantive assertion
(`AssertionError: the new pattern must not`). So the honest split is **9 on a missing API + 1 on the defect**, not
8 + 1 + 1. The intent behind "one test hits both" is visible —
`test_r2_the_old_parse_accepted_or_refused_the_same_false_hash_by_row_order` does assert the defect *before* it
reaches the new API, and a26 describes that correctly — but it is one test counted in two buckets, not one test with
two failure reasons. §4's own framing ("That count flatters itself and the split is given plainly") makes the
arithmetic load-bearing. **Both headline counts are right:** 10 fail on `a6ea3ea6c6d92b6ee63357fda062f8ca5ced9b2c143e8ad42251ddcfb549f596`,
10 pass on `e7e4a52b19bc6b97…`, measured.

**M-2 (MEDIUM) — the 408 wording is still wrong inside the instrument whose output disproves it.**
`count_passes.sh` line 12 reads "the 408 figure in earlier reports was a projection from F-A, because F-T and F-Z
were never initialised". The a25 stamp corrected this ("408 is measured per track by instrument 1, not projected
from F-A as the lead wrote"), and my own run of the staged instrument prints `F-T: population 192` and
`F-Z: population 24` alongside `TOTAL population 408`. A reader who trusts the header will mistrust the number the
same file prints.

**M-3 (MEDIUM) — the three instruments are outside the pin entirely.** Row `ac39b1f52e14`'s 297 keys contain **no**
match for `count_passes`, `count_tests`, `count_planref` or `instruments` (searched case-insensitively). §8 re-pins
only `tests/test_bioassess_f_final.py` and `scripts/eval/bioassess_r3_register_codepin.py`. So the instruments that
generate the figures quoted into governing documents are the one part of the apparatus for which nothing detects a
change. This is the "guard outside its own enumeration" shape, inverted: not a guard that hides from itself, but a
measuring device that nothing measures.

**M-4 (MEDIUM) — the new test file is not added to the pin.** `tests/test_bioassess_r3_registrar.py` is absent from
row `ac39b1f52e14` and §8 does not say to add it to `R.TESTS`. The a25 registrar set the precedent
(`R.TESTS + ("tests/test_bioassess_r3_a25.py",)`). As written, the 10 tests that prove R-1/R-2 would be installed
unpinned while the code they guard is pinned.

**M-5 (MEDIUM) — `count_passes.sh` reports a crash as a refusal.** Line 40 comments "3, not 1: the caller
distinguishes 'refused' from 'crashed'". Measured with a stub runner that raises `NameError`: the Python block exits
1 and the wrapper at lines 79–80 converts it to `REFUSING: the population measurement above did not complete` and
**exit 3**. A caller branching on 3 = "nothing to count" reads a `NameError` as "nothing to count". The traceback is
still printed, so this is a degraded signal rather than a silent pass — but the stated guarantee is false, and it is
the same family as a pin matching perfectly while the script raises `NameError`.

**M-6 (MEDIUM) — §4's combined "51 passed" is 53, or 43, depending on what it spans; it is neither 51.** §4 says
"Combined with the a25 set on a scratch tree carrying both: **51 passed**." Measured by collection, with the
repository's `addopts` cleared so the node ids are visible:

```
tests/test_bioassess_f_final.py      25   (staged)
tests/test_bioassess_r3_registrar.py 10   (staged, new)
tests/test_bioassess_r3_a22.py       10   (repo, a25's set)
tests/test_bioassess_r3_a25.py        8   (repo, a25's set)
```

and run together on a faithful tree carrying both: **53 passed in 13.28s**, 0 failed. "The a25 set" alone is
10 + 8 = **18** (`18 passed`, measured in the repository), so the staged f_final plus the a25 set is **43**, and all
four files is **53**. 51 reconciles with neither. Since §4 is the section that says "That count flatters itself and
the split is given plainly", its own totals should be the measured ones. This does not affect any verdict above —
every file involved is green — but it is a figure in a governing document that no command printed, which is backlog
rule 11's exact subject.

**L-1 (LOW) — "all 31 addenda" is 32 today.** `docs/preregistration/bioassess_round3_addendum_*.md` globs to **32**
files (01–25 with the a-suffixed variants); the 32nd is `addendum_25`, installed on 2026-12-16. So "11 of the 31" is
"11 of the 32". The 11 and the 01–11 identification are both exactly right.

**L-2 (LOW) — `"Above, not robust"` is at line 315, not 316.** §1 cites 316. Minor, but this project has already had
to rule that a verbatim line citation must not be silently "fixed" (a25 stamp: "'line 70' becomes 74 on install and
must NOT be 'fixed'"), so citations should be measured.

**L-3 (LOW) — "every positive label" collides with the code's own `POSITIVE`.** `bioassess_f_final.py:104` defines
`POSITIVE = ("First-in-class", "First-in-class as ensemble", "SOTA", "Above, not robust")` — four members, used for
the delta/eligibility invariants at lines 321–323 — while §1 and the new guard mean a three-member set and assert
that the fourth carries *no* sentence. The guard enumerates its three labels literally, which is the safe choice and
survives both my mutations; but a future reader "tidying up" by driving the guard from `FF.POSITIVE` would invert it.
Worth one sentence in §1 saying the two senses of "positive" differ, and why the literal enumeration is deliberate.

**L-4 (LOW) — the `live:` line of `count_passes.sh` is garbled whenever a count is zero.** From my own run against the
live tree:

```
  live: 0
0 runner process(es), 0
0 launcher worker(s)
```

Mechanism isolated: `pgrep -fc` prints `0` **and exits 1** when nothing matches, so
`$(pgrep -fc … || echo 0)` evaluates to the two-line string `0\n0`. An entry quoting this carries a mangled figure.
Fix: drop the `|| echo 0` (pgrep already prints 0) or use `|| true`.

**L-5 (LOW) — two refusal paths in `count_passes.sh` are statically unreachable.** `if not SEEDS` (line 44) tests a
literal tuple `(1, 2)`, and `if tot == 0` (line 69) cannot be reached because every per-track factor is already
refused when empty, so `tot >= 6` always. They are harmless belt-and-braces, but they inflate "11 refusal paths" and
cannot have been "verified by execution". For the record I counted the refusal *sites* as 6 (`count_passes`, of which
2 unreachable), 8 (`count_tests`, of which 1 unreachable per B-2) and 4 (`count_planref`) = **18**, against §5's "11"
and the §5 table's 15 bullets. Whatever 11 counts, the arithmetic is not reproducible from the files.

**L-6 (LOW) — the two Python-bearing instruments embed their whole program in `python -I -B -c "…"`.**
`count_passes.sh:32` and `count_planref.sh:24`. This is the inline-code form the owner's section-11 rule forbids and
that the a25 stamp erratum (row `3316986cf313`) records the lead violating three times during that verification.
Beyond the rule, it has a concrete cost here: the Python is not a file, so it cannot be hashed, pinned or diffed
independently — which is M-3 again, one layer down. *Declared limitation on this finding:* I could not locate
"section 11" anywhere under `docs/`; I am reading the rule from the brief and from erratum row `3316986cf313`.

**Observation, not a finding.** The base registrar's `NOTES` still reads "Non-TabPFN comparator development … no
candidate validation number before the TabPFN-2.5 / 3.5 comparators can run". a26 does not change it and the chain
overrides it from `_14` onwards, so no row carries it — row `ac39b1f52e14` carries "No TabPFN anywhere". It is dead
text in a pinned file, not a re-entry, and it is outside a26's scope. Flagging it only so the next entry that touches
the base registrar can delete it in passing.

---

## 7. What a26 leaves open, measured against the a25 stamp

a26 §7 lists three open items: R-1's successor wiring, the 11 heading-less addenda, and F-1 gating the look. All
three are accurately stated. **But a26 predates the a25 stamp by about six minutes** (a26 mtime 2026-12-15 17:13:54;
stamp row `ad83486dbc62` timestamp 2026-12-15T22:20:22Z = 17:20:22 local), so it cannot and does not carry the
concerns that stamp handed forward. Searched case-insensitively, a26 contains **no** occurrence of `M-1`, `M-2`,
`L-1`…`L-7`, `ad83486dbc62`, or "concerns carried". §7 is therefore incomplete as of today, through no fault of its
author. Measured status of those carried items against the staged bytes:

| carried from the a25 stamp | status in a26's staged bytes, measured |
|---|---|
| **M-1** the `-k fdev or r3_a` denominator spans M3 and M2S | **partly addressed**: `count_tests.sh` now names its denominators in the header and defaults `KEXPR=bioassess`, but it prints no per-workstream breakdown. Not mentioned in a26. |
| **M-2** `count_tests.sh` prints `tests collected 0` for a file whose collection ERRORS | **addressed**: a collection error now refuses (exit 3). Verified by planting `import no_such_module_xyz` — refused. But see B-1: the same `grep '::'` now refuses healthy files too. |
| **L-1** `count_passes.sh` cannot distinguish an absent MARK from an empty one | **addressed**: an absent MARK dir refuses (exit 3), verified. An existing-but-empty MARK prints `0 of N` against a measured non-zero population, which is a meaningful figure. |
| **L-1 (second half)** the live line double-counting 6 lanes as 12–13 | **not measurable today** — see §8. A different defect on that same line is at L-4. |
| **L-2 … L-7** | not traced individually; a26 does not mention them. |

Three further things a26 does not list as open and should: **B-2** (the exclusion guard), **M-3** (the instruments
are unpinned) and **M-4** (the new test file is unpinned).

---

## 8. Declared limitations of this review

Stated plainly, because an undeclared limitation is a static judgement wearing a dynamic one's authority.

1. **The a26 registrar does not exist.** §3 says "The a26 registrar does so when it is written at install" and §8
   step 4 repeats it. I could not review `bioassess_r3_register_codepin_26.py`, its `choices`, its dispatch, or its
   `R.TESTS` additions, because no such file is on disk. The successor wiring is **unreviewed, not passed**.
2. **The Pinned files table does not exist.** §8 says it is generated at install. I could not check the transcription
   of a26's own table, which is the very thing R-1 exists to check. Whoever installs must run `check` from the a26
   chain, as §8 step 3 says, and that run is **not** covered by this review.
3. **L-1's live-lane over-count is not measurable now.** The lanes exited at 2026-12-17T05:23:29 and
   `pgrep -fc 'seed_replicates_2[45]_20261215.sh'` returns 0 with no lanes to count, so I could not reproduce or
   refute "6 lanes counted as 12–13". I measured a different, reproducible defect on that line (L-4). The
   `pgrep -f` over-count mechanism remains **unverified either way**.
4. **I did not run the whole repository suite.** I ran the files a26 names
   (`test_bioassess_f_final.py`, `test_bioassess_r3_registrar.py`, and those two alongside
   `test_bioassess_r3_a22.py` / `test_bioassess_r3_a25.py`) plus `test_no_tabpfn_repo_wide.py`. §4's combined "51
   passed" does not reconcile — see M-6.
5. **§5's "exercising them found two bugs"** — I confirmed the second (exit-status propagation) works: a Python-block
   refusal now exits 3 rather than 0, verified with a stub runner. I did not reconstruct the pre-hardening state to
   confirm the first (refusals exiting 1 not 3), since the pre-hardening Python blocks are not in the staged tree.
6. **L-6 rests on a rule I could not locate in the repository.** See L-6.
7. **Scope.** I reviewed addendum_26 and the files staged with it. I did not re-review a25, which is stamped, nor
   re-litigate the a25 stamp/pin hash gap, which erratum row `3316986cf313` settles and which I re-verified passes at
   297 of 297.

---

## 9. Integrity statement

The repository was read-only throughout. Nothing was staged, installed, re-pinned or stamped; no registry row was
written; no pinned file was modified. `ftrack.assert_codepin` on the installed pin
(`8d6511128aa35e743476bbbd6033592aa09dce364177ab33d284001d555364e0`, row `ac39b1f52e14`) returned **297 of 297, 0
mismatched** both before and after all scratch work, and `scripts/eval/bioassess_f_final.py` is still `0444` at
`c4265208eae492c2`. Every mutant lived in a scratch copy under this session's scratchpad and never in the repository
tree; the scratch trees and the scripts that drive them are left in place so the lead can re-run any measurement
above. Free space on `/` was 126 GB against the 65 GB floor at the start and at the end; total scratch use 28 MB;
nothing under a run or data root was deleted. Python was run as `python -B -I` wherever the editable `sentinel`
package allowed it, always from script files; no `python -c` and no stdin heredoc was used to run Python.

One unrelated observation for the lead: during this review the repository's working tree acquired modifications under
`sentinel/models/orbit_v2/`, `sentinel/models/orbit_v3/`, `tests/test_orbit_v2_arm.py` and `configs/orbit_v2/` that
were not present when I started and are not mine — concurrent M2S-Orbit work. None of them is in the Biota pin, and
`assert_codepin` still passes 297 of 297, but a Biota install into this tree would be an install into a tree another
workstream is editing.

**Verdict: FAIL** — B-1, B-2, B-3. The pinned code (registrar + F-1 test updates) is sound and mutation-tested; §§1–4,
6 and 7 are accurate. Correct §5's three instrument faults, refresh §8's four sentences and its install instruction,
and this entry passes.
