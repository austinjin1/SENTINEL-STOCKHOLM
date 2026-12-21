# Independent RE-REVIEW — SENTINEL-Biota (`bioassess`, M5) addendum_26, **B-1 and B-2 only**

**Reviewer:** independent reviewer (not M5), same reviewer as `982aa80b08dfeb0a`. **Date:** 2026-12-21.
**Scope:** B-1 and B-2 of the a26 review (`982aa80b08dfeb0a`), per lead determination `851f1746fcc3`. **B-3 is out of
scope** at the coordinator's instruction (text refresh, not re-reviewed here). Non-blocking items M-1…M-6 and L-4
were **not** re-verified; see §8.
**Method:** everything below was measured from disk or by execution on this host, CPU only, 4 threads, `nice 10`.
No GPU was touched. The repository was read-only: nothing staged, installed, pinned, stamped, and no registry row
written. Mutations were applied to scratch copies and each was proved to have applied by diff and sha256.

---

## 0. Verdict

| Item | Verdict |
|---|---|
| **B-1** — the instrument could not measure its own tree | **CLOSED.** Verified by execution in the repository tree and by reproducing the original defect alongside the fix. |
| **B-2** — the exclusion guard was dead code | **NOT CLOSED.** (a) and (b) are fixed and the guard's negative branch now kills a planted mutant. (c) survives in a narrower form: a non-canonical spelling of `--exclude` prints `EXCLUSION VERIFIED` for a file still in the suite. One line closes it. |
| **M5's doubt 1** — the `pytest_collection_finish` choice | **Right, and breakable in one enumerated way.** Correct against everything pytest itself does and against any plugin acting in `modifyitems`; wrong against a plugin that mutates `session.items` inside `collection_finish`. One such plugin is loaded here. §3. |
| **M5's doubt 2** — is the JUnit cross-check independent? | **Not circular — it can fail, 3 of 3 constructed cases. But narrower than "independent":** blind to collection-level faults, 2 of 2 invisible. §4. |
| **Instrument 4** `check_entry_tables.py` | **Reproduces the lead's count exactly** (376 lines, 8 tables, 35 body rows, 0 absorbed). Escape handling correct on 9 of 10 oracle cases, including the exact row that caused the false positive. One residual with zero instances in any of the 32 addenda. §6. |

**New findings of B-1's own fault class, cheap, and they belong in the same pass:** **N-1** the suite stage does not
apply the collection-error check the per-file stage applies, so an unreadable suite population is printed as a
number and exits 0 (§5.3). **N-2** `PYTEST_ADDOPTS` still reaches pytest, so "the instrument decides the command
line" holds for `pyproject.toml` but not for the environment (§5.2). **N-3** two of the seven instrument files
document the **rejected** hook as the one in use (§3.4).

One assertion closes N-1 and doubt 1 together: **refuse unless the outcome tally sums to `n_collected`.** §7.

---

## 1. The staged set, hashed from disk by me

All eleven files are mode **0664**; none is under `sentinel/core` or `sentinel/eval` (standing note `5571d47cb15e`),
which I confirmed by enumerating the staged paths rather than by reading the claim.

```
ff2e05a138f42b4695c670a131e78ff6a73e019c323af47f2c2f602ba7ce6b48  docs/preregistration/bioassess_round3_addendum_26.md
0073f327bfd82766dc40b72fc1656013cc409636d7ed228049708f8e298f67ef  instruments/check_entry_tables.py
5459efc387ba6a9b128f124d85e7469db59aacbaba54176411b558ab20a827b1  instruments/count_passes.sh
407c4d5d72af0afe4316cd9dea48b1e21612b121c844b1cc82d572729c9fa04c  instruments/count_planref.sh
c7c7f41c2946d5e3c8e2059dcb9a1821f9760d68028a7f20761b0291961a1e2f  instruments/count_tests.sh
1104453b159813e1d3f0a5e0055894ef4fd380bd7bf2a3836259e07158f45e41  instruments/m5_count_plugin.py
7031ce684f928e07fc2aa671560cd5a49b3790ca9d1378be2ac58921586c4a83  instruments/m5_count_read.py
c608468d489ef4a285a33536d080b5b2fe52acda367b81e55d5f81a1b2458207  instruments/verify_count_tests.py
e7e4a52b19bc6b97560cb9931f13816aabcf674e57664027755573d8dd486df9  scripts/eval/bioassess_r3_register_codepin.py
6fe6f7e5a5d8f867cb732c76992ec301a52a272440802d335b96b0350978b820  tests/test_bioassess_f_final.py
fd705375f79f0e3527f379522928ae834448d953d5ee275b46f99c928d334283  tests/test_bioassess_r3_registrar.py
```

The entry matches the coordinator's `ff2e05a138f42b46`; it is 28851 bytes and **372 lines** (`wc -l`, and instrument
4 agrees). The three unchanged files are **byte-identical** to the ones in review `982aa80b08dfeb0a`
(`e7e4a52b…`, `6fe6f7e5…`, `fd705375…`), so nothing already reviewed moved under this re-review.

Repository state, with its own verifier, before and after all my work:
`assert_codepin` on `8d6511128aa35e743476bbbd6033592aa09dce364177ab33d284001d555364e0` → row `ac39b1f52e14`,
**297 of 297 pinned files match, 0 mismatched**, `pre_review = True`.

---

## 2. B-1 — CLOSED

### 2.1 The instrument now produces a count in the tree it could not measure

Its own output, repository tree, unedited:

```
=== M5-F test counts | CLOCK 2026-12-21T10:18:09-05:00 | tree /home/bcheng/STOCKHOLM/SENTINEL-STOCKHOLM ===
  tests/test_bioassess_f_final.py  sha256 7ac0ea54ec5c6c91  tests collected 24
  tests/test_bioassess_r3_a25.py  sha256 9be9f01d655f9d71  tests collected 8
  --- suite (-k bioassess) ---
  collected 425 | outcomes failed=3, passed=412, skipped=10 | exitstatus 1
  SUITE MEASURED AT 2026-12-21T10:24:19-05:00
EXIT=0
```

Internally consistent: 3 + 412 + 10 = **425** = `collected`. Every figure a26 §5a quotes is reproduced exactly.

### 2.2 The regression that mattered: it no longer refuses something real

The old refusal fired on **every** file, so counting something is not the test — not refusing a healthy file is. In
a scratch tree that **carries the repository's own `pyproject.toml`** (so the B-1 condition is present —
`addopts = "-p no:cacheprovider -q"` at line 61, confirmed in that tree), three cases, three distinct outcomes:

| input | result |
|---|---|
| `tests/test_bioassess_f_final.py` (24 tests) | `tests collected 24`, **exit 0** — not refused |
| `tests/test_bioassess_empty.py` (`x = 1`) | `REFUSING: … collects ZERO tests`, **exit 3** |
| `tests/test_bioassess_broken.py` (`import no_such_module_zzz`) | `REFUSING: collection of … ERRORED (1); an unreadable population is not a population of 0`, **exit 3**, naming the file |

A collection error and an empty file are now **different refusals with different text**, which is B-1's sibling
fault fixed. Both exit 3; the measurement-crash paths exit 4, which is the M-5 disposition and is consistent with
the script's header.

### 2.3 The fix is structural, and the original defect reproduces alongside it

Using `verify_count_tests.py`'s **own** functions (so the artefact under review is the one exercised):

```
file                                   junit   plugin  broken  verdict
tests/test_bioassess_f_final.py           24       24       0  agree; broken form yields 0 for 24
      broken-form first line: 'tests/test_bioassess_f_final.py: 24'
tests/test_bioassess_r3_a25.py             8        8       0  agree; broken form yields 0 for 8
      broken-form first line: 'tests/test_bioassess_r3_a25.py: 8'
```

All three B-1 rows of a26 §5a's cross-check table reproduce, including the quoted first line verbatim. The defect
is demonstrated by execution rather than asserted, which is the standard the project set.

### 2.4 The cheap refusal paths, exercised

| path | exit |
|---|---|
| bad tree | 3 |
| no test file named | 3 |
| `--exclude` with no argument | 3 |
| excluded **and** named explicitly | 3 |
| named file does not exist | 3 |
| normal run, no `--exclude` | 0, and **no `bad substitution` on stderr** — fault (a) is gone |

---

## 3. M5's doubt 1 — the `pytest_collection_finish` choice

M5's framing: "a hook-ordering assumption is right until a plugin changes it." Tested, not assumed. I ran one pytest
session per case carrying **both** M5's real plugin and a reviewer probe that records the item count at six hook
positions, and compared against what actually executed.

### 3.1 M5's own history is confirmed, and the diagnosis is right

```
case                                  m5  mi_1st  mi_pln  mi_lst  cf_1st  cf_lst     ran    tsc
plain                                 12      12      12      12      12      12      12     12
-k selection                           4      12      12       4       4       4       4      4
-k excluding                           6      12      12       6       6       6       6      6
--ignore one file                      8       8       8       8       8       8       8      8
--deselect one id                     11      12      12      11      11      11      11     11
-m marker                              1      12      12       1       1       1       1      1
-k AND --ignore                        7       7       7       7       7       7       7      7
hostile: reorder in mi                12      12      12      12      12      12      12     12
hostile: deselect in mi last          10      12      12      10      10      10      10     10
hostile: GROW in mi                   13      12      12      13      13      13      13     13
hostile: deselect in CF last          12      12      12      12      12      10      10     10   <-- DISAGREE
-k + hostile deselect in mi            2      12      12       2       2       2       2      2
```

`mi_tryfirst` and `mi_plain` see **12** where 4, 6, 1 and 11 actually run. That is the 4470-vs-425 bug reproduced on
a controlled population: the hook M5 first used does capture the pre-deselection set, exactly as a26 §5a says.

### 3.2 The chosen hook is right against everything pytest does, and against plugins acting in `modifyitems`

In **11 of 12** cases `m5.n_collected` equals the number of tests that ran — including `-k`, `-m`, `--deselect`,
`--ignore`, combinations, a plugin that **reorders** items, a plugin that **deselects** in `modifyitems(trylast)`,
and a plugin that **grows** the item list in `modifyitems`. `session.testscollected` agrees in all of those too.
Note that `mi_trylast` would also have been correct in every one of those cases — but only by accident of where
pytest's own deselection sits, which is the fragility M5 named; `collection_finish` is the position that does not
depend on it.

### 3.3 The one way it breaks, enumerated as the stamped caution requires

**A plugin that mutates `session.items` inside `pytest_collection_finish` at a position later than M5's.** Measured
with a plugin shaped exactly like a normal third-party one (module-level, unprioritised, loaded with `-p`, which is
how `anyio`'s is loaded):

```
no hostile plugin            m5_n_collected=12   ran=12   testscollected=12    AGREE
hostile deletes 2 items      m5_n_collected=12   ran=10   testscollected=10    DISAGREE
hostile adds 1 item          m5_n_collected=12   ran=13   testscollected=13    DISAGREE
```

So M5's recorder runs **before** an ordinary third-party `collection_finish`, and such a plugin's mutation is
invisible to it — in both directions.

**What this exposure admits, enumerated, and whether each admitted event is the one my conclusion claims:**

* Installed and **loaded** plugins here are `anyio-4.15.1`, `platformdirs-4.13.5`, `zarr-3.1.6` (from pytest's own
  header, not from a package list). Of these, **`anyio` implements `pytest_collection_finish` and does mutate
  `session.items`** — it replaces each `@pytest.mark.anyio` async test that lacks an `anyio_backend` fixture with
  one item per available backend. So the hazard is a real, loaded plugin, not a hypothetical.
* **It cannot change a count in this environment**, for two independently measured reasons: the available backends
  are `asyncio` only (`trio` absent, `curio` absent), so the expansion is one-for-one; and the repository carries
  **no** `pytest.mark.anyio` or `anyio_backend` anywhere under `tests/` (searched case-insensitively).
* `sqlalchemy` and `torch` also ship `pytest_collection_finish` implementations in site-packages but are **not
  loaded**, so they admit nothing today.

**Conclusion, stated as M5 asked:** the hook choice is correct, and correct for the stated reason. It is breakable in
exactly one enumerated way, that way is live in the plugin set, and it is inert here for two measured reasons rather
than by luck of configuration. It should not be left resting on that — §7 gives the one-line assertion that removes
the dependence entirely.

### 3.4 N-3 — two of the seven files document the rejected hook as the one in use

* `m5_count_plugin.py:12` — "this plugin records what pytest itself collected and ran, through
  **`pytest_collection_modifyitems`** and `pytest_runtest_logreport`" — while the code at line 45 uses
  `pytest_collection_finish` and the comment at line 39 explains at length why **not** `modifyitems`. The file
  contradicts itself.
* `verify_count_tests.py:9` — "a different code path from the **`pytest_collection_modifyitems`** /
  `pytest_runtest_logreport` hooks **the instrument uses**" — names a hook the instrument does not use.

a26 itself is correct (lines 206, 224, 226). But the re-review's first question is the hook choice, and a reader
auditing it from these two docstrings would audit the wrong hook and conclude the bug is still present. In a file
whose thesis is that prose is not a measurement surface, the prose should not name the rejected mechanism.

---

## 4. M5's doubt 2 — is the JUnit cross-check independent, or one measurement twice?

M5's own statement of it: "JUnit XML is emitted by the same pytest session that the plugin instruments, so a shared
collection would make the agreement circular." The premise is not quite right, and that matters: in
`verify_count_tests.py` the two sides are **two separate `subprocess.run` invocations** — `junit_cases()` runs the
tests with `--junitxml` and no `--collect-only`, `plugin_count()` runs `--collect-only` with the plugin. So they are
two sessions, and they measure two different quantities: **what executed** against **what was collected**.

### 4.1 Can they disagree? Yes — 3 of 3 constructed cases

```
case                                     junit  plugin    cerr  reading
baseline, 3 healthy tests                    3       3       0  AGREE  (truth 3)
hostile shrink in collection_finish          1       3       0  DISAGREE  (truth 1 runs)
hostile grow in collection_finish            4       3       0  DISAGREE  (truth 4 run)
volatile collection (ND 5 vs 3)              5       3       0  DISAGREE  (truth: differs by session)
collection ERROR                             1       0       1  DISAGREE  (truth unreadable)
```

So it is **not** a cross-check that cannot fail. It catches the §3.3 hook exposure, it catches any divergence between
collection and execution, and on a collection error the two sides disagree *informatively* — JUnit emits one
`<testcase>` carrying the error while the plugin reports 0 collected and 1 `collect_error`.

### 4.2 What it cannot see — the same family, one level up, which is exactly M5's worry in the right place

```
conftest collect_ignore drops a file         3       3       0  AGREE  (truth: 6 tests exist, 3 collected)
conftest deletes items in modifyitems        1       1       0  AGREE  (truth: 3 tests exist, 1 collected)
```

**2 of 2 collection-level faults were invisible.** Both sides inherit pytest's collection, so a fault *in collection*
moves both renderings identically and the cross-check reports AGREE on a wrong number.

**Plainly, as the coordinator asked:** the cross-check is independent with respect to **rendering** — which is
precisely what B-1 was, a count parsed from prose that a config file reshaped — and with respect to
**collection-versus-execution divergence**. It is **not** independent with respect to collection itself. It is
therefore a real second measurement, not a second rendering, but it does not establish that the collected population
is the true population.

**Bounding it:** there is **no `conftest.py` anywhere** in the repository outside `.git` and `legacy` (searched by
name), so the blind spot has zero instances in this tree today. That is a fact about the tree, not a property of the
check, and it will stop being true the day someone adds one.

---

## 5. B-2 — NOT CLOSED

### 5.1 What is fixed, measured

**(a) is fixed.** No `bad substitution` on any run; `${#EXCL[@]}` with a pre-declared array behaves under `set -u`.

**(b) is fixed — `--ignore` reaches pytest.** The instrument's own output, repository tree:

```
baseline  : collected 425 | outcomes failed=3, passed=412, skipped=10 | exitstatus 1
--exclude tests/test_bioassess_f_final.py:
            collected 401 | outcomes passed=391, skipped=10 | exitstatus 0
            EXCLUSION VERIFIED: tests/test_bioassess_f_final.py contributes 0 of 401 collected tests
            EXIT=0
```

The arithmetic closes from **both** directions, as a26 claims, and from a third I add:

* 425 − 401 = **24** = the victim's own measured count;
* 412 − 391 = 21 passes removed, **plus** the 3 failures removed = **24**;
* `skipped` is 10 in both runs, so the victim contributed no skips — the 24 is entirely passes-and-failures;
* `exitstatus` falls **1 → 0**, which independently confirms a26's claim that all 3 failures in the suite are the
  F-1 tests inside the victim file: excluding that file leaves no failing bioassess test.

Both runs are internally consistent: 391 + 10 = 401, and 3 + 412 + 10 = 425.

**The guard's negative branch now bites — established by mutation, since there is no prior output to compare
against.** I planted the defect the guard exists to catch in a scratch copy: the suite invocation's
`"${IGN[@]+"${IGN[@]}"}"` removed, canonical spelling intact. Mutation proved applied by diff (one line, 6863 → 6839
bytes, `c7c7f41c2946d5e3…` → `5cf58a02a82ffeef…`; the working copy is byte-identical to the staged original).
Result:

```
  collected 12 | outcomes passed=12 | exitstatus 0
REFUSING: exclusion of 'tests/test_bioassess_beta.py' did NOT hold — 4 of its tests are in the collected set
EXIT=3
```

The guard fires, names the file and the count. **(c)'s anchor is fixed for the canonical spelling.** I also probed
the comparison directly: `prefix:<path>` is **exact string equality** on the node id's file part, 9 spellings
checked, every result as expected.

### 5.2 N-2 — "the instrument decides the command line" holds for the file, not the environment

`--override-ini=addopts=` clears `pyproject.toml`'s `addopts`. It does **not** clear `PYTEST_ADDOPTS`:

```
clean env                                  : tests collected 3 ; collected 12 ; EXIT=0
PYTEST_ADDOPTS="-k zzz_matches_nothing"    : REFUSING: … collects ZERO tests ; EXIT=3
```

So a26 §5a's "every invocation passes `--override-ini=addopts=` so the instrument and not `pyproject.toml` decides
the command line" is true as written about `pyproject.toml` and broader than what holds. **It fails safe** — it
refuses rather than printing a false number, which is the right direction and is why this is N-2 and not a reopening
of B-1. Fix: `env -u PYTEST_ADDOPTS` in `run_pytest`, or `-p no:cacheprovider` plus an explicit
`PYTEST_ADDOPTS=` in the same assignment list the function already uses.

### 5.3 N-1 — the suite stage does not apply the check the per-file stage applies *(B-1's own fault class)*

The per-file loop refuses on `collect_errors_n != 0`. The suite stage checks only that the JSON is non-empty. Both
`collect_errors` reads in the script are against `$WORK/c.json`; **neither is against `$WORK/s.json`**.

Isolated reproduction — a healthy named file, a sibling in `tests/` that fails to import:

```
  tests/test_bioassess_good.py  sha256 ce23309919a1f00f  tests collected 2
  --- suite (-k bioassess) ---
  collected 2 | outcomes none | exitstatus 2
  SUITE MEASURED AT 2026-12-21T10:26:47-05:00
EXIT=0
```

and the same suite JSON, read field by field:

```
  n_collected        2
  outcomes           none
  exitstatus         2
  collect_errors_n   1
  collect_errors     tests/test_bioassess_bad.py
```

**Concrete failure scenario.** One `tests/` file in the repository fails to import — a renamed module, a dependency
removed, a syntax error on a branch. `count_tests.sh` prints a suite line `collected N | outcomes none | exitstatus
2`, prints `SUITE MEASURED AT`, and exits **0**. An entry quoting that line records a suite total for a population
that was never read. The data needed to refuse is already in the JSON and the script does not read it. This is
B-1's fault — "an unreadable population reported as a number" — at the suite stage instead of the per-file stage,
and it is also the fault the instrument's own header names. It is not firing in the repository today (the live run
shows `exitstatus 1`, ordinary test failures, with `collect_errors` absent), so this is one broken import away
rather than present.

### 5.4 The blocking residual — (c) survives for non-canonical spellings

The verification compares the path **as given** against node ids. The script validates the *named files* with
`[ -f "$f" ]` but applies **no validation at all to `--exclude` paths**. That asymmetry is the defect. Three
spellings, same tree, same victim:

| `--exclude` spelling | suite `collected` | guard printed | correct? |
|---|---|---|---|
| `tests/test_bioassess_beta.py` | **8** (of 12) | `EXCLUSION VERIFIED … contributes 0 of 8` | yes |
| `./tests/test_bioassess_beta.py` | **8** | `EXCLUSION VERIFIED … contributes 0 of 8` | yes, by accident — pytest honoured the spelling, so the exclusion genuinely held |
| `test_bioassess_beta.py` (bare basename) | **12** — the full population | `EXCLUSION VERIFIED: test_bioassess_beta.py contributes 0 of 12 collected tests`, **EXIT 0** | **no** |

**Concrete failure scenario.** The author types the exclusion as a bare filename. `--ignore=test_bioassess_beta.py`
does not resolve to `tests/test_bioassess_beta.py`, so the file stays in the suite and contributes 4 of the 12
counted. `prefix:test_bioassess_beta.py` also matches nothing, because node ids begin `tests/`. The guard prints
`EXCLUSION VERIFIED … contributes 0 of 12` and exits 0, and the entry records a suite total that includes the file
it says was excluded.

This is narrower than the original B-2 — the old guard could never fire for **any** input, the repaired one fires
correctly for the documented spelling — but the spelling that fails open is the **bare basename**, which is both the
most natural thing a human types and the exact anchor B-2(c) was about. A guard whose correctness is contingent on
the caller's spelling, and which is silent when that contingency fails, is "assurance it never obtained" in the
sense §5b adopts. **B-2 cannot be closed as stated.**

**One line closes it,** and it is the line the script already applies to its other argument:

```bash
for e in "${EXCL[@]}"; do
  [ -f "$e" ] || { echo "REFUSING: exclusion '$e' is not a file in this tree as spelled; node ids are compared" >&2
                   echo "          as given, so a spelling pytest resolves differently would verify vacuously" >&2
                   exit 3; }
done
```

Measured against the three spellings above: it refuses the bare basename, and passes `tests/…` and `./tests/…`
(both are files relative to the tree root). It does not require a second suite run.

---

## 6. Instrument 4 — `check_entry_tables.py`

### 6.1 It reproduces the lead's independent count exactly

I reconstructed the pre-append a25 bytes myself rather than trusting the figure: `head -c 27559` of the current
entry hashes to **`46953cf900e8a69076aeb29b4284583d754cab849d5083bc1a9b2a1a78e6bb18`**, which is the stamped
`46953cf900e8a690`, and is **376 lines**. The instrument on those bytes:

```
  lines 376 | tables 8 | body rows 35 (denominator: body rows of all detected tables, delimiter lines excluded)
    table at line    8: header 3 cells,  3 body rows
    table at line  111: header 3 cells, 11 body rows
    table at line  182: header 2 cells,  6 body rows
    table at line  217: header 2 cells,  2 body rows
    table at line  226: header 2 cells,  2 body rows
    table at line  293: header 4 cells,  4 body rows
    table at line  320: header 4 cells,  4 body rows
    table at line  356: header 3 cells,  3 body rows
    width: every body row matches its own header
  registrar would absorb 0 line(s) with the FIXED pattern (was 0 with the pre-R-2 pattern)
```

**376 / 8 / 35 / 0**, matching the coordinator's count exactly, and the per-table breakdown sums to 35 so the total
is checkable rather than asserted.

On a26 itself: 372 lines, 7 tables, 26 body rows, 0 width mismatches, **0 absorbed under both patterns** — which
independently confirms a26's own claim at lines 13–14 that no `| path | sha |` row appears anywhere in it.

### 6.2 The guard can fire — positive control

"width: every body row matches its own header" would be worthless if it could not fail. Planted document with a
3-cell row and a 4-cell row under a 2-cell header, plus one real pinned-file row:

```
    WIDTH MISMATCH line 8: 3 cells against header 2 (table at line 5)
    WIDTH MISMATCH line 9: 4 cells against header 2 (table at line 5)
  registrar would absorb 1 line(s) with the FIXED pattern (was 1 with the pre-R-2 pattern)
    at lines: [7]
ENTRY TABLE CHECK FAILED   (exit 1)
```

### 6.3 The escape handling, probed specifically, against an independent oracle

I wrote a GFM oracle from the rule — a `|` is a separator iff preceded by an **even** run of backslashes — rather
than from the instrument, so the two can disagree:

| row | instrument | oracle | |
|---|---|---|---|
| `\| plain a \| b \|` | 2 | 2 | agree |
| `\| esc \\\| pipe \| b \|` | 2 | 2 | agree |
| `\| esc \\\|\\\| double \| b \|` | 2 | 2 | agree |
| `\| raw \|\| double \| b \|` | 4 | 4 | agree — a genuine width fault is still caught |
| `\| trailing esc \\\| \| b \|` | 2 | 2 | agree |
| `\| three \| cells \| here \|` | 3 | 3 | agree |
| `\| backslash \\\\\| b \|` | **1** | **2** | **DISAGREE** |
| `` \| code `a \|\| b` \| c \| `` | 4 | 4 | agree — matches GFM, which splits inside code spans in tables |
| `\| pgrep -fc x \\\|\\\| echo 0 \| note \|` | 2 | 2 | **agree — the exact row that caused the false positive** |
| `\| a \| b \\\|` | 2 | 2 | agree |

**9 of 10 agree.** The fix is verified against the real trigger, and the detector has not been blunted into never
firing: a raw `||` is still 4 cells.

**The one residual** is an escaped *backslash* immediately before a live separator (`\\|`): the lookbehind sees the
backslash and declines to split, so the instrument under-counts, which would raise a **false WIDTH MISMATCH** — the
same direction as the bug it was fixing. **Reach: zero.** No occurrence of `\\|` exists in any of the 32
`bioassess_round3_addendum_*.md`, nor in a26. Worth a one-line note in the docstring rather than a code change,
since the correct fix (count the backslash run, as the oracle does) is more machinery than the risk justifies.

---

## 7. The single assertion that closes N-1 and doubt 1 together

a26 §5a already performs the right check **by eye**: "the suite now reports `collected 425` against outcomes
`failed=3, passed=412, skipped=10`, which sum to 425." Make the instrument do it:

> At the **suite** stage, refuse (exit 3) unless `collect_errors_n == 0` **and** the outcome tally sums to
> `n_collected`.

What it closes, measured:

* **N-1**: the suite-error case reports `collected 2 | outcomes none`, sum 0 ≠ 2 → refuses instead of exiting 0.
* **Doubt 1**: the `collection_finish` hostile cases report 12 against 10 and 12 against 13 → refuses. The
  hook-ordering exposure of §3.3 stops mattering, because the instrument detects it rather than depending on it.
* **The original 4470-vs-425 bug** would have refused on its first run instead of needing a human to notice that
  4470 is implausible — which is M5's own argument for cross-checking against something other than itself.

I verified the invariant is sound before recommending it: a tree with a pass, a failure, a skip, a setup error and a
teardown error gives `n_collected 5` and `outcomes error:setup=1, error:teardown=1, failed=1, passed=1, skipped=1`
— each test tallied exactly once, sum 5. The check belongs only to the run stage; under `--collect-only` the tally
is empty by design.

---

## 8. Declared limitations

1. **Out of scope and not re-verified:** B-3, and the non-blocking dispositions M-1, M-2, M-5, M-6 and L-4 in a26
   §7's table. I did not re-run `count_passes.sh` or `count_planref.sh`, so the M-5 claim ("refusal 3, crash 4,
   verified by execution") is **unchecked by me in this round**. I did count their exit sites statically: §9.
2. **`verify_count_tests.py` was not run end to end.** I exercised its B-1 functions directly (§2.3), which covers
   three of the five rows of a26's cross-check table, and reproduced the B-2 row from `count_tests.sh` itself
   (§5.1). I did not run its `main()`, which would add two further full-suite runs; Sonde had CPU work in prep and
   each suite run costs about six minutes. Its B-2(c) section I therefore did not execute — but I probed the same
   question more directly in §5.4 and found the residual there, so this limitation does not hide a finding.
3. **A latent over-match I did not see fire.** `verify_count_tests.py:116` computes the victim's contribution as
   `sum(1 for i in base_ids if stem in i)` — a **substring** test on the basename stem. In the repository
   `test_bioassess_f` is a substring of **13** file stems, `test_hydromet` of 41, `test_orbit` of 40. For the victim
   actually used, `test_bioassess_f_final`, the stem matches exactly **1** file, so the reported arithmetic is
   sound. But the instrument is one argument away from counting another file's tests as the victim's, and that is
   the stamped caution `ff1e7a106609` in its "wider than its claim" direction. I did not construct the failing case
   because it would require a second full-suite run; the containment analysis is static and I flag it as such.
4. **The `collection_finish` ordering is established for the plugin shapes I built,** not for every shape. I tested
   module-level unprioritised (the anyio shape), and `trylast`. I did not test `hookwrapper`, `tryfirst`, or a
   plugin registered during `pytest_collection`. A `tryfirst` implementation would run before M5's and be visible to
   it; a hookwrapper could in principle do either. §7's assertion makes the question moot, which is why I did not
   pursue it further.
5. **Corrupt-but-non-empty JSON is not converted to a refusal.** `m5_count_read.py` exits 2 with empty stdout; the
   script's `[ "$errs" -ne 0 ]` then emits `integer expression expected`, the branch is **not** taken, and the
   script proceeds — printing a blank count rather than refusing. Measured. **Reachability is low**: the plugin
   writes via `tmp` + `os.replace` (verified in the source), so a torn write should not occur, and the empty case is
   caught by `[ -s … ]`. I report it with its reachability rather than as a defect.
6. **My own watcher, audited as the caution requires.** I waited on the B-2 suite with
   `grep -qE 'EXCLUSION VERIFIED|REFUSING|MEASUREMENT CRASHED'`. Enumerating what that admits: `EXCLUSION VERIFIED`
   (guard passed), `REFUSING` (always immediately followed by `exit 3` in this script), `MEASUREMENT CRASHED`
   (exit 4) — every admitted event is terminal, and each is an event my conclusion would describe. What it does
   **not** admit is the script dying without printing any of the three; that direction was covered by a second,
   independent channel, the background task's own completion notification, which is how I learned the run had
   finished. I state this because a watcher that can only confirm the happy path is the failure the caution names.
7. **I twice made the measurement error this entry is about, and caught both.** I read `sed`'s exit status instead
   of the instrument's by piping the instrument into `sed` — §5b's own recorded fault — and re-measured without the
   pipe. And a `grep` I used to confirm a mutation had applied silently matched nothing because `$WORK` expanded in
   my own command line; I diffed the files rather than trusting the grep, and the mutation had in fact applied. Both
   are recorded because a reviewer's instrument is not exempt.
8. **Unchanged from the first review and still open:** the a26 registrar and the Pinned-files table do not exist,
   being generated at install, so R-1's successor wiring remains **UNREVIEWED**. a26 §7 now says so itself.

---

## 9. Two stale statements in a26 §5, for the same pass

Not blocking, but they are in a numbered table in a governing document and they **understate** the work:

* **§5 line 157: "All 11 refusal paths now exit 3, verified by execution."** Measured across the seven instrument
  files: **17** sites exit 3 and **5** exit 4 (`count_tests.sh` 9 + 2, `count_passes.sh` 4 + 1, `count_planref.sh`
  4 + 1, `m5_count_read.py` 0 + 1 in comment). The sentence predates the rewrite, and the exit-4 paths are the M-5
  fix a26 §7 claims as done — so the sentence now contradicts the disposition table two sections later.
* **§5's refusal table, `count_tests.sh` row,** still lists "no pass/fail summary" — a refusal that no longer exists,
  it having been the prose-grep check B-1 removed — and **omits** the new "a file whose COLLECTION ERRORS" refusal,
  which is one of the things §5a correctly claims to have fixed and which I verified fires. The script's own header
  at lines 29–36 is accurate; the §5 table is the stale copy.

---

## 10. Integrity statement

The repository was read-only throughout: nothing staged, installed, re-pinned or stamped, no registry row written,
no pinned file modified. `assert_codepin` on `8d6511128aa35e74…` returned **297 of 297, 0 mismatched** both before
and after all work. `git status` shows only the pre-existing `TRAINING_LOG.md`, `results/.dev_v5m_build.lock` and
`uni_keys.pkl`, plus this review file. No GPU was used and none was touched; `nvidia-smi` showed all ten cards at
5 MiB and 0% at the start, and GPU 2 was never addressed. Every mutant lived in a scratch copy under this session's
scratchpad — the one mutated instrument copy is byte-identical to the staged original except for the single line
named in §5.1, and the staged `count_tests.sh` is still `c7c7f41c2946d5e3c8e2059dcb9a1821f9760d68028a7f20761b0291961a1e2f`.
Free space on `/` was **125 GB** against the 65 GB floor at the start and at the end; nothing under a run or data
root was deleted. Python was run as `python -B -I` from script files wherever the editable `sentinel` package
allowed it; no `python -c` was used, and the only heredocs written were `cat > file` fixtures, never a program's
stdin.

**Verdict: B-1 CLOSED. B-2 NOT CLOSED** — one residual (§5.4), one line to fix. Doubt 1 answered: the hook is right,
breakable in one enumerated way that is live in the plugin set and inert here for two measured reasons. Doubt 2
answered: the cross-check can fail and is therefore not circular, but it is blind to collection itself and should be
described that way rather than as "independent". Instrument 4 reproduces the lead's count exactly and its escape
handling is correct where it matters. Fix §5.4, add §7's assertion, and close §9's two stale sentences, and B-1 and
B-2 can both be closed.
