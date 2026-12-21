# Independent DELTA CHECK — SENTINEL-Biota (`bioassess`, M5) addendum_26: tally invariant, N-1, exclusion validation

**Reviewer:** independent reviewer (not M5), same reviewer as `982aa80b08dfeb0a` and `0450a25023997a5a`.
**Date:** 2026-12-21. **Scope, as instructed:** items 1 and 2 only, plus N-1 and the reconciliation of the
refusal-path count. **The hook space and the independence question were NOT revisited** — the coordinator ruled that
re-work and I agree; §3 of `0450a25023997a5a` stands unchanged and nothing measured here disturbs it.
**Method:** measured from disk or by execution, CPU only, 4 threads, `nice 10`. No GPU addressed; GPU 2 never
touched. Repository read-only: nothing staged, installed, pinned, stamped, no registry row written.

---

## 0. Verdict

| Item | Verdict |
|---|---|
| **1. The tally invariant** | **CLOSED, and the classifier is sound.** All three of M5's verifications reproduce exactly. Each of the five report shapes is counted **exactly once** — verified per shape in isolation *and* in combination, which excludes compensating errors — and the one shape that emits two non-passing reports for a single node id is still counted once. |
| **N-1 (suite-stage collection errors)** | **CLOSED.** The case that previously printed `collected 4 \| outcomes none \| exitstatus 2` and exited 0 now refuses at exit 3 naming the broken file. The per-file stage still gives a collection error and a zero-collect **two different refusals with two different messages**. |
| **2. `--exclude` existence validation** | **Substantially closed; one narrower residual.** The over-refusal direction holds for files: canonical, `./`-prefixed, absolute and symlinked spellings are all accepted and all actually exclude. The silent-no-op spellings are refused. **Residual:** for `./`-prefixed and absolute spellings the *verification* remains unfalsifiable — proved by mutation. A **directory** exclusion, which pytest accepts, is now refused with the message "does not exist". |
| **Count reconciliation** | **Reconciled.** M5's first two rules match my measurement exactly once I remove one artefact of my own rule. The third row is where the real gap is, and it is M5's to re-measure: I enumerate **7** `refuse()` call sites with line numbers against M5's "10". |

**My 17/5 was wrong, and wrong in the way this entry is about.** §4 states the rule behind it, traces it to today's
figures, and names the fault. M5 asked for the rule so the difference could be located; the rule is that it was a
`grep` over lines containing the string, prose included — a count read off a rendering.

---

## 1. The staged delta, hashed from disk by me

Five changed, six unchanged, all mode **0664**. Every hash matches the prefix the coordinator relayed.

```
c4cfb61d213565a8d5e106bb0f5abdd95017b8c101b0c556773c9f882e873d4d  docs/preregistration/bioassess_round3_addendum_26.md   CHANGED
f75bbe257ac99f6a8ba66449fbfb3aa9942ded3d5d47ee832479c3f52abeaf13  instruments/count_tests.sh                             CHANGED
b26db1ff10f63c9227fb0506c0cb9a239453fc140688ff4340cf1dc857892de4  instruments/m5_count_plugin.py                         CHANGED
6ffad3f6c4c75ee69da1ad366ff6c69bffd070ac1f3436e7103217b28fca2625  instruments/m5_count_read.py                           CHANGED
056222c636a2ec87a6e35d090e5d3c13659ab5107d59128b97a0163161937c5c  instruments/verify_count_tests.py                      CHANGED
0073f327bfd82766dc40b72fc1656013cc409636d7ed228049708f8e298f67ef  instruments/check_entry_tables.py                      unchanged
5459efc387ba6a9b128f124d85e7469db59aacbaba54176411b558ab20a827b1  instruments/count_passes.sh                            unchanged
407c4d5d72af0afe4316cd9dea48b1e21612b121c844b1cc82d572729c9fa04c  instruments/count_planref.sh                           unchanged
e7e4a52b19bc6b97560cb9931f13816aabcf674e57664027755573d8dd486df9  scripts/eval/bioassess_r3_register_codepin.py          unchanged
6fe6f7e5a5d8f867cb732c76992ec301a52a272440802d335b96b0350978b820  tests/test_bioassess_f_final.py                        unchanged
fd705375f79f0e3527f379522928ae834448d953d5ee275b46f99c928d334283  tests/test_bioassess_r3_registrar.py                   unchanged
```

**What actually changed, by diff against the bytes I reviewed in `0450a25023997a5a`:**

* `m5_count_plugin.py` — **docstring only.** The recorder logic is byte-for-byte unchanged, which is the fact that
  matters for §2.2: the outcome store is still a `dict` keyed by node id. N-3 is closed for this file: the paragraph
  that named `pytest_collection_modifyitems` as the hook in use now names `pytest_collection_finish`, and records
  why naming the rejected hook was worse than saying nothing.
* `m5_count_read.py` — adds `tally_sum` and `tally_delta`, and documents the invariant and its scope.
* `count_tests.sh` — two insertions: the `[ -f "$e" ]` validation inside the `--exclude` loop, and the suite-stage
  `collect_errors` refusal plus the tally refusal. Nothing else moved.
* `verify_count_tests.py` — docstring (N-3's second instance).

**Entry self-check reproduced.** Instrument 4 on the new entry: **457 lines, 9 tables, 32 body rows, 0 width
mismatches, 0 absorbed** under both patterns — matching the entry's own figure exactly, with the per-table
breakdown summing to 32 so the total is checkable rather than asserted.

**Repository, with its own verifier, before and after all work:** `assert_codepin` on `8d6511128aa35e74…` →
**297 of 297, 0 mismatched**.

---

## 2. Item 1 — the tally invariant

### 2.1 M5's three verifications, reproduced from the instrument's own output

**(1) Early stop.** Three tests, the first failing, driven to early stop via `PYTEST_ADDOPTS="--maxfail=1"` (which
reaches pytest — N-2 of the previous review, used here as a lever rather than a complaint):

```
  tests/test_bioassess_e.py  sha256 b4e2209b1305a0ed  tests collected 3
  --- suite (-k bioassess) ---
  collected 3 | outcomes failed=1 | exitstatus 1
REFUSING: the outcome tally does not account for every collected test.
          collected 3, tally 1 (delta -2), outcomes failed=1, exitstatus 1
          A count that does not reconcile with what ran is not a measurement, whatever produced it.
EXIT=3
```

**(2) The same tree without early stop:**

```
  collected 3 | outcomes failed=1, passed=2 | exitstatus 1
  TALLY INVARIANT OK: outcomes sum to 3 == collected 3
EXIT=0
```

Note what this pair establishes beyond the arithmetic: the invariant is a **reconciliation** check, not a pass/fail
gate. Run (2) has a genuinely failing test and `exitstatus 1`, and the invariant passes — correctly, because the
question is whether the count describes what happened, not whether what happened was good.

**(3) The mixed tree** — pass, fail, skip, setup-error, teardown-error:

```
  tests/test_bioassess_tally.py  sha256 361bf51608d3abbd  tests collected 5
  collected 5 | outcomes error:setup=1, error:teardown=1, failed=1, passed=1, skipped=1 | exitstatus 1
  TALLY INVARIANT OK: outcomes sum to 5 == collected 5
EXIT=0
```

Five distinct labels, each exactly 1, summing to 5. M5 ran this deliberately because the classifier is its own work
rather than mine; that was the right instinct and §2.2 is the check it deserves.

### 2.2 The classifier — each shape counted once, and nothing double-counted

A sum invariant can be satisfied by compensating errors: one shape double-counted while another is dropped. The sum
alone cannot distinguish that from correctness, so I checked **attribution per shape in isolation** and then **in
combination**, and separately counted the **raw reports pytest emits per node id** with my own probe, independent of
M5's plugin.

```
shape            coll tally delta    raw  outcomes                     reports for that node id
pass                1     1     0      3  passed=1            ['setup:passed', 'call:passed', 'teardown:passed']
fail                1     1     0      3  failed=1            ['setup:passed', 'call:failed', 'teardown:passed']
skip                1     1     0      2  skipped=1           ['setup:skipped', 'teardown:passed']
setup-error         1     1     0      2  error:setup=1       ['setup:failed', 'teardown:passed']
teardown-error      1     1     0      3  error:teardown=1    ['setup:passed', 'call:passed', 'teardown:failed']
double-report       2     2     0      6  error:teardown=2    ['setup:passed','call:failed','teardown:failed']
                                                              ['setup:passed','call:passed','teardown:failed']
xfail-xpass         2     2     0      6  passed=1, skipped=1 ['setup:passed','call:skipped','teardown:passed']
                                                              ['setup:passed','call:passed','teardown:passed']
```

* **Each shape emits 2–3 raw reports and is tallied exactly once** — never zero, never twice. In isolation, so no
  other shape can be compensating for it.
* **The double-report probe is the decisive one.** `test_bioassess_fail_and_teardown` emits **`call:failed` and
  `teardown:failed` — two non-passing reports for one node id.** The tally is 2 for 2 collected. A counter
  incremented per report would have produced 3 against 2 and the invariant would then have refused a healthy run.
  It does not, because the store is `dict[nodeid] -> label` and the tally is built from that dict's values: **one
  entry per node id by construction**, which is why the shape cannot be double-counted rather than merely happening
  not to be.
* In combination (the mixed tree) the five shapes sum to 5 against 5 collected. Isolation plus combination together
  exclude compensating errors, which neither establishes alone.
* xfail and xpass, which I added, are also counted once each.

**One attribution nuance, not a counting error (LOW).** A test that *fails its assertion* and then errors in
teardown is labelled `error:teardown`, not `failed` — the later report overwrites the earlier one. The count is
right and the invariant is unaffected, but the `outcomes` string quoted into an entry would read
`error:teardown=2` for a suite in which one test genuinely failed an assertion, and a reader would not see
`failed=1`. Worth one sentence in the plugin's comment; not worth code.

### 2.3 Over-refusal: the invariant is correctly scoped to the run stage

`tally_delta` is read only against the suite JSON (`$WORK/s.json`, line 136), never against the per-file JSON. The
per-file stage runs `--collect-only`, where the tally is empty by construction, so had the invariant been applied
there **every run would refuse**. It is not: every run above printed a per-file count before reaching the suite
stage. `collect_errors_n` is read at both stages (lines 98 and 124), which is correct — a collection error is
meaningful in both.

### 2.4 It does what I proposed it would

The invariant was proposed for three reasons and delivers all three, measured:

* it refuses the early-stop case that previously would have passed (§2.1(1));
* it would have refused the original `collected 4470` against 425 outcomes on that run's **first** execution rather
  than needing a human to notice 4470 was implausible — the delta there is +4045;
* it bounds the residual `collection_finish` exposure by its consequence: in the hostile cases of the previous
  review (recorded 12, 10 ran; recorded 12, 13 ran) the delta is −2 and +1, so both now refuse. I did not re-run
  those, per the scope instruction; the arithmetic follows from figures already measured and recorded in
  `0450a25023997a5a` §3.3, and I flag it as inference rather than a fresh measurement.

---

## 3. N-1 — CLOSED

Healthy named file of four tests, beside one file with a broken import and one empty file:

```
  tests/test_bioassess_good.py  sha256 d0ae3ad2d00e24c9  tests collected 4
  --- suite (-k bioassess) ---
  collected 4 | outcomes none | exitstatus 2
REFUSING: the suite had 1 collection ERROR(s); an unreadable population is not a measured one
          tests/test_bioassess_bad.py
EXIT=3
```

That is exactly the shape that previously printed `SUITE MEASURED AT` and exited 0. It now refuses at **exit 3** and
**names the broken file**. The ordering is right too: this condition also violates the tally invariant (4 collected
against a tally of 0), and the more specific collection-error message fires first because its check precedes the
tally check.

**The per-file stage still distinguishes an unreadable population from an empty one** — the phrasing M5 asked me to
confirm, and it is accurate:

```
broken import : REFUSING: collection of tests/test_bioassess_bad.py ERRORED (1);
                          an unreadable population is not a population of 0      EXIT=3
empty file    : REFUSING: tests/test_bioassess_empty.py collects ZERO tests — a typo, an empty file and a
                          selection that matches nothing are indistinguishable … EXIT=3
```

Two refusals, two messages, two different facts, both exit 3.

---

## 4. The count reconciliation — my 17/5, with its rule stated

**My rule, stated plainly, and it is not a rule anyone should use.** I ran, per file:

```
grep -cE 'exit 3|SystemExit\(3\)'      and      grep -cE 'exit 4|SystemExit\(4\)'
```

summed across the seven instrument files. That counts **lines containing the string, including comments and header
prose**, and counts a line holding two statements once. It is a count read off a rendering — the same fault this
entry is about, committed in the review that criticised the bare "11". M5 was right to ask for the rule, and right
that it could not be located without it.

**Traced to today's bytes.** My pattern on the current staged instruments gives **20 / 5**. My reported 17 was the
same pattern on **yesterday's** bytes, before the three refusals that landed today (exclusion-path existence, suite
collection errors, the tally invariant): 17 + 3 = 20. Of those 20, **four are comment-only lines**, which I can now
name:

| file:line | the prose my rule counted as a refusal |
|---|---|
| `count_tests.sh:29` | `# Refusals (exit 3) — an empty or unreadable population is never a printed 0:` |
| `count_passes.sh:23` | `# Every population here is ENUMERATED and a population of zero is a REFUSAL (exit 3)…` |
| `count_planref.sh:14` | `# HARDENING (lead, 2026-12-15): an empty denominator is a REFUSAL (exit 3), never "0 of 0"…` |
| `count_planref.sh:67` | `  # M-5: a refusal (exit 3, raised by refuse()) and a crash (anything else) are different facts.` |

**Reconciliation against M5's three rules, measured on the same bytes, with every line number printed by my counter
so each figure is auditable:**

| Counting rule | M5 | mine | reconciles? |
|---|---|---|---|
| executable shell `exit N`, comment-only lines excluded | 14 / 4 | **14 / 5** | **yes on exit-3, exactly.** My 5th exit-4 is `m5_count_read.py:44`, an **inline** comment (`# … let the caller exit 4`) — my stripping dropped whole-line comments only. Remove it and it is **14 / 4**, identical. |
| the same, plus `raise SystemExit(3)` in the embedded python | 16 / 4 | **16 / 5** | **yes**, same single artefact; corrected, **16 / 4**, identical. |
| refusal PATHS — shell exit-3 sites plus each `refuse()` call site | **22** / 4 | **21** / 4 | **no — and this row is where the real gap is.** |

**The third row, enumerated.** I find **7** `refuse()` call sites, not 10, and I give the lines so M5 can point at
the three I am missing or correct its own:

* `count_passes.sh`: **49, 58, 75, 81** (4 sites)
* `count_planref.sh`: **32, 51, 53** (3 sites)

sharing 2 `def refuse` definitions and 2 `raise SystemExit(3)` statements. So my Rule C is 14 + 7 = **21**. M5's
figure is 22 with "10 call sites" in the prose, and 14 + 10 = 24, so M5's own two numbers do not reconcile with each
other either. **This is M5's to re-measure, with line numbers.** Neither figure is load-bearing for B-1 or B-2;
what matters is that the rule travels with the number, which M5's table now does.

**Completing the trace of both first attempts.** M5 reports its first attempt as `grep -c 'exit 3'` giving 18/4. On
today's bytes that pattern gives **18 / 5** — M5's exit-3 figure exactly, with the same single inline-comment
artefact on exit-4. So both of us read the same rendering, differing only in that my pattern also matched the two
`SystemExit(3)` lines (18 + 2 = 20). **Three true answers to three different questions, as M5 puts it — and two
wrong answers to the same wrong question, which is the part worth recording.** That M5 found its own instance while
writing the section criticising the fault is the better half of this; it is the move the section asks of a reader,
made on its own output.

---

## 5. Item 2 — the `--exclude` existence validation

### 5.1 The over-refusal direction, which is the one that matters

Tree of 13 collected tests: `alpha` 3, `beta` 4, a symlink to `beta` 4, a subdirectory 2. Victim `beta` contributes
4, so a working exclusion must give 9.

| `--exclude` spelling | exit | suite | guard said |
|---|---|---|---|
| `tests/test_bioassess_beta.py` (canonical) | **0** | `collected 9` | `EXCLUSION VERIFIED … contributes 0 of 9` |
| `./tests/test_bioassess_beta.py` | **0** | `collected 9` | VERIFIED |
| `/abs/…/tests/test_bioassess_beta.py` | **0** | `collected 9` | VERIFIED |
| `tests/test_bioassess_link.py` (symlink to a real test file) | **0** | `collected 9` | VERIFIED |
| `tests/sub` (a **real directory**; pytest accepts `--ignore=<dir>`) | **3** | — | `REFUSING: excluded path 'tests/sub' does not exist` |

**Confirmed: a legitimate exclusion is not refused.** All four file spellings are accepted, and in each case the
suite genuinely drops from 13 to 9, so the exclusion took effect rather than merely being permitted.

And the under-refusal direction still holds — bare basename, typo'd path and nonexistent directory are all refused
at **exit 3** with the new message.

### 5.2 Residual (MEDIUM, narrower than B-2): two spellings whose verification still cannot fail

Proved by mutation, not argued. I planted the defect the guard exists to catch — `"${IGN[@]+…}"` removed from the
suite invocation, so `--ignore` never reaches pytest and the population stays at 13 — in a scratch copy (one line,
`f75bbe257ac99f6a…` → `4b154c7a4d69fb4e…`; the staged file is untouched at `f75bbe257ac99f6a8ba66449fbfb3aa9942ded3d5d47ee832479c3f52abeaf13`):

| spelling, with the defect planted | result |
|---|---|
| canonical | `REFUSING: exclusion of 'tests/test_bioassess_beta.py' did NOT hold — 4 of its tests are in the collected set`, **exit 3** — guard bites |
| symlink | REFUSING, **exit 3** — guard bites |
| `./`-prefixed | `EXCLUSION VERIFIED: ./tests/… contributes 0 of 13 collected tests`, **exit 0** — guard does **not** bite |
| absolute | `EXCLUSION VERIFIED: /abs/… contributes 0 of 13 collected tests`, **exit 0** — guard does **not** bite |

So `[ -f "$e" ]` closed the spellings where the exclusion is a **silent no-op**, which was the dangerous half. It
did not make the **verification** falsifiable for spellings that exist but are not rendered the way node ids are:
`prefix:./tests/x.py` compares unequal to `tests/x.py` whatever happened, so 0 hits is not evidence. In practice the
conclusion is still true, because pytest honours those spellings — but it is true from vacuous evidence, and "a
guard that cannot fail is not a guard" is the standard this entry adopts.

**This is materially narrower than B-2** — the original guard could never fire for *any* input; this one fires for
the canonical and symlinked forms and refuses the no-op forms — so I do not call it blocking. It should still be
closed, because leaving two spellings unfalsifiable in a guard whose entire history is about exactly that is an
avoidable loose end.

**The fix, tested in both directions rather than suggested.** Normalise the exclusion to the tree-relative form
before validating and comparing — two lines at the top of the existing loop:

```bash
i_norm=0
for e in "${EXCL[@]}"; do
  e="${e#./}"; e="${e#"$PWD"/}"; EXCL[i_norm++]="$e"
  …
```

Applied to a scratch copy and measured:

* **with the defect planted**, all three spellings now refuse at exit 3, each naming the canonical path —
  the guard is falsifiable for all of them;
* **without the defect**, all three are accepted at exit 0 and report `tests/test_bioassess_beta.py` —
  **no over-refusal introduced**, which is the direction that matters.

### 5.3 The directory case (LOW, with a false diagnostic)

`--ignore=<dir>` is ordinary pytest usage and `tests/sub` exists, yet the guard refuses it saying it **"does not
exist"**. Two separate things: a supported usage is now impossible, and the diagnostic is **untrue about the path**,
which is its own small instance of a message that does not describe the state. Refusing is defensible — the
`prefix:` comparison is an equality on a file path and could never verify a directory, so verifying one vacuously
would be worse — but the message should say *that*, not that the path is absent.

**Reach today: none.** `tests/fixtures/` and its 23 subdirectories contain **no** `test_*.py` or `*_test.py`, so no
directory under `tests/` currently holds collectable tests and nobody has a reason to exclude one. Cheapest honest
form: test `[ -e "$e" ]` first and give directories their own refusal naming the real reason.

---

## 6. Declared limitations

1. **Out of scope and untouched:** the hook space (§3 of `0450a25023997a5a`) and the JUnit independence question
   (§4 there), per the coordinator's instruction. Nothing I measured here bears on either; in particular I did
   **not** re-run the hostile `collection_finish` cases, and §2.4's third bullet is **inference from figures already
   recorded**, not a fresh measurement.
2. **Not re-verified in this round:** B-3; the non-blocking dispositions M-1, M-2, M-5, M-6, L-4; `count_passes.sh`
   and `count_planref.sh` behaviour (both unchanged by hash, so their round-2 status carries, but M-5's "refusal 3,
   crash 4" remains unchecked by me); `verify_count_tests.py`'s `main()` end to end, and its docstring-only change
   was read, not executed. `check_entry_tables.py` is unchanged by hash and was exercised only as the entry
   self-check.
3. **The `--maxfail` lever.** I drove the early-stop case through `PYTEST_ADDOPTS`, since `count_tests.sh` does not
   accept `--maxfail`. That is the same channel as N-2 of the previous review. It reproduces M5's reported numbers
   exactly, but it is not identical to however M5 produced them, and if M5 used a different lever the agreement of
   the figures is agreement about the invariant, not about the lever.
4. **Attribution is inferred, not read, for one step.** The plugin's JSON carries the outcome *tally* and the
   collected id list, but not a per-node-id outcome map. So "each shape counted once" rests on isolation runs (one
   test per session, tally of exactly 1 with the expected label) plus the combination run, plus my own independent
   count of the raw reports. That is strong, but it is not the same as reading a per-node-id map out of the
   artefact. If the lead wants the stronger form, adding the per-node-id dict to the JSON would make it directly
   checkable and costs a line.
5. **My Rule C's 21 is as auditable as I can make it and still disagrees with M5's 22 by one.** I print every line
   number; M5's prose figure of "10 call sites" is itself inconsistent with its total of 22 (14 + 10 = 24). I have
   not reconstructed M5's script, so I cannot say which of the two is the typo. Flagging rather than resolving.
6. **My own first figure in this round was wrong too**, and in the same family: my comment-stripping dropped
   whole-line comments only, so an **inline** comment in `m5_count_read.py:44` was counted as a fifth `exit 4` site.
   Found by printing the matched lines and reading them, which is the only reason I can state M5's 4 is right and
   my 5 was not.
7. **No watcher was used in this round.** Every run was foreground and short; the one long suite run of the previous
   round was not repeated, so the watcher caution `ff1e7a106609` has no application here beyond the pattern
   enumeration already done in §5.1 of this file (which spellings `prefix:` admits) and §5.4 of
   `0450a25023997a5a`.

---

## 7. Integrity statement

Repository read-only throughout: nothing staged, installed, re-pinned or stamped, no registry row written, no pinned
file modified. `assert_codepin` on `8d6511128aa35e74…` returned **297 of 297, 0 mismatched** before and after.
`git status` shows only the pre-existing `TRAINING_LOG.md`, `results/.dev_v5m_build.lock` and `uni_keys.pkl`, plus
this review file. No GPU was addressed; `nvidia-smi` showed all ten cards at 5 MiB at the start and GPU 2 was never
named in any command. Both mutants lived in scratch copies — the staged `count_tests.sh` is still
`f75bbe257ac99f6a8ba66449fbfb3aa9942ded3d5d47ee832479c3f52abeaf13` and the staged tree is unchanged at the eleven
hashes in §1. Free space on `/` was **125 GB** against the 65 GB floor at start and end; nothing under a run or data
root was deleted. Python ran as `python -B -I` from script files; no `python -c`, and the only heredocs were
`cat > file` fixtures, never a program's stdin.

**Verdict: item 1 CLOSED** — the invariant does what it was proposed to do and the classifier counts each of the
five shapes exactly once, including the shape that emits two reports for one node id. **N-1 CLOSED.** **Item 2
substantially closed**, with one MEDIUM residual (§5.2, fix tested in both directions) and one LOW (§5.3, no
instance today). **The count figures reconcile** on M5's first two rules; the third is M5's to re-measure, and my
17/5 was a rendering-read that I should not have stated as a count.
