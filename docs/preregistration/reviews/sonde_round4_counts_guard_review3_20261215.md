# Independent re-review — M1 SENTINEL-Sonde round 4: the RQ4-1 exact-G counts guard, **revision 3** (2026-12-15)

**Reviewer:** independent reviewer (AI-assisted), reporting to the project lead. No workstream. Third pass.
**Answers:** review 2 (`5c66263b4c969d5d8052b6d7f31b714e01ebcc151588d404861e9a6301f65c28`, FAIL: B1, B2, C1, C2, C3, m4–m7)
and brief revision 3 (`b0242269574c5882d344e3fde15a840ff32beb27fe5143b88251bc01f6c77f15`), against amendment §2
refusals 1–8, ruling `13a381d9c627` + erratum `ed19854a69e4`, the m7 ruling `2a80a710d784` and the B2 ruling
`4ea9148ea92c`.

## VERDICT: **PASS**. No blocking defect, no required-before-run defect, 3 minor observations, none of which touches a number.

Every claim in brief revision 3 that I could test, I tested, and each held. **B1 is closed on all 8 routes I could
build, including the 3 that leaked in revision 2 and 2 I had not tried before. B2 is closed, measured end-to-end
through the real driver with a working positive control. C1, C2, C3, N11, m4, m6 are closed, each confirmed by
behaviour rather than by reading.** 65 of 65 tests pass, 0 removed, 0 assertions weakened, pin v8 is exactly the
claimed delta, and the guard still has not been run.

**On the equivalent-mutant claim, which I was asked to attack hardest: the substance is right and the wording
overreaches.** I could not find any production-reachable route that distinguishes M20 — 7 of 8 attempts were each
refused by an earlier guard — and a canary proves the condition was never true in 65 tests. But "no test can
distinguish the mutant" is false: I built a distinguishing test and ran it both ways. It distinguishes only by
patching two module internals to fabricate a state the program cannot reach, so **this is not a live gap**, and I am
not calling it one. It is a wording correction plus a cheap option, graded minor.

I have tried not to pass this because it is the third pass, and equally not to manufacture a finding to prove I
didn't. The three minor items below are real but small, and I would not hold the stamp for any of them.

---

## 0. Provenance

**Hashes computed at 2026-12-15T17:55:44−05:00, immediately before this verdict was written**, identical to the
values measured at **17:42:43−05:00** before the re-review began.

| sha256 | mode | size | path |
|---|---|---|---|
| `8ca16309596c908d60829cc1ae2414770ee0c1d5754635739476f256ceb2e3e1` | 0664 | 26,433 | `sentinel/data/newsite_counts.py` |
| `d69b87fa78e380a9878dc23c23a39ec762c43ff5b7791d4fcfd778cd5fdd8c41` | 0664 | 9,292 | `scripts/data/sonde_r4_newsite_counts.py` |
| `b37d7affcd471d2d105d450a5656b3e27ec3de01910dfcc0516d6f46904e9191` | 0664 | 39,177 | `tests/test_sonde_r4_newsite_counts.py` |
| `17e762bf00a76c49e3c3cd21190a6225fb3a78cacaf703b7d41c9be2fcdfb9a2` | 0664 | 6,663 | `scripts/data/sonde_r4_codepin.py` (unchanged since v7) |
| `7618b00858a7b32a6b602e2a879f274a23bde3a2073193fc6060ad0434c8847f` | 0444 | 16,331 | `docs/preregistration/sonde_round4_code_pins_v8.json` |
| `b0242269574c5882d344e3fde15a840ff32beb27fe5143b88251bc01f6c77f15` | 0664 | 30,250 | brief revision 3 |
| `f209b936e95622ba3619557a255fe7b76fa0e7c4f99add328f99b00dadca961e` | 0444 | 38,594 | `sonde_round4_amendment.md` (unchanged) |
| `e8ea4d7473acf49be75788e16585a7730ffe55c227929fde444c45a2d7c30bdf` | 0444 | 6,331 | m7 ruling (row `2a80a710d784`) |

**Review tree.** `/shared/data03/bcheng/review3_m1_counts_20261215/tree`, rsync'd from the repo at **17:44**, i.e.
rebased on pin v8; the three artefacts re-hashed inside it and identical to the table. Every run printed the imported
module's path **and its sha256** and asserted the path lay inside the tree before collecting a test. All scratch
variants (`tree.m20`, `tree.true`, `tree.canary`, `tree.fc`, `tree.docstring`, a harness workspace) were diffed back
or verified unmutated and deleted; nothing was chmodded writable before kills were counted.

**Hygiene.** No GPU (`CUDA_VISIBLE_DEVICES=` on every call; `runlog._gpu_name()` returns `'cpu'`); no lock file
touched; 4 threads, `nice -n 10`; `/` at 83 GB free throughout. **The real tier was never read, listed, stat'd or
chmodded** — every probe built its own synthetic block under `/shared/data03/bcheng`. The repo's `TRAINING_LOG.md`
was not written by me: the B2 probe repointed `runlog.TRAINING_LOG_MD`/`_JSONL` in-process to a temp file.

**§11 compliance.** Every Python in this review ran as `python -B -I <file>.py`. **No `python -c` and no stdin**,
including the quick inspections; shell inspection used `sha256sum`, `grep`, `diff`, `comm`, `stat`, `ls` only. The
four-instance history is closed from my side.

---

## 1. The equivalent-mutant claim — attacked, not accepted

**The claim** (brief §4c(a)): since the per-site wrapper raises on a missing file rather than skipping it, "no path
through the loop increments `n_read` for fewer than `len(ordered)` sites without an exception propagating… So the
final comparison cannot fire and **no test can distinguish the mutant**."

I did not re-read the function and agree. I tried to build a distinguishing input. **Denominator: 8 routes.**

| # | route | result |
|---|---|---|
| R1 | `expected_hourly` → `len+1`, snapshot intact | **refused earlier**: "the snapshot found 3 hourly files for the 3 pinned sites, expected 4" |
| R2 | `expected_hourly` → `len+1` **and** `snapshot` bypassed | **DISTINGUISHES** — see below |
| R3 | `variables=()` (nothing read per site) | returns, `n_files_read=3`, `expected=3` — equal |
| R4 | `pinned_sites` → `dict` subclass whose `__len__` is `n+1` | **refused earlier** by the snapshot: "found 3 … for the 4 pinned sites, expected 4" |
| R5 | a 4th pinned site with no file in any tier | **refused earlier** by the snapshot, same message |
| R6 | one file present to both snapshots, absent to the loop | **refused** by the per-site wrapper: "pinned site 3 of 3 has no hourly file" |
| R7 | `_read` returns `None` for every variable of every site | returns, `n_files_read=3` — the increment is before the inner `continue` |
| R8 | raise inside the inner variable loop, after `n_read += 1` | **refused**: "ValueError while reading pinned site 1 of 3" |

Then two instruments that reading cannot give:

- **Is the statement reached at all?** Replacing `if n_read != n_expect:` with `if True:` makes many tests fail
  (`test_the_counts_row_aggregates_hold_no_site_id`, `test_item1_every_parquet_read_carries_an_allow_listed_projection`,
  `test_m4_a_genuine_missing_column_is_still_recognised_as_absence`, …). **The statement executes on every
  successful run; only its condition is never true.** That is the precise claim, and it is stronger than "dead code".
- **Is the condition ever true?** A canary that appends to a file whenever the condition holds, run over the full
  **65-test** suite: **the file was never created.** Re-running the same canary tree against my 8 attack routes
  produced **exactly one line — `condition true: 3 != 4` — from R2 alone.**

**What R2 is.** Patching `NC.expected_hourly` to return `len+1` *and* `NC.snapshot` to a no-op, the pinned code
raises `CountsRefused: read 3 hourly files but the sha-pinned site list expects 4: refused`; the same probe against a
tree carrying the M20 mutation **returns normally** (`RETURNED n_files_read=3 expected=4`). So a test built on R2
kills M20, and both module names it patches are already patched by the existing suite.

**My conclusion, stated carefully.**

1. **M1's substantive position is correct and I could not break it.** Every honest route to a shortfall is caught by
   the snapshot's expected-count check or by the per-site refusal, both of which I confirmed behaviourally in §2.
   Reporting M20 as "not a kill" rather than inflating the score to 31/31 is the right call and is the opposite of
   the escape-hatch use of the term.
2. **The claim "no test can distinguish the mutant" is false as written**, because a test may change the program, and
   R2 does. The accurate statement is: *no input to the unmutated program distinguishes it; the condition is
   unreachable while any upstream guard stands, and only a test that fabricates that unreachable state can pin it.*
3. **This is not a live gap** — I want to be explicit, because the instruction was that building a distinguishing
   input would make it one. What I built does not show the guard can miss a shortfall; it shows a retained backstop
   is currently un-exercised. G does not depend on it either way.
4. **Option, not a requirement** (minor m-a below): add the R2-style test, which costs four lines and converts the
   honest "30 of 31, 31st equivalent" into "31 of 31, the 31st pinned by a test that simulates the upstream
   regression it exists for" — exactly the regression mutant N4 models. The alternative, deleting the backstop, I do
   not recommend: N4 shows it fires the moment the per-site refusal is removed.

**Corroboration, and why it is not proof.** My review-2 finding m5 reached the same conclusion from the same
function, which the lead rightly flagged as corroboration rather than proof. The canary and the `if True:` probe are
what make this independent: they are measurements of the executed code, not a second reading of it.

---

## 2. B1 — closed, on every route I can build

`count_block` is now a thin boundary that calls `_count_block` and converts anything that is not already a
`CountsRefused` into one naming no path; the per-site wrapper is nested inside it and still names only the index.

**My own 0200 trigger, re-run across all three tiers, plus every route I previously found leaking and two I had
not. Denominator 8 routes; site IDs leaked: 0.** For each I inspected `str(e)` **and** the full formatted traceback
for a site ID, for `/sites/` and for `.parquet`:

| route | outcome | leak |
|---|---|---|
| `hourly/sites` at 0200 (relock + snapshot sweep) | `CountsRefused: PermissionError during the counts read…` | **none** |
| `dv/sites` at 0200 | `CountsRefused: PermissionError during the counts read…` | **none** |
| `daily_iv/sites` at 0200 | `CountsRefused: PermissionError during the counts read…` | **none** |
| chmod EPERM inside `jit_unlock` | `CountsRefused: PermissionError while reading pinned site 2 of 3…` | **none** |
| pyarrow read error carrying the path | `CountsRefused: parquet read error … NOT the missing-field case…` | **none** |
| a missing hourly file | `CountsRefused: the snapshot found 2 hourly files for the 3 pinned sites, expected 3…` | **none** |
| the **final** snapshot loses execute mid-run | `CountsRefused: PermissionError during the counts read…` | **none** |
| **EIO from `os.stat`** on a tier file (new) | `CountsRefused: OSError during the counts read…` | **none** |

The three routes that leaked in revision 2 (`relock_stragglers`, first `snapshot`, final `snapshot`) are the three
that now report "during the counts read", i.e. they are caught by the new outer boundary. The EIO route is one I
added to check the boundary is not keyed to `PermissionError` specifically; it is not.

**The guard on the guard is not vacuous.** `test_b1_the_0200_trigger_really_does_produce_a_path_bearing_oserror`
asserts the raw `os.stat` raises, that it is **not** `FileNotFoundError`, and that `"99000001"` is in the message. I
removed the `os.chmod(d, 0o200)` line in a scratch copy so that nothing raises: the test **fails** with
`DID NOT RAISE`. Without it the three tier tests could have passed on an absent exception.

`test_b1_the_two_pre_ledger_sweeps_leak_nothing_and_write_no_ledger_line` also pins the point that mattered most
about those two sweeps — that a leak there would not even leave a ledger line — by asserting the ledger is absent or
empty afterwards.

---

## 3. B2 — closed, measured end-to-end with a working control

The driver now catches at its boundary:

```python
        except NC.CountsRefused as e:
            print(f"[counts] REFUSED: {e}", file=sys.stderr, flush=True)
            raise SystemExit(REFUSAL_NOTE) from None
```

I measured what reaches the tracked files rather than reading this and concluding. Driving the **real `main()`** with
`NC.count_block` raising `CountsRefused("PermissionError while reading pinned site 7 of 729; …")`, with
`runlog.TRAINING_LOG_MD`/`_JSONL` repointed to a temp directory:

| probe | `pinned site 7 of 729` in the tracked logs | `pinned site` | `.parquet` / `/sites/` | index on stderr |
|---|---|---|---|---|
| **(1) real `main()`** | **False** | **False** | False / False | **True** |
| **(2) positive control** — same refusal, no driver catch | **True** | True | False / False | False |

The persisted note in (1) is `- **Notes**: SystemExit: the counts run was REFUSED by the guard; the condition is on
stderr. No site index, path or count of held-out sites touched is recorded here…`, and `REFUSAL_NOTE` itself contains
no 8–15 digit token. The control proves the probe can see an index when one is persisted, so (1) is not passing
because `TrainingRun` wrote nothing: it wrote 1,074 bytes to `TRAINING_LOG.md` and 1,490 to
`training_runs.jsonl` in (1), and 855/1,256 in (2).

**One token worth naming so nobody else trips on it.** Both runs' records contain the 8-digit string `99276235`. It is
**not** a site ID: it is a substring of `code_state()["package_hash"] = "d6e99276235a7500"`, and
`reserved.is_reserved("99276235") → False`, with `is_reserved("010228955") → True` as the positive control. This is
the known false-positive mode of the project's token-counting leak check (M1's own count of "432 distinct 8–15 digit
tokens, 0 reserved hits" is consistent with it). Any future leak check should keep reporting *reserved* hits, not
token counts.

---

## 4. C1, C2, C3, N11, m4, m6 — each closed, each checked by behaviour

**C1 — the stale-anchor fault.** `mut_counts_rev2.py`
(`85b9a6df3a54d9455ef671cd22965397c14530ff752c95276a563493593c8257`) validates **every** anchor before mutating
anything and exits on any stale one. Its log records `{"mutants": 31, "stale_anchors": []}` and
`{"total": 31, "killed": 30, "survived": 1, "restored": true}`, with the first pass kept separately showing the two
original survivors (M20 and N11). **I broke one anchor deliberately** — `"    if tier != TIER:\n"` →
`"    if tier != NOT_A_REAL_ANCHOR:\n"` — and ran M1's own harness against the pinned tree: it printed
`{"mutants": 31, "stale_anchors": ["M4 tier check dropped"]}` and exited **1 before any mutation ran**. The silent
skip is impossible now.

**C2 — the alternation matchers.** Both are tightened to the single mechanism each test names:
`r"found 1 hourly files for the 3 pinned sites, expected 3"` and `r"pinned site \d+ of 3 has no hourly file"`. In my
own tree, **N3 — the mutant restoring the original self-referential expected count — is now KILLED**, by
`test_m2_a_partial_block_is_refused`; M20 survives, reproducing M1's result. (See m-b on the brittleness the lead
asked about.)

**N11 — the half-tested M5 check.** `check_tiers_sha(path, expected)` is extracted and exercised **both** ways, which
is the point: a tampered file (one hard-tier site removed, sha `426e76cb404c5117…`) is **refused**, and the real
pinned file (`cee6b01947d12c76…`) **passes** and returns its sha. The test is therefore not asserting that
everything fails. N11 is killed by `test_m5_a_changed_tiers_file_is_refused`.

**C3 — stale text.** The module header's item 8 now describes `expected_hourly` as "one per site of the sha-pinned
list … computed before any observation", states that a count differing "by any amount" is refused and that passing no
expectation is itself a refusal, and explicitly labels the old wording: "That is the defect this header used to
describe as the fix." Brief §5 and §8 are at revision 2/v8 (§8 now documents v8, row `b5041fe19bf1`, with the v5 → v7
→ v8 lineage).

**m4 — `BaseException`.** Both wrappers now catch `Exception`, with `except (KeyboardInterrupt, SystemExit): raise`
ahead of it, and `test_b1_keyboard_interrupt_is_not_converted_into_a_refusal` pins it.

**m6 — the driver docstring** now says the record must carry `script_sha256` **and** `module_sha256`, "and the module
refuses without the second".

---

## 5. Evidence reproduced, with denominators

- **Tests: 65 collected, 65 passed, 0 failed, 0 errored, 0 skipped, 0 xfail/xpass**, exit 0, 7.47 s, **0
  PytestWarnings**, **0 garbage trees before and 0 after** my run. Both denominators measured independently:
  `--collect-only -q` → 65, and 65 `^PASSED` lines from `-rA`.
- **No test was removed and no assertion weakened.** Comparing the revision-2 and revision-3 test files by function
  name: **39 → 47 functions, 0 removed, 8 added** (4 B1, 3 B2, 1 M5). Among the 39 shared, exactly **two** bodies
  changed — the two C2 matchers, both tightened from an alternation to one mechanism. Every other diff line is an
  added assertion. (Review 2 found a loosened matcher this way; revision 3 has none.)
- **Module and driver diffs are fully accounted for**: 48 changed lines in the module (the item-8 header, the
  `count_block`/`_count_block` split, the m4 handlers, the backstop comment) and 41 in the driver (`REFUSAL_NOTE`,
  `check_tiers_sha`, the stderr boundary, the m6 docstring, `import sys`). Nothing changed that this review has not
  read.
- **Pin v8, measured with `pins.pin_of` / `verify_entry`:** 80 → 80, **0 added, 0 removed, exactly 3 of the 80 shared
  keys changed** — the three revision-3 files, each from its v7 sha to the sha in §0 — and **0 of 80 pins mismatch or
  error**. `verify_entry(must_pin=PINNED_FILES)` → entry sha `7618b00858a7…`, row **`b5041fe19bf1`** (`code_pins_v8`,
  `n_pins` 80, `pre_review` true, supersedes `49af78ae21ff`, 2026-12-15T22:37:09Z). `latest_entry()` → v8. The two M5
  specification pins and the amendment's pin are unchanged.
- **The provenance prover does what it claims.** `mut_tree_equiv.py`
  (`9a94b965d461e2fa46be6877f5ae5fa9886318fa4cf8c0b4e4e85aeb022cd8ba`) strips module/function/class docstrings and
  compares `ast.dump` without attributes, so comments and formatting are excluded by construction. As M1 left it, it
  reports the module and test file **byte-identical** to the repo and the driver byte-different
  (`0875836d565a167d…` vs `d69b87fa78e3…`) with **executable code identical**, exit 0. I checked it can fail in both
  directions: pointed at a tree whose only change is `if False:` it prints "DIFFERENT EXECUTABLE CODE" and **exits
  1**; pointed at a tree with a docstring-only edit it reports bytes differing, executable code identical, **exit 0**.
  An equivalence prover that cannot fail would be the same fault as a mutation that does not apply; this one fails.
- **The guard still has not been run:** no `sonde_round4_counts_authorisation.json`, no `$RUNS/sonde/round4/`
  directory, and **0 of 106,180 registry rows** match `sonde_r4/newsite_counts` — re-checked at 17:55:44, after all
  probing.

---

## 6. Minor observations (none blocking, none affecting a number)

**m-a — the equivalence wording, and the four-line option.** §1.2 above: replace "no test can distinguish the mutant"
with "no input to the unmutated program distinguishes it; the condition is unreachable while any upstream guard
stands", and optionally add the R2-style test to pin the backstop. The backstop should be kept either way.

**m-b — the tightened matcher is pinned to message text, including a grammatical artefact.** The lead asked whether
the C2 tightening merely pins the test to the current wording. In part it does:
`r"found 1 hourly files for the 3 pinned sites, expected 3"` will fail if anyone copy-edits "1 hourly files" to "1
hourly file". I judge that an acceptable trade — the alternative is the alternation that let N3 through, and a
failing test on a reword is visible rather than silent — but a shorter invariant fragment such as
`r"expected 3: refused"` would survive a copy-edit and still name the mechanism. The sibling matcher already uses
`\d+` and is tolerant.

**m-c — the provenance proof lives in a session scratchpad.** `mut_tree_equiv.py` is at
`/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/mut_tree_equiv.py`, which
is this review session's scratchpad — a directory routine cleanup can clear and that more than one agent writes to.
It is cited in a brief the lead is about to stamp. Copy it beside the harness in
`/shared/data03/bcheng/m1_scratch_guard_rev2_20261215/` so the evidence outlives the session.

**Standing items, unchanged and not defects.** The ledger-before-read ordering (brief §6.1) remains the lead's call;
every pre-read refusal still precedes the ledger write, and `test_b1_the_two_pre_ledger_sweeps_…` now pins that for
the sweeps too. The parity test still re-implements the window formula inline, so the window arithmetic's independent
check remains review 2's derivation from the stamped `hx_data` (`+730`, `REF_EMBARGO_DAYS = 42`,
`(ti+1)*24 + LEAD − 1`), which the revision-3 code still matches. The `_SITE` regex is still redundant but now
load-bearing in `_pinned_file` for both sweeps (i10).

---

## 7. What the lead should do

1. **Stamp it.** On the evidence above I see nothing that should hold the counts row. The authorisation record needs
   four fields at mode 0444, or the run refuses: `script_sha256` (the driver, `d69b87fa78e3…`), `module_sha256`
   (`8ca16309596c…`), `g_definition = "rows_ge30"`, `authorised_runs`. Note that `verify_entry` re-measures all 80
   pinned objects including two directory aggregates — about two minutes of hashing before the run starts.
2. **Take m-a as a wording correction** in the brief and, if you want the score to read 31/31 honestly, ask for the
   four-line R2 test. Not a condition of the stamp.
3. **Ask for m-c** (copy the provenance script out of the scratchpad) before the brief is stamped, since the brief
   cites it.
4. **For the record on the third pass:** the two findings that failed revision 2 were both fixed in the way the
   rulings specified, and both were verifiable by exactly the probes I had published — B1 by my own 0200 trigger,
   extended by M1 to all three tiers with a guard on the guard, and B2 by my own measurement method, extended by M1
   with the positive control. Revision 3 also fixed the thing I did not find and M1 reported against itself (N11, the
   half-tested M5 check), which is the second such self-report in two revisions.

---

*Review staged at 0664, unstamped, not chmodded 0444. No workstream file was edited. Hashes in §0 computed at*
*2026-12-15T17:55:44−05:00, immediately before this verdict was written.*
