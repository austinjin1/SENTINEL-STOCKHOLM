# Independent review: M5 SENTINEL-Biota round 3, STAGED code-pin entry addendum_23

**Date:** 2026-12-15, 03:25–03:55 EST (times from `date` on the host).

**Reviewer:** the independent reviewer of addenda 10–22.

**Read-only.** Only this file was written. All tests, mutations and probes ran in scratch copies (`tree23`, `tree23.mut`) under the CPU rule, never on repository files. No registry row was written, nothing was fitted, and no French test-block label was read.

**Object:** the staging tree `sentinel_runs/bioassess/round3/a23_stage`, not yet registered. The five staged files match M5's list byte for byte:

| File | sha256 | |
|---|---|---|
| `scripts/eval/bioassess_f_freeze_candidate.py` | `45d80ec72b75…` | new, 237 lines |
| `scripts/eval/bioassess_f_final.py` | `de3951925eff…` | `Cell` + `label_cell` |
| `scripts/eval/bioassess_r3_register_codepin_23.py` | `11b4f566d8f4…` | new |
| `tests/test_bioassess_r3_a23.py` | `b09b6e1ab7f9…` | new, 6 tests |
| `docs/preregistration/bioassess_round3_addendum_23.md` | `a805f6b5e873…` | new, before the pin table |

**The bytes do not move when addendum_22 lands.** `a23_stage`'s `fdev` is the stamped addendum_21a file `c6e2502f…`, and none of the five changed files is `fdev`. I built the scratch tree the other way round, a23's five files **on top of addendum_22's `fdev` `0d51c13a…`**, and the whole suite is clean there, so the install order a22 then a23 is safe.

## Verdict: **PASS WITH CONDITIONS**

The writer and the label refusal are right in substance, every value is cited, and the key-set discipline is correct. One condition is substantive and must be met before the look; three are cheap and belong before registration, which pins the tests.

## 1. The reading the lead confirmed: only positive labels are blocked

**Verified on every path, and it holds more strongly than the tests show.**

| Path | Result |
|---|---|
| `sota` route, both metrics | "Competitive"; the gates still decide when the cell is eligible |
| `first-in-class` route, both metrics | "Competitive" |
| ensemble candidate | "Competitive" |
| a genuine loss | **"Below"**, not dressed as Competitive |
| non-estimable | **"Not estimable"** |
| non-confirmatory | **"Descriptive"** |

The structural reason is stronger than the `out[0] in POSITIVE` condition: "Below", "Not estimable" and "Descriptive" each `return` from `label_cell` **before** the ineligibility block, so they cannot be rewritten whatever that condition says. I confirmed this with mutation **X1**, which widens the block to every label: it **survives**, because the only label it then additionally captures is "Inconclusive (underpowered)". So the `POSITIVE` test is load-bearing for exactly one case, and no test covers it.

## 2. The positive claim still reaches the record, through the reason string

**This is the one finding I would not register without fixing.** M5 asked whether positive wording can leak through the reason. It can, and it does. The probe output for an ineligible F-Z nitrate-N cell whose gates pass, verbatim from the staged code:

> the cell carries no label this round, whatever its gates show: the F-Z cells of those four analytes carry no label this round **[its own result was: SOTA; SOTA (M5-F, F-Z, pooled_r2); best among the published methods for this task. Comparator set: MEMLM, authors' code …; MEMLMc was not compared (cost). Comparisons are against the published methods for this task and the stamped baselines; TabPFN … was excluded by project decision. … 2026-12-15 (lead ruling C7, row 03fb2d163abd): D…]**

and on the other route, "[its own result was: First-in-class; First-in-class (M5-F, F-Z, pooled_r2), SENTINEL-Biota (arm BioSet-MA), single model; using the joint invertebrate + diatom signature; best among the published methods for this task. …]".

The **label** is correctly "Competitive". But `label_all` carries `reason` into the row it writes, so the full positive claim, `claim_suffix()` included, travels with a cell that the lead ruled carries none. Ruling 9cf322dbc3da point 4 is explicit: "No 'State of the art' or 'First in class' wording is used for them." The entry's own interaction note says the same, "never a SOTA or first-in-class phrase". The staged reason contradicts both.

Recording what the result would have been is reasonable and worth keeping. The claim sentence is not needed for that. **Condition 1:** keep the would-be label name and, if wanted, the gate findings, and drop `claim_suffix()` and the claim text from the embedded string, or move the would-be result into its own field that the report does not render as a reason. Note that the present test **pins** the leak (`assert would in why`), so that assertion changes with it; mutation **X3**, which drops the embedded result entirely, is killed by it today.

## 3. The sign-rule guard is now skipped for these cells

The ineligibility rewrite is placed **before** the F11 guard:

```python
if out[0] in POSITIVE and not c.label_eligible:      # rewrites to "Competitive"
    ...
if out[0] in POSITIVE and not c.delta > 0:           # never reached for an ineligible cell
    raise RuntimeError("sign rule violated: a positive label with Δ <= 0")
```

Because the rewrite sets a non-positive label, a would-be positive label with Δ ≤ 0 on an ineligible cell is silently converted instead of raising. No such state should be reachable, which is why the guard is "never an assert: it must hold under python -O". **Condition 2:** evaluate the sign rule first, then apply the ineligibility rewrite.

## 4. The F-A member list is silently null

```python
"members": list(F.MEMBERS_F) if hasattr(F, "MEMBERS_F") else None,
```

`F` is `ftrack`, which has **no** `MEMBERS_F`; the list lives in `fdev` (`MEMBERS_F = ("f_rf_member", "f_lgbm_member")`, stamp ruling B1). I confirmed `hasattr(ftrack, "MEMBERS_F")` is False, so the freeze candidate records `members: null` for F-A, and the `hasattr(...) else None` idiom hides it. F-T carries no `members` key at all, though both tracks share the same members. Mutation **X10**, hardcoding `None`, **survives**: nothing asserts this field. **Condition 3:** cite `fdev.MEMBERS_F`, record it for both tracks, and assert it.

## 5. The key-set guard is untested

`build` refuses a record whose keys are not exactly `FREEZE_KEYS` + `artifacts`, which is the right discipline and the reason M3's removable-marker pattern was not copied. The key **set** is asserted on the built record, but the **guard** is not: mutation **X11**, removing it, **survives**. An extra key is still caught by the key-set assertion (X7 is killed), so the uncovered case is a **missing** `FREEZE_KEY`, exactly what the guard exists for if `FREEZE_KEYS` ever grows. **Condition 4:** one test that the guard refuses a record with a missing and with an extra key.

## 6. What the record contains, checked against the stamped sources

| Check | Verdict |
|---|---|
| Keys exactly `FREEZE_KEYS` + `artifacts`, no `NOT_A_FREEZE`, `pending` or `governing_sha256` | **PASS** (X7 killed) |
| `status` is the lowercase `"candidate"`, which the guard tests against `"frozen"` | **PASS** |
| `holm_family` = 72 = `ftrack.HOLM_FAMILY` = `ftestlook.HOLM_FAMILY`, realised m = 20 separately, with the §2.2 rule quoted and a note that one is never substituted for the other | **PASS** (X6 killed) |
| The stale `ftestlook.py:95` comment reading 36 is left untouched and recorded | **PASS**; the file is pinned and unchanged |
| The ruling is cited by row and file | **PASS**: row `9cf322dbc3da` is lead-written, and the ruling file's hash `2193121f…` matches the stamp |
| The no-label sentence is verbatim from `addendum_13.md:20` | **PASS**, compared against the source line |
| `power_f_v1.json` governs the family | **PASS**: exactly 10 cells are confirmatory, F-Z `log10_no3n` on both metrics, and the only F-Z confirmatory targets are `log10_no3n` and `log10_nh4n`, so ammonium is confirmatory and label-eligible exactly as the quoted sentence says |
| The four analytes, F-Z only | **PASS** (X4 and X5 killed). `short()` maps both the power file's short names and window columns onto the four, and leaves chloride and ammonium eligible |
| An ineligible cell stays confirmatory, so m does not shrink | **PASS** (X9 killed) |
| The interaction note records both facts | **PASS** (X8 killed) |
| Comparators, tied sets, claim texts, C7 disclosure, EA sentence, switches, G6, the seeds rule, the look budget | **PASS** |
| Nothing is recomputed | **PASS**: every value is read from `dev_decisions.json`, the UK design's files, `look_comparators_*`, `not_compared_*` or the power file; a missing input or artefact refuses |

## 7. The writer reads and writes nothing it should not

**Verified by the call graph.** It calls only `F.assert_codepin`, `F.assert_g4`, `TL.sha_file`, `TL.make_data_pins`, `TL.make_snapshot`, `TL.scoring_code_sha256`, `TL.verify_artifacts` and `FS.split_units`. None of these appends to the registry; `ftestlook` writes rows only in its claim, seal and score paths, which the writer never enters. It fits nothing, scores nothing, and reads no test-block label: its inputs are development and stamped records, and `bioassess_f_lock.json` is hashed, not read.

Two observations, neither blocking:
- **`--dry-run` is not side-effect-free.** `build()` runs before the dry-run branch, so `make_snapshot` creates its read-only content-addressed snapshot directory and every artefact is hashed. Harmless, since the snapshot is content-addressed and never overwritten, but "dry run" implies otherwise.
- **§9.3 is documented, not enforced.** The entry correctly lists seeds 1 and 2 as a prerequisite, but `replicates` is gathered with `if (FDEV / f"replicates_{k}.json").is_file()`, so the writer would happily produce a candidate with the replicates absent or incomplete, while `seeds_rule` asserts in prose that they were run. Every other precondition here is a guard (`assert_g4`, `verify_artifacts`, "missing input"). I recommend the same: require the manifests and require the candidate and its members complete at seeds 0, 1 and 2.

## 8. Tests and mutations (scratch only)

- **`tree23`** (a22's `fdev` + a23's five files): `test_bioassess_r3_a23.py` and `test_bioassess_f_final.py` give **30 passed**.
- **Every `tests/test_bioassess*.py` file on `tree23`:** the only failure is the known scratch-registry artefact.
- On the addendum_22 tree the a23 module **fails at collection** (the writer does not exist there), rather than "6 failed" as the entry says. The effect is the same; the wording is not exact.
- **Mutations: 8 of 11 killed.** Killed: the ineligibility block removed; the would-be result dropped; F-A cells made ineligible; nitrate-N dropped from the list; `holm_family` carrying the realised m; a removable marker key added; the interaction record dropped; an ineligible cell leaving the family. **Survived:** X1 (§1), X10 (§4), X11 (§5).

## 9. Conditions

**Before registration** (all four are small, and registration pins the tests):

1. **Strip the claim text from the ineligible cell's reason** (§2), and adjust the test that currently requires it.
2. **Evaluate the F11 sign rule before the ineligibility rewrite** (§3).
3. **Cite `fdev.MEMBERS_F` for both French tracks and assert it**, so mutation X10 fails (§4).
4. **Test the key-set guard**, including a missing key, so mutation X11 fails (§5). Worth adding with it: an ineligible **Inconclusive (underpowered)** cell keeps that label, so mutation X1 fails (§1).

**Before the freeze candidate is written:** make the replicate manifests a requirement of the writer rather than a sentence in it (§7).

Nothing in the citation discipline, the key set, the family fields or the F-Z scope needs to change.

---

# Re-check of the changed bytes (2026-12-15, 04:30–04:45 EST)

**The substantive condition, the leak, is closed.** So are the sign-rule order, the member citation and the two items the lead added. Three test-only gaps remain, all of the class M5 asked me to check: a value is recorded correctly but nothing asserts it, so the record can go wrong with the suite green. In each the **code is right** — I verified each by execution.

**Bytes**, matching M5's list; the registrar is unchanged at `11b4f566…`:

| File | sha256 |
|---|---|
| `scripts/eval/bioassess_f_freeze_candidate.py` | `0f43a52bc49e…` |
| `scripts/eval/bioassess_f_final.py` | `bfbeb6b83932…` |
| `tests/test_bioassess_r3_a23.py` | `25e881198a3b…` |
| `docs/preregistration/bioassess_round3_addendum_23.md` | `e9409599d69f…` |

Addendum_22 is row `f0e8bffb9171` (277 files, pinning `fdev` `ece1f538…` and the a22 tests `b11d42fe…`, the exact bytes I passed) and is stamped `41f1d63de2a0`. The repository's `fdev` is `ece1f538…` and `a23_stage` carries the same file, so the rebase is real. 34 passed on my tree; the whole bioassess suite gives only the known scratch-registry artefact.

## 1. The leak: closed, checked with my own scan

I did not use the entry's word list. I built the rows for **six** would-be outcomes and searched **every field except `withheld_label`** for sixteen terms, including "State of the art", "state-of-the-art", "First in class", "arm BioSet-MA", "Non-published baselines", "ter Braak", "Zenodo" and "Comparator set":

| Would-be result | Label | `withheld_label` | Leaks |
|---|---|---|---|
| SOTA | Competitive | `SOTA` | none |
| First-in-class | Competitive | `First-in-class` | none |
| First-in-class as ensemble | Competitive | `First-in-class as ensemble` | none |
| Above, not robust | Competitive | `Above, not robust` | none |
| Inconclusive (underpowered) | **Inconclusive (underpowered)** | `None` | none |
| a genuine loss | **Below** | `None` | none |

**Total leaks in rendered fields: 0.** Each eligible twin still receives its own label, so the gates still decide where they may.

Three structural points, two of them routes M5 did not raise:

- `label_all` creates a **fresh** `withheld = [None]` inside the loop, so one cell's withheld name cannot attach to another. I mutated it to a shared list hoisted out of the loop, the classic out-parameter bug, and it is **killed**.
- **`target_level` reads only `label`**, never `withheld_label`, so a withheld name cannot resurface in the target-level roll-up that decides row 1.
- The reason now carries the ruling's sentence alone. The comment above it says "the ruling's sentence and the gate findings"; the gate findings are not in fact included. Harmless, since the numbers and the Holm p-value ride in the row, but the comment overstates by a clause.

## 2. The other conditions

| Condition | Verdict |
|---|---|
| X1: an ineligible underpowered cell keeps its own wording | **closed**. X1 is now killed, and I confirmed independently that the ineligible cell's label *and reason* are identical to the eligible twin's |
| The F11 sign rule is evaluated first | **done** |
| Both French tracks cite `fdev.MEMBERS_F`, F-Z cites `MEMBERS_B2` | **done**: I built the record and read back `['f_rf_member', 'f_lgbm_member']` for F-A and F-T, `['b2_rf_zs', 'b2_lgbm_zs']` for F-Z |
| The replicate manifests are required; an incomplete seed refuses | **done** (both mutations killed) |
| `--dry-run` writes nothing | **done** in `build` |

## 3. Mutations: 7 of 11 killed, and the four survivors

Killed: X1; the reason re-embedding the would-be result; the withheld name never recorded; the shared withheld list; an ineligible cell labelled "Above, not robust"; an incomplete replicate seed no longer refusing; the manifests gathered conditionally again.

| Survivor | What it means |
|---|---|
| **Y9** the writer's key-set guard removed | **The guard's test is tautological.** `build_without(key)` calls the real `build`, pops a key, then runs **its own copy** of the missing/extra check and raises **its own** `SystemExit`. So it asserts that the test's code refuses, not that the writer's does; only a source grep links it to the writer. Disabling the writer's guard leaves the suite green. This is the same shape as the fingerprint-length assertion I flagged in addendum_22. **The guard itself is sound:** I exercised it by monkeypatching `TL.FREEZE_KEYS`, and it fired both ways — `missing ['a_key_the_writer_does_not_set']` and `extra ['alpha']`. That is also the fix: patch `FREEZE_KEYS` and call the real `build`, instead of reimplementing the check. |
| **Y11 / Y6** the recorded `members` value | **Unasserted.** I set F-A's members to the F-Z list, a wrong but non-empty value, and **all 10 tests still pass**. The empty-list refusal catches emptiness, not wrongness, and no test reads the field. My condition 3 asked for the value to be asserted; that half is still open. |
| **Y8** `--dry-run` rewired to snapshot anyway | **Unasserted.** The test calls `build(..., snapshot=False)` directly, so `main()`'s `snapshot=not a.dry_run` can be changed to `snapshot=True` with the suite green. The behaviour is right; the wiring is not covered. |
| **Y4** the sign rule moved back after the rewrite | **Not a real gap.** A positive label requires `rejected`, which requires `c.delta > 0`, so a positive label with Δ ≤ 0 is unreachable by construction and cannot be exercised without forcing it. The reorder remains correct and worth keeping. |

## 4. Remaining conditions, all test-only

1. **Exercise the writer's own key-set guard** by monkeypatching `TL.FREEZE_KEYS`, not by reimplementing the check, so Y9 fails.
2. **Assert the recorded `members`** for all three tracks, so Y11 fails.
3. **Assert the `--dry-run` wiring** in `main()`, so Y8 fails.

On M5's question whether the sidecar lesson was applied here rather than only claimed: **for `withheld_label` and `label_eligible`, yes** — both are asserted in the row, on the ineligible cell and on its eligible twin. **For `members` and the `--dry-run` wiring, no**: the value is recorded correctly and nothing reads it, which is exactly the shape of the checkpoint-sidecar finding.

---

# Second re-check, final bytes (2026-12-15, 04:48–04:58 EST): **PASS**

All three test-only gaps are closed. **No condition remains.**

**Bytes**, matching M5's list; the writer and the registrar are unchanged at `0f43a52b…` and `11b4f566…`:

| File | sha256 |
|---|---|
| `scripts/eval/bioassess_f_final.py` | `1812d5ce115a…` |
| `tests/test_bioassess_r3_a23.py` | `40354bb0cb01…` |
| `docs/preregistration/bioassess_round3_addendum_23.md` | `e4831724b7d2…` |

**The `final` diff is comment-only**, so my earlier leak scan of the executable code still applies verbatim to these bytes. The corrected comment now reads "the ruling's sentence ONLY: no gate findings and no claim text" and records that `target_level` reads `label` only. 34 passed on my tree.

## Mutations: 11 of 13 killed

| Mutation | Verdict |
|---|---|
| **Z1** the writer's key-set guard disabled | **killed** (was surviving) |
| **Z2** narrowed to a missing key only | **killed** |
| **Z3** narrowed to an extra key only | **killed** |
| **Z4** F-A's members set to the F-Z list | **killed** (was surviving) |
| **Z5** F-Z's members set to the F-A list | **killed** |
| **Z6** `--dry-run` takes the snapshot again | **killed** (was surviving) |
| **Z7** `--dry-run` falls through and writes the file | **killed** |
| Z9 the reason re-embeds the would-be result | killed |
| Z10 the withheld list shared across cells | killed |
| Z11 the block applied to every label | killed |
| Z12 an incomplete replicate seed no longer refuses | killed |

The key-set test is now the right shape: it patches `TL.FREEZE_KEYS` and asserts **the writer's own** `SystemExit` by name, both ways, with no reimplementation and no source grep. It is the construction my probe used before recommending it. The members are asserted against the constant **and** the literal lists, so an edited constant fails too, and the test also pins that the two tracks' lists are not interchangeable and that F-Z's BioSet-MA member is not among its B1 members.

## The two survivors, both defensible

**Z13, the sign-rule guard.** M5's reasoning is right, and I would put it slightly more strongly. All four `POSITIVE` labels are assigned only inside `if rejected:`, and `rejected` requires `c.delta > 0`; a non-finite Δ returns "Not estimable" earlier still. So **no input can reach the guard with a positive label and Δ ≤ 0**: the mutant is equivalent, and no test can kill it. Reporting it as expected rather than as a coverage gap is the correct and honest treatment of an equivalent mutant — inventing a test that forces the state would assert the test's own scaffolding, which is the error this entry has just removed from the key-set test. The guard and its position are still worth keeping, for exactly the reason the comment gives: under `python -O` it is the only check, and evaluating it before the rewrite means that if a future edit ever makes the state reachable it raises instead of being silently relabelled.

**Z8, the empty-members refusal**, also survives and also needs no test. Killing it would require patching `fdev.MEMBERS_F` to empty; but the suite now asserts both members lists against their literal values, so an empty constant fails the suite before any record is built. The refusal is defence-in-depth behind a pinned, value-asserted constant.

## Verdict on addendum_23, final: **PASS**

The positive claim no longer reaches any rendered field by any route I can find — checked with my own sixteen-term scan over six would-be outcomes, with the per-cell `withheld` list and the `target_level` roll-up both verified; the ruling's two records are cited verbatim from stamped sources; the key-set guard, the member values, the manifest requirement and the dry run are each pinned by a mutation that fails without them; and the writer still fits nothing, scores nothing, reads no test-block label and writes no registry row. The entry may be registered from these bytes.
