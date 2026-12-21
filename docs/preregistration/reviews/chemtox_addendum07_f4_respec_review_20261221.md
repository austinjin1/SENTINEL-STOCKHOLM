# M4 SENTINEL-Toxin — independent verification of the F4 re-specification (staged tree)

**Subject:** `/home/bcheng/STOCKHOLM/sentinel_runs/chemtox/round3/f4_stage/`, 8 files, all 0644,
nothing installed. Written by a separate agent against the three CRITICAL findings of
`docs/preregistration/reviews/chemtox_addendum07_third_review_20261215.md`.
**Reviewer:** the same independent reviewer who raised those three findings. I did not write the
staged tree and have not edited it.
**Governing ruling:** lead determination of 2026-12-16, stamp row `aa9f4ebced91`, clauses 15 and 16.
**Pin pass:** 2026-12-21T14:28:17Z–14:28:22Z, after every other measurement in this file.

---

# VERDICT: **PASS WITH CONCERNS** — all three CRITICAL findings are closed; one new MEDIUM

The three findings are closed, not relocated, and I established each one by a route the staged test
file does not use: an independent instrumented run of the runner's own `main()`, a hand-built merge
case, and five mutants I planted myself. The pinned `ARMS.assert_parity` now really runs on the
production path — three times in three folds, before the first fit, with no precondition forced.

The grouping refinement the lead was least sure of is **correct and necessary**, and I can show the
lead's original clause would indeed have refused a legitimate fold.

One new defect: the behavioural wiring test does not assert what its docstring claims. It checks
that *some* fold was gated before any fit, not that *each* fold was gated before its own fit,
because the instrumentation never records which fold a fit belongs to. A mutant that gates only the
first fold writes **12 of 18** development rows for never-gated folds and passes **86 of 86** tests.

| # | Severity | Finding | Status |
|---|---|---|---|
| C1 | — | Gate compared values identical by construction | **CLOSED** |
| C2 | — | `ARMS.assert_parity` had zero reachable callers | **CLOSED** |
| C3 | — | Positional (textual) proof test | **CLOSED** for F4 |
| N1 | **MEDIUM** | The instrumented test's per-fold claim is not asserted; fit events carry no fold | open |
| N2 | LOW-MED | `assert_parity` reachability is conditional on `--arms`; now disclosed, not silent | accept-with-note |
| N3 | LOW | Report carries two similarly-named grouping keys; a reader can mistake one for the other | open |
| N4 | LOW | `T2.EXTRA_FEATURES` names a column the fit never names (count right, name invented) | open |
| — | unchanged | H1 (F10 test is a tautology) — **not in this fix's scope**, re-confirmed still open | open |
| — | PASS | Pin 07 intact, 55 of 55, still PRE-REVIEW; repo unmodified; nothing installed | clean |

---

# 1. Ground state (pin pass 2026-12-21T14:28:17Z–14:28:22Z)

Verified with the repo's own `validate_codepin`, which accepted
`948cc38bc3231cda28f48c2475166c7f424171cc2496b2155e5f3fba1e9d1d5f` and returned
`{'row_id': '01d7045a4a5c', 'addendum': '07'}`.

* **55 of 55 pinned files hash-match disk; 0 drifted, 0 missing.** `file_list_sha256` =
  `8150de84c7f388b8dae972df9d7b09f8a396b0b1c5108c6e0933163943554323`, matching the registry row.
* `extra.pre_review` is `True`; `extra.awaiting` is `["independent review", "lead stamp"]`.
  **Entry 07 remains PRE-REVIEW.**
* `git status` over `sentinel/models/chemtox`, `scripts/train`, `tests` and
  `docs/preregistration` is **empty**. Nothing in the repository was modified by the implementer or
  by me.
* All 8 staged files are 0644 and live outside the repository. I only read them; every execution in
  this review ran against copies in my scratchpad.

**Process point for the lead, not a defect:** **6 of the 8 staged files are in pin 07**
(`scripts/train/chemtox_round3_p1x.py`, `sentinel/models/chemtox/{parity,ladder,ladder_data,trident2_reimpl}.py`,
`tests/test_chemtox_round3_rereview_fixes.py`) and all six differ from their pinned sha. Installing
this tree therefore **breaks pin 07 by construction** and requires a code-pin entry 08 — the two new
files (`tests/test_chemtox_round3_f4_respec.py`, `scripts/eval/chemtox_round3_annotate_f4_and_mde.py`)
must be listed in it too. The 304 live development rows were produced under the **old** `parity.py`
and their vacuous gate reports are not retrospectively repaired by installing this.

---

# 2. Are the three findings closed, or relocated?

## 2.1 C2 — the pinned authority now has a production caller. **CLOSED.**

This is the one I was least willing to take on trust, because the previous version also had a call
site. I established it **without using the staged test file**: I loaded the staged runner, replaced
every fit with a recorder, replaced `registry` wholesale so no path could reach the real file,
redirected `RUN_ROOT` into a temp directory, and wrapped `ARMS.assert_parity` itself — the real one,
behaviour preserved — to record entry. Then I ran `main()` on `--track T7x --n-configs 1`.

The first four events of the production loop, verbatim from the recorder:

```
["GATE", "F0"]
["ASSERT_PARITY", ["p1_ladder_A2", "p1_ladder_A3", "p1_ladder_A4"]]
["FIT", "ladder_A3"]
["SCORE", null]
```

Totals for the run: **3 gate calls / 3 folds, 3 `ASSERT_PARITY` calls, 18 fits**,
`first_event_is_gate: true`, `any_fit_before_first_gate: false`, and **0** registry rows written for
a fold that had not been gated. Each `ASSERT_PARITY` call carried the real group
`["p1_ladder_A2", "p1_ladder_A3", "p1_ladder_A4"]`, assembled from realised row usage with nothing
assigned or monkeypatched into the plans.

So the pinned authority runs on the production path, not only in a test. The mechanism is sound:
`ArmPlan.as_record()` now returns `{"n_rows": self.n_used, "features": self.realised_columns, ...}`
— the arm's realised quantities — where the old one returned the offered count and one shared
literal column list.

**Denominator note.** 18 arm-by-fold realised counts, not 36: I ran one track (T7x, 6 arms × 3
folds). The coordinator's 36 is both tracks. Consistent, different denominator.

## 2.2 C1 — the gate measures the arms. **CLOSED**, including in its corrected form.

`plan_arm` now calls each arm's own construction through a single shared definition:
`LD.intervals_for_mode` for the five LADDER modes (new in `ladder_data.py`, and `prepare_ladder`
reads the same `LD.MODE_SWITCHES` table) and `T2.training_row_mask` for the comparator (new in
`trident2_reimpl.py`, and `fit_trident2` selects its rows through it). One definition, two readers.
An arm absent from `ARM_USAGE` raises rather than receiving a placeholder.

I checked the refactors are behaviour-preserving rather than assuming it, on a 200-row synthetic
frame, comparing the new path against the exact expressions it replaced:

| mode | `intervals_for_mode` | old inline `collapse_cells=(mode!="A1"), exact_only=(mode=="A0")` | row ids identical |
|---|---|---|---|
| A0 | 63 | 63 | yes |
| A1 | 200 | 200 | yes |
| A2 | 155 | 155 | yes |
| A3 | 155 | 155 | yes |
| A4 | 155 | 155 | yes |
| trident2 mask | 175 | 175 | yes |

**Finding 1's corrected form holds.** Determination §3 ¶6 overrode my original evidence: A0's
smaller row usage is the ablation, not a breach. On a 150-row fold the gate records A0 at **53
realised rows against 150 offered (share 0.3533)** while the candidate realises 121 — and **does not
refuse**. A0 sits in its own realised-usage group; A2/A3/A4 share one; A1 and trident2 have their
own. That is the behaviour the determination directs, and the figures are now recorded per arm
instead of the candidate's count copied six times.

## 2.3 C3 — the positional proof is gone. **CLOSED for F4**, with a scope caveat.

`test_f4_every_runner_calls_the_gate_before_fitting` is withdrawn, with a comment in its place
saying why and "Do not reinstate a grep here." Its replacements are an AST walk of each runner's
`for cell in cells:` loop comparing **statement positions** (a control-flow fact) and the
instrumented `main()` run. I scanned both staged test files: the only `.index(` / `read_text()`
survivals are `ast.parse(path.read_text())` (reading source to build the object), `kinds.index("fit")`
(indexing a list of recorded events), and a read of `BLOCKS_X_DECLARED.json` (data). The remaining
matches are docstrings and comments quoting the old pattern. **No textual proof of wiring survives
in the F4 scope.**

**Scope caveat, declared rather than silently dropped.** Clause 16 as quoted reads "*no further
textual proof of wiring is accepted in this project, in any workstream*". The staged tree still
contains textual order-proofs in other workstreams' tests, e.g.
`tests/test_orbit_testlook.py:459` (`src.index("skipped[cell_name]") < src.index("continue")`),
`tests/test_orbit_wqp_surface.py:319`, `tests/test_orbit_v2_builder.py:378`, and
`tests/test_litev2_stamp.py:362-366`. The implementer was commissioned for M4's F4 and I do not
read this as a failure of this fix. **I did not assess whether any of those is load-bearing** —
that is a separate sweep, and I flag it only so the clause is not assumed discharged project-wide.

---

# 3. The grouping refinement — probed hard, and it is **right**

This is the part nobody independent had looked at, and it is a fix to the lead's clause rather than
to my finding, so I built the adversarial case by hand rather than reading the implementer's.

**The merge case.** A fold of 80 rows, every row an exact LC50 in its own `test_id`, so there is
nothing for A3 to collapse and A1 — which never collapses — must consume exactly the same
observations. Measured:

| quantity | A1 | A3 |
|---|---|---|
| realised observations | 80 | 80 |
| realised row-id set identical | **yes** | |
| `usage_key()` | `obs80:4dc71a3ea4a93539` | `obs80:4dc71a3ea4a93539` — **equal** |
| realised columns | **41** | 39 |
| A1's extra columns | `endpoint__LC50`, `endpoint_kind` | — |
| `group_key()` | `…@solo:p1_ladder_A1` | `…@p1_ladder_A2+p1_ladder_A3+p1_ladder_A4` — **not equal** |

So the merge the lead feared does occur at the level of realised usage, and the two arms are kept
apart by the declaration label.

**What the lead's original clause would have done.** I called the pinned authority directly on the
two arms' realised records, which is what grouping on raw realised usage would have produced:

```
ArmError: feature sets differ across parity-bound entries: ['1338f4cf0970', 'b1aa6d8d821c']
({'p1_ladder_A1': '1338f4cf0970', 'p1_ladder_A3': 'b1aa6d8d821c'})
```

**The lead's own clause would have refused this fold**, over A1's endpoint one-hots, which are A1's
declared construction. The lead's self-diagnosis is confirmed empirically, not merely accepted.

**What the implementer's refinement does.** `PAR.parity_gate` on the same fold with the full
production arm list: **does not refuse**, and still calls the pinned authority over
`["p1_ladder_A2", "p1_ladder_A3", "p1_ladder_A4"]`. Grouping by realised usage *within what the
declaration binds* is both necessary (the merge is real) and sufficient (the bound group still gets
checked). I tried to break it and could not.

Two related properties I checked because the refinement creates them:

* **A mis-declaration cannot silence the check.** Marking A2 and A4 `published_form` would empty
  their group and reproduce `assert_parity_checked: []` exactly as the 286 live rows had it. The
  gate's post-condition refuses the fold instead. Confirmed by the staged test and by M3 below.
* **`EXPECTED_USAGE_GROUPS` is a declaration, so it can be wrong.** It currently asserts only that
  A2/A3/A4 co-consume, which my measurements support on every frame I tried. Nothing checks that the
  declaration is *complete* — adding a sixth ladder ablation that co-consumes with A3 and forgetting
  to declare it would leave it ungrouped and unchecked, silently. That is a known, bounded cost of
  any declarative list, and the arm list is in the same pin, so I raise it as a note rather than a
  finding.

---

# 4. Mutation check — planted by me, not read

Method: `rsync` of the repo into a scratch tree, the staged tree overlaid, each staged file's sha256
re-verified against its source after copying (8 of 8 identical). One fresh `copytree` per mutant,
each mutation an exact-string replacement with an **asserted occurrence count**, so a mutation that
silently did nothing cannot be scored as "the fix held", followed by `py_compile` and `compileall`.
No tree was `chmod`-ed to make it writable; the staged files are 0644 already.

**Instrument declaration.** The project's `pyproject.toml` sets `addopts = "-p no:cacheprovider -q"`
— the exact hazard of standing note `5571d47cb15e`, and the reason my previous review's counts came
from a rendering. Every count below is built from pytest's own `TestReport` objects collected in a
`pytest_runtest_logreport` hook, with `--override-ini=addopts=`, and includes both
`n_collected_items` and `n_reported_items` so a collection-time loss cannot hide. **No count in this
section was parsed from terminal output.**

**Denominators.** Unmutated staged tree: **86 collected, 86 reported, 86 passed, exit 0** (respec 28
+ rereview_fixes 16 + ladder 35 + foldleak 7). Untouched repo baseline, same harness: **59 collected,
59 reported, 59 passed** — reproducing my earlier figure and the determination's record that
MUT-F4-E2 survived it. The coordinator's "52 of 52" is a different file selection; mine is 59 for
the three-file set and 86 once the respec file is added.

| Mutant | What it undoes | Result | Tests that failed |
|---|---|---|---|
| **M1** `MUT-F4-E2-gate-after-fit-and-score` | the determination's named mutant: production gate block moved below the fit *and* the score | **KILLED** 84/86 | `test_the_gate_precedes_every_fit_in_the_production_loop_by_AST[path0-cells]`, `test_an_instrumented_run_of_main_calls_the_gate_before_any_fit` |
| **M2** `realised-usage-derivation-deleted` | `plan_arm` stops calling the arm's construction and returns the arm-independent placeholder | **KILLED** 80/86 | `test_plan_arm_derives_each_arms_realised_row_usage_not_a_placeholder`, `test_realised_usage_comes_from_the_arms_own_construction_code`, `test_each_arms_realised_columns_are_its_own_not_one_shared_literal`, `test_the_realised_usage_key_puts_A2_A3_A4_in_one_bound_group_unforced`, `test_A0s_smaller_realised_usage_is_not_a_parity_violation`, `test_the_mmoe_runners_frame_still_plans_without_the_ladder_cell_keys` |
| **M3** `declared-group-drift-refusal-removed` | the `if len(set(keys.values())) != 1:` refusal | **KILLED** 85/86 | `test_a_declared_group_member_whose_realised_usage_drifts_refuses_the_fold` |
| **M4** `only-the-first-fold-is-gated` *(mine, not commissioned)* | gates fold F0 only; F1 and F2 fit ungated | **SURVIVED 86/86** | none |
| **M5** `F10-fail-closed-removed` *(mine; re-plant of my earlier H1)* | `if got < want_min:` → `if False:` in `round3.build_universe` | **SURVIVED 86/86** | none |

I did not stop at the pass/fail of the suite. For each mutant I also measured what the program did:

* **M1 really is the defect it claims to be.** Instrumented run of the mutant's own `main()`:
  first events `["FIT","ladder_A3"], ["SCORE",null], ["GATE","F0"]`, with
  `any_fit_before_first_gate: true`. The fit and the score precede the gate, and the suite catches
  it. C3's replacement works on the mutant the determination names.
* **M3 is killed by the test, but the fold is still refused without the deleted check.** I drifted
  A2's realised usage (97 → 90 observations) on both trees. The staged tree refuses with
  *"declared to consume the SAME realised rows and do not — realised observations
  {'p1_ladder_A2': 90, 'p1_ladder_A3': 97, 'p1_ladder_A4': 97}"*. The M3 tree **also refuses**, via
  the post-condition: *"…are declared parity-bound and share realised usage …, but the pinned
  ARMS.assert_parity was not called over them."* The kill is on the message, and the safety property
  is held by a second independent guard. That is defence in depth and I report it as a strength,
  stated precisely rather than as a bare kill.

---

# 5. N1 (MEDIUM) — the behavioural test does not assert per-fold what it claims

`test_an_instrumented_run_of_main_calls_the_gate_before_any_fit` says it "asserts, per fold, that no
fit, prediction or score happened before that fold's gate call". Its actual assertion is:

```python
    gated: set[str] = set()
    for ev in rec.events:
        if ev[0] == "gate":
            gated.add(ev[1])
        elif ev[0] in ("fit", "score"):
            assert gated, f"{ev} ran before any fold was gated"
```

`assert gated` is true as soon as **any** fold has been gated. It cannot be per-fold, because the
recorder never captures the fold on a fit: `rec.add("fit", f"ladder_{kw.get('mode')}", kw.get("mode"))`
at line 240 and `rec.add("score", None)` at line 258 record the mode and nothing else. The AST test
does not cover the gap either — it compares statement positions, not the guard condition.

M4 demonstrates the consequence end to end. Guard changed to
`if fname not in parity_done and not parity_done:`; instrumented run of the mutant's `main()`:

| | staged | M4 |
|---|---|---|
| gate calls | 3 | **1** |
| distinct folds gated | F0, F1, F2 | **F0 only** |
| fits | 18 | 18 |
| `ASSERT_PARITY` runs | 3 | **1** |
| arm-by-fold realised counts recorded | 18 | **6** |
| **development rows written for a never-gated fold** | **0** | **12 of 18** (6 arms × F1, F2) |
| suite | 86/86 | **86/86 — survives** |

Twelve of eighteen cells are fitted, scored and registered with no parity gate having run on their
fold, and every test passes. M4 is a synthetic guard change, and I am not alleging the staged code
has this defect — it demonstrably does not. The finding is about the **test's strength**: the one
check that is supposed to establish per-fold ordering behaviourally does not, and its own docstring
overstates it. Given that F4's history is three fixes defeated by tests that did not check what they
said, this matters more here than it would elsewhere.

**Fix, which is small:** record the fold on fit and score events — the fold name is in scope at both
call sites — and assert `ev_fold in gated` rather than `gated`. Re-check against M4, reproducible
from §4.

# 6. Smaller points

**N2 (LOW-MED) — `assert_parity` reachability depends on `--arms`.** `--arms` accepts any subset of
`ARM_LIST`. Measured on one fold:

| `--arms` | groups the pinned authority ran over | disclosure present |
|---|---|---|
| A3 + A0 | **0** | yes |
| A3 + A2 | 1 | no |
| full default list (6 arms) | 1 | no |

A legal two-arm selection can still produce `assert_parity_checked: []`. This is now **disclosed in
words** — `assert_parity_not_run_because` states that the report "is not evidence that parity held
between arms" — which is a materially better state than the 286 silent rows, and the default list
does call it. I accept it with the note that the lead may want `--arms` to require at least two
members of a declared group for a non-descriptive run.

**N3 (LOW) — two similarly-named grouping keys in one report.** `realised_usage_groups` is keyed on
raw realised usage; `assert_parity_groups` / `assert_parity_checked` are keyed on realised usage
*within the declaration*. On my merge-case fold `realised_usage_groups` shows **all six arms in one
group** while the pinned authority ran over three. Both are correct and the code is clear, but a
registry reader sees field names only. Suggest renaming to `realised_usage_groups_reported_only` or
adding a one-line note in the report that it is not the grouping key.

**N4 (LOW) — `T2.EXTRA_FEATURES` names a column the fit never names.** `fit_trident2` appends one
unnamed column via `np.hstack([Xr, dur[:, None]])`; `EXTRA_FEATURES = ("log10_duration_h",)` invents
a name for it, which its own comment says is there to avoid "restating the code". The **count** is
right — I measured the gate's `realised_n_columns` at 40 against a true design width of 40 — and
trident2 is `published_form`, so its realised columns are never compared by the pinned authority.
Harmless today; it becomes a restatement the moment anyone changes the design width.

**Unchanged and out of scope: H1, the F10 test.** M5 re-plants my earlier mutant on the staged tree:
deleting F10's fail-closed entirely leaves **86 of 86** passing. `test_f10_every_subtraction_fails_closed_on_a_degenerate_join`
still reimplements the loop in the test body and greps `inspect.getsource(R3.build_universe)` for
`"review F10"` and `"silent no-op"`. F10 was not in this fix's scope and the implementer was not
asked for it; I re-measured only so the lead knows it is still open after the F4 work, not closed by
association.

**The annotation script.** `scripts/eval/chemtox_round3_annotate_f4_and_mde.py` is new, is not in
pin 07, and calls `registry.log_result` at two sites. I did **not** run it, even with `--dry-run`,
because writing registry rows is not mine to do. Its stated design — measure the counts from the
live registry at run time, annotate the 304 rows append-only rather than rewriting them — is the
right shape for the erratum. It needs its own review before it is run; I am not providing one here.

---

# 7. Declared limitations on my own checks

Cheap for the lead to close, and stated so that none of them wears a confidence it has not earned.

1. **Synthetic frames only.** Every probe ran on generated frames (80–200 rows). I did **not** run
   the gate against the real T7x/T8x training sides, because that needs the live data path and the
   coordinator's constraints rule out a fit. The merge case in particular is a *constructed*
   degenerate fold; I have not established that a no-bracket fold occurs in the real T7x/T8x data.
   The refinement is correct either way, but its necessity on real folds is unmeasured.
2. **One track, one config.** The instrumented `main()` ran `--track T7x --n-configs 1`, giving 18
   cells and 18 arm-by-fold realised counts. I did not run T8x and so did not reproduce the
   coordinator's 36-count figure myself; I reproduced half of it and the halves should be symmetric.
3. **I did not verify the claim that realised counts match `extra.detail` from the real fits.** The
   coordinator states all 36 match. My instrumented run stubs the fits, so it measures the gate's
   derivation and the call order, not agreement with a real fit's reported observation count. What I
   did verify is the mechanism that would make them agree: `intervals_for_mode` and
   `training_row_mask` are the single definitions both the gate and the fit now read, and their
   outputs are identical to the expressions they replaced on five modes plus the comparator mask.
   **Closing this properly needs one real fold's fit compared against its gate report.**
4. **`chemtox_mmoe2.py` is unchanged and unstaged.** It satisfies the new AST test and plans
   correctly through `_mmoe_usage`, but its single published-form arm means the pinned authority
   still never runs there, by construction. I verified the single-arm report now carries the
   explicit "not evidence that parity held" disclosure. I did **not** instrument `mmoe2.main()`.
5. **Clause 16 beyond chemtox** — §2.3. I located textual order-proofs in four other workstreams'
   test files but did not assess whether any is load-bearing.
6. **The 304 live rows** carry the old vacuous gate reports. I did not re-examine them in this pass
   beyond confirming that installing the staged tree does not alter them.
7. **`EXPECTED_USAGE_GROUPS` completeness** is a declaration I checked for correctness, not for
   completeness — see §3.

---

# 8. What I would require before installing

1. **N1**: record the fold on fit/score events in the instrumented test and assert per-fold.
   Re-check against M4.
2. **Code-pin entry 08** listing all 8 staged files, registered *before* the first run under them —
   6 of 8 are pinned by 07 and installing invalidates it.
3. **Limitation 3**: one real fold, gate report against `extra.detail`, to close the agreement claim
   by measurement rather than by mechanism.
4. **N3** and **N4**: a rename and a comment; neither blocks.
5. Decide **N2** — whether `--arms` may legally produce a run with no pinned check.

## What is good, and should be said

The three CRITICAL findings are genuinely closed, and closed at the root rather than at the symptom:
the gate now asks each arm's own code what it will consume, through one definition that the fit also
reads, so the class of defect — a certificate derived independently of the thing certified — is gone
rather than patched. The withdrawn grep has a comment in its place telling the next author not to
reinstate it. The post-condition that refuses a fold the gate has not actually checked is the right
instinct and it caught M3 on its own. And the refinement to the lead's clause is correct, necessary,
and was reasoned out rather than guessed — I tried to break it on the exact case the lead named and
it held.

---

**Reviewer's note on method.** Pin hashes were computed 2026-12-21T14:28:17Z–14:28:22Z, after every
other measurement, and the verdict was written immediately after. Test counts come from pytest
`TestReport` objects with `addopts` overridden, never from terminal text; where any check reads
another tool's rendering it is declared in §7. All execution ran in scratch copies under
`/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/f4/`, CPU
only at 4 threads and `nice 10`, with `CUDA_VISIBLE_DEVICES=""`; no GPU was acquired and GPU 2 was
never addressed. Nothing was installed, no registry row was written, no fit and no look was run, no
pinned file was touched, and code-pin 07 stands at 55 of 55, PRE-REVIEW. Disk at completion: 123 GB
free against the 65 GB floor. This file is the only thing this review wrote, staged 0664 and
unstamped.
