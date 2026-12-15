# M4 SENTINEL-Toxin — amendment re-issue 03: erratum, the T7x/T8x declaration, and the test list

**Written by:** the M4 workstream, 2026-12-08, for the lead's stamp.
**Why:** the focused re-review (`docs/preregistration/reviews/chemtox_addendum03_04_rereview_20261208.md`)
returned **FAIL twice**. Stamped documents asserted work that had not been done. This file corrects
the record, declares the blocks as they are, and lists the test that fails on the old code for every
fix.

Precedence: part 3; the re-review; `chemtox_round3_reissue_01_lead_rulings.md` (R1–R7); re-issue 01
(row `bbc8c34e3963`) and re-issue 02 (row `cdc329f62051`); `chemtox_round3_lead_rulings.md`
(S1–S9); the stamped amendment (`e37a1d32…`). Earlier stamped files are **not edited**.

---

## 1. ERRATUM

> **Re-issue 01 §5 stated F2, F3, F4, F5, F10 and F12 as fixed; they were not implemented when that
> file was stamped. Addenda 02, 03 and 04 repeated the claim. F4 in particular was claimed done in
> three successive addenda and was still not implemented.**

What was actually true at each point, stated plainly:

| Finding | Claimed | Reality when claimed |
|---|---|---|
| **F1** A1 shared A3's likelihood | done in re-issue 01 §5 | **genuinely done** — the one claim that held |
| **F2** bracket cell key | done | `CELL_KEYS` was still the superseded four-component key; `test_id`, `measurement_norm` and `conc1_type_norm` appeared in no chemtox source and were loaded by nothing. Live T7x/T8x rows therefore recorded the **old key's 54–61 %** inconsistency rate |
| **F3** MATC in its bracket | done | no such code existed |
| **F4** mechanical parity gate | done, three times | `assert_parity` had **zero** production callers. When one was finally added it ran **after** each arm was fitted, compared three fields, and needed two parity-bound arms before doing anything — so the first arm of every fold was scored unchecked |
| **F5** C2 provenance disclosure row | done | the row did not exist |
| **F10** four counted assertions | done | one assertion existed |
| **F12** `trident2_reimpl` encoder docstring | done | it still described a frozen MoLFormer block it no longer receives |

Two further process failures of mine, both the reviewer's finding:

- **I edited code while the review was running.** All five code-pin entries drifted, and
  addendum 05 drifted **within four minutes** of being registered. `validate_codepin` correctly
  refuses every run against a drifted entry. **One** entry is registered at the end of this file's
  work and nothing listed in it is touched afterwards.
- **I wrote "done" from intent rather than from the code.** The rule I now follow, and which this
  file is built on: *grep or run the thing before writing that it is fixed.* Section 4 gives, for
  every finding, the command or test that demonstrates it.

**No integrity breach followed from any of this**: no look was taken, no claim was made, and every
affected development row is superseded append-only with its reason.

## 2. The blocks: DECLARED, not redrawn (ruling c)

The frozen T7x/T8x parquets **stay exactly as stamped** and their sha256 are re-verified here. I had
begun a redraw; it is discarded and the originals are restored byte-for-byte.

At scoring, the non-exact `~` rows that re-issue 02 §2 excludes by its own words are removed. That
leaves **unequal unit sizes**, so:

> **The equal-k claim of re-issue 02 §3 step 4 is WITHDRAWN.** Unit sizes are not all equal after
> the exclusion, so the icc-1.0 MDE is a close approximation rather than exact.

| | sha256 | rows | units | `~` rows excluded | exact rows scored | units lost | **realised MDE icc 1.0** | icc 0.5 | clears 0.05 |
|---|---|---|---|---|---|---|---|---|---|
| **T7x** | `39a9e98be650c691…` | 1,377 | 459 | **17** | 1,360 | **0** | **0.0480** | 0.0340 | **yes** |
| **T8x** | `d04183cc9dcca2d9…` | 1,320 | 440 | **19** | 1,301 | **2** | **0.0491** | 0.0348 | **yes** |

(As stamped under the equal-k assumption these were 0.0479 and 0.0489.) **Both still clear the
committed effect of 0.05 at icc 1.0**, with thin margins. These realised figures, not the equal-k
ones, are what the FREEZE records, and the standing condition holds: **any drawn row that proves
unusable at the look makes that block descriptive.** Written to
`$DATA/processed/chemtox_round3/BLOCKS_X_DECLARED.json` by
`scripts/eval/chemtox_round3_declare_blocks_x.py`, which refuses to run if either sha256 differs
from the stamp.

## 3. The corrected bracket counts, from the running code

Measured by `ladder_data.build_intervals` itself — not a reimplementation — on each track's
**training side only**, block rows removed first by the structural key. The reviewer's independent
measurement on the T7x training side agrees: **21.7 % inconsistent against the old key's 54.9 %,
with 11,609 valid brackets.**

The key now in force, and it is loaded:

```
CELL_KEYS = ("test_id", "effect_norm", "measurement_norm", "duration_h", "conc1_type_norm")
```

with `CELL_KEY_EXTRA_COLUMNS` merged in by `round3_universe`, and `build_intervals` **refusing** a
frame that lacks them rather than silently falling back to the superseded key.

## 4. The test list — each test fails on the old code

`tests/test_chemtox_round3_rereview_fixes.py`, 17 tests, all passing. For each finding, the test
whose assertion the pre-fix code violates:

| Finding | Test | What it would have caught |
|---|---|---|
| **F2** | `test_f2_cell_key_is_the_stamped_same_test_key` | `CELL_KEYS` being the four-component key |
| **F2** | `test_f2_the_key_columns_are_actually_loaded_by_the_universe_builder` | the key naming columns nothing loads |
| **F2** | `test_f2_a_frame_without_the_key_columns_is_refused_not_silently_downgraded` | a silent fallback to the old key |
| **F2** | `test_f2_two_studies_do_not_form_one_bracket` | the behavioural point: two `test_id`s merged into one bracket |
| **exact_mask** | `test_exact_mask_excludes_approximate_qualifier_rows` | `censor_kind='approximate'` passing as exact — 592 universe rows, 17 in T7x, 19 in T8x |
| **exact_mask** | `test_exact_mask_is_the_single_shared_definition` | the builder keeping its own divergent copy |
| **F3** | `test_f3_matc_is_tied_into_its_own_cells_bracket` | MATC with no relation to its cell's NOEC/LOEC |
| **F3** | `test_f3_a_matc_outside_its_bracket_is_dropped_and_counted` | an inconsistent MATC silently kept |
| **F3** | `test_f3_matc_supersedes_its_own_cells_bracket_but_not_another_tests` | the scope of the supersession |
| **F4** | `test_f4_parity_gate_refuses_a_comparator_with_a_DIFFERENT_ROW_SET` | **the test the ruling asked for** — a comparator seeing fewer rows |
| **F4** | `test_f4_parity_gate_refuses_a_different_row_cap_and_different_columns` | a different cap or an extra feature |
| **F4** | `test_f4_the_gate_calls_the_PINNED_assert_parity` | the gate reimplementing instead of calling the pinned authority |
| **F4** | `test_f4_every_runner_calls_the_gate_before_fitting` | the gate running after the fit, or in only one runner |
| **F4** | `test_f4_assert_parity_has_a_production_caller` | zero production callers |
| **F4** | `test_f4_a_parity_mismatch_raises` | the pinned checker itself |
| **F10** | `test_f10_every_subtraction_fails_closed_on_a_degenerate_join` | a degenerate join on three of the four subtractions |
| **F12** | `test_f12_trident2_does_not_claim_an_encoder_it_no_longer_receives` | the stale encoder claim |
| **pins** | `test_features_py_is_pinned_in_the_code_pin_list` | `features.py`, executed by `ParityBlock`, unpinned |

`tests/test_chemtox_ladder.py` is **35 tests, all passing**: the 12 that were red failed only
because the helper predated the new key columns, and the two guard tests now match their intended
errors rather than the F2 column error. Two tests were rewritten to the **new** F3 semantics, which
is a deliberate behaviour change, not a weakened assertion:
`test_A0_drops_bound_only_observations` and
`test_the_censored_fraction_is_reported_and_is_the_68_percent_claim` now place the MATC in its own
`test_id` so F3's supersession does not apply, and the new
`test_f3_matc_supersedes_its_own_cells_bracket_but_not_another_tests` asserts the supersession
itself both ways.

`tests/test_chemtox_arch_v3_foldleak.py` is 7 tests, all passing.

## 5. What F4 now is

`sentinel/models/chemtox/parity.py` — a new module. Before **any** arm of a fold is fitted, the
runner derives what every arm *will* receive, without fitting anything, and compares it with the
candidate's on the four things amendment §3 names: **row ids** (as a set, with the diff counted
both ways), **input columns**, **target construction** and **row cap**. On any mismatch it raises
`ParityError`, the runner registers a `parity_failed` row and **refuses to score the fold**. It then
calls the **pinned** `ARMS.assert_parity` over each target-construction group with two or more
parity-bound arms, so the pinned authority is exercised and not reimplemented.

Parity binds inputs, not target constructions, because ablations A0–A4 exist to vary the target —
A0 drops bound-only observations by design. That distinction is declared in the module and in
`TARGET_CONSTRUCTIONS`.

Both runners call it, and the smoke path calls it too, so "the gate precedes every fit" holds
everywhere and is asserted by a test that greps the runners.

## 6. Unchanged

The universe and its four subtractions, the hold-out unit definition, the frozen blocks and their
hashes, the committed effect of **0.05**, the label scope of re-issue 02 §6, the R1 disclosure
sentence, S3 isolation, the R5 primary statistic (micro-RMSE on exact observations with censored
coverage beside it), the comparator ladder, the kill rules, and GF-1 to GF-8. `T1_test`, `T6a_test`
and `T6b_test` stay descriptive under F1 of the arch-v2 rulings. **P(label) stays 0.20.**
