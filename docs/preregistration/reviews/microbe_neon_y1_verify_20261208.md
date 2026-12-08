# Verification: the Y-1 fix under NEON pin `fdc37cc47896` (against `microbe_neon_bfix_recheck_20261208.md`)

**Date:** 2026-12-08, 21:03–21:15Z.
**Reviewer:** the independent Claude agent that wrote the NEON B-fix re-check, which raised Y-1.
**Mode:** read-only.
- No file was edited except this one, and no registry row was written.
- Nothing was fitted on real data. One read-only check loaded real pinned states and predicted their own domain's development rows; its output went to scratch only.
- Synthetic states were fitted in scratch sandboxes only.
- No NEON test-block row and no England label was read.
- Every run was one at a time, at 4 threads, `nice -n 15`, `python -B`, with no pytest cache.

## Verdict: **PASS**

Y-1 is fixed as asked. The pre-claim writers' exercise now accepts correct float32 writers, including on the real states that `cdd7cd0b6970` refused, and it still refuses a 1e-3 error.

## What was checked

| Check | Result |
|---|---|
| Only `prefit_look.py`, its test and the pin script differ from `cdd7cd0b6970` | **yes** |
| The new regression test averages float32 members into an ensemble against a float64 rehearsal table, and passes | **yes** |
| The test fails on `cdd7cd0b6970` | **yes**, with the Y-1 refusal itself |
| A 1e-3 shift is still refused | **yes**: in the test, on the real-shaped synthetic run, and with teeth (a mutant without the refusal fails the test) |
| `prefit_extra.py` is untouched | **yes**: `1e1d3e16…` in both pins and in the tree |
| Nothing else changed | **yes** |

### The pin

- **`fdc37cc47896`** (`microbe_round3/code_pin`, 12:52:20Z):
  - `pre_review` true;
  - `supersedes` "`cdd7cd0b6970` (B-1..B-5); `42b79eca904d`";
  - `fixes` adds Y-1.
- **Contents:** 33 files, all equal to the working tree at 21:03Z. The data pins equal those of `cdd7cd0b6970`.
- **Changed** (unified diffs against my hash-checked copies of the `cdd7cd0b6970` files):

  | File | Before | After |
  |---|---|---|
  | `sentinel/models/microbe/prefit_look.py` | `3c9b38ef…` | `9430aa65…` |
  | `tests/test_microbe_prefit_look.py` | `1a18fc1e…` | `a82f2616…` |
  | `scripts/eval/microbe_code_pin.py` | `da91ba0e…` | `9b68ac7f…` |

- **Unchanged:** every other file, including every R2 module and `prefit_extra.py`. The extra states' code tie (B-3) therefore holds.

### The fix (`prefit_look.py`, `rehearse_writers` only)

- `compare` refuses a different NaN pattern on its own ("missing values differ").
- It then compares the values with `oof_gap(b, a)`, the stamped B-4 bound: per value, 1e-5 + 128 float32 ulps of the rehearsal's value. A value outside it is refused, "beyond the B-4 bound".
- The writers' report gains `max_share_of_b4_bound`.
- The docstring states why: float32 members are averaged in float32 by the writer, and in float64 from a rehearsal table that also holds float64 units.
- Nothing else in the file changed. `TOL_CLOSED` (1e-9) still governs the comparison with the closed rehearsal.

### The regression test: `test_y1_the_writers_are_compared_with_the_stamped_b4_bound`

**What it does.**
- It makes every member's predictions float32 (`predict_state` cast).
- It casts the rehearsal table's values to float64, as a mixed table is.
- It runs the writers on `ens_ridge_clr+global_mean` with `ridge_clr` as a comparator.

**What it checks.**
- The writers are accepted.
- The written ensemble is float32.
- `0 < max_share_of_b4_bound ≤ 1`. So the float32-versus-float64 gap is really exercised, not zero by accident.
- A 1e-3 shift on every seed is refused, with "B-4 bound".

**Runs** (scratch copies of the current tree for the second and third):

| Code | `test_y1` | Evidence |
|---|---|---|
| current tree (`fdc37cc47896`) | **passes** | with the other 13 tests: 14 passed, exit 0 |
| `cdd7cd0b6970`'s `prefit_look.py` | **fails** | `PrefitCheckError: B-2: 2 written frames differ` for the correct float32 ensemble, which is exactly Y-1 |
| current, with the new refusal disabled | **fails** | `DID NOT RAISE PrefitCheckError`, so the 1e-3 check has teeth |

### The real case that `cdd7cd0b6970` refused (read-only)

- **The setup.** D01 `P:timeout` pinned states of the frozen candidate `ens_ridge_v4clr+xgb_v4clr`, with `xgb_clr`, `ens_ridge_clr+xgb_clr` and `global_mean`. Development rows only. The rehearsal table is float64.
- **The result:**
  - **accepted**, 16 frames, with a largest share of the bound of **0.0072**;
  - the gaps are those measured for Y-1 (up to 9.5e-7, 6.7 float32 ulps), now far inside the bound;
  - under `cdd7cd0b6970` the same case was refused, with 9 frames.

### The synthetic exercise against the pinned code

The setup:
- the GEO branch: a stochastic G candidate, the tier-0 role filled by two models, and a stochastic genus reference;
- WA-PLS extra baselines in G and P;
- a mixed-seed P ensemble.

The clean run is **accepted**: 22 frames, largest share 0.0069.

Six writer faults at 1e-3 are **all refused**:
- a G seed shift;
- a G seed swap;
- a G extra-baseline shift;
- a GEO writer crash;
- a P mixed-ensemble seed shift;
- a P extra-baseline shift.

The ulp counts in the refusal messages are large near zero references. The decision rests on the share of the bound, as the B-fix re-check notes for B-4.

## Notes (unchanged, non-blocking)

- **Earlier recommendations.** N-1 to N-9 of the B-fix re-check stand.
  - N-1, the repo test of the GEO branch, is still open. The synthetic run above covers it in scratch.
  - So is N-6: there is a margin of about 2× near zero on the ridge OOF comparison.
- **The pre-fit lanes.** As in N-8, the main lanes record the pin of their process start.
  - Jobs started before the 12:51:50Z edit wrote 39 more units under `cdd7cd0b6970`: G 14, P:reserve 13 and P:timeout 12, between 12:51 and 14:35Z.
  - Every R2 module and `prefit_extra.py` are identical in both pins, so those ties are true.
  - Later jobs run under `fdc37cc47896`.
  - The three extra parts are complete: 190, 190 and 152 units. There is no closure yet.

Scratch: `/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/y1/`.
