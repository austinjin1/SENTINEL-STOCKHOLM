# Erratum 02 to the re-issue 03 ruling (stamp row `44f926b07868`), 2026-12-16: §2 and §3 were both wrong

**The third independent review of addendum 07 challenged two of the lead's stamped statistical rulings. It is right
about both, and the lead has confirmed both by its own measurement.** §2 withdrew a hedge that was correct. §3
reported as a defect a form that is correct for this statistic. Both are corrected here; neither moves a verdict.

Every figure below is the lead's own, measured with a script under `-B -I`, not taken from the review.

## 1. §3 is WITHDRAWN: `icc²` is correct, and the ruling read the body without the docstring

1. **The design effect `1 + icc²(n̄ − 1)` is right for this statistic.** The averaged quantity is
   `D = e_A² − e_B²` — *squared* errors. For two standard normals correlated at `icc`,
   `Cov(a_i², a_j²) = 2·icc²` and `Var(a_i²) = 2`, so the within-unit correlation of the averaged quantity is
   **`icc²`, not `icc`**. The conventional `1 + icc(n̄ − 1)` is the design effect for averaging the *errors*, which
   is not what this statistic averages.

Monte Carlo, 40 units of 20 rows, `icc = 0.5`, `ρ = 0.9`, 40,000 replications, by the lead:

| | design effect |
|---|---|
| **Monte Carlo** | **5.7275** |
| implementation (`icc²`) | **5.7500** — 0.4 % high |
| "conventional" (`icc`) | 10.5000 — **83 % high** |

2. **So §3.5's "anti-conservative" is withdrawn, and §3.7's bar is withdrawn with it.** The icc-0.5 figures 0.0340
   and 0.0348 are the conventional quantity *for this statistic* and need no annotation and no restriction. They may
   be presented and may support a bar like any other correctly computed figure.
3. **§3.6 stands and is the only part of §3 that survives:** `mde_closed_form` does not call `design_effect`, and
   the two forms coincide at `icc ∈ {0, 1}`, so the binding endpoint was never affected either way.
4. **How the error was made, stated exactly.** The module's docstring says, forty lines above the function:
   *"Note the design effect carries `icc**2`, not `icc`: the statistic is built from squared errors…"* — with the
   covariance identity spelled out. **The lead read the function body and not the docstring**, then reported as a
   new finding the thing the author had already explained. The review's own phrasing is adopted: *the ruling read
   the function but not its docstring, which is the ruling's own Lesson pointed the other way.*

## 2. §2 is CORRECTED: "exact" is wrong, and re-issue 03's hedge was right

5. **Re-issue 03 wrote "the icc-1.0 MDE is a close approximation rather than exact." The lead withdrew that hedge.
   The hedge was correct and the withdrawal is now withdrawn.** What is exact and what is not:

| | status |
|---|---|
| the variance sum `Σ_u n_u(1 + icc²(n_u − 1))` for **unequal** unit sizes | **exact** — §2's actual finding, and it stands |
| `mde_closed_form` reproducing that closed form | **exact** — what §2's table tested |
| the **MDE** as a bound on `RMSE_A − RMSE_B` | **approximate** — the delta-method step |

6. **The delta step is stated in the same docstring:** *"the delta-method step `RMSE_A − RMSE_B ≈ (MSE_A − MSE_B)/(2s)`"*.
   §2's table compared the function against the hand formula and against a mean-size approximation — **it verified
   that the implementation computes its own closed form, which was never in doubt, and never once compared the
   closed form to the statistic it bounds.** A check that cannot fail is not a check.
7. **The demonstration row is the row where the claim breaks hardest.** §2's table used `439 × 1 + 1 × 500` to show
   a −91.055 % error in the mean-size approximation. Measured against Monte Carlo at that same size vector:

| size vector | icc | closed form | Monte Carlo | closed form error |
|---|---|---|---|---|
| 439 × 1 + 1 × 500 | 1.0 | 0.546376 | 0.455674 | **+19.9 %** |
| 439 × 1 + 1 × 500 | 0.5 | 0.274720 | 0.241924 | **+13.6 %** |
| 40 × 20 (balanced) | 1.0 | 0.162097 | 0.163240 | −0.7 %, within MC error |
| 40 × 20 (balanced) | 0.0 | 0.036246 | 0.036133 | +0.3 %, within MC error |

   **The figure the lead used to prove exactness is computed inside the approximation, on the one vector where the
   approximation is 20 % out.** The −91.055 % remains a true statement about the mean-size approximation; it is not
   evidence of exactness.

## 3. What it costs: 0.72 % and 0.21 %, in the conservative direction — the bar holds

The review measured only the extreme synthetic vector. **The lead measured the real blocks**, reading only the unit
key and the exactness mask — the same two columns `chemtox_round3_declare_blocks_x.py` already reads and declares
label-free. No target, no prediction, no score was read, and no block was redrawn or re-declared.

| | exact rows | units | n̄ | largest unit | icc | closed form | Monte Carlo (±95 %) | error | clears 0.05 |
|---|---|---|---|---|---|---|---|---|---|
| **T7x** | 1,360 | 459 | 2.963 | 3 rows = **0.22 %** | 1.0 | **0.047961** | 0.047616 ±0.000738 | **+0.72 %** | **both** |
| **T7x** | | | | | 0.5 | 0.033980 | 0.033716 ±0.000522 | +0.78 % | both |
| **T8x** | 1,301 | 438 | 2.970 | 3 rows = **0.23 %** | 1.0 | **0.049091** | 0.048989 ±0.000759 | **+0.21 %** | **both** |
| **T8x** | | | | | 0.5 | 0.034762 | 0.034493 ±0.000535 | +0.78 % | both |

8. **The approximation is conservative here: the closed form reports a LARGER MDE than the truth.** Correcting for
   it would widen T8x's thin margin, not close it. Both blocks clear the committed effect of 0.05 on the closed
   form *and* on the Monte Carlo.
9. **§2's conclusion therefore survives in full: S2(a)'s bar has a valid basis of 0.0480 for T7x and 0.0491 for
   T8x.** Only the word "exact" fails, and it is replaced by **"a close approximation, conservative by under 1 % on
   these blocks, measured"** — which is re-issue 03's own wording plus the number it lacked.
10. **Why these blocks are so near-exact, and why that is not a general licence:** the maximum unit holds **three
    rows**, 0.22 % of the block. The module's docstring warns that a T1/T6 hold-out unit holds about 10 % of its
    universe's rows; **at that skew the error is 14–20 %, as the table in §2 above shows.** The bound stays a close
    approximation on T7x/T8x and must be re-measured, not assumed, on any block with a dominant unit.

## 4. The hard-coded MDEs: the field name says "realised" and the value is the withdrawn one

11. **`scripts/train/chemtox_round3_p1x.py:354` writes `"block_mde_icc1_realised": (0.0479 if track == "T7x" else 0.0489)`.**
    Those are the **equal-k** figures that re-issue 03 explicitly withdrew; the realised figures are 0.0480 and
    0.0491, and `BLOCKS_X_DECLARED.json` records the withdrawn pair under the honest key
    `mde_icc1_as_stamped_equal_k`. **The defect is not the 0.0001: it is that a key named `realised` carries the
    figure that was withdrawn**, so a reader querying the rows for the realised MDE is served the superseded one.
12. **No verdict moves and nothing is rescored.** The effects in the kill-rule-2 determination run −0.0994 to
    −0.3164, two to six times the MDE either way, and that determination quoted 0.0480/0.0491 correctly. **This is a
    row-disclosure defect of exactly the kind the Sonde counts rows carried**, on 154 T7x and 150 T8x live rows.
13. **Remedy, and it is not a re-run:** the constant is replaced by a read of `BLOCKS_X_DECLARED.json` under its
    own addendum, test and review, and **the 304 existing rows are annotated, not rewritten**, because they are
    pre-review development rows whose values are unaffected. No look may be taken while the key is wrong.

## 5. Scope of this erratum

14. **Everything else in the ruling stands unchanged** — §1 (blocks accepted as declared), §4 (labels rest on
    published comparators), §5's stamp of re-issue 03, the three missing comparators, P(label) 0.20 and the
    committed effect of 0.05. **The three CRITICAL F4 findings and the parity gate are not ruled on here**; they
    are a determination on the review itself, and until it issues, **no final selection, no seeds-for-the-look, no
    FREEZE and no look.**

## Lesson

**The ruling's own Lesson was "an author's account of its own weakness is evidence to test, not a finding to
adopt."** It then tested that account against the implementation's *arithmetic* instead of against the *statistic*,
and so confirmed the one thing that could not be false. The author's hedge was right, the author's `icc²` was
right, and the author had written the reason for both in the docstring immediately above the code the lead read.
**Testing an author's self-criticism means testing the claim it is about, not the code it is written beside** — and
when a module explains itself, the explanation is part of the evidence, not commentary on it.
