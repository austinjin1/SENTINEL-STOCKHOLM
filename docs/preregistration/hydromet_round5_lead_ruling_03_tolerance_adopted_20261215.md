# M6 SENTINEL-Hydro, round 5: lead ruling 03 — the reproduction tolerance is adopted (2026-12-15)

**The distribution is in, all three conditions are met, and the tolerance is ADOPTED.** It is also the first time
tonight that a calibrated threshold caught a defect that the single-observation threshold would have hidden — in
the opposite direction from the one anyone was looking.

## 1. The affected endpoint varies by fold — decisively, and none is affected on both

| fold | `temp_c_mean` max abs Δ / RMS | `temp_c_7dadm` max abs Δ / RMS | affected |
|---|---|---|---|
| R1 northeast | 0.0261679 / 0.000953 | **0** / 0 | tw only |
| R2 southeast | **0** / 0 | 0.0570259 / 0.013895 | **d7 only** |
| R3 midwest | 0.110889 / 0.007591 | **0** / 0 | tw only |
| R4 plains/texas | **0** / 0 | **0** / 0 | neither |
| R5 southwest | 0.0925627 / 0.004870 | **0** / 0 | tw only |
| R6 pacific | **0** / 0 | **0** / 0 | neither |

1. **Three folds tw, one d7, two neither, none both.** `temp_c_mean` reproduced bit-exactly in 3 of 6,
   `temp_c_7dadm` in 5 of 6, masks identical throughout.
2. **The non-determinism is general and there is no structural rule to write.** Round 4's weighted-rows hypothesis
   is contradicted **in both directions**: the weighted member's endpoint reproduced exactly in five folds of six,
   while the unweighted direct member failed in three. Ruling 02's disproof is confirmed on a distribution rather
   than a single fold.

## 2. The finding that vindicates calibrating from a distribution

3. **The old `d7` tolerance was ALSO too tight.** R4-D13 set RMS ≤ 0.0046; R2 measured **0.013895 — 3.02×** that.
4. **So relaxing only the `tw` side — the obvious reading of ruling 02 — would have left R2 failing.** A patch
   aimed at the endpoint that had visibly failed would have broken a second endpoint nobody had looked at.
   **That is exactly what calibrating from a distribution catches and fitting to one observation does not**, and it
   earned itself out on first use.

## 3. RULING: the tolerance is ADOPTED as proposed

> **Symmetric, both endpoints: max abs Δ ≤ 0.15 °C AND RMS ≤ 0.02 °C, together with member-configuration
> identity.**

5. **Condition 1, symmetry — met.** One threshold, both endpoints, no structural distinction encoded.
6. **Condition 2, the false-negative argument — met, and measured rather than imagined.** The lead checked every
   figure:

| | |
|---|---|
| margin over the largest observed max (0.110889) | **1.353×** |
| margin over the largest observed RMS (0.013895) | **1.439×** |
| smallest real recipe change measured | max **3.682**, RMS **0.4548** |
| separation, real change against observed noise | **33.2×** on max, **32.7×** on RMS |
| separation, real change against the proposed threshold | **24.5×** on max, **22.7×** on RMS |
| RMS 0.02 as a share of a ~2.6 °C error RMSE | **0.77 %** |

   **The yardstick is the right one and that is what makes the argument work.** `g1c` versus `x_knn` is "the frozen
   recipe **plus two input columns**" — *exactly* what R5-S does. The threshold is calibrated against the smallest
   change of the kind this arm actually makes, not against an imagined one.
7. **What it would fail to catch is stated plainly, which is the part that makes it a real argument:** anything
   under RMS 0.02 °C — a no-op refactor, or a change touching very few cells slightly. **The threshold is not a
   proof of code identity and does not claim to be.**
8. **Member-configuration identity as a hard requirement is M6's addition, not the lead's, and it is accepted as
   the better half of the gate.** Values alone cannot distinguish numerics from a code change — the R3 gate became
   interpretable only because every member matched field for field — and **a configuration difference fails at any
   tolerance**, which covers most of what the value test misses.
9. **Condition 3 — met.** Reproduction-gate only. **No claim, margin, gate decision or label may cite it.** Round
   5's bar remains §5's criteria including `J_T < 0.0993515`.

## 4. The judgement M6 made that it did not have to

10. **R4 and R6 passed under the existing tolerance, so `expanded` was already permitted on those two folds with no
    ruling needed — and M6 did not start them.** Its reason is quoted and adopted: *"the two folds that passed are
    the ones where LightGBM happened to be deterministic, so running only those would be selecting folds on an
    outcome, and a 2-of-6 pooled result is not comparable to anything."*
11. **That is a refusal of a permitted action because taking it would constitute outcome selection**, and it is the
    strongest piece of judgement in this workstream tonight. Nothing in the pre-registration forbade it; M6 worked
    out that it would contaminate the result and declined. **Recorded as precedent: permission is not the test; what
    the action would do to the inference is the test.**

## 5. Order

12. **Pin the changed gate as v7 and re-run all six `base40` gates under it before starting `expanded_subset`.**
    M6's reasoning is adopted: the gates are cheap and already characterised, and **showing the threshold pass a
    distribution it was calibrated on is more honest than asserting that it will.** A calibration that is never
    exercised against its own evidence is an assertion.
13. **`r5s_arm.py` stays unchanged until v7** (`TOL_TW_MAX = 0.0` at line 55), and **the closing record is not
    edited** — ruling 02 already recorded its 7-DADMax-only disclosure as incomplete, and that record is an account
    of what was known then.
14. **The amendment stays held at `dc0b39e9189daf986d842f1374e611c16aeb7087ad2732584dc579d68794de96` and no review
    is commissioned.** M6 deliberately did not fold the distribution into §2 ahead of this ruling, to avoid churning
    the hash before a second edit; §2 and §5 land in one pass afterwards. **That is the right sequencing and the
    reason three reviews on this project were worthless is that nobody else did it.**

## Lesson

**A threshold fitted to the one observation that failed would have broken the endpoint nobody was watching.** Round
4 saw `d7` fail and `tw` reproduce, and set an asymmetric tolerance; the obvious repair after ruling 02 was to relax
the side that had just failed. The distribution shows the old `d7` bound was itself 3× too tight — so the obvious
repair would have produced a second failure, in the half of the gate that had appeared to be working. **Calibrate
against the population, and the error you find is rarely the one you set out to fix.**
