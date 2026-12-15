# M6 SENTINEL-Hydro, round 5: lead ruling 02 — the failed reproduction gate, and R4-D13 disproven (2026-12-15)

**The gate the lead required worked. It cost 0.76 CPU-h and it disproved a documented causal claim before any
expanded number existed to be contaminated by it.**

## 1. What the gate found

Fold R3 — the fold round 4 used for `x_abl_repro` — under `sentinel2`, pin v6:

| endpoint | form | tolerance, from R4-D13 | measured | |
|---|---|---|---|---|
| `temp_c_mean` | **direct** | max abs Δ = **0** | max abs Δ **0.110889 °C**, RMS 0.007591 | **FAIL** |
| `temp_c_7dadm` | **derived** | ≤ 0.0949 °C / RMS 0.0046 | max abs Δ **0.0** | **PASS** |

**Round 4 measured exactly the inverse on this same fold.**

1. **R4-D13's attribution is DISPROVEN, by a run built to reproduce it.** It recorded: "not bit-deterministic when
   rows carry weights … the direct form has no weights and reproduces exactly." Here the **derived** form — the one
   fed by the weighted instantaneous-T model — reproduced **bit-exactly**, and the **unweighted direct** form did
   not. **The weighting hypothesis predicts the opposite of what happened.** R4-D13 flagged it as "not yet proven";
   it is now disproven.
2. **The non-determinism is general, and which member it bites varies by run.** That is a stronger and less
   comfortable statement than "weighted members are non-deterministic", because it offers no structural rule for
   predicting which figures will reproduce.
3. **The fit is structurally identical, which is what makes the finding clean.** Every member matches
   `x_abl_repro` field for field — inst `T|1000|0.25` at 1,388,828 train / 1,518,489 inner / 386 trees / 103 cols /
   1,607,363 refit / grab weight 2.120174964402941; amp at 866,021 / 331,719 / 63 / 86 / 991,276; direct `T_mean` at
   919,305 / 354,422 / 1,065 / 86 / 1,056,030. Same rows, same trees, same selected forms; only wall timings differ.
   **A reproduction failure with an identical configuration is numerics, not a code difference** — and establishing
   that required the configuration comparison, not just the value comparison.

## 2. Round 4's verdict is UNAFFECTED, and the lead states the reasoning rather than asserting it

4. **G-S compared arms against round-3 G1c's *stored* predictions, so no refit entered the reference.** The
   non-determinism cannot have moved the comparison that produced the STOP.
5. **The magnitude is immaterial to that comparison**, by R4-D13's own arithmetic, which holds for `temp_c_mean` as
   it did for d7: RMS 0.0076 °C against an RMSE of about 2.5–2.7 °C is roughly **0.3 % relative**, moving pooled
   MSE/Var by order **1e-5**.
6. **The margins were not close.** R4-A missed the bar by 3.84 % relative, and H-C's in-sample oracle reached
   0.0993515 against 0.09894224. **The G-S STOP and the closed-family finding stand**, and nothing in this ruling
   reopens them.
7. **One disclosure's SCOPE is now wrong, and it is corrected here.** The G-S record carries a **7-DADMax-only**
   refit-noise disclosure citing row `297f3ed84691`. On this evidence **both endpoints are affected**, so that
   wording is incomplete. **It is recorded as incomplete against the closing record and is not edited** — the
   closing record is a written account of what was known then, and this is what is known now.

## 3. RULING: the tolerance is not set tonight, and M6 was right not to touch it

M6 did not change the tolerance, on the ground that the gate encoded round 4's *observation* as a *law* and
changing it after seeing a result is the post-hoc change it is barred from. **That reasoning is correct and is
upheld.**

8. **The tolerance is set from the five-fold distribution, not from tonight's single observation.** M6 has launched
   the remaining `base40` gates — R1, R2, R4, R5, R6, CPU only, 4 threads, nice 10, **no cards**, about 4 CPU-h —
   which produce no claim and produce the refit-noise distribution the ruling needs, and will also show whether the
   affected endpoint varies by fold. **Evidence base first, threshold second.**
9. **Why this is not the post-hoc change M6 was right to refuse.** Refit noise is a property of the **numerics**,
   not of any result: it is measured on a reproduction of a known quantity, with no new arm, no claim and no gate
   outcome riding on it. Setting a reproduction tolerance from a measured noise distribution is calibrating an
   instrument; **setting it from the one fold that happened to fail would be fitting the instrument to the
   observation**, which is what the original tolerance did.
10. **Three conditions on the tolerance, binding when it is set.**
    - **Symmetric across both endpoints.** The old tolerance was asymmetric because it encoded which member had
      failed once. Nothing structural distinguishes them, so nothing in the threshold may either.
    - **It must still catch a genuine divergence.** M6 states, with its proposal, the **false-negative argument**:
      what size of real code difference the chosen threshold would fail to detect, given the measured noise. A
      tolerance wide enough to admit all observed noise and nothing else is the aim; one wide enough to admit a real
      change is worse than none.
    - **It is a reproduction-gate threshold and never a claim threshold.** It governs whether a known quantity was
      reproduced. No claim, margin or gate decision may ever cite it.
11. **Until it is set, the expanded runs stay blocked by the arm's own code.** M6 did not override its own gate, and
    it will not be overridden for schedule.

## 4. What this says about the rule that caught it

12. **The reproduce-before-you-report rule has now paid for itself three times in one evening**, in three
    workstreams: it caught the lead's X-KNN misreading inside a stamped ruling when X-KNN-S refused to write; it
    caught M6's own wrong-environment execution when the arm died on a missing import; and it has now disproved a
    documented causal attribution. **In each case the cost was minutes of compute and the alternative was a number
    nobody could trust.**
13. **The finding's shape is the night's shape again, in a causal claim rather than a count.** R4-D13 observed one
    member failing and one reproducing, inferred a mechanism from the pair, and wrote the inference down as the
    reason. **An explanation consistent with one observation was recorded as the cause** — and a run built to
    reproduce it produced the mirror image.

## Lesson

**A tolerance derived from a single observation is that observation wearing the clothes of a law.** Round 4 saw one
endpoint reproduce and one not, and encoded that asymmetry as the gate's threshold; the next run reversed which was
which, so the gate failed on the endpoint it had been told was exact. The instrument was right to refuse and the
threshold was wrong — **and the only reason that is recoverable is that nobody changed the threshold after seeing
it fail.**
