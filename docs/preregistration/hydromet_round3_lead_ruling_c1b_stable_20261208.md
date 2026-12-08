# M6 SENTINEL-Hydro, round 3: lead ruling on C1-B's integration on England inputs (2026-12-08)

**The facts.** The v8 verification is `docs/preregistration/reviews/hydromet_r3_codepin_v8_verify_20261208.md`, written 16:33:20 EST with consistent times.
- C1-B, and C2 through it, uses the frozen flow-scaled step of Air2StreamQ. On the US LORO-dev inputs it never crossed the explicit-step stability line: maximum k = 1.93, against the line at 2.
- Its learned a4 reaches 1.22. On England site-days with θ near 10⁻³, the step could be scaled by about 4,400. The explicit integration would then run away, as Pc-Q's did at US low-flow sites.
- No England value has been read.

## Ruling

**C1-B and C2 adopt the same stable integration as Pc-Q** (v8): the frozen explicit step where k ≤ 2, and the exact one-day solution where k > 2. This takes effect before any England number.

**Why.**
- The change is numerical, not a change to the model's equations.
- It cannot alter any US result, because every measured US cell is below the line.
- It stops a numerically degenerate prediction from spending the single-use England block.

**Required, in code-pin v9 with the same reviewer's verification.** A wrapper is used, and no pinned file is edited.
1. Re-predict all six LORO-dev folds' scored and early-stopping cells of C1-B with the stable step. The results must be bitwise identical to the registered predictions (`pred_scored.npz`), so K2's inputs are unchanged.
2. Test that the integration stays in the physical range down to θ = 10⁻³, and that the frozen step fails that test.
3. Keep the CUDA-graph path, record its speed, and show its equivalence to the eager step on two different batches, as under R-A.
4. Optional, if computable without any England temperature value: a counts-only report of how many England site-days have k > 2 under the frozen parameters.
