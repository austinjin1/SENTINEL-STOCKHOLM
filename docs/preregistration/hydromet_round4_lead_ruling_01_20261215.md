# M6 SENTINEL-Hydro, round 4: lead ruling 01 on the plan review (2026-12-15)

**Source.** `reviews/hydromet_round4_plan_review_20261215.md`, verdict PASS WITH FIXES. No S4 number exists and no England data has been read. Every item below is fixed before any S4 (PI-GBM) number exists.

| Item | Ruling |
|---|---|
| **R-SDc** | MANDATORY. The "not run if not specifiable" clause is struck. It is the Siddik et al. 2026 recipe: 2×64 LSTM, 365-day window, dropout 0.5, Adam lr 1e-4, batch 48, 100 epochs, last epoch kept, with the public ORNL code consulted. List every deviation: the missing SWE channel, and the epoch definition on our pool. It is a claim comparator at K2-R4 and at the England look. |
| **Ensemble bar** | ADD X-EW, the equal-weight G1c + Pc-Q average. The bar is a J_T at least 2% below min(X-STACK, X-EW), matching round-3 K2-C2's margin. |
| **Matched seeds** | Run G1c and every GBM comparator at seeds 1–2 as well. K2-R4 compares 3-seed means with 3-seed means, as amendment §6 requires. |
| **Adaptive selection** | Choose among A1/A2/A3 by a nested selection inside the LORO folds. The screening margin is max(2%, the measured G1c selection optimism from S2), stated before S4. G-S and K2-R4 are named "screening" gates. The England single look is the only confirmation. |
| **Unused US cell** | M6 reports, from keys and counts only, whether a US dev cell exists that no round-3 or round-4 fit, selection or diagnosis has touched. If one exists, it is locked keys-only and used once as a pre-England confirmation. If not, England alone confirms. |
| **L-1** | Calibrate per fold, as round-3 Pc did, so that no calibration job reads region-k labels. Pin a label-perturbation test. |
| **L-2** | Exclude region j's labels from the donor 7-DADMax offset for training locations in region j, and test it. |
| **L-4** | The S3 equivalence check against round-3 Pc has a stated tolerance: max \|Δ\| ≤ 1e-4 °C on the shared configuration, or it is listed as a deviation before S4. |
| **X-KNN** | ADD a donor observed-climatology control (X-KNN) before any "physics" novelty wording. |
| **R4-D** | State why R4-D (the data lever) is ranked second, or rank it by expected gain. |
| **X-STACK for England** | Define it now: cross-fitted on LORO-dev, applied unchanged to England. |
| **Pins** | Pin `donor_phys.py`, its test and `hydromet_r4_stack_s2.py` (pin v2) before their outputs count. Record the `stack_s2 --dry` run in the dev log. |

**Next.**
1. The revised plan and pin v2.
2. A short re-check by the reviewer.
3. A lead stamp of the round-4 amendment.

S2 and S3 may proceed under P3-1. S4 waits for the stamp.
