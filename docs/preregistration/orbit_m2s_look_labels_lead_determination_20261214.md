# M2 SENTINEL-Orbit: the lead's determination of the claim labels for `M2S/test` (2026-12-14)

**The look:**
- go row `402314f7624f`;
- HEAD `ad461db9705012e1966ef273ba34d50fcffe08a7`;
- FREEZE `29be6342…`;
- claim row `410555ff4e19`, 13:01:42Z;
- seal row `4faefc7c79dd`, 13:15:18Z;
- scored at 13:20:58Z.

The pre-flight passed, including the R-24 check. The lead read every row below from `results/registry.jsonl`.

## The rule

Arch-v2 amendment §6.2: "A §15.1 label needs: Holm-adjusted p < 0.05, the difference in the arm's favour against every comparator, and the per-seed rule. The label is scoped as arch-v2 §1.3." Two further rules apply:
- **R-18b:** the Test-S label is written in full, the report states the number of confirmatory families and hypotheses, and an endpoint whose binding MDE80 exceeds the arm's validation gain is called under-powered.
- **R-6, last clause:** when all rows are primary, the label also needs the scene-disjoint point estimate to favour the arm.

## Rows: H1-S chl-a, primary cell (all rows), n 2,677, 174 role blocks

Differences are arm − comparator, in MdSA points.

| Arm | vs MDN_B | vs GBM | vs location kNN | vs MDN_B+GBM (R-10) | Holm p | Per-seed |
|---|---|---|---|---|---|---|
| v1 (MdSA 46.52) | −10.89 [−15.39, −7.15] (`520b1637e063`) | −9.58 [−13.89, −4.36] (`407a7caf55b5`) | −79.69 [−120.62, −55.26] (`8adf2d5ad704`) | −4.89 [−8.21, −1.64] (`186688069d97`) | 0.008 | 5 of 5 networks |
| v2 = A0 (MdSA 46.93) | −10.47 [−15.05, −6.77] (`55493678c586`) | −9.17 [−13.36, −4.63] (`263bd35d801e`) | −79.27 [−119.60, −55.80] (`e36a429e68fa`) | −4.48 [−7.53, −1.37] (`0c22d76ffe94`) | 0.008 | 3 of 3 units, 9 of 9 networks |

**Supporting checks:**
- **R-6:** every point difference on the scene-disjoint subset (n 1,506) favours both arms, and no label is withdrawn.
- **O19 water-body sensitivity:** all CIs exclude 0, with Holm p 0.004 for both arms (`1c5c3143c2e0`, `0da9a7a21dc1`). Its reproduction check passed.

## Determination

**H1-S chl-a earns the §15.1 label "State of the art" for both v1 and v2.** The conditions are met:
- (i) the strongest published method for the task, MDN_B retrained on our matchups, was compared, along with the strongest simple baseline (the imagery + season/location GBM), location kNN and the R-10 average;
- (ii) every role-block CI excludes 0 in the arm's favour, with Holm p 0.008;
- (iii) the per-seed rule holds;
- (iv) the test was evaluated once, after the freeze.

**Wording for every report of this result** (R-18b, §1.3, R-6):

> "SENTINEL-Orbit (v1 and v2) is state of the art for chlorophyll-a retrieval from Sentinel-2 on unseen lakes, archive years 2015–2023, scenes shared with training: lower MdSA than the retrained MDN, the imagery + season/location GBM, location kNN and their MDN+GBM average, with every role-block CI excluding 0, Holm-adjusted p 0.008, and every frozen network individually better. This endpoint was pre-declared under-powered at the validation gain (R-18b). One confirmatory family, two hypotheses. Diagonal joint MDN head disclosed (O31); comparator validation rows registered after the arms' (O27)."

**Not labelled:**
- Secchi, TSS and turbidity (H2-S) are DESCRIPTIVE under R-18 (stamp `3d929d5e78e7`), whatever their point estimates.
- The small-lake stratum is DESCRIPTIVE.
- Track N has no SENTINEL claim.
