# M2 Orbit: round-4 options for a POWERED confirmatory Landsat test (2026-12-14)

**Question (lead).** Is a powered confirmatory Landsat route possible without touching Test-L values?
**Short answer: no, not this round, by any of (a)–(c).** Test-L stays HELD unread and descriptive, as planned.
**Information used: development only.** No Test-L, test-role or WQP 2024+ value was read. Test-side numbers are key
counts already recorded in docs. The committed effects (5.0 / 3.5) and the A3 rule are taken as fixed.

**Sources.**
- [BMJ] the binding dry run `scratchpad/m2l_power/dry/binding_mde.json` (sha256 `331a967c…`).
- [EST] this note's validation-only bootstrap, `scratchpad/r4_options/estimands.json` (`92d3509b…`).
  - It ran on the K2 cell extracted with the power script's own loaders, imported unmodified (`dbb06a05…`):
    `valcell.npz` `2bbe8ed6…`; scripts `extract_cell.py` `4401bc55…` and `estimands.py` `58b7566f…`.
  - Role-block bootstrap, B 10,000, seed 0. Its natural rows reproduce [BMJ]'s SEs to within 1.5e-16 relative.
- [LOCK] `orbit_testL_lock_20261207.json` (`39428960…`).
- [DRAW] `orbit_testL_draw_20261214.json` (`682c3d9d…`).
- [PLAN] `M2_round3_plan.md` §1.5.
- [BL] `M2_results_backlog.md` B-7.
- [TF25] `lite_tf25_lock.json` (`94e7c04c…`).
- [SPLIT] `orbit_split_v3.json` (`ffe288f2…`).
- [DS] `docs/datasheets/aquacorr_global.md`.
- [R02] `docs/research/02_satellite_remote_sensing.md` §d.5.

MDE80 = 3.083 × SD_block / √B. The binding value is the maximum over every O41 Q1 claim comparator.

## 0. The gap at the current SD_block

B_needed = B_test × (MDE / effect)², from [BMJ].

| Target | B_test [LOCK] | Binding MDE80 [BMJ] | Effect | B_needed | Blocks that exist |
|---|---|---|---|---|---|
| chl-a | 245 | 13.31 (gbm_pooled; SD_block 67.6) | 5.0 | **≈ 1,740** (7.1×) | 245 (277 test-role blocks with any target) [LOCK] |
| Secchi | 229 | 10.33 (Hanly; SD_block 50.7) | 3.5 | **≈ 2,000** (8.7×) | 229 [LOCK] |
| Secchi, without D3 | 229 | 7.79 (gbm_viewA) | 3.5 | ≈ 1,135 (5.0×) | — (D3 stays in the claim set, O41 Q1) |

Every role together cannot close this gap.
- Split v3 puts about 20% of 50-km blocks in each of test and val [SPLIT].
- The validation cell has 249 / 253 blocks [BMJ].
- So the whole CONUS Landsat in-lake universe is roughly 5 × 250 ≈ 1,250 blocks (inference from the role cuts). That is
  below B_needed even if every role were usable.

The validation SD_block is a fair proxy for the test cell, because the rows-per-block shapes match:
- chl-a: validation median 8, p90 89, 131 of 249 blocks below 10 rows [EST]; Test-L median 8, p90 98, 132 of 245
  [DRAW];
- Secchi: validation median 12, p90 241 [EST]; Test-L median 10, p90 213 [DRAW].

## (a) Add WQP 2024+ rows at M2 test-role water bodies

| Item | Value |
|---|---|
| B | **≈ 245 / 229, unchanged.** New dates at the same water bodies fall in the same role blocks. A new block needs a test-role block with 2024+ Landsat rows but no ≤ 2023 rows for that target; that count is **not recorded**. Upper bound: every block of the 2024–25 S2 test-role cell (chl-a 84, Secchi 92 [PLAN]) is new, which gives MDE80 11.49 / 8.72. That is still above 5.0 / 3.5, and the bound is unrealistic, since those blocks are largely Test-L blocks. |
| Rows | **No 2024+ Landsat matchups exist.** `scripts/data` holds S2–WQP matchup builders only. AquaCorr spans 1984–2024 [DS], and its 2024 test-role Landsat count is not recorded in any doc. Estimate: S2 2024–25 test-role rows (chl-a 615, Secchi 1,442 [PLAN]) × the L8/9 : S2 same-day yield (4.4 / 11.2 and 3.0 / 7.5 [R02]) ≈ **240 chl-a and 580 Secchi rows, about 2% of Test-L**. |
| Expected MDE80 | ≈ 13.3 / 10.3 (change < 0.5%). Halving validation rows within blocks raises the MDE by only 17% (chl-a, 13.31 → 15.64) and 4% (Secchi, 10.33 → 10.78) [EST]. Extra rows in the same blocks barely help, because SD_block is between-block. |
| Would need | Landsat C2 scene downloads plus ACOLITE-DSF (v20221114.0, to match AquaCorr's Rrs, which Atlas and MDN_B-ACOLITE consume) for 2024–26; a new lock and amendment; an F2 ruling. |
| Risks / conflicts | **The 2024–25 test-role WQP labels are M2/test's headline block, which was scored and SPENT on 2026-12-08 [BL].** The S2-matched site-dates are already read. Landsat-only dates sit at the same, already-scored lakes. TF25 has no row overlap: it drops every M2 test-role water body (260 water bodies, 779 sites [TF25]). But TF25 is frozen and unread, so F2(a)'s "both looks done" condition is unmet. |

## (b) Pre-registered variance-reduced estimand (validation cell only [EST])

The binding is the maximum over the claim comparators. Values are MdSA points unless marked.

| Estimand | chl-a SD_block / MDE80 | Secchi SD_block / MDE80 (without D3) | Max over comparators of MDE / \|val point\| (chl-a / Secchi) |
|---|---|---|---|
| natural (= [BMJ]) | 67.6 / **13.31** | 50.7 / **10.33** (7.79) | 0.62 / 0.61 |
| unit-balanced k ≤ 10 (§6.4 primary, O39 rank rule on validation keys) | 93.5 / 18.42 | 53.2 / 10.84 (7.43) | 0.75 / 0.65 |
| unit-balanced k ≤ 3 / k = 1 | 179 / 35.3; 244 / 48.1 | 73.2 / 14.9; 109 / 22.2 | worse |
| weighted median, w = min(1, 10 / n_block), all rows | 89.2 / 17.57 | 46.3 / 9.44 (6.36) | 0.62 / 0.60 |
| block macro (mean of per-block MdSA differences) | 420 / 82.7 | 93.6 / 19.07 | 2.16 / 0.86 |
| natural, bootstrap stratified by block-size tercile | 68.3 / 13.45 | 50.3 / 10.25 (7.72) | 0.63 / 0.60 |
| paired row-level: 100 × median(\|lnQ_Atlas\| − \|lnQ_cmp\|) | 29.7 / 5.86 *(own units)* | 31.8 / 6.48 *(own units)* (4.36) | 0.54 / 0.58 |

**Reading.**
1. No candidate in MdSA points reaches 5.0 / 3.5.
2. The registered primary (k ≤ 10) is *less* powered than the natural cell for chl-a (18.4 against 13.3). So no reading
   of O41 Q5 makes Test-L confirmatory.
3. Stratification changes nothing.
4. Only the paired row-level statistic looks small, and that is mostly a change of scale. Relative to its own
   validation signal it is only about 5–13% more efficient (0.54 against 0.62; 0.58 against 0.61).
5. It has **no committed effect**. One would need justifying independently of these validation numbers, and none
   exists in the literature, which reports MdSA gaps.
6. Choosing it after this table would be MDE-informed forking: 7 estimands were looked at here.

**Would need:** an amendment before any Test-L read, a new A3 effect for the new scale, an O41 Q5 / Q6 re-ruling and a
re-registered binding MDE. **Risk:** high (D1 / A3 spirit).

## (c) Other lakes, regions or roles (key counts from docs)

| Source | Blocks (chl-a; Secchi) | Untouched by training? | MDE80 if pooled with Test-L |
|---|---|---|---|
| AquaCorr Europe, test-role, ≤ 2023, in-lake, QC-passed (all sensors; the Landsat subset is no larger) | **7; 2** (70 / 14 rows) [PLAN] | yes: test role is protected (§4.2), and dev_v6a's AquaCorr rows are US CONUS only | 13.13 / 10.28 |
| AquaCorr "other" regions (37,526 rows [DS]) | 0 in-lake by rule: HydroLAKES covers North America and Europe only [SPLIT] | n/a | — |
| AK / HI / PR test-role Landsat | not recorded | yes | — |
| Validation-role Landsat ≤ 2023 | 249; 253 [BMJ] | no: it is K2's selection cell and the binding cell, so spent for confirmation | — |
| Train-role | (most blocks) | no: fitted on | — |
| Test-role non-lake or buffer-excluded rows | not recorded | yes, but a different population (rivers, near-shore) with no Atlas validation | — |
| Track G (EEA, SYKE, SLU; draft `orbit_track_g.md`) | unknown; nothing downloaded | yes | weeks of downloads, licences and an amendment; outside this round |

## Recommendation

1. **HOLD Test-L unread and descriptive, as the lead plans.** Neither more rows (a), nor a new estimand (b), nor more
   regions or roles (c) brings MDE80 within 5.0 / 3.5. The deficit is 5–9× in blocks, and about 2.3–3.0× in MDE for
   every claim-set option above (the best is 11.49 / 5 for chl-a, under (a)'s unrealistic upper bound).
2. **Do not fund (a) or (c) for power.**
   - (a) costs a new Landsat/ACOLITE build to add about 2% more rows in the same blocks, on labels M2/test has already
     spent.
   - (c) adds at most 9 blocks.
3. **(b) only as a disclosed, independently justified new endpoint, if the lead wants one.** This means a round-4
   amendment with its own effect, set from outside sources before any Test-L read and stated as chosen after this
   table. Otherwise leave it.
4. **Under A3 the status depends only on SD_block and B, not on how large Atlas's advantage is.**
   - SD_block is the between-block spread of the paired difference against the strongest comparators (gbm_pooled for
     chl-a, Hanly for Secchi).
   - Validation shows no estimand-side fix.
   - Lowering SD_block is a model property: more uniform gains across lakes. It would need a new validation binding
     computed before a fresh look. That is round-4 model work, not test design.
