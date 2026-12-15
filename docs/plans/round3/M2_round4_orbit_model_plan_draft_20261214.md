# M2 Orbit: round-4 model plan (DRAFT for independent review, 2026-12-14)

**Ruling this implements (lead, 2026-12-14).**
- Test-L stays HELD and unread. No new estimand.
- Round 4 is model work to lower SD_block through more uniform gains across lakes, judged on validation.

**Information used: development only.**
- No Test-L, test-role or WQP 2024+ value or key was read.
- The table loader's guard refused every test-role row and Test-L id.
- Nothing was written under `sentinel_runs/`, `results/` or the registry.

**Sources.**
- [CELL] the K2 Landsat validation cell: `scratchpad/r4_options/valcell.npz` `2bbe8ed6…`, extracted through the
  power script's loaders, imported unmodified (`dbb06a05…`).
- [AUX] `scratchpad/r4_plan/valaux.npz` `a400f0ed…`: dates and history-member counts of the same rows, plus key-level
  train-role counts (`valaux_counts.json`).
- [EST] `r4_options/estimands.json` `92d3509b…`.
- [DIAG] `r4_plan/diag.json`.
- [FLOOR] `r4_plan/floors.json`.
- [NOISE] `r4_plan/selnoise.json`.
- [BMJ] `m2l_power/dry/binding_mde.json` `331a967c…`.
- Atlas segment timings: `sentinel_runs/orbit/v3/atlas/main/u*/part_*.json`, read only.
- Comparator fit times: `comparators_L/manifest.json`, read only.

## 1. Diagnosis: where SD_block comes from

**Method.**
- Linearise the natural statistic D = MdSA(Atlas) − MdSA(c), using the median's influence function with a kernel
  density at each median.
- Each role block b then contributes T_b = Σ IF_i over its rows, and the bootstrap variance ≈ Σ T_b² / N².
- So block b's **variance share** is T_b² / Σ T_b².
- Check: the linearised SE is 0.83–0.96 of the bootstrap SE (B 10,000, seed 0) for every comparator [DIAG].
- The shares are therefore a good guide, but not exact.

**Concentration [DIAG].**

| Binding comparison | Point | SD_block | Variance share of top 10% (25 blocks) | Their row share | Top 5 / top 1 block | SD_block from the other 90% |
|---|---|---|---|---|---|---|
| chl-a, gbm_pooled | −21.4 | 67.6 | **0.97** | 0.65 | 0.78 / 0.22 | 11.5 |
| chl-a, Hanly | −30.4 | 63.8 | **0.95** | 0.72 | 0.75 / 0.22 | 13.7 |
| Secchi, Hanly | −18.3 | 50.7 | **0.98** | 0.76 | 0.79 / 0.28 | 6.6 |
| Secchi, gbm_viewA (without D3) | −16.5 | 38.3 | **0.99** | 0.62 | 0.88 / 0.47 | 4.3 |

**Per-block paired differences.**
- chl-a against gbm_pooled: 5 / 25 / 50 / 75 / 95% quantiles −281 / −55 / −18.5 / +4.9 / +95.
- Atlas is worse in 76 of 249 blocks, but those hold only **9%** of rows.
- Secchi against Hanly: Atlas is worse in 53 of 253 blocks, holding **2%** of rows.
- Atlas never loses in a block of 1,000 rows or more.

**The variance does not come from losses. It comes from how much the gain varies across a few heavily sampled
blocks** [DIAG top-10 lists]:
- the Twin Cities metro block `300_136`: 3,554 chl-a and 6,323 Secchi rows; small gains of −15 / −12;
- the two other Minnesota blocks, `302_130` and `301_133`: gains of about −10 to −13;
- the central-Florida blocks `260–264_19x`: very large gains of −90 to −170.

**Variance share and row share by block stratum** [DIAG]. Each cell gives the variance share, then the row share. The
row-weighted mean per-block difference is in brackets.

| Stratum | chl-a against gbm_pooled | Secchi against Hanly |
|---|---|---|
| block size 1–9 / 10–99 / 100–999 / ≥ 1,000 rows | 0.005 / 0.09 / **0.68** / 0.23 (row shares 0.03 / 0.21 / 0.36 / 0.39) | 0.00 / 0.01 / 0.21 / **0.78** (row shares 0.01 / 0.09 / 0.40 / 0.50) |
| sensor mix: all L5/7 / mixed / all L8/9 | 0.02 / 0.98 / 0.00 | 0.01 / 0.99 / 0.00 |
| trophic class (block median label) | oligo 0.04, **meso 0.90** (row share 0.79; −24), eutro 0.04, hyper 0.02 (−220) | hyper 0.22 (−155), eutro 0.43, meso 0.31 (−11), oligo 0.04 |
| latitude < 36 / 36–40 / 40–44 / ≥ 44° | 0.40 / 0.16 / 0.06 / 0.39 | 0.31 / 0.01 / 0.04 / 0.65 |
| mean history members 0–8 / 8–24 / 24–32 | 0.004 / 0.03 / 0.97 | 0.001 / 0.01 / 0.99 |
| median year ≤ 1999 / 2000–12 / ≥ 2013 | 0.00 / 0.58 / 0.42 | 0.00 / 0.70 / 0.30 |

**Where Atlas wins and loses, by row** [DIAG row strata; MdSA of Atlas vs the comparator].
- **chl-a by trophic class:**
  - meso (2.6–20 µg/L; 54% of rows): **50.9 vs 51.3 for gbm_pooled, a tie**;
  - oligo 138 vs 220; eutro 65 vs 159; hyper 122 vs 404.
- **Secchi against Hanly by trophic class:**
  - meso (2–4 m): 21.4 vs 26.3, the smallest gain;
  - hyper (< 0.5 m): 68 vs 234.
- **Bias.** Every model regresses toward the mean; Atlas does so less [FLOOR, median signed log10 error].
  - chl-a oligo: Atlas +0.38, gbm_pooled +0.50.
  - chl-a hyper: Atlas −0.35, gbm_pooled −0.70.
- **Sensor: no signature.**
  - chl-a gains against gbm_pooled: L5 −18.6, L7 −22.7, L8 −24.7, L9 −19.1.
  - Secchi gains against Hanly are larger on L8/9 (−28 / −45) than on L5/7 (−16 / −17).
- **History.**
  - Rows with no history member gain least: chl-a −14, Secchi −4.7 against Hanly.
  - But they are only 1.6% / 0.9% of rows.
- **Region: the only lake type where Atlas loses.**
  - Western blocks (< −104°), Secchi against Hanly: +11.9 row-weighted; 23 of 38 blocks worse; 392 rows.
  - The Ozarks reservoir block `281_154`, chl-a: +16.3 against gbm_pooled; 394 rows, variance share 0.14.

**Floor: what "uniform gains" can achieve [FLOOR].**
- Take an oracle arm with |lnQ| = s × the comparator's |lnQ| on every row. That is a perfectly uniform relative gain
  of the observed size.
- Its MDE80 (§6.5 formula, B_test 245 / 229):

| Comparator | Oracle MDE80 | Committed effect |
|---|---|---|
| chl-a, gbm_pooled | **6.03** | 5.0 |
| chl-a, Hanly | **7.07** | 5.0 |
| Secchi, Hanly | **6.03** | 3.5 |
| Secchi, gbm_viewA | **4.17** | 3.5 |

- Under uniformity, MDE80 ≈ 0.23–0.33 × the gain. Atlas today runs at about 0.61–0.62 × the gain [DIAG/EST].
- Uniformity can at most halve the ratio.
- **At today's gain sizes, even a perfectly uniform Atlas stays above 5.0 / 3.5.**
- So a confirmatory cell needs gains that are both near-uniform *and* not much larger than about 18 points against
  gbm_pooled and about 21 against Hanly (chl-a), or about 11 against Hanly (Secchi). Larger heterogeneous gains raise
  the binding MDE.
- The reviewer should check this reading. It is a property of computing SD_block from the arm's own paired
  differences under §6.5. Changing A3 is not proposed.

## 2. Levers (each tied to §1)

| # | Lever | Diagnosis it targets | Expected effect on SD_block | Cost | Risk |
|---|---|---|---|---|---|
| L1 | **Mid-range accuracy:** a regime-gated head (mixture-of-experts gate on spectra and history, never on labels), or GBM-residual stacking inside the training fit | The heavy blocks are meso with near-zero chl-a gains (meso tie 50.9 vs 51.3; Secchi meso is the smallest gain) | **The only lever aimed at the 75–90% of variance in large meso blocks.** Bounded by the oracle: at best about 6–7 chl-a, about 6 Secchi (Hanly) | 1 candidate, about 9 GPU-h to screen | Gains at the extremes may fall |
| L2 | **Ensemble with comparators**: 50/50 log-average of Atlas and gbm_pooled | Pulls Atlas toward the comparators where it wins most | On the K2 cell: binding 13.31 → **8.56** (chl-a, now Hanly), 10.33 → **8.29** (Secchi, Hanly) [FLOOR]. *Indicative only: this is the selection cell* | CPU only | It is a new arm, so the claim is no longer "Atlas". Needs a matched baseline-only ensemble control (A5 / R-10 analogue). Shrinks the gain (chl-a against Hanly −23.7) |
| L3 | **MdSA-aligned loss:** an L1 / median term in log10 beside the mixture NLL | Residual regression to the mean (+0.38 / −0.35 log10 at the chl-a extremes) | **Uncertain, possibly up.** Extra gains at the extremes widen the Florida / Twin Cities spread | 1 candidate, about 9 GPU-h | Raises SD_block while improving MdSA |
| L4 | **Block reweighting in training** (w ∝ n_b^−½, capped) | Heavy lakes dominate the fit as they dominate the cell | **Small or negative.** Blocks under 10 rows carry ≤ 0.5% of the variance. Moving capacity away from heavy lakes can cut the gains in the blocks that do carry it | 1 candidate, about 9 GPU-h | Hurts the dominant blocks |
| L5 | Sensor harmonisation (L5/7 vs L8/9) | none: no sensor signature for chl-a; mixed-sensor blocks carry 98–99% | ≈ 0 | — | Do not fund |
| L6 | History and member features | Heavy blocks already have 24–32 members; no-member rows are ≤ 1.6% of rows | ≈ 0 | — | Do not fund (descriptive ablation at most) |
| L7 | Per-lake calibration | Impossible on unseen lakes without labels; the per-regime form is L1 | — | — | Leakage if attempted |
| L8 | Train-role data additions | Train-role lakes × 2022–23 AquaCorr Landsat are outside dev_v6a's ≤ 2021 fit block. Count **not recorded**; a keys-only count is needed | Small. Training already spans 739 chl-a / 757 Secchi blocks [AUX] | CPU build + refit | Needs a time-block ruling (split v3 val years 2022–23) |

**Recommended candidate set (cap 4, fixed now):**
1. **R0** = the current Atlas recipe, refitted on the reduced fit set. This is the paired reference.
2. **C1** = L1 (regime-gated head).
3. **C2** = L1 + L3 (median term).
4. **C3** = L4 (block reweighting), as a pre-declared negative control for the "uniformity" hypothesis.
5. **C4** = the L2 ensemble of the C-winner with gbm_pooled, reported only with its baseline-only control.

## 3. Decision criterion and protocol (fixed before any fit)

**Fresh selection cell, keys only and built before any fit.**
- The current validation cell is K2's selection cell and the binding cell, so it is **not** used for selection.
- Hold out 20% of **train-role** blocks by sha256(block | "orbit-r4-sel" | 20261214) < 0.2. This takes the whole
  block across sensors, views and history members.
- Train-role Landsat in-lake labelled rows [AUX]:
  - chl-a: 33,295 rows / 739 blocks;
  - Secchi: 86,949 rows / 757 blocks.
- So the fresh cell is about 148 / 151 blocks (about 6.7k / 17k rows, if the rows spread evenly). The fit set keeps
  about 590 / 605 blocks.
- **Trade-off.**
  - At 150 blocks, one model's SD_block itself has a CV of 13–19%: p10–p90 about ±20–30%. Size stratification does
    not help [NOISE].
  - A 5-fold block-grouped CV over all ~740 blocks would cut that to about 6–9%, at 5× the GPU cost.
  - Proposal: a single hold-out, with paired comparisons against R0 on identical rows and a pre-declared minimum
    effect (below).
- **Comparators are refitted on the same reduced fit set**, with the stamped recipes and seeds:
  - 6 GBM (≈ 1.2 h total in the bundle);
  - 6 MDN_B (≈ 0.2 GPU-h);
  - Hanly and Rubin RF (time not recorded).
  - Otherwise they would score in-sample on the held-out lakes.

**Metric (pre-declared).** For each candidate, both targets, every O41 Q1 claim comparator (refitted):
- the binding MDE80 by the §6.5 formula, with SD_block from the role-block bootstrap (B 10,000, seed 0), the maximum
  over comparators, and B_test fixed at 245 / 229;
- the MdSA gains.

**Selection rule (pre-declared).** A candidate is eligible only if all of the following hold:
1. its point gain against **every** claim comparator is at least the committed effect (5.0 / 3.5), on both targets.
   This gain floor stops the degenerate route of shrinking SD_block by copying a comparator;
2. every seed unit beats every comparator on the point estimate (R-17 analogue);
3. its binding MDE80 is at least **25% below R0's** on the same cell, on both targets. The margin exceeds the
   one-model noise band.

The eligible candidate with the lowest maximum over the two targets of (binding MDE80 / effect) is selected. Ties go to
the simpler candidate in the order C3, C1, C2, C4. C4 is last because it changes the claim. If none is eligible, **stop**: round 4 reports a null development
result.

**Screening.**
- Screen at 1 seed unit (3 inits) per candidate.
- Only the selected candidate gets units 2–3, and the rule is re-checked on all 3.

**One confirmation on the K2 cell (development, not a test).**
- The selected recipe is refitted once on the full train role.
- It is scored once on the K2 validation cell, giving the binding MDE80 (§6.5) and the gains.
- No further selection follows.
- Any Test-L use of a new arm needs an amendment and a new binding-MDE ruling **before** any look. Test-L's stamped
  arm is Atlas.

**Leakage and forking controls.**
- Test-L stays locked: no access to its ids beyond the existing guard.
- The lock (`39428960…`), draw (`682c3d9d…`), pins and the comparators_L bundle are unchanged and are not rebuilt.
- Every round-4 loader uses `guard_table`.
- The hold-out hash, candidate list, metric and rule are stamped before the first fit.
- `configs_tried` counts every fit.
- Mutation tests run only in a scratch tree, with `paths.RUNS_ROOT` redirected (lesson of I-1).

## 4. Compute and time (GPUs 0, 1, 3–9; never GPU 2; segments ≤ 2 h)

**Observed Atlas cost.**
- 9 networks took 119,094 s ≈ **33 GPU-h**, about 3.7 h per network.
- Each network ran 2–4 checkpointed segments, the longest 1.82 h.
- The resume path is checked for parity before reuse (round-3 resume lesson).

| Step | GPU-h | CPU | Wall clock (8 GPUs) |
|---|---|---|---|
| Hold-out keys, stamp, refit comparators on the fit set | ≈ 0.2 (MDN_B) | ≈ 2–4 h (GBM, RF; nice 10) | ≈ 0.5 day |
| Screen R0 + C1–C3: 1 unit × 3 inits each, at about 0.8× data | ≈ 4 × 9 = 36 | evaluation ≈ 1 h | ≈ 0.5 day |
| C4 ensemble + control | 0 | < 1 h | — |
| Selected candidate, units 2–3 | ≈ 18 | — | ≈ 0.3 day |
| Full-train refit (9 networks) + one K2-cell scoring | ≈ 33 | ≈ 1 h | ≈ 0.5 day |
| **Total** | **≈ 90 GPU-h** | ≈ 8 CPU-h | **≈ 2–3 days** including queueing and review gates |

A 5-fold CV instead of the hold-out would make the screen ≈ 180 GPU-h and take about 2 more days.

## 5. Expectation, stated in advance

- Round 4 can plausibly lower the binding SD_block. But §1's floor says it will **probably not reach 5.0 / 3.5**: the
  oracle gives about 6–7 for chl-a and about 6 for Secchi against Hanly.
- Test-L should be planned as descriptive in any case.
- Round-4 value lies in a more uniform model, judged on fresh development blocks, and in an honest null if it fails.

---
**Status (M2, 2026-12-14): PARKED by the lead on priority grounds only (not impossibility); no GPU spend this round.** Independent review
`docs/preregistration/reviews/orbit_r4_model_plan_review_20261214.md` (sha `c0b64829…`): PASS WITH CHANGES. Its
findings M-1…M-7 and m-1…m-5 must be applied before any use. In particular M-1: the "oracle floor" above is a
proportional-gain reference, not a bound (a uniform log-additive gain gives MDE80 ≈ 2.5 / 3.0 / 1.7), so statements
that uniform gains cannot reach the committed effects are withdrawn.
