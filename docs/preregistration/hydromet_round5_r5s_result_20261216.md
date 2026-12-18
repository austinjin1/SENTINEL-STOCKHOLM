# M6 SENTINEL-Hydro, round 5: the R5-S result — both pre-specified configurations FAIL (2026-12-16)

**Written** 2026-12-16 by the M6 workstream agent (AI-assisted). **Development screen. NOT gate G-T**, which is a
single look and remains unspecified and unstamped. No claim, no label, no England value, no test read.

**Under lead ruling 01 (row `3c3be2d39ad5`), round 5 is a single-arm round and R5-S failing ends the line.** Both of
R5-S's pre-specified configurations fail. This record states the result and the evidence; **the decision to close is
the lead's**, and M6 has started nothing further.

Record: `$RUNS/hydromet/round5/diag/r5_arm_scores.json`, sha256
**`07133d31d5cc8f2ef9d8863f9051eefc8e0bb46577f5cb6cabc7f5fe717d685d`**, under code-pin entry v11 (row
`7f3bccf3fc8e`). Fits under v10 (row `057fd2ebe9b3`), `sentinel2`, CPU, 4 threads, `nice 10`, seed 0, six folds each.

---

## 1. The result

Pooled J_T on the K2 common cells (3,018,757 `temp_c_mean` / 3,123,883 `temp_c_7dadm`):

| Configuration | static cols | features | `temp_c_mean` | `temp_c_7dadm` | **J_T** | vs `base40` | folds better |
|---|---|---|---|---|---|---|---|
| **`base40`** (control) | 41 | 86 | 0.095884 | 0.110487 | **0.103185632** | — | — |
| `expanded_subset` (**primary**) | 58 | 103 | 0.097216 | 0.110637 | **0.103926320** | **−0.718 %** | 3/6 |
| `expanded` (sensitivity) | 85 | 130 | 0.097532 | 0.110584 | **0.104058072** | **−0.846 %** | 4/6 |

Reference points, from `results/registry.jsonl`: round-3 G1c 0.10319632896706238; X-EW 0.10096147151395624; R4-A
nested 0.10273779855490467; the stamped round-4 bar 0.09894224; H-C's in-sample oracle ceiling 0.09935154642545987.

**Neither configuration clears the bar, beats the H-C oracle, or improves on its own control.** Both are worse on
`temp_c_mean`, and the primary is worse on both endpoints.

**Per fold** (mean of the two endpoints):

| Fold | `base40` | `expanded_subset` | `expanded` |
|---|---|---|---|
| R1_northeast | 0.067048 | 0.067972 | 0.066370 |
| R2_southeast | 0.057780 | 0.060777 | 0.057346 |
| R3_midwest_greatlakes | 0.049256 | 0.048062 | 0.044793 |
| R4_plains_texas | 0.146074 | 0.145893 | 0.151167 |
| R5_southwest_basin | 0.103863 | 0.109383 | 0.111699 |
| R6_pacific | 0.132208 | 0.131175 | 0.131497 |

**A note on `expanded`:** it wins on 4 of 6 folds yet is the *worse* pooled arm. Its losses fall on R4 and R5, and the
pooled metric weights by cells. This is the reason gate G-T carries both a pooled criterion and a fold-count
criterion; either alone would have read this arm differently, and the fold count would have read it favourably.

**The control is sound.** `base40` scores 0.103185632 against round-3 G1c's registered 0.10319632896706238, a
difference of 1.07e-5 — the fixed refit offset of deviations entry 04. `base40`, not round-3 G1c, is the governing
comparison: it is the same code in the same environment differing only in the added columns, so it does not confound
the attribute effect with that offset.

## 2. What this overturns, and the lesson that cost the most

**The D3/D4 screens did not transfer, and the sign reversed.** D3 measured **+14.20 % (kNN)** and **+12.26 %
(ridge)** from these columns, and D4 confirmed the gain was information rather than capacity — permutation made it
*worse* than not having the columns, and the 17-column subset beat all 44. Every cheap control passed:

* the columns carry real site information (D4, capacity share −1.155 on kNN, +0.146 on ridge);
* a principled subset beats the full set (D4, ridge 0.151663 against 0.152828);
* all 84 columns exist in the England extract with zero missingness (§2.8, row `036e8c2c29ed`);
* two estimators with different inductive biases agreed on the direction.

**And the fitted arm went the other way.** The screens measured a *climatology-only* arm, which has nothing but
attributes; the real arm already has the forcings, the dynamic channels and 86 features. Seventeen more static
columns add split candidates without adding anything the recipe can use, and the arm pays for them.

M6 wrote in §2.7 that D3 "is not a projection of R5-S's gain" and that the transfer was what D4 would measure. That
hedge was correct and insufficient: **not even the sign carried.** The honest lesson is that a cheap screen can
establish that information exists and still say nothing about whether a given architecture can use it. The screens
were necessary, they were well controlled, and they were not sufficient — and no amount of further control on the
screen would have revealed this. Only the arm could.

## 3. What M6 has NOT done

- **No search for a configuration that works.** Ruling 01's condition is explicit: single-arm round, R5-S failing
  ends the line, no reserve promoted after a disappointment. Round 4's family reached nine arms exactly that way.
  Both configurations run here were named in §4 **before** any of this was measured; running the sensitivity was
  finishing the specification, not hunting.
- **No gate.** G-T is unspecified and unstamped, and nothing here is its outcome. Criterion checks in the record
  (`clears_round4_bar`, `beats_hc_oracle_strictly`) are descriptive of a development screen.
- **X-KNN-S not run.** It was specified as the comparator R5-S had to beat. An arm that does not beat its own
  internal control leaves it nothing to adjudicate, so 18 CPU-h is held pending the lead's word on whether the
  round's record should carry it regardless.
- **Seeds 1–2 not run**, no U-1 read, no England value, no test look, and the round-4 closing record untouched.

## 4. M6's reading, for the lead's decision

On the evidence, **R5-S fails and, under ruling 01, the physics-hybrid line for SENTINEL-Hydro is closed.** The
round-4 finding stands as the governing one: H-C's in-sample oracle over the nine round-4 arms reaches 0.0993515
against a 0.09894224 bar, so that family cannot be recombined into a pass; and round 5's attempt to change the
*information* rather than the combination has now failed at the arm, in both configurations, on the component that
holds 77–82 % of the error.

What the campaign has established, which is a real result and not a null one:

1. **The arm family is closed**, by an upper bound rather than an argument (H-C).
2. **The error is overwhelmingly a site-level bias** — 77–82 % site plus seasonal, and removing the per-site mean
   alone takes G1c to 0.057312.
3. **More site attributes from the same global product do not reach it.** The information is present and measurable
   (D3/D4), and a boosted tree on this cell cannot convert it.
4. **The day-to-day residual is 84–91 % common-mode across four unrelated families**, so it is an input limitation.
5. **Two further mechanisms were specified, bounded and withdrawn before any fit** (§2.6): amplitude composition and
   day-resolved donor anomalies.

Taken together these say that progress on this task needs **new observations**, not new models or new attributes
derived from the same products — which is a conclusion worth stating plainly, and is more useful than a sixth round.

**Requested:** a ruling on whether to close, whether X-KNN-S should be run for the record, and whether M6 should write
a round-5 closing record in the form of round 4's.

---

## Records

| Item | Location |
|---|---|
| This record | `docs/preregistration/hydromet_round5_r5s_result_20261216.md`, 0664 |
| Scores | `$RUNS/hydromet/round5/diag/r5_arm_scores.json`, sha256 `07133d31d5cc8f2ef9d8863f9051eefc8e0bb46577f5cb6cabc7f5fe717d685d` |
| Arm predictions | `$RUNS/hydromet/round5/loro/{base40,expanded_subset,expanded}/<fold>/s0/pred_scored.npz` |
| Reproduction gates | `$RUNS/hydromet/round5/loro/base40/<fold>/s0/gate_repro.json`, 6 of 6 passing |
| Screens | `r5_headroom.json` `821d2aa5…`, `r5_confounds.json` `ba989ae5…`, `r5_attr_screen.json` `55b8854e…`, `r5_d4_controls.json` `ab7dc0e2…`, `r5_gate_calibration.json` `51e351db…` |
| England schema lock | `hydromet_round5_ea_schema_lock.json`, row `036e8c2c29ed` |
| Deviations | entries 01–04 |
| Code-pin entries | v1–v11; v8 **void** (non-importable file); current v11 row `7f3bccf3fc8e` |
