# D4 AEGIS-Tap (TapRisk) — test-look results

**The pre-registered claim rule was not met. The label is `competitive`, and D4 does not count toward H-G4.** The
stacked challenger was ahead of every comparator on every one of the eight primary paired comparisons, but only four
of the eight cleared the Holm-over-eight bar, and the separate state-cluster family of four also failed; the rule
requires all eight plus the state-cluster family plus the per-seed condition. The per-seed condition was met. This is
the one and only test look of D4: it was run once, by the lead, and nothing here is re-scored, re-read or revised.

**Written:** 2026-11-12, after the look. This file is the only place D4 test numbers are written up; the frozen
protocol (`downstream_taprisk.md`) is not edited.

## 1. What was authorised and what ran

| item | value |
|---|---|
| FREEZE record | `docs/preregistration/FREEZE_downstream_taprisk.json`, sha256 `c8e18904cfd1a7f7cd110e1c2c0b83089c6bb34f6c0bcdae0145c39d2915241c`, written by the lead 2026-11-11 13:11:53 EST, inside public commit `0dfd3d2` |
| candidate record it authorises | `FREEZE_CANDIDATE_downstream_taprisk.json`, sha256 `2bff8c924159ee7c90cc1687159ccbfe129c625dc9908732efcfc5577f7c8a1d` |
| split | `downstream_taprisk_split.json`, sha256 `a4a1fc7b…3298` |
| import-closure hash / common scoring hash | `f63ed306…3e99` / `1623ccbd…f0c3` |
| environment pin (`pip freeze --exclude-editable`) | `19a9cedf…4c67` |
| claimed → scored | 2026-11-12 00:56:02 → 01:19:41 EST, exit 0, host `comet`, pid 3003203 |
| sealed predictions | `predictions.parquet`, 37,639 rows, sha256 `32c4ddec81fb884a4941433c12685e5b880a6146eb2d3c6198ee8e55f6efbe17` |
| results | `results.json`, sha256 `96982b0b8149a92a5d03c144b1c4c1182c364ecbbe748dae9efe64286d433eb1` |
| registry | 219 rows under `taprisk/test_look` |

All look artefacts (`TEST_LOOK.json`, `predictions.parquet`, `PREDICTIONS_SAVED.json`, `SHA256SUMS`, `SCORED.json`,
`results.json`) are read-only (0444). No `--rescore-from-saved` was run and none will be: a disagreement there would
be a finding for the lead, not a second look.

Test blocks, as frozen: **test_known** = train/validation states at origin 2019, **test_new** = held-out states at
origin 2019; violation window 2020–2022. D4a (groundwater nitrate) is primary, D4b (surface-water disinfection
by-products) secondary. Challenger = `stack_rf_gbm` at its frozen configuration (LightGBM 15 leaves, min_child 20,
88 trees for D4a / 75 for D4b, 3 seeds; balanced RF level-0; L2-logistic meta-learner).

## 2. D4a groundwater nitrate — primary results

**test_known: n 24,732, 214 positives, 1,504 HUC8 clusters.**

| model | AUROC [95 % CI] | AUPRC | Brier |
|---|---|---|---|
| `stack_rf_gbm` (challenger) | **0.9504** [0.9318, 0.9659] | 0.526 | 0.0063 |
| `pennino_rf_hist` (history-augmented incumbent) | 0.9501 [0.9324, 0.9653] | 0.452 | 0.0802 |
| `pennino_rf_hist_rich` (history + rich features) | 0.9490 [0.9299, 0.9645] | 0.490 | 0.0805 |
| `pennino_rf` (published-form incumbent) | 0.9377 [0.9185, 0.9546] | 0.348 | 0.1113 |
| `location_knn25` (strongest simple, pre-registered for this set) | 0.8526 [0.8107, 0.8880] | 0.212 | 0.0075 |
| `state_rate` | 0.8300 [0.7986, 0.8596] | 0.039 | 0.0084 |
| `persistence` | 0.7936 [0.7537, 0.8329] | 0.457 | — |
| `ambient_rule` | 0.7332 [0.6850, 0.7781] | 0.020 | — |
| `size_source_logit` | 0.6582 [0.6132, 0.7023] | 0.017 | 0.0086 |

**test_new: n 6,558, 33 positives, 597 HUC8 clusters, 19 states.** Every interval on this set rests on **33
positives**; the width of these intervals is a statement about that count, not about the models.

| model | AUROC [95 % CI] | AUPRC | Brier |
|---|---|---|---|
| `stack_rf_gbm` (challenger) | **0.9130** [0.8545, 0.9569] | 0.255 | 0.0044 |
| `pennino_rf_hist` | 0.8949 [0.8313, 0.9413] | 0.178 | 0.1082 |
| `pennino_rf_hist_rich` | 0.8922 [0.8262, 0.9419] | 0.230 | 0.1097 |
| `pennino_rf` (published-form incumbent) | 0.7028 [0.6172, 0.7757] | 0.009 | 0.1457 |
| `persistence` (strongest simple, pre-registered for this set) | 0.7537 [0.6542, 0.8401] | 0.245 | — |
| `ambient_rule` | 0.7221 [0.6277, 0.7962] | 0.011 | — |
| `size_source_logit` | 0.5703 [0.4668, 0.6873] | 0.007 | 0.0050 |
| `location_knn25` | 0.5658 [0.4776, 0.6642] | 0.006 | 0.0055 |
| `state_rate` | 0.5000 [0.5000, 0.5000] | 0.005 | 0.0050 |

## 3. The claim rule, applied

Primary family: paired HUC8 cluster bootstrap (B = 2,000, percentile), Holm over **eight** comparisons — the
challenger against `pennino_rf`, `pennino_rf_hist`, `pennino_rf_hist_rich` and the set's strongest simple baseline,
on both test sets. All eight paired differences are positive.

| set | comparison | Δ AUROC [95 % CI] | p | Holm (m = 8) |
|---|---|---|---|---|
| test_known | − `pennino_rf` | +0.0128 [+0.0061, +0.0200] | 0.000 | **rejected** |
| test_known | − `pennino_rf_hist` | +0.0004 [−0.0030, +0.0038] | 0.835 | not rejected |
| test_known | − `pennino_rf_hist_rich` | +0.0014 [−0.0015, +0.0048] | 0.389 | not rejected |
| test_known | − `location_knn25` | +0.0978 [+0.0673, +0.1315] | 0.000 | **rejected** |
| test_new (33 positives) | − `pennino_rf` | +0.2103 [+0.1303, +0.2972] | 0.000 | **rejected** |
| test_new (33 positives) | − `pennino_rf_hist` | +0.0182 [−0.0080, +0.0473] | 0.191 | not rejected |
| test_new (33 positives) | − `pennino_rf_hist_rich` | +0.0208 [−0.0027, +0.0523] | 0.107 | not rejected |
| test_new (33 positives) | − `persistence` | +0.1593 [+0.0942, +0.2351] | 0.000 | **rejected** |

→ `holm_ok` **false** (4 of 8).

Separate state-cluster family on test_new (W1/W-d; state as the bootstrap unit, 19 states, Holm over m = 4), which
had to pass as well:

| comparison | Δ AUROC [95 % CI] | p | Holm (m = 4) |
|---|---|---|---|
| − `pennino_rf` | +0.2103 [+0.1398, +0.3322] | 0.000 | **rejected** |
| − `persistence` | +0.1593 [+0.0852, +0.2599] | 0.003 | **rejected** |
| − `pennino_rf_hist_rich` | +0.0208 [+0.0004, +0.0459] | 0.044 | not rejected |
| − `pennino_rf_hist` | +0.0182 [−0.0025, +0.0406] | 0.083 | not rejected |

→ `state_cluster_ok` **false**. The `pennino_rf_hist_rich` interval here excludes 0 nominally, but p 0.044 does not
survive Holm at m = 4 (its step threshold is 0.025), and the primary HUC8 version of the same comparison is
[−0.0027, +0.0523]. It is recorded because it is in the output, not as a result: a single nominal interval inside a
family that fails is not evidence, and promoting it after the fact is exactly what the pre-registered family forbids.

**Per-seed condition: met.** `seed_rule_ok` **true** — the paired point estimate is positive for each of the 3 GBM
seeds in every one of the eight primary comparisons (test_known vs `pennino_rf_hist`: +0.0003, +0.0002, +0.0001;
test_new vs `pennino_rf_hist`: +0.0214, +0.0175, +0.0130; the other six have larger margins). This is the one part of
the rule the data did satisfy: the direction of every comparison is stable across seeds, even where the size is not
separable from zero.

`claim_met` **false** → label **`competitive`**, as the frozen `label_if_not_met` specifies.

## 4. The honest reading

**Against the plain published incumbent on unseen states, the difference is large and not marginal.** On test_new the
challenger scores AUROC 0.9130 [0.8545, 0.9569] against 0.7028 [0.6172, 0.7757] for `pennino_rf`, a paired
+0.2103 [+0.1303, +0.2972] under HUC8 clustering and +0.2103 [+0.1398, +0.3322] under state clustering, with all 3
seeds positive and Holm rejection in both families (33 positives). AUPRC moves the same way, 0.255 against 0.009, and
the published-form incumbent's sensitivity on this set is 0.424 against a specificity of 0.779. A published
nitrate-risk model of this form transferred to states it never saw is substantially weaker than the stack, and that is
the comparison most readers will care about.

**Against the history-augmented incumbents, the challenger is not distinguishable.** The four paired differences are
+0.0004 and +0.0014 AUROC on test_known, and +0.0182 and +0.0208 AUROC on test_new (33 positives); all four intervals
include 0. The history-augmented incumbents are variants we built by giving the Pennino-form forest the same violation
history the stack uses, so the fair summary is that **the past-violation history, not the stacking or the gradient
boosting, carries most of what the model knows**. On known states `pennino_rf_hist` reaches 0.9501 against the stack's
0.9504. Where the stack does separate from them is calibration and ranking density rather than ordering: Brier 0.0063
against 0.0802 and 0.1082 (the incumbents are balanced-resampled and uncalibrated, so this is a known and expected
difference), and AUPRC 0.526 against 0.452 on test_known, 0.255 against 0.178 on test_new.

**The binding limit is power, not performance.** The unseen-state set holds **33 positives** in 6,558 rows across 19
states. A difference of 0.018–0.021 AUROC cannot be separated from zero at that count under cluster resampling, so the
two history-augmented comparisons were effectively undecidable before the look — the pre-registered paired MDE for this
set was far above the observed difference. Nothing about the result tells us the stack is equal to those incumbents on
unseen states; it tells us this test set cannot tell them apart. The reverse caution applies as strongly: the wide
unseen-state intervals are not evidence of a weak model, and the four Holm rejections that did land are not a claim,
because the pre-registered rule is all-or-nothing and it failed.

## 5. D4b surface-water disinfection by-products (secondary)

Pre-registered as secondary; it carries no claim and no H-G4 weight. test_known n 3,707, 412 positives, 897 HUC8;
test_new n 534, 42 positives, 225 HUC8.

| model | test_known AUROC | test_new AUROC (42 positives) |
|---|---|---|
| `stack_rf_gbm` | 0.8637 [0.8412, 0.8833] | 0.8644 [0.7937, 0.9246] |
| `pennino_rf_hist_rich` | 0.8593 [0.8363, 0.8793] | 0.8547 [0.7730, 0.9190] |
| `pennino_rf_hist` | 0.8542 [0.8308, 0.8751] | 0.8498 [0.7665, 0.9161] |
| `persistence` | 0.8275 [0.7996, 0.8508] | 0.8372 [0.7593, 0.9031] |
| `pennino_rf` | 0.8271 [0.8013, 0.8511] | 0.6151 [0.5259, 0.7045] |
| `location_knn25` | 0.7661 [0.7364, 0.7927] | 0.6113 [0.5121, 0.7111] |

Paired, test_known: vs `pennino_rf` +0.0366 [+0.0234, +0.0515]; vs `pennino_rf_hist` +0.0095 [+0.0052, +0.0138]; vs
`pennino_rf_hist_rich` +0.0044 [+0.0012, +0.0077]; vs `persistence` +0.0362 [+0.0243, +0.0494]. On test_new (42
positives) only the comparison against `pennino_rf` separates from zero: +0.2493 [+0.1556, +0.3449]; the others are
+0.0146 [−0.0045, +0.0375], +0.0097 [−0.0049, +0.0283] and +0.0272 [−0.0077, +0.0664]. The same pattern as D4a: a
clear distance from the plain published form, no separation from the history-augmented versions. These intervals are
nominal and uncorrected — D4b was not part of the primary Holm family — so they support no claim of any kind.

## 6. Numeric track (secondary, descriptive)

Concentrations rather than violation risk; pre-registered as descriptive, never in `claim_met` or H-G4. HUC8
bootstrap, quantile GBM median against the incumbent forest regressor and three medians.

| target | n | qGBM median R² | `pennino_rf_reg` R² | 90 % PI coverage [CI] |
|---|---|---|---|---|
| log10 HAA5 | 708 | 0.236 [0.142, 0.316] | 0.123 [0.049, 0.187] | 0.867 [0.837, 0.896] |
| log10 TOC | 697 | 0.293 [0.207, 0.365] | 0.145 [0.088, 0.194] | **0.590** [0.542, 0.635] |
| log10 bromide | 703 | 0.264 [0.156, 0.363] | 0.275 [0.181, 0.361] | 0.900 [0.869, 0.930] |

The TOC prediction intervals under-cover badly (0.590 against a nominal 0.90), as they did on validation (0.526) —
the target is heavily censored below the reporting limit. HAA5 under-covers mildly; bromide is at nominal. On bromide
the incumbent forest regressor is level with the quantile GBM. No recalibration was done: that would be a new
pre-registered change, and this track is reported as it was frozen.

## 7. Descriptive incumbent operating points

Pennino-form rule applied at its frozen threshold (not part of any claim):

| set | model | sensitivity | specificity |
|---|---|---|---|
| D4a test_known | `pennino_rf` | 0.916 | 0.840 |
| D4a test_known | `pennino_rf_hist` | 0.883 | 0.886 |
| D4a test_new (33 positives) | `pennino_rf` | 0.424 | 0.779 |
| D4a test_new (33 positives) | `pennino_rf_hist` | 0.636 | 0.882 |

## 8. What this result does not say, and the deviations it carries

- It does not say the stack is equivalent to the history-augmented incumbents, and it does not say it is better than
  them. Neither statement is supported: the test sets cannot separate them.
- No subgroup, metric, test set or comparator was promoted, demoted or re-weighted after the numbers were seen, and
  the claim rule was not re-read. The rule as frozen on 2026-11-11 is the rule applied above.
- Deviations carried from the frozen record, unchanged: the Pennino reproduction reached sensitivity 0.813 against the
  published 0.758 (outside ±0.05, in the incumbent's favour; specificity 0.815 exact); system attributes come from the
  2026 SDWIS snapshot, so systems that switched source or were consolidated are survivors; fit-row labels are censored
  at the scored origin; the numeric feature set omits the `rh_`/`sp_` rich features named in §11 of the protocol, HAA5
  collection dates run to 2021-12-13 rather than 2018–2020, and the log floors were chosen after the first validation
  run.
- Zero-catch and unlabelled systems are out of scope by the protocol's definition of the label.
- One wart in the single-look guard is recorded in the protocol and was not exercised here: if the claim-row write
  itself fails, the outer handler calls `abort()` twice, masking the original traceback and writing a second
  `test_aborted` row. It fails closed.
- Reproducibility of the scored path: after the 2026-11-11 change making forest prediction single-threaded, two
  validation dry runs produced byte-identical predictions and results. A stop-rule finding stands alongside it and is
  recorded in the FREEZE file: nine of 1,580 validation result values moved by at most 4.4e-16 against the last
  threaded run (eight `pennino_rf_reg` RMSE/R² values or interval bounds, one `pennino_rf` Brier bound), while all 176
  AUROC values were bit-identical.

## 9. Bottom line

D4 AEGIS-Tap is **`competitive`**. The challenger ranks drinking-water nitrate violation risk well on both test blocks
(AUROC 0.950 on known states, 0.913 on unseen states), is clearly ahead of the plain published incumbent form —
decisively so on unseen states, 0.913 against 0.703 — and is not separable from the history-augmented incumbents
we built as the stronger comparison (+0.0004, +0.0014, +0.0182, +0.0208 AUROC, all intervals including 0). The
pre-registered claim rule required all eight Holm comparisons plus the state-cluster family plus the per-seed
condition; only the per-seed condition and four of eight comparisons were met, so the claim is not made and D4 does
not count toward H-G4. The result stands as the single look recorded it.
