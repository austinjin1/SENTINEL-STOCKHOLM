# SENTINEL-Hydro (M6): retraction of the shared-residual diagnostic

**Written** 2026-12-07 by the M6 workstream agent (AI-assisted), at the lead's instruction.

**Authority:** `docs/plans/round3/LEAD_RULINGS_ROUND3_20261207.md`, section B, M6: "Residual diagnostic: RETRACTED. It
is in-sample for two of its three families. Write a short retraction note."

This note is a new file. The rule file and its addendum are 0444 and are **not** edited.

## What is retracted

The statistics of the shared-residual diagnostic of 2026-11-13, and every conclusion drawn from them.

**Rule and addendum (unchanged, 0444):**
- `docs/preregistration/hydromet_sota_residual_diagnostic.md`, sha256 `1414b7e3…6d9be`.
- `docs/preregistration/hydromet_sota_residual_diagnostic_addendum_01.md`, sha256 `756fd3eb…8b6f`.

**Outputs:** `sentinel_runs/hydromet/sota/residual_diag_v1/summary.json` and `per_endpoint.csv`, both written
2026-11-13 17:09 EST.

**Retracted values:**

| Endpoint | S | K | R²_cv | Verdict |
|---|---|---|---|---|
| `temp_c_mean` | 0.734 | 0.512 | −0.228 | indeterminate |
| `temp_c_7dadm` | 0.733 | 0.567 | −0.497 | indeterminate |

The DO endpoints were reported as "not computable", and that statement is withdrawn too.

The diagnostic wrote no registry row (by design, rule §6), so there is no row to supersede.

## Why

`scripts/eval/sota_hydromet_residuals.py` (`cmd_predict`) predicts the 256 inner sites with models that were partly
fitted on those same sites:

| Family | Members | Problem |
|---|---|---|
| F2, GBM | `forcing_gbm_ws_bag_s{0,1,2}` from `gbmwsbag_v1_s{k}` | These bags are **refits on the fit and inner sites**. They were scored on the inner sites they were refit on. Review W8 measured RMSE 0.84 °C on those sites against 1.94 °C held out (taken from the review, not recomputed here) |
| F3, physics | `air2stream_regional_ws` and `dosat_ratio[air2stream_regional]_ws` from `basews_v1` | These calibrate on fit **and inner** donor sites: 172 of the 256 inner sites (LEAD_DECISIONS part 27; `member_construction_ruling.json`) |
| F1, neural | `ealstm_ws_v1_s{k}` | Early-stopped on the inner groups but not trained on them. The only family that is held out |

S, K and R²_cv all compare residuals across families. With two of the three families partly in-sample, none of the
three statistics measures what the rule says it measures. Every verdict built on them is void.

## What changes, and what does not

**Withdrawn:** every sentence that rests on these numbers. In particular, the claim that the error is "common to
three unrelated families, time-varying, and unreachable by static covariates", so that the task is "input-limited
beyond discharge".

That claim is now **unsupported**. It has been neither shown nor refuted.

**Where it was cited** (those files stay as written; this note is their correction):
- the lead's design specification `LEAD_DESIGN_discharge_input_20261113.md` (`c920c1b9…`), "the finding it rests on";
- `LEAD_DECISIONS_20261110.md`, part 22;
- the "Evidence this entry rests on" paragraph of `hydromet_sota_discharge_input_entry.md`;
- the M6 round-3 plan, §2 and §3.2.

**Not affected:**
- **Discharge-input step 1** stands on its own stamp (row `e5204edddc21`): the bar of 0.10958 comes from G1, and the
  comparison is flow-scaled against unscaled members on identical rows. It is being finished with the clean stop.
- **Step 2** (the oracle), whose premise was the shared-error reading, is **dropped** (same lead rulings).
- **No registry row, test look, freeze or label** used these statistics.

**Not done:** the diagnostic is not re-run here. A held-out re-run (held-out members for all three families) would
need its own declared rule written before any number. The lead has not asked for one.
