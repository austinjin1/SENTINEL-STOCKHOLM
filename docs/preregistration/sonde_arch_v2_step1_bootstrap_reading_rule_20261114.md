# SENTINEL-Sonde (M1) step-1 gate — site-bootstrap diagnostic: reading rule, declared before the number exists

Written by the M1 workstream, 2026-11-14 (time from `date` in the command that wrote this file; the file's sha256 and
mtime are sent to the lead so that they can be checked against the first output). Authorised by the lead on
2026-11-14 as a DIAGNOSTIC of the stamped step-1 statistic (V06 of `sonde_arch_v2_deviations_v2.md`, stamp row
`00643e95cffb`), with three conditions: this rule is declared before the computation; the CI is not a decision input
and the stamped V06 rule stands exactly as stamped; the three horizons are reported separately alongside the mean.
No refit, no GPU, no registry row, no change to any pinned file. Whatever the number says, it is reported.

## 1. The statistic, exactly as stamped (`scripts/train/sonde_v2_step1.py`, `step1_statistic`, `phase_eval`)

For each decision variable v ∈ {temp_c_mean, do_mgl_mean} and each horizon h ∈ {3, 5, 7}, on the held-out rows of
`pred_hf.npz` / `pred_gbm.npz` (same `si`, `ti`, `sites`, `pp_sha256`, asserted by `phase_eval`): a row is scored
if the issue day passes v's reference-window issue rule, the target on day t + h is finite, and BOTH arms have a
finite 19-level forecast (a row lacking either is dropped for both and counted). CRPS of a row = 2 × mean pinball
loss over the 19 levels 0.05 … 0.95 (`crps_pinball`). Per site with ≥ 30 scored rows at that horizon: skill =
1 − mean CRPS(SONDE-HF) / mean CRPS(GBM-NWP Q19). Per horizon: the MEDIAN of the site skills. Per variable: the MEAN
over the three horizons. Decision (stamped, unchanged by this file): BUILD if that per-variable mean is ≥ 0.01 for
EITHER variable; otherwise DO NOT BUILD. The point estimates come from `phase_eval` / `STEP1_RESULT.json`; this
diagnostic recomputes them by calling the same stamped function and must reproduce them exactly before any bootstrap
value is reported (a mismatch stops the diagnostic).

## 2. The bootstrap (site resampling)

Sampling unit: the held-out SITE (fold 0 of the basin split; 208 sites carry rows). For each of B = 2,000 resamples
(seed 20261114, `numpy.random.default_rng`): draw 208 sites with replacement from the 208; take every row of each
drawn site, relabelling each draw as its own site so that a site drawn k times enters the per-horizon median k times;
apply the stamped statistic unchanged (the ≥ 30-row filter inside the resample, the same row drops). Record, per
variable: the mean over horizons, and each horizon's median site skill. Report, per variable and per horizon: the
point estimate (from the unresampled data), the percentile 95 % interval [L, U] = (2.5th, 97.5th percentiles) of the
bootstrap distribution, its half-width w = (U − L) / 2, and the share of resamples with the per-variable mean ≥ 0.01
and ≥ 0. Within-site temporal dependence is preserved (whole sites are drawn); it is not otherwise modelled.

## 3. Reading rule (per variable, on the mean over horizons — the quantity the stamped threshold is applied to)

Let θ̂ be the stamped point estimate, [L, U] its 95 % site-bootstrap interval, w its half-width, and T = 0.01.

- **"T is inside the noise"**: L ≤ T ≤ U. The site variance of the statistic alone cannot distinguish the point
  estimate from the threshold; the decision the stamped rule reaches on θ̂ is then a decision on a margin smaller
  than its own measured noise.
- **"Comfortably outside"**: T ∉ [L, U] and the nearer interval bound is at least one half-width away from T, i.e.
  min(|L − T|, |U − T|) ≥ w (equivalently, for a near-symmetric interval, |θ̂ − T| ≥ 2w). The threshold is clear of
  the interval by at least the interval's own width.
- **"Indeterminate"**: every other case — T ∉ [L, U] but the nearer bound is within one half-width of T. Reported as
  indeterminate, not rounded to either of the above.

Also reported, not part of the reading: per horizon, whether the three 95 % intervals of the median site skill share
a sign and exclude 0 ("sign consistent across horizons") or not; the share of resamples at or above T; and the bias
of the bootstrap mean relative to θ̂.

## 4. What this diagnostic does and does not measure

It measures the sampling variability of the stamped statistic over held-out SITES, for the one fitted seed of each
arm. It does NOT measure seed-to-seed variance of SONDE-HF (`SEEDS["step1"] = [0]`; a second fit is held pending the
lead's ruling after this result) nor the variability of the GBM comparator under its own seed, nor model error
common to both arms. A "comfortably outside" reading therefore says the margin is clear of site noise only.

## 5. Procedure and outputs

Script: the workstream's `bootstrap_step1_statistic.py` (scratch directory `m1_f03_followup/`), which imports the
stamped driver module and calls its `step1_statistic`, `H_DECISION`, `VARS_DECISION`, `S1["min_rows_per_site"]` and
the same `prepare_v2(blocks=("train",), roles=("train",), use_weather=False, use_catchment=False)` data build as
`phase_eval`. Runs only once `pred_gbm.npz` exists (end of the GBM phase); CPU only, ≤ 4 threads. Output: a JSON in
the scratch directory with every number of §2–§3 and the three readings per variable; its sha256 is reported to the
lead with the numbers. Nothing is written to the registry, to `sentinel_runs`, or to any pinned file.
