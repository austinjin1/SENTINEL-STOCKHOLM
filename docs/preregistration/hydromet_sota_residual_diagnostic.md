# M6 SENTINEL-Hydro — shared-residual diagnostic: the reading rule, written before any number

**Written by the lever engineer:** 2026-11-13, time from `date` immediately before writing (see §9). Authorised by the
lead's ruling of 2026-11-13 ("the shared-residual diagnostic: authorised as a separately declared step") on the
condition that the interpretation rule is written **before** the decomposition is computed, so that its mtime can be
checked against the first number — the same check the lead applied to `stop_rule.json` at 14:39:32 against the first
D2 fit at 14:39:45.

**No number of this diagnostic exists at the time of writing.** Nothing has been computed, no residual file has been
produced, and the script named in §6 has not been written. If any of that were already on disk, this file would be
worthless and I would say so instead.

## 1. The question, and the only two answers this can give

The best things on the inner rows beat our arms. A stack beats its members by **variance reduction** over decorrelated
errors; a single structured model can only beat a stack by removing **bias** — error that every family gets wrong in
the same direction. So:

- **"Shared and structured"** — the error that survives averaging is common across unrelated model families and lines
  up with physical covariates. A process-structured model has something to remove. This would be evidence for
  proposing a DO stage in a later round.
- **"Idiosyncratic / no headroom"** — what survives averaging is small, day-scale and unexplained by the covariates we
  hold. Architecture is not the binding constraint on these rows, and a stack is the right answer to this task.

A third outcome, **"indeterminate"**, is allowed and will be reported as such. Forcing a verdict where the statistics
do not give one is the failure mode this file exists to prevent.

## 2. What this diagnostic licenses: nothing

It is **not** a validation number, not a claim, not a label, and not an input to any selection. It cannot revive an
arm, reopen a gate or change a stop. `HOLD_VAL_SCORING` is untouched by it. Its only use is to inform the lead's
decision about whether a DO stage is worth proposing in a later round, and to be reported with this round's negative.
G-DO stays closed regardless of the outcome; only the lead opens it.

## 3. Rows, and what is never touched

- **Inner rows only:** the 256 reference inner sites × train block, the same cell the lever decision metric uses.
- **No validation row, no test row, no England row.** No test-role site, no reserved site, no M1-reserved site; the
  loaders' existing guards (`sentinel.data.reserved`, `sentinel.hydromet_sota.reserved`) apply unchanged.
- **No new fit, no GPU, CPU only, ≤ 6 threads**, predictions emitted from checkpoints already on disk.
- **No arch-v2 artefact.** The families below are M6 v1 and lever models, which are mine. Arch-v2 checkpoints, inner
  tables and run records are not read (joint-val ruling §3). If the diagnostic turned out to need one, it stops here
  and the lead is asked.

## 4. Families, endpoints and preprocessing

Three **unrelated** model families, each reduced to one prediction per cell before anything else:

| family | members | reduction |
|---|---|---|
| F1 neural | `ealstm_ws_v1_s{0,1,2}` (v1 reference) | model-space mean over seeds |
| F2 GBM | the frozen forcing-GBM bag (`forcing_gbm_ws_bag`), and the lever bag `sota_gbm_C1a_bag_s{0,1,2}` where it exists | model-space mean over seeds, then bag |
| F3 physics | `air2stream_regional_ws`, `dosat_ratio[air2stream_regional]_ws` | as fitted (one member per endpoint) |

Endpoints: the 4 primary (`temp_c_mean`, `temp_c_7dadm`, `do_mgl_mean`, `do_mgl_min`), each read **separately**;
temperature and DO are never pooled into one verdict, because the whole point is that they may differ.

Cells: a (site, day) cell enters only if the observation is approved and **all three families** have a finite
prediction for that endpoint; a site enters an endpoint only with ≥ 60 such days. Residual
r_f(s,t) = prediction − observation, in the standardised model space the inner criterion uses, so that endpoints are
comparable. Every count (sites, days, groups dropped) is reported.

## 5. The three statistics, with their arithmetic

For each endpoint v, over the common cells:

1. **Shared fraction S.** c(s,t) = (1/3) Σ_f r_f(s,t) is the common-mode residual.
   **S = Var[c] / ((1/3) Σ_f Var[r_f])**, variances over all common cells.
   Reference points, stated now: three identical families give S = 1; three independent families of equal variance
   give S ≈ 1/3. S is what a stack cannot remove.
2. **Structure of the common mode.** Decompose Var[c] into
   (i) **between-site** — variance of the per-site mean of c;
   (ii) **seasonal** — variance of the per-site monthly means after removing the site mean;
   (iii) **day-scale remainder** — the rest.
   Report the three as fractions of Var[c]; define **K = (i) + (ii)**, the part that is not day-to-day noise.
3. **Explained structure R²_cv.** Regress the per-site mean of c on the physical covariates we already hold —
   catchment area, baseflow index, upstream reservoir/dam storage, snow fraction, urban/effluent fraction, canopy
   cover, elevation, mean annual air temperature — by ordinary least squares with **leave-one-basin-group-out**
   cross-validation (20 inner groups), and report the out-of-sample **R²_cv** (1 − SSE/SST on held-out sites). In-sample
   R² is reported next to it and decides nothing.

CIs: percentile bootstrap over **basin groups**, B = 2,000, for S, K and R²_cv. Thresholds below are applied to the
**point estimates**; the CIs are reported and are not a second gate.

## 6. The verdict rule, fixed here

Per endpoint, in this order:

- **Shared and structured** if **S ≥ 0.50** and **K ≥ 0.50** and **R²_cv ≥ 0.20**.
- **Idiosyncratic / no headroom** if **S < 0.50**, or if **K < 0.33 and R²_cv < 0.10**.
- **Indeterminate** in every other case, reported as "indeterminate" with the three numbers, and nothing is concluded
  from it.

Thresholds are fixed now and are not tuned afterwards. If the computation makes a threshold look badly chosen, the
observation is reported as a deviation with the number that prompted it; the verdict still follows the rule as written.

**Stated in advance, so that it can be wrong:** on the lever evidence (DO carries ~3× temperature's standardised error
and did not move when labelled stations nearly tripled, while chemistry targets moved 8–13 %) I expect **DO** to come
out *shared and structured* and **temperature** to come out *idiosyncratic / no headroom* or *indeterminate*. If DO
comes out idiosyncratic, that is evidence against proposing a DO stage, and I will report it as such.

Script: `scripts/eval/sota_hydromet_residuals.py` (unhashed path), to be written after this file. It writes
`<runs>/hydromet/sota/residual_diag_v1/` and registers nothing: the diagnostic produces no registry result row, since
it is not a result about a model's skill. The run's artefacts carry the sha256 of this file.

## 7. What would invalidate it

- Fewer than 3 families, or fewer than 15 basin groups with ≥ 1 scored site, on an endpoint → that endpoint is
  reported as not computable, not as a verdict.
- Any family whose residuals come from a different row set than the others → stop; the common-cell rule exists to
  prevent exactly that.
- Any need for a new fit, a GPU, a validation row or an arch-v2 artefact → stop and ask the lead.

## 8. The bound that travels with every statement of this round's negative

Discharge has only ever been an **auxiliary target**, never an input, because the protocol forbids it as an input for
operational realism. So "no headroom" is established for **labels** and for **architecture within our input set** — it
is **not** established for inputs. The oracle test (give a model an observed in-situ input on inner rows and see
whether the error drops) has never been run. This sentence is reproduced wherever the negative is stated.

## 9. Times

Created 2026-11-13 **16:43:49 EST** (filesystem mtime of the first write). The file is read-only (0444).
**Correction, 16:44 EST:** the first write of this section said "16:45 EST", which was an estimate made from a
`date` run at 16:42 — the rule in this project is that no written time is ever estimated, so it is replaced here
with the filesystem time of that write and the correction is left visible rather than silently fixed. The edit
changed only this paragraph; no rule, threshold or expectation above was touched, and no number of the
diagnostic existed at either time.
The lead checks its mtime against the mtime of the first output file in `residual_diag_v1/`; if the output is older,
the diagnostic is void.
