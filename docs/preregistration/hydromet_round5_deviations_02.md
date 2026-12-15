# M6 SENTINEL-Hydro, round 5: deviations entry 02 — the R5-S reproduction gate FAILED, and it refutes R4-D13's
# causal attribution (2026-12-15)

**Written** 2026-12-15 by the M6 workstream agent (AI-assisted). Entry 01 is pinned in code-pin entry v6 and is not
edited; this is a new, append-only entry.

**Status: the pipeline is STOPPED and I have changed no tolerance.** Under the reproduce-before-you-report rule
(erratum `e8c2c99778e4`) no `expanded` or `expanded_subset` run may start, and the arm's own code enforces that. The
tolerance that failed was written from round 4's measurement; changing it after seeing a result is a post-hoc rule
change, so **it is the lead's to rule on, not mine.**

---

## D-4. The gate: `temp_c_7dadm` reproduced bit-exactly and `temp_c_mean` did not — the inverse of round 4

**The run.** `scripts/eval/hydromet_r5/r5s_arm.py --config base40 --fold R3_midwest_greatlakes`, under code-pin entry
v6 (sha256 `a5717f80…`, row `6621b0bed3b4`), the **`sentinel2`** project environment, CPU, 4 threads, `nice 10`,
0.76 CPU-h. Gate record
`$RUNS/hydromet/round5/loro/base40/R3_midwest_greatlakes/s0/gate_repro.json`, sha256
`f4c13ae7d11057261c44ab066f589b8376b39a484108e42df54dea6d6a0f1496`. Reference: round-3 G1c's registered
`pred_scored.npz` for the fold, sha256 re-checked against the stamped K2 input manifest before comparing.

| Endpoint | Form | Tolerance (from R4-D13) | Measured | Result |
|---|---|---|---|---|
| `temp_c_mean` | direct | max \|Δ\| = **0** (bit-identical) | max \|Δ\| **0.110889 °C**, RMS 0.007591 °C, 455,832 cells | **FAIL** |
| `temp_c_7dadm` | derived | max \|Δ\| ≤ 0.0949 °C, RMS ≤ 0.0046 °C | max \|Δ\| **0.0**, RMS **0.0**, 455,364 cells | **PASS** |

Finite-cell masks are identical for both endpoints. No prediction file was written, by the script's own rule.

**Round 4 measured exactly the opposite on this same fold** (R4-D13, row `297f3ed84691`): `temp_c_mean` bit-identical
at max \|Δ\| 0.0, `temp_c_7dadm` off by max \|Δ\| 0.0949 °C / RMS 0.0046 °C.

### The fit is structurally identical, which is what makes this conclusive

Every member of the round-5 gate matches round-4's `x_abl_repro` on the same fold, field for field:

| Member | n_train | n_inner | best_iteration | n_columns | refit_rows | identical |
|---|---|---|---|---|---|---|
| inst `T\|1000\|0.25` | 1,388,828 | 1,518,489 | 386 | 103 | 1,607,363 | **yes** (incl. `grab_row_weight` 2.120174964402941) |
| amp `T\|1000` | 866,021 | 331,719 | 63 | 86 | 991,276 | **yes** |
| direct `T_mean\|1000` | 919,305 | 354,422 | 1,065 | 86 | 1,056,030 | **yes** |

Selected forms are identical too (`temp_c_mean` direct/1000, `temp_c_7dadm` derived/1000/0.25). The only fields that
differ are wall timings. So the two runs trained the same members on the same rows to the same number of trees — and
produced predictions that differ on one endpoint and agree bit-for-bit on the other, with the endpoints swapped
between runs.

### What this refutes

R4-D13 recorded: *"Probable cause, not yet proven: LightGBM's multithreaded training is not bit-deterministic when
rows carry weights. The derived form's instantaneous T model uses weighted grab rows (weight 2.12); the direct form
has no weights and reproduces exactly."*

**That attribution is contradicted.** Here the **derived** form — the one fed by the weighted instantaneous-T model —
reproduced **bit-exactly**, while the **unweighted direct** form did not. The weighting hypothesis predicts the
opposite of what was observed. The honest reading is that LightGBM's multithreaded non-determinism on this path is
**general**, and which member it bites varies between runs; row weights are not the mechanism, or not the only one.

R4-D13 flagged its own hypothesis as "not yet proven". It is now disproven, by a run that was built to reproduce it.

### What this does NOT change: round 4's verdict stands

Stated plainly so the finding is not read as larger than it is.

1. **G-S did not refit G1c.** It compared round-4 arms against round-3 G1c's **stored** predictions, so the refit
   noise enters only through the round-4 arms' own fits.
2. **The magnitude is the same order round 4 disclosed**, and negligible against the quantities that decided the
   gate: RMS 0.0076 °C against an error RMSE of about 2.5–2.7 °C is roughly 0.3 % relative, which moves a pooled
   MSE/Var by order 1e-5 — R4-D13's arithmetic, and it holds for `temp_c_mean` as it did for `temp_c_7dadm`.
3. **The round-4 margins were not close.** R4-A nested missed the bar by 0.00379556 (3.84 % relative) and H-C's
   in-sample oracle over the whole family reached only 0.0993515 against 0.09894224. Both are orders of magnitude
   outside refit noise. **Nothing about the G-S STOP or the closed-family finding is affected.**

**What it does change is a disclosure's scope.** The G-S record carries a 7-DADMax-only refit-noise disclosure citing
row `297f3ed84691`. On this evidence the noise affects **both** endpoints, so that disclosure understated it. The
substance of G-S is unaffected; the record's wording is not complete, and the lead may wish to note that against the
closing record.

### For the lead: the tolerance is a rule change and I have not made it

The gate encoded round 4's *observation* (`temp_c_mean` bit-identical) as if it were a *law*. On this evidence it is
not one. Options, stated neutrally; **M6 has changed nothing and the expanded runs remain blocked:**

1. **A symmetric tolerance on both endpoints**, set from measurement rather than from one run — for example
   max \|Δ\| ≤ 0.15 °C and RMS ≤ 0.01 °C, which bounds both runs observed so far with margin. Smallest change; makes
   the gate test what it was meant to test, namely that the code path is the same recipe rather than that LightGBM is
   deterministic.
2. **Run the gate on further folds first** and set the tolerance from the distribution of refit noise across them,
   at roughly 0.76 CPU-h per fold. More evidence, ~4 CPU-h, and it would also show whether the affected endpoint
   varies by fold.
3. **Make LightGBM deterministic** for round-5 fits (`deterministic: true`, `force_row_wise`). The lead declined this
   for round 4's frozen recipes and it would make round-5 arms non-comparable with round-4 ones, so M6 does not
   recommend it.
4. **Gate on member identity instead of prediction identity** — the member table above matched field for field, and
   it is arguably the stronger evidence that the recipe is unchanged. Weaker in one respect: it would not catch a
   defect in prediction assembly downstream of the members.

**M6's recommendation is (1) with (2) as its evidence base:** run the remaining five base40 gates, publish the refit
noise distribution, and set a symmetric tolerance from it before any expanded run. That keeps the tolerance derived
from measurement, which is the property it lacked.

---

## Records

| Item | Location |
|---|---|
| This entry | `docs/preregistration/hydromet_round5_deviations_02.md`, 0664 |
| Gate record | `$RUNS/hydromet/round5/loro/base40/R3_midwest_greatlakes/s0/gate_repro.json`, sha256 `f4c13ae7d11057261c44ab066f589b8376b39a484108e42df54dea6d6a0f1496` |
| Gate log | `$RUNS/hydromet/round5/logs/r5s_gate_R3.log` |
| Round-4 reference | `$RUNS/hydromet/round4/loro/x_abl_repro/R3_midwest_greatlakes/s0/info.json`; row `297f3ed84691` |
| Arm | `scripts/eval/hydromet_r5/r5s_arm.py`, pinned in v6 (row `6621b0bed3b4`) |
| Entry 01 | `docs/preregistration/hydromet_round5_deviations_01.md` (not edited; pinned in v6) |
