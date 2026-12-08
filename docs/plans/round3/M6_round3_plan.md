# M6 SENTINEL-Hydro (code key `hydromet`): round-3 plan review and proposals (phase 1, no fits)

**Written** 2026-12-07 15:45 EST (time from `date`) by the M6 workstream agent (AI-assisted), for the lead.
**Status:** proposal only. It is not a pre-registration and not a result.
- No model was fitted.
- No validation metric was computed on any new arm.
- No label value in a reserved or unseen block was read.
- Nothing was written to the registry.
- No existing file was edited.

**How it was made.**
- **Read:**
  - the round-3 brief;
  - `M6_architecture_plan.md`;
  - the M6 parts of `LEAD_DECISIONS_20261110.md`: rules 1–6, the 12:26 rulings, parts 5–6, 14.2, 17–18, 20, 22–23 and 27;
  - the M6 rows of `SYNTHESIS.md`;
  - both M6 handoffs;
  - amendment §2 and §9–§10, and arch-v2 lead rulings §2.1 and §2.4;
  - deviations entries 4–5 and the entry-5 rulings;
  - the discharge-input entry and its rulings, and both lead design files;
  - the residual diagnostic, its addendum and its `summary.json`;
  - the EA protocol (v1.2 on disk), the allocation note and `ea_split.py`;
  - the M6 items of `REVIEW_REPORT_CODEBASE_2026-11-24.md`;
  - the M6 lines of RESULTS.md;
  - registry rows, filtered by exact experiment and model match, never by substring.
- **Ran:** read-only scripts in my session scratchpad, counts and metadata only:
  1. an inventory of all 9,318 `M6-hydromet` registry rows;
  2. forcing-source coverage;
  3. ranges of the T-E common-schema statics, US training pool against the EA catalogue;
  4. the canonical England split preview (`split_body(0.5)`) plus three alternative England cells from catalogue dates. The preview reproduced core sha256 `1395957e…0246` and the published counts, and wrote nothing.

  For review item W8 I also ran `git diff 0dfd3d2 -- sentinel/hydromet_sota/gbm.py`.
- **Literature:** one helper agent ran the web sweep. I re-opened the load-bearing items myself.

**Tags.**
- **[F]:** opened by me today.
- **[RV]:** repo value read today.
- **[M]:** metadata count made today.
- Every other tag means **unverified by me**:
  - **[H]:** opened today by the helper agent, not re-opened by me;
  - **[S]:** search snippet only;
  - **[R2]:** carried over from the round-2 M6 plan and not re-opened today;
  - **[U]:** unverified.

---

## Summary

- **Status.** Competitive on `M6/test` (0 of 28 won). Negative on `M6N` temperature (+0.161 °C RMSE against the GBM).
  - Round v2 is negative on the inner cell:
    - D1's gate failed (0.0205 against 0.03);
    - D2 stopped at 3 fits (0.12439 against a bar of 0.11890);
    - D3 (0.11186) is behind the references-only stacks (0.11129 and 0.10996).
  - **No M6 job may run** until the lead rules on the open B-2 closure (§3.1).
- **What round v2 measured.** The binding fact is *who can use the information*, not capacity.
  - Adding about 3.5k WQP grab-sample stations cut J_sonde by **9.7 % for the GBM G1 and 7.5 % for G2**.
  - The same stations cut it by only **2.1 % for D1 and 3.3 % for R-TD, and by −0.9 % for R-TD-W**.
  - The grab-form GBM is the best single model on every inner metric, J_grab included.
- **Top proposal, C1: δ-A2S-T.**
  - **What it is:** a differentiable air2stream whose 8 bounded parameters are learned from catchment attributes (no prior art found [H]). Its only weather input is air temperature, optionally with a discharge estimate made from forcings.
  - **Claim:** prior physical structure plus input parsimony degrade less than a GBM under geographic shift *and* forcing-product shift.
  - **Gate:** a new US leave-region-out development cell, before any England number.
- **Test block: T-E zero-shot.** EA test-role groups × 2023-10-01 to 2026-09-30, never downloaded.
  - 141 temperature and 123 DO stations in 21 groups; G_eff 11.15 and 12.07 (reproduced today).
  - MDE with Holm-6, best case: about 0.019 KGE (temperature mean) and 0.031 KGE (7-DADMax).
  - With a group-balanced primary statistic (a lead decision): 0.014 and 0.022.
- **P(scoped label).** These are subjective estimates.
  - C1: about 4 % (2–8 %).
  - C2, a transfer-weighted stack: about +1 %.
  - C3, a δ oxygen-sag model: about 1.5 %.
  - Any M6 label at the T-E look: **about 6 % (4–10 %)**. The most likely outcome is "competitive" or "negative", now measured on a real cross-country block.
- **Cost and timing.** About 16 GPU-h and about 70 CPU-h in all. The look would come around early to mid January 2027.
- **Blockers:**
  - the B-2 ruling;
  - the EA protocol version, plus a lead-written file for `G_EFF_NO_READING`;
  - the T-E entry, the split writer and M1's draw;
  - a schema defect found today: England's lat/lon are 100 % outside the US training range;
  - the forcing-product choice;
  - retraction of the residual diagnostic.

---

## 1. Where the model stands

### 1.1 Every test look and label so far

| Look (single, 2026-11-09) | Block | Registry | Result | Label |
|---|---|---|---|---|
| `M6/test` (`FREEZE_hydromet.json`; freeze snapshot `ccce1ac59b1e`; 1,785 rows; Holm over 28) | FINAL test-role sites × WY2024–25 | Δ median KGE of `ealstm_ws_full` against the best GBM | Temperature mean −0.0056 [−0.0199, 0.0032] `68ada1712da5`<br>7-DADMax +0.0040 [−0.0067, 0.0178] `be20e1a260b4`<br>DO mean −0.0003 [−0.0199, 0.0346] `bcf14c43b409`<br>DO min +0.0126 [−0.0182, 0.0456] `fd5deadf5f85`<br>Against physics, CI > 0 on all four: +0.0168 `3338c3b68756`, +0.0140 `f32dc1870274`, +0.0902 `8a7c1eef082b`, +0.0706 `de73f32c83ec` | **Competitive** (0 of 28 won) |
| `M6N/test` (117 rows; Holm over 4) | Track-N test-role WQP stations × test block (38 / 36 groups) | Δ median RMSE against the best GBM | Temperature **+0.161 °C [0.095, 0.246]** `b6e45915aefd`, every seed worse<br>DO −0.012 [−0.063, 0.051] mg/L `da0c25b35678` | **Negative** (temperature) |
| `M6N/test_sens427` (116 rows) | Same block, pre-declared sensitivity | — | Δ and CI move by ≤ 0.005 | — |

There are 0 registry rows under `M6EA/*`, `M6/test_b`, `M6R/*` or `M6E/*` [RV]. No other M6 test look exists.

### 1.2 Best development numbers on live tracks, against the bar

**Arch-v2 inner cell.** The cell is 256 inner sites × the train block, and the criterion is J_sonde: target-balanced standardised MSE over the four primary targets (lower is better). Values are 3-seed means unless marked "single", with superseded rows dropped.
- The lead's binding sentence applies: no number from this split estimates generalisation (part 27).
- The bar is G1's **0.10958** (discharge-input rulings §2).

| Model (label form) | J_sonde | Rows |
|---|---|---|
| **G1 GBM (grab): the bar** | **0.10958** | `bb41e4263398` `e370326c424b` `5f702b67b37e` |
| G2 PF-GBM (grab) | 0.10976 | `eb88999d2736` `6a1853fa7a02` `b3be77a81fdd` |
| References-only stack with R-TD-W (no-grab members) | 0.10996 (single) | `fae3f4e8ac3d` |
| References-only stack (no-grab) | 0.11129 (single) | `24a55049beb1` |
| D3 SENTINEL-Stack (no-grab) | 0.11186 (single) | `c575aa8884f7` |
| D1 GSO-MT, grid point g1 (grab, early-stopped) | 0.11752 | `12f593e373a7` `3f22d57e2408` `1014f693a843` |
| D1 ablation (b), independent heads (grab) | 0.11836 | `0e9335826401` `4164d6c7272b` `e6cd443c8d83` (supersedes `ddfba2a8fa81`) |
| G2 (no-grab) | 0.11865 | `d83d210491fb` `1bed75762bba` `de1d08a4a7f5` |
| **D1 claim form** (`abl_nograb`) | 0.11998 | `49b05d152e26` `678c91355a39` `c14fdc185ef3` |
| D2 ThermOx-T grid, seed 0 (grab): g1 / g2 / g3 | 0.12029 / 0.13976 / 0.12439 | `6ddedc11a6b0` `0d9c932025e3` `77965b10bf2b` |
| R-TD with grab (`fixed`) | 0.12085 | `be0e607f348a` `65ab2d692547` `a79092f4d84b` |
| G1 (no-grab) | 0.12138 | `20bc669aa633` `d9f114b2596e` `5b94a2fa2742` |
| R-TD-W published / with grab | 0.12252 / 0.12358 | `e6a05b50d0cb` `e4c328830000` `97785d664ce7` / `142ffd43fc3b` `42e622e08267` `2a14e7d524e2` |
| R-TD published (no-grab) | 0.12493 | `74950e050220` `c105f2c8de34` `30f474111279` |
| P physics (regional air2stream + DO ratio) | 0.14544 (single) | `bf99badf22c4` |

**J_grab** (358 inner grab-sample stations) [RV], best to worst:

| Model | J_grab |
|---|---|
| G2 grab | 0.266 |
| G1 grab | 0.273 |
| R-TD-W with grab | 0.274 |
| D2 g3, seed 0 | 0.286 |
| R-TD with grab | 0.297 |
| D1 g1 | 0.297 |
| GBMs, no-grab | 0.32–0.34 |
| P | 0.502 |

**Lever track** (`M6SOTA/inner_v1`; primary inner MSE; reference `ealstm_ws` 0.117862; a lever "moves" only at Δ ≤ −0.006). No lever moved.

| Lever | Primary inner MSE | Δ against the reference |
|---|---|---|
| C1a | 0.116926 | −0.0009 |
| C2a | 0.118421 | +0.0006 |
| C1b, seed 0 only | 0.122183 | — |
| C2b, seed 0 only | 0.118925 | — |

**Live tracks with no development number at all:**
- T-E: 0 `M6EA` rows.
- Track R: the cross-validation cell `M6R/cv_v1` has had complete predictions since 2026-11-11 and has never been scored (§3.6).

### 1.3 Spent blocks

- **`M6/test`:** FINAL test-role sites × WY2024–25. Spent 2026-11-09.
- **`M6N/test`:** track-N test-role stations × the test block. Spent 2026-11-09.
- Neither is ever trained, tuned or claimed on again.
- Track R's test cells are the same cells as `M6/test`. An `M6R/test` look would therefore be secondary and could claim nothing.
- **Used for selection (not test blocks):**
  - the US validation cell, through six v1 selection cycles;
  - the arch-v2 inner cell.

### 1.4 Reserved unseen blocks still available (counts and power from metadata only)

**MDE method.** MDE ≈ MDE₀·√(14 / G_eff).
- MDE₀ = 0.014 / 0.022 / 0.07 / 0.06 KGE for temperature mean / 7-DADMax / DO mean / DO min, at 80 % power and α = 0.05.
- The worst Holm-6 step multiplies this by 1.24 (amendment §9.1).
- These are best-case figures: one comparator, and the US between-group variance. That variance is unverified for zero-shot and probably optimistic.

| Block | Cell | Stations / G / G_eff | MDE (α = 0.05) | MDE (Holm) | Status |
|---|---|---|---|---|---|
| **T-E**, EA England. Reserved 2026-11-09; never downloaded | Test-role groups × 2023-11-12 to 2026-09-30 | Temperature 141 / 21 / 11.15<br>DO 123 / 21 / 12.07 ([M], reproduced today) | 0.016 / 0.025 / 0.075 / 0.065<br>Heatwave RMSE ≈ 0.5 °C | 0.019 / 0.031 / 0.094 / 0.080<br>Heatwave ≈ 0.62 °C | Split not frozen; T-E entry never written |
| T-E with a group-balanced estimator (option, §6.4) | Same cell | Effective G = 21 | 0.011 / 0.018 / 0.057 / 0.049 | 0.014 / 0.022 / 0.071 / 0.061 | Lead decides before any EA reading |
| T-E alternatives counted today (**not proposed**) | Test-role × 2012 to 2023-09<br>Test-role × all years | 481 / 26 / **8.54**<br>583 / 28 / **9.50** [M] | Worse than the primary cell | — | A wider window adds stations but **lowers** G_eff |
| T-E zero-shot go/no-go | Train- and val-role groups × EA-val | Temperature 141 / 20 / 6.53<br>DO 131 / 18 / 6.18 [M] | — | — | Direction only (ruling E-1) |
| T-E fine-tuned go/no-go | Val-role groups × EA-val | 46 / 8 / 3.15<br>DO 44 / 7 / 3.09 | — | — | Decides nothing (ruling E-1) |
| T-B, US future year | FINAL test-role sites × WY2026, after 2027-06-30 | 317 / 315 / 155 / 164 sites in 33 / 31 / 19 / 19 groups | 0.017 / 0.027 / 0.09 / 0.08 | 0.021 / 0.034 / 0.11 / 0.10 | One joint look with v1 |
| N2 | Track-N test-role stations × WY2026 | 38 / 36 groups | — | 0.12 °C / 0.09 mg/L (Holm-2) | Joint look |
| T-D | Historical loggers | — | — | — | Descriptive only; no label possible |

**England's power ceiling is about 21 independent groups.** No choice of time window raises it. Only the estimator choice of §6.4 changes the effective G.

---

## 2. What round v2 tried and what it showed

### 2.1 Arm by arm

**1. Levers on the EA-LSTM**
- **What was tried:**
  - C1a: +41 USGS sites and +3,545 WQP grab-sample stations, weak-label batch share 0.25;
  - C1b: the same data, batch share 0.5;
  - C2a: log-Q as an auxiliary target;
  - C2b: C2a plus 404 discharge-only sites.
- **Outcome:** none moved the loss by more than one seed SD. 4 of 8 configurations were used; C12 and C4a were not run (RESULTS 2026-11-10).
- **Information or capacity?** More labels and a hydrologic auxiliary target do not reach the EA-LSTM. The same labels help trees (item 2).

**2. References (R-TD and R-TD-W in both label forms; G1 and G2 in both; P)**
- **Outcome:** the grab-form GBM is best (0.1096).
- **Grab effect on J_sonde:** −9.7 % for G1 and −7.5 % for G2, against −2.1 % for D1, −3.3 % for R-TD and +0.9 % for R-TD-W (worse).
- **Information or capacity?** **Information is present and trees extract it 3–5 times better.** The wide R-TD-W (9.6 M parameters) is worse than R-TD, so capacity does not help.

**3. D1 GSO-MT (14 runs)**
- **Outcome:**
  - selection: g1 (`ac5c0fb24f78`);
  - **gate G-D1a failed**, 0.0205 against 0.03 (`29ec9b38f6f1`), so every claim configuration became its no-grab variant;
  - claim form 0.11998: behind G2 no-grab (0.11865), ahead of G1 no-grab (0.12138) and R-TD published (0.12493);
  - diel heads against independent heads: 0.11752 against 0.11836 (−0.7 %);
  - J_grab 0.297, against 0.266–0.273 for the GBMs.
- **Information or capacity?** The learned diel observation operator adds nothing beyond the GBM's hour harmonics. A shared multi-task state does not use additional stations better than trees do.

**4. D2 ThermOx-T (temperature stage)**
- **Outcome:**
  - the stop rule was written before the first fit (`stop_rule.json` mtime 14:39:32, first fit 14:39:45);
  - bar 0.11890: D1's grid-to-claim ratio plus one pooled seed SD;
  - seed-0 grid: g1 0.12029, g2 0.13976, g3 0.12439;
  - J selected g3 (`1571ad368d84`), so **D2 STOPPED** (`1458e5a6dc86`);
  - entry 5 stamped (`0aa6126335be`); cost 0.8 GPU-h.
- **Information or capacity?** Physics structure adds no in-distribution skill. Even the best grid point is about 10 % behind the grab-form GBM. **Transfer was never tested.**

**5. D3 stack, with references-only controls**
- **Outcome:** D3 0.11186, against 0.11129 and 0.10996 for the controls.
- **Information or capacity?**
  - D1 adds nothing that the reference stack lacks.
  - Stacking itself helps: the no-grab reference stack (0.10996) is 7.3 % below the best no-grab single model (0.11865). NN and GBM errors are therefore partly decorrelated.

**6. Shared-residual diagnostic (lever engineer; rule and addendum sealed before any number)**
- **Reported result:**
  - S = 0.734 / 0.733; K = 0.512 / 0.567;
  - R²_cv = −0.228 / −0.497; verdict "indeterminate";
  - DO not computable (13 groups, against a minimum of 15).
- **Status: invalid** (review W8, §3.2). Two of the three families are scored partly in-sample.
- **Information or capacity?** The claim of "shared, time-varying, input-limited error" (lead part 22) is **unsupported**. It is neither shown nor refuted.

**7. Discharge as an input, step 1 (stamped `e5204edddc21`; ordering row `a0ca527d75a7`)**
- **Outcome:**
  - Q̂ was rebuilt with a clean stopping set for 3 seeds: best iterations 852 / 227 / 260 (the leaky build had 755 / 649 / 411), with 0 inner rows;
  - the flow-scaled and unscaled physics members were calibrated for **seed 0 only** (2026-11-14 03:51 EST);
  - **no J_sonde was computed and no result row exists**;
  - the work has been halted since by the B-2 guard.
- **Information or capacity?** A physics member clearing the 0.10958 bar would need a 25 % improvement on P's 0.14544. My prior, stated before any number exists: P(clear) < 2 %.

### 2.2 Reading: information or capacity?

- **Capacity:** no evidence that it helps, anywhere.
- **Information:**
  - grab samples are the largest single lever measured in M6, but mainly for trees;
  - discharge as an auxiliary target, and upstream forcings, are worth about 0 (upstream forcings: +0.01–0.02 KGE on validation, 0 on test).
- **In-distribution inductive bias:** about 0 or negative from physics (D2), diel coupling (D1) and multi-task learning (C2a).
- **Conclusion:** the in-distribution US cells are the GBM's home ground. Round 2 answered that question; round 3 should not ask it again.

---

## 3. Open defects touching M6, with fix plans (these go first in phase 2)

### 3.1 W8: the B-2 closure is open (blocking; failing guard)

**Facts** [RV]:
- `tests/test_hydromet_sota_v2_guard.py::test_b2_closure_files_bind_at_the_confirmed_hashes` pins `sentinel/hydromet_sota/gbm.py` at `e97af8545638ff398b6c12325bf4478aa8e9d1be7361c0c5e9f3fa5b23a99126`. That is batch confirmation B-2, enforced through entry-2 ruling E-2.
- The file on disk is `be352230cebfc2546a47a7fbaa9aae3999020ac7ba29d64cfa3ec23dc2258b9d`, mtime 2026-11-14 02:30:56 EST (07:30:56Z).
- Commits `0dfd3d2` (2026-11-12) and `9b4293e` hold `e97af854…`. The edit is in commit `92e528c` (2026-12-02).

**The exact diff** (`git diff 0dfd3d2 -- sentinel/hydromet_sota/gbm.py`):

```diff
@@ -141,20 +141,58 @@ class QStack:
         self.full = None
         self.info: dict = {}

-    def fit_oof(self, data: HydroMetData, fs: FeatureSet, aux_q: np.ndarray, fit_idx, inner_idx, log=print) -> np.ndarray:
-        """Fits the full model (early-stopped on inner sites' discharge) and returns (S, T) log-Q predictions: out-of-fold
-        for fit sites (5 folds by basin group), full-model for every other location."""
+    def fit_oof(self, data: HydroMetData, fs: FeatureSet, aux_q: np.ndarray, fit_idx, inner_idx, log=print,
+                stop_on: str = "inner") -> np.ndarray:
+        """Fits the full model and returns (S, T) log-Q predictions: out-of-fold for fit sites (5 folds by basin
+        group), full-model for every other location.
+
+        ``stop_on`` chooses the early-stopping set and is recorded in ``info["stop_on"]``:
+
+        * ``"inner"`` (default, the 2026-11-10 lever behaviour, kept so those artefacts stay reproducible) stops on
+          the **inner** sites' discharge rows. The selected ``best_iteration`` then sets every fold model's
+          ``n_estimators``, so Q̂ at every row carries one scalar chosen on the decision cell. Q̂ built this way is
+          ``qhat_leaky_stop`` and may not produce a claim-form number (lead ruling 1, 2026-11-14).
+        * ``"fit_holdout"`` stops on the **last fold of the fit sites**, which the full model then never trains on,
+          so no inner-cell observation of any kind enters the discharge model. This is ``qhat_clean_stop`` and is
+          what a claim-form number uses.
+        """
         tmask = data.block_mask("train")
         fit_idx, inner_idx = np.asarray(fit_idx, int), np.asarray(inner_idx, int)
-        vs, vt = _q_rows(aux_q, inner_idx, tmask, None, self.seed)
+        if stop_on not in ("inner", "fit_holdout"):
+            raise ValueError(f"stop_on must be 'inner' or 'fit_holdout', not {stop_on!r}")
+        stop_idx, train_pool = inner_idx, fit_idx
+        if stop_on == "fit_holdout":
+            g = np.asarray(data.basin_group)[fit_idx]
+            groups = np.unique(g)
+            rs0 = np.random.default_rng(self.seed)
+            hold = set(groups[rs0.permutation(len(groups))][: max(1, len(groups) // self.n_folds)])
+            keep = np.array([x not in hold for x in g], bool)
+            stop_idx, train_pool = fit_idx[~keep], fit_idx[keep]
+            log(f"[qstack] stop_on=fit_holdout: {len(stop_idx)} held-out fit sites in {len(hold)} basin groups; "
+                f"{len(train_pool)} fit sites train the full model; no inner site is read")
+        vs, vt = _q_rows(aux_q, stop_idx, tmask, None, self.seed)
         Xv = fs.design_matrix(vs, vt, self.columns) if len(vs) else None
         yv = aux_q[vs, vt].astype("float64") if len(vs) else None
-        si, ti = _q_rows(aux_q, fit_idx, tmask, self.max_rows, self.seed)
+        si, ti = _q_rows(aux_q, train_pool, tmask, self.max_rows, self.seed)
         X, y = fs.design_matrix(si, ti, self.columns), aux_q[si, ti].astype("float64")
         cfg = dataclasses.replace(self.cfg, refit_full=False)
         self.full, it, rmse = _lgbm(X, y, None, Xv, yv, cfg, self.seed)
+        n_stop_rows = int(0 if yv is None else len(yv))
+        leaky = stop_on == "inner"
         self.info = {"n_rows": int(len(y)), "n_sites": int(np.unique(si).size), "best_iteration": it,
-                     "inner_rmse_logq": rmse, "n_inner_rows": int(0 if yv is None else len(yv))}
+                     # the early-stopping set: inner-site rows under stop_on="inner", held-out FIT rows otherwise
+                     "stop_rmse_logq": rmse, "n_stop_rows": n_stop_rows,
+                     "n_inner_rows_in_fit_or_stop": n_stop_rows if leaky else 0,
+                     "stop_on": stop_on, "n_stop_sites": int(len(stop_idx)), "n_train_pool_sites": int(len(train_pool)),
+                     "qhat_provenance": "qhat_leaky_stop" if leaky else "qhat_clean_stop",
+                     # legacy names, meaningful only for stop_on="inner" (the 2026-11-10 artefacts); under
+                     # "fit_holdout" no inner row is fitted or stopped on, so n_inner_rows is 0 and the stopping
+                     # RMSE is reported under its truthful name instead of "inner_rmse_logq".
+                     "inner_rmse_logq": rmse if leaky else None,
+                     "n_inner_rows": n_stop_rows if leaky else 0,
+                     "legacy_field_note": ("'inner_rmse_logq' and 'n_inner_rows' describe the stopping set only when "
+                                           "stop_on='inner'; use 'stop_rmse_logq', 'n_stop_rows' and "
+                                           "'n_inner_rows_in_fit_or_stop', which are true for both paths")}
         log(f"[qstack] full discharge GBM: {self.info}")
         qhat = np.full(data.y.shape[:2], np.nan, dtype="float32")
         others = np.setdiff1d(np.arange(len(data.sites)), fit_idx)
@@ -163,6 +201,7 @@ class QStack:
         groups = np.unique(data.basin_group[fit_idx])
         rs = np.random.default_rng(self.seed)
         fold_of = {g: k % self.n_folds for k, g in enumerate(groups[rs.permutation(len(groups))])}
+        # the fold models inherit ``it`` from the full model, so the stopping set governs every row of qhat
         fold = np.array([fold_of[g] for g in data.basin_group[fit_idx]])
         self.info["fold_sizes"] = np.bincount(fold, minlength=self.n_folds).tolist()
         for k in range(self.n_folds):
```

**Why it was made.**
- The stamped discharge-input entry, §4, declares "a declared change to `QStack.fit_oof`, made before any number of this entry exists".
- Lead ruling 1 of `hydromet_sota_discharge_input_lead_rulings.md` (`7d876fec…`, stamp row `e5204edddc21`) authorised rebuilding Q̂ "with the stopping set drawn from held-out fit basin groups".
- The old code early-stopped the discharge GBM on 712,559 inner-cell discharge rows, and that stopping iteration set `n_estimators` for every fold model. That is selection on the decision cell.

**What the change does.**
- It adds a keyword, `stop_on`. The default, `"inner"`, keeps the old behaviour.
- `"fit_holdout"` takes the stopping set from ⌊G/5⌋ fit basin groups: 8 groups in each seed, holding 147 / 265 / 435 sites. The full model trains on the remaining fit sites only, and the fold models now train only on those rows too.
- The info dict gains field names that describe what they hold.
- **Reading the code**, the default path builds the same stopping rows, training rows and fold models as `e97af854`, so the C2a lever artefacts of 2026-11-10 stay reproducible. That is a reading, not yet a test; fix step 4 makes it one.

**Two inaccuracies, found today. Neither affects the inner cell.**
- (a) The docstring says the stopping set is "the last fold of the fit sites". The code takes the *first* ⌊G/5⌋ groups of the seed permutation. Fold assignment uses the same permutation, so those groups are spread across all five folds.
- (b) Under `fit_holdout`, the 8 held-out stopping groups still receive out-of-fold Q̂ from fold models whose `n_estimators` was chosen on those groups' own discharge.
  - The resulting optimism is one scalar, confined to those fit groups.
  - Inner sites are never in the stopping set, and the full model never trains on them.

**Timeline: two edits, not one.**

| Time (EST, 2026-11-14) | Event |
|---|---|
| 01:58 | Entry written |
| 02:02:56 | Stamp |
| 02:04:23 | Stop rule written |
| ≈ 01:58 to 02:06:52 | **First edit**, which added `fit_holdout`. Its hash is preserved nowhere |
| 02:06:52 | Q̂ seed 0 starts with `stop_on=fit_holdout` |
| 02:25:12 | Q̂ seed 1 starts, under the same intermediate code state |
| 02:30:56 | **Second edit**: field renames, "at the lead's request" |
| 02:34:14 | Q̂ seed 2 starts, under `be352230` |
| 02:44:57 and 03:19:04 | The two member-calibration attempts start, under `be352230` (the second finished 03:51) |

The `qstack_info.json` files of seeds 0 and 1 were rewritten after those runs finished (02:31 and 02:38). Each carries a note: "Field rename only … No number changed".

**What the change touches** [RV]:
- **Registry: nothing.**
  - There are 0 M6 rows after 07:30Z.
  - The last M6 row is the lead's ordering-verification row `a0ca527d75a7` (07:05:15Z).
  - No discharge result row exists.
- **Artefacts:**
  - `sentinel_runs/hydromet/sota/discharge_input_v1/dq_qstack_s{0,1,2}`: seeds 0 and 1 come from the unpreserved intermediate state; seed 2 from `be352230`.
  - `dq_members_b`: the seed-0 members, from `be352230`.
  - No score was ever computed from any of them.
- **Arch-v2:** all 117 `M6V2/inner_v1` rows and 9 `decisions_v1` rows predate the edit (the last is 2026-11-13T20:29:45Z). They were made under `e97af854` and are not void.
- **Lever C2a Q̂ (2026-11-10):** made under `e97af854`.

**Fix plan (the lead rules; nothing runs before that):**
1. **The lead reads the diff and rules in a lead-written file.** I recommend re-pinning B-2 for `gbm.py` at `be352230`. Reverting would orphan the provenance of seed 2 and the members. The `B2_HASHES` constant in the test changes only under that ruling.
2. **A seed check, about 30 min of CPU.** Re-run Q̂ seeds 0 and 1 under `be352230` into new directories and compare `qhat.npy` byte for byte with the existing files.
   - If they are identical, the intermediate state is shown to be numerically equivalent.
   - If they differ, the old seeds 0 and 1 are void, the re-runs replace them, and this is reported.
3. **A default-path check, about 35 min of CPU.** Rebuild one C2a Q̂ seed with `stop_on="inner"` and compare it with `sota_gbm_C2a_s0/qhat.npy`. This turns the reading above into a test.
4. **Record, do not edit.** Inaccuracies (a) and (b) go into the discharge write-up. A docstring is not worth another B-2 cycle.

### 3.2 W8: the residual diagnostic is in-sample, so its S and K are invalid

**The defect.** `scripts/eval/sota_hydromet_residuals.py:99` predicts the inner sites with models that already saw them. RMSE is 0.84 °C there against 1.94 °C held-out (review).
- **F2:** the GBM bags `gbmwsbag_v1_s*` are refits on the fit and inner sites.
- **F3:** the physics members calibrate on 172 of the 256 inner sites.
- **F1:** `ealstm_ws_v1` was early-stopped on the inner cell but not trained on it.

Two of the three families are therefore partly in-sample, and S, K and R²_cv are all invalid.

**Knock-on effect.**
- The lead's design file (`c920c1b9…`) and LEAD_DECISIONS part 22 cite S = 0.734.
- The discharge-input stamp and its bar stand on their own text.
- The contingent oracle, step 2, loses its premise.

**Fix plan.**
1. A lead-written retraction note, as a new file. The rule files are mode 0444, and the diagnostic wrote no registry row.
2. Optional, and recommended: re-run as a declared diagnostic (about 1–2 CPU-h, no GPU), with the same thresholds and families, all held out:
   - F1: `ealstm_ws_v1` or R-TD early-stopped inner predictions;
   - F2: the early-stopped G1/G2 selection members (`inner_pred.npz`), which were trained without the inner sites;
   - F3: an inner-free air2stream member, construction (a), which the lead allowed as a diagnostic.

   It licenses nothing. It is the only direct test of the "input-limited common error" claim, which the diagnosis in §5 needs.

### 3.3 W8: EA protocol version, `G_EFF_NO_READING`, and file mode

**Which version is on disk.**
- The file on disk is **v1.2**, `8612348f…`, written 2026-11-13 16:59 EST, mode 664. It says it is awaiting the lead's stamp.
- Only the workstream's snapshot row **`ffb8bfe2c117`** covers it.
- **v1.1** (`317ca4e0…`) is the version that lead rulings_01 (`c54aa0c085a0`) and snapshot `0b9a1292f287` cover.
- **Neither is the stamped T-E entry that arch-v2 lead rulings §2.4 require.** That entry records the protocol sha, the split sha, S and the per-endpoint G / G_eff. It has never been written.

**Problems in v1.2.**
- Its §9 (iii) cites a lead approval of `G_EFF_NO_READING = 4.0`, but there is **no lead-written file** for it.
- The text and the code disagree. The protocol and the code comment say "at or below half the minimum". `ea_split.gate_g_d1b` uses `<` (`ea_split.py:267`), so a cell at exactly 4.0 is still read for direction.
- No current outcome depends on this: today's cells sit at 6.53 / 6.18 (read) and 3.15 / 3.09 (not read).

**Fix plan.**
1. The lead rules which version binds.
2. The lead writes a file that approves or rejects the generalisation and fixes the boundary (≤ or <).
3. A version bump aligns the code and the text.
4. The binding file is set to 0444.
5. The T-E entry, or the round-3 amendment, cites its sha.

### 3.4 New defect found today: the T-E common schema puts England outside the training range

**Finding [M]** (1,687 EA stations snapped within 1 km, against the US common-schema pool):

| Static | US range | EA range | EA stations outside the US range |
|---|---|---|---|
| `lat` | 25.2 to 49.0 | 50.1 to 55.5 | **100 %** |
| `lon` | −124 to −67.3 | −5.5 to +1.6 | **100 %** |
| `pet_mm_uyr` | — | — | **20.6 %** (below the US minimum) |
| The other 39 attributes | — | — | ≤ 0.5 % each |

**Why it matters.** Every zero-shot model would extrapolate in raw coordinates. A GBM would put England in the leaves at its north-east edge; a neural network would extrapolate linearly. That is an artefact, not transfer.

**Fix, before the T-E stamp (no EA value has been read).**
- Drop raw lat/lon from the zero-shot static set **for every model**.
- Latitude then enters only through physically computed solar geometry (clear-sky radiation, day length), done the same way for all models.
- Report `pet_mm_uyr` as the one attribute that genuinely shifts.

### 3.5 W8: Holm decisions are not sign-enforced

**The defect.**
- `holm_reject: true` appears on `M6N/test`, in the wrong direction (disclosed).
- It also appears on 6 `M6N/inregion_val_v1` rows (for example `8287c1ca4e3b`).
- `won: true` appears on a descriptive validation cell (`958f0c24cf81`).
- The frozen scorer cannot change.

**Fix.**
- Append-only correction rows (`supersedes`) for those validation rows, written by a script under `scripts/`.
- The round-3 scorer decides on one-sided p-values (Δ > 0), with a unit test that a negative Δ never rejects.

### 3.6 W1 and W3: unreported or unregistered work

**What is missing:**
- RESULTS.md has no M6 arch-v2 entry (117 + 9 rows), no D1 or D2 outcome, and no discharge step-1 status.
- The lever reference seeds (0.118358 / 0.123961 / 0.111266) are quoted with no registry row.
- **Track R** (`M6R/cv_v1`): all six folds have predictions (2026-11-11), but the pre-registered cross-validation score has never been run. The track-R freeze and `M6R/test` are not built.
- **The event track** (`M6E`, a user requirement of 2026-11-09) is not implemented.

**Fix.**
- One append-only RESULTS.md entry, drafted by M6 for the lead.
- A registration script for the lever reference seeds.
- Ask the lead to assign the track-R scoring (§6.6, §7).

### 3.7 W6: data layer

- **Mixed-sensor daily statistics.** `sonde_daily` picks the primary series separately for each statistic, so min, mean and max can come from different sensors. This affects DO at 10 split sites (2 of them test-role), and so the DO-min labels.
  - Round 3: drop those 10 sites from DO training and development (identified from counts only) and disclose it.
  - The shared-code fix needs a lead OK.
- **Cross-organisation WQP duplicates.** 83 temperature and 43 DO track-N stations have pseudo-replicates. De-duplicate the round-3 grab pool (same date and value within 100 m) and disclose this for N2.
- **`_qc_rejects` contamination does not reach M6.** `matchups.py:674` picks up `_qc_rejects.parquet` and `_unmapped.parquet`, but M6 reads `wqp_discrete/variable=<v>/data.parquet` by name (`gso_mt/grab.py:116`; lever builder line 104) [RV].

### 3.8 Leakage guards needed for round 3

- **EA Water Quality Archive.** M5's raw pull (`raw/uk_ea/wq/observations/year=2000…2026`) includes determinand 0076 (water temperature) and 9924 (DO). It therefore holds EA spot temperatures and DO at EA sites, including after 2023-10-01.
  - No M6 code refers to it today; a grep found no match [RV].
  - Round-3 loaders must refuse that path. Any later M6 use first needs a reservation of the test-role groups and of the time block.
- **M1's EA split.** `sonde_ea_split.json` does not exist yet. `load_ea` correctly refuses to load until it does.
- **Leaks closed.** The QStack stopping leak is closed in code: the clean artefacts carry `n_inner_rows_in_fit_or_stop = 0`, and the leaky ones are demoted to smoke-only status. No leak was found in any M6 test result (review).

---

## 4. Literature check, dated 2026-12-07

WebSearch and WebFetch were available. The helper agent ran about 60 tool calls; its search quota ran out near the end. I re-opened the items tagged [F].

### 4.1 Daily stream temperature at unmonitored sites or regions

| Work | Setting and holdout design | Reported numbers | Code |
|---|---|---|---|
| Willard et al. 2024, arXiv:2410.19865. Still v1, "submitted to WRR" [H] | Top-down LSTM; 782 training and 580 unmonitored test sites (CONUS) | Median RMSE 1.43 °C [R2] | Data at OSTI 2448016; code [U] |
| Siddik et al. 2025, *J. Hydrol.* 666:134780 [H] | LSTM with upstream-area inputs, including reanalysis streamflow; 300 basins; temporal and spatial folds | Median MAE 1.1 °C, NSE 0.95 | Weights and inputs on ORNL HydroSource [S]. Needs modelled streamflow |
| Chang, Schwenk & Solander 2025, *WRR* 61(6), doi:10.1029/2024WR039053 [H] | Physics-informed LSTM, Alaska, **ERA5-Land**, applied to ungauged basins; split not given in the abstract | Median NSE 0.95, RMSE 1.0 °C | Zenodo 15186294 [S] |
| **Environment Agency 2025, SC220018/R1** (Finney, Charlton, England, Khamis, Masters, Hannah) | **England.** Models of *monthly mean daytime* temperature from mostly working-day spot samples; 641 training sites; validated on 3,441 sites (4,082 in total) [F, executive summary]. A linear mixed model on HadUK-Grid air temperature and statics [H] | RMSE 1.627 °C, R² 0.85 at the validation sites [H] | Formula published, no code [H] |
| Poulain-Auzéau et al., EGU26-7754 [H] | Swiss LSTM, temperature and discharge; 226 catchments, predictions at 1,193 points | Median KGE 0.83 ("spatio-temporal CV") | Not stated |
| Frank et al., EGU26-14281 [H] | Europe-wide LSTM on TempER (>4,000 stations); observed flow at 48 % of stations | No metrics | — |
| TempEst 2, EGU25-4506 [S] | Ungauged CONUS; global satellite and gridded inputs | Median RMSE 2.0 °C, NSE 0.91 | [U] |
| DPINN, Li et al., EGU26-13760 [H] | 0-D heat equation with neural network terms; 78 CONUS sites; holdout design not stated | MAE 0.68 °C, against 0.79 (MLP) and 0.93 (LSTM) | None |
| Varadharajan et al., SFS 2025 [R2] | CONUS unmonitored temperature: LSTM, GRU, TCN, XGB | XGB was the best single model | — |
| Zero-shot US-to-Europe transfer of stream temperature | **None found** in 3 searches [H] | — | — |

### 4.2 River DO at unmonitored sites

| Work | Setting | Reported numbers | Code |
|---|---|---|---|
| **Tan, Yi, Ma & Shan 2026**, *Water* 18(21):2757, doi:10.3390/w18212757 [F] | Transformer; 403 stations worldwide, 2001–2022. Inputs: **ERA5-Land** (including its modelled runoff), **HydroATLAS** statics, MODIS land cover, GPW population. 50 stations held out | Temporal test: median NSE 0.61, RMSE 0.88 mg/L. Held-out stations: median NSE 0.58, **Western Europe 0.57** (16 stations). No KGE | **Public:** github.com/standardR/Global-Daily-River-Dissolved-Oxygen-Reconstruction |
| Xia et al. 2025, arXiv:2503.09947 v3, accepted at *Nexus* [F, abstract] | LSTM, DeepONet and Informer; 482 US basins; 97 held out spatially. Inputs include **observed runoff** [H] | Abstract: "spatial generalization to ungauged basins is poor" [F]. Spatial median KGE for DO 0.72–0.74 and for temperature 0.88–0.91 [H] | GitHub [H] |
| Zhi et al. 2021, *ES&T* [R2] | LSTM DO, CAMELS-Chem | — | GitHub, WeiZhiWater [S] |
| Graham et al. 2025, *Nat. Clim. Change* [S] | DynQual process model with RF error correction | Not retrieved | Zenodo [S] |
| A DO model with WWTP inputs or Streeter–Phelps structure at ungauged reaches | **None found** [H] | — | — |

### 4.3 Evidence on differentiable (δ) models

| Work | Finding | Code |
|---|---|---|
| **Feng, Beck, Lawson & Shen 2023**, *HESS* 27:2357 [F] | Streamflow, prediction in ungauged regions (PUR), 7 regions. Median NSE / KGE:<br>• Maurer forcing: LSTM 0.55 / 0.52, δ(βt, γt) 0.59 / 0.61;<br>• Daymet forcing: LSTM 0.55 / 0.51, δ 0.62 / 0.63.<br>δ lost in region 4 and tied in region 5. In prediction in ungauged basins (PUB) they are about equal (0.64 vs 0.65, Maurer) | Zenodo 7091334 |
| Li P. et al. 2025, *HESS* 29:6829 [H] | Streamflow PUR: LSTM ensemble 0.656 against LSTM + δHBV ensemble 0.701. A single LSTM fed all forcing products at once dropped in PUB and PUR | Zenodo 7943626 |
| Song et al. 2025, *WRR*, δHBV2.0 [S] | Streamflow; trained on 2,807 basins, evaluated on 4,997 | github.com/mhpi/dhbv2 |
| Rahmani et al. 2023, *WRR*, δSNTEMP [R2] | A single target cannot constrain the model's internal fractions. Needs PRMS fluxes, which exist only in the US | MHPI |
| δ against LSTM in PUR for stream temperature; δ against a GBM for anything | **None found** [H] | — |

### 4.4 River-network graph models

- **Geo-STARS**, arXiv:2510.09500 [H]: claims better cross-region transfer; no numbers in the abstract.
- **Corona et al., EGU26-15643** [H]: RMSE about 1.32 °C (gauged) and 1.35 °C (ungauged), with no non-graph baseline.
- **Zwart et al. 2023**, *Front. Water* [S]: a recurrent graph network was better than an LSTM only near freezing.
- **Verdict:** no evidence that graph models beat non-graph models at unmonitored reaches *without in-network observations* [H].

### 4.5 Novelty checks

These are the helper's searches, with at least 3 wordings each. A dated file in `docs/novelty_checks/` is still required before any novelty wording.
- **(a) A learned diel observation operator for grab samples: none found.** The closest work trains daily LSTMs on grab samples without the sampling hour (Zhi 2021; Xia 2025). The EA 2025 report treats spot samples as daytime means. This is moot now, since D1 was negative.
- **(b) Differentiable parameter learning for air2stream: none found**, though one search errored. The closest prior art is δSNTEMP, DPINN, and an air2stream-against-ML comparison with ERA5-Land (*GMD* 16:4083) [S]. The basis of C1's novelty is plausible but unverified.
- **(c) Multiple forcing products, or forcing randomisation, for stream temperature: none found.** For runoff, Li et al. 2025 found that ensembles over separate forcing products help, while one LSTM fed all products at once loses skill [H].
- **(d) A differentiable Streeter–Phelps model with WWTP loads: none found.** The closest are DynQual with RF [S], *IJGIS* 2024 [S] and *Sci. Rep.* 2026 [S]. The basis of C3's novelty is plausible but unverified.
- The diel-operator novelty check that the lead commissioned (Q9) was never written.

### 4.6 Data sources

| Source | Facts | Tag | Verdict |
|---|---|---|---|
| **HydroWASTE v1** (Ehalt Macedo et al. 2022, ESSD) | 58,502 WWTPs with population served, treatment level, discharge, outfall on the HydroSHEDS network, and dilution factor. CC BY 4.0, 2.3 MB, doi:10.6084/m9.figshare.14847786 | [H]; figshare returned 403 to me | C3 only |
| EA Water Quality Archive | About 58k sampling points and 4 M samples, 2000 to present; OGL v3.0; median sampling time 11:00 [H]. The old API was retired in Dec 2025 [S] | [H] | Not used; guard it (§3.8) |
| Hub'eau continuous temperature (France) | About 760 stations, about **50 still active**; licence not stated (Etalab likely [U]) | [H] | **Too small and inactive** for a powered French block |
| TempER (Europe) | 4,757 stations in 26 countries | [H] | **No release or licence yet**. Not usable |
| CDS "ERA5-Land hourly time-series data from 1950 to present" | Exists; 0.1° resolution; point time series from the nearest cell; NetCDF or CSV; CC-BY. The page does not say whether an account is needed (probably yes [U]) | [F] | Option N4 (§7) |

### 4.7 What this means for the comparator set (§15.1(i))

- **Temperature, T-E zero-shot.**
  - No published cross-country daily model with code exists, so the top-down LSTM class stays the published comparator, re-run in the common schema (R-TDc).
  - δSNTEMP needs PRMS fluxes and cannot run in England.
  - Chang 2025's physics-informed LSTM (ERA5-Land; code [S]): check in phase 2 whether it runs. If it does within 2 GPU-h, add it to the comparator set.
- **DO endpoints.** **Tan 2026 has public code and uses our input family**: ERA5-Land plus HydroATLAS.
  - Under §15.1(i) it must be **re-run on our split** as R-DOT.
  - Its released global weights are never used for England, because its 403 stations may include EA sites.
- **EA 2025 mixed model.** It predicts monthly daytime means, a different task, so it is descriptive context only.

---

## 5. Diagnosis: why M6 is not SOTA now

1. **Information, not capacity, confirmed and sharpened.**
   - No added capacity has ever helped: R-TD-W (9.6 M parameters) is worse than R-TD, and the EA-LSTM levers did nothing.
   - The information that does exist is extracted best by trees: −7.5 to −9.7 % J_sonde from grab samples, against −2.1 to −3.3 % (and +0.9 % for R-TD-W) for the neural models (§2).
   - Temperature sits near an input ceiling (KGE ≈ 0.90 for every strong model).
   - DO's missing drivers (metabolism and effluent) are not in any input.
2. **Inductive bias does not help in distribution.** D2 is about 10 % behind the grab-form GBM. D1's diel coupling is worth −0.7 %, and the multi-task auxiliary target (C2a) is worth about 0.
3. **Under shift, M6's own evidence so far favours the GBM.**
   - On track N (small non-USGS streams), the EA-LSTM lost to the GBM by 0.161 °C.
   - Physics lost to the EA-LSTM there by 0.135 °C (`a5093d3185f5`).
   - The one measurement of *regional* transfer, track R's cross-validation cell, has sat unscored for four weeks. It is the missing piece of evidence for any transfer hypothesis.
   - The only external evidence for physics under spatial extrapolation is from streamflow: δ beats LSTM by 0.04–0.07 NSE in PUR [F]. No such comparison against a GBM was found.
4. **Test power.**
   - "Competitive" on `M6/test` was a power outcome: MDE 0.014 KGE against gaps of about 0.006.
   - T-E's metadata G_eff of 11.15 gives a best-case MDE of about 0.019 KGE under Holm.
   - England's ceiling is about 21 groups (§1.4).
5. **The claim that error is "input-limited beyond discharge" has no valid evidence either way** (§3.2).

**Conclusion.** A §15.1 label is plausible only on a task with two properties.
- First, the test domain lies outside the training data, so prior knowledge (physics, parsimony in the weather inputs) can carry information that a GBM fitted on US data cannot have.
- Second, the block is unseen and reasonably powered.

That task is **T-E zero-shot**. Even there, M6's prior evidence (track N, D2) leans against non-tree models, so the plan gates hard and cheaply before spending England.

---

## 6. Proposals

### 6.0 Ranking

| Rank | Candidate | What is new | Own GPU-h | Own CPU-h | P(scoped label) | P per own GPU-h | Depends on |
|---|---|---|---|---|---|---|---|
| **1** | **C1 δ-A2S-T** | Differentiable air2stream with attribute-learned bounded parameters; air temperature as the only weather input (optionally Q̂); minimal diel head for 7-DADMax and grab rows | ≈ 6 | ≈ 4 | **≈ 4 % (2–8 %)** | ≈ 0.7 %/GPU-h | Shared references |
| 2 | C2 TW-Stack | A convex stack with a δ member, weights cross-fitted on the leave-region-out cell, with an X8 matched control | 0 | ≈ 2 | ≈ +1 % (2–3 % if chosen) | — (rides on C1) | C1 and the references |
| 3 | C3 δ-Sag-DO | Differentiable oxygen sag: HydroWASTE loads routed along HydroRIVERS with bounded learned kinetics | ≈ 2.5 | ≈ 18 | ≈ 1.5 % (1–3 %) | ≈ 0.6 %/GPU-h | C1's temperature and the references |
| — | Shared references in the common schema (§6.4) | — | ≈ 8 | ≈ 44 | — | — | — |

**Reading the ranking.**
- **Totals:** about 16 GPU-h and about 70 CPU-h (about 67 for the arms and references, plus 3–4 for the step-1 checks of §6.7). **P(any M6 label at the T-E look) ≈ 6 % (4–10 %).** The fine-tuned family might add about 1 % if the lead writes a go for it.
- **C1 against C3:** they are close per GPU-h and well within my uncertainty. C1 ranks first because:
  - it is cheaper in CPU and wall-clock;
  - its references serve every arm;
  - C3 needs a download, a routing build, and C1's temperature as an input.
- **Shared rule: one claim model per family.** C1 and C2 compete for the zero-shot claim slot through a rule written before any England number (§6.4).
  - C3 supplies only the DO endpoints of a pre-declared composite claim model.
  - If C3 fails its gate, the DO endpoints fall back to DO_sat(T̂) × the P-family ratio.

### 6.1 C1: δ-A2S-T (differentiable, attribute-regionalised air2stream for zero-shot transfer)

**Architecture. What is new is the combination: parameter learning for air2stream, at large sample, with parsimonious weather input and a grab-sample operator.**
- **Core:** the published 8-parameter air2stream equation (Toffolon & Piccolroaz 2015):

  dT_w/dt = δ⁻¹ [a1 + a2·T_a − a3·T_w + θ(a5 + a6·cos(2π(t/t_y − a7)) − a8·T_w)], with δ = θ^a4.

  It is integrated daily (RK4, vectorised in torch, fp32) over 730-day windows. The first 365 days are spin-up, and the loss covers the last 365.
- **Inputs:**
  - T_a = (tmax + tmin) / 2 from the forcing product;
  - day of year;
  - θ ≡ 1 in configuration A, or θ = Q̂ / mean(Q̂) in configuration B. In B, Q̂ is the clean-stop forcing-only discharge GBM, refitted inside each leave-region-out fold.
- **Parameter network:**
  - MLP 40 → 64 → 32 → 8 over the 40 RiverATLAS attributes, with **no lat/lon** (§3.4) and attribute noise σ = 0.3 (fixed);
  - sigmoid outputs mapped to the published parameter ranges. Those ranges must be transcription-checked against the source before the stamp.
- **Diel head:** amplitude A_t = softplus(w·z + b₁(T_max − T_min)_t + b₂·cloud ratio_t + b₃)/δ_t, with a site phase φ ∈ [12, 18] h from z.
  - Daily maximum = T_w + A_t; 7-DADMax = the trailing 7-day mean of the daily maximum.
  - A grab sample at local solar hour h is modelled as T_w + A_t·cos(2π(h − φ)/24), with a noise term σ_src for each provider class. The grab rows are built with D1's row builder, `gso_mt/grab.py`, imported read-only.
- **Loss:** Gaussian NLL over:
  - sonde daily mean, maximum and 7-DADMax;
  - the 445 lever USGS sites;
  - Tier-1 grab rows.
- **Loss weighting:** each station's weight is capped at min(1, 365 / n_obs), so that a few long sonde records cannot set the parameter map.
- **DO:** not a C1 target. C1's DO is DO_sat(T̂_w, elevation) × the P-family monthly ratio, unless C3 passes.
- **Size and speed:** about 10k parameters; an estimated 0.05–0.15 s per step at batch 256 on a 2080 Ti, about 10–20 min per fit. D2 measured 0.10–0.11 s per step for a heavier core.

**What it carries that a GBM lacks** (the falsifiable claim, pre-registered):
- **Prior physical structure:**
  - water relaxes towards air temperature with a flow-modulated thermal inertia;
  - responses are bounded;
  - a few interpretable parameters per site, so it cannot memorise sites;
- **Parsimonious weather input:** air temperature (optionally Q̂) is the variable that agrees best between forcing products.

**Prediction:** its error grows less than a GBM's under geographic shift *and* forcing-product shift (gridMET in training, ERA5-Land in England).

**Counter-evidence, stated in advance:**
- D2 was about 10 % behind in distribution.
- Physics was the worst family on track N.
- My prior for C1's in-distribution J_sonde is about 0.125–0.135.

**Ablations that switch the novelty off:**
- **(i) Free head.** The same encoder, inputs, diel head and loss, with the air2stream integrator replaced by a GRU (hidden 32). This isolates the physics structure.
- **(ii) Parsimony control G1c-Ta, a comparator.** A GBM given only air-temperature dynamic features (plus statics and day of year).
  - If G1c-Ta transfers as well as C1, the gain comes from input parsimony, **not** from δ, and C1 earns no novelty credit.
- **(iii) Pc.** The published regionalisation of the same core (kNN donors). C1 must beat it, or parameter learning adds nothing.

**Data. Nothing new is downloaded; well inside the 20 GB cap.**
- **US pool, common schema:**
  - 1,625 FINAL train-role sonde sites;
  - 429 lever USGS sites;
  - 6,483 Tier-1 WQP grab stations, de-duplicated (§3.7).

  All lie within 1 km of a RiverATLAS reach (rule E-4). The pool uses the train block (WY2008–21) only, under hygiene rules 1–5.
- **England:** the existing catalogue, the readings from 2012 to 2023-09 (245 MB raw), and the ERA5-Land cache (pull complete 2026-11-23; `combine` not yet run).
- **Test values:** downloaded only inside the claimed look, probably tens of MB.
- **New derived tables:** under 2 GB. Free disk on `/` is 142 GB against the 60 GB floor [RV].
- **Tier-2 grab stations and Oliver loggers:** *not* in round 3. Trees gain most from point labels, so adding them would mostly strengthen the comparator, and the build costs about a day of CPU. They are a round-4 data lever.

**Development cell: "LORO-dev", new, defined before any number.**
- **Folds:** the six frozen track-R macro-regions (`hydromet_track_r_folds.json`, sha256 `142341a9…`).
- **Fitting for fold k:** pool locations outside region k × the train block. Early stopping uses a fixed 15 % of the fold's training basin groups (seed 0), never region k.
- **Scoring:** FINAL **train-role** sonde sites inside region k × the train block. Train-role sites per region [RV]:

  | Region | R1 | R2 | R3 | R4 | R5 | R6 | Total |
  |---|---|---|---|---|---|---|---|
  | Train-role sites | 299 | 365 | 80 | 335 | 164 | 469 | 1,712 |

  1,625 remain after the 1 km reach rule.
- **Never used:** val-role or test-role sites, any validation or test block, track-N validation or test stations, reserved sites.
- **Gate metric:** J_T, the target-balanced standardised MSE of temperature mean and 7-DADMax, pooled over the six folds' held-out sites. Reported alongside, without decisive weight: median per-site KGE per fold, and J_grab.

**Unseen test block.** T-E zero-shot, primary cell (existing reservation).
- **Cell:** EA test-role groups × 2023-10-01 to 2026-09-30. Scored from 2023-11-12; single look `M6EA/test`.
- **Counts (metadata):** temperature 141 stations / G 21 / G_eff 11.15; DO 123 / 21 / 12.07.
- **MDE, Holm-6, best case:**
  - 0.019 (temperature mean), 0.031 (7-DADMax), 0.094 (DO mean), 0.080 (DO min) KGE; heatwave RMSE about 0.6 °C;
  - with the group-balanced option: 0.014 / 0.022 / 0.071 / 0.061.
- **Rule:** the realised G_eff inside the look decides whether an endpoint is a claim endpoint (G ≥ 15 and G_eff ≥ 8).

**Comparators (intersection–union test, every seed, all retrained on the identical US pool in the common schema):**
- **Published:**
  - R-TDc, the top-down LSTM re-run in both label forms;
  - for the DO endpoints, **R-DOT**, the Tan 2026 recipe re-run;
  - Chang 2025's physics-informed LSTM, if it runs (§4.7).
- **Simple:**
  - G1c, the grab-form GBM;
  - G2c, G1c plus physics features and stacked predictions;
  - G1c-Ta, the parsimony control;
  - Pc, regional air2stream (unscaled and flow-scaled).

  The GBMs and Pc use round 2's selected recipes, with no new tuning.
- **Matched ensemble control:** applies only if C2 becomes the claim model (§6.2).

**Configuration cap** (counted in `configs_tried.jsonl`):
- C1: 2 configurations (A: θ ≡ 1; B: θ = Q̂ / mean(Q̂)) plus 1 ablation (the free head).
- Selection between A and B: the lower pooled LORO-dev J_T at seed 0; a tie goes to A.
- Final model: 3 seeds of the selected configuration, refitted on the full US pool.

**Compute (estimates from round-2 run times).**
- **GPU:**
  - LORO-dev: 2 configurations × 6 folds × about 0.25 h = 3 GPU-h, plus the free head, 1.5 GPU-h;
  - full fits: 3 seeds of C1 plus 3 of the free head, about 1.5 GPU-h;
  - **≈ 6 GPU-h in all.**
- **CPU:** **≈ 4 CPU-h**, mostly the per-fold Q̂ for configuration B (6 × 10–35 min).
- **Wall clock:** about 2 days of compute after the build. The critical path is governance: §6.6 and §7.

**Kill criteria.** A `stop_rule.json` with its arithmetic is written before the first fit, and the lead checks its mtime.
- **K1, smoke** (train-only, ≤ 50 sites): gradients must be finite through 730 ODE steps and speed ≤ 0.3 s per step at batch 256. Otherwise one fix is allowed, then the arm is dropped.
- **K2, LORO-dev gate** (seed 0; strict, with no leniency, because England is irreversible). The selected configuration must have pooled J_T ≤ that of **every** one of G1c, G2c, G1c-Ta, Pc and R-TDc (its better form), **and** ≤ the free head's.
  - Otherwise **STOP**, report it, and spend no England number on C1.
- **K3, EA zero-shot go/no-go** (ruling E-1: direction only, G_eff 6.53 and 6.18, "below the power minimum; direction only"). C1's point estimate must be at least that of every comparator on median KGE for temperature mean and 7-DADMax.
  - Otherwise there is no freeze, and **the England block stays unseen**.
- **K4, cost:** if the gate fits take more than twice the declared GPU or CPU time, stop and report.

**P(label) ≈ 4 % (2–8 %).**
- P(K2 passes) ≈ 0.20. D2 was 10 % behind in distribution and physics was the worst family on track N, but δ models do gain in PUR for streamflow [F].
- P(K3 passes, given K2) ≈ 0.6.
- P(at least 1 of the 4 temperature-type endpoints is won, given both) ≈ 0.35. A win needs a CI excluding 0 against 5–6 comparators, every seed, under Holm-6, at G_eff ≈ 11.
- 0.20 × 0.6 × 0.35 ≈ 0.04.

### 6.2 C2: TW-Stack (transfer-weighted stack with a δ member)

**Architecture.**
- For each endpoint, a non-negative convex stack of {C1, R-TDc, G1c, G2c, G1c-Ta, Pc}.
- The weights minimise LORO-dev loss and are **cross-fitted over folds**: fitted on 5 regions, evaluated on the sixth. The weights are therefore chosen, and judged, on genuinely out-of-region predictions.
- The weights are then applied to the full-US members.
- **Novelty:** weak on its own (stacking under group cross-validation is standard). Any SENTINEL credit comes from the δ member, which the control isolates.

**Falsifiable claim.** Under transfer, C1's errors are decorrelated from the references' errors enough to improve on the best reference-only stack.
- Round 2 showed partial decorrelation in distribution: the stacks were 7.3 % better than the best single no-grab model.

**Matched X8 control** (mandatory): the identical procedure over {R-TDc, G1c, G2c, G1c-Ta, Pc}, without C1. If C2 is the claim model, this control enters the comparator set.

**Data and test block:** as C1.

**Cap:** 1 configuration plus its control.

**Compute:** about 2 CPU-h; no GPU.

**Kill criterion (K2-C2):** C2's cross-fitted LORO-dev J_T must be at least 2 % below its control's. Otherwise C2 is dropped and reported.

**Claim-model rule:** C2 replaces C1 as the zero-shot claim model only if it passes K2-C2 *and* has the lower cross-fitted J_T. C1 must also have passed K2; otherwise, the δ member's contribution to the stack is untested.

**P(label) ≈ +1 % over C1** (2–3 % if C2 is chosen). The control shares 5 of its 6 members, so a significant margin over it at G_eff about 11 is unlikely.

### 6.3 C3: δ-Sag-DO (differentiable oxygen sag along the river network, for DO at impacted reaches)

**Architecture.**
- **Structure:** DO_t = DO_sat(T̂_t, elevation) − D_eff,t − D_met,t, where:
  - T̂_t is C1's temperature (the composite claim model);
  - D_eff = Σ over upstream WWTPs w of L_w · f_SP(τ_w; k_d, k_a) / Q̂_t. The load L_w comes from HydroWASTE population and treatment level; τ_w is the travel time along the HydroRIVERS `NEXT_DOWN` chain, using a velocity from Q̂ by hydraulic geometry; f_SP is the Streeter–Phelps kernel;
  - D_met is a bounded metabolic deficit (a temperature-driven respiration and light term).
- **DO-min** = DO mean − a light-driven diel amplitude.
- **Parameter network:** an MLP from the 40 statics maps to (k_d, k_a scale, load per capita by treatment class, metabolic terms), within literature bounds.
- **Novelty:** no differentiable Streeter–Phelps model with WWTP loads was found [H].

**What it carries that a GBM lacks.**
- **Prior mechanism:** how effluent depresses DO with travel time and dilution, summed over several upstream sources.
- US training data probably hold too little effluent signal for a GBM to learn this. England's sondes skew towards impacted water: 53 of the 141 test-capable stations are near a discharge.
- **Ablation:** the sag kernel switched off (D_eff ≡ 0).
- **Parity:** the GBM receives the same HydroWASTE aggregates as features. That gives G1c-HW, which uses:
  - total PE upstream within 5, 20 and 50 km;
  - the minimum dilution factor;
  - distance to the nearest upstream WWTP;
  - treatment-weighted load / Q̂.

**Data.**
- HydroWASTE (2.3 MB, CC BY 4.0 [H]), routed along RiverATLAS reaches already on disk (US and GB subsets; the global geodatabase zip is on disk).
- US DO labels: 485 train-role sonde sites plus Tier-1 DO grab rows, minus the 10 mixed-sensor sites (§3.7).

**Test block:** the DO endpoints of the T-E zero-shot family (123 stations, G_eff 12.07). MDE with Holm: 0.094 (DO mean) and 0.080 (DO min) KGE, or 0.071 and 0.061 group-balanced.

**Comparators:** R-DOT (published, re-run), R-TDc, G1c-HW, G2c-HW, and Pc-DO.

**Cap:** 1 configuration plus 1 ablation.

**Compute:**
- **GPU:** 6 × 0.25 h on LORO-dev plus 0.75 h for the full fits, **≈ 2.5 GPU-h**.
- **CPU:** HydroWASTE and the routing build about 4 h; G1c-HW on LORO-dev about 9 h; full fits about 4.5 h; **≈ 18 CPU-h**.

**Kill criteria.**
- **K2-C3:**
  - pooled LORO-dev J_DO (DO mean and DO min) must be ≤ that of G1c-HW and G2c-HW;
  - **and** C3 must beat its sag-off ablation on the pre-declared effluent-loaded subset (dilution-weighted PE above the median).
  - Otherwise stop: the mechanism is not what helps.
- **K3** (direction only) on the DO endpoints.

**P(label) ≈ 1.5 % (1–3 %).**
- Its temperature input comes from C1, which is probably weaker than the GBM's.
- The DO MDEs are large.
- US effluent signal is uncertain.

### 6.4 Shared T-E infrastructure (every arm; all set in the round-3 amendment before any number)

**1. Common-schema fixes, for all models:**
- drop raw lat/lon (§3.4);
- compute solar geometry analytically;
- de-duplicate WQP grab rows;
- drop the 10 mixed-sensor DO sites.

**2. Forcing product.** Choose between:
- the stamped design: gridMET for the US and ERA5-Land for England; or
- ERA5-Land everywhere, through the CDS time-series dataset (needs a user account; N4).

The lead should decide on **deployability and fairness**, not on which way the choice cuts. For transparency: the stamped design exercises C1's parsimony hypothesis, and ERA5-Land everywhere removes it.

**3. Statistic.** Choose between:
- the stamped median per-site KGE (effective G = G_eff = 11.15); or
- a **group-balanced** primary statistic: the median over basin groups of the per-group median KGE (effective G = 21; MDE ÷ 1.37). The site-median would then be reported as secondary.

The group-balanced statistic targets the "typical basin group", which is the independent unit. It must be fixed before any EA value is read. N5.

**4. References in the common schema.**
- **Neural (GPU):**
  - R-TDc in both label forms: LORO-dev 3.6 GPU-h, full fits 1.8;
  - Pc: about 1 GPU-h plus 2 CPU-h (calibrated once per site; donors exclude the held-out region);
  - R-DOT: about 1.5 GPU-h.
- **GBMs (CPU, LORO-dev and full fits):**
  - G1c: about 13.5 CPU-h;
  - G1c-Ta: about 6 CPU-h;
  - G2c: about 18 CPU-h.
- **Builds:** EA daily QC, the forcing `combine` and the US common pool, about 4 CPU-h.
- **Totals: ≈ 8 GPU-h and ≈ 44 CPU-h.** Every GBM job is one fold, ≤ 2 h at ≤ 6 threads.

**5. Claim model and families.**
- **Zero-shot family:** 6 endpoints (the 4 primary endpoints and the 2 heatwave endpoints), one claim model, Holm-6.
- **The claim model is a composite, "HX-r3":**
  - temperature and heatwave endpoints from C1, or from C2 under its rule;
  - DO endpoints from C3 if it passed K2-C3, otherwise from DO_sat(T̂) × the ratio.
- **The choice** is made by LORO-dev ordering and the gates only, never by EA validation or US validation.
- **An endpoint is won only if:**
  - Holm rejects;
  - Δ > 0 with a CI excluding 0 against every comparator;
  - the every-seed rule holds;
  - the minimum-groups rule holds on the realised cell;
  - the decision is sign-enforced (§3.5).
- **Fine-tuned family:** only on the lead's written go after K3.
  - Comparators are fine-tuned by the stamped rule.
  - The GBM is the better of continued boosting and pooled US+EA training; both go into the intersection–union test.

**6. Freeze and look.**
- The FREEZE file, with the hardening of `sota_campaign.md` rule 7 and a full import-closure hash.
- A single look `M6EA/test`. The prefix is not `M6E`, which is the event track.

**7. Code (new, unhashed paths only):** `sentinel/hydromet_sota/r3/{a2s,stack,sag}/`, `scripts/{data,train,eval}/sota_hydromet_r3_*.py`, `configs/hydromet_sota/r3/`, `tests/test_hydromet_sota_r3_*.py`.
- Pinned arch-v2 modules are imported read-only.
- The frozen v1 hash `5bd7d329…` and every pinned file stay untouched.

### 6.5 Considered and not proposed

| Idea | Why not |
|---|---|
| River-network GNN with upstream propagation | No evidence of gains without in-network observations [H]. The v1 upstream-forcing lever was null on test. T-E test-role groups are flow-disconnected from training groups by construction. **Network routing survives only inside C3**, as routing of point-source loads |
| The diel observation operator as a stand-alone arm | G-D1a failed. J_grab 0.297 against the GBM's 0.266. The GBM's hour harmonics carry the same information. It survives only as C1's minimal grab interface |
| Large-sample Europe training (TempER, Hub'eau, Swiss/Bavarian networks) | TempER is not released. Hub'eau has about 760 stations, about 50 active. FOEN data are proprietary [S]. ERA5-Land would need CDS access. It would also raise the GBM as much as anything else. **Deferred** until TempER is released openly |
| Tier-2 grab stations (≤ 10k) and Oliver loggers | Parity data. Trees gain most from point labels. Costs about a day of CPU. Round-4 lever |
| A Transformer, Mamba or xLSTM backbone; a wider LSTM | No information gap. R-TD-W (9.6 M parameters) is worse than R-TD |
| Domain-adversarial or invariant-risk training | ERM is hard to beat in domain-generalisation benchmarks [U]. No M6 evidence for it. High risk |
| TabPFN-type tabular foundation models | Not a SENTINEL design. Licence decision pending. Rows run to millions |
| Landsat or ECOSTRESS thermal observations | EA sonde reaches are mostly narrower than the 70–100 m thermal pixels |
| Neighbour-informed interpolation (T-K) | Changes the "no in-situ input" contract. Roles are flow-disconnected. Deferred by the lead |
| Reviving D2's own core for C1 | Possible, and cheaper to engineer (the code exists and is pinned). But it uses all forcing channels, which loses the parsimony mechanism, and its novelty against δSNTEMP is thin. Offered to the lead as an alternative (N16) |

### 6.6 Pending round-v2 arms: continue or kill

| Arm | Decision | Why |
|---|---|---|
| Discharge input, step 1 | **Complete** after the B-2 ruling: seed 1–2 members about 1 CPU-h, plus J_sonde by the lead's route | It is stamped and half-run, and an unfinished stamped experiment must be reported either way. It answers C1's θ question: does flow scaling help air2stream on identical rows? Expected to miss the bar, as stated in advance |
| Discharge input, step 2 (oracle) | **Kill** (do not request it) | It is contingent, and its premise (common error S = 0.734) is invalid (§3.2) |
| D1 GSO-MT | Closed | Its gate failed. The claim form stays a secondary member of the 2027 joint look |
| D2 ThermOx-T; its DO stage; G-DO | Stay stopped and closed | No basis for reopening. Its code is reused only if the lead picks it (N16) |
| D3 | Closed | Behind the references-only stacks |
| The arch-v2 route to T-E (G-D1b with D1) | **Replaced** by the round-3 claim-model rule | No arch-v2 arm leads a reference, so under amendment §10 T-E has no arch-v2 claim model and stays unseen |
| Joint validation step A (`HOLD_VAL_SCORING`) | **Keep the hold** | No arm needs it. Scoring would spend the validation cell on descriptive numbers (entry-5 ruling) |
| Lever arms C1a and C2a | No compute. Secondary members of the 2027 joint look | — |
| Track R, `M6R/cv_v1` | **Score it** (pre-registered; under 1 CPU-h; the lead assigns it) | The only measurement of EA-LSTM against GBM against physics under regional transfer. It is direct prior evidence for C1, ready since 2026-11-11 |
| Track-R freeze and `M6R/test` | Defer | Same spent cells; it claims nothing |
| Event track (`M6E`) | Defer and report as not implemented | Not on the SOTA path. **The lead should confirm the deferral against the user requirement of 2026-11-09** |
| Residual diagnostic | Retract S and K; optionally re-run held out (§3.2) | — |
| Joint T-B/N2 look (after 2027-06-30) | Keep as scheduled | It is in distribution, so the GBM dominates and it is no round-3 claim route |

### 6.7 Phase-2 order, compute and ETA

Nothing runs before ruling N1.

| Step | When | Work | Cost |
|---|---|---|---|
| 0 | Week of Dec 8 | Lead rulings N1–N10 | — |
| 1 | After N1 | Q̂ bit-identity checks (§3.1); discharge step-1 completion; `M6R/cv_v1` scoring, if assigned; held-out residual re-run, if ruled | ≈ 3–4 CPU-h |
| 2 | Week 1 | M6 drafts `docs/preregistration/hydromet_round3_amendment.md` and the lead stamps it. Contents:<br>• T-E entry content: protocol sha, S, G / G_eff, and the split sha after the writer runs;<br>• schema fixes;<br>• the LORO-dev definition;<br>• arms, gates and stop rules;<br>• comparators;<br>• families and the claim-model rule;<br>• caps;<br>• the statistic.<br>The lead runs the split writer; M1 draws `sonde_ea_split.json`; the dated novelty-check file is written | — |
| 3 | Week 2 | EA daily QC and forcing `combine`; US common pool; HydroWASTE and routing (C3) | ≈ 8 CPU-h |
| 4 | Week 2 | Code, tests, train-only smoke (K1) | ≈ 0.5 GPU-h |
| 5 | Weeks 2–3 | References on LORO-dev, then C1 and C3 on LORO-dev, then gates K2, K2-C2 and K2-C3 | ≈ 9 GPU-h, ≈ 39 CPU-h |
| 6 | Week 3 | Gate survivors only: full fits and references; C2 stacks; EA zero-shot go/no-go (K3) | ≈ 6 GPU-h, ≈ 20 CPU-h |
| 7 | Weeks 3–4 | Freeze candidate, review, lead freeze, single look `M6EA/test` | ≈ 1 GPU-h |

**Totals.**
- About **16 GPU-h** and **≈ 70 CPU-h**.
- With one M6 CPU job at a time, the CPU work takes about 3 days of wall clock; with three concurrent jobs (N10), about 1 day.
- All 10 GPUs and the host CPU were idle at 15:35 EST today [RV].
- **The look would come around early to mid January 2027.** It moves 1–2 weeks later if N4 chooses ERA5-Land everywhere.
- If K2 fails for every arm, round 3 ends in about 2 weeks with a reported negative, and **England stays unseen**.

---

## 7. Needs: decisions from the lead or the user

**From the lead (N1–N10 come before any phase-2 run):**
- **N1, B-2 ruling (blocking).** Read the §3.1 diff and rule on re-pinning `gbm.py` at `be352230` (recommended). Authorise the two bit-identity checks. The `B2_HASHES` constant changes only by that ruling.
- **N2, EA protocol.** Decide which version binds (v1.1 `317ca4e0…` or v1.2 `8612348f…`). Write a lead file on `G_EFF_NO_READING`, including the ≤ / < boundary. Set the file to 0444. The T-E entry, or the round-3 amendment, must carry the protocol sha, the split sha, S, and the per-endpoint G / G_eff.
- **N3, schema (before the T-E stamp).** Drop raw lat/lon for every model; add analytic solar geometry.
- **N4, forcing product.** Keep gridMET for the US and ERA5-Land for England (as stamped), or use ERA5-Land everywhere through the CDS time-series dataset. The second needs U1 and a stream-aggregate-delete pull for about 2–3k US cells, transient ≤ 2 GB, inside the 20 GB cap. If chosen, England should be re-derived through the same code path.
- **N5, statistic.** Keep the stamped site-median KGE, or adopt the group-balanced primary (MDE ÷ 1.37). Decide before any EA value is read.
- **N6, residual diagnostic.** Write the retraction note (new file). Optionally authorise the held-out re-run (CPU only).
- **N7, discharge input.** Complete step 1 (recommended); do not request step 2.
- **N8, track R.** Assign the `M6R/cv_v1` scoring (pre-registered; predictions complete).
- **N9, England unblocking.** Write the T-E entry, then run the split writer (lead only, once). Coordinate M1's `sonde_ea_split.json` draw; M6 cannot fit in England until both files verify.
- **N10, CPU concurrency.** Allow up to 3 concurrent M6 CPU jobs (≤ 6 threads each), with a start guard of load1 ≤ 24 and a stop at 40. Host load is about 0.2 today. This needs a new written ruling, since C-2 was withdrawn.
- **N11, comparator obligations.**
  - R-DOT (Tan 2026, public code, re-run on our split) for the DO endpoints;
  - G1c-Ta as the parsimony control;
  - R-TDc in both label forms;
  - in fine-tuned mode, the better of continued and pooled boosting;
  - Chang 2025's physics-informed LSTM, if it runs within 2 GPU-h.
- **N12, guard on the EA Water Quality Archive.** Declare M5's raw `uk_ea/wq` pull, which holds EA temperature and DO through 2026, out of every M6 path, with a loader refusal. Any later use first needs a reservation.
- **N13, Holm sign.** Allow append-only correction rows for the `M6N/inregion_val_v1` `holm_reject` and `won` rows. The round-3 scorer must be sign-enforced.
- **N14, records.** Permission to draft one append-only RESULTS.md entry (the arch-v2 negative, D1 and D2 outcomes, discharge step 1, the unscored track R). Permission to register the lever reference seeds from their artefacts.
- **N15, novelty file.** Allow `docs/novelty_checks/hydromet_round3_<date>.md` for C1 and C3, plus the D1 operator check commissioned in Q9 and never written. No novelty wording appears before that file exists.
- **N16, alternative core.** Should C1 use the new air2stream core (recommended, for parsimony and novelty) or D2's pinned core with c = 0 (cheaper to build)?
- **N17, event track.** Confirm deferring `M6E` against the user requirement of 2026-11-09.

**From the user:**
- **U1:** a free Copernicus CDS account, and acceptance of the ERA5-Land licence, **only if** N4 chooses ERA5-Land everywhere. Keys go in `keys.env` and are never shown to an agent.
- No other new licence is needed. HydroWASTE is CC BY 4.0 [H], ERA5-Land is CC-BY [F], and EA data are OGL v3.0. All require attribution only.

**Downloads:**
- HydroWASTE, 2.3 MB (C3 only);
- the England test values, inside the claimed look only (OGL);
- CDS ERA5-Land, only under N4 and U1.

Nothing exceeds 1 GB except the optional CDS pull, and even that stays transient.

**Shared-code changes:**
- None are required.
- The optional `sonde_daily` sensor-consistency fix (W6) needs the lead's OK; until then, round 3 drops the 10 affected DO sites.
- Changing `ea_data.COMMON_STATIC` (N3) is an M6-owned file, edited only through a stamped protocol version.

**Other workstreams:**
- **M1:** the EA draw.
- **M5:** read-only coordination on the `uk_ea` guard.
- **M3:** no overlap. M3 uses EA sample data for microbes, which M6 does not touch.
