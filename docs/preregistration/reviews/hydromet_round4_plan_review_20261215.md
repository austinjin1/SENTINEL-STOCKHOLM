# Independent review: M6 SENTINEL-Hydro round-4 plan (draft of 2026-12-14)

**Reviewer:** independent review agent (AI), not the plan's author. Read-only review. The only file written is this one.
**Date:** 2026-12-14 (evening, EST); file dated 20261215 as instructed.
**Objects reviewed:**
- `docs/plans/round4/M6_round4_plan.md` (444 lines, draft);
- `docs/plans/round4/M6_round4_dev_log.md` (36 lines, R4-D1, R4-D2);
- `docs/preregistration/hydromet_round4_code_pins_v1.json` (0444, sha256 `752af209…77712ca`), registry row `9d7a1c5334f5`;
- the code the plan names: `sentinel/hydromet_sota/r4/donor_phys.py`, `tests/test_hydromet_r4_donor_phys.py`,
  `scripts/eval/hydromet_r4_stack_s2.py` (all **unpinned** at review time), and the frozen code they call
  (`sentinel/hydromet_sota/r3/refs.py`, `sentinel/models/hydromet/baselines.py:73-96, 331-462`,
  `scripts/train/hydromet_r3_loro_pc_multi.py`, `sentinel/hydromet_sota/r3/gbm_c.py:8-25`);
- context: `hydromet_round3_lead_ruling_k2_stop_20261214.md`, `hydromet_round3_deviations_10.md`,
  `hydromet_round3_amendment.md` §4–§8, `docs/plans/sota_campaign.md`.

**Rules kept:** no England (T-E or EA-val) file of any kind was opened, listed or loaded. No GPU. CPU work at `nice 15`,
4 threads, each call < 10 min, only in the scratchpad (a synthetic leakage check, the repo's own tests with caches
off, and a `--dry` copy of the S2 script, which writes nothing). No registry row was written.

---

## Verdict: **PASS WITH FIXES**

The donor-physics input is leakage-free with respect to the held-out region (verified by reading the code and by an
end-to-end label-perturbation check, §1). The pin file and every hash it names verify. The diagnosis numbers trace to
registry rows. The weaknesses are in the **gates and comparator rules**, not in leakage: the screening and K2-R4
gates can be passed by a model that is worse than the parameter-free G1c + Pc-Q average the plan itself names as
the bar (§1.5 line 156); the R-SDc "not run" escape (line 314) would let the strongest published method drop out of
both K2-R4 and the England claim; seeds are not matched for the comparators at K2-R4; and the adaptive reuse of the
same LORO-dev cells is not mitigated by any nested or held-back step. All are fixable in text before the stamp,
without new compute beyond what the plan already budgets (plus G1c seeds 1–2, about 40 core-h).

England remains unseen under this plan; nothing in it releases a T-E or EA-val read (plan lines 3–6, 436–444).

---

## 0. Records verified

| Check | Result |
|---|---|
| `hydromet_round4_code_pins_v1.json` sha256 | `752af20904c883f15edf0500f22b415395817b348860410530ce7cd3a77712ca`, mode 0444: matches dev log line 9–10 and row `9d7a1c5334f5` `extra.entry_sha256` |
| 78 repo files listed in the entry | all sha256 match today |
| 7 `$DATA` / `$RUNS` files listed (pool parquet, CONTENT_PINS, K2 manifest `03f297b0…`, K2 result `b624debd…`, stop rule) | all sha256 match |
| registration script sha256 | `e08d3953…` matches the entry and the row |
| diag record `$RUNS/hydromet/round4/diag/diag_k2.json` | sha256 `1884350b…0031a` matches plan line 44 / dev log line 29 |
| `M6R4/*` rows in the registry | exactly 89, all `M6R4/diag_k2`, all `pre_review = true`, all carrying entry row `9d7a1c5334f5`; no S2/S3/S4 row exists |
| Spot-checked plan numbers | `5f526a3f68f5` = 0.100961 (G1c + Pc-Q); `9f2072e44797` = 0.101510; `eace17be2da2` = 0.102963; `ffdde2ed5c74` = 0.103143; 0.98 × 0.1031963 = 0.101132 (line 349). All match |
| Round-4 tests | `test_hydromet_r4_donor_phys.py` (1) and `test_hydromet_r4_diag.py` (4): 5 pass |

**Minor record notes.**
- R0-a. The v1 closure contains `sentinel/hydromet_sota/ea_data.py` and `ea_split.py` (code modules, imported via the
  package). The "no England path on the closure" check (`scripts/data/hydromet_r4_code_pins.py:88-90`) tests only for
  the data path `ea_wq_sonde`. That is consistent with "no England *data*" but the dev log line 19 wording ("No England
  path is on the closure") should say "no England data path".
- R0-b. `r4/donor_phys.py` (19:58), `tests/test_hydromet_r4_donor_phys.py` (19:58) and
  `scripts/eval/hydromet_r4_stack_s2.py` (20:02) exist on disk but are **not in v1** and not in the dev log. The plan
  says v2 adds donor code "before S3" (line 431). S2 must also wait for a pin that lists `hydromet_r4_stack_s2.py`
  (its `--register` path already demands it: `hydromet_r4_stack_s2.py:71`). At review time the M6 agent was running
  `hydromet_r4_stack_s2.py --dry` from the repo (PID 896854); a dry run writes nothing, so this is not a breach, but
  the dev log should record it.

---

## 1. Leakage in the donor-physics input (check 1)

**Design as written** (plan lines 246–253; `donor_phys.py:68-100`):
- `calibrate_all` calibrates every pool location with ≥ 365 observed daily means once, in one job.
- `nested_predict(fold=k)`: donors for scored region k are `good & dreg != k` (`:77`); donors for a location in
  region j ≠ k are `base & dreg != j` (`:89`). Attribute normalisation is over fold k's donors (`:83`). The 7-DADMax
  offset is `dadm_offset_by_month` over fold k's fit + early-stopping locations (`:78`).
- The pool is train-role rows × train block only (`r3/refs.py:3-8`, `PoolData.block_mask` refuses any other block,
  `refs.py:44-47`), so no val-role, test-role, validation-block or England label can enter calibration.

**What I verified.**
1. **Per-site calibrations do not depend on other sites' labels.** `Air2StreamRegional.calibrate` optimises the
   parameters of all sites in one Adam loop with `loss = loss_site.mean()` (`baselines.py:395-396`). Each site's
   parameters enter only its own `loss_site`; Adam is element-wise. So a region-k label can reach another site's
   parameters only through the batch size N (via Adam's ε), never through its value.
2. **End-to-end check** (scratch, synthetic 3-region pool, CPU, `calibrate_all` → `nested_predict`, fold R3):
   - R3 label **values** perturbed (σ = 5 °C on every target): max |Δparam| at non-R3 sites = **0.0**; max |ΔTw| and
     |Δ7-DADMax| over **all** locations = **0.0**.
   - R3 labels **removed** (N 18 → 12): max |Δparam| = 7.2e-7, max |ΔTw| = 3.8e-6 °C (the ε/N effect only).
   - R1 (a fit region) 7-DADMax labels +3 °C: R1's own donor Tw unchanged (0.0), but **R1's own donor 7-DADMax moves by
     1.86 °C**, as does R3's (see L-2).
3. The plan's test (`tests/test_hydromet_r4_donor_phys.py:38-52`) perturbs donor **parameters** by region, not
   **labels**, and does not go through `calibrate_all`. It proves the mask, not label invariance.

**Findings.**
- **L-0 (no leak).** For every fit, early-stopping and scored location, the donor Tw series uses calibrations only
  from outside region k, and for training locations in region j also outside j. No region-k label value enters any
  fold-k quantity. The ingredient "no target-region labels at any stage" holds *functionally*; it does not hold
  *literally*, because the single calibration job reads region-k labels to calibrate region-k sites (their parameters
  are then masked out), and N couples the job at the 1e-6 level.
- **L-1 (required, cheap).** Either (a) calibrate per fold over candidates outside k only (as round 3 did:
  `hydromet_r3_loro_pc_multi.py:111-112`, `pc.fit(d, fs, fit_idx, es_idx)` → candidates from fit ∪ ES only,
  `baselines.py:417-418`), six short jobs within the same ≤ 1 GPU-h; or (b) keep one job, but pin a **label-
  perturbation test** (the scratch check above: perturb region-k values → bit-identical series for every location;
  remove region-k labels → |ΔTw| ≤ 1e-4 °C) and state the ε/N coupling in the plan. (a) is cleaner and also makes the
  S3 equivalence check exact.
- **L-2 (required, small).** The donor **7-DADMax** channel of a training location in region j uses a monthly offset
  pooled over fold k's fit + ES locations, **including region j's own 7-DADMax labels** (`donor_phys.py:78, 99`;
  `baselines.py:73-91`). That is not a region-k leak, but it breaks the plan's own premise (line 251: "a physics
  input whose error is out-of-region, as it will be at the scored region"). Practical effect is probably small (a
  monthly constant, partly absorbed by calendar features), but the fix is trivial: compute the offset for region j's
  series over fit + ES locations outside j (and k).
- **L-3 (note).** Training locations see donors from 4 regions, scored locations from 5 (`n_donors` in the record).
  The donor series is therefore systematically slightly better at scoring than in training. This is conservative for
  the candidate, not a leak; report `n_donors` and median donor distance per (fold, region) so it is visible.
- **L-4 (required).** S3's "equivalence check that the scored-region series reproduces round-3 Pc" (line 343–344)
  has no tolerance. Round-3 Pc calibrated per fold on GPU with a different N; exact equality is not expected under
  option (b). Pre-state the tolerance (e.g. max |ΔTw| ≤ 1e-3 °C on the K2 cells and per-fold J_T within 1e-5) and what
  happens on failure.
- **L-5 (required for A3).** A3's nested Q̂ (line 269–270) must follow the same (k, j) exclusion and must be specified
  with a label-perturbation test in its own entry, as the plan says.
- **L-6 (notation).** Line 248 uses k for both the fold and the donor count ("k = 10 nearest donors … outside both j
  and k"). Rename the donor count (e.g. n_d = 10) in the stamped text.

---

## 2. Adaptive overfitting of LORO-dev (check 2)

**The problem.** The diagnosis (§1), the choice of R4-A, its three configurations, and the gate thresholds were all
made after seeing per-fold, per-site and per-season errors on exactly the cells that gate it (plan lines 47–51 say so
honestly). Six regions are the effective sample for transfer. Then:
- **G-S (iv)** "better than G1c on ≥ 4 of 6 folds" has a null pass rate of 22/64 = 0.34 for a coin-flip model; it adds
  little.
- **G-S (i)** 0.98 × G1c = 0.10113 is **already met by the plain G1c + Pc-Q average** (0.10096, row `5f526a3f68f5`).
  It is non-binding for anything that learns to average.
- **K2-R4** (lines 356–362) re-uses the **same cells** with seeds 0–2. Seeds measure training noise, not selection on
  cells; K2-R4 is therefore not an independent confirmation of the G-S promotion.
- Up to 3 configurations are tried and the best one is promoted on the same cells (lines 266–270, 347).

**Mitigating fact.** The claim rests only on the England single look, which is unseen, frozen and hardened
(lines 397–423). LORO-dev overfitting therefore mainly wastes the look (lower England pass probability); it does not by
itself invalidate a T-E claim, provided no England quantity informs anything. So a fresh US split is **desirable, not
mandatory**. But the gates should not be presented as evidence of a generalising gain.

**G1c optimism.** Confirmed that G1c's grid was re-selected on pooled LORO-dev cells at seed 0
(`hydromet_round3_amendment.md:358`; `scripts/eval/hydromet_r3_gbm_select_v2.py:4-5`), so G1c's 0.1032 is in-sample.
The S2 script measures it correctly (candidate chosen on the other five folds' K2 cells, scored on fold k,
`hydromet_r4_stack_s2.py:157-167`). **But the plan never says how the measurement is used** (lines 341–342 only
"measure"). The correction is not "properly done" until that is specified. Note what cancels and what does not:
- R4-A inherits G1c's selected forms (line 243–244), so R4-A − G1c is optimism-matched. Good.
- X-STACK contains the optimistic G1c as an ingredient; Pc/Pc-Q have no selection. Comparisons against Pc/Pc-Q are
  therefore tilted toward R4-A by the same optimism G1c enjoys.

**Required (A-1 … A-3).**
- **A-1.** Make the promoted configuration's gating number **nested**: for each outer fold k, choose among the
  configurations run (A1, A2, and A3 if run) on the other five folds, score fold k, and gate on the pooled nested
  J_T. All per-fold predictions already exist after S4, so this is free.
- **A-2.** State the use of S2's optimism δ_G1c = J_T(nested G1c) − J_T(K2 G1c): report R4-A both with G1c's in-sample
  forms and (descriptively) against nested G1c; and require the G-S margin over the stack bar (A-3 / C-1) to be at least
  max(2 %, δ_G1c / J_T) so that a gain smaller than one selection's worth of optimism is not promoted.
- **A-3.** Rename G-S/K2-R4 in the stamped text as **screening gates on a re-used development cell**, and record that
  the confirmatory evidence is the England look only. If the lead has any US cell not yet used by M6 (for example
  val-role sites × train block, or the validation block for train-role sites, if M6 rounds 2–3 never scored them and
  no other workstream reserves them), a one-shot K2-R4 confirmation there before the England look would be a real
  guard. That needs a lead ruling; I did not check those reservations beyond `sota_campaign.md:91-125` and amendment
  §4 ("Never used").

---

## 3. Comparators (check 3)

**3.1 The ensemble bar is weaker than the plan's own text.** §1.5 (line 156) says "Any round-4 hybrid must beat
**that**" (the 0.1010 average). The gates never encode it: G-S (ii) and K2-R4 use only "< X-STACK's cross-fitted J_T"
(lines 350, 360). A cross-fitted convex stack can be **worse** than the fixed equal-weight average, because its weights
are re-estimated on five regions each time (region heterogeneity: R3/R6 prefer Pc, R1/R2/R4/R5 prefer GBMs,
deviations 10 D58). If that happens, a candidate between 0.1010 and X-STACK passes while losing to a parameter-free
average of two existing comparators.
(I did not obtain the X-STACK figure: my scratch `--dry` copy of `hydromet_r4_stack_s2.py` hit its 580 s cap under
host load average ≈ 56 and was killed (rc 124). It wrote nothing. Whether X-STACK lands above or below 0.1010 is
therefore open, and the fix below is needed either way: it must be written before the S2 number is known to M6.)

- **C-1 (required).** Add **X-EW**, the equal-weight G1c + Pc-Q average (no fitted parameter; per endpoint), as a
  mandatory comparator at G-S, K2-R4 and on England. The bar is min(X-STACK, X-EW). Its post-hoc choice among five
  averages (rows `5f526a3f68f5` … `f43712c88346`) only makes it a harder bar, which is the right direction.
- **C-2 (required, bar consistency).** Round 3 required a stack to beat its matched stack control by 2 %
  (`hydromet_round3_amendment.md:333`, K2-C2 "≤ 0.98 × its control's"). R4-A is functionally a learned combiner of
  G1c's inputs and Pc's output, so the same 2 % should apply against min(X-STACK, X-EW) at G-S. Using a 2 % margin
  only against G1c (which the plain average already clears) is a **relative lowering of the round-3 ensemble bar**.
  At K2-R4, "strictly <" min(X-STACK, X-EW) with every seed below it is acceptable if A-1/A-2 hold.
- **C-3 (required).** Specify X-STACK (and X-EW) **for England**: weights fitted on all six LORO-dev folds' held-out
  predictions, applied to members fitted on the full US pool at each seed, as round-3 C2 did
  (`hydromet_round3_amendment.md:327-330`). Without this, line 415 "against … X-STACK" is not executable.

**3.2 Seeds are not matched.** K2-R4 compares R4-A's **3-seed mean** with comparators the plan runs at **seed 0 only**
(budget lines 385–388 list R4-A seeds 1–2 and R-SDc, but no G1c/G2c/G1c-Ta/Pc-Q seeds 1–2 on LORO-dev). The round-3
amendment requires identical seeds 0–2 for parity (`hydromet_round3_amendment.md:367`).
- **C-4 (required).** Run X-ABL = G1c (and ideally G2c, G1c-Ta) at seeds 1–2 on LORO-dev (≈ 40 core-h, the same as
  R4-A's seeds) and gate on matched-seed means; "every seed ≤ G1c" should mean seed-s R4-A ≤ seed-s G1c. Pc/Pc-Q are
  deterministic up to GPU noise; state that.

**3.3 R-SDc faithfulness and the escape clause.** I opened the accepted manuscript (OSTI 3010625). Siddik et al.
fully specify the recipe: two stacked LSTM layers of 64 units; 365-day input window predicting day 365; statics
concatenated with the LSTM latent state (Kratzert et al. 2019 style); dropout 0.5 between layers and before the output;
Adam, initial lr 1e-4, batch 48, MSE, **100 epochs, last-epoch state kept** (no early stopping); ~20 % of training
basins held for internal validation; dynamic inputs Daymet tmax, tmin, precipitation, shortwave, vapour pressure,
**SWE**, and simulated streamflow (Ghimire et al. 2023); StreamCat statics; folds stratified by K-means (K = 5)
clusters; training 2011–2016, test 2017–2019. The Data-availability section points to public code
(`code.ornl.gov/RiTHyMs/`), and the RiTHyMs v1 dataset includes trained weights and CV outputs.
- **C-5 (required; closes a loophole).** Line 314 ("If it cannot be faithfully specified from the paper, it is
  reported as not run") is not a credible risk: the paper specifies everything. Combined with K2-R4's list (line 360)
  and the claim set (line 413), "not run" would **silently remove the strongest published method** the plan itself
  identifies (line 214), which `sota_campaign.md:21` forbids ("a paired CI … against … the strongest published
  method"). Replace with: *R-SDc is mandatory for K2-R4 and for any England look; if it cannot be run, no T-E look is
  taken without a lead ruling naming the substitute strongest published comparator.* Also exempt it from "comparators
  are reported, not stopped" only in the sense that its failure blocks the look.
- **C-6 (required).** Write the R-SDc spec in the plan now, from the paper, with every deviation listed before the fit:
  (a) site-cell forcing instead of thermal-integration sub-basin averages (stated, line 311); (b) **no SWE** in our 11
  channels (`sentinel/models/hydromet/data.py:53-55`) — not stated; (c) gridMET channels instead of Daymet, vapour
  pressure → our sph/vpd; (d) RiverATLAS 40 statics instead of StreamCat; (e) Q̂ instead of Ghimire et al. simulated
  flow (stated); (f) **definition of an epoch** on our pool (Siddik's epoch covers 270 basins × 6 years; ours is
  about 5,300 locations × 16 years, so "100 epochs" must be redefined, e.g. as a fixed number of samples, and the
  ~6 GPU-h estimate at line 313 justified); (g) last-epoch state, not early stopping; (h) the 20 % internal
  validation as basin groups outside region k. Open the GitLab code before the fit (as round 3 did for R-DOT,
  amendment §6) and record its commit.
- **C-7 (note).** R-TDc and R-SDc are the same method class (top-down LSTM with statics). That is fine, but R-SDc must
  not be tuned toward R-TDc's settings or vice versa.

**3.4 Missing controls for the attribution, not for SOTA.**
- **C-8 (recommended; required before any "physics-informed" novelty wording).** **X-KNN**: G1c plus a donor
  **observation** feature with the same nested exclusion (e.g. donor-weighted observed monthly climatology of Tw from
  the same 10 donors). The diagnosis says the donors' advantage is the site offset (lines 111–113, 178–185); a kNN
  target-climatology feature may deliver that without air2stream. Without X-KNN, a win shows "donor information
  helps", not "physics helps", and the novelty wording at line 419–420 cannot be used.
- **C-9 (note).** G2c already gave G1c physics features (prior-parameter equilibrium temperature,
  `r3/gbm_c.py:13-15`) and lost (0.1080 vs 0.1032, D58). The prior of 0.3 at line 272 should acknowledge this
  precedent; the difference (donor-calibrated vs prior parameters) is exactly what C-8 isolates.

**3.5 Strongest simple baselines.** G1c/G2c/G1c-Ta, Pc/Pc-Q, R-TDc are carried unchanged from round 3 and not
weakened (lines 305–317 vs amendment §6). C1-B is dropped as a comparator, which is acceptable (it lost K2). The
X-ABL definition "= G1c" is correct for A1; for A2 (residual target) G1c is also the right ablation.

---

## 4. Literature claims (check 4)

| Claim (plan §2) | Status | Evidence |
|---|---|---|
| Siddik, Turner, Gomez-Velez, Tanim, Kao, *J. Hydrol.* 666:134780, doi 10.1016/j.jhydrol.2025.134780 | **Verified.** Title, authors, volume, article number correct; header reads *Journal of Hydrology* 666 (2026) 134780 (online Dec 2025) | ORNL publication page; OSTI accepted manuscript |
| Median MAE 1.1 °C, NSE 0.95, mKGE 0.90; 300 basins; 10 folds of 30, cluster-stratified; 2017–2019 test, space- and time-distinct; dam-affected sites removed; modelled streamflow | **Verified** (manuscript text: 10-fold design, K = 5 clusters, train 2011–2016, test 2017–2019, 50 dam-perturbed sites removed, "simulated streamflow") | OSTI manuscript |
| HUC2 groups: east 0.92, central 1.78, Pacific NW 1.07, southwest 1.28 °C MAE | **Verified** | OSTI manuscript, §3 |
| Rahmani, Shen, Oliver, Lawson, Appling 2021, *Hydrol. Process.* 35(11), e14400; PUB RMSE 1.129 °C, R² 0.983; >400 basins | **Verified** (abstract) | USGS publication page; search snippet of abstract |
| Rahmani 2021 inputs include observed streamflow; PUB = 40 random basins | **Not re-verified** (Wiley 403, NSF PDF over size limit). Consistent with my prior reading of the paper; leave the [F] tag to M6 | — |
| Willard, Ciulla, Weierbach, Kumar, Varadharajan 2024, arXiv 2410.19865 v1, submitted to WRR | **Verified** | arXiv abs + HTML |
| 1,362 sites; 782 training (≥ 5 y) / 580 "unmonitored" (1–5 y); median RMSE LSTM_conus 1.43, regional 1.98, cluster 2.02, MTL 2.00, meteorology-only 1.77 °C; Daymet + streamflow + 274 GAGES-II | **Verified** | arXiv HTML v1 |
| Feigl et al. 2021, *HESS* 25:2951–2977 | **Verified.** Authors: Feigl, Lebiedzinski, Herrnegger, Schulz | HESS article page |
| 10 catchments (AT/CH/DE), last-20 % temporal test, runoff input; best ML mean RMSE 0.55, air2stream 0.98, LR 1.55 °C; XGBoost and FNN each best in 4 of 10 | **Verified** | HESS article page |

- **Lit-1 (minor).** Add Feigl et al.'s co-authors (line 206 says "not re-checked").
- **Lit-2 (minor).** Siddik's Data-availability section points to public code; line 312 says hyper-parameters come
  "from the paper". Add the code as a source (C-6).
- No misstatement found. The plan's reading that LORO-HUC2 is harder than the published random/cluster holdouts
  (line 173–176) is supported by Siddik's central-US 1.78 °C vs 1.1 °C overall.

---

## 5. Bar lowering against `sota_campaign.md` (check 5)

| Campaign rule | Plan | Status |
|---|---|---|
| §15.1 claim: CI excluding 0 vs strongest published **and** strongest simple baseline; Holm; ≥ 3 seeds; single look on an unseen block (`sota_campaign.md:20-24`) | Kept (lines 401–415) | OK **only if C-5 closes the R-SDc escape**; otherwise the strongest published method can drop out |
| Rule 1, no reuse of spent blocks | T-E unseen; EA-val used only for K3 direction | OK |
| Rule 2, justify tracks before results | No new track | OK |
| Rule 3, report every track and arm | Lines 354, 373 | OK |
| Rule 4, more data first, parity | R4-D deferred to "counts only" (lines 283–290) while R4-A is primary | **Concern.** Acceptable as a lead choice, but the plan should say why the rule-4 lever comes second and that any R4-D data, if added later, re-runs **every** comparator |
| Rule 5, diagnose before capacity | §1 | OK, well done |
| Rule 6, caps, all configurations counted | Lines 364–373 | OK; add X-KNN/X-EW to the counted list |
| Rule 7, single-look hardening via lead FREEZE | Line 422 | OK |
| Rule 8 / A8, compute | 4 threads, `nice 10`, home GPU 8, ≤ 2 h | OK |
| Round-3 ensemble bar (K2-C2 2 % over matched stack) | Only "< X-STACK" | **Relative lowering**: see C-1, C-2 |
| Round-3 seed parity (amendment §6:367) | Comparators at seed 0 vs candidate 3-seed mean | **Gap**: see C-4 |

England stays unseen until a stamped round-4 amendment (lines 399, 436–444). Nothing in v1, the diag run or the
unpinned scripts reads England data.

---

## 6. Required fixes, ranked

| # | Severity | Fix | Where |
|---|---|---|---|
| 1 | **Blocking** | Close the R-SDc escape: R-SDc mandatory for K2-R4 and any look; its failure blocks the look pending a lead ruling (C-5) | plan line 314, 360, 413 |
| 2 | **Blocking** | Add X-EW (G1c + Pc-Q equal weight) as a mandatory comparator; bar = min(X-STACK, X-EW); 2 % margin against that bar at G-S, as round-3 K2-C2 (C-1, C-2) | lines 347–360 |
| 3 | **Blocking** | Matched seeds: G1c (X-ABL) and the GBM comparators at seeds 0–2 on LORO-dev; per-seed comparison (C-4) | lines 356–360, 381–388 |
| 4 | **Blocking** | Nested selection among A1/A2/A3 for the gating number, and a stated use of S2's G1c optimism in the margin (A-1, A-2) | lines 341–352 |
| 5 | High | Full R-SDc spec with every deviation (no SWE, epoch definition, last-epoch state, gridMET, RiverATLAS) and the GitLab code opened before the fit (C-6) | lines 308–315 |
| 6 | High | Specify X-STACK/X-EW for England (weights from six-fold held-out predictions, applied to full-pool members per seed) (C-3) | line 415 |
| 7 | High | Calibration per fold outside k, or a pinned label-perturbation test plus a stated tolerance for the S3 equivalence check (L-1, L-4) | lines 247, 343–344 |
| 8 | Medium | Nested 7-DADMax offset for training-region series (L-2) | `donor_phys.py:78, 99` |
| 9 | Medium | X-KNN control before any "physics-informed" or novelty wording (C-8); acknowledge the G2c precedent in the prior (C-9) | lines 255–273, 419–420 |
| 10 | Medium | Rename G-S/K2-R4 as screening on a re-used cell; ask the lead whether an unused US cell exists for a one-shot confirmation (A-3) | §5 |
| 11 | Low | Pin `donor_phys.py`, its test and `hydromet_r4_stack_s2.py` in v2 before any registered S2/S3 run; log the M6 `--dry` S2 run (R0-b) | dev log; line 431 |
| 12 | Low | Wording: "no England data path" (R0-a); donor-count symbol (L-6); Feigl co-authors (Lit-1); rule-4 ordering rationale (§5) | dev log line 19; plan lines 206, 248, 283 |

**Verdict: PASS WITH FIXES.** Items 1–4 must be in the stamped text before Stage S4 numbers exist (G-S is "written
before any S4 number", line 347, so the amended gate must be stamped before S4 runs). Items 5–7 before S3/Stage K.
None requires an England read, and none changes the leakage conclusion of §1.
