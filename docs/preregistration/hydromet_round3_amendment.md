# SENTINEL-Hydro (M6, code key `hydromet`): round-3 amendment

**Written** 2026-12-07 by the M6 workstream agent (AI-assisted). Times come from `date`.

**Status: draft for the lead's stamp. Not stamped.**
- No validation number on a new arm is computed until the lead stamps this file.
- No England reading is QC-summarised, aggregated, fitted or scored until the split file and M1's draw both exist (rulings Q8).

**Authority:**
- `docs/plans/round3/LEAD_RULINGS_ROUND3_20261207.md`: section A, and section B, M6.
- `docs/plans/round3/ROUND3_BRIEF.md`.
- The phase-1 plan `docs/plans/round3/M6_round3_plan.md`.

**Relation to stamped files.** This amendment governs the round-3 arms and the round-3 England families. It edits no frozen or stamped file.
- These stay in force wherever this file is silent:
  - the arch-v2 amendment (`a65e6eb5…`) and its lead rulings (`b144974a…`);
  - deviations entries 1–5;
  - the EA lead rulings 01 (`279af8b2…`).
- Where this file and those differ for a round-3 arm, this file wins once stamped.

**Machine-read companion:** `configs/hydromet_sota/r3/round3_config.json`, sha256 `f045cc5e…af79` (pinned in §11).

---

## 0. State at writing (what exists, what does not)

**Does not exist:**
- No round-3 arm code. No round-3 fit.
- No validation, test or England number on any model.
- `hydromet_ea_split.json` and M1's `sonde_ea_split.json`. The England `daily` QC step has not run, and the ERA5-Land `combine` step has not run. The pull itself completed on 2026-11-23: 2,416 of 2,416 requests, 0 errors.

**Running or done under existing stamps** (the lead's NOW items, rulings §B M6):
- **B-2 default-path byte-identity check: done.** Registry row `ab31e9602941`.
  - Result: 16 of 16 cases byte-identical between `gbm.py` `e97af854` (git `9b4293e`) and `be352230`, with both `stop_on="inner"` and the default. Compared: Q̂ bytes, booster text, and shared info fields.
  - Fixture: `tests/test_hydromet.py::synth` plus a seeded synthetic log-Q.
  - The `fit_holdout` switch was checked to be live.
  - The lead re-pins `B2_HASHES`. The guard test is not edited here.
- **Discharge input, step 1, with the clean stop.**
  - The void Q̂ seeds 0 and 1 have been moved aside (`*.void_20261207T1612`) and are being regenerated under `be352230`.
  - Construction-(b) members are then calibrated for seeds 0–2 on GPU 8.
  - The stamped own metric (not the bar) follows.
  - Step 2 is dropped.
- **Track R `M6R/cv_v1`:** being scored once, by the frozen scorer, through `scripts/eval/hydromet_r3_trackr_cv.py`.
- **Residual diagnostic retracted:** `docs/preregistration/hydromet_sota_residual_diagnostic_retraction_20261207.md`.

---

## 1. Practical justification, written before any result

**The track.** A model that estimates water temperature at reaches without a sensor is useful only if it transfers to a river network, forcing product and regulator it was not fitted on.
- England's Environment Agency sonde network is such a domain. T-E has been reserved since 2026-11-09 and its test values have never been downloaded.

**Why the US cells are not the target.** M6's in-distribution US cells are a GBM's home ground.
- In round 2 the grab-form GBM G1 (inner J_sonde 0.10958) beat every neural arm.
- Grab samples cut a GBM's J_sonde by 7.5–9.7 % but a network's by only 2.1–3.3 %.
- Round 3 therefore asks a different, pre-declared question: whether prior physical structure plus parsimony in the weather inputs carries information that a GBM fitted on US data cannot have, in exactly the setting where the training data do not cover the test domain.

**The forcing shift is part of the claim.** The default forcing is gridMET in the US and ERA5-Land in England. The lead has ruled that this shift is exactly what C1's claim is about.

---

## 2. England track T-E: binding protocol and the changes made here

### 2.1 The protocol that binds: EA protocol v1.1

**v1.1 binds** (lead ruling, 2026-12-07).
- `docs/preregistration/hydromet_ea_protocol.md` **v1.1**, sha256 `317ca4e0dbf45f1b50be5379445a8fb88846b8c8d9d6c6a6fda6800d113eef51`.
- Its exact bytes are in git at `3b195e0:docs/preregistration/hydromet_ea_protocol.md`.
- Covered by snapshot row `0b9a1292f287` and EA lead rulings 01 (row `c54aa0c085a0`).

**The file on disk is v1.2** (`8612348f…`, mode 664) and is **not** binding. Its content is adopted *here* as round-3 amendment content, as (i)–(iv) below.

The code differences from the v1.1 commit to today were verified with `git diff 3b195e0`. They are purely additive: `ea_split.py` +39/−1 lines and `ea_data.py` +34 lines, plus the one-line fix in (iii).

- **(i) `ea_split.min_groups` disclosure fields.** It also returns `G_min`, `G_eff_min`, `below_power_minimum` and a `disclosure` string. The string is built from the cell's own numbers and carries the words ruling E-1 requires: the cell's G_eff, the minimum of 8, and "below the power minimum; direction only".
- **(ii) `ea_split.gate_g_d1b(cell, point_estimate_better)`.** Computes the G-D1b outcome with:
  - `direction_only`;
  - `interval_weight` = none;
  - `licenses` = nothing (the gate can only block);
  - the disclosure.
- **(iii) `G_EFF_NO_READING = G_EFF_MIN / 2 = 4.0`.** A cell **at or below** 4.0 decides nothing, not even direction (the lead's generalisation of E-1).
  - **The text governs** (lead ruling, 2026-12-07). The code used `<`, so a cell at exactly 4.0 was read for direction. It is fixed here to `<=`.
  - `sentinel/hydromet_sota/ea_split.py`: `5c29211038b7…` → `842f07a43b27d49e75049442c52b10ccd09cb80d8be042153f845879e7d91fcc`.
  - The diff is one line, plus a one-line comment:
    ```diff
    -    decides_nothing = float(c.get("G_eff", 0.0)) < G_EFF_NO_READING
    +    # "at or below half the minimum" (protocol text; lead ruling of 2026-12-07: the text governs) -> <=, not <
    +    decides_nothing = float(c.get("G_eff", 0.0)) <= G_EFF_NO_READING
    ```
  - **Test:** `tests/test_hydromet_r3_ea_boundary.py` (sha256 `8d43da90…704a`), 4 tests:
    - the constant equals G_EFF_MIN / 2 = 4.0;
    - G_eff exactly 4.0 → `no_reading`;
    - 5.0 → read for direction only (`proceed` or `blocked`);
    - 3.0 → `no_reading`.

    Run 2026-12-07 together with `tests/test_hydromet_sota_ea.py`: **20 passed, 0 failed**.
  - It is a floor on *reading*. It lowers no threshold, and the minimum of 8 stands for every claim cell.
- **(iv) `ea_data.snap_table()`.** `load_us_common` writes the reach-distance drop counts to `sentinel_runs/hydromet/sota/te_us_common_snap_counts.json` on every load, so ruling E-4's duty to state them in every T-E write-up is met in code.
  - `ea_data.py`: `06fadf17…47a4`, unchanged here.

### 2.2 The split

**Unchanged.**
- The rule is v1.1 §4: eligible stations only; S = 0.50; salt `M6-EA-2026-11-10:`; the hash order; the 15 % guard.
- Expected canonical core sha256: `1395957e471284ff09dce3e26de576b50369a08c572e5a60afe60ad3419b0246`. This was reproduced by the preview on 2026-12-07; metadata only, nothing written.

**Order after this amendment is stamped:**
1. The lead runs `scripts/data/sota_hydromet_ea_build.py split --i-have-the-lead-ruling` once. If the written core sha256 differs from the expected one, the work stops and it is reported.
2. M1 draws `docs/preregistration/sonde_ea_split.json`. An empty list is valid.
3. The England `daily` QC step and the forcing `combine` step run. Counts only, until the first fit.

**T-E entry (arch-v2 rulings §2.4).** That entry required:
- the protocol sha (§2.1);
- the split sha (the lead's writer row);
- S = 0.50;
- per-endpoint metadata G and G_eff (§3.4);
- claim or descriptive status (§3.4).

This amendment plus the lead's split-writer registry row together constitute that entry.

### 2.3 Common input schema for every model, US and England

These are the changes against the round-2 variant `configs/hydromet_sota/v2/schema_variant.yaml` (`7bb6c1e3…`):

- **Raw lat/lon are dropped for every model.** Lead ruling, decided before any England number.
  - Reason, from metadata: 100 % of the 1,687 EA stations snapped within 1 km lie outside the US training range on `lat` (US 25.2–49.0; EA 50.1–55.5) and on `lon` (US −124 to −67.3; EA −5.5 to +1.6).
  - Latitude enters only through the four analytic solar channels of `gso_mt/solar.py`, computed identically for all models.
  - `pet_mm_uyr` is the one remaining attribute with real shift: 20.6 % of EA stations lie below the US minimum. This is disclosed and not changed.
- **Statics:** the 40 RiverATLAS attributes of `ea_data.COMMON_STATIC` without lat/lon (listed in the config). `elev_m` = `ele_mt_cav` in both domains.
- **Forcing:** the 11 site-cell channels.
  - US: gridMET. England: ERA5-Land through the fixed variable mapping of v1.1 §3.
  - **ERA5-Land everywhere waits on the user's Copernicus account** (rulings §C3). If it ever happens, it is a new configuration under a stamped entry, made before any England number.
- **Unchanged:**
  - the reach rule: ≤ 1 km in both domains, with drop counts in every write-up (ruling E-4);
  - calendar harmonics;
  - no in-situ input of any kind;
  - no upstream-basin channels.

### 2.4 Blocks and cells: unchanged from v1.1 §4

**Blocks:**
- EA-train: 2012-01-01 to 2021-09-30.
- EA-val: 2021-10-01 to 2023-09-30.
- **EA-test: 2023-10-01 to 2026-09-30**, scored from 2023-11-12. Never downloaded before the look.

**Cells:**
- **Primary test cell:** test-role groups × EA-test.
- **Zero-shot go/no-go cell:** train- and val-role groups, minus M1-test groups, × EA-val. Direction only (E-1).
- **Fine-tuned go/no-go cell:** decides nothing.

---

## 3. Committed effects (A3), estimand (A2), inference and power

### 3.1 Committed effect sizes

These were written before the power table of §3.4 was computed for this amendment. The phase-1 plan already held the arithmetic of §3.4 (`M6_round3_plan.md` §1.4). The effects below are therefore anchored only on spreads that M6 had *measured before that plan*, and they are not chosen to make an endpoint pass. Their consequence for 7-DADMax (§3.4) is stated rather than avoided.

| Endpoint | Smallest effect that matters | Justification: spreads already measured |
|---|---|---|
| `temp_c_mean`, KGE | **0.017** | The learned-against-physics gap on the unseen `M6/test` block, +0.0168 (`3338c3b68756`, CI excludes 0). It is the smallest between-family difference M6 has established on an unseen block. A smaller gain is inside the spread of model families that M6 already treats as equivalent: NN against GBM, −0.006 (`68ada1712da5`) |
| `temp_c_7dadm`, KGE | **0.014** | The same gap for 7-DADMax, +0.0140 (`f32dc1870274`) |
| `do_mgl_mean`, KGE | **0.090** | The same gap, +0.0902 (`8a7c1eef082b`) |
| `do_mgl_min`, KGE | **0.071** | The same gap, +0.0706 (`de73f32c83ec`) |
| Heatwave RMSE (`temp_c_mean`, `temp_c_7dadm`), °C | **0.5** | The structural heatwave-bias gap between model families measured on US validation, track S (`M6S/val_v2`): ML −0.6 to −0.8 °C against regional air2stream −1.4 °C. The committed effect is set just below that gap |

### 3.2 Estimand (A2; the lead allows group-balanced England scoring if declared)

**Primary: balanced** (A2 form 2, equal unit weights).
- For each model, the **mean over EA basin groups of the group's median per-station KGE**.
- For the heatwave endpoints, the mean over groups of the group's median per-station window-day RMSE.
- Δ is model minus comparator for KGE, and comparator minus model for RMSE (positive is better).

**Natural** (the stamped estimand): median per-station KGE or RMSE over all scored stations. It is reported **beside the balanced one with equal prominence**.

**Unit and freezing:**
- **Unit:** the EA basin group of `hydromet_ea_split.json` (`station_group`).
- `k` does not apply to this form. The bootstrap seed is 0.
- The unit assignment is the split file. It is executed and frozen with its sha256 by the lead's writer **before any fit**. No other draw exists.

**Justification from counts only** (metadata, §3.4):
- The test cell has G = 21 groups, but its Kish G_eff is only 11.15 (temperature) / 12.07 (DO), because the stations are concentrated: one group holds 44 of the 141 temperature stations.
- Equal group weights give an effective n of 21 at icc = 1.0.
- The estimand targets the *typical basin group*, which is the independent unit.

**Label conditions.** A label needs:
- both the balanced and the natural improvement to have the same sign (the natural one need not be significant);
- every condition of §7.

### 3.3 Inference

- Cluster bootstrap over EA basin groups, **B = 10,000**, seed 0, percentile 95 % intervals. This replaces B = 2,000 for the round-3 families (A2).
- An intersection–union test over the comparator set of §6, with one-sided, **sign-enforced** decisions (review W8): a negative Δ never rejects. Unit-tested before any look.
- The every-seed rule.
- Holm over each family of 6.
- The minimum-groups floors G ≥ 15 and Kish G_eff ≥ 8 apply on the realised paired cell inside the look. They are kept as stamped.

### 3.4 Power: planning MDEs at icc = 1.0, from counts only

**Method:**
- MDE(n_eff) = MDE₀·√(14 / n_eff).
- MDE₀ = 0.014 / 0.022 / 0.07 / 0.06 KGE for the four primary endpoints, and 0.44 °C for heatwave RMSE. These are US Test-A values at n_eff = 14, at 80 % power and α = 0.05 (arch-v2 amendment §9.1; M6 plan §7).
- n_eff is the number of units for the balanced estimand and the Kish G_eff for the natural one (icc = 1.0).
- The worst Holm-6 step multiplies by 1.24.
- These are best-case figures under the US between-group variance. That variance is unverified for zero-shot and probably optimistic.

**Metadata counts** (catalogue only; canonical preview reproduced 2026-12-07):

| Endpoint | Stations | G | Kish G_eff | MDE balanced (Holm-6) | MDE natural (Holm-6) | Committed effect | Status |
|---|---|---|---|---|---|---|---|
| `temp_c_mean` KGE | 141 | 21 | 11.15 | 0.011 (**0.014**) | 0.016 (0.019) | 0.017 | **claim-eligible** |
| `temp_c_7dadm` KGE | 141 | 21 | 11.15 | 0.018 (**0.022**) | 0.025 (0.031) | 0.014 | **descriptive** (MDE > effect; A3) |
| `do_mgl_mean` KGE | 123 | 21 | 12.07 | 0.057 (**0.071**) | 0.075 (0.094) | 0.090 | **claim-eligible** |
| `do_mgl_min` KGE | 123 | 21 | 12.07 | 0.049 (**0.061**) | 0.065 (0.080) | 0.071 | **claim-eligible** |
| Heatwave RMSE, `temp_c_mean` | ≤ 141 | ≤ 21 | ≤ 11.15 | 0.36 (**0.45**) °C | 0.49 (0.61) °C | 0.5 °C | claim-eligible by the upper bound; the realised cell decides |
| Heatwave RMSE, `temp_c_7dadm` | ≤ 141 | ≤ 21 | ≤ 11.15 | 0.36 (**0.45**) °C | 0.49 (0.61) °C | 0.5 °C | As above |

- A descriptive endpoint stays in its family with p = 1; the family is never shrunk.
- **Alternative windows counted 2026-12-07 and rejected:**
  - test-role × 2012 to 2023-09: 481 stations, 26 groups, Kish G_eff 8.54;
  - test-role × all years: 583 stations, 28 groups, Kish G_eff 9.50.
  - Both are *less* balanced than the primary cell, so the cell stays as in v1.1.

---

## 4. Development cell LORO-dev (US, train-role only; transfer-relevant)

**Folds:** the six frozen track-R macro-regions.
- `hydromet_track_r_folds.json`: file sha256 `341dc143…5627`; canonical body sha256 `142341a9…a6c8`, as checked by `tracks.load_folds`.
- A pool location outside the FINAL split takes the region that holds its HUC2.

**Fold k:**
- **Fit** on pool locations outside region k × the train block (WY2008–2021).
- **Early stopping** on 15 % of the fold's training basin groups (seed 0), never on region k.
- **Score** FINAL **train-role** sonde sites inside region k × the train block.
- **Never used:** val-role or test-role sites; any validation or test block; track-N validation or test stations; reserved sites; `raw/uk_ea`.

**Metadata counts of scored sites** (train-role, within 1 km of a reach; [sites, basin groups]):

| Region | R1 | R2 | R3 | R4 | R5 | R6 | **Total** |
|---|---|---|---|---|---|---|---|
| Sites, groups | 289, 8 | 313, 15 | 78, 10 | 326, 10 | 162, 7 | 457, 9 | **1,625, 59** |

**Metric J_T:** the mean, over `temp_c_mean` and `temp_c_7dadm`, of MSE / Var(observation) on the pooled cells of the six folds.
- A cell counts only where the observation is approved and *every compared model* is finite.
- A site enters an endpoint only with at least 60 such days.
- J_DO is defined the same way and is reported; it gates only C3.

**Parity (A4).** Same rows, same inputs, same target constructions and the same fold assignment for every model. Per-fold diffs are logged: row counts, sites and cells by model.

**Status of numbers from this cell.** It is a **development cell**. No number from it estimates generalisation, and none is quoted as a result.

---

## 5. Arms

### 5.1 C1 δ-A2S-T (GO; its LORO-dev gate first)

**What a tuned GBM cannot use (A4).**
- **Prior physical structure:** water relaxes towards air temperature with flow-modulated thermal inertia, and responses are bounded.
- **Parsimony in the weather inputs:** air temperature (configuration B adds a forcing-only Q̂) is the forcing variable that agrees best between gridMET and ERA5-Land.

**Falsifiable claim:**
1. On LORO-dev, C1 is at least as good as the best reference.
2. On T-E zero-shot, it beats every comparator of §6, because its error grows less under geographic and forcing-product shift.

**Ablations that switch the novelty off:**
- the **free head**: the same encoder, inputs, diel head, DO head, loss and data, with the integrator replaced by a GRU (hidden 32);
- **G1c-Ta**, a comparator: a GBM restricted to the same air-temperature information, which isolates the parsimony.

C1 earns novelty credit only if it beats both. Beating Pc on top of that shows that parameter learning adds to kNN regionalisation of the same core.

**Novelty status:** no differentiable parameter learning for air2stream was found [helper sweep, 2026-12-07; one search errored]. A dated `docs/novelty_checks/` file is written before any novelty wording. Closest prior art: δSNTEMP (Rahmani et al. 2023) and DPINN (EGU26-13760).

**Architecture** (machine-read: `round3_config.json` `arms.C1`):
- **Core A:** the frozen M6 implementation `sentinel.models.hydromet.physics.air2stream_simulate`, torch path, imported read-only. It has 5 parameters (a1, a2, a3, a5, a6) within `A2S_BOUNDS`: a1 (−3, 3), a2 (0, 1), a3 (0, 1), a5 (0, 3), a6 (0, 1).
- **Core B:** `sentinel.hydromet_sota.physics.air2stream_q_simulate`, which adds a4 in (0, 2) with θ = Q̂ / mean(Q̂).
  - Q̂ is `QStack(stop_on="fit_holdout")`, refitted inside each fold.
  - The parameters are **not transcribed**: both cores and their bounds are the code M6 already uses for P.
- **Air temperature:** `tmean_c`, the channel the frozen `air2stream_regional` integrates.
- **Parameter network:** the 40 schema statics → MLP [40 → 64 → 32] → sigmoid onto the bounds.
  - GELU activation, LayerNorm.
  - Attribute noise σ = 0.3 during training.
  - log1p on heavy-tailed attributes.
  - Standardised on the fold's training pool.
- **Diel head and grab operator** (round-2 diel operator in a minimal form):
  - daily maximum = T_w + A_t;
  - 7-DADMax = the strict trailing 7-day mean of the daily maximum;
  - a grab value at local solar hour h = T_w + A_t·cos(2π(h − φ)/24), with φ ∈ [12, 18] h.
- **DO head:** DO_sat(T̂_w, `elev_m`) × a monthly DO/DO_sat ratio fitted on the fold's training DO rows (`WeightedDOSatRatio` over C1's temperature).
- **Loss:** MSE in standardised units over sonde daily mean, maximum and 7-DADMax, plus grab rows.
  - The grab term carries a fixed total weight of 0.5 of the sonde term.
  - Each station's weight is min(1, 365 / n_obs).
- **Windows:** 730 days, of which 365 are spin-up.
- **Optimiser:** Adam (lr 1e-3, batch 256, 200 steps per epoch, at most 60 epochs, patience 6, min_delta 1e-4). The reported epoch is the saved best state.
- **Seeds:** 0, 1, 2.

**Data:** the US common pool of `round3_config.json` `pool_us`.
- FINAL train-role sonde sites, lever USGS fit sites, and the Tier-1 WQP fit stations of the arch-v2 pinned pool.
- All within 1 km of a reach; train block only; hygiene rules 1–5.
- Grab duplicates dropped; mixed-sensor DO sites dropped.
- **Nothing new is downloaded.**
- Tier-2 grab stations and the Oliver loggers are **not** in round 3.

**Gates.** Each has a `stop_rule.json` written before its first fit, whose mtime the lead checks.
- **K1, smoke** (≤ 50 train-role sites):
  - finite gradients through 730 steps;
  - ≤ 0.3 s per step at batch 256.
  - Otherwise one fix is allowed, then the arm is dropped.
- **K2, LORO-dev gate (seed 0; strict, no leniency).** Selection between A and B goes to the lower pooled J_T; a tie goes to A. The selected configuration must have pooled J_T ≤ that of **every** one of:
  - G1c, G2c, G1c-Ta, Pc, Pc-Q;
  - the better form of R-TDc;
  - the free head.

  **Otherwise C1 STOPS**: it is reported, no England number is spent on it, and C3 does not start.
- **K3, England zero-shot go/no-go:**
  - `ea_split.gate_g_d1b`; direction only; G_eff 6.53 / 6.18; "below the power minimum; direction only"; it can only block.
  - The claim model's balanced point estimate must be at least every comparator's, on both `temp_c_mean` and `temp_c_7dadm` KGE.
  - Otherwise there is no freeze, and **the England block stays unseen**.
- **K4, cost:** a stage that exceeds twice its declared budget stops and is reported.

**Cap:** 3 neural configurations (A, B and the free head).

### 5.2 C2 TW-Stack, with its matched control (GO)

**What it is:**
- For each endpoint, a non-negative convex stack, summing to 1, of {C1 (selected), the better form of R-TDc, G1c, G2c, G1c-Ta, Pc}.
- The weights are fitted on LORO-dev held-out predictions and **cross-fitted over folds**: fitted on 5 regions, evaluated on the sixth.
- They are then applied to the members fitted on the full US pool.

**X8 matched control (mandatory):** the identical procedure over the same members without C1.

**Gate K2-C2:** C2's cross-fitted LORO-dev J_T must be ≤ 0.98 × its control's.

**Claim-model eligibility:** only if C1 passed K2. Without that, the δ member's contribution is untested.

**Cap:** 1 configuration plus its control.

### 5.3 C3 δ-Sag-DO: DEFERRED

C3 starts only if C1 passes K2, and then under its own stamped entry (lead ruling). Until then:
- no HydroWASTE download;
- no routing build;
- no C3 code.

---

## 6. Comparators and parity (A4, A5, A6)

**Published (A5: re-run on our split from code we have opened):**
- **R-TDc:** the round-2 R-TD recipe (`configs/hydromet_sota/v2/rtd.yaml`, `45509a4c…`) for the top-down-LSTM class (Rahmani et al. 2021; Willard et al. 2024), re-run in this schema in both label forms: with grab, and the published no-grab form.
- **R-DOT,** for the DO endpoints: Tan, Yi, Ma & Shan 2026, *Water* 18:2757, doi:10.3390/w18212757. A Transformer on ERA5-Land, HydroATLAS, land cover and population inputs, i.e. our input family.
  - Paper opened 2026-12-07. Its repository (`github.com/standardR/Global-Daily-River-Dissolved-Oxygen-Reconstruction`) **is opened before its fit**.
  - It is re-run on our pool and inputs. Its released weights are never used for England.
  - If it cannot be re-run within 3 GPU-h, the **DO endpoints of the round-3 families become descriptive**.

**Simple (a tuned GBM on the same data):**
- **G1c:** the round-2 G1 recipe (`gso_mt/gbm_ref.py`, `configs/hydromet_sota/v2/gbm.yaml`) in this schema, grab form. Its round-2 grid is re-selected per target on pooled LORO-dev at seed 0.
- **G2c:** G1c plus Te-prior features, DO saturation and stacked predictions.
- **G1c-Ta:** the parsimony control (§5.1).
- **Pc / Pc-Q:** regional air2stream with its DO ratio (frozen code), donors over the schema statics; Pc-Q is the flow-scaled pair with the fold's clean-stop Q̂.

**Matched ensemble:** C2's X8 control, whenever C2 is credited.

**Parity, mechanical (A4):**
- **Rows:** every model is offered every pool row. A GBM's `max_rows_per_site` is a *tuned* value from {1000, 3000, all}, chosen by the same LORO-dev rule as C1's A/B choice. It is never a fixed cap set against a candidate trained on all rows (the M5-X lesson).
- **Also identical:** inputs, target constructions, seeds (0–2) and the fold and early-stopping groups.
- Per-fold diffs are logged.

---

## 7. Families, claim model and label rule

**Zero-shot family:**
- 6 endpoints: `temp_c_mean`, `temp_c_7dadm`, `do_mgl_mean`, `do_mgl_min`, and the two heatwave RMSE endpoints. Holm-6.
- **Claim model:**
  - C1, the selected configuration, if it passed K2. Its temperature and heatwave outputs come from C1, and its DO outputs from its DO head.
  - C2 replaces C1 only if C2 passed K2-C2 *and* has the lower cross-fitted LORO-dev J_T.
- **If C1 fails K2,** there is no round-3 claim model, and T-E stays unseen for a later round.

**An endpoint is won only if all of these hold:**
1. Holm rejects.
2. The balanced Δ is > 0, with a CI excluding 0, against **every** comparator of §6.
3. The every-seed rule holds.
4. The natural Δ has the same sign.
5. The minimum-groups floors hold on the realised cell.
6. The endpoint's MDE is at or below its committed effect (§3.4).
7. The decision is sign-enforced.

The label is scoped, for example "SOTA on England zero-shot daily water temperature (mean)". It is never generalised. Every arm and endpoint is reported, wins and losses.

**Fine-tuned family:** runs only on the lead's written go after K3.
- Comparators are fine-tuned by the stamped rule.
- For the GBM, the comparator set includes both continued boosting and pooled US+EA training.

**Single look:**
- A lead-written FREEZE file carrying the hardening of `sota_campaign.md` rule 7, including a full import-closure code hash.
- One look, `M6EA/test`.
- The test values are downloaded only inside the claimed look.

---

## 8. Configuration caps and counting

| Item | Cap |
|---|---|
| C1 | 3 neural configurations |
| C2 | 1, plus its control |
| C3 | 0 (deferred) |
| References | Fixed recipes. Only the GBM grid re-selection is counted, separately, as in round 2 |

- Every configuration is logged in `configs_tried.jsonl`.
- Smoke runs are uncounted and never registered.

---

## 9. Compute, provenance and order of work

**Rules:**
- **A8:** home GPU 8, through `sentinel.core.gpu` with `--min-free-mb 10000`; any idle card may be borrowed for under 2 h. At most 2 h per job, without exception. At most 6 threads per job and 4 concurrent CPU jobs.
- **A7:** every run inside `TrainingRun`; every registry row from a script file.

**Budgets** (twice a budget is the stop, rule K4):

| Item | GPU-h | CPU-h |
|---|---|---|
| C1 and its ablation | ≈ 6 | ≈ 4 |
| R-TDc | ≈ 5.4 | — |
| R-DOT | ≈ 1.5 | — |
| Pc | ≈ 1 | ≈ 2 |
| GBMs (LORO-dev selection and full fits) | — | ≈ 45 |
| Builds and scoring | — | ≈ 6 |
| C2 | — | ≈ 2 |

**Order:**
1. The lead stamps this amendment.
2. Split writer → M1 draw → England QC and forcing `combine` (counts only).
3. US common-pool build and its pins, in a stamped entry.
4. Round-3 code and tests; K1 smoke; a code-pin record.
5. LORO-dev references and C1, with the stop rule first → K2.
6. Full fits, C2, then K3.
7. Freeze → look.

---

## 10. Not released, or not done, by this amendment

- **No England reading or number** before the split file and M1's draw.
- **Not here:**
  - C3;
  - the DO stage and G-DO (stays closed);
  - Tier 2 and Oliver;
  - any claim on T-B or N2 for round-3 arms (the joint 2027 look is unchanged).
- **The EA Water Quality Archive** (M5's `raw/uk_ea/wq`, which holds EA temperature and DO through 2026) enters no M6 path. Round-3 loaders refuse it.
- **Discharge input:** step 1 is finished under its own stamp. Its bar-facing J_sonde is produced by the code and rows that produced G1's figure (stop rule "computed_by", ruling 2 of 2026-11-14), not by the round-3 arms.
  - The tool for the lead is `scripts/eval/sota_hydromet_dq_jsonde.py`. It follows the same guarded path as `sota_hydromet_v2_inner.py table --rescore`, and `--score` is refused without `--i-am-the-lead`.
  - Its `--reproduce` mode was run on 2026-12-07 and re-derived the registered G1 `g1.sel_s0` (0.108000, `bb41e4263398`) and P `p.fixed_s0` (0.145442, `bf99badf22c4`) to within 1e-4. No new number was produced.

---

## 11. Pinned files (sha256, at writing)

**This round's own files:**

| File | sha256 |
|---|---|
| `configs/hydromet_sota/r3/round3_config.json` | `f045cc5e9d7877eec85564abdeab8eaf2180630a0f97e3fa6898bd55d8acaf79` |
| `sentinel/hydromet_sota/ea_split.py` (with the `<=` fix) | `842f07a43b27d49e75049442c52b10ccd09cb80d8be042153f845879e7d91fcc` |
| `tests/test_hydromet_r3_ea_boundary.py` | `8d43da90b2c39eb57fe69ee5bdab27a4f6122ede480f62f1e4605063d251704a` |
| `scripts/eval/hydromet_r3_b2_identity.py` | `e4471abce3480784267d69ffc311dce498eebe918af7ea1ac5fa1281366cddef` |
| `scripts/eval/hydromet_r3_trackr_cv.py` | `e0e854d748037cad580fb97c60bc636071eb317e1a0a2a2e78a2de92c755dd4b` |
| `scripts/eval/sota_hydromet_dq_own_metric.py` | `ea4f89f6ee7da9696016f7f4b94064a512193f661f47632e3e16a65ab0ff8517` |
| `scripts/eval/sota_hydromet_dq_jsonde.py` (the lead's scorer) | `96210e48cda88cd9f59a1c706179ce7bda188d790dc230a4908eeb572780a28a` |
| `docs/preregistration/hydromet_sota_residual_diagnostic_retraction_20261207.md` | `5a0284b9748c6ce81ea73d8e16ec401743410e602324e9c4208a98f6ea000f1b` |
| `docs/plans/round3/LEAD_RULINGS_ROUND3_20261207.md` (at reading; still being appended for M2 and M7) | `d27480bd9ca6631da200f2227b362c9f95c590e92a8344e53e9328739e9bd928` |

**Protocols, splits and records relied on:**

| File | sha256 |
|---|---|
| `hydromet_ea_protocol.md` **v1.1** (git `3b195e0`) | `317ca4e0dbf45f1b50be5379445a8fb88846b8c8d9d6c6a6fda6800d113eef51` |
| `hydromet_ea_lead_rulings_01.md` | `279af8b20e40670dd6a485522ef224797e4361e91c93dc75b65579160989e957` |
| `docs/plans/ea_england_allocation.md` | `82d4df28ef177062994018c3aad558b04e10bd20b3105cbc32ef5e11c6bebdf1` |
| `hydromet_arch_v2_amendment.md` | `a65e6eb578f5bebe001dada100cd8ea49f2383b80987cd3927014f759696e656` |
| `hydromet_arch_v2_lead_rulings.md` | `b144974a96c2140c933ccbe1e8d3247d9a1ffa0ad6663ee958237e33eb4179b0` |
| `configs/hydromet_sota/v2/pins.json` (the Tier-1 pool and role tables) | `84958df5acf2e468a8ec926a5f59d779901f50a72375188b63723c71bff1c5d9` |
| `hydromet_arch_v2_code_pins.json` (pinned modules imported read-only) | `574307a10dd417c03997890bf4022f6ac346be01de6e2a906acbfc1e350c0182` |
| `hydromet_sota_lever_pins.json` | `7616cae2f7faffb986352f14e6c7d4dbfa8b7c137505103da267fbcb12782ad2` |
| `sonde_split.json` (FINAL split) | `fd4bb14fe7304d05310e286e9aced22675fd6d07aa4dcac6415ed039a1e06a80` |
| `hydromet_track_r_folds.json` (file; body `142341a9…a6c8`) | `341dc1435c43c465586bbf5062e6fd922753f0e5dc8d2d8ca8c4dea546ab5627` |
| `hydromet_protocol.md` (frozen v1) | `55ab718280401f5445a737419e224b3449d9e05ecfe9a98795558c10d4344401` |
| `FREEZE_hydromet.json` | `dd8b4376a91ad53e133c99f92adb8fab005b33f9ebdc29c3d085c8efbfd4da50` |
| `configs/hydromet_sota/v2/schema_variant.yaml` | `7bb6c1e360d39be54791ccfbfc7f110e4d0046f8ed4138bde3882091b9f033eb` |
| `configs/hydromet_sota/v2/rtd.yaml` | `45509a4c37151ba833e516e2d0fc82f806f083a2776a9e084ff206c05db0e319` |
| `configs/hydromet_sota/v2/gbm.yaml` | `60341265bfa78dfdcf56a5e3f38146802938db61bcba59d35935d4c5ad87b70d` |
| `configs/hydromet_sota/v2/physics.yaml` | `eac70be8a630a69e30231e8895c5dd737bfcce0c49e8eb9eabd357e298169f0e` |
| `configs/hydromet_sota/v2/stack.yaml` | `7f5542f2b3e7dc32094d7d7e144fa5bea28c68d3ad899fd702ace253ae164612` |

**Code imported read-only:**

| File | sha256 |
|---|---|
| `sentinel/hydromet_sota/gbm.py` (B-2, `be352230`) | `be352230cebfc2546a47a7fbaa9aae3999020ac7ba29d64cfa3ec23dc2258b9d` |
| `sentinel/hydromet_sota/data.py` | `75ffc6ea47ffbb5f2bd0fd845e8d6887e2b732302490b84783f4da6c609b742d` |
| `sentinel/hydromet_sota/runner.py` | `751d2c71c4e2153db4a1202b9422e542ceceeb6089acdaa1478e38dd7b1015b8` |
| `sentinel/hydromet_sota/__init__.py` | `04b4b42c6b1024341bd78a9c546e6d46857d169fa96172a8cc11cfbe3ac4ed56` |
| `sentinel/hydromet_sota/ea_data.py` | `06fadf17082ba548cba79cb5064384ea072891e8fac825b3a611f856b91147a4` |
| `sentinel/hydromet_sota/physics.py` | `6818be34fa791a951e83fdb30f3efa1cb0707974139478d331b414e5406fccd8` |
| `sentinel/models/hydromet/physics.py` (frozen) | `6eab5a085fa7a9bedbf0b596df9398c80153ce9d8eac4cd2d9cbc741b4892333` |
| `sentinel/hydromet_sota/gso_mt/grab.py` | `4dee6815609dc4d1da5ddf03d7515568700d866cbcfaaddfb5df1d5535e3e958` |
| `sentinel/hydromet_sota/gso_mt/data.py` | `12a04ff5ee3448d9fd5ebbda6f745a3c7df8cbe5fd831802f49a8004a67dfb5b` |
| `sentinel/hydromet_sota/gso_mt/criterion.py` | `f5e3d1fd6124c739fb63e8be6233dc4e35e370e7390f2cace5dfc52995c15a74` |
| `scripts/data/sota_hydromet_ea_build.py` | `97ffc1f693b30d208a8ffb7f334cce2ae320a14dc7d5c8c2d31bdb721830a195` |
| `scripts/data/sota_hydromet_ea_forcing.py` | `7416b4f1282aac084f2a207dac842f59ba14641ae8a010c5942648dfda7bcd5a` |
| `scripts/train/sota_hydromet_discharge_input.py` | `5db11c9ef99f28c5659f01f1806331bd4dd6634871da4fcb63e5f9f1fc1377d5` |

**Data** (`$DATA` = `~/STOCKHOLM/sentinel_data`):

| File | sha256 |
|---|---|
| `processed/forcings_daily/forcings_daily.parquet` (US gridMET) | `cfbb6437bd1446609fb1daeb51a78c611bd4ce496c2083573ce94839d33cbe30` |
| `processed/hydromet_sota/riveratlas_us_sites.parquet` | `bdfb51a6d241f64f95862931c39e80aa3e7850696b9a4f0e33860d3140ab6021` |
| `processed/ea_wq_sonde/riveratlas_gb.parquet` | `0e3a5804fbeaf16fb692434a92d66fd9741159aa7adccf77c4a6714b5b8ecf12` |
| `processed/ea_wq_sonde/stations.parquet` | `74a94bb16d232d1e4a98251dc3ae173e5bcff3e36e09e9aa2563216553476c05` |
| `processed/ea_wq_sonde/measures.parquet` | `1624efa084a47b6f132623fe5eaac5cdec0e0f12367d3689c3c2162675f9d498` |
| `processed/ea_wq_sonde/stations_geo.parquet` | `5456b0b0beb87977cfc5892ffe4f2c7f755db51d85573dae0ad95fbb4507fea2` |
| `processed/ea_wq_sonde/stations_strata.parquet` | `f0a96f72f4574637b5e6c714678f875cffb6ae735aa34ae92840a0919d6b2801` |
| `processed/ea_wq_sonde/forcing_requests.parquet` | `603b8a19d14f30f3378864ade4d84576dc5a24294764bea8ff38b0c30f5e84c3` |
| `raw/ea_uwwtd/UWWTR_Art15_24thOct2024.ods` | `ba928ea7d21bdaf7092a30a3e5895a442ad880cee8476c0b8f07c6384a35e54f` |

The HydroRIVERS, HydroBASINS and catalogue inputs are pinned inside the split core (`inputs_sha256`).

**Pinned in later stamped entries, before the first non-smoke fit:**
- the combined ERA5-Land table;
- the England daily tables and their content pins;
- the US common-pool tables;
- every round-3 code file (a code-pin record).

---

## 12. Deviations log

Append-only. Each append gets its own lead stamp row.

| Date | Change | Reason |
|---|---|---|
| — | — | — |
