# SENTINEL-Hydro (M6, code key `hydromet`): round-4 amendment (development protocol, screening gates, and the test it earns)

**Status: submitted for the reviewer's confirmation of the re-check fixes and the lead's stamp.** Written 2026-12-14,
20:33–20:34 EST (times from `date` and file mtime), by the M6 workstream agent (AI-assisted).

**What this file is.** The round-4 plan (`docs/plans/round4/M6_round4_plan.md`, revision 1 + the U-1 ruling + the
re-check fixes F-1 to F-6) in amendment form. Its body below is that plan's text, as of this writing. Where this file
and the plan differ, **this file governs once stamped**; the plan is not edited after the stamp.

**Basis:**
- review `reviews/hydromet_round4_plan_review_20261215.md` (PASS WITH FIXES);
- lead ruling 01 `hydromet_round4_lead_ruling_01_20261215.md` (row `f6183235f81a`);
- the lead's U-1 ruling (by message, 2026-12-14);
- re-check `reviews/hydromet_round4_plan_recheck_20261215.md` (PASS WITH FIXES).

**Fixed numbers, written before any S4 number:**

| Quantity | Value | Source |
|---|---|---|
| m | **0.02** | max(0.02, δ_G1c / J_T(G1c, K2)) with δ_G1c = 2.8e-17 (S2 rows `5702be851bf9` and `f132a1ed55c7`) |
| Ensemble bar (seed 0) | min(X-STACK 0.10199 `09cfbfa34ba5`, X-EW 0.10096 `5f526a3f68f5`) = **0.10096147** | S2 record sha256 `46a498ac…eed3`; diag record `1884350b…031a` |
| G-S (i) | **J_T^nest ≤ 0.09894224** | (1 − 0.02) × 0.10096147 |
| R-SDc gradient steps | **986,400** per fold and seed, at batch 48 | §4 (f): 100 × ⌈216 × 2,192 / 48⌉ |
| L-4 tolerance | max \|Δ\| ≤ 1e-4 °C | §3 |
| Seed-0 G-family refit tolerance (U-1) | max \|Δ\| ≤ 1e-3 °C against the K2 predictions | §5 Stage K |
| U-1 cell | 564 sites / 42 groups, scored only with a fold (547) | lock `2f834fa9…616d`, row `f2195f5a0fc6` |

**Machine-checked on release.**
- S4 runs only under a lead registry row with `extra.written_by = "lead"` and `extra.releases` containing
  `"M6R4/S4"` (`scripts/train/hydromet_r4_pigbm.py`, `stamped()`).
- The G-S script (`scripts/eval/hydromet_r4_gate_s.py`) refuses unless `--m` equals the margin recomputed from the S2
  rows.

---

**Written** 2026-12-14, 19:59 EST onward; **revision 1** written 2026-12-14 evening EST, after the review `reviews/hydromet_round4_plan_review_20261215.md` and lead ruling 01 (`hydromet_round4_lead_ruling_01_20261215.md`, row `f6183235f81a`). By the M6 workstream agent (AI-assisted). **(Plan status line, superseded by this amendment's header.)** Nothing in
this file is binding until the lead has had it reviewed independently and has stamped it. It releases no
confirmatory use: no England (T-E) label is read, loaded, counted or scored under it, and no number below is a
result. It is development evidence only.

**Authority and rules followed:**
- `docs/preregistration/hydromet_round3_lead_ruling_k2_stop_20261214.md` (K2 STOP; T-E stays unseen);
- deviations entry 10 (`hydromet_round3_deviations_10.md`), D61 round-4 lessons;
- `docs/plans/sota_campaign.md` (0444): rule 4 (more data first, parity), rule 5 (diagnose before capacity), rule 6
  (caps), rule 7 (single-look hardening);
- `LEAD_RULINGS_ROUND3_20261207*.md`, P3-1 (pre-review code pins; nothing final before review and stamp);
- `LEAD_RULING_NO_TABPFN_20261208_rev1.md` (no TabPFN in any role).

---

## 0. Where round 3 left M6

K2 (rows `M6R3/k2`, record sha256 `b624debd…`, decision row `f1087c2a53ed` = 0) ranked pooled LORO-dev J_T as
follows. J_T is the mean over `temp_c_mean` and `temp_c_7dadm` of MSE / Var(obs), on the cells every model predicts.

| Model | J_T | Model | J_T |
|---|---|---|---|
| G1c (tuned LightGBM) | 0.1032 | Pc (donor air2stream) | 0.1139 |
| G1c-Ta | 0.1056 | **C1-B (δ-A2S, the candidate)** | **0.1193** |
| G2c | 0.1080 | R-TDc, published form | 0.1239 |
| Pc-Q | 0.1131 | Free head B | 0.1377 |

There is no round-3 claim model. England T-E stays unseen.

---

## 1. Diagnosis (step 1): round-3 LORO-dev rows only

**How it was made.**
- Script: `scripts/eval/hydromet_r4_diag_k2.py`. Functions: `sentinel/hydromet_sota/r4/diag.py`, with 4 tests in
  `tests/test_hydromet_r4_diag.py`.
- It ran under round-4 code-pin entry **v1** (`docs/preregistration/hydromet_round4_code_pins_v1.json`, sha256
  `752af209…12ca`, row **`9d7a1c5334f5`**, `pre_review = true`).
- Inputs: exactly the 54 seed-0 `pred_scored.npz` files of the K2 input manifest (each file's sha256 checked), plus
  the round-3 pool labels (US, train-role sonde sites, train block).
- No fit and no new split. **It reproduces all nine K2 J_T values to 1e-9.**
- Record: `$RUNS/hydromet/round4/diag/diag_k2.json`, sha256 `1884350b60c5dbdb6e5ba9936c5c76bfa2d7164505fdaa3723c72c908fc0031a`.
  89 rows `M6R4/diag_k2`, all `pre_review = true`.
- Every figure below is printed by that run.
- **Caveats:**
  - these are seed-0 rows;
  - G1c's per-target configuration was **selected among 9 candidates on these same cells**, so its number is
    optimistic;
  - every reading here is post hoc and is a hypothesis, not a finding.

### 1.1 What the error is made of: an exact three-way split of each model's MSE

e = prediction − observation, on the K2 cells. The three parts are:
- **site offset**: each site's mean error;
- **seasonal**: each site's calendar-month mean error, after the offset;
- **anomaly**: the day-to-day remainder.

They are orthogonal and sum exactly to the MSE (tested).

| Model | `temp_c_mean` RMSE °C (site / season / anomaly) | SSE shares | `temp_c_7dadm` RMSE °C | SSE shares |
|---|---|---|---|---|
| G1c | 2.503 (1.636 / 1.463 / 1.204) | 0.43 / 0.34 / 0.23 | 2.734 (1.854 / 1.623 / 1.185) | 0.46 / 0.35 / 0.19 |
| Pc | 2.647 (1.741 / 1.545 / 1.261) | 0.43 / 0.34 / 0.23 | 2.856 (2.028 / 1.609 / 1.207) | 0.50 / 0.32 / 0.18 |
| Pc-Q | 2.639 (1.730 / 1.545 / 1.258) | 0.43 / 0.34 / 0.23 | 2.845 (2.019 / 1.610 / 1.195) | 0.50 / 0.32 / 0.18 |
| C1-B | 2.729 (1.780 / 1.606 / 1.305) | 0.43 / 0.35 / 0.23 | 2.904 (2.021 / 1.692 / 1.219) | 0.48 / 0.34 / 0.18 |

Registry rows for `temp_c_mean`:

| Model | Site | Season | Anomaly |
|---|---|---|---|
| G1c | `12bea5f43266` | `e0e59f0fec29` | `9ee3adce4aff` |
| Pc | `2a9eaf8bcc11` | `288e76fb9cd0` | `9bf2331c8d54` |
| C1-B | `60bdc73063af` | `6e2b67807544` | `d0bdc37941b4` |

**Reading:**
- **77–82 % of every model's squared error is site-level:** the site's mean (43–50 %) plus its seasonal cycle
  (32–35 %).
- Only 18–23 % is day-to-day.
- G1c is better than physics on **all three** parts. Its largest advantage is the site offset (1.636 against 1.741 °C).

### 1.2 Day-to-day errors are shared and persistent

- **Shared.** The correlation of the anomaly residual between families is high:
  - G1c with Pc: 0.87 (`temp_c_mean`) and 0.91 (7-DADMax);
  - G1c with C1-B: 0.84 and 0.90;
  - Pc with C1-B: 0.87 and 0.90.
- **Persistent.** Its lag-1 autocorrelation is 0.835–0.858 for the daily mean and about 0.97 for 7-DADMax, in every
  family.

**Reading.** The day-to-day error is common to trees, physics and networks alike. It looks limited by the inputs: the
site-cell forcing, with no in-situ data and no upstream state. It does not look limited by the model class.

**Consequence (campaign rule 5).** More sequence capacity is unlikely to pay. The lever has to be site-level
information.

### 1.3 Where the GBM wins and where the donors win

Per-fold RMSE of `temp_c_mean`, °C (site / season / anomaly):

| Fold | G1c | Pc | C1-B |
|---|---|---|---|
| R1_northeast | 2.11 (1.01/1.41/1.20) | 2.25 (1.05/1.49/1.32) | 2.32 (1.20/1.52/1.28) |
| R2_southeast | 1.99 (1.16/1.17/1.12) | 2.27 (1.56/1.19/1.14) | 2.32 (1.52/1.23/1.25) |
| R3_midwest_greatlakes | 1.68 (0.79/1.02/1.07) | 1.68 (**0.63**/1.05/1.15) | 2.21 (1.19/1.25/1.38) |
| R4_plains_texas | 2.94 (2.24/1.42/1.28) | 3.17 (2.38/1.52/1.43) | 3.19 (2.45/1.53/1.34) |
| R5_southwest_basin | 2.40 (1.35/1.55/1.25) | 2.70 (1.71/1.57/1.37) | 2.59 (1.36/1.74/1.35) |
| R6_pacific | 2.80 (1.85/1.71/1.23) | 2.82 (**1.76**/1.84/**1.20**) | 2.95 (1.83/1.91/1.30) |

- **Where the donors win (R3, R6), they win on the site offset.** Donor-calibrated air2stream parameters carry the
  site's thermal level better than the GBM's map from statics.
  - The same holds for 7-DADMax site offset: R3 0.60 against 0.99 °C; R6 2.00 against 2.06 °C.
- **The GBM wins R2, R4 and R5 on the site offset as well.** R2: 1.16 against 1.56 °C.
- **Per-site win share,** G1c better than Pc on `temp_c_mean`:
  - all 64 %;
  - R1 67 %, R2 71 %, R3 54 %, R4 72 %, R5 63 %, R6 54 %.
- **By catchment-attribute terciles** (median site MSE / Var), G1c is better in every tercile. Its edge is smallest:
  - in the most snow-dominated third (`snw_pc_uyr` > 23 %; G1c wins 57 % of sites);
  - at deep groundwater tables (60 %).

  Regulated sites (top third of `dor_pc_pva`) are the worst for every family.

### 1.4 Seasons and heat

| | DJF | MAM | JJA | SON |
|---|---|---|---|---|
| **`temp_c_mean` RMSE / bias, °C** | | | | |
| G1c | 2.06/+0.37 | 2.32/+0.33 | 3.07/+0.13 | 2.36/+0.16 |
| Pc | 2.07/−0.19 | 2.44/−0.03 | 3.28/+0.07 | 2.53/−0.17 |
| C1-B | 2.08/−0.38 | 2.52/−0.08 | 3.42/+0.25 | 2.59/−0.31 |

- **Summer (JJA) carries 41 % of G1c's SSE.**
- **Every family is cold on each site's hottest 10 % of days.** RMSE / bias:
  - G1c 2.93/−0.86 °C;
  - Pc 3.19/−1.06 °C;
  - C1-B 3.29/−0.78 °C.

  This is the heat-wave under-prediction already seen in round 2.
- **The GBM is warm-biased in winter and spring, and the physics models are cold-biased.** The biases have opposite
  signs, which is the basis of the complementarity in §1.5.

### 1.5 Complementarity, with no fitted weight

Equal-weight averages of existing predictions, J_T on the K2 cells:

| Average | J_T | Row |
|---|---|---|
| G1c + Pc-Q | **0.1010** | `5f526a3f68f5` |
| G1c + Pc | 0.1015 | `9f2072e44797` |
| G1c + Pc + C1-B | 0.1018 | `f43712c88346` |
| G1c + C1-B | 0.1030 | `eace17be2da2` |
| G1c + G2c | 0.1031 | `ffdde2ed5c74` |
| G1c alone (K2) | 0.1032 | — |

- **A plain average of the tuned GBM and the donor physics already beats G1c by 2.1 %.** Any round-4 hybrid must beat
  **that**, not only G1c. Otherwise it is only an ensemble of its ingredients (§4, the stack control).
- Adding C1-B to the average adds nothing.

### 1.6 Lead times

LORO-dev is a **simulation** task: daily water temperature from that day's and past forcings, with no in-situ input
and no forecast horizon. Round 3 has **no lead-time axis**, so there is nothing to break down by lead time.

The closest analogue is the persistence of the residual (§1.2), which is near 1 for 7-DADMax. Forecasting with data
assimilation (Zwart et al. 2023) is a different task with in-situ inputs. It is out of scope.

### 1.7 Position against published numbers

Not comparable, so for orientation only. Median per-site RMSE and NSE on the K2 cells:
- `temp_c_mean`: G1c 1.89 °C / 0.907; Pc 2.08 / 0.880; C1-B 2.08 / 0.884; R-TDc published form 2.07 / 0.886.

The published spatial-holdout figures in §2 (median RMSE 1.13–1.43 °C, NSE about 0.95) come from **random or
cluster-stratified** basin holdouts, often with observed streamflow. Leave-one-HUC2-region-out is harder: Siddik et
al. report a median MAE of 1.78 °C in their central-US HUC2s against 1.1 °C overall. A claim can therefore rest only
on **re-running** published methods on our split, never on quoting their numbers.

### 1.8 What the diagnosis implies (hypotheses for round 4)

- **H1, information over capacity.** The error is about 80 % site-level, and the day-to-day part is shared across
  families. A round-4 model gains only if it brings **better site-level thermal information** than a GBM can learn
  from 40 statics. More dynamic capacity will not.
- **H2, donors carry site information a GBM lacks.** Donor-calibrated air2stream wins the site offset in R3 and R6,
  and its biases are opposite in sign to the GBM's (§1.4). A model that lets a GBM **use** the out-of-region donor
  simulation should beat both, and should also beat their average (0.1010).
- **H3, more sites.** The site offset is learned across sites, so more and more diverse training sites should help
  every model (rule 4). This raises the bar for every model equally, so it is a data lever under parity, not a
  candidate.

---

## 2. Published state of the art (step 2)

**Tags:**
- **[F]**: opened and read by me today (2026-12-14), through PDF text or the article page;
- **[H]**: opened today by the M6 literature helper, not re-opened by me. **[H] supports nothing on its own.**

**No published study was found that evaluates leave-one-region-out (HUC2) daily stream temperature, nor a daily
spatial-holdout comparison of tuned GBMs against LSTMs** ([H] sweep; consistent with my own reading).

| # | Work | Setting | Headline (as read) | Tag |
|---|---|---|---|---|
| 1 | **Siddik, Turner, Gomez-Velez, Tanim, Kao (2026)**, "Advancing stream temperature prediction with a generalizable large-sample framework across CONUS river reaches", *J. Hydrol.* 666:134780, doi:10.1016/j.jhydrol.2025.134780 | LSTM; reanalysis forcing averaged over a "thermal integration length" upstream area; **modelled** streamflow; NHDPlus attributes. 300 basins, 10 cluster-stratified folds of 30, space- and time-distinct test (2017–2019); dam-affected sites removed | "median MAE of 1.1 °C and a median NSE of 0.95"; mKGE 0.90. By HUC2 group: east 0.92, central 1.78, Pacific NW 1.07, southwest 1.28 °C MAE | [F] (full text) |
| 2 | **Rahmani, Shen, Oliver, Lawson, Appling (2021)**, "Deep learning approaches for improving prediction of daily stream temperature in data-scarce, unmonitored, and dammed basins", *Hydrol. Process.* 35(11), doi:10.1002/hyp.14400 | LSTM, 415 GAGES-II basins, Daymet. **Inputs include observed streamflow** ("meteorological forcing data, streamflow rate observations, and basin characteristics"). PUB = 40 randomly selected basins held out | PUB "RMSE of 1.129 °C and R² of 0.983" | [F] (full text) |
| 3 | **Willard, Ciulla, Weierbach, Kumar, Varadharajan (2024)**, arXiv:2410.19865 v1, "Evaluating Deep Learning Approaches for Predictions in Unmonitored Basins with Continental-scale Stream Temperature Models" (submitted to WRR; no journal version found) | Top-down LSTM, 1,362 CONUS sites, Daymet + 274 GAGES-II attributes + streamflow. "Unmonitored" = 580 sites with 1–5 years of data, trained on 782 sites with ≥ 5 years | LSTM_conus median RMSE **1.43 °C** (±0.98); regional 1.98; cluster 2.02; bottom-up MTL 2.00; meteorology-only 1.77 | [F] (arXiv abstract and HTML) |
| 4 | **Feigl, Lebiedzinski, Herrnegger, Schulz (2021)**, "Machine-learning methods for stream water temperature prediction", *HESS* 25:2951–2977 (co-authors as verified by the reviewer), doi:10.5194/hess-25-2951-2021 | 10 catchments (AT/CH/DE), **temporal** holdout (last 20 %), observed runoff as input | Best ML "mean RMSE of 0.55 °C"; air2stream 0.98; linear regression 1.55. XGBoost and FNN each best in 4 of 10 | [F] (article page) |
| 5 | Rahmani, Appling, Feng, Lawson, Shen (2023), *WRR* 59(12), doi:10.1029/2023WR034420 | Differentiable LSTM→SNTEMP, 415 basins, temporal test, observed streamflow | Median NSE 0.970, KGE 0.951 | [H]; in round 3 the USGS record page was [F] |
| 6 | Chang, Schwenk, Solander (2025), *WRR* 61(6), e2024WR039053 | LSTM on ERA5-Land, no streamflow; 142 Alaskan watersheds, random 42-site test | Median NSE 0.948, RMSE 1.0 °C | [H] (OSTI accepted manuscript) |
| 7 | Hani, St-Hilaire, Ouarda (2025), *J. Hydrol. Reg. Stud.* 59:102373 | CEQUEAU parameters regionalised by SVR, 35 rivers, leave-one-out; needs flow measurements | Mean regional RMSE 1.89 °C | [H]; in round 3 the PDF pp. 1–3 were [F] |
| 8 | Toffolon & Piccolroaz (2015), air2stream | The physics core of Pc / Pc-Q (frozen M6 code) | — | M6 code |

**My judgement of the current published SOTA for "spatial out-of-sample daily stream temperature from forcings plus
attributes, no in-situ input":**
- **Siddik et al. 2026 (#1)** is the strongest peer-reviewed method in the closest setting. It is held out in space and
  time and uses modelled, not observed, streamflow.
- Its method class is **a large-sample LSTM with modelled discharge and catchment-averaged forcing**.
- Rahmani 2021 (#2) has the lowest PUB RMSE, but it uses observed streamflow, which our task has no access to.
- Willard 2024 (#3) is the largest test, but it is a preprint.
- In every published setting, LSTMs are the SOTA family. Tree models beat air2stream in the gauged setting (#4).

**What this means for comparators:**
- The published methods must be **re-run on our folds and inputs** (A5). Two of them already are:
  - R-TDc is the top-down LSTM class of #2 and #3;
  - Pc / Pc-Q are the regionalised air2stream of #8.
- **New in round 4: R-SDc**, a re-run of #1's recipe in our schema (§4).
- **Gap stated honestly:** our tuned GBM G1c already beats our re-run of the published LSTM class on LORO-dev (0.1032
  against 0.1239). So the strongest simple baseline, not the published method, is the bar that binds.

---

## 2A. Is there a US development cell no M6 fit, selection or diagnosis has touched? (lead ruling 01; keys and counts only)

No label value was read for this section. Every count below comes from `sonde_split.json` keys, from
`hydromet_track_r_folds.json` keys, from the round-3 pool's `locations.parquet` keys, and from protocol text.

**Candidate U-1: FINAL test-role sites × the train block (WY2008–2021).**
- 564 sites in 42 basin groups. None of those groups is shared with a train-role site.
- By track-R fold:

  | R1 | R2 | R3 | R4 | R5 | R6 | No fold |
  |---|---|---|---|---|---|---|
  | 119 | 132 | 225 | 47 | 19 | 5 | 17 |

**Why M6 has never touched it:**
- The round-3/4 pool contains **0** test-role sites.
- M6 training scripts refuse test-role sites (`hydromet_protocol.md` §"Fitting data").
- Round 2 scored test-role sites only on the **test block** (`M6/test`, spent).
- No M6 selection or diagnosis used this cell.

**Caveats for the lead's ruling:**
- (i) The same sites' test block (WY2024–2025) is spent in `M6/test`. U-1 is a different time block.
- (ii) M1's EW-v2 climatology baseline gives test-role sites "deviations from their own training-block labels"
  (`ew_v2_protocol.md` line 42). So another workstream has fitted on part of this cell, for its own targets.
- (iii) The cell is regionally unbalanced, with R6 at 5 sites and R5 at 19. It fits a pooled J_T check, not
  per-fold claims.

**Lead ruling (2026-12-14, by message, after revision 1): U-1 is RULED IN as a pre-England SCREENING gate, not a
claim cell.** Its caveats (i)–(iii) mean it can only veto, never confirm.
- **Lock, before any S4 number.** The U-1 keys are written once to `docs/preregistration/hydromet_round4_u1_lock.json`
  (0444; `label_values_read: false`) by a pinned script, which registers a row. The file holds site ids, basin groups,
  track-R folds, the train-block dates and the embargo rule. It holds no label value and no per-site count of
  observations.
- **Score it once,** only after K2-R4 passes. Each fold's model predicts its own region's U-1 sites over the train
  block. Sites without a fold (17) are not scored. The K2 cell rules apply (common cells, the 60-day rule, J_T).
  Its loader is a new pinned function, written and reviewed before that single scoring.
- **Bar on U-1:**
  - R4-A's nested J_T ≤ (1 − m) × min(J_T(X-STACK), J_T(X-EW));
  - and R4-A's J_T is below **every** claim comparator (G1c, G2c, G1c-Ta, Pc, Pc-Q, the better R-TDc form, R-SDc)
    **and** below X-KNN;
  - at matched seeds: 3-seed means against 3-seed means, plus the every-seed rule.
- **If R4-A fails on U-1, the England look does not run.** A pass licenses nothing. It only lets the England single
  look proceed.

**Candidate U-2: test-role sites × the val block (WY2022–2023).** M6 has never scored it either:
- the round-2 val cell is val-role × val block;
- the track-R CV cell is train- and val-role × val block.

It is shorter (2 water years), and the same caveat (i) applies.

**Not candidates:**
- train-role × anything (used);
- val-role × val block (six selection cycles);
- train-role × test block. M6 never scored it, but M1's EW Test-A reports "train-role … × Test-A" secondary cells, so
  it is a spent block of M1 (campaign rule 1);
- test_b (reserved);
- `sonde_newsites` (reserved, and disjoint from the split by construction).

**U-1 is ruled in, as above.** England remains the only confirmation.

---

## 3. Round-4 candidates (step 2)

Ranked by expected gain per compute-hour. Every candidate keeps the round-3 common input schema, so it transfers to
England unchanged:
- 40 RiverATLAS statics, no lat/lon;
- 11 site-cell forcing channels;
- calendar and solar terms;
- no in-situ input.

### R4-A PI-GBM: physics-informed GBM over nested out-of-region donor air2stream (primary)

**What it is.**
- The frozen G1c recipe: `gso_mt.gbm_ref.GBMRef`, the same LightGBM config, members and early stopping, and the
  per-target forms G1c selected (`temp_c_mean` direct_1000; `temp_c_7dadm` derived_1000_0.25). **No new grid
  selection.**
- Its feature set gains the **nested-LORO donor air2stream series** as dynamic channels
  (`sentinel/hydromet_sota/r4/donor_phys.py`, pin v2).

**The donor series (lead ruling 01: L-1, L-2, L-6; n_d is the donor count, 10):**
- **Per-fold calibration (L-1).** In fold k, per-site air2stream parameters are calibrated only on fold k's fit +
  early-stopping locations with ≥ 365 observed daily means: the round-3 Pc candidate set.
  - **No calibration job of fold k reads a region-k label.**
  - It runs as one GPU job per fold (`scripts/train/hydromet_r4_donor_phys.py calibrate --fold k`).
- **Scored region k:** donors are every good donor of fold k (calibration NSE ≥ 0.5), exactly as round-3 Pc. The
  7-DADMax offset is pooled over fold k's fit + early-stopping locations.
- **A training location in region j ≠ k:** its n_d donors come from outside j (and outside k by construction), and
  its 7-DADMax monthly offset is pooled over fit + early-stopping locations **outside j (L-2)**. Neither channel of a
  region-j series carries a region-j label.
- **Attribute normalisation** follows the frozen fit: over fold k's donors.
- **Pinned tests** (`tests/test_hydromet_r4_donor_phys.py`, 4 pass). They run the whole path, `calibrate_fold` →
  `nested_predict`:
  - perturbing every region-k label value leaves every fold-k parameter and series **bit-identical**;
  - perturbing region j's labels leaves region j's own Tw **and** 7-DADMax bit-identical, and moves the other
    training region's series;
  - donor counts are checked;
  - a calibration of another fold is refused.
- **L-3 (visible, not a leak).** A training location sees donors from four regions, the scored region from five.
  The series is therefore slightly better at scoring than in training, which is conservative for the candidate.
  `n_donors` and the median donor distance per (fold, region) are written with every series.
- **L-4 (equivalence, stated before S3).** The scored-region series must reproduce the round-3 Pc predictions
  (`loro/pc/<fold>/s0/pred_scored.npz`; same candidate set, donors, normalisation and offset) to **max |Δ| ≤ 1e-4 °C**
  on both endpoints in every fold, on the cells where both and the observation are finite (`… check`). Failure is
  recorded as a deviation, with its size and cause, **before any S4 number**. The lead then rules.

**Why it can win (H1, H2).**
- It adds **site-level thermal information the GBM cannot learn from statics alone**: the thermal behaviour of
  donor rivers, compressed into an air2stream response to the target's own air temperature.
- It can correct the physics series' known biases (cold in winter and on hot days, §1.4) with the GBM's dynamics.

**The G2c precedent (review C-9).** G2c already gave G1c physics features and lost: 0.1080 against 0.1032. Those were
the frozen prior-parameter equilibrium temperature and stacked inputs. R4-A differs in one respect only, and X-KNN
(§4) isolates it: donor-**calibrated** parameters, with an out-of-region error structure, instead of prior
parameters.

**Transfer.**
- In England the series is built from US donors (all six regions; calibration and normalisation as for a full-pool
  fit) and ERA5-Land air temperature. This is the same path as Pc's T-E comparator.
- Air temperature is the forcing channel that agrees best between gridMET and ERA5-Land.

**Configurations (cap 3, all counted):**
- **A1:** donor Tw and donor 7-DADMax as same-day features, plus their trailing 7- and 30-day means.
- **A2:** residual form; the GBM targets y − donor series, with A1's features.
- **A3:** A1 with Pc-Q's flow-scaled donor series. It needs a nested Q̂ with the same (k, j) exclusion and its own
  label-perturbation test (L-5), in its own pinned entry, and it runs only if that entry exists before S4.

**Prior that it passes the screening gate:** about 0.2. That is lowered from 0.3 for three reasons: the G2c
precedent, the stricter bar (§5), and nested selection. That it later wins England: about 0.06.

### R4-B Donor-prior δ-A2S (secondary; no compute before the lead rules)

C1-B's parameter network is re-parameterised as a bounded **residual on the donor-averaged parameters** (D61-5), so it
starts from Pc and learns only corrections.
- Cap 1, plus its free-head control.
- Prior: about 0.1, since C1-B lost to Pc in four of six folds.
- It runs only if R4-A fails screening, or if the lead orders it.

### R4-D Data lever under parity (H3). Why it ranks after R4-A (lead ruling 01)

`sota_campaign.md` rule 4 puts data first. Ranked by expected gain per compute-hour, it comes second here, for four
reasons:
- **(a) It cannot create a candidate advantage.** More sites help every model, since all are re-run under parity. The
  diagnosis says the dominant error is site-level, and that is exactly where a GBM trained on more sites gains too.
  So R4-D moves the bar and the candidate together. Its value is a stronger final system, not a SOTA margin.
- **(b) It is the most expensive item.** Every comparator is re-run (G-family 3 variants × 3 seeds, Pc/Pc-Q, R-TDc,
  R-SDc), about 250–350 CPU core-h plus about 15 GPU-h, on top of the download and build.
- **(c) Disk.** `/` has 66–67 GB free against the 65 GB floor, so any build must go to `/shared/data03`, and the M6
  20 GB cap still applies.
- **(d) Unknown expected gain.** No measured gain exists. The round-2 lever 1 (+445 USGS discharge sites) moved nothing
  measurable (inner MSE Δ −0.0009, within one seed SD).

**Proposal.** Counts only now:
- Tier-2 WQP temperature stations;
- USGS continuous-temperature sites outside the split, `sonde_newsites` and every reserved list.

If the lead prefers rule-4 order, R4-D enters **before Stage K**, and **every** comparator is re-run on the larger
pool before K2-R4.

### Not proposed, with reasons

- **Bigger or deeper sequence models.** The day-to-day error is shared and input-limited (§1.2). Free head B and
  R-TDc lost by 0.02–0.03 J_T.
- **TabPFN.** Excluded by ruling.
- **Upstream-basin forcing channels.** They are not available for England in the pinned inputs, and the round-3
  schema forbids them. They would need an ERA5-Land basin build for England, made before any England number.

---

## 4. Comparators and controls (A4, A5; nothing weakened)

**Published, re-run on our split from code we have opened. All are claim comparators at K2-R4 and at any England
look.**
- **Pc and Pc-Q:** regionalised air2stream (Toffolon & Piccolroaz 2015; frozen code), the round-3 versions.
  - Their calibration is deterministic given the data, so one run stands for every seed. That is stated, not assumed:
    the L-4 check measures re-run drift.
- **R-TDc:** the top-down LSTM class (Rahmani 2021; Willard 2024), both forms, **seeds 0–2** (seeds 1–2 are new,
  about 3.6 GPU-h).
- **R-SDc (MANDATORY, lead ruling 01):** the recipe of Siddik et al. 2026, re-run in our schema, **seeds 0–2**.
  - The "not run" clause is struck.
  - **If R-SDc cannot be run, no England look is taken** without a lead ruling naming the substitute strongest
    published comparator.
  - **Specification, from the paper (§2.3; read in full):**
    - two stacked LSTM layers of 64 units;
    - a 365-day window predicting day 365;
    - statics concatenated with the LSTM latent state (Kratzert et al. 2019 style);
    - dropout 0.5 between the layers and before the linear output;
    - Adam, initial lr 1e-4, batch 48, MSE loss;
    - **100 epochs, last-epoch state kept**, with no early stopping. About 20 % of training basins are held for
      internal validation (monitoring only);
    - a fixed seed per run.
  - **Deviations, every one listed before the fit:**
    - (a) site-cell forcing instead of thermal-integration sub-basin averages;
    - (b) **no SWE channel**: gridMET and the 11-channel schema have none. The paper reports SWE permutation as
      "minimal degradation";
    - (c) gridMET instead of Daymet; vapour pressure derived from `sph_kgkg` and surface pressure (formula stated);
    - (d) the 40 RiverATLAS statics instead of StreamCat. There is no BFI; the nearest proxies are
      `gwt_cm_cav`, `kar_pc_use` and `lka_pc_use`;
    - (e) the fold's clean-stop Q̂ instead of Dayflow simulated streamflow;
    - (f) **epoch definition (re-check F-2): the paper's number of gradient steps, fixed now.**
      - The paper's design: 270 training basins per fold, of which about 20 % are held for internal validation, which
        leaves **216 fitted basins**. The training period is 2011–2016, **2,192 days**.
      - Each window predicts one day, so an epoch is at most 216 × 2,192 = **473,472 windows**. At batch 48 that is
        ⌈473,472 / 48⌉ = **9,864 steps**.
      - **100 epochs = 986,400 gradient steps at batch 48**, per fold and seed. R-SDc trains for exactly this many
        steps on our pool, with windows sampled uniformly from the fold's training windows.
      - This is the full-coverage upper bound. The paper's basins have gaps, so its true count is lower but unknown.
        If the ORNL code or data release becomes reachable before the fit and gives the actual count, that count
        replaces 986,400, stated in a deviations entry before the fit.
      - The GPU-h estimate comes from a timing smoke run. If the six folds × three seeds exceed 18 GPU-h, the lead
        decides before the fit; the step count is not cut;
    - (g) last-epoch state, as in the paper;
    - (h) the 20 % internal-validation basins drawn as basin groups outside region k;
    - (i) normalisation: taken from the ORNL code (`https://code.ornl.gov/RiTHyMs/`), opened and its commit recorded
      before the fit. It returned HTTP 503 on 2026-12-14. If it is still unreachable, the round-3 R-TDc convention is
      used (standardise on the fold's training pool), stated.
  - Working note: `docs/plans/round4/M6_round4_rsdc_fidelity.md`.
  - **No tuning** toward R-TDc's settings or the reverse (review C-7).

**Strongest simple baseline:** G1c, G2c and G1c-Ta, the tuned LightGBM family, with their round-3 forms. **Seeds 0–2
for every one (lead ruling 01).** Seeds 1–2 are new fits of the selected forms, about 115 CPU core-h.

**Ensemble controls (mandatory; the bar is the stricter of the two):**
- **X-EW:** the equal-weight average of G1c and Pc-Q, per endpoint. No fitted parameter. At seed s it uses G1c's
  seed-s run.
  - Its choice among the five averages of §1.5 was post hoc, which makes it the harder bar, the right direction.
- **X-STACK:** a non-negative convex stack, summing to 1, of {G1c, G2c, G1c-Ta, Pc, Pc-Q}, per endpoint.
  - **LORO-dev:** weights cross-fitted over the folds (fit on the other five folds' held-out predictions, applied to
    fold k), per seed.
  - **England (defined now):** weights fitted once per seed on all six folds' held-out LORO-dev predictions of that
    seed, then applied **unchanged** to the members fitted on the full US pool at that seed.
  - X-EW for England is the equal-weight average of the full-pool G1c and Pc-Q.

**Attribution controls (counted, not claim comparators):**
- **X-ABL:** R4-A with the donor channels removed. This is G1c itself: same recipe, forms, seeds and code path.
- **X-KNN (lead ruling 01):** G1c plus a donor **observed-climatology** feature.
  - The feature is the donor-weighted observed monthly-mean `temp_c_mean` and `temp_c_7dadm` climatology of the
    **same n_d donors**, with the **same weights and the same nested (k, j) exclusion** as R4-A.
  - Donors' observations come from the train block of fold k's fit + early-stopping locations only.
  - It isolates "donor information" from "air2stream physics". **No "physics-informed" or novelty wording is used
    unless R4-A beats X-KNN** on the same screening gate.

**No TabPFN** anywhere. Any label carries the N-3 text.

---

## 5. Development protocol and gates

**LORO-dev, unchanged from round 3 (amendment §4):**
- the six frozen HUC2 macro-region folds;
- fit outside region k, early stopping on 15 % of training basin groups (seed 0), scoring FINAL train-role sonde
  sites of region k × the train block;
- K2's common-cell rule, 60-day rule and J_T.
- **No new data split is read.** U-1's labels stay unread until its single post-K2-R4 scoring (§2A). U-2 stays
  unread. Everything English stays closed.

**Naming (lead ruling 01, review A-3).** G-S and K2-R4 are **screening gates on a re-used development cell**. They are
not evidence of a generalising gain. **The only confirmation is the England single look.** It is preceded by the U-1
screening veto (§2A), which can stop the look but cannot confirm.

**Stage S (may run now under P3-1 pre-review pins):**
- **S1:** the diagnosis (done, §1).
- **S2:** X-STACK at seed 0 and G1c nested selection, measuring δ_G1c (rows `M6R4/s2`).
  - **Seed-0 X-EW source (re-check F-4):** the diagnosis record `diag_k2.json`, `avg_g1c_pcq`: pooled row
    `5f526a3f68f5`, with per-endpoint values in the same record.
  - The pinned S4 gate script recomputes X-EW **per endpoint**, on the same cells as every gate number.
- **S3:** per-fold donor calibration (6 GPU jobs on GPU 8, each ≤ 2 h); nested series; the L-4 check.
- **S4 (only after the revised plan is re-checked and the lead stamps the round-4 amendment):**
  - A1 and A2 on six folds at seed 0;
  - X-KNN at seed 0;
  - A3 only under its own pinned entry.

**Selection among configurations: nested inside the folds (review A-1).** For each outer fold k, the configuration
(A1, A2, and A3 if run) with the lowest pooled J_T on the **other five folds** is chosen, and its fold-k predictions
are used. The gating number is the pooled **nested** J_T, J_T^nest.

**Margin (lead ruling 01, review A-2, C-2), fixed before any S4 number:**
- m = max(0.02, δ_G1c / J_T(G1c, K2)), where δ_G1c = J_T(G1c, nested selection) − J_T(G1c, K2), from S2's
  registered rows.
- The value of m is written into this plan, and into the amendment the lead stamps, **from the S2 rows before S4
  runs**.
- **Fixed from S2 (2026-12-14, 20:33 EST; record `$RUNS/hydromet/round4/s2/s2_stack_nested.json`, sha256
  `46a498ac019ed526f12de344cbf30322cbe697adc03169e3147e7a8f86e8eed3`):**
  - G1c nested selection, row `5702be851bf9`: J_T 0.10319632896706443. It chose the same candidate per target in all
    six folds (`temp_c_mean` direct_1000, `temp_c_7dadm` derived_1000_0.25).
  - So **δ_G1c = 2.8e-17, effectively 0**: on these cells G1c's in-sample selection carries no measurable optimism.
  - **m = max(0.02, 0) = 0.02.**
  - X-STACK (cross-fitted), row `09cfbfa34ba5`: J_T **0.10199**, per endpoint 0.09362 / 0.11037.
  - X-EW, row `5f526a3f68f5`: J_T **0.10096**, per endpoint 0.09409 / 0.10783 (`diag_k2.json`).
  - X-STACK is **worse** than X-EW, so the ensemble bar is X-EW.
  - **G-S (i) bar: J_T^nest ≤ 0.98 × 0.10096147 = 0.09894224.**

**Screening gate G-S** (seed 0; every item must hold):
- (i) J_T^nest ≤ (1 − m) × min(J_T(X-STACK), J_T(X-EW));
- (ii) on each endpoint, the nested candidate is below G1c **and** below X-EW;
- (iii) better than G1c on ≥ 4 of 6 folds. It is reported, but the reviewer notes it is weak: its null pass rate is
  0.34;
- (iv) J_T^nest < J_T(X-KNN) as well, or the candidate may be promoted only without any physics wording.
  - **Note (re-check F-1).** The U-1 veto (§2A) requires R4-A to be below X-KNN as a **hard** condition. A
    candidate promoted under (iv)'s "without physics wording" route therefore cannot reach the England look. In
    effect, the U-1 veto cancels that route. This is stricter, not a lowered bar.

**Stage K (after the stamp):**
- seeds 0–2 of: the promoted configuration, every G-family comparator, R-TDc, R-SDc, **X-KNN** (seeds 1–2 added,
  re-check F-1), and the seed-matched X-STACK and X-EW.
- **U-1 predictions are made in the same runs (re-check F-3):**
  - Every Stage K fit (all seeds; R4-A, X-KNN, G1c, G2c, G1c-Ta, R-TDc, R-SDc) predicts its region's U-1 sites over
    the train block **in the same run** as its LORO-dev predictions, with the same fitted fold model.
  - Pc and Pc-Q do the same from the per-fold calibrations of S3.
  - U-1 **inputs only** (forcing, statics, solar) come through a new pinned loader that refuses every label
    column. It is written and reviewed before Stage K.
  - The U-1 prediction files are hashed into one **sealed manifest** (sha256 per file, plus a registry row)
    **before** the single U-1 scoring. The scoring refuses any file not in the manifest.
- **Seed-0 comparators whose fold models were not persisted (re-check F-3).** This covers G1c, G2c and G1c-Ta: round 3
  kept predictions, not boosters.
  - They are refitted at seed 0 in Stage K. The refit must reproduce the round-3 K2 predictions on the LORO-dev
    scored cells to **max |Δ| ≤ 1e-3 °C** (same code, data, seed and 4 threads).
  - If it does not, the refit's LORO-dev predictions **replace** the seed-0 row for K2-R4 as well. This is stated
    in a deviations entry before scoring, so K2-R4 and U-1 always use the same models.
  - R-TDc's round-3 `model.pt` files are re-used as they are, with a check that re-prediction reproduces the K2
    predictions to 1e-4 °C.
- **Ensemble controls on U-1 (re-check F-3):**
  - X-STACK on U-1 applies **fold k's cross-fitted LORO-dev weights, unchanged**, to the fold-k members'
    predictions on region k's U-1 sites, seed by seed.
  - X-EW on U-1 is the seed-matched G1c + Pc-Q average.

**Gate K2-R4** (screening; strict, no tolerance):
- the 3-seed mean J_T ≤ that of **every** comparator: G1c, G2c, G1c-Ta, Pc, Pc-Q, the better R-TDc form, and R-SDc.
  Each is a **3-seed mean**, except Pc and Pc-Q, which are deterministic;
- the 3-seed mean J_T < (1 − m) × min(X-STACK, X-EW), both as 3-seed means;
- **every seed s:** candidate(s) ≤ G1c(s), and candidate(s) < min(X-STACK(s), X-EW(s)).

Then the **U-1 screening veto** (§2A, lead ruling): U-1 is scored once, with the bar of §2A. **If R4-A fails on U-1,
the England look does not run.**

**Caps:**

| Item | Cap |
|---|---|
| R4-A | 3 configurations |
| R4-B | 1 configuration, plus its free head |
| R-SDc | 1 recipe |
| X-STACK | 1 |
| X-EW | 1 |
| X-KNN | 1 |

All are counted in `configs_tried.jsonl`. Smoke runs are uncounted and never registered.

---

## 6. Compute budget

Twice a budget is the K4 stop for candidates. Comparators are reported, not stopped, but **R-SDc's failure blocks the
look**.

| Item | GPU-h | CPU core-h |
|---|---|---|
| S2 stack, X-EW and nested selection | — | ≈ 1 |
| S3 per-fold calibration (6 jobs) and nested series | ≈ 3 | ≈ 4 |
| S4 R4-A A1 + A2 and X-KNN, seed 0 (6 folds × 2 forms each; ≈ 1.6 core-h per GBM fold fit) | — | ≈ 60 |
| K: R4-A seeds 1–2 | — | ≈ 40 |
| K: X-KNN seeds 1–2 (re-check F-1) | — | ≈ 40 |
| K: U-1 prediction in every Stage K run, plus the seed-0 G-family refits (re-check F-3) | — | ≈ 60 |
| K: G1c, G2c, G1c-Ta seeds 1–2 (selected forms) | — | ≈ 115 |
| K: R-TDc seeds 1–2 | ≈ 3.6 | — |
| K: R-SDc seeds 0–2, 6 folds, 986,400 steps each | from a timing smoke run; above 18 the lead decides, and the step count is never cut | ≈ 3 |
| K: R4-B, if run | ≈ 6 | ≈ 2 |

**Rules:**
- GPU 8 (home) through `sentinel.core.gpu` with `--min-free-mb 10000`; never GPU 2; ≤ 2 h per job; resumable.
- CPU: 4 threads per process, `nice 10`.
- **One lane while load1 > 50.** A job starts only at load1 < 60 and is stopped above 80
  (`$RUNS/hydromet/round4/launch/r4_lane.sh`).
- Large arrays go to `/shared/data03/bcheng/sentinel_r4/hydromet/`. `/` stays above 65 GB.

---

## 7. What test it would earn

Only if K2-R4 passes **and** R4-A passes the U-1 screening veto (§2A), and **only after** a stamped round-4 amendment
written before any England number.

**One single look at England T-E** (EA-test 2023-10-01 to 2026-09-30, test-role groups; still unseen):
- under EA protocol v1.1 and the round-3 amendment §2–§3 estimands, unchanged:
  - balanced group-median KGE, with the natural estimand beside it;
  - cluster bootstrap over EA basin groups, B = 10,000;
  - sign-enforced intersection–union over **every** comparator of §4: Pc, Pc-Q, R-TDc, **R-SDc**, G1c, G2c,
    G1c-Ta, **X-STACK and X-EW** as defined for England;
  - Holm over the family;
  - the every-seed rule;
  - G ≥ 15 and G_eff ≥ 8 on the realised cell;
- the round-3 E-1/E-1a guard code is reused from the start (D59);
- K3's direction-only zero-shot go/no-go on EA-val first.

**Claim scope:** at most "SOTA on England zero-shot daily water temperature (mean)". `temp_c_7dadm` stays descriptive
(MDE 0.022 > committed 0.014). DO is out of scope for R4-A. Any label carries the N-3 TabPFN sentence.

**Novelty wording** needs a dated `docs/novelty_checks/` file, and R4-A > X-KNN, before any is used.

**Single-look hardening** follows `sota_campaign.md` rule 7, through a lead-written FREEZE.

---

## 8. Records

- **Code-pin entries:**
  - v1: row `9d7a1c5334f5`.
  - **v2:** `docs/preregistration/hydromet_round4_code_pins_v2.json`, sha256 `74dcf0534a739c97b9025fa2c72bc1f54886f0e7690915f04f58616226ea9bd9`,
    row **`e150551dea07`**. It supersedes v1 and adds:
    - `r4/donor_phys.py` with its 4-test file;
    - `r4/stack.py` with its 2-test file;
    - `scripts/eval/hydromet_r4_stack_s2.py`;
    - `scripts/train/hydromet_r4_donor_phys.py`;
    - the review and ruling 01.
  - **v3:** `hydromet_round4_code_pins_v3.json`, sha256 `ba48b98883428adb70684a0c4ef815916b2b9a735bda2db5940fdd75c58df092`,
    row **`b9cdfd85dcfd`**. It adds `scripts/data/hydromet_r4_u1_lock.py`.
  - **v4:** `hydromet_round4_code_pins_v4.json`, sha256 `34bcf38509ee8640724de2ce52fb29d7f290a4c0b5a95824bd804f699a803b2a`,
    row **`5d358a8b9be9`**. It adds:
    - re-check F-5: atomic writes, and "done" requires the output and its info file, in
      `hydromet_r4_donor_phys.py`;
    - the S4 code, not released: `r4/pigbm.py` with its 4 tests, `scripts/train/hydromet_r4_pigbm.py` (it refuses
      without a lead stamp row whose `extra.written_by` is "lead" and whose `extra.releases` includes "M6R4/S4"), and
      `scripts/train/hydromet_r4_xknn.py`;
    - the re-check record.
- **U-1 lock:** `docs/preregistration/hydromet_round4_u1_lock.json`, 0444, sha256
  `2f834fa9e8f8112571bd6c2ea5163638bd27f9fd9f9f64da269881760df7616d`, row **`f2195f5a0fc6`**, `label_values_read: false`.
- **Every run is recorded** in the registry (`M6R4/*`, `pre_review = true`, with the entry sha) and in
  `docs/plans/round4/M6_round4_dev_log.md`.
- **No round-3 file is edited.** The reviewed draft is kept as `M6_round4_plan_draft0_reviewed.md`, sha256
  `84be011f682c76f99eb4a9b0ca819f68db1fb47e58a2d254d920b5e7d55d48b3`.

## 9. Not released by this file

Nothing below is released until the lead stamps the round-4 amendment:
- any England reading or number;
- any U-1 label reading (only its keys-only lock is released, before S4); any U-2 reading;
- S4;
- R-SDc, R-TDc or G-family seed fits;
- R4-B;
- any download (R4-D);
- any final selection, FREEZE or look;
- any change to round-3 stamped files.

## 10. Changes against the reviewed draft (lead ruling 01, row `f6183235f81a`; review `hydromet_round4_plan_review_20261215.md`)

| Review item | Where it is addressed now |
|---|---|
| C-5 (blocking), R-SDc mandatory, escape struck | §4 R-SDc; §6; §7 |
| C-1, C-2 (blocking), X-EW; bar (1 − m) × min(X-STACK, X-EW) | §4; §5 G-S (i), K2-R4 |
| C-4 (blocking), matched seeds 0–2 for the G family and R-TDc; Pc deterministic | §4; §5 Stage K, K2-R4; §6 |
| A-1, A-2 (blocking), nested selection; margin m = max(2 %, δ_G1c / J_T) fixed from S2 before S4 | §5 |
| A-3, "screening" naming; unused US cell | §5; §2A (U-1 ruled in as a screening veto; lock before S4) |
| C-6, R-SDc specification with deviations (a)–(i) | §4; `M6_round4_rsdc_fidelity.md` |
| C-3, England X-STACK and X-EW | §4 |
| L-1, per-fold calibration plus a label-perturbation test | §3 R4-A; `donor_phys.calibrate_fold`; tests |
| L-2, region-j offset | §3 R4-A; `donor_phys.nested_predict`; test |
| L-3, n_donors and donor distance visible | §3 R4-A; written per fold |
| L-4, tolerance 1e-4 °C | §3 R4-A; `hydromet_r4_donor_phys.py check` |
| L-5, nested Q̂ for A3 | §3 R4-A A3 |
| L-6, donor-count symbol n_d | §3 |
| C-8, C-9, X-KNN; G2c precedent | §4; §3 |
| R4-D rank reason (rule 4) | §3 R4-D |
| R0-a, R0-b, "no England data path"; pin v2; the S2 `--dry` run logged | dev log R4-D3, R4-D4 |
| Lit-1, Feigl co-authors | §2 |
