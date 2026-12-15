# M6 SENTINEL-Hydro: round-4 plan (DRAFT for the lead's independent review and stamp)

**Written** 2026-12-14, 19:59 EST onward, by the M6 workstream agent (AI-assisted). **Status: draft.** Nothing in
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
| 4 | **Feigl et al. (2021)**, "Machine-learning methods for stream water temperature prediction", *HESS* 25:2951–2977 (co-author list not re-checked by me), doi:10.5194/hess-25-2951-2021 | 10 catchments (AT/CH/DE), **temporal** holdout (last 20 %), observed runoff as input | Best ML "mean RMSE of 0.55 °C"; air2stream 0.98; linear regression 1.55. XGBoost and FNN each best in 4 of 10 | [F] (article page) |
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

## 3. Round-4 candidates (step 2)

Ranked by expected gain per compute-hour. Every candidate keeps the round-3 common input schema, so it transfers to
England unchanged:
- 40 RiverATLAS statics, no lat/lon;
- 11 site-cell forcing channels;
- calendar and solar terms;
- no in-situ input.

### R4-A PI-GBM: physics-informed GBM over nested out-of-region donor air2stream (primary)

**What it is.**
- The frozen G1c recipe (`gso_mt.gbm_ref.GBMRef`, the same LightGBM config, members, early stopping and the same
  per-target forms G1c selected; **no new selection**).
- Its feature set gains the **nested-LORO donor air2stream series** of each location as dynamic channels.
- **Nested-LORO donors** (`sentinel/hydromet_sota/r4/donor_phys.py`):
  - per-site air2stream calibrations are made once, on every pool location with ≥ 365 observed days;
  - in fold k, a location in region j ≠ k takes its k = 10 nearest donors (over the 40 statics) **from outside both j
    and k**;
  - scored region k takes donors from outside k, exactly as round-3 Pc.
  - So the GBM trains on a physics input whose error is out-of-region, as it will be at the scored region and in
    England.
  - No label of region k enters fold k. A test proves the exclusion: `tests/test_hydromet_r4_donor_phys.py`.

**Why it can win (H1, H2).**
- It is the only candidate that adds **site-level thermal information the GBM cannot learn from statics alone**: the
  thermal behaviour of donor rivers, compressed into an air2stream response to the target's own air temperature.
- It can correct the physics series' known biases (cold in winter and on hot days, §1.4) with the GBM's dynamics.

**Transfer.**
- In England the donor series is built from US donors and ERA5-Land air temperature: the same quantity as Pc's
  T-E comparator path.
- Air temperature is the forcing channel that agrees best between gridMET and ERA5-Land, which was the round-3
  premise.

**Configurations (cap 3, all counted):**
- **A1**: donor Tw and donor 7-DADMax as same-day features, plus their trailing 7- and 30-day means.
- **A2**: residual form; the GBM targets y − donor Tw, with A1's features.
- **A3** (only if A1 or A2 passes screening): A1 with Pc-Q's flow-scaled donor series in place of Pc's. It needs a
  nested Q̂, which is a stamped entry of its own.

**Prior that it passes the dev gate:** about 0.3. The plain average is already −2.1 %, but the gate also asks it to
beat the cross-fitted stack, which is stricter (§5). That it later wins England: about 0.08.

### R4-B Donor-prior δ-A2S (secondary; no compute before the lead rules)

C1-B's parameter network is re-parameterised as a bounded **residual on the donor-averaged parameters** (D61-5, first
bullet), so it starts from Pc and learns only corrections.
- Cap 1, plus its free-head control.
- Prior: about 0.1, since C1-B lost to Pc in four of six folds.
- It runs only if R4-A fails its screening gate, or if the lead orders it.

### R4-D Data lever under parity (H3; a plan item, not a candidate)

Add training locations for **every** model:
- the Tier-2 WQP grab stations held out of round 3;
- further USGS continuous-temperature sites outside all reserved lists.

Counts only, until the lead rules: disk, the M6 20 GB cap, `/` at 66 GB free today, the reserved-block exclusions.
Any build writes to `/shared/data03/bcheng`.

### Not proposed, with reasons

- **Bigger or deeper sequence models** (LSTM or Transformer heads). §1.2 shows a shared, input-limited day-to-day
  error. Free head B and R-TDc lost by 0.02–0.03 J_T.
- **TabPFN.** Excluded by ruling.
- **Upstream-basin forcing channels** (Siddik's thermal integration length). They do not exist for England in the
  pinned inputs, and the round-3 schema forbids them. If the lead wants them, they need an ERA5-Land basin build for
  England, made before any England number.

---

## 4. Comparators (A4, A5; nothing weakened)

**Published, re-run on our split from code we have opened:**
- **Pc and Pc-Q:** regionalised air2stream (frozen code), the round-3 versions.
- **R-TDc:** the top-down LSTM class (Rahmani 2021; Willard 2024), both forms.
- **R-SDc (new):** Siddik et al. 2026's LSTM recipe in our schema.
  - 365-day window;
  - modelled discharge Q̂ in place of their modelled streamflow;
  - our site-cell forcing in place of their thermal-integration forcing, stated as a deviation.
  - Hyper-parameters are taken from the paper, which is opened before the fit; nothing is tuned beyond it.
  - About 6 GPU-h, ≤ 2 h per job, resumable.
  - **If it cannot be faithfully specified from the paper, it is reported as not run, with the reason.** No
    stand-in is used.

**Strongest simple baseline:** G1c, G2c and G1c-Ta, the tuned LightGBM family, with their round-3 selection kept.

**Matched controls (mandatory):**
- **X-STACK:** a non-negative convex stack, summing to 1, of {G1c, G2c, G1c-Ta, Pc, Pc-Q}. Its weights are
  cross-fitted over the folds (fit on 5 regions, score the 6th).
  - It is the "ensemble of ingredients" bar. Its equal-weight sibling G1c + Pc-Q is 0.1010.
- **X-ABL:** R4-A with the donor channels removed. This is G1c itself: the same recipe, forms and code path.

**No TabPFN** anywhere (N-3 text in any label).

---

## 5. Development protocol and gates

**LORO-dev, unchanged from round 3 (amendment §4):**
- the six frozen HUC2 macro-region folds (`hydromet_track_r_folds.json`);
- fit outside region k, early stopping on 15 % of training basin groups (seed 0), scoring FINAL train-role sonde
  sites of region k × the train block;
- the common-cell rule, the 60-day rule and J_T as in K2.
- **No new data split is read.** Val-role and test-role sites, validation and test blocks, track-N stations, reserved
  sites and anything English stay closed.

**Stage S (screening, seed 0; may run now under P3-1 pre-review pins):**
- **S1:** the diagnosis (done, §1).
- **S2:** X-STACK, cross-fitted, from existing predictions; nested-selection G1c (candidate chosen on 5 folds, scored
  on the 6th) to measure G1c's selection optimism. CPU only, about 1 h.
- **S3:** donor calibration (one GPU job, ≤ 1 GPU-h); nested series for the six folds (CPU); an equivalence check that
  the scored-region series reproduces round-3 Pc.
- **S4:** R4-A A1 and A2 on six folds.

**Screening gate G-S** (written before any S4 number). A configuration is **promoted** only if, at seed 0, all of
these hold:
- (i) pooled J_T ≤ **0.98 × G1c** (≤ 0.10113);
- (ii) pooled J_T < X-STACK's cross-fitted J_T;
- (iii) both endpoints below G1c;
- (iv) better than G1c on ≥ 4 of 6 folds.

Otherwise it stops and is reported.

**Stage K (after the lead's stamp of this plan, as a round-4 amendment):**
- seeds 0–2 for the promoted configuration;
- R-SDc and X-STACK final;
- Gate **K2-R4**, strict as in round 3: the 3-seed-mean J_T ≤ **every** comparator of §4 (better R-TDc form, Pc,
  Pc-Q, G1c, G2c, G1c-Ta, R-SDc) **and** < X-STACK, with every seed ≤ G1c.

No tolerance.

**Caps:**

| Item | Cap |
|---|---|
| R4-A | 3 configurations |
| R4-B | 1 configuration, plus its free head |
| R-SDc | 1 recipe |
| X-STACK | 1 |

All are counted in `configs_tried.jsonl`. Smoke runs are uncounted and never registered.

---

## 6. Compute budget

Twice a budget is the K4 stop for candidates. Comparators are reported, not stopped.

| Item | GPU-h | CPU core-h | Wall estimate |
|---|---|---|---|
| S2 stack and nested selection | — | ≈ 1 | < 1 h |
| S3 donor calibration and nested series | ≈ 1 | ≈ 3 | ≈ 2 h |
| S4 R4-A, 2 configurations × 6 folds × 2 target forms (round 3: ≈ 1.6 core-h per GBM fold fit) | — | ≈ 40 | ≈ 10 h per lane, 2 lanes |
| K: R4-A seeds 1–2 | — | ≈ 40 | ≈ 10 h |
| K: R-SDc, 6 folds | ≈ 6 | ≈ 2 | — |
| K: R4-B, if run | ≈ 6 | ≈ 2 | — |

**Rules:**
- GPU home card 8, through `sentinel.core.gpu` (`--min-free-mb 10000`), never GPU 2, ≤ 2 h per job, resumable.
- CPU: 4 threads per process, `nice 10`; a second lane only while load1 < 60, stopped above 80.
- Large arrays go to `/shared/data03/bcheng/sentinel_r4/hydromet/`. `/` stays above its 65 GB floor.

---

## 7. What test it would earn

Only if K2-R4 passes, and **only after** a stamped round-4 amendment written before any England number:

**One single look at England T-E** (EA-test 2023-10-01 to 2026-09-30, test-role groups; still unseen):
- under EA protocol v1.1 and the round-3 amendment §2–§3 estimands, unchanged:
  - balanced group-median KGE, with the natural estimand beside it;
  - cluster bootstrap over EA basin groups, B = 10,000;
  - sign-enforced intersection–union over every comparator;
  - Holm over the family;
  - the every-seed rule;
  - G ≥ 15 and G_eff ≥ 8 on the realised cell;
- the round-3 E-1/E-1a guard code is reused from the start (D59);
- K3's direction-only zero-shot go/no-go on EA-val first.

**Claim scope:** at most "SOTA on England zero-shot daily water temperature (mean)" against:
- the re-run published methods (Pc / Pc-Q, R-TDc, R-SDc);
- the strongest simple baseline (G1c family);
- X-STACK.

`temp_c_7dadm` stays descriptive (MDE 0.022 > committed 0.014). The DO cells are out of scope for R4-A.

**Novelty wording** needs a dated `docs/novelty_checks/` file before any is used. The [H] sweep found no GBM residual
or feature model over regionalised air2stream for ungauged reaches. Not verified by me yet.

**Single-look hardening** follows `sota_campaign.md` rule 7, through a lead-written FREEZE.

---

## 8. Records

- **Code-pin entries:** `docs/preregistration/hydromet_round4_code_pins_v<N>.json`, written by
  `scripts/data/hydromet_r4_code_pins.py`, experiment `hydromet_round4/code_pins`, `pre_review = true`.
  - v1: row `9d7a1c5334f5`.
  - v2 adds the donor-physics code before S3.
- **Every run is recorded** in the registry (`M6R4/*`, `pre_review = true`, with the entry sha) and in
  `docs/plans/round4/M6_round4_dev_log.md`.
- **No round-3 file is edited.** Round-3 code is imported read-only.

## 9. Not released by this file

The following are not released:
- any England reading or number;
- any final selection, seeds-for-the-look, FREEZE or look;
- R4-B compute;
- R-SDc compute;
- any download (R4-D);
- any change to round-3 stamped files.
