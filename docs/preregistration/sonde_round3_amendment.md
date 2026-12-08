# SENTINEL-Sonde (M1, code key `sonde`): round-3 amendment

**Covers:** SONDE-HX on the M1-H3 family, the Chronos-2 member ensemble, and the closure of the daily line.

**Status:** DRAFT v0.1, 2026-12-07, written by the M1 workstream (AI-assisted) for the lead's stamp. Every arm and track
in this file is declared **before any validation number exists on it** (§0).

**Stamp (pending).** Rule 1 and A7:
- the lead records this file's sha256 in a `sonde/prereg_snapshot` registry row, sets the file to 0444, and commits it
  at the next milestone;
- a public push happens before any freeze (L5, A7).

**Authority:**
- `docs/plans/round3/LEAD_RULINGS_ROUND3_20261207.md`: §A (A1–A9) and §B "M1 SENTINEL-Sonde";
- the plan `docs/plans/round3/M1_round3_plan.md`: §6 P1, P2 and P4;
- the brief `docs/plans/round3/ROUND3_BRIEF.md`.

The sha256 of every file named here is in §14.

**Relation to frozen files.**
- This is a new file; nothing frozen is edited.
- It amends by reference:
  - `sonde_arch_v2_amendment.md` §3 (track M1-H);
  - the step-1 sequencing of §2f and §5 of that file;
  - the daily program of its §2a–§2b, §2h.
- Where this file and those differ on the items named here, this file wins.
- The original M1 track (`sonde_m1_protocol.md`), M1-N v0.6 (`m1n_protocol.md` + `sonde_arch_v2_amendment.md` §2), the
  M1-N decision rule, EW-v2 and EW-v3 are unchanged except where §9 and §10 say so.
- **No bar is lowered**: §2.3 only adds variables under Holm, raises the bootstrap B, adds references and adds a
  same-sign condition.

---

## 0. State at the time of writing

**No validation number exists on any arm or track of this file.** Checked 2026-12-07:
- The registry has no row of any `sonde_round3/*` experiment.
- The registry has no M1 row after 2026-11-14 09:14Z (last: `f7a55e43727a`).
- `sentinel_runs/sonde/` has no folder of any arm named here.
- The arms concerned: SONDE-HX and its ablations, GBM-hourly, LSTM-hourly, R-NH-hourly, MF-LSTM-NWP, Chronos-2-cov FT,
  E2-H, E2-H-B, and track M1-H3.

**Step 1 (stamped V06) is not evaluated.**
- `sentinel_runs/sonde/v2_step1/pred_hf.npz` exists (sha256 in §14).
- All 114 GBM-NWP Q19 boosters are fitted (GPU-hour rows `aa2eae6f2a99`, `f7a55e43727a`).
- `pred_gbm.npz` and `STEP1_RESULT.json` do not exist.
- Per ruling B/M1, it is evaluated only after this file is stamped (§9).

**Data work in progress** (allowed before a stamp: data builds, counts only):
- **Hourly-tier expansion pull**, started 2026-12-07 (lead ruling B/M1, NOW):
  - `scripts/data/pull_sonde_iv_round3.py`;
  - frozen site list `processed/sonde_hourly_round3/site_list.json`, sha256 `edb1ad69…` (§14): **1,458 train/val-role
    sites (1,225 train, 233 val), 15,029 site-years, 0 reserved sites**;
  - window 2007-10-01..2023-09-30;
  - kept cap 2.9 GB (< the ruling's 3 GB);
  - raw deleted per site after the hourly build.
- **Separate environment `sentinel_nh`** (NeuralHydrology 1.13.0; Hy2DL pinned clones): built 2026-12-07. Versions
  and record hashes are in §14.1. It has not run any model.

**New-site block:** locked, content pin `e615a10c…`; no value read. Every new-site figure in this file is a count from
the frozen site list, the tiers file or the integrity table.

---

## 1. Practical reasons (stated before any result)

| Arm / track | Practical reason |
|---|---|
| **M1-H3**: hourly-IV forecasts of DO, water temperature and specific conductance (SC) at new stations, +6..+72 h | Operators read sub-daily IV data. Fish kills and permit violations happen at night-time DO minima of a few hours. Thermal stress is set by hourly peaks. The acute chloride criterion (860 mg/L) is a one-hour average, for which SC is the continuous proxy (`docs/research/09`). Daily means cannot answer any of these. New stations need forecasts with weather forecasts from the start. |
| **SONDE-HX** (candidate) | The only M1 task where a sequence model's state (diel regime, hourly-resolved forecast trajectory, cross-variable coupling) is information a per-lead tree must approximate with hand-made summaries (§3.2) |
| **E2-H** (secondary) | Ensembles give the best raw probabilistic forecasts. Credited only through their margin over the matched baseline-only ensemble (§8). |
| **Daily-line closure** (§9) | The DV-based M1-N primary needs 3 of 5 variables at every horizon. Its DO and turbidity cells have about 16–24 HUC4 (plan §1.4). The GBM references' CV alone would cost about 240 GPU-h. |

---

## 2. Track M1-H3 (amends the stamped M1-H, `sonde_arch_v2_amendment.md` §3)

### 2.1 Targets, leads, issue time

As stamped for M1-H:
- **targets** are hourly IV values, i.e. hourly means of USGS IV readings, Approved only, local standard time; never
  DV-equivalent statistics, so the failed IV→daily rule does not apply;
- **issue time** is 00:00 LST after issue day d;
- **leads** ℓ ∈ {6, 12, 24, 48, 72} h;
- **19 quantiles** (0.05..0.95).

| Variable | Status in this file |
|---|---|
| Hourly-IV DO (mg/L) | **Confirmatory**, as stamped, subject to §2.6 |
| Hourly-IV water temperature (°C) | **Added as confirmatory** before any M1-H result, subject to §2.6 |
| Hourly-IV SC (µS/cm at 25 °C) | **Added as confirmatory** before any M1-H result, subject to §2.6 |
| Hourly turbidity; IV-defined daily mean/min/max of hourly values for days 1–7; hypoxia hours (< 3 and < 5 mg/L); EW-H1h (R5) | Secondary / descriptive |

**Why these three, and why now.**
- The choice is **power-motivated from counts**: the hourly cells of the locked block are 2–4× larger than its DV
  cells (§2.6). It is not result-motivated: no M1-H, hourly or SONDE-HX number exists (§0).
- The forking-path risk is that the family was enlarged after the IV→daily rule failed. It is disclosed here and
  wherever M1-H3 is reported.

### 2.2 Population and block

- **The locked new-site block** (list sha `6200a77c…`, tiers v2 `cee6b019…`).
- **Primary population:** 729 − 85 hard-tier sites = 644.
- **Pre-declared sensitivities:**
  - S1b: minus the 46 legacy-tier sites (equal prominence);
  - **S-T**: issues ≥ 2023-10-01 only (spatial and temporal hold-out).
- **Cells:** site class; streams-only.
- **Reference window (design B, hourly)** per site and variable:
  - the first 730 days of the site's hourly record of that variable on or after 2007-10-01, with ≥ 365 days with data;
  - issue window = window end + 42 d → 2025-09-30.
- **Same-sensor handling:**
  - At the look, the number of new-site site-variables with more than one IV time series is counted from USGS series
    metadata (counts only) before the freeze.
  - The primary keeps them. A sensitivity excludes them.
  - Reason: the hourly builder splices gaps across sensors (plan §3, D-1).
- **Scored once,** in the single hardened M1-N/M1-H look (R4). §9 covers the M1-N coupling.

### 2.3 Estimand and decision

**Kept as stamped:**
- **Statistic:** median per-site CRPS skill (19 quantiles; CRPS = 2 × mean pinball) of the frozen candidate **against
  each reference separately**, i.e. the worst case (L2).
- **Rows:** sites with ≥ 30 scored rows at that lead.
- **Interval:** HUC4 cluster bootstrap.

**Changes, all harder or neutral:**

| Item | Rule |
|---|---|
| Bootstrap | **B = 10,000** (stamped 2,000; raised to the A2 standard), seed 20261207 |
| Pass for a variable | The lower 95 % bound > 0 at **every** lead, against **every** reference, **in each of 3 seeds** |
| Holm | Over the confirmatory variables (m ≤ 3), family-wise one-sided α = 0.025. A variable's p is the maximum, over leads × seeds × references, of the one-sided bootstrap p for skill ≤ 0 (intersection–union). Holm step-down order: p(1) ≤ 0.025/m, p(2) ≤ 0.025/(m − 1), … |
| Natural estimand beside it (A2 condition adopted) | The **pooled, row-weighted** CRPS skill per variable × lead, against the same references with the same bootstrap, reported with equal prominence. **A label also needs the pooled point estimate to be > 0 at every lead** (same sign). Its CI need not exclude 0. |
| Label wording | "SOTA on M1-H3 hourly <variable> (new USGS stations, 2-year records, GEFSv12 forecasts)". Otherwise "competitive" or "negative". Scoped to the variable and the track. |

### 2.4 A2

**No new A2 balanced estimand is declared.** M1-H3 uses an existing reserved block, which keeps its stamped estimand
(A2, last paragraph). The stamped median per-site statistic already gives each site equal weight. §2.3 adds the
natural row-weighted estimand and B = 10,000 as A2 asks for new blocks.

### 2.5 A3: committed effect size, written before the power table

**δ\* = 0.015** in median per-site CRPS skill against the worst-case reference (a 1.5 % CRPS reduction).

**Justification from spreads already measured** (all registry rows, val block, original track):

| # | Evidence | Values | Registry ids |
|---|---|---|---|
| (i) | **Seed-to-seed range** of a paired skill difference, h1, all sites: SENTINEL ens3 seeds s0 / s1 / s2 minus the strict control, temperature | −0.0219 / −0.0176 / −0.0147 (range 0.0072) | `d6ea9646f939`, `788a6243d4e4`, `8e52be578cdc` |
| | Same, DO-min | −0.0136 / −0.0078 / −0.0091 (range 0.0058) | `cd807123a53a`, `6e5a00241e50`, `c35babf98961` |
| (ii) | **The only learned-model margin over a strict control M1 has measured**: SC, val-role, h1 / h3 / h7 | +0.013 / +0.017 / +0.012 | `4fe98c6e859d`, `1d2577fd3fca`, `4f5dccb64092` |
| (iii) | **Published, opened [F]:** Liu et al. 2025, *HESS* 29:6811 report the best attention model within 0.01 KGE of the LSTM for DO and treat such gaps as ties | 0.01 KGE | — |

- From (i): an effect below about 2× the seed range cannot be told from a change of seed in practice.
- From (ii): δ\* lies inside that range.
- From (iii): δ\* is above a gap the field treats as a tie.

### 2.6 Power at icc = 1.0, from counts only, and the confirmatory rule

**MDE formula:** MDE = (z₀.₀₂₅/₃ + z₀.₉₃) · c / (1.96 · √G) = **1.974 · c / √G**.
- G is the number of HUC4 units with scorable +72 h rows.
- icc = 1.0: the effective sample size is G, with no within-unit credit.
- One-sided 2.5 %, Holm-adjusted for m = 3; 93 % power per lead ≈ 80 % jointly over 5 correlated leads.

**The scale c** is from val CIs of paired *single model vs strict control* differences (half-width × √groups):
- **T:** c = 0.044, from `106daebc10e0` (LSTM-w − control3w, T h1, −0.0221 [−0.0274, −0.0167], 67 groups).
- **DO:** c = 0.055, from `5ba5aa238b71` (DO-min h1, −0.0145 [−0.0227, −0.0057], 42 groups).
- **SC:** c = 0.045, an assumption between the two (no single-model SC row was used).

**Rule (A3).** A variable is confirmatory only if MDE ≤ δ\*, i.e. G ≥ G_min = (1.974·c/δ\*)²: **T ≥ 34, SC ≥ 36,
DO ≥ 53 HUC4.** Otherwise it is descriptive and leaves the Holm family before the look.

**Planning counts.** Integrity table, primary population: sites with ≥ 395 observed hourly-days of the variable and a
design-B issue window > 0.25 yr. Approximate:

| Variable | Sites | HUC4 (G) | MDE at icc 1.0 | Confirmatory by planning count | S-T sites / HUC4 |
|---|---|---|---|---|---|
| Hourly T | 278 | 73 | 0.010 | yes | 182 / 57 |
| Hourly SC | 263 | 66 | 0.011 | yes | 174 / 55 |
| Hourly DO | 118 (stamped metadata projection 195) | 50 (projection 60) | 0.015 (0.014) | **borderline**: decided on the exact count | 77 / 38 |

- **The exact G** is computed before the freeze by a script under `scripts/`: the design-B rule exactly, scorable
  +72 h rows, Approved values only, counts only, registered as a counts row.
- §2.6's rule is then applied **mechanically**: DO is confirmatory only if its exact G ≥ 53.
- c is from daily data. Hourly site-level skill may be noisier or less noisy. The 3-seed rule costs a little more power
  than this formula shows. These are planning numbers, not computed power.

### 2.7 References: the worst case over all of them is binding (L2, A5)

| Reference | Definition (§4 has the details) |
|---|---|
| Hourly persistence; diel persistence; hourly climatology | As stamped (`sonde_v2/hourly.py`) |
| **GBM-hourly**: the strongest simple baseline | Quantile LightGBM, one model per variable × lead; configurations Q19 (mandatory), Q, LS; full rows; GPU; the a-priori feature list of §4.1 |
| LSTM-hourly | Multi-site LSTM over the same hourly + daily context and forecast inputs (§4.2) |
| **R-NH-hourly**: strongest published hand-off design | Nearing et al. 2024 365-d daily hindcast → state hand-off → 72-step hourly forecast LSTM; single-target; CMAL head (§4.3). Our implementation `sonde_v2/nets.RNH` is checked against NeuralHydrology's `HandoffForecastLSTM` (§4.6). |
| **MF-LSTM-NWP**: strongest published multi-frequency design | Hy2DL `MF2LSTM` (author repository, BSD-3, opened; §4.4). It implements the MF-LSTM of Acuña Espinoza et al. 2025 (*HESS* 29:1749) with a masked sequential-forecast branch (the MF²LSTM design). |
| Chronos-2 zero-shot, univariate and multivariate; **Chronos-2-cov zero-shot** (forecasts as known-future covariates) | As stamped plus covariates (§4.5); `chronos-forecasting` 2.3.2 |
| **E2-H-B** | Added to the reference set whenever E2-H is the candidate (§8) |

### 2.8 Mechanical parity (A4)

| Item | Rule |
|---|---|
| Rows | Every model is fitted on the same (site, issue day) training rows and scored on the same (site, issue day, lead) rows. A row lacking any model's forecast is dropped for **all** and counted. |
| Inputs | The same information set: hourly and daily history of every co-located variable, gridMET lag-1, statics, the same GEFS c00 forecasts through the same bias map and the same disaggregation. The GBM gets it through the fixed feature list of §4.1. Univariate zero-shot references are reported as they are. |
| Targets | The same target constructions and the same reference-window rule for every model |
| Row caps | **None for any comparator.** Networks draw mini-batches from the same full row set; the GBM uses every row (A4: the M5-X lesson). |
| Tuning | Every learned reference gets as many configurations as the candidate's selectable set (2), plus the GBM's Q / LS forms |
| Log | Per fold, a parity log records each model's row hashes, input hashes, configuration and GPU-hours; any diff is listed |

---

## 3. SONDE-HX: the candidate

### 3.1 Architecture

It is built on the stamped SONDE-HF code (`sonde_v2/nets.py`): masked-mean NWP embedding, monotone 19-quantile heads,
hand-off, the F-03 blanking rule. All sizes are fixed here.

**1. Daily hindcast.**
- LSTM 1 × 256 over 365 days.
- Inputs per day, for every co-located variable: anomaly vs the reference-window climatology, site-normalised level,
  observed flag.
- Also gridMET lag-1 (8 channels), day-of-year sin/cos and day length.
- The static MLP (V17/V18) is concatenated at every step.

**2. Hourly hindcast.**
- LSTM 1 × 128 over 14 d × 24 h, initialised from the daily LSTM state at d − 14 (as SONDE-HF C1).
- Channels: T, SC, DO, turbidity, pH, discharge or gage (level, anomaly vs the hour × month reference climatology,
  mask), solar elevation, hour sin/cos.

**3. Hand-off.** Linear(h_daily ‖ h_hourly) → (h₀, c₀).

**4. Hourly forecast decoder (new).** LSTM 1 × 128 over 72 hourly steps. Inputs at each forecast hour:
- the masked-mean NWP embedding of the bias-corrected GEFS c00 daily fields of that hour's day (V01, V02);
- the **template-disaggregated hourly forcing** of §5.3: air temperature and shortwave at that hour, precipitation
  rate;
- hour sin/cos, day length, solar elevation, lead index.

A daily decoder (LSTM 1 × 128 over days 1–7, initialised from the hourly decoder's final state) feeds the secondary
daily heads.

**5. Heads.**
- For each variable v ∈ {T, SC, DO} plus turbidity and pH (auxiliary) and each lead: 19 monotone quantiles (location +
  cumulative softplus increments).
- They are anchored on a learnable **diel-persistence anchor**: the value at the same hour of day on issue day d, plus
  the hour × month climatological change to the target hour. This is the hourly analogue of SONDE-HF's damped-anomaly
  anchor.
- Daily heads, days 1–7: IV-defined daily mean, min and max, ordered min ≤ mean ≤ max per quantile level, as in
  SONDE-HF.

**6. Loss.**
- Σ over targets of w_t · pinball₁₉.
- w_t = 1 / (pooled in-fold SD of the standardised target), fixed per fold before training.
- Auxiliary targets have weight 0.25 and never enter selection.

**7. Training.**
- **Stage 1:** perfect-prog. Observed gridMET of the target days through the same templates (§5.3), plus the stamped
  V03 error-model noise.
- **Stage 2:** fine-tune on the real GEFSv12 (re)forecasts; learning rate / 3, ≤ 10 epochs, patience 3.
- Optimiser: AdamW, lr 1e-3, weight decay 1e-5, batch 256, gradient clip 1, fp16 autocast.
- Early stopping on 15 % of the in-fold basin groups (§6).

### 3.2 Information or inductive bias a tuned GBM cannot use (A4), and the falsifiable claim

**What SONDE-HX has that GBM-hourly lacks:**
- **(a)** a learned estimate of each site's *current* diel regime from the raw 336-h multivariate sequence: amplitude,
  phase, overnight decline and morning rise;
- **(b)** **one state integrated through an hourly-resolved forecast trajectory**, so the response to the next days'
  heat and radiation is coupled across leads and across variables (T → DO solubility and metabolism; Q → SC).

GBM-hourly sees the same information only as the fixed summaries of §4.1, one lead at a time.

**Falsifiable claim.** On held-out sites, SONDE-HX's mean (over the 5 leads) median per-site CRPS skill against
GBM-hourly is ≥ 0.01 for at least one of {T, SC, DO}. Stop rule S-1 (§7) tests the weak form after fold 1.

### 3.3 Ablations: each switches one novelty off

Each ablation is 1 seed, fold 1 only, and counts as a configuration.

| Id | Switches off |
|---|---|
| A1 | The hourly hindcast (daily state only) |
| **A2** | **The hourly decoder**: a daily-resolution decoder with an hour-of-day readout |
| A3 | Multi-task: one network per variable |
| A4 | The NWP forecast input: past-weather mode (the no-product vector at every lead) |

### 3.4 Configurations and selection

- **C1:** as §3.1. **C2:** C1 with hidden sizes daily 384 / hourly 192 / decoder 192.
- **Selection is between C1 and C2 only.** Criterion: the mean, over the three variables and five leads, of the
  out-of-fold median per-site CRPS skill against diel persistence (a fixed naive reference, so selection does not
  depend on how the references were tuned).
- Ablations are never selected.
- Count against this track's cap (≤ 8, as stamped for M1-H): C1, C2, A1–A4 = 6, reserve 2. The reserve is used only for
  a failed-run repeat, and any use is logged.

---

## 4. Comparators: details

### 4.1 GBM-hourly (strongest simple baseline)

**Model.** LightGBM 4.7.0, one model per variable × lead.
- **Configurations:** Q19 (19 quantile boosters; mandatory), Q (7 fitted levels interpolated to 19; reuses Q19's
  boosters), LS (an L1 location booster plus an L2 booster on the log absolute scaled residual).
- **Recipe:** the frozen GBM recipe (G-5): learning rate 0.05, ≤ 2,000 rounds, early stopping 100, 63 leaves, ≥ 200
  rows per leaf, feature fraction 0.8, bagging 0.8, L2 1.0, max_bin 255.
- **Runtime:** `device_type=gpu`; one GPU per process through the lock helper; booster-level resume (V12b); ≤ 6 threads.
- **Rows:** full rows (G-2); early-stopping rows are the §6 early-stopping groups.

**Feature list, fixed here.** For variable v, issue day d and lead ℓ:

- **Hourly context**, for every co-located u ∈ {T, SC, DO, turbidity, pH, discharge, gage}, NaN where absent:
  - u at the last hour before issue;
  - u at the target's hour of day on day d and on day d − 1;
  - mean, min and max of u over day d and over day d − 1;
  - diel amplitude of day d;
  - OLS slope of u over the last 6 h;
  - the anomaly of u at the last hour vs its hour × month reference climatology (design B, with the V24 blanking rule).
- **Daily context:** the GBM-NWP daily feature set of V07 for v at day d (lags, rolling statistics, gridMET lag-1,
  statics).
- **Forecasts:**
  - the bias-corrected GEFS c00 daily fields (Tmax, Tmin, P, SW) for every day from d + 1 to the target day;
  - the cumulative and exponentially weighted forecast degree-days of V07;
  - the §5.3 disaggregated air temperature, shortwave and precipitation rate **at the target hour**;
  - product-availability flags.
- **Calendar:** the target's hour sin/cos, day-of-year sin/cos, day length.
- Missing values are NaN (native).

### 4.2 LSTM-hourly

- Multi-site LSTM 1 × 128 over the concatenated sequence: the 14-day hourly hindcast, then the 72 forecast hours.
- It gets the §5.3 hourly forcing and the masked-mean NWP embedding at every forecast hour; observed WQ inputs are
  masked with flags in the forecast hours.
- Single target; monotone 19-quantile head.
- Configurations: hidden 128; hidden 256.

### 4.3 R-NH-hourly

- Daily hindcast LSTM over 365 d (the daily inputs of §3.1(1)) → learned hand-off (linear for c, tanh-linear for h) →
  hourly forecast LSTM over the 72 hours, with the §3.1(4) forecast inputs.
- Single target. **No hourly hindcast, no multi-task, no anchor.**
- Configurations: CMAL head with hidden 128; monotone quantile head with hidden 256.

### 4.4 MF-LSTM-NWP

- Run from **Hy2DL's own `MF2LSTM` class** (opened; §14.1), not re-implemented. The class docstring describes it as the
  multi-frequency LSTM of Acuña Espinoza et al. 2025 (*HESS* 29:1749) combined with a sequential-forecast framework
  and masked-mean embeddings:
  - one LSTM cell runs the daily, then the hourly hindcast;
  - it continues over the forecast steps;
  - in training it ingests the observed target over the horizon with a sigmoid-scaled noise profile (teacher forcing);
  - at inference it unrolls autoregressively, feeding predictions back.
- **Adaptation, limited to the data interface:**
  - the WQ target variable takes the place of discharge, as the assimilated and fed-back signal;
  - hindcast groups: the daily and hourly inputs of §3.1;
  - forecast group: the §5.3 hourly forcing and the NWP fields over the 72 forecast hours.

  The architecture code is unchanged.
- Single target. Configurations: Hy2DL's default hidden size, and 2× that size. The head is mapped to 19 quantiles
  through Hy2DL's own probabilistic head if it has one, otherwise through the monotone quantile head of §3.1(5),
  recorded in the parity log.
- **This is the MF²LSTM design** (EGUsphere-2026-4885, still in discussion), so the design is in the reference set
  through published, opened code. This resolves the plan's question about MF²LSTM.

### 4.5 Chronos-2 references

- Zero-shot univariate and multivariate, as stamped. Hourly context of 14 days; prediction length 72.
- **Chronos-2-cov ZS**:
  - the same, plus the §5.3 hourly forcing for the 72 hours as **known-future covariates**;
  - the past 14 days of observed forcing as past covariates;
  - co-located WQ variables as group members.
- `chronos-forecasting` 2.3.2 in `sentinel2` (unchanged).

### 4.6 Published code actually opened (A5, A6), and the R-NH equivalence check

**NeuralHydrology 1.13.0** (BSD-3) in the separate environment `sentinel_nh`:
- `HandoffForecastLSTM` is opened in phase 2 before any run, and its path and commit are recorded.
- **Equivalence check, one daily fold** (the step-1 fold, train-role sites × train block, the stamped step-1 data
  build). Our `nets.RNH` (configuration R1) and NeuralHydrology's `HandoffForecastLSTM` (configured to the same sizes,
  inputs and CMAL head) are trained once each.
- **Pass:** the two mean CRPS values on the held-out rows agree within 2 % relative. Otherwise both are reported, and
  the better one becomes the R-NH form for every R-NH reference of this file.
- This is a reference check on train-block rows, not a validation number of a new arm.
- NeuralHydrology's docs state that its forecast models do not support multi-timescale input [F], so no published code
  can run SONDE-HX itself.

**Hy2DL** (MF-LSTM-NWP):
- Opened 2026-12-07: `src/hy2dl/modelzoo/mf2lstm.py`, class `MF2LSTM`, in `eduardoAcunaEspinoza/Hy2DL` at commit
  `d328bcb9…`, BSD-3-Clause (§14.1).
- The organisation repository `KIT-HYD/Hy2DL` (GPL-3.0) holds no multi-frequency model and is not used. No Hy2DL code
  is copied into this repository; it runs from the pinned clone.

**Zwart et al. 2023** (*Front. Water* 5:1184992; LSTM/RGCN + EnKF with GEFSv12) is the closest water-quality
forecaster.
- It joins as a temperature-only reference (LSTM + EnKF variant) **only if** its code is found in the USGS release and
  opened before the CV starts, recorded by a dated addendum.
- Its RGCN variant does not apply: it needs a dense reach graph, and ruling R2 bars upstream inputs.

---

## 5. Data

### 5.1 Tiers

**Hourly:**
- The existing hourly tier: `processed/sonde_hourly` → `sonde_hourly_refresh_20261108`, 749 sites.
- **Plus** the round-3 snapshot `processed/sonde_hourly_round3`, from the §0 pull. It uses the same QC and splice code,
  plus `<var>_ts` provenance.
- A content-hashed manifest for each tier is written before any fit (plan D-10).
- Old-tier sites have no provenance column. This is disclosed. No model uses provenance as an input.

**Daily:**
- The daily tier as stamped.
- **Same-sensor mask** for daily min and max inputs: on a day where `<var>_min_ts` or `<var>_max_ts` differs from
  `<var>_mean_ts`, min and max are set missing. This is the review W6 fix. It is applied to every model, and counts are
  registered.

**Roles and blocks:**
- Train/val-role split sites only.
- Never test-role sites, the new-site block, or WY2024–25 at any role.
- Every loader calls `sentinel.data.reserved`.

### 5.2 NWP

- **Product:** GEFSv12 control member c00 (V01).
  - Reforecast 2007-10..2019-12 and operational 2020-09..2025-09.
  - Train/val points in `processed/gefs_points`; new sites in `processed/gefs_points_newsites` (all 729 sites, both
    archives; counted 2026-12-07).
- **Bias map and error model:** the stamped V02 bias map (reforecast pairs, valid day ≤ 2021-09-30) and the V03 error
  model.
- **GEFSv11 gap:** issues in 2020-01-01..2020-09-22 are past-weather mode for every model (V05).
- **The Open-Meteo GFS archive is not a model input.** It covers 2021-03-24..2023-09-30, temperature only, with 191
  train-block days and no new-site pull. It is used only for a weather-only check (GFS vs GEFS c00 operational on the
  val block, no WQ target), reported descriptively.

### 5.3 Deterministic hourly disaggregation of daily forecast fields (fixed here; no fitted parameter)

For a site, a day and its fields:
- **Air temperature at hour h:**
  - from sunrise to 15:00 LST: Tmin + (Tmax − Tmin) · ½[1 − cos(π (h − h_rise)/(15 − h_rise))];
  - from 15:00 LST to the next sunrise: linear to the next day's Tmin (or to the same day's Tmin when the next day has
    no field);
  - h_rise is sunrise from solar geometry at the site.
- **Shortwave at hour h:** SW_day · cs(h) / mean_h cs(h), where cs(h) = max(0, sin(solar elevation)) at the site.
- **Precipitation rate:** P_day / 24 at every hour of the day.
- The same templates turn the observed gridMET daily fields into the stage-1 perfect-prog forcing.

---

## 6. Cross-validation design

| Item | Rule |
|---|---|
| Folds | **3-fold basin-group split** of the train+val-role sites with hourly data, seed 20261207. Written to `sentinel_runs/sonde/round3/folds.json` with its sha256 and a registry row **before any fit**. Folds are numbered 1–3; **fold 1 runs first** (§7, S-1). |
| Training rows | In-fold sites × issue days whose targets lie in **WY2008–WY2023**, i.e. ≤ 2023-09-30 (all pre-test years). This amends L3 for this track only. Rationale: the M1-H3 test is a spatial hold-out of contemporaneous stations, with an S-T temporal sensitivity. The two added years (WY2022–23) are the most recent and carry operational GEFS for stage 2. |
| Early stopping | 15 % of the in-fold basin groups (seed 20261207 + fold), never out-of-fold sites |
| Out-of-fold scoring | Out-of-fold sites × issue days in WY2008–2023 that pass the §2.2 issue rule, with **real GEFS (re)forecasts** (never perfect-prog), for every model alike |
| Statistics | Every normalisation statistic and scale floor is computed from in-fold fit rows only (the V24 principle). Site-level reference-window climatologies use each site's own first 730 days, as at test. |
| Final models | 3 seeds of the selected configuration (and of every learned reference's selected configuration), trained on all train+val-role sites × WY2008–2023, with early stopping on 15 % of the basin groups |

---

## 7. Stop rules (pre-declared; each is reported whichever way it falls)

| Id | Rule |
|---|---|
| **S-1 (after fold 1, about 17 GPU-h)** | After fold 1 of SONDE-HX C1 (stages 1 and 2) and GBM-hourly Q19: if C1's out-of-fold mean (over the 5 leads) median per-site CRPS skill against GBM-hourly is **< 0.005 for all three of T, SC and DO**, SONDE-HX stops. No further folds, no E2-H. The result is registered and reported. |
| S-2 (novelty) | After CV: if A2, R-NH-hourly or MF-LSTM-NWP is within 0.002 of the selected configuration's out-of-fold mean skill against diel persistence, there is **no novelty claim**. The lead decides, in writing, whether the look proceeds. |
| S-3 (viability) | No freeze unless the out-of-fold 95 % CI against the worst-case reference excludes 0 at ≥ 4 of 5 leads for ≥ 1 confirmatory variable. This is a go/no-go for spending the look; it does not change the test. |
| S-4 (compute) | Cumulative round-3 M1 GPU-hours > 170 → stop and ask the lead |
| S-5 (data) | Pull guards: > 5 % failed site-years, kept tier > 2.9 GB, disk < 65 GB free, or a chunk with no progress → stop and report |

---

## 8. Secondary arm: E2-H, and its matched control E2-H-B (lead ruling: GO, +12 GPU-h)

**Members:**
- SONDE-HX, 3 seeds;
- **Chronos-2-cov FT**: Chronos-2 fine-tuned with the §4.5 covariates, using `sentinel/models/sonde/chronos_ft.py` with
  `inner_val=True` (checkpoints selected on held-out in-fold basin groups, never on scored rows, fixing W7).
  Configurations: `finetune_mode="full"` (lr 1e-5) and `finetune_mode="lora"` (`peft` 0.21.2, already in `sentinel2`).

**Weights:**
- Non-negative CRPS-optimal weights per variable × lead block ({6, 12} h; {24, 48, 72} h).
- Fitted on out-of-fold predictions and **cross-fitted**: fitted on two folds, evaluated on the third.
- The weighting variant is fixed in the freeze record.

**E2-H-B** applies the identical rule and variant to the baseline-only members: GBM-hourly, R-NH-hourly, LSTM-hourly,
MF-LSTM-NWP and Chronos-2-cov ZS.

**Candidate rule.**
- E2-H replaces SONDE-HX as the M1-H3 candidate only if its cross-fitted out-of-fold criterion (§3.4) is > 0.002 better.
- **Then E2-H-B joins the worst-case reference set** (X8, A5).
- The Chronos-2-cov FT member is published-model fine-tuning and is never a novelty claim.

**Kill rules:**
- if Chronos-2-cov FT fails to beat Chronos-2-cov ZS by ≥ 0.005 out-of-fold on every variable, the member is dropped;
- if E2-H's cross-fitted out-of-fold result is ≤ E2-H-B + 0.002, E2-H is dropped.

**Compute:** about 12 GPU-h: 2 configurations × 3 folds × about 1 h, plus 3 seeds × about 1.2 h. VRAM is measured in
the smoke run, with a ≤ 6 GB target.

---

## 9. Daily line: step 1 and closure

1. **Step 1** is completed **after this file is stamped**, exactly as stamped:
   - V06 statistic and rule;
   - re-run the stamped `--phase gbm` command, which loads the 114 boosters and predicts;
   - then `--phase eval`, which writes `STEP1_RESULT.json` and the `sonde_arch_v2/step1` row;
   - then the pre-declared bootstrap diagnostic (reading rule `191e2c57…`).

   It is reported whichever way it falls. Its value changes nothing in §2–§8.
2. **The daily CV then stops:**
   - SONDE-HF daily C1–C5, R-NH daily, the GBM-NWP / PF-GBM CV, and E2 / E2-B daily are not run;
   - the stamped step-1 rule's consequence for PhiDA-Lite and Chronos-2-NWP is superseded by §10.
3. **M1-N** (unchanged decision rule) gets no new daily candidate in round 3.
   - The lead decides in writing before the M1-H3 freeze whether M1-N is scored in the same look, and with which frozen
     candidate and references.
   - R4: one unsealing of the block. If the look scores M1-H3 without M1-N, any later M1-N result on the block is
     descriptive only (the converse of R4(3)).

---

## 10. Kills and parks (lead ruling B/M1)

| Item | Status | Reason |
|---|---|---|
| **PhiDA-Lite** | **Killed** | Gate C3 targets exactly the checks Sim failed (plan §6). M6's physics-DO head gave no gain. Not built; no number exists. |
| **Chronos-2-NWP (daily)** | **Killed** | The fine-tuned TSFM moves to the hourly E2-H member (§8) |
| **M1-SP (StreamPULSE)** | **Parked** | Low power, download plus lock work, heterogeneous QC. Nothing downloaded; its stamped protocol stays on file. |
| EA transfer (M1-GB-H) | Waits for M6's EA split freeze | Approved allocation `docs/plans/ea_england_allocation.md` |
| GEFS members p01–p04 | Not requested | — |
| Live trial | On the user's hold | — |

---

## 11. Disclosure: the original M1 Test-A cell is exposed in every forecasting variable but pH

The original track's Test-A cell is FINAL test-role sites (564) × WY2024–25. Before any M1 look on that cell, two other
looks scored labels there. Counts are from registry rows (n fields and row counts only):

| Look | Date | Claim row | What was scored at FINAL test-role × WY2024–25 |
|---|---|---|---|
| **M6 `M6/test`** (SENTINEL-Hydro) | 2026-11-09 21:14Z | `edab81ab9552` | 1,784 score rows: `temp_c_mean` 333 sites; `temp_c_7dadm` 330; `do_mgl_mean` 178; `do_mgl_min` 185; `spcond_uscm_mean` 232; `turb_fnu_mean` 63; `no3no2_mgl_mean` 32 |
| **EW-v2 Test-A** (M1) | 2026-11-09 | `cf8a1398e36f` | 295 score rows: H1 hypoxia 43 onsets (DO-min labels); H2 chloride 9 (SC-derived); H4 nitrate 9 |

**Consequences:**
- The original M1 Test-A look stays **report-only in every variable**. `sonde_m1_protocol.md` §4 disclosed only the
  EW-v2 DO exposure; this file adds M6's.
- No round-3 claim uses that cell.
- The new-site block is disjoint from the FINAL split by construction (its rule excludes every `sonde_split.json` site),
  so M1-H3 is unaffected.

---

## 12. Compute, disk and execution (A8)

**GPUs and jobs:**
- **Home GPUs 0 and 1**, through `sentinel/core/gpu.py` with `--min-free-mb 10000`.
- An idle GPU from the cap list may be borrowed for under 2 h. Never a GPU with another user's process.
- **≤ 2 h per job, no exceptions:** checkpoint and resume (V12b for boosters; exit 75 and re-launch).
- ≤ 6 CPU threads per job; ≤ 4 concurrent M1 CPU jobs.
- The IV pull runs as ≤ 2 h chunks (exit 75, re-launched by a wrapper).

**Disk:**
- Floor 60 GB free, checked before each data step.
- M1's 10 GB cap: round-3 kept data ≤ 2.9 GB (the hourly snapshot), on top of about 2.4 GB from round v2.

**Budget:**

| Item | GPU-h |
|---|---|
| SONDE-HX (C1 and C2 × 3 folds, A1–A4 on fold 1, 3 final seeds) | ≈ 10 |
| GBM-hourly (Q19 + LS, 3 folds + final) | ≈ 50 |
| R-NH-hourly | ≈ 11 |
| LSTM-hourly | ≈ 7 |
| MF-LSTM-NWP | ≈ 6 |
| R-NH equivalence check | ≈ 2 |
| Chronos-2 zero-shot predictions | ≈ 6 |
| Look | ≈ 4 |
| Contingency | ≈ 15 |
| **Total** | **≈ 111** |
| E2-H (§8) | + ≈ 12 |
| Spent before S-1 decides | ≈ 17 |

S-4 caps the total at 170.

---

## 13. Provenance (A7)

- Every registry row comes from a script file under `scripts/` or `sentinel/`, never from `python -c` or stdin.
- **Every run is inside `sentinel.core.runlog.TrainingRun`.** A new M1 launcher wraps each driver call and calls
  `registry.snapshot_code()` at the start.
- The stamped round-v2 drivers are launched through the wrapper and are **not edited**.
- Code for this file (drivers, nets, data builders, tests) is frozen by a dated code list (sha256 per file) in a
  follow-up file before the first fit on a new arm. The stamp guard is extended to that list and to the dependency
  table (closes D-8 / F-01). The `GBMProcess` refusal test is added (F-02).
- Agents never commit.

---

## 14. Pinned files (sha256 at the time of writing)

Mode 664 files are marked †; the lead sets 0444 at the stamp (plan D-9). Lead-owned, append-only files can change by
appended rulings; their hash here is the version this amendment was written against.

| File | sha256 |
|---|---|
| docs/preregistration/sonde_split.json † | `fd4bb14fe7304d05310e286e9aced22675fd6d07aa4dcac6415ed039a1e06a80` |
| docs/preregistration/sonde_newsites_list.json | `6200a77cbdb0bb7963e6373a962374a764a6577bd7b945a42530a2b2e4e8b720` |
| docs/preregistration/sonde_newsites_tiers_v2.json | `cee6b01947d12c76fadecc49cdac7031f68d32289717a42272fa9f4ec15476b1` |
| docs/preregistration/sonde_newsites_overlap.json | `9c72139d3b4ada69d191413d9cd445b48101ca05b82acaf5ed4ac35ee752c1d9` |
| docs/preregistration/sonde_newsites_v1_audit_v2.json | `42b1c76b19f52a083375358c01310476caecfc4f6ffabc51c4ad18ddaf55b44c` |
| docs/preregistration/m1n_protocol.md † | `e71770e5de850dbb4a4f80833aa6a91c9c52de17cbae78764c9af5afebba2b51` |
| docs/preregistration/sonde_arch_v2_amendment.md | `6c7b169d60ad74aa941965c67641d9a9e72faea804db6ac5b5b7b77d6bd60226` |
| docs/preregistration/sonde_arch_v2_lead_rulings.md | `7cbf398793a6345b8c0e2aef349f82db821ef821c3c58dd0a5542bddee8aac55` |
| docs/preregistration/sonde_arch_v2_dev_lead_rulings.md | `9bd515416928d31194cb7bcc0c46e69c1202932764a6f3ada5dbd8cb58e547fe` |
| docs/preregistration/sonde_arch_v2_deviations_v2.md | `a534fc7517ea3ff078068a7c2ed11f2bc16c152b28be950195af61d9ce75b657` |
| docs/preregistration/sonde_arch_v2_deviations_v2_followup_01.md | `e3e1bb5c4dcb50e83e3348a2db1cdd1e1faea6ad2fddaa98cd6b41a298a1a35a` |
| docs/preregistration/sonde_arch_v2_deviations_v2_followup_02.md | `43c1aa1918296e7a442432b8a50e3ba27a86cbceb24945ded9208fda823c5832` |
| docs/preregistration/sonde_arch_v2_deviations_v2_followup_03.md | `529440060911bebec55e8e265f5ffa16c451d9da06ff98e076e11d6e280b527d` |
| docs/preregistration/sonde_arch_v2_f03_lead_rulings.md | `e240cf726c239ac7845775ae855a948475f9a83399ec0fd3469e721e846c4ce2` |
| docs/preregistration/sonde_arch_v2_f03_lead_rulings_addendum_01.md | `efd519a861af65d1800ed3d630f6001f9380efd50271423eff4959edacd41731` |
| docs/preregistration/sonde_arch_v2_f03_lead_rulings_addendum_02.md | `b68454544b5f783b9d763fa01ecee0e06e808a757cfe7e26c2efd36e4fd53dd7` |
| docs/preregistration/sonde_arch_v2_gbm_lead_ruling_20261110.md | `3028fc1bd0509152e7428ad8a0ccbe27dece086027da9713bc9dae20bbf32c5b` |
| docs/preregistration/sonde_arch_v2_step1_bootstrap_reading_rule_20261114.md | `191e2c572b23815ebd02d8ff9ebe9d0a865cc59591d1df41fad0ace3df1774e4` |
| docs/preregistration/sonde_m1_protocol.md † | `6ad72eeb9edb4c12cc3decbf8f24c0163b133fdd5716ce8fa87087ce52e8332e` |
| docs/preregistration/sonde_m1_testA_plan.json | `9e59bb9dcfb2b4b38cfc1d5bc9ee15bccbb2cd79521521a9570bce87e2045b97` |
| docs/preregistration/ew_v2_protocol.md † | `0d5c8f2e1b2c12d9796c08b1b0284da0b9fc97f450523e883601897c86e1a3a0` |
| docs/preregistration/ew_v3_protocol.md † | `8868e5977ff67958a3503c43c5f464d0c5cd8d219160101917fd53b229c513b4` |
| docs/preregistration/FREEZE_ew.json | `24716009f1a74442a55628ca51f9330ba6441f0d5e8ee6f3b1b6926a2cea2832` |
| docs/preregistration/hydromet_protocol.md † (M6; source of the §11 cell definition) | `55ab718280401f5445a737419e224b3449d9e05ecfe9a98795558c10d4344401` |
| docs/plans/ea_england_allocation.md † | `82d4df28ef177062994018c3aad558b04e10bd20b3105cbc32ef5e11c6bebdf1` |
| docs/plans/round3/ROUND3_BRIEF.md † | `945273c0af98eff07d40229eb721eecc8625b53d10d6f5241c2260281ad50b10` |
| docs/plans/round3/LEAD_RULINGS_ROUND3_20261207.md † (lead, append-only) | `d27480bd9ca6631da200f2227b362c9f95c590e92a8344e53e9328739e9bd928` |
| docs/plans/round3/M1_round3_plan.md † | `2c1ae463f630fe5c3c1759c71d1b1500e5f9a480c063f55f6b4878637605c12b` |
| sentinel/data/sonde_hourly.py † | `688fcc2fb8d098f6b0447a8dc33db5078e374bb7ea4327bc4d9b106230bf19d6` |
| sentinel/data/sonde_daily.py | `0f696bee0f6d41ec05a243d4788c82b816e5e5b6819f3a04062274b298ad0079` |
| sentinel/data/reserved.py † | `2ff9a4bf2e62d65db1f9a34198efd9b06b6b8e9ae25982d7928ae37a63eee1ae` |
| sentinel/data/sources/usgs_legacy.py † | `bf3a882a2a89eec023d7ea5c12cc423c3f0ec86d0677071268580d518b566a4f` |
| scripts/data/download_usgs_iv.py † | `6f36d93dc3219100d70680bf74b891dec14b241ee6d2f3c1a3cf11c6b151c2c9` |
| scripts/data/pull_sonde_iv_round3.py † (the running pull; not edited while it runs) | `aac5a19f2eb5026a06926c60696e1bb22a6d246e8dc7faae06548ad5b413be3a` |
| $SENTINEL_DATA/processed/sonde_hourly_round3/site_list.json (0444) | `edb1ad698b079df9ebbd7043587c3a6d4d1074a24671fcfa8e9b753331912180` |
| $SENTINEL_RUNS/sonde/v2_step1/pred_hf.npz | `c248f4be59a3fdc7e10b18605c32bc8c329971c651327689720ead823d596201` |
| Stamped round-v2 code list (22 files; `parity.code_snapshot_sha256()`, guard `stamped: true` on 2026-12-07, row `00643e95cffb`) | `12bf70d85d17d44c518d5bb13574d09e3beb6ea2ef8b60b197b6f170882a1f4a` |
| New-site data content pin (`processed/sonde_newsites/manifest.json`) | `e615a10c743628e9f1148f556d06b42e69dc630f9a0acdaea7a0acef046c6591` |

### 14.1 Files recorded after the environment build (filled before the stamp)

<!-- ENV-RECORD-BEGIN -->
**Environment `sentinel_nh`** (built 2026-12-07; `sentinel2` untouched; 6.4 GB):
- Python 3.11.18 (conda-forge);
- torch 2.7.1+cu118 (CUDA 11.8 build; the same torch as `sentinel2`);
- neuralhydrology 1.13.0, numpy 2.4.6, pandas 3.1.2, xarray 2026.9.0, scipy 1.17.1, numba 0.68.1.
- The full lists are the two record files below.
- Hy2DL is run from its pinned clone (`PYTHONPATH`). Any further dependency it needs is installed into `sentinel_nh`
  only, and the pip freeze is re-recorded by a dated addendum.

| File | sha256 |
|---|---|
| $SENTINEL_RUNS/sonde/round3/env/build_sentinel_nh.sh | `9277b7a962613f047bc839536807f0f68f0f54c1fb98e2157a3905beb0d43d78` |
| $SENTINEL_RUNS/sonde/round3/env/constraints.txt | `886c7bc0f0657a9e41d806e12ee8202a9a63831797667520143962495f1a1e4d` |
| $SENTINEL_RUNS/sonde/round3/env/sentinel_nh_conda_explicit.txt | `c8321419e967d41fdce049a1b72dc6d10032b62effcc4ebc850d47f4e00e964f` |
| $SENTINEL_RUNS/sonde/round3/env/sentinel_nh_pip_freeze.txt | `1387f205d4cf07de794a418e8255f423723a4bbfb10700043852d1e72682f76d` |
| $SENTINEL_RUNS/sonde/round3/env/sentinel_nh_check.txt | `2b1935a1dd3da6abf9fa1f389f42f22a9623c57fae15395e3d8e488c65e8c9bb` |
| $SENTINEL_RUNS/sonde/round3/env/hy2dl_commits.txt | `476795af71e7d5f30582c44fc65a1a6ffb05c5c93ac5d703e582c87f85285b8e` |

**Published code opened on 2026-12-07 (A5).**

| Code | Location | sha256 / commit |
|---|---|---|
| NeuralHydrology `HandoffForecastLSTM` | `sentinel_nh` site-packages `neuralhydrology/modelzoo/handoff_forecast_lstm.py` | `a9f9c1217af1bbd36ca5557045369ef6a4dfabcc6b4939c3fe8cb889fa2ddea2` |
| Hy2DL `MF2LSTM`, author repository `eduardoAcunaEspinoza/Hy2DL` (BSD-3-Clause) | `/home/bcheng/STOCKHOLM/vendor/eduardoAcunaEspinoza_Hy2DL/src/hy2dl/modelzoo/mf2lstm.py` | commit `d328bcb973c4234d56fbce6c2ac9077f9734b27f`; file `44681b83b0a2d6405c8da168f67bb40901e97ade9dd82543cb4c15520fba7b22` |
| `KIT-HYD/Hy2DL` | cloned at `8bc28e7510b3e7192e9b843e801696166098a153` | GPL-3.0. It contains no multi-frequency model (searched) and is **not used**. |

**Step-1 HF predictions:** `$SENTINEL_RUNS/sonde/v2_step1/pred_hf.npz`, sha256
`c248f4be59a3fdc7e10b18605c32bc8c329971c651327689720ead823d596201`.
<!-- ENV-RECORD-END -->

---

## 15. Order of work after the stamp

1. **Records, done or in progress before the stamp:**
   - `docs/plans/round3/M1_results_backlog.md` (A9);
   - D-4 registration of the EW-v2 descriptive values from the sealed `event_scores.csv`;
   - D-5 retroactive run-log entries;
   - D-10 tier manifests.
2. **Step 1** completed and reported (§9). Then the daily CV stops.
3. **Data:**
   - finish the pull, then `--phase finalize` (hashed manifest);
   - the D-1 same-sensor mask counts;
   - the folds file (§6);
   - the exact new-site G counts (§2.6, counts only).
4. **Code:** SONDE-HX, GBM-hourly, LSTM-hourly, R-NH-hourly, MF-LSTM-NWP, the Chronos-2-cov wrappers and tests. Then a
   **code-list follow-up file** (sha256 per file) and the lead's stamp of it. No fit on a new arm before that stamp
   (the round-v2 procedure).
5. R-NH equivalence check (§4.6).
6. **Fold 1** of SONDE-HX C1 and GBM-hourly Q19, then **S-1**.
7. If S-1 passes: the remaining folds, the references, the ablations, E2-H / E2-H-B, then S-2 and S-3.
8. Final seeds; numeric-forecast report on CV; freeze candidate; rehearsal; pre-test review; the lead's freeze, after a
   commit and push (A7, L5); the single look.

---

## 16. Rulings requested at the stamp

- **RQ-1:** the WY2008–2023 training window (§6, amends L3 for this track only), or keep L3 (train block only).
- **RQ-2:** δ\* = 0.015 (§2.5), or the lead's value. G_min follows mechanically.
- RQ-3 (resolved in this draft): MF²LSTM is in the reference set through Hy2DL's published `MF2LSTM` code (§4.4).
- **RQ-4:** M1-N in the joint look (§9.3), deferred to the pre-freeze decision.

---

## 17. Deviations log

| Date | Change | Reason |
|---|---|---|
| 2026-12-07 | v0.1 written before any validation number on any arm or track in this file | lead rulings ROUND3, B/M1 |
