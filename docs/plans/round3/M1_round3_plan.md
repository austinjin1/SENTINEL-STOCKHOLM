# M1 SENTINEL-Sonde (code key `sonde`; EW-v2/EW-v3 included): round-3 plan, phase 1

**Date:** 2026-12-07. **Written by:** the M1 workstream (AI-assisted), for the lead's rulings under
`docs/plans/round3/ROUND3_BRIEF.md`. **Type:** plan review and proposal. Not a pre-registration, not a result, not
an edit to any frozen file.

**What was and was not done for this file.**
- No model was fitted. No validation metric was computed on any arm. No registry row was written.
- No label value of any reserved or unseen block was read. The only new-site inputs were:
  - the frozen site list, the tiers file and the integrity table (row counts, first/last dates);
  - parquet *metadata* (schema, row count) of the 27 new-site files in the shared hourly tier;
  - the `site` column of two new-site GEFS forcing files (weather).
- Read-only inventory scripts (counts only) are in the session scratchpad, `m1r3/`: `reg_summary.py`,
  `inventory_daily.py`, `inventory_hourly.py` (parquet schema and row counts only), `inventory_tblock.py`,
  `inventory_m1n_cells.py`, `inventory_m1n_integrity.py`, `inventory_iv_expansion.py`, `stamp_check.py`
  (`parity.stamp_status()`, which writes nothing). The scratchpad is temporary; the numbers they produced are
  quoted below and must be recomputed by a script under `scripts/` before any of them enters a protocol.
- Citation tags: **[F]** fetched and read this session (by the literature helper); **[S]** search snippet or title
  only; **[R]** read in this repo; **[R01]** carried from `docs/research/01` via the round-v2 plan, unverified this
  session; **[U]** unverified.

---

## 0. Summary

- **Status.** M1 has **no SOTA label**. Its one spent test look (EW-v2 Test-A) is underpowered with no claim.
  Architecture round v2 produced **zero validation numbers**. Its information-use test (step 1) stalled on
  2026-11-14 after every booster was fitted but before the GBM forecast and the evaluation. Nothing M1-related has
  entered the registry since.
- **Diagnosis.** M1's binding constraints are **test power and information**, not capacity:
  - The stamped M1-N primary is DV-based, because the IV→daily rule failed. By my counts its DO and turbidity cells
    have only about 16–24 HUC4, and it requires ≥ 3 of 5 variables at every horizon. P(label) is about 3–5 % for any
    model.
  - The same locked block holds **2–4× more clusters in hourly IV data**: temperature 73 HUC4, SC 66, DO 50
    (counts only).
  - The current hourly training tier covers only about a quarter of train-role temperature sites.
- **Top proposal (P1): SONDE-HX.** An hourly-native, multi-variable hindcast→forecast network:
  - daily 365-d plus hourly 14-d hindcast;
  - a 72-h hourly decoder driven by GEFSv12 forecasts disaggregated to hours.
  - It is trained on an hourly tier expanded from 423 to about 1,800 train-role sites (all-USGS, ≤ 2023-09-30).
  - It is scored on **M1-H3**: the stamped M1-H track, extended before any result to a Holm family of hourly-IV
    {DO, temperature, SC}.
  - MDE is about 0.010–0.015 CRPS skill.
  - It must beat GBM-hourly and two published designs (Nearing-style R-NH-hourly; the MF-LSTM multi-frequency LSTM).
    The literature sweep found no published NWP-driven multi-site hourly water-quality forecaster (recall partial).
  - P(label) ≈ 0.15 (0.08–0.25), GPU ≈ 115 h (90–150).
  - Pre-declared stop rule after CV fold 0 (≈ 17 GPU-h spent).
- **Also proposed:**
  - P2: a CV-weighted ensemble with a fine-tuned Chronos-2-cov member and the matched X8 control.
  - P3: an England (EA) hourly transfer block, which is blocked on M6's split.
- **Daily line.** Finish step 1 (≈ 0.3 GPU-h) and stop the expensive daily CV: its GBM references alone need
  ≈ 240 GPU-h, for a track with P(label) ≈ 0.03–0.05.

---

## 1. Where the model stands

### 1.1 Test looks and labels so far

| Look / block | State | Registry ids | Outcome / label |
|---|---|---|---|
| **EW-v2 Test-A** (test-role sites × WY2024–25; H1 hypoxia, H2 chloride, H4 nitrate; lead 3 d) | **Spent** 2026-11-09 (claim → 295 score rows; `FREEZE_ew.json`, 22 + 90 pins verified by the 11-24 review) | claim `cf8a1398e36f`; H1 BSS **0.0127 [−0.0041, 0.0383]**, n = 43 onsets (`529c7c6b9cbb`); claim-allowed = 0 for H1/H2/H4 (`35d99a4e05c0`, `7d52c4b1fcf6`, `f895a51e5abd`) | No hazard met the power rule (≥ 50 onsets); every hazard enters Holm at p = 1. **No claim.** The §15.2 EW threshold is not met. Recomputed exactly by the 11-24 review. |
| **M1 original Test-A** (test-role × WY2024–25, forecasting) | **Not looked.** No `FREEZE_sonde.json`; 0 `sonde_m1_testA_score` rows. Plan `sonde_m1_testA_plan.json` and val rehearsal exist. | — | Report-only by ruling. **Exposure:** DO labels were scored by EW-v2 Test-A, and temperature and DO at the same FINAL test-role × WY2024–25 cell were scored by M6's spent `M6/test` look (`hydromet_protocol.md`). The second exposure is **not** in `sonde_m1_protocol.md` §4's disclosure (see §3, D-11). |
| **M1-N / M1-H / EW-v3-N** (new-site block) | **Not looked.** No `FREEZE_m1n.json`. Block locked (content pin `e615a10c…`; list sha `6200a77c…` and tiers v2 `cee6b019…`, both re-hashed today and matching). | protocol snapshots `ew_v3_m1n/prereg_snapshot` (10 rows, first `3abd1e26a883`); arch-v2 stamps `2921bb1ca000` → `98a9e9cd0bc3` → `783c8a26cdff` → **`00643e95cffb`** (live guard today: `stamped: true`, `code_sha256 12bf70d8…`) | Unspent. EW-v3-N is descriptive: the IV-rule failure applied option (i) (`ew_v3_m1n/ivrule_dev`, 4 rows, e.g. `11d2f095f83c`). |
| SOTA labels held by M1 | **none** | — | — |

### 1.2 Best validation numbers on live tracks, against the bar

All are original track, val block WY2022–23, selected on val, so selection-biased (W7). The metric is median per-site
CRPS skill with a basin-group 95 % CI.

| Item | Value | Registry id |
|---|---|---|
| ens3w s1 vs damped anomaly, T h1, all sites (67 groups) | 0.090 [0.074, 0.106] | `c4b10cd24bc7` |
| ens3w s1 vs **strict control** control3w, T h1, all sites | **−0.015 [−0.019, −0.012]** | `a529b47641be` |
| same, T h1, val-role (unseen) sites (13 groups) | −0.014 [−0.018, −0.010] | `d1f0dd7006b5` |
| ens3w s1 vs control3w, **SC** val-role h1 / h3 / h7 (12 groups) | +0.013 [0.010, 0.027] / +0.017 [0.014, 0.035] / +0.012 [0.009, 0.027] | `4fe98c6e859d` / `1d2577fd3fca` / `4f5dccb64092` |
| ens3w s1 vs control3w, DO-min val-role h1 (8 groups) | −0.004 [−0.025, 0.013] | `cdb6ac64325b` |
| ens3w s1 vs control3w, DO-mean all sites h3 (44 groups) | +0.007 [0.001, 0.010] | `0d593f3ea245` |
| **W2 (cycle 1):** ens3 s0 − control3, h1, all sites: T / DO-min | **−0.0219 [−0.0245, −0.0188]** / **−0.0136 [−0.0201, −0.0075]** | `d6ea9646f939` / `cd807123a53a` (seeds 1–2 same sign: `788a6243d4e4`, `8e52be578cdc`, `6e5a00241e50`, `c35babf98961`) |
| N-b virtual sensing, LSTM − GBM median KGE: T / DO mean / DO min | −0.015 [−0.032, −0.010] / −0.021 [−0.113, 0.065] / −0.021 [−0.239, −0.014] | `a4cf7de653af` / `30433d4b6c9b` / `544cc8cea518` |

**Against the bar.** On the val-role cell (M1 architecture plan §1.2), horizons passing out of 5 vs the best
reference are: SC 4–5, turbidity 1–2, pH 0–2, nitrate 1, DO mean 0, DO min 0, temperature 0. So ≥ 3 of 5 variables
at every h is **not met**. The only margin over the baseline ensemble is SC (+0.011 to +0.017), from fine-tuned
Chronos-2. No validation number exists on any M1-N, M1-H or round-v2 arm.

### 1.3 Spent and exposed blocks

- **Spent:** EW-v2 Test-A (above).
- **Exposed (not usable for a new claim):**
  - original M1 Test-A, DO and temperature (EW-v2 Test-A and M6 `M6/test`);
  - the val block WY2022–23 (selection block, used in cycles 1–3);
  - the IV-rule development half (244 sites, train block).

  The IV-rule confirmation half (159 sites) is untouched and unused.

### 1.4 Reserved unseen blocks still available (counts only)

**New-site block, primary population = 729 − 85 hard = 644 sites.** Approximate counts from
`processed/sonde_newsites/integrity.parquet` (row counts and first/last per site × tier). A site is counted if it has
≥ 395 observed days of the variable and a design-B issue window > 0.25 yr. "S-T" means issues ≥ 2023-10-01 only.

| Tier → cell | Temperature | SC | DO (mean/min) | Turbidity | NO3 |
|---|---|---|---|---|---|
| **DV (M1-N primary)**: sites / HUC4 / issue site-yrs | 122 / 48 / ≈ 690 | 116 / 45 / ≈ 680 | **30 / 16** / ≈ 100 | **22 / 16** / ≈ 56 | 6 / 3 (descriptive) |
| **Hourly IV (M1-H tier)**: sites / HUC4 / issue site-yrs | **278 / 73** / ≈ 1,470 | **263 / 66** / ≈ 1,390 | **118 / 50** / ≈ 380 | 116 / 38 / ≈ 405 | 8 / 7 |
| Hourly IV, S-T only: sites / HUC4 | 182 / 57 | 174 / 55 | 77 / 38 | 78 / 30 | — |

- **Discrepancy to reconcile before any freeze.** The protocol's DV-based figures (`m1n_protocol.md` §2c: DO 51 / 24
  HUC4 / ≈ 230 site-yrs; SC 155 / 54) and the amendment's M1-H projection (DO 195 / 60 / ≈ 712 site-summers) are
  metadata projections. Mine apply an observed-day filter. The two differ by about 1.5×.
- **Either way, the DV DO and turbidity cells are weak, and the hourly cells are 2–4× larger.**
- Power and MDE are derived in §6 (P1).

**Other blocks:**
- **M1 EA block** (approved 2026-11-09 in `docs/plans/ea_england_allocation.md`): ≤ 20 % of M6's non-test basin
  groups, pre-2023-10-01 data only. Not drawn, because M6's `hydromet_ea_split.json` does not exist. M6 has EA
  readings on disk: temperature and DO, 15-min, 2012-01..2023-09 (141 months, 245 MB raw). The catalogue lists 1,902
  DO stations; about 200 DO measures are active per month in 2023 (M6 build log).
- **M1-SP StreamPULSE:** stamped, not downloaded; about 100–200 sites (estimate [U]).
- **Test-B WY2026:** Approved values are not available before about mid-2027.
- **No fresh USGS stream block exists outside the lists** (checked against the DV series catalogue). Of the 1,389 DV
  temperature sites outside the split, the new-site list, every `docs/preregistration/*.json` token and M6's lever
  pool, the eligible ones are almost all groundwater or springs: 93 sites, 81 of them GW, and 1 stream.

---

## 2. What round v2 tried and what it showed

Round v2 was stamped on 2026-11-10 and re-stamped through `00643e95cffb` on 2026-11-13. **It produced no
validation number on any arm.**

| Arm / item | Outcome | Registry / record | Information vs capacity |
|---|---|---|---|
| GEFSv12 c00 extraction (H-1 data) | **Done**: reforecast 2007-10..2019-12 (147 months), operational 2020-09..2025-09 (61 months), 2,114 sites (tmax / tmin / precip / SW, leads 1–7), plus a new-site set; pilot check: max absolute difference 0 at 25 sites; 299 MB kept | `sonde_arch_v2/gefs_pilot` (7 rows, e.g. `5703f2e38261`); `processed/gefs_points/MANIFEST_extract.json` | Real forecast information for train, val and test windows is on disk. **No model has been scored with it yet.** |
| Open-Meteo GFS archive (m1n_trainval) | **Finished 2026-12-06 14:04**: 1,906 sites, hourly 2-m temperature `previous_day1..7`, 2021-03-24..2023-09-30, 5,348 new chunks, 0 errors, 0 HTTP 429, 26.1 days; ≈ 1.4 GB raw | `raw/openmeteo_nwp/stats_m1n_trainval.json` (no registry row; data only) | Read by no v2 code (V01: one product, GEFS c00). Its train-block overlap is **191 days**, temperature only. P/SW start 2024-01-20, outside the window. §6 and §7 say how it is used. |
| Bias map, error model, perfect-prog sample (V02, V03) | Built; pp `232be7b7…`, error model `5109a147…`, bias map `f06d68f7…` | `v2_step1/hf_c1/info.json` | — |
| **Step 1** (SONDE-HF C1 vs GBM-NWP Q19, train-role × train block, fold 0 held out) | **Incomplete.** HF fit done 2026-11-12 (11 epochs, 3,244,449 rows, early-stopping best 0.3455 at epoch 7; `pred_hf.npz` 2026-11-13). GBM: all 114 boosters fitted in two GPU processes (**3.52 GPU-h**, 29 % of the ruling's 12.1 h upper bound). Process 2 exited 75 at 04:14 EST 11-14 ("run the same command again"); the forecast/eval process was **never launched**. No `pred_gbm.npz`, no `STEP1_RESULT.json`, no bootstrap diagnostic (reading rule `191e2c57…`, 2026-11-14). | GPU-h rows `aa2eae6f2a99` (1.763), `f7a55e43727a` (1.756); declaration `84be614c7220` | **The information-use question is still open.** It is the cheapest pending answer in M1 (§6, P4). |
| R-NH, GBM-NWP / PF-GBM CV, Chronos-2-cov ZS | Code and tests only (59+ tests green 11-12); never run | — | — |
| SONDE-HF C1–C5 CV; E2 / E2-B | Not run | — | — |
| PhiDA-Lite; Chronos-2-NWP | Not built (gated by step 1 and gate C3) | — | — |
| M1-H (H-2) | Targets and naive references only (`sonde_v2/hourly.py`); no model, no driver | — | — |
| M1-SP (H-5); X3 / X1 strata (H-3); EW-H1h (H-6) | Defined; not downloaded / not run; EW-H1h descriptive (R5) | — | — |
| F-03 leak (val statistic in training inputs) | **Fixed before any fit**: 4,868,748 of 49,147,070 CV GBM fit rows (9.91 %) carry a blanked input. The hourly blanking index (F-5) was also corrected before any fit. | `757f077897e3`; `98a9e9cd0bc3` | Integrity, not information |

**What round v2 shows (the honest reading).**
1. Nothing new about information vs capacity, because no comparison was run. The pre-round evidence stands:
   - With observed future weather, Sim reaches CRPSS **+0.249 [0.203, 0.326]** (h3) and **+0.280 [0.233, 0.372]**
     (h7) for temperature (`44b83bc5c7d3`, `abcfa024ecb4`). ens3w gets +0.03 to +0.05.
   - Learned models tie a baseline ensemble at matched inputs (§1.2).
2. **The design cost more than it could return.** Under full rows on GPU, the GBM references' CV had an 819 GPU-h
   upper bound (`sonde_arch_v2_gbm_lead_ruling_20261110.md`, G-7). Step 1 ran at 29 % of its bound, so the realistic
   cost is about 240 GPU-h, for a track whose bar (≥ 3 of 5 DV variables at every h) has P ≈ 0.03–0.05. Round 3 must
   not repeat this.
3. The leak, guard and stamp work was not wasted. It found and fixed F-03, F03-1 and F-5 before any fit. The data
   layer is ready: GEFS points; reference-window, bias and error-model code; the stamped guard.

---

## 3. Open defects touching M1, with fix plan (first in phase 2)

| ID | Defect (source) | Evidence | Fix (phase 2, before any round-3 number) | Needs |
|---|---|---|---|---|
| **D-1** | **Data layer: mixed sensors per statistic** (review W6) | `sentinel/data/sonde_daily.py:78-81` picks the primary `ts_id` per (parameter, statistic) by length, so min, mean and max of one day can come from different sensors (e.g. BOTTOM vs TOP). It also splices secondaries with < 30 overlap days unchecked. Affects 54 of 2,678 split sites (DO 10, 2 of them test; turbidity 16), and DO-min hypoxia labels at about 2–3 % of sites. | The tier already stores the `<var>_ts` column per statistic. Add a **same-sensor mask**: on each day a site-variable keeps min and max only where their `ts` equals the mean's `ts`. Write it as a NEW derived snapshot; never rewrite the hashed `sonde_daily` tiers. Count affected rows (split sites, new-site DV and `daily_iv` tiers from metadata) and register the counts. Apply the same rule in the M1-H3/M1-N look loader, pre-declared. Report an EW-v2 Test-A sensitivity as descriptive (spent block). **Hourly tier (checked here):** `sentinel/data/sonde_hourly.py:37-80` splices per *parameter*, so min, mean and max of an hour share one sensor. But a secondary sensor fills the primary's gaps *across hours* (unchecked when overlap < 72 h), and **no `ts` provenance is stored**. For M1-H3: (i) the expanded hourly snapshot stores `<var>_ts`; (ii) for the locked new-site hourly tier, count site-variables with > 1 IV series from the series metadata (counts only) and pre-declare their handling (exclude, or keep and disclose) in the amendment. | Lead OK if it goes in shared `sentinel/data`; otherwise an M1-local mask in `sentinel/models/sonde_v2` |
| **D-2** | **Unreported / overstated result** (W2a) | RESULTS.md line 37 credits cycle 1 for T, DO and turbidity and calls the control "pending". The control rows exist (§1.2): T −0.0219, DO-min −0.0136 at h1, all seeds negative. | Append a dated correction to RESULTS.md that quotes the registry rows above and withdraws the attribution ("an ensembling effect"). No new numbers. | Lead (RESULTS.md edits) |
| **D-3** | **Unreported result** (W1) | RESULTS.md has nothing on round v2 or the step-1 state | Append a status entry: no v2 validation number; step 1 incomplete, with the reason; after phase-2 step 1, its number and its bootstrap reading, whichever way they fall | Lead |
| **D-4** | **Numbers without registry rows** (W3) | EW-v2 descriptives: 1.99 alarm-days/30 d, 39 % sites over budget, 6.7 % time in alarm, ≥ 24 h POD 0.70, placebo POD 0.33, +0.53 [0.38, 0.68], climatology POD 0.49, tier CIs | A new script under `scripts/eval/` reads only the sealed `event_scores.csv` (pinned by `FREEZE_ew.json`) and registers those values append-only, citing its sha. No re-scoring, no frozen file touched. | — |
| **D-5** | **Missing run-log entries** (W4 / O8) | The SONDE-HF step-1 fit (11-12) and the two GBM processes (11-13/14) have no `TrainingRun` entry | (a) Append retroactive run-log entries, marked retroactive, from `hf_c1/{info,history,DONE}` and the two GPU-hour rows. (b) A new M1 launcher wraps every stamped driver call in `TrainingRun` and calls `registry.snapshot_code()` at start, **without editing the stamped drivers** (an edit would break `00643e95cffb`). | — |
| **D-6** | **Hanging protocol** (stamped V06; reading rule 2026-11-14) | Step 1 stopped at exit 75 before its forecast; the stamped rule says "the result is reported whichever way it falls" | Relaunch the same command (process 3 loads the 114 boosters and predicts) → `--phase eval` → registry row → the pre-declared bootstrap diagnostic. ≈ 0.3 GPU-h. **Order:** after the round-3 amendment is stamped (§7, N-6), so no round-3 choice is conditioned on the number. | Lead go |
| **D-7** | **Leak / selection bias** (W7) | Chronos-2 FT checkpoints were selected on scored val rows; ens3w's val numbers are optimistic | Disclose wherever ens3w val numbers appear. Every round-3 Chronos fine-tune uses inner-train early stopping (the `cyc2_chronos_ft_innerval` path). Never compare ens3w val numbers with new-arm CV numbers as if unbiased. | — |
| **D-8** | **Guard gap left open** (lead ruling on F-01 / F-02, LEAD_DECISIONS part 8) | "Pinned dependency list required in the next dated deviation". I did not find it, or the `GBMProcess` refusal test, in follow-ups 01–03 (grep). The 15 executed-but-unguarded files are only listed in the stamp row. | Close both in the round-3 amendment: extend the guard's code list to the dependency table, and add the refusal test. If they were closed elsewhere, cite where. | Lead confirms |
| **D-9** | **Pinned files writable** (W8) | `sonde_split.json` (sha-pinned `fd4bb14f…`), `m1n_protocol.md`, `sonde_m1_protocol.md`, `ew_v2_protocol.md`, `ew_v3_protocol.md`, `sonde_m1_freeze_candidate.json` and all **22** files of the stamped code list (`sentinel/models/sonde_v2/*.py`, five `scripts/train/sonde_v2_*.py`, `tests/test_sonde_v2.py`; checked with `parity.code_files()`) are mode 664. `processed/gefs_points_newsites` (weather only) is 775 and sits outside the guarded directory the amendment names. | Lead sets 0444 (and locks or moves the new-site GEFS directory, or records why it need not be); a guard test asserts the modes | Lead only |
| **D-10** | **Unhashed manifests** (O4) | `sonde_daily` and `sonde_hourly` manifests are unhashed; they are M1's main inputs | Write content-hash manifests (new files) for both tiers, and for the new hourly snapshot of §6, before any round-3 fit | — |
| **D-11** | **Disclosure gap** (new, found here) | `M6/test` scored temperature and DO at FINAL test-role × WY2024–25, the original M1 Test-A cell. `sonde_m1_protocol.md` §4 discloses only EW-v2's DO exposure. | A new dated addendum to the M1 original-track record (not an edit) that adds the M6 exposure; the lead decides whether the report-only look still runs | Lead |
| D-12 | Live trial defects (W5) | No day-complete guard; POD ≥ 24 h mislabelled; no start-date freeze | **Not planned**: the trial is on the user's hold. Listed so they are fixed before any issue if the hold lifts. | User / lead |
| D-13 | Lost per-sample val score files (O8) | `samples_val.parquet` gone | No action unless a bootstrap needs them; regenerable from stored forecasts | — |
| **D-14** | **Protocols not yet public / not snapshotted** (lead clarification L5; review W4) | The git commit and public push of the arch-v2 stamp files are deferred (L5) and "must exist before any freeze" on M1-N, M1-H or M1-SP. Also: the step-1 bootstrap reading rule (`191e2c57…`, 0444) has no registry snapshot row, and `m1n_protocol.md` v0.5 is still 664 and uncommitted. | Before any round-3 freeze: the lead commits and pushes the stamp set (user's choice of timing), and writes a snapshot row for the reading rule. The round-3 amendment carries its own sha and snapshot row from the start. | Lead / user (push) |

---

## 4. Literature check (2026-12-07)

**Method and limits.**
- One helper agent ran this with WebSearch and WebFetch. **The shared search budget ran out after 4 queries.** Every
  other item comes from direct fetches: publisher pages, arXiv, GitHub, Hugging Face, Crossref, and citing-paper lists
  from OpenAlex / Semantic Scholar, mostly screened **by title**.
- **Recall for 2025–26 work and for the novelty check is therefore partial.** The keyword searches must be re-run for
  the dated novelty check (N-13) before any stamp.
- Every number below was read on a fetched page [F] unless tagged otherwise. None was re-verified by me.

### 4.1 Strongest published methods for the exact tasks (2023–2026)

| Task | Strongest published method found | Reported numbers | Code to re-run on our split |
|---|---|---|---|
| Stream temperature, multi-day, **with NWP** | **Zwart et al. 2023, *Front. Water* 5:1184992** [F]: LSTM and recurrent graph network (RGCN), each with or without an ensemble Kalman filter. Drivers: GEFSv12 reforecast (5 members) and operational (31 members); 70 Delaware River Basin segments, incl. ungaged; 7-day | Day-ahead RMSE 1.45–1.52 °C (gaged), 3.18–3.27 °C (ungaged); CRPS 0.83 vs 2.02 °C; 90 %-interval coverage 88–90 % vs 65–67 % | USGS data release doi:10.5066/P9NVEA4V plus 2 ScienceBase items. **No code repository seen [U].** The RGCN needs a dense, nested reach graph, which M1 sites lack (median edge 116 km), and ruling R2 bars upstream inputs. |
| Same, earlier | Zwart et al. 2023, *JAWRA* 59(2):317 [F]: process-guided LSTM + data assimilation, 7-day daily-max temperature | **RMSE** (not MAE, as the round-v2 plan wrote) 1.1–1.4 °C (day 1), 1.4–1.9 °C (day 7); data assimilation −0–14 %; 65–82 % inside 90 % intervals | Not verified [U] |
| Lakes, temperature/DO, probabilistic | Olsson et al. 2025, *Ecol. Appl.* 35:e70004 [F]: NEON Forecasting Challenge synthesis, > 100k forecasts, 7 lakes, 29 models | 10/29 models beat the baselines for temperature; air-temperature covariates did best; skill falls with horizon | `neon4cast` (MIT): CRPS scoring and downscaled GEFS drivers |
| Dissolved oxygen | **No NWP-driven multi-site DO forecaster found.** Nearest: Liu et al. 2025, *HESS* 29:6811 [F] (DO as 1-day regression, 236 CAMELS-Chem basins; LSTM KGE 0.70, best transformer within 0.01); Sadler et al. 2024, *Hydrol. Process.* 38:e15270 [F] (process-guided multi-task daily DO min/mean/max, Delaware basin, prediction not forecasting); Shao et al. 2026, *Water* [F] (32 stations, 3-day, no NWP) | — | Liu: Zenodo 10.5281/zenodo.15852145. Sadler: USGS release doi:10.5066/P13T6EYN (data + code). |
| Specific conductance | **None with NWP found.** Karbasi et al. 2024, *Sci. Rep.* [F]: 2 rivers, lagged inputs only, R 0.92–0.94. Brede et al. 2026, *HESS* 30:7149 [F]: multi-target LSTM, 408 German catchments, simulation not forecasting. | — | Not stated / not verified |
| Turbidity | **Kemper et al. 2025, *JAWRA* 61:e70011** [F, full PDF]: LightGBM + National Water Model medium-range flow forecasts; 10 USGS stations, 15-min | NSE 0.49 / 0.48 and KGE 0.59 / 0.61 with observed flow; forecast NSE "unsatisfactory" beyond 1–3 d | **github.com/CIROH-UVM/turbidity-forecasting.** It needs NWM forecast archives, which are not on disk. |
| Hindcast→forecast hand-off (any target) | **Nearing et al. 2024, *Nature* 627:559** [F]: 365-d hindcast LSTM → 7-d forecast LSTM through learned transfer networks, hidden 256, 3-member ensemble, 5,680 gauges | — | Trained models on Zenodo 10.5281/zenodo.10397664; no training code in the analysis repo. **NeuralHydrology** (BSD-3, v1.13.0, 2026-01-14) [F] ships `HandoffForecastLSTM`, `SequentialForecastLSTM`, `StackedForecastLSTM` and `MultiheadForecastLSTM`, with masked-mean NaN handling. Its docs state **"forecasting is not supported for multi-timescale models"**. |
| Multi-frequency (hourly + daily) LSTM | Gauch et al. 2021, *HESS* 25:2045 [F] (MTS-LSTM; code Zenodo 10.5281/zenodo.4687991). **Acuña Espinoza et al. 2025, *HESS* 29:1749** [F] (MF-LSTM: one cell, 351 daily + 336 hourly steps; code in the Hy2DL repo). **MF²LSTM** (Acuña Espinoza et al., EGUsphere-2026-4885, **in discussion**) [F]: single-cell multi-frequency LSTM for hourly streamflow, driven by ICON-D2 NWP with masked inputs and discharge assimilation, 138 gauges; code Zenodo 10.5281/zenodo.21907865 | — | Yes: Zenodo / Hy2DL. Licences not read [U]. |
| Forecast-aware training | Konold et al. 2026, "BiasCast", *HESS* 30:5067 [F]: 451 basins, ECMWF HRES | Median NSE 0.58 → 0.33 when a reanalysis-trained model is fed forecasts; sequential forecast LSTM 0.63, 0.71 with past discharge | Built on NeuralHydrology; code statement not read [U] |
| Missing forcing products | Gauch et al. 2025, *HESS* 29:6221 [F]: masked mean best "by a small margin", 531 basins | — | github.com/gauchm/missing-inputs |

### 4.2 Large-sample evidence (the "hydrology LSTM lesson")

- **Gauch, Mai & Lin 2021, *Environ. Model. Softw.* 135:104926** [F, full text]. Entity-aware LSTM vs XGBoost:
  - **no significant difference** at 3 years / 13 basins (median NSE 0.43 vs 0.41);
  - the LSTM is significantly better from ≥ 26 basins;
  - **0.74 vs 0.66** at 9 years / 531 basins.
  - **The gap grows with the number of basins, not clearly with years.** The LSTM's best sequence length rose from
    10 to 365 days as data grew; XGBoost stayed at about 30.
- **Kratzert, Gauch, Klotz & Nearing 2024, *HESS* 28:4187**, "HESS Opinions: Never train a Long Short-Term Memory
  (LSTM) network on a single basin" [F]. Models trained on subsets of the 531 basins were worse than the all-basin
  model.
- **For M1:** the lever is *more sites*. That is exactly what the hourly tier lacks: 394 train-role temperature sites
  against 1,478 with continuous series (§5). The daily tier is already in the "many basins" regime, which is
  consistent with the daily ties M1 has seen.

### 4.3 Time-series foundation models with covariates

| Model | Covariates | Weights licence | Standing (as read) |
|---|---|---|---|
| **Chronos-2** (120M; context 8,192) [F] | Past and known-future, real and categorical, multivariate | Apache-2.0 | **Leads fev-bench** (paper v5, 2026-11-04: win rate 91.4, skill 47.3; on covariate tasks 47.0 % with vs 40.9 % without covariates). **Leads TIME** (Qiao et al., arXiv 2602.12147, ICML 2026: MASE 0.662, CRPS 0.556). Installed here: `chronos-forecasting` 2.3.2. |
| Chronos-3 (README news **2026-12-06**; up to 1.5B) [F] | Past and optional future covariates | not read [U] | Not yet in any benchmark read |
| TimesFM-2.5 (200M) [F] | XReg covariates (restored 2025-10-29); LoRA example | Apache-2.0 (TimesFM-3.0 weights are non-commercial) | fev-bench 79.6 / 42.2 |
| TiRex 35M [F] / TiRex-2 [F] | none / past and future-known | NXAI community / not stated | fev-bench 83.3 / 42.6 (TiRex) |
| Toto-1.0 (151M) [F] | known-future exogenous (Feb 2026) | Apache-2.0 | fev-bench 72.4 / 40.8 |
| Moirai-2.0 [F]; Sundial [F] | not stated | CC BY-NC 4.0; Apache-2.0 | fev-bench 67.4 / 39.3 (Moirai) |

- **Correction to an [R01] note.** TIME's "Water_Quality-Darwin" is **not river sonde data**. It is the IMOS coastal
  marine station off Darwin: 6 variables, 15-min, 7 series, zero-shot, no covariates. Chronos-2 is best there
  (normalised CRPS 0.466) [F].
- **Hydrology-specific foundation model.** HydroFM (arXiv 2612.00328, streamflow only) [F] reports, at day 14 on
  1,788 unseen basins, median NSE 0.713 vs 0.599 for **fine-tuned Chronos-2** vs 0.364 for an encoder-decoder LSTM.
  This is evidence that fine-tuned Chronos-2 is a strong, not a weak, reference.

### 4.4 Novelty (closest prior art; recall partial)

| Element of SONDE-HX | Prior art found | Verdict |
|---|---|---|
| (a) Hindcast→forecast hand-off LSTM for **water quality** with NWP | none; Zwart 2023 (single LSTM/RGCN + EnKF, GEFSv12) and Nearing 2024 / BiasCast (streamflow) are closest [F] | No direct prior art found |
| (b) **Hourly DO** forecasting at many sites with weather forecasts | none; nearest: TIME Darwin (marine, no covariates), Olsson 2025 (daily, 7 lakes), Shao 2026 (daily, 32 stations) [F]; Genova 2025 [S] | No direct prior art found |
| (c) Hourly + daily **multi-variable** WQ forecasting | none; nearest architecture **MF²LSTM** (hourly streamflow, NWP, multi-frequency; in discussion) [F]; Brede 2026 multi-target daily simulation [F] | The multi-frequency + NWP idea exists for streamflow. **Novelty rests on the water-quality, multi-variable, hourly-decoder, diel-anchor composition, not on multi-frequency NWP forecasting itself.** |
| (d) Fine-tuned TSFM with weather covariates for WQ | none; nearest: WaterAInalytics (Chronos, SSRN 2026, abstract unavailable) [S]; LakeFM (KDD 2026) [F]; Kim 2026 (groundwater) [F] | P2 is a **member**, never a novelty claim (§6) |

### 4.5 What this changes in the proposals

1. **Add the published multi-frequency design as a reference (P1).**
   - A Hy2DL **MF-LSTM** with NWP inputs (Acuña Espinoza 2025, peer-reviewed, code available) joins R-NH-hourly.
   - MF²LSTM is in discussion. It is recorded as prior art; it becomes a required reference if the lead rules it
     published.
   - This makes the bar harder, which is the point.
2. **Official-code check for R-NH.** Run one fold of our `nets.RNH` against NeuralHydrology's `HandoffForecastLSTM` on
   the same daily rows, in a **separate** conda environment (`sentinel2` is pinned by frozen looks). The published code
   cannot run SONDE-HX's composition: no multi-timescale forecasting.
3. **Temperature reference.** Zwart 2023's LSTM + EnKF is the closest WQ-specific published forecaster. Phase 2 checks
   the USGS release for code. If code exists, its LSTM-DA variant runs as an extra temperature reference (≈ 4 GPU-h).
   The RGCN variant does not apply (no dense graph; R2).
4. **Chronos-2 is the right TSFM** for P2 and for the zero-shot covariate reference. Chronos-3 (released yesterday) is
   a candidate extra zero-shot reference if its licence and an 11 GB GPU allow (lead decision; it can only make the
   bar harder).
5. **Turbidity stays secondary.** Its strongest published method (Kemper 2025) needs NWM flow forecasts, which M1 does
   not have.

---

## 5. Diagnosis: why M1 is not SOTA now

| Factor | Evidence | Weight |
|---|---|---|
| **Test power** (binding on M1-N) | The DV-based primary has DO 16–24 HUC4 and turbidity about 16 (§1.4); the bar is ≥ 3 of 5 variables at every h ∈ {1, 2, 3, 5, 7}, 3 seeds, Holm. By the §6 method the DV MDEs are T ≈ 0.013 (48 HUC4), SC ≈ 0.013 (45), **DO ≈ 0.022–0.027 (24–16), turbidity ≈ 0.027 (16)**. Only T and SC are well powered, so any label needs DO or turbidity as well, at about twice the largest margin M1 has ever seen. EW-v2 Test-A: 43 onsets < 50. The val-role cell had 8–13 groups, so CIs of ±0.01–0.03. | **Primary for M1-N.** The hourly IV cells of the *same* locked block have 2–4× more clusters (MDE ≈ 0.010–0.015). |
| **Information** | At matched inputs (lags plus past weather), learned models tie the baseline ensemble (§1.2). The oracle-weather headroom for temperature is +0.25 to +0.28 (Sim). No scored model has yet used real NWP (§2). The forecaster is daily-only; DO minima are sub-daily. | **Primary for the task.** The open question, whether a sequence model uses an NWP trajectory better than a GBM, is exactly step 1, still unanswered. |
| **Inductive bias** | GBM matches LSTM and Chronos on the daily lag-only task; N-b: the GBM is not beaten (§1.2). No architecture evidence favours bigger encoders without new inputs (M1 plan L8). | Low by itself. It matters only where the task is sub-daily or uses trajectories. |
| **Data size** | The daily tier is large (1,626 train-role T sites). **The hourly tier is not:** 423 train-role sites (T 394, SC 367, DO 311, turbidity 168), against 1,478 / 838 / 436 / 288 train-role sites with continuous series (catalogue, ≤ 2023-09-30). 1,406 train/val-role sites (≈ 12,600 site-years) are missing from it. | **Real, for the hourly task.** The large-sample lesson (more sites help deep sequence models more than trees; §4) applies here, not to the daily task. |
| **Process** | Round v2 spent its effort on governance and an ≈ 819 GPU-h upper-bound reference design. The first stall ended M1 activity for 3 weeks. | Fix by design: cheap gates first, references sized to the decision, stop rules. |

**Conclusion.**
1. A novel M1 model can only earn a label on a block that is **powered per variable**. In M1's hands that is the
   **hourly IV data of the locked new-site block**.
2. It also needs a task where the GBM's handicap is **structural**: sub-daily state, and integrating an hourly-resolved
   forecast trajectory across correlated variables. It must be given **more training sites** than the current hourly
   tier.
3. The daily DV track stays as a record, but it should not receive the bulk of the GPU.

---

## 6. Proposals (ranked by expected P(scoped label) per GPU-hour, with dependencies)

| Rank | Proposal | Unseen block | P(scoped label) | GPU-h | P per 100 GPU-h | Depends on |
|---|---|---|---|---|---|---|
| 1 | **P1 SONDE-HX** (hourly-native, multi-variable, NWP, expanded hourly tier) | new-site hourly IV, M1-H3 family {DO, T, SC} | **0.15** (0.08–0.25) | ≈ 115 (90–150); ≈ 17 spent before the K-0 stop | ≈ 0.13 | N-1 to N-4, N-14 |
| 2 | P2 E2-H ensemble (+ Chronos-2-cov FT) with matched control E2-H-B | same look, same family | +0.03–0.05 (correlated with P1) | ≈ 12 | ≈ 0.3 (marginal) | P1 |
| 3 | P3 M1-GB-H, EA England hourly transfer (zero-shot) | M1 EA block (not yet drawn) | 0.05–0.10 | ≈ 5 | ≈ 1.5 (marginal) | M6 EA split freeze; P1 frozen |
| 4 | P4 daily line: finish step 1; M1-N option (a) | new-site DV (M1-N primary) | 0.03–0.05 | 0.3 (step 1); ≈ 60 for (a); ≈ 240+ for the full daily CV | ≈ 0.07 for (a) | step-1 continuation rule |

P2 and P3 have the higher marginal ratios, but both need P1's frozen models, so P1 is ranked first. P3 is also blocked
on another workstream. P4's full daily CV has the lowest ratio of anything M1 could run.

### Power method (shared)
- **Statistic.** The decision statistic is median per-site CRPS skill vs the worst case over all references (L2), with
  a HUC4 bootstrap.
- **CI scale.** I take the CI half-width ≈ c/√G (G = HUC4 count), with c from **val paired single-model-vs-strict-control
  differences**:
  - c ≈ 0.044 for T: `106daebc10e0`, LSTM-w − control3w, T h1, −0.0221 [−0.0274, −0.0167] at 67 groups;
  - c ≈ 0.055 for DO: `5ba5aa238b71`, DO-min h1, −0.0145 [−0.0227, −0.0057] at 42 groups;
  - c ≈ 0.045–0.05 for SC and turbidity.
- **MDE.** For 80 % joint power over 5 correlated leads (about 93 % per lead), one-sided 2.5 % with Holm m = 3:
  MDE ≈ (2.39 + 1.48)·c / (1.96·√G) ≈ 1.97·c/√G.
- **Caveat.** c comes from daily data. Hourly site-level skill may be noisier, and the 3-seed rule costs a little more.
  These are planning numbers, not computed power.

### P1 (rank 1). SONDE-HX: hourly-native, multi-variable hindcast→forecast network, on M1-H3, with an expanded hourly tier

**Architecture: what is new.** It is built on the stamped SONDE-HF code (`sonde_v2/nets.py`), reusing the masked-mean
NWP, monotone heads, hand-off and blanking.
1. **Multi-resolution hindcast:**
   - a daily LSTM over 365 d, with every co-located variable's anomaly, level and mask, gridMET lag-1 and statics;
   - an hourly LSTM over 14 d × 24 h (T, SC, DO, turbidity, pH, Q or gage, masks, solar elevation), initialised from
     the daily state at d − 14, as in SONDE-HF C1.
2. **Hourly forecast decoder (new).** The hand-off Linear(h_daily ‖ h_hourly) → (h0, c0) feeds an LSTM over **72
   hourly steps**, continued by a daily decoder to day 7. Per forecast hour it receives:
   - the bias-corrected GEFS c00 daily fields (V02) **disaggregated to hours by fixed deterministic templates**:
     clear-sky shortwave geometry scaled to the forecast daily SW; a Tmax/Tmin diurnal curve; precipitation spread
     within its day;
   - hour of day, day length and lead index.

   Nothing in the decoder is fitted to WQ targets outside the network.
3. **Shared multi-task heads.** Hourly T, SC and DO (plus turbidity and pH as auxiliaries): 19 monotone quantiles per
   variable × lead, with a **learnable diel-persistence anchor** (same hour of the issue day + daily anomaly, the
   hourly analogue of SONDE-HF's damped-anomaly anchor). Daily heads (days 1–7) give IV-defined daily mean, min and max,
   with ordering constraints (secondary targets).
4. **Training** follows the stamped regimes:
   - stage 1: perfect-prog (gridMET plus the V03 error model, through the same templates);
   - stage 2: fine-tune on real GEFS (re)forecasts (BiasCast lesson);
   - early stopping on an inner 15 % of basin groups;
   - loss weights fixed a priori per target.

**Falsifiable claim.** At identical information, SONDE-HX beats GBM-hourly by ≥ 0.01 mean CRPS skill over the 5 leads
for at least one of {T, SC, DO} on held-out sites. GBM-hourly gets the same hourly context as a fixed, a-priori feature
set: last value, value at the same hour of the issue day and the day before, 24-h mean/min/max, 6-h slope, diel
amplitude, the disaggregated NWP at the target hour, the daily NWP fields, statics and missingness flags.

What it carries that a per-lead tree cannot:
1. A learned estimate of the site's **current diel regime** from the raw 336-h multivariate sequence: amplitude, phase,
   overnight decline and morning rise.
2. **One decoder state integrated through an hourly-resolved forecast trajectory**, so the diel response to tomorrow's
   radiation and heat is coupled across leads and variables (T → DO saturation and metabolism; Q → SC).
3. Per-lead trees see only hand-chosen summaries, one lead at a time.

**Ablations that switch each novelty off** (1 seed, fold 0, counted as configurations):
- A1: no hourly hindcast;
- A2: **no hourly decoder** (daily-resolution decoder with an hour-of-day readout);
- A3: single-task;
- A4: no NWP (past-weather mode).

Selection is among {C1 base, C2 hidden 384/192} only. If A2 or R-NH-hourly comes within 0.002 of the selected
configuration, there is no novelty claim (kill K-1).

**Data, within the disk cap.**
- **Hourly-tier expansion (the large-sample lever):**
  - USGS IV for the 1,406 train/val-role split sites missing from the hourly tier: T +1,084 / +216, SC +471 / +115,
    DO +125 / +27, turbidity +120 / +12 (train / val);
  - ≈ 12,600 site-years, **≤ 2023-09-30 only**, test-role and every reserved site refused through `reserved.py`.
- **Pull and storage:**
  - the original 757-site pull (11,191 site-years) took 8.8 h, so expect about 10 h network time at October rates;
  - **time-critical:** `scripts/data/download_usgs_iv.py` [R] records that the legacy NWIS IV service has been slowed
    since 2026-11-16 and is decommissioned on **2027-02-22** [U: not re-checked today]. Plan for 2–5× the October time
    and pull in December. The fallback after that date is the USGS Water Data OGC API (endpoint and quota [U]);
  - raw is streamed and deleted per site (≤ 5 GB on disk at once);
  - **≈ 2 GB kept** in a NEW snapshot directory, built by the existing hourly builder, with a content-hash manifest
    (D-10).
- **Disk budget.**
  - M1 kept total ≈ 2.3 → 4.3 GB (cap 10 GB).
  - Free space is 142 GB today, so it stays above the 60 GB floor.
  - Recommended: clean superseded M1 run folders (53 GB in `sentinel_runs/sonde`), after the lead OKs a list.
- **NWP:** the GEFS c00 points already on disk (train, val and new sites). The new-site set covers **all 729 sites**,
  2007-10..2019-12 (147 months) and 2020-09..2025-09 (61 months), checked today by site counts (weather only). Issues
  in the GEFSv11 gap (2020-01-01..2020-09-22) are past-weather mode for every model (V05). The Open-Meteo GFS archive is **not** a
  model input (191-day train overlap, temperature only, no new-site pull). It is used as a weather-only check of the
  GEFS operational extraction and bias map on the val block (no WQ target).
- **Training years (ruling N-3).**
  - CV trains in-fold sites × WY2008–2023 and scores out-of-fold sites (a spatial CV, matching the spatial hold-out of
    the test).
  - The final fit uses all train+val-role sites × WY2008–2023.
  - This adds WY2022–23, the most recent years and two more years of *operational* GEFS for stage 2.
  - It amends L3 for this track only. Alternative: keep L3 (train block only).

**Unseen test block: existing reservation.** The locked new-site block, hourly IV values (stamped M1-H; one look with
M1-N under R4).
- **M1-H3 family:** hourly-IV DO (stamped primary) plus **T and SC added before any M1-H result**.
- Leads {6, 12, 24, 48, 72} h. Lower bound > 0 at every lead, in each of 3 seeds, vs the worst case over all references;
  **Holm over 3**.
- Each variable is confirmatory only if ≥ 10 HUC4 have scorable +72 h rows (all three pass by counts).
- Practical reasons, stated now:
  - T: hourly thermal-stress peaks;
  - SC: the acute chloride criterion is a 1-h average (`docs/research/09` [R]);
  - DO: night-time minima.
- This choice is **power-motivated from counts, not result-motivated**. No M1-H or hourly result exists.

| Variable | Sites / HUC4 (counts) | MDE (CRPS skill) | S-T sites / HUC4 | S-T MDE |
|---|---|---|---|---|
| Hourly T | 278 / 73 | ≈ 0.010 | 182 / 57 | ≈ 0.012 |
| Hourly SC | 263 / 66 | ≈ 0.011 | 174 / 55 | ≈ 0.012 |
| Hourly DO | 118 / 50 (amendment projection 195 / 60) | ≈ 0.014–0.015 | 77 / 38 | ≈ 0.018 |
| (secondary) hourly turbidity | 116 / 38 | ≈ 0.016–0.018 | 78 / 30 | — |

For scale, the largest real learned-model margin M1 has seen on val is SC +0.011 to +0.017 (§1.2). The MDE is in the
range of plausible effects, not far below it.

**Comparators: the worst case over all is binding.**
- Naive: hourly persistence, diel persistence, hourly climatology (stamped).
- **GBM-hourly:** quantile LightGBM Q19, full rows, GPU (rulings G-2 / G-6 carried over); LS and Q as tuning
  configurations; features fixed a priori.
- LSTM-hourly (multi-site, same inputs).
- **R-NH-hourly**, the strongest published design: a Nearing et al. 2024 hindcast → forecast hand-off with a 72-h
  hourly forecast branch, single-target, CMAL head. Our re-implementation is `nets.RNH`. A one-fold equivalence check
  runs it against NeuralHydrology's `HandoffForecastLSTM` (§4.5).
- **MF-LSTM-NWP** (new, from §4): the published multi-frequency LSTM (Acuña Espinoza et al. 2025, Hy2DL code). It gets
  the same daily + hourly inputs and NWP, single-target. It is the published analogue of SONDE-HX's multi-resolution
  hindcast, so SONDE-HX must beat both published designs.
- If the USGS release of Zwart et al. 2023 contains code, its LSTM + EnKF variant also runs, for temperature only
  (§4.5).
- Chronos-2 ZS uni and multi, and **Chronos-2-cov ZS** (NWP as known-future covariates).
- Tuning parity: every learned reference gets as many configurations as the candidate's selectable set (2), plus
  GBM Q / LS.
- The matched ensemble control belongs to P2.

**Config cap, compute, ETA.**
- Candidate: 2 selectable configurations + 4 ablations; ≤ 6 counted.
- 3-fold basin-group CV over train+val roles (pre-declared; all arms alike).

| Item | GPU-h |
|---|---|
| SONDE-HX C1/C2 × 3 folds (stage 1 + 2, ≈ 0.7 h each) + A1–A4 fold 0 + 3 final seeds | ≈ 10 |
| R-NH-hourly 3 targets × 2 configs × 3 folds + 3 final seeds | ≈ 11 |
| LSTM-hourly, same | ≈ 7 |
| GBM-hourly Q19: 3 variables × 5 leads × 19 levels × (3 folds + final), ≈ 2.5 min per booster on GPU; + LS | ≈ 50 |
| Chronos-2 ZS / cov predictions (out-of-fold + look) | ≈ 6 |
| MF-LSTM-NWP: 3 targets × 2 configs × 3 folds + 3 final seeds | ≈ 6 |
| R-NH official-code equivalence check (one daily fold, separate environment) | ≈ 2 |
| (conditional) Zwart-style LSTM + EnKF temperature reference | ≈ 4 |
| Look predictions | ≈ 4 |
| Contingency 15 % | ≈ 15 |
| **Total** | **≈ 115 (90–150)** |

- CPU ≈ 30 h: IV pull ≈ 10 (network-bound, 1 job), hourly build ≈ 5, GEFS disaggregation ≈ 1, data preparation ≈ 10,
  scoring ≈ 3.
- **Wall clock ≈ 4–5 weeks** (look about mid-January 2027), dominated by GPU contention:
  - amendment and stamp 2–3 d;
  - pull and build 2 d (data build is allowed before the stamp, counts only);
  - code and tests 3–4 d;
  - fold 0 1–2 d;
  - remaining CV 3–6 d;
  - finals 2 d;
  - rehearsal, pre-test review and freeze 4–5 d;
  - look 1 d.

**Kill criteria (pre-declared).**
- **K-D (data):** > 5 % site failures, > 4 GB kept, or > 48 h projected → stop and report.
- **K-0 (fold-0 stop):** after fold 0 of SONDE-HX C1 and GBM-hourly Q19, if SONDE-HX's out-of-fold mean CRPS skill vs
  GBM-hourly over the 5 leads is < 0.005 for **all** of T, SC and DO, stop the program. That is about 17 GPU-h spent.
  Report the result.
- **K-1 (novelty):** A2 or R-NH-hourly within 0.002 of the selected configuration → no novelty claim; the lead decides
  whether to look.
- **K-2 (viability):** no freeze unless the out-of-fold CI vs the worst-case reference excludes 0 at ≥ 4 of 5 leads for
  ≥ 1 variable. This is a go/no-go for spending the look; it does not change the test.
- **K-3 (compute):** > 170 GPU-h (1.5× budget) → stop and ask.

**P(label) ≈ 0.15 (0.08–0.25).**
- For:
  - adequate power (MDE about 0.010–0.015);
  - a sub-daily task with real NWP information that no M1 model has used yet, and no published multi-site
    competitor (§4.4);
  - 1.4–3.7× more hourly training sites, on exactly the axis (number of sites) where the LSTM-over-boosting gap grows
    (Gauch 2021, §4.2);
  - three per-variable chances under Holm.
- Against:
  - the every-lead rule includes +6 h, where persistence is strong;
  - the worst case over about 11 references includes R-NH-hourly and MF-LSTM-NWP, which share most of the design;
  - every daily val comparison at matched inputs tied;
  - M6, Lite and M3 closed round v2 with no label;
  - the step-1 answer is unknown.

### P2 (rank 2, add-on to P1). E2-H: CV-weighted ensemble with a fine-tuned Chronos-2-cov member, and the matched X8 control

- **Members:**
  - SONDE-HX (3 seeds);
  - **Chronos-2 fine-tuned with NWP as known-future covariates and co-located variables as group members** (LoRA,
    fp16, inner-train early stopping, which fixes W7).

  The fine-tuned Chronos is a published model and is a member, not a novelty claim.
- **Weights:** non-negative CRPS-optimal weights per variable × lead block, on out-of-fold predictions, cross-fitted
  as in amendment §2h. **E2-H-B** applies the identical rule to the baseline-only members: GBM-hourly, R-NH-hourly,
  LSTM-hourly and Chronos-2-cov ZS.
- **What a GBM lacks:** pretraining priors and in-context adaptation (TSFM), on top of P1's sub-daily state.
- **Evidence:** fine-tuned Chronos was the *only* source of a margin over the baseline ensemble on val (SC +0.011 to
  +0.017, §1.2).
- **Ablation:** E2-H without the Chronos member.
- **Compute:** Chronos-2-cov FT, 2 configs (LoRA r = 16; full FT with small batch) × 3 folds × ≈ 1 h + 3 seeds × 1.2 h
  ≈ 10 GPU-h; weights on CPU. **≈ 12 GPU-h**, VRAM ≤ 6 GB to be measured in the smoke run [U].
- **Kill:**
  - the FT out-of-fold result fails to beat Chronos-2-cov ZS by ≥ 0.005 on every variable → drop the member;
  - E2-H cross-fitted out-of-fold ≤ E2-H-B + 0.002 → drop E2-H.
- **P(label credited) ≈ +0.03–0.05 over P1** (correlated with P1). Same block, family and look as P1; the candidate rule
  is amendment §2h (choose E2-H only if it beats SONDE-HX by > 0.002 cross-fitted).

### P3 (rank 3, blocked). M1-GB-H: hourly DO / T transfer to England (EA), zero-shot

- **Block:** the approved M1 EA allocation, drawn after M6 freezes `hydromet_ea_split.json` → `sonde_ea_split.json`
  (seeded hash, ≤ 20 % of non-M6-test groups, pre-2023-10-01).
- **Practical reason:** a new country and operator network, with sewage-impacted waters.
- **Models:** the *frozen* P1 models and references, unchanged (US-trained, zero-shot); past-weather mode for all
  models, because there are no GEFS points for GB. A GB GEFS extraction is optional: ≈ 0.6 TB streamed, about 8 h, a
  new ruling.
- **Power:** unknown until the draw. With ≥ 40 groups, MDE ≈ 0.016–0.02.
- **Compute:** ≈ 5 GPU-h (predictions) + CPU to build hourly EA tables from M6's readings.
- **Kill:** < 10 M1-test groups with hourly DO → descriptive.
- **P(label) ≈ 0.05–0.10.** Domain shift hurts every model; EA quality is mostly "Unchecked" [R01].
- **Dependencies:** M6's split freeze, an M1-GB protocol section, and an EA-rule-3 training option (adding EA training
  data would refit every model; not proposed now).

### P4 (rank 4). Daily line (round-v2 completion): finish step 1, stop the daily CV

- **Step 1:** relaunch the stamped command (D-6). ≈ 0.3 GPU-h + 0.5 CPU-h.
- **Pre-declared continuation rule.** This is a GPU-allocation rule, not a bar, written into the round-3 amendment
  before the number is read. Continue a daily SONDE-HF CV only if the stamped step-1 statistic is **≥ 0.02 for
  temperature**, the only primary variable with both ≥ 40 HUC4 and NWP headroom.
- **Otherwise** stop:
  - the daily SONDE-HF CV;
  - the GBM-NWP / PF-GBM CV (≈ 240 GPU-h);
  - PhiDA-Lite;
  - Chronos-2-NWP (daily).
- **M1-N options, the lead's choice:**
  - (a) Score M1-N in the joint look with SONDE-HX's **DV-trained daily heads** as the frozen candidate. The full v0.6
    reference set is fitted once at its mandatory configurations (GBM-NWP / PF-GBM Q19, R-NH R1), ≈ 60 GPU-h.
    P ≈ 0.03–0.05.
  - (b) Defer M1-N, unspent. Per R4's logic a later M1-N result on the block would then be descriptive.
- **P(label) for the daily M1-N primary ≈ 0.03–0.05** with any model, for the power reasons in §5.

### Pending round-v2 arms: continue or kill

| Arm | Recommendation | Why |
|---|---|---|
| Step 1 | **Continue** (finish) | Stamped; ≈ 95 % done; answers the information-use question cheaply |
| R-NH (daily), GBM-NWP / PF-GBM daily CV | **Kill the CV** unless P4's rule passes | ≈ 240 GPU-h for a P ≈ 0.03–0.05 track; mandatory-configuration fits only under P4 (a) |
| SONDE-HF daily C1–C5 | **Fold into SONDE-HX** (its daily heads) | Same code; one network serves both tracks |
| E2 / E2-B (daily) | Kill; replaced by E2-H / E2-H-B | — |
| PhiDA-Lite | **Kill** | Gate C3 targets exactly the checks Sim failed (0.56–0.72; 0.30–0.71; GPP ρ 0.51); M6's physics-DO head gave no gain; ≈ 11–20 GPU-h better spent on P1 |
| Chronos-2-NWP (daily) | Kill; the TSFM moves to P2 (hourly) | — |
| M1-SP StreamPULSE | **Park** | Low power, download plus lock-on-download work, heterogeneous QC |
| H-3 strata | Keep as secondary cells in M1-H3 | Free |
| EW-H1h / EW-v3-N | Descriptive, from M1-H3 trajectories | R5; IV-rule outcome |
| GEFS members p01–p04 | Not requested | About 8 h streaming and < 0.5 GB each, but no evidence of material gain under parity |
| Live trial | On the user's hold | — |

---

## 7. Needs (decisions from the lead or the user)

| # | Decision | Default I propose |
|---|---|---|
| N-1 | Adopt **M1-H3**: add hourly-IV T and SC to M1-H's confirmatory family, Holm m = 3, before any M1-H result | Yes. Stated as power-motivated from counts. |
| N-2 | **Hourly-tier expansion pull**: 1,406 train/val-role sites, ≤ 2023-09-30, ≈ 12,600 site-years, ≈ 10 h at October rates (2–5× under the announced slowdown), ≈ 2 GB kept, raw streamed and deleted, `reserved.py` enforced. **Time-critical:** the legacy IV service is decommissioned on 2027-02-22 (per the repo downloader [R]; [U] today). Probe one site first. Data builds are allowed before the stamp, so this can start on approval. | Approve now |
| N-3 | Round-3 CV for the hourly track: 3-fold basin-group CV over train+val roles; in-fold training on WY2008–2023 (amends L3 for this track); final fit on all train+val sites × WY2008–2023; archived forecasts in every out-of-fold step | Approve, or keep L3 |
| N-4 | GBM-hourly recipe: Q19 full rows on GPU (G-2 / G-6 carried over) + Q / LS; feature list fixed in the amendment | Approve |
| N-5 | Daily line: kill per §6 table; P4 continuation rule; M1-N option (a) or (b) | Rule as proposed; (b) unless GPUs are idle |
| N-6 | **Order:** stamp the round-3 amendment *before* step 1's forecast/eval is run, so no round-3 choice depends on its number | Approve |
| N-7 | Shared code: D-1 same-sensor mask (in `sentinel/data` or M1-local); hourly-builder reuse into a new snapshot (frozen tiers untouched) | Lead OK |
| N-8 | Lead-only actions: D-2 / D-3 RESULTS.md entries; D-8 confirmation; D-9 chmod 0444 and the new-site GEFS directory; D-11 disclosure addendum | — |
| N-9 | M6 coordination: EA split freeze date (P3) | Ask M6 |
| N-10 | Original-track Test-A: freeze and run report-only (12 jobs, 15 GB), or park, given D-11 | Park until GPUs are idle |
| N-11 | Disk: approve deletion of a listed set of superseded M1 run folders (53 GB now in `sentinel_runs/sonde`), never pinned artifacts | Approve after review of the list |
| N-12 | Open-Meteo: no further pull. A new-site GFS pull (≈ 2–3 weeks under the 60 % shared budget) would only restore a "GFS-only" cell. | No pull |
| N-13 | Novelty check `docs/novelty_checks/sonde_hx_<date>.md` before the stamp, **re-running the keyword searches** that the exhausted budget cut short (§4) | M1 writes it in phase 2 |
| N-14 | A separate conda environment (< 1 GB) for NeuralHydrology (BSD-3) and Hy2DL (licence [U]), for the R-NH equivalence check and the MF-LSTM reference. `sentinel2` is not modified. Also: whether MF²LSTM (in discussion) and Chronos-3 ZS (released 2026-12-06) must join the reference set. | Approve the environment; MF²LSTM and Chronos-3 at the lead's discretion |

No licence or download over 1 GB of *kept* data is requested. N-2 streams about 7–8 GB transiently (USGS public
domain).
