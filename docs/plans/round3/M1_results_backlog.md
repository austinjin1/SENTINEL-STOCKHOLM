# M1 SENTINEL-Sonde: RESULTS.md backlog (A9), draft for the lead to merge

**Written:** 2026-12-07 by the M1 workstream (AI-assisted), under `LEAD_RULINGS_ROUND3_20261207.md` A9 (review W1/W2).

**Rules followed:**
- Every number below is a value stored in the registry row whose id follows it, rounded as shown.
- **No new number is introduced.**
- Items with no registry row are listed as such, without numbers.
- Entries are written to be pasted into RESULTS.md's running commentary in date order; the lead edits RESULTS.md.

---

## B-1. Correction to the 2026-10-25 "M1 cycle 1" entry (RESULTS.md line 37; review W2a)

Proposed text, appended as a dated correction (the original line stays, struck through or annotated as the lead
prefers):

> **2026-12-07 — Correction to the 2026-10-25 M1 cycle-1 entry.**
> - That entry says the cycle-1 ensemble beats every reference for temperature, DO, SC and turbidity, and that the
>   baseline-ensemble control was "pending". The control had in fact been in the registry since 2026-10-25.
> - **Medians, all val sites, h = 1:**
>   - temperature: control3 (`control3_gbmw_lstm_zsmulti`) 0.0928 (`8d4cffb3bdc5`) vs SENTINEL ens3 s0 0.0824
>     (`eaacde3510e1`);
>   - DO-min: control3 0.1052 (`b9f544690a64`) vs ens3 s0 0.0972 (`1c1d85d6cfed`).
> - **Paired SENTINEL − control3, h = 1, all sites:**
>   - temperature: −0.0219 [−0.0245, −0.0188] (s0, `d6ea9646f939`), −0.0176 (s1, `788a6243d4e4`), −0.0147 (s2,
>     `8e52be578cdc`);
>   - DO-min: −0.0136 [−0.0201, −0.0075] (s0, `cd807123a53a`), −0.0078 (s1, `6e5a00241e50`), −0.0091 (s2,
>     `c35babf98961`).
> - The cycle-1 margin for temperature, DO and turbidity is therefore an **ensembling effect**, and its attribution to
>   SENTINEL is withdrawn. Per the 2026-11-24 review (W2a), only SC, pH and nitrate at h ≥ 3 are positive against
>   control3.

## B-2. M1 cycles 2–3: the weighted ensemble ens3w and its strict control (val; selection-biased)

> **2026-11-08 — M1 SENTINEL-Sonde cycles 2–3 (VAL; selected on val; Chronos-2 fine-tune checkpoints selected on
> scored val rows, review W7).**
> - The candidate is **ens3w**: Chronos-2-FT + LSTM-weather + zero-shot Chronos-2 multi, equal weights. The strict
>   control is control3w: GBM-w + LSTM-w + zero-shot Chronos-2 multi.
> - **Against damped anomaly**, temperature h1, all sites: 0.090 [0.074, 0.106] (`c4b10cd24bc7`).
> - **Against the strict control control3w:**
>   - temperature h1: −0.015 [−0.019, −0.012] on all sites (`a529b47641be`); −0.014 on val-role sites
>     (`d1f0dd7006b5`);
>   - SC, val-role, h1 / h3 / h7: +0.013 [0.010, 0.027] (`4fe98c6e859d`), +0.017 [0.014, 0.035] (`1d2577fd3fca`),
>     +0.012 [0.009, 0.027] (`4f5dccb64092`);
>   - DO-min h1, val-role: −0.004 [−0.025, 0.013] (`cdb6ac64325b`);
>   - DO-mean h3, all sites: +0.007 [0.001, 0.010] (`0d593f3ea245`).
> - The pre-registered bar (≥ 3 of 5 variables, CI > 0 at every h ∈ {1, 2, 3, 5, 7}) is **not met** on the val-role
>   cell. The only margin over the strict control is SC.
> - Freeze candidate `sonde_m1_freeze_candidate.json`: prepared, never frozen.

## B-3. N-b virtual sensing (val, 2026-10-25)

> **2026-10-25 — M1 N-b virtual sensing (VAL).** The target is predicted from co-located sensors, discharge, weather
> and catchment attributes, with no target history.
> - **Median per-site KGE, GBM:** temperature 0.855 (`1d02960385e5`), DO mean 0.86 (`30a1df3e8860`), DO min 0.827
>   (`a40a1304ecaf`), SC −0.303 (`d21bb4ac12ec`).
> - **LSTM minus GBM:**
>   - temperature −0.015 [−0.032, −0.010] (`a4cf7de653af`);
>   - DO mean −0.021 [−0.113, 0.065] (`30433d4b6c9b`);
>   - DO min −0.021 [−0.239, −0.014] (`544cc8cea518`);
>   - SC −0.103 [−0.243, 0.061] (`fa979784bf21`).
> - **The GBM is not beaten.**

## B-4. The IV-derived daily rule failed, and option (i) applied (2026-11-10)

> **2026-11-10 — M1-N / EW-v3-N: the IV-derived daily rule failed its pre-specified acceptance.**
> - **Validation** on 54 train-role sites, train block: daily DO-min within 0.1 mg/L on 0.9413 of common days
>   (`810e9dd4499e`), against the required 0.99.
> - **Revision split** frozen first: 428 sites (`8b6ddc9eb7e7`); v2, 403 sites (`79e89b36cdb9`).
> - **Development half:**
>   - v0 0.9639 (`11d2f095f83c`);
>   - R1 0.9761 (`283bfabab4f1`);
>   - R2 0.9629 (`a564b83a892e`);
>   - R3 0.9761 (`1af73d6885a2`).
>
>   No variant met both pre-specified criteria. The onset-Jaccard values are in `m1n_protocol.md` §2c and are not
>   registry rows.
> - **Consequence:** no confirmation was run, and option (i) applied automatically. EW-v3-N H1 is
>   **non-confirmatory**; the M1-N primary uses DV-based sites; IV-only sites form a descriptive cell.

## B-5. M1-N / EW-v3-N pre-registration (2026-11-09/10; no result)

> **2026-11-09/10 — M1-N and EW-v3-N pre-registered on a locked new-site block. No look yet.**
> - Block: 729 USGS sites outside every v2 split; list sha `6200a77c…`; primary population 644 after the 85-site
>   hard-exposure tier; content pin `e615a10c…`.
> - Protocol snapshot rows: `3abd1e26a883`, `c8ad2b769543`, `54e6dd711dda`, `8c6abf77e676`, `e24f41042cef`,
>   `24ef8d1cc055`, `1aac08c1ad24`, `36848320a4c1`, `aa728159c875`, `60b658f94255`.

## B-6. Architecture round v2 (2026-11-10 to 11-14): stamped, no validation number produced

> **2026-11-10/14 — M1 architecture round v2.**
> - **What was stamped:** the M1-N v0.6, M1-H, M1-SP and forcing-strata amendment, with rulings R1–R5. Stamp rows:
>   `2921bb1ca000`; then the consolidated deviations and follow-ups, `98a9e9cd0bc3`, `783c8a26cdff`, `00643e95cffb`.
>   GBM ruling `6cad67b32813`. Configuration declaration `84be614c7220`.
> - **GEFSv12 c00 pilot:** extraction check, max absolute difference 0.0 (`5703f2e38261`); projected kept size 0.486 GB
>   (`feabf52e40b7`); projected wall-clock 8.41 h (`4a113b2e3d00`); throughput and size rows `2bd9865850f6`,
>   `0d716e3078c4`, `6c3eefc03986`, `378856f8acaa`.
> - **Leakage:** a validation-block statistic entering training inputs (F-03) was fixed before any fit. Blanked-input
>   counts: `757f077897e3`.
> - **Step 1** (SONDE-HF vs GBM-NWP information-use test, train-role sites × train block):
>   - the SONDE-HF fit finished 2026-11-12;
>   - all GBM boosters were fitted (GPU-hours 1.763, `aa2eae6f2a99`, and 1.756, `f7a55e43727a`);
>   - the run stopped on 2026-11-14, before the GBM forecast and the evaluation.
>   - **No step-1 number exists.** Under the round-3 ruling (B/M1) it is evaluated only after the round-3 amendment is
>     stamped.
> - **No validation number exists on any round-v2 arm.**

## B-7. Original-track Test-A look: not run; exposure

> **M1 original-track Test-A (test-role sites × WY2024–25): no look has been run.** No `FREEZE_sonde.json`; 0
> `sonde_m1_testA_score` rows. It is report-only by ruling. Two other spent looks scored labels in that cell:
> - **EW-v2 Test-A** (claim `cf8a1398e36f`; H1 hypoxia 43 onsets, `35d99a4e05c0`; H2 9, `7d52c4b1fcf6`; H4 9,
>   `f895a51e5abd`);
> - **M6 `M6/test`** (claim `edab81ab9552`; its score rows' n fields: temperature 333 sites, 7-DADMax 330, DO mean 178,
>   DO min 185, SC 232, turbidity 63, nitrate 32).
>
> Details: `docs/preregistration/sonde_round3_amendment.md` §11.

## B-8. Values quoted in RESULTS.md that have no registry row (review W3)

The EW-v2 descriptive values in the existing Test-A entry have **no registry row**:
- alarm-days per 30 days;
- share of sites over budget;
- share of time in alarm;
- POD at ≥ 24 h;
- placebo POD and its difference;
- climatology POD;
- the tier CIs.

They will be registered append-only by a script that reads the sealed `event_scores.csv` (plan D-4). Until then, the
lead may mark them in RESULTS.md as "not yet registered". This backlog adds no number for them.

## B-9. Round 3 (2026-12-07): plan, GO, amendment draft, data (no result)

> **2026-12-07 — M1 round 3.**
> - Plan: `docs/plans/round3/M1_round3_plan.md`. Lead rulings: `docs/plans/round3/LEAD_RULINGS_ROUND3_20261207.md`
>   §B. SONDE-HX is GO; the Chronos-2 member ensemble is GO as a secondary arm; PhiDA-Lite and the daily Chronos-2-NWP
>   arm are killed; StreamPULSE is parked.
> - Amendment draft: `docs/preregistration/sonde_round3_amendment.md`, awaiting the stamp.
> - Data:
>   - an hourly-tier expansion pull for 1,458 train/val-role sites, ≤ 2023-09-30, started 2026-12-07;
>   - the separate environment `sentinel_nh` (NeuralHydrology 1.13.0) built.
> - **No round-3 result exists.**

## B-10. Step 1 of architecture round v2: NEGATIVE for the round-2 daily model (completed 2026-12-08; lead rulings 02, S2-5)

- **Result.** SONDE-HF C1 against GBM-NWP Q19 on the stamped step-1 fold (held-out train-role sites, issue ≥ 2015-10-01,
  perfect-prog product, horizons 3, 5 and 7 d). Median per-site CRPS skill:

  | Variable | Mean over horizons | 95 % site bootstrap | Registry row | Sites |
  |---|---|---|---|---|
  | Temperature | −0.099 | [−0.115, −0.078] | `16a556cb6488` | 204 |
  | DO | −0.109 | [−0.139, −0.081] | `e970812bf0fb` | 63 |

  - The per-horizon values are −0.097 / −0.100 / −0.102 for temperature and −0.117 / −0.112 / −0.097 for DO.
  - The bootstrap reading rule `191e2c57…` gives "comfortably outside" the threshold for both variables, with
    0 resamples ≥ 0.01. Copy: `sentinel_runs/sonde/round3/step1/bootstrap_step1_statistic_20261208.json`,
    sha256 `7b30ed8c…`.
- **Decision (stamped V06 rule):** DO NOT BUILD PhiDA-Lite or Chronos-2-NWP. That consequence is superseded by
  amendment §10. The daily CV stops (§9).
- **Deviation D-S1** (row `928a878c9405`, accepted):
  - the GBM forecasts only climatology-usable rows: 177,667 unscored rows became NaN, row `2a99e0d8e58a`;
  - it changed no scored row (0 rows without a forecast at every variable × horizon).
- **Wording:** "negative result for the round-2 daily model". The daily SONDE-HF does not beat the tuned GBM-NWP at
  1–7 d, by about 10 %.
