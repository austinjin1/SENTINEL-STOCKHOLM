# M1 SENTINEL-Sonde: round-4 plan (DRAFT, development only)

**Written by** the M1 workstream agent (AI-assisted), 2026-12-15, on the lead's instruction. Status: draft for
independent review and the lead's stamp. Nothing here is confirmatory until stamped. Round 3 closed when S-1 fired;
see `docs/preregistration/sonde_round3_deviations_close_20261215.md`.

## 1. Where round 3 left us

S-1 (amendment §7) fired on fold 1. The S-1 statistic for SONDE-HX C1 against the tuned hourly GBM (GBM-hourly Q19)
was:
- temperature: −0.1396 (row `46e0308b51c8`);
- specific conductance: −0.0821 (row `457d184a5b32`);
- DO: −0.0449 (row `a81eae81b9ec`).

**The tuned GBM beat our deep model on all three variables.** Round 4 starts from that fact, not from SONDE-HX.

## 2. Diagnosis (fold-1 out-of-fold, development data)

**Scripts:** `scripts/eval/sonde_r4_diag_gbm_vs_hx.py` and `scripts/eval/sonde_r4_diag_blend.py`.
- They read existing out-of-fold files and Chronos per-site files only, and use the S-1 scorer (plausible clip,
  back-transform, pinball CRPS on common rows).
- Tables are in `sentinel_runs/sonde/round4_dev/diag_fold1/`.
- These were unregistered development runs, made before any round-4 code pin. The first round-4 action (§7) re-runs
  them under a pin.

Median per-site CRPS skill against GBM Q19 (positive = better than the GBM):

| Var | Lead (h) | SONDE-HX C1 | Chronos-2 ZS uni | Chronos-2 ZS cov | Equal-weight GBM+Chronos-cov quantile average |
|---|---|---|---|---|---|
| Temp | 6 / 12 / 24 / 48 / 72 | −.147 / −.070 / −.135 / −.169 / −.180 | +.257 / +.116 / −.270 / −.513 / −.640 | +.226 / +.126 / −.196 / −.347 / −.446 | +.225 / +.175 / +.009 / −.036 / −.070 |
| SC | 6 / 12 / 24 / 48 / 72 | −.158 / −.104 / −.054 / −.048 / −.047 | +.316 / +.220 / +.051 / +.018 / −.017 | +.285 / +.172 / −.004 / −.048 / −.093 | +.221 / +.165 / +.067 / +.050 / +.044 |
| DO | 6 / 12 / 24 / 48 / 72 | −.044 / +.021 / −.060 / −.068 / −.071 | +.353 / +.223 / +.001 / −.062 / −.121 | +.305 / +.219 / −.023 / −.073 / −.128 | +.262 / +.204 / +.055 / +.042 / +.032 |

**Findings:**
1. **Two regimes.**
   - At 6–12 h, zero-shot Chronos-2 beats the GBM clearly (+0.12 to +0.35) for every variable. The recent hourly
     trajectory dominates there, and a foundation model reads it better than lagged tabular features do.
   - At 24–72 h the GBM wins, most of all for temperature (Chronos −0.20 to −0.74). The weather forecast dominates
     there, and the GBM uses the GEFS forcing directly.
2. **SONDE-HX C1 is dominated in both regimes.**
   - It is worse than the GBM at every temperature lead.
   - Temperature is worst in the transition seasons (MAM −0.19, SON −0.22; JJA −0.06).
   - It is not rescued by site type or catchment size. ST-TS (tidal) SC, at +0.05 with 40 sites, is the only stratum of
     more than one site with positive median skill.
   - Our deep architecture used both information sources worse than a specialist for each.
3. **Calibration is not the gap.** The 5–95 % coverage is 0.83–0.90 for the GBM, 0.83–0.90 for SONDE-HX and
   0.83–0.91 for Chronos-2. All are slightly under-dispersed at long leads.
4. **Even an unfitted average helps.**
   - The equal-weight quantile average (Vincentization) of the GBM and Chronos-2-cov beats the GBM at every lead for
     SC and DO (+0.03 to +0.26), and for temperature up to 24 h.
   - It loses at temperature 48/72 h (−0.04 / −0.07).
   - A lead-wise, learned combination should therefore do at least as well as the better member at every lead. This
     is an expectation, not a result, until it is tested on rows not used to choose it.
5. **Stratified tables** (by variable × lead × site type, season, catchment-size tercile) are in the same folder.
   Fold-2 SONDE-HX outputs are available for the same breakdowns. Fold-2 GBM is incomplete.

## 3. Published state of the art

M1's literature helper found these sources. **M1 re-verified each one itself on 2026-12-15**, as the lead required,
against the publisher page, arXiv, Zenodo, Crossref or Europe PMC. Per source, M1 read:
- **Article page:** Padrón 2025, Zwart 2023 (Frontiers), Acuña Espinoza 2025, Feigl 2021.
- **Abstract:** Zwart 2023 (JAWRA, via Crossref), Smith 2024 (Europe PMC), Zhi 2021 (Europe PMC), Chronos-2 (arXiv).
- **Metadata only:** Zhi 2023 (Nature Water, Crossref) and the M5 introduction (IJF, Crossref). No claim below rests
  on their content.
- **The record:** the Zenodo benchmark.

**No peer-reviewed study matches our task:** hourly temperature, SC and DO, many US sites, 6–72 h leads, probabilistic,
NWP-driven. The closest work is daily.

**Temperature (daily max, ensemble-NWP-driven, probabilistic):**
- Padrón et al. 2025, *HESS* 29:1685, doi:10.5194/hess-29-1685-2025 (article page).
  - TFT, 54 Swiss stations, 1–32 d.
  - Mean CRPS 0.70 °C (0.38 °C at 1 d). RNN-ED 0.74, NHITS 0.75, RF 0.80.
- Zwart et al. 2023, *Frontiers in Water* 5, doi:10.3389/frwa.2023.1184992 (article page).
  - LSTM/RGCN with and without an EnKF, **GEFS v12** inputs, 70 upper Delaware River Basin segments, 0–7 d.
  - 1-d validation (2019), mean over models at gauged sites: CRPS 0.83 °C, RMSE 1.49 °C.
  - 90 % coverage 88–90 % at gauged sites; 65–67 % at ungauged sites.
- Zwart et al., *JAWRA* 59(2):317–337, doi:10.1111/1752-1688.13093 (online 2022; abstract).
  - RMSE 1.1–1.4 °C at 1 d and 1.4–1.9 °C at 7 d.
  - 65–82 % of observations inside the 90 % intervals.

**SC:** Smith et al. 2024, *ES&T* 58:18822, doi:10.1021/acs.est.4c05004 (abstract; online October 2024).
- A daily spatial hindcast, not a forecast.
- Random forest beat an RGCN: KGE 0.67 vs 0.64.

**DO:** no published multi-site forecasting baseline at any resolution.
- Zhi et al. 2021, *ES&T* 55:2357, doi:10.1021/acs.est.0c06783 (abstract): LSTM, daily DO, 236 CAMELS-chem basins,
  prediction rather than forecasting. Zhi et al. 2023, *Nature Water* 1:249, doi:10.1038/s44221-023-00038-z: metadata
  only; its title states that temperature outweighs light and flow as the predominant DO driver.

**Architecture:** the MF-LSTM of Acuña Espinoza et al. 2025 (*HESS* 29:1749, doi:10.5194/hess-29-1749-2025) is hourly
streamflow simulation. We implemented it as a comparator in round 3.

**Foundation models:**
- Chronos-2: Ansari et al., arXiv:2510.15821 (abstract only).
- No peer-reviewed Chronos-2 water-quality result was found.
- A Zenodo benchmark record posted 2026-12-06 (doi:10.5281/zenodo.24892361) covers 1–72 h DO, temperature, SC and pH
  at 66 USGS sites. It compares zero-shot foundation models with LSTM, PatchTST, N-HiTS and LightGBM by CRPS. No paper
  or numbers are posted yet. It is the closest prior work; watch it.

**Trees against deep learning:** published evidence that tuned trees match or beat deep models is consistent with our
round 3:
- Feigl et al. 2021, *HESS* 25:2951, doi:10.5194/hess-25-2951-2021 (article page): over 10 Austrian catchments,
  daily, XGBoost and the FNN were each best in 4 of 10; the LSTM was best only in the largest;
- Smith et al. 2024 (abstract): random forest beat an RGCN for SC.
The M5 introduction (Makridakis et al. 2022, *IJF* 38:1279, doi:10.1016/j.ijforecast.2022.04.005) was checked for
metadata only. Its content is not cited here.

**Our own Chronos results.** These are round-3 development data on fold-1 rows: Chronos-2 zero-shot per-site forecasts
for 9 (mode, target) combinations, 34.5 GPU-h (§2).

**The strongest reference, by lead:**
- 6–12 h: Chronos-2 zero-shot (uni or cov);
- 24–72 h: the tuned GBM-hourly Q19;
- for temperature, Padrón's TFT is also implemented and must be run.

## 4. Candidates

Each must beat the strongest reference at every lead (§5).

- **R4-A (primary): a lead-wise stacked quantile combination of GBM-hourly Q19 and Chronos-2 zero-shot (cov and
  uni).**
  - Weights per (variable, lead, quantile) are CRPS-optimal, non-negative, summing to 1, with an optional per-lead
    affine recalibration.
  - Weights are fitted only on each fold's **ES rows** (held out from the GBM fit), never on OOF rows.
  - Members exist for every row: the Chronos per-site files cover all pool sites; the GBM needs ES-row forecasts,
    which the stamped code can produce.
  - Expected margin, from development only: at least the better member at each lead (§2 finding 4).
- **R4-B: GBM-hourly with Chronos-2 features.**
  - The Chronos-2 zero-shot quantiles (or their anomaly against the template) become extra LightGBM inputs, in
    residual form (the target is y minus the Chronos median).
  - This lets the trees use the short-range trajectory signal while keeping the NWP forcing.
  - Chronos inputs come from issue time only, so there is no leakage.
- **R4-C (stretch): Chronos-2 fine-tuned with the NWP covariates** (the round-3 §8 member, not built), then stacked
  as in R4-A.
- **Dropped:** further SONDE-HX tuning as the main line. It lost in both regimes. Its fold-2 outputs remain for
  diagnosis.

## 5. Gates (the bar is not lowered)

- **G-0, development, on folds 1–2 OOF rows (already seen, so development only).**
  - A candidate moves forward only if its median per-site CRPS skill is ≥ +0.02 against the strongest reference at
    every (variable, lead).
  - The strongest reference is the lead-wise maximum over: GBM-hourly Q19; Chronos-2 zero-shot uni, multi and cov;
    Padrón TFT (temperature); MF-LSTM; LSTM-hourly; R-NH; persistence; climatology.
  - The stack's weights must come from ES rows only.
- **G-1, confirmatory, after the lead's stamp, on data not used in rounds 3–4 development.** The lead specifies which:
  a locked time block or reserved sites.
  - The round-3 §2.3 rule carries over unchanged. At every lead (6–72 h), the lower 95 % HUC4-cluster bootstrap bound
    of the median per-site skill is > 0 against **each** reference, and the pooled skill is > 0.
  - 3 seeds where the candidate has any; Holm across the three variables.
  - The worst case over references decides.

## 6. Power and compute

**Power.** The round-3 plan estimated hourly-cell MDEs of about 0.010–0.015 (median per-site skill, HUC4 clusters).
The development margins in §2 at 6–12 h are an order of magnitude larger. At 24–72 h, the needed margin over the GBM
is the hard part: the unfitted average gives +0.03 to +0.07 for SC and DO, and is still negative for temperature at
48/72 h. G-0 tests this before any confirmatory spend.

**Compute (estimates, to be refined in the first development entry):**

| Item | GPU-h |
|---|---|
| R4-A | about 0 GPU (Chronos reused; CPU stacking); GBM ES-row forecasts for folds 1–3, ≤ 15 GPU-h each (entries 23/24 scheduling) |
| R4-B | 3 folds × about 15 GPU-h |
| R4-C | about 60 (Chronos fine-tuning, 3 folds) |
| Confirmatory | about 50 |
| **Total** | **about 200**, inside a round-4 cap the lead sets |

Fold-2/3 GBM needs entry 24 (chunked forecast) and its note-1 fix (a forecast-only booster load) first.

## 7. Process

1. A round-4 development code-pin entry (P3-1), covering the diagnostics, then re-running §2 under it with registered
   development rows. The §2 numbers above are unregistered.
2. Independent review of this plan, then the lead's stamp. Nothing confirmatory before both.
3. Development of R4-A, then R4-B (G-0). R4-C only if R4-A and R4-B fail G-0 at 24–72 h.
4. Mutation tests run only in scratch copies; at most 2 helpers.
