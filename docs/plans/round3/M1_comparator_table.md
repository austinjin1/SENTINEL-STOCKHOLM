# M1 SENTINEL-Sonde, round 3: comparator table for track M1-H3

Written 2026-12-08 by the M1 workstream, before any CV fit or candidate number.

**Sources:**
- `sonde_round3_amendment.md` §2.7, §4 and §8;
- the route file;
- lead rulings 02 (S2-2, S2-3), 03 (S3-2) and 04 (S4-1, S4-2).

**Scope:** the three confirmatory cells are hourly water temperature (SOTA route), specific conductance and dissolved
oxygen (first-in-class routes). Leads are +6, 12, 24, 48 and 72 h.

**How each reference is compared:**
- **CRPS:** the median per-site CRPS skill (the confirmatory statistic of §2.3) against every compared reference,
  worst case binding (§2.7). Pooled skill enters only through §2.3's same-sign rule.
- **Point:** MAE and RMSE of the candidate's median against the reference's point forecast. CRPS and the interval
  metrics are "not applicable" (S2-2).

| Reference | Configurations | Temperature | SC | DO | How compared |
|---|---|---|---|---|---|
| GBM-hourly (§4.1) | Q19 (mandatory), Q, LS | compared | compared | compared | CRPS |
| R-NH-hourly (§4.3; our R-NH form wins the §4.6 check by 4.3 %) | R1, R2 | compared | compared | compared | CRPS |
| LSTM-hourly (§4.2; 14-day daily context accepted, S3-3) | L1, L2 | compared | compared | compared | CRPS |
| MF-LSTM-NWP (§4.4; Hy2DL's `MF2LSTM`) | M1, M2 | compared | compared | compared | CRPS |
| Chronos-2 zero-shot (§4.5) | uni, multi, cov | compared | compared | compared | CRPS |
| Padrón et al. 2025 TFT, re-implemented (PyTorch Forecasting class) | P1, P2 | compared | **not compared, reason: cost; the published TFT is a stream-temperature method** (S4-2) | **not compared, reason: cost; the published TFT is a stream-temperature method** (S4-2) | CRPS (quantiles mapped to 19 levels) |
| Padrón et al. 2025 RNN-ED (PyTorch Forecasting `RecurrentNetwork`, MAE) | P1, P2 | compared | compared | compared | point only: MAE, RMSE; CRPS and intervals "not applicable" (S2-2) |
| E2-H-B (§8) | the E2-H weighting variant | only if E2-H becomes the candidate | same | same | CRPS |
| Diel persistence | (fixed) | the selection reference (§3.4) | same | same | not a comparator |

**Padrón training (both models):**
- the paper's recipe: batch 64, 30 batches per epoch, ≤ 200 epochs, patience 60, fp32 (S4-3);
- early stopping on ONE validation year, WY2023, on the paper's calendar: 23 issue dates (S4-1);
- the stage-2 GEFS fine-tune kept, with the better stage chosen on the arm's own early-stopping rows (S3-2);
- P2 = Table S2's tuned values with capacity at the top of its search range.

**Claim wording (S3-2):** "Padrón et al. 2025 TFT / RNN-ED, trained with the paper's recipe, plus the stage-2 GEFS
fine-tune every arm receives when it improves the arm's early-stopping score."
