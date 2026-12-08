# M1 SENTINEL-Sonde, round 3: lead rulings 02 (2026-12-08)

**Context.** The questions come from the workstream's reply to the code-pin 08 review (`docs/preregistration/reviews/sonde_r3_codepin07_review_20261208.md`, PASS WITH FIXES). Code-pin entry 10 (row `9837428d653f`) carries the fixes. No CV row exists, and no SONDE-HX development number exists.

## Rulings

**S2-1. F7: the D-1 same-sensor mask compares sensors, not series ids.**
- NWIS gives every daily statistic its own `ts_id`. Comparing raw ids would mask 91–100 % of the min/max days, which is not the intent of D-1.
- The mask therefore compares sensors through `loc_web_ds`, the rule M6 uses (M6 deviations 01, D2), and masks 0.2–0.9 % of site-days.

**S2-2. F2: the Padrón RNN encoder-decoder is the authors' class, used as published.**
- It is PyTorch Forecasting's `RecurrentNetwork` with MAE: a point forecast, as in the paper. The class is not modified.
- It enters every point-metric comparison: MAE and RMSE of the point forecast, against the other arms' medians.
- It is declared "not applicable" for CRPS and the interval metrics.
- The probabilistic comparisons against Padrón et al. 2025 are made against its TFT, which is quantile by design. Mapping its quantile outputs to the 19 levels is an interface adaptation the route file allows.

**S2-3. The Padrón TFT and RNN-ED follow the paper's recipe, as the route file fixes it.**
- **The recipe:** batch 64, 30 batches per epoch, at most 200 epochs, patience 60, fp32.
- **P2** is the second Table S2 configuration point under the same recipe. The shared schedule the workstream chose for P2 is withdrawn.
- **Permitted saving:** predicting only the rows that are scored. It does not change any prediction.
- **No other trims:** no fp16, no smaller early-stopping set, no narrower inputs.
- **Cost:** GPU time is counted as card-hold time against S-4 (170 GPU-h in total for M1, then stop and ask). If the Padrón arms pass twice the route file's estimate, 24 GPU-h, the workstream reports to the lead.

**S2-4. The pytorch-forecasting installation is accepted.**
- The route file says "any library it needs goes into `sentinel_nh`". The lead's earlier instruction to use a separate scratch environment contradicted the stamped route file and is withdrawn.
- **The environment change:** pytorch-forecasting 1.8.0 went in, and pandas moved from 3.1.2 to 3.0.6. That environment is now the M1 environment.
- **What it requires:**
  - Code-pin entry 10's dependency table pins it exactly. Every M1 row from entry 10 on runs under it.
  - The deviations log records the installation time, the versions before and after, and which rows ran under the earlier environment: the step-1 bootstrap, the R-NH equivalence check and the smoke runs.
  - The independent re-check confirms that one data build under the current environment is byte-identical to a build made before the change.
- **Not reverted.** Reverting would remove the authors' code that S2-2 requires.

**S2-5. The step-1 and R-NH results are recorded as reported.**
- **Step 1 (D-S1, row `928a878c9405`).** SONDE-HF's daily median site skill against GBM is −0.099 [−0.115, −0.078] for temperature and −0.109 [−0.139, −0.081] for DO.
  - This is a negative result for the round-2 daily model, and it goes to the RESULTS backlog.
  - Under amendment §9 it changes nothing in §2–§8. The stamped "do not build" consequence is already superseded by §10's kills.
- **R-NH equivalence (§4.6).** Our `nets.RNH` scores a mean CRPS of 0.847 and NeuralHydrology's `HandoffForecastLSTM` 0.884, so the two differ by more than 2 %. Under the stamped rule, the better one, ours, is the R-NH form for every R-NH reference.

**S2-6. Provenance.** Any registry row or artefact written from `python -c` or stdin is superseded and re-made from a script file. The re-check confirms that none exists.
