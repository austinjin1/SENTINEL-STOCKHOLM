# SENTINEL-Sonde (M1) step 1: deviation D-S1 (2026-12-07). The stamped GBM forecast cannot run; a neutral fix

**Written by** the M1 workstream (AI-assisted), 2026-12-07, **before any step-1 number exists**: no `pred_gbm.npz`, no
`STEP1_RESULT.json`, no `sonde_arch_v2/step1` row.

**For** the lead's ruling. It does not edit any stamped file:
- the stamped package of row `00643e95cffb`;
- `sonde_round3_lead_rulings.md` S6 ("step 1 may now complete EXACTLY as stamped");
- the reading rule `191e2c57…`.

## 1. What happened

| When | Event |
|---|---|
| 2026-11-14 | GBM process 2 fitted the last boosters and stopped at its time budget (exit 75) **before** the forecast step. The run was never resumed. |
| 2026-12-07 22:37 UTC | Resumed exactly as stamped: `SENTINEL_GPUS=0,1 … sonde_v2_step1.py --phase gbm`, through `scripts/train/sonde_r3_launch.py` (run log `sentinel_runs/sonde/round3/runlog/20261207T223712Z_step1_gbm_p3/`). It took GPU 0, loaded the 114 saved boosters (none refitted) and then raised `RuntimeError: rows violate the reference-window issue rule of 'temp_c_mean'` at `gbm_nwp.py:125`, called from `predict_rows_nwp` (`gbm_nwp.py:383`). No file was written. |

## 2. Cause: a defect in the stamped code, not in the data

- `sonde_v2_step1.eval_rows()` (`:102–117`) returns one row set for both decision variables: held-out (site, issue
  day) rows with a finite target of **either** variable on a day allowed by **that** variable's reference-window
  rule.
- `SondeGBMNWP.predict_rows_nwp` calls `blank_unusable_context(…, target=var)`. That function **asserts**
  `clim_usable(var)` on every row it receives (F-03 ruling, V24).
- So a row usable only for DO, given to the temperature forecast, raises. The stamped `phase_gbm` cannot complete on
  the stamped rows.
- `pred_hf.npz` was produced on the same union rows; the network path has no such assert.
- No test exercised the GBM forecast on union rows: the CPU unit tests used one variable at a time.

## 3. Deviation D-S1: the minimal fix

`scripts/train/sonde_r3_step1_gbm_rowfix.py` (round-3 code, pinned in the code-pin entry; sha256 there):
- imports the stamped driver;
- runs its `phase_gbm` **unchanged**, except that, for each variable v, the GBM forecast is computed only on the
  union rows where `clim_usable(v)` holds (the condition the stamped assert checks);
- sets the other rows to NaN.

Everything else is the stamped code: guard, data build, product, booster store and process, parity record,
`pred_gbm.npz` format and rows.

## 4. Why the stamped statistic and decision cannot change

1. `phase_eval` (V06) scores variable v only on rows with `data.issue_ok(v)`, i.e. issue ≥ window end + 42 days
   (`prep.py:63–66`). `clim_usable(v)` is issue ≥ window end (`prep.py:261`). So every scored row of v has a GBM
   forecast exactly as stamped, and no NaN row is a scored row.
2. `n_rows_without_forecast` counts rows that pass `issue_ok(v)` and lack a forecast. That set is unchanged (empty for
   the deviation).
3. The wrapper checks premise 1 on the actual rows at run time and stops if any row passes `issue_ok(v)` but not
   `clim_usable(v)`. It registers the counts in a disclosure row (`sonde_r3/step1_deviation`, `extra.pre_review =
   true`).

## 5. What follows

**Stamped steps after the wrapper.** `--phase eval` (stamped, unchanged) writes `STEP1_RESULT.json` and the
`sonde_arch_v2/step1` rows. The reading-rule diagnostic then runs: a byte-identical copy of the declared script,
sha256 `9659b7d6…`.

**Reporting.** The result is reported whichever way it falls, with this deviation named beside it.

**If the lead does not accept D-S1:**
- the step-1 rows are superseded (append-only, with this file as the reason);
- step 1 is reported as "not completable as stamped";
- nothing else depends on it: PhiDA-Lite and the daily Chronos-2-NWP arm are already killed, and the daily CV stops
  (S6).
