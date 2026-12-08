# Independent review: M1 SENTINEL-Sonde round-3 code-pin entries 07 and 08 (SONDE-HX, M1-H3)

**Date:** 2026-12-08, about 04:55–05:25 UTC (23:55–00:25 EST).

**Reviewer:** an independent Claude agent commissioned under part-3 ruling P3-1. The review was read-only:
- no file was edited except this one;
- no registry row was written;
- nothing was fitted.

**Entries under review:**
- **Entry 07** (as commissioned): `docs/preregistration/sonde_round3_codepin_07.md`, sha256 `cbc5ab4b…8d09`, registry row `a02d301fa848` (2026-12-08T04:49:16Z).
- **Entry 08** (the coordinator's mid-review instruction: it replaces entries 05–07): `docs/preregistration/sonde_round3_codepin_08.md`, sha256 `575109f8…9d5e`, registry row `d4d80be6eff1` (05:05:22Z).
- **The verdict and every finding apply to entry 08.** Every finding below was already present in entry 07, except F0, which entry 08 fixes (§2).

**Entry integrity:**
- **Entry 07:** all 33 code files and all 43 plain dependency files matched the disk when the review began.
- **Entry 08:**
  - its file sha256 equals `extra.file_sha256`;
  - all 33 code files and 43 plain dependency files match the disk (re-hashed at 05:16Z);
  - its dependency (44), data (6) and external (6) tables are identical to entry 07's;
  - exactly 4 code files differ from entry 07 (§2).

**Data limits observed:**
- **Reserved new-site block:** no value was read. Reserved-site *file names* were counted with `sentinel.data.reserved.is_reserved` in three tier directories and in the two D-10 manifests. Only counts were printed; no id and no value. The pre-claim audit was run read-only.
- **Test-role sites and WY2024–25:** no value was read.
  - One metadata slip: a command meant to show the key structure of `sonde_split.json` printed its `basin_group` map (site id → basin-group code, all roles, no values).
  - Other metadata read: the split's time blocks and role counts; registry HUC4, UTC and latitude coverage for train/val sites (counts only); the column names of 40 train-role daily files and 1 round-3 hourly file.
- **Values read:** hourly IV of 60 train-role sites of the stamped hourly tier, WY2008–2023 only (series cut at 2023-09-30), to measure F1.
- **Published paper:** Padrón et al. 2025 and its supplement (*HESS*, public) were read to check F2. The authors' code deposit was not opened.
- **Tests:**
  - Run under the coordinator's host rule: 4 threads (OMP, MKL, OpenBLAS, NumExpr, `torch.set_num_threads`), `nice -n 15`, one file at a time.
  - A first run, started before that rule arrived, was killed.

---

## Verdict: **PASS WITH FIXES** (entry 08): 2 High, 8 Medium

### What is correct

**The SONDE-HX structure is the §3.1 design** (`nets_hx.py`):
- daily LSTM 1 × 256 over 365 d;
- hourly LSTM 1 × 128 over 336 h, initialised from the daily (h, c) at d − 14 (`:78-84`);
- hand-off Linear(h_daily ‖ h_hourly) → (h₀, c₀) (`:135, :150-151`);
- 72-step hourly decoder fed, at each hour, the masked-mean NWP embedding of that hour's day and the §5.3 forcing (`:94-100, :153-157`);
- monotone 19-quantile heads (location + cumulative softplus);
- a learnable anchor equal to the stamped `naive_point("diel")` (`:145, :168-170`; `hx_data.py:310-317`);
- a 7-day daily decoder started from the hourly decoder's final state, with min ≤ mean ≤ max per level (one affine map per variable-day, `hx_data.py:321-341`);
- C2 sizes 384/192/192.

**Training follows §3.1(7):**
- **Stage 1:** perfect prog (observed gridMET plus the stamped V03 noise) through the same templates.
- **Stage 2:** real GEFS at lr/3, ≤ 10 epochs, patience 3.
- AdamW 1e-3 / 1e-5, batch 256, clip 1, fp16.
- Early stopping on the 15 % in-fold early-stopping groups.

**Ablations A1, A2 and A3 switch off exactly their component:**
- A1's output does not change when `x_hourly` is replaced (`test_ablations_switch_inputs_off`, which passes). A1 keeps the diel anchor; see F19.
- A2 uses a daily-resolution decoder with an hour-of-day readout.
- A3 is one network per variable.
- A4 does not; see F6.

**The §5.3 templates are exact:**
- My independent implementation of the §5.3 temperature formulas agrees with `templates.hourly_temperature` to 4 × 10⁻¹⁵.
- Shortwave keeps the daily mean and is 0 at night. Precipitation is P/24.
- No parameter is fitted.
- One code path serves GEFS, stage-1 perfect prog, the GBM's target-hour features and the Chronos past covariates.

**The leakage controls hold:**
- `prepare_v2` refuses test roles and test blocks and asserts that no site is reserved.
- The cube ends 2023-09-30. `train_rows` caps issue days at T − 8, so every hourly and daily target is ≤ 2023-09-30.
- The merged hourly directory, the hourly inputs and the GBM extras call `exclude_reserved`.
- The issue rule (hourly window end + 42 d) gates every target, the anchor and the MF-LSTM path.
- Each site's climatologies come from its own first 730 days.
- Static and NWP standardisation, the daily scale floors and the GBM-LS floor use the fold's fit sites only.
- **Folds:**
  - they are whole basin groups, and no HUC4 straddles two of them (0 of 137, checked);
  - the early-stopping groups are drawn from in-fold groups;
  - the GBM asserts that early-stopping sites are never fit sites;
  - every fit needs `folds.json` (`build` raises without it), and the file is written once, 0444, with a counts row.
- Every train/val site has a HUC4, a UTC offset and a latitude in the registry.

**GBM-hourly implements the §4.1 feature list:**
- the hourly context per u;
- the V07 daily table;
- the forecast fields from d+1 to the target day, degree-days, the target-hour template forcing, availability flags and the calendar.

It also uses all fit rows (G-2 asserted) and the frozen GPU recipe with booster resume, on real GEFS only.

**The other comparators are faithful where it matters:**
- MF-LSTM-NWP runs Hy2DL's own `MF2LSTM` from the pinned clone; its sha is checked at import.
  - Training is teacher-forced with Hy2DL's noise.
  - Inference unrolls autoregressively and is never given a forecast-hour target (tested).
- Chronos-2 runs in uni, multi and cov modes as §4.5 specifies, and its past covariates never include same-day weather.
- The Padrón TFT is PyTorch Forecasting's own `TemporalFusionTransformer` with the Table S2 values. I checked those values against the supplement.

**The M1-H3 scorer (`score_h3.py`) is correct:**
- CRPS = 2 × the mean pinball loss over 19 levels.
- Per-site skill needs ≥ 30 rows; the statistic is the median over sites.
- HUC4 cluster bootstrap: B = 10,000, seed 20261207.
- The lower 95 % bound must be > 0 for every (lead, seed, reference).
- The IUT p is the maximum one-sided p.
- Holm runs at 0.025 over the confirmatory variables only.
- The pooled, row-weighted point estimate must be > 0 for every (lead, seed, reference).
- S-1 follows §7.

**Parity and the remaining pieces:**
- **Parity log:** every fold logs row hashes, input hashes, configuration and GPU minutes. Each learned reference has 2 configurations.
- **Step 1:** the D-S1 wrapper is unchanged since entry 01. Its row `2a99e0d8e58a` shows `scored_rows_given_nan = 0` for both variables.
- **R-NH equivalence check:** it implements §4.6 for the daily RNH against NeuralHydrology's `HandoffForecastLSTM`. The two fits ran under script versions `5b526414` and `1fbaf939`, which differ only by an unused `import glob`.
- **Tests:** 70/70 pass under entry 07 and 72/72 under entry 08.

### What is wrong

- **F1 (High).** The hourly standardisation has no scale floor.
  - Hour × month SDs of 10⁻⁶ exist in train-role temperature data.
  - Standardised temperature targets reach |z| ≈ 10⁶, and their pooled SD is ≈ 5,000.
  - So entry 08's new task weight for temperature is ≈ 2 × 10⁻⁴, and every network arm's loss is dominated by a few site-hours.
- **F2 (High).** The Padrón RNNED is not the paper's model. The paper ran PyTorch Forecasting's `RecurrentNetwork`; the module hand-builds a different seq2seq and does not list the differences.
- **F3–F10 (Medium):**
  - **F3:** R-NH-hourly's hand-off drops the hindcast cell state.
  - **F4:** LSTM-hourly has no daily context.
  - **F5:** SONDE-HX lacks declared input channels.
  - **F6:** A4 also removes the decoder's clock.
  - **F7:** the D-1 same-sensor mask is missing.
  - **F8:** the guard does not enforce the dependency table, and the pin misses executed files.
  - **F9:** the D-10 manifests opened reserved-site files.
  - **F10:** the folds can be written before the IV pull is finalised.

### Fixes required, and when

| Before | Fixes |
|---|---|
| `folds.json` is written | F10, F7. Also pin the executed build files of F8. |
| The first CV fit of any network arm (SONDE-HX, R-NH-hourly, LSTM-hourly, MF-LSTM-NWP, Padrón) | F1, then a re-check of the entry-08 task weights |
| The first SONDE-HX fit that counts | F5 (implement it, or the lead rules a deviation) |
| A4 | F6 |
| LSTM-hourly | F4 |
| R-NH-hourly | F3 |
| The first Padrón fit | F2, then the D3 independent review of the corrected RNNED |
| The lead's code-freeze stamp | F8, F9, F11, F12 |

GBM-hourly is not affected by F1–F6. Its fold 1 may start once F7 and F10 are done.

---

## 1. Findings

| ID | Severity | Where | Finding | Pre-review rows affected |
|---|---|---|---|---|
| F0 | (resolved in 08) | `train_hx.py` `_weights` (entry 07) | §3.1(6) loss weights w_t = 1/pooled in-fold SD were missing: flat 1.0 for primaries, 0.25 for auxiliaries. The epoch was 1 M rows rather than the stamped 800 × 256. | None: no fit ran under 07 except smoke runs, which wrote no rows. Entry 08 fixes both (§2). |
| **F1** | **High** | `hx_data.py:308, 316, 339, 360`; source SD `sonde_v2/hourly.py:64, 69` (std + 10⁻⁶) | No scale floor on any hourly standardisation (targets, anchor, daily targets, MF-LSTM path). Measured on train-role data: pooled SD of standardised T targets 4,981. Entry-08 w_T ≈ 2.0 × 10⁻⁴ vs w_SC ≈ 0.43, w_DO ≈ 0.57. Every network's loss is dominated by degenerate site-hours. The GBM is unaffected, which skews parity. | None registered: no CV fit yet. |
| **F2** | **High** | `padron.py:224-259`; docstring `:28-31, :69-79` | RNNED is a hand-written Cho-style seq2seq: separate encoder and decoder LSTMs, c appended at every step, learned first input, no teacher forcing. The paper's RNNED is PyTorch Forecasting's `RecurrentNetwork`: one shared LSTM, teacher-forced training, MAE (evidence in §3). The architectural differences are not listed; D-P6 calls them "details the paper leaves open". | None: the Padrón arms were only smoke-tested. |
| F3 | Medium | `nets_hx.py:75-77, 182-183, 191-192` | R-NH-hourly's hand-off uses h_T only and drops c_T. NeuralHydrology (`handoff_forecast_lstm.py:135-137`) and the stamped RNH map [h_T ‖ c_T]. The §4.6 check validates the stamped daily RNH, not `RNHHourly`. No code applies "the better one becomes the R-NH form" to `RNHHourly`. | None. The `sonde_r3/rnh_equivalence` rows that the running score phase will register (under entry 07) stay valid as a daily check only. |
| F4 | Medium | `nets_hx.py:197-221` | LSTM-hourly reads no daily history and no gridMET lag-1. Replacing all of `x_dyn` changes its output by exactly 0 (measured). §2.7 asks for "the same hourly + daily context"; §2.8 asks for "the same information set". | None |
| F5 | Medium | `hx_data.py:104-145` (channels `:128-140`), `:59, 284-289`; `sonde/lstm.py:117` | SONDE-HX inputs differ from §3.1. The hourly hindcast has no "anomaly vs the hour × month reference climatology" channels and no solar-elevation channel (§3.1(2)). The decoder has no day length (§3.1(4)). The daily hindcast has no day length (§3.1(1)). | None |
| F6 | Medium | `nets_hx.py:99` | A4 zeroes all 8 `fc_h` channels: hour sin/cos, sin(elevation) and lead index as well as the forecast fields. C1 responds when only those channels change; A4 does not (measured Δq = 0). The real past-weather mode keeps them. | None |
| F7 | Medium | not implemented; `sonde_r3_cv.py:104-142` uses the stamped `prepare_v2` unchanged | §5.1's D-1 / W6 same-sensor mask for daily min and max inputs ("applied to every model, and counts are registered") exists nowhere in the pinned code. The daily tier has the `<var>_{mean,min,max}_ts` columns it needs. | None |
| F8 | Medium | `guard.py:148-168, 185-195`; `sonde_r3_codepin.py:43-61` | The guard checks `code_sha256` only, so the dependency table is not enforced (S5(2); §13 "closes D-8/F-01"). 5 pinned dependencies are writable. Executed files are missing from the pin (list in §3). The data pins are incomplete. | None today: all files match and the unpinned ones are unchanged since Oct/Nov. |
| F9 | Medium | `scripts/data/sonde_r3_tier_manifest.py:52-60`; `reserved.py:98` | The D-10 manifests hashed whole tiers with no reserved guard: 422 + 27 reserved new-site files were opened and their ids and hashes written into run records, which the pre-claim audit cannot see because of its filename filter (0 hits). Test-role and post-2023 bytes were hashed too. The rows were written 3 minutes before the script was first pinned (entry 04), and they carry no `pre_review` field. | **`ab042f21774a`, `120543685ce3`**, and the manifest aggregate pinned in the data table of entries 07 and 08 |
| F10 | Medium | `sonde_r3_cv.py:227-247` (`phase_folds`), `:104-142` (`build`); `hx_data.py:63-89` | Nothing stops `--phase folds` before the round-3 pull is finalised: fewer than 240 of 1,458 sites were present during the review. The folds are write-once, so the missing sites would be lost for good. `build` does not check `folds.json` against its registry row. The merged-directory record hashes file names, not contents. | None (no folds yet) |
| F11 | Low | `sonde_r3_cv.py:71-83`; `train_hx.py:59-62, 124-125` | Entry-08 weight details: they are fitted on a seeded sample of ≤ 200,000 fit rows, not all of them; auxiliary weight = 0.25 × 1/SD (one reading of §3.1(6)); the weights are not stored in `FIT_DONE` or the checkpoint (only in the parity `config_full` and stdout); the 0.25 daily-head weight is undeclared; the early-stopping loss includes the auxiliary and daily terms. Record these. | None |
| F12 | Low | `mf2lstm_ref.py:399-410`; `sonde_r3_cv.py:206-224` | `MF2LSTMRef.record()` (head mapping, Hy2DL commit) never reaches the parity log, which §4.4 requires. The parity log has no "diff listed" step. | None |
| F13 | Low | `templates.py:83-85, 51-58`; `hx_data.py:274` | Undeclared but deterministic gap rules: the first forecast day's pre-sunrise hours use a flat Tmin(d+1), since Tmax(d) is not in the product; DOY wraps mod 365; sunrise has no refraction and is clipped to [0, 14.5] h. Same for every model. List them. | None |
| F14 | Low | `gbm_hourly.py:57-58, 372-379` | GBM-hourly has no discharge or gage `anom_last` (§4.1 lists every u); there is no hourly climatology for them. | None |
| F15 | Low | `padron.py:60-61` | "day-of-year sin/cos (the paper's date index)" is inaccurate: the paper's DI is one sine of week of year shifted by one month (Sect. 2.3, Eq. 1). List it as a deviation. | None |
| F16 | Low | `padron.py:141-148` | PyTorch Forecasting comes from `sentinel_nh`, but `lightning`, torch and numpy come from `sentinel2` (warnings show `sentinel2/.../lightning`). The external pin table does not record the versions the TFT actually runs on. | None |
| F17 | Low | `sonde_r3_cv.py:341-370, 240-245`; `hx_data.py:78-87` | `score_oof` does not check that the two files' `ym` agree. The folds row has no `codepin_file_sha256` (P3-1 step 3). Concurrent builds rewrite the shared symlink directory, which can race. | None |
| F18 | Info | `sonde_v2/products.py:78-83` | The V02 bias map and the V03 error model are fitted on all train(/val)-role sites, out-of-fold sites included. This is weather only, stamped, and the same for every model. | None |
| F19 | Info | `nets_hx.py:75-77` | A1 keeps the diel anchor, an hourly value from day d. That is conservative for the "from diel signatures" wording, but route §4 says "only daily states remain". Record it. | None |
| F20 | Info | `score_h3.py:57-64` | The scorer functions take pairwise common rows. The look driver (not in this entry) must apply §2.8's all-model intersection. Selection (§3.4), S-2, S-3, the naive hourly references and the look driver are not in this pin yet, so they need review when added. | None |

---

## 2. Entry 08: the two corrections, and nothing else

**How the entry-07 versions were recovered:**
- `train_hx.py` (`2334c764`) from the code snapshot of run `20261208T050119Z_rnh_equiv_score`;
- `sonde_r3_cv.py` (`69c03b16`) from the driver copy in run `20261208T044830Z_cv_smoke_padron_mf`.

Both hashes equal the entry-07 pins.

**What changed:**
- **Changed:** `scripts/train/sonde_r3_cv.py` (→ `50053547`), `sentinel/models/sonde_r3/train_hx.py` (→ `c9b20d5f`), `tests/test_sonde_r3_cv.py` (→ `0ed9e9bc`), `tests/test_sonde_r3_nets.py` (→ `2ee03e2f`).
- **Unchanged:** the other 29 code files, all 44 dependency entries, the 6 data entries and the 6 external entries.
- **The diffs contain only:**
  - `train_hx.py`: the docstring; `epoch_rows` 1,000,000 → 800 × 256; a new `task_weights` field; `_weights` multiplied by the task weight.
  - `sonde_r3_cv.py`: a new `task_weights()` (`:71-83`), called in `phase_smoke` (`:172`) and `phase_fit` (`:274-276`, logged).
  - One new test in each changed test file.

  Nothing undeclared changed.

**Correction 1 against §3.1(6) is right in form:**
- the weights come from the fold's fit rows only (in-fold);
- they are pooled over leads and rows of the standardised hourly target;
- they are fixed per fold before training;
- they are used in both stages and in the early-stopping loss;
- auxiliary targets are multiplied by 0.25;
- single-target arms are untouched.

**But it does not work yet, because of F1.** On the train-role sample of F1 the weights come out at w_T ≈ 2.0 × 10⁻⁴, w_SC ≈ 0.43 and w_DO ≈ 0.57, so temperature drops out of the loss. With a 5 %-of-median floor the pooled SDs are 1.45, 2.31 and 1.74, giving weights ≈ 0.69, 0.43 and 0.57. **Re-check the weights after F1 is fixed.**

**Correction 2 matches the stamped recipe.** The epoch is 800 batches × 256, as in the stamped `train_v2` (`steps_per_epoch` 800, batch 256, ≤ 30 epochs, patience 4, early stopping on ≤ 30,000 rows). §3.1(7) itself is silent on epoch size, and the §12 budget rests on this recipe.
- Batches are drawn without replacement within an epoch, where `train_v2` draws with replacement. The difference is immaterial.
- Padrón P1 still overrides the epoch to 30 × 64, and P2 now inherits 800 × 256.

**Tests under entry 08:**
- `test_sonde_r3_cv.py`: 4/4;
- `test_sonde_r3_nets.py`: 6/6;
- the files that depend on `train_hx`: `test_sonde_r3_padron.py` 7/7 and `test_sonde_r3_mf2lstm.py` 11/11.

---

## 3. Detail of the High and Medium findings

### F1 (High): hourly standardisation without a scale floor

**The code:**
- `HXTensors.hourly_targets` divides by `np.maximum(s, 1e-6)` (`hx_data.py:308`). So do the anchor (`:316`), the daily targets (`:339`) and `target_path` (`:360`).
- The divisor `s` is the stamped hour × month SD, std + 10⁻⁶ (`sonde_v2/hourly.py:64, 69`), with no floor.
- The only hourly floor in the round-3 code is GBM-LS's (`gbm_hourly.py:535-544`).
- §6 makes "every normalisation statistic and scale floor" an in-fold quantity, and the stamped daily tensors floor their SDs at 5 % of the median (`data_v2._clean_floor`).

**The measurement:**
- **Sample:** 60 train-role sites of the stamped hourly tier (sha-ordered, reserved excluded), WY2008–2023, issue rule window end + 42 d, target hours 05, 11 and 23 (the five leads).

| Variable | Smallest hour × month SD | Pooled SD of standardised targets | Without the single worst site | With a 5 %-of-median floor |
|---|---|---|---|---|
| Temperature | 10⁻⁶ (a cell of ≥ 10 identical values); 5th percentile 0.021 °C, median 0.84 °C. Some site's 99.9th-percentile \|z\| is 1.1 × 10⁶. | 4,981 | 2,407 (so more than one site is degenerate) | 1.45 |
| SC | — | 2.32 | — | 2.31 |
| DO | — | 1.74 | — | 1.74 |

**Consequences:**
- **(a) Loss weights:** entry-08's w_T ≈ 2 × 10⁻⁴ removes temperature, a confirmatory cell on the SOTA route, from SONDE-HX's loss, except for degenerate rows that still dominate its gradient.
- **(b) Every network arm:** SONDE-HX, R-NH-hourly, LSTM-hourly, MF-LSTM-NWP and Padrón all train on these targets. Their pinball or NLL loss is dominated by a few site-hours.
  - The anchor input carries the same values.
  - So does MF-LSTM's assimilated target path.
- **(c) Parity:** the GBM fits anomalies in model units and floors its LS scale, so it is unaffected. The comparison is skewed against every network, the candidate included.

**Fix:**
- Per fold and per variable, set an hourly floor = 0.05 × the median hour × month SD over the fold's fit sites. This is the stamped daily rule and the GBM-LS rule.
- Apply it to every hourly standardisation, and return the floored SD in `yh_cs`, so that every back-transform and score uses the same scale.
- Record it per fold.
- A lead ruling is needed: §6 names a scale floor, but not its value on the hourly path.
- Then recompute the task weights.
- Optionally register a QC count of degenerate cells.

### F2 (High): the Padrón RNNED is not the paper's RNNED

**What the paper says:**
- Sect. 2.2: "Source code and implementations of the deep-learning models we employ are publicly available in the PyTorch Forecasting documentation (Beitner, 2020)".
- Also Sect. 2.2: "In the case of the RNNED, we use mean absolute error (MAE) instead of QL because QL is not supported in the source code."
- Supplement Table S2 (read): RNNED hidden_size 116, rnn_layers 1, gradient_clip_val 0.144, dropout 0.276. "Hyperparameter names agree with the PyTorch Forecasting documentation." `rnn_layers` is an argument of `RecurrentNetwork`.

**What the pinned PyTorch Forecasting 1.8.0 (`sentinel_nh`) does:**
- `pytorch_forecasting/models/rnn/_rnn.py:178-179` asserts "QuantileLoss does not work with recurrent network".
- Its default loss is MAE (`:129`).
- `RecurrentNetwork` uses one LSTM for encoder and decoder.
- In training it decodes with the observed lagged target as input (teacher forcing); at inference it decodes autoregressively.
- It uses the same covariates in the encoder and the decoder.

**The parameter count pins it down:**
- The paper reports 60,900 parameters for the RNNED (Sect. 3.1).
- One LSTM with 13 inputs and 116 hidden units, plus Linear(116 → 1), has exactly 60,901.
- Two LSTMs of hidden size 116 already have ≥ 109,504 parameters from their recurrent weights and biases alone.
- The paper's prose ("h_t is a function of y_{t−1} and c, as well as of h_{t−1}") is compatible with a hand-over state.

**What the module builds instead** (`padron.py:224-259`):
- separate encoder and decoder LSTMs;
- the context c appended to every decoder input;
- a learned first fed-back value;
- no teacher forcing.

D-P6 calls these "details the paper leaves open". The paper settles them by naming its implementation.

The TFT is correct: it is the library class with the Table S2 values.

**Fix:**
- Build the RNNED from PyTorch Forecasting's `RecurrentNetwork` in `sentinel_nh`, as for the TFT, with MAE as the paper's configuration.
- If a probabilistic RNNED is wanted (D-P5), train the pinball loss on that same architecture and list it.
- Alternatively the lead may rule the custom seq2seq an *additional* reference. It cannot be the mandatory "re-implemented after Padrón et al. 2025" RNNED of the temperature cell.
- Then the D3 independent review.

### F3: R-NH-hourly hand-off

**The code:**
- `_Hindcast` without the hourly branch returns `h_d[-1]` only (`nets_hx.py:75-77`).
- So `RNHHourly` sets h₀ = tanh(W_h·h_T) and c₀ = W_c·h_T. The hindcast cell state c_T never reaches the forecast LSTM.

**The references both use c_T:**
- NeuralHydrology (pinned `a9f9c121…`, `:135-137`): (h₀, c₀) = Linear(FC_tanh([h_T ‖ c_T])).
- The stamped RNH: Linear([h_T ‖ c_T]).

**The equivalence check (§4.6) does not cover it.** It compares those two, so its verdict does not carry over to `RNHHourly`. Nor does any code apply its outcome to `RNHHourly`.

**Fix:**
- Hand off from [h_T ‖ c_T], in the stamped form, or NeuralHydrology's form if NeuralHydrology wins the check.
- Add a test.
- Record that the check validates the hand-off form transferred to R-NH-hourly.

### F4: LSTM-hourly information set

**The code:** `LSTMHourly` reads `x_hourly`, the statics, the NWP embedding and `fc_h` only.
- The hindcast hours carry zeros in the forcing slots.
- There is no 365-day history and no gridMET lag-1. Replacing `x_dyn` changes nothing (Δq = 0).

**The amendment:** §2.7 requires "the same hourly + daily context", and §2.8 the same information set. §4.2's text is narrower.

**Fix:**
- Give each hindcast hour its day's daily channels, as `padron.interface` does, and/or a daily summary.
- Record the choice.
- The lead rules.

### F5: SONDE-HX inputs against §3.1

**The hourly hindcast (§3.1(2)):** `load_hourly_inputs` builds 16 channels:
- 7 levels, site-normalised with the daily `m_site`/`s_site`;
- 7 flags;
- hour sin/cos.

It has no per-variable anomaly against the hour × month reference climatology, and no solar elevation.

**The decoder (§3.1(4)):** `fc_h` has no day length.

**The daily hindcast (§3.1(1)):** the stamped `x_dyn` has DOY sin/cos but no day length.

**Parity:** the other networks share these tensors, so the omission is the same across networks. The GBM does get the last-hour anomaly.

**Fix:**
- Add the anomaly channels, blanked before the hourly window ends, as the GBM's `anom_last` is.
- Add solar elevation and day length.
- Or file a deviation for the lead.

### F6: A4 is not a single switch-off

**The code:** `_forecast_inputs` sets the whole `fc_h` to zero when `use_nwp=False` (`nets_hx.py:99`). That removes:
- the forecast fields and the availability flag (channels 0–2 and 7: correct);
- hour sin/cos, sin(elevation) and the lead index (channels 3–6: not NWP).

**Measured:** C1 changes when only channels 3–6 change; A4 does not.

**Fix:** zero channels 0–2 and 7 only, and add a test.

### F7: D-1 same-sensor mask missing

**The search:** no round-3 file masks the daily `<var>_min` or `<var>_max` where its `_ts` differs from `<var>_mean_ts`. I searched `sentinel/` and `scripts/`.

**Fix:**
- Apply the mask to `data.cube` in `build()` (and in the GBM's daily table, which reads the same cube) before any tensor or feature is built.
- Register the counts.
- Pin it.

### F8: dependency enforcement and pin coverage

**The guard:** neither `require_development` nor the final-stage check reads `deps_sha256` or `data_sha256`.

**Writable pinned dependencies (664):**
- `sentinel/models/sonde/gbm.py`: GBM base parameters;
- `sentinel/models/sonde/lstm.py`: `SondeTensors`, which build every network's daily inputs and scales;
- `sentinel/models/sonde/gpu_budget.py`;
- `sentinel/models/sonde/chronos.py`;
- `sentinel/models/sonde/chronos_ft.py`.

**Executed but not pinned** (confirmed by importing the modules the round-3 drivers load and listing `sys.modules`):
- `sentinel/models/sonde/evaluate.py`: `score_rows`, used by S-1 and the R-NH check;
- `sentinel/models/sonde/guard.py`: the test-block access check inside `prepare_data`;
- `sentinel/models/hydromet/physics.py`: 664, run by `add_derived_targets` in every build;
- `sentinel/eval/splits.py` and `sentinel/eval/metrics.py`;
- the package `__init__` files (`models/baselines/__init__.py` and `models/hydromet/__init__.py` are 664).

**Data pins that are missing:**
- gridMET weather;
- the site registry (latitude, longitude, UTC offset, HUC4: the templates and the bootstrap units);
- the catchment statics;
- the round-3 snapshot manifest (pending);
- `folds.json`, which is pinned only if it exists (`sonde_r3_codepin.py:60`).

**Fix:**
- Extend the guard to verify the dependency and data pins.
- Pin the missing files.
- Make the writable ones read-only, or copy-pin them.

### F9: reserved-site files in the D-10 manifests

**What the script did:** `sonde_r3_tier_manifest.py` hashed every file under the two shared tiers without the reserved guard:
- 422 reserved new-site files under `sonde_daily_refresh_20261108`;
- 27 reserved new-site files under `sonde_hourly_refresh_20261108`.

It wrote their ids and sha256s into two 0444 JSONs under `sentinel_runs/sonde/round3/manifests/`.

**Why it matters:**
- No value was parsed.
- But it breaks `reserved.py`'s rule: every non-frozen loader that reads the shared tiers by glob must call `exclude_reserved`.
- `preclaim_audit` only opens run-record files whose name contains "run" or "manifest" (`reserved.py:98`). These files are named `sonde_daily__…json`, so the audit reports 0 hits.
- The script also hashed whole files of test-role sites (564 daily and 209 hourly files, counted by name) together with every year they hold.

**Fix:**
- A lead ruling on whether byte-level content hashing of reserved and test-role files is acceptable.
- Otherwise, re-issue the manifests over train/val-role, non-reserved files, supersede the two rows, and name the files so the audit sees them.

### F10: folds before the pull is final

**The risk:**
- The IV pull is still running: during the review 229–237 of 1,458 sites were in the snapshot.
- `phase_folds` takes `hx.has` as it stands. `folds.json` is write-once, so an early run would drop most round-3 sites for good.

**Fix:**
- Refuse `folds` and `fit` unless the round-3 snapshot's finalize manifest exists and matches a pinned sha.
- Record that sha and the D-10 aggregates in `folds.json`.
- In `build()`, check `folds.json` against its registry row.

---

## 4. Checklist of the commission

| Item | Result |
|---|---|
| 1. SONDE-HX against §3.1 | Structure, hand-off, decoder, heads, anchor, daily heads, both stages and the optimiser: correct. Loss weights: added in 08, but defeated by **F1**. Inputs: **F5**. |
| 2. Ablations A1–A4 | A1, A2 and A3 are correct (A1 keeps the anchor: F19). A4: **F6**. |
| 3. §5.3 disaggregation | Exact to 4 × 10⁻¹⁵; no fitted parameter; F13 records the gap rules. |
| 4. Data and leakage | Roles, WY window, reserved exclusion in the training path, in-fold statistics (except **F1**'s missing floor), own-site 730-day windows, early stopping on in-fold groups, folds required before fits: all correct. **F7**, **F9**, **F10**. |
| 5. Parity | Same rows and the §4.1 GBM list: correct. No training-row caps; only the early-stopping subsamples of the stamped recipe. Parity log present. Gaps: **F4**, **F3**, F12, F14. |
| 6. Comparators | Padrón TFT: correct. Padrón RNNED: **F2**. Deviations list: F15 and F2. No deposit code is present. R-NH check: **F3**. |
| 7. M1-H3 scorer | Correct (§ "What is correct"). F20 for the look driver. |
| 8. Tests | Entry 07: 70/70. Entry 08: 72/72 (templates 6, score 7, guard 11, ensemble 4, nets 6, cv 4, chronos 4, padron 7, mf2lstm 11, gbm 12). |

## 5. Registered pre-review rows

**Rows that need action:**
- **Affected: `ab042f21774a` and `120543685ce3`** (F9). Re-issue them or have them ruled.

**Rows that stand:**
- **Not affected:**
  - `2a99e0d8e58a` (D-S1 disclosure, code-pin 01): the wrapper is unchanged and its neutrality counts are clean.
  - The stamped step-1 rows `16a556cb6488` and `e970812bf0fb`.
  - The code-pin rows.
- **Pending:** the `sonde_r3/rnh_equivalence` rows. The score phase started at 05:01Z under entry 07, with a script identical in 08. They will be valid only as a check of the daily RNH (F3).
- **No CV, fit or S-1 row exists yet.** The GPU smoke runs wrote none.
