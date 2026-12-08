# Static re-check: M1 SENTINEL-Sonde code-pin entry 10 against the review of entry 08

**Date:** 2026-12-08, about 06:00–06:25 UTC (01:00–01:25 EST).

**Reviewer:** the independent Claude agent who wrote `sonde_r3_codepin07_review_20261208.md`, re-commissioned by the coordinator. The re-check was read-only:
- no file was edited except this one;
- no registry row was written;
- nothing was fitted.

**Entry under re-check:**
- `docs/preregistration/sonde_round3_codepin_10.md`, sha256 `d6087251…1925` (equal to `extra.file_sha256`);
- registry row `9837428d653f` (05:59:08Z);
- it supersedes entry 09 (`99985e54cd6a`), which superseded entry 08 (`d4d80be6eff1`).

**Checked against:**
- review findings F1–F10;
- lead rulings 02, `docs/preregistration/sonde_round3_lead_rulings_02.md`: sha256 `a3fddbf5…`, equal to its stamp row `bbffbce96d99`, `written_by` = lead.

**Integrity:**
- All 36 code files and all 55 plain dependency files of entry 10 match the disk.
- I checked again at 06:21Z: nothing changed during the re-check, and no M1 row was written after entry 10 except the lead's stamp of rulings 02.
- The stamped development gate (`guard.require_development`) passes on entry 10's 68-object verification map.

**Data limits observed:**
- **Train-role data:** the stamped step-1 products rebuild (S2-4) read train-role sites in the train block only. The F1 check read the hourly IV of 60 train-role sites, WY2008–2023 only.
- **F7 check:** it read the `_ts` columns and the DV-catalog columns of the 2,114 train/val-role sites, dates ≤ 2023-09-30. No value column was read.
- **Reserved and test-role sites:** their ids were only counted by name, through `sentinel.data.reserved` and the split's roles. No value was read, and no WY2024–25 data.
- **Tests:** 4 threads (OMP, MKL, OpenBLAS, NumExpr, `torch.set_num_threads`), `nice -n 15`, one file at a time.

---

## Verdict: **PASS WITH FIXES**

**F1–F10 are fixed for development.**
- Each fix has at least one test that **fails on entry 08's pinned code**.
- To show this I ran entry 10's tests against a reconstruction of entry 08:
  - 49 package files came from the run-log code snapshot of 05:20Z;
  - two scripts were rebuilt byte-exactly from earlier copies.
  - All 51 hash to entry 08's pins.
- All 105 round-3 tests pass on entry 10.

**What remains are residuals and compliance with the new rulings.**
- None of it blocks development of SONDE-HX, GBM-hourly, R-NH-hourly, LSTM-hourly or MF-LSTM-NWP.
- The Padrón arms must not be fitted or scored until R2 and R3 are done.
- The full sentinel_nh freeze (R1) goes into entry 11, as the coordinator directed. It does not block this verdict.

### Required fixes

| ID | Before | Fix |
|---|---|---|
| **R1** (S2-4) | Entry 11. The coordinator's grading: not blocking. | Pin the **full sentinel_nh freeze** (`pip_freeze_after_pyfc.txt`, sha `d9ff3093…`) and have the guard verify it. Entry 10 pins only the *.py aggregates and versions of `neuralhydrology` and `pytorch_forecasting` (plus Hy2DL); pandas is not pinned. Also recommended: record the **sentinel2** packages that M1 processes actually execute (§6). |
| **R2** (S2-3) | Any Padrón fit | Entry 10's `padron.py` predates rulings 02 and does not yet follow S2-3. (a) **P2** is still "Table S2 + the shared schedule" (`CONFIGS`, D-P10). The deviations log defers the new P2 to entry 11. (b) **P1 early-stops on a 5,000-row subsample** (`PAPER_SCHEDULE["es_max_samples"]`, D-P8), but S2-3 says "no smaller early-stopping set". (c) **D-P2 narrows the inputs:** per-variable daily channels enter for day d only, as statics, because of TFT memory at batch 64. S2-3 says "no narrower inputs". Fix (b) and (c), or obtain an explicit lead ruling. Also for the lead: the shared stage-2 GEFS fine-tune (D-P7) is not part of the paper's recipe. |
| **R3** (S2-2) | Any Padrón score | **The RNNED is point-only.** The scorer must compare it on MAE and RMSE against the other arms' medians, and leave it out of CRPS, the interval metrics and the worst-case CRPS reference set. `score_h3.py` has no point-metric path yet. `PadronRNNED.own_quantiles` puts the point on all 19 levels, so a naive CRPS comparison would include it. |
| **R4** (F8 residual) | The lead's code-freeze stamp | (a) `require_round3(require_codefreeze=True)` (`guard.py:237-262`) still verifies **code hashes only**. The final stage must verify the dependency, data and external map too (S5(2)). (b) `sentinel/models/hydromet/physics.py` and `hydromet/__init__.py` are **mode 664, executed and unpinned**. `prepare_v2.add_derived_targets`, and now `recompute_after_mask`, import physics at function level, which the import-only `executed_files()` misses. Their output feeds only `do_pctsat`, which no model reads, so impact is low. (c) `sentinel/models/baselines/__init__.py` is still 664; the guard checks its hash, so this is low too. |
| R5 (records, Low) | Entry 11 | See §9. |

---

## 1. F1–F10: fixed, each with a test that fails on entry 08

| Finding | Fix in entry 10 | Test failing on entry 08's code (failure mode) | Status |
|---|---|---|---|
| **F1** (High) hourly SD floor | `hx_data.py`: per variable and fold, floor = 0.05 × pooled SD of the raw model-space target over the fold's **fit rows** (5 leads, issue-allowed, seeded ≤ 200 k rows). It is used in every hourly standardisation (targets, anchor, daily targets, target path, new anomaly channels); `yh_cs` returns the floored SD. `set_scale_floor` is required before any batch (otherwise RuntimeError). `build()` calls it with `rows["fit"]`. Floor and w_t are registered as `sonde_r3/scale_floor`. | `test_f1_floor_is_required_bounds_z_and_is_reported` (DID NOT RAISE). Also `test_gbm::test_targets_are_the_network_labels` | **Fixed**; numbers sane (§2) |
| **F2** (High) Padrón RNNED | `PadronRNNED` wraps PyTorch Forecasting 1.8.0's `RecurrentNetwork` itself (no subclass, no override): LSTM, Table S2, MAE, library optimiser defaults, identity normaliser, teacher-forced training, autoregressive evaluation | `test_sonde_r3_padron.py` fails at collection (`padron.PATH_BEFORE` absent). Also `test_rnned_is_the_library_recurrent_network_with_table_s2` and `test_paper_rnned_configuration_has_the_papers_parameter_count` | **Fixed** (§3). R2 and R3 open |
| F3 R-NH hand-off | `RNHHourly` hands off through `Linear([h_T ‖ c_T])` → (tanh h₀, c₀), the stamped RNH form. S2-5 adopts ours as the R-NH form. | `test_rnh_hands_off_from_h_and_c` (no `handoff`) | **Fixed** |
| F4 LSTM-hourly context | Each hindcast hour also carries its day's `x_dyn` row (days d − 13 … d, all channels, gridMET lag-1 included) | `test_lstm_hourly_reads_the_daily_context` (output unchanged) | **Fixed**; declared residual: no daily history before d − 13 (R5e) |
| F5 SONDE-HX inputs | Hourly hindcast gains 5 hourly anomaly channels (floored SD, clipped ±8, blanked over every hour before the variable's hourly window end), sin(solar elevation) and day length. Daily hindcast and decoder gain day length (`N_FC_CH` = 9). | `test_f5_hindcast_and_decoder_channels` | **Fixed**; discharge and gage have no hourly anomaly (R5f) |
| F6 A4 | A4 zeroes only `FC_NWP_CHANNELS` = (0, 1, 2, 7); the clock, elevation, lead and day-length channels stay | `test_a4_keeps_the_clock_channels` (output unchanged) | **Fixed** |
| F7 D-1 mask | New `sensor_mask.py`. Sensor identity is `loc_web_ds`. Applied in `build()` to the cube before any tensor or feature, so it reaches every model. Derived series and reference windows are recomputed. Counts go into the folds record and the parity log. | `test_sonde_r3_sensor_mask.py` (module absent) | **Fixed** (§4) |
| F8 guard and pins | `require_development` needs `extra.verify` and re-checks every dependency, data and external pin (sha256; size + mtime above 100 MB; directory aggregates; package *.py aggregates). The executed modules are added to the dependency table. The five writable M1 dependencies were made 0444 (logged 05:34:57Z). | `test_development_gate_needs_the_dependency_map` (DID NOT RAISE); `test_development_gate_checks_dependencies_and_data` | **Fixed for development**; R4 |
| F9 manifests | Re-issued over train/val-role, non-reserved per-site files only; named `manifest_*` so the pre-claim audit sees them; the first issue deleted | `test_f9_manifest_hashes_only_train_val_non_reserved_site_files` (no `eligible`) | **Fixed** (§5) |
| F10 folds gate | `snapshot_gate` and `check_folds_row` (§6) | `test_f10_snapshot_gate_and_folds_row` (no `snapshot_gate`) | **Fixed** |

**Tests.**
- **Entry 10:** 105/105 pass: templates 6, score 7, guard 13, ensemble 4, nets 9, cv 4, chronos 4, padron 16, mf2lstm 11, gbm 12, review_fixes 4, sensor_mask 15.
- **The entry-08 reconstruction:**
  - review_fixes: 4/4 fail;
  - sensor_mask and padron: collection errors;
  - guard: 4 fail, including both F8 tests;
  - nets: 5 fail, including F3, F4 and F6;
  - gbm: 1 fails.
  - The unchanged cv tests pass, as expected.

## 2. F1: the floor is in-fold, and the floor, |z| and w_t are sane

**In-fold:**
- `build()` calls `set_scale_floor(out["rows"]["fit"])` after the fold's rows are fixed. Only fit rows enter it; early-stopping and out-of-fold rows are standardised with the fit-row floor.
- The same `build()` serves fit, predict, GBM and Chronos, so training and back-transforms use one floor.
- `phase_fit` computes the w_t after the floor.

**Measured on real data:**
- Sample: the 60 train-role sites of my review (WY2008–2023, issue rule window end + 42 d, the five lead hours). This is a proxy for one fold's fit rows.

| Target | Pooled raw SD | Floor | Cells floored | Sites with ≥ 1 floored cell | Target rows floored | max \|z\| before → after | Pooled SD of z | w_t |
|---|---|---|---|---|---|---|---|---|
| Temperature (°C) | 8.21 | 0.410 | 3.4 % | 17.9 % | 1.7 % | 1.5 × 10⁶ → **12.6** | 1.36 | **0.74** (entry 08: ≈ 2 × 10⁻⁴) |
| SC (log) | 1.00 | 0.050 | 14.4 % | 64.7 % | 14.8 % | 47.1 → 47.1 | 2.09 | 0.48 |
| DO (mg/L) | 2.55 | 0.128 | 0.3 % | 5.0 % | 0.0 % | 36.1 → 36.1 | 1.85 | 0.54 |
| Turbidity (log; auxiliary) | 1.39 | 0.069 | 0 | 0 | 0 | 24.2 → 24.2 | 1.51 | 0.66 × 0.25 |
| pH (auxiliary) | 0.47 | 0.024 | 0.3 % | 7.9 % | 0.0 % | 32.7 → 32.7 | 2.12 | 0.47 × 0.25 |

**What the numbers show:**
- The floor removes the degenerate temperature cells. The remaining |z| maxima (24–47) are real extremes such as salt pulses and storm turbidity, not division artefacts.
- The w_t are balanced (0.48–0.74).
- The lead's default rule binds on about 15 % of SC target rows. That is the intended effect of a 0.05 × pooled-SD floor in log space, recorded here for the lead.

## 3. F2: the RNN-ED is the authors' class, as published

**Class identity:**
- `PadronRNNED.net` is `pytorch_forecasting.models.rnn.RecurrentNetwork` itself: `type(net) is RecurrentNetwork`, version 1.8.0, loaded from sentinel_nh (checked by `rnn_library()`).
- There is no subclass and no overridden method. The only adapter work is the batch-to-input mapping and the masked MAE average over finite decoder targets.

**Parameter count:**
- The class built with the paper's 13 real inputs, hidden size 116 and 1 layer has **60,901** parameters (4·116·(13 + 116) + 8·116 + 117), matching the paper's 60,900 (Sect. 3.1).
- QuantileLoss is refused by the class ("QL is not supported in the source code").
- Our interface feeds more inputs, hence more parameters; that is declared (D-P11).

**Configuration:**
- Table S2: hidden_size 116, rnn_layers 1, dropout 0.276 (inactive at 1 layer, as in the library), gradient_clip_val 0.144.
- Learning rate: the library default 1e-3 (not in Table S2).
- Optimiser: Adam with weight decay 0; the plateau scheduler cannot fire within 200 epochs.
- Precision: fp32.

**TFT:** unchanged. It is the library's `TemporalFusionTransformer` with the Table S2 values I verified against the supplement in the first review.

**Declared differences:** D-P1–D-P4 and D-P7–D-P12. D-P5 and D-P6 are withdrawn. The DI difference (F15) is now listed. The open items are R2 (S2-3 recipe) and R3 (S2-2 scoring), plus a stale channel count in D-P2/D-P11 (R5c).

## 4. F7: the sensor mask works as described

**Independent check over all 2,114 train/val-role sites** (WY2008–2023), using the pinned `read_ts`, `sensor_catalog`, `to_sensor` and `family_flags` with my own counting:

| Variable | Site-days compared | Raw series-id rule | Sensor rule, "pair" (default) | Sensor rule, "mask" reading |
|---|---|---|---|---|
| `do_mgl_min` | 1,346,266 | 100 % | 0.35 % (8 sites) | 7.2 % |
| `do_mgl_max` | 1,347,254 | 100 % | 0.35 % (8 sites) | 7.4 % |
| `temp_c_min` / `temp_c_max` | 4,963,331 / 4,963,112 | 100 % | 0.58 % (36 sites) | 9.3 % |
| `spcond_uscm_max` | 2,569,987 | 100 % | 0.87 % (22 sites) | 9.5 % |
| `turb_fnu_max` | 993,564 | 100 % | 0.22 % (5 sites) | 46.1 % |

**What the check confirms:**
- Raw-id equality would mask everything, because NWIS gives every statistic its own `ts_id`.
- The `loc_web_ds` rule masks **0.22–0.87 % at 5–36 sites**, which is the "0.2–0.9 %" of S2-1 and of the module docstring.
- The catalog covered 2,100 of 2,114 sites, and no site-day had an unknown sensor.

**Code:**
- The mask is applied in `build()` before the hourly join, products, tensors and GBM features, so every model sees it.
- `do_amp_mgl` and `temp_c_7dadm` are re-derived with the stamped function, and untouched variables must come back bitwise identical.
- The reference windows are recomputed, and sites that `prepare_data` would have dropped are counted and flagged for the lead.
- It refuses reserved sites, test-role sites and dates after the val block. It reads only the `_ts` columns and the catalog columns.

## 5. F9: the re-issued manifests

**The first issue is gone:**
- `sentinel_runs/sonde/round3/manifests/` no longer exists.
- The deletion is logged with sha256s `49e552d0…` and `25fbcfbf…`, which equal the `manifest_sha256` of rows `ab042f21774a` and `120543685ce3`.

**The re-issued rows:**

| Row | Tier | Files | Roles | Reserved or test-role entries |
|---|---|---|---|---|
| `f72dc3f62d4d` | daily | 2,114 | 1,780 train, 334 val | 0 |
| `4e84680bcb6b` | hourly | 499 | 423 train, 76 val | 0 |

- Each row supersedes its first-issue row.
- No reserved or test-role id appears anywhere in either manifest's text.
- Tier-level files are listed by name only and are not opened: `index.parquet`, `qc_counts.json`, `splice_log.parquet`, `compare_vs_*.json`.
- The directory aggregate is `e0669dd4…`, which is entry 10's data pin.
- The pre-claim audit now opens these files (their names contain "manifest") and reports 0 hits.

## 6. F10: no fold before the IV pull is final

**The gates:**
- `phase_folds` calls `snapshot_gate(g)` before anything else.
- Every `build(fold)` (fit, predict, GBM, Chronos) calls `snapshot_gate(g)` and then `check_folds_row`.
- `snapshot_gate` requires `$SENTINEL_DATA/manifests/sonde_hourly_round3.json`. That is exactly where the pull's `--phase finalize` writes, through `write_manifest("sonde_hourly_round3")`.
- Finalize refuses until all 1,458 listed sites are in the ledger.
- The manifest must also be **pinned by the governing code-pin entry** and unchanged.
- `folds.json` must equal the newest `sonde_r3/folds` row. The folds record and row now carry the snapshot sha, the D-10 aggregates, the mask counts and the code-pin file sha.

**Live check (read-only):**
- The guard passes on entry 10, and `snapshot_gate` refuses ("the round-3 IV snapshot is not finalised").
- The ledger held 273 of 1,458 sites at 06:09Z, and there is no `folds.json`.
- Smoke runs stay ungated, but they write no row.

## 7. S2-4: the environment

**The freeze:**
- The current sentinel_nh `pip freeze` is **byte-identical to the post-install freeze**: sha256 `d9ff3093…`, the same as `pip_freeze_after_pyfc.txt` and the entry-10 copy.
- The pre-install freeze is `1387f205…`, equal to amendment §14.1's pin.
- The difference is pandas 3.1.2 → 3.0.6 plus the 21 added packages listed in `review_events.log`.
- Entry 10 does not pin this freeze (R1).

**What M1 processes execute:**
- M1 runs start under the sentinel2 interpreter, and the bridge appends sentinel_nh last.
- In-process, the libraries come from **sentinel2**: pandas 2.3.3, numpy 2.2.6, torch 2.7.1+cu118, lightning 2.6.6, scikit-learn 1.9.1, torchmetrics 1.9.0. Only `pytorch_forecasting` (and `neuralhydrology`) load from sentinel_nh. So sentinel_nh's pandas is never executed.

**Byte-identity check:**
- I rebuilt the stamped step-1 products under the current environment (`sonde_v2_step1.setup()`; 1,610 train-role sites; 6.2 min).
- Pre-change record: the build of 2026-11-12 in `sentinel_runs/sonde/v2_step1/hf_c1/info.json`.

| Hash | Rebuilt now | 2026-11-12 build | Identical? |
|---|---|---|---|
| perfect-prog `pp_sha256` | `232be7b7…` | `232be7b7…` | yes |
| `gefs_bc_sha256` | `f06d68f7…` | `f06d68f7…` | yes |
| error-model sha | `5109a147…` | `5109a147…` | yes |

The post-install R-NH fits also recorded `232be7b7…`.

**Rows before the install** (04:05:50–04:06:11Z), by registry timestamp:

| Row | Time (UTC) | What |
|---|---|---|
| `83bf8f0e4466` | 12-07 22:34 | M1, EA draw (metadata) |
| `04c6cfc79a8f` | 12-07 23:01 | M1, GPU-hours of the stamped step-1 GBM attempt |
| `b61448033167` | 12-08 03:37 | M1, code-pin 01 |
| `105cb2984ba3`, `928a878c9405`, `0942e7130464` | | lead rows |

**What that means:**
- "The only row before the install is code-pin 01" holds from code-pin 01 onwards. Two earlier M1 rows exist (12-07).
- The D-S1 rowfix process started at 03:38Z, before the install, and wrote `0ce8540938d5` and `2a99e0d8e58a` at 04:19Z, after it.
- **None of these runs imports sentinel_nh.**
- The three runs S2-4 lists as earlier-environment runs all **started after** 04:06:11Z: the step-1 bootstrap at 04:21Z, the R-NH fits at 04:13Z and 04:41Z with the score at 05:08Z, and the smoke runs at 04:28Z and 04:48Z. They ran under the current environment. Correct the deviations log (R5b).

## 8. S2-6 and the diff from entry 08

**S2-6:**
- All 26 M1/sonde registry rows since 2026-12-07 record `code.argv[0]` as a script file under `scripts/`. None came from `-c` or stdin.
- Every M1 TrainingRun since then is a script invoked with the sentinel2 interpreter.
- The artefacts under `sentinel_runs/sonde/round3` trace to those scripts: env records, IV-pull logs, `rnh_equiv/`, `smoke/`, `tier_manifests/` and the run logs.
- **No row or data artefact needs superseding.**
- The workstream also discloses two code-file patches applied by stdin-Python at 03:57–04:01Z. Those are code, not rows or artefacts, and the resulting files are pinned and reviewed.

**The diff from entry 08** (entry 09 changed only `sonde_r3_cv.py`, adding the dev-fit mode, which is now removed; no `dev_fit` row or artefact exists):
- **Code:**
  - changed: `sonde_r3_codepin.py`, `sonde_r3_tier_manifest.py`, `sonde_r3_cv.py`, `guard.py`, `hx_data.py`, `nets_hx.py`, `padron.py`, `train_hx.py`;
  - new: `sensor_mask.py`;
  - tests: gbm, guard, nets and padron changed; `review_fixes` and `sensor_mask` added.
  - Each hunk maps to F1–F10, S2-5 (R-NH form) or the declared removal of entry 09's dev mode.
  - The new `sonde_r3/scale_floor` row is F1's declared per-fold report.
  - `score_h3`, `gbm_hourly`, `templates`, `chronos_h3`, `ensemble_h3`, `mf2lstm_ref` and `folds_r3` are unchanged.
- **Dependencies:** 12 added (package `__init__`s, `eval/metrics`, `eval/splits`, `sonde/evaluate`, `sonde/guard`).
- **Data:** added gridMET, the site registry, the DV catalog, the catchment statics and the re-issued manifests. The first-issue manifest aggregate is dropped.
  - The step-1 booster pin was **weakened** from a content aggregate (`e1f65756…`) to a size + mtime fingerprint (R5g).
- **External:** unchanged.
- **Nothing undeclared was found.**

## 9. R5: records and small items (Low)

- **a.** S2-1 quotes the "pair" reading's percentages but does not name the mean-missing reading. Record "pair", the code default, explicitly.
- **b.** Correct the deviations log's account of which rows preceded the install (§7).
- **c.** `padron.py` D-P2 and D-P11 still say "16 hourly hindcast channels". After F5 there are 23.
- **d.** `phase_fit` writes the `sonde_r3/scale_floor` row on every call, including each resume after exit 75. Write it once per fold, configuration and seed.
- **e.** F4 residual: LSTM-hourly sees 14 days of daily inputs, not the 365-day history. This is declared in its docstring, and the lead should accept it in writing.
- **f.** There is no hourly anomaly channel for discharge or gage, which have no hourly climatology. §3.1(2) lists them, so declare it, as for GBM F14.
- **g.** Two weak pins:
  - gridMET (1.06 GB) is pinned by size + mtime;
  - the step-1 booster directory moved from a content aggregate to a size + mtime fingerprint.
- **h.** The DV-catalog data label says "size+mtime", but its record is a sha256 (label only).

**Registered pre-review rows affected by R1–R5: none.**
- No fold, CV, fit, S-1 or scale-floor row exists.
- The R-NH equivalence rows `a163ff37ded6` and `1752aaef4c57` stand as the daily check that S2-5 records.
