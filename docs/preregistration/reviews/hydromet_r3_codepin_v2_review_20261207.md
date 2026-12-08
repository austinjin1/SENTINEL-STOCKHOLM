# Independent review: M6 SENTINEL-Hydro round-3 code-pin entry v2

**Date:** 2026-12-07, about 23:00–23:45 EST.
**Reviewer:** an independent Claude agent commissioned by the lead under part-3 ruling P3-1. The review was read-only: no file was edited except this one, no registry row was written and nothing was fitted.
**Entry under review:** `docs/preregistration/hydromet_round3_code_pins_v2.json`, sha256 `b03086e84d2aaf632cc2415f2e3bb8e3a0720a73d5fd26c66feb5e6dfb70fa89`, registry row `84f68781cb23` (79 files; it supersedes v1 `26c23ea2fa0b`).

**Entry integrity.** All 79 pinned files were re-hashed at about 23:02 EST, and all match. The entry file's sha256 equals `extra.entry_sha256` of row `84f68781cb23`.

**Data limits observed:**
- No England EA value was read.
- Nothing under `raw/uk_ea` was opened.
- No US val- or test-block data row was read. Every series-id scan below used a train-block date filter inside the scan, and the pool loads stop at 2021-09-30.
- One exception, metadata only: to explain F7 I read the DV series catalog's period-of-record lines (`begin_date`, `end_date`, `loc_web_ds`) for three sites. No value and no daily row was read.

## Verdict: **PASS WITH FIXES**

**What is correct:**
- The C1 model code (`a2s.py`, `train.py`) does what amendment §5.1 says: the frozen core is imported read-only, the sigmoid maps onto `A2S_BOUNDS`, the 7-DADMax is strictly trailing, the diel and grab operators are as specified, the K1 NaN fix works, the station weights are min(1, 365/n_obs), and the windows are 730 days with 365 of spin-up.
- The pool contains no val- or test-role, track-N val/test or reserved site, and no val/test-block label.
- The guards refuse `raw/uk_ea`.
- The stop rules exist with mtimes before the first fits, and they match §5.1.
- All pinned tests pass.

**What is wrong:**
- **F1 (High).** One defect contaminates the development cell: the LORO region of grab stations is wrong for one merged basin group, which leaks held-out-region rows into fold R4 training.
- **F2–F6 (Medium).** Five issues must be fixed in the next entry before K2 can be computed or the entry stamped.

**Already ruled.** K1 is settled by the lead's ruling (`17dbf830c768`): C1-A is dropped. I agree that the strict reading matches the stop-rule text.

**Fixes required.**
- **Before any fold-R3 or fold-R4 row counts:** F1.
- **Before the next C1 or free-head fit:** F3, plus F5 and F6 for the free head and C1-B.
- **Before K2 is computed:** F4.
- **Before the lead's stamp:** F2.

Everything else is Low or Info.

## Findings

| ID | Severity | Where | Finding | Pre-review rows affected |
|---|---|---|---|---|
| F1 | **High** | `scripts/data/hydromet_r3_us_pool.py:113-115` (applied by `r3/loro.py:22-31`) | Grab-station LORO region comes from the basin-group **label's** first two digits, not from the station's HUC2. The merged FINAL group `0712` straddles R3 and R4, so fold R4 trains on held-out-region rows | None registered yet. Pc fold R3 and R4 rows (the Pc chain is running under v2) must be superseded. Folds R1, R2, R5 and R6 are unaffected (verified) |
| F2 | Medium | `scripts/data/hydromet_r3_code_pins.py:57-64, 87-98`; `gso_mt/data.py:449` | The import closure still misses 6 modules that run in every fit, including the reserved-site guard `gso_mt/runner.py` (`assert_pool_clean`). This is the same class of defect that superseded v1 | No re-run: all 6 files are byte-identical to git `92e528c` (hashes below). The entry row needs a v3 that pins them |
| F3 | Medium | `scripts/train/hydromet_r3_loro.py:70-78`; `$RUNS/.../launch/q_loro_s0.txt`; `loro_worker.sh` | The runner does not enforce K1: it still accepts `--arm c1 --config A` (dropped by lead ruling R1) and `free_head --config A`. The pinned worker would run the six queued `c1 A` jobs if started | None (no C1 fit has run) |
| F4 | Medium | `r3/loro.py:35-48`; `r3/pool.py:42-60`; `r3/refs.py:49-55` | The K2 metric cannot be computed as specified. `j_t` scores a single model, so no common-cell intersection exists. The pool carries no provisional flags and `PoolData.target_mask` silently ignores `approved_only`. That part is harmless today: I measured 0 provisional cells in the pool's train block | No re-fit needed: predictions are saved for every date. The K2 scorer (next entry) must apply the intersection |
| F5 | Medium | `scripts/train/hydromet_r3_loro.py:51-65` versus `r3/train.py:25` | The free head (a GRU) is trained on 730-day windows but predicted as one 5,844-day rollout. Length extrapolation can handicap the ablation that C1 must beat (FIC, K2) | None yet (the free head has not run) |
| F6 | Medium | `r3/train.py:106-109` versus `hydromet_sota/physics.py:149-153` | C1-B's θ differs from Pc-Q's θ for the same Q̂. C1-B uses exp(log Q̂) = Q̂ + 0.01, with no floor and no NaN fallback. The frozen `Air2StreamQ` uses max(exp − 0.01, 1e-3), with NaN → 1. A NaN Q̂ would also bring back the 0 × NaN gradient failure | None (B is refused under v2). C1-B is now the only C1 configuration |
| F7 | Low | `scripts/data/hydromet_r3_us_pool.py:137` | The mixed-sensor scan reads series ids on all dates, val/test blocks included. One of the 8 flags (05536356) is decided only by val-block metadata, and two (12510500 and 301124081395901) only by pre-train-block metadata. Otherwise the loc_web_ds logic is sound | DO rows only (descriptive cells; J_DO gates only C3) |
| F8 | Low | `r3/guards.py:23` | `FORBIDDEN_PREFIXES` covers `raw/uk_ea` only. `processed/uk_ea_ecology/` (including `chemistry_matched_*.parquet`, built from `raw/uk_ea/wq`) is not refused at runtime | None |
| F9 | Low | `scripts/eval/hydromet_r3_uk_ea_audit.py:35-39, 77-79` | The audit is a text search for "uk_ea". It cannot see reads through imported shared modules, computed paths or binary caches, and it whitelists whole files | `40b1b43258da` stands as "no textual reference", not as proof that no read happened |
| F10 | Low | `r3/a2s.py` (no DO head); `hydromet_r3_loro.py:57`; `hydromet_r3_code_pins.py:67-76` | C1's DO head (§5.1) is not implemented and is not listed under `pending_not_in_this_entry`. C1 runs save no DO output | None. The DO head is DO_sat(T̂w) × a ratio of observed values, so it can be computed post hoc from saved Tw |
| F11 | Low | `hydromet_r3_loro.py:154-166`; `r3/train.py:146-147` | There is no non-finite guard. A NaN parameter makes `loss_fn` return None, the step is skipped silently, and the run ends by patience | None |
| F12 | Low | `hydromet_r3_loro.py:85-86` versus `:101` and `:117` | Pins are verified before an unbounded GPU wait and before the lazy imports, so a file could change in between without detection | None |
| F13 | Low | `hydromet_r3_loro_pc.py:91-92` | The Pc K4 ledger writes `progress.json` only at the end of a fold. A fold killed at the 2-h limit is not counted | None |
| F14 | Info | `r3/train.py:71, 86`; `gso_mt/data.py:506` | C1 drops 2,662 of 237,770 grab-T rows that have no time (A4: the GBM references must be offered the same rows). The US solar channels use arch-v2 `elev_m`, not `ele_mt_cav` (effect ≤ 2e-5 per metre on clear-sky radiation) | None |
| F15 | Info | `r3/fast.py`, `r3/rtd.py`, `tests/test_hydromet_r3_{fast,rtd}.py` | These files were created after v2 (23:03–23:18). They are not pinned and not reviewed here | None |

## Detail

### F1 (High): grab-station regions break leave-region-out for fold R4

**What the code does.**
- Lever sites take their region from their own `huc4` (line 111), which is correct.
- Grab stations take it from `gst["basin_group"]` (line 114). Their basin group is the FINAL split's group label, and merged groups are named after one member HUC4.
- The FINAL group `0712` spans from Illinois to Wyoming (lon −106.8 to −86.3). The frozen fold file assigns it to **R4** as a whole, by its majority HUC2 (`tracks.assign_folds`; 0 FINAL groups straddle folds).
- The code puts all 108 of the group's grab stations into **R3**, because the label starts with "07".

**Counts.**
- 82 of these stations are physically in HUC2 10, which is R4. Their own HUC8 is in `hydromet_wqp_national/stations.parquet`. They hold 7,421 grab-T rows.
- 26 more are in HUC2 07 (2,260 rows) but belong to the group of 152 sites that fold R4 scores.
- `WQP:USGS-05549501` is on the **same RiverATLAS reach** (HYRIV_ID 70506691), 93 m from scored site `05549500`. It sits in fold R4's training set.
- One lever site of group `0712` (own HUC4 0712) is also in R3.

**Consequences.**
- Fold R4, which scores 326 sites (47 % of them in group `0712`), trains on rows from inside its held-out region and group.
- The R4 training-group list contains `0712`, which changes the early-stopping draw.
- Grab-using models gain the most: C1, G1c, G2c, G1c-Ta and R-TDc with grab. Pc and R-TDc without grab gain least, so the defect tilts K2 towards C1 against Pc.

**The literal amendment rule does not fix it.** §4 reads "the region that holds its HUC2". Applied literally, it still leaves the 93 m pair across the fold boundary, because 05549501 has HUC8 07120006 (R3) while 05549500 is scored in R4.

**Fix.**
- Give every non-FINAL location the fold of its FINAL basin group. This is the fold file's own rule, and every one of the 3,688 kept non-FINAL locations has a FINAL group.
- Record it as a deviation, rebuild `locations.parquet` and write a new entry.

**Simulated under that rule.**
- 109 locations move.
- The fit, early-stopping and scored sets of R1, R2, R5 and R6 are **identical**.
- R3: the fit set goes from 4,085 to 4,194.
- R4: the fit set goes from 4,059 to 3,924, and the early-stopping set from 249 to 257.
- Every scored set is unchanged.

**Effect on runs.** The Pc chain (`launch/pc_chain.sh`, folds R1→R6) should stop before R3, or its R3 and R4 rows should be superseded.

### F2 (Medium): the code-pin closure is incomplete

`import_closure` imports the module list at module level only. It does not run `load_v2_train`, whose line 449 `from .runner import assert_pool_clean` pulls in modules the entry does not pin. A runtime check (`sys.modules` after importing the fit path plus that module) found 6 such files:

| File | sha256 (= git `92e528c`) | Mode |
|---|---|---|
| `sentinel/hydromet_sota/gso_mt/runner.py` | `69f16a2ec57cac614c6c4f0c2a0023df9b351bbbb772f4b93d07189f47bdf705` | 664. It is pinned in `hydromet_arch_v2_code_pins.json` and matches, but the round-3 runner does not check that pin |
| `sentinel/models/hydromet/runner.py` | `1433c26b04fbea70622fc43b44c5b559743aeaf651e4385f33b178d69f1a1bcd` | 664, pinned nowhere |
| `sentinel/models/sonde/runner.py` | `28a1ba006b88c114a05145406251276ddcd85dfe13cbf85f8c62328036bf5ea4` | 444 |
| `sentinel/models/sonde/common.py` | `38524bf14e43f0e8b4679389499269948eb34cf459c1b92d140ba9dd1a2a6281` | 444 |
| `sentinel/models/baselines/__init__.py` | `f22e86820ef1289b477789d882178801a63d8e336e74ac17bfaa27a0ef4ed8c0` | 664 |
| `sentinel/models/baselines/sonde_baselines.py` | `bea0955d80a49eec942e5e3b7210a0b916f33b1b71ccea8629c8a747cb14b89d` | 444 |

**Recommended fix:** compute the closure after a real pool load, for example in a smoke subset run, or by an AST walk that includes function-level imports. A static AST walk with function-level imports finds 19 unpinned modules. Some of them are never executed, but pinning them all costs nothing.

### F3 (Medium): the K1 outcome is not enforced in code

- Lead ruling `hydromet_round3_k1_lead_ruling_20261207.md` R1 drops C1-A.
- Under v2, the runner accepts only configuration A. That means `c1 A` (dropped) or `free_head A` (not the mirrored configuration, R3).
- `q_loro_s0.txt` still lists `c1 A` for all six folds.

**Fix:** in v3 the runner should refuse any arm and configuration without a K1 pass in `smoke/k1_smoke.json`, and refuse C1-A explicitly. Remove the queue.

### F4 (Medium): the K2 metric as specified has no implementation in this entry

- `stop_rule_K2.json` and §4 require pooled six-fold J_T on cells where the **approved** observation **and every compared model** are finite, with the 60-day rule applied to those cells.
- `loro.j_t` takes one model and applies neither the intersection nor approval.
- `R3Pool` drops `HydroMetData.prov`. The M6 standard scorer, `models/hydromet/evaluate.common_mask`, defaults to `approved_only=True`.
- `refs.PoolData.target_mask(..., approved_only=...)` accepts the flag and ignores it, so a frozen caller asking for approved-only cells would silently get provisional ones too.

**Measured, so the approval half is moot in practice.** I loaded `HydroMetData.prov` for the 5,313 kept locations over the train block (CPU, read-only). It has **0 provisional cells** in every scored and fitted label array:

| Label | Finite train-block cells | Provisional cells |
|---|---|---|
| `temp_c_mean` | 3,030,872 | 0 |
| `temp_c_7dadm` | 3,176,536 | 0 |
| `do_mgl_mean` | 870,956 | 0 |
| `do_mgl_min` | 903,630 | 0 |

C1's early-stopping J_T therefore already uses approved cells only.

**What remains (Medium) is the common-cell intersection.** No code in this entry computes the pooled six-fold J_T on cells that are finite for every compared model, with the 60-day rule applied after the intersection.

**Fix:** a reviewed K2 scorer, in the next entry, that:
- intersects the cells of every compared model;
- applies the 60-day rule after the intersection;
- pools the six folds;
- asserts 0 provisional cells.

`PoolData.target_mask` should raise on `approved_only=True` instead of ignoring it (Low).

### F5 (Medium): free-head inference protocol

- `predict_full` runs both arms from 2005-10-01 to 2021-09-30 in one sequence.
- For C1 this is the frozen Pc protocol, and the integrator is contractive (a3 ∈ (0, 1)), so it is acceptable.
- The GRU was trained only on 730-step windows whose state starts from h0(z). Its 5,844-step rollout is unvalidated. Any drift there lowers the ablation's score and favours C1 in the FIC ablation (i) and in K2.

**Fix:** score both arms by 730-day windows, keeping the last 365 days (stride 365), as in training, or show on the early-stopping sites that windowed and full predictions agree.

### F6 (Medium): C1-B's θ must match the frozen Pc-Q θ

- log Q̂ is log(Q + 0.01) (`hydromet_sota/data.py:14`).
- `train.batch_tensors` uses θ = (Q̂ + 0.01) / mean(Q̂ + 0.01).
- `Air2StreamQ.set_qhat` uses max(Q̂, 1e-3) / mean(·), with NaN → 1.

These diverge at low flow. The amendment says that "both cores … are the code M6 already uses for P". C1-B should build θ with the frozen `set_qhat` logic, and it should be tested for NaN Q̂. `theta.clamp` does not remove NaN, and `air2stream_q_simulate` multiplies the increment by the scale, which brings back 0 × NaN in backward.

### F7 (Low): mixed-sensor DO rule

I re-derived the rule from series ids on the train block only (scan filter), using the catalog's `loc_web_ds`.
- No pool `ts_id` is missing from the catalog.
- No (site, statistic, loc_web_ds) has more than one `ts_id`, so `loc_web_ds` is a valid sensor key here.
- Using rows with at least 2 of the 3 statistics (`dropna(how="any")` would drop them) adds no site.

**Result:** 5 sites on the train block, against the build's 8.
- 05536356 differs only in WY2022 (SuperGage and AOC EXO sensors overlap from 2021-12-09). The build therefore used val-block metadata to drop one train-role site's DO rows.
- 12510500 and 301124081395901 are mixed only before 2007-10-01.

**Fix:** add `filters=[("date", ">=", TRAIN_START), ("date", "<=", TRAIN_END)]`. This is the arch-v2 "date filter inside the scan" rule.

### Other notes

- **Two FINAL train-role sites carry a reserved number inside their key.** The 9-digit `023000095` contains `02300009`, and `040851385` contains `04085138`. Neither reserved site is in the pool. `contains_reserved_id` deliberately treats the 9-digit sites as distinct. This predates round 3 and is for information only.
- **The early-stopping share of training sonde sites varies by fold, from 6.6 % (R2) to 28 % (R5).** The draw is over all training basin groups, including grab-only and lever-only groups. That follows the amendment's wording.

## Checklist

### 1. C1 δ-A2S-T

| Check | Verdict | Evidence |
|---|---|---|
| Integration correct; frozen core read-only | ✓ | Core A is `air2stream_simulate` from the frozen module (hash `6eab5a08…`, as amendment §11). Core B is `air2stream_q_simulate` (`6818be34…`). There is no monkeypatching in v2. The test `test_core_A_is_exactly_the_frozen_integrator` is bit-exact |
| Sigmoid onto bounds | ✓ | `a2s.py:92-95`, with bounds imported from the frozen code; tested |
| Core B flow term | ✓ | The frozen increment is divided by θ^a4, and the amplitude by θ^a4 (config `diel_head`) |
| Per-fold Q̂ | — | Not in this entry (pending). F6 applies |
| Diel head and 7-DADMax | ✓ | max = Tw + A_t. 7-DADMax = conv1d over 7 days of dmax with the first 6 values NaN, i.e. strictly trailing. The label equals the strict trailing mean of daily max exactly: max \|Δ\| = 0 over 3,174,072 pool cells |
| Grab operator | ✓ | Tw + A·cos(2π(h − φ)/24), φ ∈ [12, 18]. A row without a time is unusable and is excluded consistently in the sampler, the weights and the loss |
| DO head | ✗ (absent) | F10 |
| Masked loss | ✓ | `_masked_sq` masks before the square, and the mask includes a finite prediction. Gradients were finite: in the unit test, in K1 attempt 2 (every arm) and in my CPU replay on real pool batches (5 steps each, c1_A and free head). Pool inputs `ta`, `drange` and `cloud` have 0 non-finite cells, so 0 × NaN cannot come from the forcing |
| Station weights | ✓ | min(1, 365/n_obs) per row type; quantiles are 0.07–1 |
| Windows | ✓ | 730 days, loss on the last 365. The pool starts 2005-10-01, so every train-block label can be a loss day |
| Optimiser and seeds | ✓ | As specified in the config. Best state reloaded. The sampler and noise are reseeded each epoch |

### 2. LORO-dev runner

- **Fit rows:** region ≠ k (F1 aside), with the early-stopping groups removed. Every label is in the train block: 0 pool cells lie outside it.
- **Early stopping:** 15 % of the training groups, seed 0, drawn only from training groups. Every fold has early-stopping sites with at least 60 days: from 44 (R2) to 295 (R5).
- **Scored sites:** FINAL train-role sites in region k. The counts equal amendment §4 exactly: 289, 313, 78, 326, 162 and 457 sites, 1,625 in all, in 59 groups.
- **Never touched:**
  - All 1,625 sonde sites are train-role.
  - No non-FINAL key maps to a FINAL val/test site.
  - All 3,259 grab stations are track-N train-role.
  - No FINAL or lever site has a track-N twin.
  - No reserved site is in the pool.
  - `raw/uk_ea` is absent from the runtime closure.
- **J_T:** per-model 60-day rule ✓; approval ✓ in fact (0 provisional cells); the common-cell intersection is not implemented ✗ (F4).

### 3. Parity (A4)

- C1 and Pc share `fold_sets`, the early-stopping groups and the targets.
- Pc's donors include the early-stopping sites (deviation D6, accepted by the lead). This favours Pc.
- The GBMs, R-TDc, G1c-Ta and Pc-Q are not in this entry. The tuning of `max_rows_per_site` over {1000, 3000, all} **cannot be verified here**. The v3 reviewer must check it, together with the A4 row parity for grab rows without a time (F14).

**Anything favouring C1:**
- F1 (against Pc and R-TDc without grab);
- F5 (against the free head);
- C1's early stopping on the gate metric itself (Info: the references stop on their own losses on the same groups, which is close to equivalent).

### 4. Lat/lon

- ✓ The pool statics are `elev_m` plus the 40 schema columns, with no lat/lon. The encoder gets 40 columns. Pc's donors use the 40 schema columns.
- Latitude reaches C1 only through `cloud_ratio` (`solar.py`).
- `pool.lat` is carried but used nowhere in r3.

### 5. Pool build

- ✓ It is a subset of the pinned arch-v2 pool, and the fingerprint matches `pins.json`.
- 1 km snapping: 747 locations dropped.
- Grab duplicates: 1,661 pairs, of which 953 are T rows (dropped).
- Mixed-sensor rule: sound (F7).
- No reserved, test-role or val-role site enters.
- The region rule is wrong for group `0712` (F1).

### 6. Guards and audit

- ✓ The loaders refuse `raw/uk_ea`, including through `..` and symlinks (tested). The open hook is a second layer.
- Gaps: F8 and F9.
- I checked that no module in the runtime closure references `uk_ea`. Its readers are M5 modules, `data/sources/uk_ea.py`, `data/bio_uk_ea.py`, `data/bio_taxonomy.py` and `analysis/thresholds.py`.

### 7. Stop rules

**K1:**
- Both files are 0444 with mtime 22:42:12 EST. That is before K1 attempt 1 (launched 22:43:08) and before the first LORO-dev fit (Pc R1, 23:09:10).
- K1 matches §5.1: it adds 23 steps with the median over steps 4–23, batch 256, 730-day windows, and "one fix, one re-run, then drop".

**K2:**
- K2 matches §5.1 and §4: seed 0; A/B selection with a tie going to A; "≤ every" comparator in {G1c, G2c, G1c-Ta, Pc, Pc-Q, the better R-TDc form, the free head}, with no tolerance; else STOP.
- Its K4 budgets equal the §9 table.
- Erratum: K2 cites "§8"; the budgets are in §9. This is recorded in the entry and in deviations D1.
- The K1 outcome is `smoke/k1_smoke.json`:
  - c1_A: 0.348 s/step;
  - c1_B: 0.489 s/step;
  - free_head_A: 0.026 s/step.
- The lead's strict ruling (`17dbf830c768`: C1-A dropped; B gets one fix and a final re-run) is the correct reading of the stop-rule text.

### 8. Tests

`pytest -q -p no:cacheprovider tests/test_hydromet_r3*` (CPU, run 2026-12-07):
- **The 5 test files pinned in v2** (hashes verified) gave **24 passed, 0 failed**.
- The full glob also collected the post-v2 files `test_hydromet_r3_rtd.py` and `test_hydromet_r3_fast.py`. With them, **30 passed, 0 failed**.

**Gaps the tests leave:**
- no test of `fold_sets` or `j_t` among the pinned v2 tests;
- no test of the pool region rule, which would have caught F1;
- no test for a NaN θ.

## Pre-review rows

At review time the only pre-review row under v2 is the entry itself (`84f68781cb23`). No `M6R3/loro_dev_v1` row exists: Pc fold R1 is running.
- Pc rows for folds R3 and R4, once registered under v2, are affected by F1 and must be superseded and re-run under the fixed entry.
- Rows for R1, R2, R5 and R6 are unaffected by any finding, apart from the K2-scorer requirement of F4, which needs no re-fit.
