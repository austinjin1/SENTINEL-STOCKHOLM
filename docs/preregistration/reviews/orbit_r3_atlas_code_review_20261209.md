# SENTINEL-Orbit (M2): independent review of SatWQ-Atlas (model, training, dev_v6a builder) and the trust of its kill result

**Reviewer:** independent reviewer (AI-assisted), commissioned by the lead. I did not contact the M2 agent.
**Opened:** 2026-12-09 06:29:47Z, the first `date -u` of the Atlas checks. **Completed:** 2026-12-09 06:34:38Z (`date -u`).

**Rules kept.**
- Read-only.
- No validation number was computed. I read the stored `kill.json` and recomputed nothing.
- No label was read.
- Tests ran on synthetic data only, at nice 15 with 4 threads, CPU only.

**Authority:**
- `orbit_round3_amendment.md` §2.3 (Atlas), §3 item 2 and §4 (dev_v6a);
- rulings_02 O10–O15 and rulings_06 (K2);
- arch-v2 §3.2, §3.7 and R-18a (the kill rule).

**Scope:**
- `sentinel/models/orbit_v3/atlas.py`, `atlas_data.py`, `atlas_train.py`, `srf.py`, `devv6a.py`;
- `scripts/train/orbitv3_atlas.py`, `orbitv3_atlas_queue.py` and `scripts/data/orbitv3_build_dev_v6a.py`;
- `configs/orbit_v3/atlas.yaml`;
- the shared `orbit_v2/arm.py` and `train.py`;
- the 18 trained networks: main 9, plus the ablations a_a, a_b and a_c with 3 each;
- pins up to `a16492685007`.

## Verdict: **PASS WITH CONCERNS**

**No code defect was found that under-rates Atlas.**
- The encoder transfer is complete.
- The view-S path equals v1 at initialisation.
- The ρ scale and the fill-value guard are right.
- The history and view-dropout rules match the stamped text.
- The training loop is the A0 loop.
- Resumed segments restore the full training state.
- Every successful segment ran the same Atlas code.
- The kill computation used the frozen v1, the 3-unit ensemble and common rows.

**The kill result (rule failed) is trustworthy as a result of the code as written.**
- Atlas − v1 = +4.03 MdSA points on chl-a (worse) and +0.03 on Secchi, on `valxval_lake` (n 1,374 and 2,311, nothing dropped).
- The rule needs Atlas ≥ 2.0 points *better* on both.
- Each of the three seed units is worse than v1 on chl-a: 52.75, 50.75 and 51.91 against 48.53.

**One concern (U-1) could only have lowered Atlas, and it is a reading of the stamped text rather than a bug.**
- Atlas's "geometry" leaves out 4 of v1's 7 geometry inputs, including Sen2Cor AOT and shore distance.
- No stamped text or ruling decides this.
- I cannot quantify its effect without a refit. Reversing the kill would need Atlas to gain ≥ 6.03 points on chl-a **and** ≥ 2.03 on Secchi.

**K2.** No K2 run exists (`selection_val` holds `kill.json` only). K2's selection script has its own reviews (`orbit_atlas_selection_k2_*`). This review covers the networks and comparators K2 would read.

## 1. Code versions actually used

**Pin history.** Across pins `d9a02a…`, `66c8c1…`, `34a3c3…`, `d992c2…`, `0633a2…` and `a16492…`, the Atlas training closure changed as follows:
- **`atlas.py`, `atlas_data.py`:** they changed before pin `d992c2` (06:29:52Z). This is the RHO_MAX fill-value guard (O15) and the ρ-scale reading (O14).
- **`configs/orbit_v3/atlas.yaml`:** between `d992c2` and `0633a2`, only `candidate_sha256` changed (`cc2d1376…` → `3a7eab0b…`). That is the regenerated v1 candidate; the recipe `set` did not change. Git diff `c0606d7` → `5441881`.
- **`orbit_v2/train.py`:** at `a16492` (12:56Z), only `torch.load(..., map_location="cpu")` changed (git diff `c0606d7` → `5441881`).
- `atlas_train.py`, `orbitv3_atlas.py`, `devv6a.py`, `srf.py`, `arm.py`, `ssl.py` and `satwq.py`: unchanged from `66c8c1` onward.

**Segment timeline** (`TRAINING_LOG.md`; start times EST):
- **Failed first attempts.** The only attempts under the old `atlas.py` / `atlas_data.py` were the first tries of main u0i0, u0i1 and u0i2 (00:51–00:53 EST, 05:51Z, pin `66c8c1`).
  - All three failed with a NaN loss, which is the 9.97e36 fill value (`queue/failed_nan_20261208`).
  - u0i0's log shows `ep 0 nll nan` and then the failure at the next inner evaluation, so no checkpoint was written (the first save is at epoch 4).
  - Their only lasting output is the seed-0/1/2 SSL cache. The SSL code is unchanged in every pin, and the key covers config, normalisation, seed and scheme.
- **First successful segment.** Every network's first successful segment started at or after 01:30 EST (06:30Z, pin `d992c2`) with no "resumed from" line. The main u0i* runs restarted at epoch 0.
- **Consequence.** All successful segments of all 18 networks ran the same `atlas.py`, `atlas_data.py`, `atlas_train.py`, `devv6a.py` and `srf.py`.
  - The training-relevant files differ only in `train.py`'s `map_location`, a load-time detail.
  - Saved configs equal `atlas_train.resolve(atlas.yaml, variant)` today for 18 of 18 networks.
- **dev_v6a build** (row `62f26c6a1c70`, 2026-12-08 05:37:09Z, gate row `20d6be316fc0`). All 9 builder files recorded in the row hash the same today. `load_v6a` re-checks the artefact hashes and the audit on every run (`atlas_data.py:73-87`).

## 2. Evidence

**Tests** (synthetic, CPU, nice 15, 4 threads):
- `tests/test_orbit_v3_atlas.py`: 11 passed. It includes `test_view_s_equals_v1_at_init`, `test_every_row_keeps_a_view` and `test_fill_values_are_missing_bands`.
- `tests/test_orbit_v3_devv6a.py`: 11 passed. It includes `history_index` against a brute-force version.
- The resume tests of the A0 review (`test_orbit_v2_model.py`, `test_orbit_v2_arm.py`) cover the shared loop.

**Networks** (`network.json`, `model.pt`, `part_*.json`):
- **Seeds.** main seeds are 0, 1, 2, 100, 101, 102, 200, 201, 202 (R-17); the ablations use 0–2.
- **Encoder.** `n_transferred` = 54 in all 18. That is **all** 54 v1 tensors of the transferred layers (the cached SSL state dict holds 71 tensors, 54 of them in `TRANSFER`).
- **Pretraining.** One key per seed, shared with A0 and A1 (the same 9 cache files).
- **Segments.** 15 of 18 networks had 2–4 successful segments: all 9 main networks plus a_b and a_c (3 each); a_a had 1 segment each.
  - Every resumed segment logs "resumed from … at epoch e (best b: s)" at the epoch after the checkpoint (e.g. main u0i0 at epochs 24, 44 and 67), and finished by early stop at best + 16.
  - The `TypeError: RNG state must be a torch.ByteTensor` crashes happened at load time, before any training step, and rewrote no checkpoint. The next attempt read the same checkpoint.
- **K4.** All 18 have targets [chla, secchi, tss, turbidity], so K4 dropped nothing.

**Kill record** (`sentinel_runs/orbit/v3/selection_val/kill.json`):
- v1 reference: `FREEZE_orbit.json` sha `81ccfa2a…`, its 5 frozen networks, v1 predictions sha `3f39332e…`.
- Atlas: the 9 main `preds.npz` files, each with its sha recorded.
- Selection script sha `dbfc0289…`, pin row `7bd4ec1a8253`, `units.py` `bd1c9ba3…`.
- Paired role-block bootstrap with B = 2,000: chl-a diff +4.03 [−1.50, +10.29]; Secchi +0.03 [−2.43, +1.75].

## 3. Per-item verdicts

### 3.1 Fidelity to amendment §2.3: **PASS, with U-1**

| Stamped item | Code | Verdict |
|---|---|---|
| Band token = v1 token + E_proc; λ = SRF centroid | `atlas.py:104-118`. `proc` is zero-initialised. View-S λ is `pipeline.lam_matrix` = `srf_info` centroids (`data.band_wavelengths`). View-A λ uses `srf.view_a_lambda` from the same `srf_info` for S2 and the pinned USGS RSR for Landsat (O12) | PASS |
| ρ: Sen2Cor as v1; ACOLITE ρ | View A is the stored value, read as ρ (O14). Values with \|ρ\| > 2 are missing (O15; `atlas_data.py:121-124`) | PASS (ruled) |
| Shared v1 encoder; view S = v1 pixel set; view A = one pseudo-pixel with an std/cv side MLP and a window-pixels input | `atlas.py:131-150`. The side and window MLPs are zero-initialised, so at the first step view S equals v1's chip embedding (tested) | PASS |
| View dropout 0.3 per view, never both | `AtlasSet.batch` (`atlas_data.py:258-268`). A clash keeps one view at random; single-view rows are never dropped | PASS |
| History: same water body and role, QC, ≤ 2023, \|Δt\| ≥ 3 d, Test-S scenes excluded, ≤ 32 = 16 nearest + 16 by sha256 order; tokens = view A + meta MLP; 2 SAB + PMA; set dropout 0.3; learned empty token; no count | `devv6a.history_index` (exact against brute force), `devv6a.select` (the pool excludes Test-S scene keys), `atlas.py:153-169`, 191-196, `AtlasSet.batch` 284-297 | PASS |
| Fusion [target, ℓ, target − Wℓ, geometry, DOY]; coordinate-free | `atlas.py:197`. No latitude or longitude. Geometry = cos SZA, cos VZA, cos RAA, sensor one-hot | PASS (see **U-1**) |
| Heads: K = 5 mixture per target, standardised on the fit cell, weights 1 | `atlas_train.py:165-166`, `loss_weights=None` | PASS |
| Training: the v1 recipe (lr, batch, epochs, patience, dropout, inner rule on chl-a and Secchi); seed units; EMA 0.999; fp16 AMP; checkpoints | `atlas_train.py:172-184` calls `run_epochs_ema` with v1's `finetune` values and inner set = dev inner rows (both views where available, `cells` `atlas_data.py:209-221`). The SSL-initialised encoder is transferred in full (54/54) | PASS |

### 3.2 Leakage, and the dev_v6a builder: **PASS**
- **Fit and inner rows.** Fit = `fit_and_inner(..., "base")`: train role and train years, non-buffer, any label (`atlas_data.cells`). Inner = dev inner rows.
- **AquaCorr rows** enter the fit only with `rowcell = "fit"`: train role, train years, not near-duplicating a dev_v5m row (`devv6a.select`). Validation-role AquaCorr rows are `sel` only.
- **Excluded before any value is read:** protected rows, Test-L ids, GLORIA-sourced rows, rows near the reserved M1 sonde sites, S2 acquisitions on a Test-S scene key, Landsat acquisitions near a Test-S point on the same date, and acquisitions near a test-role station on the same date.
- **The loader** refuses a protected row and an unclean audit (`load_v6a`).
- **History members** must share the water body *and* the role.
- **No label is read** for view A or for history members.

### 3.3 Resume: **PASS**
- **Atlas did resume.** 15 networks resumed, many after the RNG-state crash.
- **What the resume restores.** It reloads model, EMA, optimiser, scheduler, GradScaler, numpy, torch and CUDA RNG, best state, history and epoch. It refuses a checkpoint from another run.
- **Same as uninterrupted.** The CPU tests show bit-identical histories and weights for a resumed run. Across segments the code did not change (§1).
- **Crashed attempts.** They failed before the first step and left the checkpoint untouched.
- **Remaining differences.** The only possible ones come from non-deterministic CUDA kernels and segments on different (identical-model) cards. This is precision, not bias.

### 3.4 The kill computation (inputs): **PASS**
- Per the record, it uses `units.members` and `units.kill_criterion` unchanged.
- It compares the 3-unit ensemble with the **frozen** v1 (R-18a) on common `valxval_lake` rows, and drops no row.
- The script's own review chain is `orbit_atlas_selection_k2_review`, `_verify` and `_verify2` (2026-12-08). I did not re-run it.

### 3.5 Search for under-rating defects: **none found; one unruled reading (U-1)**

| Checked | Finding |
|---|---|
| Encoder transfer complete? | Yes: 54/54 tensors in all 18 |
| View S equal to v1 at initialisation? | Yes, by test. The new layers start at zero |
| λ consistent between views and with SSL pretraining? | Yes: the same `srf_info` centroids |
| ρ scale of view A (a missing π would scale the tokens) | Read as stored ρ. M2's measured ratio to Sen2Cor is 0.69–0.85 against 2.2–2.7 with π (O14) |
| Fill value 9.97e36 | Guarded since `d992c2`. Only the 3 failed first attempts saw it; they left no checkpoint |
| Mixed code across segments | None (§1) |
| A bad resume (state not restored) | No: full restore, and the CPU tests show equality |
| Early-stopping rows | Dev inner rows, with view A and history at evaluation (no dropout when `train=False`) |
| Inference | `predict_mixture` with `train=False`: both views, full history, no dropout. A-d (view A off) is a separate file |
| Pretrained network of the wrong seed or configuration | No: the keys match the seed and A0's configuration |
| **Geometry inputs** | **U-1 below** |

## 4. Concerns and actions

| # | Severity | Concern | Could it under-rate Atlas? | Action |
|---|---|---|---|---|
| **U-1** | Medium (a reading, not a bug) | Atlas's fusion "geometry" is cos SZA, cos VZA, cos RAA and the sensor one-hot (`atlas.py` `N_GEO`, `atlas_data.assemble`). v1's geometry also has `aot_c3`, `log_dist_land`, `n_water_win` and `scl_c3_n_water` (`pipeline.GEO_COLS`). Shore distance is the arch-v2 text's "main error source in small lakes". AquaCorr-only rows do not have these four. The amendment says only "geometry" in §2.3 item 4, while item 3 lists the member meta as angles + sensor. No ruling decides it | **Yes, only in that direction.** It applies to dev rows, where v1 has these inputs. Size unknown without a refit. Reversing the kill needs ≥ 6.03 points on chl-a and ≥ 2.03 on Secchi | Lead ruling. Either (a) record that "geometry" means angles + sensor, so the kill stands as a result of Atlas as specified, with this disclosed beside it; or (b) rule that it meant v1 geometry, in which case the kill is of an off-specification Atlas and any re-test is a new configuration under the caps. I recommend (a) with disclosure: the text is ambiguous, the reading is consistent with item 3 and with rows that lack Sen2Cor metadata, and nothing suggests a 6-point chl-a gain |
| U-2 | Low | `atlas.py`'s docstring says the side MLP takes asinh(π·std / 0.01), but the code uses asinh(std / 0.01) (`atlas_data.make_store`), consistent with O14 | No | Fix the docstring at the next allowed edit |
| U-3 | Low (record) | The 9 SSL cache files that Atlas, A0 and A1 share are pinned nowhere (the same as A-1 of the A0 review) | No | Record their sha256 in the next freeze candidate (list in `orbit_r3_arm_code_review_20261209.md` A-1) |

**Design facts to disclose beside the kill.** These are not defects and are as stamped:
- The Atlas table holds 521,136 rows, 465,755 of them AquaCorr. Main networks predict 262,017 rows outside the fit, so they fit about 259,119 rows, many times v1's dev_v5 fit cell per epoch.
- Patience and the epoch cap are in v1 epochs, as stamped.
- Best epochs of main ranged from 7 to 62.

**Artefacts:** `/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/orbit_arm_review/` (`pins.jsonl`, `closure_rows.json`).
