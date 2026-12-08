# SENTINEL-Lite (M7), entry 23: project Round 3 (Dec 2026) amendment — DRAFT for the lead's stamp

**Written by:** M7, 2026-12-07, 17:40 EST (`date` read immediately before writing: Mon 07 Dec 2026 17:40:44 EST).
This is a **new** file. Entries 1–22 keep their bytes; their sha256 values are listed in §23.12.

**Not the same as** `lite_round3_prereg_20261113.md` (entry 21) or `lite_round3_record_20261114.md` (entry 22). That
"round 3" (the entry-21/22 round) closed on 2026-11-14 with no label. This entry belongs to **project Round 3**,
opened by `docs/plans/round3/ROUND3_BRIEF.md` on 2026-12-07.

**Governing rulings** (sha256 in §23.12):
- `LEAD_RULINGS_ROUND3_20261207.md` §A;
- `LEAD_RULINGS_ROUND3_20261207_part2.md` §C, FIC, D and F (part 2 governs where they differ);
- `RESERVATIONS_ROUND3.md`.

**Written before any validation number on any new arm exists.** No new arm has code, a checkpoint or a registry row.
No TF25 label value has been read. Nothing here lowers a bar or changes a threshold of entries 1–22.

---

## 23.0 What exists at the time of writing

| Item | State |
|---|---|
| TF25 lock | `docs/preregistration/lite_tf25_lock.json`, sha256 **`94e7c04cd4b631d1f69809ec1d087718613939285cf2e945e7b57f3aa601beb1`**, written 2026-12-07 17:39 EST. Registry row **`acf5544ed650`** (`lite_r3dec/tf25_lock`, from `scripts/data/build_lite_tf25.py`). Locked pair list `processed/naip_matchups/lite_tf25/pairs_locked.parquet`, sha256 `aed1ff47a03b82a4aa1ed8fab0dddbaf812e2203a3a98eadd847a652cec1345f`. |
| TF25 build | Imagery and keys only. The `plan` and `lock` runs are inside `TrainingRun`. `chips` is **running detached** (PID 527832, CPU, 4 workers; 1,863 requests in 1,235 DOQQs; log `sentinel_runs/lite/logs_r3dec/tf25_chips_20261207-1739.log`). It ends by writing label-free eligibility counts (registry experiment `lite_r3dec/tf25_imagery_counts`). |
| WQP labels for TF25 | **Not read.** Keys came from the harmonised partitions `wqp_discrete/variable=<v>/data.parquet`, columns `site_id, state, huc8, lat, lon, site_type, activity_start_date` only. `matchups.load_wqp` was never called. Label presence is joined through M2's **`load_wqp_v2`** once the lead has reviewed it (ruling E9). Values are read only inside M7's sealed look (F2a). |
| Code | Two new files, outside the L-5 record: `sentinel/models/litev2/tf25.py` and `scripts/data/build_lite_tf25.py`. **All 41 files** of `litev2_code_sha256_20261113.json` (`14ebcbb1…`) were re-hashed on 2026-12-07 17:40: 0 changed. |
| GPU | None used. Home GPU 9 (D4). |

## 23.1 Route (rule FIC), with the novelty check

- `docs/novelty_checks/lite_round3_20261207.md` (sha256 in §23.12) found **no published method for Secchi from 4-band
  or RGB sub-metre aerial or drone imagery at water bodies unseen in training**, under any evaluation.
- **Proposed route for the TF25 Secchi cell: First-in-class (§15.1).**
- The route removes no comparator. On it the bar is **every applicable baseline** with a CI excluding 0 (FIC 3).
  That set includes the re-implemented published-style models P2a/P2b and P3a/P3b, the parity GBM, the multi-target
  GBM, TabPFN and X8. It is a superset of the F3(a) "both strongest" pair.
- The route is fixed at the stamp and never changes after a TF25 validation number exists (FIC 2).
- **Turbidity:** the closest prior art is Xie et al. 2024, *Drones* 8:710 [opened]: consumer UAV RGB, validated at
  two other lakes. Its evaluation is not comparable. The cell is descriptive (§23.2), so no route applies. An IFTR
  re-implementation can be added as a **descriptive** comparator if the lead wants it.

## 23.2 Block TF25, as locked (F2), and what A3 decides

**Definition.** It is pinned in the lock and in `tf25.py`, with these parameters:
- **Imagery:** Planetary Computer `naip`, `naip:year` 2024 and 2025: 85,841 and 107,269 items. 13 states have 2024
  items and 30 have 2025 items (`plan_counts.json`).
- **Samples:** WQP keys dated 2024-01-01 to 2026-11-30. Windows: Secchi ±7 d; turbidity (NTU, NTRU, FNU), TSS, SSC
  and chl-a ±1 d.
- **Classes:** river/stream, lake/reservoir, estuary/coastal, canal.
- **Chips:** 256 px at 0.6 m. Native 0.3 m is 2×2 block-averaged; a block with an outside-image sub-pixel becomes 0.
- **Water bodies:** the frozen `lite.data.water_body_groups` (2 km; same name within 40 km; same HUC8 for flowing
  waters; same HydroLAKES lake), run over every Lite site, every P2 lock site and every TF25 site.
- **Eligibility** (label-free; P2 rule): ≥ 50 m² of dark-NIR water within 30 m of the site, and ≤ 1 % of pixels
  outside the image.

**Strata, from frozen roles only:**
- **`test_tf25` (primary):** water bodies holding no national-2b train, val or val_n chip, no evaluation-role chip
  and no P2 site.
- **`dev_tf25`, `known_tf25`, `spent4_tf25`:** descriptive (F2b).
- **Dropped:**
  - Test-N, `test_time_n` and `test_p2` water bodies (F2c);
  - **every water body holding a TF25 site whose M2 orbit-v3 role is test**, lake or not (F2a). That is 779 sites in
    260 water bodies. The roles were checked: no NaN pour point on any in-lake row, and no corrupt block id;
  - primary sites within 2 km of a training site (0).
- **Site exclusions:** the 729 reserved sonde sites; M1 `sonde_split` test sites; M6 Track-N test stations.

**Estimand (A2).** The primary is the **macro-average over units** (water bodies) of the per-unit paired
difference in MdSA. The **natural row-weighted MdSA** is reported beside it with equal prominence, and a label would
need both to have the same sign. Inference is a cluster bootstrap over units, B = 10,000.

**Floors (F2d), pinned.** A cell is confirmatory only if all four hold:
- ≥ 200 chips;
- ≥ 60 units;
- row-weighted effective units ≥ 40;
- **planning MDE at icc 1.0 ≤ the committed effect.**

MDE = 1.65 · h · √(n_eff,ref ÷ units), with these references:
- Secchi: h 3.98 at n_eff 92 (`c1a2d428364e`);
- turbidity: h 28.0 at 29.86 (`ec634f9c94d3`);
- TSS: h 14.9 at 29.39 (`8def7333702d`).

**Counts at lock** (primary stratum; keys-level, before eligibility and before `load_wqp_v2` de-duplication):

| Cell | Chips | Sites | Units | Effective units (row-weighted) | MDE at icc 1.0 | Committed effect | **Decision (A3 / D1)** |
|---|---|---|---|---|---|---|---|
| **Secchi** | 265 | 260 | 199 | 147.8 | **4.465** | 3.5 | **descriptive** |
| Turbidity (NTU) | 96 | 96 | 67 | 46.6 | 30.842 | 8 | descriptive |
| TSS | 80 | 80 | 60 | 43.2 | 17.207 | 8 | descriptive |
| FNU / NTRU / SSC / chl-a | 2 / 6 / 12 / 45 | — | 2 / 4 / 11 / 37 | — | — | — | descriptive (below floors) |

**Consequence, stated plainly.**
- **No cell of TF25 can be labelled.**
- Eligibility and de-duplication can only remove chips and units, so no later count can make a cell confirmatory.
- **M7 therefore has no label route in project Round 3** under the rulings as they stand. This entry proposes no
  change to any ruling to open one.
- My phase-1 estimate was 250–350 Secchi units. It was too high for three reasons:
  - the exact `water_body_groups` merge;
  - the conservative M2 exclusion, which removes 260 water bodies;
  - the Test-N, `test_p2` and spent-geography exclusions.

  The plan's ≈ 1 % P(label) becomes 0 by rule.

The lock's other strata, for the descriptive look:

| Stratum | Secchi chips / units / MDE |
|---|---|
| `known_tf25` | 764 / 317 / 3.54 |
| `dev_tf25` | 264 / 107 / 6.09 |
| `spent4_tf25` | 168 / 92 / 6.57 |

## 23.3 Committed effects (F3f), with the ordering disclosure

| Target | Committed effect (MdSA points) |
|---|---|
| Secchi | 3.5 |
| Turbidity | 8 |
| TSS | 8 |

**Ordering disclosure.** These effects were set by a fixed principle: about 10 % relative to the level of parity
learners, and above the measured noise (Secchi parity-learner spread 2.2; selection-unit swing 1.52, entry 22.3).
That was done **after** the phase-1 planning power estimates existed, and the lead accepted them with this
disclosure. **The binding power table in §23.2 was computed after the effects were fixed.** It was not used to set
them.

## 23.4 Candidate 1 — ANCHOR-CF (F1: GO, about 2.5 GPU-h on GPU 9)

**Arms (counted on TF25; cap 2):**
- **`r3dec_cf`:** the frozen `context_free` checkpoints. They are ANCHOR-Lite with no context in FiLM or the heads,
  KD weight 0, anchor S6 (`anchor_model.pkl`, `63ef5fe5…`), and `BASE_CFG`. No new fit.
- **`r3dec_cf_mt`:** the same network and configuration, with the anchor replaced by **S8** (GBM-parity-MT).
  - It is cross-fitted by a **nested** 5-fold GroupKFold over national-2b water bodies. For each outer fold, S8 is
    refitted on the other folds, including its own out-of-fold first stage, and predicts the held-out fold.
  - The anchor for evaluation rows is the mean of the 5 outer-fold models.
  - S8 reads no teacher value for any evaluation row: its teacher columns are GBM predictions from the 98 parity
    features (`tabular.fit_predict_s8`, verified 2026-12-07).
  - Fit: seeds 0, 1, 2; 40 epochs; batch 32; KD 0; every other value as `context_free`. About 1.3 GPU-h, ≤ 0.5 h
    per job.

**Signature (FIC 4).** The 0.6 m within-chip spatial pattern of the water surface and margin, learned only as a
bounded correction (κ = 0.3 log10 for Secchi, 0.5 for the rest). The image pathway has no location or scene input.

**Why a GBM cannot use it:** a GBM sees only fixed summary statistics.

**Ablations, all frozen and scored in the same look:**
- κ = 0, i.e. the anchors alone, S6 and S8;
- context put back in the residual: slot 7, `litev2_anchor_lite`.

**Attribution control:** S11, the GBM on our CNN's embedding (F3b).

**Carrier and budgets.**
- The carrier is the INT8 seed-0 pipeline (DS-09), checked on the whole pipeline: ≤ 3 M parameters, INT8 ≤ 4 MB,
  ≤ 100 ms per 512² tile.
- The 3-seed ensemble is credited only against X8.

**Value now.** Descriptive only, per §23.2. **Lead's choice:**
- `r3dec_cf` costs inference only (about 0.3 GPU-h in the look);
- `r3dec_cf_mt` costs about 1.3 GPU-h of training and buys a descriptive answer. M7 recommends it only if the lead
  wants the multi-target-anchor question answered.

## 23.5 Candidate 2 — WaterMAE (F1: GO as a descriptive science test, about 4.4 GPU-h on GPU 9)

**Corpus:**
- the existing SSL store `processed/naip_chips/ssl`: about 25 k chips, built with its exclusion manifest;
- the national-2b training chips;
- at most 5 k **new** unlabelled 2024–25 water chips. They are taken at national-2b **training-site** locations from
  NAIP 2024–25 items, keeping only chips that pass all of these:
  - the site is not a TF25 site of any stratum;
  - the 154 m footprint contains no TF25 site;
  - more than 2 km from every TF25 site of any stratum, including the dropped ones, and from every Test-N, `test_p2`
    and M2 test-role site;
  - the label-free eligibility rule of §23.2.

**No pixel of any TF25 stratum is ever used, and no WQP row is read** (imagery only, so F2a's training ban on 2024+
WQP rows is not touched). The new chips go to a new store, ≤ 0.7 GB.

**Objective.** SparK-style masked reconstruction on MobileNetV4-Conv-S. A dense mask token is used if sparse
convolution is unavailable under torch 2.7 / CUDA 11.8; the choice is recorded before pretraining. Mask ratio 0.6;
augmentation geometric plus ±5 % gain only.

**Pretraining and fine-tuning.**
- Pretraining runs as two chunks of at most 1.5 h each.
- The fine-tune is exactly `r3dec_cf` (seeds 0–2).

**Signature.** The multi-cycle unlabelled image archive of water bodies.

**Controls.**
- A GBM on 16 principal components of the self-supervised embedding (parity control).
- ImageNet initialisation (= `r3dec_cf`).
- Only if the gate below passes: self-supervision without the 2024–25 chips (+3 GPU-h; lead's word first).

**Gates.**
- After chunk 1, held-out reconstruction error must be at least 20 % below a per-chip mean-colour predictor.
  Otherwise stop.
- After fine-tuning, the per-seed mean must be lower than `r3dec_cf`'s on at least 2 of 3 targets on national
  validation. Otherwise it is reported and not carried to the look.

**Status.** Descriptive: it carries no label in any case (§23.2).

## 23.6 Candidates 3 (RiverLite on P2X) and 4 (DISTIL-Lite): gates and counts only (F1)

**Candidate 3.**
- A counts-only P2X pool under the P2 rules: stream sites outside every Lite build and the P2 lock; NTU, NTRU, FNU,
  TSS and SSC; NAIP 2010–2025, 2024+ rows only as the test role. Keys and presence only, through `load_wqp_v2`.
- Gate: ≥ 300 test chips in ≥ 100 units with effective units ≥ 40.
- **Under A3 with the committed effect of 8, its MDE (≈ 21–25) is above 8, so it is descriptive by rule even if the
  counts gate passes.**
- No fit is proposed.

**Candidate 4.**
- Teacher gate on validation only: an out-of-fold teacher ensemble (S10 + S6 + `context_free`) must beat the
  no-teacher student by ≥ 2 (Secchi) and ≥ 8 (turbidity).
- It is computed from existing out-of-fold predictions, with no fit.
- No student fit is proposed in Round 3.

## 23.7 Comparators (F3) and re-implementations (D3)

| Item | Ruling and how it is implemented |
|---|---|
| (a) | Per target, "both strongest" (published re-implementation + simple), Holm across targets. **Fixed now from national validation**, among comparators scorable on TF25:<br>**Secchi:** simple S10 TabPFN (34.646, `0675c6c5e811`); published P3b-1e-4 (36.092, `3e3ae4cdd305`).<br>**Turbidity:** simple S8 (84.333, `93e3c739c1d4`); published P3a-3e-4 (87.451, `1ceb961a4c60`, with instability counts).<br>**TSS:** simple S10 (89.528, `5db544bd7f98`); published P3b-1e-4 (78.064, `afbf6a22414f`).<br>On the First-in-class route (§23.1), every applicable baseline also applies. |
| (b) | S11 is an attribution control, not a gate |
| (c) | A location-aware carrier's H1 includes the parity GBM (S6) |
| (d) | P3a/P3b learning rate: a fixed, pre-declared schedule. Both rates {1e-4, 3e-4} × 3 seeds, already trained, scored frozen, every run reported. No new DenseNet run. |
| (e) | P2a/P2b are "re-implemented after the DrivenData Tick Tick Bloom winners / CyFi" (`tabular.py`). P3a/P3b are "re-implemented after Deshmukh et al. 2025, HydroVision" (`nets.DenseNetRegressor`, `litev2_train.py`). Deviations, as listed in `lite_arch_v2_amendment.md` §5: a 154 m chip field instead of CyFi's 2,000 m box; no land cover or AOT; frozen `GBM_PARAMS`; a 4-band stem whose NIR filter is the mean of the RGB filters; β-NLL, Tobit and NTRU heads; 80 epochs. **The independent reviewer checks these before the first fit (D3).** |
| X8 | The matched baseline-only ensemble: the log-space mean of {S10, S8, P3b-1e-4} |
| Refit for TF25 | Only the S6 anchor model was saved. S1–S5 and S7–S10 are **refitted from frozen code on the pinned training rows** (national-2b `train` ∪ `train_p2` after F7; seeds 0–2) before the look. Each refit must **reproduce its registered national-validation MdSA to within 0.01**; otherwise stop and record a deviation. The DenseNets and CNN arms are scored from their pinned checkpoints (§23.12). |

## 23.8 Statistics

- Paired comparisons on identical TF25 chips.
- The A2 estimand: macro-average over units with B = 10,000, plus the natural row-weighted MdSA beside it.
- One-sided p from the correct tail; Holm across targets; the CI must exclude 0.
- Every-seed rule: each FP32 seed better than both fixed comparators.
- The carrier is INT8 seed 0 within budgets.
- N2 minimum n for any descriptive stratum.

**No cell is confirmatory (§23.2), so the TF25 look, if run, is entirely descriptive.** It is still a single
hardened look:
- `FREEZE_lite_tf25.json`;
- a claim row, with a refusal if any `lite_r3dec/tf25_test*` row exists;
- a pid- and host-bound claim;
- one prediction pass, sealed with `SHA256SUMS`;
- labels joined through `load_wqp_v2` after sealing;
- the write-up in `lite_tf25_test_results.md`.

## 23.9 Selection unit (F4)

- The unit is the **per-seed mean** of validation MdSA, reported with its seed range. A tie, defined as falling within
  the larger seed range, goes to the smaller pipeline.
- **The fence comes first, then S:** an arm must beat both fixed comparators of §23.7(a) on the per-seed-mean point
  estimate for at least one target.
- **Per-seed validation rows are registered before any selection.** They are re-scored with the frozen scorer from
  the saved per-seed predictions of existing arms (`pred_national_val_<arm>_seed{0,1,2}.parquet`), by a script
  under `scripts/`. No past round is re-ranked (entry 22.4).

## 23.10 Independent review before the first fit (F6): exact file list

**New for Round 3:**
- `sentinel/models/litev2/tf25.py`
- `scripts/data/build_lite_tf25.py`

**The 34 files of the pinned code record `litev2_code_sha256_20261113.json`:**

| Group | Files |
|---|---|
| Scripts | `scripts/eval/national_lite_score_test.py`; `scripts/train/litev2_comparators.py`; `scripts/train/litev2_steps.py`; `scripts/train/litev2_tabpfn_memtest.py`; `scripts/train/litev2_train.py` |
| Package `sentinel/models/litev2/` | `__init__.py`; `anchor_export.py`; `anchor_store.py`; `checks.py`; `export.py`; `fit.py`; `harness.py`; `labels2b.py`; `launch.py`; `nets.py`; `p2.py`; `p2_index.py`; `rows.py`; `stamp.py`; `tabular.py`; `tests_mask.py`; `wqp_rule.py` |
| Tests | `tests/test_litev2_anchor_export.py`; `tests/test_litev2_anchor_store.py`; `tests/test_litev2_checks.py`; `tests/test_litev2_eval_precision.py`; `tests/test_litev2_export.py`; `tests/test_litev2_harness.py`; `tests/test_litev2_launch.py`; `tests/test_litev2_national_closure.py`; `tests/test_litev2_nets.py`; `tests/test_litev2_round3.py`; `tests/test_litev2_stamp.py`; `tests/test_litev2_tabular.py` |

**Also used by the round** (same record): `scripts/data/litev2_addendum_counts.py`,
`scripts/data/litev2_build_labels2b.py`, `scripts/data/litev2_build_tests_mask.py`,
`scripts/data/litev2_stamp_counts.py`, `scripts/train/national2b_rerun.py`,
`sentinel/models/lite/national_testlook.py`, `tests/test_litev2.py`.

**Shared code called read-only, for context:**
- `sentinel/data/naip.py` (`sites_in_items`, `naip_chip_features`);
- `sentinel/data/sources/stac.py` (`read_naip_chips`, `naip_scene_stats`, `stac_search`);
- `sentinel/data/chips.py`;
- `sentinel/models/lite/data.py` (`water_body_groups`, `hydrolakes_ids`, `cached_chips`);
- `sentinel/models/lite/features.py` (`water_mask`);
- `sentinel/models/lite/evaluate.py` (the scorer);
- `sentinel/models/orbit/split.py` (`assign`, `assign_lakes`; the M2 exclusion);
- `sentinel/data/reserved.py`;
- `sentinel/data/matchups.py` (`site_class` only).

**Re-implementation check (D3):** P2a/P2b in `tabular.py`, and P3a/P3b in `nets.py` and `litev2_train.py`.

**Written after the stamp, reviewed before their first use:**
- the nested S8 cross-fit for `r3dec_cf_mt`;
- the WaterMAE pretraining module;
- the tabular refit-and-reproduce script;
- the per-seed registration script;
- the D2/D3 descriptive-row script;
- the TF25 single-look scripts.

## 23.11 Defects of the 11-24 review (phase 2, step 0)

| Defect | Status |
|---|---|
| D1 | Backlog drafted: `docs/plans/round3/M7_results_backlog.md`. The lead merges it (F8). |
| D2/D3 | The descriptive same-chip rows and the glint rows are registered from the sealed Test-A artefacts by a script after the stamp (F8: never a re-claim). |
| D4 | Re-derive the 8 `lite_val_compare_national_all` stdin rows with a saved script, as superseding rows. Provenance rows for the others. |
| D5 | TF25 never calls `load_wqp`; labels go through `load_wqp_v2` (E9) |
| D6 | Writable pins listed in the plan; the lead chmods (F8) |
| D7 | The stray onnxruntime temp files in the repo root await the lead's OK to delete. The `export.py` temp-dir fix is a code-state change. |
| D9 | §23.10 |
| D11 | **Done:** `docs/plans/round3/M7_cache_deletion_record_20261207.md`. Two caches (3.30 GB) deleted at 17:34:15 EST. |
| D12 | Done: `docs/novelty_checks/lite_round3_20261207.md` |

## 23.12 Pinned files (sha256, computed 2026-12-07 17:39–17:41 EST)

**Governing texts and plan:**

| sha256 | File |
|---|---|
| `945273c0af98eff07d40229eb721eecc8625b53d10d6f5241c2260281ad50b10` | `docs/plans/round3/ROUND3_BRIEF.md` |
| `d27480bd9ca6631da200f2227b362c9f95c590e92a8344e53e9328739e9bd928` | `docs/plans/round3/LEAD_RULINGS_ROUND3_20261207.md` |
| `33054bbac5b0a8604919ef5cdd1bc7c8bdd9d213033452612c81ec650a646545` | `docs/plans/round3/LEAD_RULINGS_ROUND3_20261207_part2.md` |
| `3c35e90039fc33d0be5669ead7a6947d3e804888eb49e1b18d4095acefdca371` | `docs/plans/round3/RESERVATIONS_ROUND3.md` |
| `3b2261fe448a09741b8daebbc3ab92e52ac16120d350f073a117b57b82a06b56` | `docs/plans/sota_campaign.md` |
| `9698bc3333499773f924e2fc56fd206a877e244ba5cf01a06930a1ac2994bc87` | `docs/plans/round3/M7_round3_plan.md` |
| `74a5f160d70dcf0c7ad6025967a1d547d91f2daf244b4bd825e69b9bfda36b85` | `docs/novelty_checks/lite_round3_20261207.md` |

**Prior M7 protocols and entries (unchanged):**

| sha256 | File |
|---|---|
| `24b695fc381e238a414d10a0c7ca24bfb41822da1a6b113e01741081d55a2cb4` | `lite_protocol.md` |
| `4ae319369a5998973e9caacb603ce53b77b07a4a58d16276ea5f9ad2fbf3d4b9` | `lite_national_protocol.md` |
| `2b369018d2fc2a340594790756b3edbef3b1de28a38cf6073eb5908111908a56` | `lite_arch_v2_amendment.md` |
| `bcbd86de12ff116100f216f5c7c3c5de2e8f1de4d7bb567fd2badf5e12d29049` | `lite_arch_v2_label_addendum.md` |
| `23e6fd8705fe4bfc102df74160e46477c8c6b31b3ee38ff504370ed3fc00642c` | `lite_arch_v2_deviations.md` |
| `95d5bdcbd0b2dba757fe79ab6b70be8d06fd38047db62acd91744b41be5d9c29` | `lite_arch_v2_lead_rulings.md` |
| `c95bffe0ee6db98e7fc923d7b2a58a78d5f26be3c1b54896572582c3ba96eb14` | `lite_arch_v2_lead_rulings_02.md` |
| `8570f12f725e353d97d395c4ac7c831a2b1d37677c3cc745a03240967b52659e` | `lite_arch_v2_deviations_20261112.md` |
| `62139ea49c09cfacc1010f4aa947eb907a49bfdcaf8b5b010b3def7663ced5c8` | `lite_arch_v2_reporting_note_20261112.md` |
| `bde9b3e28677399ded8b92904eef25c9846b9920d94790f5fe8d2c342ef94722` | `lite_arch_v2_decision_rule_20261112.md` |
| `309d2ffa0a74434eb1fe568dc0ac9795d238de88139e0c1d78219dc328b2929e` | `lite_arch_v2_anchor_weight_20261112.md` |
| `9a0f7f40383381700b5b1403da6b697430cfa34ed2aff70d20439a50b30462ca` | `lite_arch_v2_round_record_20261113.md` (entry 20) |
| `30eb9cfa05bcf9cb61e80b804ddb87ab38f3eb4ff40f216f535d30099a0fa379` | `lite_round3_prereg_20261113.md` (entry 21) |
| `6d49dc96f6d7cfa24bde6d7eee2ad77ac35cbebce6bd848dc084fdc716177853` | `lite_round3_entry21_lead_rulings.md` |
| `67a5689b5bcdf5c5a8646d19c2cf34afa9bcbfec53a1be9f2862a605d36acb5a` | `lite_round3_record_20261114.md` (entry 22) |
| `db0af4ab32eefa1f90f40004576601850f8c44e15e85291846791e500336c2d2` | `lite_round3_entry22_lead_rulings.md` |
| `a066b57a95e1f9a5a142ba73c30134f5b35d9810b3c2d75f861edc04a68dd7cd` | `FREEZE_lite.json` (spent 4-state look) |

All of these are in `docs/preregistration/`.

**Splits, locks, exclusions and data:**

| sha256 | File |
|---|---|
| `03f0114a8683aa8fcc0d2b49901dc580c376ec3fdcdd2a8f41d1ee2242395663` | `docs/preregistration/lite_split_national2b.json` |
| `f3d4c63ebe503ac1774959bfcf943b45bc140883fe5b30933ee03f0cacca52be` | `docs/preregistration/lite_p2_lock.json` |
| `94e7c04cd4b631d1f69809ec1d087718613939285cf2e945e7b57f3aa601beb1` | `docs/preregistration/lite_tf25_lock.json` |
| `aed1ff47a03b82a4aa1ed8fab0dddbaf812e2203a3a98eadd847a652cec1345f` | `processed/naip_matchups/lite_tf25/pairs_locked.parquet` |
| `d8ed71faee73749a42cf495abaee5336a402142badea2e8c11e9fbac3873187d` | `processed/naip_matchups/lite_tf25/catalogue_light.parquet` |
| `2969c729dc96dc9f796deb2c8a108f9e5e8d400ec987d9662a24c400917227e4` | `processed/lite_labels/labels_national2b.parquet` |
| `6200a77cbdb0bb7963e6373a962374a764a6577bd7b945a42530a2b2e4e8b720` | `docs/preregistration/sonde_newsites_list.json` |
| `fd4bb14fe7304d05310e286e9aced22675fd6d07aa4dcac6415ed039a1e06a80` | `docs/preregistration/sonde_split.json` |
| `d4ee6dd2937b3f5397b80310835c502a02f818a130a391e081a81bf6267f697d` | `docs/preregistration/hydromet_track_n_stations.json` |

**Code:**

| sha256 | File |
|---|---|
| `14ebcbb10dd6ede45fc63a243f5f3d55449758cfc9ae399f9478318b7db92f8b` | `sentinel_runs/lite/counts_arch_v2/litev2_code_sha256_20261113.json` (41 files verified unchanged) |
| `994b253a0857b1a67b876b2f33e0503b657645950f79934f755402cbc207c3bd` | `sentinel/models/litev2/tf25.py` |
| `c0516d59437c4a721c4c75b588c952a03f5190dec4024a1fbbf2b0079090334b` | `scripts/data/build_lite_tf25.py` |

**Frozen artefacts (paths under `sentinel_runs/lite/`):**

| Artefact | sha256 |
|---|---|
| `litev2_anchors/anchor_model.pkl` (S6) | `63ef5fe56107fad85cfdb6285934e388c2d3a95d1d396c4f57a581b5aca52921` |
| `litev2_context_free/model_seed0.pt` | `2b487c93c61d26450047be9101201f767d1d53118868abff05626716c6a86486` |
| `litev2_context_free/model_seed1.pt` | `9219b3af8526146db4b5e51c7965a9869233aee4494fdfb603a9e804700fd8b0` |
| `litev2_context_free/model_seed2.pt` | `a34b53ba1e6e0ad6feb2f239adcc1ae580e9eb4faaa797368b416bbb99709c65` |
| `litev2_anchor_lite/model_seed0.pt` | `9ccaf6a498bf52c5847cac2745d8fc5229e623aabf247ae17976bd56f9a6c1f7` |
| `litev2_anchor_lite/model_seed1.pt` | `0d4037f33c7b82c6288d55be4a4c1dcbdcc0f1df2155909d8e1dff966847a22e` |
| `litev2_anchor_lite/model_seed2.pt` | `81caf78069ec0d31d255bd0cc43494945ddc1ca371066c07b5eeeed34a7c118b` |
| `litev2_P3a_densenet_lr1e-4/model_seed0.pt` | `b3264426009a79c41516403b1d951c8b8a6de9d074bd488e85beba871721f139` |
| `litev2_P3a_densenet_lr1e-4/model_seed1.pt` | `5e5fdc9b4242d3734e8e91d0a1e08153ae0102ea0d17d68df92e2cbac198794b` |
| `litev2_P3a_densenet_lr1e-4/model_seed2.pt` | `d2ee4a6c433a45442c9d1aa8a0ea4033bf6146f2ccda80402341ddb5c2131729` |
| `litev2_P3a_densenet_lr3e-4/model_seed0.pt` | `8099a8dbb6dd6a0fae6b7786b44c8e3180b078b12a16941c18cc3cfcdeb74bc1` |
| `litev2_P3a_densenet_lr3e-4/model_seed1.pt` | `7011ba8a2429edbac3da0b57cb720e34b9118dc076184b500d7d9f2cb6da659c` |
| `litev2_P3a_densenet_lr3e-4/model_seed2.pt` | `062c18cb0c7b2e7ffcae58af6773eb488cdefc9254b46addc522207bb5c8ac5f` |
| `litev2_P3b_densenet_parity_lr1e-4/model_seed0.pt` | `693b3873be8c0457fe36056ee1622b4791ec10442be845d49b55722f2c71d169` |
| `litev2_P3b_densenet_parity_lr1e-4/model_seed1.pt` | `08184b379ea17f68ce4c94dca1a489e06bb6ef10230eddd5009b1d3571571626` |
| `litev2_P3b_densenet_parity_lr1e-4/model_seed2.pt` | `a3c3c8c6f80031428883986d696edcff8c0b421b5286b0e65a1f253059ccbb60` |
| `litev2_P3b_densenet_parity_lr3e-4/model_seed0.pt` | `9b058df7257179b2a250d9f06daaedaf939257b63cb956e4b6e98c266c7695ce` |
| `litev2_P3b_densenet_parity_lr3e-4/model_seed1.pt` | `963435ab7f0fd1b72a0c6ba25ceb213047b650b85708ed0e672e58c4d66d1726` |
| `litev2_P3b_densenet_parity_lr3e-4/model_seed2.pt` | `64ac880f9afed896641610ec6ab2bfae1f711dc5dd904a95cb623717c185a9b0` |

The warm-start and S11-embedding checkpoints of the config-3 re-run are pinned by registry row `db88878cfd44`.

## 23.13 Compute, kill rules, and what this entry does not do

**Compute.**
- GPU 9 only, plus borrowed idle cards for ≤ 2 h jobs.
- Ceiling for this entry: 2.5 (candidate 1) + 4.4 (candidate 2) = **6.9 GPU-h**, with +3 only on a lead OK.
- CPU ≤ 6 threads per job, ≤ 4 concurrent jobs.
- New disk ≤ 1.3 GB (TF25 chips, plus WaterMAE chips ≤ 0.7).

**Kill rules.** These are the rules of §23.4–§23.6. In addition, any lock, hash, parity or reproduction failure stops
the chain, and the failure is recorded in a new deviations file.

**What this entry does not do:**
- It authorises no fit until the stamp, and no look until a FREEZE record and the lead's authorisation exist.
- It changes no ruling, threshold, metric or comparator list of entries 1–22.
- It claims no label. By §23.2, none is reachable in project Round 3.
