# SENTINEL-Orbit (M2): round-3 amendment

**Status:** DRAFT. Awaiting the lead's stamp (sha256 + `orbit/prereg_snapshot` row). **No validation number on a new
arm is computed before the stamp.**

**Drafted:** 2026-12-07 by the M2 engineer, under these sources:
- lead rulings round 3, part 1 (§A) and part 2 (§C, FIC, D, E);
- `docs/plans/round3/RESERVATIONS_ROUND3.md`;
- the phase-1 plan `docs/plans/round3/M2_round3_plan.md`.

Where this file and a stamped file differ, the stamped file wins unless this file names the change and the lead stamps
it.

**What this file is.** An amendment to `docs/preregistration/orbit_arch_v2_amendment.md` (arch-v2) and its rulings.
It edits no stamped file. It governs:
- the round-3 arms (A0, A1, SatWQ-Atlas);
- their comparator sets;
- the data version `dev_v6a`;
- the new block Test-L and its lock;
- the round-3 additions to the Test-S rules;
- committed effects, estimands, ablations and routes.

**Companion files**, fixed with this stamp:
- `docs/preregistration/orbit_round3_route.md` (routes, FIC);
- `docs/novelty_checks/orbit_round3_20261207.md` (dated novelty check);
- the Test-L lock, `orbit_testL_ids_20261207.txt` and `orbit_testL_lock_20261207.json` (§6).

---

## 0. State of knowledge when this was written (disclosure)

Already existed when this file was written:
- dev_v5 validation numbers of v1 and of its dev_v5 comparators (registry `orbit_val_dev_v5`). The best are in plan §1.2.
- The comparator campaign on dev_v5m: 1,528 members fitted, **no member selected and no comparator validation number
  computed** (R-19 kept `select` shut).
- Keys-only counts:
  - Test-S cells (`orbit_split_report_dev_v5.json`);
  - AquaCorr role / sensor / region counts (plan Appendix A, scripts 5 and 7);
  - the Test-L lock (§6.1).
- **Planning MDEs for Test-S and Test-L.** I computed them in the phase-1 plan by scaling registered S2 test SEs by
  block counts, before the Test-L committed effects of §7 were written. This ordering is disclosed as part 2 F3(f)
  requires.

Did not exist:
- any validation or test number of A0, A1 or Atlas;
- any number on any AquaCorr Landsat row;
- any label value of a Test-L or Test-S row.

No `FREEZE_orbit.json` exists, and no M2 look has been claimed.

## 1. Stamped files this amendment builds on (unchanged)

| File | sha256 |
|---|---|
| `docs/preregistration/orbit_protocol.md` (v0.4) | `70225c353a4db429750571f713cb6caefd5fe6a386cf44b12992deb72346c556` |
| `docs/preregistration/orbit_split_v3.json` | `ffe288f2fafecada964fc8125dcd35ddd9b332d3a04f782d0298e01f097a5e32` |
| `docs/preregistration/orbit_arch_v2_amendment.md` | `5001373da42652926c6ea4a84028ac46628aa0e6d8b6e99380244417aeb8df8a` |
| `docs/preregistration/orbit_arch_v2_lead_rulings.md` (R-1..R-25) | `0a554541e465cc5dd5e778049a8a2d74d7bff1fa8bc14d0e90d88f6457b81761` |
| `docs/preregistration/orbit_arch_v2_lead_clarification_01.md` | `34f85b83fe8580d91996d207b33d5b55da462bbb5282cc0cd2534449b79761a3` |
| `docs/preregistration/orbit_arch_v2_lead_rulings_02.md` | `61a3e4cbcba83495237274316be860bed72f32c34c7460656562b86e2a4ae097` |
| `docs/preregistration/orbit_arch_v2_gate_lead_rulings.md` | `05c76481f715e670e768f6cd8e34f3817b62792200d308b02d0ce6c1120cc8e6` |
| `docs/preregistration/orbit_arch_v2_lead_rulings_03.md` | `f0390901c6200e1ad1aadd7b78a16358b29610341a0e8859645f2e3ea2177040` |
| `docs/preregistration/orbit_comparator_family_list_20261112.md` | `36c0162970252911e262fea4c1e79e4ae04f49be95adf4905b344b6f91f6171c` |
| `docs/preregistration/orbit_comparator_stop_rule_20261113.md` (+ addendum 01 `39bd6a2c…f3ec480`) | `416d0b42b48089541d43f0a281d292beabd2c94e2c70bfbb3bf2efecbddf94a7` |
| `docs/plans/round3/LEAD_RULINGS_ROUND3_20261207.md` (part 1) | `d27480bd9ca6631da200f2227b362c9f95c590e92a8344e53e9328739e9bd928` |
| `docs/plans/round3/LEAD_RULINGS_ROUND3_20261207_part2.md` | `33054bbac5b0a8604919ef5cdd1bc7c8bdd9d213033452612c81ec650a646545` |
| `docs/plans/round3/RESERVATIONS_ROUND3.md` | `3c35e90039fc33d0be5669ead7a6947d3e804888eb49e1b18d4095acefdca371` |

**What this file does not change:**
- the headline look `M2/test`, v1, v1's comparators (E3: v1 keeps its stamped families) and Track U;
- the Test-S definition, its estimands and families (H1-S, H2-S, Track N, small lakes);
- R-6 to R-25, the seed-unit rule (§3.2, R-17), the §3.6 selection rule and the §3.7 kill criterion.

## 2. Arms (E8)

### 2.1 A0 — GO, as stamped (arch-v2 §3.3)

- Cap: 1 configuration; 3 seed units × 3 inits.
- **Base block (R-19, R-20, R-02).** Values to fill in `configs/orbit_v2/*.yaml` **only after** the regenerated v1
  candidate has passed its independent re-review:
  - `config_file` = `configs/orbit/satwq.yaml` (sha256 `3d1bda14db0b89e7a634870db1146638a98dc3fa87df00e7fbe281d2107e23bd`);
  - `fit_scheme` = `base`;
  - `selection_registry_row` = `cd8afa764afb`;
  - `candidate_sha256` = the regenerated candidate (§11);
  - `set` = the overrides of the selected `satwq_v5_noaug_ssl3`, taken from its run record:
    - `ssl.enabled=true`, `ssl.mask_frac=0.3`, `ssl.max_pixels=2000000`;
    - `pretrain.enabled=false` (no GLORIA pretraining);
    - `pretrain.aug.p_rgbn=0`, `pretrain.aug.p_band_drop=0`;
    - `finetune.aug.p_rgbn=0`, `finetune.aug.p_band_drop=0`.
- The arms inherit that recipe's SSL-initialised encoder (§3.1).

### 2.2 A1 c1, c2, c3 — GO, as stamped (arch-v2 §3.4)

Same base block as A0. Context rule R-7, kill criterion §3.7 / R-18a. A1 carries Track N (§2.7).

### 2.3 SatWQ-Atlas — GO (new; cap 1 selectable configuration + 4 non-selectable ablations)

Every constant below is fixed now; none is tuned.

1. **Band token** = MLP(asinh(ρ / 0.01)) + Linear(sinusoidal(λ)) + E_proc, the v1 token plus one learned processor
   embedding.
   - λ is the band's **SRF centroid**:
     - S2A / S2B: from the pinned `gloria/srf_info.parquet`;
     - L5 TM, L7 ETM+, L8 / L9 OLI: from the USGS relative spectral response tables. The source files are opened and
       their sha256 recorded before the first fit (§11).
   - ρ = π·Rrs for ACOLITE, and the Sen2Cor L2A reflectance as in v1.
2. **Acquisition encoder:** the v1 spectral Transformer (3 layers, d 64, 4 heads), initialised from the v1 recipe of
   §2.1 and shared by every view and sensor.
   - **View S (Sen2Cor):** the S2 pixel set of v1, up to 64 water pixels.
   - **View A (ACOLITE):** the AquaCorr window statistics as one pseudo-pixel. The per-band `*_median` values are the
     tokens; `*_cv` and `*_std` are side inputs through a 2-layer MLP added to each token; `window_valid_pixels` is a
     side input.
   - **View dropout** p = 0.3 for each view, never both.
3. **Lake history H(w, t):**
   - **Members:** the other AquaCorr acquisitions of the same frozen-rule water body w with the same split role:
     QC-passed, any of L5 / L7 / L8 / L9 / S2A / S2B, dated ≤ 2023-12-31, |Δt| ≥ 3 days, excluding every acquisition
     whose (date, MGRS tile containing the site) is a Test-S scene key (§4.4).
   - **Selection:** at most 32 members. The 16 nearest in |Δt| are taken first (ties: earlier date, then lower
     `matchup_id`). Up to 16 more are added in ascending order of sha256(water body | date | 20261207), which is
     deterministic.
   - **Tokens:** view A of the member + MLP(cos SZA, cos VZA, cos RAA, sensor one-hot, Δt in years, DOY sin / cos).
   - **Aggregation:** 2 SAB blocks (4 heads), then PMA with 1 seed → ℓ.
   - **Whole-set dropout** p = 0.3. An empty set uses a learned token. **No count feature.**
   - **Only spectra and geometry are read, never a label.** Test lakes' H is read only inside the open claim.
4. **Fusion:** LayerNorm → MLP([target, ℓ, target − W ℓ, geometry, DOY sin / cos]) → h (d = 64). **Coordinate-free:**
   no latitude or longitude anywhere.
5. **Heads:** a K = 5 Gaussian mixture per target in standardised log10 (fit-cell mean / SD), for chl-a, Secchi, TSS
   and turbidity-NTU. Masked NLL, all weights 1.
6. **Training:**
   - learning rate, batch, epochs, patience, dropout and the early-stopping rule (inner cell, chl-a and Secchi) are
     those of the frozen v1 recipe;
   - seed units of 3 inits + EMA 0.999 (§3.2 / R-17), with network seed = 100 × unit + init;
   - fp16 AMP; one process per network, ≤ 2 h, checkpointed.
7. **Data:** `dev_v6a` (§3). Early stopping uses the inner cell of v1 (dev_v5 inner rows), with both views where
   available.

**Selection and kill.**
- Atlas enters the stamped §3.6 v2 selection. Its tie position is last: A0, c3, c2, c1, SceneRef, Atlas.
- It is carried only if its 3-unit ensemble is **≥ 2 MdSA points better than the frozen v1 on both validation chl-a
  and validation Secchi** (`valxval_lake`, common rows), the §3.7 / R-18a rule.

### 2.4 Killed, unfunded, gated

| Arm | Status |
|---|---|
| A2, A3, A4 | **KILLED** (E8). No number is produced |
| Archive-SSL | Not funded this round |
| SceneRef | **Gated**. It may train only if both hold: (i) a keys-only count shows ≥ 50% of the Test-S primary-cell rows have ≥ 3 same-role, other-water-body references in their scene; (ii) Atlas's (A-d) ablation shows ≥ 0.5 MdSA points on validation. Cap 1 + 1 ablation. Any validation number of SceneRef also needs a dated addendum (architecture constants) stamped before the `M2/test` claim (R-22); without it, SceneRef cannot enter `M2S/test` |

**Configuration counting.** `configs_tried.jsonl` grows by 1 (A0) + 3 (A1) + 5 (Atlas: 1 selectable + 4 ablations),
plus 2 if SceneRef runs. The count is reported next to every claim.

## 3. Comparators (E3, E7, A4, A5)

1. **v1, A0, A1** face the stamped `dev_v5m` families of arch-v2 §3.5 and §2.5:
   - MDN_B family (10 inits);
   - GBM families (3-seed bags; a 9-seed bag for the selected member);
   - location kNN;
   - the MDN_B + GBM average (R-10);
   - for TP / TN / DOC, also the season + location GBM and the trophic-chain OLS.

   They are selected on validation by the stamped rules.
2. **Atlas** faces the families of item 1 **plus** its parity members, all fitted on `dev_v6a` with the same rows:
   - MDN_B on **ACOLITE** Rrs: per sensor (S2, L8 / 9, L5 / 7) and pooled common bands;
   - MDN_B + history summaries;
   - GBM pooled across sensors (sensor one-hot; bands missing as NaN);
   - GBM + view A columns;
   - GBM + history summaries: per harmonised band, the median, IQR, p10 and p90 of H's member spectra; no count.

   The val-selected member of each family is the comparator. The R-10 average is formed from the val-selected MDN_B
   and GBM members of the **expanded** families.
3. **Which set applies at `M2S/test` (E3).**
   - v1's hypotheses are tested against the stamped families.
   - If v2 = Atlas, v2's hypotheses are tested against the expanded set.
   - Every arm is also reported against the other set, descriptively.
4. **Parity (A4)** is mechanical:
   - same rows, same inputs, same target construction, same row caps (none);
   - every comparator sees the identical fit, inner and selection rows as the arm it faces;
   - per-fold diffs of row counts and inputs are logged.
5. **Matched ensemble control (A5 / X8):** the R-10 MDN_B + GBM average, on every labelled cell.
6. **Published methods (A5 / D3):**
   - MDN_B is the published method, retrained after Pahlevan 2020 / 2022 and Smith 2021 from the opened STREAM-RS / MDN
     code.
   - For Test-L and DOC, also the RF after Hanly, Webster, Soranno 2025 (Landsat band medians + ratios, their
     published recipe). For Test-L Secchi, also the RF after Rubin 2021.
   - Each runs from the authors' code if that code runs on our inputs. Otherwise it is a faithful re-implementation
     with its deviations listed and an independent review before the first fit (D3), and it is named
     "re-implemented after <paper>".

## 4. Data version `dev_v6a` (E6)

### 4.1 Definition

`dev_v6a` = the `dev_v5m` rows (unchanged, build `d7bab2a30ee1`) **plus**:
1. **View-A join:** each `dev_v5m` S2 row gets the AquaCorr S2 window statistics of the same site and date, or of a
   row within 100 m on the same date (nearest; ties to the lower `matchup_id`), if one exists. Keys decide the join;
   only spectra columns are read.
2. **AquaCorr training rows:** the AquaCorr matchups (`processed/aquacorr_global/aquacorr_matchups.parquet`, on disk,
   CC BY 4.0) that meet all of these:
   - `passed_qc`; US CONUS; not buffer-excluded;
   - **train-role** water bodies;
   - fit time block (dated ≤ 2021-12-31);
   - sensors L5 / L7 / L8 / L9 / S2A / S2B.

   Validation-role rows dated ≤ 2023 are added for the selection and inner analogues only.
3. **The history index H** (§2.3 item 3), keys only.

No imagery is downloaded. The derived size cap is **5 GB**, and `df -h` is checked before the build (60 GB floor).

### 4.2 Exclusions (keys only, before any value is read)

- every protected row: test role in any year, and every role dated ≥ 2024-01-01 (also RESERVATIONS F2);
- **every AquaCorr S2 row of a test-role lake dated ≤ 2023-12-31** (E4) and every Test-L row (§6);
- AquaCorr rows within 100 m and on the same date as a `dev_v5m` row: the `dev_v5m` row and its label are kept;
- GLORIA-sourced rows (the pretraining corpus);
- rows within 100 m of the 729 reserved M1 sonde sites;
- every row and history member whose (date, MGRS tile containing the site) is a Test-S scene key (§4.4).

### 4.3 Labels, fixed before any value is read

- **`dev_v5m` rows:** stamped labels, unchanged (WQP side table `8ed6a309…`).
- **AquaCorr rows whose (site_id, date) is a WQP site-date** (AquaMatch / STORET-derived): the label comes from
  **`load_wqp_v2`** (E9; `sentinel/data/wqp_v2.py`), with this rule:
  - harmonised, QC-passed tables only;
  - same-day duplicate stations merged;
  - surface rule of `matchups.wqp_surface_samples`: depth ≤ 1 m or unknown, never flagged bottom, Secchi exempt;
  - median per site, date and characteristic.

  The row is dropped if v2 yields no surface result for that target.
- **Other AquaCorr rows** (AquaSat_v1, ChemLotUS): AquaCorr's `<target>_value`, kept only if all hold:
  - `<target>_n_same_day` > 0;
  - the per-target outlier bit of `*_srcflag` is 0;
  - the unit is chl-a µg/L, Secchi m, TSS mg/L or turbidity NTU-class;
  - the value is inside protocol §2.1's range.

  FNU and NTU are never mixed.
- **Kill rule K4:** a target whose train-role AquaCorr rows fail the unit / range audit (counts only) for > 2% of
  rows is dropped from Atlas's training before any fit.

### 4.4 R-6 (Test-S scene-disjointness)

Atlas, its comparators and its history read AquaCorr acquisitions in fitting. So every acquisition whose
(date, MGRS tile containing the site) equals the scene key of a Test-S row is excluded from `dev_v6a`, keys only.

R-6's reference set is therefore unchanged by round 3, and the §1.6 primary-cell decision is the same with or without
Atlas. The excluded count is registered before the first fit.

### 4.5 Build gate

`dev_v6a` is built once (the L-01 / G-07 pattern):
1. a keys-only pass prints and registers every count above;
2. the value-reading build runs only after a lead gate row that pins the builder's sha256;
3. a test asserts that no protected or Test-L row id, and no Test-S scene key, is in any `dev_v6a` artefact.

## 5. Test-S (stamped arch-v2 §1, R-6, R-9a–c, R-15–R-18b, R-22): round-3 additions

1. **Arms:** v1 (frozen headline) and v2, where v2 is selected by §3.6 from A0, A1 c1–c3 (if §3.7 passed), Atlas (if
   its §2.3 kill rule passed) and SceneRef (if gated in). Holm stays over 2 arms.
2. **Comparator sets:** §3.3.
3. **H2-S Secchi** is a label-eligible scoped endpoint (E5).
4. **Cross-role pseudo-replicates.**
   - This is a **leakage guard, decided from keys only**.
   - Before the Test-S freeze, count the Test-S rows that have a fit-cell or inner-cell row within 100 m on the same
     date.
   - Those rows leave the Test-S primary and sensitivity cells, and their count is registered before any score.
   - Background: the development count found 11 such cross-role pairs among dev rows (plan §3.3c); they could carry
     the same sample's label across roles.
5. **E4 exclusion:** every AquaCorr S2 row of a test-role lake dated ≤ 2023 is excluded from every training set.
6. **Binding outputs before the Test-S freeze**, all from counts and keys:
   - the `dev_v5m` split report with per-target Test-S counts;
   - the §1.6 scene-disjoint outcome;
   - the small-lake status;
   - the Track N MDE status (R-16);
   - the counts of item 4.

## 6. Test-L (new block; E4; A2, A3; route SOTA)

### 6.1 Lock (frozen before any fit)

**Definition:** AquaCorr-Global Landsat (L5 / L7 / L8 / L9) matchup rows that are all of the following:
- `passed_qc`; US CONUS; in-lake; not buffer-excluded;
- at **test-role** water bodies of orbit split v3;
- dated ≤ 2023-12-31.

**Exclusions** (keys only):
1. **S2 same day:** any AquaCorr S2 row of the same site and date, or a WQP S2 matchup site-date within 100 m (no
   label is counted in two tracks);
2. **NLA 2022:** 2022 rows within 100 m of an NLA 2022 site, or a NARS / NLA site id (the M5-X X-L block);
3. **GLORIA:** GLORIA-sourced rows;
4. **reserved M1 sonde sites:** rows within 100 m of a reserved M1 sonde site.

Lock files:
- the id list `docs/preregistration/orbit_testL_ids_20261207.txt` (sorted AquaCorr `matchup_id`), sha256
  `d0d6713cf8b9e9c0f3b0a5746e1166a732b0d1efde97158ad0cda39dbdc6409f`, 37,124 ids;
- the record `docs/preregistration/orbit_testL_lock_20261207.json`, sha256 `3942896056a86069c60071b2820fc367d228061f617c34d581e859d7c0e77487`;
- the script `scripts/data/orbitv3_testL_lock.py`;
- registry row `a30682101bb1`.

Locked counts (keys only):

| Target | Rows | Water bodies | Role blocks |
|---|---|---|---|
| any | 37,124 | 1,630 | 277 |
| chl-a | 12,409 | 1,270 | 245 |
| Secchi | 28,873 | 1,402 | 229 |
| TSS | 1,925 | 388 | 135 |
| turbidity | 337 | 73 | 50 |

Exclusions removed 2,159 candidate rows; one row can meet several rules:
- same site and date as an AquaCorr S2 row: 1,915;
- a WQP S2 matchup site-date within 100 m: 1,489;
- NLA 2022: 2;
- GLORIA: 27;
- within 100 m of a reserved M1 sonde site: 121.

**Label values are read only inside the sealed `M2L/test` look.**

### 6.2 Labels

The labels follow the rule of §4.3:
- `load_wqp_v2` surface labels where the row is a WQP site-date (E9: new tracks use v2);
- otherwise AquaCorr values with the outlier, unit and range rules.

A row that ends without a label for a target is counted, never imputed.

### 6.3 Endpoints and family

- **Family:** chl-a and Secchi. Holm over 2, with the divisor fixed at 2 whatever §6.5 declares descriptive.
- Each endpoint is an intersection–union test against every claim comparator of §3.2 (Landsat members) and the R-10
  average.
- The per-seed-unit rule (R-17) applies.
- **Descriptive:** TSS, turbidity, sensor strata (L5 / 7 vs L8 / 9), the source stratum (WQP site-date vs other),
  and frozen v1 applied zero-shot to Landsat through its wavelength tokens.
- Arm: Atlas only.

### 6.4 Estimand (A2)

**Primary: unit-balanced**, A2 form (1):
- a seeded draw of **at most k = 10 rows per role block** (the independent unit of split v3);
- seed **20261207**;
- drawn from the locked ids.

The justification is from counts only. The locked block averages about 51 chl-a rows and 126 Secchi rows per role
block (§6.1), with a long tail of intensively monitored lakes, so a few heavily sampled blocks would dominate the
row-weighted MdSA. The draw script records the per-block row distribution, keys only.

The draw is executed and frozen with its sha256 **before any fit**, keys only. The **natural** row-weighted MdSA on all
locked rows is reported beside it with equal prominence. A label needs both improvements to have the same sign.

**Inference:** paired role-block cluster bootstrap, B = 10,000.

### 6.5 Committed effects (A3, per cell) and planning MDE

| Cell | Committed effect | Justification (field / measured spreads) | Planning MDE80 at icc 1.0, α 0.025 | Status at planning |
|---|---|---|---|---|
| Test-L chl-a | **5.0 MdSA points** | Published out-of-sample gaps between the best and second-best methods are 4–10 points (Pahlevan 2022, leave-one-source-out [V]); our S2 validation gap of v1 over MDN_B is 3.9–4.4; 10% relative of about 50% MdSA | ≈ 5.38 (245 locked blocks) | **descriptive expected** (MDE > effect) |
| Test-L Secchi | **3.5 MdSA points** | The project's accepted Secchi effect (part 2 F3(f), M7); about 10% relative of a 30–35% MdSA level; S2 validation gaps of 5.3–5.6 | ≈ 3.61 (229 locked blocks) | **descriptive expected** (MDE > effect) |

**Planning MDE method.**
- MDE80 = (z₀.₉₈₇₅ + 0.8416) × SD_block / √B.
- SD_block is the per-block SD of the paired MdSA difference implied by the registered S2 test SE (`2129219010a0`,
  `4ffc45a98dfa`) at icc 1.0.

**Binding status.**
- It is computed **once**, before the Test-L freeze, by the same formula with SD_block taken from Atlas's validation
  predictions on the Landsat validation cell (val-role × Landsat × ≤ 2023), the largest over the claim comparators.
- A cell is confirmatory only if its binding MDE80 ≤ its committed effect. Otherwise it is descriptive (A3, D1).
- Holm stays at 2.

**Disclosure (F3(f)).** The S2-scaled planning MDEs existed (phase-1 plan) before these effects were written. The
effects follow a fixed 10%-relative principle, with the published-gap and Secchi precedents above, and were not tuned
to the MDE: both cells come out above their effects at planning.

### 6.6 Look

`M2L/test` gets:
- its own freeze candidate, lead FREEZE and independent review;
- every rule-7 guard, with a full import-closure hash (as E2);
- content pins of the AquaCorr table, the Test-L lock files, `wqp_discrete` and the v2 loader.

It runs **after `M2S/test` is sealed**, and no Test-S per-row or per-lake result informs any Test-L decision (the R-22
analogue). It runs only if Atlas passes K2: every seed unit beats every claim comparator on the Landsat validation cell,
on the endpoint's point estimate.

## 7. Committed effects (A3) for every round-3 cell

A3 governs new round-3 tracks only (D1). Its committed effects are the Test-L cells of §6.5.

Atlas and A0 / A1 on Test-S are new arms on a stamped track, which keeps its stamped criteria:
- R-15 / R-16 / R-18 MDE gates;
- H2-S descriptive at MDE80 > 15;
- Track N §2.6.

## 8. Ablations (non-selectable; 1 seed unit = 3 inits each; reported descriptively, never selectable)

| Ablation | Switches off | Falsifies its claim when |
|---|---|---|
| (A-a) S2 rows only | the cross-sensor data | Atlas − (A-a) ≤ (GBM pooled − GBM S2-only), as a descriptive interaction |
| (A-b) per-(sensor, band) one-hot band embedding in place of λ | wavelength-continuous sharing across sensors | (A-b) within 1 point of Atlas |
| (A-c) history off (empty-set token always) | the lake-history signature | Atlas − (A-c) < 1 point, **or** GBM + history summaries matches Atlas |
| (A-d) view A off at inference | the second atmospheric-correction (AC) view | Atlas − (A-d) < 0.5 point |
| A1 c3 (stamped) | A1's context set | c1 / c2 within 1 point of c3 |

A falsified claim removes its novelty wording from every report. It does not change any selection rule.

## 9. Routes (FIC)

Routes are fixed per labelled cell in `docs/preregistration/orbit_round3_route.md`, with the novelty check
`docs/novelty_checks/orbit_round3_20261207.md`:
- Test-S chl-a, Secchi and TSS, and Test-L: **SOTA**;
- Track N TP and TN: **first-in-class**;
- Track N DOC: **SOTA**;
- the headline, Track U and events: as stamped.

## 10. Compute

- GPU 3 is home; idle GPUs may be borrowed through the lock helper with `--min-free-mb` for jobs ≤ 2 h.
- One process per network, ≤ 2 h, checkpointed, inside `TrainingRun`.
- CPU ≤ 6 threads per job, ≤ 4 concurrent M2 CPU jobs.
- Planned: A0 ≈ 3, A1 ≈ 16, Atlas ≈ 25–30 GPU-h; ≈ 65–95 CPU-h.
- Every registry row comes from a script file.

## 11. Pinned files

Their sha256 at drafting. The stamp row re-hashes them.

| File | sha256 |
|---|---|
| `docs/preregistration/orbit_freeze_candidate.json` (v1, regenerated under E1 / E2) | `23d9d5c4199b9bd171f81c4d79575e34cad1793724001bf39f2af54acd82b373` (scoring code `8d253294989f72848729de9e8604abb23c0dfffa7ab74a9e084be41c28ca9cf9`) |
| `docs/preregistration/orbit_round3_route.md` | `ae534f6b76d178ca16f56430f471b8b2aa0b1cf8be0629336fe73f13ffafd148` |
| `docs/novelty_checks/orbit_round3_20261207.md` | `8f143d656d500a3015ecddc0855893d92004bc6efe76f3c1f977ae74312c692a` |
| `docs/preregistration/orbit_testL_ids_20261207.txt` | `d0d6713cf8b9e9c0f3b0a5746e1166a732b0d1efde97158ad0cda39dbdc6409f` |
| `docs/preregistration/orbit_testL_lock_20261207.json` | `3942896056a86069c60071b2820fc367d228061f617c34d581e859d7c0e77487` |
| `scripts/data/orbitv3_testL_lock.py` | `e6bc74dfa125c0997ed873a64f3457725718f5f78bed66dd4c55849e7d24f71a` |
| `sentinel/data/wqp_v2.py` (E9; awaiting the lead's review) | `a1a665e8cd51daa044cdcb4f984c307fb3e77bb1d2b87e8792531c3a3cf9544c` |
| `tests/test_wqp_v2.py` | `840f65a14bbc2cfab58ddfa4399326ff779facd7a374a6a8c898d95e208fd4a6` |
| `configs/orbit/satwq.yaml` | `3d1bda14db0b89e7a634870db1146638a98dc3fa87df00e7fbe281d2107e23bd` |
| `configs/orbit_v2/a0.yaml` | `859b2bc9b978d16e50dad8ac233e638fefaa8a008133aaec693f1c815b49d06c` |
| `configs/orbit_v2/a1_c1.yaml` | `17b1d45b1daf924ce62db15a965251c367808866a77f8a244e6dce739ef9c996` |
| `configs/orbit_v2/a1_c2.yaml` | `ac362ff3afff7c982dae053a97b0e63b244e13a3fbc4ac4e1d72004377464b47` |
| `configs/orbit_v2/a1_c3.yaml` | `4895488988382152b4b76c355eaef5e7b3b1a5e775fdb54aa2d526e70bb0cb2e` |
| `docs/preregistration/orbit_split_report_dev_v5.json` | `4e2de12288f28d4638426a7893d9bc0e5efc96fe1c9cc75a7ea62a29b35ac753` |
| `docs/preregistration/orbit_testS_keycounts_20261110.json` | `d01d20ed3cea44d72f3d05aa796408b839d96221e17f5037440a230fe9cc16f9` |
| `docs/preregistration/orbit_track_u.json` | `953948b7f0251057728adfc4d9a75065e1d0324c9ec3536eb6dae99ae957b2cf` |
| `docs/plans/round3/M2_round3_plan.md` | `d5bebaa3f532389a95535438c5347b32052d88e492b2abbf021046d4ce89576e` |
| `processed/aquacorr_global/aquacorr_matchups.parquet` (data) | recorded in the Test-L lock record (`inputs_sha256`) |
| `processed/orbit_wqp_surface/surface_samples.parquet` (data) | `8ed6a309cca10abdd02ffd8a1690be09ec39c9580731ba5fdf8c97a2f5853a31` |
| `dev_v5m` cache `table.parquet` / `pixels.npz` / `features.npz` | `12d687ef…8512` / `c63ef961…b4f3` / `880c31ea…69b4` (build `d7bab2a30ee1`) |

Still to be opened and hashed before the first Atlas fit:
- the USGS RSR tables for L5 / L7 / L8 / L9 (§2.3);
- the Hanly 2025 and Rubin 2021 code (§3.6).

## 12. Points for the lead to confirm or change at the stamp

1. **Test-L family.**
   - Default: {chl-a, Secchi}, Holm 2, with A3 applied per cell at α 0.025. Both cells are descriptive at planning.
   - The alternative was considered after the planning MDE existed and is disclosed as such: Secchi only, with chl-a
     descriptive by design because Landsat has no red-edge band; α 0.05 gives planning MDE ≈ 3.28 ≤ 3.5.
   - I recommend the default.
2. The Test-S cross-role pseudo-replicate exclusion (§5 item 4): a pre-look change to Test-S's cells, made from keys
   only.
3. The `dev_v6a` build-gate pattern (§4.5) and the R-6 scene-key exclusion (§4.4).
4. The D3 re-implementations: RF after Hanly 2025 (Test-L, DOC) and RF after Rubin 2021 (Test-L Secchi).
5. SceneRef's gate (§2.4). Without a dated addendum stamped before the `M2/test` claim, it cannot enter `M2S/test`.
