# SENTINEL-Biota (registry `bioassess`): round-3 code-pin entry addendum_01 (pre-review)

**Status.**
- This is the code-pin entry of rulings part 3, P3-1. It replaces the pre-fit gate B5 for development only.
- It is registered from `scripts/eval/bioassess_r3_register_codepin.py`, with `extra.pre_review = true`, as experiment
  `bioassess_f/round3_codepin`, metric `codepin_entry`. It is **not stamped**.
- The independent review runs in parallel. Nothing becomes final before the review passes and the lead stamps this
  entry: no final selection, no seeds-for-the-look, no FREEZE, no test look.
- **Stamp ruling B2 stands:** no candidate validation number before the TabPFN-2.5 / 3.5 comparators can run.

**Governed by:**
- the round-3 amendment, rev 2 (`40338044…`);
- the route file and the novelty check;
- stamp rulings B1–B8 (stamp row `d4b69570d340`);
- rulings part 3.

Where this entry differs from any of them, they govern. §3 lists every place where the code had to fill a gap in
their text.

## 1. What this entry pins (amendment §8, step 1)

| Item | Code | Tests |
|---|---|---|
| Round-3 stamp guard; code-pin guard; pre-review row fields | `ftrack.assert_round3_stamped`, `ftrack.assert_codepin`, `ftrack.codepin_path`, `ftrack.pre_review_extra` | `test_round3_guard_…`, `test_codepin_guard_…` |
| Configuration cap and Holm family: cap 9; #1, #2, #3, #4′, #6, #7, #8, #9, #10; #4 `ma_full_coh` and #5 `pfn_hybrid` dropped; m = 3 × 6 × 2 × 2 = 72 | `ftrack.CONFIGS`, `CANDIDATES_SINGLE`, `CANDIDATES_ENS`, `SWITCHES`, `DROPPED_CONFIGS`, `HOLM_FAMILY` | `test_fold_table_holds_each_department_once` (constants), `test_round3_configurations_…`, test-look constants |
| #4′ `ma_full_noattn`. Each self-attention block is replaced by a pre-LN residual per-token MLP (GELU, hidden width 4d). Pooling is the abundance-weighted mean ⊕ the masked unweighted mean (no PMA). Tokens and fusion are unchanged. **Parameter count: 0.948 × #2 in total, 0.905 excluding the embedding tables (within ±15 %)** | `bioset_ma.build_ma` (`TokenMLP`, `SetEncoder`) | `test_attention_off_encoder_…` |
| #9 `ma_full_st`. Heads and loss on the six F-A primary ±30-day columns only; the fit refuses any other column list | `bioset_ma.select_columns`, check in `fit_ma_chunk` | `test_multi_target_off_…` |
| #10 `ma_zs_inv` = #7 with the invertebrate set only | `bioset_ma.RECIPES` | `test_round3_configurations_…`, F-Z coordinate test |
| `ma_full_coh` removed from the recipes. The coherence code stays, reachable only as an explicit override (two unit tests use it). `pfn_hybrid.py` is pinned only as its state | `bioset_ma.RECIPES` | toy-fit tests |
| `lgbm_full_tuned`. 24 settings, inner grouped 3-fold CV, early stopping, refit | `fdev.lgbm_settings`, `fdev.lgbm_tuned_fit_predict`, `ML_SPECS["lgbm_full_tuned__*"]` | settings equal to the K-GBM check's; runs and records its choice |
| `lgbm_full_tuned_2a` (FIC.3). Input fixed to both assemblages; trains on the rows of #7 | `ML_SPECS["lgbm_full_tuned_2a__*"]`, `ALL_ROW_2A` | B1 / no-cap test |
| B1. `b2_lgbm_zs` replaces `b2_tabpfn_zs` as the member of #8. The old spec is kept only so the stored predictions stay readable | `fdev.MEMBERS_B2`, `ENS_ZS` | B1 / no-cap test |
| A4. RF on every row, with per-tree `max_samples = min(n, 60,000)`. Every other cap is removed; TabPFN keeps its 6,000-row context | `fdev.rf_fit_predict`, `fdev.fit_predict` | RF equals the yaml RF exactly below 60,000 rows; static check that only TabPFN subsamples |
| Matched controls `fxr_*` / `fzr_*`: noset and swap, by rule from stored predictions | `fdev.rule_controls` | `test_round3_rule_controls_…` |
| Parity log (amendment §3.2). Each fit records its row count, column blocks, row rule, label and row cap. The runner checks the count against an independent rule count and **stops on any difference** | `fdev.fit_predict` (`info["parity"]`), `fdev.expected_fit_rows`, `bioassess_f_ukdev.stage_refs` | B1 / no-cap test |
| UK runner, round 3. `refs` / `table` run only under this entry (`--codepin-sha`). Output goes to `pred_r3/`. `ma` and `--candidates` are closed (B2). The table adds `fzr_noset` / `fzr_swap`. Every row is marked pre-review | `scripts/eval/bioassess_f_ukdev.py` | static source tests |
| **M5-F decision core** | `scripts/eval/bioassess_f_final.py` | `tests/test_bioassess_f_final.py`, 19 tests |
| Worker loop and registrar | `scripts/eval/bioassess_r3_ukdev_loop.sh`, `scripts/eval/bioassess_r3_register_codepin.py` | — |
| Comparator-table line of 2026-12-08T03:57Z (§9 of `bioassess_f_comparators.md`; append-only) | — | — |

**What the decision core covers:**
- the one-sided sign rule;
- Holm over the realised confirmatory family;
- rows 1–5, with "Below" checked first against every listed comparator (rulings §2.2);
- per-seed Δ for seeds 0–2;
- the region-unit condition (≥ 6 units);
- both matched controls for C-ens;
- the F-Z transfer condition;
- the signature sentence;
- the target-level rule;
- the realised Holm-worst MDE with M(m), where M(72) = 4.233.

The review W8 requirement is carried by a test and by a runtime check:
- the test `test_a_cell_with_nonpositive_delta_is_never_rejected_nor_labelled_above`: 300 random families in which
  every non-sign condition favours a positive label;
- an `assert` inside `label_cell` that stops any positive label with Δ ≤ 0.

`main()` refuses to run. The look orchestration comes in a later entry.

**Test result:** see §6. These files run in the `sentinel2` environment: `tests/test_bioassess_f.py`,
`test_bioassess_f_testlook.py`, `test_bioassess_f_ukdev.py` and `test_bioassess_f_final.py`. Test changes that are
not new tests:
- the four constants that moved with round 3 (cap 8→9, m 36→72, in two files);
- the two `ma_full_coh` toy fits, which now use the explicit override;
- the F-Z coordinate test, which now covers #10;
- the closure test, which now expects `bioassess_f_final.py` and checks the refusal with a missing entry by
  monkeypatching;
- the static locked-store test, which now allows `unlocked_dir(` (the extractor's output, used by the step-C
  station list);
- the two live-state assertions "G2 / G4 not logged yet". They went stale when the lead logged G2 on 2026-11-14
  (review of 2026-11-24, failing test 1), so they are removed.

## 2. What runs under this entry

**UK development design only, seed 0, CPU, non-TabPFN comparators.** No French label is read (G4 is pending).

1. **Reproduction set.** The November models refit under the pinned code into `pred_r3/`:
   - `pool_mean`, `month_clim`, `nearest_station`;
   - `wapls2`, `knn_mat`;
   - the four index models;
   - `rf_geography`, `rf__nocoords`, `gbm__nocoords`, `b2_rf_zs`.

   On this design the old 60,000-row cap never bound. The largest labelled pool was 49,603 rows for the B2 members
   and 42,617 for the invertebrate comparators (stored unit files). These refits should therefore equal the stored
   November predictions. Any difference is reported, model by model.
2. **New comparators:**
   - `b2_lgbm_zs`;
   - `lgbm_full_tuned__community`, `__coords`, `__nocoords`;
   - `lgbm_full_tuned_2a__coords`, `__nocoords`.
3. **If CPU allows:** `rf__community`, `rf__coords`, `gbm__community`, `gbm__coords`.
4. **`table`:** comparators and `fzr_*` only. Every registry row carries `extra.pre_review = true`, the sha256 of this
   entry and `not_final_until`.

**Not under this entry:**
- any BioSet-MA fit or score (B2);
- TabPFN of any version (P3-1 allows non-TabPFN comparators only; the 2.5 / 3.5 weights are pending);
- MEMLM, which belongs to the French design;
- anything French (G4).

**Compute:**
- three CPU workers of 6 threads, plus the step-C pull, makes 4 concurrent M5 CPU jobs (A8);
- every process runs ≤ 115 min.
- **GPUs 6 and 7 have no M5 work this entry allows** (P3-2 report): every listed job is CPU, B2 blocks the
  BioSet-MA family, and the TabPFN-2.5 / 3.5 weights are not yet provided. Other workstreams may borrow both GPUs.

## 3. Disclosures for the reviewer: where the code fills a gap in the stamped text

| # | Code | Why |
|---|---|---|
| D1 | `lgbm_full_tuned` refits with **max(50, round(1.1 × mean best iteration))** trees; the amendment writes round(1.1 × …) | The floor is the K-GBM check's, which the amendment names as the same specification. It binds only below a mean best iteration of 46 |
| D2 | Inner CV groups on the UK design = `region` (EA `agency_area`, the fold unit of this design). `fit_predict(inner_groups=…)` takes the column; the French runner will pass its fold group | The amendment says "grouped by fold group" |
| D3 | `lgbm_full_tuned_2a` includes the **count descriptors** of both assemblages, plus the source / protocol one-hots and the diatom offset | "`lgbm_full_tuned` with the input set fixed to the two-assemblage block". The stamped [community] block of item-6 learners includes the descriptors. This can only strengthen the comparator |
| D4 | `lgbm_full_tuned_2a` and the B2 members train on **every labelled row** (the rows of #7, diatom-only rows included). The invertebrate-input comparators train on the rows with an invertebrate list | The stamped design rule (comparator table §9, 2026-11-10T23:51Z, (2)). The parity record names the rule for each fit |
| D5 | A TabPFN model is **never the swap partner** of `fxr_swap` / `fzr_swap` | B1 took TabPFN out of the credited ensembles **and** their controls. A TabPFN swap partner would put it back |
| D6 | #4′ pooling: the masked unweighted mean of the token states replaces PMA(1) | Amendment §2: "abundance-weighted mean ⊕ unweighted mean". The model is DeepSets, with no attention anywhere in the encoder (tested) |
| D7 | #4′ MLP hidden width 4d | Chosen so the parameter count lands within ±15 % of #2 (0.948) |
| D8 | `assert_codepin` accepts a pre-review row **or** a lead-written row | After the stamp, the same guard runs under the lead's row |
| D9 | The `ma` stage refuses at its first line; the code below it is unchanged | So that the review diff shows the closure only |
| D10 | The test-look scoring closure now contains `bioassess_f_final.py` | A freeze candidate's scoring-code hash will include it |
| D11 | The pinned set is the static import closure of the entry points. It includes modules other workstreams own and that this code imports (`chemtox/tabpfn_model.py`, `hydromet/physics.py`, `orbit/split.py`) | If one changes, the guard stops the next pass until a new entry pins it. A stop is reported, never bypassed |

## 4. Not pinned yet (addendum_02, before French development or the freeze)

- **The French development runner**, after G4:
  - F-A / F-T / F-Z French design;
  - the pool-prevalence and auxiliary out-of-fold variants;
  - the `ens_f` member rule, restricted to #2 / #3;
  - `fxr_*` on French development.
- **The MEMLMc wrapper** around the authors' code (GloVe variant), and its cost probe (B8 cost gate).
- **The TabPFN-2.5 / 3.5 comparator runner** in the separate `tabpfn_r3` environment, with its VRAM test, after the
  lead provides the weights.
- **The look orchestration** of `bioassess_f_final.py`.
- **The G4 materials:** the split file, the codes tabulation and `power_f_v1.json`.

## 5. Environment

`sentinel2`: Python 3.11.17, numpy 2.2.6, pandas 2.3.3, scikit-learn 1.9.1, LightGBM 4.7.0, torch 2.7.1+cu118,
scipy 1.17.1, statsmodels 0.15.0 (reference for the Holm test).

## 6. Pinned files

`$RUNS` = `/home/bcheng/STOCKHOLM/sentinel_runs`. The sha256 of this file is the entry's id
(`extra.codepin_sha256`). The registrar refuses unless this table equals its own list of files and their current
hashes.

**Test result** (2026-12-08, `sentinel2`): the four test files above, **107 passed, 0 failed**. A synthetic smoke run of the round-3 `refs` / `table` stages (toy data, scratch directory, no registry write) also passed: parity counts equal the rule for all 21 UK models; the refusals of `ma`, `--candidates`, TabPFN, MEMLM and ensembles fire.

| File | sha256 |
|---|---|
| `scripts/eval/bioassess_f_final.py` | `da44f4ea9a3cc4ed136d411f1dce7939fd7f702ed584c217f25e6fcd0195ccca` |
| `scripts/eval/bioassess_f_ukdev.py` | `857c4531594f8782aaa7cb0320904e67675d44bd860af12208605a2086231eab` |
| `scripts/eval/bioassess_r3_register_codepin.py` | `4e4d7aad396e98dfd54bcc944ee88e0a20500064f64fbcff2817288170fa5f9c` |
| `sentinel/__init__.py` | `c56348c43d5fc13068b63471b47901b374fbff7db2ae6c4051f9ae65555d7071` |
| `sentinel/core/__init__.py` | `f22e86820ef1289b477789d882178801a63d8e336e74ac17bfaa27a0ef4ed8c0` |
| `sentinel/core/paths.py` | `9bbe6f726dfdd9d3879331de3b976c5780bb0bb27814fb48fd9171b8a6de20f3` |
| `sentinel/core/registry.py` | `8e1f1733a546b30189335403e3acfc61c9637301195c94f06dd17582a73605f7` |
| `sentinel/core/runlog.py` | `e31ef200946e35b5919691f1352c811eefdf35ad0a4232ec94280f69af087720` |
| `sentinel/core/seed.py` | `b4dc8bd4e26e39755e364df6927e61f3b1ac412a8d1eb7a9da279c38aa1a75f7` |
| `sentinel/eval/__init__.py` | `f22e86820ef1289b477789d882178801a63d8e336e74ac17bfaa27a0ef4ed8c0` |
| `sentinel/eval/bootstrap.py` | `024404c6f2def9efbef19fa42715acf9b5209efd114e11755c43929eb6948e68` |
| `sentinel/eval/events.py` | `4279d2427d777405ce1cb140cab995567a8086fee5fd4776950e4de1065954ae` |
| `sentinel/eval/metrics.py` | `02882bad06cedbec6dbac9c6f4b2c49920a0eb6d64bab8a0bddf4ba6fd1dd89d` |
| `sentinel/eval/splits.py` | `e94122c909a2ae9afa8b04c9165d50fed95d94f830e72cc7cd65b1208f7dbb95` |
| `sentinel/models/__init__.py` | `f22e86820ef1289b477789d882178801a63d8e336e74ac17bfaa27a0ef4ed8c0` |
| `sentinel/models/bioassess/__init__.py` | `1e4cb0ebf1c09ed203811b85e4e1f763fe51444377ca0f824ff1e767d5dc9bae` |
| `sentinel/models/bioassess/baselines.py` | `07611b77e723e6d679f11319490628b0b735ead7f72750655e5cc42ffd52b38a` |
| `sentinel/models/bioassess/bioset.py` | `909c8ca3851093464bb7d1c6e494e6684ff8ca7037ed7e5682f8a7eb577154d1` |
| `sentinel/models/bioassess/bioset_ma.py` | `d43559d55bb47d3992700f634aa90fbbf4d61b2d49a6cca4c332058093edd780` |
| `sentinel/models/bioassess/cv.py` | `4acd3010291554b1766f3c2cba78ac978b493ef70efa6b923d42752e3f595ee9` |
| `sentinel/models/bioassess/data.py` | `a09d9e9daeccaa1508555d9943e0613c76f404103f84c1028930c0b79d122853` |
| `sentinel/models/bioassess/evaluate.py` | `a2071dfa1bf37a2b428404d54db0728f512febe57f79eff0cf90a21a36df96d8` |
| `sentinel/models/bioassess/fdata.py` | `c2ee447740373c663a3a4ac00054cf6714a4162c00bc7a7e9a7eb741f50a22bb` |
| `sentinel/models/bioassess/fdev.py` | `5d7cc6c3a6983b947ea1ee91f87d6845b97d35fd23520631914f52b6c0391261` |
| `sentinel/models/bioassess/features.py` | `73840717838093739ff39fa23bb7df5650768cc25b3d817c097065c023e404dc` |
| `sentinel/models/bioassess/fevents.py` | `04473be0f1db60433882a1b4fa59ec25aef19c7ce2bfab091e47ec4a65f1c4bd` |
| `sentinel/models/bioassess/ftestlook.py` | `871f4a7473ac75427714d8cf6aa3e8ab506ab6ca97a5af35f38a98a1dcce1633` |
| `sentinel/models/bioassess/ftrack.py` | `f6351e67b8a79a419687e6a8ef714b0fb686d67f7c37e5a46112f0b421e74744` |
| `sentinel/models/bioassess/pfn_hybrid.py` | `ffeefb14d0ef74a1fcb17f68698154a40560f9c6238b2e2acaa7c8bcc1b80de2` |
| `sentinel/models/bioassess/splits.py` | `01348a865a87f2065dead08b639a314432b7eb7ec2b4c78ff14f9f8a8833da5a` |
| `sentinel/models/bioassess/uk.py` | `b88ef9dc60626c77a222bcc35f58c3fe5c5c3da73b7e3587c333f5ecda2f0029` |
| `sentinel/models/bioassess/xdata.py` | `b25a5079ebd0bd5e12d5d25b44d7f26a7e2d1043e6b195fb38045396c184f821` |
| `sentinel/models/bioassess/xdev.py` | `85fd05f9d670b3483b0f669ed07da6ca756ff740215d969243f456d11a0abe89` |
| `sentinel/models/bioassess/xtestlook.py` | `929e8ff0bdbf8570fbad2a40b2fa765aba2686d34679c318c50c455ca61e2d47` |
| `sentinel/models/bioassess/xtrack.py` | `9492791fcca75dd1937d96fbb72850edd92a50bd4eb6bf816a9ed4a0d910996e` |
| `sentinel/models/chemtox/__init__.py` | `1a8ee0efbce68705f18440f25632d287f753044c4dd1d1e542c4d812bfb7c888` |
| `sentinel/models/chemtox/tabpfn_model.py` | `d91bfdbf44087a95ac03f5efc7d47e11426ea5a0bc0e9b2a16d5e602cdea657f` |
| `sentinel/models/hydromet/__init__.py` | `382946932fc8af7d9bef62bf91276b03e01f5629d6958d86b9a28cc24c0915cd` |
| `sentinel/models/hydromet/physics.py` | `6eab5a085fa7a9bedbf0b596df9398c80153ce9d8eac4cd2d9cbc741b4892333` |
| `sentinel/models/orbit/__init__.py` | `94dece41f71b0853817f5c8ba9ea90efc458f60fc829591eb3171c700f61173a` |
| `sentinel/models/orbit/split.py` | `0f2604b1ef45a124b3702a3f394d7394a3e9757bf28c5a32a9fdc9f3386cfc6c` |
| `scripts/eval/bioassess_r3_ukdev_loop.sh` | `b214b56106f164a90b54288ccd0488765a9ce8018883a5f69c5ab88f2df695ec` |
| `scripts/eval/bioassess_r3_parity_kgbm.py` | `3db53e61593def95a674ea89570f2aff4dcba582e4e9d2f84379b62a3de242f0` |
| `configs/bioassess/baselines.yaml` | `bfc4e86b99f045540cdaf5c5af18cac6db3fb3cd1288a3534df3559f8059011a` |
| `configs/bioassess/bioset.yaml` | `e7ceb31d0755d0a1e9a357279833da445cb4b96d9d712a403412c9f000730806` |
| `scripts/data/bioassess_f_pull_chem.py` | `a78a28f697acec9a74ee1193674ffafa27eacab94d754d4c0103e73c28791a94` |
| `scripts/data/bioassess_f_pull_chem_loop.sh` | `60edef59bd15e15f00e329205633a69e32817355a1a4a1612f080d21a606cf2d` |
| `scripts/eval/bioassess_f_g3.py` | `fb41e23d6e2b40cb21585c87c825abb0fa4cd7653f36728febf024098ebdcadc` |
| `tests/test_bioassess_f.py` | `b3c14240eb2995e40b0288559384bd281e3c5647d2c5fef05da9938d3c2cc4ae` |
| `tests/test_bioassess_f_testlook.py` | `b1f9a0f38891d5f529014ce61f03ab73bd7e7df7093fb0177ba210d1007479f3` |
| `tests/test_bioassess_f_ukdev.py` | `34a11411309682cff7b7f30be5b55d5188dce46c99e85170feecdf419dc8bf2f` |
| `tests/test_bioassess_f_final.py` | `a83febfa6f6a7206168fa0ed15da8bc721314752c056ce102db357fc699e081f` |
| `docs/preregistration/bioassess_f_protocol.md` | `480c765fb3f783b2d441f6aaeec6e6d263d42b9ccf15b2515fe23f9ef1ef099e` |
| `docs/preregistration/bioassess_f_lead_rulings.md` | `8d96e3c04ccf4c7beb0e22beff5c6733a50a079140219a9420431bbeecefb3bf` |
| `docs/preregistration/bioassess_f_comparators.md` | `e40135345cb246a4d96a7323d21bb9d65bfe6ea707b6a58713e71fb0282a6831` |
| `docs/preregistration/bioassess_round3_amendment.md` | `40338044b6451edcf766761ef12cc4ffad014a51f79b29ccecf2ec9b247498b8` |
| `docs/preregistration/bioassess_round3_route.md` | `2d6c19e3c248c14b762286a79f9efb14a69ea3bb077e90a0f4b2da9f1ae50559` |
| `docs/novelty_checks/bioassess_round3_20261207.md` | `be554ffd00639d2039a539455ba50e0e0da396bde0cc00776c7177753f6b1fa7` |
| `docs/preregistration/bioassess_round3_lead_rulings.md` | `661fcfb29210f9b7eb7d78d1d6e1693fd6279f7c831f00c3a259da90bd95b429` |
| `docs/plans/round3/LEAD_RULINGS_ROUND3_20261207_part3.md` | `bccfe345c9a5aaa219f574fc5b5e2ab9c0b5f05c06b8191361b56aea25a1ac68` |
| `$RUNS/bioassess/f_track/ukdev/design.pkl` | `eb2cf3d78471825aed15ffdb0a1339261000ac509a783013f2dd40d13188ea27` |
| `$RUNS/bioassess/f_track/ukdev/folds.json` | `69a18764f685525b19e2b96c17c97dafad1723731c20d606a8dea3d2810bd54c` |
