# SENTINEL-Biota (registry `bioassess`): round-3 code-pin entry addendum_11 (pre-review)

**Status.** A code-pin entry under rulings part 3, P3-1, registered with `extra.pre_review = true` from
`scripts/eval/bioassess_r3_register_codepin_11.py`. It is **not stamped**. It is addendum_10 (row `34980758fc4d`) plus
the French comparator families that addendum_10 listed as not yet implemented, except MEMLM / MEMLMc on the French
design, the auxiliary out-of-fold variant and the ML input variants (next entry). The settings each item fixes are
recorded in the comparator-table line of 2026-12-08T08:51Z.

**State when written.** No candidate validation number exists. G3 has not run. No French label value has been read.
No fit of any family below has run.

## Changes

| # | Change | Code | Tests |
|---|---|---|---|
| 1 | **Delivered-index regressions (F-A / F-T)**: `idx_delivered_ols`, `_ols_geo`, `_rf`, `_rf_geo`. The design carries the delivered indices of each French row (`fdesign.delivered_indices`): I2M2 7613 and its component metrics 8054–8058 (delivered as index results, so protocol §8 item 5 includes them), IBGN 1000, 5910, 6951; IBD 5856 and IPS 1022 of the attached diatom operation. France-only pool, a declared method limit: the parity check takes the French labelled invertebrate rows (`n_fr_inv_rows_of_7`, required). Refused on F-Z | `fdev.py`, `fdesign.py` | `test_delivered_indices_attach_by_operation_and_support`, `test_delivered_index_models_train_on_french_rows_only_with_the_parity_rule`, `test_france_only_models_are_refused_on_f_z` |
| 2 | **Multi-output RF** (Kocev et al. 2013; comparator table §4): `mo_rf_fit_predict`. A leaf's value for a target is the mean of the observed z-scored labels in the leaf, else the tree's own value; trees draw min(n, 60,000) rows. One fit per unit on every target column with ≥ 50 labelled rows | `fdev.py`; runner `_mo_rf_unit` | `test_mo_rf_leaf_values_are_the_observed_label_means` (exact match with an independent row-by-row computation), `test_mo_rf_reference_runs_once_per_unit_with_parity` |
| 3 | **bio.infer 1.3.6 on the French design**: the M5-X R script (`taxonomy`, `fold`), unchanged, in the `rbioinfer` environment. One taxonomy per design. The ITIS coverage of French and UK names is reported. CPU time includes the R child process | runner `bioinfer_taxonomy`, `_bioinfer_unit` | `test_bioinfer_runs_through_r_and_stores_predictions` (real R run on a toy with real names) |
| 4 | **WA-PLS2 / kNN-MAT assemblage variants**: `wapls2_dia`, `wapls2_2a`, `knn_mat_dia`, `knn_mat_2a`. Rows with an attached diatom sample; without one, the invertebrate variant's prediction. Parity: `n_inv_dia_rows_of_7`, required | `fdev.py` | `test_assemblage_variants_use_diatom_rows_and_fall_back_to_the_invertebrate_variant` |
| 5 | **Item-7 baseline ensembles and the strongest one per target**, formed in `table` from stored predictions (`bens_*`); the per-target variant choice of WA-PLS2, kNN-MAT and the region-offset model (`chosen_variants_<track>.json`) | runner `baseline_ensembles`, `stage_table` | `test_table_forms_item7_ensembles_and_region_offset_runs` |
| 6 | **Region descriptors and the region-offset model** (`fregion.py`; runner stage `region-offset`). The mirror-rule context; PCA-20 (n − 1 below 21 pseudo-regions); out-of-fold residuals over 5 folds grouped by pseudo-region (seed 0, members refitted); ridge with α = 10 and with α by leave-one-pseudo-region-out CV (tie: the larger α) | `fregion.py`, runner | `test_region_descriptors_follow_the_rules`, `test_region_offset_ridge_and_alpha_choice`, `test_table_forms_item7_…` |
| 7 | **F-A / F-T development decisions** (runner stage `decide`, after both candidate tables): G7 per track; G6 on F-A (⌈4n/6⌉ targets, single comparators only); C-single per track (#2 or #3, tie 0.002 → #2); the `ens_f` member (#2 or #3, mean of both tracks); `ens_f`, `fxr_noset`, `fxr_swap`; the switch rules K-DIA, K-ATT, K-MT | runner `decisions`, `stage_decide` | `test_decisions_g6_g7_c_single_member_and_switches` |
| 8 | **The F-Z candidate table** adds #8 `ens_zs` and its matched controls `fzr_noset` / `fzr_swap` on French development rows (the swap partner is chosen among the single comparators) | runner `stage_table` | — |
| 9 | **G5 list.** `REQUIRED_REFS` gains the assemblage variants, `region_offset_cv` and the named multi-output RFs; it still holds TabPFN v2 (deferred) | runner | `test_table_gates_g4_g5_and_cost` |
| 10 | **CPU queue** `bioassess_r3_cpu_queue_11.sh` replaces `_10`. It first waits until the earlier queue's running step ends: a probe unit, the inputs, or one of its loops. Then it runs the same order, with the new F-Z families: the assemblage variants and multi-output RF in `fz1`, then bio.infer (`fzb`). A timing run already logged for a configuration is not repeated | launcher; runner `stage_ma` | `bash -n` |
| 11 | `build_dev` adds the delivered-index columns to an inputs design built before this entry | `fdesign.py` | — |

## Not yet implemented (next entry)

- MEMLM / MEMLMc from the authors' code on the French design: confirmatory cells, both D-4 forms on the measurement
  cell, after the lead's cost decision.
- The auxiliary out-of-fold variant.
- The ML input variants: diatom block, pool prevalence, region descriptors, France-only pool, and UK + NRSA for F-Z.
  Their selection protocol is asked of the lead.
- TabPFN v2: deferred by the lead.

## Tests and pinned files

**Tests** (2026-12-08, `nice -n 15`, 4 threads; one run of the twelve M5-F test files on the staging copy of this entry,
before it was copied in): **180 passed**. That includes `test_bioassess_f_fdev_a11.py` (11 tests, new; the bio.infer test
runs real R) and `test_bioassess_f_fdev_runner.py` (11; one refusal case changed because bio.infer is now implemented).
The targeted files were run again in the repository after the copy.

| File | sha256 |
|---|---|
| `scripts/data/bioassess_f_extract_inputs.py` | `ba82d806f9c8cda4b971c14cf4614ade314e7d52ff2d0d32ee4c880c53563376` |
| `scripts/eval/bioassess_f_fdev.py` | `67c9dd9d85ad42ecab7f4d6510c744cc24fb2b1eae739337b3ae70e60ed01627` |
| `scripts/eval/bioassess_f_final.py` | `48c588b0c4512ddd0c4bac96917517cd33c3aab860e4bb253c9313c836abc953` |
| `scripts/eval/bioassess_f_g4.py` | `fc742a71a203bfc4d163c754f7d7a70981e42ebbccc8c04d32e8d26d7e32ec54` |
| `scripts/eval/bioassess_f_taxa_bprime.py` | `77e0d6f3d37075e3f6cdc7cdf75c7138cdcda4cda0bc0f47b3030c87b1babc06` |
| `scripts/eval/bioassess_f_taxa_match.py` | `59d9d9898022ca853b94ce2c3f5f5f8c7dee29271246e7916dc476f583c5f279` |
| `scripts/eval/bioassess_f_ukdev.py` | `5409ff930b995e32ffb6c9c083da13e9c9d7b7fc656ad7d848b22abb9e5899d7` |
| `scripts/eval/bioassess_r3_ledger.py` | `cad5ba998197b5fbbe6e74d62c93a5f1f8442005a57039d1bf3b8837b0b714f6` |
| `scripts/eval/bioassess_r3_memlmc_probe.py` | `e6c7fd011b47cb2b2eea7e704034238d2e1f80d2e4c95100fc8b268630eb2570` |
| `scripts/eval/bioassess_r3_register_codepin.py` | `a6ea3ea6c6d92b6ee63357fda062f8ca5ced9b2c143e8ad42251ddcfb549f596` |
| `scripts/eval/bioassess_r3_register_codepin_02.py` | `1df73afaff7b99b1cb97eea4594e5a21c89ee94cabba00200a87b0e004c00def` |
| `scripts/eval/bioassess_r3_register_codepin_03.py` | `df816d0f2f1cd8985f7b71e267704b6b9972337df10ef5132b42df612933923d` |
| `scripts/eval/bioassess_r3_register_codepin_04.py` | `51e40a0bf5365ff4121368452e1bbb7df2dc7a95625771b22174711d7802943c` |
| `scripts/eval/bioassess_r3_register_codepin_05.py` | `dd47a7e8c3555560f4b571486c93208aee559001ed9c17d01cb3799edc77bdfb` |
| `scripts/eval/bioassess_r3_register_codepin_06.py` | `ada1e0f436dd1e0168eed4b42e55f450010f484aeba22e636d82570ac7ebb668` |
| `scripts/eval/bioassess_r3_register_codepin_07.py` | `5e3a0fd486498f177948dd60526404d26aa81e5e076d40d727c9869463b7efd6` |
| `scripts/eval/bioassess_r3_register_codepin_08.py` | `c55ea5529a73eaf83c4085489b7a0ac1fb54892c12321f3bfb56f4a119b2f862` |
| `scripts/eval/bioassess_r3_register_codepin_09.py` | `94eef1827494f138b22c49f846abb5d1c9e6581af5ab0e65847adc711c2e0d90` |
| `scripts/eval/bioassess_r3_register_codepin_10.py` | `7bbe88d8c7de7f1f5231cb15e55e928e8de6e70d6e62af1c2dd9ec417cfbff0a` |
| `scripts/eval/bioassess_r3_register_codepin_11.py` | `d9994e79d174b9d0e0605ca894db668442aa681df3054f0d3c0087448a60e5ec` |
| `scripts/eval/bioassess_r3_tabpfn_next.py` | `03b64a5ca35552ccaea3b0cbd944db07d47a68fbb8c70b8e2e6d5ffdf1759a25` |
| `sentinel/__init__.py` | `c56348c43d5fc13068b63471b47901b374fbff7db2ae6c4051f9ae65555d7071` |
| `sentinel/core/__init__.py` | `f22e86820ef1289b477789d882178801a63d8e336e74ac17bfaa27a0ef4ed8c0` |
| `sentinel/core/paths.py` | `9bbe6f726dfdd9d3879331de3b976c5780bb0bb27814fb48fd9171b8a6de20f3` |
| `sentinel/core/registry.py` | `8e1f1733a546b30189335403e3acfc61c9637301195c94f06dd17582a73605f7` |
| `sentinel/core/runlog.py` | `e31ef200946e35b5919691f1352c811eefdf35ad0a4232ec94280f69af087720` |
| `sentinel/core/seed.py` | `b4dc8bd4e26e39755e364df6927e61f3b1ac412a8d1eb7a9da279c38aa1a75f7` |
| `sentinel/data/__init__.py` | `f22e86820ef1289b477789d882178801a63d8e336e74ac17bfaa27a0ef4ed8c0` |
| `sentinel/data/bio_common.py` | `52ca11dcb74faaf5fa591db6af9d5ca7a88e8ef01180bb9b2052befd3e09b439` |
| `sentinel/data/bio_taxonomy.py` | `c9dff56ac3f438f6b5a06d1a1a4bb2b7646fe788dac8cced8a73deee2a88e796` |
| `sentinel/data/sources/__init__.py` | `f22e86820ef1289b477789d882178801a63d8e336e74ac17bfaa27a0ef4ed8c0` |
| `sentinel/data/sources/hydrolakes.py` | `99254a125eed97cc68163a3e4689f7de23fbf973c072ce966e8bafe90a8cef73` |
| `sentinel/eval/__init__.py` | `f22e86820ef1289b477789d882178801a63d8e336e74ac17bfaa27a0ef4ed8c0` |
| `sentinel/eval/bootstrap.py` | `024404c6f2def9efbef19fa42715acf9b5209efd114e11755c43929eb6948e68` |
| `sentinel/eval/early_warning.py` | `7bf7ba245a87584303e200bebfb837b9040eba63d8c8f4146e92fe1274675560` |
| `sentinel/eval/events.py` | `4279d2427d777405ce1cb140cab995567a8086fee5fd4776950e4de1065954ae` |
| `sentinel/eval/ew_scoring.py` | `2e477d1ed5124ee309e46cc8c2f3b0a11929c2aa900dd3e723aac106d14b6b7e` |
| `sentinel/eval/hazards.py` | `fb31fc04dd8012489b0c826b244a38e3cde4cc2b3a0fbac309924123814f0e61` |
| `sentinel/eval/metrics.py` | `02882bad06cedbec6dbac9c6f4b2c49920a0eb6d64bab8a0bddf4ba6fd1dd89d` |
| `sentinel/eval/splits.py` | `e94122c909a2ae9afa8b04c9165d50fed95d94f830e72cc7cd65b1208f7dbb95` |
| `sentinel/models/__init__.py` | `f22e86820ef1289b477789d882178801a63d8e336e74ac17bfaa27a0ef4ed8c0` |
| `sentinel/models/bioassess/__init__.py` | `1e4cb0ebf1c09ed203811b85e4e1f763fe51444377ca0f824ff1e767d5dc9bae` |
| `sentinel/models/bioassess/baselines.py` | `07611b77e723e6d679f11319490628b0b735ead7f72750655e5cc42ffd52b38a` |
| `sentinel/models/bioassess/bioset.py` | `909c8ca3851093464bb7d1c6e494e6684ff8ca7037ed7e5682f8a7eb577154d1` |
| `sentinel/models/bioassess/bioset_ma.py` | `8da48f331ef86d45722f8dc4db17efc111b9daa0a5dfba12081bf7aca89c5dc1` |
| `sentinel/models/bioassess/cv.py` | `4acd3010291554b1766f3c2cba78ac978b493ef70efa6b923d42752e3f595ee9` |
| `sentinel/models/bioassess/data.py` | `a09d9e9daeccaa1508555d9943e0613c76f404103f84c1028930c0b79d122853` |
| `sentinel/models/bioassess/evaluate.py` | `a2071dfa1bf37a2b428404d54db0728f512febe57f79eff0cf90a21a36df96d8` |
| `sentinel/models/bioassess/fdata.py` | `c2ee447740373c663a3a4ac00054cf6714a4162c00bc7a7e9a7eb741f50a22bb` |
| `sentinel/models/bioassess/fdesign.py` | `4d0be09d0a1cef162bf8f148942e4b912c3bb99286032ea46b2577ed83586a51` |
| `sentinel/models/bioassess/fdev.py` | `4c7f2ea1ea204250c6fee1f7e092f28473e4f12281596f3b4b0f0dbf154e21ae` |
| `sentinel/models/bioassess/features.py` | `73840717838093739ff39fa23bb7df5650768cc25b3d817c097065c023e404dc` |
| `sentinel/models/bioassess/fevents.py` | `04473be0f1db60433882a1b4fa59ec25aef19c7ce2bfab091e47ec4a65f1c4bd` |
| `sentinel/models/bioassess/ffrance.py` | `b8bb21e00fcec6577fbd2ae52eb283195d0e6067b6dc593e96851daaefbb57b1` |
| `sentinel/models/bioassess/flabels.py` | `3b70020d0af2907891b24ceff409c104b452f7659cdeada266c1c431a153a4f4` |
| `sentinel/models/bioassess/fledger.py` | `9a17b6adb1b38eb2f6572d1954a68229c7b9ede041c664a279513b1dc9fcbc4d` |
| `sentinel/models/bioassess/fnext.py` | `2012c9375d92ff560f44c8bba633d5b9ab73a52cb2b4deafbdc4b942d57bf497` |
| `sentinel/models/bioassess/fregion.py` | `5508266b56d022dee06dcf3165396d8d9bf891886b198d9fdbf3db23dc4e983b` |
| `sentinel/models/bioassess/ftaxa.py` | `f0e9b25015cab3657a70e4b7c5b4e094c30d209519fc8c48167f26f942747dad` |
| `sentinel/models/bioassess/ftestlook.py` | `cd86f182aa53d88db386b282416671e9b39caddb561927e9edbd7b5b843fd7aa` |
| `sentinel/models/bioassess/ftrack.py` | `f6351e67b8a79a419687e6a8ef714b0fb686d67f7c37e5a46112f0b421e74744` |
| `sentinel/models/bioassess/pfn_hybrid.py` | `ffeefb14d0ef74a1fcb17f68698154a40560f9c6238b2e2acaa7c8bcc1b80de2` |
| `sentinel/models/bioassess/splits.py` | `01348a865a87f2065dead08b639a314432b7eb7ec2b4c78ff14f9f8a8833da5a` |
| `sentinel/models/bioassess/uk.py` | `b88ef9dc60626c77a222bcc35f58c3fe5c5c3da73b7e3587c333f5ecda2f0029` |
| `sentinel/models/bioassess/xdata.py` | `b25a5079ebd0bd5e12d5d25b44d7f26a7e2d1043e6b195fb38045396c184f821` |
| `sentinel/models/bioassess/xdev.py` | `85fd05f9d670b3483b0f669ed07da6ca756ff740215d969243f456d11a0abe89` |
| `sentinel/models/bioassess/xtestlook.py` | `929e8ff0bdbf8570fbad2a40b2fa765aba2686d34679c318c50c455ca61e2d47` |
| `sentinel/models/bioassess/xtrack.py` | `9492791fcca75dd1937d96fbb72850edd92a50bd4eb6bf816a9ed4a0d910996e` |
| `sentinel/models/chemtox/__init__.py` | `1a8ee0efbce68705f18440f25632d287f753044c4dd1d1e542c4d812bfb7c888` |
| `sentinel/models/chemtox/evaluate.py` | `697a2ace62b8686047919321b762dd5dfff3944ab7af6fcc94f75a1c88ccb2f5` |
| `sentinel/models/chemtox/features.py` | `873dc040521521925bb4c2d26ff5a110b78663331e4ff8d09267770bfa4fdee5` |
| `sentinel/models/chemtox/tabpfn_model.py` | `d91bfdbf44087a95ac03f5efc7d47e11426ea5a0bc0e9b2a16d5e602cdea657f` |
| `sentinel/models/hydromet/__init__.py` | `382946932fc8af7d9bef62bf91276b03e01f5629d6958d86b9a28cc24c0915cd` |
| `sentinel/models/hydromet/physics.py` | `6eab5a085fa7a9bedbf0b596df9398c80153ce9d8eac4cd2d9cbc741b4892333` |
| `sentinel/models/orbit/__init__.py` | `94dece41f71b0853817f5c8ba9ea90efc458f60fc829591eb3171c700f61173a` |
| `sentinel/models/orbit/split.py` | `0f2604b1ef45a124b3702a3f394d7394a3e9757bf28c5a32a9fdc9f3386cfc6c` |
| `scripts/eval/bioassess_r3_ukdev_loop.sh` | `9bc435d507e2e362c118e5b154806fc6dc4d05d94255d0fa6bad603111e44cf1` |
| `scripts/eval/bioassess_r3_parity_kgbm.py` | `3db53e61593def95a674ea89570f2aff4dcba582e4e9d2f84379b62a3de242f0` |
| `configs/bioassess/baselines.yaml` | `bfc4e86b99f045540cdaf5c5af18cac6db3fb3cd1288a3534df3559f8059011a` |
| `configs/bioassess/bioset.yaml` | `e7ceb31d0755d0a1e9a357279833da445cb4b96d9d712a403412c9f000730806` |
| `scripts/data/bioassess_f_pull_chem.py` | `a78a28f697acec9a74ee1193674ffafa27eacab94d754d4c0103e73c28791a94` |
| `scripts/data/bioassess_f_pull_chem_loop.sh` | `60edef59bd15e15f00e329205633a69e32817355a1a4a1612f080d21a606cf2d` |
| `scripts/eval/bioassess_f_g3.py` | `fb41e23d6e2b40cb21585c87c825abb0fa4cd7653f36728febf024098ebdcadc` |
| `scripts/eval/bioassess_r3_tabpfn_next_worker.py` | `b7212637782e13bb72a8b7fed8497eb23eace014489d813c6a8fc37d76df24fd` |
| `scripts/eval/bioassess_r3_memlm_probe.py` | `8fb9bb6f7426a4b4d8ed12e5aca0910349e150e359784239fceadc447b6ed722` |
| `scripts/eval/bioassess_r3_cpu_queue.sh` | `c69ad5c497fdf125c4965caf132d1658ddda8289b9cc5dd2876faa4258f83dcc` |
| `scripts/eval/bioassess_r3_ma_loop.sh` | `8e0e1e3bf9f2ef99585a0e7e6e88ab2dbbd4ac10fcbdd6e0a6bf98cc61c221d8` |
| `scripts/eval/bioassess_r3_fdev_loop.sh` | `0f4a12b9e197e915258a8fd4d3b7fa1e280bd367677a89614f15164ee4f32070` |
| `scripts/eval/bioassess_r3_fma_loop.sh` | `8e7952cc6be52643dbec0c6e24b70691492f60d65fe3230ea61b67aa2d3dd15e` |
| `scripts/eval/bioassess_r3_cpu_queue_10.sh` | `9c6cbffb8ef5cd885504683bf5588db83eb079419d2ace283f11617bbe11bace` |
| `scripts/eval/bioassess_r3_gpu_queue_10.sh` | `e8cc939956d895ed87d95418ac75be84452270b1f48735db989e2bd362043d70` |
| `scripts/eval/bioassess_r3_cpu_queue_11.sh` | `0917bd6a983c95493bfa3ecbdb435e88d04a14ba4b3bc76eacb34e32615359d9` |
| `scripts/eval/bioassess_x_bioinfer.R` | `e5efd92b10ae45273ca7fcdbc77ccbc1dd97b124788a4fa7dca13ad41c9d39ea` |
| `tests/test_bioassess_f.py` | `476c2ffd4a0dba81ef1ec2e0c6e6e4b03b043d58c72e556d2bd507f23e8a2d89` |
| `tests/test_bioassess_f_testlook.py` | `fd2f2398e3219839c577301a1119fc0030acc73fd4d4ed2c3478caf40bc4b4a6` |
| `tests/test_bioassess_f_ukdev.py` | `bee492ed02ce5b79e3f8d3c23f9c241ff882b3a6064237736f75226b4d0a133a` |
| `tests/test_bioassess_f_final.py` | `4220f64570faebe638de6e60030c12fa78e06355b44fd0a670f35ca6c82a0424` |
| `tests/test_bioassess_r3_next.py` | `62c711e14e5e7f70a3f6526d6f39da87a57ed16e3cfc1c97702a22085c4b2713` |
| `tests/test_bioassess_f_taxa.py` | `4ae24300cf34798a0285c76fde2fe5b0c3ae5084d7efd1dfaa0e25484280d716` |
| `tests/test_bioassess_f_g4.py` | `c8329100387e2505dfd86e11f4c4339b1b91ff6c1e9948925c4aea261818cb8d` |
| `tests/test_bioassess_f_france.py` | `78e6c214d7d1345a6d055a27bc687b06d26f6ea4327d1c9518a35bc5271be3f5` |
| `tests/test_bioassess_f_labels.py` | `735b04cf4452a8778c8258137ac02b8c952e4f86d310bd3fa7e749c9489ff70f` |
| `tests/test_bioassess_f_ledger.py` | `106cfab7606c0b9c4755dd469c743b3bbcf1b6b5f8893a547ed93b8eeef9bf8e` |
| `tests/test_bioassess_f_fdev_runner.py` | `ae9d989949fd205b71ea28b40ea48b9fcdf32ecba84698e83e3bd93258800b1f` |
| `tests/test_bioassess_f_fdev_a11.py` | `d0188f0c235046007392bd7e988a3356f6d28aa199bb47b3924853ec4c1879cb` |
| `docs/preregistration/bioassess_f_protocol.md` | `480c765fb3f783b2d441f6aaeec6e6d263d42b9ccf15b2515fe23f9ef1ef099e` |
| `docs/preregistration/bioassess_f_lead_rulings.md` | `8d96e3c04ccf4c7beb0e22beff5c6733a50a079140219a9420431bbeecefb3bf` |
| `docs/preregistration/bioassess_f_comparators.md` | `16ea1451d5796bc57a234a7b11d921fdf970d090bb957b30f6ac4a4abc11a4d0` |
| `docs/preregistration/bioassess_round3_amendment.md` | `40338044b6451edcf766761ef12cc4ffad014a51f79b29ccecf2ec9b247498b8` |
| `docs/preregistration/bioassess_round3_route.md` | `2d6c19e3c248c14b762286a79f9efb14a69ea3bb077e90a0f4b2da9f1ae50559` |
| `docs/novelty_checks/bioassess_round3_20261207.md` | `be554ffd00639d2039a539455ba50e0e0da396bde0cc00776c7177753f6b1fa7` |
| `docs/preregistration/bioassess_round3_lead_rulings.md` | `661fcfb29210f9b7eb7d78d1d6e1693fd6279f7c831f00c3a259da90bd95b429` |
| `docs/plans/round3/LEAD_RULINGS_ROUND3_20261207_part3.md` | `bccfe345c9a5aaa219f574fc5b5e2ab9c0b5f05c06b8191361b56aea25a1ac68` |
| `docs/preregistration/bioassess_round3_addendum_01.md` | `6575ac924ce48fa9fe254561a44029489e1de1b1214612b90f55ae96b3c21d5d` |
| `docs/preregistration/bioassess_round3_addendum_02.md` | `ebb2d7875300fd817e7f6904765e6684f2b79dab1b53b69f13398a0329a128d1` |
| `docs/preregistration/bioassess_round3_deviations_01.md` | `448baeb8dc49160f99b965eaa151233a8dd87cb97c1ded65301d156b16be21f1` |
| `docs/preregistration/reviews/bioassess_addendum01_review_20261207.md` | `503cb711bc09bb1746af6f2a49cea1edcde96b5fb0d12a485f2e6d01dd324b1a` |
| `docs/preregistration/bioassess_round3_addendum_03.md` | `73972cad3a8a638b2a721a7deffd5d974767ce421a886b0990231ea819a833fa` |
| `docs/preregistration/bioassess_round3_addendum_04.md` | `493df3aee3acd41addcf1918b201f418e7e77963b068a6e57486e29f4298b667` |
| `docs/preregistration/bioassess_round3_addendum_05.md` | `7094c05946734d8d67c22e5645ef35eb83a3df6ec85b0942c1023f8a4424687d` |
| `docs/preregistration/bioassess_round3_addendum_06.md` | `2a037913e012dc128c12c769635aa507b31a362ca5f7eb6b6f2f2f474c09aa04` |
| `docs/preregistration/reviews/bioassess_addenda02_06_recheck_20261208.md` | `99e39ec09d3138341587f7a257694051ac17c9bb5ba2349eda5b2d5fac25b657` |
| `docs/preregistration/bioassess_round3_addendum_07.md` | `42016d4601c9875fc695e26fab10b419e1b6f5e8c335a3ecabbd44774db10d80` |
| `docs/preregistration/reviews/bioassess_addendum07_recheck_20261208.md` | `1a3ad2f6502ff49e909564c6895991f0b565129b76dcac6c7a67765bf785d79d` |
| `docs/preregistration/bioassess_round3_addendum_08.md` | `37ced4d976c033289a683019096a44239f66eb2903d427ea424e54f5c630cd7c` |
| `docs/preregistration/reviews/bioassess_addendum08_verify_20261208.md` | `facdbc0bfa4fdeeb816eee07db03ce2a7aeb7b977de62b857c637eb09a16b3bb` |
| `docs/preregistration/bioassess_round3_addendum_09.md` | `fa7c1debfec1c403b64f3e1f4d0bfa1a5150e6759e1d416748cc6d2d1d922007` |
| `docs/preregistration/bioassess_round3_lead_ruling_tabpfn_20261208.md` | `7249a1646ae7e72d028c3b1b3508ff288a7cae9dda875560c9dbecbbed2ca9e0` |
| `docs/preregistration/bioassess_round3_addendum_10.md` | `4530d1a781559550b4bba98d57338cfce274a5622998537f763f82e84f0bc483` |
| `$RUNS/bioassess/f_track/ukdev/design.pkl` | `eb2cf3d78471825aed15ffdb0a1339261000ac509a783013f2dd40d13188ea27` |
| `$RUNS/bioassess/f_track/ukdev/folds.json` | `69a18764f685525b19e2b96c17c97dafad1723731c20d606a8dea3d2810bd54c` |
| `$RUNS/bioassess/round3/memlmc_authors/run_memlmc_authors.py` | `42fcfca725fefcd525221783d245ba01949ed40b6b87e1b716e6274de1a8a6d3` |
| `$RUNS/bioassess/round3/memlmc_authors/runner_edits.json` | `c81c34cfd51718a6ea2c04f12806d0d98bfdda98977204c81d5e106758cd3332` |
| `$DATA/raw/memlm_zenodo_13138593/MEMLM-v1.0.0.zip` | `b6c55497857449b0a6d38f6d75b751b77bff7f1ce6cc75d36f1384f32728dd42` |
