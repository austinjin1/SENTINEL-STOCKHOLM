# SENTINEL-Biota (registry `bioassess`): round-3 code-pin entry addendum_13 (pre-review)

**Status.** A code-pin entry under rulings part 3, P3-1, registered with `extra.pre_review = true` from
`scripts/eval/bioassess_r3_register_codepin_13.py`. It is **not stamped**. It is addendum_12 (row `3987ef5a918c`) plus
the lead's rulings of 2026-12-08:
- no TabPFN anywhere (`docs/plans/round3/LEAD_RULING_NO_TABPFN_20261208.md`, row `e84863dd805e`) and its safeguard;
- the variant protocol, the tuned-GBM proxy rule, `+dionly`, the `+aux` scope and the F-Z UK + NRSA pool;
- the ranking metrics of the item-7 ensembles;
- the pull's exemption from M5's CPU count.

Everything is written before any French fit. The settings are in the comparator-table lines of 2026-12-08T13:05Z.

**State when written.** No candidate validation number exists, and no M5-F development row is scored. G3 has not run.

## Changes

| # | Change | Code | Tests |
|---|---|---|---|
| 1 | **No TabPFN anywhere.**<br>• Removed: the TabPFN v2 specs (`tabpfn__*`), the retired `b2_tabpfn_zs` spec, TabPFN from the UK reference set and the G5 lists, the TabPFN item-7 ensembles (both UK `nocoords` ensembles included), and the F8 swap-partner role.<br>• `fdev.fit_predict` refuses every TabPFN name, `rule_controls` never picks one, and the runners never table one | `fdev.py`, `bioassess_f_ukdev.py`, `bioassess_f_fdev.py` | `test_round3_b1_members_and_no_tabpfn_anywhere`, `test_no_tabpfn_swap_partner_and_never_a_member`, `test_round3_rule_controls_noset_and_swap`, the G5 tests |
| 2 | **The safeguard.**<br>• M5-F has no scored development row.<br>• The M5-X X-U development rows (the UK design M5-F reuses) show a TabPFN ensemble strongest on `r2_anomaly` for pH, conductivity, nitrate-N and orthophosphate-P.<br>• Accepted by the lead: **the F-Z cells of those four analytes carry no label this round**, and their results carry the ruling's sentence (comparator-table line). F-Z chloride and ammonium, F-A and F-T are unaffected.<br>• The look's label code applies this rule (the freeze candidate lists the four cells) | comparator table | — (the label step is not yet built) |
| 3 | **The variant protocol.** Per item-6 family (RF, yaml LightGBM, multi-output RF on each input set):<br>• the base plus the single changes `+dia`, `+dionly`, `+prev`, `+rd`, `+aux` (RF and yaml LightGBM only), and the pool change `@fr` (F-A / F-T) or `@nrsa` (F-Z);<br>• per target, if the best single change gains more than 0.01, the best two together;<br>• the chosen variant per target by the selection score.<br>`variant-plan --phase combos` writes the combinations. The G5 gate requires every single change and every planned run | `fdev.parse_variant` / `spec_of` / `aux_oof_features`; runner `single_changes`, `variant_plan`, `chosen_families` | `test_variant_grammar`, `test_single_changes_per_track`, `test_variant_plan_combines_the_best_two_and_tunes_on_the_proxy_choice`, `test_variant_rows_and_parity_on_the_toy` |
| 4 | **`+aux`.**<br>• Out-of-fold predictions of the §6.4 auxiliary targets (≥ 50 labelled pool rows) by the same learner, from 5 folds grouped by station (seed 0); the rows to predict take the full fit; a target's own column is never an input.<br>• Computed once per learner, input set and pool, shared by F-A and F-T.<br>• For `lgbm_full_tuned` it is "not compared: cost", allowed because BioSet-MA uses auxiliary targets only as outputs | `fdev.aux_oof_features`, runner `aux_features` | `test_aux_features_are_out_of_fold_by_station` |
| 5 | **The tuned-GBM proxy rule.**<br>• `variant-plan --phase tuned`: the variant its yaml-LightGBM proxy chose (no `+aux`).<br>• The tuned GBM is fitted on that variant and on its base, and the better of the two is the comparator | runner `variant_plan` | the plan test |
| 6 | **F-Z UK + NRSA pool (`@nrsa`).**<br>• **Rows:** the NRSA development-cycle visits, added to the design (`fdesign.nrsa_rows`) and to the F-Z pool only through `ftrack.training_ids(..., extra=("nrsa",))`. The default guard refuses them, and the candidate's pool and prevalence never include them.<br>• **Taxa:** UK EA resolution.<br>• **Labels:** pH, conductivity, chloride, nitrate-N and ammonium-N in the F-Z units and floors; NRSA has no orthophosphate.<br>• **Pinned:** the NRSA data files | `fdesign.py`, `ftrack.py`, runner `pool_and_test` | `test_nrsa_pool_option_is_f_z_only_and_never_the_candidate_pool`, `test_nrsa_rows_map_the_f_z_targets_and_the_uk_resolution` |
| 7 | **Ensemble metrics (lead).** `bens_top3` ranks the item-6 families in their chosen variants on pooled R², the stamped text of §6. The strongest baseline ensemble (for the region-offset model) is chosen by the selection score | runner `stage_table` | `test_table_forms_item7_ensembles_and_region_offset_runs` |
| 8 | **The UK table:** the F-Z kill rule of amendment §5 (`fz_kill_rule.json`; single comparators only) | `bioassess_f_ukdev.py` | `test_a13_fz_kill_rule_counts_targets_against_single_comparators`, `test_a10_uk_candidates_…` |
| 9 | **The French MEMLM / MEMLMc input forms** recorded in the comparator table (shares of the sample's whole count), before any French MEMLM fit | comparator table | (addendum_12 tests) |
| 10 | **CPU queue** `bioassess_r3_cpu_queue_13.sh` (two lanes; the pull exempt):<br>• lane A: the inputs design with the NRSA rows, the MEMLMc probe resumed, the UK q1;<br>• lane B: `b2_lgbm_zs`, then the F-Z references and their single changes except `+rd`, the tuned bases, and bio.infer.<br>The UK tuned GBMs on `coords` and [community] (old q2) are not in the UK reference set and are dropped | launcher | `bash -n` |
| 11 | **Post-G4 launcher** `bioassess_r3_postg4_13.sh`. It waits for a CPU slot, then:<br>• the chemistry, the labelled design and the chunk plan;<br>• three GPU lanes;<br>• the F-A and F-T references with their single changes, then F-Z `+rd`;<br>• per track: the table, the combinations, the table, the tuned proxies, the table, the region-offset model, the final table | launcher | `bash -n` |

## Pinned files

**Tests** (2026-12-08, `nice -n 15`, 4 threads):
- **Staging copy of this entry**, the fourteen M5-F test files: 191 passed. The two tests that compared the cancelled
  TabPFN-2.5 / 3.5 plumbing with the TabPFN v2 comparator were removed, because no v2 comparator exists.
- **Repository, after the copy:** the five changed or new files, 56 passed; the static, guard and pool tests of
  `test_bioassess_f.py`, 12 passed.

| File | sha256 |
|---|---|
| `scripts/data/bioassess_f_extract_chemistry.py` | `5a3638919b08c9c06d94dcc044a29ccc71fe7d4be55289980da46af8b56b9d08` |
| `scripts/data/bioassess_f_extract_inputs.py` | `ba82d806f9c8cda4b971c14cf4614ade314e7d52ff2d0d32ee4c880c53563376` |
| `scripts/eval/bioassess_f_chunk_plan.py` | `129568e85ac57f4cab2ee2d0748276eaedb2016f425198814e0ea10cf8c659d0` |
| `scripts/eval/bioassess_f_fdev.py` | `dfb507f6925c16aa0fa344b042be90c0f682ed853663001c6f39203c30a616f8` |
| `scripts/eval/bioassess_f_final.py` | `48c588b0c4512ddd0c4bac96917517cd33c3aab860e4bb253c9313c836abc953` |
| `scripts/eval/bioassess_f_g4.py` | `fc742a71a203bfc4d163c754f7d7a70981e42ebbccc8c04d32e8d26d7e32ec54` |
| `scripts/eval/bioassess_f_memlm_fdev.py` | `a44030e88c0aadd9e97a536132013f1f7f1ca384469442a2839d1b929ab96ce3` |
| `scripts/eval/bioassess_f_taxa_bprime.py` | `77e0d6f3d37075e3f6cdc7cdf75c7138cdcda4cda0bc0f47b3030c87b1babc06` |
| `scripts/eval/bioassess_f_taxa_match.py` | `59d9d9898022ca853b94ce2c3f5f5f8c7dee29271246e7916dc476f583c5f279` |
| `scripts/eval/bioassess_f_ukdev.py` | `687a08aaa271a9b2fcd643e90cfad13c14dc84f70965807a3f00a9d69b4a2e0e` |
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
| `scripts/eval/bioassess_r3_register_codepin_12.py` | `46a201c6a36e1ba4efd5015a7ab5202e5a605b5c98c11fd3c230e8e75c16f106` |
| `scripts/eval/bioassess_r3_register_codepin_13.py` | `dea8fdf777b29080f81536a97a17b957f9369d631c02ebb86947c5d2b0f61f1e` |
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
| `sentinel/models/bioassess/fdesign.py` | `d8d86a7cef9c7d96e66b5877e01bc3cb5648bbc11ef5bd036401f79472cc7d65` |
| `sentinel/models/bioassess/fdev.py` | `5d362edddc2dc9ffac5cc3dc73f34c5ec0acac6f555b6ccea2b862d196c620aa` |
| `sentinel/models/bioassess/features.py` | `73840717838093739ff39fa23bb7df5650768cc25b3d817c097065c023e404dc` |
| `sentinel/models/bioassess/fevents.py` | `04473be0f1db60433882a1b4fa59ec25aef19c7ce2bfab091e47ec4a65f1c4bd` |
| `sentinel/models/bioassess/ffrance.py` | `b8bb21e00fcec6577fbd2ae52eb283195d0e6067b6dc593e96851daaefbb57b1` |
| `sentinel/models/bioassess/flabels.py` | `3b70020d0af2907891b24ceff409c104b452f7659cdeada266c1c431a153a4f4` |
| `sentinel/models/bioassess/fledger.py` | `9a17b6adb1b38eb2f6572d1954a68229c7b9ede041c664a279513b1dc9fcbc4d` |
| `sentinel/models/bioassess/fnext.py` | `2012c9375d92ff560f44c8bba633d5b9ab73a52cb2b4deafbdc4b942d57bf497` |
| `sentinel/models/bioassess/fregion.py` | `5508266b56d022dee06dcf3165396d8d9bf891886b198d9fdbf3db23dc4e983b` |
| `sentinel/models/bioassess/ftaxa.py` | `f0e9b25015cab3657a70e4b7c5b4e094c30d209519fc8c48167f26f942747dad` |
| `sentinel/models/bioassess/ftestlook.py` | `cd86f182aa53d88db386b282416671e9b39caddb561927e9edbd7b5b843fd7aa` |
| `sentinel/models/bioassess/ftrack.py` | `b1569f4413898f3cfca96f0ca468476e0a06ff05cc118dea8046d28422efbbad` |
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
| `scripts/eval/bioassess_r3_postg4.sh` | `d1536bf40a38e8c0d8be24633e18733483804d636bcfe4b28da11c6078eb2af3` |
| `scripts/eval/bioassess_r3_cpu_queue_13.sh` | `695782f2ffeaa52f5ea1e01d5eec621238da58353be44ab10bde1c28eaa84b2b` |
| `scripts/eval/bioassess_r3_postg4_13.sh` | `6fcdba761da05e350448b3c3beb7cb57574be1d6cd28af70fc7e3f0826f9fbd9` |
| `tests/test_bioassess_f.py` | `476c2ffd4a0dba81ef1ec2e0c6e6e4b03b043d58c72e556d2bd507f23e8a2d89` |
| `tests/test_bioassess_f_testlook.py` | `fd2f2398e3219839c577301a1119fc0030acc73fd4d4ed2c3478caf40bc4b4a6` |
| `tests/test_bioassess_f_ukdev.py` | `7d47154d07cd42e108c6060409f0af50a69bac04dc41487282a9fd3f2a27bec8` |
| `tests/test_bioassess_f_final.py` | `4220f64570faebe638de6e60030c12fa78e06355b44fd0a670f35ca6c82a0424` |
| `tests/test_bioassess_r3_next.py` | `20d96a1987d52eeca8f8bd970782441947307a5f49f55d8142f68a5d4de7d958` |
| `tests/test_bioassess_f_taxa.py` | `4ae24300cf34798a0285c76fde2fe5b0c3ae5084d7efd1dfaa0e25484280d716` |
| `tests/test_bioassess_f_g4.py` | `c8329100387e2505dfd86e11f4c4339b1b91ff6c1e9948925c4aea261818cb8d` |
| `tests/test_bioassess_f_france.py` | `78e6c214d7d1345a6d055a27bc687b06d26f6ea4327d1c9518a35bc5271be3f5` |
| `tests/test_bioassess_f_labels.py` | `735b04cf4452a8778c8258137ac02b8c952e4f86d310bd3fa7e749c9489ff70f` |
| `tests/test_bioassess_f_ledger.py` | `106cfab7606c0b9c4755dd469c743b3bbcf1b6b5f8893a547ed93b8eeef9bf8e` |
| `tests/test_bioassess_f_fdev_runner.py` | `c7dd7ca56b617cd4be4a253e787219942f27d2ccc8f725460ed124bf30681301` |
| `tests/test_bioassess_f_fdev_a11.py` | `823ea77adc3e8296310a73aa5cb105ae32d724ec8a3feb55b6ea83c25af0cf77` |
| `tests/test_bioassess_f_memlm_fdev.py` | `3d3cf1d87e4c6a2169f5ce37a8ac300cf5797f6b8c1d5fc3f89449de22f15a55` |
| `tests/test_bioassess_f_variants.py` | `371c7641b444f0020951a09291db58af325c5bbfd4a650b96bca1cbdb02fb5ac` |
| `docs/preregistration/bioassess_f_protocol.md` | `480c765fb3f783b2d441f6aaeec6e6d263d42b9ccf15b2515fe23f9ef1ef099e` |
| `docs/preregistration/bioassess_f_lead_rulings.md` | `8d96e3c04ccf4c7beb0e22beff5c6733a50a079140219a9420431bbeecefb3bf` |
| `docs/preregistration/bioassess_f_comparators.md` | `f3b37364eafcbfbe9388679949ef39feb32c7838e3c565f3a01cacb7f9dc3190` |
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
| `docs/preregistration/bioassess_round3_addendum_11.md` | `e73fc3715c843af28e5b42bf69f7df541b21625cc5c38a9a646e7c10bab745fa` |
| `docs/preregistration/bioassess_round3_addendum_12.md` | `ea7b5653dbce4a428736fdbd2664c22aa9a25d3f656088cfea85be71361411ac` |
| `docs/plans/round3/LEAD_RULING_NO_TABPFN_20261208.md` | `56d12cb6d2b9bd86ec55be997b2b0f0717b9a2acc5e9d4ae4043bd7973326217` |
| `$RUNS/bioassess/f_track/ukdev/design.pkl` | `eb2cf3d78471825aed15ffdb0a1339261000ac509a783013f2dd40d13188ea27` |
| `$RUNS/bioassess/f_track/ukdev/folds.json` | `69a18764f685525b19e2b96c17c97dafad1723731c20d606a8dea3d2810bd54c` |
| `$RUNS/bioassess/round3/memlmc_authors/run_memlmc_authors.py` | `42fcfca725fefcd525221783d245ba01949ed40b6b87e1b716e6274de1a8a6d3` |
| `$RUNS/bioassess/round3/memlmc_authors/runner_edits.json` | `c81c34cfd51718a6ea2c04f12806d0d98bfdda98977204c81d5e106758cd3332` |
| `$DATA/raw/memlm_zenodo_13138593/MEMLM-v1.0.0.zip` | `b6c55497857449b0a6d38f6d75b751b77bff7f1ce6cc75d36f1384f32728dd42` |
| `$RUNS/bioassess/round3/memlm_authors/run_memlm_authors.py` | `d76eb4b7508bc3c0bfde7ddb4777116abe6a4acea407af38dbcc5c32af95f623` |
| `$RUNS/bioassess/round3/memlm_authors/runner_edits.json` | `66cde176f5c4f6a220b7d5941a7e9074f363142e9ec6e0a9b91669a78373cc02` |
| `$DATA/processed/nars_streams/visits.parquet` | `cbf1e2270b90b9cea744ca7fc5853326a629e01afb18a295265b000fb2e83a22` |
| `$DATA/processed/nars_streams/chemistry_wide.parquet` | `3febe1023fb9706085360cda3e767c12f6594ae87cd9bae82baf87f16040164c` |
| `$DATA/processed/nars_streams/chemistry_long.parquet` | `5b7df8edf2feb9fce2dbbf9cdb4f44913bde3cfb156bce166eb277a2e42c3a79` |
| `$DATA/processed/nars_streams/benthic_counts.parquet` | `a33e114dc3a06adac8e74b9fa660559cb7d0c7467ec7ad1a53eac4a885d5e114` |
| `$DATA/processed/taxonomy_harmonised/taxon_map.parquet` | `bff231fc5746555e04895ee5e694fdd9e302d70c3cd058c601789ac57756a885` |
