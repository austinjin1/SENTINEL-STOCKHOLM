# SENTINEL-Biota (registry `bioassess`): round-3 code-pin entry addendum_10 (pre-review)

**Status.** A code-pin entry under rulings part 3, P3-1, registered with `extra.pre_review = true` from
`scripts/eval/bioassess_r3_register_codepin_10.py`. It is **not stamped**. It is addendum_09 plus the items below,
written after the lead's ruling of 2026-12-08 on TabPFN
(`docs/preregistration/bioassess_round3_lead_ruling_tabpfn_20261208.md`, row `3ab7fb64373e`).

**State when written.** No candidate validation number exists on any M5 track. G3 has not run: the chemistry pull is in
its page phase. No French label value has been read. The TabPFN-2.5 / 3.5 weights were never downloaded.

## Changes

| # | Change | Code | Tests |
|---|---|---|---|
| 1 | **T-3: the comparator-table line.** A dated line (2026-12-08T08:21Z) in `bioassess_f_comparators.md` §9 records the cancellation of TabPFN-2.5 and 3.5 in every role (T-1), the lifted §6.1 precondition (T-2), the claim scope (T-3) and the unchanged B1 / TabPFN v2 rule (T-4). It also records the lead's **deferral of the TabPFN v2 §6.3 units** until the lead confirms whether the user's decision covers TabPFN v2. The addendum_02 plumbing stays pinned but unused, and the French runner refuses every TabPFN name | `bioassess_f_comparators.md` | `test_refs_refuse_unimplemented_candidates_and_tabpfn` |
| 2 | **UK candidate scoring path** (`bioassess_f_ukdev.py table --candidates`). It scores #7, #10, `ma_zs_noregion` and #8 = mean(#7, `b2_rf_zs`, `b2_lgbm_zs`; B1) only when all of these hold: (a) the lead's G4 row exists; (b) every UK reference of `UK_REFERENCES_R3` is stored for every area **and every final F-Z target** (G5); the list is the 15 stamped references, the two round-3 tuned GBMs (`nocoords`) and the B1 members, and it **keeps TabPFN v2** until the lead rules; (c) the MEMLM and MEMLMc cost rows exist (amendment §3.3). It scores over the final F-Z targets of the split file (amendment §5, the kill rule). Candidates never enter the rule-control choice (`fzr_swap` partner) | `bioassess_f_ukdev.py`; `fdev.cost_probes_logged` | `test_a10_uk_candidates_need_g4_every_reference_and_the_cost_rows`; `test_r5_table_refuses_candidates` (now: G4 first) |
| 3 | **French development design** (`fdesign.py`), in two forms. **Inputs:** French unlocked rows (`ffrance.build("dev")`) plus the UK allowed rows; every French label is missing; no gate beyond the stamp. It serves F-Z only, which trains on UK rows. **Labelled** (after the lead's G4 row): the French labels of §6.3 (`flabels`, from `extract_locked(chemistry="full")`), and every French row's fold and region set to its **region unit after the §4 merges** of the split file. Same-SANDRE-station pairing only; another pairing in the split file is refused | `fdesign.py` | `test_target_names_and_split_units`, `test_apply_units_changes_french_rows_only`, `test_build_dev_and_labels_need_g4` |
| 4 | **French development runner** (`scripts/eval/bioassess_f_fdev.py`): stages `design`, `refs`, `ma`, `table`; every stage runs under a code-pin entry, and `refs` and `table` open the G10 ledger. **F-Z** (UK-trained): one fit per model and target (unit `all`) predicts every French 2019–21 invertebrate row; the #7 / #10 fits are stored before G4, and their predictions (region token) wait for the units. **F-A / F-T:** per region unit, after G4. One BioSet-MA fit serves F-A and F-T (§9.3); #9 is F-A only. Every fit passes `ftrack.assert_fit_ids`, and checkpoints carry the training-id record. The parity checks of amendment §3.2 run per unit and target; the candidate pool size is required. A BioSet-MA fit prints **no inner-validation number and no epoch count**. Early stopping uses the §9.1 columns: F-Z primary for #7 / #10, F-A + F-T primary for #1–#4′, F-A primary for #9 (R6) | `bioassess_f_fdev.py` | `test_fz_refs_on_the_inputs_design_…`, `test_fa_refs_per_unit_…`, `test_fz_fit_runs_before_g4_and_predicts_after`, `test_fa_fit_serves_fa_and_ft_and_st_is_fa_only`, `test_ma_primary_columns_follow_the_protocol` |
| 5 | **French candidate gate.** `table` tables references only; candidate-prefixed models (`ma_`, `ens_`, `fxr_`, `fzr_`) are never read without `--candidates`. `--candidates` refuses unless: (a) the G4 row exists; (b) every `REQUIRED_REFS[track]` is stored for every unit and final target; (c) MEMLM and MEMLMc (authors' code) are stored on the targets of the cells confirmatory in `power_f_v1.json` (ruling 1; it refuses without that file); (d) the cost rows exist. `REQUIRED_REFS` names the stamped families **including those not implemented yet**, so the gate cannot pass early: delivered-index regressions, multi-output RF, bio.infer, the region-offset model, and TabPFN v2 (deferred). Missing predictions take the unit's training mean (the UK table's rule), so every model is scored on the same rows; the count is reported | `bioassess_f_fdev.py` | `test_table_gates_g4_g5_and_cost`, `test_table_scores_references_on_the_same_rows` |
| 6 | **French comparator specs** in `fdev.ML_SPECS`: `rf__cctx`, `gbm__cctx`, `lgbm_full_tuned__cctx` ([community + context] of §1: day of year, coordinates, altitude with its flag, source and field-protocol one-hots), `lgbm_full_tuned_2a__cctx` (both assemblages, context, tokens, pool prevalence; FIC.3), and the **B1 members of #6 `ens_f`**: `f_rf_member` and `f_lgbm_member` (comparator table §7, the LightGBM member replacing TabPFN v2 under B1). They train on every labelled row of the candidate's pool (`MEMBERS_F`), as `MEMBERS_B2` do for #8 | `fdev.py` | `test_fa_refs_per_unit_…` (member parity: fit rows = the candidate's labelled rows) |
| 7 | **Station tables out of the locked store, no chemistry** (`scripts/data/bioassess_f_extract_inputs.py`): `extract_locked(chemistry="none")` once the pull's `station_pc` step is complete. This gives the French station altitude (§9.1 context item 3), which was 0 % present in the smoke build. No chemistry page is opened | `bioassess_f_extract_inputs.py` | `test_static_single_checkpoint_loader_and_no_locked_store_access` (now also covers `fdev`, `ffrance`, `flabels`, `fdesign`) |
| 8 | **Loops and launchers** (pinned, review F13). `bioassess_r3_fdev_loop.sh`: CPU, 4 threads, `nice -n 10`, `timeout -k 120`, passes ≤ 115 min. `bioassess_r3_fma_loop.sh`: GPU lock helper, `SENTINEL_GPUS` default 1,3,4, chunked, passes ≤ 115 min. `bioassess_r3_cpu_queue_10.sh` replaces `bioassess_r3_cpu_queue.sh`, in this order: (a) wait until no earlier MEMLMc step is running; (b) the French inputs; (c) the MEMLMc probe, resumed (finished units skip themselves, R7); (d) the UK `q1` and `w1`; (e) the F-Z French references; (f) the remaining UK tuned GBMs. `bioassess_r3_gpu_queue_10.sh` runs at most three M5 GPU loops: #7 and #10 on the F-Z pool, then the five timing runs | all four | `bash -n` |
| 9 | **The registry note of this entry** now states the lead's ruling of 2026-12-08 instead of the B2 sentence (`NOTES`, replaced by registrar _10) | `bioassess_r3_register_codepin.py`, `_10.py` | — |

## What runs under this entry before G4 (the lead may stop any of it)

1. `bioassess_f_extract_inputs.py`, then `bioassess_f_fdev.py design --form inputs` (CPU, minutes).
2. **Timing runs on UK rows** for #1, #2, #3, #4′ and #9 (`ma --track F-A --recipe … --time-only 2`). §9.1 fixes each
   configuration's chunk length from a timing run on UK rows before any validation number. Each run logs only seconds
   per epoch. GPU, minutes each.
3. **F-Z fits of #7 and #10 on the UK allowed rows** (the F-Z pool, `ftrack.training_ids`). GPU, about 0.5 GPU-h each,
   inside the 70 GPU-h G10 line. Their French development predictions follow G4, unscored.
4. **F-Z references on French development rows** (UK-trained; unscored until G4): the simple baselines, WA-PLS2,
   kNN-MAT, the computed-index regressions, RF / LightGBM / `lgbm_full_tuned` on [community], `coords` and `nocoords`,
   `lgbm_full_tuned_2a` (`coords`, `nocoords`) and the B1 members of #8. CPU, within the lead's CPU rules, in the G10
   ledger.

None of these produces a candidate validation number. No French label is read before G4.

## Not yet implemented (next entry; the G5 gate stays closed until each has stored predictions)

Delivered-index regressions for F-A / F-T (I2M2, IBGN, the "équivalent" and large-river indices; IBD and IPS of the
attached diatom operation), multi-output RF, region descriptors and the region-offset model (item 9, also needed for
G7), the auxiliary out-of-fold variant, the diatom-trained and two-assemblage variants of WA-PLS2 / kNN-MAT, bio.infer on
French taxa, MEMLM / MEMLMc from the authors' code on the French design (confirmatory cells only), the item-7 baseline
ensembles, the French matched controls `fxr_noset` / `fxr_swap`, and the variant-selection rule (asked of the lead on
2026-12-08).

## Open questions to the lead

1. **TabPFN v2** (deferred): does the user's decision cover it? Until then it stays in every required reference list.
2. **The protocol's label sentence** "TabPFN-2.5 and later releases were public and were not compared (licence)" (§8,
   TabPFN version policy). Under T-3 no claim mentions TabPFN-2.5 / 3.5. Proposal: keep a disclosure, with the reason
   changed to the decision of 2026-12-08. Or drop it if T-3 means that.
3. **The variant-selection protocol** for the French comparators (message of 2026-12-08).

## Tests and pinned files

**Tests** (2026-12-08, `nice -n 15`, 4 threads; one run of the eleven M5-F test files on the staging copy of this
entry, before it was copied in): **169 passed**. That covers `test_bioassess_f_fdev_runner.py` (11, new) and
`test_bioassess_f_ukdev.py` (21; one new, one changed). The targeted files were run again in the repository after the
copy (see the report).

| File | sha256 |
|---|---|
| `scripts/data/bioassess_f_extract_inputs.py` | `ba82d806f9c8cda4b971c14cf4614ade314e7d52ff2d0d32ee4c880c53563376` |
| `scripts/eval/bioassess_f_fdev.py` | `33fcc4bc1eeecc5300582629143fd152af5dc6db5bff324326eaafc8c05b698a` |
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
| `sentinel/models/bioassess/fdesign.py` | `bf06c00e94a511fa5c6fa191f1b8a5e20c77dfff4eb655e8ce27c7c92c64a662` |
| `sentinel/models/bioassess/fdev.py` | `319af6857b4cb92b522b7228c652edb5902d49c40b28ae4f98b917d21e39da51` |
| `sentinel/models/bioassess/features.py` | `73840717838093739ff39fa23bb7df5650768cc25b3d817c097065c023e404dc` |
| `sentinel/models/bioassess/fevents.py` | `04473be0f1db60433882a1b4fa59ec25aef19c7ce2bfab091e47ec4a65f1c4bd` |
| `sentinel/models/bioassess/ffrance.py` | `b8bb21e00fcec6577fbd2ae52eb283195d0e6067b6dc593e96851daaefbb57b1` |
| `sentinel/models/bioassess/flabels.py` | `3b70020d0af2907891b24ceff409c104b452f7659cdeada266c1c431a153a4f4` |
| `sentinel/models/bioassess/fledger.py` | `9a17b6adb1b38eb2f6572d1954a68229c7b9ede041c664a279513b1dc9fcbc4d` |
| `sentinel/models/bioassess/fnext.py` | `2012c9375d92ff560f44c8bba633d5b9ab73a52cb2b4deafbdc4b942d57bf497` |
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
| `tests/test_bioassess_f_fdev_runner.py` | `f73ff8d227e71b6f3acb1f6eda34501b70df2ef6d69688269108607aebdfc113` |
| `docs/preregistration/bioassess_f_protocol.md` | `480c765fb3f783b2d441f6aaeec6e6d263d42b9ccf15b2515fe23f9ef1ef099e` |
| `docs/preregistration/bioassess_f_lead_rulings.md` | `8d96e3c04ccf4c7beb0e22beff5c6733a50a079140219a9420431bbeecefb3bf` |
| `docs/preregistration/bioassess_f_comparators.md` | `05f69f35dda19354d2dae7cc6b5f5839d4f79368aab8f31893bf5341f5e2cbad` |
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
| `$RUNS/bioassess/f_track/ukdev/design.pkl` | `eb2cf3d78471825aed15ffdb0a1339261000ac509a783013f2dd40d13188ea27` |
| `$RUNS/bioassess/f_track/ukdev/folds.json` | `69a18764f685525b19e2b96c17c97dafad1723731c20d606a8dea3d2810bd54c` |
| `$RUNS/bioassess/round3/memlmc_authors/run_memlmc_authors.py` | `42fcfca725fefcd525221783d245ba01949ed40b6b87e1b716e6274de1a8a6d3` |
| `$RUNS/bioassess/round3/memlmc_authors/runner_edits.json` | `c81c34cfd51718a6ea2c04f12806d0d98bfdda98977204c81d5e106758cd3332` |
| `$DATA/raw/memlm_zenodo_13138593/MEMLM-v1.0.0.zip` | `b6c55497857449b0a6d38f6d75b751b77bff7f1ce6cc75d36f1384f32728dd42` |
