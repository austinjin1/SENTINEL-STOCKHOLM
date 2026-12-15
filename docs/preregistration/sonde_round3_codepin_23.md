# SENTINEL-Sonde (M1): round-3 code-pin entry 23 (pre-review, P3-1)

Written 2026-12-14 19:54:01 EST by `scripts/data/sonde_r3_codepin.py` (M1 workstream, AI-assisted). Registered with `extra.pre_review = true`; development runs check it through `guard.require_development`. The lead's review runs in parallel; nothing final runs before the lead stamps a code freeze (S5, P3-1 step 5).

Note: Lead-approved 2026-12-15 (entry 22 stamped cb0a4019c163; ruling 59ef15b99591): GBM-hourly scheduling only, no change to what is fitted. scripts/train/sonde_r3_cv.py: (1) per-fold CPU build cache (gbm_cache_key/_load/_save under RUN/gbm_build_cache). The key covers the fold, the folds sha, the snapshot sha, the hourly listing sha, the governing code-pin row, the sha of that row's verify pins and the sha of 6 build-path code files. Writes are atomic (tmp + os.replace, payload then record) under an exclusive flock, reads under a shared one. Any key or payload (size, sha256) mismatch is refused with SystemExit. Nothing is written below 150 GB free. The F10 snapshot gate and the folds-row check now run in phase_gbm before the cache, cached or not. (2) Start-room rule (r3_start_clock): the room a new booster needs is 1.5 x the longest booster THIS process fitted (40 min before its first). Booster times loaded from the store no longer count, so one 61-min booster in the fold-2 store (q20) no longer limits every later process to about one booster per segment. The 115-min process limit, the 119-min abort of a running booster and the 105-min forecast start are gbm_resume's (stamped) and unchanged, so a fitting segment still ends within 2 h. Tests: tests/test_sonde_r3_gbm_sched.py (4), all failing on entry 22. All 19 booster keys of a unit (hashes of feature matrix, labels, columns, params, seed) and the fit/ES row hashes are identical with and without the cache (inputs compared, not boosters: GPU nondeterminism). Also tested: keying, atomicity, refusal, the free-space floor, the room rule, and phase_gbm building once then reading the cache with both gates run. tests/test_sonde_r3_gbm_units.py fakes extended (assertions unchanged). 168 round-3 tests pass. Not addressed: the forecast step (predict_all) has no time budget in the stamped GBM phase; fold-1 segment 7 has been in it for more than 4 h.

## 1. Round-3 code (every file of the guard's globs, plus the listed round-3 scripts)

| File | sha256 |
|---|---|
| `scripts/data/draw_sonde_ea_split.py` | `ad20c842e0978eda7da48c228a5dc24c3ff1677a0d8c868036606af1205a63c9` |
| `scripts/data/pull_sonde_iv_round3.py` | `aac5a19f2eb5026a06926c60696e1bb22a6d246e8dc7faae06548ad5b413be3a` |
| `scripts/data/sonde_r3_codepin.py` | `51172c626dd360c0162c5428804a4723cb448460394ab8b07db153db46c28a0f` |
| `scripts/data/sonde_r3_tier_manifest.py` | `d5c6df1841b3398a6a0ae00ee366a8870f6869254dd0b0462b5db8a8a1f69174` |
| `scripts/eval/sonde_d5_retro_runlog_20261208.py` | `830d58ccfe72dd26218e00c5f689d5e33b57a22eb13888aa121f79ce1a832928` |
| `scripts/eval/sonde_step1_bootstrap_20261114.py` | `9659b7d61a12803ee1ed9e19b3fafcf959747201f943865a32ed2cee484ba980` |
| `scripts/train/sonde_r3_cv.py` | `ac8385aed9b194375990a12e24cfdc6db862f5ec36c84be458507d6ffbbfb5be` |
| `scripts/train/sonde_r3_launch.py` | `4ce8c73774e540e791c00093fdd5fe2c0c7d81026e4e19fc6c9b5b9ee2cab797` |
| `scripts/train/sonde_r3_r1_gpu_check.py` | `bfc01e7514a4b5cf6dc247651b7fac9a3544faeba5f5b352144812d61f42ae28` |
| `scripts/train/sonde_r3_rnh_equiv.py` | `909040e46a7d6129a8353a0382634a14bec223e7003f1c8931f39a2f0116407c` |
| `scripts/train/sonde_r3_step1_gbm_rowfix.py` | `32624a843dcc2855e0da1583e82d3613530e0da6f2b6bd072c12c62b026d81ae` |
| `sentinel/models/sonde_r3/__init__.py` | `d0060cc870354c81d99659cffae418bc2bc6e290e8236582b01eacfc8f403303` |
| `sentinel/models/sonde_r3/chronos_h3.py` | `e0ff2a2deccc1e59c68eb1f186d1a374e67c0c292f9ee5b25878110aee6405b8` |
| `sentinel/models/sonde_r3/ensemble_h3.py` | `a3c0a50a2d5f43c16507f62a3e0644896df1e861c054ac28b3f41614ab8af55a` |
| `sentinel/models/sonde_r3/folds_r3.py` | `0eda05d4bfd4872caeb23c28ce398bc84d8aa918b5729d9cf40190009191c606` |
| `sentinel/models/sonde_r3/gbm_hourly.py` | `debd07a5e80dd47b336b44314153afe6b82ae6fcdff3ad56bee70715c0f392c8` |
| `sentinel/models/sonde_r3/guard.py` | `0d4261b55cb226008dd572b2583b1539dbcad57ec5c96f8cfe1afae14c7929a3` |
| `sentinel/models/sonde_r3/hx_data.py` | `bf1a5caf8c06aea65751d99481407817c91a1c3f0d4d6a14e9f115ddeb35df19` |
| `sentinel/models/sonde_r3/mf2lstm_ref.py` | `2a0c4fa69efaf26e76b09c8c7a12ae4edf4380bb9cd6c6f82e8cc10c24dce1da` |
| `sentinel/models/sonde_r3/nets_hx.py` | `04a30e16cc5f050d705f9e978e13f6e914c9bbc7c215623089e0589fbfa8f6ad` |
| `sentinel/models/sonde_r3/padron.py` | `9f016c37266ea55a9998ac5f7073dd717b3021b876dc38489f67ae65f4da799e` |
| `sentinel/models/sonde_r3/score_h3.py` | `101eda14f03c274002a1ee56150bacc40051eaed0bb5d2f09d8e0f4bcb968ad4` |
| `sentinel/models/sonde_r3/sensor_mask.py` | `0d87538f8db06122f5c9da157d89bbfa2f1fb08e91bc23aa25a709b721393801` |
| `sentinel/models/sonde_r3/templates.py` | `aa87d82ce5ad1c5ebdaffd300bb1af470c255312f135ee72b13f8440facd8ec6` |
| `sentinel/models/sonde_r3/train_hx.py` | `0b7d91877187cbb3dbf1c39a159ad756c8a11301356608517a716793412ef64e` |
| `tests/test_sonde_r3_chronos.py` | `b70002efcee260c94110f8363561f60515b90b393f8a5cbdeb8fc25bf4864574` |
| `tests/test_sonde_r3_chronos_assembly.py` | `ef2120aa6b4e7cf6165657d21522854e2af5d7c1eebba23a42bf1a226b5ddfcb` |
| `tests/test_sonde_r3_chronos_sites.py` | `9796c9a42268415da12cc7d77a821cf9e6002ea2685d012933b1eebf79a52b64` |
| `tests/test_sonde_r3_chronos_weights.py` | `35410c9c9b27e4101ef6142031eddae4da433b9e4400be1af926a9f4161bd4ed` |
| `tests/test_sonde_r3_cv.py` | `becb472f08995039526593d4b19b2e7fcd3606019699e3e7881f52405ee48112` |
| `tests/test_sonde_r3_ensemble.py` | `61caf03330daf623b74d0d209f34c10f045fe05b6889857d49613e50d158d137` |
| `tests/test_sonde_r3_gbm.py` | `6d321c8f86207cebaa97d35c388da53476008d086d0394dc31e269887dbb1242` |
| `tests/test_sonde_r3_gbm_sched.py` | `8b39eec31845d58f8ae1b302c120cc690d0fc8edd2263ef69b34fd2a5e2e9e1a` |
| `tests/test_sonde_r3_gbm_units.py` | `dd4740b536abd1e475f8f6198c14725aa01340b3cae7bfe5197d4f227f982c66` |
| `tests/test_sonde_r3_guard.py` | `92cd230f135956bc69b35b7ae852210595ada94c8ec3cec96352c1ec1da2b1f8` |
| `tests/test_sonde_r3_loss_exact.py` | `8006a5c793c5deea9f04a6d8b52e40df9482186bbaeae4b770d6ce13310774be` |
| `tests/test_sonde_r3_mf2lstm.py` | `e91984c0d24aa212ad6163e76a90df7c220f125df7c3a9d179f78233c5674252` |
| `tests/test_sonde_r3_nets.py` | `ac056e3e8a4971357b1c0239cef649e137b4960b53db0c9c6a7cdba721851652` |
| `tests/test_sonde_r3_padron.py` | `0db38f4792389827cf2a7523b75ee2ad80b022f2884a5d31c8d6cf438bc6c32f` |
| `tests/test_sonde_r3_prefetch.py` | `24a2da9bbdf04393599aaf58121dedf6ab82d3fb9adfe308920102448faeb5f1` |
| `tests/test_sonde_r3_resume.py` | `48d1e64c76e92ab2dcca9ec7510952a8e4cd828414e1ffc9019295e3fec39b59` |
| `tests/test_sonde_r3_review_fixes.py` | `fa47ccb6a1e1fa5971271c621db69f15cf9a07362ea65da799ddd5b608e81c5b` |
| `tests/test_sonde_r3_score.py` | `2f6806ee8d956d457b6555b6a7eb6b2575bff283841966c31bc7eb888f3e11f8` |
| `tests/test_sonde_r3_sensor_mask.py` | `76a84e45973c01a874eb9b220b2e98b9cd2b6ba190506be3f89b73a668e7e281` |
| `tests/test_sonde_r3_templates.py` | `73e9fd0fb9ef050d4ad5c4e97caea4c3abbe0a85532e04e8dbad17110534fb62` |

## 2. Data read by this entry's runs

| Data | sha256 |
|---|---|
| `sentinel_runs/sonde/v2_step1/pred_hf.npz` | `c248f4be59a3fdc7e10b18605c32bc8c329971c651327689720ead823d596201` |
| `sentinel_runs/sonde/v2_step1/gbm_boosters/ (content aggregate)` | `e1f65756faab30b3ca30f2872463e773fcecfcf0772508fdb841ae0c98e6bad6 (234 files)` |
| `processed/forcings_daily/forcings_daily.parquet (gridMET; sha256)` | `cfbb6437bd1446609fb1daeb51a78c611bd4ce496c2083573ce94839d33cbe30` |
| `sentinel_runs/sonde/round3/env/pip_freeze_after_pyfc.txt (sentinel_nh freeze record, R1)` | `d9ff309314e166b4b1fb0760df3e101efbfe86a8bd571ce6b4a5b5b84a898aff` |
| `processed/sites/sites.parquet (site registry)` | `0e2800716c4447ff53094f7100f045d3d0f1d81046da7accf216ca3978fd3a44` |
| `raw/usgs_dv/dv_series_catalog.parquet (F7 sensor identity; sha256)` | `8427ef3d39e7171b053f8d10452adbeee42737ebbd449795fc9aa80e4524f9f7` |
| `processed/catchment/streamcat_sites.parquet (catchment statics)` | `b6886581a7564163fec000edc7326ac80514079c20df38ac9a0656989b789d6d` |
| `manifests/sonde_hourly_round3.json (round-3 snapshot, after finalize)` | `a665b8717711c8c1347c531ffe22f16b3690373c64f8810140500a241be5aeb8` |
| `processed/gefs_points/MANIFEST_extract.json` | `a0a23209239c3b9f445ac2fbe56fb203b7752ebd1492f5d3582115caf32df50f` |
| `hf_cache amazon/chronos-2 refs/main` | `24c13bbcc08dc448034975cf6db4e0a0741e0cf77db9eedcbdb4c8f4b7fe551a` |
| `hf_cache amazon/chronos-2 snapshot config.json` | `ef1143bfdc9c0376d9a056eefca46cb4b1ec3d0ffacd541ff56feb40fb708031` |
| `hf_cache amazon/chronos-2 snapshot model.safetensors` | `ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42` |
| `processed/sonde_hourly_round3/site_list.json` | `edb1ad698b079df9ebbd7043587c3a6d4d1074a24671fcfa8e9b753331912180` |
| `docs/preregistration/sonde_ea_split.json` | `a8297724b2c8328f50d35832d3499a01388b2ba5ebbf320cd394a52a6d3a0a75` |
| `sentinel_runs/sonde/round3/tier_manifests/ (D-10, train/val-role non-reserved files; aggregate)` | `e0669dd4771e153ae06e9d859ff5914b50aa853b96331d411a34372c510cb93c (2 files)` |
| `sentinel_runs/sonde/round3/folds.json` | `6b1f9fcad0ffb37766c5f4891802caa47b99f8234315ca25375194942651bd34` |
| `docs/plans/round3/M1_comparator_table.md (declared before any result; 0444)` | `b84aab60dc00f64026745adb8b597cc070c200654e803b9b9ecaf86a99ee9e64` |
| `conda env sentinel2 (the interpreter of every M1 run): pip freeze sha256` | `19a9cedf1a9621b921757ba4325ad098ea1d930e1ac34286e1d7b65fadba4c67` |
| `conda env sentinel_nh (neuralhydrology, pytorch_forecasting): pip freeze sha256` | `d9ff309314e166b4b1fb0760df3e101efbfe86a8bd571ce6b4a5b5b84a898aff` |

## 3. Dependency table (executed, not edited by round 3)

| File | sha256 |
|---|---|
| `v2_code_snapshot_sha256 (22 files, stamp 00643e95cffb)` | `12bf70d85d17d44c518d5bb13574d09e3beb6ea2ef8b60b197b6f170882a1f4a` |
| `scripts/train/sonde_v2_counts.py` | `9b660f8f70c4cf40d6beb8e592f79093c019fe96591bb5506400bee4a944d88f` |
| `scripts/train/sonde_v2_cv.py` | `1077a839b89736d6d23a1ac3ccf7d84fb5b5bc485d4c233e721628dfc8ee3d66` |
| `scripts/train/sonde_v2_gbm_timing.py` | `193f0439f742eecf50c984028f6a72188168b74d116f0144dcaf591eb8814f50` |
| `scripts/train/sonde_v2_smoke.py` | `bd885d4761a3a89939e4df27ee21d6b6fe84a636e0f7a5fc202e5cde06c3a95f` |
| `scripts/train/sonde_v2_step1.py` | `baef381be2d212ed0e610bec5f05143001585ef0e56da097cfa54470e7f05704` |
| `sentinel/models/sonde_v2/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `sentinel/models/sonde_v2/chronos_cov.py` | `47f79a1142ad133c635adbee2cac4544e0d5a59ce3f21c3f63bf6373905d33e3` |
| `sentinel/models/sonde_v2/data_v2.py` | `a54fa37eeea1a8d969740e439a35f49b468c2ccd07cc09d4c26aa0c59e841d3a` |
| `sentinel/models/sonde_v2/declared.py` | `b2079072b81b995d4ac4e1c6b7c43ea48b702c24a810d1611d3f8ad5c038d3df` |
| `sentinel/models/sonde_v2/ensemble.py` | `83963935baaf03d80d5a8669d9e9abbc3d255e973075b31250a32bde2fcdd497` |
| `sentinel/models/sonde_v2/gbm_nwp.py` | `2ce2ca461d4cdb58618f7b3dbfe27a5e8bc414747f4889249e94491591c2d3e9` |
| `sentinel/models/sonde_v2/gbm_resume.py` | `392d03da0d447d8b46d19b45484c75958ff65a4694b114bdc3da59220c1f9c91` |
| `sentinel/models/sonde_v2/gpu_entry.py` | `0852c56aa763e507496e7014686d50689eac6cca8c335f68b7831522d5017e1b` |
| `sentinel/models/sonde_v2/hourly.py` | `a76fd98bbf624d833ab1b58cf9703ac9b87d28e79328b2c384107cdf9036a58b` |
| `sentinel/models/sonde_v2/nets.py` | `15e3bb7c12e6eed85481d54108b827ab822c6826e88d3094f01e0352d5190254` |
| `sentinel/models/sonde_v2/nwp.py` | `922881b06b2477ee1a2494c524b72366f0db5aa5bf8d49d4f386bc7bbe8d3834` |
| `sentinel/models/sonde_v2/parity.py` | `21c84591183c4624560cd546a9ae693e260e597dadc33505cb1eb781feffb8fb` |
| `sentinel/models/sonde_v2/physics_features.py` | `e46ca5116af51a49826bdfe44ece765369cebdfe99367e3b0345d0429d34b36c` |
| `sentinel/models/sonde_v2/prep.py` | `cf34b936dd1b2eb3460517f56afffb29c1386a5980514d157bac12d8e2add605` |
| `sentinel/models/sonde_v2/products.py` | `d881f63e9df252e5f8bc2727869573c3509218fb8d9c313d39ec137e69b25d5f` |
| `sentinel/models/sonde_v2/train_v2.py` | `d08b084a3a5517510b1909d8ada0d3368bddce92e2fc434aa302170d0a0f2781` |
| `tests/test_sonde_v2.py` | `95279c81f5d090de29adc2036318791dded11614d53375ab50b48208f620a93f` |
| `docs/preregistration/sonde_split.json` | `fd4bb14fe7304d05310e286e9aced22675fd6d07aa4dcac6415ed039a1e06a80` |
| `sentinel/__init__.py` | `c56348c43d5fc13068b63471b47901b374fbff7db2ae6c4051f9ae65555d7071` |
| `sentinel/core/__init__.py` | `f22e86820ef1289b477789d882178801a63d8e336e74ac17bfaa27a0ef4ed8c0` |
| `sentinel/core/gpu.py` | `2a10c92c2c19f720849b022f9a86cfb897f73e98dddfbf24a301ee12d84fa1de` |
| `sentinel/core/manifest.py` | `0c78483b85486862bc394e95a4825a7b0a307e32757b074a158a8e136404f8ad` |
| `sentinel/core/paths.py` | `9bbe6f726dfdd9d3879331de3b976c5780bb0bb27814fb48fd9171b8a6de20f3` |
| `sentinel/core/registry.py` | `8e1f1733a546b30189335403e3acfc61c9637301195c94f06dd17582a73605f7` |
| `sentinel/core/runlog.py` | `e31ef200946e35b5919691f1352c811eefdf35ad0a4232ec94280f69af087720` |
| `sentinel/data/__init__.py` | `f22e86820ef1289b477789d882178801a63d8e336e74ac17bfaa27a0ef4ed8c0` |
| `sentinel/data/reserved.py` | `2ff9a4bf2e62d65db1f9a34198efd9b06b6b8e9ae25982d7928ae37a63eee1ae` |
| `sentinel/data/sonde_daily.py` | `0f696bee0f6d41ec05a243d4788c82b816e5e5b6819f3a04062274b298ad0079` |
| `sentinel/data/sonde_hourly.py` | `688fcc2fb8d098f6b0447a8dc33db5078e374bb7ea4327bc4d9b106230bf19d6` |
| `sentinel/data/sonde_splits.py` | `73634db89768b6f75f07eac01d885714986d24809c61b41bc7bfdfb8df5c83a9` |
| `sentinel/data/sources/__init__.py` | `f22e86820ef1289b477789d882178801a63d8e336e74ac17bfaa27a0ef4ed8c0` |
| `sentinel/data/sources/usgs_legacy.py` | `bf3a882a2a89eec023d7ea5c12cc423c3f0ec86d0677071268580d518b566a4f` |
| `sentinel/eval/__init__.py` | `f22e86820ef1289b477789d882178801a63d8e336e74ac17bfaa27a0ef4ed8c0` |
| `sentinel/eval/metrics.py` | `02882bad06cedbec6dbac9c6f4b2c49920a0eb6d64bab8a0bddf4ba6fd1dd89d` |
| `sentinel/eval/splits.py` | `e94122c909a2ae9afa8b04c9165d50fed95d94f830e72cc7cd65b1208f7dbb95` |
| `sentinel/models/__init__.py` | `f22e86820ef1289b477789d882178801a63d8e336e74ac17bfaa27a0ef4ed8c0` |
| `sentinel/models/baselines/__init__.py` | `f22e86820ef1289b477789d882178801a63d8e336e74ac17bfaa27a0ef4ed8c0` |
| `sentinel/models/baselines/sonde_baselines.py` | `bea0955d80a49eec942e5e3b7210a0b916f33b1b71ccea8629c8a747cb14b89d` |
| `sentinel/models/hydromet/__init__.py` | `382946932fc8af7d9bef62bf91276b03e01f5629d6958d86b9a28cc24c0915cd` |
| `sentinel/models/hydromet/physics.py` | `6eab5a085fa7a9bedbf0b596df9398c80153ce9d8eac4cd2d9cbc741b4892333` |
| `sentinel/models/sonde/__init__.py` | `f22e86820ef1289b477789d882178801a63d8e336e74ac17bfaa27a0ef4ed8c0` |
| `sentinel/models/sonde/chronos.py` | `4f3a4cf54bc499aa62278f50a70f6be588930e580db5fe02f1e0228917021d1f` |
| `sentinel/models/sonde/chronos_ft.py` | `7a8079a1017f50abf243a8a8a355758d7c89d4665a41023136c117b9f654ea85` |
| `sentinel/models/sonde/common.py` | `38524bf14e43f0e8b4679389499269948eb34cf459c1b92d140ba9dd1a2a6281` |
| `sentinel/models/sonde/data.py` | `40f0226c35aef908af08a6d9978069e18ca3abb491d405a47e14e28b6d31fecd` |
| `sentinel/models/sonde/evaluate.py` | `bbad1531cda47b772183d62e5c411cccb60b6e8263824e7da3055f71a029899a` |
| `sentinel/models/sonde/features.py` | `00914e31af524659ab43014f534d10938642a4d1729d438b79eda8a7571d7b7f` |
| `sentinel/models/sonde/gbm.py` | `3ded64d5623e8d28d71b120657cd1fee707f96fae8b0449c1a5f4de195487df5` |
| `sentinel/models/sonde/gpu_budget.py` | `6cd3f80f57fa8ef48a4afff4842b6cfba61be557565f5524e215489edfa2a30b` |
| `sentinel/models/sonde/guard.py` | `d6d794f648bb56fd7692d397b155673d7885086452fec982ca9c913b8023bc02` |
| `sentinel/models/sonde/lstm.py` | `ce5c5734dd60de2ebee3edd9636e795ac0b1492ada51e40a5475437812a2cb55` |
| `sentinel/models/sonde/runner.py` | `28a1ba006b88c114a05145406251276ddcd85dfe13cbf85f8c62328036bf5ea4` |

## 4. Third-party code run from outside `sentinel2` (imported read-only, never edited)

| Package | sha256 / version |
|---|---|
| `sentinel_nh: neuralhydrology (installed package, *.py)` | `2a3bf9843d1dce75c369ccaec4647ba483c403da89b55470f35f068a8017d827 (71 files)` |
| `sentinel_nh: pytorch_forecasting (installed package, *.py)` | `11d33b852611d12a7e98196e50891910b46bbbfbb47454e3ba872f983254a6f5 (176 files)` |
| `vendor: eduardoAcunaEspinoza/Hy2DL src (*.py)` | `307de8bdd62ad5e5d6a4161de78ae708e0a2d284bc0cc1ec8d62d76cf5bbd41c (48 files)` |
| `sentinel_nh: neuralhydrology version` | `1.13.0` |
| `sentinel_nh: pytorch_forecasting version` | `1.8.0` |
| `vendor: eduardoAcunaEspinoza/Hy2DL commit` | `d328bcb973c4234d56fbce6c2ac9077f9734b27f` |
