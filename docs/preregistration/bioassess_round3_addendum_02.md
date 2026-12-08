# SENTINEL-Biota (registry `bioassess`): round-3 code-pin entry addendum_02 (pre-review, additive)

**Status.**
- This is a code-pin entry under rulings part 3, P3-1, registered with `extra.pre_review = true` from
  `scripts/eval/bioassess_r3_register_codepin_02.py`. It is **not stamped**.
- **It is additive.** Every file of addendum_01 (row `2e4243ce5ea0`) is pinned here at its unchanged hash, so the UK
  comparator workers keep running under addendum_01. This entry adds the TabPFN-2.5 / 3.5 comparator plumbing and
  the MEMLMc cost probe.
- Nothing becomes final before the review passes and the lead stamps the entry.
- **Stamp ruling B2 stands:** no candidate validation number before the TabPFN-2.5 / 3.5 comparators can run.

**Governed by:**
- amendment rev 2 and the route file;
- stamp rulings B1–B8;
- rulings part 3;
- the lead's rulings of 2026-12-07 evening: B8 approved; "Measure MEMLMc under addendum_02 and report its cost before
  any candidate number"; GPUs 6–7 may be borrowed while B2 blocks M5.

Where this entry differs from any of them, they govern.

## 1. TabPFN-2.5 / 3.5 comparators (amendment §6.1; B1 / B2)

| Item | Code | Tests |
|---|---|---|
| Unit inputs are **exactly the stamped TabPFN v2 comparator's inputs** (same featurizer, same labelled invertebrate rows, same seeded source × region stratified subsample); only the context size differs | `fnext.unit_inputs` | `test_unit_inputs_equal_the_v2_comparator_inputs_at_its_context`: at context 6,000 the arrays equal what `fdev.fit_predict` hands TabPFN v2 |
| Context per release, by a rule fixed here before the test (below) | `fnext.choose_context`, `CONTEXT_GRID`, `VRAM_LIMIT_MB`, `UNIT_SECONDS_LIMIT` | `test_context_rule_…` |
| sentinel2 driver: `weights`, `vram-export`, `vram`, `export`, `run`, `import`. Every stage runs under a code-pin entry; the parity count is checked at export | `scripts/eval/bioassess_r3_tabpfn_next.py` | `test_names_and_paths_match_the_uk_runner`, `test_worker_is_isolated_…` |
| `tabpfn_r3` worker: offline, local weights only, `python -I`, nothing imported from `sentinel`, no score computed, no credential read (`TABPFN_TOKEN` is removed from its environment) | `scripts/eval/bioassess_r3_tabpfn_next_worker.py` | `test_worker_is_isolated_…` (static) |

**Settings:**
- `n_estimators="auto"`, the release's own default read from its checkpoint (v2 used its default, 8);
- `ignore_pretraining_limits=True`, float32 inputs and prediction chunks of 1,000, all as for the v2 comparator;
- `random_state` = the seed (0 on development).

The input variants are [community], `coords` and `nocoords`, named as for v2.

**Weights:**
- `$DATA/models/tabpfn_nc/tabpfn-v2.5-regressor-v2.5_default.ckpt` (Hugging Face `Prior-Labs/tabpfn_2_5`, revision
  `6c45f3a6`);
- `$DATA/models/tabpfn_nc/tabpfn-v3.5-20260909.safetensors` (`Prior-Labs/tabpfn_3_5`, revision `06bf2ba3`).

The lead downloads them; the user accepts the licences. The `weights` stage records both sha256 in a registry row
before any use.

A local `model_path` loads without any download or licence call: `tabpfn` 10.2.0 calls `ensure_license_accepted`
only inside `_download_model`, which is reached only when the file is absent.

**VRAM test and context rule. This is fixed now, before any test runs.**
1. **Unit.** The largest UK unit: the area × F-Z primary target with the most labelled invertebrate training rows,
   variant `coords` (the widest input).
2. **Grid.** Contexts {6,000; 10,000; 20,000; 30,000; 40,000; 50,000}, ascending. The grid stops at the first point
   that already holds every labelled row, and at the first failure.
3. **Measurement.** Fit + predict of that unit's pseudo-test rows on one RTX 2080 Ti (GPU 6 or 7, through the lock
   helper). It records seconds and peak VRAM. **No score is computed.**
4. **Rule.** The release's context is the largest grid point that ran without error at peak VRAM ≤ 10,000 MB and
   in ≤ 900 s. If none passes, there is no context and the lead rules; there is no silent fallback.
5. **Scope.** The context applies to every unit of that release, UK and French. Where a labelled pool is larger, the
   seeded stratified subsample applies. That is the method's limit, disclosed, and under A4 the only allowed
   comparator row cap.

**Plumbing check, done before this entry.**
- Run on GPU 6, through the lock helper, with the permissive TabPFN v2 weights standing in and **synthetic data only**.
- `vram` and `run` completed: contexts 500 and 2,000, 1,500 test rows, about 12 s per unit, peak 0.44–0.75 GB. The
  predictions were finite.
- No UK or French row was used.

## 2. MEMLMc cost probe (amendment §3.3 cost gate; lead ruling of 2026-12-07)

| Item | Code |
|---|---|
| Isolated runner generated from the archive (Zenodo 13138593 v1.0.0, sha256 `b6c55497…`). `make_sents`, `glove_dic`, `make_com_emb`, `wf_m` and `three_models` are copied **verbatim by AST source segment** from `run.ipynb` code cell 0 | `scripts/eval/bioassess_r3_memlmc_probe.py build-runner` → `$RUNS/bioassess/round3/memlmc_authors/run_memlmc_authors.py` (pinned below) |
| Probe stages: `prepare`, `unit glove\|final\|k0..k4`, `combine`, `report`. Each unit is one process, `python -I -B`, CPU only, 6 threads | same script |
| Test: the five functions are verbatim except the two edits below; the runner imports nothing from `sentinel` | `test_memlmc_runner_copies_the_archive_functions_verbatim_…` |

**Published settings, taken from the archive's own run cells** (`run.ipynb` code cells 4–5, the calls that produced
the paper's results):
- `emb_method='plus'` (the GloVe embedding ⊕ the abundance matrix);
- `no_components=256`, `num_epochs=10000`, `glove_abuna=True` (abundance-weighted co-occurrence);
- AdamW (lr 0.001) with the `wf_m` weighting (xmax 2, α 0.75);
- the community embedding is the unweighted mean of the present taxa's vectors;
- `three_models` (RF, extra trees, LightGBM, 1,000 trees each) and the linear stacker on 5-fold out-of-fold
  predictions (`stack=True`), as in the MEMLM probe.

**Disclosure.** The comparator table's line of 2026-11-12 recorded "GloVe, 256 dimensions, 1,000 epochs" from the
paper's text. The archive runs 10,000 epochs. Amendment §3.3 says "run from the same archive at its published
settings", so the archive's value is used. GloVe on about 200 taxa costs seconds to minutes, so this choice does not
drive the cost.

**Documented edits and choices** (`runner_edits.json`):
1. `random_state = random.seed(random_no)` becomes `random_state = random_no`, as in the MEMLM probe;
2. `n_jobs=-2` becomes `n_jobs=THREADS` (≤ 6, A8);
3. `recon=False`. The archive's reconstruction path wraps each model in the uq360 meta-model, which adds intervals
   only; the point prediction is the base model's. So the archive's `make_predict` / `to_stack_2` path is used;
4. **GloVe is trained on the training rows only.** Test rows are embedded with the training vectors, as in the
   archive's reconstruction path, where the cores never enter the co-occurrence matrix;
5. **The two count descriptors of the shared [community] block** (comparator table §1) follow the abundance block, as
   for our MEMLM. GloVe's vocabulary is the taxa only;
6. CPU only (`CUDA_VISIBLE_DEVICES=""`). The archive's `.to(device)` calls do not reassign their tensors, so its GloVe
   ran on CPU too.

**What runs.** One UK-design fold, the MEMLM probe's (ANGLIAN - NORTHERN), on `ph__pm30d`, the largest labelled pool:
- `glove`, then the six tree units, then `combine`;
- the cost is extrapolated to all cells with the MEMLM measurement's n^1.45 scaling;
- the probe needs one free CPU slot (A8: ≤ 4 concurrent M5 CPU jobs).

The cost goes to the lead **before any candidate number**. The predictions are stored for the record and never
scored here.

**Synthetic smoke run, done before this entry:** 300 training rows and 15 taxa, GloVe 30 epochs, all seven units and
the stacker; finite features and predictions (§5). No UK or French row was used.

## 3. What runs under this entry

1. **When the lead reports the weights:** `weights`; then `vram-export` and `vram` for 2.5 and for 3.5 (GPU 6 / 7);
   then `export`, `run` and `import` on the UK design (19 areas × 6 targets × 3 variants per release).
2. **When a CPU slot frees:** the MEMLMc probe.

**Not under this entry:**
- any BioSet-MA fit or score (B2);
- the comparator-table change that lets the UK `table` stage read `tabpfn25__*` / `tabpfn35__*` (next entry, after the
  addendum_01 workers finish);
- anything French (G4).

## 4. Not pinned yet

- The UK `table` change above, then the opening of the candidate stages once B2 is met.
- The French development runner after G4, with the pool-prevalence and auxiliary out-of-fold variants, the `ens_f`
  member rule (#2 / #3) and `fxr_*`.
- MEMLM and MEMLMc on the French design, after the lead's ruling on the MEMLMc cost.
- The look orchestration of `bioassess_f_final.py`, and the G4 materials.

## 5. Test result and pinned files

**Tests** (2026-12-08, `sentinel2`): `tests/test_bioassess_r3_next.py`, **5 passed, 0 failed**. The four addendum_01 test files are unchanged, as is the code they test (107 passed under addendum_01).

**Synthetic smoke runs, no UK or French row:**
- TabPFN worker on GPU 6: see §1.
- MEMLMc runner: 300 training rows, 15 taxa, GloVe 30 epochs. Features 300 × 273 (256 + 15 + 2), all finite; six tree units of 29–39 s each (2 threads, loaded host); stacked predictions finite.

**Pinned files.** `$RUNS` = `/home/bcheng/STOCKHOLM/sentinel_runs`, `$DATA` = `/home/bcheng/STOCKHOLM/sentinel_data`. This file's sha256 is the entry id. Every addendum_01 file keeps its addendum_01 hash.

| File | sha256 |
|---|---|
| `scripts/eval/bioassess_f_final.py` | `da44f4ea9a3cc4ed136d411f1dce7939fd7f702ed584c217f25e6fcd0195ccca` |
| `scripts/eval/bioassess_f_ukdev.py` | `857c4531594f8782aaa7cb0320904e67675d44bd860af12208605a2086231eab` |
| `scripts/eval/bioassess_r3_memlmc_probe.py` | `28aea89b71b7ce8bad6dffb8b8bc503fc1f5a45de5d82cd4426d265757129008` |
| `scripts/eval/bioassess_r3_register_codepin.py` | `4e4d7aad396e98dfd54bcc944ee88e0a20500064f64fbcff2817288170fa5f9c` |
| `scripts/eval/bioassess_r3_register_codepin_02.py` | `1df73afaff7b99b1cb97eea4594e5a21c89ee94cabba00200a87b0e004c00def` |
| `scripts/eval/bioassess_r3_tabpfn_next.py` | `1dac95f340f6cb3cf6e97fc8134f2624e3a817915333b8d343755a54208d54c9` |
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
| `sentinel/models/bioassess/fnext.py` | `613e4f8dfad0ec9de3a9c8647078a913417aabb4b2a3a89ed7e4ca7b6ec078b6` |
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
| `scripts/eval/bioassess_r3_tabpfn_next_worker.py` | `0247ad668447080d64e9e1e8ab5a11713282ee4ef96d4840e82780123cdceebe` |
| `scripts/eval/bioassess_r3_memlm_probe.py` | `a5b39fe9b6015ca8b0bf25e50065e0be80c794946e59f9bb324c3520c5439d8f` |
| `tests/test_bioassess_f.py` | `b3c14240eb2995e40b0288559384bd281e3c5647d2c5fef05da9938d3c2cc4ae` |
| `tests/test_bioassess_f_testlook.py` | `b1f9a0f38891d5f529014ce61f03ab73bd7e7df7093fb0177ba210d1007479f3` |
| `tests/test_bioassess_f_ukdev.py` | `34a11411309682cff7b7f30be5b55d5188dce46c99e85170feecdf419dc8bf2f` |
| `tests/test_bioassess_f_final.py` | `a83febfa6f6a7206168fa0ed15da8bc721314752c056ce102db357fc699e081f` |
| `tests/test_bioassess_r3_next.py` | `6f2ffb2af1218b0f46325d9d25c3f23306d6b3fb0d5f0f93d5fdc97551472b28` |
| `docs/preregistration/bioassess_f_protocol.md` | `480c765fb3f783b2d441f6aaeec6e6d263d42b9ccf15b2515fe23f9ef1ef099e` |
| `docs/preregistration/bioassess_f_lead_rulings.md` | `8d96e3c04ccf4c7beb0e22beff5c6733a50a079140219a9420431bbeecefb3bf` |
| `docs/preregistration/bioassess_f_comparators.md` | `e40135345cb246a4d96a7323d21bb9d65bfe6ea707b6a58713e71fb0282a6831` |
| `docs/preregistration/bioassess_round3_amendment.md` | `40338044b6451edcf766761ef12cc4ffad014a51f79b29ccecf2ec9b247498b8` |
| `docs/preregistration/bioassess_round3_route.md` | `2d6c19e3c248c14b762286a79f9efb14a69ea3bb077e90a0f4b2da9f1ae50559` |
| `docs/novelty_checks/bioassess_round3_20261207.md` | `be554ffd00639d2039a539455ba50e0e0da396bde0cc00776c7177753f6b1fa7` |
| `docs/preregistration/bioassess_round3_lead_rulings.md` | `661fcfb29210f9b7eb7d78d1d6e1693fd6279f7c831f00c3a259da90bd95b429` |
| `docs/plans/round3/LEAD_RULINGS_ROUND3_20261207_part3.md` | `bccfe345c9a5aaa219f574fc5b5e2ab9c0b5f05c06b8191361b56aea25a1ac68` |
| `docs/preregistration/bioassess_round3_addendum_01.md` | `6575ac924ce48fa9fe254561a44029489e1de1b1214612b90f55ae96b3c21d5d` |
| `$RUNS/bioassess/f_track/ukdev/design.pkl` | `eb2cf3d78471825aed15ffdb0a1339261000ac509a783013f2dd40d13188ea27` |
| `$RUNS/bioassess/f_track/ukdev/folds.json` | `69a18764f685525b19e2b96c17c97dafad1723731c20d606a8dea3d2810bd54c` |
| `$RUNS/bioassess/round3/memlmc_authors/run_memlmc_authors.py` | `e650fc7e1d561c6923b3ec617de168efb01e7b25e2fbca613a02f37c252204ca` |
| `$RUNS/bioassess/round3/memlmc_authors/runner_edits.json` | `bfb794b2648b51be4b49af143ff513e6c96a547b0e5a29141b851c71d04224e4` |
| `$DATA/raw/memlm_zenodo_13138593/MEMLM-v1.0.0.zip` | `b6c55497857449b0a6d38f6d75b751b77bff7f1ce6cc75d36f1384f32728dd42` |
