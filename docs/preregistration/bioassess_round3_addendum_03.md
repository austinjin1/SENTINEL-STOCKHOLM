# SENTINEL-Biota (registry `bioassess`): round-3 code-pin entry addendum_03 (pre-review)

**Status.**
- Code-pin entry under rulings part 3, P3-1, registered with `extra.pre_review = true` from
  `scripts/eval/bioassess_r3_register_codepin_03.py`. It is **not stamped**.
- It carries every fix the lead ruled on 2026-12-08 after the independent review of addenda 01–02
  (`docs/preregistration/reviews/bioassess_addendum01_review_20261207.md`, PASS WITH FIXES).
- It also carries the code of deviation 01, rule (b′) (stamped 2026-12-08), and the G4 materials builder, which does
  not run before G3.
- Units fitted under addenda 01–02 whose code path is unchanged keep their codepin sha256. The `knn_mat` units are
  superseded (F12).
- **Stamp ruling B2 stands:** no candidate validation number before the TabPFN-2.5 / 3.5 comparators can run.

## 1. Fixes, finding by finding

| Finding | Change | Code | Test |
|---|---|---|---|
| **F1** (high): `_2a` lacked the pool-prevalence columns | `lgbm_full_tuned_2a__*` now carries one pool-prevalence column per feature taxon. It is built by `bioset_ma.PoolPrevalence` with BioSet-MA's grid (50 km), radius (200 km), leave-one-out and missing rule (pool < 10), from the fold's training rows only. **No `_2a` unit existed**: worker w1 never reached it | `fdev.pool_prevalence_fit`, `fdev.pool_prevalence_columns`, `FFeaturizer(prevalence=True)`, `ML_SPECS` | `test_pool_prevalence_columns_leave_one_out_and_missing_rule`, `test_2a_carries_prevalence_and_pool_parity_refuses_otherwise` |
| **F2** (high): MEMLM fidelity | The lead reversed the B8 basis. The comparator of record is the **authors' code** at archive settings. Our reimplementation, with five different member hyperparameters, is not the comparator of record. The cost re-estimate is in §3 and goes to the lead **before any run**. No MEMLM or MEMLMc comparator unit runs under this entry. The authors'-code wrapper for French development comes with the French runner (addendum_04), after G4 and the cost ruling | Comparator table, line 2026-12-08T04:50Z, item (2) | — |
| **F3**: closure dropped relative imports | `ftestlook._imports_of` resolves relative imports against the file's package, as `xtestlook` does. This adds the 8 files the review listed: `sentinel/data/__init__.py`, `sentinel/data/sources/__init__.py`, `sentinel/data/sources/hydrolakes.py`, `sentinel/eval/early_warning.py`, `sentinel/eval/ew_scoring.py`, `sentinel/eval/hazards.py`, `sentinel/models/chemtox/evaluate.py`, `sentinel/models/chemtox/features.py`. The freeze-time scoring hash (`scoring_code_files`) uses the same closure | `ftestlook.py` | closure test (`test_bioassess_f_testlook.py`) |
| **F4**: controls only for C-ens | `fxr_noset` / `fxr_swap` are listed comparators and row-1 conditions for C-single **and** C-ens cells. The caller lists the stamped baseline ensembles among the listed comparators (amendment §3.6) | `scripts/eval/bioassess_f_final.py` | `test_single_cells_must_beat_the_matched_controls_too` |
| **F5**: family size; vacuous target level | Holm runs over the G4-fixed family (`m_fixed`); a family cell absent at the look counts with p = 1. The row-4 multiplier uses the realised family. The target-level rule needs both metrics' rows | same | `test_holm_uses_the_g4_fixed_family_…`, target-level test |
| **F6**: parity not compared against the candidate | The runner compares the label id. `fdev.parity_against_pool` checks each comparator's row count against the candidate's pool: the rows of #7, or their invertebrate subset by the declared rule. A `_2a` model must carry both assemblages and the prevalence block. Any difference stops the run | `fdev.py`, `bioassess_f_ukdev.py` | `test_2a_carries_prevalence_…` |
| **F7**: member check missed `b2_tabpfn_zs` | Any member name containing `tabpfn` is refused | `fdev.rule_controls` | same test |
| **F8**: TabPFN barred as swap partner | Kept as written, pending the lead's explicit ruling. The reviewer notes it can only weaken `fxr_swap` (comparator table, 04:50Z, item 8) | — | — |
| **F9** (info): #4′ encoder ratio 0.797 | Noted; the whole-model ratio (0.948) is the declared check | — | — |
| **F10**: #9 heads fixed to the six listed columns | `select_columns(cfg, columns, primary)` follows the G4-final F-A list; the fit checks it with its own `primary` | `bioset_ma.py` | `test_multi_target_off_…` (G4-replaced list case) |
| **F11**: switch identity, B4 wording, `assert` | The switch CI must come from #1 (F-A / F-T) or #10 (F-Z), else `ValueError`. A route voided by the B4 novelty pass gives "SOTA (M5-F, track, metric)". The sign check raises `RuntimeError`, not `assert` | `bioassess_f_final.py` | `test_switch_identity_and_the_sota_route` |
| **F12**: `knn_mat` thread-dependent ties | Brute-force search, single-threaded, ties broken by training-row order. Without ties it equals scikit-learn (max difference 3e-16). The 19 addendum_01 units are superseded: moved to `ukdev/pred_r3_superseded/knn_mat__addendum01/` with a README, never registered or scored, and re-run | `fdev.knn_distance_predict` | `test_knn_mat_is_deterministic_and_equals_sklearn_without_ties` |
| **F13**: operational | The launcher is pinned (`scripts/eval/bioassess_r3_cpu_queue.sh`, replacing the unpinned `slot3_chain.sh`). An append to the comparator table stops the workers at their next pass, by design; they restart under this entry. Measured tuned-GBM cost: 37 min per UK unit (one area, six targets, 6 threads) | — | — |
| **02-B1**: archive input form | The archive feeds proportions (SWAP) or Hellinger (NIMBIOS, SMPDS), never raw counts. The written record is corrected (04:50Z, item 3). The D-4 two-form rule now compares **proportions and Hellinger**, for MEMLM **and** MEMLMc. The MEMLMc cost probe uses proportions | `bioassess_r3_memlmc_probe.py` | — |
| **02-B2**: 900-s limit | It stands (lead ruling), disclosed as a **compute limit**, not the method's own | `fnext.py` docs | — |
| **02-B3**: allocated vs reserved VRAM | The worker records `max_memory_reserved`, and the 10,000 MB rule uses it. Allocated memory is recorded too. A record without a reserved figure is refused | `fnext.choose_context`, worker | context-rule test |
| **02-B4**: inherited 300-taxon cap | TabPFN-2.5 / 3.5 units use the release's feature limit (2.5: 2,000; 3.5: read from its checkpoint at the VRAM test and recorded) | `fnext.unit_inputs(release=…)`, worker | `test_release_feature_limit_replaces_the_v2_taxon_cap` |
| **02-B5**: epochs record | 256 dimensions and 10,000 epochs from archive cells 1–3; the "1,000 epochs" line is superseded (04:50Z, item 4) | — | — |
| **02-B6**: CC BY attribution | Licence URI and DOIs added to both runner templates. The MEMLMc runner is rebuilt. The MEMLM probe's built runner (`d76eb4b7…`) is kept as the record of that probe; it was never distributed | probe scripts | — |

## 2. Also pinned here

- **Deviation 01 (stamped):** `sentinel/models/bioassess/ftaxa.py`, `scripts/eval/bioassess_f_taxa_match.py`,
  `scripts/eval/bioassess_f_taxa_bprime.py`, `tests/test_bioassess_f_taxa.py`.
- **The G4 materials builder:** `scripts/eval/bioassess_f_g4.py` (split / power / codes; counts only) with
  `tests/test_bioassess_f_g4.py` (merge rule, A3 power formula). It runs only after G3.
- **The lead's CPU rules of 2026-12-08, as applied:**
  - every python process runs with 4 threads (`OMP`, `MKL`, `OPENBLAS`, `NUMEXPR` = 4; `torch.set_num_threads(4)`);
  - CPU-only jobs run under `nice -n 10`, and tests under `nice -n 15`, one targeted run at a time;
  - while the host load is above 60, M5 runs at most 2 CPU-only jobs: the step-C pull and **one** queue;
  - the six-thread passes of addenda 01–02 still running were stopped. Their unfinished units (one `b2_lgbm_zs` unit
    of about 55 minutes, one `rf__nocoords` unit) re-run under this entry;
  - the loop, queue, MEMLMc probe and TabPFN scripts apply these rules.

## 3. MEMLM / MEMLMc cost re-estimate with the authors' code (for the lead, before any run)

**Measured on the probe fold** (UK design, ANGLIAN - NORTHERN, six F-Z targets, 6 threads). The authors' code took
3.28–3.93 × our reimplementation (mean 3.54):

| Target | Authors' | Ours |
|---|---|---|
| chloride | 773 s | 207 s |
| conductivity | 738 s | 188 s |
| NH4 | 1,751 s | 512 s |
| NO3 | 1,711 s | 488 s |
| PO4 | 1,755 s | 523 s |
| pH | 2,124 s | 647 s |

**Projection.**
- **Fits:** 204, as in the 2026-12-08 correction to B8: French development 8 folds × F-A / F-T; the second D-4 form
  on the measurement cell; F-Z; look seeds 0–2.
- **Scaling:** cost grows as n^1.45 in labelled rows per target and fold.

| Labelled rows / target / fold | 50k | 100k | 150k |
|---|---|---|---|
| MEMLM, authors' code | ≈ 140 h | ≈ 355 h | ≈ 640 h |
| MEMLMc, authors' code (projected: 256 + taxa + 2 ≈ 455 features against ≈ 197, so ≈ 2.3 × MEMLM) | ≈ 325 h | ≈ 815 h | ≈ 1,470 h |
| **Both** | **≈ 465 h** | **≈ 1,170 h** | **≈ 2,110 h** |

All figures are six-thread job-hours.

**Against the budget.**
- The comparator-development budget (G10) is 1,100 six-thread job-hours, shared with every other comparator.
- MEMLM alone fits up to about 150k rows.
- MEMLM + MEMLMc exceed the budget once the French labelled pools pass about 95k rows per target and fold.
- **The exact figures follow G3 (row counts) and the MEMLMc probe (queued; it measures MEMLMc directly).** Until the
  lead rules, neither runs as a comparator.

**Options for the lead's cost ruling:**
- (i) raise the budget;
- (ii) run MEMLM and MEMLMc only on the cells fixed as confirmatory at G4 (and their development fits): A3 is
  expected to leave a few nutrient cells;
- (iii) "not compared, with reason: cost" for MEMLMc, ruled before any candidate number (amendment §3.3).

## 4. What runs under this entry (UK design, seed 0, CPU, 4 threads, nice 10)

**One queue** (`bioassess_r3_cpu_queue.sh`), beside the step-C pull, in this order:
1. the MEMLMc cost probe (pH, the MEMLM probe's fold). It is timed at 4 threads; the report converts it to
   six-thread job-hours;
2. the `knn_mat` re-run and the reproduction remainder (`rf__nocoords`, `gbm__nocoords`, `b2_rf_zs`);
3. `b2_lgbm_zs`;
4. `lgbm_full_tuned__nocoords`, `lgbm_full_tuned_2a__nocoords` (with prevalence), `lgbm_full_tuned__coords`,
   `lgbm_full_tuned_2a__coords`, `lgbm_full_tuned__community`.

**When the lead provides the weights:** the TabPFN-2.5 / 3.5 steps of addendum_02. They are GPU jobs on GPU 6 / 7,
at normal priority, with 4 CPU threads.

**Not under this entry:**
- any BioSet-MA fit or score (B2);
- anything French (G4);
- MEMLM / MEMLMc comparator units (cost ruling);
- a TabPFN v2 re-run.

## 5. Test result and pinned files

**Tests** (2026-12-08, `sentinel2`, under `nice -n 15` with 4 threads): the seven M5-F test files (`test_bioassess_f.py`, `_testlook`, `_ukdev`, `_final`, `test_bioassess_r3_next.py`, `test_bioassess_f_taxa.py`, `test_bioassess_f_g4.py`), **137 passed, 0 failed**.

**Pinned files.** `$RUNS` = `/home/bcheng/STOCKHOLM/sentinel_runs`, `$DATA` = `/home/bcheng/STOCKHOLM/sentinel_data`. This file's sha256 is the entry id.

| File | sha256 |
|---|---|
| `scripts/eval/bioassess_f_final.py` | `98bd249213ff99c1d934521ac0fa45a6f97ffc0c0dae8ca95afe3fbbe59cab7f` |
| `scripts/eval/bioassess_f_g4.py` | `fc742a71a203bfc4d163c754f7d7a70981e42ebbccc8c04d32e8d26d7e32ec54` |
| `scripts/eval/bioassess_f_taxa_bprime.py` | `77e0d6f3d37075e3f6cdc7cdf75c7138cdcda4cda0bc0f47b3030c87b1babc06` |
| `scripts/eval/bioassess_f_taxa_match.py` | `59d9d9898022ca853b94ce2c3f5f5f8c7dee29271246e7916dc476f583c5f279` |
| `scripts/eval/bioassess_f_ukdev.py` | `d5680a716cdcfdfbc409016d3612bf484cd24aa3028d66678ba28e6c0431e388` |
| `scripts/eval/bioassess_r3_memlmc_probe.py` | `2ab6fceb4b7b4e0d97ffb490c8410df1595933b8ac3cea28fd4d18a8bf37f0ab` |
| `scripts/eval/bioassess_r3_register_codepin.py` | `4e4d7aad396e98dfd54bcc944ee88e0a20500064f64fbcff2817288170fa5f9c` |
| `scripts/eval/bioassess_r3_register_codepin_02.py` | `1df73afaff7b99b1cb97eea4594e5a21c89ee94cabba00200a87b0e004c00def` |
| `scripts/eval/bioassess_r3_register_codepin_03.py` | `df816d0f2f1cd8985f7b71e267704b6b9972337df10ef5132b42df612933923d` |
| `scripts/eval/bioassess_r3_tabpfn_next.py` | `6e7ffb6de77bf77f731a8b20665841551f57a1bc09c2ccb2fece85349f170dcb` |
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
| `sentinel/models/bioassess/bioset_ma.py` | `ed05692f63727297f55a8ad7b4bedf43ca2658c4805fd46840778f8326dfb11f` |
| `sentinel/models/bioassess/cv.py` | `4acd3010291554b1766f3c2cba78ac978b493ef70efa6b923d42752e3f595ee9` |
| `sentinel/models/bioassess/data.py` | `a09d9e9daeccaa1508555d9943e0613c76f404103f84c1028930c0b79d122853` |
| `sentinel/models/bioassess/evaluate.py` | `a2071dfa1bf37a2b428404d54db0728f512febe57f79eff0cf90a21a36df96d8` |
| `sentinel/models/bioassess/fdata.py` | `c2ee447740373c663a3a4ac00054cf6714a4162c00bc7a7e9a7eb741f50a22bb` |
| `sentinel/models/bioassess/fdev.py` | `6dfe801b9b2fe2f28281cca366466c5e83ecf27ddfa043f997f97baa428d5e98` |
| `sentinel/models/bioassess/features.py` | `73840717838093739ff39fa23bb7df5650768cc25b3d817c097065c023e404dc` |
| `sentinel/models/bioassess/fevents.py` | `04473be0f1db60433882a1b4fa59ec25aef19c7ce2bfab091e47ec4a65f1c4bd` |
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
| `scripts/eval/bioassess_r3_ukdev_loop.sh` | `51af0cf18a8071987f276b0c361124a8eb7fe085e457df0d6537889093fd8eec` |
| `scripts/eval/bioassess_r3_parity_kgbm.py` | `3db53e61593def95a674ea89570f2aff4dcba582e4e9d2f84379b62a3de242f0` |
| `configs/bioassess/baselines.yaml` | `bfc4e86b99f045540cdaf5c5af18cac6db3fb3cd1288a3534df3559f8059011a` |
| `configs/bioassess/bioset.yaml` | `e7ceb31d0755d0a1e9a357279833da445cb4b96d9d712a403412c9f000730806` |
| `scripts/data/bioassess_f_pull_chem.py` | `a78a28f697acec9a74ee1193674ffafa27eacab94d754d4c0103e73c28791a94` |
| `scripts/data/bioassess_f_pull_chem_loop.sh` | `60edef59bd15e15f00e329205633a69e32817355a1a4a1612f080d21a606cf2d` |
| `scripts/eval/bioassess_f_g3.py` | `fb41e23d6e2b40cb21585c87c825abb0fa4cd7653f36728febf024098ebdcadc` |
| `scripts/eval/bioassess_r3_tabpfn_next_worker.py` | `ff371dfeab6593baa2328ef110934f5769fecd8d14310ffc2d0be3cbb2b2ba8b` |
| `scripts/eval/bioassess_r3_memlm_probe.py` | `8fb9bb6f7426a4b4d8ed12e5aca0910349e150e359784239fceadc447b6ed722` |
| `scripts/eval/bioassess_r3_cpu_queue.sh` | `af1d248978c35da049179d7ccb296a2d8857bd7aa2462459f6528d676897de28` |
| `tests/test_bioassess_f.py` | `5049075a4628ba77c78935614211857aaf019493deb6e5897966ec35b7a85214` |
| `tests/test_bioassess_f_testlook.py` | `04aad8af6b3296756461f479952c05b47e84a7b641059c4cf4db8a9b5b6757e4` |
| `tests/test_bioassess_f_ukdev.py` | `9dd991e6f811fb643002d6aa30f62f372e107c43e43a95093513421934cbcac2` |
| `tests/test_bioassess_f_final.py` | `78adbfba1bd50ab028e4b4bccc1c671ed1b0669c2ca86c80c65170c12a9370f3` |
| `tests/test_bioassess_r3_next.py` | `62c711e14e5e7f70a3f6526d6f39da87a57ed16e3cfc1c97702a22085c4b2713` |
| `tests/test_bioassess_f_taxa.py` | `4ae24300cf34798a0285c76fde2fe5b0c3ae5084d7efd1dfaa0e25484280d716` |
| `tests/test_bioassess_f_g4.py` | `c8329100387e2505dfd86e11f4c4339b1b91ff6c1e9948925c4aea261818cb8d` |
| `docs/preregistration/bioassess_f_protocol.md` | `480c765fb3f783b2d441f6aaeec6e6d263d42b9ccf15b2515fe23f9ef1ef099e` |
| `docs/preregistration/bioassess_f_lead_rulings.md` | `8d96e3c04ccf4c7beb0e22beff5c6733a50a079140219a9420431bbeecefb3bf` |
| `docs/preregistration/bioassess_f_comparators.md` | `5d5cf081e9e14ce23a4e2c1f2f0fba4bec3c114a1e16a9f9c82992eca0d6bf79` |
| `docs/preregistration/bioassess_round3_amendment.md` | `40338044b6451edcf766761ef12cc4ffad014a51f79b29ccecf2ec9b247498b8` |
| `docs/preregistration/bioassess_round3_route.md` | `2d6c19e3c248c14b762286a79f9efb14a69ea3bb077e90a0f4b2da9f1ae50559` |
| `docs/novelty_checks/bioassess_round3_20261207.md` | `be554ffd00639d2039a539455ba50e0e0da396bde0cc00776c7177753f6b1fa7` |
| `docs/preregistration/bioassess_round3_lead_rulings.md` | `661fcfb29210f9b7eb7d78d1d6e1693fd6279f7c831f00c3a259da90bd95b429` |
| `docs/plans/round3/LEAD_RULINGS_ROUND3_20261207_part3.md` | `bccfe345c9a5aaa219f574fc5b5e2ab9c0b5f05c06b8191361b56aea25a1ac68` |
| `docs/preregistration/bioassess_round3_addendum_01.md` | `6575ac924ce48fa9fe254561a44029489e1de1b1214612b90f55ae96b3c21d5d` |
| `docs/preregistration/bioassess_round3_addendum_02.md` | `ebb2d7875300fd817e7f6904765e6684f2b79dab1b53b69f13398a0329a128d1` |
| `docs/preregistration/bioassess_round3_deviations_01.md` | `448baeb8dc49160f99b965eaa151233a8dd87cb97c1ded65301d156b16be21f1` |
| `docs/preregistration/reviews/bioassess_addendum01_review_20261207.md` | `503cb711bc09bb1746af6f2a49cea1edcde96b5fb0d12a485f2e6d01dd324b1a` |
| `$RUNS/bioassess/f_track/ukdev/design.pkl` | `eb2cf3d78471825aed15ffdb0a1339261000ac509a783013f2dd40d13188ea27` |
| `$RUNS/bioassess/f_track/ukdev/folds.json` | `69a18764f685525b19e2b96c17c97dafad1723731c20d606a8dea3d2810bd54c` |
| `$RUNS/bioassess/round3/memlmc_authors/run_memlmc_authors.py` | `42fcfca725fefcd525221783d245ba01949ed40b6b87e1b716e6274de1a8a6d3` |
| `$RUNS/bioassess/round3/memlmc_authors/runner_edits.json` | `c81c34cfd51718a6ea2c04f12806d0d98bfdda98977204c81d5e106758cd3332` |
| `$DATA/raw/memlm_zenodo_13138593/MEMLM-v1.0.0.zip` | `b6c55497857449b0a6d38f6d75b751b77bff7f1ce6cc75d36f1384f32728dd42` |
