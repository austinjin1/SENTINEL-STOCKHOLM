# SENTINEL-Biota (registry `bioassess`): round-3 code-pin entry addendum_14 (pre-review)

**Status.** A code-pin entry under rulings part 3, P3-1, registered with `extra.pre_review = true` from
`scripts/eval/bioassess_r3_register_codepin_14.py`. It is **not stamped**. It is addendum_13 (row `e0aeda50a4ed`) plus
the lead's rulings of 2026-12-08:
- **TabPFN, revision 1** (`docs/plans/round3/LEAD_RULING_NO_TABPFN_20261208_rev1.md`, row `646092e919b2`):
  - the safeguard is withdrawn;
  - the N-3 label sentence;
  - N-2, which by the lead's ruling also reaches the G4 power anchors (deviation entry 02).
- **The final MEMLM / MEMLMc ruling** (`docs/preregistration/bioassess_round3_lead_ruling_memlmc_20261208.md`, row
  `16cb265461d0`):
  - MEMLMc is not compared;
  - MEMLM runs on every confirmatory cell;
  - the UK worker x2 may run CPU processes of up to 3 h.
- **The G3 outcome.**
- **The dated entry of the optional ablation `ma_zs_flat`** (amendment §5).

The comparator settings are in two comparator-table lines dated at this entry's registration.

**State when written.** No candidate validation number exists, and no M5-F development row is scored. **No French
fit has run.** G3 has passed. The addendum_13 G4 builder has written the codes, the split and a power file with the
stamped anchors. Nothing is stamped at G4 yet.

## Changes

| # | Change | Code | Tests |
|---|---|---|---|
| 1 | **TabPFN rev1: the safeguard is withdrawn (N-1, N-4).**<br>• The F-Z cells of pH, conductivity, nitrate-N and orthophosphate-P are label-eligible again.<br>• The comparator-table line replaces item (2) of the 2026-12-08T13:05Z TabPFN line. Its item (1) stands: no TabPFN anywhere | comparator table | — |
| 2 | **Label text (N-3).**<br>• Every M5-F label text carries the ruling's sentence verbatim.<br>• So does the M-1 sentence on MEMLMc.<br>• Both are stored in `CLAIM_TEXTS` and written with every table to `not_compared_<track>.json` | runner `CLAIM_TEXTS`, `stage_table` | `test_a14_claim_texts_are_the_rulings_sentences_verbatim` |
| 3 | **N-2, strongest baselines.**<br>• M5-F's own "strongest" rules have had no TabPFN member since addendum_13. Deviation entry 02 lists them.<br>• **G4 power anchors (lead ruling):** four of the six SE anchors were M5-X X-U confirmatory rows against a TabPFN ensemble. Each is replaced by the X-U listed-comparator row of the strongest non-TabPFN comparator, by the same stamped rule on the same X-U development rows (§2 below).<br>• The power file also records the stamped anchors, the cells they would make confirmatory, and each descriptive cell's reason | `bioassess_f_g4.py`: `ANCHOR_ROWS_STAMPED`, `ANCHOR_REPLACEMENT`, `ANCHOR_ROWS`, `descriptive_reason`, `cmd_power` | `test_a14_anchors_replace_only_the_tabpfn_rows_and_keep_the_stamped_table`, `test_a14_replacement_rows_follow_the_stamped_rule_on_the_registered_x_u_rows`, `test_a14_power_cells_carry_the_descriptive_reason_and_the_rule_is_unchanged` |
| 4 | **MEMLMc: "not compared, reason: cost" (M-1).**<br>• `MEMLM_REFS` is `memlm_authors` only. G5 no longer waits for MEMLMc.<br>• `NOT_COMPARED` names it.<br>• The MEMLM runner refuses `--method memlmc` before any input/output | runner, `bioassess_f_memlm_fdev.py` | `test_a14_memlmc_is_not_compared_and_memlm_is_the_only_memlm_reference` |
| 5 | **MEMLM on every confirmatory cell (M-2).** The post-G4 launcher's MEMLM lane:<br>• both D-4 forms on F-A (the first confirmatory track) for its confirmatory targets;<br>• `choose-form`;<br>• the chosen form on the confirmatory targets of F-T and F-Z.<br>Every pass waits for a CPU slot, and the ledger stops at 1,100 job-hours | `bioassess_r3_postg4_14.sh` | `test_a14_launchers_parse_and_the_ablation_loop_yields_to_pcq` |
| 6 | **x2 up to 3 h per CPU process (M-4).**<br>• The UK loop's kill time is `KILL_MIN`: default 115, refused above 175.<br>• Only x2 sets 175, with one unit per pass.<br>• Each process runs at nice 10 with 4 threads, and the ledger counts it | `bioassess_r3_ukdev_loop.sh`, `bioassess_r3_cpu_queue_14.sh` | `test_a14_ukdev_loop_kill_bound` |
| 7 | **The ablation `ma_zs_flat`** (dated entry below):<br>• `bioset_ma.ABLATIONS`, with the lineage switch in the token embedding. Recipes never set the switch, so every configuration builds the same modules as before;<br>• the UK runner accepts it (`UK_MA_ABLATIONS`) and never tables it | `bioset_ma.py`, `bioassess_f_ukdev.py` | `test_a14_ma_zs_flat_is_ma_zs_without_lineage_and_outside_the_cap`, `test_a14_ma_zs_flat_token_embedding_ignores_lineage_ids` |
| 8 | **Queue** `bioassess_r3_cpu_queue_14.sh`:<br>• **F:** the F-Z references fz1, fz2 and fzb, which no longer wait for w1;<br>• **W:** w1 resumed;<br>• **X:** x2 resumed (3 h);<br>• **G:** the ablation's timing run, then two GPU workers through `bioassess_r3_ma_ablation_loop.sh`. That loop yields to M6's Pc-Q at every segment boundary | launchers | `bash -n`, the launcher test |
| 9 | **Post-G4 launcher** `bioassess_r3_postg4_14.sh`. It is `_13` with:<br>• the MEMLM lane (#5);<br>• one CPU-slot rule for every CPU step: at most three M5 CPU workers, checked under a lock;<br>• the GPU cards given explicitly by `SENTINEL_GPUS` (the cards the lead frees at G4). Pc-Q has priority on 6–9 | launcher | the launcher test |

## The dated entry of the optional ablation `ma_zs_flat` (2026-12-08T21:38Z)

Amendment §5: "Optional ablation `ma_zs_flat` (lineage off; about 10 GPU-h on the 19-fold UK design). It is added
only by a dated entry stamped before it produces any number; it is not in the cap of 9." The lead's instruction of
2026-12-08 says to run it now, because GPUs 6 and 7 are free. This entry is registered before its first fit, the timing
run included.

**What it is.** #7 `ma_zs` with the lineage embeddings off (`bioset_ma.ABLATIONS["ma_zs_flat"]`).
- A taxon token is its name embedding plus the modality embedding and the token features. A name in fewer than
  `min_name_count` (3) training samples takes the shared unknown-name embedding.
- Everything else is #7's recipe:
  - UK allowed rows only, with no coordinates;
  - UK pool prevalence;
  - source-token dropout;
  - the region context.
- It isolates what the lineage-shared embeddings add. The F-Z claim credits them with carrying French taxa that are
  absent from UK training.

**Where.** The 19-fold UK design (`bioassess_f_ukdev.py ma --recipe ma_zs_flat`), seed 0. Folds, pools, inner split
and prediction rows are #7's. Its predictions go to `pred_r3/` as `ma_zs_flat` and `ma_zs_flat_noregion`.

**Status.**
- It is an ablation, not a configuration:
  - outside the cap of 9 (`ftrack.CONFIGS` unchanged);
  - never a candidate, a member or a selection option.
- Its only use is a descriptive comparison with #7 on the UK design. That comparison is scored with the other UK rows
  after the candidate gates open (protocol §9.5).
- **B2:** no inner-validation number is printed, and its predictions are not scored or tabled before the gates.

**Compute.**
- About 5–10 GPU-h. The round-3 #7 fits took about 0.25 GPU-h per area.
- It runs on GPUs 6–9 through the lock helper, with 4 threads.
- Each segment stops after 45 min at an area or chunk boundary and is killed at 115 min.
- First, a 2-epoch timing run fixes the chunk length by the §9.1 rule: floor(5,400 s / epoch seconds), at most 100.

**Priority (lead, 2026-12-08).**
- M6's stabilised Pc-Q re-run has priority on GPUs 6–9. Before each segment, the loop waits while a Pc-Q process that
  holds no GPU lock wants one of its cards. It then resumes on any free card of 6–9.
- After G4, the post-G4 French GPU lanes come after Pc-Q, unless Pc-Q has finished.

## G3 outcome

`round3/g3/g3_counts.json` (written 2026-12-08 16:11:04 EST, counts only; sha256
`fbbb5f55cad9785ffdf5c432cf3ec10a3596102a31354b505fa9537691866d88`, pinned below). **G3 passed.**
- The chemistry pull (step C) is complete. The test design has 10,725 operations at 6,458 stations, in 6,043 1-km
  clusters.
- Same-station pairing is kept: all 6 listed F-A targets pass, so no fallback pairing is needed. No unit needs the
  small-unit merge.
- **Final F-A targets:** pH, conductivity, chloride, nitrate-N, ammonium-N, orthophosphate-P. Labelled test clusters:
  5,592; 5,580; 2,597; 4,756; 4,752; 4,752.
- **Final F-T targets:** pH, orthophosphate-P, ammonium-N, nitrate-N, BOD5, DO saturation. Labelled test clusters:
  4,001; 3,321; 3,322; 3,343; 3,327; 3,999.
- F-Z uses the F-A test rows and targets.

**G4 materials built under addendum_13** (not pinned here; the lead's G4 row records them):

| File | sha256 |
|---|---|
| codes tabulation `round3/g4/codes_tabulation.json` | `918d77cd166536ba78542f3ec60a6f0356711aa6510101d1f42ac7d9349ba66e` |
| split `docs/preregistration/bioassess_f_split.json` | `97058746b5ada9c4a5d270ee9e58cf0927fa6c0604d691549083b79bf3336dbf` |
| power, stamped anchors (kept as `round3/g4/power_f_v1_a13_stamped_anchors.json`) | `9e497a37e72d979ada59c27f4f1907f774d90ca752b77f661c8161783c6a145f` |

`power` is rerun under this entry after registration, with the replacement anchors. That file
(`docs/preregistration/power_f_v1.json`) is the one the lead's G4 stamp cites.

## The G4 SE anchors (N-2; lead ruling of 2026-12-08)

The power rule of amendment §4.3 is unchanged. SE = (CI high − CI low) / 3.92 of the anchor row, MDE = 4.233 × SE ×
√(2,149 / n), and a cell is confirmatory if n ≥ 650 and MDE ≤ 0.02.

| Analyte | Stamped anchor (amendment §4.3) | SE | Replacement anchor (strongest non-TabPFN, same rule) | SE |
|---|---|---|---|---|
| pH | `4e68012cf38c`, `ens_top2 − bens_rfg_gbm_tabpfn` | 0.00835 | `71152318149e`, `ens_top2 − gbm_community` | 0.01351 |
| conductivity | `938518145c42`, `ens_top2 − bens_rfctx_tabpfn` | 0.00746 | `8c476c403cdd`, `ens_top2 − rf_community_geography` | 0.00874 |
| chloride | `9d8e98fa29b0`, `ens_top2 − idx_linear_geo` | 0.01276 | unchanged | 0.01276 |
| nitrate-N | `222a5f5f336c`, `ens_top2 − bens_rfctx_tabpfn` | 0.00638 | `86ab684cf57b`, `ens_top2 − rf_community_context` | 0.00586 |
| ammonium-N | `5794448dd2b4`, `ens_top2 − idx_linear_geo` | 0.00530 | unchanged | 0.00530 |
| orthophosphate-P | `d7a178c7a610`, `ens_top2 − bens_rfg_gbm_tabpfn` | 0.00522 | `70dc458503fa`, `ens_top2 − gbm_community` | 0.00784 |

**Confirmatory cells, on the G4 split counts:**
- **Stamped anchors** (the addendum_13 file): 10 cells.
  - F-A and F-Z: conductivity, nitrate-N, ammonium-N, orthophosphate-P.
  - F-T: ammonium-N, orthophosphate-P.
- **Replacement anchors** (the addendum_14 file): 6 cells, nitrate-N and ammonium-N on every track.
  - F-T nitrate-N has MDE 0.0199, which meets the stamped ≤ 0.02 rule as written.
- Every other cell is descriptive, and its claim text gives the reason the power file records.

## Pinned files

**Tests** (2026-12-08, `nice -n 15`, 4 threads):
- **Staging copy of this entry**, the M5-F test files (`test_bioassess_f*.py`, `test_bioassess_r3*.py`, the new
  `test_bioassess_r3_a14.py` included): 200 passed; the new file again after the launcher edits: 9 passed.
- **Repository, after the copy:** the changed or new test files (`test_bioassess_r3_a14.py`,
  `test_bioassess_f_g4.py`, `test_bioassess_f_ukdev.py`, `test_bioassess_f_memlm_fdev.py`,
  `test_bioassess_f_fdev_runner.py`): 50 passed.

| File | sha256 |
|---|---|
| `scripts/data/bioassess_f_extract_chemistry.py` | `5a3638919b08c9c06d94dcc044a29ccc71fe7d4be55289980da46af8b56b9d08` |
| `scripts/data/bioassess_f_extract_inputs.py` | `ba82d806f9c8cda4b971c14cf4614ade314e7d52ff2d0d32ee4c880c53563376` |
| `scripts/eval/bioassess_f_chunk_plan.py` | `129568e85ac57f4cab2ee2d0748276eaedb2016f425198814e0ea10cf8c659d0` |
| `scripts/eval/bioassess_f_fdev.py` | `b69594cbbcc531e330193d70b3b439326d6bb6376eabaff33ac0477aa63e1df3` |
| `scripts/eval/bioassess_f_final.py` | `48c588b0c4512ddd0c4bac96917517cd33c3aab860e4bb253c9313c836abc953` |
| `scripts/eval/bioassess_f_g4.py` | `28a5f371acbda13f8bf8ae40878be5c3b78de269d5ed24ed89b939ad19da1689` |
| `scripts/eval/bioassess_f_memlm_fdev.py` | `dcd7d69330309a52ad490d2a870a4271222433ae86cc520cd190fe7527979572` |
| `scripts/eval/bioassess_f_taxa_bprime.py` | `77e0d6f3d37075e3f6cdc7cdf75c7138cdcda4cda0bc0f47b3030c87b1babc06` |
| `scripts/eval/bioassess_f_taxa_match.py` | `59d9d9898022ca853b94ce2c3f5f5f8c7dee29271246e7916dc476f583c5f279` |
| `scripts/eval/bioassess_f_ukdev.py` | `ecc583a9a3523d7b308014d0aabc89251029e64e832fa15efb38f4850d810bbe` |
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
| `scripts/eval/bioassess_r3_register_codepin_14.py` | `0b8a097e983e6f5e8556b76fa8514ca7d178b20c0ee770e36d52f4cf513f1b6b` |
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
| `sentinel/models/bioassess/bioset_ma.py` | `b6b7d3e32994f66db97d690639dccc73c7776bb825c1ee9f568a335b3b5ac10f` |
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
| `scripts/eval/bioassess_r3_ukdev_loop.sh` | `186e2fd34a8bd7d152bc55d81192c9d6e8b61bdaa8c1d7d53dbca49467fc2b46` |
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
| `scripts/eval/bioassess_r3_cpu_queue_14.sh` | `1ddfb5d0e901bfc3e16541faffa5f50ce78108af2f8d8e120b80c1533b36c42b` |
| `scripts/eval/bioassess_r3_postg4_14.sh` | `65240c0a5af796f5441ed14907d94c103b3afd43f71978963a92c76d33ee1997` |
| `scripts/eval/bioassess_r3_ma_ablation_loop.sh` | `25f2345056cd2fb79c942da22e35c0bd07209f7db91602494275f392e32619f6` |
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
| `tests/test_bioassess_r3_a14.py` | `cd045cbcb9a50446b983a0dbaf801d91492983936f19965cd3a0003ab76b5b47` |
| `docs/preregistration/bioassess_f_protocol.md` | `480c765fb3f783b2d441f6aaeec6e6d263d42b9ccf15b2515fe23f9ef1ef099e` |
| `docs/preregistration/bioassess_f_lead_rulings.md` | `8d96e3c04ccf4c7beb0e22beff5c6733a50a079140219a9420431bbeecefb3bf` |
| `docs/preregistration/bioassess_f_comparators.md` | `d65724d07bf69cd36a6b190a1e9bba7a09773dace68f42dd2c50838b53cb80a9` |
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
| `docs/preregistration/bioassess_round3_addendum_13.md` | `b8d50e5a6da92ad847f374c7036ff1f5c70c10b5327abe73fee64f67895a1327` |
| `docs/plans/round3/LEAD_RULING_NO_TABPFN_20261208_rev1.md` | `4b4e7a2a059db7c70d9c9d7f4a1d9b5a3612601a502c70986ef7680a07567e42` |
| `docs/preregistration/bioassess_round3_lead_ruling_memlmc_20261208.md` | `59b79e3295459b607ab4105569df33887fb012f29fb892bbd88008ac6edeb542` |
| `docs/preregistration/bioassess_round3_deviations_02.md` | `82cd97a03d7ddf802e8d913d1557b1539c9e830efac7ca7e880b4de2558f006e` |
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
| `$RUNS/bioassess/round3/g3/g3_counts.json` | `fbbb5f55cad9785ffdf5c432cf3ec10a3596102a31354b505fa9537691866d88` |
