# SENTINEL-Biota (registry `bioassess`): round-3 code-pin entry addendum_06 (pre-review)

**Status.** A code-pin entry under rulings part 3, P3-1, registered with `extra.pre_review = true` from
`scripts/eval/bioassess_r3_register_codepin_06.py`. It is **not stamped**. It is addendum_05 (row `5c1bbafaf62f`)
plus the changes below. Every other file keeps its addendum_05 hash.

## 1. BioSet-MA development fits on the UK design (lead ruling of 2026-12-08)

The lead's ruling: GPUs 1–5 were idle, and any BioSet-MA development fit that does not depend on the TabPFN weights
may start, pre-review. **Stamp ruling B2 still forbids any candidate validation number** before the TabPFN-2.5 / 3.5
comparators can run. The UK runner's `ma` stage is therefore opened for fits only:

| Rule | Code |
|---|---|
| Recipes: #7 `ma_zs` and its signature switch #10 `ma_zs_inv`, the F-Z configurations. The other configurations need French rows (after G4) | `UK_MA_RECIPES`, `--recipe` |
| The code-pin guard runs before any fit, as for the comparators | `round3_guard` |
| **No inner-validation number is printed or logged.** The fit's own early-stopping history stays inside the checkpoint. The "best epoch" line and field are removed | `fit_kw["log"] = None` |
| Predictions of the pseudo-test rows (with region context, and with the slot masked) go to `pred_r3/`, marked `scored: false`. **They are never scored**: `table` keeps every `ma_*` / `ens_*` model out, and `--candidates` stays closed | `pred_file(..., PRED_R3)`, `NOT_TABLED_R3` |
| Checkpoints go to `ukdev/ckpt_r3/<recipe>/`. Resume points and timing rows carry the pre-review fields | — |
| Chunk length (protocol §9.1, set once per configuration from a timing run on UK rows that prints no validation number): `floor(5400 s / epoch seconds)`, capped at `max_epochs` | timing branch |
| GPU jobs go through the lock helper (`--min-free-mb 9000`) on GPUs 1–7 (1–5 borrowed, 6–7 home), with 4 CPU threads and ≤ 115 min per process; the fit resumes from its saved state | `scripts/eval/bioassess_r3_ma_loop.sh` |

The November #7 predictions (`ukdev/pred/ma_zs`, round-2 code) stay as the pinned record. #7 is refitted under round
3 so that every round-3 UK row has one provenance. Its recipe and code path are unchanged.

Test: `test_round3_uk_ma_stage_fits_f_z_configs_only_and_is_never_scored` (static).

## 2. French design and label builders (written and tested; no fit uses them yet)

**`sentinel/models/bioassess/ffrance.py`: French rows as an `MADesign`, from unlocked biology (≤ 2021).**
- Protocol §3 rows: result type 1, qualification ≠ 2, from 2007, at least 3 taxa, metropolitan, coordinates.
- Names by `ftaxa.match` (deviation 01). Abundance is summed per operation and name.
- Tokens have the UK design's columns.
- **`mixed_otu` follows the UK EA resolution** (family, or the genus for the UK's genus-consistent families; the genus
  for diatoms). A French and a UK row then share one tabular vocabulary. This is a parity choice for the comparators
  and for F-Z transfer, written here before any French fit.
- Protocol token: the operation's most frequent `code_methode`.
- Pool-end diatom attachment for the `dev` and `test` designs.
- Altitude from the unlocked `station_pc` (available after the step-C pull).
- French diatom-only rows have source `fr` (`ftrack.training_ids` takes French training rows by source `fr`).
- `combine` stacks the French and UK designs.
- **Smoke build on the real unlocked biology** (counts only, nothing registered):
  - 109,973 rows: 53,872 invertebrate and 56,101 diatom-only; 42,895 invertebrate rows have a diatom attached;
  - invertebrate rows per fold G1–G8: 2,997 / 3,421 / 5,755 / 9,033 / 6,861 / 12,047 / 7,394 / 6,364;
  - 236 invertebrate and 181 diatom OTUs;
  - method code `0` on 65 % of operations;
  - 109 s.

**`sentinel/models/bioassess/flabels.py`: French labels (protocol §6.3, rules 1–11).**
- Rules 1–6 and 8 through `ftrack._rules_1_8`, the code the G3 counts use.
- Rule 7: exact duplicates reduced to one.
- Molar factors.
- `pm30d` median (≥ 1) and `p365` mean (≥ 6 observations), with `n_obs`, `n_dates` and the censored share stored.
- Rule 9 bounds on the statistic; rule 11 truncation at 2021-12-31.
- The `fdata.transform` floors.
- It reads unlocked chemistry only, which leaves the locked store only after the lead's G4 stamp.

Tests:
- `tests/test_bioassess_f_france.py` (4): operations, (b′), carry-up, OTU, the 3-taxa rule, pool-end attachment, the
  assembled design without labels, `combine`;
- `tests/test_bioassess_f_labels.py` (2): every rule, the units, both windows, the bounds and the truncation, on
  synthetic analyses.

## 3. What runs under this entry

- **GPU:**
  - timing runs for #7 and #10, one area each, printing no validation number;
  - then #7 and #10 on the 19 UK areas, seed 0, on GPUs 1–7.
- **CPU:** the queue of addendum_05, relaunched under this entry: the MEMLMc probe → `knn_mat` and the reproduction
  remainder → `b2_lgbm_zs` → tuned GBMs. It runs at nice 10 with 4 threads; with the pull, at most 3 CPU-only jobs
  while the load stays below 60.
- **Not run:** any candidate score (B2), anything French (G4), MEMLM / MEMLMc comparator units (ruling 1).

## 4. Tests and pinned files

**Tests** (2026-12-08, `nice -n 15`, 4 threads), all passed:
- `test_bioassess_f_ukdev.py`, `test_bioassess_f_france.py`, `test_bioassess_f_labels.py`: 22;
- the static, round-3 and code-pin tests of `test_bioassess_f.py`: 5.

The other M5-F test files are unchanged since addendum_03 (137 passed).

| File | sha256 |
|---|---|
| `scripts/eval/bioassess_f_final.py` | `98bd249213ff99c1d934521ac0fa45a6f97ffc0c0dae8ca95afe3fbbe59cab7f` |
| `scripts/eval/bioassess_f_g4.py` | `fc742a71a203bfc4d163c754f7d7a70981e42ebbccc8c04d32e8d26d7e32ec54` |
| `scripts/eval/bioassess_f_taxa_bprime.py` | `77e0d6f3d37075e3f6cdc7cdf75c7138cdcda4cda0bc0f47b3030c87b1babc06` |
| `scripts/eval/bioassess_f_taxa_match.py` | `59d9d9898022ca853b94ce2c3f5f5f8c7dee29271246e7916dc476f583c5f279` |
| `scripts/eval/bioassess_f_ukdev.py` | `d1935e0b3adceabcfe71d32aaff8e184224f617e7bb6b02640d81f9488bf3a01` |
| `scripts/eval/bioassess_r3_memlmc_probe.py` | `be485121e0fca661457bc72f44ffe4203c36084127baa7ca959723f67be8cfa5` |
| `scripts/eval/bioassess_r3_register_codepin.py` | `4e4d7aad396e98dfd54bcc944ee88e0a20500064f64fbcff2817288170fa5f9c` |
| `scripts/eval/bioassess_r3_register_codepin_02.py` | `1df73afaff7b99b1cb97eea4594e5a21c89ee94cabba00200a87b0e004c00def` |
| `scripts/eval/bioassess_r3_register_codepin_03.py` | `df816d0f2f1cd8985f7b71e267704b6b9972337df10ef5132b42df612933923d` |
| `scripts/eval/bioassess_r3_register_codepin_04.py` | `51e40a0bf5365ff4121368452e1bbb7df2dc7a95625771b22174711d7802943c` |
| `scripts/eval/bioassess_r3_register_codepin_05.py` | `dd47a7e8c3555560f4b571486c93208aee559001ed9c17d01cb3799edc77bdfb` |
| `scripts/eval/bioassess_r3_register_codepin_06.py` | `ada1e0f436dd1e0168eed4b42e55f450010f484aeba22e636d82570ac7ebb668` |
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
| `sentinel/models/bioassess/fdev.py` | `47d8d937ccfb90e3b50b3a6b51aa2f546126568c78aa73f69c0c3c9d96e0002d` |
| `sentinel/models/bioassess/features.py` | `73840717838093739ff39fa23bb7df5650768cc25b3d817c097065c023e404dc` |
| `sentinel/models/bioassess/fevents.py` | `04473be0f1db60433882a1b4fa59ec25aef19c7ce2bfab091e47ec4a65f1c4bd` |
| `sentinel/models/bioassess/ffrance.py` | `b8bb21e00fcec6577fbd2ae52eb283195d0e6067b6dc593e96851daaefbb57b1` |
| `sentinel/models/bioassess/flabels.py` | `3b70020d0af2907891b24ceff409c104b452f7659cdeada266c1c431a153a4f4` |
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
| `scripts/eval/bioassess_r3_ma_loop.sh` | `2c230db9607ee980f887412333776adec42bf32473a64db212b1402ee8584772` |
| `tests/test_bioassess_f.py` | `5049075a4628ba77c78935614211857aaf019493deb6e5897966ec35b7a85214` |
| `tests/test_bioassess_f_testlook.py` | `04aad8af6b3296756461f479952c05b47e84a7b641059c4cf4db8a9b5b6757e4` |
| `tests/test_bioassess_f_ukdev.py` | `636f966e7c50ca628f2c986facd94d751a12eb9efdb6bec7b4ff8b6e1fa58be7` |
| `tests/test_bioassess_f_final.py` | `78adbfba1bd50ab028e4b4bccc1c671ed1b0669c2ca86c80c65170c12a9370f3` |
| `tests/test_bioassess_r3_next.py` | `62c711e14e5e7f70a3f6526d6f39da87a57ed16e3cfc1c97702a22085c4b2713` |
| `tests/test_bioassess_f_taxa.py` | `4ae24300cf34798a0285c76fde2fe5b0c3ae5084d7efd1dfaa0e25484280d716` |
| `tests/test_bioassess_f_g4.py` | `c8329100387e2505dfd86e11f4c4339b1b91ff6c1e9948925c4aea261818cb8d` |
| `tests/test_bioassess_f_france.py` | `78e6c214d7d1345a6d055a27bc687b06d26f6ea4327d1c9518a35bc5271be3f5` |
| `tests/test_bioassess_f_labels.py` | `735b04cf4452a8778c8258137ac02b8c952e4f86d310bd3fa7e749c9489ff70f` |
| `docs/preregistration/bioassess_f_protocol.md` | `480c765fb3f783b2d441f6aaeec6e6d263d42b9ccf15b2515fe23f9ef1ef099e` |
| `docs/preregistration/bioassess_f_lead_rulings.md` | `8d96e3c04ccf4c7beb0e22beff5c6733a50a079140219a9420431bbeecefb3bf` |
| `docs/preregistration/bioassess_f_comparators.md` | `d2508d509dc17aee67b8ede134c5ad6613555a441dcd84aa59ff5238ff95337d` |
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
| `$RUNS/bioassess/f_track/ukdev/design.pkl` | `eb2cf3d78471825aed15ffdb0a1339261000ac509a783013f2dd40d13188ea27` |
| `$RUNS/bioassess/f_track/ukdev/folds.json` | `69a18764f685525b19e2b96c17c97dafad1723731c20d606a8dea3d2810bd54c` |
| `$RUNS/bioassess/round3/memlmc_authors/run_memlmc_authors.py` | `42fcfca725fefcd525221783d245ba01949ed40b6b87e1b716e6274de1a8a6d3` |
| `$RUNS/bioassess/round3/memlmc_authors/runner_edits.json` | `c81c34cfd51718a6ea2c04f12806d0d98bfdda98977204c81d5e106758cd3332` |
| `$DATA/raw/memlm_zenodo_13138593/MEMLM-v1.0.0.zip` | `b6c55497857449b0a6d38f6d75b751b77bff7f1ce6cc75d36f1384f32728dd42` |
