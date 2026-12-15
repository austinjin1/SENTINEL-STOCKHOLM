# SENTINEL-Biota (registry `bioassess`): round-3 code-pin entry addendum_22 (pre-review)

**Status.** A code-pin entry under rulings part 3, P3-1, registered with `extra.pre_review = true` from
`scripts/eval/bioassess_r3_register_codepin_22.py`. It is **not stamped**.

It builds on addendum_21a (row `6e0509b168af`, stamped `580d15a14438`) and adds the replicate seeds the protocol
fixes:

> **§9.3:** "Ablations run seed 0. The confirmatory candidate of each track and its members run seeds 0, 1, 2 before
> the freeze candidate is written."
> **§7:** "On each side the predictions of seeds 0, 1 and 2 are averaged per row … An ensemble's seed *s* is the mean
> of its members at seed *s*." "Per-seed pairing. Δ_s = metric(candidate seed *s*) − metric(comparator seed *s*)."

**Code and tests only.** No French score was read to write it. No fit has run at seed 1 or 2.

## Scope: what may run at seed 1 or 2

From `decide` (row of the development decisions) and the UK design's §9.5 choice, the confirmatory candidates are
#2 `ma_full` on F-A (which serves F-T, §9.3) and #7 `ma_zs` on F-Z, the BioSet-MA member of #8 `ens_zs`. Their B1
members are `f_rf_member` and `f_lgbm_member` (#6 `ens_f`) and `b2_rf_zs` and `b2_lgbm_zs` (#8 `ens_zs`).

`check_seed` refuses everything else at seed > 0: the ablations (#1, #3, #4′, #9), every comparator (deterministic
comparators are repeated per seed at the look, not refitted), a member of the wrong track, and any seed outside
{1, 2}. A timing run (`--time-only`) is seed 0 only (§9.1).

## Changes

| # | Change | Code | Tests (fail on addendum_21a) |
|---|---|---|---|
| 1 | **`--seed` on the runner**, default 0. Seed 0 is development and is unrestricted; 1 and 2 are the replicates. | `bioassess_f_fdev.py` | `test_a22_only_the_candidate_and_its_members_run_seeds_1_and_2` (both seeds, every refusal) |
| 1a | **`_fit_unit` itself is exercised** (the lead's condition, 2026-12-15): the test calls it with only the heavy internals replaced, and captures the seed that reaches `MA.fit_ma` / `MA.fit_ma_chunk` and the seed that reaches `MA.inner_split` inside it. A stub of `_fit_unit` would have let the fit's own seed revert to 0 with the suite green, making all three "replicates" of the confirmatory candidate bit-identical refits of seed 0 while the manifests claimed three seeds. | same | `test_a22_fit_unit_itself_passes_the_replicate_seed_to_the_fit_and_the_inner_split` |
| 1b | **A replicate's `ma` registry row reports its own seed**, captured as `TrainingRun` receives it. | same | `test_a22_a_replicate_ma_registry_row_reports_its_own_seed` |
| 1c | **The checkpoint sidecar records the replicate's own seed** (it wrote `"seed": 0` unconditionally), and the **resume-point registry row** does too (S21). A seed-1 checkpoint sitting in `seed1/` beside a record saying seed 0 is a provenance fault, and addendum_23 hashes every checkpoint into the freeze candidate's `artifacts`. | same | the `_fit_unit` test now asserts the sidecar's seed, that it matches the tree it sits in, and the resume row's seed |

| 1d | **`predict_unit` refuses a replicate seed on a route that cannot carry one**: the multi-output RF route, bio.infer (it runs in R), and the `+rd` / `+aux` blocks, which are built at seed 0. The reviewer verified that none is reachable from `check_seed`'s allow-list, so this changes no behaviour today; it turns a future allow-list change from three identical "replicates" reported as three seeds (the S10 class) into a loud refusal. Added by the lead while this entry was open, because this entry owns replicate seeding. | same | `test_a22_predict_unit_refuses_a_replicate_seed_on_a_route_that_cannot_carry_one` (each route at seeds 1 and 2; seed 0 still runs them; no allow-listed replicate model is refused) |

**How 1c was found, and the lesson.** The independent reviewer re-ran **this entry's own test** with one added
assertion and printed `PROBE seed=1: checkpoint dir=seed1 sidecar seed=0`. The test already executed that line; it
just never looked at it. **A test that executes a line is not a test that checks it.** The same reviewer had already
caught the sibling fault in the `ma` registry row (S16) and the stubbed `_fit_unit` (S10). All three are the same
family: the seed reaches the fit correctly, and a record beside it still says 0. The rule for the next entries: for
every value a replicate changes, assert the value in every record that carries it, not only in the code path that
computes it. This is in the plan's backlog.
| 2 | **The seed reaches the fit, the prediction and the files.** `ma`: the checkpoint tree is `ckpt/<track>/<recipe>/seed<N>`, the fit seed and every `predict` seed are the replicate seed, and the registry row records it. `refs`: `fit_predict` takes the seed, and the prediction file and its sidecar are the seed's. `stored` and `_unit_frames` take a seed, so a seed's completeness is read per seed. | same | `test_a22_a_replicate_never_touches_a_stored_seed_0_file` |
| 3 | **A replicate seed drives the inner validation split** (`seed=seed`), matching the installed stamped `bioassess_f_ukdev.py:260-261`, which already reseeds it. The stamped **outer** split is untouched: only the partition drawn inside training is reseeded. | same (`_fit_unit`) | `test_a22_the_ma_replicate_path_carries_the_seed_to_the_tree_the_fit_and_the_split` (it also asserts the source reseeds the split and cites the ruling row) |
| 4 | **Seed 0 is never touched** (the one property the lead asked the reviewer to check against the real files). Every seed-1 or seed-2 path carries `seed<N>`, so a replicate cannot write a seed-0 file. The test asserts the stamped seed-0 parquet and sidecar are byte-identical after a seed-1 run, that the replicate's own file exists under `seed1/`, that the sidecars record 0 and 1, and that the two predictions differ (a replicate is a different fit of the same model). | same | `test_a22_a_replicate_never_touches_a_stored_seed_0_file` |
| 5 | **The look's per-seed input manifest:** `replicates --track T` writes `replicates_<track>.json`: which seeds are complete per model, the missing ones, the candidate and its members, the ensemble-at-seed-*s* rule (§7) verbatim, the seed rule (§9.3) and the C7 disclosure. It reads stored predictions only: it fits nothing and scores nothing. | `stage_replicates`, `replicate_inventory` | `test_a22_the_replicate_manifest_lists_the_seeds_the_members_and_the_ensemble_rule` (an end-to-end run that asserts on the written file, per the a21 coverage rule) |
| 6 | **A timing run is seed 0 only.** | `stage_ma` | `test_a22_a_timing_run_is_seed_0_only` |

## 2026-12-15: what a replicate seed drives (lead ruling, row `8d14a3f87acc`)

Dated line, recorded **before any seed-1 or seed-2 fit has run**.

I first staged the inner validation split fixed at seed 0 for every replicate, reasoning from the M5-X analogy. The
independent reviewer of this entry objected, and the lead ruled
(`docs/preregistration/bioassess_round3_lead_ruling_seed_inner_split_20261215.md`, row `8d14a3f87acc`):

1. **A replicate seed drives the inner split: `seed=seed`,** matching the installed, stamped
   `bioassess_f_ukdev.py:260-261` (pinned sha `d3496fab…`), which already reseeds it. The French runner is brought
   into line with its UK sibling; **the UK runner is not changed**.
2. **Why.** Holding the inner partition fixed removes a real source of run-to-run variance, so the three seeds would
   agree more closely than the procedure warrants. That narrows the per-seed deltas and flatters the seed mean on
   exactly the robustness conditions a positive label needs (protocol §10 row 1: per-seed Δ > 0 for seeds 0, 1, 2).
3. **The stamped outer split is untouched.** Only the inner partition drawn inside training is reseeded; the outer
   split and its sha stay as stamped.

The code now reads `MA.inner_split(..., seed=seed)` with the ruling cited at the call site. No replicate fit had run
when this was decided, so nothing is re-run and nothing is discarded.

## Budget

Measured at seed 0, per seed:

| Work | Per seed | Two seeds |
|---|---|---|
| `f_lgbm_member`, 2 tracks × 6 targets × 8 units, 0.572 six-thread job-h per (target, unit) pass (72 measured passes, mean 0.86 h wall at 4 threads) | 54.9 job-h | 109.8 |
| `f_rf_member`, 8 units × 2 tracks | 2.8 job-h | 5.6 |
| F-Z members `b2_rf_zs`, `b2_lgbm_zs` | 1.1 job-h | 2.2 |
| **CPU total** | **58.8 job-h** | **117.6** |
| `ma_full` (F-A, 8 units, ~0.44 GPU-h each; it serves F-T) | 3.5 GPU-h | 7.0 |
| `ma_zs` (F-Z, one fit) | 0.25 GPU-h | 0.5 |
| **GPU total** | **3.8 GPU-h** | **7.5** |

The ledger stood at 218.1 of the stamped 1,100 six-thread job-hours when this entry was written, so the CPU
replicates take it to about 336. **Before the run I re-measure one `f_lgbm_member` pass at seed 1 and stop and report
if the projection would cross the cap.**

## Tests

(2026-12-15, `nice -n 15`, 4 threads; staging copy with its own registry copy; the tests sandbox the registry.)
- **Mutations**, all in a scratch copy, all KILLED: the fit's seed reverted to 0 (S10); the inner split reverted to 0;
  the checkpoint tree hardcoded to `seed0` (S6); the `ma` registry row's seed reverted to 0 (S16); the prediction
  seed reverted to 0; the `refs` prediction file reverted to seed 0; `check_seed` allowing every seed; the checkpoint
  sidecar's seed reverted to 0; the resume-point row's seed reverted to 0 (S21); the seedless-route refusal removed,
  narrowed to drop `+aux`, narrowed to drop bio.infer, and made to fire at seed 0 as well. The reviewer ran its own,
  including two I had not: dropping the seed from the **chunked** fit specifically, and making the sidecar report a
  constant 1 rather than 0, to check that the new assertion tests the actual seed and not merely "not zero".
- **Failing before.** On a copy of the stamped addendum_21a tree, 8 of the 10 tests fail: the seed rule, the timing
  rule, the byte-identity test, the manifest, the `stage_ma` path, `_fit_unit` itself and the registry row.
  The 2 that pass there are the
  invariants on the **real** stored files (next bullet), which assert a property of the stamped layout that holds
  today and must keep holding.
- **Against the real stored predictions, as an invariant** (the lead's and the reviewer's condition):
  `test_a22_the_stamped_seed_0_set_matches_its_recorded_fingerprint` compares the real seed-0 set with a **recorded**
  value, `SEED0_FINGERPRINT` = `7b8b98af1acffadd7ccbf2657a99fcb9354eb185083663ac96bdfbe6dafa6c58` over 786 files
  (each file's path and size, plus the bytes of every file under 2 MB), taken before any replicate fit. It also
  refuses any seed directory outside 0, 1, 2 and asserts no replicate file lands in a seed-0 tree. A replicate only
  adds files under `seed1` / `seed2`, so the value does not move; recomputing it needs a dated entry. Both real-file
  tests carry the same `skipif` for a host without the stored predictions.
  `test_a22_the_real_runner_puts_every_replicate_under_its_own_seed_directory` takes the real track, model and unit
  names from disk and asserts that each replicate path differs from the seed-0 path, sits under its own `seed<N>`
  directory and is not inside the seed-0 directory, and that every stamped sidecar records seed 0.
- **Staging copy**, every M5-F test file: 301 passed, 10 skipped.
- **Repository:** no test runs between installation and registration; the repository run follows registration.

## Pinned files


## Recorded for addendum_23 (the freeze candidate)

`sentinel/models/bioassess/ftestlook.py:95` carries a stale comment reading 36 beside
`HOLM_FAMILY = F.HOLM_FAMILY`, while `ftrack.py:82` sets `HOLM_FAMILY = 72` ("3 tracks x 6 targets x 2 metrics x 2
candidates", amendment §1.2). The code is the stamped definition (lead ruling C7): the freeze candidate's
`holm_family` is **72**, the stamped maximum, and the realised **m = 20** is recorded separately. `ftestlook.py` is
pinned and is **not changed**; the discrepancy is a documentation error and is in the plan's backlog.
| File | sha256 |
|---|---|
| `scripts/data/bioassess_f_extract_chemistry.py` | `5a3638919b08c9c06d94dcc044a29ccc71fe7d4be55289980da46af8b56b9d08` |
| `scripts/data/bioassess_f_extract_inputs.py` | `ba82d806f9c8cda4b971c14cf4614ade314e7d52ff2d0d32ee4c880c53563376` |
| `scripts/eval/bioassess_f_chunk_plan.py` | `129568e85ac57f4cab2ee2d0748276eaedb2016f425198814e0ea10cf8c659d0` |
| `scripts/eval/bioassess_f_fdev.py` | `ece1f538b74ad8d1542664ea26c34d47069358e9c6059203481cf9d3b7316fdc` |
| `scripts/eval/bioassess_f_final.py` | `5ff7ba9b5453f93f58cce877e7e8c2fb3da584b95bdbd017266e9a307ce3c1b4` |
| `scripts/eval/bioassess_f_g4.py` | `96c9973c330f52c6cfbe331d8b1ce4ba52bed348e18477cb99a5126f2b7c0fc4` |
| `scripts/eval/bioassess_f_memlm_fdev.py` | `37d1f198c8389c36ebc7b10e5722d9a3b2fdd82166f017d878e1d5842c350ae9` |
| `scripts/eval/bioassess_f_taxa_bprime.py` | `77e0d6f3d37075e3f6cdc7cdf75c7138cdcda4cda0bc0f47b3030c87b1babc06` |
| `scripts/eval/bioassess_f_taxa_match.py` | `59d9d9898022ca853b94ce2c3f5f5f8c7dee29271246e7916dc476f583c5f279` |
| `scripts/eval/bioassess_f_ukdev.py` | `d3496fab9712a31d0d428926756f4c4952e30236ea5bc0df1bc1dc8cb7bc01d0` |
| `scripts/eval/bioassess_r3_ledger.py` | `cad5ba998197b5fbbe6e74d62c93a5f1f8442005a57039d1bf3b8837b0b714f6` |
| `scripts/eval/bioassess_r3_memlm_dia_probe.py` | `347c9658a6e58908c744aaf20c903324eba9518fe7d6ec37699d7c1cb82f8356` |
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
| `scripts/eval/bioassess_r3_register_codepin_15.py` | `685e3a1767a95459ff99da4498972b4afe80bf1dc8d8443dd0512951f09419c4` |
| `scripts/eval/bioassess_r3_register_codepin_16.py` | `d26b0cf1b8724d07192dbd0644e067f1020fc5f7ec04be7cc5b96c0cd48c79c7` |
| `scripts/eval/bioassess_r3_register_codepin_17.py` | `4d6a24948cde88e23a3bba5545baaacb0f17496d8dcd9ff5c76063141a5a8b2c` |
| `scripts/eval/bioassess_r3_register_codepin_17a.py` | `a3b86909f631dd1836de7aa013e334a8dd71964c37c4cdef085e6b062b1a870a` |
| `scripts/eval/bioassess_r3_register_codepin_17b.py` | `237843f10fa81ffbb3b9efd07dca000ecb97052d7aee20bf317ba4c46cbf770e` |
| `scripts/eval/bioassess_r3_register_codepin_17c.py` | `b4d75332c72a357885a55ee1e8eabfa4eb6b6b77bd0746609c1775cdcc351967` |
| `scripts/eval/bioassess_r3_register_codepin_18.py` | `1ad2afcf1cf998ee75fc674ed64de3305022ab48122e06f0f26dda1ea308bd95` |
| `scripts/eval/bioassess_r3_register_codepin_18a.py` | `0613a4e00b74155ea957bd8a7c0d39175d9acc3e4a4378311d9e3e4db2da3bc2` |
| `scripts/eval/bioassess_r3_register_codepin_19.py` | `e09b78dfe442ed6a92db90465bdd6ac37c0f45f8afb07788c6ea2fdf39873133` |
| `scripts/eval/bioassess_r3_register_codepin_20.py` | `9f1290572fbef216d6cdf320fb0a18a7ecaea602f924738ea034f1380d8e2dfc` |
| `scripts/eval/bioassess_r3_register_codepin_20a.py` | `ecced213c2ab88f5b96f17ec7e5e9697d9eb289cfdaa54bee7a730546ab5578c` |
| `scripts/eval/bioassess_r3_register_codepin_21.py` | `d44fd258a520034182120ec93a447fa2db198c9681b98ed8e155ca8c5439a5d5` |
| `scripts/eval/bioassess_r3_register_codepin_21a.py` | `b8cae53d63f88c926a03af55352a450545a936ce24a28c0dc933c557300b24b6` |
| `scripts/eval/bioassess_r3_register_codepin_22.py` | `568661d4d0c90d4a5efeea830cda44f1c20790a811df9baa96281ebf05118234` |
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
| `sentinel/models/bioassess/fdesign.py` | `1f6b284cecba08ead7984558a3aa2238db4fd469d1bcf58406fdc3f98b883913` |
| `sentinel/models/bioassess/fdev.py` | `cc3ecf8f4f59a04bbba376184b967b8e1f527677752833d68524b2cc8a3ac1b7` |
| `sentinel/models/bioassess/features.py` | `73840717838093739ff39fa23bb7df5650768cc25b3d817c097065c023e404dc` |
| `sentinel/models/bioassess/fevents.py` | `04473be0f1db60433882a1b4fa59ec25aef19c7ce2bfab091e47ec4a65f1c4bd` |
| `sentinel/models/bioassess/ffrance.py` | `083d32b21e15eae77a76daf7f1c5fe54f490457dc60bdfc4ec9aeedc42d99ef7` |
| `sentinel/models/bioassess/flabels.py` | `3b70020d0af2907891b24ceff409c104b452f7659cdeada266c1c431a153a4f4` |
| `sentinel/models/bioassess/fledger.py` | `9a17b6adb1b38eb2f6572d1954a68229c7b9ede041c664a279513b1dc9fcbc4d` |
| `sentinel/models/bioassess/fnext.py` | `2012c9375d92ff560f44c8bba633d5b9ab73a52cb2b4deafbdc4b942d57bf497` |
| `sentinel/models/bioassess/fregion.py` | `5508266b56d022dee06dcf3165396d8d9bf891886b198d9fdbf3db23dc4e983b` |
| `sentinel/models/bioassess/ftaxa.py` | `f0e9b25015cab3657a70e4b7c5b4e094c30d209519fc8c48167f26f942747dad` |
| `sentinel/models/bioassess/ftestlook.py` | `cd86f182aa53d88db386b282416671e9b39caddb561927e9edbd7b5b843fd7aa` |
| `sentinel/models/bioassess/ftrack.py` | `ab5667653e8f4c77b38ac0e3ae8736d324f54d8781f892d0862694591b67ea69` |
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
| `scripts/eval/bioassess_f_g3.py` | `58b3cae377db11aad4e1043efaa125bf5f9ab65c265db08f812ec83be8140a44` |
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
| `scripts/eval/bioassess_r3_memlm_lanes_15.sh` | `13c1be9bef24493720857881034c647f85659610044348e58e728711f5cc4001` |
| `scripts/eval/bioassess_r3_ablation_15.sh` | `1d1b1ab6dc5787fc0814509caab9ada435935378552c9b8cb8f746b9b4a01d4f` |
| `scripts/eval/bioassess_r3_ma_ablation_loop_15.sh` | `2178bc34fa032c200925a9c2bf625db73d2ba73122c25d76d88b22568e0fa3bc` |
| `scripts/eval/bioassess_r3_postg4_16.sh` | `bfc415ecebd96bd96d1b770bdf784ea748df752313c18570d6e5ff2e8e25e5d0` |
| `scripts/eval/bioassess_r3_memlm_lanes_16.sh` | `65ba50822887e5a03ae0d2d6463a331534395f197fe7d59344c1243b80e65d03` |
| `scripts/eval/bioassess_r3_rebuild_17.sh` | `7d15f73bba5a43fc4a169dcdc5c90b6554721011aca17f92db63f10865fea41c` |
| `scripts/eval/bioassess_r3_postg4_17.sh` | `727f7de090104efc84fdbcbdc58ba4dc2915fec95ddbfd68f704095bb9bd3e5f` |
| `scripts/eval/bioassess_r3_memlm_lanes_17.sh` | `18148ec998fa72c1b638351bf543e3e83df34907493574d202febd6a4f0c24f4` |
| `sentinel/core/gpu.py` | `2a10c92c2c19f720849b022f9a86cfb897f73e98dddfbf24a301ee12d84fa1de` |
| `scripts/eval/bioassess_r3_rebuild_17a.sh` | `d18a8384f1c9bf4495052dc9e8d59da8efa93cca743d41166efbb054495cab6f` |
| `scripts/eval/bioassess_r3_postg4_18.sh` | `e22d7834079d15470e600918060d3f6b86bf577e7753438cd790ecc76a218324` |
| `scripts/eval/bioassess_r3_memlm_lanes_18.sh` | `a6702dea752852232478b242058bd1b12b6cced9ce6fc47f8db6dea5151112a4` |
| `scripts/eval/bioassess_r3_cpu_rules_19.sh` | `234570cc4f8bd34b240afe08f1a544d829c6d9e1f7a4030319cf005073e508b1` |
| `scripts/eval/bioassess_r3_memlm_units_19.sh` | `94efcf9897c0454725cf5f46ee82f299564977d6fd4b9ceb848efb75b0e41f48` |
| `scripts/eval/bioassess_r3_postg4_cpu_19.sh` | `26ece9ced64d535863cf5a18b295b68d7a33effc3f4852695ed3abb6b3b56f5c` |
| `scripts/eval/bioassess_r3_postg4_cpu_20.sh` | `b92f895de76ddb2988225e8d73f045b6c4a376c39291f69ae9a2b1376beed614` |
| `scripts/eval/bioassess_r3_member_units_20.sh` | `23398917d0a73bb010a2e33205154cb24f6feca25383781a221b2d061fd7897c` |
| `scripts/eval/bioassess_r3_memlm_units_20.sh` | `899c932a0084a21663bbd28e5b2344f8859301ee2c234a443f031df289ac864e` |
| `scripts/eval/bioassess_r3_member_units_20b.sh` | `a380981bb863dee78925165c91d2032ef3d9a5ee95bbef0749c4f79099751c32` |
| `scripts/eval/bioassess_r3_memlm_units_20b.sh` | `781fd667bfab1f49f5ffd5b1376e51ac524578e0126d5b32db56d6f74c903c0c` |
| `tests/test_bioassess_f.py` | `476c2ffd4a0dba81ef1ec2e0c6e6e4b03b043d58c72e556d2bd507f23e8a2d89` |
| `tests/test_bioassess_f_testlook.py` | `fd2f2398e3219839c577301a1119fc0030acc73fd4d4ed2c3478caf40bc4b4a6` |
| `tests/test_bioassess_f_ukdev.py` | `33b0b327c89745f35bb4881b55db388e72858540c953668c329509389d509e99` |
| `tests/test_bioassess_f_final.py` | `7ac0ea54ec5c6c917d40f95a337279b7284c3b158b25774d609488deb4d4a33d` |
| `tests/test_bioassess_r3_next.py` | `20d96a1987d52eeca8f8bd970782441947307a5f49f55d8142f68a5d4de7d958` |
| `tests/test_bioassess_f_taxa.py` | `4ae24300cf34798a0285c76fde2fe5b0c3ae5084d7efd1dfaa0e25484280d716` |
| `tests/test_bioassess_f_g4.py` | `c8329100387e2505dfd86e11f4c4339b1b91ff6c1e9948925c4aea261818cb8d` |
| `tests/test_bioassess_f_france.py` | `78e6c214d7d1345a6d055a27bc687b06d26f6ea4327d1c9518a35bc5271be3f5` |
| `tests/test_bioassess_f_labels.py` | `735b04cf4452a8778c8258137ac02b8c952e4f86d310bd3fa7e749c9489ff70f` |
| `tests/test_bioassess_f_ledger.py` | `106cfab7606c0b9c4755dd469c743b3bbcf1b6b5f8893a547ed93b8eeef9bf8e` |
| `tests/test_bioassess_f_fdev_runner.py` | `d05ab8c89f516329b801fee3be9d29fd7f8f518f78335cad9546d41cf17bc4f6` |
| `tests/test_bioassess_f_fdev_a11.py` | `4ca0030c9ed8903cae9e209a8afe32d33418b576d294dc593c9e5ac20c6377ef` |
| `tests/test_bioassess_f_memlm_fdev.py` | `06d4f59355635cea0ae047fba27ddd743ebfd5b25e6e39840b36ec604cb01b09` |
| `tests/test_bioassess_f_variants.py` | `371c7641b444f0020951a09291db58af325c5bbfd4a650b96bca1cbdb02fb5ac` |
| `tests/test_bioassess_r3_a14.py` | `127326df0d764d21a7104c403e240dde4e323f4fb2009ede013ecef0a07dbf22` |
| `tests/test_bioassess_r3_a15.py` | `02b24cec518a775cc571e8f762298ccc1736c8d27fd8033303f6885aa7143dac` |
| `tests/test_bioassess_r3_a16.py` | `990dc56ee751630f34472a839d3fb923ff7548ca0d87126add38d5e246f1485d` |
| `tests/test_bioassess_r3_a17.py` | `68af45c43c0dbde8a16aa89703148f4fd78978e02f12442a7f0339a3a482026b` |
| `tests/test_bioassess_r3_a17a.py` | `75fe9a5123261c7fca5db10ba8db35d0388e25a384b7e04772f3838955ec824b` |
| `tests/test_bioassess_r3_a17b.py` | `59abcf7246afbf85b8ae3208220d3118cc8268afe11dbd4c8632d9cab5346c83` |
| `tests/test_bioassess_r3_a17c.py` | `4186574dcf9bcae8b1979e91bd167adf44bceeb8f9b8f96335635b18be252b4b` |
| `tests/test_bioassess_r3_a18.py` | `fb46403c8a676609c5e0579e7d4dc92bd23484fb6916601509d3d2a2633ae7dc` |
| `tests/test_bioassess_r3_a18a.py` | `168f16736f4dbcc873055cd655f49c2e22ee54ca23ec1a61e52e9dd64c7b720a` |
| `tests/test_bioassess_r3_a19.py` | `e9e2f2009a62fb2474f89f20266bc379850920befcef153ab3d5ed53648069ec` |
| `tests/test_bioassess_r3_a20.py` | `dc170a2c980e9f44e3fcfe777ebb636c890700a6d251afed17b3000111676e22` |
| `tests/test_bioassess_r3_a20a.py` | `beb4eddb4f8167aa6a5cd906b7617598a54490d8381c6f8243a0f276b8b707f3` |
| `tests/test_bioassess_r3_a21.py` | `bfee3f15df5f9d2ca19a15b34e26a8ca6c920b0dcd4373875f5e592320eb12a7` |
| `tests/test_bioassess_r3_a21a.py` | `8e9ea7402a766d4e2bcb16ad77e776ec1e721aad4376527361654aefce124822` |
| `tests/test_bioassess_r3_a22.py` | `b11d42fefdd9904600de95864733d90f8b739e5d7907893ced9a9f0f98f70954` |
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
| `docs/preregistration/bioassess_round3_addendum_14.md` | `a31b8f1ddeef6545118c9a72f39f1926c5b9c59556e360cff160e3d6cf60ec5f` |
| `docs/preregistration/bioassess_f_codes.json` | `0ff690c7db0c3402c0fba62eb899ff0c58194e305208065ee99d73c2baeeab04` |
| `docs/preregistration/bioassess_round3_addendum_15.md` | `9cf4e536bc8a2896c6cd250aa9fa348ef1961e455472ebf0536754a68fec1d87` |
| `docs/preregistration/bioassess_round3_addendum_16.md` | `f9b2d4654139090f53867b67f654bffa2dac675e9dc68eccf58e2617e567e4a1` |
| `docs/preregistration/reviews/bioassess_addenda10_15_review_20261208.md` | `5470501f8f64311aec4fbcbba66c85c8035436c3e3cc8940d2e561c554661b32` |
| `docs/preregistration/bioassess_round3_lead_ruling_methodcodes_20261208.md` | `fa88ffadc65131df01df593e6835151ceae91d5a78927bccf8b74f3dcc35b48e` |
| `docs/preregistration/bioassess_round3_lead_ruling_methodcodes_20261208a.md` | `40e6f50458641ec580c8cf910d9540dac784ab12018de220437ee63ad67a6893` |
| `docs/preregistration/bioassess_round3_lead_ruling_methodcodes_20261208b.md` | `d7f0fc0107e77e8543dd3ec711542ed709c3d6ea5c567e1a5b2a0411b467c006` |
| `docs/preregistration/bioassess_round3_lead_ruling_methodcodes_20261208c.md` | `772b5435766adb5ffd09890ea523004c244bf3992017a5b4268577e73632191d` |
| `docs/preregistration/bioassess_round3_lead_ruling_methodcodes_20261208d.md` | `b8714d379490243e8cbe490ca519453ff5a277cb687656971a94678b7b552af4` |
| `docs/preregistration/bioassess_round3_addendum_17.md` | `4c487506d5f889cadbfad3b61e29a206bb047f4c8d43bd822d539faa905bdd55` |
| `docs/preregistration/bioassess_round3_addendum_17a.md` | `5877ca84f37a89db27a8f8c097f641f244f0bc03a4ca3ffb62ffe4c38e8be3d3` |
| `docs/preregistration/bioassess_f_split.json` | `2eb3549a1b7d007843611d24d324fcc4cbfd97f49b4134189ee687082c503de3` |
| `docs/preregistration/power_f_v1.json` | `8cb39628b165d797fc859a7873e5f346d312a2b561b8f0c348861a69faa57ed5` |
| `docs/preregistration/bioassess_round3_addendum_17b.md` | `61d53b29c39052882a420393a6221f9eb8109f1cb40aa7dd53e5789e11b526d2` |
| `docs/preregistration/bioassess_round3_addendum_17c.md` | `349730dc726524d2afe994bb4ec5b6dfaaa76c4ded57c1c5ee2bf1e2ed8865b0` |
| `docs/preregistration/bioassess_round3_lead_ruling_b7_memlm_diatom_20261208.md` | `1d6d45d89ff86d3567b3ac19b11afb107b68474be67da6f2f9d2f637960c8845` |
| `docs/preregistration/bioassess_round3_lead_ruling_b7a_memlm_diatom_form_20261208.md` | `3450b2da26c8eb2c9dedd364f120b8f2d0ee478f44e16e4dd67d4cf6a48fba26` |
| `docs/preregistration/bioassess_round3_lead_ruling_methodcodes_20261208_erratum.md` | `877b7cf22f73c59125f5874c244e66033b65902d7d94f6eb343656f5556321c2` |
| `docs/preregistration/bioassess_round3_addendum_18.md` | `e343c0ac814279e019f873f62ead6372504ee40df1be693de0a44865a2fe64ca` |
| `docs/preregistration/bioassess_round3_lead_ruling_b13_20261208.md` | `10f59960dcc427da864c0e504c46b7bbfdad9c83afc076665bdabad043799c4d` |
| `docs/preregistration/bioassess_round3_lead_ruling_b13a_20261208.md` | `50ce2b334f8755da24209c77e4241a62c82e8203ec19255cdce67e5aef5f511d` |
| `docs/preregistration/reviews/bioassess_addendum18_recheck_20261208.md` | `027844d74f58cf2298d85009206724713a5dd632946dfa6a540809b0e8b93f54` |
| `docs/preregistration/bioassess_round3_lead_note_test_artefact_rows_20261209.md` | `84bacb627fe7f0588c45d3e5f9238d8744d3c9f27602a474e3062497df1eb831` |
| `docs/preregistration/bioassess_round3_addendum_18a.md` | `396f2d6f08dedcc6b1ab0bc036e34a9ea69d193e5a8ad0fb1f2c9a86d2e7c9c3` |
| `docs/preregistration/bioassess_round3_addendum_19.md` | `9c2a467185d7b512690ed1de3682fddf6e0f26c734441bc79a6c98170641ce30` |
| `docs/preregistration/bioassess_round3_lead_ruling_published_only_20261209.md` | `1c99ca7e4109bcc982e1d658276c847ee68f54264ae0c2bf9235ea87b5411638` |
| `docs/preregistration/bioassess_round3_lead_ruling_published_only_a_20261209.md` | `94bd792b738adc2abc6fbe9149be9610571b6df2ece6422d414e7c66077a141e` |
| `docs/preregistration/bioassess_round3_addendum_20.md` | `0a398ca657555e7f92162b1b4613a30a4eda5a28de6218fb405544a1383cd785` |
| `docs/preregistration/bioassess_round3_addendum_20a.md` | `cd3e6b2e653e4f5b9498422eec02fa36fe82167dcfb28e17d75982ed46b8ae29` |
| `docs/preregistration/bioassess_round3_addendum_21.md` | `f2da403457285737f83292e04bd4a3eb1e5e70d79d8828543208cf2877922b1f` |
| `docs/preregistration/bioassess_round3_lead_ruling_c7_d4_tie_20261215.md` | `136ed2192cb2569f54db49752d8e3e0536d525fd224ed827ba75dd025e6b3cff` |
| `docs/preregistration/bioassess_round3_addendum_21a.md` | `f4583ef2052ae794223894bd3cd34232d7d8cd61660a7af98549f056524aa36f` |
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
| `$RUNS/bioassess/f_track/fdev_r3/ckpt/F-Z/ma_zs/seed0/all.pt` | `59e1ca511768cd98d9769e80961cf18a959a999aa274437fc6cff99bcfb32efc` |
| `$RUNS/bioassess/f_track/fdev_r3/ckpt/F-Z/ma_zs/seed0/all.pt.f_train_ids.json` | `3f5fac4bfb38941f0a64994d185dd119e33f0a019cb8d74075439d8357f982f3` |
| `$RUNS/bioassess/f_track/fdev_r3/ckpt/F-Z/ma_zs/seed0/all.json` | `406c6414983e327c5801de493397063965d3c087084dcf9ba04c9ae7f283ba3e` |
| `$RUNS/bioassess/f_track/fdev_r3/ckpt/F-Z/ma_zs_inv/seed0/all.pt` | `dde9d491b8d1f1e4e8e120d58e15376930e4d36d2d3c691aef79a8d67455261e` |
| `$RUNS/bioassess/f_track/fdev_r3/ckpt/F-Z/ma_zs_inv/seed0/all.pt.f_train_ids.json` | `fef1b5ad263f28f8d3246eb261bf8faeccecd2ffc7152302d18ea47f71d89a83` |
| `$RUNS/bioassess/f_track/fdev_r3/ckpt/F-Z/ma_zs_inv/seed0/all.json` | `248d060bf193b126e16a9be51a31b9e293a84af70bfa1c99c6f45df679756608` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_0.json` | `19d0fd19f22432470819553da320e600322f52c668a8ea454ad968511c2732a0` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_1009.json` | `fe151c3c3ef815964bd084798e6d283e032eaea428bfebebcaa4b27c35903d81` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_1019.json` | `aa605af9e0aff64bc70445ac1bf48c2916047e4bc7049fe71bc275161a53af9a` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_1021.json` | `ef5bd1c315ed3bbaaaf3bb5d0f7a9ec0aab329444048d707faf14e911fa24a14` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_1025.json` | `fbee41b149c4865ab1cf664516ed5e1e7e3d8d4fc44bf1eb210e7376006f0a54` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_1029.json` | `71457715cdc777bbdf8df3b7c85615ba60846c8716c6f526dfedc5f627cbc74a` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_1221.json` | `ca9c38e962045bea0fe47ed3c470ca5da51b013b96f5fc3c0434f2cfb53abd7f` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_1457.json` | `8ad6ce49d851e945bf27ac329b6dfafd926801946960717b711cda796fc5107e` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_1458.json` | `ae43369fa30c1d9a9586a978f239c322db80fae1538de79027233aebf184c6c7` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_1497.json` | `ddd03ef5715b6dcd4d58259a4f139d2cc77f88081f29c88bed4a675516699079` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_1498.json` | `986f57e15ce34bb22c7b56319aad262b3ad32518a4666a37d9b8061a10c1de31` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_1500.json` | `7c5b32a5b7514475b0a3ed11659b067251b3ab7eb29fcf3d354890ab0055f18b` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_1536.json` | `c018f7b42ba7540a76c1b667731368a44e46bc7086a9e8435081ac7813f929fc` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_206.json` | `985d37c9f1c979e58315f03f5a059b8adb29d80a50b040949dcc055690daa295` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_360.json` | `c513249c25c364ed478ae824a5bda3ee61edafa7c1b75fee0869af64f0af0b7e` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_387.json` | `64a59af99f8656918d9021baf8aa4e23c46f9841a9731e559d3e8e75c33359ce` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_471.json` | `422af75b04f1cb5493378b187573dd51ca818b8da134f6b84138acb788a4513d` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_598.json` | `c34f60a43372125cdc769296fb26ff4e56b717d3691cacc79dc78ee19c85f252` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_675.json` | `c816cfa14715e3c3df7a834e8467fcb0f114265a0bf98f9c4584fa1c96665e8c` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_704.json` | `514012638460939be95262ed65fd600ff693d5f0c131557d2c44196880e2052d` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_707.json` | `dc1214d321dae78018fb510b42e460a9781d34f2639f50a5ab28b112b544023e` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_726.json` | `0954667b47dae30afba658fac15db69e91cd7e36b6c6c4548920c5b829f7bdc0` |
| `$RUNS/bioassess/f_track/reference_docs/sandre_met_734.json` | `f63e11046d83efdbf808f3776285aa699fd44d736748681d42fd9347e75c6444` |
| `$RUNS/bioassess/round3/g3/g3_counts.json` | `23c8ceedd0892fca0caeb581d17c7b9f63f47cbbdc5b4de78bafc8053779ee0d` |
| `$RUNS/bioassess/f_track/fdev_r3/design_inputs.pkl` | `109a89761256cf4e7d40a2468ffc010f67ba53b4857a180db5c505a5b8d1529a` |
| `$RUNS/bioassess/f_track/fdev_r3/design_inputs.json` | `02fc2249b6c554be553d64f5e9c88b06ebbfcce645d0b9e4c73bd32f2b858b9a` |
