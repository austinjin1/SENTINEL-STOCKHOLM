# SENTINEL-Orbit (M2): independent review of the arch-v2 comparator code before `select` and `finalize`

**Reviewer:** independent reviewer (AI-assisted), commissioned by the lead. I did not contact the M2 agent.
**Opened:** 2026-12-09 05:33:53Z. **Completed:** 2026-12-09 06:20:44Z. Both times are from `date -u`.
**Repo:** `SENTINEL-STOCKHOLM`, branch `v2-rebuild`, HEAD `81a0697`.
**Runs:** `sentinel_runs/orbit/v2/comparators/base` (arch-v2, dev_v5m, fit scheme `base`) and `sentinel_runs/orbit/v3/comparators` (Atlas).

**What I did and did not do.**
- I ran no `select` and no `finalize` on real data. No comparator validation number was computed.
- I wrote no registry row and changed no repo file other than this one.
- Every test, experiment and mutation ran on synthetic data (the arm tests' `_synth` table) or on scratch copies of the code.
- On real artefacts I read only metadata and stored predictions: member specs, seeds, rounds, finite counts and row hashes. I read no validation label and computed no score.

**Authority read in full:**
- `orbit_arch_v2_amendment.md` §2.4, §2.5, §3.5 and l.345–373;
- `orbit_arch_v2_lead_rulings.md` R-10 to R-14b, R-17, R-18 and R-23;
- clarification 01 (K-2, K-3) and rulings 02 (a)–(i);
- `orbit_comparator_family_list_20261112.md`, the stop rule and its addendum 01;
- `orbit_round3_lead_rulings_07.md` (O27, O30 F3) and rulings_02 O11.

## Verdict: **PASS WITH FIXES**

The code implements the stamped families, and the experiments found no leakage.
- **Leakage.** I perturbed every label outside fit and inner rows. Every fitted member and every finalize refit stayed bit-identical. Out-of-fold predictions are truly out-of-fold, for both the stacking and the R-11 chains (§2).
- **Selection** is mechanical. **Code freeze:** nothing changed after 05:05Z, and every pinned file matches pin `d48a0d370d66`.

Before `select` and `finalize` run, four items need action or a lead ruling (§4, F1 to F4). One of them could weaken a comparator: F1, the joint MDN_B head is not the published covariance form.

**Correction to the brief.**
- The arch-v2 comparator members were **not** fitted under the round-3 pins.
- All 1,528 member files were written on 2026-11-13, between 06:31Z and 02:43Z the next day. They came from `scripts/train/orbitv2_comparators.py` at sha `6570458c…` (git `3b195e0`), per the 9 `cpu_hours` rows of `orbit_v2_cmp_dev_v5m`.
- That script is in **no** round-3 pin. The pins hold `orbit_v2/comparators.py` only, through the Atlas entry `orbitv3_comparators.py`.
- The Atlas comparators (`v3/comparators`) were fitted on 2026-12-08 under the pins. Atlas is killed, and by O30 F3 its comparator set is no claim comparator at M2S. I reviewed it for leakage only (§3, item 2).

## 1. Files and hashes in scope

| File | sha256 (12) | mtime / ctime (UTC) | In pin `d48a0d370d66` |
|---|---|---|---|
| `scripts/train/orbitv2_comparators.py` (fit, `select`, `finalize`, `predict_rows`) | `2a6dda7efc67` | 2026-11-14 07:51:42 / same | **not pinned** |
| `sentinel/models/orbit_v2/comparators.py` (families, R-10, R-11, R-14b, `select_member`) | `3ee0028489a8` | 2026-11-12 08:46:54 / same | equal |
| `sentinel/models/orbit_v2/arm.py` (`heads`, `target_matrix`) | `542fcea55832` | 2026-11-14 07:02:33 / same | equal |
| `sentinel/models/orbit_v2/devm.py` (loader, protected-row refusal) | `d2b11a5aee92` | 2026-11-12 10:35:24 | equal |
| `sentinel/models/orbit/baselines.py` (`GBM_GRID`, the v1 kNN and season features) | `9a1c1f29e837` | 2026-11-08 17:27:34 | equal |
| `sentinel/models/orbit/evaluate.py` (`score_models`, `mdsa_log10`) | `1c8329d8eaf6` | 2026-11-14 07:50:54 | equal |
| `sentinel/models/orbit/mdn.py` (`_EnsLinear`, `X_FLOOR`) | `6f41f2180cd6` | 2026-10-25 02:15:41 | equal |
| `sentinel/models/orbit_v2/units.py` (arm scoring, per-seed rule) | `bd1c9ba332b7` | 2026-11-11 01:31:11 | not pinned (in the Atlas-selection closure) |
| `sentinel/models/orbit_v2/claims.py` (look scoring) | `ed5222c72a8b` | 2026-11-14 07:00:47 | not pinned (M2S scoring-code hash) |
| `scripts/train/orbitv3_comparators.py` / `orbit_v3/comparators.py` (Atlas) | `8745423271c0` / `c0ae99bd4ffd` | 2026-12-08 21:30:08 / 06:29:04 | equal / equal |
| `configs/orbit_v2/a0, a1_c1, a1_c2, a1_c3.yaml` (read by `select` and `finalize` for the fit scheme) | `0acd6e7c`, `9fa65fb2`, `7c0c129b`, `afce76e4` | 2026-12-08 22:53:19 | equal |

**Closures.**
- My own AST scan of module- and function-level imports gives the static import closures: 47 files for `orbitv2_comparators.py`, 50 for `orbitv3_comparators.py` (plus the pin's 2 data files = 52), and 55 for `orbit_r3_atlas_selection.py`.
- Every file in the union:
  - is byte-identical to `HEAD` `81a0697`;
  - has mtime and ctime before 2026-12-09 05:05Z;
  - if pinned, equals pin `d48a0d370d66`.
- The table is in `scratchpad/orbit_cmp_review/closure_rows.json`.

## 2. Evidence produced in this review

**E1: the existing tests**, run on the real tree with nice 15, 4 threads and temporary roots.
- `tests/test_orbit_v2_comparators.py`: 15 passed.
- `tests/test_orbit_v2_cmpscript.py`: 11 passed, **2 failed**. `test_fit_scheme_rule_of_clarification_01` and `test_script_gates_and_smoke_run` assert that the arm files name no fit scheme ("as shipped: R-19 is not met"). The base fill of 2026-12-08 22:53Z made that false. See F6.

**E2: a leakage-invariance experiment on the current code**, synthetic table, reduced families of the test `LIMITS`, CPU, 1 thread (`leak_invariance.py`; report sha `85c59a63…`).
- **Exp 1.**
  - I multiplied every label and detection limit of every row outside fit and inner rows by 10^U(−0.6, 0.6): validation rows, train-role validation-year rows and added inner-cell rows. Between 261 and 406 labels changed per target.
  - All 161 member arrays of the 7 fit stages stayed **bit-identical**.
  - I then ran `finalize` on the perturbed table with the original `selection.json`. All 22 refit arrays stayed **bit-identical**: the 9-seed bags, season bags and chain OOF.
  - Also identical: the 12 R-11/R-14b chain coefficients, the kNN fit table and the MDN_B fill values.
  - The selection itself changed, as it must, because validation is used only there.
- **Exp 2a.** I perturbed the labels of fold-0 fit rows only and re-ran the stacking stage.
  - All 14 stacking OOF vectors kept the same member and are **identical on fold 0**.
  - All 14 changed on the other folds, so the perturbation reached the fit.
- **Exp 2b.** I re-ran the R-11 chain OOF with the same fold-0 perturbation.
  - The OOF of `mdn_b/chla`, `mdn_b/secchi`, `gbm/chla` and `gbm/secchi` is **identical on fold 0**, with max |Δ| = 0.0.
  - All 4 changed on the other folds.

**E3: real member files** (metadata and predictions only).
- 1,528 member files.
- 0 `skipped`.
- 0 `rows_sha` mismatches against `plan.json` `33187422…`.
- Every GBM and season member records seeds `(0, 1, 2)`: 1,152 and 160 members.
- Every claim-family member (gbm, season, knn, mdn) predicts all 33,920 stored rows with finite values. Only the descriptive `mdn_gloria` and `mdn_official` have 12 NaN rows each.
- All 27 stacking OOF vectors cover the 21,461 fit rows and are finite.
- The arms' `network.json` and the comparators' `plan.json` carry the same dev_v5m hashes: table `12d687ef…`, pixels `c63ef961…`, features `880c31ea…`.

**E4: a mutation check of the tests** on scratch copies (`mutate.py`): see §5.

## 3. Per-item verdicts

### Item 1: Fidelity. **PASS, with F1 (deviation, lead ruling) and F3 (definition, lead ruling)**

| Stamped element | Code | Verdict |
|---|---|---|
| GBM grid: "the existing 16-configuration grid" | `comparators.py:37` = `baselines.GBM_GRID` (`baselines.py:70-72`: num_leaves {15, 63} × min_child {20, 60} × {l2, l1} × lr {0.03, 0.1}, feature/bagging fraction 0.8); max 3,000 rounds, patience 100 as v1 (`comparators.py:42`) | PASS (informational I-1) |
| Feature sets: v1; v1 + ring + context summaries | "v1" = `image_features` + `location_season_matrix`, which is exactly v1's `gbm_imagery_context` input (`orbitv2_comparators.py:156-157` vs `scripts/train/orbit_baselines.py:69-71`). Ring, glint, d_p median/min, and per-band context median and IQR come from `comparators.py:209-225`; there is no count feature (tested) | PASS |
| R-13 per-context-date member | `comparators.py:228-239`, 252: per slot 12 rw3 bands + q_d (8) + Δt, NaN for empty slots. Slot order = the stamped choice order (`context.py:97`). It is a whole third feature set × 16 grid × 2 modes, more than "a member" | PASS |
| Single vs stacked-by-OOF | `run_stack` (`orbitv2_comparators.py:339-375`): the inner-best single-target member per target and feature set, OOF over 5 role-block folds (`comparators.py:151-172`); `load_stack` 378-390; the target itself excluded (`comparators.py:255-261`) | PASS (E2 Exp 2a) |
| 3-seed bags; the selected member a 9-seed bag | `GBM_MEMBER_SEEDS = (0, 1, 2)`, `GBM_SELECTED_SEEDS = range(9)` (`comparators.py:38-39`). `finalize` refits the selected GBM **and** the selected season + location GBM with 9 seeds (`orbitv2_comparators.py:634-651`) | PASS |
| Season + location GBM (no imagery) | lat, lon, DOY sin/cos and the unit vector (`baselines.py:123-132`, `features.py:108-111`); 16 grid, 3-seed bags, 9-seed when selected | PASS |
| MDN_B family {7, 12, 12 + ctx median + ring} × {5k, 10k, 20k} × {lin, log} × {single, joint}, 10 inits, two read-outs | `comparators.py:43-49`, 415-422; 36 trained members × 2 read-outs = 72 per target. `_EnsLinear` initialises each of the 10 inits independently (`mdn.py:30-36`); each init draws its own batch (`comparators.py:508`). Published read-out = median over inits of the top-component mean (536-543); candidate = median of the averaged mixture (544-556). The interval likelihood applies to censored values (425-438) | PASS for the single heads; **F1 for the joint head** |
| Location kNN k ∈ {4, 8, 16, 32} | `comparators.py:50`, 308-326 (the v1 formula); fitted on quantified fit labels (`orbitv2_comparators.py:403`); k chosen on validation, which is in the comparator's favour | PASS |
| R-11 trophic-chain OLS | `finalize` 661-702: OOF (the 5 role-block folds of §3.5) of the validation-selected chl-a and Secchi members of **both** chains (MDN_B, GBM; the GBM chain uses 9-seed bags per fold). OLS on fit rows (`comparators.py:376-384`). 4 members (2 chains × 2 R-14b variants), the lowest validation MdSA on the target's cell | PASS (E2 Exp 2b) |
| R-14b DL/√2 and quantified-only for TP/TN/DOC | `comparators.py:294-303` (log10 DL − ½·log10 2); applied to every GBM (single, stacked, season) and OLS member (`orbitv2_comparators.py:197-204`); both are family members. kNN uses quantified values (R-14b names GBM and OLS only). MDN_B uses the interval likelihood (§2.4) | PASS |
| R-10 equal-weight log10 average | `comparators.py:368-373`; built from the selected MDN_B and the **9-seed** selected GBM (`orbitv2_comparators.py:660`, `predict_rows` 834) | PASS |
| Families per claim target; Track N selection cell | `CLAIM` (112); `claims.BASE_COMPARATORS` / `TRACK_N_COMPARATORS` (`claims.py:33-34`). The count rule (`orbitv2_comparators.py:148-149`, 218-222) agrees with registered row `da475214978b` (TP 1,418 rows / 111 blocks → valxval_lake; TN → valxval_lake; DOC → valxany_lake) | PASS |

### Item 2: No leakage. **PASS**
- **Fit rows.** Fit = `fit_and_inner(df, "base")`, which is train role × train years, non-buffer, minus the inner blocks (`features.py:37-52`).
- **Inner rows.** Inner = dev_v5 inner-cell rows (`orbitv2_comparators.py:171-178`). Every GBM seed stops early on them (`fit_bag` 286-291 → `comparators.py:340-363`).
- **No validation row in fit or inner.** `prepare` refuses a validation-cell row in either (184-185).
- **Scaling and fill.** MDN_B scaling (RobustScaler; targets MinMax on quantified fit values) and the median fill use fit rows only (`comparators.py:482-498`, `orbitv2_comparators.py:475-486`). For each OOF fold they use that fold's training rows.
- **E2 Exp 1 proves this on the current code.** No label outside fit and inner rows reaches any member, any refit, any chain coefficient, the kNN table or the fill.
- **Protected and test rows.**
  - `devm.load(training=True)` (`devm.py:309-344`) and `data.load_dev(training=True)` (`data.py:418-432`) call `guard.check_rows(..., training=True)`. It raises on any protected row (`guard.py:203-215`).
  - Both loaders re-derive the split columns from the frozen rule. The context cache refuses protected chips (`devm.py:333-336`).
  - The remaining reads are label-free or development-only:
    - GLORIA, train role and ≤ 2021 (`data.py:440+`);
    - HydroLAKES geometry;
    - the published MDN weights.
- **Atlas (`orbitv3_comparators.py:80-137`).**
  - It reads the same loaders plus `atlas_data.load_v6a`, which checks hashes and audits and refuses protected rows (`atlas_data.py:73-87`).
  - Fit, inner and fill all come from Atlas fit and inner rows.
  - It writes no validation number.

### Item 3: Selection. **PASS**
- **The selection call.** `select` (`orbitv2_comparators.py:549-573`) applies `select_member` (`comparators.py:391-400`) to `val_mdsa` (403-410), per claim target and family, on the target's selection cell. Scoring uses quantified labels; base targets use dev_v5 rows only (213-215).
- **The order and the tie rule.** Families are scored in the declared order (528-546). An exact tie goes to the earlier member.
  - No comparator tie rule is written in the amendment.
  - The coded rule dates from 2026-11-12, before any comparator number.
  - Rulings 06 names `orbit_v2.comparators.select_member` "the stamped rule".
- **Mechanical.** No member is hard-coded. `finalize` reads only `selection.json`, after checking its `rows_sha`, targets and scheme (620-627).
- **Every member is scorable.** A member with any non-finite prediction on the cell cannot be selected, and E3 shows every claim-family member is finite on every stored row. So `n_scored = n_members` is expected.
- **Gates.** `select` and `finalize` require:
  - the stamp (R-23; `stamp.py`);
  - the arms' fit scheme, `base` in all four arm files;
  - a current, unsuperseded `orbit_arch_v2/v1_selection` row with scheme `base`. `cd8afa764afb` qualifies: the citation-correction row `b7d39c91a81d` sits in workstream `orbit` and supersedes nothing.

### Item 4: Stacking. **PASS**
- **The stacking stage.** The folds depend only on the sha1 order of the block ids (`comparators.py:151-158`). Role blocks come from lake anchors, so a lake never spans two folds (`split.py` `assign`).
- **OOF fits.** Each held-out fold's model is fitted on the other folds and stopped early on inner rows. Rows outside the fit cell take the full-fit model.
- **The chain.** It uses the same folds and the same rule (`_oof` 604-612).
- **Tests.** E2 Exp 2a and 2b verify OOF exactness on the current code. The existing test checks fold 0 of one stack (`test_stacking_features_are_out_of_fold_on_the_fit_cell`). No existing test checks the chain OOF (see §5).

### Item 5: The same rows. **PASS, with F3 for turbidity**
- **Validation table.** It is built on the same cells and rows as the arms. The cell definitions (`orbitv2_comparators.py:182-183`) equal v1's masks (`pipeline.py:107-108`), and base targets use dev_v5 rows (as `units.score`).
- **Claim-block scores.** These use `evaluate.score_models` on the common finite rows (`compare=None`; `evaluate.py:90-146`).
- **Power script.** `orbitv2_power.py` refuses any non-finite arm or comparator value on the selection-cell rows.
- **At the look.** `claims.endpoint` scores the arm, its members and every claim comparator on one common row set with one bootstrap. It blocks a label if any row drops (`claims.py:178-202`, 248-249).
- **Look-time comparator predictions** come only from `bundle.pkl`. The dry run must reproduce `val_rows.parquet` (`orbitv2_test_s.py` `parity`).

### Item 6: Determinism and seeds. **PASS**
- **GBM.** Members use seeds 0–2, recorded in all 1,312 GBM and season files. The selected bags use 0–8, and the chain OOF also uses 0–8.
- **MDN_B.** Seed 0 through the default of `mdn_fit` (`orbitv2_comparators.py:475`). No code path passes another seed. The seed is not written into the member `.npz` meta (I-3).
- **Bootstraps.** Seed 0 and B = 2,000 by default.
- **Reuse.** `finalize` and the look reuse stored predictions and pickled models, so thread-level LightGBM or GPU nondeterminism cannot change a comparator after selection.

### Item 7: Code freeze. **PASS; F2 is required before `select` and `finalize`**
- No comparator fit, `select` or `finalize` file changed after 2026-12-09 05:05Z, and no configuration they read changed either. The latest ctime in the closure is 2026-12-08 23:58:02Z (`sentinel/data/wqp_v2.py`, Atlas only). The arm files' ctime is 2026-12-08 22:53:19Z.
- All files equal HEAD `81a0697`, which was committed at 00:05:54Z.
- All pinned files equal pin `d48a0d370d66`.
- **Fit-time code against the current code.**
  - Script `6570458c…` (git `3b195e0`) → `2a6dda7e…`. The diff is +25/−6 lines. It changes only the `--v1-selection-row` gate and passes `compare=()` for the descriptive block in `finalize`.
  - `arm.py`: its diff since `0dfd3d2` touches only the R-02/R-03 gate. `heads` and `target_matrix` are unchanged.
  - All other fit-relevant files predate the first fit job (2026-11-13 06:31Z). `context.py` was last written 05:33Z.
- **Comparator state.** No `selection.json`, `member_scores.parquet`, `final/` or `val_rows.parquet` exists. `orbit_v2_cmp_dev_v5m` holds 9 `cpu_hours` rows only. This was checked at 05:57Z.

## 4. Required fixes and rulings, ranked by severity

| # | Severity | Finding | Weakens a comparator? | Required action |
|---|---|---|---|---|
| **F1** | **Medium; before `select`** | The joint MDN_B head is a **diagonal-covariance** mixture: K = 5 components × (1 + 2T) outputs (`comparators.py:441-445`, 458-467, 425-438). The stamped member is "the Pahlevan et al. 2022 form". The released 2022 MSI weights have a 100 × 50 output layer = 5 × (1 prior + 3 means + 6 lower-triangular scale terms), so the published form has a **full covariance** per component. This simplification appears in no stamped text and not in the family list. Single-head members (the 2020 form) are faithful | **Possibly.** It affects the 18 joint members of each target's 72; direction and size unknown | Lead ruling before `select`. Either (a) accept it as a disclosed deviation in the M2S record ("joint MDN_B head with diagonal covariance per component; the published form uses full covariance"), or (b) fund full-covariance joint members as an addition, which O27 would have to permit explicitly because it changes comparator code. I recommend (a) with disclosure: the interval likelihood with censored values is far simpler in the diagonal form, and 54 faithful single-head members remain |
| **F2** | **Medium; before `select`** | `orbitv2_comparators.py` checks no code pin and is in none. O27's "any change after that time is refused" is therefore not mechanical for the file that runs `select` and `finalize`. The earlier freeze verify raised the same point (its R-1) | No | Register a pin of the 47-file closure plus the 4 arm files, at the hashes in §1 and `closure_rows.json`. Immediately before each `select` and `finalize`, run an **external** check: a new script, since the frozen file must not be edited. It must refuse on any mismatch and its output is pasted into the run record |
| **F3** | **Low–medium; lead ruling before `finalize`** | `ntu_class` returns NTU-family rows only (`orbitv2_comparators.py:593-601`, `== "NTU"`). It excludes AquaCorr "unspecified", which O11 includes in "NTU-class". So turbidity **selection** runs on all `turbidity` rows (NTU + unspecified), while the **power and endpoint rows** (`orbitv2_power.py:143`, `claims.py:135-136`, filled by `finalize` and `orbitv2_test_s.py:298`) are NTU-family only. Unspecified rows are rare in dev_v5 (protected counts: at most 8 per cell), so the effect is likely small | Slightly possible: the member is selected on a superset of the endpoint rows | Lead rules whether O11 applies to R-18 at M2S. If it does, the class used for `ntu_class` (a look and `finalize` input) must be `{NTU, unspecified}`. That is a code change, so it needs O27 permission. If it does not, record the selection-row/endpoint-row difference in the M2S record |
| **F4** | Low; before `finalize` | `register` (`orbitv2_comparators.py:859-880`) writes the §6.4 descriptive rows as `cmp:index_opt`, `cmp:global_median` and so on. It sets no `extra.block` and no `claim_comparator` or `in_holm_family` flags, although family list §5 says the registry rows carry `extra.block = "descriptive"`. The season + location GBM of the **base** targets is scored in the "claim" block and registered as `cmp:`, although it is not a base-target claim comparator (`claims.py:33`). The scores and the look are unaffected | No | Since the file is frozen, after `finalize` M2 appends one registry correction row. It lists each descriptive and non-claim `cmp:` row id with its block. The lead checks it against `comparators.json`, whose `descriptive_block` field is correct |
| **F5** | Low; runbook | `finalize` and `register` are not idempotent, and `--n-boot` is free. A second `finalize` would register duplicate comparator rows. A non-default `--n-boot` changes only the CI widths | No | Run `select` once and `finalize` once, with the default `--n-boot` (2,000). Before `finalize`, check that `orbit_v2_cmp_dev_v5m` holds no `mdsa` row, and paste the output |
| **F6** | Low; before the M2S freeze | Two tests in `test_orbit_v2_cmpscript.py` fail on the current tree (E1). So the R-19 gate and smoke path are untested in the filled state. Four leakage or weakening mutants survive the suite (§5: M1, M2, M3, M7) | No (the current code is correct, E2) | Update the two tests to use a temporary configuration folder, since tests are not comparator fit, `select` or `finalize` files. Add the four tests listed in §5; E2 is a ready template |

**Informational. Disclose; no fix required by the stamped text.**
- **I-1.** 23 of 96 Secchi GBM members, 4 of 192 DOC members and 1 of 96 turbidity members had a bag seed stopped by the 3,000-round cap rather than by early stopping. Example: `v1|single|g14`, rounds [2996, 3000, 2991]. The cap is v1's grid setting ("the existing grid"). The Secchi GBM family may still be slightly under-fitted at lr 0.03. Secchi is in H2-S.
- **I-2.** In the log-input MDN_B members with the `12band+context+ring` input (6 of 36 trained members), the ring's NDVI, land fraction and missing flag are clipped at 1e-5 before log10, so their sign and zeros are lost. The linear twins are unaffected.
- **I-3.** The MDN_B seed (0) is in the pickles and the code, not in the member `.npz` meta.
- **I-4.** O27's disclosure sentence should also say that the comparators were fitted on 2026-11-13 and their code last changed on 2026-11-14 (gate and descriptive scoring only), not under the round-3 pins.

## 5. Mutation check of the tests (scratch copies; E4)

**Method.**
- I applied one exact-string change per scratch copy of `sentinel/`, the comparator script and the three test files.
- I ran the targeted test file(s) with `-x`, nice 15 and 4 threads, deselecting the 2 stale tests of E1.
- Each copy imported its own mutated package. This is recorded per mutant in `mutation_results.json` (sha `4215cc52…`).

| Mutant | What it breaks | Result |
|---|---|---|
| P1 | stacking OOF replaced by in-sample predictions (positive control) | caught |
| P2 | exact ties go to the later member (positive control) | caught |
| **M1** | **R-11 chain fitted on in-sample, not out-of-fold, chl-a and Secchi predictions** | **SURVIVED** |
| **M2** | **GBM early stopping on the fit rows instead of the inner rows** | **SURVIVED** |
| **M3** | **GBM members fitted on fit + `valxany_lake` rows (validation labels in the fit)** | **SURVIVED** |
| M4 | MDN_B fill medians computed on all rows | caught |
| M5 | kNN fitted on all labelled rows, validation included | caught |
| M6 | MDN_B with 5 initialisations | caught |
| **M7** | **published read-out = mean, not median, over initialisations** | **SURVIVED** |
| M8 | R-10 average built from the 3-seed member, not the 9-seed bag | caught |
| M9 | folds not grouped by role block | caught |

**Result.** The current code does none of M1, M2, M3 or M7. E2 proves the absence of M1 and M3 directly. For M2 and M7, the code is at `orbitv2_comparators.py:290` and `comparators.py:543`. But the tests would not catch these four faults. Because the code is frozen (O27), the risk is a future edit, not the coming run. F6 asks for four tests:
- a fold-perturbation test of `final/oof`;
- a validation-label perturbation test of the fit stages (E2 Exp 1);
- a test that the early-stopping rows are the inner rows;
- a hand-computed published read-out on a two-init toy.

*Housekeeping.* My runs set `PYTHONDONTWRITEBYTECODE=1` and wrote nothing under the repo. One untracked cache file, `sentinel/models/orbit/__pycache__/guard.cpython-311.pyc` (05:55:12Z), appeared during the review. I cannot attribute it, and it is not a tracked file. `orbitv2_comparators.py` and `orbit_v2/comparators.py` hashed `2a6dda7e…` and `3ee00284…` at 06:20Z, unchanged.

## 6. Artefacts (all in `/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/orbit_cmp_review/`)
- `pin_d48a.json`: the pin row as read from the registry, line 98485.
- `closure.py` and `closure_rows.json`: the closures and the per-file sha256, mtime, ctime, HEAD and pin columns.
- `scan_members.py`, `finite_preds.py`, `stack_meta.py` and `rounds_cap.py`: the E3 metadata scans, with no labels and no scores.
- `leak_invariance.py` and `leak_out/leak_invariance_report.json` (sha `85c59a63…`): the E2 experiments.
- `mutate.py` and `mut_out/mutation_results.json`: the E4 mutation check.
