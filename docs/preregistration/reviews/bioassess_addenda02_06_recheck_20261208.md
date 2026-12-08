# Independent re-check: M5 SENTINEL-Biota round-3 fixes, code-pin entries addenda 02–06

**Date:** 2026-12-08, about 00:25–00:50 EST.

**Reviewer:** the independent reviewer of `bioassess_addendum01_review_20261207.md`, commissioned again by the lead.
- The review was read-only: no file was edited except this one, no registry row was written and nothing was fitted.
- Mutation tests ran in a scratch copy of the code; the live repository was never modified.
- Tests ran under the CPU rule: 4 threads, `nice -n 15`, one run at a time.
- The BioSet-MA development fits under addendum_06 (GPUs 1, 3, 4) were not touched.

**Entries:**

| Entry | sha256 | Row | Files |
|---|---|---|---|
| addendum_02 | `ebb2d787…` | `d572315b493e` | 73 |
| addendum_03 | `73972cad…` | `0d1bdda2da29` | 94 |
| addendum_04 | `493df3ae…` | `7f4606210d5d` | 96 |
| addendum_05 | `7094c059…` | `5c1bbafaf62f` | 98 |
| addendum_06 | `2a037913e012dc128c12c769635aa507b31a362ca5f7eb6b6f2f2f474c09aa04` | `8535069d1870` | 105 |

**Integrity:**
- Each row's `extra.files` equals its entry's table.
- All 105 addendum_06 pins were re-hashed at 00:31 and again at 00:41 EST. All match: nothing pinned was edited during the re-check.
- My own import closure, which resolves relative imports, of all 79 pinned Python files contains no unpinned file.
- The code-pin guard refused stale entries as designed. The queue passes of 00:06–00:07 failed with "pinned files changed" once addendum_05 changed `fdev.py` and the comparator table.

**Data limits observed:**
- No French label, chemistry value or locked file was read. No French chemistry table exists in the unlocked store.
- I read code, logs, unit JSON records, registry rows, the comparator table, and the MEMLMc probe's *feature* arrays (`Atr`, `Ate`, `Dtr`, `Dte`; never `ytr`).

## Verdict: **PASS WITH FIXES**

**Every finding of the 2026-12-07 review is addressed in code or in a dated comparator-table line.**
- For each code fix, a pinned test fails when that fix is reverted to its pre-fix behaviour: 20 of 20 reverts were
  killed (§2).
- One fix, F12, is in the code but its test does *not* fail on the pre-fix behaviour (R2).
- **B2 holds under addendum_06.** No path computes, prints, logs, registers or scores a candidate number before G4.
- **`ffrance` is clean.**
- **The F8 change and the comparator-table encoding of ruling (1) match the lead's rulings.**
- **The MEMLMc probe records CPU time correctly.**
- **The targeted tests pass: 145 of 145.**

**Blocking item, one:**
- **R1 (Medium).** `lgbm_full_tuned_2a`'s pool-prevalence block is built from the *labelled* rows of each target, not
  from the fold's training pool that BioSet-MA's own pool prevalence uses. So the comparator does not receive "the
  pool-prevalence columns the candidate receives" (amendment §3.3).
- **When:** fix in a new code-pin entry **before any `lgbm_full_tuned_2a__*` unit runs**. None has run; both are queued
  behind `lgbm_full_tuned__nocoords`, which has 1 of 19 units. Also before the stamp.

**Fix before the stamp (not blocking current development):**
- R2: the F12 test passes on the pre-fix kNN behaviour.
- R3: the row-4 MDE multiplier uses the count of estimable cells, not the G4-fixed m.
- R4: the F3 test does not pin the `events.py` relative imports.
- R5: the B2 test checks a message string, not the `--candidates` refusal.

**Before the step that uses them:**
- R6: #9 `primary` filter, before French #9 fits.
- R7: probe input-hash check, before the MEMLMc cost report.
- R8: `SWITCH` equality test, before the look-orchestration entry.

R9–R13 are Info.

## 1. Fixes of the 2026-12-07 review, one by one

"Pre-fix revert" is the mutation run of §2. The fix is reverted to its addendum_01 / 02 behaviour in the scratch copy,
and only that fix's tests are run. "Killed" means they fail.

| Finding | Where it is fixed | Test | Pre-fix revert | Assessment |
|---|---|---|---|---|
| **F1** `_2a` lacked pool prevalence | `fdev.py:241–303` (`pool_prevalence_fit` / `_columns`, which use `bioset_ma.PoolPrevalence` and `grid_cells` with BioSet-MA's grid 50 km, radius 200 km, missing rule pool < 10); `FFeaturizer(prevalence=True)` (L323, 360–361, 383–384); `ML_SPECS` `_2a` (L445, 447) | `test_pool_prevalence_columns_leave_one_out_and_missing_rule`, `test_2a_carries_prevalence_and_pool_parity_refuses_otherwise` | Killed, four ways: the spec flag removed; leave-one-out on every name (BioSet-MA lookup semantics); no leave-one-out; no missing rule | The per-taxon leave-one-out is right: the own sample leaves n, and leaves a taxon's count only if it lists the taxon. **But the pool is wrong: R1** |
| F2 MEMLM comparator of record | Comparator table 2026-12-08T04:50Z item (2): the authors' code. The reimplementation qualifies only with identical hyperparameters and agreement within 0.05 SD | — (record) | — | Done. No MEMLM / MEMLMc comparator unit has run |
| **F3** closure dropped relative imports | `ftestlook.py:169–195`: relative imports are resolved against the file's package, as in `xtestlook` | `test_scoring_code_closure_…` (`test_bioassess_f_testlook.py:92–107`) | Killed | Correct. My independent closure finds nothing unpinned. The test is narrow: R4 |
| **F4** controls only for C-ens | `bioassess_f_final.py:162` (controls in "Below" for every cell), `L185–188` (both controls in row 1 for C-single and C-ens) | `test_single_cells_must_beat_the_matched_controls_too` | Killed | Correct |
| **F5** family size; vacuous target level | `family_pvalues(cells, m_fixed)` (L137–148): absent family cells count with p = 1, and more confirmatory cells than m_fixed raise; `label_all(cells, m_fixed)` (L217); `target_level` requires both metrics (L235–248) | `test_holm_uses_the_g4_fixed_family_…`, `test_target_level_…` | Killed, both | Holm is right. **The row-4 multiplier uses `m_real`: R3** |
| F6 parity against the candidate | `fdev.parity_against_pool` (L584–601), called in `bioassess_f_ukdev.py:153–167` with the rows of #7 and their invertebrate subset; the label id is compared | `test_2a_carries_prevalence_…` | Killed, both ways: no block check; no count check | Done. It does not check *which pool* the prevalence block came from, which is how R1 slipped through |
| F7 member check missed `b2_tabpfn_zs` | `rule_controls` refuses any member containing `tabpfn` (L696) | the two tests above, plus `test_f8_…` | Killed | Correct |
| F8 swap pool | Ruling (2): TabPFN v2 / 2.5 / 3.5 eligible; `b2_*` never eligible; members TabPFN-free (L680–714) | `test_f8_tabpfn_may_be_the_swap_partner_but_never_a_member`, `test_round3_rule_controls_noset_and_swap` | Killed, both ways: TabPFN barred; `b2_tabpfn_zs` eligible | Matches ruling (2) (§5) |
| F9 #4′ encoder ratio | Noted | — | — | Accepted as Info |
| **F10** #9 fixed to six columns | `select_columns(cfg, columns, primary)` (`bioset_ma.py:86–100`); the fit checks it with its own `primary` (L946–947) | `test_multi_target_off_…` (G4-replaced list case) | Killed | Correct. A latent edge remains: R6 |
| **F11** switch identity, B4 wording, `assert` | Switch name must equal `SWITCH[track]`, else `ValueError` (L194–196); `route="sota"` gives "SOTA (M5-F, track, metric)" (L191–192); `RuntimeError` replaces the `assert` (L212–213) | `test_switch_identity_and_the_sota_route` | Killed, both ways: no identity check; route ignored | Correct. `SWITCH` is a local copy of `ftrack.SWITCHES`: R8. The `RuntimeError` change has no test, but the sign rule is already enforced at L168 |
| **F12** kNN ties | `fdev.knn_distance_predict` (L560–581): brute force, stable sort, scikit-learn's zero-distance rule; `fit_predict` uses it for `knn_mat` | `test_knn_mat_is_deterministic_and_equals_sklearn_without_ties` | **Survived**: the pre-fix threaded scikit-learn search, and an unstable sort, both pass | The code is right, and empirically thread-invariant (§6). **The test does not pin the fix: R2.** The 19 addendum_01 units were moved to `ukdev/pred_r3_superseded/knn_mat__addendum01/` with a README, never registered or scored. Their re-run is queued, not yet done; the README already says "re-run" |
| F13 operational | Launchers pinned: `bioassess_r3_cpu_queue.sh`, `bioassess_r3_ma_loop.sh`. Measured tuned-GBM cost: 37 min per unit | — | — | Done. The 00:41 relaunch watcher (`while kill -0 …`) is an unpinned shell one-liner around the pinned queue: Info |
| 02-B1 archive input form | Record corrected (04:50Z item 3: the D-4 two-form rule now compares proportions and Hellinger, for MEMLM and MEMLMc). The MEMLMc probe feeds proportions (`bioassess_r3_memlmc_probe.py:233–239`) | — | — | Done. Row sums of the probe's `Atr` are 1 ± 4e-16 |
| 02-B2 900-s limit | Kept by lead ruling, and disclosed as a compute limit (`fnext.py:53`; the `choose_context` reason text; 04:50Z item 5) | covered by the context-rule test | — | Done |
| **02-B3** allocated vs reserved VRAM | The rule uses `peak_reserved_mb`; a record without it is refused (`fnext.py:118–121`). The worker records both (worker L87–88) | `test_context_rule_…` | Killed | Correct |
| **02-B4** inherited 300-taxon cap | `unit_inputs(release=…)` applies `RELEASE_MAX_FEATURES` (`fnext.py:82–83`). v2's own specification is unchanged | `test_release_feature_limit_replaces_the_v2_taxon_cap` | Killed | Correct. It does not bind: France has 236 invertebrate OTUs and the UK at most 197 |
| 02-B5 epochs | 256 dimensions / 10,000 epochs; "1,000 epochs" superseded (04:50Z item 4) | — | — | Done |
| 02-B6 CC BY attribution | Licence URI and both DOIs in both runner templates. The rebuilt MEMLMc runner carries them | — | — | Done. I re-verified the rebuilt runner: the five functions are verbatim archive AST segments with only the two documented edits, `sentinel` is not imported, and the hash equals `runner_edits.json` |

## 2. Mutation results (scratch copy; the tree was restored and verified pristine afterwards)

**Baseline.** All targeted tests pass on the unmutated copy.

**Pre-fix reverts (20): all killed.** Each fails at the targeted assertion, not at collection:
- F1 ×4;
- F6 ×2;
- F7;
- F8 ×2;
- F3;
- F4;
- F5 ×2;
- F11 ×2;
- F10;
- 02-B3;
- 02-B4;
- B2 ×2 (`ma` logging re-enabled; `table` reading `ma_*`).

Examples:
- F4: `'First-in-class' == 'Below'`;
- F5: `0.003 == 0.01`;
- F8: `{'t': 'wapls2'} == {'t': 'tabpfn35__coords'}`;
- 02-B3: `20000 == 10000`.

**Probes that survived (the tests pass, so the tests have gaps):**

| Probe | What it shows |
|---|---|
| `knn_distance_predict` replaced by the pre-fix search (`KNeighborsRegressor(weights="distance", n_jobs=4)`) | The F12 test does not detect the defect it was written for (R2) |
| `np.argsort` without `kind="stable"` | The tie-break rule is not pinned (R2) |
| `_imports_of` resolving relative imports only inside `__init__.py` | `events.py`'s `ew_scoring` / `hazards` / `early_warning` (the scoring-hash files) could drop silently (R4) |
| `if False and a.candidates:` with the message string kept | The B2 static test checks the string, not the refusal (R5) |

## 3. Check 2: B2 under addendum_06 (the UK `ma` stage, fits only)

Every way a candidate number could be computed, shown or recorded before G4:

| Path | Finding |
|---|---|
| **Recipes** | Only `ma_zs` (#7) and `ma_zs_inv` (#10): `UK_MA_RECIPES`, which refuses anything else (`bioassess_f_ukdev.py:80, 197–198`). The code-pin guard runs first (L196) |
| **stdout / worker logs** | `fit_kw["log"] = None` (L238), and `fit_ma_chunk` prints only through `log` (no bare `print` in `bioset_ma.py`). The stage logs only pool / fit / inner-val counts, featurizing time, epochs, s/epoch and VRAM. Checked in `g7a`, `g7b`, `g10`, the timing logs, and the four aborted `g_ma_*` logs: no loss value |
| **Training log** | Metrics: `fit_rows`, `inner_val_rows`, `epochs`, `epoch_seconds`, `featurize_seconds`, `peak_vram_train_mb`, `n_params`. No loss |
| **Registry** | Since addendum_06 there are only two timing rows (`bddff2abb307`, `84b49a8548eb`: `epoch_seconds`, pre-review, code-pin sha). Resume rows would carry `resume_epoch` and `chunks`; `chunks` holds `{start_epoch, end_epoch}` only (`bioset_ma.fit_ma_chunk`). No row since 05:25Z |
| **`pred_r3` marking** | Each unit JSON has `"scored": false` plus the pre-review fields, and no validation field (checked on the finished #10 unit, ANGLIAN - CENTRAL) |
| **Comparator table** | `stage_table` skips `NOT_TABLED_R3 = ("ma_", "ens_", "tabpfn__", "b2_tabpfn")` (L77, 335). That covers `ma_zs`, `ma_zs_noregion`, `ma_zs_inv` and `ma_zs_inv_noregion`. `rule_controls` also excludes `ma_` / `ens_` from the swap pool |
| **`--candidates`** | Closed (L324–325) |
| **Other readers** | Nothing else in `scripts/` or `sentinel/` reads `ma_*` predictions, `pred_r3/ma_*` or `ckpt_r3` |

**Conclusion: no path computes, prints, logs, registers or scores a candidate number before G4.** Two residual
quantities exist, Info only (R9):
- the inner-validation NLL trajectory (`history`, `best`), needed for early stopping, is stored inside the checkpoint
  and resume files, which nothing prints, logs or scores. Nobody should load it before G4;
- the logged `epochs` count reveals the early-stopping epoch. For example, #10 ANGLIAN - CENTRAL stopped at 28 epochs
  with patience 10. That is not a score.

## 4. Check 3: `ffrance` (and `flabels`)

**Inputs are unlocked biology and station metadata only.**
- It reads `taxons_unlocked` filtered to 2007-01-01–2021-12-31, plus `stations_hydrobio` and the unlocked
  `station_pc` altitude.
- `Y` is all missing, and `lock_role` is none. No chemistry, label or locked file is read.
- The unlocked store holds no chemistry table. `extract_locked(chemistry="full")` calls `assert_g4`.

**The OTU follows UK EA resolution** (`ffrance.otu`, `uk_genus_families`):
- invertebrates: the genus when the family is genus-consistent in the UK `taxon_map`; otherwise the family;
- diatoms: the genus.

The inputs are taxonomy tables and the UK map only, so no French label or result informs the choice. It is declared
as a parity choice in addendum_06 §2, before any French fit. No French fit exists, and the smoke build registered
nothing.

**Diatom attachment** respects the pool end: in the dev design, rows up to 2017 attach diatoms up to 2017.

**`flabels`** is pure functions over passed-in analyses. It runs only after `extract_locked` releases unlocked
chemistry, which needs G4.

**The G4 builder** (`bioassess_f_g4.py`) is counts only: `locked_availability`, and `extract_locked(chemistry="codes")`.
It is guarded, and runs after G3.

## 5. Checks 4 and 5: the F8 change, the MEMLMc probe, and ruling (1)

**F8, against ruling (2):**
- **Swap partner.** TabPFN v2 (`tabpfn__*`), 2.5 and 3.5 are eligible as swap partners: the pool excludes only `ma_`,
  `ens_`, `fxr_`, `fzr_` and `b2_`.
- **Members.** Any member containing `tabpfn` is refused.
- **`b2_tabpfn_zs`** is never eligible, through the `b2_` prefix.
- **Credited ensembles.** `MEMBERS_B2` and `ENS_ZS` contain no TabPFN (tested).
- **Tests.** Both directions are covered: `test_f8_…` and the updated `test_round3_rule_controls_…`, with both
  mutations killed.
- **UK table, note.** `NOT_TABLED_R3` keeps v2 out of the UK `table`. v2 is not refit in `pred_r3`, so on the UK
  design only 2.5 / 3.5 can be swap partners. That is a data fact, not a bar.

**The MEMLMc probe's CPU time:**
- **Measurement.** `cmd_unit` takes the `RUSAGE_CHILDREN` user + sys delta around the waited-for `subprocess.run` of
  the authors' runner (L276–284). That covers every thread of the runner: the RF and extra-trees members use threads,
  LightGBM and torch use OpenMP / intra-op threads, and no process pool is spawned.
- **Records.** The value goes into `authors__<unit>.cost.json` and the training-log metrics.
- **`combine`.** It sums CPU over all seven units, gives NaN if any cost file is missing, and reports
  `six_thread_job_hours_from_cpu` = CPU s / 6 / 3600 (L304–309).
- **`report --log`** registers `cpu_seconds` with the pre-review fields.
- **Measured so far.** The `glove` unit: 323.4 CPU-s and 189 wall-s at 4 threads, 453 features (256 + 195 + 2).
- **Caveat.** CPU / 6 equals six-thread job-hours only at full parallel efficiency. That is the accounting the lead
  ruled ("CPU time (user + sys)"), and it is stated.
- **R7.** At 00:09 `prepare` rewrote `in.npz`, and the 00:06 `glove` unit was reused ("exists"). I checked that the
  reused features match the rewritten inputs exactly: the abundance and descriptor blocks are equal and the train /
  test shapes agree. So no harm was done, but the code does not check this.

**Ruling (1), the 2026-12-08T05:04Z line.** It encodes the ruling as stated:
- the authors' MEMLM and MEMLMc run on every cell confirmatory at G4 (A3 per cell, every track), with every fold, seed
  and D-4 form those cells need;
- every descriptive cell is "not compared, reason: cost";
- CPU-hours are counted as user + sys, not wall-clock;
- options (i) and (iii) are recorded as refused;
- the lead is told before any run if the cost still exceeds the budget.

Consequence for the lead (R12, Info). G6 and the F-Z kill rule compare against "the best single comparator" over
*all* final F-A primary targets, descriptive ones included. Without MEMLM / MEMLMc on those targets, both kill rules
can only fire less often.

## 6. New findings

| ID | Severity | Where | Finding | Fix / when |
|---|---|---|---|---|
| **R1** | **Medium (blocking for `_2a`)** | `fdev.py:816` (`FFeaturizer(**kw).fit(TB, lab)`), feeding `pool_prevalence_fit` at L360–361 | `_2a`'s prevalence block is fit on `lab`, the rows labelled for that target. BioSet-MA's `PoolPrevalence` is fit on the whole usable training pool (`MAFeaturizer(cfg).fit(D, pool)`). On the UK fold ANGLIAN - CENTRAL that is 191,179 rows for #7, against 48,744 pH-labelled rows for `_2a`: about a quarter of the samples, and less for sparser targets. So the comparator's prevalence values are not the candidate's (amendment §3.3; protocol §8 parity row: "the same values, built by the same code"; lead ruling (f): "taxon lists of training rows"), and more cells fall below the 10-sample rule. Neither the parity check nor the F1 tests look at the pool | Fit `prev_` on the fold's training pool (`train_ids`, inputs only; no label is involved), and record the pool size in the parity record. Add a test that `_2a`'s prevalence equals `PoolPrevalence` fit on the full pool. **New code-pin entry before any `lgbm_full_tuned_2a__*` unit (none has run)** |
| R2 | Low–Medium | `tests/test_bioassess_f_ukdev.py:250–266` | The F12 test passes on the pre-fix behaviour (threaded scikit-learn search) and on an unstable sort. It fails on the pre-fix code only because `knn_distance_predict` did not exist. `perm` is computed but only used in a finiteness check | Assert the tie-break against an explicit reference on tie data (lowest training-row indices among equal distances), and invariance across BLAS thread counts. Before the stamp |
| R3 | Low | `bioassess_f_final.py:222, 225` | Row 4's MDE multiplier uses `m_real` (cells with a finite estimate). Amendment §1.2 defines the realised family size as "the number of entering cells, fixed at G4 … never changed afterwards", which is `m_fixed`. With `m_real < m_fixed` the multiplier shrinks and a cell can move from "Inconclusive (underpowered)" to "Competitive" | Use `m_fixed` for the multiplier, and keep reporting `m_real`. Before the look-orchestration entry |
| R4 | Low | `tests/test_bioassess_f_testlook.py:102–104` | The F3 test asserts only the chemtox `evaluate` / `features` pair | Also assert `sentinel/eval/ew_scoring.py`, `hazards.py` and `early_warning.py` in `scoring_code_files()`. Before the stamp |
| R5 | Low | `tests/test_bioassess_f_ukdev.py:336–352` | The B2 static test checks the message `--candidates is closed`, not the refusal; a disabled `if` survives | Add a behavioural check (`stage_table` with `candidates=True` raises `SystemExit` before reading anything), or an AST check that the branch raises. Before the stamp |
| R6 | Low (latent) | `bioset_ma.py:94` | With `primary` given, #9 keeps every column in `primary`. If the French runner passes the joint F-A + F-T early-stopping list (ruling (g)), #9 would train on prior-365-day columns, contrary to its specification | Intersect with the `__pm30d` columns, or assert them. Before any French #9 fit |
| R7 | Low | `bioassess_r3_memlmc_probe.py:254` (`if f.exists()`) | A unit is reused without checking that it came from the current `in.npz`. At 00:09 `prepare` rewrote the inputs while the 00:06 GloVe unit was reused. They match (verified), but nothing enforces it | Store the inputs' content hash in each unit and check it in `combine`. Before the cost report |
| R8 | Low | `bioassess_f_final.py:134` | `SWITCH` duplicates `ftrack.SWITCHES["signature"]`, and no test ties them | Add an equality test, or import it. Before the look-orchestration entry |
| R9 | Info | `bioassess_f_ukdev.py` `ma` stage | Covered in §3: the logged `epochs` reveals the early-stopping epoch, and the NLL history lives inside checkpoints | Do not load checkpoint histories before G4 |
| R10 | Info (GPU efficiency) | `ma` stage and `bioassess_r3_ma_loop.sh` | The stage starts an area or a chunk whenever fewer than 100 minutes have passed, but the process is killed at 115. A 100-epoch chunk of #7 takes about 68 minutes (41 s/epoch), so a second chunk, or a late area, is killed and redone from the last resume point. This is correct, because the state is saved only at chunk boundaries, but it can waste up to about 40 % of a pass | Start a chunk or area only if it can finish by 115 minutes, or lower `--max-minutes` |
| R11 | Info | `fdev.py:560–581` docstring | "Single-threaded" is inaccurate: the distance matrix product runs through multi-threaded OpenBLAS. I checked on tie-rich synthetic data (36,000 × 190, every row duplicated 6×, 2,000 queries): predictions are identical with 1 and 4 BLAS threads (0 differences) | Reword; R2's test should include this check |
| R12 | Info | 05:04Z line, ruling (1) | Covered in §5: kill rules G6 / F-Z lack MEMLM on descriptive targets | Lead's call |
| R13 | Info | registry | The 9 `bioassess_f/taxa_match` rows (deviation 01) carry no pre-review field. They are taxonomy counts, not development fits | None needed |

## 7. Tests

**Targeted run** (`sentinel2`, `CUDA_VISIBLE_DEVICES=""`, 4 threads, `nice -n 15`):
- files: `test_bioassess_f.py`, `_testlook`, `_ukdev`, `_final`, `test_bioassess_r3_next.py`, `_taxa`, `_g4`, `_france`,
  `_labels`;
- **145 collected, 145 passed**, exit 0, in 108 s.

**Mutation suite** (scratch copy, sequential): baseline passes; 20 / 20 pre-fix reverts killed; 4 probes survived (R2 ×2, R4, R5).

## 8. Summary for the lead

- **Proceed with:** the #7 / #10 UK fits and the comparator queue.
- **Do not run `lgbm_full_tuned_2a__*`** until R1 is fixed under a new code-pin entry. The queue reaches them only
  after `lgbm_full_tuned__nocoords` (1 / 19 units done).
- **Fold into that entry before the stamp:** R2–R5.
- **Carry to the French-runner and look-orchestration entries:** R6–R8.
