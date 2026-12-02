# Review Report — SENTINEL v2 (codebase, registry and RESULTS.md)

**Review Mode**: Post-Results (full), with pre-training checks on the in-progress architecture-v2 work
**Date**: 2026-11-24
**Reviewer**: Autonomous Review Skill (a lead reviewer plus seven independent workstream reviewers). The review was read-only: nothing in the repo, `sentinel_data` or `sentinel_runs` was changed except this file.

**State reviewed**:
- Branch `v2-rebuild`, HEAD `9b4293e`, 9 commits ahead of `origin/v2-rebuild` (`0dfd3d2`).
- 29 modified and 48 untracked files.
- `results/registry.jsonl`: 92,109 rows; last row 2026-11-15T04:21Z.
- RESULTS.md last edited 2026-11-13 00:53 EST.

## Summary

**Overall Status**: 🟡 **PASS WITH CONCERNS** for every result reported so far. 🔴 **FAIL — DO NOT PROCEED** applies to four specific items, listed under Critical Issues.

Fabrication: none found. More than 110 RESULTS.md claims were traced to registry rows or saved artifacts; each claim is a value, usually with its CI and n. The headline test numbers were also recomputed independently from sealed predictions, and all of them reproduce:
- M5 Biota (Test A and M5-X)
- M6 Hydro (test look)
- M7 Lite (test look)
- EW-v2 Test-A
- M4 Toxin (all 7 ADORE and all 72 prospective RMSEs, exactly)
- AEGIS-Tap
- D1n and D6
- Orbit validation

No test result was found to leak. Of 624 sha256 pins in the freeze records, 616 still match the files on disk.

The concerns:
1. The record lags the registry by two days of results. These include a whole spent test look (M5-X) and an aborted test look (D7).
2. Several RESULTS.md sentences overstate or contradict the registry.
3. Four items block their next step:
   - the public `main` branch still presents retracted v1 results;
   - the Toxin architecture-v2 selection leaks validation-fold chemistry;
   - the D7 frozen files were edited after the freeze;
   - the causal real-data script bypasses its own rung-2 cap.

## Critical Issues (Must Fix)

### C1. The public default branch still presents the retracted v1 results as real.

**What:** `git ls-remote` (2026-11-24) shows `refs/heads/main` of `github.com/austinjin1/SENTINEL-STOCKHOLM` at `e18e312` (2026-08-17). Its README "Model Performance" table labels the following "real, held-out":
- AquaSSM "median 29-day early warning at 4.6% held-out FPR";
- MicroBiomeNet macro-F1 0.676;
- ToxiGene cross-study AUROC;
- BioMotion AUROC 0.85;
- the Perceiver fusion result.

The 2026-10-21 integrity review found these invalid: placebo failure, in-sample FPR, misattributed models, synthetic data. The v2 branch's own `legacy/README.md` says so. Per the 2026-11-09 push notes, Hugging Face `bryan7264/SENTINEL` `main` was also left at v1; that was not re-checked today.

**Why critical:** anyone who opens the repository, including SJWP judges, lands on retracted claims. v2's honest record is on a non-default branch.

**Fix (the user decides; needs push access):** do one of the following on both `main` and the HF model card:
- put a retraction banner at the top of the README, linking to `v2-rebuild` and `legacy/README.md`;
- make `v2-rebuild` the default branch.

### C2. SENTINEL-Toxin architecture-v2 selection: the H3 auxiliary rows leak each validation fold's held-out chemistry, and only arm R3 uses them.

**Where:**
- `sentinel/models/chemtox/arch_v2.py:622-640` removes auxiliary (chronic-endpoint) rows only for the `T1_test`/`T6b_test` hold-out units.
- `arch_v2_driver.py:176` loads the auxiliary set once per track, not once per fold.
- `arch_v2_harness.py:473-490` concatenates it into the training matrix of `r3_multitask_stack_gbm`.

**Evidence** (Toxin reviewer's reconstruction reproduces the guard's count of 121,678 admissible rows exactly):
- 24.2 / 29.0 / 21.3 / 24.5 % of admissible H3 rows carry the chemistry that folds G0/G1/G2/G3 hold out.
- R3's best configuration scores RMSE 0.947–1.042 on aux-covered validation rows but 1.103–1.400 on uncovered rows.
- The runner-up (`lightgbm_noemb`) is flat across the two subsets (1.15–1.31).
- R3 takes all 12 top T1 ranks (1.0057 against 1.2080 for the next arm) yet has no margin on rows whose chemistry is absent from aux. Absent chemistry is exactly the T1_test condition, because AUX-LEAK removes all test-unit chemistry there.
- T6b shows the same signature. T6, where all arms see the chemistry, does not.

**Affects:** any winner, comparator or baseline named from the 1,384 `chemtox_arch_v2_select` rows for T1/T6b. No claim has been published. There are 0 arch-v2 test rows, and the protected-labels file is not on disk.

**Fix:**
- Rebuild the aux set per fold, excluding the validation fold's hold-out-unit chemistry, and re-run R3's 192 cells; or declare R3's T1/T6b numbers inadmissible for selection.
- Record this as a deviation before any stamp.

### C3. AEGIS-Trout (D7): frozen files were edited in place after the freeze, and the aborted test look and post-hoc re-look ruling are missing from RESULTS.md.

**Timeline:**
- `FREEZE_downstream_troutrefuge.json` was written 2026-11-13 00:36 EST (0444). Its status says: "The look is spent whether or not it succeeds."
- Claim row `e522eacac72d` at 05:38Z; abort row `fb05a7371d68` at 05:50Z. The abort was an empty test mask in `numeric_predictions`.
- `run()` had already built the test frame and computed main-track and transfer predictions in memory. The seal and all scoring calls come later.
- Result: no metric was computed, the look folder holds only `TEST_LOOK.json` and `ABORTED.json`, and the registry has no D7 test metric row. No stdout log was found, so "nothing printed" rests on reading the code.
- One label-free fact leaked: 0 of 1,660 test-cycle first visits carry a field temperature.

**Problems:**
1. `docs/preregistration/downstream_troutrefuge.md` was edited after the freeze: pinned `e3709b71…`, now `1eb7e0c9…`, 42 lines of narrative appended. This is the practice the 2026-11-09 rule banned.
2. `sentinel/models/downstream/troutrefuge_test.py` (registry scoring file) was edited after the freeze: pinned `3724071f…`, now `666d2b3c…`. Both edits were committed in `5916f0f` ("D7 re-look authorised").
3. `relook_ruling_01` (`82820001ef7e`) overrides the frozen "spent" clause with a rule written after the abort.
4. The untracked `downstream_troutrefuge_containment_ruling_01.md` (row `94ba09afebb9`) then says the re-look is not yet authorised. The containment-fix review verdict was `fix_then_rereview`; its reviewer agent died before folding in its mutant results.
5. RESULTS.md (lines 115–116) still says "the lead decides whether D7 goes to a freeze". `docs/handoff/downstream.md` has no abort entry.

The guard fails closed (`troutrefuge_guard.py:258`: any claim or abort row means spent), so nothing can be scored without a guard change.

**Fix:**
- Report the freeze, the abort and the re-look ruling in RESULTS.md as a deviation.
- Move the appended text to `downstream_troutrefuge_test_results.md` and restore the protocol to its pinned hash.
- Issue a new candidate and FREEZE that record the spent look and the changed scoring code.
- Re-look only after the containment re-review passes.

### C4. SENTINEL-Sim causal analysis: the real-data script bypasses the rung-2 cap (latent).

**Where:**
- `scripts/eval/sim_causal_real.py:303` calls `summarise(..., step1_pass=True, ...)`.
- `gate_config()` (lines 59–90) computes `step1_gate_pass=False` when run with `--capped-rung2`, but that value is never passed on.
- `sentinel/analysis/causal/ladder.py:199-207` applies the cap only `if not step1_pass`.

**Consequence:** rung-3 "robust candidate causal link" labels, and registry rows under `--register`, could be emitted. Step 1 failed for every method (protocol §12 v1.6; `docs/records/sim_causal_method_selection_2026-11-12.md`), and commit `03f9572` says the cap is enforced.

**Status:** latent. No real-data causal rows exist; there are 69 `causal_step1_recovery` rows on synthetic data only.

**Fix:** pass `step1_pass=gc["step1_gate_pass"]` and add a script-level test before any real-data run.

## Warnings (Should Fix)

### W1. RESULTS.md and README lag the registry (high).

Results in the registry but not in RESULTS.md:
- **M5-X test look**: 571 `bioassess_x_test` rows (claim `39b0d8c3b72c`, seal `f766a1b72ab2`, 569 scores; six SOTA-labelled cells as ensembles). Its only narrative is the untracked `bioassess_x_result_lead_record.md`. RESULTS.md still says "PRE-REGISTERED (no result yet)" and cites snapshot `ced6d0538314`, which is superseded twice (→ `47130a305f69` → `1a0c7f4b8331`).
- **D7** freeze and abort (C3).
- **M6 architecture-v2**: 117 `M6V2/inner_v1` and 9 `decisions_v1` rows. Every neural arm loses to the GBM reference (0.10958); gate G-D1a failed (`29ec9b38f6f1`); D2 stopped at 3 fits (`1458e5a6dc86`).
- **M3 Microbe D1 gate failure** (`0dd1bce4203f`) and 896 `microbe_arch_v2_cv` rows. M3 has no RESULTS narrative at all.
- **Lite round 3** ("closes with no label").
- **Toxin architecture-v2 round** (1,384 rows).
- **Orbit** chain9 / dev_v5m / dry runs of 11-13 and 11-14.
- **Sonde** architecture-v2 step-1 fit.

Stale headers and tables:
- RESULTS.md header: "Last updated 2026-10-22 … No headline (test) results yet". The Summary table is all `[PENDING]`, although at least 9 test looks have been scored.
- The auto-generated tables were rendered at 72,222 entries; the registry now has 92,109.
- README status: "(2026-10-22) … no v2 results yet".

**Fix:** regenerate the tables, add the entries (negatives included), and fill the summary table from the registry.

### W2. RESULTS.md sentences that overstate, understate or contradict the registry.

**a. M1 cycle 1 (line 37).** It claims the ensemble beats all 7 references for temperature, DO, SC and turbidity, with "baseline-ensemble control (GBM+LSTM) pending". The control has been in the registry since 2026-10-25:

| Median-site CRPS skill, h1, all sites | Control `control3_gbmw_lstm_zsmulti` | SENTINEL ens3 |
|---|---|---|
| Temperature | 0.0928 (`8d4cffb3bdc5`) | 0.0824 (`eaacde3510e1`) |
| DO-min | 0.1052 (`b9f544690a64`) | 0.0972 (`1c1d85d6cfed`) |

- Paired differences (SENTINEL minus control): temperature h1 −0.022 [−0.024, −0.019]; DO-min h1 −0.014 [−0.020, −0.008].
- Only SC, pH and nitrate at h ≥ 3 are positive.
- The cycle-1 "win" for temperature, DO and turbidity is therefore an ensembling effect. Withdraw that attribution; `docs/handoff/M1-sonde.md` already says "not SOTA".

**b. M4 (line 29).**
- "CV (equal 32-config budgets): tuned chemprop ties RF (Δ −0.002, CI ±0.045)". RF had 8 configurations (row `37bbdb908d34`), and the Δ/CI has no registry row; it appears only in `chemtox_test_plan.md:65-67`.
- "Train–test chemical overlap 0" holds for CAS and full InChIKey only. On the official t-F2F split:
  - 10 InChIKey skeleton structures cover 682 of 4,133 test rows (16.5 %);
  - 28 parents after salt/stereo stripping cover 1,110 rows (26.9 %);
  - 295 test rows have the identical (structure, species) cell in training.
- Those rows are harder (chemprop 1.052 vs 0.833 on the rest), so the headline is not inflated, and the published reference used the same split. Add the qualifier and a clean-subset sensitivity line.
- `data.py:325 assert_no_chemical_leakage` is CAS-only; extend it to `parent_key`.

**c. M4 prospective, `crust_novel`.** "0 of the 9 crustacean species occur in their training data" is true of the comparators only. `lightgbm_aug` trained on 154 ECOTOX crustacean rows covering 6 of the 9 species. The direction is conservative (it scores 1.678).

**d. M2 Orbit (line 173).**
- The entry contradicts itself. The closing sentence says the conditional branch "has not been run", but it was: track-U `ssl3` s0–s4, `events_final_v5s` (1,384 rows), conformal (32 rows), and dry runs on 11-13 and 11-14. Delete the sentence.
- "97 configurations scored on validation" counts every config hash, including baselines and dev versions. There were 21 validation evaluations, 14 of them on dev_v5.
- "ssl3 does separate from the GBM comparators" holds for the validation-selected GBM but not the inner-selected one (−8.81 [−18.26, +0.13]).
- The conformal sentence omits Secchi, where coverage falls (0.939 → 0.933).
- Add that ssl3 beats MDN_B in 2 of 5 seeds (the incumbent in 4 of 5), and that the paired ssl3 − incumbent difference is −0.032 [−2.89, +3.30].

**e. M5-X (lead record, unreported).**
- Δ values are reported against the development-selected comparator, not the strongest comparator on test. Example: X-L conductivity is +0.107 vs TabPFN, but +0.029 vs the best baseline ensemble.
- "Beats every listed comparator" omits that the candidate is an ensemble that includes baselines.
- BioSet alone beats every baseline on 4 X-U targets. That is arguably the stronger result, and it is not reported.

**f. M5 Test B (line 57).** "C's gain ≈ 0 (all CIs include 0)" is false for TP (+0.017 [0.009, 0.025], `03b5058718bb`) and turbidity (+0.014 [0.004, 0.024], `08da7f10434a`). This understates the result.

**g. M7 Lite.** The red-edge gap (S2 teacher 36.2 vs NAIP student 48.9) is confounded with model class. On the same 321 chips, NAIP GBM-RGBN scores 42.7 and GBM+context 39.4, so the band-attributable gap is about 6.5 points.

**h. D4 TapRisk.** RESULTS.md omits that the incumbent regressor beats the challenger on bromide (0.275 vs 0.264; the write-up does show it). It also lacks the snapshot-attribute caveat (W7).

### W3. Numbers quoted without a registry row, and rows whose code is not preserved (rule 1).

The reviewers recomputed each of these numbers from saved artifacts and they are correct; the problem is that the rule is broken.

**Quoted with no registry row:**
- **EW-v2 descriptives**: 1.99 alarm-days/30 d, 39 % of sites over budget, 6.7 % of time in alarm, ≥24 h POD 0.70, placebo POD 0.33, +0.53 [0.38, 0.68], climatology POD 0.49, and the tier CIs. Source: `event_scores.csv`; `sonde_events.py:123-165` registers only primary and control columns.
- **M7**: glint 53.1 → 86.1 and the same-chip student 48.9. Source: `test_results.json`, mode 664, not hashed in `SCORED.json`.
- **M6 lever reference**: inner MSE 0.118358 / 0.123961 / 0.111266 (mean 0.117862, SD 0.006362). Both lever Δ decisions depend on these.
- **M4**: CV Δ −0.002 ±0.045.
- **Sim**: corrected LPCMCI figure 0.667 / 0.0175 (the `lpcmci_fdr` rows are 0.0 with n=0).

**Rows whose code is not preserved:** 299 registry rows were written by code piped on stdin (`-`, 252 rows) or `python -c` (47 rows). Their code is saved nowhere. They include:
- both Orbit selection rows (`6e7d3d36dcd6`, `cd8afa764afb`), which decide the selected configuration;
- the M3 D1 gate row (`0dd1bce4203f`);
- M7 national validation comparisons;
- Toxin unseen-taxa selection RMSEs;
- M5 phase-1 selection deltas.

**Fix:** register the quoted numbers append-only from the existing artifacts. Save ad-hoc code under `scripts/adhoc/` and cite its sha256 in the row notes.

### W4. Code provenance and data safety (high).

**Code provenance:**
- 91,538 of 92,109 rows (99.4 %) were written from a dirty tree.
- 65,768 rows point at `e18e312` (v1 `main`), because v2 was not committed until 11-09.
- `registry.snapshot_code()` exists but is never called. For most rows, the code is identified only by `package_hash` and `script_sha256`, and it cannot be recovered unless it was later committed unchanged.
- 23,082 rows came from scripts that have since changed: `hydromet_score.py` 6,490; `orbit_test.py` 4,083; `orbit_compare.py` 3,001; `sonde_score.py` 2,744; and others.
- Test looks are protected separately by the freeze pins and four freeze archives.

**Toxin architecture-v2 round:**
- All 1,384 rows come from untracked code: 5 modules (`arch_v2_{driver,folds,grid,harness,selection}.py`) and 3 scripts.
- `package_hash` changed 4 times in the first 31 minutes.
- There are no `TrainingRun` entries; the driver bypasses the run log.
- The selection record stops at 18 of 1,384 cells and names no winner.

**Data safety:**
- 26,476 registry rows, everything since the 2026-11-09 snapshot, exist only on this machine; `registry.jsonl` is gitignored.
- 9 local commits are unpushed.
- 77 files have been uncommitted for 10 days.
- The disk is 96 % full (145 GB free).

**Fix:**
- Commit the working tree and a fresh registry snapshot. Push when the user wishes.
- Make `log_result` (or each run's start) archive the code when the tree is dirty.

### W5. Live trial (on hold since 11-10): fix before any issue.

- **No "day d is complete" guard** (`scripts/live/issue.py:109-126`, `fetch_usgs.py`). The dry-run fetch at 2026-11-10 00:33 UTC already held "daily" values for 11-09 at 173 of 270 sites. 144 of 253 H1 issues used partial-day minima. **Fix:** require `last_modified` ≥ local end of day d, and refuse issues before a fixed UTC hour.
- **Live "POD ≥ 24 h" is mislabelled.** Real lead time to onset-day start is about 17–20 h at the scheduled issue time, and as little as about 5 h at the deadline. **Fix:** require d ≤ o−3 or relabel.
- **The start date has no freeze.** `configs/live/ew_v2_live.json` has `issue_start` 2026-12-01 and there is no `FREEZE_ew_live.json`. The dates must change before any issue.

### W6. Data-layer defects in shared code.

- **The shared WQP loader ingests QC-rejected and unmapped rows.**
  - `sentinel/data/matchups.py:674` reads `root.rglob("*.parquet")`, which picks up `_qc_rejects.parquet` and `_unmapped.parquet`: chl-a in RFU and mg/m², microcystin in copies/mL, turbidity in JTU and cm.
  - Orbit dev_v1–v4 and the Lite national labels were corrected in model code (disclosed).
  - The shared function is unchanged, and `s2_wqp_matchups{,_hist,_2026}` and `naip_matchups/national*` remain contaminated with no manifest warning.
  - Any new consumer inherits the bug. Skip `_*.parquet` and stamp the affected manifests.
- **Fuse Tier C reads right-censored microcystin as left-censored** (`fuse_tier_c.py:95, 389-391`).
  - 1,930 site-days get `y_gt8 = 0`, and 101 certain exceedances get NaN.
  - The source is South Carolina `21SC60WQ_WQX` rows recorded as "Present Above Quantification Limit" with no value.
  - Use `censor_type`.
- **ECOTOX molar conversion uses the wrong atomic weight** (`chemtox_ecotox.py:382-388, 413-414`).
  - It applies the `ion1` element's weight even when that element is not in the molecule: 400 of 87,834 ion-basis rows, median shift about 0.7 log10.
  - 10 rows are in the frozen prospective set and 87 in unseen-taxa test blocks. Report a sensitivity.
- **Sonde daily statistics can come from different sensors** (`sonde_daily.py:78-81`).
  - The primary series is chosen per statistic, so min, mean and max can come from different sensors (e.g. BOTTOM vs TOP).
  - This affects 54 of 2,678 split sites: DO at 10 (2 in test), turbidity at 16.
  - It touches DO-min hypoxia labels at about 2–3 % of sites.
- **ADORE curation replicated as mortality-only** (`prospective.py:84`, `unseen_taxa.py:83`). This is correct for fish only. Document it as a deviation for the crustacean and algae tracks.
- **WQP cross-organisation duplicates, now quantified.** 0.19–0.53 % of rows share date and value at stations within 100 m. Track N has 83 temperature and 43 DO pseudo-replicate stations. Small, but the effect on CIs should be disclosed.

### W7. Evaluation-design concerns (no label changes found).

- **D4 TapRisk.** The challenger uses 2026-snapshot SDWIS attributes (`taprisk_it2.py:83-104`, `taprisk.py:137-147`) that can post-date the 2019 origin. This is the same class of leak as the fixed C5. It is disclosed only in the protocol (`downstream_taprisk.md:161`). The +0.21 headline compares against `pennino_rf`, which lacks these attributes; `pennino_rf_hist_rich` has them. Add the caveat, or run an ablation without `sp_*`.
- **D2 "new lakes" is not water-body-clean.** Potholes Reservoir clusters appear in train, val and test, and 31 of 568 test-new rows (6 of 53 positives) lie within about 2.4 km of train lakes. The label is already "competitive".
- **D7 new location.** 19 of 1,154 test-newloc rows lie within 1 km of a fit row (18 within 100 m).
- **D1n.** The VB-MLR incumbent gets 11 predictors and no missingness indicators against the challenger's full set (disclosed in substance, C-PR-1).
- **Fuse (and, negligibly, EW-v2): label validity depends on the outcome.** `sentinel/eval/hazards.py:119` exempts positives from the 80 % future-coverage rule, and the features include missingness terms (`sentinel/models/sonde/features.py:157-159`).
  - **Fuse Tier D:** 818 of 4,444 hypoxia positives are kept only because they are positive. Prevalence is 24.6 % when DO is missing on the issue day versus 7.4 % otherwise, so missingness acts as a label proxy. Apply the coverage rule regardless of outcome, or report a coverage ≥ 0.8 sensitivity.
  - **EW-v2 Test-A: negligible** (🟢; the selection effect is NEW, and pre-training review W1 covered only the protocol text).
    - Only 8 of 127 H1 positives, and 0 of the H2 and H4 positives, have future coverage below 0.8.
    - All 8 have `frac_obs7` = 1 at issue, because the pre-window must be observed.
    - Dropping them moves H1 BSS from +0.0127 to +0.0134.
    - In the frozen boosters the missingness features have gain share ≤ 0.006 for H1. Their lag-logistic sign is the opposite of "sparse ⇒ hazard".
    - Unverified: the effect on the calibration blocks and on leads 1 and 7 (exposure is larger at lead 7).
- **M1 Chronos-2 fine-tune** selects checkpoints on scored validation rows (disclosed as "selection-biased").

### W8. Governance hygiene.

- **Stamped or pinned files are still writable (664).** Examples: `orbit_split_v3.json`, `lite_split.json`, `orbit_protocol.md`, `downstream_troutrefuge.md`, the Toxin arch-v2 code files, `hydromet_ea_protocol.md`, and the microbe split (whose writer has no overwrite guard). The 11-14 procedure fix locked only three files.
- **EA England protocol v1.2** (`8612348f…`) is workstream-written and says "awaiting the lead's stamp"; v1.1 is the stamped `317ca4e0…`. The cited lead approval of `G_EFF_NO_READING = 4.0` has no lead-written file.
- **The Orbit freeze candidate on disk is unbound.**
  - The file (`5a900f3e…`, 11-14 03:37) is bound by no registry row; binding row `3c3cbefee051` names `bd0dcacc…`.
  - The R-07, R-08 and B-02 changes to `evaluate.py` and `orbit_test.py` (score floors, `ScoreFloorError`, `SKIP_VALUE`, all-or-nothing register) appear in no ruling.
  - `orbit_dryrun_dev_v5` holds three row sets with no `supersedes`.
- **The M6 residual diagnostic is invalid.** `sota_hydromet_residuals.py:99` scores refit GBMs on the inner sites they were refit on: RMSE 0.84 vs 1.94 °C held-out. Its S = 0.734 and K values are therefore invalid, yet they motivated the stamped discharge-input experiment (row `ea6f8bfa0788`; `LEAD_DECISIONS_20261110.md:1892`).
- **M6 `holm_reject` is not sign-enforced** in either Holm family (p_IUT is two-sided). This is disclosed for `M6N/test`, but it is also on 6 `M6N/inregion_val_v1` rows (e.g. `8287c1ca4e3b`), and `won: true` appears on a descriptive validation cell (`958f0c24cf81`).
- **Toxin `selection_report` understates the tie set.** It bootstraps only `top_k − 1` rivals (`arch_v2_selection.py:168-186`), so the "not separable" set is capped at 4 of 259.
- **`sentinel/core/gpu.py` changed after the M5 and M5-X freezes** (infra only; no result affected). `verify_record` would now refuse a re-verification.
- **The M6 B-2 closure is open.** `sentinel/hydromet_sota/gbm.py` was edited 2026-11-14 07:30Z (uncommitted; QStack `stop_on="fit_holdout"`) without a re-ruling of its B-2 pin, so the guard test fails. No M6 row has been written since. The lead must rule before the next M6 job (see Test suite).

### W9. Platform (SENTINEL Console).

- Model-card bodies and pre-registration markdown are rendered without the metric guard (`models_page.py:85-87`, `integrity.py:47-50`), despite "No typed-in claims".
- The "validated" banner counts `test_claim` and `test_aborted` rows as results (`registry_view.py:118-138`).
- The status text is stale ("no downstream result exists").
- Security is clean: no path traversal, no pickle or `torch.load` of user paths, no CORS middleware, no secrets, localhost bind.

## Observations (Nice to Fix)

- **O1. Stray untracked files in the repo root.**
  - `uni_keys.pkl`: a 9.5 MB pickled DataFrame of InChIKeys.
  - Four identical 5.5 MB `*.data` blobs and `sym_shape_infer_temp.onnx`: onnxruntime shape-inference temp files from the 11-10 19:57 INT8 export.
  - `q4.log`: "nohup: failed to run command './q.sh'".
  - These were reported on 11-10 and are still there. Delete them or add them to `.gitignore`.
- **O2. Registry workstream keys are inconsistent:** `M1-sonde`/`sonde`, `M2-orbit`/`orbit`, `M3-microbe`/`microbe`, `chemtox`/`M4 ChemTox`, `M7-lite`/`lite`. Harmless today, because `lookup()` does not filter on workstream, but brittle.
- **O3. Long-running processes.**
  - The NWP downloader (PID 2118394, `download_nwp_archive.py --tag m1n_trainval`) is healthy: 2,135 of 5,718 chunks, 0 errors. It needs about 11–34 more days.
  - Its stdout goes to another session's scratchpad, which may be cleaned up.
  - Two `tail -F` monitors (PIDs 1429551, 1474815) have been orphaned since about 11-09.
- **O4. Manifest gaps.**
  - The `sonde_daily` and `sonde_hourly` manifests are unhashed, and they are the main M1 inputs.
  - Dated manifests resolve through symlinks to refreshed data (size mismatches).
  - Chip index files are appended in place.
  - There are no manifests for `chemtox_arch_v2`, `gefs_points`, `ea_wq_sonde`, `naiades_f` or `ea_biofilm`.
  - Files over 2 GiB are never hashed.
- **O5.** `seed.py` sets `PYTHONHASHSEED` at runtime, which affects only child processes. No split depends on `hash()` (checked), so it is harmless.
- **O6.** `metrics._pair`/`_pos_pair` drop non-finite or non-positive pairs per model. This was checked not to bite M2, M7, M5 or M6 (they use common masks). D7's paired rows use a different n per comparator (746–806), so its Holm family mixes subsets.
- **O7.** `registry.lookup()` re-reads 285 MB per call, and `log_result` hashes the whole package per row. Performance only.
- **O8. Missing logs and files.**
  - M1 per-sample validation score files (`samples_val.parquet`) are gone.
  - The SONDE-HF step-1 fit (11-12), the M5-X run and the Toxin arch-v2 round have no `TrainingRun` entries.
- **O9.** Sim conductivity-threshold row `1b582b3a4494` has a CI [791.9, 1050.3] that excludes its own point estimate (1060.3). Partly disclosed.
- **O10.** The ADORE baseline reproduction scored the test block on 10-22, before the "single pre-registered pass". This is disclosed in the test plan; the RESULTS wording could say so.
- **O11.** Sonde split geography is lumpy: the test set has no HUC2 14 or 17 sites, and 118 of 334 validation sites are in HUC2 05.
- **O12. Licence caveats** matter for a SENTINEL-Bench release: WA toxic algae (no redistribution), MN infested waters (research use only), Chicago beaches and Iowa fish kills (no licence stated).

## Integrity Verdict

- **Fabrication detected: No.**
  - Every number the reviewers traced matches a registry row or a saved artifact.
  - Independent recomputations from sealed predictions reproduce:
    - M5 Test A ΔR² (chloride +0.0209 [0.0132, 0.0282]) and M5-X `r2_anomaly`;
    - M7 MdSA 54.446;
    - M6 test ΔKGE −0.00563 (333 sites);
    - EW-v2 H1/H2/H4 BSS and POD;
    - AEGIS-Tap ΔAUROC +0.2103;
    - D1n and D6;
    - all 7 ADORE and 72 prospective Toxin RMSEs (exactly);
    - Orbit validation MdSA.
- **Data leakage detected: Yes, in in-progress validation selection only.**
  - The Toxin arch-v2 R3 leak (C2).
  - Small proximity leaks in the D2 and D7 "new location" splits.
  - Possibly outcome-informed snapshot features in D4 (W7).
  - None was found in a reported test result.
  - Verified clean:
    - the Sonde split: 0 cross-role edges, nearest test-to-train site over 5 km;
    - M5 leave-one-ecoregion-out, with TabPFN context drawn from training rows only;
    - the M5-X pool;
    - the M6 lever pools: 0 reserved, test or val sites;
    - Orbit roles and water bodies;
    - Toxin prospective novelty: 0 CAS or InChIKey overlap, and the strict track is parent-disjoint;
    - NNLS stacking on out-of-fold predictions only;
    - the D4 C5/C6 fixes;
    - EW-v2 features: trailing windows only.
- **All results traceable to code: Partially.**
  - Test looks are pinned by freeze records (616 of 624 pins match) and sealed predictions.
  - Most other rows were written from a dirty tree with no code snapshot.
  - 299 rows came from inline code, and about 16 quoted numbers have no row (W3, W4).
- **Statistical claims valid: Mostly.**
  - The labels (competitive / negative / SOTA-as-ensemble) and Holm decisions hold.
  - The RESULTS.md sentences in W2 overstate, understate or contradict the registry.

## Checklist Summary

Counts are of distinct checks actually performed and reported in this review: the lead's checks plus the seven reviewers' "checked" and "finding" items. N/A means not reached; see "Coverage gaps".

| Category | Items Checked | Passed | Failed | N/A |
|---|---|---|---|---|
| Code Correctness | 26 | 16 | 10 | 8 |
| Data Leakage | 26 | 19 | 7 | 1 |
| Experimental Design | 16 | 9 | 7 | 2 |
| Reproducibility | 18 | 8 | 10 | 1 |
| Result Authenticity | 13 | 8 | 5 | 0 |
| Statistical Validity | 11 | 7 | 4 | 1 |

**Test suite** (full `pytest`, CPU only, about 40 min): **2,746 tests — 2,729 passed, 4 failed, 13 skipped.** The run left `results/registry.jsonl`, `TRAINING_LOG.md` and `logs/training_runs.jsonl` byte-identical (size and mtime checked before and after). None of the failures is a defect in a scoring path:

- `test_bioassess_f.py::test_the_real_stamp_row_passes_the_guard_and_names_both_files` is **stale**. It reads the live registry and expects that the lead has not logged G2, but `bioassess_f/gate_g2` was logged on 2026-11-14.
- `test_hydromet_testlook.py::test_test_look_cli_refuses_candidate_as_freeze` is **stale**. It asserts that the `M6_test/TEST_LOOK.json` marker does not exist, but the look was run on 2026-11-09.
- `test_lite.py::test_scoring_hash_covers_scorer_import_closure` is **expected drift** after a spent look. Orbit-code changes pulled `sentinel/data/matchups.py` and `sentinel/models/orbit/wqp_surface.py` into the Lite scorer's import closure, outside the frozen set. It matters only for a re-score; `freeze_archives/lite_freeze_20261109T170530.tar.gz` holds the frozen code.
- `test_hydromet_sota_v2_guard.py::test_b2_closure_files_bind_at_the_confirmed_hashes` is **a guard working as designed**. `sentinel/hydromet_sota/gbm.py` (now `be352230…`, pinned `e97af854…`) was edited 2026-11-14 07:30Z for the QStack stopping-set rebuild authorised by stamp `e5204edddc21`. The B-2 pin has not been re-ruled. No M6 registry row was written after the edit, so nothing is void yet, but **the lead must rule before the next M6 job**.

Three of the four failures come from tests that assert the live project state (registry rows, run markers). Those break as the project advances; move such checks into guard scripts and keep unit tests on fixtures.

## Detailed Findings by workstream (evidence, verified OK)

**Core (lead):**
- `registry.py` is append-only, refuses NaN, and uses a locked fsync append.
- `lookup()` refuses ambiguous rows.
- `gpu.py` fails closed when the GPU state cannot be read, and refuses foreign-user cards.
- `splits.py` group, spatial-block and time splits are correct, and `assert_disjoint` is sound.
- `bootstrap.py`: the cluster bootstrap and Holm step-down are correct. Its p-value is two-sided; the direction is the caller's job (see W8).
- `metrics.py`: formulas are correct; see O6.
- The `events.py` v1.0 hash `4279d242…` is intact.
- All 13 v2 commits carry `Co-Authored-By: Claude` trailers. Compute disclosure (RTX 2080 Ti) matches the hardware. No credential patterns appear in the repo, registry or logs. `keys.env` is mode 0600.
- All 20 registry ids cited in RESULTS.md exist; 2 are superseded (one deliberately, `6e7d3d36dcd6`; one stale, `ced6d0538314`).

**M1 Sonde / EW-v2:**
- All `FREEZE_ew.json` pins match: 22 scoring files and 90 artifacts.
- There is one claim row and no M1 forecasting test rows.
- Test-A recomputes exactly: H1 BSS 0.0127, 43 onsets, 11 groups; POD 37/43.
- Holm with p=1, the one-sided p-values, the power rule and the placebo cluster bootstrap match the protocol.
- The "Sonde leak" (F-1 standardisation scalars, F-5 hourly blanking index) was fixed before any fit; no registry row was affected.
- Fine-tuning used train-role sites only, and CRPS was computed on identical rows across models.

**M2 Orbit / M7 Lite:**
- `FREEZE_lite.json`, the weights, the ONNX files and the sealed `SHA256SUMS` verify. There is one claim, one seal and one score.
- H-G6 is false and the "negative" label reproduces: Secchi vs GBM +10.21 [4.71, 14.44] in the reviewer's own bootstrap.
- Orbit has no test look. Its roles are a pure function of coordinates and date, normalisation is fit on training data only, and comparators are fair (MDN_B: 10-init ensemble selected in its own favour).
- MdSA's positive-pair rule does not bite, because all models predict in log space.

**M3 Microbe / M5 Biota:**
- Test A: 967 test visits share a 1-km location with a development visit, all in the same ecoregion, so leave-one-ecoregion-out excludes them all.
- TabPFN context is drawn from training rows only. Paired comparisons are truly paired. The Holm families (18 and 6) match the freeze.
- The exposure disclosure (A1/A2) is complete per the registry.
- M5-X was a single clean look: the claim precedes sealing by 15 h, and 141 sealed hashes verify.
- No M3 test or holdout row exists.

**M4 Toxin:**
- 28 of 28 pinned repo files and 6 of 6 data files match. There have been no arch-v2 test looks.
- The NNLS out-of-fold sources have 0 finite values at test positions.
- The arch-v2 pool and test blocks share 0 hold-out units and 0 CAS numbers.
- The seed-0 non-reproducibility is isolated to `gpboost_multitaxa`, as disclosed.

**M6 Hydro:**
- 46 of 46 frozen files and 25 of 25 weights match.
- The test ΔKGE recomputes from raw data: 333 sites, bootstrap CI [−0.0198, 0.0037] against the registry's [−0.0199, 0.0032].
- The lever pool has 0 reserved, test or inner sites, and dates span WY2008–21.
- The EA split preview hash `1395957e…0246` reproduces, and there are 0 `M6EA` rows.
- The `gso_mt/trainer.py` and `stack/build.py` re-pins are disclosed (deviations entry 3).

**Downstream / Fuse / Sim / Platform:**
- 5 of 7 downstream freezes have every scoring file matching, and all 7 split and data pins match (107 of 107 data files).
- D4 recompute: +0.2103 [0.132, 0.294] for HUC8 against the registry's [0.130, 0.297].
- No look-ahead was found in D1, D1n, D2 or D6. D4 C5/C6 are present in code. D5 has no location within 1 km of another role.
- Fuse and Sim claims are validation-only and mostly negative. No causal claim appears anywhere.

**Data layer:**
- The Sonde split sha `fd4bb14f…` recomputes: 0 cross-role edges, and every test site is more than 5 km from training.
- USGS qualifiers are masked. The hourly UTC conversion and the local-standard daily day are correct. Forcings show no look-ahead (lag correlations).
- WQP unit conversions are correct. Censored rows keep NaN plus the limit (no DL/2).
- The 2026-11-08 refresh is identical to the prior data through 2023-09-30.

## Coverage gaps (not reviewed)

- `orbit_v2/*` internals (dev_v5m round).
- `litev2`/`litessl` training code and the Lite national tracks.
- `events/{orbit,lite}.py`.
- STAC/chip/NAIP builders; GLORIA band simulation; NLDI/StreamCat delineation.
- `thermox/` and `gso_mt/` nets.
- Toxin `unseen_taxa.py` internals; T2/H4/H5 arms; chemprop/TabPFN/CheMeleon internals.
- D3 KillAlert and D8 code.
- `sim/{model,physics,checks,latent,strata}.py`.
- Most of `REVIEW_REPORT_PRE_TRAINING.md`, beyond targeted greps.

## How this review was run

- **Lead checks:**
  - Core modules: registry, run log, GPU, seed, manifest, splits, bootstrap, metrics.
  - A script re-hashing every sha256 pin in the 28 freeze, candidate and lock records (624 pairs).
  - A script re-hashing every file pinned by registry snapshot rows (371 files; mismatches resolved against later freezes).
  - Registry provenance statistics.
  - Credential-pattern scan.
  - Commit trailers.
  - Public branch heads (`git ls-remote`).
  - The full test suite.
- **Workstream reviews:** seven independent reviewers, each with a read-only brief, covered M1 + EW-v2 + live, M2 + M7, M3 + M5, M4, M6, Downstream + Fuse + Sim + Platform, and the data layer. Each traced RESULTS.md numbers to registry ids and recomputed headline numbers from sealed artifacts.
- **Lead re-verification:** the lead independently confirmed the four critical findings at the code or file level, as well as the M1 control rows.
- **Evidence scripts** are in the session scratchpad: `check_freeze_hashes.py`, `check_snapshots.py`, and `agent_*/`. That directory is temporary; copy anything you want to keep.
