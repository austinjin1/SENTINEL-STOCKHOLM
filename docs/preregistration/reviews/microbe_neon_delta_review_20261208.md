# Independent review: M3 NEON-path delta (deviations-02 baselines, fixes R1–R8, ruling B4), static snapshot

**Date:** 2026-12-08, about 00:36–01:40 EST.
**Reviewer:** an independent Claude agent commissioned by the lead.
**Mode:** read-only.
- No file was edited except this one.
- No registry row was written.
- Nothing was fitted on real data. The only fits were synthetic, inside the tests, a scratch mutation copy of the code and one scratch check.
- No NEON test-block row or label was read, and no England file was opened. Every real-data check used the development loader and the registered development out-of-fold (OOF) files.

## Snapshot

**Reviewed against code-pin row `42b79eca904d`** (06:06:53Z), which supersedes `7d6c562847bd` (05:32:56Z; log E52). I confirmed from the two registry rows that they differ in **one file only**:
- `scripts/data/download_ea_biofilm.py` (`21f4218a…` → `72611621…`, England fix E10);
- the same 30 paths;
- identical data pins (`microbe_wq` `c43a6855…`, `microbe_wq_geo_dev` `b0c8e11f…`);
- identical `pre_review`, `ruling` and `missing` fields;
- the same registering script (`microbe_code_pin.py` `495fa9a0…`).

**File state.**
- All 30 current files hash equal to `42b79eca904d`.
- The eight delta files and the test were byte-identical from 00:37 EST to the end of the review.
- This review therefore applies unchanged to `42b79eca904d`.

**`download_ea_biofilm.py` does not belong in the NEON pin** (finding D8).

| File | sha256 (16 hex) |
|---|---|
| `sentinel/models/microbe/prefit_extra.py` | `1e1d3e168f227a04` |
| `scripts/eval/microbe_prefit_extra.py` | `589fab1f2200b871` |
| `sentinel/models/microbe/prefit_look.py` | `6722acb737041e38` |
| `scripts/eval/microbe_final.py` | `7a049f8390133514` |
| `sentinel/models/microbe/geo_look.py` | `bbc6d29fd8a9656f` |
| `scripts/eval/microbe_freeze_candidate_v2.py` | `72b521aadc870166` |
| `scripts/eval/microbe_prefit_close.py` | `32d215bb1f764bd9` |
| `sentinel/models/microbe/seed_rule.py` | `146c1f67cccfaa90` |
| `tests/test_microbe_ssb_scoring.py` | `e3091debda6af42e` (not in the pin) |
| unchanged: `prefit.py` | `7f04e426745cfc4f` |
| unchanged: `wa.py` | `77ebca08614f344e` |

**Governing.**
- `microbe_round3_deviations_02.md` (`092df867…`), stamped by row `e38bb0cf8347` (lead, 05:16Z).
- Fixes R1–R8 of `microbe_neon_look_path_review_20261207.md`, and its 12-08 addendum on B4.
- Log E52 (B4: Holm "per (comparator, seed pair, unit)"; `label_eligible` = the family's pass AND the baseline pass AND B4).

---

## Verdict: **PASS WITH FIXES**

**What is right.** The delta does what deviations 02 and R1–R8 ask:
- The 13 baselines are pre-fitted on exactly the protocol's rows, and they reproduce the development predictions.
- Every pre-claim check covers the extra units.
- Both scorers test the candidate against each target's strongest baseline, at the site and domain units with Holm.
- Both scorers apply B4 to every seed pair, the baseline included.
- `label_eligible` combines the three rules and excludes the descriptive targets.
- The per-seed P predictions and the baseline frames are written before the seal.
- Nothing reads a NEON test row or label before the claim.

### Blocking items (fix before the FREEZE; nothing needs re-fitting)

- **B-1 (D1). GEO B4 Holm families.**
  - Key the GEO seed-rule comparators by **role** (tier-0, genus), as the seed-mean H-GEO test does (`geo_look.py:235` builds them by model name).
  - Today the B4 Holm family of `log_nh4` against `context_rf`, and of `log_uv254` against `context_ridge`, holds one target. The seed-mean H-GEO test runs Holm over 8 targets per role, so for those comparisons B4 is less strict than the seed-mean test it repeats.
- **B-2 (D3). Exercise the prediction half before the claim.** No test, and no pre-claim check, runs the code that writes the sealed per-seed files: `microbe_final.predict_and_seal`'s per-seed and baseline writing, `geo_look.predict`'s, `prefit_extra.predict_baselines` and `seed_rule.predict_pinned_seeds`. All of it first runs inside the claim, where a failure on the P path aborts and burns the look. Either:
  - add a synthetic test of `predict_and_seal` on a sandbox design root; or
  - have `check_before_claim` run `predict_baselines` and `predict_pinned_seeds` over the development folds and compare them with the rehearsal.

  My scratch check (below) found both functions correct on synthetic data; this is a hardening gap, not a defect found.
- **B-3 (D2). Add `sentinel/models/microbe/wa.py` and `sentinel/models/microbe/prefit_extra.py` to `prefit_look.FIT_MODULES`.**
  - Where: `prefit_look.py:38-41`.
  - They hold the WA-PLS fit and predict code and the `WAPLSState` class. Without them R2 does not tie the WA-PLS states to their code.
  - R3's 1e-9 closed-rehearsal comparison catches predict-path drift on development rows only.

- **B-4 (D9). Make R3's development-OOF tolerance float32-aware before the closure.**
  - `TOL_OOF` is an absolute 1e-5 (`prefit_look.py:48`).
  - The ridge references were computed in float32. On the 10 ridge states written so far (D01–D04) the largest gap is already **8.3e-6**: `ridge_v4clr`, `log_sc`, a value of about 2.1, so a relative gap of 5.3e-6, about 35 float32 ulps.
  - The other 15 domains can plausibly cross 1e-5. R3 would then refuse the closure.
  - That fails closed and burns nothing, but it would stall the path to the FREEZE.
  - Fix: use a relative or ulp-based tolerance for references stored as float32, for example `|Δ| ≤ 1e-5 + 1e-5·|ref|`. Keep 1e-9 for the closed-rehearsal comparison.

- **B-5 (addendum below). Reset the id-keyed feature caches at every design change, from code outside `FIT_MODULES`.**
  - Do this in `prefit_look.check_before_claim` (between families and before returning) and in `microbe_final.predict_and_seal` (before the holdout design is loaded).
  - **Do not edit `features.py` or `baselines.py` before the NEON look.** They are R2 fit modules, and an edit voids the code tie of every pinned state.
  - The NEON exposure is **EXCLUDED** on every path. This is defence in depth for an irreversible look, against a bug **CONFIRMED** in the sibling R3-A path.

**The end-to-end test** passes, and each of its four cases fails under its matching source mutation (§5). Three weaker spots survive mutation:
- each of the two baseline gates is masked by the other (M2b, M2c);
- the Holm step of the baseline test is never exercised (M5).

These are recommended test additions, not blocking.

---

## 1. The 13 baselines: **rows exact; own-target fits exact; WA-PLS equals `wa.fit_predict`**

**The units.** `prefit_extra.extra_units` (`prefit_extra.py:156-179`):
- skips the three descriptive targets (`DESCRIPTIVE`, `:38`) and the baselines already fitted on every target by the main plan (`ridge_v4clr` for `log_tp`; `xgb_clr_tuned` for `log_cl`; `rf_clr_tuned` for `do_sat`);
- refuses an ensemble or any model without a path;
- groups targets by model and sets `descriptors: False` on `reserve`.

The fixed extra plan (`prefit_plan_extra.json`) holds 28 model-seed units × 19 domains = **532**, exactly the deviations 02 §7 list:
- P on both routes: `xgb_v4clr_3000`/`log_sc`, `wa_pls`/`log_turb`, `xgb_clr_context`/`do`, `xgb_v4clr_context`/`log_chla`;
- G: `wa_pls`/(`ph`, `log_dic`), `ridge_clr`/(`log_so4`, `log_ca`), `xgb_clr_context`/`log_nh4`, `xgb_v4clr_context`/`log_uv254`.

**Training rows.** The extra driver uses `prefit_look.train_ids` (route-aware; the reserve route never adds .001 rows; `prefit_look.py:269-279`).

**Real data, read-only.** The 16 extra `P:timeout` units written by 00:39 EST (D01, D02) were run through `prefit_look`'s own R4 and R3:
- training ids are equal for both domains;
- every unit reproduces the registered development OOF **bit for bit**: `wa_pls`/`log_turb`, `xgb_clr_context`/`do` (seeds 0–2), `xgb_v4clr_3000`/`log_sc` (the V4-MR path), `xgb_v4clr_context`/`log_chla`;
- `max_abs_diff_vs_oof` = 0, with no OOF gaps.

Development OOF files exist for **every** extra model on the timeout route of both families, so R3 compares each one. The reserve route has no OOF and relies on the closed rehearsal.

**Own-target exactness, per learner.**
- **XGB.** The features do not depend on the target: the CLR keep set and the context fill come from the training rows. Each target is a separate model with the same seed. The real data above is bitwise.
- **Ridge.** `prefit._ridge_fit` fits the scaler, and selects alpha by site-grouped `GroupKFold`, on that target's finite rows only, so it is independent of the other targets. `test_a_unit_on_its_own_target_equals_the_all_target_fit[ridge_clr-log_so4]` is bitwise.
- **WA-PLS.** The vocabulary (units in ≥ 2 training events) does not depend on the target. Component selection and the fit run per target, exactly as in `wa.fit_predict` (`wa.py:166-199` against `prefit_extra.py:65-105`). `test_wapls_state_equals_wa_fit_predict` agrees to 1e-12, and the real data is bitwise.

**Rehearsal tolerance.** I ran R3 read-only on the 10 main `P:timeout` ridge states written so far: `ridge_v4clr`, `ridge_clr` and `context_ridge` over D01–D04. It passes, but the worst gap is 8.3e-6 against the 1e-5 limit, all of it on `log_sc`. See B-4.

XGB, WA-PLS and context units are bitwise, so the tolerance matters only for ridge.

## 2. R1–R6 cover the extra units: **yes** (one gap, B-3)

`check_before_claim` (`prefit_look.py:438-457`) runs every check on `all_parts(fr)`, which holds the main parts and the deviations-02 parts.

| Fix | What it checks |
|---|---|
| R1 | Coverage by (domain, model) key, the exact seed set, targets, params, family and route, for every extra unit (`required_extra_units`, `:176-190`). |
| R2 | The FREEZE-named pin and every unit's pin against `FIT_MODULES` and the data pins. Gap: B-3. |
| R4 | Order hash and `n` per unit, route-aware. |
| R3 | Load and predict of every unit, against the development OOF (1e-5) and the closed rehearsal (1e-9), with library versions. |
| R6 | A 0444 closed record listing the extra manifests, and 0444 manifests. |
| R5 | The P path loads only the P and P-extra parts; the G parts load inside the GEO `try`. |

**The drivers.**
- `microbe_prefit_extra.py` refuses after the FREEZE or the closed record, refuses without the deviations-02 stamp, holds a flock per part, and budgets by the longest unit.
- `microbe_prefit_close.py` takes every lock (main and extra), records R1–R4 and the rehearsal, and sets 0444 before the O_EXCL `PREFIT_CLOSED.json`.

**The candidate writer** now pins:
- the round-3 files and both deviations files;
- the corrected stamp rows (deviations 03 `1add9b88f0af`; round-3 `4df0147dcb8a`, `ba92ca8e27d6`; deviations 02 from the registry);
- the fit-time scripts and plans in `artifacts`.

It emits no `prefit` block unless key coverage passes **and** the closed record exists (`microbe_freeze_candidate_v2.py:305-322`). This is R7.

## 3. The scorers: **strongest-baseline test, Holm, eligibility**

**`microbe_final.score`** (`:198-249`).
- The candidate is tested against `{route}__ssb.parquet` for each non-descriptive (route, target) hypothesis (`prefit_extra.ssb_compare`, `:214-234`).
- Each test is paired (`evaluate.paired_vs`) at the site **and** the domain unit, with Holm across the family's keys per unit.
- `holm_both` needs both rejections and Δ > 0.

**`label_eligible`** = `passed[route|target]` (the hypothesis passes every reference, H-M3 Holm) AND the baseline `holm_both` AND B4.
- The three descriptive targets get no baseline record, so they can never be eligible.
- `geo_look.score` (`:215-243`) does the same over the 8 GEO targets.

**Clarification (D4, Info).** "The family's pass" (E52) is implemented as the hypothesis's own pass, not the family-level decision (≥ 2 targets). If the lead means the latter, add `hm3_pass`/`hgeo_pass` to the rule.

## 4. B4: **every seed pair, the baseline included, both units, Holm** (GEO grouping: B-1)

**The rule (`seed_rule.b4_check`, `:62-93`).**
- Every (candidate seed s, comparator seed s′) pair gets the paired test at both units.
- Holm runs per (comparator, s, s′, unit) across the family's hypotheses.
- A hypothesis passes only if every cell rejects with Δ > 0. Point-estimate orderings are not used.

**The sealed files (before the seal).**
- `predict_and_seal` writes `{route}__{model}__seed{s}.parquet` for M\* and every comparator (ensembles through their members: `seed_rule.combine`), `{route}__ssb.parquet`, `{route}__ssb__seed{s}.parquet` and `seeds.json`, then seals (`microbe_final.py:103-133`).
- `geo_look.predict` writes the GEO per-seed files and the baseline frames, and records both seed lists in `geo_test_ids.json` (`:119-137`).

**Ensembles.** `predict_pinned_seeds` goes through members, which closes F8.

**The grouping.**
- P groups B4 by comparator name, which matches its seed-mean Holm.
- GEO groups by model name, while its seed-mean Holm groups by role. That is B-1.

## 5. The end-to-end test and mutations

`test_microbe_ssb_scoring.py` builds a sealed sandbox look (claim, predictions, seal under a patched runs root, registry and freeze directory) and runs the real `microbe_final.score` and, through it, `geo_look.score`.

| Case | Targets | Expected |
|---|---|---|
| 1. The baseline beats the candidate | `log_sc`, `ph` | not eligible |
| 2. Descriptive target | `log_doc` | not eligible |
| 3. Beats everything | `do`, `log_cl` | eligible |
| 4. One seed loses (B4) | `log_turb`, `log_so4` | not eligible |

Its own mutation test monkeypatches three rules.

I ran **source-level** mutations independently:
- in a scratch copy of `sentinel/` plus the driver and the test (data and runs roots set to scratch);
- each edit applied exactly once;
- the real main test run against each copy, sequentially, at 4 threads, nice 15.

| Mutation (source edit in the copy) | Case it targets | Result of the main test |
|---|---|---|
| M0 none | sanity of the copy | **passed** (137.6 s) |
| M1 `DESCRIPTIVE = ()` | 2 (descriptive) | **failed**, line 172: `log_doc` eligible |
| M2a baseline removed from `label_eligible` **and** from the B4 pairs, both scorers (the descriptive exclusion kept) | 1 (baseline wins) | **failed**, line 169: `log_sc` eligible |
| M3 B4 removed from `label_eligible`, both scorers | 4 (one seed loses) | **failed**, line 179: `log_turb` eligible |
| M4 baseline comparison not computed (`ssb = {}`), both scorers | 3 (eligible) | **failed**, line 170 (`KeyError: 'diff'`). The case-3 assertions at lines 175–176 cannot hold either, because no target can be eligible without a baseline record. |
| M6 B4 reduced to point estimates | 4 (inferential rule) | **failed**, line 187: GEO `log_so4`'s noise seed passes on point estimate alone |
| M2b only the seed-mean baseline gate removed | 1 | survives: B4's baseline seed pairs still block it (as log E53 found) |
| M2c only the B4 baseline pairs removed | 1 | survives: the seed-mean baseline gate still blocks it |
| M5 Holm removed from `ssb_compare` (raw p < 0.05) | 1 and 3 | survives: the synthetic effects are too strong for Holm to matter |

**What survives.** Each of the four cases fails under its matching mutation (cases 1–4: M2a, M1, M4, M3). The inferential seed rule is pinned too (M6). The survivors mean that a later change breaking only one of the two baseline gates, or only the baseline test's Holm step, would pass this test.

**Recommended test additions:**
- a target that beats its baseline in the seed mean but loses to it in one seed pair, which pins M2c;
- a target whose baseline p-value is rejected unadjusted but not after Holm, which pins M5.

## 6. No NEON test row or label before the claim: **holds**

**Before the claim**, every function the delta adds reads only:
- the development designs (`prefit_look.development_designs` → `load_design()` without holdout, plus `attach_master`);
- own-domain **development** rows;
- the development OOF files;
- byte hashes of the data pins.

This covers `prefit_look` (R1–R6, the rehearsal), `microbe_prefit_extra.py`, `microbe_prefit_close.py` and the candidate writer.

**Inside and after the claim.** `predict_baselines` and `predict_pinned_seeds` run only inside the claim; the scorers run only after the seal. Neither code path reads a label before that.

As before (F14 of 12-07), the development loader reads all of `samples.parquet` before dropping the holdout rows. No value is used.

## Other findings

| # | Sev. | Finding |
|---|---|---|
| D5 | Info | The P path calls `required_extra_parts(fr)`, which computes the G unit list and so reads the G tier-0 choice file (`prefit_extra.main_models`). The same call runs before the claim, and the file is a pinned artifact, so it cannot newly fail inside the claim. It is still a coupling of P to G. |
| D6 | Info | `ssb_compare` drops NaN p-values from Holm's m (`prefit_extra.py:231`), as the other references do. |
| D7 | Info | Scoring cost: B4 adds about 1,100 paired bootstraps (B = 2,000) on P and about 100 on G. The E2E test takes about 140 s on 160 rows, so the real look's scoring stays well inside the job limit. Time it in the rehearsal. |
| D8 | Low | **`scripts/data/download_ea_biofilm.py` does not belong in the NEON code pin.** See below. |

**D8 in detail.**
- **No NEON use.** No NEON pre-fit, look or scoring file imports or runs `download_ea_biofilm.py` (grep: only `testlook_ea.py`, both code-pin scripts, EA tests and the script itself). It is not in the NEON guard's scoring hash (`testlook.frozen_files()`).
- **Where it belongs.** It is the England read stream. It is already where it belongs: the England guard's entry points and scoring hash (`testlook_ea`), and the England code pin (`microbe_ea_code_pin.CODE`).
- **The cost of listing it.** It was added to the NEON `CODE` list at 23:12 EST on 12-07 (row `6993857a4f0f`). Since then every England stream fix forces a new NEON pin row, as `7d6c562847bd` → `42b79eca904d` just did. The NEON pre-fit drivers also refuse to start until `current_matches(latest_row())` holds again.
- **Not a correctness issue.** R2 compares only `FIT_MODULES`, so the mixed pins are tolerated. It is churn and noise in the NEON provenance.
- **Fix.** Remove it from `scripts/eval/microbe_code_pin.py` `CODE`. That needs one more NEON pin row, which R2 tolerates.

## Tests

**Targeted delta tests** (one run; 4 threads, `nice -n 15`, `-B`): **59 passed, 0 failed** in 644 s.
- `tests/test_microbe_ssb_scoring.py` (4);
- `test_microbe_prefit_extra.py`;
- `test_microbe_prefit_look.py`;
- `test_microbe_prefit.py`;
- `test_microbe_geo_look.py`;
- `test_microbe_testlook.py`.

The only warnings are scipy's constant-input warnings on synthetic arrays.

**Scratch checks.** These were synthetic, in a tmp dir, and are not tests in the repo.

- **The prediction half** (B-2), on pinned synthetic states:
  - `seed_rule.predict_pinned_seeds`' seed mean is **bitwise** equal to `prefit.predict_pinned` for an ensemble (`ens_ridge_clr+xgb_clr`), an XGB model and a deterministic model;
  - ensemble seed s equals (ridge seed 0 + xgb seed s) / 2 exactly;
  - `prefit_extra.predict_baselines` returns exactly the non-descriptive targets, each equal to its baseline predicted directly (main `ridge_clr`/`global_mean`, extra `wa_pls`/`xgb_clr_context`), with the right seed lists and per-seed frames.

  These functions are correct as written. B-2 asks for this check to live in the repo or before the claim.
- **Mutation runs** (§5): nine runs, one at a time, 4 threads, nice 15, each against a fresh scratch copy whose data and runs roots pointed at scratch directories.

---

## Addendum (2026-12-08, about 02:00 EST): NEON exposure to the id-keyed feature-cache bug (R3-A review F1)

**The bug (confirmed in R3-A, DG-A).**
- `features._all_genus_counts` (`features.py:35-44`) keys its cache on `(id(tokens), len(tokens), rank)`, and `baselines.v4_tokens` (`baselines.py:73-80`) on `(id(design.tokens), len(design.tokens))`. Neither cache holds a reference to the keyed object.
- When a token table is freed and a **different** table of the **same length** takes its address, the second is featurised with the first's cached counts.
- The same pattern exists in `baselines._SE_CACHE`, `v4mr._RC_CACHE` (partly guarded by the first three sample ids and the sample count), `niche._UT_CACHE`, `niche._FOLD_CACHE` (an id plus content hashes) and England's `microbe_ea.models._V150`.
- `v4mr._X_CACHE` keeps strong references and `_MO_CACHE` hashes content, so those two are safe.

**What a collision needs.** In one process, two token tables of equal length but **different content**, with the first freed while its cache entry is current.

**What every NEON caller does.** Each one passes either `design.tokens` or the cached `v4_tokens(design)`:
- `prefit.py:128-136`;
- `baselines.py:243-262`;
- `microbe_ea/models.py:82-182`;
- `scripts/train/microbe_controls.py:132`.

None passes a temporary subset or a rewritten table. NEON code never edits tokens while keeping their length.

### Exposure by path

| Path | Exposure | Why |
|---|---|---|
| Running main pre-fit (`microbe_prefit.py`) | **EXCLUDED** | `designs()` loads the P and the G development design once, and both stay alive (dict `D`) for the whole process. Each part uses one of them for every unit. Every cache key refers to a live object, so no id can be reused. The two tables are also byte-identical (both are `load_design()` on `lodo`), so even a cross-hit would return identical counts. |
| 13-baseline extra pre-fit (`microbe_prefit_extra.py`) | **EXCLUDED** | The same `MP.designs()` structure. |
| Pre-claim rehearsal (`prefit_look.check_before_claim`, `microbe_prefit_close.py`) | **EXCLUDED in effect** | `rehearse` alternates between the P and G development designs (part order G, P, P, G, P, P). Each switch clears `_V4_CACHE` and frees the other design's derived V4 table, so a stale hit between P and G is **possible**. The tables are byte-identical in content, so a hit cannot change a feature. R3 (OOF 1e-5, closed rehearsal 1e-9) would also catch any change. |
| `microbe_final.py` and `geo_look.py` inside the claim | **EXCLUDED** | One full design (`load_design(allow_holdout=True, with_release_v1=True)`) serves P and G. The development designs freed after `check_before_claim` have a **different token length** (the full design adds holdout and .001 rows), so no stale key can match. |
| Scoring (both scorers) | **EXCLUDED** | Reads sealed predictions only; no features are computed. |
| Past development LODO numbers | **EXCLUDED on the evidence** | Development scripts reload designs only as byte-identical development or development+.001 tables. The two have different lengths, and same-length reloads are identical in content (`microbe_cv.py:200-207`, `microbe_compare.py:88-89`; `microbe_arch_v2_cv.py:169` builds one design). The controls permute targets only, with tokens shared. The cold recomputations below agree. |

### Cold recomputations

Each unit was recomputed in a **fresh process**, through the development path (`archv2.fit_predict` on the development design), for one LODO domain, and compared with the registered development OOF file. The check was requested by the coordinator; development rows only, nothing written.

| Family | Unit | Domain | Targets | Result |
|---|---|---|---|---|
| P | `xgb_clr` seed 0 | D07 | log_tn, log_sc | **bitwise** |
| P | `xgb_v4clr` seed 2 | D13 | log_doc, do | **bitwise** |
| P | `xgb_v4clr_context` seed 1 | D17 | log_chla, log_tp | **bitwise** |
| P | `rf_clr` seed 1 | D03 | log_no3, log_turb | max \|Δ\| 4.4e-16 (RF threaded averaging); equal after float32 |
| P | `ridge_v4clr` | D11 | log_sc, log_tp | max \|Δ\| 5.7e-6 (the float32-arithmetic reference; B-4) |
| G | `xgb_clr_tuned` seed 0 | D19 | ph, log_cl | **bitwise** (the round-3 fold-18 unit, from its own process) |
| G | `wa_pls` | D12 | ph, log_dic | **bitwise** |
| G | `ridge_clr` | D05 | log_so4, log_ca | max \|Δ\| 1.7e-6 (float32 reference) |
| G | `context_rf` seed 2 | D09 | log_nh4 | max \|Δ\| 6.7e-16; equal after float32 |

**Units that ran after others in the same process.** The pinned pre-fit states compared in §1 were each fitted in a long process after many other units on the same design:
- the main `P:timeout` units on D01, the ridge units on D01–D04, the extra units on D01–D02, and G `xgb_v4mr` on D01.

They reproduce the same registered OOF: bitwise for XGB, WA-PLS and context models, and to float32 storage for ridge.

**Conclusion.** None of the 9 cold units or the 36 pinned-state comparisons shows the large, structured error a collision produces. The residual differences are known, ulp-sized or float32-arithmetic effects.

### Recommendation for the NEON FREEZE (no file was modified)

1. **Keep `features.py` and `baselines.py` unchanged until the NEON look is scored.** They are R2 `FIT_MODULES`, so an edit voids every pinned state's code tie and would force re-fits or a ruling.
2. **B-5. Reset the caches from code outside `FIT_MODULES`.**
   - Add a `reset_feature_caches()` in `prefit_look.py` that clears `features._GC_CACHE`, `baselines._V4_CACHE` and `_SE_CACHE`, `v4mr._RC_CACHE`, `_X_CACHE`, `_STACK_CACHE` and `_MO_CACHE`, and `niche._UT_CACHE` and `_FOLD_CACHE`.
   - Call it in `rehearse` whenever the design changes, at the end of `check_before_claim`, and at the start of `microbe_final.predict_and_seal`.
   - Add a guard that refuses a second live design whose tokens have the same length as the first but a different content fingerprint (for example sha256 of the `sample_id`, `seq_id` and `count` columns). That makes the remaining assumption checkable.
3. **Process isolation.** The pre-fit is already one part per process with one design per family. Keep it that way. The closure and the pre-claim rehearsal may stay in one process once B-5 is in place.
4. **After the NEON look** (or with a lead ruling and an R3 re-validation now), fix the caches at the source: keep a strong reference to the keyed object (as `v4mr._X_CACHE` does), or key by content.
   - R3-A needs this now.
   - England's `_V150` has the same pattern. Today England is safe only because its pre-fit keeps every design alive (`_DESIGNS`) and each England process builds one England design.
