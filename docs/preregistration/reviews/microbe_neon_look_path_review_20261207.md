# Independent review: M3 SENTINEL-Microbe NEON look path after round-3 deviations 01 (pre-fitted final models)

**Date:** 2026-12-07, about 23:05–23:50 EST (2026-12-08 04:05–04:50 UTC).
**Reviewer:** an independent Claude agent commissioned by the lead (I-05; part-3 ruling P3-1).
**Mode:** read-only.
- No file was edited except this one.
- No registry row was written.
- Nothing was fitted on real data. The only fits were the synthetic ones inside the unit tests, in `tmp_path`.
- No NEON test-block or reserve label value was read or used, and no England file was opened.
  - Every real-data check below used the guarded development loader `load_design()`, without holdout. Like every development run, that loader drops holdout and reserve rows as it loads (see F14).
  - The checks also used the frozen split's id lists and the registered development out-of-fold (OOF) prediction files.
  - The code-pin comparison called `microbe_code_pin.entry()` in-process, without `--register`.

## Scope and file state

The pre-fit was **running during the review**. Three processes started at 23:04 EST:
- the parts are `P:timeout`, `P:reserve` and `G:timeout`;
- the flags are `--max-hours 1.75 --skip-models rf_clr rf_clr_tuned context_rf`;
- each runs under `timeout --signal=TERM 6900`.

The M3 agent also edited files during the review (see the last note).

### Files reviewed (re-hashed at 23:33 EST)

| File | sha256 |
|---|---|
| `scripts/eval/microbe_final.py` | `94c2c933be40…` (as briefed) |
| `sentinel/models/microbe/geo_look.py` | `b134b8437b95…` (as briefed) |
| `sentinel/models/microbe/prefit.py` | `7f04e426745c…` (as briefed) |
| `scripts/eval/microbe_prefit.py` | `1aa1a430c16c…` |
| `scripts/eval/microbe_freeze_candidate_v2.py` | `d22d4104d10d…` |
| `sentinel/models/microbe/testlook.py` | `a8def2a45a31…`: unchanged, equal to round-3 amendment §1 |
| `scripts/eval/microbe_code_pin.py` | `662bdf667d56…`: **changed during the review** from `97eb702ae739…` at 23:12:12 EST, when `download_ea_biofilm.py` was added to `CODE` |
| `docs/preregistration/FREEZE_microbe_candidate.json` | `4ca2795c72d1…`: `prefit: null`; its `scoring_code_sha256` is stale, because `prefit.py` changed after the candidate was written |
| `sentinel_runs/microbe/prefit/prefit_plan.json` | `dc3d61d84947…` (55 model-seed units × 19 domains) |

### Code-pin rows

| Row | Time (UTC) | Note |
|---|---|---|
| `a238f976db0c` | 04:00:19 | older `prefit.py` `ae585649…` and `microbe_prefit.py` `772aa5f3…` |
| `22a0c568f5a6` | 04:04:43 | the briefed row; every unit written so far carries it |
| `6993857a4f0f` | 04:12:12 | 24 files; it differs from `22a0c568f5a6` only by `download_ea_biofilm.py` and the edited pin script |

The fit-relevant hashes of the two latest rows are identical. `current_matches(6993857a4f0f)` is true.

**Manifests at 23:35 EST.** `P:timeout` holds 11 units, `P:reserve` 11 and `G:timeout` 2, all for domain D01. Every unit carries code-pin row `22a0c568f5a6` and `pre_review: true`.

---

## Verdict: **PASS WITH FIXES**

**What is correct.** The part of the design that decides validity is right:
- the fitted models are the protocol's models;
- they are fitted on exactly the stamped development rows;
- no test row or test label can enter a fit, selection or calibration;
- nothing is fitted inside the claim;
- the NEON guard is unchanged and intact.

**What is wrong.** The pre-claim verification is narrower than rule 7 ("all artifacts verified before the claim") needs. `verify_pinned` hashes the units the manifests *list*. It does not check any of the following:
- that the listed units cover what the claim will request;
- that the pickles load and predict under the current libraries;
- that the code which fitted them is the code which will transform the test rows;
- that their training rows are the protocol's.

The first two gaps surface only **inside** the claim, where the exception aborts the look and burns it. The last two would not raise at all: code drift between fit and claim, or wrong training rows, would be scored **silently**. Today the training rows are right (§2) and the fit-relevant code is unchanged, but nothing in the look enforces either.

**No pre-fitted state needs re-fitting.** That holds if fixes R1–R6 are written in a **new module** (for example `sentinel/models/microbe/prefit_look.py`, which the claim imports) and the fit/transform half of `prefit.py` is left byte-identical. The pre-fit may continue under P3-1. The fixes block the FREEZE, not the pre-fit.

### Fixes required before the FREEZE

- **R1 (F1). Coverage check before the claim, by keys rather than counts.**
  - `verify_pinned` derives the required units from the FREEZE itself:
    - P: the members of `model.name` and of `model.comparators`, on the `timeout` and `reserve` routes;
    - G: `geo_look.model_names(model_geo, tier0_choice)`;
    - seeds from `archv2.stochastic`;
    - the 19 development domains.
  - It refuses on any missing unit, on a seed set other than (0, 1, 2) or (0,), and on a unit whose `targets` or `params` differ from the family and route definition.
  - `microbe_freeze_candidate_v2.py` applies the same test and emits no `prefit` block until it passes.
- **R2 (F2). Tie the fit-time code and data to the claim.**
  - The FREEZE names the reviewed, lead-stamped code-pin row.
  - Before the claim, every unit's pin must record, for the fit and transform modules, the same sha256 as the current files: `prefit.py`, `baselines.py`, `features.py`, `v4mr.py`, `niche.py`, `dna.py`, `design.py`, `archv2.py` and `sentinel/data/microbe_geo.py`.
  - The pin's `data_content_sha256` must equal the FREEZE's data pins (`microbe_wq`, and the GEO development tables).
- **R3 (F3). A pre-claim rehearsal.**
  - Load (unpickle) every pinned state and predict its own domain's development rows on the development design.
  - Compare the result with a prediction checksum stored in the manifest at fit time, and with the registered development OOF.
  - Record the library versions (python, numpy, pandas, scipy, scikit-learn, xgboost) in the manifest and refuse the claim on any difference.
  - Record the elapsed time.
- **R4 (F4). Verify training rows before the claim.** Recompute each unit's training ids from the development design, by domain, route and track, and compare them with `train_ids_sha256`.
- **R5 (F6a, F6b). Take the G family off the primary family's path.**
  - `predict_and_seal` loads only the P manifests.
  - The G manifest is loaded only inside `GEO.predict`'s `try`.
  - `G:timeout` is required only when `model_geo` is in the FREEZE.
- **R6 (F6c). Close the pre-fit before the freeze.**
  - Add a lock per part (O_EXCL).
  - At completion, set the states and manifests to 0444 and write a `PREFIT_CLOSED` marker that the FREEZE pins.
  - The driver refuses to run once `FREEZE_microbe.json` exists or a manifest is read-only.
- **R7 (F10). Freeze-writer pins (I-05).**
  - Add the round-3 amendment, its lead rulings, its route file and round-3 deviations 01 to `GOVERNING`.
  - Correct `stamp_rows`: deviations 03 is `1add9b88f0af`, not "MISSING". Add the round-3 amendment row `4df0147dcb8a` and the deviations-01 row `ba92ca8e27d6`.
  - Drop the resolved "2-h" pending item.
  - Pin `scripts/eval/microbe_prefit.py`, `scripts/eval/microbe_code_pin.py` and `prefit_plan.json` in `artifacts`.
- **R8 (F7). Signals (code or runbook).**
  - Before `TL.claim`, install a SIGTERM/SIGHUP handler that raises `SystemExit`, so that the existing `BaseException` handler aborts cleanly.
  - Do not run the look under `timeout`.

**Decision for the lead before the FREEZE (F16).** As planned, the look can support **no** SOTA or architecture label on any NEON target:
- amendment §6 and §7.4 require a win over the frozen strongest simple baseline on the test block;
- 13 of the 16 per-target baselines are absent from the pre-fit plan;
- 6 of those 13 have no pre-fit path at all.

After the look the block is spent, so this must be either stated in the FREEZE or fixed by pre-fitting those baselines first.

The remaining findings (F5, F8, F9 and F11–F15) are recommended, not blocking.

---

## 1. Pre-fit equivalence: **holds**

**Code comparison, line by line.**

*B path.* Compared with `baselines.fit_predict` (`baselines.py:199-304`), `_fit_b`/`_b_features`/`predict_state` (`prefit.py:121-170, 242-256`) use:
- the same `GenusCLR` (rank `v4` for `V4MODELS`);
- the same context fill, taken from the training rows;
- the same descriptors, with the reserve route's `descriptors=False` stored in the state and reused at prediction;
- the same `ok.sum() < 10` rule;
- ridge with a `StandardScaler` and the same 5-fold site-grouped alpha search (`_ridge_fit` is a verbatim copy of `_ridge_grouped`);
- RF from `B._rf`;
- the tuned grids from `B.TUNE_GRIDS`, with a 3-fold site-grouped inner CV, 200/300-member inner models and a full-size refit (a verbatim copy of `_tuned_fit_predict`);
- XGB with `B.DEFAULTS["xgb"]`, `tree_method="hist"` and the same seed.

*VM path.* `_fit_vm`/`_vm_features` (`prefit.py:175-220`) use the same `rank_counts`, `block_fit` and `block_transform` as `v4mr.features`/`fit_predict` (`v4mr.py:167-216, 324-376`).

*Seeds.* `archv2.stochastic` gives the same seed rule as the removed in-claim `_predict` (`B.STOCHASTIC`: 0–2, else 0). `N_JOBS` is 6 in both.

**Selection by identity.**
- `GenusCLR.keep_` stores genus or unit labels.
- VM blocks store `rc.labels[keep]`, in keep order, and look them up with `get_indexer`.
- V4 unit keys are `sha1(window)`. The primer comes from a sequence's first token; .002 tokens precede .001 in every design, and .002 is V4V5 only. So a .002 sequence keeps its window when test or reserve rows are added.
- Every transform is row-wise.
- `other` is a sum of integer counts, so it is exact under any column subset.

So a design that also holds test rows rebuilds the same columns. `test_selection_is_by_identity_so_extra_rows_change_nothing` shows this on synthetic data.

**Real-data evidence (D01, development rows only, no fit).** Each pinned D01 state predicted the 49 development rows of D01, which are its own LODO out-of-fold rows. The result was compared with the registered development-LODO OOF files of the same model and seed. The comparison was re-run at 23:35 EST over every unit then pinned:

| Unit(s) | Result |
|---|---|
| `xgb_v4clr` seeds 0/1/2, `xgb_clr` seeds 0/1/2 | **bitwise equal** |
| `xgb_clr_tuned` seed 0 | **bitwise equal**, so the inner-CV grid choice reproduces too |
| `context_ridge`, `global_mean` | **bitwise equal** |
| `G xgb_v4mr` seeds 0 and 1 (the VM path; 3,000 V4 + 500 genus + 500 family + 226 order columns) | **bitwise equal** |
| `ridge_clr`, `ridge_v4clr` | max \|Δ\| 3.1e-6 and 4.3e-6 |

The ridge gap is the float32 storage of the reference files. The pre-fit ridge path is within 1.3e-7 of float64 arithmetic, the same alpha was chosen (1000) and the result is independent of BLAS threads (1, 4 or 6).

Forests (`rf_clr`, `rf_clr_tuned`, `context_rf`) have no pinned state yet, because they are skipped. They rest on code identity and the synthetic test.

## 2. Training rows: **exactly the stamped rows**

For **all 19 domains**, `microbe_prefit.train_ids(d, g, "lodo")` (`microbe_prefit.py:108-118`):
- equals the frozen split's LODO training fold, both as a set (`microbe_split.json`, `schemes.lodo`) and in order (`splits.lodo`);
- contains no row of domain g and no row dated 2024-01-01 or later;
- hashes to the manifest's `train_ids_sha256` for every unit present.

Example: D01 gives `ba0e02f6…` with `n_train` 1,166 = 1,215 − 49.

**What I confirmed on development data:**
- the .001 development rows are 517 events from 2017-01-03 to 2018-10-30, all V3V4, coded D01–D19 like .002 (1,215 events, 2018-08-14 → 2023-12-20, all V4V5);
- so `>= 2017-01-01` equals the protocol's "2017–18", and the 15 reserve domains (C1) fall inside the 19 pinned domains;
- family G labels come only through `archv2.attach_master` → `microbe_geo.load_dev_targets`, which raises on any holdout or reserve id;
- the P design is `load_design()`, which verifies the frozen development ids;
- every feature selection, context fill and inner CV uses training rows only;
- the pre-fit writes no registry row (`TrainingRun` writes only the training logs), so it cannot create an "M3 test row" that blocks the claim.

## 3. The claim path

**What holds:**
- `verify_pinned` runs before `TL.claim` and refuses on a missing or changed listed state or manifest (`microbe_final.py:242-245`).
- Inside the claim, states are re-hashed by `load_state` before unpickling.
- No fit call is reachable from `microbe_final.py` or `geo_look.py`. The test monkeypatches `fit_state` to raise.
- The guard is unchanged (`a8def2a4…`). The claim is tied to pid/host, rescoring is refused once a scoring row exists, access is closed at sealing, and `BaseException` aborts (`microbe_final.py:251-256`).
- The import closure now contains `prefit.py` and `geo_look.py`. I recomputed `frozen_files()`: 60 files, closure 37. `scripts/eval/microbe_prefit.py` is correctly outside the closure, because the claim does not import it, and it must be pinned instead (R7).
- GEO prediction runs after every P prediction file is written. Any non-integrity exception is recorded as `geo_not_run.json` (`microbe_final.py:94-103`).

**What does not hold:** findings F1–F4, F6 and F7 below.

## 4. Manifest and write-once

**What it records.** Each unit records:
- path and sha256;
- family, route, domain, model and seed;
- targets and params;
- `n_train` and `train_ids_sha256`;
- `code_pin_row`, `pre_review` and the time written.

The top level records the plan sha256, the candidate sha256 and the latest pin.

**Write-once.** States are written once: `save_state` refuses to overwrite, writes a temporary file and replaces it atomically, and the driver skips existing keys and stops on an orphaned file.

**What it lacks:** the track per unit, library versions, a prediction checksum, a lock, a "closed" state, and a refusal of mixed code pins (F2, F3, F6).

---

## Findings

### F1 (High): `verify_pinned` does not check coverage, so a missing unit is found only inside the claim and burns the look

**Where.**
- `prefit.py:321-332` iterates only `man["units"]`.
- `prefit.py:353-357` raises `PrefitError("no pinned state …")` inside `predict_pinned`.
- The P loop calls it inside the claim (`microbe_final.py:85-90`), so the error reaches `TL.abort` (`:254-255`).

**Why the current safeguards are not enough.**
- The only completeness test is a count in the candidate writer: `planned = len(plan units) * 19`, with 19 hard-coded, and `if … n_states < planned` (`microbe_freeze_candidate_v2.py:262, 274`). It merely appends a "pending" string.
- The plan is frozen once from candidate `4ca2795c…` (`microbe_prefit.py:134-148`), but the candidate is "regenerated (never edited)" as pending items close.
- A regenerated candidate whose `comparators`, `pass_refs` or tier-0 choice differ from the plan therefore passes the count test, and the first missing model burns the look.

**Seeds are not checked either.** A stochastic model with only some seeds pinned in every domain would silently be averaged over fewer seeds.

**Current state.** Forests are being skipped (`--skip-models`).

**Fix:** R1.

### F2 (High): nothing ties the code and data that fitted a state to the code and data that will transform the test rows

**How the hashes are checked today.**
- The claim checks `scoring_code_sha256` and the data pins. Both are computed at freeze time over the *current* files.
- The states are pickles of `GenusCLR`, scaler and estimator objects. Their predict-time behaviour comes from the current `features.py`, `prefit.py` and `v4mr.py`.

**The risk.** If any fit or transform module changes after the pre-fit (a review fix, for example), every hash check still passes and the look scores the old states under new transforms, **silently**.

**How mixed pins already arise.**
- The driver checks the latest code pin only at start and overwrites `man["code_pin_row"]` on every call (`microbe_prefit.py:180-186`).
- Three pin rows already exist; resumed calls will now record `6993857a4f0f` beside `22a0c568f5a6`. Here that is harmless, because the fit-relevant hashes are equal, but nothing checks it.

**No supersede mechanism.** Deviations 01 §4 says a defect is re-fitted "under a new code-pin entry and the old manifest is superseded". There is no code for that step: `save_state` refuses to overwrite, and the driver skips keys it already has.

**Fix:** R2. Re-fits go to a new directory per pin.

### F3 (Medium): no pre-claim load or predict, and library versions are recorded nowhere

**Where.** `verify_pinned` deliberately does not unpickle (`prefit.py:322`).

**What can fail only inside the claim:**
- an unpickling error;
- a changed XGBoost or scikit-learn behaviour (at review time: scikit-learn 1.9.1, xgboost 3.2.0, numpy 2.2.6, pandas 2.3.3, scipy 1.17.1);
- running out of disk or memory.

All of these surface only inside the claim.

**Feasibility.** The check run for this review (D01, above) shows that the rehearsal R3 is feasible and cheap.

**Note on the docstring.** `prefit.py:18-19` says the tests check against "the registered development out-of-fold predictions"; they do not (see F11). The rehearsal would make that statement true.

### F4 (Medium): the claim no longer checks training rows, and `train_ids_sha256` is never verified

**Where.**
- `predict_pinned` ignores `f.train` (`prefit.py:341-366`). The claim-side folds (`microbe_final.py:61-71`) still compute and assert training masks, but these are no longer compared with anything.
- The definition of the training rows now lives only in `scripts/eval/microbe_prefit.py:108-118`. That file is outside the scoring-code hash and absent from the candidate's pins; only the code-pin row records it.

**Hash convention.** The hash is order-dependent: it is computed in design order. It does not equal a hash of the split file's sorted list; for D01 the sorted-list hash is `387b7758…`. Document the convention, or store a sorted-set hash as well.

**Fix:** R4. My recomputation shows it passes today.

### F5 (Low, latent): reserve-route training rows follow the P track

**Where.**
- `plan()` gives both P routes `track = m["track"]` (`microbe_prefit.py:88-95`).
- `train_ids` adds the .001 2017–18 rows whenever the track is `lodo_x001` (`:115-116`).

**Why it is wrong in principle.** Protocol §10 C1 fixes the reserve fit as "all .002 development events outside g (no .001 events)", and `microbe_final._folds` agrees (`:64-66`).

**Why it has no effect now.** On the ruled track `lodo` (round-3 ruling M5) the two sets are identical: P:timeout and P:reserve share `ba0e02f6…` for D01.

**Related.** The code pin's `DATA` omits `microbe_wq_v1`, which a `lodo_x001` fit would read.

**Fix.** Make `train_ids` route-aware and assert the rule in the driver.

### F6 (Medium): the G family can still stop the primary family

- **(a) A G manifest change can abort the P family.** `microbe_final.py:85` re-verifies all three manifests, including `G:timeout`, inside the claim and before any P prediction. A change to the G manifest after `verify_pinned` therefore raises in the P path and aborts. Such a change can come from a G pre-fit call still appending units, because the driver rewrites the manifest after every unit.
- **(b) A missing G manifest blocks the primary look.** `PARTS` is hard-coded (`prefit.py:294, 307-313`), so a FREEZE without a G manifest cannot run the primary family at all. Amendment §7.7 foresees exactly that case: GEO moves to Test-B when a family-G comparator is unfinished. This blocks the look; it does not burn it.
- **(c) The pre-fit never closes.** There is no lock and no closed state, and the driver can still run after the freeze.
- **(d) A hard crash during GEO loses the primary family.** An OOM kill or a segfault during GEO prediction leaves an open, unsealed claim, and the P predictions are lost with it. R3 reduces the risk.

**Fixes:** R5 and R6.

### F7 (Medium, pre-existing hardening): signals bypass the `BaseException` abort

**Where.** `microbe_final.py:254`.

**The problem.**
- Python's default SIGTERM and SIGHUP actions terminate the process without running `except BaseException`.
- That leaves `TEST_LOOK.json` claimed by a dead pid: neither sealed nor aborted.
- No recovery path exists, because `claim` refuses an existing claim and `require_open_claim` refuses other pids.

**Why it matters here.** The pre-fit is run under `timeout --signal=TERM`. Running the look the same way to honour the 2-h rule would lose it without any record.

**Fix:** R8.

### F8 (Low, latent): `per_seed` is ignored for ensembles

**Where.** `predict_pinned(..., per_seed=True)` returns a single frame for an `ens_` name (`prefit.py:349-351`), so `mean, frames = …` (`geo_look.py:116`) would raise.

**Why it has no effect now.** No G model is an ensemble: `xgb_v4mr`, `global_mean`, `context_ridge`, `context_rf`, `xgb_clr`, `xgb_clr_tuned`, `rf_clr_tuned`. Even if one were, it would be caught as "GEO not run".

### F9 (Low): the seed-coverage check compares lengths only

**Where.** `prefit.py:363-364`.

**The problem.** Per-domain seed sets that differ but cover equal row counts would align to NaN silently through pandas index alignment.

**Fix.** Folded into R1.

### F10 (Medium): the candidate writer's governance fields are stale

**Where.**
- `GOVERNING` (`microbe_freeze_candidate_v2.py:77-90`) omits `microbe_round3_amendment.md` (also arch-v2 deviations file 04), `microbe_round3_lead_rulings.md`, `microbe_round3_route.md` and `microbe_round3_deviations_01.md`. The last is the file that changes the look procedure. I-05 requires "every stamped deviations file".
- `stamp_rows` (`:285-287`) still says `"deviations_03": "MISSING (lead action)"`, although row `1add9b88f0af` exists. It also lacks the round-3 rows `4df0147dcb8a` and `ba92ca8e27d6`.
- The pending item "look duration against the 2-h job limit … lead ruling needed" (`:237-238`) was resolved by option 2.

**Fix:** R7.

### F11 (Low): a docstring overstates the evidence

**Where.** `prefit.py:18-19` says `tests/test_microbe_prefit.py` checks against the registered development OOF.

**What the test actually does.** It checks against `archv2.fit_predict` on synthetic data (`test_microbe_prefit.py:30-35`). That matches deviations 01 §2, which is accurate.

**Fix.** Fix the docstring, or make it true with R3.

### F12 (Low, procedural): the first states predate the deviations-01 stamp

**What happened.**
- The first states were written at 04:05:50Z (`P|timeout|D01|ridge_v4clr|0`) and 04:05:52Z.
- The lead's stamp row of deviations 01 (`ba92ca8e27d6`) is timestamped 04:06:34Z.

**Why it has no effect.** The stamped sha256 (`96ce586b…`) equals the one in code-pin row `22a0c568f5a6`, so the content in force was the same. P3-1 also allows development fits under a `pre_review` pin.

**Fix.** The driver does not check the stamp. Add a `require_stamp`-style check, as the R3-A entry points have.

### F13 (Low): the 2-h budget is checked only between units

**Where.** `microbe_prefit.py:199`.

**The problem.** One `G xgb_v4mr` unit took about 16 minutes (23:04 → 23:20). A call can therefore run past 1.75 h toward the outer `timeout 6900`, whose SIGTERM fails closed with no state written.

**Fix.** Set `--max-hours` against the longest unit, or check the time before starting a unit that cannot finish.

### F14 (Info)

- `predict_state` takes the CLR pseudocount for VM blocks from `B.DEFAULTS` rather than from the state (`prefit.py:243`). It is equal today; store it in the state.
- `load_manifests` hashes the file bytes and then re-reads the text (`prefit.py:315-317`). Parse the hashed bytes instead.
- `geo_look._dev_mask` (`:96-102`) is now dead code inside the frozen closure.
- State files are left at 0664.
- `plan()`'s docstring promises "cheap models first within each fold", but it keeps the candidate's order.
- Deviations 01 promises three manifests, which exist as `prefit_manifest_{P_timeout,P_reserve,G_timeout}.json`; the text names a single `prefit_manifest.json`.
- "No test row is read" holds in the sense that matters, but not literally.
  - `load_design()` reads all of `samples.parquet` and runs `add_targets` on every row before dropping the holdout rows (`design.py:108-115`). The holdout values therefore pass through memory and are discarded before any use.
  - This is the long-standing behaviour of every development run, and no value reaches a fit.

### F15 (Info): positives worth keeping

**Training-label isolation (unit-tested).** `test_training_rows_only_are_read` sets the non-training labels to 1e6 and the predictions are unchanged.

**Look orchestration (unit-tested).** The pinned-path test monkeypatches `fit_state` to raise, and the ensemble, seed and mean arithmetic equals the stored states.

**Claim duration.** The claim's runtime is now loading plus prediction, minutes rather than the 20–30 h of in-claim fitting. The memory and the 2-h rule are comfortable, which R3 can confirm.

### F16 (Medium, a decision before the FREEZE): the look cannot carry any SOTA or architecture label on NEON

**The rule.** Amendment §6 fixes the "strongest simple baseline" per target at the freeze for "any SOTA or architecture label". §7.4 requires M\*_GEO to beat it on the test block, and the same rule governs M\* for H-M3 labels.

**Why the look cannot score it.** Under option 2 a model that was not pre-fitted can never be scored on this block. The candidate's strongest simple baselines are:

| Family | Target → model |
|---|---|
| P | `log_tn` → `xgb_v4clr_mo`; `log_tp` → `ridge_v4clr`; `log_doc` → `tabpfn_v4clr`; `log_no3` → `tabpfn_clr`; `log_sc` → `xgb_v4clr_3000`; `log_turb` → `wa_pls`; `do` → `xgb_clr_context`; `log_chla` → `xgb_v4clr_context` |
| G | `ph` → `wa_pls`; `log_cl` → `xgb_clr_tuned`; `log_so4` → `ridge_clr`; `log_ca` → `ridge_clr`; `log_dic` → `wa_pls`; `do_sat` → `rf_clr_tuned`; `log_nh4` → `xgb_clr_context`; `log_uv254` → `xgb_v4clr_context` |

- **13 of 16 are not in the pre-fit plan.**
- **6 have no pre-fit path at all**, because `prefit.py` refuses TabPFN, WA-PLS and the multi-output model.

**The consequence.** The look yields H-M3 and H-GEO only. `geo_look.py`'s docstring already says so for GEO.

**What the lead should do.** Either:
- record in the FREEZE that the NEON look carries no SOTA or architecture wording; or
- before the freeze, add pre-fit paths and units for these baselines (scored descriptively beside H-M3/H-GEO).

This is a scope decision, not a code defect, but it cannot be revisited after the block is spent (sota_campaign rule 1).

**Added 2026-12-08, found during the England driver review.** Ruling B4 (arch-v2 lead rulings §2.2: "a stochastic candidate must exceed each comparator in each of seeds 0–2, not only in the seed mean") binds any label.
- The NEON look seals only **seed-mean** predictions for family P: `predict_pinned` returns the mean, and `microbe_final.py:89-90` writes one file per route and model.
- The GEO per-seed files are sealed but never used by `geo_look.score`.
- So even with the baselines above added, a B4-compliant label could not be evaluated after the look.
- If any label is wanted from `M3/test`, the P per-seed predictions must also be written before the seal, and a seed check added to the scorer.

---

## Tests

**In-scope tests.** `test_microbe_prefit.py`, `test_microbe_geo_look.py` and `test_microbe_testlook.py` gave **38 passed** (99.5 s). Settings: `-B`, `-p no:cacheprovider`, `CUDA_VISIBLE_DEVICES=""`.

**Isolation of the run.**
- Every guard test sandboxes `paths.RUNS_ROOT`, `paths.REGISTRY_PATH` and `TL.FREEZE_DIR`. `registry.log_result` reads `paths.REGISTRY_PATH` at call time, so the sandbox holds.
- Before and after the run, the real registry held **0** M3 test rows. No `M3/test` or `M3/test_b` look folder existed, and no `FREEZE_microbe.json`.

**Full M3 suite.** I ran every `tests/test_microbe*.py`, 15 files, including the EA files that appeared during the review: **252 passed, 0 failed, 0 errors**, pytest exit code 0 (about 23:27–23:46 EST).
- Repo `addopts` already include `-q`, so the count comes from the 252 progress marks with no F or E, rather than from a summary line.
- The slowest test was `test_comparator_fold_shards_merge_to_exactly_the_unsharded_table[rf_clr_tuned-G]` at 461 s.
- After the full run the real registry still held 0 M3 test rows. No look folder and no `FREEZE_microbe.json` existed, and the six NEON-path files still hashed as in the table above.

## Limits of this review

- The only real-data units checked were the 24 D01 units present at 23:35 EST:
  - 11 P:timeout units, all compared with the dev OOF;
  - 11 P:reserve units, hash, attribute and training-id checked (no reserve-route OOF exists to compare with);
  - 2 G units, compared with the dev OOF.

  Every one hashes to its manifest entry, its training-id hash matches and its `descriptors` flag matches its route. Forest states did not exist yet.
- Every other domain's equivalence follows from code identity and the identical training-row check of all 19 domains, not from a per-unit comparison. R3 closes that gap mechanically.
- Out of scope: the R3-A code (`sentinel/models/microbe_r3/`), the EA code (`sentinel/models/microbe_ea/`, `testlook_ea.py`), the event-track maps, and the selection rows behind M\* and M\*_GEO.

## Note on concurrent changes

During this review, `scripts/eval/microbe_code_pin.py` was edited and a new code-pin row, `6993857a4f0f`, was registered (23:12 EST). New EA test files also appeared (`tests/test_microbe_ea_{design,models,rdp,scoring,warren}.py`).

The NEON-path files reviewed above did not change between 23:05 and 23:33 EST. A later change to any of them is outside this verdict.
