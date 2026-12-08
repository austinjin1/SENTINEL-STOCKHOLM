# M4 SENTINEL-Toxin — RESULTS.md backlog (ruling A9)

Draft entries for the lead to merge into `RESULTS.md`. **Registry ids only; no new numbers.** Every
value is left to be read from the row ids given, so nothing here can introduce a figure the registry
does not already hold. Row counts and dates are structural facts, not results.

Workstream key is `chemtox` (one legacy row set is under `M4 ChemTox`; see O2).

---

## 1. Architecture round v2 — pool-validation selection (unreported; review W1)

**Experiment:** `chemtox_arch_v2_select`, **1,384 rows**, all seed 0, written 2026-11-14.
**Splits:** `T1/pool_val/{G0,G1,G2,G3}` (259 rows each) and
`T6/pool_val/{S1,S2,S3,G2xTOP}` (87 rows each). Metric `micro_rmse` on every row.

**What the entry must say.**
- These are **pool-validation** numbers. They are never compared with ADORE-CV or T2 numbers.
- **Ruling F1 governs: `T1_test`, `T6a_test` and `T6b_test` are descriptive only.** No §15.1 label
  is available from this round, whatever the numbers show. There are **0** rows under
  `chemtox_arch_v2_test` or `chemtox_arch_v2_look_claim`.
- **The `r3_multitask_stack_gbm` cells on T1 and T6b are inadmissible for selection** (C2; see §2).
- The round is **incomplete**: of the declared 550 configurations, the 346 CPU ones ran and the
  **176 GPU-entry configurations did not**. `ted`, `timehead`, `rx_chemprop`, `mmoe`,
  `rf_published_adore`, `xgboost_published_adore`, `gpboost_published`, `readacross`,
  `r5_trident_released_errors` and all four ensemble entries have **0 rows**. `build_arm` raises
  `ArmNotImplemented` for them, so their code does not exist yet — they are unimplemented, not
  merely unrun.
- Consequence to state plainly: **ruling F2's claim condition (a)** is read against whichever of
  `mmoe` and `gpboost_published` scores lower at pool validation, and **neither exists**, so
  condition (a) cannot be read on any block of this round.

**Governance rows:** `4919db34bd46` (`chemtox/prereg_snapshot`, the pins),
`0b9c47f967e9` (the amendment stamp), and one `chemtox/lead_guard_rulings` row.

**Arms with complete fold sets, for the entry's table** (values from these ids; best configuration
by fold-mean, seed 0): the T1 leader is `r3_multitask_stack_gbm` (**inadmissible**, C2), then
`lightgbm_noemb`, `r1_monotone_gbm`, `rx_lightgbm`, `xgboost_emb`, `rx_catboost`, `r2_aft_gbm`,
`rf_emb`, and the three trivial baselines. On T6 the leader is `r1_monotone_gbm`, then
`rx_lightgbm_dur`, `r3_multitask_stack_gbm`, `xgboost_emb_dur`, `r2_aft_gbm`, `rf_emb_dur`,
`nearest_duration_carry_forward`, `trivial_per_chemical_mean`, `trivial_per_species_mean`,
`trivial_per_species_x_band_mean`, `haber_rule`, `trivial_global_mean`. On `G2xTOP` the same set
less the duration-free entries.

**Structural facts the entry should carry** (not results):
- On T1, `trivial_per_chemical_mean` equals `trivial_global_mean` on every fold **by construction** —
  the folds hold out whole chemical units, so the per-chemical baseline falls to its declared §4.5
  fallback. Observed on rows `b80000cf9e0a`, `b151d872304c`, `a3425b785ba2` and the G3 row.
- The `G2xTOP` combined fold is scored as its own cell and **never enters the T6 mean** (lead ruling
  2026-11-14, made before any number existed).
- Provenance caveat (W4): all 1,384 rows come from untracked code, `package_hash` changed four times
  in the first 31 minutes, and there are **no `TrainingRun` entries** for this round.

## 2. C2 — the arch-v2 auxiliary leak, and the re-run (new; in flight)

**Experiment:** `chemtox_arch_v3_select`, launched 2026-12-07 under ruling D6, **192 cells**
(T1 32×4, T6 16×3, `G2xTOP` 16), one arm, `r3_multitask_stack_gbm`, seed 0.

**What the entry must say.**
- The arch-v2 auxiliary rows carried **each validation fold's held-out chemistry**, because
  `arch_v2.auxiliary_rows` builds its hold-out set from the sealed test blocks only and takes no
  fold argument, and `arch_v2_driver.Context.aux` cached on `(target, track)`. Only
  `r3_multitask_stack_gbm` consumed them.
- **The registry proves it without reading the code:** all 32 cells of each T1 fold carry a
  byte-identical `extra.aux_leak_counters` signature, and likewise on T6. Example ids, one per T1
  fold: `ca2df4b79809` (G0), `d8dd7288cbc0` (G1), `91b752386d76` (G2), `0f7db7a84856` (G3).
- **R2 is unaffected.** Its rows record
  `aux_leak_counters = {"H2": "not used: the guarded reader returns no censor_kind …"}` and
  `parity.n_aux = None`: it received **no censored rows at all**, so the censoring lever was never
  exercised in the v2 round.
- Each re-run row carries `supersedes` pointing at the v2 cell it replaces (first row
  `6f76426a1f2e` supersedes `d8dd7288cbc0`), plus per-fold `aux_leak_counters`.
- A **registered directional prediction** was written before the first cell and is stored in every
  row as `extra.registered_prediction` (GF-4). The entry should report whether it held.
- Nothing pinned was edited: the fix is a new module that calls the pinned guard and subtracts
  further.

## 3. T2 unseen taxa — stalled selection (unreported)

**Experiments:** `chemtox_unseen_taxa_select` (**54 rows**; 32 under workstream `M4 ChemTox`, 22
under `chemtox`), split `unseen_taxa/validation_rotation`; and
`chemtox_unseen_taxa/prereg_snapshot` (**62 rows**).

**What the entry must say.**
- Validation only. **Test blocks unspent:** `registry_rows()` is 0/0/0, there is no claim marker and
  no FREEZE file. 15,726 reserved rows remain untouched.
- The rotation leader is a **channel-matched comparator**, `xgboost_chan` (`db0509c644e9`), ahead of
  every candidate — best candidate `lightgbm_resid_surrogate` (`b7939f670740`), with `chemprop`
  (`2224fa8fd068`), `gpboost` (`cd3eb2c00a66`) and `gpboost_published_chan` (`222598f61e28`) behind
  it. **Claim condition (d2) is failing at selection.**
- The track is **incomplete**: 13 of 27 entries have a complete rotation, and the last row is dated
  2026-11-11, against a standing order to run it to completion and report it. Ruling D4 now directs
  it to finish on CPU, freeze, and take the look.
- Two superseded bars must not be mixed with live rows: the 2026-11-09 old-fold bar is void (A5
  fold change), and its tombstones are `75fcc789e0b8`, `3f77b77ad534`, `bc4d459c113b`,
  `0ba92805a311`, `6d85035a1702`, `98b1daf5332c`.

## 4. Corrections to existing RESULTS.md sentences (review W2)

**a. Line 29, the ADORE CV sentence.** "equal 32-config budgets" is wrong in both directions: the
frozen `rf` entry records `n_configurations: 8` in its config block (row `37bbdb908d34`), and
`adore_chemtox_search` holds 8 rows each for `chemprop`, `tabpfn` and `embeddings`, while
`chemtox_test_plan.md:72` speaks of 32 screened chemprop configurations. The quoted Δ and CI have
**no registry row** — they appear only as prose at `chemtox_test_plan.md:65-67`. Fix: state the true
budgets, and **register the Δ append-only** from the saved out-of-fold artefacts, from a script file
under `scripts/adhoc/` with its sha256 in the row notes (W3).

**b. Line 29, "train–test chemical overlap 0".** True for CAS and full InChIKey; **not** true for
structure skeletons or salt/stereo-stripped parents. The qualifier and a clean-subset sensitivity
line are needed. `data.py:321 assert_no_chemical_leakage` is CAS-only and should be extended to
`parent_key`. The ADORE look is spent, so this is a reporting and future-use fix, not a re-score.

**c. Line 119, `crust_novel`.** "0 of the 9 crustacean species occur in their training data" is true
of the **comparators only**: `lightgbm_aug` trained on ECOTOX crustacean rows covering 6 of the 9
species. The direction is conservative — its `crust_novel_strict` row is `ea5ba447edde`.

**d. ADORE curation replicated as mortality-only** (`prospective.py:84`, `unseen_taxa.py:83`):
correct for fish, wrong for the crustacean and algae tracks. Record as a dated deviation for the two
spent tracks. `unseen_taxa.py` is pinned and not edited (L5).

**e. The ECOTOX `ion1` molar-mass defect** (W6) touches rows inside the frozen prospective set and
the T2 blocks. Ruling D5 fixes it in a new `ecotox_aquatic_v2.parquet`; the pinned v1 stays intact
and a counted sensitivity report accompanies the entry.

## 5. Already-reported looks — no change needed

For completeness, so the lead can see the backlog is only the three items above: the ADORE test look
(`adore_chemtox_test`, `adore_published_baseline`, `adore_trivial_baselines`) and the prospective
look (`chemtox_prospective_test`, `chemtox_prospective_test_posthoc`) are both already in
`RESULTS.md` at lines 29–30 and 119, and the post-results review's correction to the `crust_novel`
label is carried there. Both looks are **spent**; both closed **competitive, no label**. M4 has never
earned a §15.1 label.
