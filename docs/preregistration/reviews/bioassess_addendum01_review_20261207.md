# Independent review: M5 SENTINEL-Biota round-3 code-pin entries addendum_01 and addendum_02

**Date:** 2026-12-07, about 23:00–23:55 EST (2026-12-08 04:00–04:55Z).

**Reviewer:** an independent Claude agent commissioned by the lead under ruling P3-1 (rulings part 3).
- The review was read-only. No file was edited except this one, no registry row was written and nothing was fitted.
- Two BioSet-MA networks were *constructed* on CPU to count their parameters. Default sklearn and LightGBM estimators
  were instantiated to read their defaults. Nothing was trained.

**Entries under review:**
- `docs/preregistration/bioassess_round3_addendum_01.md`: sha256 `6575ac924ce48fa9fe254561a44029489e1de1b1214612b90f55ae96b3c21d5d`, registry row `2e4243ce5ea0` (2026-12-08T04:03:47Z), 62 files.
- Scope extension from the lead, reviewed in part B: `docs/preregistration/bioassess_round3_addendum_02.md`, sha256 `ebb2d7875300fd817e7f6904765e6684f2b79dab1b53b69f13398a0329a128d1`, row `d572315b493e` (04:23:25Z), 73 files.

**Integrity:**
- Every pinned file of both entries was re-hashed during the review. All 62 and all 73 match.
- Each row's `extra.files` equals its entry's table, and each entry file's sha256 equals its row's `extra.codepin_sha256`.
- addendum_02 is additive: the 62 addendum_01 files keep their hashes, and 11 files are added.
- P3-1 step 1 holds: addendum_01 was registered at 04:03:47Z, and the three UK workers started at 04:04Z (23:04 EST).
- No development registry row exists yet under either entry, because the `table` stage has not logged. The only
  registry rows that cite either entry are the two code-pin rows. "Pre-review rows affected" below is therefore
  "none" throughout; unregistered artifacts are named where they are affected.

**Data limits observed:**
- No French file was opened, no French label was read and the lock was not touched.
- On the UK design I read three kinds of file:
  - sample metadata of `design.pkl` (`source`, `region`, `has_inv`). The pickle was loaded, but no label column was accessed;
  - stored predictions in `pred/`, `pred_r3/` and the MEMLM probe directories (prediction files only, never the
    `y_te` arrays);
  - unit JSON records (counts).
- The MEMLM archive (Zenodo 13138593) was read as data with `python -I`. None of its code was executed.
- The installed `tabpfn` 10.2.0 source in `tabpfn_r3` was read, not run.

## Verdict: **PASS WITH FIXES** (both entries)

**What is correct:**
- **Guards.** The round-3 guard, the code-pin guard and the pre-review row fields are right.
- **Configurations.**
  - The cap is 9, and #5 `pfn_hybrid` and #4 `ma_full_coh` are unreachable.
  - #4′, #9 and #10 match the specification. #4′'s parameter count reproduces at 0.948 of #2 (0.905 excluding embeddings).
  - The Holm family is m = 72.
- **B1.** It holds for `ens_zs` and `fzr_*`: no TabPFN member, and never a TabPFN swap partner.
- **`lgbm_full_tuned`.** It follows amendment §3.3: the 24 settings are byte-identical to the K-GBM check's, with
  seed 20261207, a grouped inner 3-fold CV and early stopping on L2. The refit uses max(50, round(1.1 × mean best
  iteration)) trees (D1).
- **Rows and parity.** No row cap remains except TabPFN's context. The RF draws a per-tree `max_samples` of
  min(n, 60,000). The parity check stops the worker loop on any mismatch.
- **Decision core.**
  - The sign rule is right: a cell with Δ ≤ 0 gets p = 1, can never be Holm-rejected and can never get a positive
    label.
  - Holm matches statsmodels, and M(72) = 4.233.
  - The W8 property test passes.
- **Leakage.** None in anything that runs. The folds G1–G8 match protocol §4 exactly.
- **Reproduction.** The round-3 refits equal the stored November predictions for 8 of the 9 models compared so far.
  `knn_mat` (F12) is the exception.
- **Tests.**
  - The four pinned files: 107 / 107 pass.
  - The full `tests/test_bioassess*` glob: 195 / 195 at run time. The in-progress `test_bioassess_r3_next.py`, now
    pinned by addendum_02, passes 5 / 5.

**What is wrong:**
- **F1 (High).** `lgbm_full_tuned_2a`, the mandatory FIC.3 comparator, lacks the pool-prevalence input that the
  stamped amendment and route file give it. The omission is not disclosed.
- **F2 (High).** The kept MEMLM reimplementation is not at the published (authors') settings. The r ≥ 0.95 probe is
  met, but it cannot show that the reimplementation is an equally strong comparator.
- **F3 (Medium).** The pinned "static import closure" drops every relative import: 8 files are missing. The
  freeze-time scoring-code hash would have the same gap, which M5-X had fixed.
- **F4 (Medium).** The decision core applies the matched controls to C-ens only. Amendment §3.6 lists them among the
  comparators every C-single cell must beat.
- **Part B.** addendum_02 adds one Medium finding (B1, the MEMLM / MEMLMc input-form record) and three Low ones
  before its VRAM test and French units.

**Fixes required, and when:**
- **Before the lead stamps addendum_01, or the fix entry that succeeds it:**
  - F1: code fix in a new entry, or an explicit lead ruling with disclosure;
  - dated comparator-table lines that supersede item (3) (F1) and item (6) (F2) of the 2026-12-08T03:57Z line;
  - the lead's ruling on F2's comparator of record.
  - F3 is recommended in the same fix entry.
- **Before any `lgbm_full_tuned_2a__*` prediction is scored, registered or used** (UK `table`, the F-Z kill rule, G5): F1.
- **Before any MEMLM or MEMLMc development fit:** F2's code fix and B1.
- **Before the TabPFN-2.5 / 3.5 VRAM test runs:** the lead's decision on B2 and B3. The rule is fixed by addendum_02
  and cannot change after the test.
- **Before the look-orchestration entry:** F4 and F5.
- **Before the FREEZE:** F3, because of the scoring-code hash.
- **Before French TabPFN-2.5 / 3.5 units:** B4.

Everything else is Low or Info.

## A. Findings: addendum_01

| ID | Severity | Where | Finding | Pre-review rows affected |
|---|---|---|---|---|
| F1 | **High** | `fdev.py:370–375` (`ML_SPECS["lgbm_full_tuned_2a__*"]`); `fdev.py:242–338` (`FFeaturizer` has no pool-prevalence block); comparator-table line 2026-12-08T03:57Z item (3); addendum_01 §3 D3 | The `_2a` input set omits the pool-prevalence columns. Amendment §3.3 (L199–202) and route §2.1 (L53) require them. Undisclosed | None registered. The `pred_r3/lgbm_full_tuned_2a__{coords,nocoords}` units that worker w1 is about to produce must not be used or registered as `_2a` |
| F2 | **High** | `fdev.py:396` (`MEMLM_PARAMS`), `fdev.py:451–459` (members) against the archive's `three_models`; comparator-table line 2026-12-08T03:57Z item (6) | The reimplementation differs from the authors' code in five member hyperparameters and runs 3.3–3.9× cheaper. r ≥ 0.95 cannot bound the skill gap at the claim's resolution. This conflicts with amendment §3.1 ("at published settings") and D-4 | No development row. The 18 `bioassess_f/memlm_probe` rows (01:59Z) stay valid as measurements; the conclusion of item (6) needs a superseding line |
| F3 | Medium | `ftestlook.py:169–181` (`_imports_of` keeps only `node.level == 0`); used by `bioassess_r3_register_codepin.py:60–62` and by `scoring_code_sha256` | Relative imports are dropped, so D11 is untrue as written. The closure misses 8 files, and the freeze hash would too. M5-X's `xtestlook.py:117–136` resolves them | None |
| F4 | Medium | `bioassess_f_final.py:24–26, 136, 159–163`; `tests/test_bioassess_f_final.py:126–127` | `fxr_*` / `fzr_*` are applied as comparators of C-ens cells only. A C-single cell significantly below `fxr_noset` is labelled "First-in-class", and a test asserts this | None (`main()` refuses) |
| F5 | Low | `bioassess_f_final.py:187–197, 200–209` | m = the number of confirmatory cells passed in, not the G4-fixed family. `target_level` passes vacuously when the other metric's row is missing | None |
| F6 | Low | `fdev.py:598–608`; `bioassess_f_ukdev.py:149–156` | The parity check compares the row count only, against a rule that reuses `fit_predict`'s own constants. Blocks and label id are logged, never compared, and nothing is compared "against the candidate" | None |
| F7 | Low | `fdev.py:580, 582–583` | The TabPFN exclusion works by name prefix. The member check misses `b2_tabpfn_zs` (the swap pool does exclude it) | None |
| F8 | Low | `fdev.py:564–594`; addendum_01 D5 | Barring every TabPFN model as swap partner goes beyond B1's "otherwise unchanged" and can only weaken `fxr_swap`. It is implemented as the lead's brief asks; the stamp should rule it explicitly | None |
| F9 | Info | `bioset_ma.py:576–620` | #4′ is within ±15 % for the whole model (0.948 / 0.905). The shared set encoder keeps only 0.797 of its non-embedding parameters | None |
| F10 | Low | `bioset_ma.py:82–84, 86–96` | #9's targets are the six listed columns. If G4 replaces an F-A primary target, #9 has no head for it | None |
| F11 | Low | `bioassess_f_final.py:117, 142, 167–175, 182–183` | The switch identity is unchecked, there is no SOTA wording for a route voided under B4, and the W8 runtime check is an `assert` | None |
| F12 | Info | `pred_r3/knn_mat` against `pred/knn_mat` | 22 of 28,728 cells differ (0.08 %, max 0.105). The cause is thread-dependent tie-breaking (5 threads in November, 6 now). The other 8 models compared are exact (≤ 6.2e-15) | Unregistered `knn_mat` units: report the difference, as the entry promises |
| F13 | Info | operational (see A.7) | The pinned comparator table stops the workers on any append. The launcher `slot3_chain.sh` is unpinned. The tuned GBM is slow | None |

### A.1 F1: `lgbm_full_tuned_2a` lacks the pool-prevalence input

**What the stamped text says:**
- **Amendment §3.3.** `_2a` is "`lgbm_full_tuned` with the input set **fixed** to the two-assemblage block:
  invertebrate and diatom Hellinger features (…), plus the context and **pool-prevalence columns the candidate
  receives**. It is not chosen per target". Its F-Z version is the UK-trained one.
- **Route §2.1.** "`lgbm_full_tuned_2a` receives both Hellinger blocks, the context and pool prevalence, on every
  training row."
- **Amendment §5.** #7 receives pool prevalence from the UK pool.
- **Protocol §8, parity table (L540).** It already defines the comparator form: "one extra column per feature taxon
  (the same grid, radius, leave-one-out and missing rule)", built by the same code.

**What the code does:**
- `ML_SPECS["lgbm_full_tuned_2a__coords"|"__nocoords"]` contains both modalities, the count descriptors (the
  default), the source and protocol tokens, and the context.
- `FFeaturizer` cannot produce pool prevalence at all. No prevalence feature exists anywhere in `fdev.py` or
  `xdev.py`; `TaxonBlocks.prevalence` is only the ≥ 10-sample taxon filter.
- The comparator-table line item (3) lists the inputs without pool prevalence. D3 discloses only the extra
  descriptors and one-hots.

**Why it matters.** FIC.3 makes `_2a` "the tuned GBM given the same inputs and the same new signal", and B7 makes it
mandatory in every cell. Without one of the candidate's inputs, the row-1 bar is lower than stamped. This is the
direction that favours BioSet-MA.

**Fix.**
- Add the pool-prevalence block to `_2a` in a new code-pin entry. It covers both assemblages, is fit on the fold's
  training pool only, and is leave-one-out like the candidate's (`bioset_ma.PoolPrevalence`).
- Supersede item (3) with a dated line.
- If the lead prefers not to, an explicit ruling with the deviation disclosed is the alternative.
- The same entry should record the lead's ruling on whether the F-Z `_2a` also gets the PCA-20 region-descriptor
  columns that route §2.2 says the GBM "is also given". No `_2a` specification provides them. On the UK design the
  2026-11-10T23:51Z line keeps region controls off, so this one is a ruling, not a defect.

**State.** Worker w1 is fitting `b2_lgbm_zs`, with the two `_2a` models queued next. Their units will be produced
under the deficient specification: relabel them (for example as a no-prevalence variant) or supersede them, and never
register them as `_2a`.

### A.2 F2 and check 6: the MEMLM reimplementation and the fidelity probe

**The probe is mechanically sound:**
- `three_models` is copied verbatim from the archive (`run.ipynb` code cell 0) with two documented edits. Neither
  edit changes the model: the seeding becomes explicit, and the thread count is capped.
- `mulit_model_stack2` / `to_stack_2` are re-executed faithfully: a seeded permutation, KFold(5) without shuffle and
  a `LinearRegression` on the stacked out-of-fold predictions.
- The fold was chosen by pseudo-test size, not by outcome. No label enters a metric.
- The r values recompute exactly from the stored predictions: 0.9559–0.9737.
- The script that produced the 18 rows (sha256 `a5b39fe9…`, recorded in the training log) is the version addendum_02
  now pins.
- The rows were registered at 01:59Z, under B2's explicit allowance, before P3-1 existed. So the missing
  `pre_review` flag is not a breach.

**But the reimplementation is not the published method.** The authors' code sets only the tree count and, for
LightGBM, `num_leaves=31, learning_rate=0.05`; everything else is the library default. I read the defaults from
sklearn 1.9.1 and LightGBM 4.7.0 by instantiation:

| Member | Authors' code (archive) | `fdev.memlm_fit_predict` |
|---|---|---|
| Random forest | 1,000 trees; `max_features` 1.0; `min_samples_leaf` 1 | 1,000 trees; `max_features` 0.3; `min_samples_leaf` 3 |
| Extra trees | 1,000 trees; `max_features` 1.0; `min_samples_leaf` 1 | 1,000 trees; `max_features` 0.3; `min_samples_leaf` 3 |
| LightGBM | 1,000 trees; lr 0.05; 31 leaves; no row or column subsampling | 1,000 trees; lr 0.03; 31 leaves; `colsample_bytree` 0.3; `subsample` 0.8 |
| Stacker | `LinearRegression` on 5-fold out-of-fold predictions | the same |

- **Where the settings came from.** The comparator-table line of 2026-11-12T06:05Z took the paper's tree count and
  "other hyperparameters as the §1 shared rules", because the code had not been opened.
- **Cost.** The reimplementation is 3.3–3.9× cheaper: 188–647 s against 738–2,124 s per target on the probe fold
  (probe rows).
- **Conflict.** This contradicts amendment §3.1 (MEMLM "at published settings") and D-4: "A comparator we cheapened
  to fit our budget is not the published method, and a win against it would be a win against something nobody
  published".

**Why r ≥ 0.95 does not settle it.** The following were computed from the stored predictions, with no label used:
- Pearson r is blind to scale and offset. The RMS disagreement between the implementations is 0.230–0.294 of the
  authors' prediction SD.
  - Lin's CCC is 0.955–0.974.
  - The prediction-SD ratio is 0.956–0.996.
  - Our extra-trees member's SD is only 0.78–0.94 of theirs.
- **Size of the disagreement.** Take a model that explains about 30 % of the label variance. A disagreement of that
  size is then about 2 % of the label variance, which is the committed effect (Δ = 0.02). R² differences of that
  order, in either direction, are compatible with r ≥ 0.95.
- **No noise ceiling.** The authors' code was not run against itself at another seed, so 0.956 cannot be read as
  "equal up to seed noise". The table above shows the difference is systematic.
- **One fold, one seed, no labels.** By design the probe cannot say which implementation is stronger.

**Fix, most conservative option first:**
1. Append a dated comparator-table line that supersedes item (6). Record the setting differences and the cost gap.
2. The lead rules the comparator of record:
   - **(a), conservative:** the authors' code at its settings. The B8 cost ruling then uses the authors' measured cost.
   - **(b):** set the reimplementation's members to the authors' values, re-run the probe with a seed-noise ceiling,
     and compare the development skill of both implementations on UK folds (comparator-only numbers, which P3-1 and
     P3-3 allow). Keep the stronger by its own score, which is the D-4 principle.
3. Correct the input-form record at the same time (B1 below). The archive feeds proportions or Hellinger values, not
   raw counts.

### A.3 F3: the pinned closure drops relative imports

**The cause.** `ftestlook._imports_of` keeps `ImportFrom` nodes only when `node.level == 0`. M5-X's
`xtestlook._imports_of` resolves relative imports explicitly. Its comment at `xtestlook.py:54–56` reads "Covers
e.g. events.py -> hazards.py / ew_scoring.py -> early_warning.py … (M7-review lesson 1)". The M5-F copy has
regressed.

**Effect 1: D11 is not true as written.** The closure of the pinned entry points also contains 8 unpinned files:
- `sentinel/eval/ew_scoring.py`, `hazards.py` and `early_warning.py`: relative imports in the pinned
  `events.py:37–38`;
- `sentinel/models/chemtox/evaluate.py` and `features.py`: `chemtox/__init__.py:23`, which runs whenever
  `tabpfn_model` is imported;
- `sentinel/data/__init__.py`, `sentinel/data/sources/__init__.py` and `sentinel/data/sources/hydrolakes.py`:
  `orbit/split.py:144`.

`assert_codepin` would not notice a change to any of them. All eight are mode 0444 today under the shared-code
freeze, so the practical risk under this entry is small.

**Effect 2: the freeze hash.** At the FREEZE, `ftestlook.scoring_code_sha256()` uses the same closure. The M5-F
scoring-code hash would therefore omit `ew_scoring.py`, `hazards.py` and `early_warning.py`, which the event scorer
runs.

**Fix.**
- Port the relative-import resolution of `xtestlook` into `ftestlook._imports_of`, in a new entry.
- Re-run the registrar; it adds the 8 files.
- Add a test that the relative imports of `events.py` are in the closure.

addendum_02's registrar reuses the same closure function, so it has the same gap.

### A.4 F4 and F5, and check 4: the decision core (`scripts/eval/bioassess_f_final.py`)

**Correct:**
- **Sign rule.** `one_sided_p` returns 1 unless Δ > 0 (and also for a non-finite Δ or p). The Holm-rejection flag
  itself requires Δ > 0 (L142).
- **A cell with Δ ≤ 0** therefore always has an adjusted p of 1. It is never rejected and never receives "First-in-class",
  "First-in-class as ensemble" or "Above, not robust".
- **Holm and M(m).** `holm` is the step-down procedure. It equals statsmodels in the test, and M(72) = 4.233.
- **Rows 1–5.**
  - "Below" is checked first, against the per-target comparator and every listed comparator (rulings §2.2).
  - Row 1 needs, in addition:
    - per-seed Δ > 0 for seeds 0, 1 and 2;
    - at least 6 region units with a region CI lower bound above 0;
    - every listed comparator beaten;
    - for C-ens, both controls beaten;
    - for F-Z, the candidate's own CI above 0.
- **Signature sentence.** The joint-signature sentence needs `switch_ci_low > 0`, that is the BioSet-MA model (or
  the C-ens member) minus #1 / #10 with a paired CI lower bound above 0.
- **W8 property test.** `test_a_cell_with_nonpositive_delta_is_never_rejected_nor_labelled_above` (300 random
  families) passes.

**F4: matched controls for C-single.**
- **The stamped text.**
  - Amendment §3.4 says `fxr_noset` / `fxr_swap` "are listed comparators and also the X8 controls".
  - Amendment §3.6 puts the matched baseline-only ensembles (`fxr_noset`, `fxr_swap` and the stamped baseline
    ensembles) among the comparators that "every C-single cell must beat". C-ens must beat them "and both matched
    controls".
- **The code.** It merges `controls` into the comparator set only for `candidate == "ens"` (L136, and the docstring
  at L24–26). The test at `tests/test_bioassess_f_final.py:126–127` asserts that a C-single cell whose CI against
  `fxr_noset` is (−0.5, −0.1) is labelled "First-in-class". By §3.6 the right label is "Below".
- **Fix.** Treat `controls` as listed comparators for both candidate types, in "Below" and in row 1, and keep the
  both-controls requirement for C-ens. Change the test. The alternative is an explicit lead ruling, which would be a
  change to §3.6.

**F5:**
- **Family size.** `label_all` takes m = the number of confirmatory cells it is given (L189–190).
  - Rulings §2.2 fix the family from the G4 masks.
  - A confirmatory cell that the orchestration drops, rather than passing it as "Not estimable" (which is handled
    conservatively, with p = 1), would silently shrink m.
  - **Fix.** Pass the G4 family list (minus only the cells removed by G6 or the F-Z kill rule, each with its
    registry row) and assert it. Record the realised family in the freeze record; `ftestlook` checks only
    `holm_family == 72`.
- **`target_level`.** It returns true when the other metric's row is absent (`all([])`). Assert that both metrics are
  present.

**F11:**
- `switch_ci_low` is a bare number. Add a `switch_name` and assert that it equals
  `ftrack.SWITCHES["signature"][track]`.
- If B4's human pass voids a cell's route, the cell must get SOTA wording. Add a per-cell route field before the look.
- The runtime W8 check is an `assert` and disappears under `python -O`. The rule is already enforced at L142; use
  `raise` anyway.

### A.5 Checks 1–3 and 5: configurations, B1, parity and leakage

**Check 1: configurations.**
- **Cap.** `CONFIG_CAP = 9` and `CONFIGS` = #1, #2, #3, #4′, #6, #7, #8, #9, #10. `DROPPED_CONFIGS` holds
  `ma_full_coh` and `pfn_hybrid`, and neither is in `CONFIGS` or `RECIPES`. No runner imports `pfn_hybrid.py`; it is
  pinned only as its state.
- **#4′** has `attention=False`:
  - each SAB becomes a pre-LN residual per-token MLP (GELU, hidden width 4d);
  - PMA(1) becomes the masked unweighted mean ⊕ the abundance-weighted mean;
  - there is no `MultiheadAttention` in the encoder (tested);
  - the fusion SAB over the modality slots is unchanged, as specified.
- **#4′ parameters.** Rebuilt on CPU with the test vocabulary: 0.948 of #2 in total and 0.905 excluding the
  embedding tables. With a larger vocabulary (6,000 names; 1,500 per lineage level) the total ratio is 0.978 and the non-embedding
  ratio stays 0.905.
  This is F9: the encoder alone keeps 0.797, the PMA's roughly 37k parameters having been removed. It is within the
  stamped rule, but it biases K-ATT against firing. Record the encoder-level ratio next to K-ATT.
- **#9** keeps the six F-A primary ±30-day columns. `fit_ma_chunk` refuses any other column list
  (`bioset_ma.py:944–945`), and early stopping uses the primary columns, as #2 does. F10 applies if G4 replaces a
  target.
- **#10** is #7 with `modalities=("invertebrate",)` only. It is tested equal to #7 otherwise, and diatom-only rows
  drop out through `usable_ids`, as for #1.
- **Holm family.** `HOLM_FAMILY = 72`, and `ftestlook` takes it.

**Check 2: B1.**
- **#8.** `MEMBERS_B2 = ("b2_rf_zs", "b2_lgbm_zs")`, and `ENS_ZS` = `ma_zs` + these two.
- **`b2_lgbm_zs`** is `lgbm_tuned` on the retired member's literal §7 inputs (the TabPFN-only caps removed).
- **Controls.** `fzr_noset` / `fzr_swap` are built from `MEMBERS_B2` (`bioassess_f_ukdev.py:336–342`). The swap pool
  excludes `tabpfn*` and `b2_tabpfn*`. The new `tabpfn25__*` / `tabpfn35__*` names are excluded by the prefix, and
  this is tested.
- **Not coded yet.** `ens_f` and `fxr_*` (the French design) are listed as not pinned. They must be checked for B1 in
  the French entry. F7 and F8 are robustness notes.

**Check 3: parity (A4).**
- **`lgbm_full_tuned` follows amendment §3.3:**
  - the 24 settings come from `lgbm_settings()`, identical to `bioassess_r3_parity_kgbm.settings()` (test and code);
  - the seed is 20261207;
  - the inner CV is `GroupKFold(3)` on `region` (D2). `region` is present for every UK row: 28 regions for `uk`
    and 23 for `ukd`;
  - early stopping waits 100 rounds, up to 5,000 trees, with `metric="l2"` for both objectives;
  - selection is by mean inner L2;
  - the refit uses max(50, round(1.1 × mean best iteration)) trees (D1; the floor only adds trees).
- **`_2a`.** The input set is fixed (not chosen per target), and the model trains on every labelled row, the rows of
  #7 (D4). It is missing pool prevalence (F1).
- **Row caps.**
  - The only `stratified_subsample` left in `fit_predict` is TabPFN's (static test).
  - The RF uses `max_samples = 60000` only when n > 60,000, as a per-tree bootstrap (`fdev.py:552–561`). It equals
    the yaml RF exactly below that (test).
- **Stop on mismatch.** Any parity mismatch raises (`bioassess_f_ukdev.py:153–155`), and the loop stops on any exit
  code other than 0 or 3 (`bioassess_r3_ukdev_loop.sh:33–34`). F6 limits what the check can see.
- **Other asymmetries:**
  - On the UK design no comparator gets region descriptors (by the stamped 2026-11-10T23:51Z line), while #7 has its
    region token. This is stamped, and only noted: it eases the F-Z kill rule slightly.
  - The `fzr_swap` partner is chosen on the same pseudo-test rows it is scored on. That favours the control, which
    is the conservative direction.

**Check 5: leakage.**
- **UK runners.** They read only `design.pkl`. That file was built by `UKDev.build`, which asserts allowed UK rows
  only, and it is pinned by hash; its sources are `uk` / `ukd` only (checked). Every fit passes
  `UKDev.assert_fit_ids` and then `ftrack.assert_fit_ids`.
- **French pools.** The F-A / F-T pools (`ftrack.training_ids`) exclude every row with a lock role (test, buffer or
  future) and every row within 1 km of a scored station.
- **Pool prevalence.** BioSet-MA's pool prevalence is fit only on the guarded pool passed to `MAFeaturizer.fit`
  (`bioset_ma.py:337–357`). Round 3 does not touch it.
- **B2 is respected.** `ma` and `--candidates` refuse, and the stored November #7 / #8 predictions remain unscored.
- **UK region context.** The mirror-rule rows (`fdev.py:99–104`) are the held-out area's invertebrate rows of the
  pseudo-test period, inputs only.
- **Test-design region context.** For F-Z it is not coded yet (look orchestration and French runner). It must be
  reviewed with that entry: unlabelled test-region inputs only, the same for every model.
- **Folds.** G1–G8 in `ftrack.py:34–43` equal protocol §4 (L284–291) exactly, and `validate_folds` covers all 96
  departments once.

### A.6 The disclosures D1–D11

| # | Assessment |
|---|---|
| D1 | Accepted. The floor of 50 is the K-GBM check's, and it can only add trees |
| D2 | Accepted. `region` is the EA area, the fold unit of the UK design, and it is populated for every row |
| D3 | Accepted for the descriptors and one-hots, which can only strengthen the comparator. **Incomplete:** the missing pool-prevalence block is not disclosed (F1) |
| D4 | Accepted. It follows the stamped design rule (comparator table 2026-11-10T23:51Z, items (2) and (4)) |
| D5 | Implemented and tested. It is stricter than B1's literal text and can only weaken `fxr_swap`; it needs an explicit lead ruling (F8) |
| D6 | Accepted. The model is DeepSets, with no attention in the encoder (tested) |
| D7 | Accepted. The ratios are 0.948 / 0.905 (F9 note) |
| D8 | Accepted. Note: the lead's stamp row must carry `extra.addendum` and `extra.files`, or `assert_codepin` raises ("lists no files") |
| D9 | Accepted. The refusal is the first statement, though `torch` and `bioset_ma` are imported just before it (harmless) |
| D10 | Accepted. It is tested |
| D11 | **Not accurate:** relative imports are missing from the closure (F3) |

### A.7 F12, F13 and check 7: operational notes and tests

**F12: `knn_mat` reproduction.** 22 of 28,728 cells differ from November, at most by 0.105.
- November ran with 5 threads and round 3 runs with 6. Equidistant neighbours (identical Hellinger vectors) are
  broken differently.
- This is not a round-3 code change.
- Report it, as §2 of the entry promises. If exact reproducibility matters, fix `algorithm="brute"` with a fixed
  `n_jobs`, or add a deterministic tie-break.
- `pool_mean`, `month_clim`, `nearest_station`, `idx_ols`, `idx_ols_geo` and `wapls2` reproduce exactly, as do
  `idx_rf` and `idx_rf_geo` up to 6.2e-15 (`idx_rf_geo` on the 7 of 19 areas done at review time).

**F13: operational notes.**
- **The comparator table is pinned.** `bioassess_f_comparators.md` is writable and append-only, and both entries pin
  it. The next append stops every worker at its next pass. That includes the supersession lines F1 and F2 need, and
  the B8 ruling. It is fail-safe, but plan the re-pin.
- **Tuned GBM is slow.** No tuned-GBM unit had finished after about 25 minutes (w1, w2). A unit longer than the
  115-minute kill ends its worker with exit 124. That is reported and not silent, but it needs watching: 24 × 3 inner
  fits per target over 19 areas is a large campaign under G10.
- **`slot3_chain.sh`** (`$RUNS/bioassess/round3/ukdev_r3/`, 23:24) launches pinned entry points with the right
  code-pin hashes and 115-minute timeouts, but it is unpinned, whereas the addendum_01 loop is pinned. Pin launchers
  in the next entry.
- **The `design` stage has no round-3 guard.** Re-running it would rewrite the pinned `design.pkl` and `folds.json`.
  The hash check makes this fail-safe.
- **Log noise.** LightGBM 4.7.0 prints an `eval_set` deprecation warning for every fit, and it floods the worker logs.

**Check 7: tests** (`sentinel2`, `CUDA_VISIBLE_DEVICES=""`, `-p no:cacheprovider`):
- The four pinned files: **107 collected, 107 passed**, exit 0. The 72 warnings are the LightGBM deprecation notice.
- The full `tests/test_bioassess*` glob: **195 passed**, exit 0.
- `tests/test_bioassess_r3_next.py` gained a fifth test while the review ran. The file is now pinned by addendum_02.
  Re-run alone, it gives **5 passed**.

## B. Scope extension: addendum_02 (TabPFN-2.5 / 3.5 plumbing and the MEMLMc cost probe)

**Verdict: PASS WITH FIXES.**
- F1–F4 carry over unchanged, because addendum_02 pins the same `fdev.py`, `bioassess_f_final.py` and closure code.
- Nothing has run under addendum_02 yet:
  - no TabPFN weights exist (`$DATA/models/tabpfn_nc` is absent);
  - no VRAM record exists (`$RUNS/bioassess/round3/tabpfn_next` is absent);
  - the MEMLMc probe is queued behind w3 in `slot3_chain.sh`, and its log is empty;
  - the only registry row is the code-pin row.

### B.1 TabPFN-2.5 / 3.5 comparator worker: verified

**Unit inputs.**
- `fnext.unit_inputs` (`fnext.py:61–94`) repeats the TabPFN branch of `fdev.fit_predict`:
  - the same `ML_SPECS["tabpfn__<variant>"]` featurizer, fitted on all labelled invertebrate training rows;
  - the same `_strata` (source × region);
  - the same seeded `stratified_subsample`;
  - float32 inputs.
- Only `cap` replaces 6,000. The test asserts array equality at 6,000 for all three variants, and it passes.

**Isolation.**
- The worker imports nothing from `sentinel` (static test).
- It runs as `tabpfn_r3/bin/python -I -B` (driver L74–80), so the `PYTHONPATH` set for the lock helper is ignored.
- `tabpfn_r3` contains no `sentinel` package (checked against `freeze.txt` and site-packages).

**Offline.**
- The worker sets `HF_HUB_OFFLINE=1` (worker L38).
- It refuses a missing weight file before it builds the model (L53–58).
- In `tabpfn` 10.2.0, the licence check (`ensure_license_accepted`) and every download call are reached only from
  `download_model`, when the file is absent (`model_loading.py:548–569, 740–748`).
- The package contains no telemetry code, so `TABPFN_DISABLE_TELEMETRY` is harmless.

**No score.** The worker only calls `fit` and `predict`. Unit files hold `Xtr`, the training labels `ytr`, `Xte` and
`context`. Test ids sit in a JSON file, and no test label is ever written.

**No token.**
- The driver's `gpu_env` drops `TABPFN_TOKEN*` (L83–88), and the worker pops it as well (L39).
- Info: `cmd_weights` (L93) starts the `hash` stage without the sanitised environment. That is harmless, but
  sanitise it there too.

**VRAM rule fixed before the test.**
- The rule is in `fnext.py:48–50, 97–120`:
  - grid {6,000; 10,000; 20,000; 30,000; 40,000; 50,000};
  - peak ≤ 10,000 MB and ≤ 900 s;
  - the largest passing point is taken, and there is no silent fallback.
- It was pinned at 04:23Z, and no test has run.
- On the UK design the 300-taxon cap of the v2 specification does not bind: at most 197 invertebrate taxa in any v2
  unit.

### B.2 MEMLMc probe: verified

**Verbatim copy.** Independently of the entry's own test, I extracted the five functions from the archive's code
cell 0 by AST source segment:
- `make_sents`, `glove_dic`, `make_com_emb` and `wf_m` are byte-identical in the pinned runner.
- `three_models` is identical after exactly the two documented edits, 4 occurrences each.
- The runner contains only these five, `_splits` and `main`. It imports only the standard library, numpy, pandas,
  torch, sklearn and LightGBM.

**Train-only GloVe.**
- The co-occurrence matrix, the GloVe fit and the vocabulary use the fold's labelled training rows only (`make_sents(tr)`,
  `glove_dic(…, tr.columns, …)`).
- The vocabulary is the training taxa present in at least 10 samples.
- Test rows are only embedded, with the training vectors. No pseudo-test or test row enters the co-occurrence.
- The inner 5-fold stacking reuses the embedding learned on all training rows. This is label-free, and it is what the
  archive itself does: `pre_glove` embeds first, then `to_stack_2` runs.
- The French runner must apply the same train-only rule to the French fold pools.

**`wf`.** The runner passes an identity `wf` into `glove_dic`, which is harmless: `glove_dic` never uses that
argument. Its loss calls the module-level `wf_m` (xmax 2, α 0.75) directly, as in the archive.

### B.3 Findings: addendum_02

| ID | Severity | Where | Finding | Pre-review rows affected |
|---|---|---|---|---|
| B1 | Medium | `bioassess_r3_memlmc_probe.py:227` (`taxon_form="raw"`); `bioassess_r3_memlm_probe.py:254`; D-4; comparator table 2026-11-12T06:25Z | The archive never feeds raw counts. For the cost probe this does not matter, but it does for the comparator of record and for the written record | None |
| B2 | Low–Medium | `fnext.py:50` (`UNIT_SECONDS_LIMIT = 900`) | A time limit that amendment §6.1 does not contain. It can cap the TabPFN context below the size VRAM allows, for a compute reason A4 does not list | None (not run) |
| B3 | Low | worker `L81` (`max_memory_allocated`) | The "peak VRAM" counts tensor allocations only, not the CUDA context or the allocator's reserve | None (not run) |
| B4 | Low (latent, France) | `fnext.py:72, 85` (inherits `max_taxa={"invertebrate": 300}`) | The v2-era feature cap is not 2.5's method limit. `tabpfn` 10.2.0 sets 2,000 features and 50,000 samples for v2.5 (`inference_config.py:629–630`, against 500 / 10,000 for v2) | None (it does not bind on the UK design) |
| B5 | Info | addendum_02 §2 Disclosure; `PUBLISHED` | 256 dimensions and 10,000 epochs from the archive, against the paper text's 1,000 epochs: the right choice, adequately disclosed | None |
| B6 | Info | runner header (`bioassess_r3_memlmc_probe.py:85–90`) | The CC BY 4.0 attribution is present, but lacks the licence URI and the DOI | None |

**B1: the input form of MEMLM and MEMLMc.** The archive's own runs never use raw counts:
- SWAP (code cells 1 and 4) passes `swap_sp/100`: percentage data turned into proportions. The first row of
  `swap_spec.csv` sums to 84.27.
- NIMBIOS and SMPDS (code cells 5–6) pass `transfer_pre_sqrt(...)`, which is `sqrt(x / row sum)`. That is exactly
  the Hellinger transform.
- `pre_glove` even switches its weighting on whether a row sums to more than 1.3, that is counts against proportions.

Both probes feed raw counts. For the MEMLM fidelity probe that is neutral, because both implementations get the same
input. For the MEMLMc cost probe it is immaterial. For the comparator of record it matters, in two ways:
- **Apply D-4 to MEMLMc too.** The D-4 rule (run both input forms on the first French track and seed, keep the
  stronger by the comparator's own score) should apply to MEMLMc as well as MEMLM, before MEMLMc's French
  development.
- **Correct the record.** D-4 and the 2026-11-12T06:25Z line say "the published paper used raw abundances". D-4's
  write-up clause would then describe a Hellinger win as the comparator having been "given our candidate's feature
  representation", which "departs from the publication". For two of the archive's three datasets, Hellinger is the
  publication's own transform, so that sentence would be false. Append a dated line now.

**B2: the 900-second limit.**
- Amendment §6.1 ties the context to a VRAM test, with jobs of at most 2 hours, and calls the result "the method's
  limit".
- The 900-second unit limit is a compute choice. It was fixed before the test, so it is not data-dependent. But it
  can choose a smaller context than VRAM allows, which weakens the comparator.
- **Before the VRAM test,** the lead should do one of two things:
  - raise it to the job-rule bound (for example ≤ 100 minutes per unit, given chunking);
  - or accept it explicitly, with the disclosure calling it a compute limit rather than "the method's own".

**B3: what "peak VRAM" measures.** Record `torch.cuda.max_memory_reserved()` (or the `nvidia-smi` peak) next to the
allocated peak, and state which one the 10,000 MB rule uses. This must happen before the test, because the rule
cannot change afterwards. The current measure errs toward a larger context, which favours the comparator. An
out-of-memory failure in production would stop the run loudly, not silently.

**B4: the inherited 300-taxon cap.** Before any French TabPFN-2.5 / 3.5 unit, lift the 300-taxon cap to the release's
own limit, or disclose it as a v2-inherited cap. It is not the method's limit, so under A4 it is not an allowed
comparator cap. Check 3.5's limit too.

**B5: the epoch count (the coordinator's question).**
- **Where the setting comes from.** The archive sets `no_components = 256` and `num_epochs = 10000` in code cells 1–3,
  and the validation calls pass them. Cells 4–5, which the entry cites, reuse those variables. `pre_glove`'s own
  default is 300 epochs.
- **What an epoch is here.** `glove_dic` hard-codes a 256-column embedding, and each "epoch" is one full-batch AdamW
  step (lr 0.001) on the co-occurrence matrix.
- **10,000 is the right choice:**
  - amendment §3.3 says "run from the same archive at its published settings";
  - the archive is the code that produced the published numbers;
  - more steps can only bring the embedding closer to convergence, which favours the comparator;
  - on about 200 taxa the cost is seconds to minutes.
- **Disclosure.** The disclosure in addendum_02 §2 is adequate. Also append a dated comparator-table line, because
  the 2026-11-12T06:05Z line still records "1,000 epochs". Cite cells 1–3 there.

**B6: the CC BY 4.0 attribution.** The generated header has most of what the licence asks for:
- it names the authors, the work (Sun, Holden & Birks 2024, *Clim. Past* 20:2373–2398), the licence and the Zenodo
  record;
- it points to `runner_edits.json` for the changes.

It lacks the licence URI (https://creativecommons.org/licenses/by/4.0/) and the DOI (10.5281/zenodo.13138593). The
runner sits under `$RUNS` and is not distributed, so nothing is owed now. Add both before the runner, or anything
derived from it, is shared.

**Parity (the coordinator's question 3).**
- **Could weaken a comparator:** B1, B2 and B4, plus F1–F2 inherited from addendum_01. Nothing in addendum_02 favours
  BioSet-MA in what actually runs now: the TabPFN cap does not bind on the UK design, and the MEMLMc probe measures
  cost only.
- **Not members or controls.** TabPFN-2.5 / 3.5 are never ensemble members or swap partners: their names start with
  `tabpfn`, and this is tested.
- **Additive inputs.** MEMLMc's two count descriptors are additive, disclosed (edit 5), and can only help.

## C. Commands and evidence (for re-verification)

**Integrity.** Run `sha256sum` over every table row of both entries ($RUNS / $DATA expanded). Compare each table with
its row's `extra.files` in `results/registry.jsonl`.

**MEMLM probe statistics.**
- Read `authors__memlm_pred.npy` / `ours__memlm_pred.npy` and `authors__final.npz` / `ours__final.npz` (the `p3`
  arrays only) under `$RUNS/bioassess/round3/memlm_probe/<target>/`.
- Compute Pearson r, Lin's CCC, the SD ratio and RMSD / SD. No label is involved.

**Settings.** Compare the archive's `three_models` with `fdev.memlm_fit_predict`. The library defaults come from
`RandomForestRegressor().get_params()`, `ExtraTreesRegressor().get_params()` and `LGBMRegressor().get_params()` in
`sentinel2`.

**Closure.** Walk `ast.ImportFrom` nodes with `level > 0` from the entry points; this finds the 8 extra files.

**Reproduction.** Compare `pred_r3/<model>/seed0/*.parquet` with `pred/<model>/seed0/*.parquet`, predictions only.

**#4′ parameters.** `bioset_ma.build_ma(recipe(...), vocab, 8, 3, {...}, 15)` on CPU. Count all parameters, and count
them again excluding `*.name.*` / `*.lineage.*` weights.

**Tests.** `pytest -q -p no:cacheprovider tests/test_bioassess*` in `sentinel2` with `CUDA_VISIBLE_DEVICES=""`.
