# Independent review: M3 SENTINEL-Microbe England H3 look driver (`M3E/test`)

**Date:** 2026-12-08, about 00:06–00:25 EST.
**Reviewer:** an independent Claude agent commissioned by the lead (I-05; part-3 ruling P3-1).
**Mode:** read-only.
- No file was edited except this one.
- No registry row was written.
- Nothing was fitted on real data.

**Data limits observed:**
- No England label value and no NEON test-block value was read. No England label file exists yet; the only `water_chem.csv` files on the host are synthetic pytest fixtures, and I did not open them.
- One metadata check, names only: the TabPFN package version and the size of its cached checkpoint.

## Scope, state and file hashes

### State of the pipeline (00:17 EST)

Nothing in the England pipeline has run:
- no `microbe_round3/code_pin_ea`, `microbe_round3_gates`, `microbe_ea_test` or `M3E/test` registry row;
- `processed/ea_biofilm/` holds only the 5-run probe of 2026-11-10;
- no `sentinel_runs/microbe/ea_prefit/`;
- no `microbe_ea_ids.json`, no `FREEZE_microbe_ea.json` and no `FREEZE_microbe.json`.

SILVA 138.2 is on disk at the pinned 201,107,829 bytes. Every fix below therefore lands before anything is fitted or frozen.

### Files reviewed

Identical at 00:06 and 00:17 EST. The M3 agent was editing until 00:03.

| File(s) | sha256 (16 hex) |
|---|---|
| `sentinel/models/microbe_ea/` | `design 798ccbfdf4db78e2`, `labels 30cb739b6b2707e5`, `look 541493029b66b809`, `models 22740af7e35b102d`, `plan 6941ca6587197e65`, `power 2001563df97b2a9d`, `rdp 4bc34e608f17b6f2`, `scoring 291eaa5455421845`, `store 818ef81df4105378`, `warren 86ebc1b6a9eb0582`, `__init__ dd4db99e6720addd` |
| `scripts/eval/microbe_ea_*.py` | `final 3fb704e62164810e`, `prefit 0d698aa64ae048aa`, `ids 08cecd52322f66f9`, `rdp b10b11142a8ab69b`, `code_pin 99263224c7684f4c` |
| `sentinel/models/microbe/testlook_ea.py` | `717ee477c906d2da`, equal to its round-3 amendment §1 pin |
| `tests/test_microbe_ea_testlook.py` | `8153f57dd5b7e6ff` (pinned) |

**Governing texts.** All hash to their stamps:
- protocol `85ee3667…`;
- dev02 `dc25373c…` and its rulings `b0358adc…`;
- dev03 `8bb00f7c…` and its rulings `a1707b62…`;
- round-3 amendment `069b5cd8…`;
- route file `dba9e0dc…`.

---

## Verdict: **PASS WITH FIXES**

**What is correct.** The parts that decide validity are right:
- England models are fitted on NEON development rows only.
- The H3 comparator set follows route items 1–7 with input parity.
- England V4 units carry NEON's exact keys.
- The scorer has the stamped structure: Spearman, B = 2,000 group bootstrap, intersection–union, Holm, sign.
- The guard (pinned, previously reviewed) keeps the label file closed until the seal.

**What is wrong.**
- One scoring rule is implemented more weakly than its stamped text (seeds, E1).
- One comparator role is narrower than M3E/dev02 name for the GEO heads (E2).
- Several things the claim depends on are not verified before it: comparator prediction, the TabPFN checkpoint, the derivation of the frozen lists, and the link between fit-time and claim-time code.
- Two required pipeline steps do not exist yet (E7).

None of this requires re-fitting anything, because nothing has been fitted.

### Fixes required before the EA freeze

- **E1. The every-seed rule.**
  - Implement the route file's "Δρ > 0 with the 22-group cluster CI excluding 0 against each of them, **in each seed**, after Holm" (B4).
  - That means the paired cluster test per candidate seed against each comparator seed, under the B4 deterministic-candidate clause, with Holm, Δρ > 0 and CI > 0 in every seed.
  - Today `scoring.seeds_all_above` (`scoring.py:88-95`, used at `:118` and `:163`) compares point estimates only.
  - The alternative is a lead ruling that point estimates suffice.
- **E2. GEO genus comparators.**
  - Give the four GEO heads both RF[genus-CLR] and XGB[genus-CLR], each the stronger of tuned and untuned (M3E §3; dev02 §4.3; route item 2), or get a lead ruling that the single H-GEO genus role is "as frozen for NEON".
  - Where: `plan.py:76` takes only the genus roles in `pass_refs`, which is one model for every GEO head.
- **E3. Pin TabPFN.**
  - Pin the version (2.2.1), the checkpoint `~/.cache/tabpfn/tabpfn-v2-regressor.ckpt` (44,390,977 bytes) by sha256, and the sklearn-compat shim, in the EA code pin and the EA freeze.
  - Verify all three before the claim.
  - Disclose that TabPFN's in-context `fit` runs inside the claim (`models.py:306-318`). The driver's "Nothing is fitted inside the claim" (`microbe_ea_final.py:24`) is not literally true.
- **E4. A pre-claim rehearsal of every pinned state** on the England design. It is label-free and dev02 §5.3 already predicts England before any label.
  - Today the ids freeze predicts only the SENTINEL models (`microbe_ea_ids.py:144-149`).
  - So every comparator, including TabPFN on the GPU, Warren and WA-PLS, is first predicted inside the claim, where any failure aborts and burns the look (`microbe_ea_final.py:401-406`).
- **E5. Check the frozen lists mechanically before the claim.**
  - `check_freeze` (`microbe_ea_final.py:104-143`) checks only that every head's comparator list is non-empty.
  - Require `fr["models"]` and `fr["comparators"]` to contain the lists the ids file recorded from `plan.lists(NEON freeze)`: candidates equal, comparators a superset.
  - In `check_states` (`:146-157`), require the seed set (0, 1, 2) or (0,) per `models.stochastic`, not just one unit.
- **E6. Tie fit-time code to the claim** (as NEON-review R2/R6).
  - The FREEZE names the stamped `code_pin_ea` row.
  - Before the claim, every manifest unit's pin must hash the fit and transform modules to the current files.
  - Add a lock and a closed state to `microbe_ea_prefit.py`. Today the pin is checked only at start (`:175-181`) and overwritten per call (`:228`).
- **E7. The two missing pre-look steps.**
  - Write and review the label-download step (size and md5 check, sha256 into the freeze, the `label_pinned` row) and the I-08 count-only script (the `counts_only` row). Neither exists (repo-wide grep).
  - Pin the count output in the EA freeze. Have `check_freeze` recompute the §4.5 decisions (`added_family`, `demoted_by_counts`) from it, rather than trusting the freeze (`microbe_ea_final.py:125-128, 229, 240`).
- **E8. OOV wording.**
  - Amendment §3.2 says the anchor is applied "with OOV windows dropped, as stamped for H3".
  - The code instead pools England OOV reads into each CLR table's "other" column. That is the NEON-frozen featurisation (`GenusCLR.counts`; `models.vm_features:113`), and it agrees with M3E §3's "unmatched = unassigned" for genus.
  - `models.py:11-12` claims OOV "contributes nothing".
  - Get a one-line ruling, or a declaration in the EA freeze, before it is written. I recommend declaring the pooled behaviour and correcting the docstrings.

The other findings (E9–E17) are recommended, not blocking.

---

## 1. Training: **NEON development rows only**

**Pre-fit (`microbe_ea_prefit.py`).**
- `design_for` → `attach_master(load_design(...))` (`:127-140`) loads the development design. It verifies the frozen development ids, and its GEO targets come through `microbe_geo.load_dev_targets`, which refuses protected ids.
- `train_ids` (`:143-151`) takes every development event of the family's track: .002 before 2024, plus .001 from 2017 on only on `lodo_x001`. Both tracks are `lodo`.
- The plan is fixed from the **lead-written NEON FREEZE** (`:96-106`), not from a candidate.

**England data.** England rows enter no fit, selection or calibration. The England design is used only for:
- prediction;
- the label-free ICC bound (dev02 §0, stamped);
- the OOV share (gates);
- the read-mass order of the RDP map (amendment §4.3).

**Warren and RDP.**
- The Warren search runs on NEON rows (`:296-304`).
- The RDP classifier is trained on SILVA, and both datasets are classified with that one classifier (`microbe_ea_rdp.py:99-114`).

**Tests.** `test_simple_forms_read_training_rows_only`, `test_filter_and_fit_see_training_rows_only`.

## 2. Comparators: **parity holds; one role is narrower**

**What `plan.lists` (`plan.py:66-93`) builds per head:**
- the four Warren states;
- the head's genus-CLR roles;
- `global_mean` and `ridge_doy`;
- `wa_pls`;
- the frozen strongest simple baseline from the NEON freeze, in England form;
- the twin: `xgb_v4clr_tuned` for P, `xgb_v4mr_tuned` for G;
- `ens_ridge_clr+xgb_clr` when the candidate is an ensemble.

The candidate and duplicates are dropped, and anything unfittable is refused. This is route items 1–7.

**Parity:**
- every comparator is fitted on the same NEON rows of the family track;
- descriptors are off everywhere (`OFF`; `test_descriptors_are_off_in_every_prefit_form`);
- the same seed rule applies (0–2 for stochastic models);
- `+context` baselines are **refitted** as CLR plus the two DOY columns (amendment §4.1), and no NEON-median coordinate fill is ever used.

**The tuned twins** use the W6 grid of `TUNE_GRIDS["xgb_clr_tuned"]` with site-grouped inner CV on the `xgb_v4clr` and `xgb_v4mr` features (`models.py:121-140`).

**WA-PLS[V4]** equals `wa.py`. It renormalises over in-vocabulary units, so England OOV units contribute nothing (amendment §4.2). Tested by `test_wapls_state_reproduces_wa_fit_predict_exactly`.

**Warren** (`warren.py`):

| Item | What the code uses |
|---|---|
| RF and XGB, TON and nitrate-N | Values identical to the amendment §4.4 table |
| Search | `RandomizedSearchCV`, `n_iter` 500, `cv` 10, `random_state` 42, over the authors' spaces |
| Features | Genus relative abundance over all reads, unassigned counted in the total; no renormalisation after filtering |
| Filter | 0.001 % aggregate abundance and 10 samples, fitted on training rows |
| Hyperparameter source | Search for confirmatory heads; TON values "not re-tuned" for descriptive heads (cost rule; `plan.warren_heads`) |
| Genus versions | Both: `genus` (exact window) and `genus_rdp` |

**The narrower role (E2).** For GEO heads the genus role is the single H-GEO reference:
- `xgb_clr_tuned` for ph, log_cl and log_nh4;
- `rf_clr_tuned` for do_sat.

M3E §3 and route item 2 name RF **and** XGB[genus-CLR].

## 3. The England design: **keys identical; classifier as amended**

**V4 units.**
- `design.build` (`design.py:53-82`) refuses a window that does not hash to its `seq_id`.
- It sets `primer_set = "V4V5"`, so `dna.v4_window` returns the 230-bp window itself and the unit key is NEON's `"v4:" + sha1(window)[:16]`. Tested by `test_england_v4_units_carry_the_neon_unit_key_of_the_same_window`.
- The window start (right after the 515F 3′ core) matches the .002 reads (primer trimmed), the .001 cut and the SILVA cut (`rdp.silva_window`).

**Taxonomy.** Exact window match to NEON's development windows, by read-weighted majority. Note E9.

**The SILVA RDP classifier** (`rdp.py`):
- Wang et al. 2007 as amended: k = 8 distinct words, word prior (n(w)+0.5)/(N+1), P(w|g) = (n(w,g)+P_w)/(M_g+1);
- d/8 bootstrap words, B = 100 (declared deviation), genus at confidence ≥ 0.90;
- the last 0.5 % of read mass is left unassigned per dataset;
- the sparse computation is exact (`test_sparse_computation_equals_the_dense_formula`).

`microbe_ea_rdp.py` runs under `-I` and checks SILVA's size and sha256 (`:84-92`).

**OOV.** See E8.

## 4. The scorer: **structure right, seed rule weaker than stamped**

**What holds (`scoring.py`):**
- Spearman on finite pairs.
- Δρ from `paired_bootstrap` over the letter groups, B = 2,000, with a percentile CI and a two-sided p.
- The row bootstrap is reported only (B10).
- **Intersection–union:** a claim needs every comparator to pass.
- **Holm:** per comparator, over the effective confirmatory heads (`:156-163`).
- **Sign:** `diff > 0` and `ci_low > 0`.
- **The ≥ 2 rule:** fewer than 2 effective confirmatory heads → no comparative claim (`microbe_ea_final.py:229-230`).
- **TON:** Holm across (SENTINEL model × comparator) (`:169-193`).
- Pooled and group-centred R² are reported beside ρ.

**E1.** The stamped "in each seed, after Holm" is applied only as a point-estimate ordering.

## 5. The single-look guard and the driver's obligations: **met**

**Scoring rows.** Workstream `M3-microbe`, experiment `M3E/test`, split `M3E/test/…`. The metrics (`spearman_rho`, `rho_not_estimable`, `h3_added_claims`, `h3_ton_label`, `part_not_scored`, `look_not_scored`) are outside `SETUP_METRICS`. Every row carries the binding dev02 §4.4 sentence (`microbe_ea_final.py:281-332`), and `test_the_look_runs_once…` asserts all of this.

**Pre-look rows.** Only the ids writer writes them: `ids_frozen` and `power_bounded`, under `microbe_ea_test`, split `ea_england/ids_freeze` (`microbe_ea_ids.py:197-211`), as dev03 §2.1 requires.

**The guard.**
- **Rescore** is refused: `assert_no_scoring_rows`, `check_sealed` refuses once scored, `SCORED.json` is O_EXCL, and no rescore path exists.
- **Labels** open only through `testlook_ea.label_file`: same pid, host and freeze, sealed and verified, no scoring row, size, md5 and sha256 pin. The driver reads them nowhere else (grep).

**Before the claim**, in this order:
- `-I` is required (`:79-81`);
- freeze, data pins, artifacts;
- lists;
- states (hash plus per-member coverage);
- ids and design (22 groups);
- GPU lock;
- label pin (inside `claim`, before the O_EXCL write).

**Inside the claim.** `BaseException` → `abort`.

**Gaps:** E3–E6.

## 6. The ids writer: **refuses without the gate rows; reads no label**

**Refusals.** `build(write=True)` refuses unless the registry holds both `microbe_round3_gates` rows (`oov_share_median`, `oov_far_share`) (`microbe_ea_ids.py:120-122`). It also requires:
- the NEON FREEZE;
- the plan written from that freeze;
- every core England state;
- exactly 22 realised groups;
- the column map present in the header file;
- the B8 cap.

**Label contact.** None: only `ea_water_chem_header.json` (column names) is read.

**The file.** Written O_EXCL, then set to 0444, with the dev02 §0 bound (`power.py` reproduces the §0 table; tested).

The dry run prints without the gate rows, which is harmless.

---

## Findings (severity; file:line)

| # | Sev. | Finding |
|---|---|---|
| E1 | Medium | The B4 / route-file seed rule is implemented as min ρ(candidate seeds) > max ρ(comparator seeds), point estimates only (`scoring.py:88-95, 163, 191`). The route file requires the CI to exclude 0 in each seed, after Holm. → fix E1. |
| E2 | Medium | GEO heads get one genus-CLR comparator, the single H-GEO role (`plan.py:76`); M3E §3 and route item 2 say RF **and** XGB. → fix E2. |
| E3 | Medium | TabPFN 2.2.1, its v2 checkpoint (44,390,977 B) and the sklearn-compat shim (`chemtox/tabpfn_model.load_tabpfn`) are unpinned. In-context `fit` and predict run inside the claim (`models.py:306-318`). TabPFN serves as the strongest simple baseline for TON (`tabpfn_clr`) and log_doc (`tabpfn_v4clr`). → fix E3. |
| E4 | Medium | No comparator is predicted before the claim. Any failure (unpickle, library, GPU, TabPFN) burns the look. → fix E4. |
| E5 | Medium | `check_freeze` does not tie `models` or `comparators` to the stamped derivation, and `check_states` does not check seed sets (`microbe_ea_final.py:117-120, 153-156`). → fix E5. |
| E6 | Medium | No fit-to-claim code link, mixed pins are allowed, and there is no lock or closed state (`microbe_ea_prefit.py:175-181, 223-262`). → fix E6. |
| E7 | Medium | The `label_pinned` download step and the I-08 `counts_only` script are missing, and the §4.5 decisions are taken on trust from the freeze. → fix E7. |
| E8 | Medium | OOV is pooled into "other" in the code, but the amendment says "dropped" and `models.py:11-12` says "contributes nothing". → fix E8. |
| E9 | Low | The exact-window genus majority drops unassigned reads before voting (`design.py:46`), while `niche._majority` counts unassigned as a category. The two readings differ for windows whose NEON reads are mostly unassigned. Declare the reading in the EA freeze. |
| E10 | Low | The 150-bp view is a truncation of the **filtered** 230-bp windows (`models.tokens_for`, `models.py:81-89`). The stream stores only 230 bp (`download_ea_biofilm.py:40`), and 230-bp singletons are lost before truncation. Declare it against M3E §2.3 ("two views stored"). |
| E11 | Low | After the seal, `score()` failures are caught only as `Exception` (`microbe_ea_final.py:407-411`). A `KeyboardInterrupt`, `SystemExit` or SIGTERM leaves the look sealed, unscored and unrecorded, with no rescore path. Catch `BaseException` there and add a SIGTERM→`SystemExit` handler (NEON review R8). |
| E12 | Low | No test checks that the driver refuses without `-I`: `require_isolated` is patched out in `test_microbe_ea_final.py:83`. |
| E13 | Low | `scripts/data/download_ea_biofilm.py` (an EA entry point) differs from its round-3 amendment §1 pin (`4c4e3135…` → `21f4218a…`). The change is only the 65 GB disk-floor guard of the lead's 12-07 ruling (5 lines; I read the diff). It is benign; record it in the log. |
| E14 | Info | `testlook_ea.abort` points to `--rescore-from-saved`, which does not exist for the EA look (pinned file, cosmetic). `retracted` rows are not checked for lead authorship; that is procedural per dev03 §2.3. |
| E15 | Info | The ids writer writes, then sets 0444, then logs its rows. A crash in between fails closed and needs manual recovery. |
| E16 | Info | EA label units are unverified until download: Spearman is invariant, but R² and floor clipping are not. Record units at the I-08 count step. |
| E17 | Info | `holm` drops NaN p-values from m (`scoring.py:98-107`). The Warren abundance filter divides by n samples rather than the matrix total (`warren.py:81`); this affects only genera at the threshold. The "# inside the claim" banner sits above a pre-claim check (`microbe_ea_final.py:160`). |

## Tests

The EA test files were run once, in a single run, under the CPU rule (4 threads, `nice -n 15`, `-B`, cache provider off):
- `tests/test_microbe_ea_{design,models,plan,warren,rdp,scoring,labels,power,final,testlook}.py`.

**Result: 90 passed, 0 failed** (167.7 s):

| File | Passed |
|---|---|
| design | 5 |
| models | 16 |
| plan | 7 |
| warren | 6 |
| rdp | 8 |
| scoring | 8 |
| labels | 3 |
| power | 6 |
| final | 5 |
| testlook | 26 |

**Isolation.** `test_microbe_ea_final.py` asserts that it leaves the real looks folder, the registry and the training log untouched. Afterwards the real registry held 0 `M3E/` or `ea_england` rows, and `sentinel_runs/microbe/test_looks` did not exist.
