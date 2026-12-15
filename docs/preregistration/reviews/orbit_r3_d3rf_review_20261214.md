# SENTINEL-Orbit: review of the D3 re-implementations (lead ruling O40). Interim, against the pre-O43 version

- **Reviewer:** independent reviewer (AI-assisted).
- **Date:** 2026-12-14, 09:42 EST, from `date`.
- **Rules applied:** O40 (`orbit_round3_lead_ruling_o40_d3_recipes_20261214.md`, `446a6328…`, row `959933a45eaa`) and D3 (`LEAD_RULINGS_ROUND3_20261207_part2.md`).

> **Status.** Lead ruling O43 (`orbit_round3_lead_ruling_o43_d3_readings_20261214.md`) changes this code:
> - the IQR quartiles move after the SWIR2 and red filters;
> - the raw AquaCorr band read is replaced;
> - the sklearn/R residuals join the deviation list.
>
> M2 asked for the findings on the current files now, marked as **pre-O43**. **This is an interim report, not a PASS of the files to be fitted.** The revised files need a re-review.

## Under review (pre-O43)

| File | sha256 | Tests |
|---|---|---|
| `sentinel/models/orbit_v3/d3rf.py` | `e0d3f46d0e8f30acc6bcf59d57977c0db9fb204b7eb297665290f8a310b38f7f` | `tests/test_orbitv3_d3rf.py` `632681c3…`: **29 passed** |
| `scripts/train/orbitv3_d3rf.py` | `c21f9686cd350f671a618e8dc850a3e1f3f1cbc1d559d169b98664cec986ddc7` | (same file) |

- **Tests:** run in a scratch tree with the real data root, read-only. With an empty data root, one test fails (F-4).
- **Mutations:** 10 of my own (R1–R10), all killed.
- **Authors' material** (read as data, never executed): randomForest 4.x `regTree.c` and `randomForest.default.R`; Hanly's `lagos_us_tt_full_compare.R` and `GEE_Extraction_Code.txt`; Rubin's `Random Forest Full Dataset 128 trees 11Jan2021.R`; both papers' texts.
- **Dry-run JSONs:** M2's own, read from `d3_code/`. I ran no fit, no dry run and no registration, read no Test-L value, and edited no file other than this one.

## The checks O40 requires

| Item | Source | Code | Result |
|---|---|---|---|
| nodesize | `regTree.c`: a child is terminal if `numPointsInEachNode <= nthsize`. The root is always split. No leaf minimum. | `min_samples_split = nodesize + 1`, `min_samples_leaf = 1` | **Correct.** |
| mtry | `randomForest.default.R`: regression `max(floor(ncol/3), 1)`. `findBestSplit` draws `mtry` variables without replacement, and a constant variable still counts (`continue`). | Hanly 7 (21 predictors), Rubin 1 (4 predictors); integer `max_features` | **Correct.** The constant-variable difference is listed. |
| Bootstrap | `replace = TRUE`, `sampsize = nrow(x)` | `bootstrap=True`, `max_samples=None` | **Correct.** |
| ntree, depth | Hanly default 500; Rubin `ntree = 128`. `nrnodes = 2·sampsize + 1`, so no depth cap. | 500 / 128; `max_depth=None` | **Correct.** |
| Response | Hanly `log10(median_chl)` and untransformed `median_secchi` (code lines 109–112 and 136; paper: log10 "except for Secchi depth"); Rubin untransformed `secchi_depth_m` | `TRANSFORM` | **Correct.** |
| Caret arguments | `method = 'rf', trControl = …` passed to `randomForest()` are swallowed by its `...`, so nothing is tuned | Not used | **Correct.** |

**Further checks.**
- **Hanly predictors.**
  - The 6 band medians plus 15 ratios match the formula (lines 109–112).
  - Every ratio's orientation equals the GEE `calcNbr2…16` (numerator first: Blue/Green … SWIR1/SWIR2).
  - The ratios are computed after `etmToOli`, as the code does.
- **Roy slopes.** The GEE `coefficients.slopes` are 0.8474 / 0.8483 / 0.9047 / 0.8462 / 0.8937 / 0.9071. `prepEtm` applies them to TM and ETM+ (`tmCol` and `etmCol` both use `prepEtm`); `prepOli` does not. The code matches: L5/L7 are scaled; L8/L9 are not.
  - The intercepts were added to the ×10⁴ integer scale and rounded away, so slopes-only is a faithful reading. It is listed as deviation 5.
- **Rubin.**
  - The formula is `secchi_depth_m ~ B1 + B2 + B3 + B4`, `ntree = 128`, `na.action = na.roughfix`.
  - The bands are buffer **means**: TM/ETM+ bands 1–4 and OLI bands 2–5 (paper, Methods), with no harmonisation.
  - `filter(B3 >= 3)` removes a missing red value, and the code mirrors that (R8 killed).
- **Fit cell (Q3).** It is the Landsat subset of `fit_and_inner(rows, "base")`'s fit mask, with role train and date ≤ 2023 asserted.
- **K2 cell.** The K2 script's `landsat_cell` is imported after a sha check against its pin row, and must equal `d3rf.k2_cell`.
- **Filters (Q2).** They apply to fit rows only. Every K2 and Test-L row is predicted, and a missing predictor takes the frozen fit-row median.
- **Q5.** A denominator ≤ 0 gives NaN, which is filled with the fit median. Counted in the dry runs:
  - chl-a: 22,114 cells before the filters, 0 after, 5,185 on the K2 rows;
  - Secchi: 38,698 / 0 / 11,950.
- **Guards.** These guards are in place and tested:
  - the O39 draw pin, the code pin and the K2 pin;
  - the Test-L refusal at the reader (R9 killed);
  - `predict()` checks the model sha against the record and the expected sha (R10 killed), and checks the frozen preprocessing against the module;
  - prediction runs with `n_jobs=1`.

## Findings (pre-O43)

**F-1 (High; resolved in direction by O43). The reader decodes Test-L band values.**
- `read_predictors` refuses a requested Test-L id. But `pyarrow.dataset(...).to_table(filter=matchup_id ∈ ids)` decodes the band columns of every row in each row group it reads, and AquaCorr has 2 row groups. The filter is applied after decoding, so Test-L (and Test-S) band values pass through process memory during every fit and K2 score, even though none is returned.
- That breaks "never read a Test-L row" in substance: the bytes are read and decoded. Under the lead's stricter O43 wording ("no fit may decode test-role band values, even in memory"), it is not acceptable.
- **Fix:** a band source that physically holds no protected row, built once by a reviewed keys-first extractor. For example, a dev-only band table derived like dev_v6a's artefacts, under the R-21 pattern, with a test that no protected id is in it. O43 orders this.

**F-2 (Medium; resolved by O43). The order of Rubin's IQR rule.**
- The paper's order is: SWIR2 filter, then IQR ("We also removed obvious outliers…"), then the single low-red sample "after these QA/QC steps".
- The pre-O43 code computes the quartiles over all fit rows, before the SWIR2 filter. With the stated counts that gives 66,260 kept rows, against 66,573 in the paper's order.
- O43 R2 adopts the paper's order. The new count must be re-derived and recorded.

**F-3 (Medium; for disclosure). Rubin's SWIR2 threshold removes 30 % of the fit rows.**
- The threshold is applied in ρ as O40 Q2 words it (0.025). It removes 29,615 of 97,692 fit rows.
- In Rubin's data the same rule screened haze and glare in LEDAPS/LaSRC **surface reflectance**. Here it acts on ACOLITE output, where the SWIR2 band means something different (aerosol and glint handling), so the same number removes a large and different subset.
- The writer's reading is the literal and correct one: it matches the paper's ρ wording and AquaCorr's ρ scale (O14/O15). It is not a defect.
- But the share removed, and the fact that the K2 and Test-L rows are scored regardless, should be in the deviation list and beside every Rubin result.
- **Optional:** report the removed share per sensor.

**F-4 (Low). One test depends on the real data root.**
- `test_run_refusal_order_prior_fit_existing_output_and_code_pin` fails with an empty data root. `codepin` hashes `processed/gloria/srf_info.parquet` through `srf`.
- It passes against the real data root, read-only.
- **Fix:** point that test's code-pin path at a synthetic file, so the suite runs on synthetic data alone.

**F-5 (Information). Hanly fit rows with a missing band median.**
- Their R `chl[chl$Redmedian >= 0 & …, ]` with an NA would produce an all-NA row, not drop it, and `randomForest`'s default `na.fail` would then stop. So their pipeline never met one.
- Removing such rows (43 for chl-a, 42 for Secchi) is the reasonable reading, and it is listed as deviation 12.

**F-6 (Information). The 800 µg/L bound.**
- Hanly bound each chl-a **sample** to 0–800 before taking the daily median (`lagos_us_matchup.R:46`), then required `median_chl > 0`.
- The code bounds the dev_v6a label, which is a daily median, to 0 < y ≤ 800. The effect is 34 rows.
- Add this to the deviation list next to deviation 8 (label rules).

**F-7 (Information). The two sklearn-vs-R differences.**
- Both are real and correctly described: node size counted on distinct rows rather than draws, and feature redraw on constant features. Neither is fixable inside sklearn without a custom splitter.
- Both are small for continuous band predictors. Listing them as deviations is the right remedy (O43).
- **Residual risk:** sklearn may stop at a node that R would split when the node holds ≤ 5 distinct rows but more than 5 draws. That makes trees slightly shallower, which is conservative for the comparator's in-sample fit.

## Assessment of the writer's stated readings

| Reading | Assessment |
|---|---|
| Rubin thresholds in ρ | Correct reading (F-3: disclose the share). |
| IQR quartiles over all fit rows | Literal to O40 Q4, but not the paper's order; superseded by O43 R2 (F-2). |
| Hanly rows with a missing band median removed | Reasonable (F-5). |
| pyarrow row-group decoding | Violates the spirit, and O43's letter (F-1). |
| The two sklearn differences | Real and correctly described; to the deviation list (F-7). |

## Mutations (10, all killed)

| Mutant | Change |
|---|---|
| R1 | `min_samples_split = nodesize` |
| R2 | `min_samples_leaf = 5` |
| R3 | No bootstrap |
| R4 | Hanly `mtry = 4` |
| R5 | chl-a untransformed |
| R6 | A ratio flipped |
| R7 | Roy slopes applied to L8 |
| R8 | Missing red kept |
| R9 | Test-L refusal off |
| R10 | `predict` sha check off |

## Next step

Re-review the post-O43 files: the new band source, the IQR order and the deviation list.

---

## Addendum 1 (2026-12-14, 11:00 EST, from `date`): re-review of the post-O43 files

**Rules applied:** O40, O43 (`2e7afce3…`, row `0967f109bff9`) and the lead's choice (b) as relayed by M2:
- Hanly reads dev_v6a's acq medians;
- Rubin reads a one-time Test-free copy.

**Under review.**

| File | sha256 | Tests |
|---|---|---|
| `sentinel/models/orbit_v3/d3rf.py` | `26582c187a5b90f647bed264969062110c3f25d3a5f2b871608b062f8e2e12ad` | `tests/test_orbitv3_d3rf.py` `aa648373…`: **38 passed** on the real data root and on an empty data root (F-4 is closed) |
| `scripts/train/orbitv3_d3rf.py` | `39b3111219a6efbc642f150455cf09b1e2a3815e9464b4cbcff2076ad126a637` | (same file) |
| `scripts/data/orbitv3_aquacorr_landsat_nontest.py` | `57cb4d9f…` | **Read, but its verdict is held:** the lead has ordered two more assertions, so it gets a new sha (below). |

### Verdict on d3rf.py and orbitv3_d3rf.py: PASS

**F-1, closed for the fits.** No D3 fit, dry run or K2 score opens the raw AquaCorr table.
- I ran the dry runs (Hanly chl-a; Rubin Secchi without the copy pin) under an audit hook. It recorded the reads: `aquacorr_matchups.parquet` was never opened, and neither was the copy.
- `refuse_raw` rejects the raw path by name (N1 killed).
- **Hanly** reads dev_v6a `acq.parquet` (`med_k` at `nm_k`), loaded through `atlas_data.load_v6a`'s hash checks.
  - Every fit and K2 id must have an acq row (N6 killed).
  - The slots are matched by sensor and wavelength (N5, reading `std_k`, killed).
  - acq holds 525,663 acquisitions, 0 of them Test-L ids. 465,755 are dev_v6a rows (train/val only, 0 protected); the rest are same-role history members.
- **Rubin** reads only the copy, and only after its sha equals the pin row's (N2 killed). The pin's build log must be present and unchanged (N8 killed). A Test-L id is refused, and a test-role row in the copy is refused (N4 killed).

**Hanly counts are identical to the raw-table run:**
- chl-a: 63,337 → 59,716 (label −34, negative −3,544, missing −43);
- Secchi: 97,692 → 91,317.

My own dry run reproduces the chl-a counts. acq stores medians as float32: a relative rounding of about 10⁻⁷, which changes no filter count. It belongs with deviation 15.

**F-2, closed.**
- Rubin's quartiles are now taken over the fit rows left after the SWIR2 and red rules (N3 killed).
- Order: SWIR2 −29,615, red −0, IQR [−2.964, 7.378] → 66,573 (M2's raw-table run). That must be re-confirmed from the copy at the real dry run.

**Deviations.** F-3, F-6 and both sklearn/R differences are now deviations 13, 14, 16 and 17. Deviation 15 records the band sources.

**F-8 (Low; new).** The fit script's check that the copy's split role equals dev_v6a's for every fit and K2 row has no test that fails without it (N9 survived). It is a defence in depth: the copy holds no test role by construction.

### The writer's departures

| # | Departure | Assessment |
|---|---|---|
| 1 | Roles with `devv6a.roles` instead of the lock's `lakes_readonly` | **Equivalent.** By reading, the two differ only in casting the point keys to unicode before `setdiff1d`, and `.loc` look-up by key is unchanged. **Empirically:** on a random 4,000 AquaCorr Landsat sites (keys only; 3,133 not in the lake cache), waterbody, in_lake, block, role and buffer_excluded are identical. The lead's new assertion (b) will check every overlapping row. |
| 2 | 21-minute build in the background | Acceptable. The dry run used precomputed role chunks, so the real `--write` is the first full run; its log must carry the counts. |
| 3 | Protected rows and rows without coordinates are excluded too | Correct and stricter. |
| 4 | Rubin reads the copy's sha from the pin row | Correct. The pin also carries the log sha, and the fit checks both. |
| 5 | Raw-file sha by byte hashing | Correct. Hashing bytes decodes no value. |

### The copy script (`57cb4d9f…`): read, verdict held

What I checked:
- keys first;
- kept = Landsat × role known and not test × not protected;
- no Test-L id among the kept rows;
- band columns read only for the kept ids;
- the output re-checked for test role, protected, Test-L and non-Landsat rows;
- O_EXCL and 0444;
- a single pin, checked against its log.

The build reads its band columns through a reader filter, so it decodes the protected rows' column pages once in memory. The script's own `STATEMENT` discloses this, and choice (b) allows it for the one-time copy (O43 item 3, second option).

I will finish this part when the version with the lead's assertions (a) and (b) arrives.

---

## Addendum 2 (2026-12-14, 11:20 EST, from `date`): the copy script with the lead's assertions, and the D3 touch-ups

**Under review.**

| File | sha256 | Tests |
|---|---|---|
| `scripts/data/orbitv3_aquacorr_landsat_nontest.py` | `896d1d2cb203645ebc65ea64f8f1a7f3643de573b40447f3c5abab32420d8eb5` | `tests/test_orbitv3_d3rf.py` `33fdca42…`: **41 passed** on the real and on an empty data root |
| `sentinel/models/orbit_v3/d3rf.py` | `fac569cf23b823d8dcc25e6d034bcaede1ea5f3875822b03ec60fe0ce5867bba` | (same file) |
| `scripts/train/orbitv3_d3rf.py` | `482b1c327ae84068b8768299c6031b5150f98b116a0c58f6782893b6b8b6cdcc` | (same file) |

### Verdict: PASS for all three files

**The changes are as limited as stated.** I diffed each file against the version I passed in Addendum 1:
- `d3rf.py`: only deviation 15's text, in its docstring and `DEVIATIONS` entry (the float32 note);
- `orbitv3_d3rf.py`: one added line, `inputs["band_source_dtype"]`;
- the copy script: only the three checks, their inputs and their logging, plus the removal of the old Test-L intersection.

**Check (a), `check_testl`.** Every locked Test-L id that is a Landsat row of the table must be protected, and no Test-L id may be kept, Landsat or not. The build refuses otherwise (C1 and C2 killed).
- The writer reports 37,124 of 37,124 protected, 0 kept and 0 absent. My Test-L draw review rebuilt the same ids with the lock's own role code: all 37,124 are test-role. Those are the same facts.
- **The removed intersection is subsumed:** `n_kept` counts every Test-L id in the kept mask. The written output's re-check also still refuses a Test-L id. Removing that line (C9) survives only because the earlier refusal catches it first.

**Check (b) roles, `check_v6a_roles`.** dev_v6a's `rows.parquet` is read with columns `matchup_id, role, block` only, after a sha check (C6 killed). Every dev_v6a row must overlap, and role and block must match exactly (C3 and C4 killed). The writer reports 465,755 rows overlapping, with 0 mismatches. Together with my 4,000-site equivalence sample (Addendum 1), departure 1 is closed.

**Check (b) reconciliation, `reconcile_lock`.** Assessment of the writer's question:
- **What is tautological:** the first condition, that every test-role Landsat row is protected, holds by construction, because `protected` includes `role == "test"`. It cannot fail.
- **What carries weight:** the lock-candidate equality. Test-role × Landsat × passed_qc × US_conus × in-lake × not buffer-excluded × ≤ 2023 must come to exactly the lock record's `candidates_before_exclusions`, 39,283 (C5 killed), with 0 of those candidates unprotected. It reconciles role assignment against the lock's own independent count on exactly the population the lock defined.
- **What has no comparator:** the unrestricted total, 258,368 test-role Landsat rows, has no stored count. No frozen record counts test-role Landsat rows outside the lock's candidate definition. It is logged, not reconciled.
- **My reading:** this meets the lead's requirement for every population on which a stored split-v3 count exists. Outside the US-conus lake candidates, the guarantee rests on the per-point role function itself. That function is identical to dev_v6a's and to the lock's (Addendum 1 sample), and it matches dev_v6a exactly on all 465,755 overlapping rows.
- **If the lead wants an unrestricted comparator**, there is none in the records today. One could be produced by running the Test-L lock's own role code on the test-role Landsat sites. **For the lead.**

**Mutations.**

| Result | Mutants |
|---|---|
| Killed | C1–C6 and C8 (tblock test/test_b ignored) |
| Equivalent | C7 (`role != test` dropped from the kept mask): `protected` already contains it |
| Survived, defence in depth | C9 (output Test-L re-check off): check (a) refuses first |
| **F-8 closed** | N9 is now killed by `test_load_refuses_a_copy_whose_role_differs_from_dev_v6a` |

**Not run by me.** The full copy dry run needs about 21 minutes of in-memory HydroLAKES assignment, which exceeds the 8-minute call limit. The writer's counts come from precomputed role chunks. **The real `--write` log must show:**
- (a) 0 Test-L ids unprotected and 0 kept;
- (b) 0 role or block mismatches over 465,755 rows;
- 39,283 lock candidates;
- the kept and written row counts.

**Before the copy pin**, the reviewer or the lead checks that log. Rubin's 66,573 fit-row count is re-confirmed at the first Rubin dry run from the copy.
