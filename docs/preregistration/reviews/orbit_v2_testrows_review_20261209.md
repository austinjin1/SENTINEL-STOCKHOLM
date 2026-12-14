# SENTINEL-Orbit: review of the M2S protected-row loader and the look-script edits

**Reviewer:** independent reviewer (AI-assisted).
**Date:** 2026-12-14, 04:28 EST, from `date`. The request was opened 2026-12-09 and re-sent on 2026-12-14.

**Under review.** The verdict applies to exactly these bytes:

| File | sha256 |
|---|---|
| `sentinel/models/orbit_v2/testrows.py` (new) | `716d5c3f7bc75e5ebbf551565180c37d75475c7815b886fc0640055e1c57d10f` |
| `tests/test_orbit_v2_testrows.py` (new, 20 tests) | `9aee4d3692b9c0a47f5c1b19e33326e078cd87d480aafdb8a20e2fc574f1ef54` |
| `scripts/eval/orbitv2_test_s.py` (was `14fd5c8f…`, which is HEAD) | `04c7638a8f6b9cfd1f99bcc8da3a244aa82b8c656dd33c91201f12a6ca212a68` |
| `tests/test_orbit_v2_test_s.py` (was `687ce2d4…`, 11 tests) | `0b1a0011c49be85c0748aae140129b4bc354435f36465edfbedfaf6f9bb24fb7` |

**Confirmed unchanged on disk:**
- `looks.py` `bbc1e445…`, `devm.py` `d2b11a5a…`, `m7keys.py` `99c94712…`;
- the lock script `33de275c…` and the lock record `48de012b…`;
- the id lists `0ff374d7…` and `d82c47e4…`;
- the comparator files `orbitv2_comparators.py` `2a6dda7e…` and `orbit_v2/comparators.py` `3ee00284…`;
- all 10 entries of the lock record's `code_sha256`.

**How I checked.**
- **Reading:** the full code.
- **Tests:** run in a scratch copy of the repo, with an empty data root, `PYTHONPYCACHEPREFIX` set, nice 15, 4 threads, one file at a time.
  - `test_orbit_v2_testrows.py`: **20 passed**.
  - `test_orbit_v2_test_s.py`: **11 passed**.
- **Mutations:** 6 of my own.
- **What I did not do:** run on real data, create a claim marker, write a registry row, or edit any file other than this one.

## Verdict: PASS WITH FIXES. One fix is required before the look (F-1).

## Findings

**F-1 (required before the look). `prepare` reads censoring flags and depths of Test-S results before the claim.**
- **Where:**
  - `prepare` (l.632–634) calls `src.result_keys(t, sites)`, which is `targets.read_keys`, for every new target.
  - That reads the R-8 sites of the locked rows over the window 2015-06-23 to 2023-12-31.
  - `targets.KEY_COLS` includes `censored`, `censor_type`, `depth_m`, `activity_relative_depth`, `status_class` and `fraction_class`.
  - `targets.key_counts` then derives `n_quant` and `n_left` (quantified and left-censored results) per Test-S site-date.
- **Why it matters:**
  - A censoring flag says whether a result is below its detection limit, so it is label information.
  - `depth_m` is a measured value of a protected sample. Lead ruling 9 allows only the *presence* of side-table depth.
  - The values are used for no decision, and only a count of site-dates is kept. Even so, this breaks check (a): no Test-S value, detection or censoring flag before `require_open_claim`.
- **Why the read is there:** `_prepared` refuses a unit other than the rule's, and that refusal must not first happen inside the claim.
- **Fix:**
  - Before the claim, read only `site_id`, `activity_start_date`, `characteristic`, `unit` and `fraction_class`.
  - Check the unit over all fraction-filtered rows, without the surface or depth filter. That is a superset, so the check is stricter, and a refusal can only happen before the claim.
  - Drop `key_counts` from `prepare`. The count is reported from inside the claim anyway (`labels.new_targets`).
  - Add a test asserting that `prepare` never requests `censored`, `censor_type`, `depth_m`, `activity_relative_depth`, `value` or `detection_limit`.

**F-2 (Low).** Inside the claim, `Sources.wqp_samples` filters the samples file at the reader by `point_key` only. Pairs are filtered after decoding.
- Sample values of other dates at the same points therefore pass briefly through arrow memory. That can include protected 2024–2025 samples of the M2 test block. None is kept.
- `results()` already pushes the date window down to the reader.
- Fix: add a date-window or date-in predicate to the reader.

**F-3 (Low).** `load(freeze, prepared)` checks the freeze only when `prepared.freeze_sha256` is not `None`. The look script always passes `prepare(freeze)`, so this is safe as called. To make it safe in general, refuse a `prepared` that carries no freeze sha.

**I-1. The no-label accounting identity can never fire.** Every locked id that is not kept gets a reason by construction. My mutation that removed the check survived, as expected. The check stays as a defence.

## Check by check

**(a) Nothing Test-S is read before the claim. FAIL as it stands (F-1); otherwise as required.**
- `load`'s first statement is `looks.require_open_claim`.
- The v1 gate (`looks.check_rows`, `allow_test`) runs before the first of the four `VALUE_READERS`.
- The rest of `prepare` reads keys and image metadata only:
  - lock functions through `read_keys`;
  - sample keys `point_key`, `date`, `site_id`, `lat`, `lon`, `provider`, `jrc_water_ok`, `target`, `sample_key`;
  - matchup image columns;
  - side-table `sample_key`;
  - stations;
  - chip-file names.
- The depth pre-check (ruling 9) reads only `sample_key` and `sample_depth_m` and reduces them to booleans in arrow.

**The depth pre-check matches the guard inside the claim.**
- In the side table, `sample_depth_m` comes from the surface pass only (a left merge), so a depth exists only for a kept surface sample.
- `check_depth_read` raises when every *kept* non-Secchi sample of a set lacks a depth.
- R-9b leaves one set, so "no locked non-Secchi sample has a depth" is the same condition.
- The pre-check also refuses when no non-Secchi sample is kept at all. That is the safe direction.

**(b) Exact reproduction from the lock's own imported functions. PASS.**
- The lock script is loaded from its stamped file. `verify_lock` requires every `code_sha256` entry unchanged, including the script.
- `candidate_stage` calls the lock's own functions in `build`'s order.
- `reproduce` requires the stages, the per-cell candidate sha256 and counts, the C-1 excluded sha256 and the excluded-any sha256 to equal the record.
- Every locked id must be a candidate of its cell and match no C-1 key.
- The O2 count implied by the lists must equal the record.
- `check_columns_read` re-checks the columns read.
- Nothing is copied.
- `verify_lock` checks the files against both rows: lock row `346b4cded788` (sha256 of the lock and the ids) and stamp row `aa6e349af192` (written by the lead, with the same three hashes).

**(c) Every file read is in `DATA_PIN_SPECS`. PASS.**
- Every `Sources` path goes through `pinned()`:
  - the index parts;
  - the AquaCorr tables;
  - all three WQP sets;
  - the side table and its meta;
  - the side table's input files;
  - `_stations`;
  - the target tables;
  - the shards;
  - the context pin;
  - the M7 list.
- The lock functions' reads are checked through `COLUMNS_READ`.
- The HydroLAKES file, read by the lock's lake lookup only for points missing from the cache, is a `DATA_PIN_SPECS` file whose content `verify_data_pins` checks before `prepare`.
- O2's dev_v5m and GLORIA references are not read (ruling 1).

**(d) Labels go only through `wqp_surface.apply` and `targets.py`. PASS.**
- Labels come from `wqp_rows` → `WS.apply(side=…)` with the stamped side table (sha, rule and sidecars checked before the claim), and from `targets.site_date_labels` and `join_site_date`.
- `wqp_v2` appears only in the docstring.
- AquaCorr DOC and aCDOM are not read (ruling 6).
- The local re-writes of `aquacorr_rows`, `wqp_rows`, `join_sites` and the added rows are checked against the frozen functions in the tests.

**(e) The accounting adds up. PASS.**
- Per cell, `n_rows + Σ no_label[reason] = n_locked` is enforced.
- The reasons are assigned in pipeline order (ruling 10), with `presumed` counts for rulings 2 and 3.
- C-1 and O2 are accounted for by `reproduce` against the lock: candidates = locked + C-1 + O2.

**(f) O33. PASS.**
- In the loader, `apply_turbidity_unit_policy` keeps NTU and unspecified, and the look script's own new `ntu_class` uses `data.TURBIDITY_FIT_CLASSES = ("NTU", "unspecified")`.
- The comparator files are byte-unchanged; their `ntu_class` is simply no longer called by the look.
- **Info.** O33 also names the power script. `orbitv2_power.py` reads `ntu_class` as an input column, so whoever builds its input decides the class. That is not part of this review.

**(g) Call order. PASS.**
- In `main`: `verify_data_pins` → `loader.prepare(freeze)` → `check_artifacts` → `LK.claim` → `loader.load(freeze, prepared)`.
- `load` refuses without the open claim of this freeze before any read. That covers both `prepared=None` and a claim made under another freeze; the tests show both.
- See F-3 for the one loose end.

**(h) Raises inside the claim. Residual risk is low.**
- Everything that can fail from keys is checked before the claim:
  - lock and pins;
  - exact reproduction;
  - sensing times;
  - chips in their shards;
  - R-9b;
  - side-table coverage, sha and rule;
  - depth presence;
  - the context-store pin;
  - unit keys (to be kept under F-1's narrower read).
- The checks left inside the claim are invariants that hold by construction: the same members, components and chip choice, cell checks after `coordinate_variants`, one row per id, and the accounting.

## Mutations (mine, 6)

| Mutation | Result |
|---|---|
| `require_open_claim` removed | killed |
| depth refusal off | killed |
| candidate sha check off | killed |
| `pinned()` accepts anything | killed |
| no presumed-label preference | killed |
| accounting identity off | survives (I-1; it cannot fire) |

M2's own report is 23 of 23 mutations killed.

## Evidence

All of it is in the reviewer's scratchpad: `/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/atlas/`.

| What | Files |
|---|---|
| Snapshots | `tr/` |
| Test logs | `tr_tests1.log`, `tr_tests2.log` |
| Mutations | `mutate_tr.py`, `tr_mut.txt` |

---

## Addendum 1 (2026-12-14, 05:12 EST, from `date`): re-check of F-1, F-2 and F-3

**Under review.**

| File | sha256 |
|---|---|
| `sentinel/models/orbit_v2/testrows.py` (was `716d5c3f…`) | `30f0685be0aa1d03a5f2252ee3f43fa3a8a8276ccd459ab64b3e9a5e479caf27` |
| `tests/test_orbit_v2_testrows.py` (was `9aee4d36…`) | `46e0204991c8a4ca6f18f90164fcfb9df1ca9d8d66e1ddb12aa6b81430202d4d` |

I diffed both files against my snapshot of `716d5c3f`. The diff touches only the three fixes.

**Verdict on the re-check: PASS. F-1, F-2 and F-3 are closed.**

- **F-1, closed.**
  - `TableSource.result_keys` is gone. The new `result_unit_keys` reads exactly `UNIT_KEY_COLS`: site_id, activity_start_date, characteristic, unit and fraction_class.
  - Its parquet predicates restrict the read to the Test-S site ids and the archive window.
  - `targets.read_keys` and `key_counts` are no longer called anywhere in `prepare`.
  - The unit check covers every fraction-filtered row. No surface or depth filter is applied, so it checks a superset of the rows `targets._prepared` keeps inside the claim. Any other unit stops the run before the claim.
  - Every other read before the claim is unchanged from my review: the lock functions, the chip index, the sample keys, the side-table keys and metadata, `side_depth_present` (booleans only), stations and the context pin.
- **F-2, closed.**
  - `_pair_read` now adds `(day, ">=", first)` and `(day, "<", last + 1 day)` predicates beside the key predicate.
  - The bounds are formed in the column's own type: timestamp (with tz), date or string. Any other type is refused.
- **F-3, closed.** `load` refuses `prepared.freeze_sha256` when it is None or differs from the freeze.

**Tests:** 24 passed, in a fresh scratch tree with an empty data root, nice 15 and 4 threads.

**Mutations: 3 of my own, all killed.**

| Mutation | Killed by |
|---|---|
| `censored` added to `UNIT_KEY_COLS` | `prepare_requests_no_label_censoring_or_depth_column_from_any_reader` |
| F-3 reverted to `is not None and` | `load_refuses_keys_prepared_under_no_freeze` |
| Date predicates removed from `_pair_read` | `samples_are_filtered_by_date_at_the_reader` |

I edited no file other than this one. I ran nothing on real data, created no claim marker and wrote no registry row.
