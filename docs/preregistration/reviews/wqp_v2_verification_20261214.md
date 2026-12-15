# SENTINEL: verification review of `sentinel/data/wqp_v2.py` (lead ruling O41 Q8)

- **Reviewer:** independent reviewer (AI-assisted).
- **Date:** 2026-12-14, 09:22 EST, from `date`.
- **Basis:** `orbit_round3_lead_ruling_o41_m2l_design_20261214.md` Q8 (row `2c01525d0d2a`).
- **Rules applied:**
  - the original review, `orbit_v1_rereview_20261207.md` §5 (PASS WITH FIXES, W-1 to W-6);
  - O9 (`orbit_round3_lead_rulings.md`: wqp_v2 pinned as drafted at `a1a665e8…`);
  - O10 (`orbit_round3_lead_rulings_02.md`: identical values only; the sample rule).

## Under review

| File | sha256 | Tests |
|---|---|---|
| `sentinel/data/wqp_v2.py` | `c370ac4663868051c6fa1b05396f067b7e5f928a200156a13fcbaea00daf00f9` | `tests/test_wqp_v2.py` `9942c090…`: **10 passed**; `tests/test_wqp_v2_columns.py` `e996b5d0…`: **1 passed** |

**Consumer tests, also run:**
- `tests/test_orbit_v3_devv6a.py`: 11 passed;
- `tests/test_lite_tf25_labels.py`: 30 passed;
- `tests/test_lite_tf25_look.py`: 28 passed.

All were run in a fresh scratch tree: empty data root, nice 15, 4 threads, one file at a time.

**The a1a665e8 bytes were recovered.** Git holds the module only in commit `c0606d7`, at the current bytes. My own scratch copy from the original review (`fr/prefix_src/wqp_v2.py`) re-hashes to `a1a665e8cd51…`. I read the full diff (232 changed lines) and the whole current file.

**How I checked.**
- **Synthetic cases** (`atlas/wqp_synth.py`): the original W-2 case plus 12 more.
- **Mutations:** 11 on a scratch copy.
- **Real-table checks:** characteristic names and dtypes only.
- **dev_v6a impact study:** an exact reproduction of dev_v6a's WQP label path, on non-test-role stations only. Every value read is development data, and no Test-S or Test-L value was read:
  1. I rebuilt the label-station set with `devv6a`'s own functions. It has 79,982 stations, as `info.json` records.
  2. I read the same 6,516,820 rows with `read_wqp_results`.
  3. I ran `wqp_label_rules` with the merge as it is, and with the merge disabled.
  - With the merge on, every dev_v6a WQP-path label of `rows.parquet` is reproduced exactly (4 targets; 236,005 rows dropped and 4,593,975 labels, both equal to the build record).
  - The comparison gives counts only.
- I edited no file other than this one.

## Verdict: PASS WITH FIXES

**wqp_v2 implements W-1, W-4, W-5, W-6 and O10 as written.** It was not changed after dev_v6a was built: `info.json` pins `wqp_v2.py` at the current `c370ac46…`, so dev_v6a's labels are exactly what this code and O10 produce.

**The fixes required:**
- **V-1:** the module's central claim, "a station's daily median label can never change", is false for the labels the consumers use (per target). dev_v6a has 102 changed chl-a labels and 3 added turbidity labels.
- **V-2:** a consumer-side effect in dev_v6a. 2,502 row labels are removed because the kept copy lies at a station that no dev_v6a row uses.
- Both are for the lead; the counts are below. The docstring must be corrected whatever the lead rules.

## The original findings

**W-1. Fixed.**
- `targets=` selects `matchups.WQP_TARGETS` characteristic names across every harmonised partition, with a parquet characteristic filter.
- On the real tables:
  - chl-a comes from `chla`, `chla_corrected` and `chla_uncorrected`;
  - turbidity from `turbidity_fnu`, `turbidity_ntru` and `turbidity_ntu`;
  - Secchi and TSS from one partition each.
- `variables=["chla"]` is refused as a partial selection (it is missing `chla_corrected` and `chla_uncorrected`), and so is `["turbidity_ntu"]`, unless `allow_partial=True` is passed.
- Parity with v1 minus the sidecars is tested (`targets_mode_equals_v1_minus_the_sidecars`). The guard was mutated and the mutant killed (Q6).

**W-2. Fixed at the sample level.**
- De-duplication now compares whole samples. A sample is one (station, local date, variable, characteristic, unit). Its signature is the sorted multiset of (value at 12 significant digits, censoring flag, detection limit). Whole samples are kept or dropped, and the smallest `site_id` of each transitive group is kept.
- The original W-2 case now drops nothing in either `site_id` order: station A has {4.0, 10.0}, station B 50 m away has {4.0}, so their signatures differ.
- Further synthetic checks:
  - identical samples: the smaller site is kept whole;
  - censoring that differs: both kept;
  - 101 m apart: kept; 99 m apart: merged;
  - a 0–90–180 m chain: one group;
  - another date or unit: kept;
  - no coordinates: kept;
  - every case is order-independent under shuffling.
- Mutants Q1–Q4 and Q11 (row-level drop) were killed.
- **See V-1:** the guarantee holds per (characteristic, unit), not per target.

**W-3. Implements O10's reading.** Only identical samples are merged; samples whose values differ are kept as two measurements. Variable is part of the key in addition to O10's characteristic and unit. On the real tables a characteristic name that occurs in several partitions does so only across partitions that each hold one unit family (`Turbidity` in fnu/ntru/ntu). So the extra key splits nothing O10 would join.

**W-4. Fixed.** Missing columns raise `ValueError` (Q5 killed).

**W-5. Fixed.** `DEFAULT_COLUMNS` is the default, and `columns="all"` reads every column.

**W-6. Fixed.** The test now pins `matchups.py` at `e8d7ec66…`, which matches the file on disk.

## New findings

**V-1 (Medium; for the lead, with counts). W-2's guarantee holds per characteristic and unit, not per target, and dev_v6a labels per target.**
- **The mechanism.** A WQP target spans several characteristic names; v1's `WQP_TARGETS["chla"]` has 7. dev_v6a's label is the median per (site, date, target) over every surviving sample. When a station-day holds two samples of one target (two characteristic names, or two units) and only one of them is identical at a neighbour, that one is dropped. The station's target label then moves.
- **Synthetic case.** Station A has "Chlorophyll a" 4.0 and "Chlorophyll a - Phytoplankton (suspended)" 10.0. Station B, 50 m away with a smaller id, has "Chlorophyll a" 4.0. A's chl-a daily median moves from **7.0 to 10.0**, exactly the original W-2 symptom.
- **Turbidity.** Dropping a duplicated FNU sample can turn a station-day's "mixed" unit class into NTU, which creates a label.
- **The code is O10-conformant:** O10 defines the sample by characteristic and unit. The docstring ("a station's daily median label can never change") overstates it.
- **Required:**
  - (a) correct the docstring to "per (variable, characteristic, unit) sample", and state the target-level effect;
  - (b) the lead rules whether that effect is accepted, or whether consumers that label per target dedupe target-level samples. The second option is a code change and a dev_v6a rebuild.

**V-2 (Medium; dev_v6a consumer, not a wqp_v2 defect; for the lead). Some kept copies leave the dataset.**
- dev_v6a applies the station-level rule over its label stations, which include partner stations within 100 m that no dev_v6a row uses.
- When the kept copy (smallest `site_id`) is such a partner, the dev row's own identical sample is dropped. The measurement then has no row in dev_v6a at all, instead of being de-duplicated to one row.
- O10's premise ("a duplicate is a second copy") would keep one copy *in the dataset*.
- **Fix options:** prefer the station that carries a dev row, or apply the merge only among label-carrying stations. Either is a ruling and a rebuild.

**V-3 (Low). Undated rows are merged.** Rows with no parseable date get the date string "nan". Two stations within 100 m with identical undated samples are then merged as "same day". dev_v6a is not affected: its read filter `activity_start_date <= 2023-12-31` excludes null dates. A `load_wqp_v2` consumer would be.
- **Fix:** exclude undated rows from the merge, as rows without coordinates already are.

**V-4 (Low). Untested lines, by mutation.**

| Mutant | Change | Note |
|---|---|---|
| Q7 | Targets-mode characteristic filter removed | Inert on the real partitions. |
| Q8 | 6 instead of 12 significant digits in the signature | — |
| Q9 | Censoring flag dropped from the signature | My synthetic check 3 shows the code is right. |
| Q10 | `available_variables` without the `data.parquet` check | — |

## dev_v6a impact statement (counts only; rows of `rows.parquet` with `label_source == "wqp_v2"`; 388,931 rows, 0 protected)

**With no wqp_v2 code defect against O10, no dev_v6a label changes.** The build's labels equal the current code's output exactly. The two rule-level effects below are what the lead weighs for K2.

| Target | Label rows (as built) | V-1: value changed by the merge (> 10 %) | V-1: label added | Removed by the merge | of which V-2: kept copy only at a partner station | of which de-duplicated to another dev row |
|---|---|---|---|---|---|---|
| chl-a | 118,411 | **102** (82) | 0 | 4,708 | **321** | 4,387 |
| Secchi | 142,432 | 0 | 0 | 5,260 | **458** | 4,802 |
| TSS | 152,228 | 0 | 0 | 5,941 | **543** | 5,398 |
| turbidity | 152,277 | 0 | **3** | 3,399 | **1,180** | 2,219 |

**By row cell:**
- V-1, chl-a value changes: sel 72, inner 25, fit 5.
- V-2, partner-only removals:

  | Target | fit | sel | inner |
  |---|---|---|---|
  | chl-a | 184 | 129 | 8 |
  | Secchi | 273 | 163 | 22 |
  | TSS | 331 | 201 | 11 |
  | turbidity | 647 | 461 | 72 |

- In the `sel` cell, V-1 and V-2 together touch **72 + 3 + 954** row-target labels. Against `info.json`'s sel label counts (all label sources), that is 0.51 % for chl-a (201 / 39,470), 0.29 % for Secchi (163 / 56,474), 0.51 % for TSS (201 / 39,176) and 1.03 % for turbidity (464 / 45,076).

## Mutations (11)

| Result | Mutants |
|---|---|
| **Killed (7)** | Q1 (unit out of the key), Q2 (signature unsorted), Q3 (keep largest id), Q4 (radius × 2), Q5 (W-4 fails open), Q6 (W-1 guard off), Q11 (row-level drop) |
| **Survived (4)** | Q7–Q10 (V-4) |

## Where the evidence is

All under the scratchpad `atlas/`:

| What | Files |
|---|---|
| Synthetic checks | `wqp_synth.py` |
| dev_v6a impact study | `v6a_step1.py` … `v6a_step5.py`; outputs in `v6a/`, development rows only, never copied into the repo |
| Mutations | `mutate_m2s.py` |
| Test logs | `w_*.log` |
