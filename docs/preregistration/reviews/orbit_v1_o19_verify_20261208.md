# SENTINEL-Orbit v1 looks: verification of O19 and O21 (lead rulings 04)

**Reviewer:** independent reviewer (AI-assisted).
**Opened:** 2026-12-08, 16:03 EST. **Completed:** 2026-12-08, 16:42 EST.

**Under verification.** The verdict applies to exactly these bytes:

| File | sha256 |
|---|---|
| `scripts/adhoc/orbit/orbit_wb_sensitivity.py` | `35448180876c43faf896cc61156fb8fa3371ece90a1255039df21e96a685bbc3` |
| `scripts/adhoc/orbit/orbit_r3_wbsens_pin.py` (pin writer) | `4dc02056f2aae314783edbc63a59d309f591c4238433390e965ff6d989b44488` |
| `tests/test_orbit_perseed.py` (9 tests) | `292d5cb23ed29395b0e34a71ccf78cf24c62f7648ce73e0af83e162bf9e3e19e` |
| `tests/test_orbit_wb_sensitivity.py` (7 tests) | `e7652c81a0f9763baebdbd98d6ddea967f4ef8688148e1f64dcf13f98c9b7b05` |

**Context**
- **Candidate:** `3a7eab0b305fe2d42c278040c030c021458d05d38abaa25af7a3b80fa0244745`, scoring code `82dc0aca…`. It stays unchanged by ruling.
- **Rulings:** `orbit_round3_lead_rulings_04.md` (sha `48e6e4ff…`, row `f81c867a13b3`) and note `04a` (row `b0a4eb5eb8ad`), which moved the script path.
- **Pin row:** `0fdd15efefb9`.

## Verdict: PASS

| Item | Result |
|---|---|
| (a) The water-body sensitivity script | **PASS** |
| (b) The N-2 tests kill the surviving mutations | **PASS**: M2, M3, M4 and M6 are killed, each by its own new test |
| (c) Nothing frozen changed | **PASS** |
| Pre-check P-1 (path inside the frozen glob) | **Resolved** by note 04a |

- All five script features the coordinator listed are confirmed:
  - refusal unless the pin predates the claim;
  - runs once;
  - B fixed at 2,000 on a real look;
  - reproduction of `paired.csv` and of the registered rows;
  - IUT and an H2 Holm family of 3.
- There are no blocking findings.
- There is one Low operational recommendation (L-1) and four Info notes.

## (a) The water-body sensitivity script

### It reads only the sealed files

**Code.**
- `verify_seal` (l.96–118) checks three things:
  - the seal's SHA256SUMS against `PREDICTIONS_SAVED.json`;
  - every sealed file against SHA256SUMS;
  - that no unsealed prediction file sits beside them.
- The computation then reads only the following:
  - `cells.json`;
  - `seeds.json`;
  - `cell_*.parquet`;
  - the look's own `scores/paired.csv`, for the reproduction check.
- Nothing is predicted, and no data store is loaded.

**Audit-hooked run.**
- What it was: the dry run `r3_perseed_check`, run with `sys.addaudithook` recording every read and refusing every write outside the scratchpad.
- What it read:
  - the three look markers (`TEST_LOOK.json`, `PREDICTIONS_SAVED.json`, `SCORED.json`);
  - the six sealed entries (`SHA256SUMS`, the cell parquet, `cells.json`, `cells_skipped.json`, `events_status.json`, `seeds.json`), all hashed;
  - `scores/paired.csv`.
- What it wrote: nothing outside the scratchpad (0 refused writes).

**On a real look.** The script also reads:
- the registry (pin, claim and the registered confirmatory rows);
- `guard.load_freeze()`. See I-3.

### It computes what the protocol defines

| Requirement (protocol §1 H1, H2, §5, §11.2) | Script | Checked by |
|---|---|---|
| A paired water-body cluster bootstrap of MdSA(SENTINEL) − MdSA(comparator), percentile, B = 2,000 | `E.paired_mdsa(..., wb[m], n_boot, seed=WB_SEED)` (l.158). It is the frozen function, two-sided percentile. | code; B = 2,000 run below |
| On the same rows as the confirmatory role-block comparison | Claim-common finite rows, then the comparator's finite rows (l.122–163). The role-block result is recomputed on those rows and must equal the look's (l.166–195). | 12/12 pairs reproduced at 1e-9 (diff, CI, p, n, clusters, n_input) |
| Every sealed cell, every target with ≥ 20 labels, the claim comparators | Loops over `cells.json` and `D.TARGETS` using the frozen `_claim_models`. It excludes `mdn_official` (descriptive) and the arm's own mixture median. | dry run: chl-a, TSS, turbidity, Secchi × 3 comparators |
| H1 decision: every CI excludes 0 in SENTINEL's favour; IUT | `iut_table` (l.199–216): one row per (cell, target) only when the comparators cover `H1_FAMILIES` once each. The IUT p is the max of the three. `ci_high < 0` is reported under role blocks and water bodies. | B = 2,000: chl-a IUT p = 0.115 = max(0.115, 0.048, 0.000) |
| H2: TSS, turbidity, Secchi with Holm across the 3 | `h2_holm` (l.219–233) applies the frozen `holm` to the IUT p-values. A missing target enters with p = 1, so the family stays at 3. A pass needs all three differences negative and Holm p < 0.05. | test (3 × 0.010, 2 × 0.020, 1.0); mutation W3 killed |
| Track U (§11.2) | `--look M2U/test`: the checkpoints come from `freeze["track_u"]`, and the experiment is `orbit_TEST_dev_v5_trackU_wbsens`. | fixture case 8 |
| O20 (N-1) | `all_seeds_better_o20 = all_seeds_better & (n_seeds == n frozen)` (l.242); 5 frozen for both looks | test; mutation W4 killed |
| E1 as corrected | Validated before anything is shown (l.400). One `n_skipped_cells` row comes first. A non-finite value or CI is a declared skip. | fixture case 4; test |

### Sane on the sealed development dry run

**At B = 100,** the B at which `r3_perseed_check` was scored:
- The script reproduces all 12 confirmatory pairs of its `paired.csv`. It plans 39 rows and declares 0 skips.
- Its water-body CIs and p-values equal my independent reference (seed 1, B = 100) exactly: max |Δ| = 0.
- M2's own output, `wbsens_dry_final_B100/comparisons.csv`, is identical to mine.

**At B = 2,000, end to end.** This is the real-look B.
1. A scratch copy of the dry run was re-scored by the frozen `score_sealed` at B = 2,000, with events not scored. The paired table does not depend on them.
2. The script was then run through its own CLI against that copy.
3. It reproduced all 12 pairs.
4. Every water-body CI equals my independent reference (seed 1, B = 2,000) exactly: max |Δ| = 0.

| chl-a vs | Δ MdSA | role-block CI, p | water-body CI, p |
|---|---:|---|---|
| MDN_B | −3.973 | [−8.942, 0.933], 0.115 | [−8.698, 1.086], 0.139 |
| GBM imagery + context | −8.141 | [−16.375, −0.149], 0.048 | [−14.204, −2.505], 0.008 |
| location kNN | −71.127 | [−100.392, −49.879], 0.000 | [−93.903, −56.284], 0.000 |

- For comparison, validation row `903323f1393c` has `waterbody_ci` [−8.697, 1.080] for chl-a vs MDN_B, with Δ −3.957 from slightly different predictions. The script uses the same convention (seed 1, `orbit_compare.py`).
- At B = 2,000, the script refuses the original B = 100 dry run, because the reproduction differs. This is correct.

### Registered before any claim

- **Pin row `0fdd15efefb9`.**
  - Timestamp `2026-12-08T21:25:57+00:00`.
  - Experiment `orbit_round3/wb_sensitivity_pin`.
  - Metric `script_sha256_pinned`.
  - `extra.sha256` = the full sha of the script above.
  - It also records:
    - both tests' sha256, which match;
    - the candidate `3a7eab0b…`;
    - the code `82dc0aca…`;
    - 58 frozen files;
    - ruling 04's sha.
- **The pin writer** refuses in any of these cases:
  - the candidate is not `3a7eab0b…`;
  - the frozen set or the code hash moved;
  - the script is in the frozen set;
  - either look has a claim marker or registry rows.

  It writes one row.
- **The registry at 16:39 EST.** It holds exactly 1 pin row and 0 rows with experiment `orbit_TEST_dev_v5` or `orbit_TEST_dev_v5_trackU`. The only text match is the pin's nested `looks_at_pin`; `TL.claim` matches the experiment exactly, so this row cannot block a claim.
- **The look state.** `test_looks/M2_test` is empty, and `M2U_test` is absent.

### The real-look path, exercised end to end (fixture)

**What the fixture was.**
- `run(freeze=…, register=True)` was run on scratch copies of the sealed dry run, posing as `M2/test` and `M2U/test`.
- It used scratch registries. The confirmatory rows in them were produced by the frozen `plan_registration` and serialised exactly as `registry.log_result` does.
- The run was audit-hooked, with 0 writes outside the scratchpad.

| # | Case | Result |
|---|---|---|
| 1 | No pin row | refused: "not registered" |
| 2 | The pin is 1 s after the claim | refused: "not before the claim" |
| 3 | One registered CI altered by 1e-6 | refused: "registered row differs" |
| 4 | Pin before claim, everything intact | runs. 12 pairs reproduced against `paired.csv` **and** the registered rows. 39 rows go to `orbit_TEST_dev_v5_wbsens`; the first is `n_skipped_cells`; all values and CIs are finite. The water-body rows equal the dry-run output exactly. The marker is written and the lock released. |
| 5 | Second run | refused: "already ran" (marker) |
| 6 | Lock present | refused: "never taken over" |
| 7 | `_wbsens` rows already in the registry (no marker) | refused: "already ran" |
| 8 | `M2U/test` | runs. 12 pairs, experiment `orbit_TEST_dev_v5_trackU_wbsens` |
| 9 | A sealed parquet altered | refused: "sealed prediction … was modified" |
| 10 | The freeze's networks differ from `seeds.json` | refused |

### The coordinator's five features

1. **Refuses unless the pin predates the claim.**
   - Where: `require_pinned_before_claim` (l.317–332). It needs exactly one `look_claimed` row and a pin with this file's sha strictly earlier.
   - Evidence: fixture cases 1 and 2; the test; mutation W5 killed.
2. **Runs once.**
   - How: an O_EXCL lock (l.381), registry rows plus the marker (l.367), and an O_EXCL marker after registration (l.422).
   - Evidence: fixture cases 5, 6 and 7.
3. **B is fixed at 2,000 on a real look.**
   - The real path refuses `--n-boot` ≠ 2,000 and `--out` (l.443), and calls `run(..., n_boot=E.N_BOOT)`.
   - Independently, any other B fails the reproduction against the look's B = 2,000 rows (case 3; W7 killed).
4. **Recomputes and matches `paired.csv` and the registered rows.** Evidence: the dry runs at B = 100 and B = 2,000, and fixture cases 3 and 4.
5. **IUT and an H2 Holm family of 3 follow the protocol.** See the table above.

## (b) The tests kill the mutations

**How the mutations were run.**
- The same scripted mutations I used before were applied to `scripts/eval/orbit_test.py` in a scratch copy of the repo.
- Each was run against both new test files: 4 threads, nice 15, one run at a time.
- The baseline is 16/16 passed.

| Mutation | Before (5 tests) | Now: failing test(s) |
|---|---|---|
| M1 `better` sign flip | caught | `test_per_seed_rule_counts_every_network…`, `test_o20_…` |
| **M2** drop "≥ 3 networks" | survived | `test_m2_two_networks_both_better_are_not_all_seeds_better` |
| **M3** per-seed rows = the pair's own finite rows | survived | `test_m3_each_network_is_scored_on_exactly_the_confirmatory_paired_rows` |
| **M4** seal the ensemble median as every network's prediction | survived | `test_m4_predict_cells_seals_each_networks_own_mixture_not_the_ensemble` |
| M5 per-seed rows not registered | caught | `test_per_seed_rule_counts_every_network…` |
| **M6** `main` never calls `score_seeds` | survived | `test_m6_main_passes_the_per_seed_table_to_registration` |

- **Variants.** All four are killed:
  - M2b `>= 2`;
  - M2c `> 3`;
  - M4c, every network given the ensemble mixture (`q` columns and `pred`);
  - M6b, `main` passing `seed_table=None`.
- **Why M4 is a real test.**
  - Each network's `seed|` quantiles and median are checked against its own mixture.
  - The test also requires the network median to differ from the ensemble's (mean |Δ| > 0.05), so it cannot pass vacuously.
  - The frozen `blend_with` is `None`, so the branch it tests is the one the look runs.
- **M2's harness** (`scratchpad/mutation_results_n2.txt`) reports the same kills.

**Mutations of the O19 script itself (supplementary).**
- **Killed:**
  - W1, water-body CI on role blocks;
  - W3, missing H2 target entering with p = 0;
  - W4, O20 as ≥ 3;
  - W5, pin order ignored;
  - W6, seal hashes unchecked;
  - W7, reproduction CI unchecked.
- **Survived:**
  - W2, seed 1 → 0;
  - W8, IUT max → min;
  - W9, run-once check removed;
  - W10, real-look B check removed.

  See I-1.

## (c) Nothing frozen changed

All checks were read-only and audit-hooked.
- **Candidate:**
  - sha `3a7eab0b…`;
  - `guard.frozen_files()` returns 58 files, equal to the candidate's list;
  - `scoring_code_sha256()` = `82dc0acaddc97be8…`.
- **The frozen set** contains no entry for `wb_sensitivity`, `adhoc` or `tests/`. Nothing exists at `scripts/eval/orbit_wb_sensitivity.py`.
- **Unchanged code hashes:**
  - `orbit_test.py` `914cbd3a…`;
  - `guard.py` `1d86e03b…`;
  - `testlook.py` `3f26a6d4…`;
  - `evaluate.py` `1c8329d8…`.
- **Data pins: 12/12 match** (`TL.verify_data_pins`), including `lake_cache` `3e0c54d5bc8a` and `hydrolakes_manifest` `cd241ac4a224`.
- **Environment:** 25 distributions match, Python 3.11.17.
- **Weights: 16/16 match.** These are 5 + 5 checkpoints, 2 fitted-baseline files, 2 event artifacts and 2 conformal artifacts.
- **Look state:**
  - `M2_test` is empty, and `M2U_test` is absent;
  - 0 rows in `orbit_TEST_dev_v5`, `orbit_TEST_dev_v5_trackU` and both `_wbsens` experiments.
- **`FREEZE_orbit.json`** is still the revoked `1aa51a15…`, unchanged. The lead's new FREEZE has not been written yet. HEAD is `c0606d7`.

## Pre-check P-1: resolved

- Note 04a moved the script to `scripts/adhoc/orbit/`, which is outside every v1 glob.
- No file was ever created at the frozen path.
- The frozen set and the code hash are unchanged, per (c).

## Non-blocking notes

**L-1 (Low, operational). Protect the pinned bytes, and run the script right after each look is scored.**
- **The state now.** The script and both test files are untracked in git, writable (0664), and absent from HEAD `c0606d7`.
- **Why it matters.** After the claim the script cannot be re-pinned. Either of the following would make the post-look run refuse (fail-closed), and the C-4 sensitivity would be lost:
  - any change to the script's bytes;
  - any change to what `guard.load_freeze()` re-verifies: the 58 frozen files, the data manifest, the split, or `orbit_track_u.json`.
- **What to do:**
  - Under N-3, put the script and the tests, byte-identical, in the commit that carries the new FREEZE.
  - Make the script 0444.
  - Run `python -B scripts/adhoc/orbit/orbit_wb_sensitivity.py --look M2/test` immediately after `M2/test` is scored, and do the same for `M2U/test`.

**I-1 (Info). Test gaps.**
- W2, W8, W9 and W10 survive the 16 tests.
- The pinned code is correct on all four:
  - l.70: seed 1;
  - l.211: the IUT uses max (the output above shows this);
  - l.367: run-once (fixture cases 5–7);
  - l.443: B fixed, with the reproduction check as a second guard.
- No action is needed for this pin. Any later version should add these tests.

**I-2 (Info). Scope.**
- **Covered:** stratum `all`, the claim comparators, every sealed cell, and Track U.
- **Not covered:**
  - stratum-level pairs: small lakes §11.4 and Track E §11.1;
  - the event track (N-5);
  - log-MAE and log R² (N-4);
  - Clopper–Pearson, E4a-tier Holm and ECE (the rest of N-6).
- O19 says "may carry", so none of these is required.

**I-3 (Info). `load_freeze()` on a real look.**
- On the real path, `guard.load_freeze()` re-verifies the data manifest by hashing the data files, exactly as the look's own pre-claim check does.
- These are byte reads for a hash. No value is parsed and no protected row is loaded.
- The statistics come only from the sealed files.

**I-4 (Info). Pin matching.**
- The pin check accepts any pin row that carries the running file's sha. A superseded pin stays valid for its own bytes.
- Every registered row records `script_sha256` and `sealed_sha256sums`, so a run is always traceable to its bytes.

## Evidence

All of it is in the reviewer's scratchpad: `/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/ps/`.

| What | Files |
|---|---|
| Independent reference | `o19_reference.py`; outputs `o19_reference_out.json` (B = 2,000) and `o19_reference_b100_s1.json` |
| Audit runner | `o19_audit_run.py` |
| Dry-run read audit | `o19_audit_reads_b100.json` |
| Real-path fixture | `o19_realpath_fixture.py`, `o19_fixture_out.json` |
| B = 2,000 check | `o19_b2000_check.py`, `o19_b2000.log` |
| Mutations | `mutate.py` and `mutate2.py`; results in `mutation_results_n2_review.txt` and `mutation_results_extra.txt` |
| Frozen-state check | `o19_frozen_check.py`, `o19_frozen_check_out.json` |
