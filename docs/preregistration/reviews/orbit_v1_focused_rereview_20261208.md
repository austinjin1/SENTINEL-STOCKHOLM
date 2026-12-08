# SENTINEL-Orbit v1 look: focused re-review of the regenerated candidate

**Reviewer:** independent reviewer (AI-assisted). This follows my FAIL of candidate `23d9d5c4…`
(`orbit_v1_rereview_20261207.md`, sha `0fb66784…`).
**Date:** 2026-12-08, 00:18–00:45 EST.
**Candidate under review:** `docs/preregistration/orbit_freeze_candidate.json`
- sha256 `cc2d1376c8599c0a471ce4ffb319a0b4de1a1fb80a87198e697002b409bac903`
- created 2026-12-08T00:08:11
- scoring code `06e38458059672705443a96eb9a6e1d53c8efcfaa0afad154e88b71aa27ef32a`, 58 frozen files

**Binding row:** `84843641c426`, which supersedes `429b4e1606db`.

**Mode:** read-only.
- I edited nothing except this file, wrote no registry row, fitted nothing, and read no test-block label value.
- All runs used `python -B`, `CUDA_VISIBLE_DEVICES=""`, 4 threads and `nice 15`, one run at a time.
- The probes ran under an audit hook that refused writes outside my scratchpad.
- Every reviewed file had the same sha256 at the start and at the end of the review (§6).

---

## 0. Verdict: **PASS WITH FIXES**

**The blocking defect B-1 is fixed.**
- A zero-positive tier, an all-positive tier, a single water body and a single role block all now become declared skips. None of them refuses the registration.
- The complete set is validated before anything is written or printed.
- On real development predictions, the fixed scorer registers exactly the same 1,639 rows with the same values as before, plus one `n_skipped_cells` row.

**Every other finding on the coordinator's list is fixed in code.** Each has a test that fails on the pre-fix copy, with two exceptions:
- **F-4** (the pre-claim checks) has no unit test.
- **W-5** (default columns) has no unit test.

I verified both fixes directly instead (§2).

**The checks in the brief all hold:**
- The candidate changed only the keys it was allowed to.
- The lake-cache top-up changed no existing entry and read no label.
- P-1 is correct and label-free.
- The environment pin is checked before the claim.
- The stopped dry run touched only development rows in its own namespace, and the real look is still unclaimed.

**Required before the FREEZE.** None of these changes the frozen scoring code or the candidate, so the candidate stays `cc2d1376…`.

| # | Fix | Owner |
|---|---|---|
| R1 | Add unit tests for F-4 and W-5 that fail on the pre-fix copy (§2.1). `tests/` is outside the frozen set. | M2 |
| R2 | A dated 0444 addendum that names the supersession of protocol §9b item 8 (`event_track_run = 0`) and of R-06's `cell empty` row. Two records say the E1 correction file contains this, but it does not: binding row `84843641c426` and the `SKIP_METRIC` docstring in `orbit_test.py` (§3, G-1). | lead |
| R3 | The FREEZE runbook in §4. It includes a re-check of all 16 weight hashes immediately before each claim, which covers N-1. | lead |

**Not blocking.** Code recommendations for any later regeneration: N-1, N-2, N-5, N-6, the F-14 test, and the F-8 tail (§3).

---

## 1. The checks requested by the coordinator

| # | Check | Result |
|---|---|---|
| 1 | Every finding fixed in code, each with a test that fails on the pre-fix copy | **Yes, except the F-4 and W-5 unit tests** (§2). |
| 2 | The candidate changed only `created`, `scoring_code_sha256`, `data_pins` and `environment` | **Yes** (§1.2). |
| 3 | Lake-cache top-up (`a6490b55443b`) | **Yes** (§1.3). |
| 4 | P-1 (`2612c37554f0`) is correct and label-free | **Yes** (§1.4). It is zero by construction. |
| 5 | The environment pin is checked before the claim | **Yes** (§1.5). One residual: N-6. |
| 6 | The stopped dry run `r3_b1fix_check` | **Yes** (§1.6). |
| 7 | Targeted tests under the CPU rule | **All pass** (§1.7). |

### 1.1 How "fails on the pre-fix copy" was tested

**The pre-fix sources.**
- Six pre-fix files came from `sentinel_runs/orbit/round3/prefix_backup/*.23d9d5c4`. Each matched the sha256 I recorded in the first review: `orbit_test.py` `39a08d27…`, `testlook.py` `de900538…`, `guard.py` `a46812a6…`, `orbit_prepare_freeze.py` `9212a2ea…`, `orbit_look_closure.py` `71e4d8e2…` and `test_orbit_testlook.py` `c1eca10d…`.
- `wqp_v2.py` and `test_wqp_v2.py` had no backup. I rebuilt them from the full text I read in the first review, and they hash exactly to the recorded `a1a665e8…` and `840f65a1…`.

**The trees.** I built two scratch copies of the repository:
- `current`;
- `prefix`, with the pre-fix sources swapped in.

Both copies carry the **new** tests. I confirmed that each copy imports its own `sentinel` package.

**Results.**

| Run | Result |
|---|---|
| `current`: `tests/test_orbit_testlook.py` and `tests/test_wqp_v2.py` | 43 passed |
| `prefix`: the same two files | Every finding test **failed** (listed below); every older test passed |

The finding tests that failed on `prefix`:
- B-1 ×4 (zero-positive t50, all-positive t12, single water body, single block);
- B-1 ordering;
- F-2 ×2;
- F-5/F-6;
- F-8;
- F-9/F-10;
- F-14;
- F-18;
- W-1 ×2;
- W-2;
- W-4.

### 1.2 The candidate (key by key, against the archived `23d9d5c4…`)

**What changed.**
- The keys that differ are `created`, `data_pins`, `environment` (new) and `scoring_code_sha256`.
- `frozen_files` is identical: 58 files, none added and none removed.
- Two pins were added: `lake_cache` (`RUNS:orbit/cache`, `lake_assign_v3_*.parquet`) and `hydrolakes_manifest` (`MANIFESTS:hydrolakes.json`).
- All 10 old pins are byte-identical as JSON.
- `environment` holds Python 3.11.17 and 25 distributions.

**The code delta.** Five frozen files changed since my first review: `orbit_test.py`, `testlook.py`, `guard.py`, `orbit_prepare_freeze.py` and `orbit_look_closure.py`. These are exactly the files the coordinator listed.

**Independent re-hash.**
- All 12 data pins match, including both new roots.
- All 16 weights match. They are still mode 0664 (F-11, covered by R3).
- The 58 files hash to `06e38458…`.
- The lake-cache file is `8112747c…`.

### 1.3 The lake-cache top-up (row `a6490b55443b`; cache `2f5b3144…` → `8112747c…`, 50,308 → 50,330 rows)

- **No label was read.** The script reads only these:
  - keys and coordinates (`matchups.parquet`: `point_key`, `date`, `win_same_day`, `chip_ok`; `samples.parquet`: `point_key`, `lat`, `lon`; `s2_chip_requests.parquet`: `chip_request_key`, `lat`, `lon`);
  - the chip index;
  - HydroLAKES.
- **It used the frozen rule code.** It called `split.assign_lakes` itself, and `split.py` and `hydrolakes.py` are unchanged against my first review's record. The script's sha `c95f5270…` matches the row.
- **No existing entry changed.** I recomputed all 50,330 entries from the pinned HydroLAKES.
  - Exactly one mismatch remains: the boundary key `35.60167_-95.18167`. Recomputed it lies 499.64 m from the lake against a 500 m cap, and the cache still holds NA.
  - That is the same key, with the same cached value, that I found in the first review.
  - Every other old entry still agrees with the recomputation. A changed entry would have shown up as a new mismatch, or as that key flipping.
- **The 22 added points are correct.** All 22 are found in `s2_chip_requests`. Recomputed from their **exact** coordinates, not the 5-decimal keys, they give 0 mismatches. 7 of them are in-lake.

### 1.4 P-1 (row `2612c37554f0`)

- **Label-free.** The script reads keys, coordinates and dates only, and uses read-only lake lookups.
- **The cells are computed correctly.** It applies the `_predict_and_seal` cell rules to keys: headline, `testB_2026`, pooled and `trackU_test`. The fit and inner rows come from the `base` and `track_u` schemes.
- **The result is 0 twins everywhere, and that is right by construction.**
  - The cell dates run 2024-01-03 to 2026-09-29.
  - The fit and inner dates run 2015-07-25 to 2021-12-31.
  - The frozen time blocks therefore leave no possible same-date pair.
- **"No declared sensitivity needed" is correct for v1.** Same-date cross-role exposure is a Test-S matter, which amendment §5 item 4 already handles.

### 1.5 Environment pin (F-6)

- **When it runs.** `guard.verify_environment(freeze)` is called at `orbit_test.py:861`, before the weights are checked and before the claim (line 906).
- **What enforces it.** `environment` is now in `FREEZE_KEYS`, so `load_freeze` requires the key and requires it to equal the candidate's.
- **It passes today:** 25 distributions, Python 3.11.17.
- **A changed version is refused.** The test sets a version to `0.0.0` and the check refuses.
- **Coverage (N-6).** I ran the full look path in one process: the pre-checks, a prediction, scoring and planning. Then I mapped the loaded third-party modules to distributions:
  - Loaded but **not** pinned: `sympy` and `mpmath`. They are imported by torch during inference.
  - Pinned but not loaded: PyYAML, geopandas and shapely. These are floor entries, and pinning them is harmless.
  - The two unpinned packages do not affect the numbers. The functional pre-check runs a forward pass before the claim, so a broken upgrade of either would be refused before the claim.

### 1.6 The stopped dry run `r3_b1fix_check` (guard state read directly)

**The guard's state files.**
- `test_looks_dryrun/r3_b1fix_check/M2_test/TEST_LOOK.json`:
  - `freeze_sha256` is `dryrun:r3_b1fix_check` and `freeze_file` is `null`;
  - the code is `06e38458…`;
  - pid 640158, with `proc_start` recorded.
- `PREDICTIONS_SAVED.json` and `SHA256SUMS` are present. There is no `SCORED.json`, no `ABORTED.json` and no `SCORING.lock`.
- The workstream's log ends in `signal 15` during scoring, after the seal. That is the new handler behaving as designed.

**Development rows only.**
- The only cell is `valxval_lake`, with 2,688 rows.
- Every `row_id` is in the dev_v5 cache, as val role × val years, in-lake, non-buffer and **not protected**.
- The prediction parquet is byte-identical to the 11-14 dry run (`f063da75…`). The fixed code predicts exactly as before.

**Its own namespace.**
- It ran under the dry-run root. The real look reads only `test_looks/*/TEST_LOOK.json`.
- No dry-run rows were registered: `orbit_dryrun_dev_v5` still holds 4,917 rows, which is 3 × 1,639.
- One cosmetic point (N-4): the dry-run marker records `"experiment": "orbit_TEST_dev_v5"`. That is the name template of the real look. It does no harm.

**The real look is still unclaimed.**
- `test_looks/M2_test/` is empty.
- The registry holds 0 rows of `orbit_TEST_*`.

### 1.7 Targeted tests (real repository, one run at a time, 4 threads, nice 15)

| File | Result |
|---|---|
| `tests/test_orbit_testlook.py` | 33 passed |
| `tests/test_wqp_v2.py` | 10 passed |
| `tests/test_orbit_look_closure.py` | 4 passed (the static and runtime closures are still inside the frozen set) |
| `tests/test_orbit_v2_looks.py` | 29 passed (`orbit_v2/looks.py` gained the same two pins) |

**No side effects.**
- The `test_looks` and `test_looks_dryrun` trees are identical before and after (tree hash `dcfeba0e…`).
- The one registry row added during the runs is the lead's `orbit_round3/dev_v6a_build_gate` (`20d6be316fc0`), written by `scripts/lead/open_orbit_dev_v6a_gate.py`. None came from a test.

---

## 2. Finding by finding

**Notation.**
- "Test" means the test that fails on the pre-fix copy.
- "Verified" means an independent check I ran myself.
- Line numbers refer to the current `scripts/eval/orbit_test.py` unless a file is named.

| Finding | Fix | Test | Verified |
|---|---|---|---|
| **B-1** | `plan_registration` (lines 527-646): a value that is not finite, or a CI that is not finite on a metric that carries one, becomes a declared skip (`event_comparison_undefined` / `event_metric_undefined` / `ci_undefined` / `comparison_undefined`) with its reason. `validate_planned` (649) runs before any CSV or print (main, 929-944). `register` refuses only on a programming error. | `test_b1_an_undefined_event_metric…` ×4; `test_b1_numbers_are_validated_before_anything_is_shown` | My first-review reproductions now register 451 and 287 rows; they had refused all 465 and 505. On the real 11-14 dry run: 1,640 planned = the registered 1,639 (identical keys, 0 value mismatches) + 1 skip row. |
| **F-2** | Label floors are declared (lines 266, 289, 386). E3 has the same floor (425); there is no `n_pos = 0.0` from no labels. | `test_f2_e3_without_labels…`; the extended `test_score_sealed_…` | The first-review E3 case, called as `main` calls it, gives 0 E3 rows and 2 `event_below_label_floor` skips. The dry run now declares the previously silent `unit=unspecified` turbidity stratum (0 rows). |
| **F-4** | `side_table_precheck` (689), `lake_cache_precheck` (734) and `functional_precheck` (751) run before the claim (889-896). The events artefact and conformal file are loaded once, before the claim. | **None.** See R1. | All three pass on the real stores (side table `8ed6a309…`, 18 inputs; 45,790 look points ⊆ 50,330 cached; both looks' artefacts load and one development row predicts). All three refuse on a moved mtime, a missing lake point and an unloadable checkpoint. These were in-process negative checks; nothing on disk changed. |
| **F-5** | `testlook.py` pins `lake_cache` and `hydrolakes_manifest`, with `RUNS:` and `MANIFESTS:` roots. The lake-cache pre-check also guarantees that the look writes no cache entry. | `test_f5_f6_pins…` | Pins re-hashed (§1.2); top-up verified (§1.3). |
| **F-6** | `guard.environment_pin` / `verify_environment`, before the claim. | `test_f5_f6_pins…` | §1.5. N-6 residual. |
| **F-7** | `_install_handlers` (SIGTERM and SIGHUP raise SystemExit; SIGINT raises KeyboardInterrupt) runs before the claim. The claim runs with the signals blocked. The `try` opens immediately after, and the signals are unblocked inside it. | `test_b1_numbers_are_validated…` (checks the order in the source) | Read in the source (899-916). The dry run's `signal 15` shows the handler working. |
| **F-8** | `write_registration` blocks SIGINT, SIGTERM and SIGHUP for the whole write loop (660-674). | `test_f8_registration_is_not_cut_by_a_signal` | A SIGTERM sent after row 2 is handled after row 6. Residual: the F-8 tail, below. |
| **F-9** | O_EXCL `SCORING.lock`; `require_no_scores` is checked after the lock is taken (946-950). | `test_f9_f10_…` | Source read. A crashed lock is never taken over, which fails closed. |
| **F-10** | `proc_start` (from `/proc/<pid>/stat`, field 22) is recorded and checked in `open_claims` (`testlook.py`). | `test_f9_f10_…` | Field index checked. |
| **F-14** | Guarded prints (938-943). | `test_f14_…` | **Weak test:** it exercises `plan_registration` on empty frames, not `main`'s prints. The guards are simple and were read directly. |
| **F-15** | `power_flag` and `n_groups_pos` are in every event row's `extra`. | Inside `test_b1_…` | Yes. |
| **F-18** | A non-default `--n-boot` is refused unless `--dry-run-dev`; rescoring is covered (824-825). `n_boot` and the device are in `extra`; `ci_method` carries the actual B. | `test_f18_…`; `B=50` in the `test_b1` assertions | Yes. |
| **W-1** | `targets=` mirrors v1's `WQP_TARGETS` selection across partitions. `variables=` refuses a partial target selection unless `allow_partial`. | `test_targets_mode_equals_v1_minus_the_sidecars`; `test_a_partial_partition_selection_is_refused` | On real metadata (characteristic column only): chla → {chla, chla_corrected, chla_uncorrected}; turbidity → {fnu, ntru, ntu}; `variables=["chla"]` is refused. |
| **W-2** | Sample-level de-duplication. A sample is one station × date × variable × characteristic × unit with a sorted (value, censoring flag, DL) signature. Whole samples are kept or dropped, and the rule does not depend on row order. | `test_sample_level_dedupe…` | My first-review case now drops nothing, and A's daily median stays 7.0 in both site orders. |
| W-3 | Ruled by O10 (`orbit_round3_lead_rulings_02.md`, row `4cffb19ee396`): identical values only, which is what is implemented. | n/a | Consistent. |
| **W-4** | Missing columns raise. | `test_dedupe_raises_on_missing_columns` | Yes. |
| **W-5** | `DEFAULT_COLUMNS` is used unless `columns=` or `"all"` is given. | **None.** See R1. | Read in the source (`wqp_v2.py:237-240`). |
| **W-6** | The test pins `matchups.py` at `e8d7ec66…`. | The fix is the test itself, so it passes on the pre-fix code. | A mutation of a scratch copy of `matchups.py` makes the test fail; the file was then restored to `e8d7ec66…`. |

### 2.1 R1: the missing tests

**F-4.** Three cases, each of which must refuse:
- a moved mtime on one input (monkeypatch `WS.input_fingerprint`), which `side_table_precheck` must refuse;
- a look point missing from the lake cache, which `lake_cache_precheck` must refuse;
- an unloadable artefact, which `functional_precheck` must refuse.

**W-5.** `load_wqp_v2` returns only `DEFAULT_COLUMNS` and the de-duplication columns by default, and every column with `columns="all"`.

These tests change no frozen file.

---

## 3. Residual and new findings

**G-1 — Low–Medium (governance; required as R2).**
- `LEAD_RULINGS_ROUND3_20261207_part2_E1_correction.md` (`0363bf27…`) records the correction correctly.
- It does **not** name the supersession of protocol §9b item 8 or of R-06's `cell empty` row. A grep for "9b", "R-06", "cell empty", "event_track_run" and "supersed" finds nothing.
- Two records nonetheless state that it does: binding row `84843641c426` ("That file records the supersession …") and the `SKIP_METRIC` docstring in `orbit_test.py`.
- In substance, rules 1 and 3 of the file forbid both rows. The citation is still inaccurate, which is the R-01 class of defect.
- **Fix:** a dated 0444 addendum that makes the citation true. It needs no code change.

**N-1 — Low.** The functional pre-check loads the *other* look's artefacts without verifying their hashes (889-896).
- For `M2/test`, it unpickles the track-U `fitted_baselines.pkl` and `torch.load`s the five track-U checkpoints (`weights_only=False`). For `M2U/test`, it does the same with the main artefacts.
- None of these pass through `guard.verify_weights` first.
- A tampered pickle could run code in the look's process, which the file-based code hash cannot see. The pre-fix code never loaded these artefacts.
- The threat is deliberate tampering only.
- **Mitigation (R3):** 0444, plus a re-check of all 16 weight hashes immediately before each claim.
- **Code fix at the next regeneration:** call `verify_weights` on every artefact before `functional_precheck` loads it.

**N-2 — Info.** `register` and `plan_registration` default to `stratum_skips=None`.
- A caller that omits the argument silently loses the label-floor skips. `main` passes it (lines 929-931).
- **Suggestion:** make it a required keyword.

**N-3 — Info, to disclose in the look's report.**
- E3 now uses the 20-row floor. With fewer than 20 labelled rows, E3's counts appear only in the skip list (`n_rows`), not as rows.
- Protocol §12.1 says "counts + metrics if any positives". This is a reporting-format change under the E1 correction, not an analysis change.

**N-4 — Info.** Dry-run markers record the real experiment name (§1.6). This is cosmetic.

**N-5 — Low (operational; covered by R3).** The lake cache is pinned but still mode 0664.
- Any code that assigns a new point through the cache would rewrite it before the look, for example `scripts/train/orbit_tracks.py:60` or a v1 build path.
- That would break the pin, and the look would then refuse. This fails closed, but it blocks the look.
- Every other workstream and round-3 caller found uses `use_cache=False` or `lakes_readonly`.
- **Fix:** chmod the cache 0444 **now**.

**N-6 — Low.** `sympy` and `mpmath` are loaded but unpinned (§1.5). Add them to the pin at the next regeneration.

**F-8 tail — Info.**
- The old signal mask is restored before `lock.unlink()` and `mark_scored`.
- A signal that arrived during registration therefore ends the process after every row is written, but before `SCORED.json` exists.
- The look is still fully registered and further scoring is refused. The cost is cosmetic: a stale lock and a missing marker.

---

## 4. R3: the FREEZE runbook (lead)

1. **chmod 0444**:
   - the candidate;
   - all 16 artefacts of **both** looks;
   - the side table and its meta;
   - the 18 `wqp_discrete` inputs;
   - the lake cache and `manifests/hydrolakes.json`, now (N-5);
   - the 33 orbit-owned frozen files;
   - `orbit_protocol.md` and `orbit_split_v3.json`.

   The 25 shared files are already 0444 (O8).
2. **Immediately before each claim:**
   - re-verify all 16 weight hashes (covers N-1);
   - re-verify the data pins;
   - re-verify the environment.

   The look does the last two itself, before the claim.
3. **Freeze the conda env** until `M2/test` and `M2U/test` are sealed.
4. **No new file under the v1 globs.** The round-3 code correctly uses `orbitv3_*`, `orbit_v3/` and `configs/orbit_v3/`.
5. **Run the look** under `nohup`/`setsid`, with `PYTHONPYCACHEPREFIX=$(mktemp -d)`.
6. **The look's report states:**
   - N-3, the E3 floor;
   - P-1, zero by construction;
   - the E1 skip list.

---

## 5. wqp_v2 (not part of the v1 look)

- W-1, W-2, W-4 and W-6 are fixed, and their tests fail on the pre-fix copy, as W-6's does under mutation.
- W-5 is fixed, but it needs its test (R1).
- W-3 is ruled (O10).

`wqp_v2` is not in the look's closure or frozen set. With R1 done, it is **PASS** for consumers that opt in. O10's required dev_v6a counts are a round-3 item and outside this review.

---

## 6. Stability and evidence

**Stability.** Snapshot at 00:18 and again at the end: every reviewed file, the candidate, the lead texts and the four adhoc writers kept the same sha256. The real look was unclaimed throughout.

**Evidence.** All paths are under `/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/fr/`.

| File | Contents |
|---|---|
| `snap_start.txt` | sha256 of every file in scope at the start |
| `prefix_src/` | the rebuilt pre-fix `wqp_v2.py` and `test_wqp_v2.py` |
| `prefix/`, `current/` | the scratch trees |
| `prefix_run.txt`, `current_run.txt` | the pre-fix and current test runs |
| `probe_fix.py`, `probe_fix_out.json` | the pre-checks on the real stores, the environment coverage, and E1 on the 11-14 dry run |
| `repin2.py`, `repin2_out.json` | the re-hash of the 12 pins, 16 weights and 58 files |
| `lakecache_check2.py` | all 50,330 cache entries, and the 22 added points from exact coordinates |
| `f4_negative.py` | the F-4 refusals |
| `synth_e3_fixed.py` | the E3 case as `main` calls it |
| `realrepo_*.log` | the targeted test runs |
