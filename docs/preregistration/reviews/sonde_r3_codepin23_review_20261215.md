# Review: M1 SENTINEL-Sonde code-pin entry 23 (GBM-hourly scheduling: per-fold build cache and start-room rule)

**Date:** 2026-12-15. Every time below is UTC and comes from `date -u` during the check:
- the check started at 00:54:27Z;
- the entry-22-code run ran from 00:55:35Z to 00:55:46Z;
- the full suite ran from 00:55:57Z;
- the gates and the end-of-check pin comparison ended at 01:04:26Z;
- this file was written after that.

**Reviewer:** the independent Claude agent of the earlier M1 reviews. The check was read-only:
- no file was edited except this one;
- no registry row was written;
- nothing was fitted on data. All runs were CPU unit tests, including the real CPU booster fits of the `test_sonde_r3_gbm` synthetic world.
- **The cache directory:** I listed it (empty at 01:04Z); I read no payload.

**Entry under check:**
- `docs/preregistration/sonde_round3_codepin_23.md`, sha256 `520e5378…` (equal to `extra.file_sha256`);
- row `fb6356418f7d` (00:54:01Z);
- supersedes entry 22 (`10f7c00eebe3`), which is stamped `cb0a4019c163`.

**Lead text:** ruling `59ef15b99591` (`sonde_round3_lead_ruling_gbm_nondeterminism_20261214.md`, item 4) allows a code entry for the per-segment CPU build and the start-room rule, "scheduling only, not the fit", after a review and a stamp. The requirements given for this review are the three in the coordinator's request.

**Integrity:**
- The development gate passes on entry 23's 79 pins. Every executed `sentinel` module is pinned, and the snapshot gate passes.
- No sonde row follows entry 23.
- At 01:04Z all 45 code pins matched the disk.

**The pin diff (22 → 23):**
- **Code:** `scripts/train/sonde_r3_cv.py` (`c6175824…` → `ac8385ae…`) and `tests/test_sonde_r3_gbm_units.py` (`1e17e190…` → `dd4740b5…`); new: `tests/test_sonde_r3_gbm_sched.py`.
- **Unchanged:** data, dependency and external pins and the verify map, including `gbm_hourly.py` and `gbm_resume.py`.
- **The entry-22 driver** came from the run-log copy of lane 4 (`20261214T204030Z_f1_gbm_Q19_lane4_s3`), hash-verified.

## Verdict: **PASS**

| Requirement | Entry 23 | Evidence | Status |
|---|---|---|---|
| **The boosters' inputs are identical with and without the cache, compared by hash** | `phase_gbm` either builds the fold (`build` plus `load_hourly_extra`) and saves `{"b", "extra"}`, or loads it. Everything after that is unchanged: `HourlyFeatures`, `GBMHourly`, the per-unit path of entry 22. | `test_the_cache_leaves_every_booster_input_identical`:<ul><li>real CPU fits of one unit (temperature, lead 6, Q19), from the direct build and from the unpickled cache;</li><li>all **19 booster keys** and their parts are equal. They hash the feature matrix, labels, columns, params and seed;</li><li>the fit and early-stopping row arrays are equal.</li></ul>Boosters are not compared, as ruling 59ef15b99591 requires. | **Done** |
| **Keyed by fold, data and code hashes** | `gbm_cache_key` covers:<ul><li>the format;</li><li>the fold;</li><li>the folds sha;</li><li>the snapshot sha (from the F10 gate);</li><li>the hourly listing sha;</li><li>the governing code-pin row;</li><li>the sha of that row's full verify map;</li><li>the sha of 6 build-path files, the driver included.</li></ul> | **The pinned code:** the governing row and the verify sha together cover every pinned file. A new entry changes the row, and any changed pin breaks the guard first.<br>**The test:** every part changes the key, and a record whose key parts differ is refused. | **Done** |
| **Written atomically, refused on any mismatch** | **Writes:** under an exclusive `flock`, payload first and record last, each through `.tmp<pid>` and `os.replace`. Nothing is written if the key already exists or less than 150 GB is free.<br>**Reads:** under a shared lock. The record's key and parts, and the payload's size and sha256, must match, or the run stops (`SystemExit`). | **The tests:** written once; no `.tmp` left; a changed record is refused, and so is a one-bit change in the payload; the 150-GB floor holds.<br>**The gates either way:** `test_phase_gbm_builds_once_then_reads_the_cache` builds once, then reads the cache, with F10's gate and the folds-row check run both times, and identical rows, use and configuration. | **Done.** See note 1. |
| **Segments stay ≤ 2 h** | **The new rule:** `r3_start_clock` subclasses `gbm_resume.ProcessClock`, with the same `t0`. Only `need()` changes: 1.5 × the longest booster this process fitted (`proc.fitted`), or 40 min before its first.<br>**What stays:** `may_start` (elapsed + need ≤ 115 min), `may_predict` (≤ 105 min) and the per-round abort (`_Rounds`, 119 min, which reads the replaced clock). All are the stamped `gbm_resume` code. | **The test:** loaded times are ignored; the 115-min limit still refuses a start; the constants are ≤ 115, ≤ 120 and ≤ 105 min.<br>**Bound:** a fitting segment still ends by the 119-min abort. | **Done.** See note 2. |
| **Nothing else changed** | **The driver:** the cache functions, the clock, and `phase_gbm`'s gate, cache and clock lines.<br>**`test_sonde_r3_gbm_units.py`:** its fakes only, now carrying a clock, `folds.json`, the gates and a listing sha. Its assertions are unchanged; I checked by diff. | Full diffs against hash-verified entry-22 copies | **Nothing undeclared** |

**The tests fail on entry 22:** on the entry-22 driver, all 4 new tests fail (no cache constants or functions; no `r3_start_clock`).

**Full suite on entry 23:** all **168** round-3 tests pass, across 20 files (gbm_sched 4; the other 19 as at entry 22).

**Data scope:** the cached payload is a fold build, so it holds only `prepare_v2(blocks=("train","val"), roles=("train","val"))` data. `prepare_v2` refuses test blocks and test-role sites and asserts no reserved site.

## Notes (not blocking)

1. **Low: protect the cache better.** It lives on a shared mount (`RUN/gbm_build_cache` → `/shared/data03/bcheng/sentinel_sonde_r3/gbm_build_cache`, 1.5 TB free).
   - **Permissions:** the directory is `drwxrwsr-x`, group `root`: group-writable and world-readable.
   - **What the check can and cannot catch:** the payload's sha sits in a record in the same directory, so the check catches corruption but not someone rewriting both files. The payload is loaded with `pickle`.
   - **Fix:** make the directory 0700 and the files 0600, or keep each key's record (key and payload sha) under `RUN` in the project tree. The data are public, train/val-role only.
2. **Info: the new rule can start a long booster late.** Before any booster of its own, a process allows 40 min, even for a unit whose boosters took 61 min. A long booster started late is abandoned at the 119-min abort, which wastes GPU time but keeps the 2-h bound. The next segment starts with that booster first, so this cannot livelock.
3. **The known gap is outside this entry.** `predict_all` has no time budget; fold-1 segment 7 ran its forecast for more than 4 h. That breaks the amendment's "≤ 2 h per job" rule; the lead noted it and did not kill the run. A later entry should chunk the forecast with exit 75, or the lead should rule on it.
4. **Info: every new code-pin entry rebuilds the cache.** The key includes the governing row, so each new entry rebuilds once per fold.

**Reviewer artefacts** (scratchpad, not pinned): outputs in `rv23_results/`.
