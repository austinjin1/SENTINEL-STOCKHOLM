# Review: M1 SENTINEL-Sonde code-pin entry 24 (chunked, resumable GBM-hourly forecast)

**Date:** 2026-12-15. Every time below is UTC and comes from `date -u` during the check:
- the check started at 01:19:54Z;
- the entry-23-code run ran from 01:21:44Z to 01:21:58Z;
- the gates and the end-of-check pin comparison ended at 01:30:06Z, after the full suite;
- this file was written from 01:30:16Z.

**Reviewer:** the independent Claude agent of the earlier M1 reviews. The check was read-only:
- no file was edited except this one;
- no registry row was written;
- nothing was fitted on data. All runs were CPU unit tests, including the real CPU fit of one synthetic unit.
- **What was read for timing:** the fold-1 segment-7 log (`runlog/20261214T204748Z_f1_gbm_Q19_s7/stdout.log`) and that process's GPU-hours registry row. No score was read.

**Entry under check:**
- `docs/preregistration/sonde_round3_codepin_24.md`, sha256 `29f7960f…` (equal to `extra.file_sha256`);
- row `45b5e760735b` (01:19:45Z);
- supersedes entry 23 (`fb6356418f7d`), which is stamped `061a3154f2ab`. That stamp approves a chunked, resumable forecast for folds 2 and 3.

**Lead requirements:**
1. Each chunk takes ≤ 2 h.
2. The output is byte-identical to a single-pass predict on the same boosters, tested on a small fold with fakes and on one real unit.

**Integrity:**
- The development gate passes on entry 24's 79 pins. Every executed `sentinel` module is pinned, and the snapshot gate passes.
- At 01:30Z all 46 code pins matched the disk.

**The pin diff (23 → 24):**
- **Code:** `scripts/train/sonde_r3_cv.py` (`ac8385ae…` → `07a33406…`) and the new `tests/test_sonde_r3_gbm_chunks.py`.
- **Unchanged:** every other pin.
- **The entry-23 driver** came from the run-log copy `20261215T011105Z_f2_gbm_Q19_s16`, hash-verified.

**Rows after entry 24:** three `sonde_r3/s1` rows (01:27:34Z) followed entry 24, with `codepin_row` = `45b5e760735b` and `pre_review` set. I read only that metadata.
- `phase_s1` and everything before the forecast are unchanged by entry 24.
- The fold-1 GBM out-of-fold file came from the earlier single-pass predict.
- So entry 24's change does not touch the S-1 inputs.

## Verdict: **PASS**

The forecast is correct and bounded. Note 1 is a cost and progress issue the lead should weigh before folds 2 and 3.

| Item | Entry 24 | Evidence | Status |
|---|---|---|---|
| **Byte-identical to one pass** | `gbm_predict_chunked` splits the out-of-fold rows into 100,000-row chunks, in order, and concatenates them. Each chunk is `predict_all(chunk rows)`. | **Why it holds:** `predict_all` is row-wise.<ul><li>`features.rows` only validates;</li><li>each unit's `predict` builds `table` in internal 200,000-row blocks and calls `Booster.predict`, row by row on the CPU;</li><li>the quantiles are sorted within a row;</li><li>no batch statistic and no categorical column exist; I checked `table`.</li></ul>**The tests:** a row-wise fake (1,003 rows, 11 chunks of 97) gives `tobytes()` equal to one pass. One real CPU-fitted unit (temperature, lead 6) predicted in 7 chunks gives `tobytes()` equal too. | **Done.** See note 3. |
| **Each chunk ≤ 2 h, each segment ≤ 2 h** | **Before each new chunk:**<ul><li>`proc.require_room`, the stamped 105-min latest forecast start;</li><li>elapsed + need ≤ 115 min, where need = 1.5 × the longest chunk so far, or 30 min before the first.</li></ul>Otherwise `ProcessBudgetReached`, which exits 75. | **Fold-1 timing:** 1,216,603 rows took 3 h 03 min (17:16:30 to 20:19:10 local), about 15 min per 100,000 rows. A chunk is therefore far below 2 h, and the 30-min first allowance is about 2× a chunk.<br>**The test:** a chunk that would cross 115 min is refused, and `require_room` runs before every chunk. | **Done.** See note 1. |
| **Resumable and refused on mismatch** | **Each chunk** is written atomically: the `.npy` first, then a record with start, stop, row sha, store booster sha and array sha.<br>**A saved chunk is reused only if** its rows, boosters, bounds and array sha all match; otherwise `SystemExit`. A chunk with no record is recomputed.<br>**The output:** the same out-of-fold file as before, and the chunk directory is removed afterwards. | **The tests:** after a budget exit, a resume computes only the 3 missing chunks, and the result is byte-identical. Other boosters, other rows and a changed array are each refused. | **Done.** See note 2. |
| **The tests fail on entry 23** | `tests/test_sonde_r3_gbm_chunks.py` (4 tests) | On the entry-23 driver, 4/4 fail (no `gbm_predict_chunked`, no `GBM_PREDICT_FIRST_S`) | **Done** |
| **Nothing else changed** | `GBM_PREDICT_CHUNK_ROWS`, `GBM_PREDICT_FIRST_S`, `gbm_store_sha`, `gbm_predict_chunked`, and the forecast lines of `phase_gbm`. The one `require_room` call moved into the chunk loop. | Full diff against the hash-verified entry-23 copy | **Nothing undeclared** |

**Full suite on entry 24:** all **172** round-3 tests pass, across 21 files (gbm_chunks 4; the other 20 as at entry 23).

## Notes (not blocking)

1. **Medium (cost and progress): about two chunks per forecast segment.** Each forecast segment first loads every unit through `fit_var_lead`. Fold-1 segment 7 had 0 boosters fitted and 285 loaded, and loading took about 71 min (16:05:40 to 17:16:30 local), because booster keys hash the fit and ES feature matrices.
   - **The arithmetic:** with the entry-23 build cache, a segment reaches the forecast at about 75–80 min. It then has room for about two 15-min chunks before the 105- and 115-min limits.
   - **The cost:** about 7 segments for 13 chunks, roughly 12–13 GPU-h held per fold and configuration, against 4.5 h for fold 1's single pass. The GPU sits idle during loading and forecasting.
   - **The livelock risk:** without the cache (the 150-GB floor, a write failure, or a rebuild in a fresh-key segment), the build takes about 16 min. The segment then reaches 87 min or more and fits no chunk, since 87 + 30 > 115. That is harmless once (that segment writes the cache), but if the cache can never be written, the segments loop forever.
   - **Suggested fix:** a zero-progress stop. A forecast segment that writes no chunk should stop and report instead of relaunching. Also consider a forecast-only load that avoids recomputing the 285 booster keys, or not holding a GPU during the forecast. The lead should weigh the cost against S-4.
2. **Low (operational): the booster sha covers more than Q19's boosters.** `gbm_store_sha` hashes every booster record in the fold store, and the store holds all configurations' boosters under each `variable/lead` directory. If LS boosters were fitted into the same store between two segments of a Q19 forecast, the saved chunks would be refused (`SystemExit`), which needs a manual reset. It fails safe, not silently. Scoping the sha to the boosters `predict_all` reads for this configuration would avoid that.
3. **Low: a cheap production-scale byte check is available now.** The real-unit test is small, so it never crosses `table`'s internal 200,000-row blocks. Production chunks (100,000) and the single pass (7 blocks of 200,000) block the rows differently. I argued row-wise identity from the code above. Fold 1 already has a single-pass out-of-fold file (1,216,603 rows), so computing a few chunks with entry-24 code on fold 1's boosters and comparing bytes would confirm it at scale.

**Reviewer artefacts** (scratchpad, not pinned): outputs in `rv24_results/`.
