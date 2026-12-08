# Static re-check: M1 SENTINEL-Sonde code-pin entry 17 (lead rulings 05, S5-2: background batch loading)

**Date:** 2026-12-08 (UTC).

**Reviewer:** the independent Claude agent of the earlier M1 reviews. The re-check was read-only:
- no file was edited except this one;
- no registry row was written;
- nothing was fitted. Every run below is a CPU unit run on synthetic rows, and no data file was read.

**Entry under check:**
- `docs/preregistration/sonde_round3_codepin_17.md`, sha256 `dbf5b4ad…e268f` (equal to `extra.file_sha256`);
- registry row `8a870bcddd97` (12:57:26Z);
- it supersedes entry 16 (`221a43e40533`), stamped `fe31a113ebba`.

**Lead texts:**
- **Rulings 05:** `docs/preregistration/sonde_round3_lead_rulings_05.md`, sha256 `970c5903…`, equal to stamp row `bb979430427a` (`written_by` = lead).
- **Entry-16 stamp notes** (row `fe31a113ebba`): "fix comparator-table wording (median per-site CRPS skill) and pin the table read-only in the next entry."

**Integrity:**
- The development gate passes on entry 17's 74 pins: 67 files, 2 dirs, 3 packages and 2 environment freezes. Every executed `sentinel` module is pinned.
- No CV row and no fold exist, and the snapshot gate still refuses (F10). No sonde row follows entry 17 in the registry.
- At the end of the check (21:41Z), all 38 code pins and all 67 verify files still matched the disk.

**The entry-16 baseline:**
- `train_hx.py` comes from the code snapshot of run `20261208T075423Z_cv_smoke_cost_e16` and hashes to entry 16's pin (`40daf79c…`).
- `sonde_r3_codepin.py` is a copy hashing to entry 16's pin (`f0ba4b79…`).
- The comparator table is the `56518398…` version I reviewed for entry 16.
- Within the sonde code, the e16 and e17 run snapshots differ only in `train_hx.py`.

**Tests:** 4 threads, `nice -n 15`, one run at a time.

## Verdict: **PASS**

Every requested item holds, and nothing undeclared changed. Separately, there is one new finding, R1. It is pre-existing and outside the entry-17 diff. I recommend fixing it before the first CV fit. R1 is the one path by which a speed change, S5-2 included, can still move a fit's result.

| Item | Entry 17 | Evidence | Status |
|---|---|---|---|
| **S5-2 mechanism, every network arm** | **`train_hx.prefetch` (`:163`):**<ul><li>futures wait in a FIFO deque, at most 2 × threads ahead;</li><li>results leave by `popleft()` and `fut.result()`, so they come out in submission order;</li><li>the `jobs` iterator is advanced only by the consuming thread.</li></ul>**Where it is used:**<ul><li>every batch built in `train`, each step with its micro-batches (`:322`);</li><li>`evaluate_loss`, for early stopping and the S3-2 stage choice (`:222`);</li><li>`predict` (`:362`).</li></ul>`HXTrainConfig.loader_threads = 2` (`:75`). | Code read in full. `loader_threads` occurs nowhere else in the repository, so no arm overrides it. All 16 configurations of the six trained arms get it equally. GBM and Chronos build no training batches. | **Done** |
| **Bitwise test (4 arms)** | `tests/test_sonde_r3_prefetch.py` runs `train` (1 epoch, 4 steps) and `predict` with 0 and with 2 loader threads. The arms are SONDE-HX (multi-term loss), R-NH CMAL, the Padrón RNN-ED (own loss, `yh_path`) and the TFT (micro-batch 2). | **Checked bitwise:**<ul><li>each step's batch list, in order (a spy on `accumulate`, deep copies, NaN-aware equality, micro-batches included);</li><li>the epoch's train and early-stopping losses, exactly;</li><li>every `last.pt` parameter, via `torch.equal`;</li><li>every prediction array.</li></ul>Passes 4/4. On entry-16 code it fails 4/4 (`HXTrainConfig` has no `loader_threads`). | **Done** |
| **The test fails if the loader reorders or drops a batch** | Thirteen order or drop mutants, each active only with threads > 0 (table below) | **12/13 caught**, each in every arm it affects. The one miss, `es_reverse`, left the early-stopping loss bitwise identical, so no result changed. | **Done.** See note 1. |
| **Seeds and RNG streams cannot interleave across threads** | **Static check, the RNGs in the loop:**<ul><li>the numpy permutation is drawn when `_batches` is first advanced, inside `prefetch` on the consuming thread;</li><li>the seeded early-stopping cap is drawn on the main thread, before the loop;</li><li>torch's generator (dropout) is used only inside model calls, which run on the main thread.</li></ul>**Static check, the loader functions:** they call only `hxt.batch`. Its call graph has no random draw and imports neither `random` nor torch:<ul><li>`HXTensors.batch` and the helpers it calls (`hindcast_extra`, `forecast_forcing`, `hourly_targets`, `daily_targets`, `target_path`, `_clim_at`, `_month_of_day`);</li><li>`V2Tensors.batch`, `usable` and `prep.clim_usable` / `window_end`;</li><li>`templates`.</li></ul>**Shared state:** the only shared mutable state is the entry-16 month cache. It is fully built before it is assigned, each caller uses its own copy, and the values are deterministic. One executor at a time: each is joined before the next starts. | **My dynamic check** (`check_e17_prefetch.py`, part B; no data):<ul><li>the permutation generator advances only on the main thread, and batches are built on workers;</li><li>the real `HXTensors` hourly batch code ran on a synthetic `HXHourly` with fake daily tensors, through `prefetch` with 2 and 3 threads, the month cache reset each time, and traps that raise on any numpy, torch or `random` draw off the main thread. No trap fired, and all 12 batches were bitwise equal in each of 6 runs;</li><li>month-cache hammer: 40 rounds × 64 concurrent calls on 4 threads, 0 mismatches.</li></ul> | **Done.** See note 2. |
| **My own equivalence run** | Part A of `check_e17_prefetch.py`: <ul><li>all six trained arms in 8 configurations: SONDE-HX with and without micro-batches; R-NH CMAL and quantile; LSTM-hourly; TFT (micro-batches, Adam); RNN-ED; MF-LSTM-NWP;</li><li>2 epochs of 8 steps, so the refill path runs in training;</li><li>3 early-stopping chunks and 8 prediction chunks;</li><li>loader threads 1, 2 and 3, each against 0.</li></ul> | Bitwise equal in all 24 comparisons: every per-step batch and loss, both epochs' train and early-stopping losses, `last.pt`, `best.pt` and the predictions | **Done** |
| **Comparator table** | **The only change** is the CRPS line: "the median per-site CRPS skill (the confirmatory statistic of §2.3) against every compared reference, worst case binding (§2.7). Pooled skill enters only through §2.3's same-sign rule."<br>**Read-only and pinned:** mode 0444; pinned in entry 17's data (`b84aab60…`) and verify map; the gate checks it. | **Matches amendment §2.3:** the statistic is the median per-site CRPS skill against each reference separately.<br>**Matches `score_h3`:** `median_site_skill`; the pooled point estimate and CI; `variable_passes` requires every pooled point > 0.<br>This settles both entry-16 stamp notes. | **Done.** See note 4. |
| **The diff: nothing else changed** | **Code:**<ul><li>`train_hx.py`: imports, the `loader_threads` field, `prefetch`, the three call sites and the docstring;</li><li>`sonde_r3_codepin.py`: one data pin, the table;</li><li>the new test.</li></ul>**Pins:**<ul><li>58 dependency pins and 6 external pins unchanged;</li><li>data +1 and verify +1 (the table);</li><li>the environment freezes unchanged, and they pass;</li><li>the driver unchanged (`740f85a2…`).</li></ul> | Full diffs against hash-verified entry-16 copies; the e16 and e17 run snapshots | **Nothing undeclared** |

**Mutants of the loader** (`tools/mut17.py` in my scratch tree; each changes `train_hx.py` only when threads > 0):

| Mutant | Arms failing | Caught by |
|---|---|---|
| `lifo`: newest batch first | 4/4 | batch order |
| `refill_front`: a refilled job jumps the queue | 4/4 | predictions: the test's 4 training steps never refill (note 1) |
| `swap12`: first two batches swapped | 4/4 | batch order |
| `completion_order`: yield as completed (3 runs) | 4/4 in each run | batch order in 6 of 12 arm-runs, predictions in the other 6 |
| `drop_first` / `drop_last` | 4/4 / 4/4 | batch count |
| `train_reverse` / `train_drop_last` (training only) | 4/4 / 4/4 | batch order / batch count |
| `es_drop_last` (early stopping only) | 4/4 | early-stopping loss |
| `pred_reverse` / `pred_drop_last` | 4/4 / 4/4 | predictions |
| `micro_reverse`: micro-batch order within a step | 1/4: the TFT, the only arm with 2 micro-batches | batch order |
| `es_reverse`: early-stopping chunks reversed | 0/4 | not caught: the loss came out bitwise identical, so no result changed |

**Two RNG probes**, not loader bugs, measure what the test can see:
- **`rng_np_in_thread`** (a draw from the epoch's numpy generator inside the builder): caught in 2/4, 3/4 and 1/4 arms over three runs;
- **`rng_torch_in_thread`**: caught in 3/4 and 4/4 arms over two runs.

**Full suite on entry 17:** all **132** round-3 tests pass:
- templates 6, score 7, guard 18, ensemble 4, nets 9;
- cv 8, chronos 4, padron 22, mf2lstm 11, gbm 12;
- review_fixes 5, sensor_mask 15, loss_exact 7, prefetch 4.

## New finding (pre-existing, not in the entry-17 diff)

**R1 (Medium). A fit that stops on its budget and resumes does not reproduce the uninterrupted fit.**
- **Where:** `train_hx.train`.
  - **The permutation stream:** an uninterrupted fit draws every epoch's permutation from one stream, `default_rng(seed + 1000·stage)` (`:290`). A fit that resumes from `last.pt` restarts it as `default_rng(seed + 1000·stage + epoch)` (`:306`).
  - **The dropout stream:** `torch.manual_seed(seed + 1000·stage)` (`:289`) runs on every call, so after a resume dropout restarts from the start-of-stage state.
  - **Not saved:** `last.pt` holds neither generator's state.
- **Effect:** I ran `check_e17_resume.py` (synthetic, CPU) on a 3-epoch SONDE-HX fit stopped after epoch 1 and resumed. Its epoch-2 and epoch-3 batches differ from the uninterrupted fit, and so do its final parameters.
- **Why it matters now:**
  - CV fits stop on a 95-minute wall-clock budget and resume (`sonde_r3_cv.py:363–372`; amendment: ≤ 2 h per job, exit 75 and re-launch).
  - Where a fit stops therefore depends on wall time. S5-2 changes wall time, and so does other load on the GPU.
  - So a fit's result is not a function of its seed. This includes the fold-1 fits behind the S-1 stop rule.
  - No cuDNN determinism is set, so GPU fits are not bitwise reproducible in any case. But R1 is larger: a different permutation and dropout stream, which amounts to seed-level variation, not rounding.
  - It is not a bias. Every arm uses the same mechanism, and each fit is still a valid seeded run.
- **Fix:** cheap, before the first CV fit.
  1. Derive each epoch's permutation from (seed, stage, epoch) on both paths, or save and restore `rng.bit_generator.state`.
  2. Save the torch CPU and CUDA RNG states in `last.pt` and restore them, or reseed per epoch on both paths.
  3. Add a CPU test: an uninterrupted fit and a stopped-and-resumed fit must give bitwise-equal parameters.

## Notes (not blocking)

1. **Low. The test's training never refills the loader.** It has exactly as many steps as the look-ahead (4 = 2 × 2 threads). Prediction (8 chunks) covers the refill path, and `refill_front` was caught only there. Batch 2 and a second epoch would also cover refills in training and the second epoch's permutation. My Part A does both.
2. **Low. "No random draw in a loader thread" rests on the code's structure and a docstring, not a test.** If a future batch builder drew from a shared generator, the bitwise test would catch it only by chance: the probes above missed it in half or more of the arms in some runs. A deterministic guard would run one prefetch epoch with numpy, torch and `random` draws trapped off the main thread, as in my Part B.
3. **Info. Per-step losses.** The test compares the epoch's mean train loss, not per-step losses. Those follow from bitwise batches and parameters, and my run compares them directly: all equal.
4. **Info. The table's pooled-skill sentence.** "Pooled skill enters only through §2.3's same-sign rule" follows my own entry-16 wording. §2.3 also requires the pooled, row-weighted skill to be reported with equal prominence. That reporting duty is unaffected, and `score_h3` returns the pooled point estimate and CI. No change is needed.
5. **Info. CPU versus GPU.** The test runs on CPU. On GPU, prefetch leaves every model input bitwise unchanged, and it does not change the GPU kernels' own run-to-run variation.
6. **Info. The saving is not checked here.** S5-2 also asks M1 to re-measure and report the saving. The cost smoke `20261208T125732Z_cv_smoke_cost_e17` ran on entry 17's code and logs step times per arm. The report itself is M1's.

**Reviewer artefacts** (scratchpad, not pinned): `tools/check_e17_prefetch.py`, `tools/mut17.py`, `tools/check_e17_resume.py`, and the per-run outputs in `rv17_results/`.
