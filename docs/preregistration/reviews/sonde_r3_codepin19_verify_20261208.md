# Verify: M1 SENTINEL-Sonde code-pin entries 18 (fold-free Chronos-2) and 19 (R1 and notes 1–2)

**Date:** 2026-12-08. Every time below is UTC and comes from `date -u` during the check:
- the check started at 22:34:55Z;
- the scratch tree was built at 22:41:44Z;
- the gate and the end-of-check pin comparison ran at 23:06:46Z, after the full suite;
- this file was written from 23:08:25Z.

**Reviewer:** the independent Claude agent of the earlier M1 reviews. The check was read-only:
- no file was edited except this one;
- no registry row was written;
- nothing was fitted.
- **Runs:** all of them were CPU unit runs on synthetic rows, in scratch copies. One also used the real Chronos-2 weights from the local cache, on synthetic data. No data file was read.
- **Metadata:** for the per-site Chronos files that M1 began writing during this check, I read metadata only (keys, row indices, dates, codepin row), never `qm` or `ym`.

**Entries under check:**
- **Entry 18:**
  - `docs/preregistration/sonde_round3_codepin_18.md`, sha256 `b138015c…` (equal to `extra.file_sha256`);
  - row `cb56a0ee018d` (21:45:44Z);
  - supersedes entry 17 (`8a870bcddd97`). Entry 17 was stamped `db6f4864eff1` at 21:42:58Z, with "R1 must be fixed before the first CV fit".
- **Entry 19:**
  - `docs/preregistration/sonde_round3_codepin_19.md`, sha256 `5cf4d6d6…` (equal);
  - row `1856406ea41a` (22:33:05Z);
  - supersedes entry 18.
- **The lead's terms for the fold-free mode:** properties (a)–(c), as the coordinator stated them. They match the docstring of `tests/test_sonde_r3_chronos_sites.py`. No separate lead document for this mode exists under `docs/`.

**Integrity:**
- The development gate passes on entry 19's 74 pins: 67 files, 2 dirs, 3 packages and 2 environment freezes. Every executed `sentinel` module is pinned.
- The snapshot gate still refuses (F10). No CV fit, no fold and no sonde row exist after entry 19.
- At 23:06:46Z all 41 code pins and all 67 verify files matched the disk.

**Baselines:** every entry-17 file was recovered and hash-verified:
- `train_hx.py` `8dbdbe29…` (unchanged in entry 18), `hx_data.py` `d2c541f0…` and `test_sonde_r3_prefetch.py` `68f70284…`, from my entry-17 scratch copies;
- the driver `740f85a2…`, from the e17 run-log copy.

**The pin diff:**
- **17 → 18:** the driver, `hx_data.py` and the new `test_sonde_r3_chronos_sites.py`.
- **18 → 19:**
  - `train_hx.py` and `test_sonde_r3_prefetch.py` changed;
  - new: `test_sonde_r3_resume.py` and `scripts/train/sonde_r3_r1_gpu_check.py`.
- **Unchanged in both:** dependency, data and external pins, and the verify map.

**Tests:** 4 threads, `nice -n 15`, one run at a time.

## Verdict: **PASS**

Everything requested holds. Two items, A1 and A2 below, must land before any Chronos assembly:
- They belong in the entry that pins the finalised IV snapshot. F10's gate (`snapshot_gate`) needs that entry before `--phase chronos` can run at all.
- Neither changes the per-site predictions now being written.

### Entry 18: fold-free Chronos-2 zero-shot

| Item | Entry 18 | Evidence | Status |
|---|---|---|---|
| **(a) A site's predictions are identical alone or in a fold run** | **`phase_chronos_sites`** (`sonde_r3_cv.py:315`) predicts each pool site once (`build_sites`, `:278`), on its own rows. They come from `train_rows`, the folds' per-site rule. The per-fold GPU phase is removed. **`chronos_h3.build_inputs`** builds every row's input from that row only. | **The developer's test:** M1's test passes for uni, multi and cov. Its fake pipeline uses only the means of the target rows and of the future covariates.<br>**My check** (`check_e18_chronos.py`) uses a fake pipeline whose output hashes every input element and count, with 5 sites and targets 0 and 2. Every site alone equals its rows inside the 5-site run, bitwise, in all three modes, with other chunk and batch sizes.<br>**The real Chronos-2 on CPU:** uni is bitwise. cov differs by at most 3.8e-6 when the batches mix sites (note 1). | **Done** |
| **(b) Nothing fold-derived enters** | **The build:** `build_sites` builds no folds and no tensors. `HXTensors` gets `SimpleNamespace(data=data)`, so `sd_floor` stays None and any standardised call would raise.<br>**The inputs:**<ul><li>the raw hourly context;</li><li>the hourly reference climatology;</li><li>the V24 window end;</li><li>`prod.gefs`;</li><li>observed weather;</li><li>coordinates.</li></ul>`prod.gefs` is the same call as in the fold build. Its bias map is fitted on reforecast against gridMET, weather only, and is fold-independent.<br>**Targets:** `hx_data.hourly_targets_raw` (`:378`) applies the label rule without standardisation. | **My check:**<ul><li>**Inputs:** the inputs from the fold-free `HXTensors` equal those from a fold-build `HXTensors` (a tensors object, two different folds' floors), element by element, NaN patterns and counts included, in all modes.</li><li>**Raw targets:** their mask equals `hourly_targets`' `yh_ok` exactly. Their values equal the raw hourly value exactly. The old back-transformed labels differ by ≤ 9.5e-7, which is rounding.</li><li>**Scoring:** the scorer uses the candidate's `ym` for every reference (`score_oof`), so the change of `ym` source moves no score.</li></ul> | **Done** |
| **(c) A fold's OOF rows are exactly the per-site files filtered** | **`assemble_oof`** (`:366`) places every file row at its out-of-fold position. It raises on a file row outside the fold, and when the rows covered fall short.<br>**`phase_chronos`** (`:721`) runs F10's gate and the folds-row check. It then takes the fold's rows with the same `train_rows` rule. | **M1's test passes.** In my check, the exact assembly equals a direct fold run over the same 504 rows, bitwise.<br>**Three malformed inputs are accepted silently:**<ul><li>a duplicated row in one file hides a missing row in another (1 row left empty);</li><li>a file whose rows carry another site's index (150 rows overwritten, 150 left empty);</li><li>a file of another mode or target (176 rows with its values).</li></ul>Well-formed files cannot do this: the production files checked below have unique rows, one site each, and the right mode and target. | **Done.** Hardening in A2. |
| **The diff (17 → 18)** | **What changed:**<ul><li>the driver: `build_sites`, `pool_sites`, `phase_chronos_sites`, `_chronos_cost`, `assemble_oof` and the new `phase_chronos`; the old per-fold GPU phase is removed; `--phase chronos_sites` is added;</li><li>`hx_data.py`: `hourly_targets_raw` only;</li><li>the new test file.</li></ul> | Full diffs against the hash-verified entry-17 copies | **One undeclared consequence: A1** |

### Entry 19: R1 (resume) and the re-check's notes 1–2

| Item | Entry 19 | Evidence | Status |
|---|---|---|---|
| **Each epoch's permutation comes from (seed, stage, epoch)** | `epoch_rng` (`train_hx.py:225`) = `default_rng([seed, stage, epoch])`, drawn at the start of every epoch (`:369`). The entry-17 stream is gone. | **My check** (`check_e19_epoch_rng.py`): in fits of 3 stage-1 epochs plus 4 stage-2 epochs (seeds 0 and 3), every epoch's rows equal `epoch_rng(seed, stage, epoch).permutation(n)[:epoch_rows]`. 30 (seed, stage, epoch) combinations give 30 distinct permutations. | **Done** |
| **`last.pt` saves and restores the torch, CUDA, numpy and Python RNG states** | `rng_state` (`:191`) is written with every `last.pt` (`:391`): torch CPU, the fit device's CUDA state, numpy's global state and Python's. `set_rng_state` (`:203`) restores them on resume (`:353`), after the stage seeding and model build, and moves CUDA-mapped tensors to the CPU. | **On CPU:** the entry loads with `torch.load(weights_only=True)`, has the keys numpy, python and torch (cuda is added on a GPU), and restores each stream exactly. **The CUDA path:** read in code, and exercised by M1's GPU run. | **Done** |
| **`test_sonde_r3_resume.py`: resumed = uninterrupted, bitwise, six arms; fails on entry 18** | **The six arms:** SONDE-HX, R-NH CMAL, LSTM-hourly, MF-LSTM-NWP, the TFT (micro-batch 2) and the RNN-ED.<br>**The stops:** a fake clock stops each call after one epoch through the real budget path. The global streams are reseeded before every call.<br>**The run:** 3 epochs × 6 batches, more than the look-ahead of 4.<br>**Compared:** batches in order, per-epoch losses, `last.pt` parameters, the optimiser moments and `best.pt`. | **Passes 6/6.**<br>**On entry-18 `train_hx.py`:** fails 6/6, each with "batch 6 differs", the first batch of epoch 2.<br>**Mutants:**<ul><li>with the restore removed, 5/6 fail, at the per-epoch losses. The RNN-ED passes: its dropout is inactive at 1 layer;</li><li>a torch-only restore, an epoch-blind generator and a no-op re-arm pass on CPU. Note 2 explains why.</li></ul> | **Done** |
| **The TFT's per-epoch cuDNN dropout re-arm; M1's GPU check** | `rearm_cudnn_dropout` (`:215`, called at `:370`) sets the CUDA generator to its own state at every epoch start. cuDNN then re-seeds its LSTM dropout state from the generator at the same points in an uninterrupted fit and a resumed one. The TFT has a 2-layer LSTM. | **What M1's check shows** (`runlog/r1_gpu_check_e19_A.json` and `_BC.json`; GPU 5, RTX 2080 Ti, torch 2.7.1, cuDNN 9.1; synthetic rows; read in full):<ul><li>**Production settings:** the five non-TFT arms are bitwise, rerun and resumed. A SONDE-HX mutant without the restore differs by 6.8e-3.</li><li>**The TFT:** rerun 2.7e-6; resumed 2.9e-5 and 0; without the re-arm 1.3e-2.</li><li>**Deterministic mode:** the non-TFT arms are bitwise. The TFT refuses to run there: `upsample_linear1d_backward_out_cuda` has no deterministic kernel. This is the authors' class, and the entry discloses it.</li><li>**A bare 2-layer cuDNN LSTM:** bitwise with the re-arm, 6.9e-2 without it.</li></ul>**My assessment:** the TFT's resumed gaps sit at the level of its own rerun variation, three orders of magnitude below the no-re-arm mutant. The JSONs were written after the pinned files' last change (22:26:53Z → 22:29:02Z and 22:29:42Z). | **Done.** See note 4. |
| **Note 1: the S5-2 test is longer; the refill mutant is caught** | **`test_sonde_r3_prefetch.py`:** now 2 epochs × 6 steps (look-ahead 4), 32 fit rows and 40 prediction rows. | **My `refill_front` mutant:** caught in 4/4 arms at the training-batch comparison (line 93). Under entry 17 it was caught only through predictions. | **Done** |
| **Note 2: the loader-thread guard catches planted draws** | **`test_no_random_draw_in_a_loader_thread`:** traps draws off the main thread through a 2-thread fit:<ul><li>numpy module functions, plus every method of a `default_rng` generator, the epoch's included;</li><li>torch functions and in-place tensor draws;</li><li>`F.dropout`;</li><li>Python `random`.</li></ul>It also runs the real `HXTensors.batch` in loader threads and finds the global streams unchanged. | **My planted draws** in production `train`'s loader job are all caught, deterministically:<ul><li>the epoch generator;</li><li>`np.random.random`;</li><li>`default_rng(0)`;</li><li>`torch.rand`;</li><li>`Tensor.normal_`;</li><li>`random.random`.</li></ul>The one draw it misses is from a module-level generator created before the guard (note 3). | **Done** |
| **The diff (18 → 19)** | **What changed:**<ul><li>`train_hx.py`: `import random`, `rng_state`, `set_rng_state`, `rearm_cudnn_dropout`, `epoch_rng`, the resume restore, the per-epoch generator and re-arm, `rng` in `last.pt`, and the docstring;</li><li>the prefetch test's sizes;</li><li>the new resume test;</li><li>the GPU check script.</li></ul> | Full diff against the hash-verified entry-18 `train_hx.py` | **Nothing undeclared** |

**Full suite on entry 19:** all **144** round-3 tests pass, across 16 files:
- templates 6, score 7, guard 18, ensemble 4, nets 9, cv 8;
- chronos 4, chronos_sites 5, padron 22, mf2lstm 11, gbm 12;
- review_fixes 5, sensor_mask 15, loss_exact 7, prefetch 4, resume 7.

**The per-site Chronos runs began during this check.**
- **Start:** `chronos_sites/` was created at 22:52Z. The events log records the lead's card instruction at about 22:57Z.
- **Files at about 23:07Z:** uni_t0 406, multi_t0 126, cov_t0 29.
- **Metadata check** (`qm` and `ym` not read): every file holds one site, named by its id, with unique (site, issue day) rows and the directory's mode and target. Every file's `codepin_row` is `1856406ea41a`. Issue dates run 2009-11-11 to 2023-09-23, so none is in WY2024–25.

## Required before any Chronos assembly (in the entry that pins the IV snapshot)

**A1 (Medium). Entry 18 dropped Chronos-2 from the §2.8 parity log.**
- **What changed:** entry 17's `phase_chronos` wrote `parity(b, fold, "chronos2_zs", mode, phase="predict", …)`, with the fold's row hashes and input hashes. Entry 18's two phases write none: the per-site phase has no fold, and the assembly calls no `parity`.
- **The rule:** amendment §2.8: "Per fold, a parity log records each model's row hashes, input hashes, configuration and GPU-hours".
- **Fix:** at assembly, write the fold's Chronos record for each mode and target. It should hold:
  - the assembled rows' hash and the folds sha;
  - the input hashes (`gefs_bc`, the same-sensor mask, the hourly listing);
  - the set of codepin rows in the per-site files;
  - the GPU minutes. These now sit in `chronos_sites/*/segments.jsonl` and, for the SIGTERM-capped segments, `segments_capped.jsonl`.

**A2 (Low–Medium). Bind the per-site files to their data and code, and harden `assemble_oof`.**
- **The gap:** the per-site runs predate the F10 finalisation, and the files carry no data hash. Nothing at assembly checks a file's codepin row, site, mode or target.
- **What makes current files sound:** the IV pull never rewrites a built site file (`do_site` returns `already_built`, and writes atomically). The older tier is pinned. So the files being written now are sound as long as the code does not change.
- **M1's own safeguard:** M1's events log (22:38:35Z) plans to recompute any site whose hourly table is newer than its Chronos file, or whose finalised-manifest sha differs.
- **Make it binding:**
  1. Record each site's hourly-parquet sha256 in its per-site file. Files written before this change need a stated mtime-and-manifest rule.
  2. At assembly, check each file against the finalised manifest; and check that its `codepin_row` is the governing row or one with identical Chronos-relevant pins.
  3. Check `site`, `mode` and `targets`.
  4. Reject duplicate (si, ti) rows.

## Notes (not blocking)

1. **The real Chronos-2's output depends slightly on how the batch is made up.** On CPU, uni is bitwise alone and in mixed batches. cov differs by at most 3.8e-6 (`check_e18_chronos_real.py`). This does not matter in the design: each site is predicted once, in its own batches, and every fold reuses that file. But (a) holds exactly only for the inputs, and a re-run that batched rows differently would not reproduce the numbers bit for bit.
2. **What the resume test cannot see:**
   - whether the permutation depends on the epoch: a generator ignoring the epoch passes, because both runs share it;
   - the numpy and Python restores: nothing in training draws from them;
   - the cuDNN re-arm: CPU only.

   My direct check, the code and M1's GPU check cover these three.
3. **The guard's blind spot.** It cannot trap a generator built before it is installed, such as a module-level `default_rng`. Static review remains the backstop. I found no such generator in the batch path.
4. **The TFT's "noise level" rests on few samples.** It is one rerun pair (2.7e-6) against resumed pairs of 2.9e-5 and 0. A few more uninterrupted pairs would fix its noise band. The GPU JSONs record no code hashes; their times are consistent with the pinned code.
5. **S-4 is now counted from three files:** the fit parity logs, `segments.jsonl` and `segments_capped.jsonl`.
6. **Not reviewed here.** M1 has staged a TFT-only `loader_threads = 0` for a later entry (events log, 22:38:35Z).

**Reviewer artefacts** (scratchpad, not pinned):
- `tools/check_e18_chronos.py`, `tools/check_e18_chronos_real.py`, `tools/check_e19_epoch_rng.py`, `tools/mut19.py`;
- outputs in `rv19_results/`;
- the scratch tree `rv19_tree/`.
