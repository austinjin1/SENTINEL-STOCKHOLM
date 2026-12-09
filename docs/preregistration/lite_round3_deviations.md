# SENTINEL-Lite (M7), entry 23 (project Round 3): deviations log

**Opened by:** M7, 2026-12-07 23:59 EST (`date` read immediately before writing: Mon 07 Dec 2026 11:59:02 PM EST),
at the lead's request.

**Rules.**
- This is a new file. It is append-only: new entries are added below, and existing entries are never edited.
- Stamped files (entry 23 `bcaa0796…`, the TF25 lock `94e7c04c…`, the novelty check `74a5f160…`) are not changed by
  anything here.

**Sources of every time.** Times come from `date` output, file mtimes (`stat`), chain status files and registry row
timestamps, as cited in each entry.

---

## D23-1. A bookkeeping bug stopped the first `r3dec_cf_mt` seed-0 fit after training (fixed in code-pin entry 03)

**What happened.**
- `scripts/train/lite_r3dec_train.py` (code-pin entries 01 and 02) trained seed 0 for 40 epochs.
- It saved `model_seed0.pt` (file mtime **22:59:13 EST**).
- It then raised `KeyError: 'epoch'` in `fit.loss_event`. I had called that function with a malformed record; `fit.train`
  already records loss events in `info["loss_events"]`, at `fit.py:514`.
- The registry row was never written. The chain status shows `fit seed 0 FAILED exit 1` at **22:59:15 EST**.
- The same malformed call was present, not yet executed, in the WaterMAE fit stage.

**Action.**
- The checkpoint was renamed `model_seed0.orphan_keyerror_20261207-2259.pt` (sha256 `40b5ea86bed7e196…`). It is kept,
  never used, and has no registry row.
- The call was replaced by `info.get("loss_events", [])` in both scripts.
- **Code-pin entry 03** was registered: JSON mtime 23:00:46 EST; row `d29f54644ae1`; sha256 `b26fc24a…ce81`.
- Seed 0 was retrained under pin 03 in chain 2: `r3dec_cf_mt_s0 ok` at 23:18:49 EST, row `8517918998ee`.
- An incident record was written at 23:01:20 EST: `sentinel_runs/lite/r3dec_cf_mt/INCIDENT_20261207.json`.

**Effect.** No validation number existed. No row was superseded.

## D23-2. WaterMAE pretraining chunk 1 refused to start during the registration of pin 03 (a race)

**What happened.** The chunk-1 process looked up the newest code-pin entry before pin 03's JSON existed.
- Its log last wrote at **23:00:31 EST**. The pin-03 JSON was written at **23:00:46 EST**, after about 30 s of
  hashing data files.
- The process found entry 02 and correctly refused, because the two files fixed under D23-1 differed from entry 02.

**Effect.** No GPU step ran, and no checkpoint or `GATE_FAILED` file was written. The corpus stage had completed at
23:00:19 EST (row `1dd2329a595b`) and is unaffected.

**Action.** Chunk 1 was rerun in chain 2, then chain 3.

**Lesson.** A code-pin entry is registered while no stage can start. That rule was applied under D23-3.

## D23-3. Lead CPU rule (4 threads per Python process): code-pin entry 04 and chain 3

**Change of code.**
- `lite_r3dec_train.py` and `lite_r3dec_wmae.py` called `runner.cpu_threads(6)`, which hard-sets `torch.set_num_threads(6)`.
- To meet the lead's rule they now call `cpu_threads(4)`.
- `lite_r3dec_codepin.py` sets the four thread variables to 4.
- The three files have mtime **23:56:53 EST**.

**Procedure** (no stage was allowed to start in the window):
- The chain-2 driver was stopped at **23:56:36 EST**, between stages.
- The running seed-2 fit (pin 03) was left to finish.
- **Code-pin entry 04** was registered under `nice -n 10`: JSON mtime 23:57:48 EST; row `47d439c16d81`; sha256
  `13d28447…3817`. It differs from 03 in exactly those three scripts.
- Chain 3 started at **23:58:02 EST** under pin 04, with all four thread variables exported.

**Effect.** cf_mt seeds 0–2 ran under pin 03 with the old thread cap; every later stage runs under pin 04. Rows
record the entry they ran under.

## D23-4. A brief edit of a file pinned by the stamped entry 23, reverted byte for byte

**What happened.**
- The thread-cap patch of D23-3 also edited `scripts/data/build_lite_tf25.py`. Its thread defaults were changed from
  6 to 4, plus `NUMEXPR_NUM_THREADS`.
- That file is pinned by entry 23 §23.12 and by the TF25 lock's `code_sha256`, at sha256 `c0516d59437c4a72…090334b`.
- It was editable because M7 code had been left out of the 0444 list.

**Timeline:**
- **Edited at about 23:56:53 EST**, in the same command as the three D23-3 files; their mtime is 23:56:53.
- **Reverted at 23:57:04 EST** (`stat` mtime of the reverted file). The duration was about 11 seconds.
- After the revert, sha256 is **`c0516d59437c4a721c4c75b588c952a03f5190dec4024a1fbbf2b0079090334b`**, identical to the
  stamped value. `sentinel/models/litev2/tf25.py` was never touched and remains `994b253a…`.

**Effect: none.**
- No process read, imported or verified the file during those 11 seconds. No stage started between 23:56:36 and
  23:58:02 EST. The running seed-2 fit had loaded its code at start and does not read this script.
- The file is not in any code-pin entry's changed set: entry 04 lists it unchanged at `c0516d59…`.

**Action.**
- The lead verified both hashes and set `scripts/data/build_lite_tf25.py` and `sentinel/models/litev2/tf25.py` to 0444.
- **M7's rule from now on:** before any in-place edit, the file is checked against entry 23 §23.12 and the TF25 lock.
  A file pinned there is never edited.

## D23-5. Two times written without reading `date`, corrected in place before anything cited them

- `docs/plans/round3/M7_cache_deletion_record_20261207.md`. Its header first said "17:36 EST". The real window was
  17:33:35–17:34:15 EST.
- `docs/plans/round3/M7_lists_for_lead_20261207.md`. Its header first said "22:49". `date` read 22:50:03.

Both were corrected, with the correction named in the file, before any record cited them.

## D23-6. The first S10 TabPFN refit run died on start-up (pin 06), and its launcher logged a wrong exit code

*Appended 2026-12-08 00:42 EST (`date`: Tue 08 Dec 2026 12:42:34 AM EST).*

**What happened.**
- `scripts/train/lite_r3dec_s10_check.py` (pin 06) was launched at 00:29:19 EST and took GPU 5.
- It died at 00:38:47 EST (log mtime), with `ImportError: cannot import name '_is_pandas_df' from
  'sklearn.utils.validation'`.
- **Cause, M7's bug:** `package_fingerprint()` ran `import tabpfn` directly, before the project loader
  `chemtox.tabpfn_model.load_tabpfn()` applied its sklearn compatibility shim. The original S10 fit always imported
  TabPFN through that loader.
- No TabPFN fit ran and no registry row was written.
- **Second bug, also M7's:** the launcher wrote `exit $?` after a `$(date …)` substitution, so the status file
  recorded date's exit code, "exit 0", at 00:38:48. A correction line was appended to that status file at 00:41:44 EST.

**Action.**
- The fingerprint now uses `importlib.metadata`, so tabpfn is not imported before the loader.
- Per the lead's correction of 2026-12-08, the reproduction runs at the **original 6 threads**.
- Both changes are in pin 08 (D23-7).
- The rerun launcher captures `rc=$?` on its own line.
- The rerun started at 00:41:44 EST on GPU 5.

## D23-7. Code-pin entry 07 was registered as a no-op, with a purpose text describing changes that were never applied

**What happened.**
- At 00:39:46 EST I ran one shell command to patch the S10 script and then register pin 07.
- The patch was a Python heredoc that asserts every replacement before writing. It stopped on a docstring mismatch
  and wrote nothing.
- The code-pin registration was on a new line, not chained with `&&`, so it ran anyway.
- **Pin 07** was written at 00:40:23 EST (row `e0f09798a0a6`, sha256 `1baf4c12…af50`). It is **byte-identical in its
  file map to pin 06**, but its `purpose` text describes the S10 changes as made.

**Action.**
- The patch was redone with exact strings, and registration was chained with `&&` behind a check that the file had
  actually changed.
- **Pin 08** was written at 00:41:30 EST (row `717f3571ce4d`, sha256 `c7fd4975…21d7`). It differs from 07 in exactly
  `scripts/train/lite_r3dec_s10_check.py`, and its purpose text names 07 as a superseded no-op.
- Pin 07 is kept as registered, not edited.

**Effect: none.** No run used pin 07. Between 00:40:23 and 00:41:30 no stage started: WaterMAE seed 2 had verified
pin 06 at 00:38:16 and the evaluation had not begun. The S10 rerun started at 00:41:44 and verified pin 08.

**Rule adopted.** Every patch-then-register command is chained with `&&` behind a changed-file check.

## D23-8. The WaterMAE parity control also uses the 98 parity features; entry 23 §23.5 names only the 16 components

*Appended 2026-12-08 01:04 EST (`date`: Tue 08 Dec 2026 01:04:32 AM EST).*

**What the amendment says.** §23.5, Controls: "A GBM on 16 principal components of the self-supervised embedding
(parity control)."

**What ran.**
- `stage_eval` of `scripts/train/lite_r3dec_wmae.py` calls `tabular.fit_predict_stacked`. The evaluation verified
  pin 08.
- That function fits the S6 parity model set on the 98 parity features **plus** 16 principal components of the
  pooled self-supervised embedding. This is the S11 recipe, with the SSL encoder in place of the supervised one.
- The rows say so in `extra.role`: national validation `6b92e236fa1c`, `414d30f7fd96`, `5dfdae12b77b`;
  `val_p2` `67118480ff6e`.

**Effect.**
- No GBM was fitted on the 16 components alone.
- The control as run answers "do the SSL features add to the parity GBM?". The comparison rows are S6
  (`8f2aa0c7c3db`, `a7896aa6f085`, `8af3c28b802e`) and S11 (`d5cf37cc98b6`, `cc3209992dd3`, `1257bd49c7a6`).
- It does not answer "do the SSL features alone carry the signal?".
- The arm failed gate 2 (rows `a74ee48d9633`, `9767b279c3d8`, `1a2dbc8c1ca6`; decision `fed27a7e7f1d`), so the
  control has no gain to attribute.
- Nothing is rerun without the lead's word.

## D23-9. Disclosure (not a deviation): WaterMAE pretraining finished in chunk 1, and chunk 2 trained no step

- **The schedule.** `sentinel/models/litev2/wmae.py` has been pinned since entry 02. It sets a 20,000-step cap,
  batch 64, a cosine schedule to the cap, and a 1.45 h time cap per chunk.
- **Chunk 1** verified pin 04 and ran from 00:00 to 00:22 EST on 2026-12-08. It reached step 20,000 in 21.4 min
  (`pretrain_chunk1.json`), about 39 passes over 32,468 chips. Gate 1 passed with ratio 0.271 (row `94e9a2150403`).
- **Chunk 2** ran from 00:22 to 00:23 EST. It found the cap already reached and trained nothing. It re-measured the
  same weights and wrote `wmae_student.pt`.
- **Chunk 2's row** `1647817c5eaa` repeats chunk 1's ratio. It is not a second training measurement.
- **GPU time.** Pretraining used about 0.36 GPU-h. The amendment allowed at most 2 × 1.5 h.
- **What this limits.** The gate-2 result holds for this 20,000-step pretraining only. A longer pretraining was not
  tested.

## D23-10. The consistency check of the parity control failed: the CPU refit of the 98-feature version missed its GPU-embedding rows in 4 of 7 cells

*Appended 2026-12-08 01:24 EST (`date`: Tue 08 Dec 2026 01:24:22 AM EST).*

**What happened.**
- `scripts/train/lite_r3dec_wmae_pc16.py` (pin 10) ran on the CPU from 01:16 to 01:22 EST, per the lead's message of
  2026-12-08 (CPU, nice 10, 4 threads).
  - It recomputed the self-supervised embedding on the CPU.
  - It registered the stamped §23.5 form (a GBM on the 16 components only).
- As a consistency check (its docstring: "not a gate"), it refitted the 98-feature version on the CPU embedding. It
  compared the result with the registered rows, which were computed on the GPU embedding, at tolerance 0.01.
- Row `f3285e63178b`: **failed, max |diff| 2.086, 4 of 7 cells.**
  - **Identical:** Secchi, TSS and SSC on national validation.
  - **Different:**
    - turbidity −1.716 and FNU −2.087 on national validation, and FNU −0.839 on `val_p2`, all from the pooled
      turbidity model;
    - chl-a balanced accuracy, +0.014.

**Most likely cause: the CPU and GPU embeddings are not bit-identical.**
- Float32 convolution arithmetic differs between the devices.
- The GBM itself reproduces exactly at a fixed thread count; the L3 refit showed this, including the pooled turbidity
  model of S6 (`0eea1273dd82`).
- The pooled-turbidity and chl-a models seem to split on components whose values moved. The Secchi, TSS and SSC
  models do not.
- **This cause is not verified.** The GPU embedding was not saved, and no GPU was used.

**Effect.**
- **Different embeddings.** The stamped-form rows use the CPU embedding:
  - national validation: `a4c130e33020`, `9a795160f617`, `f54dd362cc00`, `e438bb45c7a5`, `3ecce7bbcfdd`,
    `4540505c0fb7`;
  - `val_p2`: `55b4b445bf36`.

  The 98-feature rows of D23-8 use the GPU embedding.
- **Like-for-like comparison.** The CPU-embedding scores of the 98-feature version are in the `extra` of
  `f3285e63178b`.
- **The conclusion holds.** With the 16 components alone, Secchi is 60.664 (`a4c130e33020`), against 37.426 for the
  98-feature version on the same CPU embedding.
- **Nothing was changed or rerun** (§23.13: recorded and reported).
- **No other result depends on this path.** WaterMAE's network rows and gate 2 do not use the CPU embedding.

## D23-11. D23-10 follow-up: cause confirmed, and the look device declared (lead message of 2026-12-08, step 1)

*Appended 2026-12-08 01:50 EST (`date`: Tue 08 Dec 2026 01:50:14 AM EST).*

**What ran.** `scripts/train/lite_r3dec_determinism.py` (pin 11, row `180d30d8d5aa`), on both validation blocks, through
the frozen evaluation code paths (FP32, batch 64), with every network of the TF25 look's prediction pass:
- `r3dec_cf` and `r3dec_cf_mt`, seeds 0–2;
- slot 7 `anchor_lite`, seeds 0–2;
- the four DenseNet runs, seeds 0–2;
- the S11 leader embeddings, seeds 0–2, on the training rows and both blocks;
- for the diagnosis, the WaterMAE embedding.

GPU runs A (01:34–01:41 EST) and B (01:41–01:47 EST) ran in separate processes on GPU 9, in the default mode. A CPU run
ran alongside them (nice 10, 4 threads). The comparison is row `6557dacf50df` (`sentinel_runs/lite/r3dec_determinism/compare.json`).

**Results.**
- **GPU inference is deterministic on GPU 9:** 54 of 54 arrays are bit-identical between runs A and B (max |Δ| 0.0).
- **It reproduces the registered validation predictions bit for bit:** every saved prediction and embedding file
  behind the registered validation rows matches run A (max |Δ| 0.0).
- **D23-10 cause confirmed: device arithmetic in the embedding.**
  - The WaterMAE embedding differs between CPU and GPU by up to 1.6e-5.
  - Refitted on the GPU embedding, the 98-feature parity control reproduces its registered rows exactly (0.0).
  - Refitted on the CPU embedding, it reproduces the D23-10 CPU refit exactly (0.0).
  - The GBM is deterministic in both cases; small embedding differences change splits in the pooled-turbidity and
    chl-a models.
- **Effect on the look variant: negligible, and not on the look's device.**
  - CPU against GPU, the arms' predictions differ by at most 3.1e-6 log10, and their scores by at most 0.0003.
  - The look runs on GPU 9, where none of this applies.

**Declared for the look:**
- **Inference:** GPU 9 (NVIDIA GeForce RTX 2080 Ti, compute capability 7.5, driver 470.256.02), in the frozen
  evaluation path's default mode. That is FP32 (`amp` off), batch 64, `eval()`, cuDNN heuristics with `benchmark`
  off, and torch seed 0. No deterministic-algorithm flag is needed, and inference is not moved to CPU.
- **Libraries:** python 3.11.17, torch 2.7.1+cu118 (CUDA 11.8, cuDNN 90100), numpy 2.2.6, pandas 2.3.3,
  lightgbm 4.7.0, scikit-learn 1.9.1, tabpfn 2.2.1.
- **Every GBM refit in the look** (S1–S9, S11, the S8 nested anchor) and the S10 refit use the **original thread
  configuration (6)**, as L3 did. This needs the lead's exception for the look (asked in the FREEZE candidate).
  Everything else uses 4 threads.

## D23-12. Record (not a deviation): the lead's approvals for the TF25 look path, 2026-12-08

*Appended 2026-12-08 02:23 EST (`date`: Tue 08 Dec 2026 02:23:55 AM EST).*

- **Six threads for the look's refits: approved.** This is the original configuration, the same rule as L3, and it
  covers the GBM and TabPFN refits and the S8 nested anchor.
  - The FREEZE candidate (`db74acc32f1a`) lists it as "requested".
  - The pinned `freeze` subcommand copies the candidate and adds the `--review` text. The approval is recorded in the
    FREEZE through that text, so no pin-13 file is edited.
- **Rehearsal on `val_p2`: approved** on GPU 9, on three conditions:
  - it reads no TF25 file;
  - it writes nothing into the look's namespace: it writes `sentinel_runs/lite/tf25_look_rehearsal/` and the
    registry experiment `lite_r3dec/tf25_rehearsal`, never `tf25_look/` or `lite_r3dec/tf25_test*`;
  - it is registered as a rehearsal record.

  It started at 02:23:38 EST under pin 13. A bug it reveals is fixed under a new pin, and the lead is told, so the
  reviewer sees the final code.
- **The look-path review is commissioned** on pin 13 (`d84cafc80c90`) and the FREEZE candidate (`db74acc32f1a`).
  No pin-13 file is edited during the review, except for a rehearsal fix as above.
- **Next, in order, after a PASS:** the FREEZE, then the commit and push, then the lead's authorisation row. The push
  is currently blocked on the user's GitHub token.

## D23-13. The TF25 look-path review FAILED (pin 13); fixes under new pins; F5 exclusion by the lead's ruling; no TabPFN

*Appended 2026-12-08 08:08 EST (`date`: Tue 08 Dec 2026 08:08:24 AM EST).*

**The review.** `docs/preregistration/reviews/lite_tf25_look_review_20261208.md` gives FAIL on pin 13
(`d84cafc80c90`) and candidate `db74acc32f1a`.
- Critical: F1, the scorer raised `KeyError: 'turb_fnu'` after the seal.
- High: F2–F5 and F9.
- No look was used.
- The pin-13 candidate is kept read-only as `FREEZE_lite_tf25_candidate_pin13_failed_review.json` (sha256
  `dd8ad782…`, unchanged). A new candidate is written only after the fixes are rehearsed.

**F5 — the lead's ruling, applied.** Every TF25 water body that holds a Test-N, `test_time_n` or `test_p2` row is
excluded from every scored population.
- **How:** in `tf25_look.look_rows`, from a new list, `lite_tf25_reserved_exclusion.json` (sha256 `bfec5eae…`, row
  `8d00597f6318`). The stamped `tf25.py` and the lock are not edited.
- **The list is built keys and roles only** by `scripts/data/lite_tf25_reserved_exclusion.py`. It recomputes the
  `build_plan` grouping, and the partition of the TF25 sites into water bodies matches the lock exactly.
  - The first run (pin 14) compared water-body labels, not partitions. It stopped with "180 TF25 sites map to
    another water body", wrote nothing, and registered no row.
  - Labels follow input order, so the second run (pin 15) compares the partition.
- **Counts, label-free (row `8d00597f6318`):**
  - 129 of the 1,189 TF25 water bodies hold a reserved row: 43 `test_n`, 57 `test_time_n`, 30 `test_p2`. One water
    body holds two of these roles.
  - 85 of them were already dropped: 54 `dropped_reserved` and 31 `dropped_m2`.
  - **44 were scored and are now excluded:** 33 `known_tf25` and 11 `dev_tf25`. The primary stratum `test_tf25` held
    none by construction.
  - The reviewer's "110 of 189" counts something else: national-2b's `test_time_n` water bodies (national grouping)
    that also hold train or val chips. The counts above are TF25 water bodies (TF25 grouping).
  - The chip-level effect on each stratum is recorded with the new candidate.

**No TabPFN (row `e84863dd805e`).**
- S10 and X8 (which contains S10) are removed from the look.
- The fixed comparators become: Secchi P3b-1e-4; turbidity S8 and P3a-3e-4; TSS P3b-1e-4. The carrier's Holm family
  is therefore 4 tests, not 6.
- With these comparators the §23.9 selection is unchanged: both arms pass the fence, rule S ties, and `r3dec_cf` is
  selected.
- Secchi's report carries the ruling's sentence.
- The ensemble is credited against nothing, because X8 cannot be formed.

**Intermediate pins.**
- Pins 14 and 15 were registered only so that the keys-only exclusion script ran under a pin that lists it. Neither
  is for review.
- The final pin follows the tests and the rehearsals.

## D23-14. The label-free checks found censored results carrying a value; the value is cleared to the frozen convention (needs the lead's ruling)

*Appended 2026-12-08 08:27 EST (`date`: Tue 08 Dec 2026 08:27:04 AM EST).*

**What happened.**
- `labelfree` on pin 16 (`5fe0c9289141`), 08:23 EST, halted on the guard of `tf25_labels`: "38 censored window
  result(s) carry a value". Secchi 15, TSS 17, chl-a 6.
- The check runs the look's own label function on a presence-only frame of the TF25 window rows: keys, metadata and
  value presence; no value leaves Arrow.
- This is the halt review F3 warned of. Had the frozen pin-13 look run, it would have fired after the seal.
- No label value was read.

**Fix (pin 17, row `bafcfcaf7f56`).** `tf25_labels` sets the value of a censored window result to NaN, then runs the
unchanged frozen chain.
- **Why this is the frozen convention.** `matchups.wqp_surface_samples` says "censored values stay NaN with detection
  limits", and computes a sample's `censored` flag as `value is NaN and n_censored > 0`. `lite.data.harmonise`
  documents that every censored result of national-2b had a NaN value. With the value cleared, TF25 rows reach the
  frozen functions in national-2b's input convention.
- **Effect.**
  - Such a value never enters a sample median and never becomes a label.
  - A sample with only censored results is censored, and harmonise drops it.
  - A sample that mixes a censored and a measured result keeps the measured median, exactly as national-2b's
    aggregation did with the NaN.
- **The alternative, not chosen:** drop such samples whole. That departs from the frozen aggregation for mixed
  samples.
- **Report and tests.** The label report counts the cleared values per target. `tests/test_lite_tf25_labels.py` now
  tests the clearing and the mixed sample in place of the halt; the new test fails on pin 13.

**Re-check.** `labelfree` on pin 17 passes, row `fc080bf90b8a`.
- No guard fires: partition routing, sample-key uniqueness, the depth guard and the invariants all pass.
- Chips with a present label, before `load_wqp_v2`'s duplicate merge (a superset), over the four strata: Secchi
  1,284, turbidity 163, FNU 18, TSS 118, SSC 46, chl-a 120, NTRU 26.

**Status.** This is a change in the label path, so it needs the lead's ruling and the focused re-review. Pin 16 is
superseded by pin 17; nothing but the halted check ran under it.

## D23-15. The rehearsal-closure check (F8) found five lazily loaded modules; pin 18; the pin-17 rehearsal kept under a new name

*Appended 2026-12-08 08:52 EST (`date`: Tue 08 Dec 2026 08:52:02 AM EST).*

**What happened.**
- The rehearsal on pin 17 passed:
  - predict: row `cbe63c83438c`. The required cells were 59 of 59 with max |diff| 0.0; S8 nested was exact; the
    validation identity after the "claim" held; `r3dec_cf` seed 0 matched its saved predictions bit for bit.
  - score: row `c69f9be89421`. 92 rows were planned, validated and written to JSONL, with 0 declared skips.
- `candidate` then refused, because the rehearsal had loaded five `sentinel` modules that the code closure did not
  hold:
  - `sentinel/data/sonde_splits.py`;
  - `sentinel/models/lite/guard.py`;
  - `sentinel/models/lite/splits.py`;
  - `sentinel/models/sonde/__init__.py`;
  - `sentinel/models/sonde/guard.py`.

  These are the row loaders' reserved-site guards, imported inside functions. This is review F8, caught by its own
  check.

**Fix.**
- The five modules are imported explicitly before the closure is hashed (`RUNTIME_MODULES`).
- Pin 18 (`0156350ad2d7`), labelfree `279c4dd149d1` (passes, same counts), and a new rehearsal on pin 18.

**Housekeeping.**
- The pin-17 rehearsal directory was moved to `sentinel_runs/lite/tf25_look_rehearsal_v2_pin17/`, so that the pin-18
  rehearsal writes a fresh namespace. The artefact paths in rows `cbe63c83438c` and `c69f9be89421` therefore point
  to the old name.
- Pins 16 and 17 are superseded by pin 18. Nothing labelled ran under them.

### D23-13 addendum: chip-level effect of the F5 exclusion (keys only)

*Appended 2026-12-08 09:16 EST (`date`: Tue 08 Dec 2026 09:16:40 AM EST).*

These are the registered `keys_counts` of the pin-13 candidate (`db74acc32f1a`) against the new candidate
(`891a5ad8e849`). They are eligible chips, before any label.

| Stratum | Chips | Water bodies | Secchi-keyed chips |
|---|---|---|---|
| `test_tf25` (primary) | 354 → 354 | 270 → 270 | 255 → 255 |
| `dev_tf25` | 274 → 246 | 121 → 110 | 256 → 232 |
| `known_tf25` | 985 → 783 | 371 → 338 | 746 → 647 |
| `spent4_tf25` | 170 → 170 | 93 → 93 | 163 → 163 |

**For F13.** The Secchi primary population is lake/reservoir. In `test_tf25` it holds 212 Secchi-keyed chips in 169
water bodies (new candidate, `keyed_secchi_lake_population`), not 195. Every report quotes the scored n.

### D23-14 addendum: accepted by the lead

*Appended 2026-12-08 16:03 EST (`date`: Tue 08 Dec 2026 04:03:34 PM EST).*

- **Ruling (2026-12-08).** The lead accepted the clearing: a censored result that carries a value is cleared to NaN,
  the frozen convention, so a detection limit never becomes a label.
- **The count goes in the look report.** The scored run writes it, per target, to `label_report.json`, under
  `censored_window_results_value_cleared`. That file is anchored (sha256 in `SCORED.json` and in every scoring
  row's `extra`).
- **Registration after the look.** A post-look script reads the anchored file and registers the count as its own
  row, so the write-up quotes a registry row. It changes no pin-18 file and re-scores nothing.
- **During the re-review.** The re-review of pin 18 (`0156350ad2d7`) and candidate `891a5ad8e849` is commissioned,
  and no pin-18 file or candidate is edited while it runs.
- **Before the freeze.** The chmod list (`docs/plans/round3/M7_tf25_chmod_list_20261208.md`) runs after the PASS
  and before `freeze`.

## D23-16. Planned: the Secchi sentence becomes ruling N-3's text (no-TabPFN ruling rev1, row 646092e919b2)

*Appended 2026-12-08 16:09 EST (`date`: Tue 08 Dec 2026 04:09:21 PM EST).*

**Where the withdrawn sentence lives.** It is in pinned code: `tf25_look.TABPFN_SENTENCE` in pin 18 (`0156350ad2d7`).
It flows into three places:
- `results.json`;
- the `extra.sentence` of every Secchi scoring and comparison row (`lite_tf25_look.py`, `compute_results` and
  `plan_rows`);
- the FREEZE candidate's `sentences` field (`891a5ad8e849`).

A change in the post-look report text alone would leave the withdrawn sentence in registered rows and in the FREEZE.

**Plan.**
- **During the re-review of pin 18:** no edit, as ordered.
- **Right after the verdict:** the one constant becomes N-3's text, verbatim: "Comparisons are against the published
  methods for this task and the stamped baselines; TabPFN, a general-purpose tabular model not used for this task,
  was excluded by project decision." Secchi only, as the ruling's M7 line says.
  - The change is made under pin 19.
  - A test asserts the exact text. It fails on pin 18.
- **Then:** the tests, `labelfree` and both rehearsals run again on pin 19, because the candidate requires them on
  its own pin. A new candidate follows, and the reviewer checks the one-line diff.
- **Folded in:** if the re-review asks for fixes, they go into the same pin.

## D23-17. Re-review (PASS WITH FIXES) applied in pin 19; rev1 N-2 comparator replacement (to be stamped before the FREEZE)

*Appended 2026-12-08 16:50 EST (`date`: Tue 08 Dec 2026 04:50:03 PM EST).*

**The review.** `docs/preregistration/reviews/lite_tf25_look_rereview_20261208.md` gives PASS WITH FIXES, not yet
freezable. Pin 19 is `lite_r3dec_codepin_19.json`, row `7c2bfcef17ea`.

**R8: N-2 applied to M7, by the lead's ruling.** The source is the no-TabPFN rule rev1, row `646092e919b2`, N-2. A
TabPFN strongest simple baseline is replaced by the strongest non-TabPFN simple baseline. The stamped §23.7(a) rule
picks it from the same registered national-validation rows, among S1–S9 (S11 is the attribution control).

| Target | Removed | Replaced by | Registered row |
|---|---|---|---|
| Secchi | S10 TabPFN (34.646, `0675c6c5e811`) | **S5 `gbm_ctx`, 36.511** | `41d666b6c7a0` (S6 is next at 36.517) |
| TSS | S10 TabPFN (89.528, `5db544bd7f98`) | **S8 GBM-parity-MT, 90.373** | `6a6139dd97ba` |
| Turbidity | — | unchanged: S8 (84.333, `93e3c739c1d4`) and P3a-3e-4 (87.451, `1ceb961a4c60`) | — |

- **The fixed pairs:** Secchi {S5, P3b-1e-4}; turbidity {S8, P3a-3e-4}; TSS {S8, P3b-1e-4}.
- **Holm:** the carrier's Holm family is 6 again.
- **Selection** (§23.9, unchanged in outcome):
  - `r3dec_cf` passes the fence on Secchi and turbidity;
  - `r3dec_cf_mt` passes on Secchi (on TSS it beats S8 but not P3b);
  - S ties, so `r3dec_cf` is selected.
- **The Secchi sentence** is rev1's N-3 text, verbatim (D23-16). This entry records the replacement and is to be
  stamped before the FREEZE.

**R1: signals.**
- **Deferral.** A flag replaces the thread mask, because a mask does not hold in a multi-threaded process. Python
  handlers run in the main thread: inside a protected section they record the signal, and the section raises it at
  its end.
- **Recording.** `claim()` and `start_scoring()` now run inside the recording `try`.
  - An abort record is written only if this process wrote the claim marker; a scoring failure only if it holds the
    lock (pid, host, FREEZE sha).
  - Every registry row and `SCORED.json` are one protected section.
- **Child-process tests:** SIGTERM during the claim row, the seal row, the score-started row and the registration.
  The claim-row test fails on pin 18.

**R2: tests.** One test per guard listed in the re-review: closure, pins, environment, the FREEZE's pin, precheck,
the post-claim identity, the S9 list, the population of paired comparisons, the every-seed direction for chl-a, the
sample-key guard, the fence's both-comparators rule, and the `BaseException` path of scoring.

**R4.** The pin tool imports the look's run-time modules, so pin 19 lists all of them (82 code files).

**R5.** The precheck's presence frame reduces `detection_limit` to presence as well as `value`.

**R6.** The rehearsal predicts and scores both `val_p2` and `national_val`, so the score rehearsal covers every target.

**R3.** The D3 deviation tables are completed in `docs/preregistration/lite_tf25_D3_deviation_tables.md`. They are
needed before the write-up, not the FREEZE.

**Not done.** M2b, an audit hook on WQP reads, is optional. pyarrow reads files outside Python's audit events, so a
hook would not see them. The label path keeps its sealed-row guard.

## D23-18. The pin-20 rehearsal caught a LightGBM refit that was not bit-identical; pin 21 makes one fit per model

*Appended 2026-12-08 17:54 EST (`date`: Tue 08 Dec 2026 05:54:54 PM EST).*

**What happened.**
- `rehearse-predict` on pin 20 (`593ac2e5ee41`), started 17:15 EST on GPU 9, passed the pre-claim reproduction. It also
  passed the `val_p2` block.
- On the `national_val` block, the "after the claim" refit's validation share differed from the pre-claim fit in
  exactly one cell, `S7_gbm_parity_unit/secchi`. The post-claim identity check raised, and the run stopped (exit 1,
  17:52 EST). Nothing was claimed; this is a rehearsal.
- On the real look, the same event after the claim would have spent TF25 on a benign floating-point difference.

**Cause.** LightGBM picks col-wise or row-wise histogram construction by timing both, and with `verbose=-1` the choice
is silent. Under the host's load the choice can flip between two fits of the same model, and the sums then differ in
the last bits. The registered rows reproduce within 0.01 (L3 and every pre-claim check), not necessarily bit for bit.

**Fix (pin 21).**
- **One fit per model.** In the look's process (`predict`, `rehearse-predict`), `lightgbm.LGBMRegressor.fit` is
  memoised on (parameters, data): a second fit with the same parameters and data returns the first fitted model.
  - The post-claim refits therefore reuse the pre-claim fitted models, which the reproduction check validated.
  - This is the review's "strongest option" (persist the refitted comparators before the claim), kept in memory. No
    frozen code changes.
- **The post-claim check.** It still compares the validation share bit for bit. If that ever fails (a non-LightGBM
  model such as the XGBoost AFT of S9), the stamped tolerance check (within 0.01 of the registered rows) decides
  instead.
  - It stops the look only if that fails.
  - Any non-identical cells are recorded in the sealed `reproduction.json`.
- **Tests and mutants.** The tests cover the cache, its installation before the refits, and both outcomes of the
  post-claim check. Each has a mutant run against it.
- **Rehearsal pass rule.** A rehearsal now requires the post-claim identity to hold.

- *Note added 2026-12-08 18:02 EST:* the pin-21 `labelfree` run (row `c9a38d33fbb5`, about 1 min of CPU at 4 threads) was started without `nice -n 10`. This breaks the CPU-job rule (priority only); the result is unaffected.

## D23-19. Pin 21: the rows for the focused check

*Appended 2026-12-08 18:44 EST (`date`: Tue 08 Dec 2026 06:44:11 PM EST).*

| Item | Row |
|---|---|
| Code pin 21 | `02db1681608d` (`lite_r3dec_codepin_21.json`, 82 code files) |
| Label-free checks | `c9a38d33fbb5` (pass) |
| Rehearsal, predict (`val_p2` + `national_val`) | `2eb4225ff181` (pass) |
| Rehearsal, score (`val_p2` + `national_val`) | `a33f8127c4c2` (pass) |
| FREEZE candidate | `359262d5d2dc`, sha256 `bbbe9627…` |

- **The predict rehearsal:** the pre-claim reproduction holds, every required cell is present, and S8 nested is exact.
  The post-claim validation share is bit-identical on both blocks, and `r3dec_cf` seed 0 equals its saved
  predictions on both.
- **The score rehearsal:** 92 rows on `val_p2` and 667 on `national_val`, with 0 declared skips; every target is
  covered.
- **Superseded candidates** are kept read-only:
  - `FREEZE_lite_tf25_candidate_pin18_superseded.json` (sha `760b0b15…`);
  - `FREEZE_lite_tf25_candidate_pin13_failed_review.json`.
- **Superseded rehearsal output.** The partial pin-20 rehearsal output is kept as
  `sentinel_runs/lite/tf25_look_rehearsal_v3_pin20_failed/`.
- **The chmod list** is re-derived for this candidate: `docs/plans/round3/M7_tf25_chmod_list_pin21_20261208.md`. 103 of
  the 176 pinned files are still writable.
