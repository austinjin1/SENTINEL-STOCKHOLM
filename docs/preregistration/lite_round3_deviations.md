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
