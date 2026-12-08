# SENTINEL-Lite (M7): independent review of the TF25 look path, before the single look

**Reviewer:** independent reviewer (AI-assisted), commissioned by the lead (entry 23 §23.10; deviations D23-12).
**Date:** 2026-12-08, 02:25–03:10 EST.

**Under review:**
- Code-pin entry 13, `docs/preregistration/lite_r3dec_codepin_13.json`.
  - sha256 `d58978a8b74ef3c9afb98929f5aad31357edda1a28bbc051934982fc1cfe0b07`.
  - Registry row `d84cafc80c90`; 95 files (73 code, 22 data).
- FREEZE candidate, `docs/preregistration/FREEZE_lite_tf25_candidate.json`.
  - sha256 `dd8ad78215a322ee7a320ac8283cca20a0a46451fd7b202224984db7642f8096`.
  - Registry row `db74acc32f1a`; 165 pinned files; `code_sha256` `777b1a372533c110…`.
- The code: `scripts/eval/lite_tf25_look.py`, `sentinel/models/litev2/tf25_look.py`, `tf25_stats.py`, `tf25_labels.py`, the
  modules they call, and `tests/test_lite_tf25_look.py`, `tests/test_lite_tf25_labels.py`.
  - The TF25 path does not use `sentinel/models/lite/guard.py` or `testlook.py`. Its guards are in `tf25_look.py`.

**Governing texts read in full:**
- Entry 23, `lite_round3_amendment.md` (`bcaa0796…`, the sha the stamp row `fd1847aa7d3f` records), with its stamp and
  rulings L1–L5 (`lite_round3_lead_rulings.md`, `2752ecf5…`).
- Part 2 §D–§F (`33054bba…`) and part 3 (`bccfe345…`).
- The deviations log D23-1 to D23-12.
- `sentinel/data/wqp_v2.py` (`c370ac46…`, the version the focused re-review read), with
  `orbit_v1_focused_rereview_20261208.md` and `orbit_round3_lead_rulings_02.md` (O10).

**How I worked (read-only):**
- I edited no file except this one. I wrote no registry row, ran no look subcommand, fitted nothing and used no GPU.
- **No TF25 label was read, and no TF25 data file was opened.** TF25 files were only hashed, as the pin check
  requires. Of TF25 material I read only the stamped lock JSON (counts and keys).
- Probes and mutants ran in scratch copies of the code, with scratch `SENTINEL_DATA`, `SENTINEL_RUNS` and an empty
  scratch registry.
- Python runs used `-B`, `CUDA_VISIBLE_DEVICES=""` and 4 threads.
- pytest ran under `nice -n 15`, one run at a time, on targeted files only.

---

## 0. Verdict: **FAIL**

**The scoring step cannot run on the pinned code (F1, Critical).**
- `score_table` and `comparisons` look up the population of all six v2 targets in the frozen `PRIMARY_POPULATION`. That
  table has four keys, so both raise `KeyError: 'turb_fnu'`.
- The look reaches that line after the seal, and after the TF25 labels have been loaded and written to disk.
- If the look ran as frozen, TF25 would end sealed, with labels read and nothing scored. It could only be completed
  by changing scoring code after labels had been seen.

**Four more High findings must be fixed before the FREEZE:**
- **F2.** After the seal, scoring is not bound to the FREEZE.
- **F3.** A scoring failure after the seal leaves no registry record and can be retried without limit, and
  registration is not atomic.
- **F4.** SIGTERM and Ctrl-C after the claim leave the block spent with no abort record.
- **F5.** F2(c) conformance: Test-N, `test_time_n` and `test_p2` water bodies that also hold train or val rows are
  scored in the descriptive strata, but the stamped amendment drops them.
- **F9.** None of the guards named in the brief is protected by a test: 24 of 33 mutants survive.

**What holds:**
- Every pin hashes correctly.
- The selection, the carrier and its export parity, and the pre-look refits are correct.
- The val_p2 rehearsal passes, and GPU prediction is deterministic.
- The scorer does not depend on thread count or row order, once F1 is fixed.
- F2(a) and F2(b) hold.
- `dt_label_days` comes from keys and feeds only P2a and P2b.
- The wording is descriptive throughout.

**The path to PASS.**
1. Fix F1–F10 under a new code-pin entry, each fix with a test that **fails on the pin-13 copy**.
2. Get the lead's ruling on F5.
3. Run a rehearsal of `predict` and `score` on the final pin.
4. Generate a new candidate.
5. Have a focused re-review of the changed files.

---

## 1. What was verified

| Check | Result | Evidence |
|---|---|---|
| Code-pin 13: every file vs its pinned sha256 | **95 / 95 match**, at 02:28 and again at 02:59 | re-hash script |
| FREEZE candidate: every pinned file | **165 / 165 match** (both times); `code_sha256` recomputes to `777b1a37…`; all 56 closure code files are in pin 13 with the same hashes | `cand_pins.py` |
| Stamped texts | amendment `bcaa0796…` = stamp row `fd1847aa7d3f`; lock `94e7c04c…`; `tf25.py` `994b253a…`; `build_lite_tf25.py` `c0516d59…` (= §23.12, after D23-4) | sha256 |
| Look not used | 0 registry rows under `lite_r3dec/tf25_test*`, 0 authorisation rows, no `FREEZE_lite_tf25.json`, no `sentinel_runs/lite/tf25_look/` (at start and end) | registry scan |
| Selection (§23.9) | Recomputed from the registered rows, see the selection detail below | `sel_check.py` |
| Carrier | INT8 seed 0, `scope="image"`. The scope was fixed before any trained model existed (arch-v2 lead rulings, line 743). | row `49b1225c9eff` |
| Export parity (`49b1225c9eff`) | c1 ONNX-FP32 vs torch 4.8e-7 < 1e-4; c2 anchor file vs LightGBM 1.4e-7 < 1e-4; c3 INT8 finite on all 2,020 + 153 validation rows. Budgets: 1,535,920 parameters ≤ 3 M; 2.81 MB ≤ 4 MB; 65.5 ms ≤ 100 ms. The row's four file hashes equal the FREEZE pins. | registry row |
| Pre-look refits (L3) | `0eea1273dd82`: S1–S5 and S7–S9, 52 cells, max \|Δ\| 0.0, at 6 threads. `c40c231f05eb`: S10, max \|Δ\| 0.0 (GPU 5, 6 threads). | registry rows |
| Rehearsal (`b5ceb9706cf3`, pin 13, GPU 9, val_p2) | See the rehearsal detail below. The rehearsal wrote nothing to `tf25_look/` or `tf25_test*`. | `rehearsal.json`; prediction scan |
| Refit training rows | 10,651 rows (10,591 `train`, 60 `train_p2`); NAIP year ≤ 2021; latest sample date 2022-01-29. No sample is dated 2024 or later. | `train_dates.py` |
| GPU determinism | 54 / 54 arrays bit-identical between runs A and B on GPU 9, FP32 (`amp` off in the look, `lite_tf25_look.py:153`). Each reproduces its saved validation file exactly. | row `6557dacf50df` |
| Scorer invariance (on a copy with F1 patched) | Bit-identical at 1 and 4 threads. Under a row permutation, every value, diff, CI, p and reject field is identical. Only secondary regression diagnostics (`log_r2`, `log_slope`, `log_rmse`) move, by ≤ 9e-16. | `probe_invariance*.py` |
| F2(b) | All 1,925 spent 4-state Test-A/B chips keep `test` / `test_time` in national-2b, and all 1,591 spent sites carry one. Under `tf25.stratum_of` they can never become `test_tf25`. | `spent4_roles.py` |
| F2(a), Sentinel-2 | No model in the look takes a Sentinel-2 input at inference. | see the S2 note below |
| `dt_label_days` | Comes from keys (`tf25_look.py:141`, the nearest locked key). Used only through `cy_dt_label_days` (`tabular.py:131`) by P2a and P2b (`litev2_comparators.py:93-96`). | grep, all callers |
| `load_wqp_v2` | `c370ac46…` is the version the focused re-review read (its `snap_start.txt`), and that review gave PASS for opting-in consumers once R1 was done. R1's test exists and passes. O10 (identical-value merging only) is what is implemented (`wqp_v2.py:138-195`). | `test_wqp_v2_columns.py` |
| Targeted tests, real repository | **41 passed**: the two TF25 files (40) plus `test_wqp_v2_columns.py` (1). | pytest log |

**Selection detail (§23.9).**
- Fence: `r3dec_cf` passes on turbidity (83.61 < 84.33 and < 87.45). `r3dec_cf_mt` passes on Secchi (34.18 < 34.65
  and < 36.09).
- S: 0.79789 for `r3dec_cf` and 0.78617 for `r3dec_cf_mt`. |ΔS| = 0.01173 ≤ 0.03163, the larger S seed range, so it is
  a tie and the smaller pipeline `r3dec_cf` is selected.
- All 18 per-seed rows exist once each, under pins 01 and 04, and were registered before the candidate.
- The fixed-comparator rows are the newest FP32 rows.
- Note: entry 20's tie rule (|ΔS| < 0.01) would have selected `r3dec_cf_mt`. Entry 23 §23.9 governs, and the code
  follows it.

**Rehearsal detail (`b5ceb9706cf3`).**
- `reproduction_pass` is true: all 68 required cells pass (66 refit cells plus 2 S8-nested), with max |Δ| 0.00233.
- That maximum is S10 on val_p2 turb_fnu. It is the only non-exact cell (see F6).
- S11 and the S8-nested anchor are exact. `r3dec_cf` seed 0 against its saved file: 0.0.
- All 54 prediction files are finite.

**S2 note (F2(a)).**
- Every feature set is built from NAIP only:
  - 98 parity features: 45 NAIP chip features, 50 NAIP DOQQ statistics, latitude, longitude and day of year
    (`tabular.py:84-89`);
  - 30 CyFi-style NAIP features;
  - 56 `[s, c]` features: DOQQ statistics, GSD, position and day of year.
- The CNNs and DenseNets read NAIP chips. S11 reads a NAIP student's embedding.
- The S2 teacher μ is a training target only (S8's first stage, KD). `harness.py:112-113` refuses teacher reads for
  non-training rows.
- TF25 rows carry `s2_chip_id = None` (`tf25_look.py:140`).
- There is **no guard and no test** for this (mutant M4 survives; see F17).

---

## 2. Findings

Severity scale: Critical / High / Medium / Low / Info. "Blocking" means it must be resolved before the FREEZE.

### F1 — Critical (blocking). The scorer crashes after the seal on `turb_fnu` and `ssc`, and would use the wrong metric for them

**Where:**
- `scripts/eval/lite_tf25_look.py:520` (`pm = E.primary_mask(t, …)` in `score_table`) and `:523`
  (`E.score_primary(t, …)`).
- `:533` (`pm = {t: E.primary_mask(t, …) for t in L.TARGETS}` in `comparisons`).
- `sentinel/models/litev2/tf25_stats.py:76` (`E.compare_one_sided(target, …)`).
- The frozen `sentinel/models/lite/evaluate.py:107` (`PRIMARY_POPULATION` has `secchi`, `turbidity`, `tss`, `chla`
  only) and `:74-78` (`primary_metric`).

**What happens.**
- `L.TARGETS` is the six v2 targets (`labels2b.py:59`), including `turb_fnu` and `ssc`. 45 of the 54 prediction files
  the rehearsal wrote carry all six.
- `primary_mask("turb_fnu", …)` raises `KeyError`. The scratch probe `probe_score.py` reproduces it in both functions.
- In `cmd_score` the order is:
  1. `check_sealed`;
  2. `load_wqp_v2` (`:588`);
  3. `tf25_labels`;
  4. `labels.parquet` and `label_report.json` written (`:594-595`);
  5. `score_table` (`:602`), which raises.
- The result is a sealed block whose labels have been joined and written, with no score row and no `SCORED.json`.
  The frozen code can never complete it.

**Second defect on the same lines.**
- With the lookup patched, the row-weighted estimand for FNU and SSC would be **balanced accuracy of trophic
  classes**: `primary_metric("turb_fnu")` returns `bal_acc`. A2 for them is MdSA, so `same_sign` would compare
  different metrics.
- On validation the frozen harness maps them to the MdSA family over all classes (`harness.py:33` `REG_ALIAS`,
  `:198`). The look must score as validation did (FREEZE "populations").

**Fix.**
- In `score_table`, `comparisons` and `row_compare`, apply the validation mapping {`turb_fnu`→`turbidity`,
  `ssc`→`tss`} to the population (all classes) and to the metric (MdSA), with one shared helper.
- Add an end-to-end test that fails on pin 13. The test:
  - builds a synthetic sealed directory with six-target predictions;
  - uses a stub `load_wqp_v2`, `tf25_labels` or synthetic labels;
  - runs `cmd_score` against a temporary registry.
- Add a scoring rehearsal on a validation block through the same functions. The pin-13 rehearsal never ran `score`.

### F2 — High (blocking). After the seal, scoring is not bound to the FREEZE

**Where:**
- `lite_tf25_look.py:576-588`: `cmd_score` calls `load_frozen` and `check_sealed`, but neither `TL.verify_pins(fr)` nor
  the code-closure check that `cmd_predict` makes (`:479-483`).
- `:684-685`: `main` verifies the newest code-pin entry, not the FREEZE's. `r3dec.py:47-52` picks the newest file by
  name.
- `tf25_look.py:157-164`: `look_pairs` reads `pairs_locked.parquet` without the hash check that `look_rows` makes.

**Effect.**
- After the seal, any file of the label and scoring path can be changed under a new pin, and `score` will run it
  unnoticed. That covers `tf25_labels.py`, `tf25_stats.py`, `wqp_v2.py`, the look script and `evaluate.py`.
- The shared WQP partitions are not re-hashed before labels are read.
- Together with F3, this is a forking path: after a failure, a label rule could be chosen after the fact.

**Fix.**
- Before `check_sealed` and before any label read, `cmd_score` must:
  - run `verify_pins(fr)`, which covers the WQP partitions and `pairs_locked`;
  - check `code_closure()` against `fr["code_sha256"]`;
  - verify the environment (F7).
- Verify against `fr["code_pin"]`, and record the FREEZE's pin in every row's `extra`, not the newest pin.

### F3 — High (blocking). A failure after the seal leaves the block sealed but unscored, with no registry record; retries are unbounded; registration is not atomic

**Halts that can only fire after the seal:**
- `tf25_labels.py:251-255`: a window row from a partition outside `tf25.TARGET_VARS` of its label.
- `:256-259`: a censored result that carries a value.
- `:263-265`: a sample key that maps to two (site, date, label) keys.
- `:281`: the orbit depth guard `check_depth_read`. It raises when every kept non-Secchi row lacks a sample depth
  (`wqp_surface.py:303-310`).
- The internal invariants at `:273-274`, `:303-304` and `:316-318`.
- F1.

**The brief's question: can these leave the block sealed but unscored, with no recorded outcome? Yes.**
- The exception passes through `TrainingRun`. The only trace is a "❌ Failed" entry in `TRAINING_LOG.md` and
  `logs/training_runs.jsonl`. No registry row is written and no marker appears in `tf25_look/`.
- `check_sealed` (`tf25_look.py:381-382`) refuses only once a scoring row or `SCORED.json` exists, so `score` can be
  re-run any number of times. With F2, a re-run can carry changed code.

**Registration.**
- About 2,000 rows are written one at a time (`lite_tf25_look.py:608-632`). Each `log_result` runs git and hashes the
  package (≈ 0.05 s for the hash alone).
- `log_result` refuses a NaN value (`registry.py:118-119`).
- `comparisons` checks only that labels are finite (`:560`), not predictions. A prediction column that is all-NaN on
  a labelled cell therefore stops the loop halfway.
- On a copy with F1 patched, `probe_register.py` stopped after 542 rows with `ValueError`. After that:
  - re-scoring is refused, because rows exist;
  - `SCORED.json` never appears;
  - the registry holds a partial set.
- The rehearsal's predictions were all finite, so this is latent. SIGTERM, disk and IO errors take the same path.
- There is no scoring lock. Two concurrent `score` processes can both pass `check_sealed`.

**Safe design**, as M2's scorer now does (focused re-review §2: B-1, F-8, F-9):
1. **Before the claim**, run label-free checks of the TF25 window rows and register the counts before the FREEZE.
   - Partition routing (characteristic, unit and partition).
   - Censored-with-value: presence only.
   - Sample-key uniqueness and depth presence.
   - Use key and metadata columns and value *presence* only. §23.0 already places label presence before the look.

   Any condition that would halt after the seal is then found while TF25 is unspent.
2. **At score start**, take an O_EXCL `SCORING.lock`. Then write a `lite_r3dec/tf25_test_score_started` row, which is
   a scoring row, so any second attempt fails closed.
3. Compute everything, then plan every row and validate it. A non-finite value becomes a declared skip with a reason,
   never `log_result(NaN)`.
4. Write all rows with SIGINT, SIGTERM and SIGHUP blocked. Then write `SCORED.json` carrying the sha256 of
   `results.json`, `labels.parquet` and `label_report.json`.
5. On any exception after the lock, write `SCORE_FAILED.json` and a `tf25_test_score_failed` row (error class, counts
   only). A re-run needs a lead ruling and a deviation, and runs the frozen code (F2).

### F4 — High (blocking). No signal handling: SIGTERM and Ctrl-C after the claim leave TF25 spent with no abort record

**Where.** `lite_tf25_look.py:504-507` catches `Exception` only. No handler is installed anywhere in the path, and the
docstring (`tf25_look.py:17-19`) promises an abort record for any crash between claim and seal.

**Probe.** `probe_signals.py` uses the real `cmd_predict`, `claim` and `mark_aborted` of a scratch copy, with the
pre-claim checks and the first post-claim loader stubbed:

| How the pass ends | Files in `tf25_look/` | Registry rows | `TRAINING_LOG` |
|---|---|---|---|
| ordinary exception | `TEST_LOOK.json`, `ABORTED.json` | claim, aborted | Failed |
| `KeyboardInterrupt` | `TEST_LOOK.json` only | claim only | Interrupted |
| SIGTERM | `TEST_LOOK.json` only | claim only | **no entry** |

**Effect.** In the last two cases `claim()` refuses every re-run, so TF25 is spent with no recorded outcome. The
scoring loop has the same gap (F3).

**Fix**, M2's F-7 and F-8 pattern:
- Install handlers before the claim: SIGTERM and SIGHUP raise `SystemExit`; SIGINT raises `KeyboardInterrupt`.
- Block signals during `claim()` and `seal()`, so each completes whole.
- After the claim, catch `BaseException`, call `mark_aborted`, then re-raise.
- Block signals during registration.
- Launch under `nohup`/`setsid`.
- Add a test that signals a child process after the claim and finds the abort record.

### F5 — High (blocking; needs a lead ruling). F2(c): water bodies of reserved blocks that also hold train or val rows are scored, not dropped

**Where.** `sentinel/models/litev2/tf25.py:266-275` (stamped, 0444), used at `:336`. `stratum_of` tests the roles in
this order:
1. `train` / `train_p2` → `known_tf25`;
2. `val` / `val_n` / `val_p2` → `dev_tf25`;
3. only then `test_n` / `test_time_n` / `test_p2` → dropped.

**What the stamped texts say.**
- §23.2 (`lite_round3_amendment.md:61-63`) and the lock's `strata_rule`: "Dropped: Test-N, `test_time_n` and
  `test_p2` water bodies (F2c)".
- F2(c): "Test-N and `test_p2` water bodies are excluded".
- Plan §6.0 gives the reason: "keeps those reserved blocks independent".

**Measured** (keys only, national-2b's own grouping, `testn_wb.py`):

| Role | Water bodies | Dropped by `stratum_of` | Scored |
|---|---|---|---|
| `test_time_n` | 189 | 79 | **110**: 77 also hold train chips (→ `known_tf25`), 33 hold val chips (→ `dev_tf25`) |
| `test_n` | 249 | 249 in this grouping alone | none in this grouping |

- The TF25 grouping adds Lite, P2 and TF25 sites. Under the same edge rules it can only merge components, so `test_n`
  and `test_p2` water bodies can be absorbed into known or dev water bodies too.
- The look keeps whatever the stamped stratum column says (`tf25_look.py:105`).
- I did not open the TF25 pair file, so I do not know how many TF25 chips are affected.

**Effect.** 2024–26 labels at reserved Test-N water bodies would be read and scored in a descriptive stratum before
the Test-N look. That is what F2(c) forbids.

**Fix.**
1. M7 recomputes, label-free, the role set of every `known_tf25` and `dev_tf25` water body as `build_plan` forms it
   (`tf25.py:329-336`).
2. M7 registers the water bodies, sites and chips whose set intersects {`test_n`, `test_time_n`, `test_p2`}.
3. The lead rules. The stamped text says drop.
4. If dropped, the exclusion goes into `tf25_look.look_rows` from a new pinned list, with a deviation entry and a
   test. The stamped `tf25.py` and lock are not edited. `keys_counts` then change, so the candidate is regenerated.

### F6 — Medium (blocking). Refusals that can fire after the claim but could be checked before it

**Checks reachable only after `claim()`:**
- `look_rows`' consistency checks (`tf25_look.py:100-120`, `:152-153`). These passed at candidate time on the pinned
  files.
- `look_scene`: "rows lack DOQQ statistics" (`:173-177`).
- `feature_table`: "a row lacks the DOQQ band medians" (`tabular.py:96-99`).
- The chip store's layers and chip shape (`lite/data.py:264-270`).
- The TabPFN cap, read from the registry (`litev2_comparators.py:103-112`). The FREEZE does not pin its value.
- The S9 target list (`litev2_comparators.py:85-86`).
- The in-look reproduction (`lite_tf25_look.py:499-501`).

**Conflict with §23.7.** §23.7 says the refits reproduce "before the look … otherwise stop and record a deviation".
In this design a non-reproduction cannot stop without spending TF25.

**What lowers the risk.** The rehearsal (68 / 68). But the rehearsal uses cached val_p2 features
(`H.feature_store`), so it never runs `look_rows`, `look_scene`, `look_chips`, `look_features` or `score`.

**TabPFN is not chunk-invariant.**
- val_p2 turb_fnu moved by 0.0023 MdSA. The only cause is the predict-chunk composition: 2,000-row chunks
  (`tabular.py:430`), and the second chunk held 326 rows in the rehearsal against 173 originally.
- In the look that chunk will hold 1,956 rows.

**Fix.**
- Add a `precheck()` in `cmd_predict` before `claim()`:
  - `look_rows()`;
  - every look `naip_item_id` present in the TF25 scene file, with finite band p50s (the statistics file only, no
    chip);
  - every chip id `ok` in the index, with its shard present;
  - `layers == NAIP_BANDS`;
  - `tabpfn_cap() == 10,000`, pinned in the FREEZE;
  - the S9 target list;
  - the environment (F7).
- Make a passing rehearsal on the final pin a FREEZE precondition.
- Predict TF25 rows with TabPFN in a separate call from the validation blocks, so the validation chunks are those of
  the original run and reproduction is exact.
- Strongest option: persist the refitted comparators before the claim, with hashes in the FREEZE, and only predict
  after it (M3's option 2).

### F7 — Medium (blocking). Environment and look device are recorded but not verified

**Environment.**
- The FREEZE `device` block (copied from `6557dacf50df`) is never checked by `predict`, and nothing verifies the
  environment before the claim.
- The version list omits:
  - xgboost (S9; installed 3.2.0);
  - onnxruntime (the carrier; 1.31.0);
  - scipy (the `wqp_v2` de-duplication; 1.17.1);
  - pyarrow (26.0.0).

**Device and threads.**
- `cmd_predict` refuses only an empty or multi-device `CUDA_VISIBLE_DEVICES` (`lite_tf25_look.py:475-477`; mutant M25
  survives). GPU 9 and its UUID `GPU-67e946d6…` are never checked.
- The FREEZE says `torch_threads: 4`, but `predict` runs the whole process at 6 (`:47-51`, `:66`, `:121-122`), not
  only the refits as D23-11 states.

**Fix.**
- Put an `environment` block in the FREEZE: the versions above, CUDA, cuDNN, the driver and the GPU UUID.
- Verify it before the claim and again before `score`.
- Refuse unless `CUDA_VISIBLE_DEVICES == "9"` and the UUID matches.
- Correct the thread statement, or drop to 4 threads after the refits.

### F8 — Medium (blocking). The FREEZE code closure misses modules imported at run time

**Where.** `code_closure` (`lite_tf25_look.py:299-317`) hashes `sys.modules` after importing the frozen scripts,
`tf25_labels` and `wqp_v2`. Modules imported inside functions are missed. None of these is in pin 13 or the
candidate:

| Module | Why it matters |
|---|---|
| `sentinel/models/chemtox/tabpfn_model.py` | The TabPFN loader and sklearn shim that S10 runs through (`tabular.py:417`). |
| `sentinel/models/lite/export.py` | The ONNX Runtime session options of the carrier (`litev2/export.py:218`). |
| `sentinel/core/runlog.py` | `TrainingRun`. |

**Fix.** Build the closure from `sys.modules` at the end of a rehearsal, or import these modules before hashing. Add
them to the pin and the FREEZE.

### F9 — High (blocking). The guards in the brief are not protected by tests

**Result.** 33 single-edit mutants were each applied to a scratch copy and run against the two TF25 test files:
9 were killed and **24 survived**. The full table is in §3.

**Confounded tests:**
- `tests/test_lite_tf25_look.py:167-168`: a second claim already fails on the O_EXCL marker, so removing the
  registry-row refusal survives.
- `:178-184`: `check_sealed` already fails on the modified file, so removing the `SCORED.json` / scoring-row refusal
  survives.

**Not covered at all:** no test imports the look script, and no test covers `tf25.stratum_of`.

**Fix.** Add one test per guard that fails on its mutant, all on synthetic data with stubs:
- the claim comes before any TF25 load (a stub loader that raises if no open claim exists);
- labels are read only after the seal (a stub `load_wqp_v2` that raises without a sealed row and when called from
  `predict`);
- rescoring is refused by registry rows alone and by `SCORED.json` alone (separate tests);
- a second claim is refused by registry rows with the marker absent;
- the abort record on exception, `KeyboardInterrupt` and SIGTERM;
- the S2 guard (F17);
- the stratum filter, and the F5 exclusion;
- refit tolerance, required-refit presence and S8 exactness;
- `verify_pins`, the closure check and the environment check;
- the device check;
- populations, including F1's aliases;
- `dt_label_days` from keys.

### F10 — Medium (blocking). The authorisation is not bound to the lead, and the FREEZE is not bound to the reviewed candidate

**Where:**
- `cmd_authorise` (`lite_tf25_look.py:463-470`) lets any caller write the row, with any `--by`.
- `require_authorisation` (`tf25_look.py:294-303`) checks only that the fields are not empty.
- `cmd_freeze` (`:443-450`) freezes whatever the candidate file holds at that moment.

**Fix.**
- The lead writes the authorisation with a lead tool that records `extra.written_by = "lead"`, as
  `scripts/lead/stamp_prereg.py` does. `require_authorisation` checks that field and the writing script.
- Remove M7's `authorise` subcommand, or gate it.
- Add `freeze --expect-candidate <sha256>`, which refuses any other candidate.
- Optionally, refuse `predict` while the FREEZE or a closure file is uncommitted. The lead's order is FREEZE, then
  commit and push, then the authorisation.

### F11 — Low. The reproduction check does not require every required refit to be present

**Where.** `lite_tf25_look.py:273-292`.
- A required comparator with no registered cell, or missing from `tab`, simply drops out. `bool(req)` asks for only
  one entry overall.
- The S8 exactness check uses `nanmax` (`:202`), so a mismatch in the NaN pattern passes.

**Fix.**
- Assert that every name in `REQUIRED_REFITS` is present with its expected cell count:
  - 7 each for S1–S5, S7, S8, S10 and S11;
  - 3 for S9;
  - 66 in total, plus the 2 S8-nested blocks.
- Use `np.array_equal(…, equal_nan=True)` for S8.

### F12 — Low. Statistics against §23.8

1. **Bootstrap size.** A2 comparisons in the descriptive strata use B = 2,000 (`lite_tf25_look.py:102`, `:601-603`).
   §23.8 pins B = 10,000 for A2. Use 10,000, or record a deviation.
2. **Ensemble credit.** The `fixed` role credits the 3-seed **ensemble** against the fixed comparators, with Holm
   (`:540-544`, `:566-567`). §23.4 credits the ensemble only against X8. §23.8's comparison is the carrier
   (`carrier_fixed`) plus every FP32 seed. Rename the role to "ensemble vs fixed (not credited)", or drop it.
3. **Every-seed summary.** `ST.every_seed` is never called, so the every-seed rule is left to the write-up. Compute it
   and register it.
4. **Equal prominence.** Only A2 is the registered value; the row-weighted difference sits in `extra`. For equal
   prominence, register it as its own row.
5. **turb_ntru.** It is labelled but never scored. Say so in the FREEZE.

### F13 — Low. Denominators

- Secchi and chl-a are scored on lake/reservoir rows only (`evaluate.py:107`).
- The candidate's counts are over every class: Secchi in `test_tf25` is 255 chips and 195 water bodies, and entry 23's
  power table is 265 and 199.
- The FREEZE's "populations" note discloses this.
- The write-up must:
  - quote the scored `n` and `n_groups` from the registered rows;
  - never present 195 or 199 as the Secchi primary denominator;
  - state that the planning MDE of 4.465 was computed over every class, so it is optimistic for the lake population.

### F14 — Low. Score artefacts are not anchored

**Where.**
- `labels.parquet`, `label_report.json` and `results.json` are written unhashed and writable (`:594-595`, `:605-607`).
- `SCORED.json` (`:633`) and the score rows carry neither their sha256 nor the `SHA256SUMS` sha.

**Fix.** Hash these files and set them to 0444. Record the hashes in `SCORED.json` and in every scoring row.

### F15 — Low. Pinned artefacts are still writable

**Which.** The carrier files, and the TF25 `eligibility.parquet`, `naip_scene_stats.parquet`, chip index and shard.

**Why it matters.** `verify_pins` makes `predict` fail closed before the claim. But a change between verification and
use goes unseen, and so does any change before `score` (F2).

**Fix.** chmod 0444 per the runbook (§5) before the FREEZE.

### F16 — Info. `score` loads the whole national WQP table

**Where.** `:588`. The table covers 5 targets, every year and every site, including M2 test-role rows from 2024 on,
before it is filtered to TF25 sites.

**Status.** No value outside a TF25 cell reaches an output: the tests and the code agree.

**Suggestion.** F2(a)'s spirit favours loading only TF25 sites and their neighbours within 100 m (for the
de-duplication).

### F17 — Low. Sentinel-2 input: no guard

**Status.** The property holds by construction (§1), but nothing enforces it, and mutant M4 survives.

**Fix.**
- Assert that `s2_chip_id` is null on every look row.
- Assert that the look's feature columns are within a frozen allowlist: the 98 + 30 + 56 columns.
- Refuse any teacher read in the look process.
- Test each of these.

### F18 — Info. M2 buffer points

`tf25.orbit_test_role` drops a site only when its own role is `test`. A non-lake TF25 site inside the buffer of an M2
test-role lake keeps its own role. Those sites are not M2's headline (in-lake rows only), so this is not a violation.
Report their count.

### F19 — Medium (process). This review is not the whole of §23.10

**What L3 requires.** "The `litev2` review (§23.10) has passed" before the look.

**What this review covers.** The look path only. It does **not** cover:
- the D3 re-implementation check of P2a, P2b, P3a and P3b;
- the nested S8 cross-fit;
- the WaterMAE module;
- the per-seed registration script and the D2/D3 scripts;
- `tf25.py` beyond the strata and exclusions.

**What the lead must do.** Confirm that another review covers these, or commission one.

---

## 3. Mutation testing

**Method.**
- Each mutant is one exact-string edit of a scratch copy (`probes/mutants.py`, `probes/run_mutants.sh`).
- It was run against `tests/test_lite_tf25_look.py` and `tests/test_lite_tf25_labels.py`.
- The unmutated scratch copy gives 40 passed.

| # | Mutant | Result |
|---|---|---|
| M1a | `claim()` removed from `predict` | **survives** |
| M1b | TF25 rows and chips loaded before the claim | **survives** |
| M2a | `score` reads labels without `check_sealed` | **survives** |
| M2b | `predict` calls `load_wqp_v2` before the seal | **survives** |
| M3a | rescore refusal removed (`SCORED.json` and rows) | **survives** |
| M3b | rescore refusal by registry rows removed | **survives** |
| M3c | rescore refusal by `SCORED.json` removed | **survives** |
| M4 | an S2 pairing id reaches the TF25 rows | **survives** |
| M5a | dropped strata kept in the look rows | **survives** |
| M5b | `STRATA` gains `dropped_m2` | **survives** |
| M6a | refit tolerance 0.01 → 1e9 | **survives** |
| M6b | reproduction failure no longer aborts | **survives** |
| M6c | `reproduction_pass` forced true | **survives** |
| M6d | S8-nested exactness → tolerance 1.0 | **survives** |
| M7 | claim refusal on existing rows removed | **survives** |
| M8 | seal-once refusal removed | killed |
| M9 | `open_claim` pid/host binding removed | **survives** |
| M10 | `verify_pins` never refuses | **survives** |
| M11 | code-closure check disabled | **survives** |
| M12 | authorisation not required | killed |
| M13 | `load_frozen` accepts a candidate | killed |
| M14 | abort record removed from `predict` | **survives** |
| M15 | censored-with-value guard removed | killed |
| M16 | partition guard removed | killed |
| M17 | sample-key guard removed | **survives** |
| M18 | modified sealed file accepted | killed |
| M19 | unlisted sealed files accepted | **survives** |
| M20 | Secchi and chl-a scored on every class | **survives** |
| M21 | `dt_label_days` no longer from keys | **survives** |
| M22 | A2 becomes row-weighted | killed (3 tests) |
| M23 | tie rule → \|ΔS\| < 0.01 | killed |
| M24 | fence: one fixed comparator suffices | killed |
| M25 | the device check accepts any list | **survives** |

**Every guard the brief names survives** (M1–M7, M14), and so do the refit tolerance (M6), the exclusions (M5) and
the S2 refusal (M4).

---

## 4. The brief, point by point

1. **Single-look guard.**
   - The claim and the seal happen once. Scoring does not: F3 (retries, no lock) and F1.
   - Imagery, features and predictions load only between claim and seal. TF25 keys are read before the claim by
     design (lock and candidate).
   - Labels are read only after the seal and only through `load_wqp_v2`, by code reading, but no test enforces it
     (M2a, M2b) and `score` is not frozen (F2).
   - Rescoring is refused once a scoring row exists (F3).
   - Not every refusal runs before the claim (F6).
   - The three label checks: F3, which gives the answer and the safe design.
   - Signals: F4.
2. **F2.**
   - (a) M2 test-role water bodies: holds, through the stamped strata and the look's filter (untested).
   - (a) No S2-input model: holds (F17 for the missing guard).
   - (b) Holds (verified).
   - (c) **Does not hold** (F5).
   - (d) The exclusion list and floors match the amendment: reserved 729; M1 `sonde_split` test sites (the same file
     as EW-v2's split, `fd4bb14f…`, so plan §6.0's EW-v2 item is covered); M6 Track-N test; M2; Test-N, `test_time_n`
     and `test_p2` (but see F5); the 2 km buffer; floors of 200 chips, 60 units and 40 effective units plus the MDE
     rule. The exception is the precedence defect, F5.
3. **Selection.** Holds (§1): both arms pass the fence, rule S is a tie, `r3dec_cf` is selected, and the carrier is
   INT8 seed 0 with `scope="image"`. Export parity row `49b1225c9eff` holds.
4. **Refits.**
   - The training rows are pre-2024 and hold no TF25 row.
   - Primary, dev and spent4 water bodies are absent from training by construction. Known water bodies are
     training water bodies by definition.
   - 6 threads and the original TabPFN configuration are used.
   - The rehearsal passes. The tolerance is not tested, and required-refit presence is not enforced (F9, F11).
     TabPFN is not chunk-invariant (F6).
5. **Determinism.** GPU 9 FP32 inference is deterministic, and the scorer is thread- and order-invariant. The device
   and versions are not verified (F7).
6. **Statistics.**
   - A2, the row-weighted estimand, Holm-6, N2 and same-sign are implemented, apart from F1, F12 and F13.
   - `dt_label_days` holds.
   - The wording is descriptive throughout. The Holm `reject` fields sit next to `descriptive: true`.
7. **Tests.** §3.

---

## 5. Before the FREEZE

**Blocking:**
- F1–F10, under a new code-pin entry. Each fix needs a test that **fails on the pin-13 copy**.
- The lead's ruling on F5, recorded as a deviation.
- The lead's confirmation on F19.
- In the same regeneration: F11–F15 and F17.

**Then:**
1. Rehearse `predict` **and** `score` on validation blocks, on the final pin.
2. Generate the new candidate.
3. A focused re-review of the changed files and the new candidate.

**Runbook for the lead (the F15 items).**
- chmod 0444 the carrier files, the TF25 `eligibility.parquet`, `naip_scene_stats.parquet`, chip index and shard, and
  the remaining writable pins.
- Run under `nohup`/`setsid` with `PYTHONPYCACHEPREFIX` set, on GPU 9 only.
- Write the authorisation row with the lead's own tool, after the commit.

---

## 6. Evidence and stability

**Evidence.** Everything is in
`/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/lite_tf25_rev/`:

| File | What it holds |
|---|---|
| `sel_check.py`, `reg_cells.py` | The selection and the registered cells |
| `cand_pins.py` | The candidate re-hash and closure |
| `train_dates.py`, `spent4_roles.py`, `testn_wb.py` | Keys and dates only, no label value |
| `probes/probe_score.py` | F1 |
| `probes/probe_register.py` | F3 |
| `probes/probe_signals.py` and `sig_*.log` | F4 |
| `probes/probe_invariance*.py` | Scorer invariance |
| `probes/mutants.py`, `run_mutants.sh`, `mutation_results.tsv` | §3 |
| `base/`, `fixprobe/` (F1 patched, scratch only), `mut/` | The scratch trees |

**Stability.**
- From 02:28 to 02:59 EST, every reviewed file kept its sha256: pin 13 (95 files), the candidate (165), the amendment,
  the lock, the rulings, `tf25.py` and `build_lite_tf25.py`.
- The newest code pin stayed 13.
- The look stayed unclaimed.
- The only repository file I wrote is this review.
- I ran one read-only `git status`. Git may refresh its own index stat cache, as every registry write does.
