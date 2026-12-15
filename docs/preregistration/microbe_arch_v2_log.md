# M3 architecture round v2 — execution log

Execution records only: what ran, when, registry row ids, counts (lead ruling OQ11). Nothing here fixes a design
choice; those go in `microbe_arch_v2_deviations_NN.md`. Times are UTC from `date`. Entries are appended, never
rewritten.

## 2026-11-10

### E1 — stamp
- Lead stamp of the amendment and rulings: registry row `421854a9d225`, 19:41:37 UTC. Released on `lodo` only;
  D2, the EA family, H4 and GAS-3 closed.

### E2 — Step 0 (code and tests only; no development number)
- 23:27 UTC: `pytest tests/test_microbe.py tests/test_microbe_testlook.py tests/test_microbe_niche.py
  tests/test_microbe_archv2.py tests/test_microbe_wq.py` → 130 passed, 0 failed, 0 skipped (first full pass
  20:27 UTC; rerun after the slot-#8 gate change asked by the lead, see E5).
- Two defects found by the new tests and fixed before any run: the feature cache key of `v4mr.features` did not
  cover the QMP table or the samples table; the fold cache key of `niche._fold` did not cover the held-out
  context. No run had used either cache.
- `scripts/data/microbe_geo_counts.py` retired: mode 0444, sha256 unchanged
  (`692744722be6f0317d826d96bd445287a278ee842e2295a0c9164a731092f987`), not run again.
- `processed/microbe_wq_geo/protected_labels.parquet`: mode 0440. `counts.json` left as built (lead, 23:30 UTC).
- Deviations file 01 sent to the lead for review and stamp: sha256
  `a3fdc1ed74468123c96e744b88a25958762487e2f5106178b50d6f9a96245a58`. Not stamped yet; its five keys are closed.

### E3 — record owed under ruling L7 (a)
- Grouped EA runs with ENA `collection_date` on or after 2023-10-01: **98** (50 in EA-dev, 48 in EA-test).
  Counted from `microbe_arch_v2_evidence/ena_PRJEB90117_samples.tsv` and `ea_partition.json` (titles matching
  the partition script's pattern; recount 23:28 UTC, same numbers).
- These runs stay in M3's EA partition under lead ruling 4b (`LEAD_DECISIONS_20261110.md`): M3's EA track uses
  sample-based biofilm data with its own partition; M6 reserves Hydrology-API sonde data; the biofilm chemistry
  is outside M6's sonde reservation; no overlap.

### E4 — record owed under ruling L7 (b): source of "1,620 of 1,649 linked by id" (`microbe_ea_protocol.md` §2.5)
- Source: one command run by M3 on 2026-11-10 at 15:41:08 UTC, before the rulings file existed. It streamed the
  authors' file `Example_data/filtered_metadata_normal.csv` (GitHub `Micro-Biology/Warren_et_al_-_microbial_indicators`,
  `HEAD`) from `curl` into a Python process run with `-I`. The file was not written to disk.
- The process kept the first three fields of each row (`ANON_ID`, year, date), printed the row count (1,620), the
  first four (id, year, date) triples, and the number of `ANON_ID` values found among the 1,649 ENA
  `sample_title` values (1,620 of 1,620).
- **Disclosure.** That file also holds the label columns (3-month-mean TON / nitrate). Its bytes passed through
  the process once. No label value was printed, stored, summarised or used, then or since. This was a read of
  the label file's id columns before ruling L4 made the header check the only exception; since the rulings no
  EA label file has been downloaded or opened.
- "1,649" is the run count of the ENA sample report (`n_runs` in `ea_partition.json`).

### E5 — slot #8 gate form (agreed with the lead, 23:30 UTC)
- The lead writes the D1-gate evaluation as a registry row: experiment `microbe/d1_gate_evaluation`,
  `extra.d1_gate` = "pass" or "fail", `extra.written_by` = "lead". `--slot8-row` requires all three (tested).

### E6 — header check of `water_chem.csv` (ruling L4)
- Script written, **not run**: `scripts/data/microbe_ea_header_check.py`. It waits for the lead's written
  approval of its sha256. Licence row for Zenodo record 18668846 `water_chem.csv` added to `docs/licenses.md`
  (CC BY 4.0, column names only).

### E7 — correction to E2 (times)
- The full five-file test run after the slot-#8 gate change ran 23:29:21–23:31:57 UTC (130 passed), not at 23:27.
  Two tests of the GEO power script were added afterwards (E9); the full set is rerun before the D1 run (see E11).

### E8 — header check run (ruling L4)
- Lead's written approval of sha256 `90afcfd9b4f8cb7298c770161e9f4adbf9b0c0b4f6e494450d50e9f2a48c0705` received.
  Run once at 23:33:24 UTC as `python -I -B scripts/data/microbe_ea_header_check.py`; sha verified immediately
  before; exit code 0.
- Output `microbe_arch_v2_evidence/ea_water_chem_header.json`, sha256
  `920f90fe7962e4cc9e58ea1ea48c1ea74c0a5160d4b706ba66d576843c2cdb03`, 19 column names: one empty name (first
  column), then `Alkalinity_combined`, `Alkalinity_grans`, `Alkalinity`, `Ammonia_N_unionised`, `Ammoniacal_N`,
  `DOC`, `Chloride`, `Conductivity`, `Nitrate_N`, `Nitrite_N`, `TN_oxidised`, `Orthophosphate`, `DO`, `DO_sat`,
  `TP`, `SiO2`, `Water_temp`, `pH`. Script and output set to mode 0444. No data row was kept.
- Lead (same message): the E4 disclosure is repeated in the EA-family deviations file when that file is written;
  no stream of a file that carries label columns from now on.

### E9 — GEO power script (code only; key `GEO_POWER` closed)
- `scripts/eval/microbe_geo_power.py` written with two tests. Its SE reproduces the eight `paired_se_site` and
  MDD values of `microbe_split_lodo_x001_report.json` exactly (largest absolute difference 0) from the
  existing-track family-P development out-of-fold files, which are the files that report was made from. The
  reference method is the 95% percentile-interval width of the paired site bootstrap divided by 2·z₀.₉₇₅.
  Not run on family G: it refuses until deviations file 01 is stamped.

### E10 — first development run of the round; file hashes at that moment (23:34:47 UTC)
- First run: tier-0 baselines on the GEO family (`global_mean`, `context_ridge`, `context_rf`, then
  `--tier0-best`), `lodo`, family G, CPU, started 23:34:3x UTC. They run first because `context_rf` is the
  MSE-skill reference of every later family-G score.
- sha256 at that moment:
  - `scripts/train/microbe_arch_v2_cv.py` 30b291305908b816b7cf842b47ad403525e64d7fd50a2b2ec85e59ad36d54dca
  - `scripts/train/microbe_cv.py` bc3e974e1644ccdd5d755917aebe280c3da33af0fc97cba7b36fa737d0e8b381
  - `sentinel/models/microbe/archv2.py` a60da848d325b137ac3ba04b9c8c649006d8c674bdf77e05b7a6bc7213b471fb
  - `sentinel/models/microbe/niche.py` 055ad4dab8d74e5b9e15d6dfe2fe3a077ec7fb510354407f2ccdee7b01c1b762
  - `sentinel/models/microbe/v4mr.py` 3638553f6ef813880286066999498120144ff6bf8b643a9c5fbcbae519777891
  - `sentinel/models/microbe/wa.py` 77ebca08614f344e61751f71281bc038b881df2d83770eef3119e1a3ac1dd59c
  - `sentinel/models/microbe/baselines.py` 8279d7d0b7fe8588662fa7036512c6c8233bf0230a573b75f919f5ec1820da04
  - `sentinel/models/microbe/stamp.py` 279783d42d048eabc91995fb1fea43b85419d31654ee17cae926529a46298c6f
  - `sentinel/models/microbe/design.py` 3902fa796b69f7bc8ce526c5f90d2288f782820e6d302161cead8c2fdf768109
  - `sentinel/models/microbe/splits.py` 4ffa0ee9c10d4bbf219a6a00f72a829215c1baee8934c1e027df46fe58bc7ec7
  - `sentinel/models/microbe/evaluate.py` 701a97127823c5ddf50acdded952fda013d2959890258d961eb3f02b3613c295
  - `sentinel/models/microbe/features.py` 22200785ccdc9103c3570b5423f88dcd41537280ae8de479f09ea825f1741365
  - `sentinel/models/microbe/cv.py` 5c34c33aa9da0f8e93e85be8cd28bfa88a9f85797704949cf1ca2cd3bb92ede4
  - `sentinel/data/microbe_geo.py` 4140ac21951879c0d5f6fc84bb98d0190a9266e06c911e88996a94456719bea3
  - `scripts/eval/microbe_qmp_confound.py` 28cd176182a19a261cd581b10c3becde741e1f8050b8db6d208707cb154d3fd4
  - amendment 022841f3e94498efd94b4258449730472f790c5c2ef800556350cfe55d82eb6a; rulings
    e148a09def685f6fa730650e24ba384389daa1fe44d29c07151568da028ecd95

### E11 — full M3 test set rerun (23:35:30–23:38:28 UTC)
- 132 passed (five M3 test files; `tests/test_microbe_archv2.py` sha256
  7c6c25038e6764ee332237515aa88d1424b603ec5fb20626b13e61cddad34629, 61 tests). Code changes after this entry
  (E15 onwards) get their own full rerun before the first D1 development run.

### E12 — deviations file 01 stamped
- Lead stamp: registry row `ccbf6d0e2fb5` (experiment `microbe/prereg_snapshot`), 2026-11-10T23:39:24Z, for
  `microbe_arch_v2_deviations_01.md` (sha256 a3fdc1ed…5a58). The amendment's stamp stays row `421854a9d225`
  (19:41:37Z). `microbe_arch_v2_dev01_lead_rulings.md` (sha256
  25b00774eba005c2bd73abb6fd838f886d3cbd531ec09925db95ff71acbcb86c) wins where it differs from deviations 01;
  read in full. Released on `lodo`: `niche_s_a0`, `xgb_v4clr_mo`, the calibration diagnostic.
- No M3 code compares a stamp row id with a fixed value.

### E13 — D1 train-only smoke test (amendment §2.5); D1 held
- `sentinel_runs/microbe/cv_archv2/niche_s_smoke_train_only.json` (fold 1 training events only; no held-out row,
  no metric): convergence rule passed (largest first-step failure share 0.008576 ≤ 0.05); 66,006 units; fit
  0.0135 CPU-h; inversion of 1,166 training rows 0.081–0.092 CPU-h per N_eff value; projected 9.105 CPU-h for
  the run that serves both families, against 6 CPU-h in §2.5 and in the runner.
- D1 held; two questions sent to the lead (reading of "per track"; fold shards). No development number of
  `niche_s` exists.

### E14 — lead ruling of 2026-11-10 on the `niche_s` CPU budget (§2.5) and fold shards (received 23:44 UTC)
- A. Budget: the stricter reading. A track is a development scheme (§1.2, §2.2: `lodo`, `lodo_x001`). One
  `niche_s` run on one scheme has 6 CPU-h, whatever number of target families it serves; `lodo_x001` later has its
  own 6 CPU-h. The runner's 6 CPU-h constant stays.
- Order, all train-only, each logged before the next: (1) finish the 1–2 BLAS-thread timing; thread count is not a
  model setting; fix one value and log it. (2) A pure implementation speed-up (same objective, solver, stopping
  rule, vocabulary) is allowed before the first development run; verify it on the train-only smoke output and log
  the largest absolute difference of the posterior modes against the current smoke file, and that the first-step
  failure share is unchanged. (3) If the projected CPU time of the full-vocabulary `lodo` run is then ≤ 6 CPU-h:
  run as specified, full vocabulary. (4) If still > 6 CPU-h: apply the pre-declared restriction (units in ≥ 3
  training events), declared in the log before the run; repeat the train-only smoke test on the restricted
  vocabulary (convergence rule ≤ 5% and projection ≤ 6 CPU-h must hold); then run; same configuration, because no
  development number has been read. The choice between 3 and 4 is made from the train-only timing alone; not both.
- B. Fold shards approved: one process per outer fold or group of folds, same code path per fold, the thread
  count fixed in step 1, at most 6 threads in total across the `niche_s` shards running at one time. A shard
  writes predictions and its own CPU time only; it computes, prints and logs no metric. One merge-and-score step,
  once, after all 19 folds are present; it sums the CPU time over the shards and refuses to score if the sum is
  > 6 CPU-h (then step 4 applies; the rerun is the same configuration). A unit test on synthetic data shows that
  sharded output equals unsharded output (exact equality of the merged prediction table) before the run. The same
  pattern may be used for `niche_s_a0` and the other inversion-based entries, each with its own budget.
- Owed: the notice when the first real D1 shard is live (PIDs, thread count, full or restricted vocabulary).

### E15 — ruling E14 step 1: thread count of the inversion-based models fixed at 1 (logged 00:10 UTC, 2026-11-11)
- Train-only timing (fold 1 training events, 292 of them, N_eff 100, code at niche.py sha256 055ad4da…c1b762):
  1 BLAS thread 58.55 CPU-s / 58.50 s wall; 2 threads 65.47 / 57.26; 6 threads 91.22 / 56.63. Largest absolute
  difference of the posterior modes between 1 and 6 threads: 7.52e-8. No held-out row, no label comparison.
- Fixed: 1 thread for every inversion-based model (`niche_s`, its variants, `xgb_nichez_context`), sharded or
  not (`NICHE_THREADS = 1` in `scripts/train/microbe_arch_v2_cv.py`). Other models keep 6.

### E16 — ruling E14 steps 2 and 3: implementation speed-up verified; full vocabulary (logged 00:10 UTC)
- Change (`sentinel/models/microbe/niche.py`, sha256 055ad4da…c1b762 → 32d01a52205836827f3ba645c115ac284fca25596
  c1c66bed31084e650a0f07c): the per-event Hessian of the inversion is assembled for a chunk of events at once from
  precomputed second-moment features of the units (`moment_features`, `cov_from_moments`) instead of one event at
  a time (`cov_rowwise`, kept for the unit test). Objective, solver, step rule, stopping rule and vocabulary
  unchanged. Unit test: batched = row-wise Hessian on synthetic data (`tests/test_microbe_niche.py`).
- Verification, train-only (fold 1 = domain D01, 1,166 training events, 66,006 units, 1 thread, N_eff 10 / 30 /
  100 / 300 / 1000; old code = copy at sha 055ad4da…, new = repository file). No held-out row; no prediction
  compared with a label.
  - Largest absolute difference of the posterior modes (17 dimensions; SD of the modes 0.54–0.71):
    7.82e-8 / 1.28e-7 / 1.80e-7 / 5.15e-8 / 3.47e-8. Largest over all: 1.80e-7. No event differs by more than 1e-6.
  - First-step failures: 10 / 1 / 2 / 1 / 8 of 1,166 with both codes, the same events (shares 0.008576 / 0.000858 /
    0.001715 / 0.000858 / 0.006861, as in the smoke file of E13). Exact-Hessian flag identical event by event.
  - Number of Newton steps differs for 224 / 94 / 11 / 8 / 6 events (round-off at the stopping test); their mode
    differences are within the figures above.
  - Largest absolute difference of the posterior SDs: 2.04e-7.
- CPU time at 1 thread: inversion of the 1,166 events 207–222 CPU-s per N_eff with the old code, 71–79 CPU-s with
  the new; fit 23.4 / 27.3 CPU-s. Projection for the full-vocabulary `lodo` run (formula of the smoke test):
  old code 6.195 CPU-h, new code 2.567 CPU-h.
- Step 3 applies (2.567 ≤ 6 CPU-h): `niche_s` runs as specified, full vocabulary. Step 4 (restricted vocabulary)
  is not used and is not run.
- Evidence files: `sentinel_runs/microbe/cv_archv2/niche_s_speedup_check/` (modes of both codes, the two scripts,
  the old module).

### E17 — family-G tier-0 tables finished; TabPFN comparators started (logged 00:10 UTC)
- `cv_archv2/lodo/G`: `global_mean`, `context_ridge`, `context_rf` (seeds 0–2), `tier0_best` finished
  23:34–23:48 UTC, 2026-11-10 (registry rows of experiment `microbe_arch_v2_cv`).
- Started through the GPU lock helper, settings and seeds as specified: `tabpfn_v4clr` family P (GPU 1, 23:49:49
  UTC), `tabpfn_v4clr` family G (GPU 3, 23:50:12 UTC), `tabpfn_clr` family G (GPU 4, 23:50:36 UTC). GPU 2 not
  used.

### E18 — code changes after E11 (dev01 rulings D1–D8, D11; fold shards of E14); full test rerun (logged 00:20 UTC, 2026-11-11)
- Changes, all before any `niche_s` development number; none alters a prediction of a model that has a development
  number (tier-0 family-G tables; the three TabPFN runs of E17 were started before these edits and use the runner as
  loaded at their start):
  - `sentinel/models/microbe/stamp.py` (D11): only registry rows with `extra.written_by` = "lead" count as a stamp
    of the amendment or of a deviations file. On the real registry: amendment stamped (rows `421854a9d225`,
    `ccbf6d0e2fb5` both carry the mark), keys A0, XGB_V4CLR_MO, CALIBRATION, NICHE_S_QMP, GEO_POWER released by
    `ccbf6d0e2fb5`; D2, EA, H4, GAS not released.
  - `sentinel/models/microbe/archv2.py` (D1, D8): `gate` applies the release key and the slot-#8 row check of
    `<base>` to `<base>_qmp`; `niche_s_qmp` needs the id of the single registry row of experiment
    `microbe/g10_choice` whose `extra.g10_entry` is G1.
  - `scripts/train/microbe_arch_v2_cv.py`: `NICHE_THREADS = 1` (E15); `niche_s_qmp` in COUNTED (D8); `--g10-row`;
    `--shard-folds` (predictions, label-free diagnostics and CPU time of the listed outer folds; no metric, no
    registry row except `run_failed`) and `--merge-shards` (all folds present, one configuration and one code
    state, CPU time summed over the shards; over budget → `run_failed` row, no prediction file read, no metric).
    Each fold goes through `archv2.oof`, the code path of the unsharded run.
  - `scripts/eval/microbe_qmp_confound.py` (D5–D7): a non-finite laboratory share fires the rule; the script
    refuses if its output exists; the output is created exclusively. Not run yet.
  - `scripts/eval/microbe_geo_power.py` (D2–D4): pairs = each finished entry against every §7.4 comparator (plus
    the two context comparators for G1 and G8); SE from the 95% interval width; scaling sqrt(1,215/214) for every
    target; `--not-run ENTRY=REF`. Not run.
- Tests added (`tests/test_microbe_archv2.py`, 61 → 74 tests): lead mark on stamp rows; D1 twins
  (`xgb_v4clr_mo_qmp`, `xgb_v4mr_stack_qmp`); D8 G10-choice row; D6 non-finite share (three cases) and D7 run-once;
  D2–D4 power file (24 pairs with G3 reported as not run, 29 with all five entries); shards: the merged prediction
  tables of `niche_s` and `xgb_nichez_context` (both families, seed files included) equal the unsharded tables bit
  for bit on the synthetic design, scores and registry values equal, a shard writes no registry row and no score
  file, the merge refuses a missing fold, another configuration, another code state and a CPU sum over the budget.
- Full M3 test set 00:14:01–00:20:21 UTC: 146 passed, 0 failed, 0 skipped (five files; 1 thread).
- sha256 now:
  - `sentinel/models/microbe/niche.py` 32d01a52205836827f3ba645c115ac284fca25596c1c66bed31084e650a0f07c
  - `sentinel/models/microbe/stamp.py` 505343e35abf54d25a241af8d9fe15931c8d63493ce76b58fd1c95bcdd62bd61
  - `sentinel/models/microbe/archv2.py` a92bbf5529795592ca36f54a2520a2d089f72e1c89c53fce87edf9ce649893ce
  - `sentinel/models/microbe/v4mr.py` 3638553f6ef813880286066999498120144ff6bf8b643a9c5fbcbae519777891 (unchanged)
  - `scripts/train/microbe_arch_v2_cv.py` eef84f4a002360805ebe90d6432345ce877f4ed64134008e0462c83a97b4a8db
  - `scripts/eval/microbe_qmp_confound.py` 26c1dae5b8bd62015102df33e5ac7ac6d050576aa92fb925b7bd58d76d47cc04
  - `scripts/eval/microbe_geo_power.py` 2eeabb69d5cc63df9d3db0d8b2ef3d05e42dd2d86c66a3ad6354c8e37c5719fc
  - `tests/test_microbe_archv2.py` d48b4280fc7ff24d3ff40f7bef58f6bf7abb9d6eb907dc11b4a49941e568613a
  - `tests/test_microbe_niche.py` 5f4de56342c0ea070fa659b591fa2baed6cc67c30c9ac57d8261b54671c44edd

### E19 — QMP confound check run once (00:21:14–00:21:17 UTC, 2026-11-11); D1 shards queued (logged 00:21 UTC)
- `scripts/eval/microbe_qmp_confound.py` (sha256 26c1dae5…cc04), after the D1/D6/D7/D11 changes passed their tests
  (E18). Label-free: `qmp_features.parquet`, `qmp_meta.parquet` and ids only. Output
  `sentinel_runs/microbe/cv_archv2/qmp_confound.json` (sha256
  a338b58c60614efea40c0aaa944b8dd0f443547b048363c377725abb43dfad19); 16 registry rows of experiment
  `microbe_arch_v2_qmp_confound` (last id `01ea6ca3de74`). The first output stands.
- Share of the variance of `qmp_load` explained by the qPCR laboratory (2 laboratories): development events
  0.2102 (n = 1,159), all four blocks pooled 0.3881 (n = 1,966). Both finite and ≤ 0.5: the rule has NOT fired;
  +QMP results are not restricted to descriptive by this rule.
- Reported with every +QMP result, as §5 requires: the qPCR batch explains 0.4892 (development, 153 batches) and
  0.7434 (all blocks, 251 batches) of the variance of `qmp_load`; laboratory explains 0.2818 / 0.4841 of
  `qmp_log_copies`, 0.0327 / 0.0934 of `qmp_log_dna`, 0.0082 / 0.0011 of `qmp_log_volume`.
- D1 fold shards (`niche_s` + `xgb_nichez_context`, 6 processes at 1 thread, folds 0-6-12-18 / 1-7-13 / 2-8-14 /
  3-9-15 / 4-10-16 / 5-11-17, full vocabulary) are queued behind the load rule of the lead's 23:45 UTC instruction
  (start when the 1-minute load is ≤ 40; it is 50–57 from other workstreams' jobs). Launcher
  `sentinel_runs/microbe/logs/archv2_niche_shards.sh`, status file `archv2_d1_shards.status`.

### E20 — lead rulings A–C (received about 00:24 UTC, 2026-11-11); first D1 shards live 00:25:35 UTC (logged 00:29 UTC)
- The lead accepted E15–E19 as reported and ruled on three questions of M3.
- **A (load figure).** The six one-thread D1 shards start regardless of the 1-minute load: the "≤ 40" figure is a
  hygiene figure of the launcher, not a stamped rule; rule 5 of the round says ≤ 6 threads per job and CPU jobs
  sequential per workstream, and six one-thread shards are one 6-thread job. Conditions: (1) the 1-minute load and
  the time are logged at launch and at the end; (2) the D1 shard set is the only CPU job of M3 while it runs
  (TabPFN on GPUs continues); (3) CPU time is the sum over shards, measured as before; if a stamped CPU cap is
  reached M3 stops and reports — no restart and no setting change without a ruling.
- **B (long comparators).** The fold-shard pattern may be used for `rf_clr_tuned`, `xgb_clr_tuned`,
  `xgb_clr_stack`, `xgb_v4mr` and `xgb_v4clr_3000`, under the E14 conditions without exception: same code path per
  fold; every seed and every inner tuning split a function of the fold only, never of the shard or of the order;
  shards write predictions and CPU time only and compute no score; one merge-and-score step; the synthetic
  bit-for-bit equality test (sharded = unsharded tables) passes for EACH of these models before its real run;
  ≤ 6 threads per model in total; one model at a time; CPU time = sum over shards, counted against that model's
  stamped budget; a model stays a counted model (a re-run is refused). The "≤ 2 h" figure of rule 5 is the GPU-lock
  limit; a CPU-only shard that runs longer is not a breach; a shard is restarted only by the stamped rerun rule
  (infrastructure failure, logged).
- **C (`xgb_v4mr` budget).** Train-only timing of `xgb_v4mr` first, after the D1 shards and not beside them; the
  projection goes to the lead; if it is > 6 CPU-h per track `xgb_v4mr` is held until the lead rules. M3 invents no
  fallback.
- The lead noted the QMP confound result of E19 (rule not fired; first output stands; batch share reported with
  every +QMP result). Unchanged: nothing not released is touched; no git commit.
- **Done on ruling A.** The waiting launcher of E19, the load-gated comparator queue A and the block-model timing
  job were stopped at about 00:25 UTC; none had started a process (status file: one `waiting` line only; no
  `_shards` folder existed). The launcher `sentinel_runs/microbe/logs/archv2_niche_shards.sh` got a `MAX_LOAD`
  setting (default 40; `none` starts at once) and writes time and load at the start and at the end. It is not one
  of the three hashed code files; no runner setting and no seed changed.
- **First D1 `niche_s` lodo run on real data live: 2026-11-11T00:25:35Z, 1-minute load at launch 50.88.** Six CPU
  processes, 1 thread each, full vocabulary (E16), `--models niche_s xgb_nichez_context --shard-folds …`:
  PID 2433462 folds 0 6 12 18; 2433463 folds 1 7 13; 2433464 folds 2 8 14; 2433465 folds 3 9 15; 2433466 folds
  4 10 16; 2433467 folds 5 11 17. All six alive at 00:28:12Z at 0.93–0.96 of one core each (1-minute load then
  61.68). Status file `sentinel_runs/microbe/logs/archv2_d1_shards.status`, logs `archv2_d1_shard{0..5}.log`.
  Notice sent to the lead at 00:28 UTC.
- Code state the merge will require (unchanged since E18; not edited until both merges are done): `niche.py`
  32d01a52205836827f3ba645c115ac284fca25596c1c66bed31084e650a0f07c, `archv2.py`
  a92bbf5529795592ca36f54a2520a2d089f72e1c89c53fce87edf9ce649893ce, `scripts/train/microbe_arch_v2_cv.py`
  eef84f4a002360805ebe90d6432345ce877f4ed64134008e0462c83a97b4a8db.
- M3 jobs running at this entry: the six D1 shards (CPU) and three TabPFN runs on GPUs 1, 3, 4 (`tabpfn_v4clr` on
  P and on G, `tabpfn_clr` on G). Order after the shards: merge `niche_s` and `xgb_nichez_context` once each; the
  `xgb_v4mr` train-only timing; `niche_s_a0` and `niche_s_tax` shards; the comparators, one CPU job at a time.

### E21 — D1 shards finished 00:57:44 UTC; `niche_s` and `xgb_nichez_context` merged and scored once (logged 01:02 UTC, 2026-11-11)
- Shards: all six processes ended with rc 0 at 2026-11-11T00:57:44Z (wall 32 min 9 s); 1-minute load 50.88 at
  launch, 53.78 at the end (it was 61.68 at 00:28 and about 97 at 00:31, from other workstreams' jobs). 19 fold
  files per model, one code state (the E20 hashes), 1 thread, 6 process ids. No restart, no setting change.
- CPU time, summed over the shards: `niche_s` 1.985 CPU-h (largest fold 0.112; budget 6 CPU-h; projection of E16
  2.567); `xgb_nichez_context` 0.304 CPU-h (it reuses the fold fit of `niche_s`).
- Merge-and-score, once each, 2,000 bootstrap draws: `niche_s` 00:57:58–00:59:15 UTC (load 53.94 / 56.61),
  `xgb_nichez_context` 00:59:15–01:00:32 UTC (load 56.61 / 69.24); both rc 0. Logs
  `sentinel_runs/microbe/logs/archv2_merge_{niche_s,xgb_nichez_context}.log`.
- Development LODO, 19 folds, pooled R² (registry experiment `microbe_arch_v2_cv`, split `neon_dev/lodo_cv`):

  | model | family | mean R² | per target | registry rows (first .. last) |
  |---|---|---|---|---|
  | `niche_s` (D1, slot #6) | P | 0.1857 | log_tn 0.079, log_tp 0.096, log_doc 0.272, log_no3 0.145, log_sc 0.566, log_turb 0.034, do 0.228, log_chla 0.066 | 48 rows `b231341e010e` .. `579e6bb5f9a9` |
  | `niche_s` (G1) | G | 0.1989 | ph 0.381, log_cl 0.032, log_so4 −0.010, log_ca 0.228, log_dic 0.714, do_sat 0.009, log_nh4 0.122, log_uv254 0.115 | 48 rows `1d53da190d35` .. `72730265ff70` |
  | `xgb_nichez_context` (control) | P | 0.1392 | log_tn −0.030, log_tp 0.080, log_doc 0.195, log_no3 0.176, log_sc 0.520, log_turb −0.198, do 0.307, log_chla 0.064 | 48 rows `907cd3503cc5` .. `3397218f5250` |
  | `xgb_nichez_context` (control) | G | 0.1775 | ph 0.200, log_cl 0.099, log_so4 0.120, log_ca 0.310, log_dic 0.521, do_sat −0.132, log_nh4 0.171, log_uv254 0.129 | 48 rows `f3047d633814` .. `a052d85dcc90` |

- For orientation only (existing track, family P, same split, registry experiment `microbe_phase1_cv`): mean R²
  0.3250 `ens_ridge_v4clr+xgb_v4clr`, 0.3171 `xgb_v4clr_context`, 0.3143 `xgb_v4clr`, 0.2893 `xgb_clr`, 0.2845
  `ridge_clr`. **On family P the D1 point estimate is well below the existing V4 tables (0.186 against
  0.314–0.325): a negative result on its face.** The paired comparisons of §6 and the D1 gate are not computed
  here; the gate is evaluated once by the lead. Family G has only the tier-0 tables so far (mean R² −0.035
  `tier0_best`); its comparators are not run yet.
- Label-free diagnostics (`lodo/{P,G}/niche_s_diag.json`): the inner choice of N_eff is 10 — the smallest grid
  value — in 17 of 19 folds and 30 in 2; first-step failure share of the held-out inversions 0.0016 pooled
  (0 to 0.027 per fold; kill rule not reached); 62,679–66,643 units per fold (full vocabulary).
- sha256 of the merged tables: P/niche_s 6ad4f768cd23744dd2167f4c1e3d2c3158cccfc1e6ea557511a01ba23d97ed6e;
  G/niche_s a7372c75ae3fad4d50d622582dbda0b1e8c9ea61064bd14f7b4ea88cdb58fca6; P/xgb_nichez_context
  15769ecf4f1f978700c70240c9fbc3b2d8e1ec0617739f0df1b80598be20d01c; G/xgb_nichez_context
  ab066be5dd8628b3d6d5628441a12075edfdb058cc89da99969eba4f971a91bb.
- Configurations counted so far in this round: `niche_s` (slot #6) and `xgb_nichez_context` (control) each have a
  development number now and are never rerun.

### E22 — lead capacity and order ruling; ruling-B shard change in the runner, tests green (logged 01:23 UTC, 2026-11-11)

- **Lead message (received about 01:05 UTC), recorded as given.** (a) The D1 row ids of E21 are received; no gate
  outcome is stated by anyone yet; the lead evaluates the gate once, from registry rows, when everything ruling
  B6 lists is finished on `lodo`. (b) Capacity: rule 5 limits threads per job (at most 6), not the number of
  jobs. M3 may run CPU jobs in parallel with at most 12 threads in total across its CPU jobs at any moment. The
  `xgb_v4mr` one-thread timing run is the exception: it runs with no other M3 CPU job alive and its record states
  the load average. Same settings, same seeds, ruling-B models at 1 thread, bit-for-bit tests green before the
  shard change is used on real rows. (c) Order: (1) ruling-B shard change + five tests; (2) `xgb_v4mr` timing,
  projection to the lead; (3) the gate prerequisites of B6 — `niche_s_a0`, the calibration diagnostic on D1's
  development predictions, `xgb_v4mr`, every unconditional §6 comparator on `lodo` (WA-tol included); (4) then
  `niche_s_tax` and the remaining comparators and tables (family G comparators, tuned, stack, `xgb_v4clr_mo`).
  When (3) is complete M3 sends one message with the registry row ids per model and family and the statement
  "gate prerequisites complete"; the lead logs the evaluation under `microbe/d1_gate_evaluation` and names slot
  #8. Neither slot-#8 arm starts before that. (d) The N_eff-at-grid-minimum diagnostic stays as logged; no grid
  change. (e) The three TabPFN GPU jobs continue; idle GPUs may be used for approved GPU work through the lock
  helper, never GPU 2, at most 2 h per job.
- **Runner change (ruling B), made after both D1 merges and with no shard set in progress.**
  `scripts/train/microbe_arch_v2_cv.py` sha256 eef84f4a…a8db → d85d90a7d32d89a7a5dbbb4e9d0648cada355d452703ce1ce7742dea647e8cbd.
  `--shard-folds` / `--merge-shards` now also accept `rf_clr_tuned`, `xgb_clr_tuned`, `xgb_clr_stack`, `xgb_v4mr`
  and `xgb_v4clr_3000`: same `archv2.oof` code path per fold; every seed comes from `--seeds` and every inner
  split is a function of the fold's training rows only; a shard writes predictions and its CPU time and
  computes no score; one model per shard invocation; one thread per shard process; `--overwrite` refused in
  both modes; CPU time is the sum over shards and the merge refuses above the stamped budget. These five models
  run at one thread whether sharded or not (none had a table from this runner). No prediction of a model that
  already has a development number is touched: `niche.py` (32d01a52…0f07c) and `archv2.py` (a92bbf55…93ce) are
  unchanged, and the merge code path of `niche_s` / `xgb_nichez_context` is not reused for a second merge.
- **Tests.** `tests/test_microbe_archv2.py` sha256 231619e092dec852ec7f5f21a11462f4fd0001058aff33c75bfe9787c53ef61c:
  five new parametrised cases `test_comparator_fold_shards_merge_to_exactly_the_unsharded_table[model]`
  (synthetic design; unsharded table against shards in fold groups [3,5], [0], [4,2,1] + merge: bit-for-bit
  equal prediction tables per family and seed, equal scores and registry values; refusals for two models in one
  shard call, `--overwrite`, a missing fold and a second merge). Run 01:01:58–01:20:32 UTC: 79 of 79 passed,
  rc 0 (slowest: `rf_clr_tuned` 529 s, `xgb_clr_tuned` 127 s).
- **Reading of order item (3) that M3 follows, stated before any run.** On family P (the gate uses the 8 primary
  targets only) the unconditional §6 rows without a `lodo` table are: `rf_v4clr`, `tabpfn_v4clr` (GPU job
  running), `xgb_v4clr_3000`, `xgb_gfo`, `wa_tol`, `wa_pls` and `xgb_v4clr_mo`. The lead's order puts
  `xgb_v4clr_mo` in item (4); §6 lists it without a condition. M3 runs it on P inside item (3) so that the
  B6 list is complete under either reading, and says so in the message. `xgb_v4mr` is one counted run that
  serves P and G together (one 6 CPU-h budget on `lodo`).
- **Timing script.** `v4mr_train_timing_v2.py` (scratch) now wraps the one-thread models in
  `threadpool_limits(1)`, as `run_shard` does. Not run yet; it runs next, alone.

### E23 — `xgb_v4mr` train-only timing: projection 41.6 CPU-h against a 6 CPU-h budget, model HELD; step-(3) lanes started 01:34:30 UTC (logged 01:36 UTC, 2026-11-11)

- **Correction of E22's header.** E22 was appended at 01:21 UTC, not 01:23 UTC.
- **Timing run (lead ruling C; order item 2).** `v4mr_train_timing_v2.py` (scratch) for `xgb_v4mr`, one thread
  (`threadpool_limits(1)` as in a shard), seed 0, fold `domain=D01`, the 1,166 training events only; the "test"
  rows are 20 training events; no held-out row, no label comparison, no score, no registry row. Run alone:
  01:21:14–01:33:51 UTC with no other M3 CPU job alive (the three TabPFN GPU jobs ran; one ended at 01:29 UTC).
  1-minute load 49.84 at the start of the timed calls, 50.17 at the end (51.73 at process start).
  Record: `sentinel_runs/microbe/cv_archv2/xgb_v4mr_train_only_timing.json`, sha256
  3bd3851ab28a7c257947398d06c0c45402e782d7b5f83f320f54d06835f79a7a; log `logs/archv2_v4mr_timing.log`, rc 0.
  - one call with 1 target 209.7 CPU-s; one call with 3 targets 531.9 CPU-s; per target 161.1 CPU-s; per-call
    overhead (features) 48.5 CPU-s.
  - **Projection for `lodo`, 3 seeds, 19 folds: family P 21.2 CPU-h, family G 21.2 CPU-h, P + G 41.6 CPU-h.**
    The stamped budget is 6 CPU-h per track. The projection is about 7 times the budget (3.5 times for one
    family alone).
  - **`xgb_v4mr` is held until the lead rules** (ruling C). M3 proposes no fallback and starts no shard of it.
- **Calibration diagnostic (key `CALIBRATION`; ruling A1 / deviations 01 C1), run once on D1's `lodo`
  out-of-fold tables, 01:34:30–01:34:58 UTC, rc 0** (`logs/archv2_calib_niche_s.log`;
  `lodo/{P,G}/niche_s_calibration.json`). Registry rows (experiment `microbe_arch_v2_cv`, `config.diagnostic =
  calibration`): P `39d1d60f676e` .. `9d186bf1d4d7` (32 rows), G `48f3f298b838` .. `54d2dae73f1a` (32 rows).
  (within-domain slope of observed on predicted, SD(predicted)/SD(observed)):
  P — log_tn (0.94, 0.37), log_tp (1.27, 0.27), log_doc (0.52, 0.50), log_no3 (1.43, 0.36), log_sc (0.66, 0.89),
  log_turb (1.44, 0.25), do (1.46, 0.44), log_chla (−0.22, 0.38);
  G — ph (1.21, 0.45), log_cl (0.77, 0.25), log_so4 (0.19, 0.34), log_ca (0.69, 0.48), log_dic (0.62, 0.89),
  do_sat (1.25, 0.23), log_nh4 (1.43, 0.34), log_uv254 (0.52, 0.33).
  No calibration statistic is a gate condition (dev01 ruling D9); the figures are reported as they are.
- **`tabpfn_v4clr` family P finished** (GPU 1, lock helper; 01:29:15 UTC, rc 0; 2.43 CPU-h): development LODO mean
  pooled R² 0.3050; rows `5cf52cbbac97` .. `7a7e6e231950`. The G jobs of `tabpfn_v4clr` and `tabpfn_clr` continue.
- **Step-(3) lanes (capacity ruling of E22: at most 12 threads in total).** New launcher
  `sentinel_runs/microbe/logs/archv2_cpu_lane.sh` (sha256 fc7e47df…2962): one lane runs its jobs strictly one
  after the other, each job at most 6 threads; two lanes are alive. No load gate.
  - lane a (`archv2_lane_a.jobs`, begun 01:34:30 UTC, load 48.36): calibration (done) → `niche_s_a0` six
    one-thread fold shards (live 01:34:58 UTC, load 48.66, PIDs 2483877–2483882, fold groups as for D1) and one
    merge → `xgb_v4clr_3000` family P, six one-thread fold shards and one merge (ruling B).
  - lane b (`archv2_lane_b.jobs`, begun 01:34:32 UTC): `wa_tol` + `wa_pls` (P, G) → `rf_v4clr` P → `xgb_gfo` P →
    `xgb_v4clr_mo` P.
  - `xgb_v4clr_3000` is sharded on family P only now so that the gate does not wait for G. Its G table is a
    step-(4) item. Estimated from the `xgb_v4mr` per-target cost scaled by the number of features (an estimate,
    not a measurement): about 14 CPU-h for P, so about 2.5 h of wall time at six shards.

### E24 — `wa_tol`, `wa_pls` and ablation A0 (`niche_s_a0`) finished on `lodo` (logged 01:47 UTC, 2026-11-11)

All numbers are development LODO (1,215 events, 19 folds), mean pooled R² over the 8 targets of the family;
experiment `microbe_arch_v2_cv`, split `neon_dev/lodo_cv`. No model here is stochastic (one table each).

| Model | Family | Mean R² | Registry rows (first .. last, 48 each) | sha256 of the table |
|---|---|---|---|---|
| `wa_tol` | P | 0.1935 | `41788011f885` .. `e5ed04f329ed` | 474ed982f32637c81021500a1b8bbd8045837f7a73ed23f8946c6c4e66b8d4bc |
| `wa_tol` | G | 0.3044 | `0598e9c49de3` .. `ed0522fe55f1` | 43e5194ab4ac4207de98e21e157d58a9a5dfb29a54446b8ae5fb10d7d7160f5b |
| `wa_pls` | P | 0.2813 | `de19a374e99a` .. `cfa015d07663` | 3aa5e2c73655d4540a8703ab9bed648429663a002b4153329bdd9e53b923af0c |
| `wa_pls` | G | 0.3379 | `0a6e710ff964` .. `fbaa0eb2f19f` | 6116941f0de41ee0a791c3eacfc137a356c6111dc4e865745d54531d8e005d9e |
| `niche_s_a0` (A0) | P | 0.1042 | `5b5f1b540c4b` .. `2a7af16ffbc2` | e1d865689695d6a16e5bd15399964e9b646a1cf7f6cb74653e9727030b6ddddc |
| `niche_s_a0` (A0) | G | 0.1453 | `7afd5a0dd518` .. `53324b393463` | 2e9c9876aa3200796d775bb6086e67b0d76af2134c88a9cbf091a303165daa5b |

- `wa_tol` + `wa_pls`: one job, 6 threads, 01:34:32–01:42:59 UTC, rc 0 (`logs/archv2_wa_PG.log`).
  Per target, `wa_tol` P: log_tn 0.143, log_tp 0.187, log_doc 0.225, log_no3 −0.135, log_sc 0.632, log_turb 0.060,
  do 0.251, log_chla 0.184; `wa_pls` P: 0.074, 0.181, 0.341, 0.177, 0.743, 0.235, 0.319, 0.180.
- `niche_s_a0` (counted ablation; key `A0`): six one-thread fold shards 01:34:58–01:43:37 UTC (PIDs
  2483877–2483882, every rc 0; load 48.66 → 52.08), CPU time summed over the shards 0.66 CPU-h (budget 6);
  one merge-and-score step 01:43:37–01:44:51 UTC, rc 0 (`logs/archv2_merge_a0.log`). Per target P: log_tn −0.044,
  log_tp 0.105, log_doc 0.158, log_no3 0.029, log_sc 0.438, log_turb 0.025, do 0.010, log_chla 0.113.
  Label-free diagnostics (`lodo/{P,G}/niche_s_a0_diag.json`): N_eff grid is the single value 100 (R15 d);
  first-step failure share of the held-out inversions 0.027 pooled (0 to 0.327 per fold: 0.327 in fold 9,
  0.122 in fold 14, 0.064 in fold 10, below 0.03 elsewhere). The 5% kill rule of §2.5 is worded on the
  train-only smoke test of D1, not on A0; the figure is reported as it is and nothing is changed.
- **Honest reading, no gate statement:** on both families the classical comparators are above D1 on the mean
  (`wa_tol` 0.194 and `wa_pls` 0.281 against `niche_s` 0.186 on P; 0.304 and 0.338 against 0.199 on G), and D1
  is above its ablation A0 (0.186 against 0.104 on P; 0.199 against 0.145 on G). Paired comparisons are not
  computed here.
- **Configurations counted so far in this round:** `niche_s` (slot #6), `xgb_nichez_context` (control),
  `niche_s_a0` (A0). `xgb_v4mr` (slot #7) is held (E23) and has no development number.
- **Calibration diagnostic, reference models (deviations 01 C1: "for reference, for A0, WA-tol and
  `xgb_v4clr`").** Appended to lane b at 01:45:30 UTC as its last two jobs: `--calibration niche_s_a0 wa_tol` on
  P and G, and `--calibration xgb_v4clr` on P (its G table does not exist yet; that reference row follows in
  step 4).
- Lane a moved on to the `xgb_v4clr_3000` family-P fold shards at 01:44:51 UTC (PIDs 2492300–2492305, load 54.97);
  lane b to `rf_v4clr` P at 01:42:59 UTC.

### E25 — `tabpfn_v4clr` family G finished; two corrections of E24 (logged 2026-11-11 01:52 UTC)

- **Correction of E24 (time).** E24 was appended at 01:46 UTC, not at 01:47 UTC as its header says.
- **Addition to E24 (queue).** `xgb_clr_stack` (ruling B5: runs unconditionally on `lodo`; one-thread fold
  shards for P and G in one shard set, then one merge-and-score step) was appended to lane b as its last job at
  01:46:22 UTC. M3 treats it as part of item (3) of the lead's order unless the lead rules otherwise (question
  sent, no reply yet).
- **`tabpfn_v4clr` family G** (comparator, GPU through the lock helper, seeds 0–2): rc 0 at 01:51:04 UTC
  (`logs/archv2_tabpfn_v4clr_G.log`), 3.27 CPU-h. Mean pooled R² 0.3379 (ph 0.549, log_cl 0.047, log_so4 0.110,
  log_ca 0.417, log_dic 0.815, do_sat 0.188, log_nh4 0.244, log_uv254 0.333). Registry rows `c5423c8dc270` ..
  `4ad059a63cea` (48). Table sha256 `ab4e6fe1876c7b30af6542b834cb043bf22d1994abcb6c71680b717b1d66faa7`.
  The mean equals that of `wa_pls` G (0.3379) to four decimals; the two tables were checked to be different
  files with different per-target values (`wa_pls` G: ph 0.679, log_dic 0.871, log_uv254 0.202), so this is a
  coincidence of the rounded mean, not a copied table.
- Load average at 01:51 UTC: 94 (1 min), 77 (5 min). M3 has 12 one-thread-equivalent CPU threads alive (lane a:
  six `xgb_v4clr_3000` P shards; lane b: `rf_v4clr` P at up to 6 threads) plus one GPU job (`tabpfn_clr` G,
  fold 18 of 19 done). The rest of the load belongs to other workstreams. Nothing of M3 is changed for it.

### E26 — `tabpfn_clr` family G finished (logged 2026-11-11 01:54 UTC)

- `tabpfn_clr` family G (comparator, GPU through the lock helper, seeds 0–2): rc 0 at 01:54:04 UTC
  (`logs/archv2_tabpfn_clr_G.log`), 3.30 CPU-h. Mean pooled R² 0.3534 (ph 0.599, log_cl 0.209, log_so4 0.126,
  log_ca 0.418, log_dic 0.804, do_sat 0.172, log_nh4 0.296, log_uv254 0.204). Registry rows `d02198e7096d` ..
  `1a05679873dd` (48). Table sha256 `5d1014fe402e704e42f1f19b722752d6282f73b94a35a88391494a95f0b71c6f`.
- All three TabPFN GPU jobs of this round are finished (`tabpfn_v4clr` P and G, `tabpfn_clr` G). M3 holds no GPU.
- Family G so far, mean pooled R² on development LODO: `tabpfn_clr` 0.3534, `wa_pls` 0.3379, `tabpfn_v4clr`
  0.3379, `wa_tol` 0.3044, `niche_s` 0.1989, `xgb_nichez_context` 0.1775, `niche_s_a0` 0.1453. No paired
  comparison is computed here.


### E27 — lead ruling on `xgb_v4mr` logged; the V-4 runner edit; overnight comparators (logged 2026-11-11 18:32 UTC)

**1. The lead's ruling on the `xgb_v4mr` CPU figure.** File
`docs/preregistration/microbe_arch_v2_v4mr_lead_ruling_20261110.md` (mode 0444, sha256
`1a65d47ad65398827ad64d8e784d7a819c556ec17e65c8fa6d50d9a95625469e`), registry row `fa48ff4c72bf`
(M3-microbe / `microbe/lead_v4mr_ruling`, `extra.written_by == "lead"`). It is not a stamp and not a
deviations file; where it and a message of the lead differ, the file wins. Read in full before acting.
The hold of ruling C (E23) is ended by it. In short:

- **V-1** `xgb_v4mr` runs on `lodo` exactly as amendment §3.1: the §3.1 features and caps, the `xgb_v4clr`
  hyperparameters, seeds 0–2, 19 folds, both target families, all targets. Nothing is reduced.
- **V-2** The CPU figure on `lodo` is at most 30 CPU-h for each target family (P; G), 60 CPU-h in all;
  the ≤ 6 threads of ruling B stay. This is a compute-only deviation from the stamped 6 CPU-h
  (**Dev-a**) and is listed wherever results of this model are reported.
- **V-3** One family at a time, P first, fold shards under ruling B / E14 unchanged (one thread per shard,
  at most 6 shards alive, a shard writes predictions and its own CPU time and no metric, one
  merge-and-score step per family, the bit-for-bit shard test green before the first real shard). The merge
  refuses to score when the CPU time summed over that family's shards is above 30 CPU-h; M3 then stops and
  reports, reads no partial table and changes no setting. Family G follows the P merge, as a shard set of
  its own or unsharded at one thread, under the same check. One counted configuration (slot #7); a second
  run of a family is refused.
- **V-4** Runner edit: `CPU_BUDGET_H["xgb_v4mr"]` 6.0 → 30.0, checked per family run; no other entry of
  that table changes; a further runner change that per-family shard sets need is made in the same edit,
  before the first `xgb_v4mr` shard, at a moment at which the runner's code-state rule invalidates no shard
  set in flight; afterwards the full M3 test set is run green and the runner's sha256 before and after is
  recorded here.
- **V-5** From the first `xgb_v4mr` shard until its family-G table is merged, `v4mr.py`, `niche.py`,
  `baselines.py` and the fit path of the runner do not change; if the runner file must change in between for
  another model, the bit-for-bit test of `xgb_v4mr` is run green again and both hashes are logged.
- **V-6** Capacity stays 12 threads in total and 6 per job (it is not raised). The load and the time are
  logged at the launch and at the end of each shard set. Parallel CPU jobs are a recorded compute-only
  deviation (**Dev-b**).
- **V-7** The D1 gate is held on **family P** by: every comparator of amendment §6 whose status is not
  "only if D3b / D2 / D4 runs" — the tuned genus-CLR grids of the second §6 row included —, `xgb_clr_stack`
  (unconditional by ruling B5), `xgb_v4clr_mo`, `xgb_nichez_context`, `xgb_v4mr`, ablation A0 and the
  calibration diagnostic. **Family-G tables do not hold the gate.** M3's message "gate prerequisites
  complete" lists for family P each model with its registry row ids and names the §6 rows it counted.
- **V-8** With that message goes an arithmetic projection (no new timing run) of the CPU time of
  `xgb_v4mr_stack` on `lodo`, from the timing record and the measured CPU time of the finished `xgb_v4mr`
  and `xgb_clr_stack` runs. Neither slot-#8 arm starts before the lead's gate evaluation is logged; D3b not
  before the lead rules on its figure.
- **V-9** No `xgb_v4mr` on any other scheme before a lead ruling on its figure there.
- **V-10** `xgb_v4clr_3000` family G runs after the gate prerequisites, as a shard set of its own; the
  runner change for it is made with no shard set in flight and its bit-for-bit case is green before use.

No gate outcome is stated by M3 here or anywhere else; the lead evaluates the gate once from registry rows.

**2. Comparators that finished overnight** (both lanes ran to the end of their job files; all rc 0):

- `rf_v4clr` family P (comparator, 6 threads, seeds 0–2): rc 0 at 02:49:44 UTC
  (`logs/archv2_rf_v4clr_P.log`), 4.95 CPU-h. Mean pooled R² 0.2805 (log_tn 0.106, log_tp 0.261, log_doc
  0.279, log_no3 0.110, log_sc 0.755, log_turb 0.106, do 0.402, log_chla 0.225). Registry rows
  `5330a1998cee` .. `11dbb071a6dc` (48). Table sha256
  `3424e773a14919b07459370b8b11701313e1911cd3358b37ff8ca99a463a90ad`.
- `xgb_v4clr_3000` family P (comparator of the §6 row "V4-XGB cap 3,000", six one-thread fold shards under
  ruling B, PIDs 2492300–2492305): shards rc 0 at 05:16:43 UTC, merge rc 0 at 05:17:30 UTC
  (`logs/archv2_merge_xgb_v4clr_3000_P.log`), 16.62 CPU-h summed over the 19 shards (this model has no entry
  in `CPU_BUDGET_H`, so the merge applied no cap; the figure is recorded for the record). Mean pooled R²
  0.3188 (log_tn 0.109, log_tp 0.305, log_doc 0.329, log_no3 0.257, log_sc 0.814, log_turb 0.130, do 0.378,
  log_chla 0.229). Registry rows `df945072caaf` .. `7966e9b6f161` (48). Table sha256
  `3852a3d681c573d1fbf242d31383b305257103abb97debcce8134ebd3bc7e89b`.
- Lane a ended 05:17:30 UTC (load 29.27), lane b ended 02:49:44 UTC (load 57.06). M3 holds no GPU and, until
  the launches of item 4, no CPU job. Load at the time of this entry: 40 (1 min). Disk: 170 GB free
  on `/`.

**3. The V-4 runner edit** (made with no shard set in flight: both lanes had ended, so the runner's
code-state rule — all shards of a set and their merge under one code state — invalidated nothing).

- `scripts/train/microbe_arch_v2_cv.py` sha256 **before**
  `d85d90a7d32d89a7a5dbbb4e9d0648cada355d452703ce1ce7742dea647e8cbd`, **after**
  `94ac5fa22d503ba43893341d951b5fb78c95c643c098977b3d3cc85ca8a98d66`.
- Changed, in one edit: (i) `CPU_BUDGET_H["xgb_v4mr"]` 6.0 → 30.0 with the ruling named in the comment; no
  other entry of the table changes (a test pins the whole table). (ii) The per-family shard sets V-3 needs:
  a new helper `shard_set(name, families)` makes the shard folder of a model of `SHARD_COMPARATORS` carry
  its family set (`_shards/<model>__P`, `__G`, `__PG`), and `shard_dir` takes the families and is called
  with `a.families` at its four call sites. The inversion-based models keep ONE shard set that serves both
  families, so there a fold is still fitted once (ruling of E14), and their folder name is unchanged. The
  budget is thereby checked per family run: each family has its own shard set and its own merge, which sums
  that family's shards only. Nothing in the fit path, in the seeds, in the thread counts or in the scoring
  changes, and no model that already has a development number can change a prediction by it.
- Effect on what is already on disk: the finished `xgb_v4clr_3000` family-P shard set keeps its old folder
  `cv_archv2/lodo/_shards/xgb_v4clr_3000`. It is merged and scored, its table exists, and `refuse_existing`
  refuses a second family-P run; the folder is simply no longer addressed. Its family-G set (V-10) will be
  `_shards/xgb_v4clr_3000__G`.
- `tests/test_microbe_archv2.py` (not a frozen file; sha256 before
  `231619e092dec852ec7f5f21a11462f4fd0001058aff33c75bfe9787c53ef61c`, after `ea7f6818cf742247bfd78bef69f68751ea73108c37863ed1e0935ae80de5b75c`): the bit-for-bit shard
  test of ruling B is now parametrised over the family set each comparator really runs with — `rf_clr_tuned`
  G, `xgb_clr_tuned` G, `xgb_clr_stack` P+G, **`xgb_v4mr` P and G separately**, `xgb_v4clr_3000` P and G
  separately — so the per-family case of `xgb_v4mr` is covered before its first real shard; it also checks
  that the other family is a shard set of its own that is not blocked and writes no metric, and that the
  budget table is exactly the one above.
- First test run of the changed shard tests (18:14 UTC): 7 passed, 2 failed — the new "other family is not
  blocked" check had been written for every sharded comparator, and the tuned genus-CLR grids of the
  existing track run on family G only (the runner refuses family P for them, as it should). The check is
  now limited to the models that run on both families; nothing in the runner changed for it. Both
  `xgb_v4mr` cases (P and G) and both `xgb_v4clr_3000` cases were green in that run already.
- Full M3 test set after that fix (18:14–18:31 UTC,
  `tests/{test_microbe_archv2,test_microbe_archv2_compare,test_microbe_niche,test_microbe,test_microbe_testlook,test_microbe_wq,test_neon}.py`):
  one failure left, and it was a second place that pinned the old budget figure —
  `test_runner_cpu_budget_stops_before_any_metric` asserts `CPU_BUDGET_H["xgb_v4mr"] == 6.0`. That assertion
  now reads 30.0 with the ruling named beside it (test file sha256 after this second fix
  `6bf49139c527b1a2e9160b7532bf5d30818e9b9461f07a33b0924d44d9cbce92`); every other test of the set passed,
  the tests of `scripts/eval/microbe_arch_v2_compare.py` included. The full set is being re-run as a whole
  for the green record; the first `xgb_v4mr` shard does not start before it is green, and that run, the
  `xgb_v4mr` shard launch and its PIDs are the next entry.

**4. Lane b's job file and the relaunch.** At 01:58:06 UTC (before the ruling was carried out) lane b's
job file was truncated in place to its first two lines, so that lane b ended after `rf_v4clr` P instead of
starting jobs that would have held a shard set in flight across the runner edit. The removed jobs —
`xgb_gfo` P, `xgb_v4clr_mo` P, the two reference calibration jobs and the `xgb_clr_stack` P+G shard set —
were not run; the previous content is kept at `logs/archv2_lane_b.jobs.before_truncate_0157Z`. They are
relaunched now as lane c (`logs/archv2_lane_c.jobs`: `xgb_gfo` P, `xgb_v4clr_mo` P,
`--calibration niche_s_a0 wa_tol --families P G`, `--calibration xgb_v4clr --families P`), one job at a
time at 6 threads. Lane c was started at 18:27:18 UTC (load 40.45, lane PID 2736187, first job `xgb_gfo` P)
— that is before the green re-run of the full test set, which M3 states plainly here: these are unsharded
comparator runs that the edit cannot reach (the edit changes the `xgb_v4mr` budget figure and the shard
folder name of the models of `SHARD_COMPARATORS`, and nothing else), their bit-for-bit shard tests are not
involved, and the only test that was red at that moment was the stale 6.0 assertion described above.
No `xgb_v4mr` shard is started before the full set is green. `xgb_clr_stack` (P+G, one shard set, ruling
B5) follows after the `xgb_v4mr` family-P shard set, to keep the capacity of V-6 (12 threads in total).

**5. What is still owed to the lead.** One line with the PIDs when the first `xgb_v4mr` family-P shard is on
real rows; later the single message "gate prerequisites complete" for family P with the registry row ids per
model and the §6 rows counted, together with the arithmetic `xgb_v4mr_stack` projection of V-8. Family P
still needs `xgb_gfo` (running), `xgb_v4clr_mo`, `xgb_clr_stack` and `xgb_v4mr`; every other comparator that
V-7 names is finished (the §6 rows 1–5 under `cv/lodo/` from the existing track, rows 6–8, 10 and 11 in this
round). No gate outcome is stated.
### E28 — full M3 test set green; `xgb_v4mr` family-P shard set started 18:50:55 UTC (logged 2026-11-11 18:51 UTC)

- **Full M3 test set, after the second fix of E27, 18:33–18:50:24 UTC, rc 0, 185 tests, no failure**
  (`tests/test_microbe_archv2.py`, `test_microbe_archv2_compare.py`, `test_microbe_niche.py`,
  `test_microbe.py`, `test_microbe_testlook.py`, `test_microbe_wq.py`, `test_neon.py`; output in the
  scratch file `pytest_full_m3_green.txt`). File hashes at that moment: runner
  `94ac5fa22d503ba43893341d951b5fb78c95c643c098977b3d3cc85ca8a98d66` (before the V-4 edit
  `d85d90a7d32d89a7a5dbbb4e9d0648cada355d452703ce1ce7742dea647e8cbd`), test file
  `6bf49139c527b1a2e9160b7532bf5d30818e9b9461f07a33b0924d44d9cbce92`. The bit-for-bit shard test of ruling B
  is green for `xgb_v4mr` family P and family G separately, which is the case V-3 asks for.
- **V-5 freeze begins with the first shard.** From now until the `xgb_v4mr` family-G table is merged,
  `sentinel/models/microbe/v4mr.py` (sha256
  `3638553f6ef813880286066999498120144ff6bf8b643a9c5fbcbae519777891`), `niche.py`
  (`32d01a52205836827f3ba645c115ac284fca25596c1c66bed31084e650a0f07c`), `baselines.py`
  (`8279d7d0b7fe8588662fa7036512c6c8233bf0230a573b75f919f5ec1820da04`) and the fit path of the runner do not
  change. If the runner must change in between for another model, the `xgb_v4mr` bit-for-bit test is run
  green again and both hashes are logged.
- **`xgb_v4mr` family P, fold shards (slot #7, lead ruling V-1 … V-6; counted configuration).** Launched
  18:50:55 UTC, 1-minute load 50.41 at the launch. Six one-thread processes, PIDs 2774309 (folds 0, 6, 12,
  18), 2774310 (1, 7, 13), 2774311 (2, 8, 14), 2774312 (3, 9, 15), 2774313 (4, 10, 16), 2774314 (5, 11, 17);
  shard set `cv_archv2/lodo/_shards/xgb_v4mr__P`; seeds 0–2, 19 folds, the 8 primary targets, the §3.1
  features and caps and the `xgb_v4clr` hyperparameters, nothing reduced. The merge-and-score step follows
  automatically in lane d and refuses to score if the CPU time summed over these shards is above 30 CPU-h;
  the projection of E23 is 21.2 CPU-h for the family. The PIDs and the start were sent to the lead in one
  line at 18:51 UTC. The load and the time at the end of the shard set will be logged with the result.
- **Parallel CPU work (Dev-b, V-6: 12 threads in total, 6 per job).** Lane c: `xgb_gfo` family P since
  18:27:18 UTC at 6 threads (fold 1 of 19 done at 18:37 UTC, 0.91 CPU-h per fold), then `xgb_v4clr_mo` P and
  the two reference calibration jobs. Lane d: the six one-thread `xgb_v4mr` shards. No GPU is held by M3.
- No gate outcome is stated. No slot-#8 arm is started. No git commit.

### E29 — runs finished after E28, recorded from the registry, the lane status files and the run logs (logged 2026-11-12 22:15 UTC; written on resumption, the previous session ended without this entry)

All numbers are development LODO on `lodo` (19 folds), family P, mean pooled R² over the 8 primary targets;
experiment `microbe_arch_v2_cv`, split `neon_dev/lodo_cv`. No gate outcome is stated.

| Model | §6 row / role | Mean R² | CPU-h | Registry rows (first .. last, 48 each) | Finished (UTC) |
|---|---|---|---|---|---|
| `xgb_gfo` | row 9 (D3a twin), 6 threads, seeds 0–2 | 0.2792 | 14.75 | `4ae6b2828848` .. `fc43b769d541` | 2026-11-11 21:00:21 (lane c, rc 0) |
| `xgb_v4mr` (slot #7, counted) | ruling V-1..V-6, six one-thread fold shards, seeds 0–2 | 0.3186 | 18.78 summed over 19 shards (cap 30 per family, V-2: not reached) | `b9c28a260a35` .. `ac5114485a1e` | shards 22:35:36, merge 22:36:10 (lane d, rc 0) |
| `xgb_v4clr_mo` | row 12 (key `XGB_V4CLR_MO`), 6 threads, seeds 0–2 | 0.2957 | 15.79 | `fed01f832cf3` .. `72ddc317c9be` | 2026-11-12 02:38:31 (lane c, rc 0) |

- Per target, `xgb_gfo` P: log_tn 0.049, log_tp 0.276, log_doc 0.274, log_no3 0.196, log_sc 0.677, log_turb 0.157,
  do 0.379, log_chla 0.226. `xgb_v4mr` P: 0.088, 0.290, 0.322, 0.244, 0.795, 0.164, 0.407, 0.239. `xgb_v4clr_mo` P:
  0.152, 0.306, 0.256, 0.169, 0.739, 0.139, 0.405, 0.198.
- `xgb_v4mr` shards: PIDs 2774309–2774314 (E28), every rc 0; 1-minute load 50.41 at launch, 33.90 at the end of
  the shard set, 35.22 at the end of the merge (`logs/archv2_lane_d.status`, `archv2_xgb_v4mr_P_shards.status`,
  `archv2_merge_xgb_v4mr_P.log`). Shard set `cv_archv2/lodo/_shards/xgb_v4mr__P`, one code state (runner
  `94ac5fa2…98d66`). Dev-a (30 CPU-h per family) and Dev-b (parallel lanes) apply and are listed with this result.
  Its family-G table is not run (step 4, after the gate); the V-5 freeze on `v4mr.py`, `niche.py`, `baselines.py`
  and the runner's fit path therefore continues (hashes at this entry unchanged from E28: v4mr `3638553f…7891`,
  niche `32d01a52…0f07c`, baselines `8279d7d0…bda04`, runner `94ac5fa2…98d66`, archv2 `a92bbf55…93ce`).
- Reading, no gate statement: on P, `xgb_v4mr` 0.3186 and `xgb_v4clr_3000` 0.3188 (E27) are equal to three
  decimals; §3.1 says that if the cap twin matches `xgb_v4mr` the gain is reported as a cap effect. Both are below
  `ens_ridge_v4clr+xgb_v4clr` 0.3250 of the existing track.
- **Reference calibration rows** (deviations 01 C1, "for reference"; lane c, both rc 0; 32 rows each, `config.diagnostic =
  calibration`): `niche_s_a0` P `f8fee31cdfee` .. `20d419a2810e`, G `274830e5b658` .. `f7eb3bd40574`; `wa_tol` P
  `d8a53415d816` .. `fc8f6552f9ad`, G `707c086a0990` .. `3d9fcd202cfa`; `xgb_v4clr` P `0d9aef5e8b17` ..
  `a2ae56fbfd13` (2026-11-12 02:38:43–02:39:04 UTC). Within-domain slope and SD ratio per target are in
  `logs/archv2_calib_ref_a0_wa.log` and `archv2_calib_ref_xgb_v4clr_P.log` and in `lodo/{P,G}/<model>_calibration.json`.
  No calibration statistic is a gate condition (D9).
- Lane c ended 2026-11-12 02:39:05 UTC (load 18.35). Between then and this entry no M3 job ran. Load at this
  entry 27 (1 min); 159 GB free on `/`.
- Registry scan on the parsed `experiment` field (not a substring): 4,512 rows under `M3-microbe`; 1,248 of
  `microbe_arch_v2_cv` (last `a2ae56fbfd13`, 2026-11-12T02:39:04Z); 0 rows of `microbe/d1_gate_evaluation`.

### E30 — `xgb_clr_stack` (ruling B5, unconditional; the last V-7 item without a run) started as lane e, 2026-11-12 22:12:17 UTC (logged 22:15 UTC)

- **Why it is the last open prerequisite.** Ruling V-7: the gate waits, on family P, for every unconditional §6
  comparator, `xgb_clr_stack`, `xgb_v4clr_mo`, `xgb_nichez_context`, `xgb_v4mr`, A0 and the calibration
  diagnostic. Every item but `xgb_clr_stack` has a table and registry rows on `lodo` P (E21, E23, E24, E25, E27,
  E29; existing-track rows 1–5 under `microbe_phase1_cv`). `xgb_clr_stack` had no table, no shard folder and no
  registry row before this entry; E27 §4 had put it after the `xgb_v4mr` family-P shard set, and the session ended
  before it was started.
- **Before the launch.** Bit-for-bit shard case of ruling B rerun at this code state, 4 threads:
  `pytest tests/test_microbe_archv2.py -k "test_comparator_fold_shards_merge_to_exactly_the_unsharded_table and
  xgb_clr_stack"` 22:10:14–22:10:51 UTC, 1 passed, rc 0 (runner `94ac5fa2…98d66`, test file `6bf49139…bce92`, both
  unchanged since E28). Zero M3 runner processes alive (checked on the process name); no `xgb_clr_stack` output
  existed. No code file changed.
- **Launch.** `logs/archv2_lane_e.jobs` = one line, `shard  xgb_clr_stack_PG  xgb_clr_stack  --families P G` (one
  shard set serving both families, as E25/E27 and the `SHARD_B` test case record; the 17-dimension auxiliary
  out-of-fold predictions are shared). Lane `archv2_cpu_lane.sh` (sha256 `fc7e47df…2962`, unchanged) → shard
  launcher `archv2_niche_shards.sh` (`e7b28850…d839d3`, unchanged), `MAX_LOAD=none`. Six one-thread processes,
  22:12:17 UTC, 1-minute load 26.63: PID 3383270 folds 0 6 12 18; 3383271 folds 1 7 13; 3383272 folds 2 8 14;
  3383273 folds 3 9 15; 3383274 folds 4 10 16; 3383275 folds 5 11 17 (all six at 0.99–1.00 of one core at
  22:13 UTC, load 30.99). Shard set `cv_archv2/lodo/_shards/xgb_clr_stack__PG`; seeds 0–2; 1 thread per shard;
  the only M3 CPU job (6 threads in total; rule 5 and V-6). The merge-and-score step follows automatically in the
  lane, once, after all 19 folds. `xgb_clr_stack` has no `CPU_BUDGET_H` entry (as `xgb_v4clr_3000`): the merge
  applies no cap and the summed CPU time is recorded.
- **Expected wall-clock, with basis (campaign rule for jobs over an hour).** About 5 h (range 2.5–8 h). Basis: per
  outer fold, the auxiliary `xgb_clr` (seed 0) is fitted 6 times (5 inner domain-grouped folds + 1 refit) on 17
  master targets = 102 fits, plus 2 families × 3 seeds × 8 targets = 48 main fits, ~150 XGB fits per fold on
  ~500 genus-CLR features; the measured one-thread cost of `xgb_v4mr` (148–161 CPU-s per fit at ~3,800 features,
  E23/E29) scaled by feature count gives 25–40 CPU-s per fit, ~1.25 CPU-h per fold, ~24 CPU-h for 19 folds; the
  longest shard holds 4 folds. An estimate, not a measurement. Progress: one line per finished fold in
  `logs/archv2_xgb_clr_stack_PG_shard{0..5}.log`; status in `archv2_xgb_clr_stack_PG_shards.status` and
  `archv2_lane_e.status`.
- **Bound.** `logs/archv2_watchdog.sh` (new, sha256 `4b76d3f6…3be7`; PID 3383258): after 12 h wall, if the shard
  set has not ended, it stops the shard processes by PID (TERM, then KILL after 60 s) and writes that to
  `archv2_lane_e.status`; the lane then records "a shard failed" and runs no merge, and M3 reports to the lead
  instead of restarting (a restart only under the stamped rerun rule). If the set ends in time the watchdog
  records "nothing done".
- **Owed to the lead after the merge:** the single message "gate prerequisites complete" for family P with the
  registry row ids per model and the §6 rows counted (V-7), together with the arithmetic V-8 projection of
  `xgb_v4mr_stack` (from the E23 timing record and the measured CPU time of `xgb_v4mr` and `xgb_clr_stack`).
  Preliminary arithmetic, to be completed with the measured `xgb_clr_stack` figure: auxiliary `xgb_v4mr` per fold
  6 × (17 × 161.1 + 48.5) CPU-s = 4.65 CPU-h, main fits per family per fold 18.78 / 19 = 0.99 CPU-h; `lodo` family
  P ≈ 19 × (4.65 + 0.99) ≈ 107 CPU-h, P + G ≈ 126 CPU-h, against the stamped 12 CPU-h per track (§3.3).
- No gate outcome is stated. No slot-#8 arm is started. No GPU is held. No git commit.

### E31 — `xgb_clr_stack` finished on `lodo` (P and G); V-7 list complete on family P; V-8 arithmetic (logged 2026-11-13 19:15 UTC; the run ended 2026-11-13 00:12 UTC, the previous session had ended before it)

- **Shards:** PIDs 3383270–3383275 (E30), every rc 0 at 2026-11-13T00:11:56Z (wall 1 h 59 min 39 s); 1-minute
  load 26.63 at launch, 19.13 at the end. 19 fold files, one code state (`niche.py` 32d01a52…0f07c, `archv2.py`
  a92bbf55…93ce, runner 94ac5fa2…98d66), 1 thread, 6 process ids. CPU time summed over the shards **9.64 CPU-h**
  (per fold 0.43–0.57; no `CPU_BUDGET_H` entry, no cap applied). Watchdog (12 h): "already ended; nothing done"
  at 10:12:17Z. No restart, no setting change. Wall time was below the E30 estimate (~5 h): the per-fit cost of a
  ~500-feature XGB is about 12 CPU-s at one thread, below the 25–40 CPU-s assumed by feature scaling.
- **Merge-and-score, once, 00:11:56–00:12:41Z, rc 0** (`logs/archv2_merge_xgb_clr_stack_PG.log`). Development
  LODO, 19 folds, pooled R², experiment `microbe_arch_v2_cv`, split `neon_dev/lodo_cv`, seeds 0–2:

  | Model | Family | Mean R² | Per target | Registry rows (first .. last, 48) | Table sha256 |
  |---|---|---|---|---|---|
  | `xgb_clr_stack` | P | 0.2930 | log_tn 0.074, log_tp 0.289, log_doc 0.258, log_no3 0.209, log_sc 0.749, log_turb 0.148, do 0.415, log_chla 0.201 | `05cc0ff25881` .. `571fd7638fc9` | da9ffed27a239603ae67de9bbebe8bef57bc1afdc1d569a93ea52e5f0d4aaa23 |
  | `xgb_clr_stack` | G | 0.3572 | ph 0.536, log_cl 0.192, log_so4 0.212, log_ca 0.386, log_dic 0.766, do_sat 0.201, log_nh4 0.338, log_uv254 0.226 | `edf72d99cf50` .. `bf17c13a44b2` | e1daefb3238e77cbaad0a4f3117ea82f9aa8a548a93ed3f4f4685179604b1737 |

- Reading, no gate statement: on P the stacking twin (0.293) is above `xgb_clr` (0.289) and below the V4 tables;
  on G it is the highest G table so far (0.357 against `tabpfn_clr` 0.353). Paired comparisons are not computed.
- **V-7 list on family P: every item now has a table and registry rows on `lodo`.** The message "gate
  prerequisites complete" with the row ids per model and the §6 rows counted goes to the lead with this entry.
  M3 states no gate outcome.
- **V-8 arithmetic projection of `xgb_v4mr_stack` on `lodo` (no new timing run).** Inputs: E23 timing record
  (`xgb_v4mr` 161.1 CPU-s per target, 48.5 per call, one thread); measured `xgb_v4mr` P 18.78 CPU-h = 0.988 CPU-h
  per fold for 24 fits (148 CPU-s per fit); measured `xgb_clr_stack` 9.64 CPU-h = 0.507 CPU-h per fold for
  102 auxiliary + 48 main fits (12.2 CPU-s per fit). Per outer fold D3b needs 6 auxiliary `xgb_v4mr` calls × 17
  master targets (5 inner domain-grouped folds + 1 refit; the inner calls use ~80% of the training rows, so this
  over-counts by at most about 15%) plus 24 main fits per family: auxiliary 4.19 CPU-h (measured per-fit cost) to
  4.65 CPU-h (timing record), main 0.99 CPU-h per family. **Family P: 19 × (4.19–4.65 + 0.99) = 98–107 CPU-h.
  P + G: 117–126 CPU-h.** Cross-check from the measured twin: the per-fit cost ratio `xgb_v4mr` : `xgb_clr` is
  148 : 12.2 ≈ 12, and 12 × 9.64 ≈ 117 CPU-h for P + G, consistent. Stamped D3b figure: 12 CPU-h per track
  (amendment §3.3; `CPU_BUDGET_H["xgb_v4mr_stack"] = 12.0`): the projection is about 8–9 times it for P alone,
  and the merge would refuse to score. D3b is not started; its figure is the lead's to rule on (V-8).
- Machine at this entry: load 13.5 (1 min), 158 GB free; no M3 process alive; no GPU held. No slot-#8 arm
  started, no gate row written, no git commit. Registry: 4,608 M3 rows (96 added since E29), last
  `d152dc9e9e57` 2026-11-13T00:12:39Z; 0 rows of `microbe/d1_gate_evaluation`.

### E32 — the lead's D1-gate row received: FAIL on both conditions; D2 not run; slot #8 = D3b, NOT started (logged 2026-11-13 19:40 UTC)

- Registry row `0dd1bce4203f`, experiment `microbe/d1_gate_evaluation`, 2026-11-13T19:13:29Z, `extra.written_by`
  = "lead", `extra.evaluated_once` = true. Condition 1: mean 0.1857 against 0.294 (shortfall 0.1083), fail.
  Condition 2: 0 of 8 targets at ≥ +0.03 over the strongest simple baseline (required 2); every delta negative,
  −0.095 (log_tn) to −0.248 (log_sc), fail. A0 and `xgb_nichez_context` excluded from the baseline pool as
  NicheInvert-derived; `xgb_clr_stack` computed both ways, identical. Consequence recorded by the lead: D2 is not
  run, the stop is reported, slot #8 becomes D3b `xgb_v4mr_stack`. Verified by M3 on the parsed `experiment`
  field: exactly one row of that experiment exists.
- **Observation, for the record (no action by M3):** the row carries no `extra.d1_gate` = "pass" | "fail" key.
  `archv2.require_d1_gate_row` (the `--slot8-row` guard agreed in E5) refuses a row without it, so as it stands no
  slot-#8 arm can be launched through the runner from this row. Moot if D3b is reported as not run.
- D3b is **not started** (lead instruction of 2026-11-13; V-8: its CPU figure is a separate ruling). The budget
  analysis of E31 was expanded and sent to the lead with this entry: as specified, family P 98–107 CPU-h against
  12 CPU-h stamped; the measured D3a alone (18.78 CPU-h for P) already exceeds the D3b figure, so no reduction of
  the stacking part fits the budget while remaining the pre-registered arm. M3's recommendation: do not run D3b;
  report slot #8 as not run under §11.2 / OQ12 with the arithmetic. The decision is the lead's.
- Released by the gate row and waiting for the lead's go (no new fit before it): `niche_s_tax`, the family-G
  comparators, `xgb_v4mr` G (V-5 freeze ends with its merge), `xgb_v4clr_3000` G (V-10), the GEO power file (once),
  the G10 choice row. No GPU is held. No git commit.

### E33 — lead decision: slot #8 (D3b) NOT RUN; gate row format-corrected; step 4 released and started (logged 2026-11-13 19:45 UTC)

- **Slot #8 is reported as not run under §11.2 / OQ12** (lead message of 2026-11-13, accepting M3's recommendation
  of E32). Reason, to be reported as a finding and not as an absence: the pre-registered arm `xgb_v4mr_stack`
  costs 98–107 CPU-h on `lodo` for family P (117–126 for P + G) against a stamped 12 CPU-h per track (§3.3) —
  8–9 times the figure. Derivation: the D3a unit cost was under-estimated ×6.9 (6 CPU-h per track stamped;
  18.78 CPU-h measured for P alone, 41.6 projected for P + G), and the stacking multiplier was set at ×2 where the
  construction needs (102 auxiliary + 48 main fits) / 48 = ×3.1, a further ×1.56; cross-checked by the per-fit
  cost ratio `xgb_v4mr` : `xgb_clr` = 148 : 12.2 = 12.1 applied to the measured twin (12.1 × 9.64 = 117 CPU-h).
  The stamped 12 CPU-h is below the measured cost of D3a alone, so no reduction leaves it the pre-registered
  arm; variants with fewer inner folds or fewer master dimensions would be a different arm under the old name.
  Development evidence pointed the same way: `xgb_v4mr` 0.3186 equals its cap twin `xgb_v4clr_3000` 0.3188 (a cap
  effect, §3.1), and stacking on genus features gained +0.004 (`xgb_clr_stack` 0.2930 vs `xgb_clr` 0.2893).
  Configurations of the round: #6 `niche_s` (gate failed), #7 `xgb_v4mr`, #8 not run. G5/G6 are not run.
- **Gate row corrected by the lead:** `f24d408cb4fe` (2026-11-13T19:38:19Z) supersedes `0dd1bce4203f`, same
  values, `extra.d1_gate` = "fail" added, note states that the gate was evaluated once and this is not a second
  evaluation. Verified: exactly two rows of `microbe/d1_gate_evaluation` exist; `archv2.require_d1_gate_row`
  accepts `f24d408cb4fe`. No slot-#8 arm is started from it.
- **Step 4 released (lead, CPU only, at most two jobs at once, 6 threads each, declared bounds).** Launched
  19:41:38 UTC, load 11.74, no M3 process alive before:
  - **Lane f** (`archv2_lane_f.jobs`; sharded comparators one model at a time, ruling B): `xgb_v4mr` family G
    (G3; ends the V-5 freeze at its merge) — six one-thread shards, PIDs 3657266, 3657268, 3657270, 3657271,
    3657272, 3657273, shard set `_shards/xgb_v4mr__G`, 30 CPU-h cap per family (V-2). Expected ~3.75 h wall;
    basis: the P set measured 18.78 CPU-h / 3 h 45 min wall at load ~50, timing record projects G = P. Then
    `xgb_v4clr_3000` G (V-10; appended 19:44 UTC after its family-G bit-for-bit case was rerun green at this code
    state, 19:41:14–19:41:38 UTC, 2 passed, rc 0); expected ~3.5 h (P: 16.62 CPU-h / 3 h 32 min). The tuned
    genus-CLR grids on G (`rf_clr_tuned`, `xgb_clr_tuned`) are appended only after their cases are rerun green
    (running in the background at 4 threads).
  - **Lane g** (`archv2_lane_g.jobs`): `niche_s_tax` (A1, counted, key under the amendment stamp, 6 CPU-h budget)
    as six one-thread shards — PIDs 3657262, 3657263, 3657264, 3657265, 3657267, 3657269 — then one merge;
    expected ~40 min (basis: `niche_s` 1.985 CPU-h / 32 min, same inversion). Then, one job at a time at 6
    threads: `ridge_clr`+`ridge_v4clr` G, `xgb_v4clr` G (G7), `xgb_v4clr_context` G (G8), `rf_clr` G, `xgb_clr` G,
    `rf_clr_context` G, `xgb_clr_context` G, `rf_v4clr` G, `xgb_gfo` G, `xgb_v4clr_mo` G, Ens[Ridge+XGB] genus G,
    Ens[V4-Ridge+V4-XGB] G (G9), calibration reference `xgb_v4clr` G. Expected ~18 h wall in all; basis: the
    measured P wall times of the same models at 6 threads on this runner (`xgb_v4clr_mo` 5 h 38 min, `xgb_gfo`
    2 h 33 min, `rf_v4clr` 1 h 07 min), feature-scaled for the 500-unit tables — an upper figure, since the
    E30 feature-scaled estimate was 2.5× above the measurement.
  - **Bounds:** `archv2_lane_watchdog.sh` (sha256 7ff03754…68c0; PIDs 3657239 for lane f, 3657240 for lane g),
    30 h each: stops that lane's descendant processes by PID and records it in the lane status. Progress: one
    line per fold or model in `archv2_<job>.log` / `archv2_<tag>_shard{0..5}.log`, status in
    `archv2_lane_{f,g}.status`. 12 one-thread processes alive at 19:42 UTC (load 20.1): two 6-thread jobs.
- Still to run after the lanes: the GEO power file once (after G1, G3, G7, G8, G9 are finished; G5 reported not
  run; D2–D4 script match), then the mechanical G10 choice logged with row ids (B8), then `niche_s_qmp` only if
  G10 names G1. No GPU is held or requested. No git commit.

### E34 — tuned genus-CLR grids on G appended to lane f (logged 2026-11-13 19:52 UTC)
- Bit-for-bit shard cases `rf_clr_tuned` G and `xgb_clr_tuned` G rerun at this code state, 4 threads,
  19:42:52–19:50:17 UTC: 2 passed, rc 0 (ruling B: green before the real run). Appended to
  `archv2_lane_f.jobs` at 19:52 UTC as its third and fourth shard sets (`rf_clr_tuned` G, then `xgb_clr_tuned` G;
  one model at a time, six one-thread shards each, one merge each; no `CPU_BUDGET_H` entry, CPU time recorded).
  Expected wall: the W6 runs of the same grids on family P (`cv_lodo_tuned.log`, 6 threads, unsharded) are the
  basis, see the figures printed with this entry's launch record; the synthetic cases ran 529 s (RF) and 127 s
  (XGB), so the RF grid is the heavier of the two. Lane f's 30 h watchdog covers them.
- Basis figures (W6, family P, `cv_lodo_tuned.log`): `xgb_clr_tuned` scored 2026-11-10 12:16:36 UTC,
  `rf_clr_tuned` 18:17:06 UTC, run one after the other at 6 threads → the RF grid took about 6 h wall; the XGB
  grid's own duration is not in that log, the synthetic ratio puts it near 1.5 h. Expected for G, sharded at six
  one-thread processes: RF ~6 h, XGB ~1.5 h (estimates). Lane f in all: ~3.75 + 3.5 + 6 + 1.5 ≈ 15 h, inside the
  30 h bound. Appended 19:50:42 UTC; lane f was still on its first shard set (`xgb_v4mr` G).

### E35 — workstream takeover; per-job bounds armed; correction on which code paths score; the saturation record (logged 2026-11-13T22:07:49Z)

- **Takeover.** A new M3 engineer took the workstream at 2026-11-13 ~21:56 UTC with lanes f and g running (E33, E34)
  and reported to the lead at ~22:03 UTC. The lead's reply ruled: (i) `xgb_v4mr` family G scores at its merge
  (slot #7 is released by name on `lodo` for GEO-8, row 421854a9d225; 30 CPU-h per family, row fa48ff4c72bf;
  the D1 gate bears on slot #6, not #7); (ii) arm per-job / per-shard-set bounds at about 1.5× the declared
  basis, the 30 h lane watchdogs staying as the backstop; (iii) write the saturation evidence as a dated record
  here. The lead verified the three stamp rows itself and stated that the stamp rows, not this log's account of
  its step-4 message (E33), are the binding authorisation of both lanes.
- **Correction, for the record.** The shard launcher's text "Predictions and CPU time only; no metric" is true of
  `--shard-folds` (`run_shard` → `archv2.oof` → `fit_predict`; it returns before `score_and_log` and can
  write only a `run_failed` row) and was repeated by the lead as a statement about the whole workstream. It is
  FALSE of a lane's `run` lines: `run_model` → `finish` → `save_and_score` → `microbe_cv.score_and_log`
  writes r2 / rmse / spearman / r2_anomaly / r2_region_median rows to the registry (today: `xgb_v4clr` G, "mean
  R2 0.3463", 21:25 UTC), and the merge-and-score step of a shard set does the same. Every such number is a
  development-LODO metric of a stamped comparator, ablation or counted model on development rows only
  (`load_design()` drops holdout rows; `attach_master` raises `ProtectedRowError` on a protected id; no code
  in these paths opens `protected_labels.parquet`). No gate is crossed; the reason given earlier was wrong.
- **Live state at 22:00 UTC (verified from `ps`, the logs and the shard JSONs, not from the status files).**
  Lane f (shell 3657237): `xgb_v4mr` G shard 0 (pid 3657266, folds 0 6 12 18) on fold 18 since 21:50:15Z; the
  five sibling shards ended rc 0 at 21:50–21:54Z; 18 folds written, 40.4–45.5 min wall each (mean 43.2),
  0.673–0.757 CPU-h each, sum 12.97 CPU-h; projected 13.7 CPU-h at the merge against the 30 CPU-h family cap, so
  the merge will score. ETA of the shard set ≈ 22:33Z (22:30–22:36), merge +~35 s. Lane g (shell 3657238):
  `xgb_v4clr_context` G (pid 3689918, 6 threads, ~384 % CPU) started 21:25:48Z, folds 1–8 at 4.26 min/fold
  (34.1 min), ETA ≈ 22:48Z; 2.19 CPU-h after 8 folds, ~5.2 projected. Remaining lane-g lines and their bases:
  `rf_clr` 45 min and `xgb_clr` 39 min (family P, 2026-10-25 run, 6 threads), `rf_clr_context` ≤ 98 min,
  `xgb_clr_context` ≤ 70 min (upper figure: `xgb_v4clr` G today), `rf_v4clr` 1 h 07 min, `xgb_gfo`
  2 h 33 min, `xgb_v4clr_mo` 5 h 38 min (lanes b, c), ensembles and calibration < 1 min: lane g done ≈ 11:00–13:00Z
  2026-11-14. Lane f after `xgb_v4mr` G: `xgb_v4clr_3000` G ~3.5 h, `rf_clr_tuned` G ~6 h, `xgb_clr_tuned` G
  ~1.5 h (E33/E34 bases): done ≈ 09:30–10:00Z 2026-11-14. Load 30–34; M3 holds no GPU.
- **Per-job bounds armed (ruling ii), 22:06:14Z, without touching any running process.**
  `sentinel_runs/microbe/logs/archv2_job_watchdog.sh` sha256
  7e297ce3cfd9605a4a03a2d0999540cb74234a274d02651f8ed3eff06c779776, pids **3711540 (lane f)** and **3711581
  (lane g)**. Every 60 s it re-reads the lane status (re-armed in the same action that reads its state), finds the
  unit in progress (run job, shard set, or the merge after `end shards X rc=0`), and when that unit has run longer
  than its bound it TERMs, then after 60 s KILLs, the lane's python descendants by PID and writes the event to the
  lane status; the lane shell then records the failed unit and goes on. It also trips on "lane shell not alive
  while the status has no `lane X done`". Bounds (1.5 × basis, floor 0.25 h) and their bases are in
  `archv2_jobwd_f.bounds` (sha256 ac2734cd…bc93: `xgb_v4mr_G` 4.4 h from 4 folds × 43.2 min; `xgb_v4clr_3000_G`
  5.3 h; `rf_clr_tuned_G` 9.0 h; `xgb_clr_tuned_G` 2.3 h; each merge 0.25 h) and `archv2_jobwd_g.bounds`
  (sha256 e12f5b96…13d0: `xgb_v4clr_context_G` 2.0 h from 19 × 4.26 min; `rf_clr_G` 1.2; `xgb_clr_G` 1.0;
  `rf_clr_context_G` 2.5; `xgb_clr_context_G` 1.8; `rf_v4clr_G` 1.7; `xgb_gfo_G` 3.9; `xgb_v4clr_mo_G` 8.5;
  ensembles and calibration 0.25). Parser checked read-only on the live status files and on four synthetic cases
  (merge in progress, failed shards, run after merge, ended run) before arming; heartbeat every 30 min in
  `archv2_jobwd_{f,g}.log`. The 30 h lane watchdogs (3657239, 3657240) stay underneath. Not one of the three
  hashed code files; no runner setting and no seed changed.
- **The saturation record (ruling iii). Family P, development LODO, mean pooled R² over the 8 primary targets;
  registry rows of experiments `microbe_phase1_cv` and `microbe_arch_v2_cv` (config.family P), split
  `neon_dev/lodo_cv`, filtered on the parsed `experiment` field, one superseded row (0dd1bce4203f) dropped.**
  - 45 configurations have a full 8-target table. The top ten span **0.3026–0.3250 (0.022 wide)**:
    Ens[V4-Ridge+V4-XGB] 0.3250, V4-XGB[cap 3,000] 0.3188, V4-MR-XGB 0.3186, V4-XGB[+DOY+location] 0.3171,
    V4-XGB 0.3143, Ens[Ridge+XGB genus] 0.3072, TabPFNv2[V4-CLR] 0.3050, Ens[SeqSet+Ridge] 0.3045,
    Ens[SeqSet+SeqSet+Ridge] 0.3038, Ens[V4-Ridge+V4-XGB+Ridge[DOY+location]] 0.3026 — linear, tree, in-context
    transformer and set-network families together.
  - The per-target bootstrap CI half-width (paired site/domain-cluster bootstrap of the scorer, registry
    `ci_low`/`ci_high`) is **0.09–0.21** (median over the top five per target: log_sc 0.086, log_tp 0.118,
    log_doc 0.126, log_turb 0.129, do 0.134, log_no3 0.141, log_chla 0.150, log_tn 0.208). The per-target spread
    of the top five models is **0.014–0.052** (log_tp 0.014, log_chla 0.015, log_tn 0.030, log_sc 0.037, log_turb
    0.040, log_no3 0.049, do 0.052, log_doc 0.052): on every target the top five sit inside one CI half-width.
  - **The per-target winner is a different model each time:** do XGB[genus-CLR+DOY+location] 0.471; log_chla
    V4-XGB[+DOY+location] 0.241; log_doc TabPFNv2[V4-CLR] 0.404; log_no3 Ens[V4-Ridge+V4-XGB] 0.307; log_sc
    V4-XGB[cap 3,000] 0.814; log_tn SeqSet[seqset_id] 0.173; log_tp Ens[V4-Ridge+V4-XGB] 0.319; log_turb
    WA-PLS[V4 units, sqrt] 0.235 — seven distinct models of five unrelated families over eight targets.
  - **Within a held-out region no leading model beats the region mean:** `r2_region_median` is −0.37
    (Ens[V4-Ridge+V4-XGB]), −0.40 (V4-XGB cap 3,000), −0.44 (V4-XGB +DOY+loc), −0.45 (V4-MR), −0.49 (TabPFN),
    −0.54 (XGB genus); `r2_anomaly` 0.18–0.22. The pooled 0.32 is carried by between-region contrast; the
    within-region signal that an architecture would have to extract is not resolved at 1,215 development events
    in 19 domains (394–1,183 labelled rows per target).
  - **Family G (GEO-8) shows the same shape today:** XGB[genus-CLR]-Stack 0.357, TabPFNv2[genus-CLR] 0.354,
    V4-XGB 0.346, Ridge[genus-CLR] 0.346, TabPFNv2[V4-CLR] 0.338, WA-PLS 0.338 — five families inside 0.02.
  - **More rows of the same network did not move it:** `lodo_x001` (+517 .001 events) gave +0.01 for the tables
    and +0.01 for V4-Ridge (handoff, L1).
  - Reading: the same data-limit signature M6 Hydro reported (unrelated families inside noise of each other).
    The amendment's bar (§2.6: mean ≥ 0.294 and +0.03 over the strongest simple baseline on ≥ 2 targets) was set
    against this ceiling; no configuration of the 45 clears the second condition against the per-target best.
- **The D1 negative has its own mechanism, and the saturation does not excuse it.** NicheInvert-S 0.1857 is 0.13
  below the ceiling, on all eight targets, far outside the noise above. Calibration diagnostic (lead ruling A1,
  `cv_archv2/lodo/P/niche_s_calibration.json`): SD(pred)/SD(obs) 0.25–0.50 on seven of eight targets (0.89 on
  log_sc only), within-domain SD ratio 0.22–0.37 against 0.43–0.78 / 0.40–0.89 for `xgb_v4clr`; within-domain
  slope −0.22 (log_chla), 0.52 (log_doc), 1.43–1.46 (log_no3, log_turb, do); `r2_region_median` −0.64 (−1.42 on
  log_tn). The solver is not the cause: first-step failure share 0.2 %, exact-Hessian share 99.7 %, 5.6 Newton
  steps, in-vocabulary read share 98.9 %, N_eff chosen at 10–30, n_units ~65,800. The A0 ablation (flat prior)
  is lower still (0.104) and the control XGB on NicheInvert-z features (0.139) carries less information than raw
  genus CLR (0.289). The inversion of the 17-dimension master vector shrinks nearly every prediction to the
  context prior: a model-class result, reported as a clean architectural negative.
- **Recommendation accepted by the lead:** the §11.2 freeze candidate reports the D1 negative with this
  mechanism, the saturation evidence above, slot #8 as not run (E33), and that no further architecture arm be
  stamped on this task; the live branch under the project owner's directive is to enlarge or harden the dataset.
- **Data routes, scoped only — no acquisition started, nothing downloaded, nothing stamped.** What any route must
  deliver: new *domains* (regions, networks), not more rows inside the 19 NEON domains, because the ceiling is a
  between-region one and `lodo_x001` showed what more NEON rows buy (+0.01).
  1. **England EA river 16S with paired chemistry** — already written into this amendment as tracks H3/H4 (§9, §10;
     ENA PRJEB90117, 2021–2023 metabarcoding; EA-dev 15 groups / 1,094 runs, EA-test 7 groups / 549 runs; labels
     `water_chem.csv`, Zenodo 18668846, CC BY 4.0, md5-pinned). NOT released (rows 421854a9d225, ccbf6d0e2fb5:
     "EA added family", "EA label download", H4 each need a stamped deviations file). Cost: CPU only; a frozen
     `microbe_ea_ids.json` before any label download; one sealed look `M3E/test`. What it buys: 22 new groups of
     a second national network — a transfer test, and (H4) ~1,100 EA-dev rows as development data in a new
     geography. Power is the limit (§9.5: minimum detectable Δρ about 0.07–0.25 at Holm-8).
  2. **NEON RELEASE-2027 (Test-B, 2025 events)** — pre-registered secondary (§7.6, protocol §10.5); ~Jan 2027;
     ~0 compute; roughly doubles unseen-test power but adds no new domain, so it raises test power, not the
     development ceiling.
  3. **US EPA NRSA / USGS 16S with chemistry** — named in the handoff as a candidate external geography; access,
     licence and whether paired chemistry is released are unchecked; no counts exist. Would need its own protocol
     section, frozen split and power check before any result. Not scoped further here.
  Order the data suggests: 1 (already pre-registered, label-free partition drawn, needs only the stamped
  deviations file) before 3; 2 arrives on its own.
- No launch beyond the two watchdogs. No GPU. No git commit.

### E36 — H3 deviations file drafted (not stamped); corroboration of E35 from two other workstreams; lanes f and g progress (logged 2026-11-14T07:31:23Z)

- **Lead authorisation (2026-11-14, recorded as given):** draft the EA-family (H3) deviations file; nothing is
  downloaded until the lead stamps it; the frozen `microbe_ea_ids.json` must be pinned before any label download;
  the power limit (MDE Δρ ≈ 0.07–0.25) stated at the top with what H3 could and could not show; the region-median
  finding as the motivation with its numbers; no reopening of slot #6 and no new architecture arm; NEON
  RELEASE-2027 stated as adding test power but no domain; H3 before NRSA.
- **Draft on disk:** `docs/preregistration/microbe_arch_v2_deviations_02.md`, **sha256 `d230f3eb1d0c46a8ade1f215d56c369accb88e3256618a2e971519edadaf72d4`**, mtime
  2026-11-14 02:30:38.633796563 -0500, 310 lines, mode 0664 (NOT 0444: unstamped, the lead sets the mode at the stamp). It declares
  `**Releases:** EA` only. Verified with `stamp.release_status("EA")`: `released = False`, the file appears in
  `declared_in` only; `require_release` refuses. Design A with H4 **not run** (ruling A2/OQ6: the header check E8
  found no site or date key in `water_chem.csv`), hence one look `M3E/test` on all 22 letter groups; NicheInvert-S
  removed from the EA model list (declared change, lead may restore); a pre-declared MDE rule (MDE(Δρ) > 0.20 →
  descriptive); the §5 order of operations: M3E single-look guard with rule-7 hardening (does not exist yet —
  `testlook.py` has no M3E mode — code and independent review owed before any label) → label-free ENA R1 stream
  after I-11 (204.4 M reads, ~25–37 GB streamed, < 0.3 GB kept, ~7 h expected from the five runs of 2026-11-10,
  bound 10.5 h) → ids freeze with a label-free ICC bound from the frozen models' predictions → `water_chem.csv`
  (309,159 bytes, md5 39cf8a63…9a6e) → count-only script (I-08) → one look. The E4 disclosure is repeated in §2 as
  the lead instructed in E8. State of the data root at writing: `raw/ea_biofilm/_stream` empty,
  `processed/ea_biofilm/_parts` five parts of 2026-11-10, no ids file, no label file, no EA freeze.
- **Corroboration of E35 (lead message of 2026-11-14, recorded as given; to be read beside E35):** SENTINEL-Hydro's
  residual diagnostic found S = 0.73 of its error variance common to three unrelated model families (neural, GBM,
  physics), the shared part time-varying and unreachable by static catchment attributes (cross-validated R²
  negative); SENTINEL-Lite found its ensembling step moves scores by more than the gaps it ranks arms by (1.523
  points against a median adjacent gap of 0.297; six of nine arms change position under a defensible alternative
  unit). With M3's negative `r2_region_median` for every leading model these are three independent instances of
  one finding: the differences selected on are smaller than the noise of the measurement. The lead applied
  M3's diagnostic to SENTINEL-Biota's sealed test look: all six SOTA targets keep region-level CIs excluding zero
  (recorded here from the lead's message; M3 did not read M5 rows). New campaign rule from E35: every pooled
  metric is reported with its within-group version beside it.
- **Lanes (status files, verified against `ps`):** lane f — `xgb_v4mr` G merged and scored 22:33:14Z 2026-11-13
  (13.68 CPU-h of 30; registry rows `db059d3f98eb`, `aba08050bde5`, `92cfd5d1c0ec`, `f69610ca92d2`,
  `10c4adcae17e`, `2f4cdbc097f3`, `12e5d0a7d2b7`, `076e4f318d04`; mean R² 0.3758 on GEO-8), `xgb_v4clr_3000` G
  merged 00:46:38Z (mean 0.3704), `rf_clr_tuned` G shards running since 00:46:38Z (bound 9 h). Lane g —
  `rf_clr`, `xgb_clr`, `rf_clr_context`, `xgb_clr_context`, `rf_v4clr`, `xgb_gfo` G done (means 0.3198, 0.3453,
  0.2931, 0.3191, 0.3514, 0.3385); `xgb_v4clr_mo` G running since 03:35:59Z (bound 8.5 h). Per-job watchdogs
  3711540 / 3711581 heartbeating every 30 min; no bound tripped. No GPU, no acquisition, no git commit.

### E37 — lead rulings on the H3 draft; M3E guard code and tests written; the draft moved under a held hash (recorded against M3); family-G replication (logged 2026-11-14T07:40:27Z)

- **Lead rulings of 2026-11-14 on deviations file 02 (recorded as given):** (1) design A stands, H4 not run (A2/OQ6;
  the E8 header check is the evidence); (2) NicheInvert-S dropped from the EA model list — approved as a tightening
  (one Holm comparison saved); (3) the §0 power section and its pre-declared consequences are **binding** (MDE(Δρ)
  > 0.20 → descriptive before any label; < 2 confirmatory → no comparative claim; a wide interval is "not separable
  at this power", never a tie); (4) **H3 is an evaluation-only transfer test; it adds no development rows and
  cannot move the development ceiling; it is stamped as that and never reported as satisfying the enlargement
  directive** — the sentence travels with every H3 number. Separately commissioned, **not started** until the
  draft is stamped: a counts-and-feasibility scoping of whether any accessible second-geography source (US EPA
  NRSA, USGS) carries the site and date keys the EA chemistry lacks. Lead instruction: write the M3E guard code
  now; its independent review runs in parallel with the stamp.
- **The draft moved under a hash the lead was holding — recorded against M3.** E36 and the 07:31Z message gave the
  lead sha256 `d230f3eb…af72d4` (310 lines, mtime 02:30:38 EST). At 02:37:51 EST M3 added the binding sentence of
  ruling (4) to §4.4 (four lines; content approved by the lead) and did not report the new hash in the same
  message. The lead found a different file when going to stamp. Same failure class as the lead's own F-4 (a file
  changed under an open review without notice). Durable rule adopted by M3: **a file whose hash someone holds is
  not changed without saying so in the same message; before changing any file, check whether it is under an open
  review or stamp.** The draft is now final; no further edit is planned. **Hash to hold:
  `dc25373c1f51424fc7f108203799819a4b76e3531fc5ed8f22a4c9efa78c02f8`, 314 lines, mtime 2026-11-14 02:37:51.901294394 -0500.** Content unchanged except the §4.4
  addition; the lead has ruled no re-work.
- **M3E single-look guard written (rulings §4 precondition; dev02 §5.1):** `sentinel/models/microbe/testlook_ea.py`
  sha256 `edf4f63d3c196b9d188fb4b4cdb41bd83040416aab4488bc77069a3ff6ffd950` (377 lines), reusing the NEON guard's import-closure, hashing,
  O_EXCL and pin functions (`testlook.py` unchanged: 7/7 of its tests still pass, 07:38Z). Rule-7 hardening as
  the NEON guard, plus four EA additions: the label file is readable only inside the scoring window (sealed, not
  scored, no scoring row, claim held by this pid/host, path outside every project root, size 309,159, md5
  39cf8a63…9a6e, sha256 = freeze pin) and never before sealing; the ids file must exist, be 0444 and match
  `ids_sha256`, with the design-A facts (A, h4 not_run, 22 groups) and the confirmatory list identical in freeze
  and ids file; firewall on the label path and on the sealed folder; **no freeze loads while
  `scripts/eval/microbe_ea_final.py` is missing** (the driver does not exist yet; it needs the NEON freeze and its
  own review). Tests `tests/test_microbe_ea_testlook.py` sha256 `6c08beb20fd557fea82c7bcb2d422c612f0dff272969f929014d5b6b5a82fe8b`,
  9 cases in tmp_path (candidate/unauthorised freezes; driver, ids file and design-A facts; exclusive claim and
  existing test rows; label window; access closes at sealing and sealed folder verified; sealed row match; pid/host;
  abort closes the claim; code hash covers the EA closure and governing texts): **9 passed, rc 0, 07:39:35–07:39:37Z,
  4 threads** (two earlier runs failed on a defect in the test helper, which hashed a deleted file; fixed, guard
  unchanged). The three shard-hashed code files (niche.py 32d01a52…, archv2.py a92bbf55…, runner 94ac5fa2…) are
  untouched and equal the state recorded in the running `rf_clr_tuned_G` shards. Review brief for the independent
  reviewer: `docs/preregistration/reviews/arch_v2_20261110/M3E_guard_review_brief.md` sha256
  `7bdad31e24465f2472c05891239472ea1c04932c2bfb2483afc3680d07d2a2cd`.
- **Replication, not restatement (lead, 2026-11-14):** the E35 saturation finding reproduces on the second target
  family. Family G (GEO-8), development LODO, registry rows of `microbe_arch_v2_cv` with config.family G,
  superseded rows dropped: `r2_region_median` is negative for **every** model — −0.29 (V4-XGB+DOY+location),
  −0.35 (XGB genus-CLR Stack), −0.36 (V4-XGB cap 3,000), −0.38 (V4-MR), −0.38 (V4-XGB), −0.41 (RF V4-CLR), −0.43
  (XGB genus-CLR), −0.44 (TabPFN genus-CLR), −0.47 (Ridge genus-CLR), −0.51 (V4-Ridge), −0.54 (RF genus-CLR) — while
  pooled R² sits at 0.32–0.38 and `r2_anomaly` at 0.15–0.23. Eight models of four families inside 0.03 at the
  top (0.345–0.376). The cap effect replicates too: V4-MR 0.3758 vs its cap twin 0.3704 on G (0.006) as 0.3186 vs
  0.3189 on P. The pooled score is between-region contrast on both families.
- Lanes at 2026-11-14T07:40:27Z: lane f `rf_clr_tuned` G shards, 18 of 19 fold files written, ~7 h elapsed against the 9 h bound;
  lane g `xgb_v4clr_mo` G ~4 h against 8.5 h. No bound tripped. No acquisition, no GPU, no git commit.

### E38 — M3E guard: independent review returned fix_then_rereview; B1–B3 and four rulings fixed; mutant gaps closed; brief rewritten at demonstrable strength (logged 2026-11-14T08:09:46Z)

- **Review verdict (lead, 2026-11-14, recorded as given): fix_then_rereview; the guard did not pass; no acquisition
  authorised.** B1 — `assert_no_scoring_rows` filtered on `experiment == look` and missed rows under
  `microbe_ea_test` (a name the module itself lists) and split-prefixed rows; the NEON driver already logs under a
  second experiment name, so the EA driver plausibly would. B3 — an upper-case `label_file.sha256` passed
  `load_freeze` (`.lower()`) but failed the raw comparison in `label_file` after sealing, killing the look with
  the freeze pinned in the claim record; the freeze sha pin was exercised by no test (mutant M05 survived). B2 —
  sealing required no claim (possible with none, after abort, or by another pid while the driver's claim was
  open). Four rulings: `label_file` gates on `check_sealed`; the label pin is verified before the claim; the ids
  file's `design` key is checked; a label-free §5.3 row must not block the claim. Mutants 55 run / 37 killed / 18
  survived, seven real. Brief claims 2, 4, 8, 9, 10 held only partially (8 false in the strict sense): the brief
  overstated the guarantees. The lead also asked that `testlook.py`'s hash be on the record.
- **Fixes (guard rewritten):** `test_rows()` now takes every row `is_test_row` recognises (experiments
  `M3E/test`, `microbe_ea_test`; splits starting `M3E/` or `ea_england`); `scoring_rows()` = those minus
  `SETUP_METRICS`; `used_rows()` (claimed / sealed / aborted / scoring) block a claim, the label-free
  `PRE_LOOK_METRICS` (`ids_frozen`, `power_bounded`, `label_pinned`, `counts_only`) do not. Digests are
  normalised to lower case at load (`_hex`) and compared lower-case everywhere; `verify_label_pin` (path outside
  roots, size, md5, sha256) runs inside `claim` before anything is burned and again in `label_file`.
  `seal_predictions(look, freeze)` requires `require_open_claim(freeze["_sha256"]) == look`. `label_file` requires
  claim by this pid/host under this freeze, not aborted, `check_sealed` passing, no scoring row, pin passing.
  `_design_facts_ok` is applied to the ids file too (missing key refused). `claim` refuses any pre-existing state
  file in the look directory with an empty registry (O_EXCL isolated). `mark_scored` and `abort` raise
  `ProtectedDataError` on a second call. `check_sealed` requires exactly one sealed row and a present
  `SHA256SUMS`.
- **Tests:** 18 cases (was 9): the seven real mutant gaps each have a named test (freeze sha pin; O_EXCL with empty
  registry; `SCORED.json` alone; ids-file facts; host half of pid/host; two sealed rows; `SCORED.json` and
  `ABORTED.json` exclusivity), plus B1/B2/B3 regression tests and a synthetic-root test that the code hash changes
  with a closure file. **18 passed, rc 0, 08:07:47–08:07:49Z, 4 threads; NEON guard suite 7 passed, rc 0,
  08:07:49–08:07:51Z.** Three intermediate runs failed on test-helper defects (`monkeypatch.undo()` reverting the
  sandbox roots; reading a not-yet-created registry); fixed with `MonkeyPatch.context()`; the guard was not
  changed by those fixes.
- **Hashes at this entry:** `sentinel/models/microbe/testlook_ea.py` `747bd14c37d4a666bc6bf88c6c6f82a83fafed92a2313c958af5c1094b4b9535` (434 lines);
  `tests/test_microbe_ea_testlook.py` `b7ff3ed6594045745d16144b7e384ee3e3510a61eea3864732b97228e4bfb673` (18 cases);
  `sentinel/models/microbe/testlook.py` (NEON guard, **unchanged by M3**) `a8def2a45a314b1095d6fda44cce2df9f945ca90c1b40e6d1c172f840205c5c8`;
  review brief rev. 2 `docs/preregistration/reviews/arch_v2_20261110/M3E_guard_review_brief.md`
  `37f1dccd123d6d8da6631863a1652e92fe927ebcd0d3e2b3147bc82da5eedee7` — each guarantee stated at the strength a named test demonstrates, with a
  section of what is NOT demonstrated (every driver obligation, the re-exported NEON pin functions, the I-08 script,
  the registry writer, concurrency, and that `is_test_row` sees only the listed names — the driver's experiment
  naming is load-bearing). Deviations file 02 unchanged: `dc25373c1f51424fc7f108203799819a4b76e3531fc5ed8f22a4c9efa78c02f8`.
  Shard-hashed code files unchanged (niche.py 32d01a52…, archv2.py a92bbf55…, runner 94ac5fa2…).
- **Not done, by instruction:** `scripts/eval/microbe_ea_final.py` (needs the NEON freeze; its own review when
  written); the I-08 count-only script; the NRSA/USGS key scoping (after the stamp). No label downloaded, no look
  authorised, no acquisition, no GPU, no git commit. Lanes healthy under their bounds (see the watchdog logs).

### E39 — lead rule on re-deriving bounds; scoped re-review commissioned; lane g done (family-G table complete, G9 finished); GEO power file now unblocked but NOT run (logged 2026-11-14T08:14:15Z)

- **Lead rule (2026-11-14, recorded as given), on the `xgb_clr_tuned_G` bound revision of E38: "a bound may be
  re-derived for a unit that has not started, on evidence from outside that unit, before any of its own output
  exists. A bound for a running unit is never raised because it is about to trip."** The revision met the first
  (the unit had not started; the basis was the RF grid's measured fold time through a pre-existing ratio; the
  derivation is in the bounds file) and the running `rf_clr_tuned_G` set was held at 9.0 h although ~30 % over its
  estimate. The lead named B3's fix as closing the class (a bad pin of any kind is caught before the claim) and
  B1's fix as making the EA driver's experiment naming a correctness decision. Scoped re-review commissioned with
  the four E38 hashes; it reproduces each original failure against the fixed module and checks brief revision 2
  claim by claim. Nothing authorised beyond what already was.
- **Lane g done 2026-11-14T08:11:36Z** (begun 19:41:38Z the day before; 12 h 30 min wall against the E33 upper
  figure of ~18 h and the 30 h backstop). Its per-job watchdog 3711581 exited at 08:12:27Z on "lane g done"; no
  bound tripped on either lane. Last four jobs: `xgb_v4clr_mo` G 03:35:59–08:10:15Z (4 h 34 min; basis 5 h 38 min
  P; bound 8.5 h), mean R² 0.3560; Ens[Ridge+XGB genus] G 0.3668; Ens[V4-Ridge+V4-XGB] G (**G9**) 0.3545;
  calibration reference `xgb_v4clr` G written (within-domain slope 0.50–1.01, SD ratio 0.54–0.77 by target).
- **Family G (GEO-8) development table complete: 28 models with all 8 targets** (registry, experiment
  `microbe_arch_v2_cv`, config.family G, superseded rows dropped). Pooled mean R² / anomaly / region-median:
  V4-MR (G3) 0.3758 / 0.210 / −0.38; V4-XGB cap 3,000 0.3704 / 0.204 / −0.36; Ens[Ridge+XGB genus] 0.3668 / 0.206 /
  −0.43; XGB genus Stack 0.3572 / 0.176 / −0.35; V4-XGB multi-output 0.3560 / 0.214 / −0.51; Ens[V4-Ridge+V4-XGB] (G9)
  0.3545 / 0.217 / −0.35; TabPFN genus 0.3534; RF[V4-CLR] 0.3514; V4-XGB (G7) 0.3463; Ridge genus 0.3457; XGB genus
  0.3453; V4-XGB+DOY+loc (G8) 0.3419 / 0.228 / −0.29; … NicheInvert-S (G1) 0.1989 / 0.107 / −0.77; A1 0.2168; A0
  0.1453. Twelve models of five families within 0.034 at the top (0.342–0.376); `r2_region_median` negative for all
  28 (−0.29 to −2.21); the saturation shape of E35/E37 holds on the finished table. Among the selectable GEO
  entries G1, G3, G7, G8, G9 the highest GEO mean is **G3 `xgb_v4mr` 0.3758**; the best development model on
  several targets is a comparator (e.g. ph 0.60 V4-XGB cap 3,000; log_dic 0.855 the same), which §7.5 says is
  reported and bars a SOTA label on that target.
- **What this unblocks, and is NOT started:** every GEO entry the GEO_POWER release waits on is finished or
  reported not run (G1, G3, G7, G8, G9 finished; G5 not run — row ccbf6d0e2fb5; rulings §4), so the GEO power file
  may now be computed once (`scripts/eval/microbe_geo_power.py`, after the D2–D4 script match), then the
  mechanical G10 choice row (B8), then `niche_s_qmp` only if G10 names G1 — which on these numbers it does not
  (G3 is highest; G10 would be `xgb_v4mr_qmp`, needing the label-free QMP confound check already written, E19).
  E33 placed these after BOTH lanes; lane f is still running. M3 waits for the lead's go.
- Lane f at 2026-11-14T08:14:15Z: `rf_clr_tuned_G` shards 18 of 19 folds, the last shard (pid 3769720, fold 18) running since
  ~06:34Z, due 08:25–08:40Z against the 09:46:38Z bound; then `xgb_clr_tuned_G` (bound 2.9 h, E38). Per-job
  watchdog 3711540 alive. No label, no look, no acquisition, no GPU, no git commit.

### E40 — lead ruling: wait for lane f before the GEO power file (logged 2026-11-14T08:16:04Z)

- **Lead ruling (2026-11-14, recorded as given): "wait for lane f. Do not run the GEO power file yet."** The release
  condition of row ccbf6d0e2fb5 is met, but E33 placed the file after both lanes and lane f is still writing
  family-G models (`rf_clr_tuned`, then `xgb_clr_tuned`). The power file is computed once; computing it on a table
  about to gain two models would mean either recomputing it (forbidden) or carrying a figure from an incomplete
  table. **When lane f finishes, in this order:** verify the script's hash against the D2–D4 match the stamp
  requires; declare its expected wall clock with its basis and its bound; report both to the lead; then run. The
  hash and bound are reported before the first line of output exists.
- Noted by the lead, not yet ruled, both belonging with the G10 choice after the power file: G3 `xgb_v4mr` has the
  highest GEO mean (0.3758) among selectable entries, so G10 is `xgb_v4mr_qmp` and `niche_s_qmp` does not run —
  to be recorded as a consequence with row ids when the mechanical choice is made; on `ph` and `log_dic` the best
  development model is a comparator (V4-XGB cap 3,000, 0.60 and 0.855), reported plainly under §7.5 as barring a
  SOTA label on those targets.
- The lead counted the complete family-G table (28 models; twelve of five families within 0.034; region-median
  negative for all 28) as the fifth independent instance of the campaign's measurement-noise finding, beside
  SENTINEL-Hydro (73 % shared error), SENTINEL-Lite (ranking swing), SENTINEL-Sonde (unmeasured gate margin) and
  SENTINEL-Toxin (unmeasured selection margin), and the only one measured on a finished table.
- Nothing else changes: no label, no look, no acquisition, no NRSA/USGS scoping, no GPU, no git commit.

### E41 — GEO power file pre-flight (hash, inputs, declared wall and bound); NOT run (logged 2026-11-14T08:18:10Z)

- **Hash.** `scripts/eval/microbe_geo_power.py` on disk: sha256
  `2eeabb69d5cc63df9d3db0d8b2ef3d05e42dd2d86c66a3ad6354c8e37c5719fc` (232 lines). This equals the hash E18 recorded
  at 00:20Z 2026-11-11 for the script "brought into line with D2–D4, with tests" (dev01 ruling D4), before any
  power run. It is **not** the hash in stamp row ccbf6d0e2fb5 (`e8a60f7d…2dad`, 23:39Z 2026-11-10), which is the
  pre-D2–D4 version; that row's own text releases GEO_POWER "after G1, G3, G7, G8, G9 are finished or reported not
  run and the script matches D2–D4", i.e. it anticipates the edit. The script carries the D2–D4 rules in code:
  pairs against `tier0_best`, `rf_clr`, `xgb_clr`, `rf_clr_tuned`, `xgb_clr_tuned` plus the two context
  comparators for G1 and G8 (D3); SE = 95 % percentile-interval width / (2·z₀.₉₇₅) of `evaluate.paired_vs`, B = 1,000,
  seed 0 (D4); holdout scaling √(1,215/214) for every target (D2); `--not-run ENTRY=REF` checked against the
  registry or the log headings (D4). Its gate: `stamp.require_release("GEO_POWER")`, refuses if
  `docs/preregistration/microbe_geo_power.json` exists (written once), refuses an unreleased scheme, refuses if any of
  G1/G3/G7/G8/G9 is neither finished nor reported not run or any needed comparator lacks a `_scores.json` on
  `cv_archv2/lodo/G`. Three tests in `tests/test_microbe_archv2.py` (refuses without release; not-run references;
  hand-checked file written once; 24 pairs with G3 not run, 29 with all five). The lead rules whether this reading
  of "matches D2–D4" stands before the run.
- **Inputs.** All five entries finished on lodo/G (G1 `niche_s`, G3 `xgb_v4mr`, G7 `xgb_v4clr`, G8
  `xgb_v4clr_context`, G9 `ens_ridge_v4clr+xgb_v4clr`); G5 is not in the script's ENTRIES, so no `--not-run` is
  passed. Comparators present: `tier0_best`, `rf_clr`, `xgb_clr`, `rf_clr_context`, `xgb_clr_context`;
  **`rf_clr_tuned` and `xgb_clr_tuned` are lane f's two remaining merges** — the script refuses until both
  `_scores.json` files exist, which is the material form of the lead's E40 ruling. 29 pairs × 8 targets = 232
  paired bootstraps; seed-0 files for stochastic models.
- **Declared wall and bound.** Basis: `evaluate.paired_vs` at n = 1,215, B = 1,000 on synthetic arrays of the
  development size took 0.23 s (120 sites) – 0.29 s (300 sites) → 232 pairs ≈ 0.9–1.1 min, plus design load and
  registry writes (24 rows) ≈ 1–2 min. **Expected ≤ 5 min wall at 2 threads; bound 15 min** (`timeout 900`), after
  which it stops and the attempt is reported; the output file is created exclusively, so a stopped run leaves either
  no file or a complete one. Development rows and labels only; no protected block is opened.
- **Watchers armed** (background waits, single notification each): one on `end merge rf_clr_tuned_G` / `no merge` /
  a bound trip / lane shell death; one on `lane f done` or lane shell death. Lane f at 2026-11-14T08:18:10Z: `rf_clr_tuned_G` last
  shard still on fold 18 (bound 09:46:38Z).
- Not run. No label, no look, no acquisition, no GPU, no git commit.

### E42 — lead resolution of the hash conflict inside stamp row ccbf6d0e2fb5: row ea81ee3cefbb; power script authorised at 2eeabb69… when lane f finishes (logged 2026-11-14T08:21:07Z)

- **Registry row `ea81ee3cefbb`** (verified by M3 on the parsed `id` field: 2026-11-14T08:19:52Z, experiment
  `microbe/prereg_snapshot`, model `lead`, metric `stamp_hash_conflict_resolution`, `extra.written_by` = "lead",
  `extra.resolves_row` = ccbf6d0e2fb5, `extra.authorised_script_sha256` = {`scripts/eval/microbe_geo_power.py`:
  2eeabb69d5cc63df9d3db0d8b2ef3d05e42dd2d86c66a3ad6354c8e37c5719fc}, `row_ccbf6d0e2fb5_not_edited` = true). The
  lead's ruling, recorded as given: row ccbf6d0e2fb5 both **pins** the script (`extra.sha256` → e8a60f7d…) and
  **conditions** the release on "the script matches D2–D4"; the condition governs and the pin recorded the state at
  stamp time, superseded by dev01 ruling D4 itself ("brought into line with D2–D4, with tests, before it runs").
  Evidence the lead verified directly: dev01 rulings lines 48 and 77; log E18 line 218; the on-disk code carrying D2,
  D3 and D4. The run still requires both lane-f merges present, exclusive once-only output, ≤ 5 min expected against
  a 15 min bound, the hash re-verified at launch and restated with wall and bound in the launch message.
- **General rule from the lead (recorded as given):** where a row both pins a file and states a condition the file
  must satisfy, the condition governs and the pin is read as "the state when the row was written"; a pin meant to be
  binding must say the file may not change.
- **Observation on the row, for the lead (no action by M3):** its `workstream` field is `"microbe"`, not
  `"M3-microbe"`, so any listing filtered on M3's workstream name misses it; `stamp._stamped_shas` does not filter
  on workstream, so the guard is unaffected, and the row releases no key (it names no file hash of a deviations
  file as a stamp).
- Hash on disk at 2026-11-14T08:21:07Z: 2eeabb69… (unchanged). Lane f: `rf_clr_tuned_G` last shard still on fold 18; watchers of
  E41 armed. Not run yet. No label, no look, no acquisition, no GPU, no git commit.

### E43 — ADDENDUM TO E38: a test escaped its sandbox and wrote into the real runs root (found by the re-review, removed by the lead); second re-review's findings fixed; brief revision 3 (logged 2026-11-14T08:39:35Z)

- **Disclosure (owed since E38).** In the 08:06:59–08:07:01Z run of the revision-2 test suite,
  `test_claim_is_tied_to_pid_host_and_freeze` called `monkeypatch.undo()`, which reverted the sandbox fixture's
  `paths.RUNS_ROOT` (and the other four roots) as well as the pid override it was meant to revert; the next line's
  staging helper then created **`sentinel_runs/microbe/test_looks/M3E_test/predictions/preds.parquet`** in the real
  runs root — 4 bytes, mode 664, mtime 2026-11-14 03:07:00 EST, sha256
  a426dfbaa8dd42e211238cb4d58a9ae95fb1644520949eba53f56fa399adc6ac = sha256(b"pred"), the suite's stub — before
  the guarded call refused. E38 recorded the intermediate failures and the helper fix and **did not report that a
  test had written outside tmp_path; M3 did not know.** The second independent re-review found it (finding B4) at
  the exact path a real look's predictions occupy; the guard of that revision would have accepted it (`claim`
  checked only the four state files; `seal_predictions` sealed everything present — the reviewer's probe sealed two
  files including the stray). **The lead verified the hash immediately before acting and removed the whole
  `test_looks` tree: registry row `7ff269f78b5a`** (verified by M3 on the parsed id: M3-microbe /
  microbe/prereg_snapshot / written_by lead / metric `stray_artefact_removed`, 08:30:37Z). Registry impact: none —
  0 rows of experiment `M3E/test` or `microbe_ea_test`, 0 rows with a split starting `M3E/` or `ea_england`,
  re-verified by M3 on parsed fields at 08:24Z. The real path does not exist after the 08:37Z run.
- **Cause, in one line:** a test helper that writes to the (patched) runs root *before* the guarded call, run at a
  moment when a blunt `monkeypatch.undo()` had restored the real roots. Invisible to the author; visible only to
  someone listing the real tree — the artefact, not the report of it.
- **Fixes required by the lead and made:** `claim` refuses any non-empty look directory (`_entries` lists every path
  under it; stray prediction, state files, a note, a nested file and an empty `predictions/` folder are each refused
  with no `TEST_LOOK.json` and no registry row — `test_claim_refuses_a_non_empty_look_directory`). Test-suite
  controls: `monkeypatch.undo()` removed everywhere (nested overrides use `pytest.MonkeyPatch.context()`); an autouse
  fixture captures the real runs root at import and asserts before and after every test that
  `<real runs root>/microbe/test_looks` does not exist; the staging helper refuses to write unless `paths.RUNS_ROOT`
  is patched.
- **Second re-review verdict (lead, 2026-11-14, recorded as given): fix_then_rereview.** B1, B2, B3 genuinely fixed
  (each original failure reproduced and refused: third experiment name; upper-case sha256, md5 and ids_sha256;
  sealing from another host and another pid); four rulings implemented; 6 of 7 mutant closures hold; 69 of 87
  mutants killed; NEON guard byte-identical to its HEAD blob. Four new rulings, all made: (1) a freeze dict with
  `_sha256: None` silently disabled the freeze tie → `_freeze_sha` requires a 64-hex digest in `claim`, `seal`
  and `label_file`; (2) `verify_label_pin` was public and returned the path in any state → private
  `_verify_label_pin`, `label_file` the only public way to the path; (3) `PRE_LOOK_METRICS` appeared in no governing
  document → named in deviations file 02 §5.3 (`ids_frozen`, `power_bounded`, `label_pinned`, `counts_only`), and
  `test_rows()` now drops rows a later recognised row `supersedes` so a stray row is retracted by a lead row with
  metric `retracted` (added to `PRE_LOOK_METRICS`); (4) a registry failure between `PREDICTIONS_SAVED.json` and the
  sealed row left a dead look → order is now `SHA256SUMS` → row → marker, and a retry verifies `SHA256SUMS` against
  the files and completes only the missing steps, writing no second row. The three guarantees the brief overstated
  (freeze directory, every `FREEZE_KEYS` entry, marker digest) each have a test; mutant N21 (O_EXCL on the claim) is
  isolated by bypassing the state and directory checks and asserting the other claimant's record is unchanged. The
  workstream blind spot (rows under another `workstream`) is in the brief's not-demonstrated section.
- **Tests: 26 passed, rc 0, 08:37:22–08:37:24Z at 4 threads; NEON guard 7 passed, 08:37:24–08:37:26Z.** Real
  `test_looks` path absent after the run.
- **Hashes at this entry:** `sentinel/models/microbe/testlook_ea.py` `717ee477c906d2da80baf6ff02d8a6b1fb2374cbf66213d96e1dbd3b3a949233` (482 lines);
  `tests/test_microbe_ea_testlook.py` `8153f57dd5b7e6ffaaf1134c324b443c0390352b9edd2f9c6be8d80025dd68f1` (681 lines);
  `docs/preregistration/microbe_arch_v2_deviations_02.md` **`0e0b22bd44dd2760574fcbab2686049cd985f5cf1545d90ba9aa70ac4cff311f`** (322 lines, mtime
  2026-11-14 03:37:01.200913508 -0500; §5.3 gained the pre-look metric names and the retraction rule — a change to a file the lead holds a hash
  for, disclosed in the same report; previous hash dc25373c…c02f8);
  review brief revision 3 `docs/preregistration/reviews/arch_v2_20261110/M3E_guard_review_brief.md`
  `0c429b6f18ba91dcc309606bc31247a0f2fc4851cd524b144ca644b6eb3c1b2b`; `sentinel/models/microbe/testlook.py` unchanged `a8def2a45a314b1095d6fda44cce2df9f945ca90c1b40e6d1c172f840205c5c8`.
- Not written, by instruction: the driver, the I-08 script. No label, no look, no acquisition, no GPU, no git commit.
  The GEO power authorisation (E42) is unaffected; lane f at 2026-11-14T08:39:35Z: `rf_clr_tuned_G` last shard still on fold 18
  (469 min at 08:36Z against the 9 h bound).

### E44 — the §5.3 edit of E43 had changed a STAMPED file and closed the EA release; reverted byte-for-byte; the content moved to deviations file 03 (logged 2026-11-14T08:43:22Z)

- **What happened.** Deviations file 02 was stamped by the lead at **2026-11-14T07:43:35Z, row `3df99e7999f8`**
  (pin dc25373c…c02f8; "RELEASES THE EA KEY ONLY … H3 is an EVALUATION-ONLY TRANSFER TEST"). M3's last
  `release_status("EA")` check was at 07:31Z, before the stamp; M3 did not re-check before editing §5.3 at
  08:37:01Z (E43) to satisfy the re-review ruling that the pre-look metric names appear in a governing document.
  The edit changed the stamped file's hash to 0e0b22bd…f311f, so `stamp.release_status("EA")` read
  `released: False, row_id: None` — **the guard closed the release, as designed; the first time tonight a guard
  caught a lead-stamped artefact being modified.** The file's own Status section says a stamped file is never
  edited and a correction is file 03. The lead found it from E43's same-message disclosure of the new hash and
  ruled: revert exactly the added paragraph, verify dc25373c… at 314 lines, confirm the release reopens on
  `3df99e7999f8`, put the content in file 03. The lead recorded its share: the ruling named no artefact to change.
- **Revert, 08:41:32 EST** — the §5.3 paragraph "Registry rows of this step and of §5.4 …" removed and nothing else:
  `docs/preregistration/microbe_arch_v2_deviations_02.md` sha256 **`dc25373c1f51424fc7f108203799819a4b76e3531fc5ed8f22a4c9efa78c02f8`**, 314 lines —
  byte-identical to the pin. `release_status("EA")` at 08:41:39Z: **released = True, row_id = 3df99e7999f8**, no
  new row, no re-stamp. Observation for the lead: the stamped file is mode **664**, not 0444 (the stamp procedure
  sets both files read-only); that is why the edit could land. M3 does not change the mode.
- **File 03 written:** `docs/preregistration/microbe_arch_v2_deviations_03.md`, sha256
  **`8bb00f7c6593301e13dd8f0d50a0f041c05e6896ee6a3401783cb38c60eaa4d1`** (77 lines), Status proposed, `**Releases:** (none)` — it releases no
  guard key (verified: every key's `release_status` unchanged, file 03 absent from every `declared_in`). Content
  exactly as drafted for §5.3: pre-look rows carry workstream `M3-microbe`, experiment `microbe_ea_test`, split
  `ea_england/…`, and only the metrics `ids_frozen`, `power_bounded`, `label_pinned`, `counts_only`; the guard
  treats these plus `retracted` as pre-look rows; a row written in error is retracted by a lead-written
  `retracted` row that supersedes it; superseding rows are judged by their own metric; the blind spots (other
  workstream, unlisted experiment, scoring result under a setup name) stated as not guaranteed; correspondence
  with the `testlook_ea.py` constants and tests. Awaiting the lead's stamp.
- **Durable rule adopted by M3 (added to the 08:00 rule):** before editing any file under `docs/preregistration`,
  run `release_status`/`_stamped_shas` for that path and refuse to edit a file whose current hash is pinned by any
  lead-written row; a stamped file gets the next-numbered file, never an edit.
- The guard code, tests and brief of E43 are unchanged (717ee477…, 8153f57d…, 0c429b6f…). GEO power authorisation
  (E42) unaffected. No label, no look, no acquisition, no GPU, no git commit.

### E45 — `xgb_clr_tuned` family G: the 2026-11-14 stop recorded; round-3 lead ruling; fold 18 relaunched under a re-derived bound, chained to the merge and the GEO power file (logged 2026-12-07T21:06Z)

- **The stop, owed since 2026-11-14 (recorded from the lane-f status files; no entry existed).** Per-job watchdog
  3711540 at 2026-11-14T11:37:29Z: "shards xgb_clr_tuned_G exceeded its bound of 2.9 h (elapsed 174 min since
  2026-11-14T08:42:43Z)"; TERM to pid 4075296 (folds 0 6 12 18), which ended rc 143 while on fold 18 (domain
  D19); the five sibling shards ended rc 0; "no merge xgb_clr_tuned_G: a shard failed"; "lane f done
  2026-11-14T11:37:30Z". 18 of 19 fold files written (folds 0–17), no file of fold 18, no registry row (the shard
  code writes no metric). The 2.9 h bound assumed ~28 min per fold; the measured folds took 46–52 min.
- **Lead ruling 2026-12-07** (`docs/plans/round3/LEAD_RULINGS_ROUND3_20261207.md` §B, M3, NOW): "complete fold 18
  under a re-derived time bound on CPU, then report."
- **Bound, derived before any output of the unit exists (lead rule of E39).** Fold 18 alone is a new unit; the
  killed attempt left no file and no metric. Basis, outside the unit: the 18 finished folds of the same shard set,
  46.4–51.5 min wall and 0.773–0.857 CPU-h each at one thread (`fold00.json`–`fold17.json`). Bound = 1.5 × 51.5 min
  = 77.3 → **78 min** (`timeout`, TERM then KILL after 60 s); lead rule A8 caps any job at 2 h. Merge: bound
  15 min (earlier merges 20–35 s). GEO power file: bound 15 min, expected ≤ 5 min (E41; row `ea81ee3cefbb`).
- **Launched 2026-12-07T21:04:28Z**, detached (`setsid nohup`), load 1.12, 142 GB free:
  `scripts/train/microbe_round3_fold18.py` (sha256 `8f1b8e7e289574886b9a9ba29c92064273f52a3387cbca61764203577c5ac5eb`), one
  `TrainingRun`, wrapper pid 504549, shard pid 504551 (one thread). Preflight passed: the three shard-hashed files
  equal the set's `fold00.json` record (niche.py 32d01a52…, archv2.py a92bbf55…, runner 94ac5fa2…); folds 0–17
  present and no fold-18 file; `microbe_geo_power.json` absent; `scripts/eval/microbe_geo_power.py` = `2eeabb69…`
  (the hash authorised by `ea81ee3cefbb`). Chain: fold 18 → (rc 0) one merge-and-score → (rc 0) the GEO power file,
  once. Status `sentinel_runs/microbe/round3/fold18_chain.status`; logs `fold18_chain_{shard,merge,power}.log`.
- No new arm, no protected row, no label of any reserved block, no GPU, no git commit.

### E46 — fold 18 finished inside its bound; `xgb_clr_tuned` family G merged and scored once; the GEO power file written once (logged 2026-12-07T21:58Z)

- **Fold 18 (D19):** rc 0, 46.7 min wall, 0.775 CPU-h, inside the 78-min bound of E45 (status
  `sentinel_runs/microbe/round3/fold18_chain.status`, 21:04:28Z → 21:51:10Z).
- **Merge-and-score, once, rc 0 (21:51:10Z → 21:51:37Z):** 19 shard folds, one code state, 15.21 CPU-h in total.
  `xgb_clr_tuned` family G, development LODO, seeds 0–2. Mean R² 0.3491 (from `fold18_chain_merge.log`): ph 0.531,
  log_cl 0.210, log_so4 0.202, log_ca 0.358, log_dic 0.747, do_sat 0.193, log_nh4 0.335, log_uv254 0.217. r2 rows
  `6f7386e43632`, `b0cf60448878`, `9262cb030437`, `230cc2c89bdd`, `001d97c6e614`, `9b43c3945acd`, `4fcf7cf655d4`,
  `bc4a6e3b37dd` (with their `mse_skill_vs_context_rf` and the other metric rows of the same minute). The family-G
  parity list of amendment §6 is now complete.
- **GEO power file, once, rc 0 (21:51:37Z → 21:52:25Z; 0.8 min against the 15-min bound):**
  `docs/preregistration/microbe_geo_power.json`, sha256 `b5d321c1513ecf9d0bdb140d0a300badc87e790d7382454cc25b5ebf5d75caf6`; script
  `2eeabb69…` as authorised by `ea81ee3cefbb`. 24 rows of experiment `microbe_arch_v2_geo_power`, `6421086c106d` …
  `dce4d492dbad`. Development MDD (α = 0.05/8, largest SE over pairs): ph 0.525, log_cl 0.450, log_so4 0.353,
  log_ca 0.423, log_dic 0.317, do_sat 0.441, log_nh4 0.186, log_uv254 0.337. Holdout-scaled (×2.383, ruling D2):
  0.44 (log_nh4) to 1.25 (ph). **All 8 GEO targets are "underpowered" (holdout-scaled MDD > 0.30)**; they stay in the
  family, and the Holm denominator stays 8.
- **G10:** not chosen and not run (OQ12; lead ruling 2026-12-07: no new arm joins the NEON look).
- No new arm, no protected row, no label of any reserved block, no GPU, no git commit.

### E47 — round-3 stamp received; the stamp guard does not cover the round-3 files; SILVA 138.2 downloaded under ruling M4 (logged 2026-12-07T22:35Z)

- **Stamp (lead, recorded as given):** row `4df0147dcb8a` (`microbe/prereg_snapshot`, written_by lead,
  2026-12-07T22:28:48Z). It maps `microbe_round3_amendment.md` (`069b5cd8…`), `microbe_round3_route.md` (`dba9e0dc…`)
  and `docs/novelty_checks/microbe_round3_20261207.md` (`4c26d7bd…`). The rulings are
  `docs/preregistration/microbe_round3_lead_rulings.md` (M1–M8; read-only; they win where they differ).
- **Also from the lead:**
  - deviations 03 stamp row `1add9b88f0af` (missing since 2026-11-14);
  - D1 provenance row `20c413894154`, written with `scripts/adhoc/microbe_d1_gate_recompute.py` (`061108fd…`),
    which reproduces the gate;
  - the five pinned M3 files are now 0444.
- **Check requested by the lead: does `stamp.require_stamp` accept the round-3 row? No, by construction.** It checks
  only the fixed path `AMENDMENT` = `microbe_arch_v2_amendment.md`. It returns stamped = True, through the arch-v2
  rows, whatever the state of the round-3 files, so it is **not** a valid guard for R3-A.
- **The generic lookup `stamp._stamped_shas()` does see the round-3 row** at the current hashes of all three files
  (`4df0147dcb8a`), and deviations 03 at `1add9b88f0af`.
- **What R3-A will use instead.** Every R3-A entry point will check its own path and current sha256 against
  lead-written `microbe/prereg_snapshot` rows: the rule of amendment §3.3. The check goes in
  `sentinel/models/microbe_r3/guard.py`, with a unit test (refuses when unstamped, and when the file has changed).
  `stamp.py` is not edited: it lies inside the NEON guard's frozen globs.
- **SILVA 138.2 SSU Ref NR99 (ruling M4).**
  - `df` before: 135 GB free.
  - Downloaded 2026-12-07T22:31Z into the new, empty directory
    `sentinel_data/raw/silva_138_2/SILVA_138.2_SSURef_NR99_tax_silva.fasta.gz`.
  - 201,107,829 bytes, equal to the HTTP HEAD size recorded in `docs/licenses.md`.
  - md5 `c3b7638cab8bf2fe1e5cad01ce406a53`, **equal to SILVA's published `.md5`**; `gzip -t` OK.
  - sha256 `c779f51f1c605377f23d240005cbdd96068a77fdf85117f15d9f598b138a2072`.
  - `df` after: 135 GB free.
  - M3 new data this round: about 0.20 GB, against the 5 GB cap.
- No England label, no new-arm number, no GPU, no git commit.

### E48 — round-3 code records: option-2 pre-fit launched; the England stream's disk floor corrected; code-pin rows (logged 2026-12-08T05:00Z)

- **Deviations file 01 (option 2) stamped by the lead.** All per-domain final models of the NEON look are fitted
  before the claim.
- **Pre-review code-pin rows (P3-1),** experiment `microbe_round3/code_pin`, `extra.pre_review` = true:
  - `a238f976db0c`: no fit ran under it;
  - `22a0c568f5a6`: the option-2 pre-fit with gzip states;
  - **`6993857a4f0f`**: adds `scripts/data/download_ea_biofilm.py` after the floor fix below.
- **Pre-fit lanes launched 2026-12-08T04:04Z.** `sentinel_runs/microbe/round3/prefit_lane.sh`, three parts
  (P:timeout, P:reserve, G:timeout), forests deferred. The forests start automatically per part
  (`prefit_forest_after.sh` → `prefit_lane_rf.sh`, which checks `df` before each job and stops below 65 + 6 GB), under
  the lead's ruling of 2026-12-07: M3 cap 20 GB until the NEON look is scored.
- **Measured state sizes,** one fold, seed 0, 8 targets: `rf_clr` 89.3 MB raw / 30.7 MB gzip; `xgb_clr` 7.4 / 1.7 MB;
  `ridge_v4clr` 0.1 MB.
- **`scripts/data/download_ea_biofilm.py`: the disk floor is corrected before any England read stream** (lead
  instruction of 2026-12-07; I-11).
  - Before: the check stopped at `free < 50` GB, once every 50 runs. The project floor is 60 GB, the M3 stop is now
    65 GB, and I-11 asks for the check before every run.
  - After: `FLOOR_GB = 65`, checked before every run and in the 50-run report.
  - sha256 **old `4c4e31351aafbdc1a3e53491e5acf66eae0db90bbbb645fba181f1f20baf03fc` → new
    `21f4218a24aedb53342effe97c1f237bf408759f9d159e03abfc39b3954e3317`**. The old hash is pinned "at writing" in
    round-3 amendment §1; re-pin it.
  - No run of the script has happened since 2026-11-10 (5 parts of the smoke test only).
- No England label, no look, no GPU, no git commit.

### E49 — NEON-path review PASS WITH FIXES: fixes R1–R8 written; host CPU rules applied to the pre-fit (logged 2026-12-08T05:10Z)

- **Review.** `docs/preregistration/reviews/microbe_neon_look_path_review_20261207.md`, PASS WITH FIXES. Lead rulings
  of 2026-12-08: every fix before any FREEZE; the new checks go in a new module; the fit code of `prefit.py` stays
  untouched (sha256 `7f04e426745cfc4f…`, unchanged), so no state is re-fitted.
- **Fixes, as written:**
  - **New module `sentinel/models/microbe/prefit_look.py`** (`b148feb731a0c975…`). It implements:
    - R1, coverage by key, seed set and definition, derived from the FREEZE;
    - R2, the FREEZE's code-pin row and every unit's code-pin row must carry the current sha256 of the 9 fit and
      transform modules; the data pins must equal the FREEZE's `microbe_wq` pin and the current GEO development
      tables;
    - R3, a load-and-predict rehearsal on each unit's own-domain development rows, checked against the development
      OOF (tolerance 1e-5, `timeout` route) and against the closed rehearsal (1e-9), with library versions;
    - R4, training ids recomputed by domain, route and track, against `train_ids_sha256` and `n_train` (the
      sorted-set hash is recorded beside it);
    - R5, part-wise manifest loading;
    - R6, the closed-record check;
    - `check_before_claim` runs all of these.
  - **New script `scripts/eval/microbe_prefit_close.py`** (`ebd72cd2fec578cd…`), R6. It refuses after the FREEZE,
    takes every part lock, runs R1–R4 and the rehearsal, writes `prefit_rehearsal.parquet`, sets the states and
    manifests to 0444, writes `PREFIT_CLOSED.json` once (0444) and logs one row (`microbe_round3/prefit_closed`).
  - **`scripts/eval/microbe_final.py`** (`914265b5d1b38f24…`):
    - `check_before_claim` replaces `verify_pinned` before the claim;
    - the P path loads only the P manifests (R5);
    - SIGTERM and SIGHUP raise `SystemExit` before the claim (R8);
    - runbook: never run the look under `timeout`.
  - **`sentinel/models/microbe/geo_look.py`** (`d763f4d521398bf1…`): the G manifest is loaded only inside GEO's
    `predict` (R5).
  - **`scripts/eval/microbe_prefit.py`** (`b8fa675efc4c83be…`):
    - refuses once the FREEZE, the closed record or a read-only manifest exists (R6);
    - one flock per part (R6). It is used instead of an O_EXCL file because the kernel releases it when a job is
      stopped by the outer `timeout`, so no stale lock is left;
    - route-aware training ids (F5; identical on the ruled track `lodo`);
    - no unit is started that the longest recorded fit of its model cannot finish within the budget (F13);
    - `fit_seconds` and library versions are recorded per new unit.
  - **`scripts/eval/microbe_freeze_candidate_v2.py`** (`135a728d16738671…`), R7 and R1:
    - `GOVERNING` gains the round-3 amendment, its lead rulings, the route file and round-3 deviations 01;
    - `stamp_rows` now read: deviations 03 `1add9b88f0af`; round-3 amendment `4df0147dcb8a`; round-3 deviations 01
      `ba92ca8e27d6`;
    - the resolved "2-h" pending item is dropped;
    - the artifacts gain the pre-fit driver, the code-pin script, the closing script, `prefit_look.py` and
      `prefit_plan.json`;
    - the `prefit` block is emitted only when the R1 coverage test passes and the closed record exists, and it names
      the latest code-pin row and pins the closed record.
  - **Tests.**
    - `tests/test_microbe_prefit_look.py` (`e429a8f07c6337de…`): 9 passed (coverage, G only with `model_geo`, pins,
      route-aware training rows, the order-hash convention, the rehearsal against the OOF and against drift, part
      loading, the closed record, and the signal → `SystemExit` path).
    - `test_microbe_prefit.py` + `test_microbe_geo_look.py`: 31 passed after the edits.
- **Code-pin rows (P3-1, `extra.pre_review` = true).**
  - `2dead607fb00`: adds `prefit_look.py` and `microbe_prefit_close.py`.
  - `9366f8852a47`: the thread cap below.
  - No fit-module hash differs between `22a0c568f5a6`, `6993857a4f0f`, `2dead607fb00` and `9366f8852a47`.
- **Host CPU rules of 2026-12-08** (nice 10; 4 threads per python process; M3 at most 2 CPU jobs; pytest at nice 15,
  one targeted run at a time).
  - **G lane.** The G lane was stopped at 04:50Z and its job ended at 04:56Z; 4 G states are kept.
  - **P lanes.** The P jobs were stopped at 04:56Z, between units; no orphan state file and no temporary file.
  - **Thread cap.** Every M3 script now forces 4 threads; `N_JOBS` = 4 in the pre-fit and look drivers. `n_jobs`
    does not change a fitted state: the review found the states (n_jobs 6) equal the development OOF (n_jobs 8) bit
    for bit, apart from the float32 ridge difference.
  - **Queue.** `sentinel_runs/microbe/round3/prefit_queue.sh` began at 04:57:38Z. It runs `prefit_chain.sh` for
    P:timeout and P:reserve (non-forest, then forests with the 65-GB `df` guard), under `nice -n 10` and 4 threads.
    G:timeout takes the first freed slot. The old watcher is stopped.
- **Pace (measured, 6 threads, loaded host).** xgb_v4clr about 95 s per unit, xgb_clr about 130 s, xgb_clr_tuned about
  650 s, G xgb_v4mr about 700 s.
  - At 4 threads and 2 slots, the non-forest plus forest pre-fit needs roughly 4 days of wall time: the two P parts
    in parallel take about 2 days, then G about 2 days.
- No England label, no look, no GPU, no git commit.

### E50 — the England driver is reviewable; F16 costed; H3 comparator fits planned (logged 2026-12-08T05:25Z)

- **England driver (round-3 amendment §4; dev02 §4–§5; dev03 §2.4)**, package `sentinel/models/microbe_ea/` (outside
  the NEON hash):
  - modules: `design`, `models` (England forms, absent-label tolerant), `plan` (lists and units from the NEON
    FREEZE), `store`, `look` (pinned path), `warren` (recipe and published values), `rdp` (SILVA classifier),
    `scoring`, `labels` and `power` (dev02 §0 ICC bound and MDE);
  - scripts:
    - `microbe_ea_prefit.py` (stages inputs → core → search → warren);
    - `microbe_ea_rdp.py`;
    - `microbe_ea_ids.py` (the ids freeze, label-free; it refuses before the G-A1/G-A2 rows exist, ruling M7);
    - `microbe_ea_final.py` (the look; every check before the claim; it runs only under `python -I`);
    - `microbe_ea_code_pin.py` (`microbe_round3/code_pin_ea`; not yet registered: no England fit can run before the
      NEON FREEZE).
  - Tests: every `tests/test_microbe_ea_*.py` file passed (89, at nice 15). The driver file was then re-run after the
    pre-claim ids/design check: 5 passed.
- **F16 (cost of pre-fit paths for the 16 NEON strongest simple baselines).**
  - 3 are in the plan already (`ridge_v4clr`, `xgb_clr_tuned`, `rf_clr_tuned`).
  - 7 have a `prefit` path, but are not planned (`xgb_v4clr_3000`, `xgb_clr_context` ×2, `xgb_v4clr_context` ×2,
    `ridge_clr` ×2).
  - 6 need new paths: `wa_pls` ×3, `tabpfn_v4clr`, `tabpfn_clr`, `xgb_v4clr_mo`.
  - Per-target units are exact for the per-target learners, so a baseline can be fitted on its own target only.
  - Measured or derived costs:
    - non-TabPFN, non-multi-output: about 2 CPU-h;
    - `xgb_v4clr_mo` (joint over 8 targets): about 6 min per fit × 114 ≈ 11–15 CPU-h;
    - TabPFN: storage only before the claim, but about 40–50 GPU-min **inside** the NEON claim (114 fit+predicts per
      model at about 13 s, from the development run of 99 min). That pushes the claim toward the 2-h limit.
  - Code: one new module, plan and driver scoring, GPU locking in the NEON driver, and bit-for-bit tests: about one
    session plus a review.
  - Decision for the lead.
- **H3 England comparator fits.** Every H3 comparator has a full-NEON fit in the plan:
  - the strongest simple baseline per head is included (`tabpfn_clr`, `ridge_v4clr`, `tabpfn_v4clr`,
    `xgb_v4clr_3000`, `xgb_clr_context` in DOY form, `wa_pls`, `xgb_clr_tuned`, `rf_clr_tuned`);
  - core: 38 P + 21 G units;
  - Warren: 24 units and at most 32 searches;
  - RDP classification for NEON and England.
  - Estimate: about 20 CPU-job-h, about 10 h wall time in 2 slots, after the NEON FREEZE (dev02 §4.3).
- Code pin `1183358e26c6`: the candidate writer's coverage probe now carries the GEO pass_refs.
- No England label, no look, no GPU, no git commit.

### E51 — F16 option 2 (lead ruling 2026-12-08): deviations 02 for stamping; the 13-baseline pre-fit written and queued (logged 2026-12-08T05:20Z)

- **`docs/preregistration/microbe_round3_deviations_02.md`, proposed** (sha256
  `092df867655d036907abc1da6f28d91a4554c24da21f498aa31210c79936aa1c`). It contains:
  - the 16-baseline table and the option table;
  - the decision: 13 baselines pre-fitted and scored; `log_tn`, `log_doc` and `log_no3` descriptive on the NEON
    look;
  - why it lowers no bar: a pre-look decision that withholds labels and replaces no comparator.

  It needs the lead's stamp before the FREEZE. The extra units are fitted only after the stamp: the driver refuses
  without a lead `microbe/prereg_snapshot` row for this sha256.
- **Code** (NEON path; needs re-review before the FREEZE):
  - `sentinel/models/microbe/prefit_extra.py` (new):
    - a WA-PLS state equal to `wa.fit_predict`;
    - units on their own targets (exact; tested against all-target fits);
    - the unit plan from the FREEZE lists;
    - the pinned loader and predictions;
    - `ssb_compare` (paired, site and domain units, Holm across the family's hypotheses).
  - `scripts/eval/microbe_prefit_extra.py` (new): the fixed plan `prefit_plan_extra.json` and per-part manifests
    `prefit_manifest_extra_*`, under the same refusals and lock as the main driver.
  - `prefit_look.py`: R1 to R6 now cover the extra manifests (`extra|part`).
  - `microbe_final.py` and `geo_look.py`:
    - each target's strongest simple baseline is predicted from its pinned states;
    - the candidate is scored against it; `label_eligible` = the family's pass and a Holm pass over the baseline;
    - a summary row `hm3_label_eligible`.
  - The candidate writer and the closing script carry the extra manifests, the descriptive targets and the deviations
    02 stamp row; the writer lists the stamp as pending until it exists.
  - Tests: `test_microbe_prefit_extra.py` + `test_microbe_prefit_look.py` 17 passed; `test_microbe_prefit.py` +
    `test_microbe_geo_look.py` 31 passed.
  - Gap for the reviewer: there is no end-to-end synthetic test of the NEON `score()` with the baseline columns;
    `ssb_compare` is unit-tested.
- **Plan.** 532 states: P, both routes — `xgb_v4clr_3000`, `wa_pls`, `xgb_clr_context` and `xgb_v4clr_context`; G —
  `ridge_clr`, `wa_pls`, `xgb_clr_context` and `xgb_v4clr_context`.
- **Code pin `9547185a02b6`** (adds `prefit_extra.py`, `microbe_prefit_extra.py` and deviations 02).
- **Queue.** `prefit_queue2.sh` (from 05:14Z) replaces the queue process; the two P chains keep running. When the
  first P chain ends, its slot runs `prefit_extra_run.sh` (the three extra parts), then the G chain. M3 stays at 2 CPU
  jobs.
- No England label, no look, no GPU, no git commit.

### E52 — NEON ruling B4 in both scorers; end-to-end baseline test; R3-A begun (logged 2026-12-08, UTC)

- **Deviations 02 stamped by the lead** (row `e38bb0cf8347`); the 13-baseline pre-fit may run.
- **B4 (lead ruling of 2026-12-08; NEON review addendum, line 393).**
  - Sealed before the seal: the P family's per-seed predictions (`{route}__{model}__seed{s}.parquet`, ensembles
    included) and the per-seed strongest-baseline frames (`{route}__ssb__seed{s}.parquet`), with `seeds.json`. GEO
    records its seeds in `geo_test_ids.json`.
  - Applied in both scorers through the new module `sentinel/models/microbe/seed_rule.py`:
    - every candidate seed is compared with every seed of every comparator (the references and the strongest simple
      baseline);
    - the test is the same paired one at the site and domain units, with Holm across the family's hypotheses per
      (comparator, seed pair, unit);
    - every pair must reject at both units with a positive difference.

    `label_eligible` = the family's pass AND the baseline pass AND B4. The rows carry `b4_seeds`.
  - `prefit_extra.predict_baselines` now returns per-seed frames. GEO prediction goes through
    `seed_rule.predict_pinned_seeds`, which covers ensembles too (F8).
- **End-to-end synthetic test** `tests/test_microbe_ssb_scoring.py`. It runs `microbe_final.score` on a sealed
  sandbox look, and through it `geo_look.score`. Cases:
  - beats its references but loses to its strongest baseline → not eligible;
  - a descriptive target → not eligible;
  - one losing seed (B4) → not eligible;
  - passes everything → eligible.

  Mutation cases show each assertion fails when the descriptive list, the baseline comparison or the seed rule is
  removed.
- **R3-A begun** (`sentinel/models/microbe_r3/`):
  - `hamming.py`: packed-bit ungapped Hamming, pigeonhole radius index, greedy abundance-ordered clusters,
    nearest-neighbour reassignment with ties to the more abundant, and the G-A2 far share;
  - `embed.py`: 5-mer PCA-64 of the 150-bp view, fitted on NEON dev plus EMP freshwater with the sha-checked
    exclusion, deterministic;
  - `gates.py` and `scripts/train/microbe_r3_gates.py`: G-A1/G-A2, label-free, logged once; the script requires the
    round-3 stamp;
  - tests `test_microbe_r3_hamming.py` and `test_microbe_r3_gates.py`.

  No R3-A development number runs before its review (ruling M6).
- **NEON code-pin row `7d6c562847bd`** (`extra.pre_review` = true). It adds `seed_rule.py` and covers the B4 and
  deviations-02 changes. The delta review snapshot:
  - `prefit_extra.py`, `microbe_prefit_extra.py`, `prefit_look.py`, `microbe_final.py`, `geo_look.py`;
  - the candidate writer, `microbe_prefit_close.py` and `seed_rule.py`.
- **The 13-baseline pre-fit is running in a third CPU slot** since 05:33Z (`prefit_extra_now.sh`). The lead allows it
  while the 5-min load is below 60; it stops above 80. Settings: nice 10, 4 threads.
- No England label, no look, no git commit.

### E53 — B4 mutation re-run passes; deviations 03 (DG-A nested cross-fit) proposed; R3-A modules and tests (logged 2026-12-08T05:45Z)

- **Mutation re-run** of `tests/test_microbe_ssb_scoring.py` (3 cases; nice 15): all pass.
  - The first harness neutralised only the seed-mean baseline comparison. `log_sc` stayed ineligible because ruling
    B4 also tests the baseline in every seed pair.
  - The harness now removes the baseline from both, and `log_sc` and `ph` become eligible, as intended.
  - The main test, with the code unchanged since code pin `7d6c562847bd`, passed in the run before.
- **`docs/preregistration/microbe_round3_deviations_03.md` proposed** (the lead approved the design on 2026-12-08). It
  sets:
  - DG-A residual targets from a domain-grouped 5-fold anchor cross-fit per (outer domain, draw), with XGB at seed 0;
    the outer domain never enters an inner fit;
  - the gate aggregations: (a) mean over the 9 (draw, seed) pairs, ≥ 0.02; (b) mean over seeds, ≥ −0.01;
  - cost: 18–21 CPU-h for DG-A against about 10 in §3.8, with the R3-A total against the 35-CPU-h kill rule stated.

  It needs the stamp before DG-A runs.
- **R3-A code** (`sentinel/models/microbe_r3/`; not yet reviewed; no number computed):
  - `hamming.py`: packed ungapped Hamming, pigeonhole index with numpy candidate arrays, greedy clusters, nearest
    neighbour, far share;
  - `embed.py`: 5-mer PCA-64 on NEON dev + EMP freshwater, sha-checked;
  - `gates.py` + `scripts/train/microbe_r3_gates.py`: G-A1/G-A2, logged once;
  - `residual.py`: g_θ, VD, s selection; the seq-off and VD-off flags;
  - `nn_tables.py`: England sequence reassignment, and token-level reassignment for mixed-primer NEON designs;
  - `seqbin.py`: SeqBin-XGB;
  - `dga.py`: the DG-A unit, the nested cross-fit and the gate statistics.
- **Tests:** `test_microbe_r3_{hamming,gates,residual,dga}.py`, 14 passed. Among them:
  - `test_the_outer_domain_never_enters_an_inner_fit`: a spy records every fit's training rows;
  - its companion, which shows a leaking call would be caught.
- **Still to write:** the prep script (clusters, PCA, φ, pinned), the DG-A driver (chunked; CPU time recorded), the
  England R3-A path (after the E3/E4 restructure), and the R3-A code-pin entry.

### E54 — DG-3: R3-A sized in six-thread job-hours before any R3-A compute (logged 2026-12-08T06:00Z)

- **Rulings DG-1 to DG-3** (`microbe_round3_deviations_03_lead_rulings.md`, row `ab77d61a2861`) are in force.
- **Accounting (DG-2):** new module `sentinel/models/microbe_r3/budget.py`.
  - Every R3-A job records user + sys (the process and its children), its threads, its wall time and
    `job_hours_dg2` = (user + sys) / 6 / 3600 in its `TrainingRun`.
  - The ledger sums them over the R3-A experiments, plus the classifier-genus and Warren experiments, which §3.8
    counts here.
  - `require_headroom` refuses a job once the total reaches 35, or once GPU hold time reaches 2 h.
  - `scripts/train/microbe_r3_gates.py` uses it. Tests: `tests/test_microbe_r3_budget.py`, 2 passed.
- **Sizing (no R3-A compute run).** Basis: logged development wall times at 6 threads.
  - Rates measured: `xgb_v4clr` 73 s per 8-target fit; `rf_clr` 7.9 s and `xgb_clr` 4.4 s per single-target fit.
  - Converted to user + sys at about 0.8–0.9 thread efficiency, then scaled to each workload.

| Item | Workload | Projection (range) |
|---|---|---|
| Embeddings and clusters | 5-mer profiles, a 1,024² covariance and eigh, about 10⁵ greedy ≤ 4-mismatch centroid queries | 0.1 (0.05–0.3) |
| Nearest-neighbour reassignment | about 10⁵ England OOV windows × about 3·10⁵ NEON windows, packed 8-word Hamming | 0.15 (0.05–0.5) |
| SeqBin and the -nn tables | k-means 256 on about 5·10⁵ φ, 6 small XGB states; the -nn tables only predict from the frozen England states | 0.1 (0.05–0.4) |
| DG-A | 551 `xgb_v4clr` fits (7.6); 551 ridge fits (0.5); 1,368 residual MLPs (1.9, range 0.8–4); bags and -nn (0.2) | 10.2 (8–14) |
| Classifier genus | SILVA parse and RDP training twice; about 3·10⁵ window classifications at about 3 ms | 0.1 (0.05–0.3) |
| Warren recipe, fixed part | published TON and nitrate-N values; descriptive heads at the TON values: 4 models × 3 seeds × 2 families | 0.2 (0.1–0.5) |
| Warren recipe, per confirmatory added head | 2 genus versions × (RF search, 5,000 fits, 7.6 + XGB search, 5,000 fits, 2.8), on the authors' spaces | 20.8 per head (10–31) |

- **R3-A projected total ≈ 10.9 + 20.8 · c**, where c is the number of confirmatory added heads. c is fixed only at
  the ids freeze, by the label-free ICC bound:
  - c = 0: about 11 (9–16);
  - c = 1: about 32 (19–47);
  - c ≥ 2: about 53 or more.

  **This exceeds 35 for c ≥ 2, and possibly for c = 1, so no R3-A compute starts until the lead rules (DG-3).** The
  Warren search also serves H3 as its published-method comparator, whatever happens to R3-A.
- No R3-A number, no England label, no git commit.

### E55 — budget ruling MB-1 to MB-3 applied; R3-A prep and DG-A driver written; R3-A code pin (logged 2026-12-08T06:15Z)

- **Budget ruling** `microbe_round3_budget_lead_ruling_20261208.md` (row `ca148356aa77`).
  - `budget.py` now keeps two lines.
  - **R3-A line:** prefix `microbe_round3:r3a`. The automatic kill at 35 six-thread job-hours or 2 GPU-h applies to
    this line only.
  - **Comparator line:** the classifier genus and the Warren recipe. It never kills. `comparator_check(c)` compares it
    with 0.3 + 20.8·c and flags a report when it passes twice that.
  - Tests: `tests/test_microbe_r3_budget.py`, 3 passed.
- **New scripts:**
  - `scripts/train/microbe_r3_prep.py` (`3f29b164…`). It writes once the NEON-dev 150-bp windows with mass and
    greedy ≤ 4-mismatch clusters, the PCA-64 (NEON dev + EMP freshwater, sha-checked) and φ, with sha256 in
    `prep_record.json`.
  - `scripts/train/microbe_r3_dga.py` (`9ed3480e…`), the DG-A driver:
    - part a, 57 units (g × draws); part b, 19 units, with the outer anchors from the pinned NEON pre-fit;
    - outputs written once with sha256; resumable;
    - `--score` logs `microbe_round3/r3a_dga` under the deviations-03 §3 statistics;
    - it refuses without a PASS review of the R3-A code (`--review`), the deviations-03 stamp, a matching code pin
      and R3-A headroom.
  - `scripts/train/microbe_r3_code_pin.py` (`3b14af65…`).
  - Every R3-A job records user + sys, threads and wall (DG-2).
- **R3-A code-pin row `742af654ad9f`** (`microbe_round3/code_pin_r3a`, `extra.pre_review` = true). It covers:
  - the 10 `microbe_r3` modules, `budget.py` included, and the 4 R3-A scripts;
  - the NEON and England modules they call;
  - the governing texts;
  - the data pins of `microbe_wq` and `emp_freshwater`.
- **Tests:** all R3-A tests, 29 passed.
- **Not run:** the prep, DG-A and the gates. DG-A waits for the independent review of the R3-A code.
- No R3-A number, no England label, no git commit.

### E56 — R3-A prep run under code pin 742af654ad9f (lead instruction of 2026-12-08; label-free) (logged 2026-12-08T05:56Z)

- **Run:** `scripts/train/microbe_r3_prep.py` at nice 10 with 4 threads, rc 0, at 2026-12-08T05:53:51Z.
  - To keep M3 at 3 CPU jobs, the third-slot baseline pre-fit was paused between units for its duration (no orphan
    state; 39 units kept) and restarted at 05:54Z.
- **Record** `sentinel_runs/microbe/r3a/prep/prep_record.json`:
  - 72,582 NEON-development 150-bp windows (1,215 events);
  - 66,681 greedy ≤ 4-mismatch clusters;
  - 67,133 EMP-freshwater windows;
  - the PCA-64 fitted on 129,981 distinct windows.
- **sha256:**
  - `windows150.parquet` `39052464acd4668618b0d0bc48217adedd856c78eaf00f31cbe1df64b2dd25bd`;
  - `phi_neon.npy` `da25d32be40bf0dd5213b042948cde50d0910563e1eb3865fd862423a4682086`;
  - `pca.npz` `9ae6fbb9231444383852358a2145bace7074b3432830b1e7b41ce5e206b2f5af`.
- **Budget (DG-2, R3-A line):** user + sys 69.1 s, 4 threads, wall 56.2 s, 0.0032 six-thread job-hours.
- **Not run:** G-A1/G-A2 and DG-A; they wait for the R3-A review.
- **If the review changes the prep code,** the prep re-runs into a new versioned directory, and this output is
  superseded with the reason.

### E57 — England fixes, first batch: E1, E2, E3, E8, E11, E12, E13 (logged 2026-12-08T06:10Z; not yet pinned)

- **E1** (`microbe_ea/scoring.py`). The every-seed rule as stamped:
  - a cluster Δρ test per (candidate seed, comparator seed);
  - Holm per (comparator, seed pair) over the confirmatory heads, or over the (model × comparator) family for TON;
  - Δρ > 0 and CI > 0 in every pair.

  `seeds_all_above` (point estimates) is no longer used for the rule. The failing-before test
  `test_e1_a_seed_whose_ci_includes_zero_blocks_the_claim_even_above_by_point` is a case where every seed is above
  the comparator by point estimate, but one seed's CI includes 0.
- **E2** (`microbe_ea/plan.py`). Every GEO head gets all four genus-CLR models, so both learners and the stronger of
  tuned and untuned are always present. This is a tightening, to be declared in the EA freeze. Primary heads keep
  their frozen RF and XGB roles. Test: `test_e2_every_geo_head_gets_both_genus_clr_learners`.
- **E3.**
  - New module `microbe_ea/tabpfn_pin.py`. It pins `tabpfn` 2.2.1 and the checkpoint `tabpfn-v2-regressor.ckpt`,
    44,390,977 bytes, sha256 `2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736`. It also holds the
    vendored compatibility shim.
  - `models.predict_tabpfn` now loads through it and passes the checkpoint as `model_path`; nothing is imported from
    `chemtox`.
  - Test: `test_e3_tabpfn_is_pinned_and_the_vendored_shim_is_used`.
- **E8** (ruling EA-1). The `models.py` docstring now says OOV reads are pooled into "other" or "unassigned", as the
  frozen featurisation does.
- **E11** (`microbe_ea_final.py`). After the seal, `BaseException` is caught and recorded (`look_not_scored`).
  SIGTERM and SIGHUP raise `SystemExit` from the claim on. Test: `test_e11_…`.
- **E12.** Test `test_e12_the_driver_refuses_without_python_I`.
- **E13.** The pin change of `scripts/data/download_ea_biofilm.py` (`4c4e3135…` → `21f4218a…`) is the 65-GB
  disk-floor guard of the lead's 12-07 ruling (log E48). The England review read the diff (E13: benign).
- **Still open:**
  - E4 (pre-claim prediction of every comparator, sealed);
  - E5 (lists tied to the ids file; seed sets);
  - E6 (code tie, lock, closed state);
  - E7 (label download and I-08 scripts);
  - E10 (per-sample 150-bp loss; the stream keeps per-run stats);
  - E9, after the R3-A review (`design.py` is under pin `742af654ad9f`).

  After these, a new England code pin goes to the same reviewer.

### E58 — England fixes, second batch: E4, E5, E6, E7, E10; NEON code pin re-registered (logged 2026-12-08)

- **E4 (predictions before the claim).**
  - `microbe_ea/look.py`: `write_predictions` and `verify_predictions`.
  - New script `scripts/eval/microbe_ea_predict.py`. It predicts every model of every family, TabPFN included (GPU
    through `core/gpu.py`, pinned package and checkpoint), on every frozen run. Each mean and per-seed frame and
    `predicted.json` is written once (0444), with a manifest of sha256s tied to the state manifests. It also writes
    the per-sample OOV share (ruling EA-1).
  - `microbe_ea_final.py`:
    - before the claim, `check_predictions` verifies the pinned manifest, every file, the runs and the seed sets;
    - inside the claim it copies, re-hashes and seals, and predicts nothing;
    - the GPU options are gone.
  - Test `test_e4_predictions_are_made_before_the_claim_and_verified`: a changed prediction is refused before the
    claim, and the look runs with `predict_any` disabled.
- **E5.**
  - `check_lists_against_ids`: the candidates must equal the ids file's record, and the comparators must contain it.
  - `check_states`: seed sets per `models.stochastic`.
  - Tests: `test_e5_a_freeze_list_short_of_the_ids_record_is_refused`,
    `test_e5_e6_a_missing_seed_or_a_foreign_code_pin_is_refused`.
- **E6.**
  - `check_code_ties`: the FREEZE names a `code_pin_ea` row, and that row and every unit's row hash the fit modules
    to the current files.
  - `look.closed_record`: `EA_PREFIT_CLOSED.json`, 0444, pinned.
  - `microbe_ea_prefit.py`: an flock per stage and family; refusal after the EA freeze or after closure;
    `--stage close`.
- **E7.**
  - New `scripts/data/microbe_ea_label_download.py`: after the ids freeze, once, `-I`; it checks bytes only (size,
    md5), computes the sha256, sets 0444 and writes the `label_pinned` row.
  - New `scripts/data/microbe_ea_counts_only.py`: the I-08 count-only run, `-I`, once, with the lead's approval
    reference. It writes counts, the §4.5 decisions and the units from the Zenodo description (E16) into
    `docs/preregistration/microbe_ea_counts.json` (0444), plus the `counts_only` row (counts only).
  - New `microbe_ea/counts.py`: the decisions. The driver recomputes them from the pinned counts.
  - Test `test_e7_a_freeze_whose_decisions_differ_from_the_counts_is_refused`.
- **E10.**
  - `scripts/data/download_ea_biofilm.py` now keeps per-run stats across passes (`_stats/<run>.json` →
    `run_stats.parquet`). sha256 `21f4218a…` → `726116213846b7f7c116f00deea6db37191c625425dd41cf08b2672a472accc2`.
  - NEON code pin re-registered: **`42b79eca904d`** (only the stream script changed; no fit module).
  - New `scripts/data/microbe_ea_150_loss.py`: the per-run loss (pass − retained) / pass, label-free; it flags a
    median above 5 % for the lead. Test: `test_microbe_ea_150_loss.py`.
- **OOV share.** The inputs stage now also pins every NEON-dev 230-bp window (`neon_windows230.parquet`), so the share
  counts windows whose NEON reads are all unassigned.
- **Tests of the second batch.** The driver, 150-bp loss, plan and scoring test files: **29 passed** (nice 15). The
  models file had already passed with E3 (17). The first run failed one test, a test-setup error: the 22-group test
  had dropped the counts pin, so the refusal came at E7, still before the claim. The test was corrected.
- **England code-pin row `7fd106a8af3b`** (`microbe_round3/code_pin_ea`, `extra.pre_review` = true). It covers
  `tabpfn_pin.py`, `counts.py`, `microbe_ea_predict.py`, the label-download, counts-only and 150-bp-loss scripts,
  and the England rulings of 2026-12-08. For the reviewer's static re-check of E1–E8 and E10–E13.
- **E9** (`design.py:46`, ruling EA-2) waits for the R3-A review, because `design.py` is under the R3-A pin
  `742af654ad9f`.

### E59 — R3-A code review FAIL: fixes F1–F16, deviations 04, England E9; R3-A code pin `1d912b75f92b` (logged 2026-12-08T07:25Z)

**Authority.** Review `docs/preregistration/reviews/microbe_r3a_code_review_20261208.md` (FAIL); the lead's
instruction of 2026-12-08: each fix gets a test that fails on pin `742af654ad9f`; a new R3-A pin; the same reviewer
re-checks it; DG-A re-sized with the measured cost and reported before any DG-A compute. The lead's later order:
R3-A first, then NEON B-1 to B-5, then England X-1 to X-4.

**Fixes** (files: `microbe_r3/dga.py`, `residual.py`, `budget.py`; scripts `microbe_r3_dga.py`, `_prep.py`,
`_gates.py`, `_code_pin.py`, new `_cost.py`; `microbe_ea/design.py`):
- **F1.** `dga.use_design` clears every id-keyed NEON feature cache (`_V4_CACHE`, `_SE_CACHE`, `_GC_CACHE`,
  `_UT_CACHE`, v4mr's four) when the design object changes or the V4 cache holds another design's entry, and holds
  the current design. Every DG-A fit and prediction goes through it. `features.py` and `baselines.py` are untouched.
  Part (b) builds no reassigned design. Test: nine units back to back through the public `run_unit`, every anchor
  and V4-XGB-nn output against a cold recomputation from the captured states. **On the old code: 8 of 54 outputs
  differ.**
- **F2.** VD mask = a counter hash of (seed, epoch, sample row, cluster), evaluated for the batch's clusters only;
  a test proves it equals the full draw. A unit is a preparation step (pickled once with its sha256) plus three
  seed steps written once; a job never starts a step that the slowest so far could not finish. Test: a resumed unit
  equals an uninterrupted one. The measured projection goes to the lead before any DG-A compute
  (`scripts/train/microbe_r3_cost.py`, label-free, random targets).
- **F3.** `require_review`: an exact `## Verdict: **PASS**` line, a file `microbe_r3a_*review*.md` in the reviews
  folder, naming the current code-pin row; five refusal cases tested.
- **F4.** `budget.Charge`: a start row in `r3a/budget_ledger.jsonl`, SIGTERM/SIGHUP → SystemExit, the end row in
  `finally`; an open start row is charged at wall × threads / 6, capped at the job's timeout. All R3-A scripts run
  inside it.
- **F5, F13.** `aggregate_a` (exactly the 9 pairs, mean ≥ 0.02) and `aggregate_b` (mean ≥ −0.01) with boundary
  fixtures; a fixed target set, and a non-finite pooled value refuses.
- **F6.** Spies on `fit_g` and `select_s` (no held-out row, no held-out target value), the training bags (no removed
  cluster), the NN targets (reduced-vocabulary windows) and the seed pairing.
- **F7.** The gates script checks the code pin, has no print-only mode (the one computation is the logged one) and
  waits for the EA-3 loss row (`microbe_round3/ea_stream_qc`, `ea_150bp_loss_median`; above 5 % it waits for the
  lead). `design.unit_overlap`'s docstring now says 230 bp and descriptive; G-A1 is the 150-bp view.
- **F8.** The gate (a) row adds the anchor-only Spearman per pair, R3-A minus the anchor, and the share of units
  with s = 0.
- **F9.** The DG-A manifest and every unit carry the tie (code-pin row, prep record sha256, review sha256, the stamps
  of deviations 03 and 04); resume and score refuse on any difference; outputs are created exclusively and set to
  0444; a second score row is refused. Part (b) uses the pre-fit's M\* states only if their training rows equal
  DG-A's by order hash and count.
- **F10.** The pin now lists the R3-A tests, `tests/microbe_synth.py`, the split file and the cost script. DG-A
  no longer imports `prefit_look.py`: `dga.lodo_domains` reads the stamped split file and `dga.ids_order_hash` is
  the pre-fit's training hash, both tested equal to `prefit_look`'s. The NEON fixes (B-3 to B-5 edit
  `prefit_look.py`) therefore leave the R3-A pin alone.
- **F11.** `--max-hours` ≤ 1.9. **F12.** Declared in deviations 04 (Bernoulli 0.30 per sample and cluster).
- **F14.** `budget.ledger` no longer shadows its `line` argument; the result names its line.
- **F15.** The prep is versioned (`prep/v2/`), locked, created exclusively, 0444, and its record's sha256 is
  registered (`microbe_round3/r3a_prep`); `load_prep` refuses an unregistered record. v1 is superseded
  (`prep/SUPERSEDED_v1.txt`; v1 files set to 0444).
- **F16.** The score row carries the DG-A ledger lines.
- **N1, N2, N3** are disclosed in `docs/preregistration/microbe_round3_deviations_04.md` (proposed; it must be
  stamped before DG-A runs, and the driver refuses without that stamp).
- **England E9 (ruling EA-2).** `neon_window_taxonomy` counts "unassigned" as a category in the window majority.
  Test `test_e9_unassigned_counts_as_a_category_in_the_window_majority` (old code: `'GenusMinor' is None` fails).
  The England pin `7fd106a8af3b` no longer matches `microbe_ea/design.py`; the next England pin (with X-1 to X-4)
  covers it. No England job is running or queued.

**Tests.** New code: all eight R3-A test files, 64 passed (nice 15). Old code (git HEAD holds the 31 files of
`742af654ad9f` byte for byte): every new test fails; record
`sentinel_runs/microbe/r3a/review_fixes/failbefore_742af654ad9f.log`. Behavioural failures: F1 (8 of 54), F7 (the
gates run past a missing pin and accept `--log`), E9; the others fail on the missing function or argument.

**R3-A code-pin row `1d912b75f92b`** (`microbe_round3/code_pin_r3a`, `pre_review` = true; supersedes `742af654ad9f`).
- An intermediate row, `0aa0cc1c74a8`, was registered first and never sent. Prep v2 ran under it: row `5da4d464a01e`,
  outputs byte-identical to v1.
- The two rows differ only in the code-pin script, the cost script, the DG-A driver, `dga.py` (the two helpers) and
  the scripts test, plus `prefit_look.py` → `microbe_split.json`. The prep code is identical.
- The first cost run (under `0aa0cc1c74a8`) failed after its first domain on a field name (`bags.wins`). The ledger
  charged it (1,205 CPU-s, 0.056 job-hours, `failed: AttributeError`), and it re-runs under `1d912b75f92b`.

The NEON pin `42b79eca904d` still matches every one of its 30 files.

### E60 — R3-A DG-A cost measured (DG-3); NEON delta-review fixes B-1 to B-5 (logged 2026-12-08T07:50Z)

**DG-A cost** (row `f1c380bec5eb`, `scripts/train/microbe_r3_cost.py` under R3-A pin `1d912b75f92b`; label-free:
random targets, real windows, φ, clusters and bags; 4 threads, nice 10, under the host's load of about 35):
- g_θ, per epoch with VD: 2.5 CPU-s (1.7 s wall) for the final fit at full size (D15: 1,183 training events,
  54,986 windows); 2.1 CPU-s for an s-selection fit. The reviewer's 4.6 CPU-s was with the old full-width mask.
- Per batch of 64: building the pooled matrix with its VD mask 0.10 CPU-s (about 27,000 windows and 25,000
  clusters), forward 0.02, backward 0.02–0.03. A GPU would speed up only the third that is not the build.
- Anchors: one inner fold (ridge + XGB seed 0) 332 CPU-s; outer anchor (ridge + XGB 0–2) 798 CPU-s; predictions
  with featurisation 111 CPU-s; NN reassignment 26 CPU-s (4,324 OOV windows, median distance 10).
- Projection, with the largest domain's costs for all 76 units: 11.4 six-thread job-hours at 21 epochs per g_θ fit
  (the minimum: patience 20) and 36.2 at 200 (the maximum); 0.139 job-hours per extra epoch on average. With the
  median domain: 10.6–33.0. The cap of 35 is crossed only if g_θ fits average about 175 of their 200 epochs.
- Ledger: the failed first run 0.056 and this run 0.122 job-hours, both on the R3-A line.

**NEON fixes** (review `microbe_neon_delta_review_20261208.md`, PASS WITH FIXES; lead order: after R3-A):
- **B-1.** `geo_look.py`: GEO's B4 comparators are keyed by role (tier-0, genus), as the seed-mean H-GEO test is.
  Test `test_b1_geo_b4_holm_families_are_keyed_by_role`. Pinned code: `{('gref',), ('gref', 'gt0')}`, i.e. a
  target whose tier-0 model differs fell into a family of its own.
- **B-2.** One P writer, `seed_rule.write_p` (seed means, seeds, the baselines' seed mean and seeds), called by
  `microbe_final.predict_and_seal`. Before the claim, `prefit_look.rehearse_writers` runs it, and `geo_look.predict`
  when H-GEO is frozen, on development folds (each domain's own development rows) into a temporary folder. It then
  checks every written frame against the rehearsal's predictions of the same states, combined by `seed_rule.combine`
  (1e-9). `check_before_claim` calls it. Test `test_b2_…`: it passes, and fails when one seed's frame is altered or
  the baseline seeds are not written.
- **B-3.** `wa.py` joins `FIT_MODULES`; `prefit_extra.py` is checked (`EXTRA_FIT_MODULES`) for the FREEZE's row
  and every row an extra unit records.
  - Why not for every unit: 117 main units were fitted under rows `22a0c568f5a6` and `9366f8852a47`, which predate
    `prefit_extra.py`, so a literal addition would refuse them. They never import it.
  - `wa.py` is identical in every row; `prefit_extra.py` is identical in the rows of all 190 extra units.
  - Test `test_b3_…`.
- **B-4.** The development-OOF bound, per value: 1e-5 + 128 float32 ulps of the reference (`prefit_look.oof_gap`).
  - The rehearsal reports the largest gap in ulps and as a share of the bound.
  - The reviewer's largest gap (8.3e-6 at about 2.1, 35 ulps) is 20 % of this bound.
  - Evidence across all 19 domains comes from the closure's rehearsal, which records these fields.
  - Test `test_b4_…`: 1e-5 + 64 ulps passes and 1e-5 + 256 ulps is refused. The pinned code refuses the first.
- **B-5.** `prefit_look.reset_feature_caches` (every id-keyed featuriser cache; the fit modules are untouched) runs
  between families in `rehearse`, around the writers' exercise, before `check_before_claim` returns, in
  `predict_and_seal` before the holdout design is loaded, and before the GEO family. Test `test_b5_…`.
- **Pins.** `download_ea_biofilm.py` leaves the NEON pin (it is already in the England pin). The NEON tests and
  `tests/microbe_synth.py` join it.
- **Fails-before.** Record: `sentinel_runs/microbe/round3/neon_bfix_failbefore_42b79eca904d.log`. Every B test
  fails on the pinned files: B-1, B-3, B-4 and B-5 on behaviour; B-2 on the missing function.
- **Tests:** `test_microbe_prefit_look.py`, `test_microbe_prefit_extra.py` and `test_microbe_ssb_scoring.py` give
  26 passed (nice 15).
- **NEON code-pin row `cdd7cd0b6970`** (`pre_review`; supersedes `42b79eca904d`).
  - Changed: `microbe_final.py`, `geo_look.py`, `prefit_look.py`, `seed_rule.py` and the pin script.
  - Removed: `download_ea_biofilm.py`. Added: the three NEON test files and `microbe_synth.py`.
  - Data pins unchanged. No fit module changed, so every pinned state keeps its R2 tie.
- The edits stopped the extra-slot chain at its 07:43Z start (pin mismatch). It restarted at 07:51Z under
  `cdd7cd0b6970`: P:timeout extra is done (190/190) and P:reserve has started.
- R3-A pin `1d912b75f92b` still matches all of its 43 files.

### E61 — lead rulings D4-1 to D4-5 (row `31f52418ff46`); DG-A launcher prepared; England re-check fixes X-1 to X-4 (logged 2026-12-08T08:10Z)

**Rulings (`microbe_round3_deviations_04_lead_rulings.md`).** Deviations 04 is stamped, and gate (a) stays as
stamped.
- **D4-3.** DG-A runs with g_θ up to 200 epochs. After its first job the R3-A line is re-projected, and DG-A stops
  for the lead above 30.
- **D4-4.** One CPU slot for DG-A, beyond M3's three: nice 10, 4 threads, starting while the load is below 60 and
  pausing above 80. It starts only after a PASS re-check of `1d912b75f92b`. Part (b) waits for all 19 domains.
- **D4-5.** B-3 and B-4 are accepted, subject to the NEON re-check of `cdd7cd0b6970`.

**Prepared, not started.**
- `sentinel_runs/microbe/round3/r3a_dga_slot.sh <review>` runs part a, then part b, with that load guard. A paused
  job is stopped by SIGTERM and charged; its unit resumes at the next seed step.
- After the first job it runs `scripts/eval/microbe_r3_reproject.py`. That script is a ledger-only report outside
  the R3-A pin: it logs `microbe_round3/r3a_reproject` and exits 3 above 30, which stops the slot.
- It runs no score. M3 scores each part by hand once its units are complete.

**England fixes** (re-check `microbe_ea_fixes_recheck_20261208.md`):
- **X-1.** `labels.labelled`: a cell is labelled only if it parses to a finite number, exactly as `labels.transform`
  parses it. `counts.count_cells` counts labelled cells and, beside them, the non-empty non-numeric ones.
  - The count-only script and `counts.decisions` now use `labelled_by_head_group`; the record also holds
    `non_numeric_by_head_group`.
  - The count-only script has not run.
- **X-2.** The prediction manifest records the `ea_biofilm` content pin (`look.EA_DATA` = `processed/ea_biofilm`,
  `*.parquet`) and its spec. `verify_predictions` refuses:
  - inputs other than the freeze's `ea_prefit.inputs`;
  - a freeze that pins `ea_biofilm` otherwise;
  - England data that differ from the pin.
- **X-3.** `sentinel/data/microbe_geo.py` is in the England `FIT_MODULES`. No England unit exists yet.
- **X-4.** `oov_summary`: the sealed per-sample OOV share's n, min, quartiles, max and mean go into `RESULTS.json`
  and the summary row.
- **X-5** (info). The TabPFN checkpoint wording is corrected.
- **E9** is in `design.py` (log E59).
- The England tests are now in the England pin.
- **Tests.** `test_microbe_ea_final.py`: 15 passed (11 earlier + X-1 to X-4). The other ten England test files: 90
  passed.
- **Fails-before.** On the files of `7fd106a8af3b`, every X test fails (record
  `sentinel_runs/microbe/round3/ea_xfix_failbefore_7fd106a8af3b.log`). X-2 and X-3 fail on behaviour; X-1 on the
  missing function. X-4 stops earlier on the old code, on X-1's renamed counts key, and the old scorer has no OOV
  summary at all.
- **England code-pin row `962f5f4cc605`** (`pre_review`; supersedes `7fd106a8af3b`).
  - Changed: `counts_only`, the pin script, the driver, `counts`, `design` (E9), `labels`, `look` and `tabpfn_pin`.
  - Added: the eleven England test files and `microbe_synth.py`.
  - Data pins unchanged.
- The R3-A pin `1d912b75f92b` and the NEON pin `cdd7cd0b6970` still match all of their files.

### E62 — DG-A started; G pre-fit in the third slot; Y-1 and NEON pin `fdc37cc47896`; disclosure; no TabPFN (logged 2026-12-08T12:58Z)

**DG-A: go** (R3-A re-check PASS for `1d912b75f92b`).
- Before the launch, row **`6c62309f7d6c`** (`microbe_round3/r3a_dga_launch`) recorded, from
  `scripts/eval/microbe_r3_launch_record.py`:
  - `r3a_dga_slot.sh` `a881b90e157c…`;
  - `scripts/eval/microbe_r3_reproject.py` `52f41c482fed…`;
  - the PASS review copy `microbe_r3a_recheck_review_20261208.md` `249af2838887…`.

  Neither script is in the R3-A pin (lead instruction R7).
- The slot started at 12:49:10Z, with part a job 1 (load 28). The ledger holds its start row.
- After the first completed job it runs the D4-3 checkpoint, and stops above 30.
- Part b runs domain by domain as the anchor states exist. It is scored only after all 19 domains.

**Third slot.** The deviations-02 baselines finished at 10:04:32Z: extra P:timeout 190, P:reserve 190, G:timeout 152.
- `prefit_queue2.sh` was stopped, because it would only have started a duplicate G chain later.
- The G:timeout pre-fit chain runs now through `prefit_g_now.sh`: it starts below a load of 60 and stops a job above
  80. It started at 12:50:34Z; G:timeout had 4 units.
- The P chains are unchanged. P:timeout has 194 units, with M\* states for D01–D15; P:reserve has 207.

**Y-1** (blocks the NEON FREEZE). `prefit_look.rehearse_writers` now compares every written frame with the stamped B-4
bound, through `oof_gap`, instead of 1e-9.
- Why: float32 member predictions are averaged in float32 by the writer, but in float64 from a rehearsal table that
  also holds float64 units. The two differ by up to half a float32 ulp, so 1e-9 refused correct writers.
- Test `test_y1_the_writers_are_compared_with_the_stamped_b4_bound`:
  - float32 members, an ensemble, a float64 table;
  - the writers pass, and a 1e-3 shift is still refused.
  - On the `cdd7cd0b6970` code it fails: "2 written frames differ" (the ensemble's seed mean and seed 0).
- `prefit_extra.py` is not edited. prefit_look tests: 14 passed.
- **NEON code-pin row `fdc37cc47896`** (12:52:20Z). Against `cdd7cd0b6970` it changes only `prefit_look.py`, its test
  and the pin script.

**Disclosure.** 49 main-lane units (P:timeout 24, P:reserve 25) record pin `42b79eca904d` but were written after
my first NEON edit at 07:25:48Z.
- Their jobs had checked the pin at their start. No fit module changed (the edit was `geo_look.py`, B-1), so their
  fit code is identical to the pinned one.
- The same holds for units written after 12:51Z by jobs that started under `cdd7cd0b6970`. Only `prefit_look.py`
  changed, and it is not a fit module.
- Every unit's R2 tie is unaffected.

**No TabPFN anywhere** (user decision; `docs/plans/round3/LEAD_RULING_NO_TABPFN_20261208.md`, row `e84863dd805e`).
- NEON: `log_doc` and `log_no3` stay descriptive. Their strongest simple baselines are `tabpfn_v4clr` and
  `tabpfn_clr`.
- England: TabPFN enters H3 only as a head's frozen strongest simple baseline (`plan.lists`). The heads affected are
  `log_doc` and **`log_no3`, the registered head (TON)**. Both become descriptive, with the safeguard sentence.
- The England code change goes into the next England pin, after the re-check of `962f5f4cc605` (no edit to its
  files during that re-check). It is disclosed in deviations 05.

### E63 — DG-A checkpoint; no-TabPFN ruling rev1 (deviations 06); England pin with the replacement baselines (logged 2026-12-08T21:30Z)

**DG-A checkpoint (D4-3).**
- After job 1 (12:49–14:19Z, 8 seed steps) the R3-A line was projected at **15.02** six-thread job-hours (row
  `7675c6a3c520`). That is under 30, so DG-A continued.
- At 21:07Z a re-projection gave **11.33** (row `3b8f2df8e915`):
  - spent so far 3.24, with one open job counted at its timeout;
  - 5 DG-A jobs ended, 2.55 job-hours for 56 seed steps, i.e. 0.046 per step;
  - 172 steps left.
- Part a: 16 of 57 units complete after job 5. Job 6 started at 20:21Z.

**Ruling rev1** (`LEAD_RULING_NO_TABPFN_20261208_rev1.md`, row `646092e919b2`). No TabPFN anywhere; the safeguard is
withdrawn; no target loses label eligibility because of TabPFN.
- The replacement baselines: row **`7288aa7bf8bf`** (`scripts/eval/microbe_ssb_no_tabpfn.py`), the stamped rule
  without the TabPFN parity entries.
  - `log_doc`: `tabpfn_v4clr` (0.4041) → `xgb_v4clr_context` (0.3976, row `586c2a675664`).
  - `log_no3`: `tabpfn_clr` (0.2637) → `xgb_v4clr_context` (0.2625, row `03fbcb8e02a0`).
  - The other 14 targets are unchanged.
- **Deviations 06**, proposed, records the replacement, England's label eligibility, the NEON plan and the N-3
  label text.

**England code** (the next England pin; deviations 05 stamped `59f169e2047d`, 962f5f4cc605 re-check PASS):
- `plan.lists` refuses a TabPFN baseline: the freeze must carry its replacement. No head is demoted.
- TabPFN is not fittable (`plan._fittable`). `models.fit_any` and `predict_any` refuse it. The prediction step
  refuses TabPFN names and no longer touches the TabPFN pin or a GPU.
- `tabpfn_pin` leaves the driver's `FIT_MODULES`. The freeze's lists refuse TabPFN.
- Every row and `RESULTS.json` carry the rev1 N-3 label text (`LABEL_TEXT`).
- Re-check items:
  - N-2: `labels.labelled(values, head)` is the scorer's own `isfinite(transform())`.
  - N-3: a test that the freeze's `ea_biofilm` spec is checked.
  - N-5: `tests/test_ea_biofilm.py` pinned.
- N-4 noted: the England read stream is not re-run once predictions exist.
- N-1 waits for the next `design.py` change. That file is in R3-A pin `1d912b75f92b`, which DG-A is running on.
- The TabPFN model tests (E3) are replaced by a refusal test.

**NEON** (proposed in deviations 06 §3, for the lead's ruling).
- `xgb_v4clr_context` has a pre-fit path, so `log_doc` and `log_no3` can become label-eligible.
- Extra units are keyed by model, so the 114 P units of `xgb_v4clr_context`, which hold `log_chla`, must be
  superseded and re-fitted with the three targets.
- The look's descriptive list moves to `seed_rule.py`; `prefit_extra.py` stays untouched.
- Waiting for: the ruling, and the Y-1 verify of `fdc37cc47896`. No NEON file is edited meanwhile.
- **England tests.** Every England test file plus `test_ea_biofilm.py`: 110 passed. The first run failed one new test,
  a test-scope error: it checked the claim's bookkeeping rows too. The test now checks the scoring rows, i.e. every
  row that carries the statement.
- **Fails-before** (record `sentinel_runs/microbe/round3/ea_dev06_failbefore_962f5f4cc605.log`), on the files of
  `962f5f4cc605`:
  - five new tests fail: the plan, models and freeze-list tests on behaviour; N-2 and the label text on the missing
    argument or constant;
  - N-3 passes there, because the check it tests already existed (X-2); with that check removed, it fails.
- **England code-pin row `889ac6dba6e1`** (`pre_review`; supersedes `962f5f4cc605`). Changed: the driver, ids,
  predict, `counts`, `labels`, `models`, `plan`, three test files and the pin script. Added: deviations 05 and 06,
  both TabPFN rulings and `test_ea_biofilm.py`. Data pins unchanged.
- **NEON pin records for the lead's stamp** (`scripts/eval/microbe_pin_record.py`; each a 0444 copy of the registry
  row with its review), in `docs/preregistration/microbe_code_pins/`:
  - `code_pin_42b79eca904d.json` (with the delta review);
  - `code_pin_cdd7cd0b6970.json` (with the B-fix re-check);
  - `code_pin_fdc37cc47896.json` (with the Y-1 verify, PASS).
- R3-A pin `1d912b75f92b` and NEON pin `fdc37cc47896` still match all their files.

### E64 — Deviations 06 on the NEON side (rulings D6-1 to D6-4, row `591811d53920`): one NEON pin `29a1496307bc` (logged 2026-12-08T22:05Z)

**Code** (`prefit_extra.py` untouched, so every extra unit's B-3 tie holds):
- `seed_rule.py`: the look's `DESCRIPTIVE = ("log_tn",)` and its baseline plan (`baseline_source`, `extra_units`,
  `predict_baselines`), mirroring `prefit_extra`'s with the new list.
  - `write_p`, `geo_look.predict` and the GEO scorer, `microbe_final`'s scorer, `prefit_look.required_extra_parts`,
    `required_extra_units` and `rehearse_writers`, the candidate writer and `microbe_prefit_extra.py` all use it.
- Candidate writer: no TabPFN in `PARITY`. Deviations 06, its rulings and ruling rev1 join the governing files and
  stamp rows.
- `microbe_prefit_extra.py`:
  - `--new-plan` writes plan v2 once (`prefit_plan_extra_v2.json`, 0444) from the regenerated candidate.
  - `--supersede-reason` re-fits a unit whose targets changed. The check runs in memory first
    (`compare_with_superseded`): the shared targets on the domain's own development rows must be equal, bitwise or
    within B-4 (`prefit_look.oof_gap`); otherwise it refuses and moves nothing.
  - `archive()` then moves the old state to `extra/superseded/<time>/`, and its entry to the manifest's `superseded`
    block, with the reason and the check. The manifest is written before the new state.
  - A unit counts as done only as plan v2 defines it.
- Y-1 verify N-1: `test_n1_the_geo_branch_of_the_writers_is_checked` (G family: a deterministic candidate, a tier-0
  role, a stochastic genus reference). The writers pass; a G seed altered by 1e-3 is refused.
- Y-1 verify N-6: `oof_gap`'s docstring notes the margin of about 2× near zero, against about 5× at larger values.
  The decision rests on the share of the bound.

**Tests.** The new `tests/test_microbe_dev06_neon.py` (3 tests), `test_microbe_prefit_look.py` (15) and
`test_microbe_prefit_extra.py` (8): 26 passed. `test_microbe_ssb_scoring.py` (5, its descriptive example now
`log_tn`): 5 passed.
- The dev06 tests fail before the change: no plan in `seed_rule`, and `log_doc` and `log_no3` were descriptive.
- `prefit_extra`'s own plan still gives `log_chla` alone, which is why the units are superseded.

**Candidate regenerated** (22:01Z). The only changes are the strongest simple baselines of `log_doc` and `log_no3`,
now `xgb_v4clr_context` (rows `586c2a675664`, `03fbcb8e02a0`). Comparators are unchanged. The prefit block is still
pending until coverage holds, as before.

**NEON code-pin row `29a1496307bc`** (22:00:15Z; supersedes `fdc37cc47896`).
- An intermediate row `3277105b9389` (21:45Z) was never sent; it lacked only the unit-count fix of
  `microbe_prefit_extra.py`.
- Lanes: jobs started under `fdc37cc47896` and still running (P forests, G) record that pin. No fit module and not
  `prefit_extra.py` changed, so their ties are true.

**The re-fit (D6-2)**: `sentinel_runs/microbe/round3/prefit_d6_now.sh`, in the third slot.
- The G chain was stopped at 21:5xZ after its running job. When that job ends, the script writes plan v2 and then
  supersedes and re-fits P:timeout and P:reserve (114 units) in guarded jobs.
- A refused re-fit stops the slot (`prefit_d6.status`). The G chain restarts when the re-fit is done.

### E65 — stamps; the I-08 count-only run is NOT run, because its inputs do not exist yet (logged 2026-12-08T22:58Z)

**Stamped by the lead.**
- NEON pins `fdc37cc47896` and `29a1496307bc` (row `588e071a842c`). `3277105b9389` is not stamped.
- England pin `889ac6dba6e1` with its re-check, 110/110 (row `8bfb23e3f7d6`).
- The written I-08 approval (`microbe_ea_i08_counts_only_lead_approval_20261208.md`, row `4a7c09ae277c`): ONE run of
  `microbe_ea_counts_only.py` (`feecbc87…`) with `counts.py` (`72e0e7f4…`), both checked equal on disk at 22:54Z.

**Why I-08 was not started.** Its inputs are not there yet. A start now would refuse before any count, and the
approval allows no re-run. Checked at 22:55Z without reading any label:
- `docs/preregistration/microbe_ea_ids.json` does not exist, so the ids freeze has not run.
  - The script's first step, `EA.load_ids()`, would raise "the ids freeze precedes every EA label".
  - The ids freeze itself needs, in this order (ruling M7, dev02 §5.3): the England read stream
    (`processed/ea_biofilm` holds only `_parts`), the EA-3 150-bp loss row (0 rows), the G-A1/G-A2 gate rows, the
    lead-written NEON freeze (`FREEZE_microbe.json` does not exist yet), and the England inputs and core states.
- No `label_pinned` row exists. The label download runs once, after the ids freeze.
- No `counts_only` row exists. `microbe_ea_counts.json` does not exist.

I-08 runs once those exist, under this approval, if the lead confirms it still stands then. Neither approved file is
edited in the meantime.

**Next England entry** (the reviewer's Z-1 to Z-6, non-blocking): the `look_not_scored` row gets `label_text`
(Z-1); tests for the prediction script's TabPFN refusal (Z-2) and for a "-inf" cell on a log10 head in the X-1 count
test (Z-3); the dead TabPFN functions removed or made to raise (Z-4); the driver's docstring (Z-5); the deviations 06
rulings file in the England pin (Z-6). None of them touches `counts.py` or `microbe_ea_counts_only.py`.

**Running.**
- D6-2 re-fit: P:timeout 7 of 57 superseded so far, every one bitwise (largest share of the B-4 bound 0.0).
- DG-A part a: 20 of 57 units after job 6.

### E66 — The event track's frozen §5.2 climatology (lead approvals of 2026-12-08); NEON pin `17109135a345`; event run queued (logged 2026-12-08T23:10Z)

**Finding** (reported before running, as the lead asked). The development event run fitted protocol §5.2's
climatology per fold, but the frozen artefacts carried only each method's σ/Platt map. At test the look had no
climatology comparator and no BSS reference.

**Fix** (approved):
- `sentinel/events/microbe.py`:
  - `_clim_pipeline` is the one L2-logistic: standardised context features, C from {0.01, 0.1, 1, 10} by
    site-grouped inner CV, log loss. Both the per-fold climatology and the frozen one use it.
  - `frozen_climatology(samples, dev_ids, code)` fits it once on all development rows and stores the scaler, the
    coefficients, the intercept, C, the fill values and the constant development prevalence (§5.2's second
    comparator). With one class only it is the constant, as per fold.
  - `climatology_from_frozen` reproduces it.
- `scripts/eval/events_microbe.py`:
  - it writes `frozen_climatology` for every event, fitted on the union of the LODO test rows, i.e. every
    development row;
  - the direct head is capped at 4 threads (host rule).
- `scripts/eval/microbe_event_maps.py` (new) writes `docs/preregistration/microbe_event_maps.json` once, 0444, for
  every event:
  - the maps of M\*, `tier0_best` resolved to its concrete model (refused unless its OOF equals that model's),
    `rf_clr`, and the strongest of tuned/untuned RF/XGB by the candidate writer's own rule;
  - the frozen climatology and prevalence;
  - the roles.

  It refuses an event run of any model other than the candidate's M\*, and logs one `microbe_events_maps` row.
- `microbe_final.score_events` reads that file. It scores both climatology comparators as paired comparators and
  uses the L2-logistic as the BSS reference on the common rows, as in development. The row records the BSS.

**Tests** (`tests/test_microbe_event_maps.py`, one per step): 4 passed.
- Step 1: the same model, and no holdout row read: a spy on the context features, and every holdout row altered
  leaves the record unchanged.
- Step 2: the prevalence, and the constant fallback.
- Step 3: the maps file's content, write-once and 0444, and its refusals.
- Step 4: the look scores both comparators with the L2 as BSS reference.

**NEON code-pin row `17109135a345`** (23:05:10Z; supersedes `24dd544db367`).
- The event-track code, the maps writer, the protocol file and the test join the pin.
- An intermediate row `72095345c247` (23:04:37Z) was never sent; it lacked only the thread cap.

**Event run queued.** `sentinel_runs/microbe/round3/events_queue.sh` waits for the first free P slot (either P
chain ending), then runs once:

```
events_microbe.py --model "ens_ridge_v4clr+xgb_v4clr" --scheme lodo --comparators tier0_best rf_clr rf_clr_tuned xgb_clr xgb_clr_tuned
```

M\* in the candidate: `ens_ridge_v4clr+xgb_v4clr`. The maps file is written by hand after the run, once the
verify holds.

### E67 — I-05 review (FAIL) fixes I5-1 to I5-6 and the info items; NEON pin `8f8499946f6a` (written between the `date` readings 23:36:27Z and 23:39:42Z; closing block between 00:35:07Z and 00:35:54Z; times corrected in E70, N-7)

**Review:** `docs/preregistration/reviews/microbe_neon_i05_review_20261208.md`.
- `17109135a345` passed its verify and is stamped (row `5c5ec1f54af3`).
- The queued event run was stopped before it started (23:27Z), because its code changes here (I5-3). It is
  re-queued under the new pin.

**Fixes**, each with a test that fails on `17109135a345`:
- **I5-1.** `seed_rule.time_match_sensitivity` repeats the comparisons without the rows with `chem_match ==
  'time'` (protocol §2.2; amendment §7.3), inside the single pass, as descriptive rows:
  - in `microbe_final.score`, for the grab targets (`log_tn`, `log_tp`, `log_doc`, `log_no3`) on both routes;
  - in `geo_look.score`, for every GEO target.
  - The rows are `r2_sens_no_time_match`, splits `…/sens_no_time_match`, with the excluded count. The summary
    carries them.
- **I5-2.**
  - The candidate emits `event_maps` (`look_keys`) and always pins the maps file.
  - The driver's `check_event_maps` refuses before the claim: a freeze without the key, a file missing or off its
    pin, a model that is not a frozen prediction, or an event without its climatology or prevalence.
  - The look's remaining safety net records a failure as "FAILED after the seal", not as "not run".
- **I5-3.** `ME.event_status` and `ME.holm_and_claims` are the one code path for development
  (`events_microbe.py`, refactored to them) and test.
  - `score_events` gives each event its status, runs Holm per comparator and unit, and claims only with both units
    and ΔBrier < 0.
  - Per comparator it logs both units' ΔBrier and ΔAUPRC with their Holm flags and the claim, under the look's
    own experiment.
  - It returns the full record into `SCORED.json`.
- **I5-4.** `testlook.LABEL_TEXT` (rev1 N-3, verbatim) is on every H-M3 row (`r2`, `hm3_targets_passing`,
  `hm3_label_eligible`), every H-GEO row, the sensitivity rows, the event rows and the summaries. The candidate
  carries it (`look_keys`).
- **I5-5.** `testlook.claim` refuses only on rows of the claimed look (`LOOK_EXPERIMENTS` maps the legacy names),
  and while another look is claimed but not scored or aborted. Tests cover:
  - `M3/test_b` is claimable after `M3/test` is scored;
  - a second claim of either look is refused;
  - a legacy `microbe_test` row still blocks `M3/test`.
- **I5-6.**
  - `GOVERNING` adds round-3 deviations 03 to 05, the rulings of 03 and 04, and the original no-TabPFN ruling.
  - `stamp_rows` adds deviations 03 to 05 and the original ruling.
  - `testlook.verify_governing` checks every governing hash before the claim (called by the driver).
- **Info.**
  - `geo_look`'s docstring is corrected.
  - The GEO reserve route is recorded as descriptive and not predicted (amendment §7.4).
  - `collect_artifacts` refuses a listed artefact that does not exist, and a missing governing file is refused too.

**Tests:**
- `tests/test_microbe_i05.py` (new, 8), `test_microbe_event_maps.py` (5, with the new I5-3 test) and
  `test_microbe_testlook.py`: 20 passed.
- The scoring, prefit_look, dev06 and extra files: 32 passed (1253 s, final code).
- Fails-before uses the reviewer's copy of the `17109135a345` tree (all 43 files hash equal). The new tests were
  copied in and all 10 fail; see the closing block below.

**First NEON code-pin row `bc91f7f24588`** (23:35:51Z), registered before any lane restart. It is superseded; see the closing block.
- The D6-2 re-fit continues: P:timeout 37 of 57, every one bitwise.
- **Correction during testing.** The first end-to-end run found two faults in the GEO sensitivity, both fixed:
  - it read the GEO labels from the samples table, so it now takes the protected labels (`labels=`);
  - it used the name `refs`, which the B4 step had re-bound to one target, so it now uses
    `refs_by_target(mg, choice)`.

  Two intermediate NEON pins were registered only to keep the lanes running and are not for review:
  `bc91f7f24588` and `1aee8a9083b4`. The pin for the re-check is `8f8499946f6a`.

**Closing (written between the `date` readings 2026-12-09T00:35:07Z and 00:35:54Z).**
- **Pin for the re-check:** `8f8499946f6a`, registered 00:03:20Z. It covers 45 files, and every one matched the
  working tree when checked, immediately before the events-queue line stamped 00:24:35Z. The two pins before it only kept the lanes running.
- **Tests on the final code:**
  - i05, event_maps and testlook: 20 passed (255 s). A scratch run adds the two I5-5 behaviour checks below,
    for 22 passed.
  - ssb_scoring, prefit_look, dev06 and prefit_extra: 32 passed (1253 s).
- **Fails-before on `17109135a345`.** The scratch tree is the 43 pinned files plus the new tests. All 10 new tests
  fail:
  - I5-1 unit: no `time_match_sensitivity`.
  - I5-1/I5-4 end to end: no `sens_no_time_match` rows.
  - I5-2: no `check_event_maps`, and no `look_keys`.
  - I5-3: the old `score_events` returns only the list of event names. It has no status, Holm or claim step
    and no per-unit paired record.
  - I5-6: no `verify_governing`, and the governing list is short.
  - Info: no `collect_artifacts`.
  - I5-5 (two tests): each fails first on the refusal message. With no message match at all, the old `claim`
    still refuses `M3/test_b`, both after `M3/test` is scored and after a legacy `microbe_test` row ("registry
    already holds 1 M3 test rows — the test look was used"). The new code allows both.
- **Event run:** re-queued under `8f8499946f6a` at 00:24:35Z, waiting on the P chains 651782 and 651783. It counts
  only if this pin passes the re-check. The maps file waits for the verify.
- **D6-2 re-fit:** P:timeout 57 of 57 bitwise (done 00:03:18Z); P:reserve 18 of 57 bitwise, read just after the `date` reading 00:29:53Z.

### E68 — I-05 re-review PASS (`8f8499946f6a` stamped `d40b170f514d`, then withdrawn from the look); R-1 and the H-M3 crash; NEON pin `2c07deed365e` (written between the `date` readings 02:14:07Z and 02:14:28Z; corrected in E70, N-7)

**Lead messages (2026-12-09):**
- The re-review (`reviews/microbe_neon_i05_rereview_20261208.md`) is PASS on every item for `8f8499946f6a`. It is
  stamped, row `d40b170f514d`.
- `bc91f7f24588` FAILED (the GEO scorer crash) and must never be used for the look. `1aee8a9083b4` was an
  unreviewed stopgap. Units recorded under either count only because their fit modules are byte-identical to the
  stamped pins (lead diff against `17109135a345`).
- **No more stopgap pins.** While pinned files change, the lanes are paused at a pass boundary.
- The event run under `8f8499946f6a` may proceed; no hold is needed.
- **URGENT.** The reviewer found that `8f8499946f6a` can crash the primary H-M3 scoring (probes A–C, scratch
  `r1probe/test_r1_probe.py`). M3 had found the same fault while doing R-1 (below). **`8f8499946f6a` is not to be
  used for the look.**
- **Freeze order:** pre-fit closure → event run → maps file → candidate; each reported from command output. Before
  the freeze: a FULL look rehearsal on a synthetic test block built from development rows, with the edge cases.
- **Addition (probe D, scratch `r1probe/test_r1_probe_events.py`).** The event track has the same NaN fault.
  `EV.state_metrics` returns NaN on n = 0, so an event with no scorable test row stopped the event family after the
  earlier events' rows were written. The same R-1 rules apply to `score_events`, and the rehearsal must include an
  event with no scorable rows.

**The fault, in the I5-1 code of `8f8499946f6a`.**
- `seed_rule.time_match_sensitivity` returns a record without `r2` when a target has fewer than 10 labelled rows
  outside `chem_match == 'time'`. It runs for every grab target of both routes, including targets the main loop
  skipped.
- Both `microbe_final.score` and `geo_look.score` logged `value=rec.get("r2", nan)`, and `log_result` refuses NaN.
- **H-M3:** the error escaped `score` after the r2 rows and before `hm3_targets_passing` and
  `hm3_label_eligible`. GEO, the events and `mark_scored` never ran, and a rescore would be refused. The look would
  have been lost.
- **GEO:** partial rows were logged, then `geo_family_not_scored`, with no decision row.

**Fixes (pin `2c07deed365e`):**
1. **No NaN or non-finite row is ever logged.**
   - A sensitivity record without an estimate gets no row. It is listed on the family's decision row as
     `sensitivity_not_estimable`.
   - A confirmatory target without a finite R² gets no row either. It is listed on the decision row as
     `targets_not_logged`.
   - An event Brier or ΔBrier that is not finite is listed on the new event decision row as `rows_not_logged`.
2. **Every row of a family is computed and checked before the first is written** (`testlook.check_rows` and
   `log_family`). A row passes when it binds to the `log_result` signature, has a finite value, has `ci`/`n` that
   convert, and serialises (`json.dumps(..., default=str)`; a tuple dict key fails). This holds for H-M3, H-GEO
   (R-1: the sensitivity is computed with every other GEO result first) and the event family. The event family now
   always writes one decision row, `events_claims`, holding every claim and status.
3. **A descriptive analysis never stops a confirmatory family** (`testlook.descriptive_sensitivity`). Any failure
   of the sensitivity, or of its rows, is caught. It is recorded on the decision row as `sensitivity_failed`, and
   the family completes.
4. **`_excl_write` serialises before it creates the file**, so a write-once record can never be left half-written.
   `mark_scored` always marks the look: if the summary cannot be serialised, its error is written instead. By then
   every row is logged, and an unmarked look could be neither marked nor rescored.
5. The pin record names `bc91f7f24588` (FAILED; never for the look) and `1aee8a9083b4` (unreviewed stopgap) as
   superseded, with `8f8499946f6a`.

**Tests.** Each fails on `8f8499946f6a`, except where marked:
- `tests/test_microbe_ssb_scoring.py`:
  - per-family short-sensitivity tests: H-M3 (timeout `log_tp`, 12 labels with 4 outside the time match) and
    H-GEO (`log_ca`, the same);
  - the reviewer's probes A (reserve route almost entirely time-matched), B (reserve `log_doc` under 10 labels)
    and C (`do_sat`, 4 rows outside the time match);
  - R-1, a fault after the first GEO target: an unserialisable row of the second target leaves no GEO row, and a
    sensitivity fault leaves the family complete with the failure recorded.
- `tests/test_microbe_event_maps.py`:
  - the reviewer's probe D (E5b with no scorable test row after E4a);
  - a non-finite paired ΔBrier in the last comparator.
  In both, the status is recorded and `events_claims` is written.
- `tests/test_microbe_i05.py`: `log_family` (6 cases), `sensitivity_rows`, `descriptive_sensitivity`, the
  serialise-first `_excl_write`, and the `mark_scored` fallback.
- Results: 
  - On the final code, 87 passed. Run 1: i05, event_maps and ssb_scoring, with all 13 end-to-end tests: 35 passed
    (2912 s). Run 2: i05 (all, with the `mark_scored` test), probe D, testlook, prefit_look, dev06 and
    prefit_extra: 52 passed (126 s).
  - On `8f8499946f6a` (scratch `r1_before`: the pinned files plus the new tests), all 19 new tests fail, each for
    its own reason:
    - the helpers do not exist;
    - the old write-once file is left behind, and `mark_scored` raises on a tuple key;
    - `log_result` refuses NaN for `E5b_delta_brier_vs_train_prevalence`, `E5b_brier` (probe D) and
      `r2_sens_no_time_match` (H-M3 short, probes A and B);
    - GEO rows were logged before the fault (the row case);
    - no GEO decision row is written (the sensitivity fault, GEO short, probe C).

**Pause record (lead rule: no stopgap pins).**
- The lane launchers (SIGSTOP) were paused at a pass boundary, so their running jobs went on: 
  - launchers 651782, 651783, 1688757, 1688747, 1688748 and 1622958 were paused at 01:50:33Z;
  - the running jobs, P:reserve (3318 s), G (1694 s) and P:timeout (602 s), had passed their pin checks at start;
  - the files were installed at 01:50:33Z;
  - pin `2c07deed365e` was registered at 01:50:34Z: 45 files, all matching;
  - the launchers were resumed at 01:50:34Z.
  Between `8f8499946f6a` and `2c07deed365e` only the 7 look-path files changed. The event-run code, the maps writer
  and the fit modules are byte-identical..
- The files were installed byte-equal to the tested copy, ONE pin was registered and checked against every file,
  and the launchers were resumed.

**Next, before the freeze:**
- the pre-fit closure, the event run, the maps file and the candidate, in the lead's order;
- then the FULL look rehearsal (`scripts/eval/microbe_look_rehearsal.py`, sandbox, development rows only), with
  six scenarios:
  - base;
  - a grab target under 10 labels;
  - a confirmatory target with only 12 labels, so the baseline comparison and B4 run on 12 rows;
  - a route almost entirely time-matched;
  - a GEO target with 4 rows outside the time match;
  - an event without scorable rows.
  Every family's decision rows must be written in every scenario, then `mark_scored` must run.

**Also:**
- **D6-2 re-fit DONE.** All 114 units are bitwise equal to the archived states (max share of B-4: 0.0); P:timeout
  under `29a1496307bc`, P:reserve under `8f8499946f6a`. The G chain restarted at 01:22Z.
- **The rehearsal script** `scripts/eval/microbe_look_rehearsal.py` is in the repo and is NOT in the NEON pin. It is
  not part of the look, and its sha256 is logged with its rows. It needs the candidate (with the maps file), so it
  runs after the candidate.

### E69 — the freeze order after `2c07deed365e` (written between the `date` readings 02:14:28Z and 02:16:15Z; corrected in E70, N-7)

**Lead (2026-12-09).**
- `2c07deed365e` is with the reviewer for a quick-verify, with probes A–D. The rehearsal script stays outside the
  pin, sha-logged in each result row, unless the reviewer asks otherwise.
- **The order:**
  1. the verify;
  2. the maps file;
  3. the pre-fit closure;
  4. the candidate;
  5. the full six-scenario rehearsal, in which every scenario writes all four decision rows with no non-finite
     value;
  6. the freeze inputs, sent to the lead from command output.
- The event run before the closure is fine.

**Neither the event run nor the maps file needs any pre-fit output** (checked in the code):
- `events_microbe.py` reads the development design and the development LODO predictions
  (`runs/microbe/cv/lodo/<model>.parquet`).
- `microbe_event_maps.py` reads:
  - the development event run (`runs/microbe/events/events_dev_<M*>_lodo.json`);
  - `cv/lodo/tier0_best_choice.json`;
  - the registry's development results (the stronger genus model per event target);
  - the current candidate, for M*'s name and, as provenance only, its sha256.

**State, read between 02:14:28Z and 02:16:15Z:**
- The event run is running; it started at 02:13:35Z.
- P:reserve pre-fit is complete (361 of 361). P:timeout stood at 351 of 361 before its job 7.
- G:timeout is at 112 of 209 states, and its forests are still to run. It is the long pole: one chain, one slot,
  roughly 13–27 states per 1.75 h job.

### E70 — `2c07deed365e` PASS; the maps file; the lead's pre-freeze items R-a, R-b, N-4, N-6, N-7 (logged 2026-12-09T03:29:37Z)

**Lead (2026-12-09).**
- `2c07deed365e` PASSED its quick-verify (`reviews/microbe_neon_r1_verify_20261208.md`) and is stamped, row
  `d21c5c54e61a` (registry 03:26:54Z). Probes A–D fail on `8f8499946f6a` and pass on `2c07deed365e`.
- **Before the freeze:**
  - **R-a.** The rehearsal checks content. In `base` every status list is empty, with one r2 row per route and
    target with ≥ 10 labels. In each edge scenario, exactly the edited target is in the status lists.
  - **R-b.** The rehearsal records the code that ran: `TL.scoring_code_sha256()` at run time, refused if it
    differs from the candidate's, and a copy of the script in the work folder.
  - **N-4** (next pin). Every scoring module is imported before the claim, and the scoring-code hash is re-checked
    immediately before scoring, refused on mismatch. Both are tested.
  - **N-6.** State files record UTC with an offset.
  - **N-7.** Every time in the log comes from `date`. E67–E69 are corrected below.
  - **The look window.** From the claim to `mark_scored` the lead holds edits to shared files (`sentinel/`,
    `scripts/eval/`) for every workstream. M3 tells the lead 30 minutes before the claim.
- **Order:**
  1. the maps file;
  2. the pre-fit closure;
  3. the candidate;
  4. the next pin (N-4, N-6), with a quick-verify;
  5. the six-scenario rehearsal with R-a and R-b;
  6. the freeze inputs.

**Done.**
- **The development event run** ended rc=0 at 02:43:24Z (status line).
  - Seven events: E5b, E4a and E2c are inferential; E4a_t12, E1a_grab, E1_do5 and E3a_turb are descriptive.
  - Every climatology is the L2-logistic.
  - 217 rows under `microbe_events_dev`.
  - Output `runs/microbe/events/events_dev_ens_ridge_v4clr+xgb_v4clr_lodo.json`, sha256 `82d25602c51e…`.
- **Order step 1, the maps file,** was written once by `scripts/eval/microbe_event_maps.py` (`date` 03:28:31Z →
  03:28:34Z).
  - `docs/preregistration/microbe_event_maps.json`, sha256
    `2a03cddeadd404a455dacac17972214626838b7dd5f1da30365777617b938465`, 0444, row `62a6187faf5b`.
  - Every model it names (`context_ridge`, `global_mean`, `rf_clr`, `xgb_clr`, `xgb_clr_tuned`) is one of the
    candidate's comparators.

**N-7 corrections.** The bounds are the `date` readings around each write.
- E67 was written between 23:36:27Z and 23:39:42Z, and its closing block between 00:35:07Z and 00:35:54Z. It said
  23:40Z and 00:45Z.
- E68 was written between 02:14:07Z and 02:14:28Z. It said 02:20Z, then 02:15Z.
- E69 was written, and its state read, between 02:14:28Z and 02:16:15Z. It said 02:17Z.
- Inside E67: "at 00:30Z" becomes "read just after 00:29:53Z", and "at 00:24Z" becomes "checked immediately before
  the events-queue line of 00:24:35Z".
- From now on every time in the log or handoff is taken by `date` in the same command that writes it.

**M3 note on the order.** The N-4/N-6 pin changes the scoring code, so a candidate generated before it carries a
stale `scoring_code_sha256`, which R-b would refuse. The candidate is therefore regenerated after that pin's verify
and before the rehearsal.

### E71 — R-a and R-b in the rehearsal; N-4 and N-6 prepared; testlook.py is shared with the England pin (logged 2026-12-09T03:36:36Z)

**R-a and R-b** (`scripts/eval/microbe_look_rehearsal.py`, not pinned; sha256 `83a351c1cc0c810072fa3769d34ca10f7329fae00b4d40c3ebac57a3e4ad9680`, logged in every result
row).
- **R-a.** Each scenario now also passes `content_checks`:
  - exactly one r2 row for each route and target with at least 10 labels in the scenario's own tables, and for
    each GEO target with at least 10 labels;
  - every sensitivity row unless its target is listed, and every event row unless its event is listed;
  - each status list holds EXACTLY the scenario's edited target or route (all empty in `base`), with
    `targets_not_logged` and `sensitivity_failed` always empty.
  - The confirmatory-target and GEO-short scenarios keep 12 labels with only 4 outside the time match, so exactly
    their target appears.
  - A scorer that dropped every R² now fails.
- **R-b.**
  - `TL.scoring_code_sha256()` is taken at the start and at the end. The run is refused (SystemExit) unless the
    start hash equals the candidate's, and every scenario fails if the end hash differs.
  - The candidate must carry its `scoring_code_sha256` (no fallback).
  - A copy of the script is kept in the work folder.
  - Per scenario, the real registry gets `scenario_pass` (1/0) and `decision_rows_written`.

**N-4 and N-6, prepared and not installed** (scratch `n4_overlay`; changes `testlook.py` and
`microbe_final.py`; tests in `tests/test_microbe_testlook.py`).
- **N-4.**
  - `TL.preload_scoring_modules()` imports every `sentinel` module of the scoring import closure (41 modules,
    2.6 s in a clean interpreter). It never imports the TabPFN library or torch, which a test checks.
  - `microbe_final.main` calls it FIRST, before the freeze's hash check and before the claim.
  - `TL.recheck_scoring_code(fr)` runs immediately before `score` on both the claim and the rescore paths, and
    refuses on a mismatch with no scoring row.
- **N-6.** `claimed`, `saved`, `scored` and `aborted` are recorded as UTC with an offset (`TL._utc`).
- **Tests.** 5 new tests; testlook 12 passed on the new code. All 5 fail on `2c07deed365e` (scratch
  `n4_before`): there is no preload or recheck, and the times are naive local times. The full NEON suite is
  running on the scratch copy.
- **The candidate.** This pin changes the scoring-code hash, so the candidate must be (re)generated after it.
  Otherwise R-b refuses the rehearsal.

**Finding (M3): `sentinel/models/microbe/testlook.py` is in the ENGLAND pin `889ac6dba6e1`** (60 files; it
pinned `a8def2a45a31`).
- `testlook_ea.py` imports it (`TL._excl_write`). The NEON I-05 fixes changed it (`bc91f7f24588`, 23:35:51Z;
  then `2c07deed365e`), so the England pin has not matched since then. It is the only differing file.
- No England job is running. But `microbe_ea_prefit.py` refuses unless the latest `code_pin_ea` row matches, so
  the next England pin must re-pin `testlook.py`, after N-4 and N-6.
- I-08's two files (`feecbc87…`, `72e0e7f4…`) are unchanged.
- `testlook_ea.py` records the same naive local times (N-6), which belongs to the next England pin.
- (2026-12-09T03:37:26Z) The rehearsal script now calls the look's N-4 steps as the look does: `TL.preload_scoring_modules()`
  first, and `TL.recheck_scoring_code(fr)` before each `score`. It therefore runs only after the N-4/N-6 pin.
  Its sha256 is now `6bb7dd6128afc0a474ed721685d77761951549c09f412c89c9156efab19dab45`, which supersedes the one above; the run logs its own.

### E72 — NEON pin `0d9282d717af` (lead N-4, N-6) installed for the quick-verify (logged 2026-12-09T04:32:23Z)

**Lead (Decision 1).** Install the N-4/N-6 pin as soon as the full NEON suite passes, by the clean procedure. The
reviewer quick-verifies it while G finishes, including:
- the 5 new testlook tests failing on `2c07deed365e`;
- the 41-module pre-import;
- the pre-scoring hash re-check.
Then the closure, the candidate, the R-a/R-b rehearsal and the freeze inputs. From now on every edit is checked
against every pin that includes the file, and each pin it invalidates is flagged at the time.

**Tests.**
- The full NEON suite on the scratch copy `n4_overlay`: 76 passed (3325 s, ended by 04:31:53Z). It covered
  testlook, i05, event_maps, prefit_look, dev06, prefit_extra and ssb_scoring.
- Fails-before on `2c07deed365e` (scratch `n4_before`): all 5 new tests fail.

**Pins covering the four files** (`testlook.py`, `microbe_final.py`, `microbe_code_pin.py`,
`tests/test_microbe_testlook.py`), checked at 04:31:59Z:
- the NEON pin `2c07deed365e`, which matched and is superseded by this pin;
- **the England pin `889ac6dba6e1`, which lists `testlook.py` and is already stale (E71). FLAGGED: this
  install changes `testlook.py` again, and the next England pin re-pins it.**

**Install.**
- launchers 1688757, 1688747 and 1688748 (the G chain) were paused at 04:32:03Z;
- the only running job was G (5375 s old, past its pin check);
- the four files were installed at 04:32:03Z, byte-equal to the tested copy;
- pin **`0d9282d717af`** was registered at 04:32:04Z: 45 files, all matching. It supersedes `2c07deed365e`, with
  `8f8499946f6a`, `bc91f7f24588` and `1aee8a9083b4` named as before;
- the launchers were resumed at 04:32:05Z.
- Between `2c07deed365e` and `0d9282d717af` only those four files changed.

### E73 — England pin `82c9d633ba4f` (the shared testlook.py, N-6, Z-1 to Z-6) for the quick-verify (logged 2026-12-09T04:54:05Z)

**Lead (Decision 2).** A new England pin after N-4/N-6. It carries the changed `testlook.py` dependency, the N-6 UTC
fix in `testlook_ea.py`, and Z-1 to Z-6 of the England re-check (`reviews/microbe_ea_dev06_recheck_20261208.md`,
E65). Each item gets a test that fails on `889ac6dba6e1`. The same reviewer quick-verifies it. No England pre-fit
runs before it is stamped. The I-08 approval is unaffected.

**Changes** (scratch `ea_overlay`, built on the installed N-4/N-6 `testlook.py`):
- **N-6:** `testlook_ea.py` writes `claimed`, `aborted`, `saved` and `scored` as `TL._utc()`.
- **Z-1:** the `look_not_scored` row (`microbe_ea_final.score_failed`) carries `label_text`.
- **Z-4:** `microbe_ea/models.py` loses the dead `TabPFNState`, `_tabpfn_X`, `fit_tabpfn`,
  `tabpfn_features` and `predict_tabpfn`. `predict_any` refuses a TabPFN state by its name, before any state
  type. `tabpfn_pin.py` stays (deviations 05 §4).
- **Z-5:** the driver's docstring now says every prediction was made before the claim and that TabPFN is used
  nowhere.
- **Z-6:** `microbe_round3_deviations_06_lead_rulings.md` is in the England pin's file list.
- **Z-2 and Z-3** are tests only:
  - Z-2: the prediction script refuses TabPFN in the ids names, in a manifest unit, and for a GPU unit, before any
    prediction;
  - Z-3: the X-1 count test gains a "-inf" cell on a log10 head, which counts as labelled.
- `counts.py` and `microbe_ea_counts_only.py` are untouched (`72e0e7f4…`, `feecbc87…`).

**Tests.**
- All 119 England tests pass on the new code (1083 s).
- On `889ac6dba6e1` (scratch `ea_before`: the pinned 60 files, with `testlook.py` at `a8def2a45a31`), 7
  FAIL: N-6 (2), Z-1, Z-4, Z-5, Z-6, and the `dev06` refusal test, whose state is now refused by name.
- Z-2 (3 cases) and Z-3 PASS on `889ac6dba6e1`, because that code was already right; these are test gaps. They
  FAIL under the reviewer's own mutations, applied in scratch `ea_mut` only:
  - PD8 (the refusal removed): "the prediction step was reached";
  - RN2 (`count_cells` without the head): `B: 2 != 3`.

**Pins covering the edited files** (checked at the install): only the England pin `889ac6dba6e1`, superseded here.
No NEON or R3-A pin lists them. No lane was paused, because no running job checks these files.

**Install.**
- The seven files were installed at 04:53:42Z, byte-equal to the tested copy.
- England pin **`82c9d633ba4f`** was registered at 04:53:43Z: 61 files, all matching. It supersedes
  `889ac6dba6e1`, `962f5f4cc605` and `7fd106a8af3b`, and pins `testlook.py` at `798479180d8c` (the N-4/N-6
  version, as in the NEON pin `0d9282d717af`).
- The NEON pin `0d9282d717af` still matches all 45 of its files.

### E74 — NEON pin `0d9282d717af` PASS and stamped; the order to the freeze; one post-look item (logged 2026-12-09T04:55:01Z)

**Lead.**
- `0d9282d717af` (N-4/N-6) PASSED its quick-verify (`reviews/microbe_neon_n4_verify_20261209.md`) and is
  stamped, row `83bba4cc1218` (registry 04:54:14Z).
- The rehearsal script (`6bb7dd61…`), with R-a and R-b, is accepted, sha-logged. The England pin `82c9d633ba4f`
  is with the reviewer.
- **The order:**
  1. finish G, then the closure;
  2. the candidate, regenerated under `0d9282d717af`;
  3. the six-scenario rehearsal;
  4. the freeze inputs to the lead;
  5. 30 minutes' notice before the claim, for the edit hold on shared files.
- **Post-look item.** The dead TabPFN branches (`baselines.py:291`, `v4mr.py:385`) pull
  `chemtox.tabpfn_model` into the scoring closure, although TabPFN itself is never imported. They are removed at
  the first pin AFTER the NEON look, not before, because removing them now would change the scoring hash again.

**Closure mechanics** (`scripts/eval/microbe_prefit_close.py`).
- It takes every part's pre-fit lock, so it cannot start while the G job holds `G:timeout`.
- It builds its lists from a regenerated candidate probe, then checks coverage (R1), pins (R2) and training rows
  (R4), and rehearses every state (R3).
- Run order: first without `--close` (checks only, writes nothing), then `--close` once.

**State.** G:timeout stood at 137 of 209 at the end of its job 2 (04:34:52Z). Job 3 started at 04:34:52Z.

### E75 — England pin `82c9d633ba4f` PASS and stamped; E-1 to E-3 before the England FREEZE; a scoring-hash flag (logged 2026-12-09T05:14:14Z)

**Lead.**
- `82c9d633ba4f` PASSED (`reviews/microbe_ea_pin_verify_20261209.md`) and is stamped, row `ba0cc0fcbb15`
  (registry 05:12:13Z). It supersedes `889ac6dba6e1`. The England pre-fit may run under it or later, and I-08 is
  unaffected.
- **Before the England FREEZE,** in an England pin with tests and a quick-verify:
  - **E-1:** pre-import every England scoring module at the start, before the hash check and the claim. The edit
    hold applies during the England look too. England has no rescore path, so the pre-scoring hash re-check
    RECORDS a mismatch, in the look record and on the decision row, instead of refusing.
  - **E-2:** R-1-style validation. Every row of a family is computed and checked before the first is written, and
    no non-finite row is logged: it becomes a status entry on the decision row.
  - **E-3:** a `mark_scored` fallback that always marks the look, writing the error if the summary fails.
- The NEON order is unchanged.

**FLAG (M3, found while planning E-1 to E-3).** The scoring-code hashes are pins too, and `pin_impact.py` now
reports them.
- `sentinel/models/microbe/testlook_ea.py` is inside the NEON scoring hash, through `testlook.FROZEN_GLOBS`
  (`sentinel/models/microbe/*.py`; 68 files).
- The England pin install at 04:53:42Z changed it (N-6), so the NEON scoring hash moved after `0d9282d717af` was
  registered.
- No recorded NEON hash was invalidated: the candidate will be regenerated after the closure and records the hash
  then. I did not flag this at the time; my check covered code-pin rows only.
- **From the NEON candidate to the NEON look, no file in the NEON scoring set may change.**
- E-1 to E-3 will therefore be built ONLY in `scripts/eval/microbe_ea_final.py` (England driver; England hash only)
  and its tests. `testlook_ea.py` and `testlook.py` stay untouched.

### E76 — England pin `59cf14484b09` (lead E-1, E-2, E-3) for the quick-verify (logged 2026-12-09T05:33:30Z)

**Changes.** Only `scripts/eval/microbe_ea_final.py` (the England driver) and its tests, plus the pin script's
text. These sit in the England scoring hash and pin only; NOT in the NEON scoring hash or the NEON pin (E75).
- **E-1.**
  - `preload_scoring_modules()` imports every `sentinel` module of the import closure of
    `testlook_ea.ENTRY_POINTS`. It never imports the TabPFN library or torch (tested in a clean interpreter).
  - `main` calls it right after the `python -I` check, before `load_freeze`'s hash check and before the claim.
  - Immediately before scoring, `recheck_scoring_code(fr)` records {freeze, now, match} as
    `fr["_scoring_code_recheck"]`. It is written to RESULTS.json and SCORED.json (the summary) and onto the
    decision row `h3_added_claims` (via the facts), and onto `look_not_scored` if scoring fails. A mismatch is
    RECORDED, never refused.
  - The lead's edit hold covers the England look too (docstring).
- **E-2.** `log_rows` builds every row and checks it (`testlook.check_rows`) before the first is written.
  - A non-finite value is never logged; it is listed in `rows_not_logged` on `h3_added_claims`.
  - A part whose rows cannot be built or checked logs none; it is listed in `parts_not_logged`, with a
    `part_not_scored` row.
  - The decision row is always written, and RESULTS.json is serialised with `default=str`.
- **E-3.** `mark_scored_always` marks the look scored. If the summary cannot be serialised, its error is written
  instead (`_excl_write` serialises before it creates the file). It is used by `main` and `score_failed`.

**Tests.**
- All England tests pass on the new code: 123 (843 s).
- The 4 new tests all fail on `82c9d633ba4f` (scratch `ea2_before`):
  - E-1 preload: not there;
  - E-1 order and record: no preload;
  - E-2: `KeyError: 'vs'` after the first rows were written, i.e. a partial look;
  - E-3: no fallback.
- One existing test (`e11`) stubs `score(fr, look)`, so the re-check travels in the freeze record rather than as
  an argument.

**Pins covering the edited files:** the England code pin `82c9d633ba4f` (superseded) and the England scoring hash
(no England FREEZE yet, so nothing recorded is invalidated). No NEON pin or hash, no R3-A pin.

**Install.** The three files were installed at 05:33:14Z, byte-equal to the tested copy. England pin
**`59cf14484b09`** was registered at 05:33:15Z: 61 files, all matching. It supersedes `82c9d633ba4f`. The NEON
pin `0d9282d717af` still matches. I-08's files are unchanged.

### E77 — England pin `3f283c380f95` (E-1 re-verify: the re-check never raises); NEON refusal path; the wider edit hold (logged 2026-12-09T05:56:06Z)

**Fault (reviewer, `59cf14484b09`).** `main` ran the pre-scoring re-check after the seal and outside the try that
calls `score_failed`. If the hash could not be computed (a closure file deleted, or left unparseable mid-edit), the
look died with no score, no `look_not_scored` row and no SCORED.json. England has no rescore path.

**Fix.**
- `recheck_scoring_code` never raises. It returns `{freeze, now: None, match: False, error: "<type>: <message>"}`,
  which reaches RESULTS.json, SCORED.json and the decision row as a recorded mismatch.
- The call now sits inside the same try as `score`, so any failure there routes to `score_failed` and
  `mark_scored_always`.

**Tests.**
- All England tests pass on the fix: 126 (915 s). The reviewer's probe (`eaprobe/test_e1_recheck_probe.py`, 2
  cases) also passes there.
- Adopted as tests: the probe (2 cases) and a unit test that the re-check never raises.
- On `59cf14484b09` (scratch `ea3_before`): the 3 new tests and the reviewer's probe as written (2 cases) all
  fail. Total: 5 failed.

**Install.** `microbe_ea_final.py`, `microbe_ea_code_pin.py` and `tests/test_microbe_ea_final.py` were installed at
05:55:37Z. England pin **`3f283c380f95`** was registered at 05:55:39Z: 61 files, all matching. It supersedes
`59cf14484b09`.
- Pins touched: the England code pin and the England scoring hash. The driver is not in the NEON scoring set.
- The pin landed BEFORE the NEON candidate, which is not yet written (G is still running).
- The NEON pin `0d9282d717af` still matches.

**NEON refusal path** (answer to the lead). A NEON re-check refusal does NOT route to a failure record or to
`mark_scored`. This is by design.
- In `microbe_final.main`, `TL.recheck_scoring_code(fr)` runs after the seal, outside any try. On a mismatch it
  raises ProtectedDataError. A hash that cannot be computed raises the raw error (e.g. SyntaxError).
- Either way the look is left sealed and unscored. No scoring row, no SCORED.json, only the setup rows
  `look_claimed` and `predictions_sealed`.
- That keeps `--rescore-from-saved` open (`assert_no_scoring_rows` ignores the setup metrics) once the files are
  restored. Marking the look scored would close the rescore for good.
- What is missing is an audit record of the refusal. A refusal row would have to be a setup metric, which means a
  change to `testlook.py` (NEON scoring set) and a new NEON pin BEFORE the candidate. Left to the lead.

**Wider edit hold (lead).** All 68 NEON scoring files and all 57 England scoring files are frozen from the moment the
NEON candidate is written until BOTH looks are scored.
- `pin_impact.py` flags any file in either set.
- While the marker `sentinel_runs/microbe/round3/EDIT_HOLD_ACTIVE` exists, it refuses (exit 3). M3 creates the
  marker when it writes the candidate.

### E78 — the NEON refusal audit row: NEON pin `52334f124db3` with England re-pin `028af755c1c1`, in one step (logged 2026-12-09T07:07:16Z)

**Lead.**
- Yes to the audit row, as a NEON pin before the candidate. England pin `3f283c380f95` PASSED and is stamped,
  row `ef8d1ef3cbfb`.
- Any edit to `testlook.py` needs a matching England re-pin in the same step. Both land before the NEON
  candidate.

**Change** (`testlook.py` and the one call in `microbe_final.main`).
- `recheck_scoring_code(freeze, root, look)` refuses on a mismatch AND on a hash that cannot be computed. Before
  that it was a raw error, e.g. SyntaxError.
- With `look` it first writes one `scoring_refused` row. It holds the reason (`mismatch` / `hash error`),
  expected, actual and error.
- `scoring_refused` joins `SETUP_METRICS`, so `assert_no_scoring_rows` ignores it and `--rescore-from-saved`
  stays open. There is no scoring row and no `mark_scored`.
- A failed audit write never stops the refusal.
- England keeps its own `SETUP_METRICS`, so its guard is unchanged.
- **Why not a NEON-only file:** the metric must be in `testlook.SETUP_METRICS` for the rescore guard to ignore it,
  so `testlook.py` had to change.

**Tests** (`tests/test_microbe_testlook.py`).
- A mismatch, and an unparseable entry-point file: each writes one audit row, keeps the look sealed and unscored,
  writes no SCORED.json, and `assert_no_scoring_rows` passes.
- A failed audit write still refuses.
- The N-4 driver test now also checks the audit row and that `mark_scored` is never called.
- On `0d9282d717af` all 5 fail (scratch `ra_before`).
- On the new code, NEON and England-look tests: 139 passed (4082 s): testlook, i05, event_maps, prefit_look, dev06,
  prefit_extra, ea_testlook, ea_final, ssb_scoring.

**Install, one step.**
- The G launchers were paused at the boundary; the one running G job was past its check.
- The four NEON files were installed at 07:06:59Z, and NEON pin **`52334f124db3`** was registered at 07:06:59Z: 45
  files, all matching. It supersedes `0d9282d717af`.
- The launchers were resumed at 07:07:00Z.
- Then the England pin script was installed, and England pin **`028af755c1c1`** was registered at 07:07:02Z: 61
  files, all matching. It supersedes `3f283c380f95`.
- Both pin `testlook.py` at `80d828ca76a4`. No edit hold was active, because no candidate exists yet. G stood at
  148 of 209.

### E79 — `52334f124db3` and `028af755c1c1` PASS and are stamped; the scoring hashes are set (logged 2026-12-09T07:32:31Z)

**Lead.**
- NEON `52334f124db3` and England `028af755c1c1` PASSED (`reviews/microbe_neon_refusal_row_verify_20261209.md`)
  and are stamped, row `83e32ddba4e0`. They supersede `0d9282d717af` and `3f283c380f95`.
- **The scoring hashes are NEON `0aa7c626…` and England `201aa7d1…`.** M3 confirmed both from
  `testlook.scoring_code_sha256()` and `testlook_ea.scoring_code_sha256()` at 2026-12-09T07:32:31Z.
- No more pins on either scoring set until both looks are scored, unless a review finds a blocker.
- **The order:**
  1. G;
  2. the closure;
  3. the NEON candidate under `52334f124db3`, raising
     `sentinel_runs/microbe/round3/EDIT_HOLD_ACTIVE` at that moment;
  4. the six-scenario rehearsal;
  5. the freeze inputs to the lead.

**Candidate step (to run).**
- Check both hashes still read `0aa7c626…` and `201aa7d1…`; if either differs, stop and report.
- Write the candidate and touch the marker in the same command. Record the candidate's `scoring_code_sha256`
  (must be `0aa7c626…`) and its `code_pin_row` (must be `52334f124db3`).

**State.** G:timeout stood at 148 of 209 at its last job end; job 4 started at 06:18:38Z.

### E80 — resume after the stop of 2026-12-09: G stopped on the disk guard; hashes intact (logged 2026-12-14T09:07:20Z)

**From command output, at 2026-12-14T09:07:20Z.**
- **G:timeout main phase: DONE** (209 of 209; status line 2026-12-09T12:19:49Z).
- **G:timeout forest phase: STOPPED by the disk guard.** After job 4 (2026-12-09T18:40:05Z, 257 of 323 states) the
  chain wrote "lane G:timeout stopped: 70 GB free". The guard refuses when free − 6 GB margin < 65 GB. The launcher
  then ended rc=3 "without completion" (18:40:29Z).
  - **66 forest states remain** (`context_rf` and `rf_clr_tuned` family). Their states average 35–45 MB, so about
    3 GB is still to write.
- **Scoring hashes: exactly as stamped.**
  - NEON `0aa7c626ad4cd62ed5e250432fcd93e4e806b5535376f22b469fba4629d82dd3`.
  - England `201aa7d187435c7531abfca525abca9060f20c37bb5476e3abf1fc1523095344`.
  - Pin rows `52334f124db3` (45 files) and `028af755c1c1` (61 files) both match the tree.
- **Host:** load 0.06. Free disk was 63 GB. Deleting M3's own scratch code copies (test logs kept under scratch
  `m3_logs/`) brought it to 64 GB.

**Not relaunched.** At 64 GB the stamped rule stops M3 jobs (below 65 GB), and the chain's own guard needs 71 GB.
Finishing G would take free space to about 61 GB, one above the floor. More lanes would not help: the pre-fit runs
one process per part (flock), and G:timeout is the only unfinished part.

**Needs the lead:** either free disk to about 75 GB, or a ruling to run the last 66 forest states (~3 GB) below 65 GB.

### E81 — G forest relaunched under the lead's 61 GB floor (logged 2026-12-14T09:09:40Z)

**Lead ruling (2026-12-14).** The last 66 G forest states (about 3 GB) run under a floor of 61 GB free, stopping at a
state boundary below it. This applies to G only; the 65 GB guard stays for everything else. The lead freed space to
66 GB.

**Launcher.** `sentinel_runs/microbe/round3/g_forest_61.sh` is a new file; `prefit_chain.sh` is unchanged.
- It runs the same job as the chain's forest phase (`microbe_prefit.py --part G:timeout`, no skip list), under the
  stamped pin `52334f124db3`, which the job checks at its start.
- Jobs are 0.5 h. Free space is checked before each job, and every 20 s by a watchdog that stops the job if it falls
  below 61 GB. A stopped job loses only its unit in progress.
- Load rule as before: start below 60, stop above 80.

**State.** Started 2026-12-14T09:08:33Z at 66 GB free, from 257 of 323 states. Status lines go to
`prefit_G_timeout_forest.status`.
- (2026-12-14T16:59:55Z) **G:timeout forest COMPLETE** (323 of 323) at 2026-12-14T16:58:25Z, after 25 jobs of g_forest_61.sh; free disk 70 GB at the end (status line and df). Next: the closure, checks only.
- (2026-12-14T17:08:51Z) Closure checks-only run (`microbe_prefit_close.py`, no --close) started at about 16:59:50Z, nice 10, timeout 7000 s; log `sentinel_runs/microbe/round3/prefit_close_check.log`.

### E82 — the closure checks-only run hit the 2 h cap; nothing written (logged 2026-12-14T18:56:59Z)

- `microbe_prefit_close.py` (checks only) ran from about 16:59:50Z and was stopped by its `timeout 7000`: rc=124 at
  2026-12-14T18:56:36Z.
- Its log is empty. stdout was block-buffered to a file, and the script prints only at the end. So there is no
  progress record, and nothing was written: checks-only writes nothing, and no `PREFIT_CLOSED.json` exists.
- The time goes on R3, `prefit_look.rehearse`. One process reloads every pinned state of every part and predicts its
  own domain's development rows, sequentially, at 4 threads. The host 5-min load was 47–61 during the run.
- The closure is one atomic job: it holds every part's lock, and it writes the rehearsal table and the closed record
  once. It cannot be split under the 2 h job rule.

**Needs the lead:** a one-off longer cap for the closure, or another way through.
- (2026-12-14T18:58:26Z) **Lead option A approved:** `--close` ONCE with a one-off 6 h CPU cap, unbuffered, a progress line every 50
  states, 4 threads, nice 10, 61 GB floor. The 6 h CPU cap also covers `check_before_claim` and the six-scenario
  rehearsal; GPU segments stay ≤ 2 h.
  - **Checked from the code before launch:** every check raises before the first write. That covers
    `check_coverage`, `check_pins`, `check_training_rows`, and `rehearse`, which raises PrefitCheckError on any
    load, predict or OOF-bound fault. `probe_freeze` writes nothing, and the rehearsal table and the closed record are
    written only after all of them return. So a failure leaves the same clean state as checks-only.
  - **Launched 2026-12-14T18:58:01Z** at 68 GB free: `round3/prefit_close_6h.sh`, then `prefit_close_progress.py`,
    which runs `microbe_prefit_close.py --close` unchanged. Progress comes from counting calls to the two state
    loaders in memory; no pinned file is edited.
  - Log `round3/prefit_close.log`; status `round3/prefit_close.status`. The output is logged as E83 when it ends.

### E83 — the NEON pre-fit is CLOSED (logged 2026-12-14T21:05:25Z)

**From command output.** `round3/prefit_close.status`: begun 2026-12-14T18:58:01Z at 68 GB free; **end rc=0 at
2026-12-14T21:05:03Z**, 67 GB free. Run once, under the 6 h cap; the floor was never reached.
- **Coverage (R1):** 1577 units checked across six parts: G:timeout, P:reserve and P:timeout, each plus its extra
  part.
- **Pins (R2):** the units' code-pin rows are `0d9282d717af`, `17109135a345`, `1aee8a9083b4`, `22a0c568f5a6`,
  `29a1496307bc`, `2c07deed365e`, `42b79eca904d`, `52334f124db3`, `7d6c562847bd`, `8f8499946f6a`,
  `9366f8852a47`, `cdd7cd0b6970` and `fdc37cc47896`. Their fit modules match the current files. `bc91f7f24588`
  is not among them.
- **Rehearsal (R3):** 1577 units and 585,630 values, in 7572 s.
  - Max |diff| vs the development OOF: 2.86e-05; max 44,032 float32 ulps; at most 0.468 of the B-4 bound.
  - No OOF gaps.
  - Libraries: python 3.11.17, numpy 2.2.6, pandas 2.3.3, scipy 1.17.1, sklearn 1.9.1, xgboost 3.2.0.
- **Written once (0444, 21:04:34Z):** `sentinel_runs/microbe/prefit/PREFIT_CLOSED.json`, sha256
  `52e6361c5613aea3b1bc01899f75d3eb7ef75bf4e9ffefef71175c0a65753749`, registry row **`ea661a5b8b81`**; and
  `prefit_rehearsal.parquet`.

**Next:** check both hashes still read `0aa7c626…` and `201aa7d1…`. Then write the candidate under
`52334f124db3` and raise EDIT_HOLD_ACTIVE in the same command.

### E84 — the NEON freeze candidate is written under `52334f124db3`; EDIT_HOLD_ACTIVE raised (logged 2026-12-14T21:06:09Z)

- **Hashes checked first, in the same command:** NEON `0aa7c626ad4c…82dd3` and England `201aa7d18743…95344`, both
  as stamped.
- **Hold raised at 2026-12-14T21:05:40Z:** `sentinel_runs/microbe/round3/EDIT_HOLD_ACTIVE`. From here, none of the
  68 NEON or 57 England scoring files may change until both looks are scored; `pin_impact.py` exits 3.
- **Candidate** (`microbe_freeze_candidate_v2.py`, rc=0, by 21:05:47Z):
  `docs/preregistration/FREEZE_microbe_candidate.json`, sha256
  `b49315287f6775ce9396596b6548fe90869939c7d795f06c37a10dfc2ba5d90f`.
  - `scoring_code_sha256` = `0aa7c626…` and `prefit.code_pin_row` = `52334f124db3`.
  - The closed pre-fit record is pinned (`52e6361c…`), and so is the maps file (`2a03cdde…`).
  - `label_text` is present.
  - M\* = `ens_ridge_v4clr+xgb_v4clr` (lodo, mean R² 0.325); M\*_GEO = `xgb_v4mr` (lodo, 0.3758).
  - **pending** holds lead items only: the independent review of the GEO extension (ruling I-05), and the git commit
    and public push before the freeze.
- **Next:** the six-scenario rehearsal under the 6 h CPU cap, with a 65 GB disk watchdog (the 61 GB floor was for G
  only).
