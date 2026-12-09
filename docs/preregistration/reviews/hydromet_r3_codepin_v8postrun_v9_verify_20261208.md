# M6 SENTINEL-Hydro round 3: v8 post-run checks and code-pin v9 verification (2026-12-08)

**Reviewer.** Independent and read-only (P3-1).
- I edited nothing except this file, wrote no registry row and fit nothing.
- I read no England value.
- Every Python run followed the CPU rule: 4 threads, `nice -n 15`, one job at a time, and `CUDA_VISIBLE_DEVICES=""` wherever torch computed anything.

**Timing.** Every time, hash, count and result below is copied from command output: `date`, `ls`, `stat`, `sha256sum`, registry timestamps or script output. This file was written after `date` returned **18:39:41 EST**.

## Verdicts

| # | Item | Verdict |
|---|---|---|
| 1 | Pc-Q stability check, row `2bdb7a5f3842` | **PASS** |
| 2 | Pc-Q re-mark: status row `7f93856f7d8e`, written by the unpinned `rows_counted_v3.py` | **PASS**, with condition C-1 |
| 3 | k_max reconciliation, 1.93 against 1.506 | **PASS**. No scored-path cell has k > 2; the bitwise claim stands as worded |
| 4 | v9 (a): C1-B stable step and six-fold bitwise re-prediction, row `278fedc5360a` | **PASS** |
| 5 | v9: range test down to θ = 10⁻³, which the frozen step fails | **PASS** for the integration (Tw); see E-1 |
| 6 | v9 (b): CUDA-graph equivalence on two batches, row `6f05216bffa0` | **PASS** (note N-1) |
| 7 | v9 (c): diff against v8 confined to the 6 new files and their purpose | **PASS** |

**E-1, blocking for England only.** C1-B's diel amplitude is multiplied by θ^−a4, and the stable step does not touch it.
- At θ = 10⁻³, a registered C1-B checkpoint gives d7 ≈ 2,559 °C with the v9 step.
- d7 is a scored endpoint.
- No US prediction and no K2 input is affected (§5).

**Conditions.**
- **C-1.** Pin `rows_counted_v3.py` at sha256 `ce613904…` in the next entry, and name it in the lead's stamp, before K2 counts row `7f93856f7d8e` (§2).
- **C-2.** The next entry must ensure that any C1-B training under the stable step does not nest the pinned runner's `fast_integrators` block inside `installed()`. Otherwise training silently uses the frozen step (§6).

**For K2.** Items 1–4 and 6–7 clear K2's inputs, subject to C-1 and the lead's stamps.

---

## 1. Stability check: PASS

**Record and row.**
- Record: `gates/pcq_stability_check.json`.
  - `ls` time 18:22:49.216.
  - sha256 `fbf69dbf1906f8fe5bb4f5e0ecf9a68faa454e58f08e10bc551d1503e5a03c94`.
- Row `2bdb7a5f3842`, registry timestamp 23:22:49 UTC (checked 18:24:07):
  - current, value 0;
  - `all_ok` true, `c_frozen_fails_in_folds` 6, `final_cells_out_of_range` 0;
  - its `record_sha256` equals the file.
- Pins (18:36:32):
  - Script sha256 `0a1466456c2fef5e…` is the same in v8, v9 and on disk.
  - So is the module `r3/a2sq_stable.py` (`96bb621dcae88e53…`).
  - Every fold's `integrator.json` records the pinned module sha256 and entry row `b8906e315273` (18:22:42).

**Entry.**
- The check takes the latest entry (`PINS.verify_entry(None)`, line 68). At 18:22:49 the latest entry was v9 (`569174653ad8`), so the record and row name v9, while the runs used v8.
- This is valid: v9 pins all 181 v8 files unchanged (my diff, 17:57:21).

**Per fold.** Sources:
- My own reads of each fold's `stability_diag.json`, `integrator.json` and `pred_*.npz`, and of both runs' `train_info.json` (18:22:42 and 18:38:09). The donor comparison is `donor_compare.py` (17:17:55, 17:47:56, 17:50:05, 18:02:32, 18:38:09).
- Each value matches the record's per-fold entry (read 18:24:07).

| Fold | (a) max \|stable − frozen\| on stable prefixes | (b) integrator: out of range / non-finite / max °C | Final tw and d7 (scored + ES): out of range / max °C | (c) frozen: out of range / max °C | Candidates, donors (frozen = stable) | Calib-NSE median equal | Q̂ sha256 equal | es_J_T frozen → stable |
|---|---|---|---|---|---|---|---|---|
| R1 | 0.0 | 0 / 0 / 36.79 | 0 / 34.2 | 15,560 / 8,472.4 | 969, 958 | yes | yes | 0.86211 → 0.07529 |
| R2 | 0.0 | 0 / 0 / 39.45 | 0 / 33.7 | 35 / 79.8 | 929, 920 | yes | yes | 0.07997 → 0.07997 |
| R3 | 0.0 | 0 / 0 / 39.86 | 0 / 35.0 | 2,478 / 258.5 | 1,106, 1,094 | yes | yes | 0.09936 → 0.0937 |
| R4 | 0.0 | 0 / 0 / 38.07 | 0 / 35.8 | 15,433 / 1,913.7 | 946, 934 | yes | yes | 0.17766 → 0.0862 |
| R5 | 0.0 | 0 / 0 / 38.07 | 0 / 35.5 | 28,191 / 5,930.5 | 1,079, 1,067 | yes | yes | 0.11741 → 0.05043 |
| R6 | 0.0 | 0 / 0 / 36.51 | 0 / 33.6 | 32,952 / 2,662.4 | 843, 839 | yes | yes | 0.15206 → 0.15201 |

**Results against the four checks.**
- (a) is 0.0 in every fold.
- (b) The stable integrator's maxima are 36.51–39.86 °C, with no cell out of range or non-finite. No final cell is out of range; final maxima are 33.6–35.8 °C.
- (c) The frozen step fails in 6 of 6 folds.
- The donor counts equal the frozen run's in all six folds, and so do the candidate counts and the calibration-NSE median. My comparison checks counts, not donor identities.

**Fold R2 predictions (17:14:44).** I compared the archived frozen predictions with the stable ones:
- Scored: they differ at 12 of 313 sites, tw max |diff| 4.70 °C.
- Early-stopping: they differ at 1 of 86 sites, max 0.19 °C.
- The NaN pattern is identical.

## 2. Pc-Q re-mark: PASS, with condition C-1

**Why the pinned v2 refused.** I reproduced both refusals with read-only runs of v2 without `--register` (18:26:49–18:27:22).
- **`--entry-row b8906e315273`:** "entry row b8906e315273 missing, superseded or not an M6 code-pin row". v9's row `569174653ad8` supersedes it.
- **`--entry-row 569174653ad8`:** "pcq R1_northeast: 2 current rows (exactly 1 required)".
  - The pinned `hydromet_r3_supersede_pcq.py` wrote supersede markers at 16:31:35 (e.g. `b79075726afc`). They have metric `superseded_unstable_integration` and artifacts in `loro/_superseded/pcq_frozen_v6`.
  - They share the experiment `M6R3/loro_dev_v1` and the model `pcq.<fold>_s0` with the result rows, and nothing supersedes them.
  - At 18:28:02 the registry holds 6 current `superseded_unstable_integration` rows and 6 current `es_J_T` rows for Pc-Q.
  - Even with the marker problem gone, the pcq rows are under v8, so this entry would still be refused at line 119.

**Correction to my v8 verify.** Its line 85 lists "exactly one current `pcq.<fold>_s0` per fold under v8" as a refusal condition of v2. I did not check that condition against the marker rows written by the same entry's supersede script. As a result, v2 could never pass after `--apply`. M6 found this when v2 refused.

**v3.**
- `scripts/eval/hydromet_r3_rows_counted_v3.py`, `ls` time 18:24:33.123.
- sha256 `ce613904101003b29130033bbea31bb825efdaaa3b25ae8d567f976921796ee7`.
- No entry v1–v9 names it (grep, 18:25:39). Its docstring says it will be pinned in the next entry.

The diff from v2 (18:25:39) makes exactly three logic changes. Every other refusal is unchanged: the C1 row, the stamps, the stability row's value, `all_ok`, currency and record sha256, the old status row being superseded, each fold's `pre_review`, entry, fold and seed, the artifacts, and Q̂ = C1's.
1. **Superseded entry row.** It is accepted only if the latest entry pins every one of its files with the same sha256. The latest entry comes from `PINS.verify_entry(None)`, which verifies its own files. Otherwise v3 refuses and lists the files.
2. **Stability row.** It may be under a different entry only if that entry pins every file of the rows' entry unchanged.
3. **Marker rows.** Each fold's current rows are filtered to `metric == "es_J_T"`, which excludes the `superseded_*` markers.

**Assessment: the logic is sound.**
- Change 1 is the substantive guarantee: the code that wrote the rows is unchanged and still pinned.
- v3 does not check that the latest entry descends from the given one. The file-by-file sha256 condition makes that immaterial.
- For v8 → v9 all 181 files are carried: the record's `files_carried` is 181, matching my diff at 17:57:21.

**Result.**
- A read-only v3 run (18:27:22) counts the same six rows. The record's `ls` time stayed 18:25:09.
- Checks at 18:28:02:
  - Status row `7f93856f7d8e` (23:25:09 UTC) is current, with value 6.
  - The record `gates/rows_counted_pcq_stable.json` has sha256 `7c24c19405e2ef2e45426dba3dc96e7146b7d41fc6794a5a187014aa7be08fe9`, equal to the row's `record_sha256`.
  - The script sha256 is the same in the row, the record and on disk. The row's `counted_rows` equal the record's.
  - C1 row `01ab280d2773` is current, `all_ok`, value 6, and its record sha256 matches.
  - Stamps `cd4a2c6b23c2` and `cce7eb26de8b` are current lead stamps.
  - `668ef0932b0f` supersedes the old status row `56af72d137a7`.

| Fold | Counted row | Registry time (UTC) | DONE `ls`/`stat` time (EST) | Is the stable re-run row |
|---|---|---|---|---|
| R1 | `5acf9ea08a2b` | 22:17:50 | 17:17:50 | yes |
| R2 | `1fb53f0461df` | 22:14:22 | 17:14:22 | yes |
| R3 | `76bbe729ccf1` | 22:49:54 | 17:49:54 | yes |
| R4 | `62a25fd77a34` | 22:47:40 | 17:47:40 | yes |
| R5 | `50a19d857514` | 23:02:25 | 18:02:25 | yes |
| R6 | `b73511c6b88a` | 23:22:32 | 18:22:32 | yes |

Every counted row passes each of the following:
- metric `es_J_T`, `pre_review` true and entry row `b8906e315273`;
- es_J_T is the same in the record, the row and `train_info.json`;
- the `pred_scored.npz` sha256 equals disk;
- the Q̂ sha256 equals the C1-checked one and `train_info.json`;
- the artifact directory is `loro/pcq/<fold>/s0`.

**Effect on K2.**
- The pinned K2 script (`2df74455878760c0…`, unchanged from v8 to v9) loads `loro/<model>/<fold>/s0/pred_scored.npz` by path (lines 45 and 66). It selects no registry rows, so the markers, whose artifacts are in `_superseded`, cannot reach it.
- The counted record pins the six Pc-Q `pred_scored.npz` sha256, and all six equal disk at 18:28:02. I recommend re-checking those six immediately before K2 runs.

**C-1.** Row `7f93856f7d8e` was written by unpinned code. Before K2 counts it:
- pin `rows_counted_v3.py` at sha256 `ce613904101003b2…` in the next entry, as its docstring states;
- name it in the lead's stamp.

The precedent is the C1 check: row first, pin in the next entry.

## 3. k_max, 1.93 against 1.506: PASS

**Which cell set gave 1.93.** My first margin run (`c1b_margin.py`, scratchpad) measured k = a3·θ^−a4 using each fold's registered C1-B parameters and Q̂.
- **Days:** frame days 365 onward (`theta[idx][:, 365:]`), which is the windowed predictor's first kept day. The frame has T = 5,844 days.
- **Site sets:** scored sites, early-stopping sites, and **fit sites of the kinds `final_sonde` and `lever_usgs`**.

Its maximum, 1.9325, is in the third set, fold R3. That set has 1,671 sites: 1,295 `final_sonde` and 376 `lever_usgs` (18:37:54).
- Fit sites are training sites, so **1.93 is not on the scored path**.
- In the same run the scored maximum was 1.4675 (R6) and the ES maximum 1.5062 (R6). No site exceeded 2 in any set (18:07:58).

**The scored path.** My second run (`c1b_margin_alldays.py`) covers every scored and ES site on every frame day. That includes days 0–364, which the first window integrates before its first kept day. Results (18:28:02):

| Set | k max | Fold | Sites above 2 | Site-folds |
|---|---|---|---|---|
| Scored | 1.4675 | R6 | 0 | 1,625 |
| ES | 1.5062 | R6 | 0 | 1,380 |

M6's proof 1 measures the same cells on the GPU in float32: maximum 1.506191372871399, 0 cells above 2 (18:07:03). The maximum is the same.

**Conclusion.**
- No cell on the scored path has k > 2, so the stable step is the frozen step on every one of them.
- The bitwise claim stands as worded, and proof 1 confirms it directly (§4.4).

**Wording to correct.**
- The ruling (`d701cd1a5fce`) reads 1.93 as the "maximum k" on the US LORO-dev inputs.
- My v8 verify (line 103) says the measurement covered "all six folds' fit, early-stopping and scored sites, on every predicted day".
- Exactly: scored and ES sites, on all days, with maximum 1.506; and `final_sonde`/`lever_usgs` fit sites on days 365 onward, with maximum 1.93.
- Not measured: the `grab` fit sites (2,523 in fold R3) and fit-site days 0–364. These are training cells only. They matter only if C1-B is trained again, and then the training should use the stable step (C-2).

## 4. Code-pin v9

### 4.1 Entry and diff against v8 (item 7): PASS

- Entry file: `ls` time 17:57:01.228, sha256 `12d8c788c6d4c348445d59d9024cc8f70dca4d582517753dcd67a142075f53aa`.
- Row `569174653ad8` (22:57:01 UTC): supersedes `b8906e315273`, `pre_review` true, `entry_sha256` equals the file (17:57:21).
- 187 files, none differing from disk.
- v8 → v9: 0 files changed, 0 removed, 6 added (17:57:21). All six predate the entry:

| Added file | `ls` time | Purpose |
|---|---|---|
| `docs/preregistration/hydromet_round3_lead_ruling_c1b_stable_20261208.md` | 16:34:05 | The ruling |
| `sentinel/hydromet_sota/r3/a2s_stable_c1.py` (`0d7e0d58ae2f4e77…`) | 16:37:07 | The stable step: torch, eager and CUDA-graphed |
| `tests/test_hydromet_r3_a2s_stable_c1.py` (`c975389f2e25608a…`) | 16:37:46 | Unit tests and ruling test 2 |
| `scripts/eval/hydromet_r3_c1b_stable_repredict.py` (`35f51971362c6d94…`) | 16:38:24 | Proof 1 |
| `scripts/eval/hydromet_r3_fast_stable_equivalence.py` (`f4272ec2cf66832c…`) | 16:39:20 | Proof 3 |
| `scripts/data/hydromet_r3_code_pins_v9.py` | 16:39:48 | Entry builder. It refuses if any v8 file changed, and adds the module to the fit-path closure |

Spot re-check at 18:36:32: the following have the same sha256 in v8, v9 and on disk:
- the stability script, `a2sq_stable.py`, `rows_counted_v2.py` and the supersede script;
- K2, the C1-B runner `hydromet_r3_loro_b.py`, `r3/fast.py` and `r3/a2s.py`.

### 4.2 The module

I re-read the pinned module at 17:57:27.
- It is torch only. It computes k = a3·θ^−a4 with the frozen clamp.
- It takes the frozen explicit update. Where k > 2 it replaces that update with E + (Tw − E)·exp(−k), using `torch.where`, with no host sync and no data-dependent branch. Then it applies `relu`.
- `installed()`:
  - swaps only `r3.a2s.air2stream_q_simulate`;
  - refuses to install over a non-frozen function;
  - restores the frozen function in `finally`.
- `_fast` replays a CUDA graph only on CUDA, with grad enabled and `tw0` None. Otherwise it runs the eager form, so all prediction is eager.

### 4.3 Tests, and the range test (item 5): PASS for the integration

Run under the CPU rule, 17:57:44–17:57:52:
- 12 passed: 5 in the v9 file and 7 in v8's.
- 1 skipped: the GPU test, because `SENTINEL_GPU_TESTS` was unset. I ran CPU only; proof 3 covers this on the GPU.

**The range test.** θ = 10⁻³ on days 300–379 for every second site, with a4 = 1.22.
- The stable output is finite and within [0, 45] °C.
- The frozen output has more than 100 cells that are non-finite or above 45 °C.
- The test checks `simulate` only, which is Tw (see E-1).

### 4.4 Proof 1, bitwise re-prediction (item 4): PASS

**Record and row** (checked 18:07:03; sha256 from 18:36:32):
- Record `gates/c1b_stable_bitwise.json`: `ls` time 18:06:39.094, sha256 `7051b5425281150accac3a704bf64739fa7db738b56ec45e5e616b4570743cd7`.
- Row `278fedc5360a` (23:06:39 UTC): value 0, `pass` true; its record sha256 equals the file.
- The script, module and entry sha256 equal the v9 pins.

**Code** (read 18:28:34–18:28:36). For each fold:
- The Q̂ is sha-checked, and its site order checked.
- θ comes from `SG.theta_from_qhat`, and the registered `best.pt` is loaded.
- Scored and ES sites are re-predicted with `predict_windowed`: once with the frozen step (control) and once inside `installed()`.
- Each of tw, dmax, d7 and amp is compared with the registered `pred_scored.npz` and `pred_es.npz` by dtype and raw bytes: 16 comparisons per fold.
- k comes from `k_stats` on every scored and ES site on every frame day.

**Result.**
- 0 arrays differ, for the stable re-prediction and for the control. Each fold's 16 flags are all true.
- Each `best.pt` sha256 in the record equals the file.
- k is at most 1.506191372871399, with 0 cells above 2:

| Fold | R1 | R2 | R3 | R4 | R5 | R6 |
|---|---|---|---|---|---|---|
| k_max | 1.4424 | 1.4417 | 1.3355 | 0.8834 | 1.0596 | 1.5062 |
| Cells | 2,740,836 | 2,331,756 | 1,928,520 | 3,407,052 | 3,342,768 | 3,810,288 |

The bitwise control also shows that the script rebuilt the original inputs exactly.

### 4.5 Proof 3, CUDA-graph equivalence (item 6): PASS

**Record and row** (checked 18:01:25):
- Record `smoke/fast_stable_equivalence.json`: `ls` time 17:57:57.040, sha256 `b3fd54191c7ff4952360b5c21fed2c234ffe293403a94b337faa4002c468f356`.
- Row `6f05216bffa0` (22:57:57 UTC): value 1; its record sha256 equals the file.
- The script, module and entry sha256 equal the v9 pins. GPU 1.

**Code** (read 18:28:50 and 18:29:08):
- Two identical C1-B models, one eager and one graphed, each with its own Adam optimiser.
- Batch 2 multiplies θ by 10⁻² on days 400–459 for every second site.
- `pass` (lines 179–183) requires all of:
  - loss, outputs and gradients matching on both batches;
  - parameters equal after the Adam step;
  - inputs and eager outputs differing between the batches;
  - cells with k > 2 in the replayed batch;
  - exactly one cached graph.

**Result.**

| Measure | Batch 1 (capture) | Batch 2 (replay, low flow) |
|---|---|---|
| Loss, eager = graphed | 1.6861076354980469 | 10.84028148651123 |
| Worst relative difference, outputs and 15 gradient tensors | 0.0 | 0.0 |
| Cells with k > 2 | 711 | 8,538 |
| k max | 7.68 | 5,225.8 |

- Parameters were equal after the Adam step, the inputs differed, and exactly 1 graph was cached.
- The eager outputs differed between batches: tw 69.8, dmax 1,215.5, d7 502.7, amp 1,163.0.
- Speed: graphed stable 0.1276 s/step, against K1's limit of 0.3; eager stable 1.0222 s/step.

**N-1, minor, record only.**
- The warm-up call for the graphed-frozen timing passes the label `graphed_frozen`, but `step()` tests `mode == "frozen_graphed"` (line 118). That warm-up therefore ran the eager stable step, and the first timed frozen step included the FAST capture.
- So the 0.7317 s/step for the graphed frozen step is not a warm figure.
- The graphed-stable figure is warm, because its graph was captured earlier, and `pass` does not depend on speed.

## 5. E-1: C1-B's diel amplitude is not bounded by the stable step (blocking for England)

**Code.**
- `r3/a2s.py:109`: `inv_delta = θ^−a4`, with θ clamped at 10⁻³.
- `:63–65`: `a = softplus(·) × inv_delta`. The DielHead docstring states it as "A_t = softplus(…) / δ_t".
- `:111`: `dmax = tw + amp`. `:112`: `d7 = trailing7(dmax)`.
- K2's J_T scores `temp_c_7dadm`, which is d7 (`r3/k2.py:10,20`).

**Not affected.**
- The free head passes `None` (`:139`).
- Pc-Q's d7 is the trailing mean of Tw plus a monthly offset (`baselines.py:94–96, 458–462`). `Air2StreamQ` overrides only `predict_full` (`physics.py:140, 210`), so Pc-Q's d7 is bounded once its Tw is.

**Demonstration (18:00:59, CPU).**
- Model: the registered C1-B checkpoint `loro/c1_B/R3_midwest_greatlakes/s0/best.pt`.
- Inputs, all synthetic (no pool row, no England value):
  - 64 sites with standard-normal statics, over 730 days;
  - air temperature 12 + 12·sin + noise, drange 9, cloud 0.7;
  - θ = 1, except θ = 10⁻³ on days 500–529.
- a4 max 1.219, k max 1,707.1.

| Step | Tw max | amp max | dmax max | d7 max |
|---|---|---|---|---|
| Frozen | 37,014.3 | 2,540.8 | 38,283.8 | 20,288.1 |
| Stable (v9) | **32.6** | **2,540.8** | **2,560.4** | **2,558.9** |

v9 bounds Tw but not dmax or d7. Proof 3's own record shows the same path: in batch 2, the eager amp differs from batch 1's by 1,163.0 and dmax by 1,215.5.

**US and K2 are not affected.**
- On every US scored and ES cell, θ^−a4 ≤ 3.6796 (my all-days record, 18:38:09).
- The registered US predictions are bitwise reproduced (§4.4).

**Correction to my v8 verify.**
- Its line 97 notes that "the diel amplitude is also multiplied by g", and line 111 proposed an amplitude and prediction-range check.
- But the alternative it offered at line 112, "adopt the stable step", did not say that this leaves the amplitude factor in place. The ruling adopted that alternative.

**Required before any England number from C1-B or C2.**
- A lead ruling is needed.
- The factor is the model's equation, not a numerical step, so any bound changes the model and must be pre-registered.

Options for the lead, which I do not choose:
- (i) Bound the factor at 3.68 or above. That leaves every registered US scored and ES prediction bitwise unchanged, which a proof-1-style re-prediction can show.
- (ii) Extend the ruling's optional item 4 to a counts-only England audit: site-days with θ^−a4 above the US maximum, from Q̂ and C1-B's parameters, using no temperature value.
- (iii) Make C1-B's and C2's d7 descriptive in England wherever the factor exceeds the US range.

## 6. C-2: nesting `fast_integrators` inside `installed()` bypasses the stable step

**Code.**
- `r3/fast.py:109–114` swaps `r3.a2s.air2stream_q_simulate` without checking that it is the frozen function.
- `a2s_stable_c1.installed()` refuses only in the reverse order, when FAST is already active.
- The pinned runner trains inside `with FAST.fast_integrators(a.arm == "c1")` (`hydromet_r3_loro_b.py:189–191`).

**Demonstration (18:29:50, CPU, no data).**
- Inside `installed(fast=True)`, the name resolves to `a2s_stable_c1._fast`.
- With the runner's FAST block nested inside, it resolves to `fast._fast_a2s_q`, the graphed frozen step. Nothing reports the swap.
- After each block it is restored. The reverse order raises `RuntimeError`.

**Consequence.** A wrapper that trains C1-B, or C2's C1-B, by running the pinned runner inside `installed(fast=True)` would train with the frozen step but predict with the stable one.

**Scope and requirement.**
- v9 contains no training wrapper.
- The condition applies to the next entry: any C1-B training under the stable step must show, by a test, that the training forward calls `a2s_stable_c1`'s function.
- Either of these would do: assert the name at the first step, or use a new module whose graphed frozen path refuses when the name is not the frozen function. No pinned file needs editing.

## 7. Corrections to my earlier files

| v8 verify line | What it said | Correction |
|---|---|---|
| 85 | Exactly one current `pcq.<fold>_s0` per fold is required | The supersede markers make two per fold; v2 could never pass (§2) |
| 103 | The margin covered all fit, early-stopping and scored sites, on every predicted day | Fit sites of two kinds only, days 365 onward (§3) |
| 112 | Adopting the stable step alone was offered as an option | It did not carry the amplitude caveat (§5) |
