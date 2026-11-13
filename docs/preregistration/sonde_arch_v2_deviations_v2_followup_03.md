# SENTINEL-Sonde (M1) architecture-v2 package — follow-up 03: the memory allowance from two measurements; the batch-size comparison; the file of record; the reorder's measured result

Written by the M1 workstream, 2026-11-13 14:22 EST (time from `date` in the command that wrote this file). Third dated,
append-only follow-up to the package `docs/preregistration/sonde_arch_v2_deviations_v2.md` (sha256
`a534fc7517ea3ff078068a7c2ed11f2bc16c152b28be950195af61d9ce75b657`, 0444), follow-up 01 (`e3e1bb5c…`, 0444) and
follow-up 02 (`43c1aa1918296e7a442432b8a50e3ba27a86cbceb24945ded9208fda823c5832`, 0444), all three stamped by the
lead's row `783c8a26cdff` (`code_sha256 820b5258c9bd2a8da2367a306220e56fa9e6325a5c4449c478915db7992b6e35`); none
of them is edited. §5 carries the complete code list after this follow-up (the guard reads the latest matching file's
block); the lead pins this file by a new stamp row carrying the sha256 of all four files and the `code_sha256` of §5.
Lead rulings applied: the three rulings of 2026-11-13 on the measurement (§1, §2, §3 below).

**Infrastructure only, as in follow-up 02.** This file changes three constants of `sentinel/models/sonde_v2/
gpu_entry.py` (which card a job may enter and the memory figure it stops on), their test, and nothing else: no model,
no data, no metric, no row set, no driver logic.


## 1. The measurement under the pinned code (follow-up 02's authorised process)

Process 5 (pid 3497933), 2026-11-13, stamp row `783c8a26cdff`, `sonde_v2_step1.py --phase hf` with training
`DONE`: launched 00:41:54 (cards 0, 1, 5 passing the three tests of amended rule 7); cube 00:43:21; product
00:48:13 (`pp 232be7b72e73`, the fifth identical build); tensors and record; **card entry 00:49:34 (GPU 0; entry
9,700 = 8,200 + 1,500 as pinned); first allocation 00:49:36**; re-prediction of the 272,439 held-out rows at the
training batch size (256) complete 00:51:34; exit 0; lock released. Peak reserved by PID: **2,461 MiB**.

**The reorder's measured result.** Two seconds between taking the card and the first allocation, against about
eight minutes before (process 1: lock 08:08:27, first allocation 08:16:20). That eight-minute window is where the
three launches of 2026-11-12 (processes 1-3, follow-up 02 §1) were lost to another user's scheduler taking the card
during the CPU build; it no longer exists.

**The process peak under the pinned code** is therefore set by training: `TRAINING_PEAK_MIB` 4,609 (process 4,
flat over epochs 2-11) against `PREDICTION_PEAK_MIB` 2,461 (process 5; 8,167 before the batch-size fix of
follow-up 02 §2(d), a 70 % reduction).


## 2. The batch-size comparison (authorised 2026-11-13; standalone, no file written)

The byte-identity test that follow-up 02 §5 required of the re-prediction **failed**: `pred_hf.npz` before
`9a13f5c2440a52a4f2472bc2422a169f110147eab75b29308bc377bfd39b2738` (74,043,046 bytes, process 4, bs 1,024),
after `c248f4be59a3fdc7e10b18605c32bc8c329971c651327689720ead823d596201` (74,043,866 bytes, process 5, bs 256).
The npz's zip entries carry fixed timestamps (1980-01-01), so the 820 bytes are compressed content of `q`: the
arrays differ. Identical between the two: rows (272,439), sites (208), `si`/`ti`, `pp_sha256`, the finite/NaN
counts per variable (temperature 271,175 rows, DO 96,036) and quantile monotonicity.

**An error of the workstream, recorded:** the before-file was hashed but not preserved, so the magnitude of that
difference could not be measured from what existed; the after-file is preserved (`pred_hf_bs256_process5.npz`,
`c248f4be…`) and the lead authorised one standalone comparison to re-create the measurement.

**The comparison** (`compare_predict_bs.py`; pid 3643849, GPU 0, 2026-11-13 14:09:39-14:20:54 EST, card held from 14:15:20; loads `best.pt`,
rebuilds the HF phase's tensors and held-out rows through the stamped driver module, predicts the 272,439 rows at
bs 1,024 and twice at bs 256 on the GPU, writes nothing):

```text
14:15:19 build done in 5.7 min; 272439 held-out rows; pp 232be7b72e73
14:15:20 [gpu_entry] sonde_v2_step1_hf_bs_compare: GPU 0 (entry 9700 MiB free = allowance 8200 + headroom 1500; measured peak 8167 MiB × 1.0)
14:17:08 bs1024: (272439, 3, 2, 19) in 105 s, peak reserved 5884 MiB, sha256 ab9b7d8af0d795de, finite 94772 rows all-finite
14:18:54 bs256_a: (272439, 3, 2, 19) in 106 s, peak reserved 5884 MiB, sha256 ad3dfd7e98d3d483, finite 94772 rows all-finite
14:20:52 bs256_b: (272439, 3, 2, 19) in 118 s, peak reserved 1526 MiB, sha256 ad3dfd7e98d3d483, finite 94772 rows all-finite
14:20:53 bs1024 vs bs256 (run a): NaN pattern identical True; exact equal False; max abs 1.144e-05; max rel 3.030e-02; mean abs 1.744e-07; cells differing 4682783 of 20931027; cells with abs > 1e-4: 0; abs > 1e-3: 0; abs > 1e-2: 0
14:20:53 bs256 run a vs run b (run-to-run): NaN pattern identical True; exact equal True; max abs 0.000e+00; max rel 0.000e+00; mean abs 0.000e+00; cells differing 0 of 20931027; cells with abs > 1e-4: 0; abs > 1e-3: 0; abs > 1e-2: 0
14:20:54 bs1024 vs bs256 (run b): NaN pattern identical True; exact equal False; max abs 1.144e-05; max rel 3.030e-02; mean abs 1.744e-07; cells differing 4682783 of 20931027; cells with abs > 1e-4: 0; abs > 1e-3: 0; abs > 1e-2: 0
14:20:54   temp_c_mean h3: max abs 1.144e-05 over 5152325 rows; median of |q50 diff| 0.000e+00
14:20:54   temp_c_mean h5: max abs 1.144e-05 over 5152325 rows; median of |q50 diff| 0.000e+00
14:20:54   temp_c_mean h7: max abs 1.144e-05 over 5152325 rows; median of |q50 diff| 0.000e+00
14:20:54   do_mgl_mean h3: max abs 3.815e-06 over 1824684 rows; median of |q50 diff| 0.000e+00
14:20:54   do_mgl_mean h5: max abs 3.815e-06 over 1824684 rows; median of |q50 diff| 0.000e+00
14:20:54   do_mgl_mean h7: max abs 3.815e-06 over 1824684 rows; median of |q50 diff| 0.000e+00
```

(The 'peak reserved' of passes 2 and 3 is NOT a measurement of the bs-256 peak: the script reset the peak counter before predict's cache release, so those values start at the cache left by the previous pass; the bs-256 peak of record is process 5's 2,461 MiB by PID in a clean process. The 'max rel' is the ratio against max(|value|, 1e-6) and is set by a near-zero cell; the absolute figures are the comparison.)

**Reading.** Rounding, not a change of output. Across bs 1,024 and bs 256 the NaN patterns are identical; 4,682,783 of 20,931,027 finite cells differ and NONE by more than 1.144e-05 °C (temperature) or 3.815e-06 mg/L (DO), mean 1.7e-07 — float32 rounding from batch-size-dependent GPU kernel selection, below anything a CRPS or a quantile score can register; the median change of the median quantile is 0 for every variable and horizon. At bs 256 two runs are bit-identical (exact equality, 0 differing cells): the pinned code is deterministic. So the batch-size fix of follow-up 02 changed no number in any sense a score can see, and predictions are per row and batch-size independent to float32 rounding on the GPU — the claim the fix rested on, now measured. The bs-1,024 pass in a process with no training cache reserved 5,884 MiB (6,839 MiB by PID; the ~950 MiB difference is the CUDA context, which max_memory_reserved excludes and the external watch includes; the 1,500 MiB headroom covers that gap).


## 3. The file of record (lead ruling 2 of 2026-11-13)

`sentinel_runs/sonde/v2_step1/pred_hf.npz` of record is the one written by process 5 at 00:51:34 on 2026-11-13,
sha256 `c248f4be59a3fdc7e10b18605c32bc8c329971c651327689720ead823d596201`: the output of the code as stamped
(row `783c8a26cdff`). The earlier file (`9a13f5c2…`, process 4, 2026-11-12 17:33:05) was produced by the superseded
`predict` default (bs 1,024) and no longer exists; the `eval` phase had not run, so nothing downstream depended on
it. A reader comparing hashes against follow-up 02 §1 or the workstream's reports of 2026-11-12 finds the change
here: same rows, same model (`best.pt` of epoch 7, unchanged), same product; the arrays differ as §2 measures.


## 4. The allowance (lead ruling 3 of 2026-11-13): 4,609 × 1.1 → 5,100; entry 6,600 MiB free

`MEASURED_PEAK_MIB = max(TRAINING_PEAK_MIB 4609, PREDICTION_PEAK_MIB 2461) = 4609`. `GROWTH_FACTOR = 1.1` is a
judgement, not a measurement, and it is a judgement about one thing: 4,609 is flat and reproducible (4,607 in
process 1, 4,609 in process 4) but it comes from ONE configuration (C1, step 1), and the allowance has to survive
CV, where the site count differs and the allocator history will not be the same; batch memory itself does not
depend on the site count. `ALLOWANCE_MIB` = 5,069.9 rounded up to 100 = **5,100**; `HEADROOM_MIB` 1,500 (the standing
rule); **`ENTRY_FREE_MIB` = 6,600 MiB free**. Worked checks (asserted by test, 11,019 MiB cards): an empty card
passes with 4,414 MiB of headroom; 9,048 free (GPU 0 on the morning of 2026-11-12) passes with 2,448; a neighbour
of up to 4,419 MiB is admitted; the other user's ~6,200 MiB steady jobs are refused. The cost of 1.1 over 1.0 is
400 MiB of admissible neighbour. `PREDICTION_PEAK_BS1024_MIB` 8,167 is recorded in the module and not used.
**Revised from the first complete CV run** (its `peak_reserved_mib` history), from a number.

Both checks of follow-up 02 §2(c) (every training epoch, every prediction pass) now run against 5,100 MiB.


## 5. Code list after this follow-up

Two files changed against the stamped state (row `783c8a26cdff`); the other 20 are byte-identical:

| File | sha256 stamped (`783c8a26cdff`) | sha256 now | numstat |
|---|---|---|---|
| `sentinel/models/sonde_v2/gpu_entry.py` | `870f420c27847711674e9ef8bc2965ab6903e23fb3b9c7b284a2c3ab17cdb496` | `0852c56aa763e507496e7014686d50689eac6cca8c335f68b7831522d5017e1b` | +23 -19 |
| `tests/test_sonde_v2.py` | `2c24940bdcd67ea2b00b3d04bc1af2c204840eba578f1bd094be80ae8418ca13` | `95279c81f5d090de29adc2036318791dded11614d53375ab50b48208f620a93f` | +7 -5 |

Suite on exactly these files, CPU only, `OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=4`, one suite at a time, in the
scratch copy in which the change was developed: 67 passed, 0 failed, rc 0 (372 s).

<!-- CODE-SHA256-BEGIN -->
```
9b660f8f70c4cf40d6beb8e592f79093c019fe96591bb5506400bee4a944d88f  scripts/train/sonde_v2_counts.py
1077a839b89736d6d23a1ac3ccf7d84fb5b5bc485d4c233e721628dfc8ee3d66  scripts/train/sonde_v2_cv.py
193f0439f742eecf50c984028f6a72188168b74d116f0144dcaf591eb8814f50  scripts/train/sonde_v2_gbm_timing.py
bd885d4761a3a89939e4df27ee21d6b6fe84a636e0f7a5fc202e5cde06c3a95f  scripts/train/sonde_v2_smoke.py
baef381be2d212ed0e610bec5f05143001585ef0e56da097cfa54470e7f05704  scripts/train/sonde_v2_step1.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  sentinel/models/sonde_v2/__init__.py
47f79a1142ad133c635adbee2cac4544e0d5a59ce3f21c3f63bf6373905d33e3  sentinel/models/sonde_v2/chronos_cov.py
a54fa37eeea1a8d969740e439a35f49b468c2ccd07cc09d4c26aa0c59e841d3a  sentinel/models/sonde_v2/data_v2.py
b2079072b81b995d4ac4e1c6b7c43ea48b702c24a810d1611d3f8ad5c038d3df  sentinel/models/sonde_v2/declared.py
83963935baaf03d80d5a8669d9e9abbc3d255e973075b31250a32bde2fcdd497  sentinel/models/sonde_v2/ensemble.py
2ce2ca461d4cdb58618f7b3dbfe27a5e8bc414747f4889249e94491591c2d3e9  sentinel/models/sonde_v2/gbm_nwp.py
392d03da0d447d8b46d19b45484c75958ff65a4694b114bdc3da59220c1f9c91  sentinel/models/sonde_v2/gbm_resume.py
0852c56aa763e507496e7014686d50689eac6cca8c335f68b7831522d5017e1b  sentinel/models/sonde_v2/gpu_entry.py
a76fd98bbf624d833ab1b58cf9703ac9b87d28e79328b2c384107cdf9036a58b  sentinel/models/sonde_v2/hourly.py
15e3bb7c12e6eed85481d54108b827ab822c6826e88d3094f01e0352d5190254  sentinel/models/sonde_v2/nets.py
922881b06b2477ee1a2494c524b72366f0db5aa5bf8d49d4f386bc7bbe8d3834  sentinel/models/sonde_v2/nwp.py
21c84591183c4624560cd546a9ae693e260e597dadc33505cb1eb781feffb8fb  sentinel/models/sonde_v2/parity.py
e46ca5116af51a49826bdfe44ece765369cebdfe99367e3b0345d0429d34b36c  sentinel/models/sonde_v2/physics_features.py
cf34b936dd1b2eb3460517f56afffb29c1386a5980514d157bac12d8e2add605  sentinel/models/sonde_v2/prep.py
d881f63e9df252e5f8bc2727869573c3509218fb8d9c313d39ec137e69b25d5f  sentinel/models/sonde_v2/products.py
d08b084a3a5517510b1909d8ada0d3368bddce92e2fc434aa302170d0a0f2781  sentinel/models/sonde_v2/train_v2.py
95279c81f5d090de29adc2036318791dded11614d53375ab50b48208f620a93f  tests/test_sonde_v2.py
```
<!-- CODE-SHA256-END -->

`code_sha256` = `12bf70d85d17d44c518d5bb13574d09e3beb6ea2ef8b60b197b6f170882a1f4a` = sha256 of the UTF-8 text of the 22 lines above (`<sha256>`, two spaces, `<path>`,
sorted by path, joined by a single line feed, no line feed after the last line; `parity.py:77`), recomputed as
`parity.code_snapshot_sha256()` when this file was written. The sha256 of this file cannot be written inside it and
is sent to the lead with the path.


## 6. State and what follows

HF phase of step 1 complete (follow-up 02 §1; file of record §3). GPU time of this workstream to date: ~11 min
(process 1) + ~21 min (process 4) + ~2 min (process 5) + the comparison of §2 (~6 min). The step-1
GBM comparator (12.1 GPU-h upper bound, G-7) and the `eval` phase wait for the lead's word after this file is
stamped. No fit, row or result was produced by the work recorded here.
