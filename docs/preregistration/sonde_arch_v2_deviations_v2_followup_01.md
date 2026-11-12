# SENTINEL-Sonde (M1) architecture-v2 package — follow-up 01: F03-1 fixed before any fit; F03-2 guards; F03-3 and F-4 readings

Written by the M1 workstream, 2026-11-12 05:52 EST (time from `date` in the command that wrote this file). This file is a dated,
append-only follow-up to the package `docs/preregistration/sonde_arch_v2_deviations_v2.md` (sha256
`a534fc7517ea3ff078068a7c2ed11f2bc16c152b28be950195af61d9ce75b657`, mode 0444, 1,523 lines — unchanged, not edited).
It is named so that it matches the guard's glob `sonde_arch_v2_deviations_v2*.md` and sorts after the package: the
runtime guard (`parity.py:81-92`, `:95-121`) reads the `CODE-SHA256` block of every matching file in name order, a
later file overriding an earlier one, and requires each to be read-only. §5 below therefore carries the complete code
list; the lead pins this file and the package together in ONE stamp row (`extra.sha256` of both files and
`extra.code_sha256` of §5).

It implements the lead's rulings F-1, F-2 and F-3 (`docs/preregistration/sonde_arch_v2_f03_lead_rulings.md`, sha256
`e240cf726c239ac7845775ae855a948475f9a83399ec0fd3469e721e846c4ce2`, 0444) and F-4
(`docs/preregistration/sonde_arch_v2_f03_lead_rulings_addendum_01.md`, sha256
`efd519a861af65d1800ed3d630f6001f9380efd50271423eff4959edacd41731`, 0444) on the independent narrow re-review of the
F-03 fix (`review.md` sha256 `f0ee3f324455cc3f6064b68a90c13a5ccb8e3365e4c9922bfff3c20b3053607e`, `review.json` sha256
`e887b7d7226ce8958075c82a2b76d53513e032ae3470c291cd1302eae26e5289`, verdict `stamp_with_lead_rulings`), all three
hashes recomputed from disk when this file was written. Where this file and the package differ, the package is the
stamped text and this file is the record of what was found wrong with it and what was done; where this file and a
lead ruling differ, the ruling wins.

**Nothing has been fitted.** When this file was written there was no `sentinel_runs/sonde/v2_step1` and no
`sentinel_runs/sonde/v2_cv`; the registry (82,340 rows, scanned on the parsed `experiment` field) held 0 rows of
`sonde_arch_v2/step1`, `cv`, `declaration`, `cv_folds`, `gbm_cv_budget` and `gbm_gpu_hours`, 1 row of
`sonde_arch_v2/f03_blanked_inputs` (the counts row `757f077897e3`), 7 of `sonde_arch_v2/gefs_pilot` and 1 of
`sonde/prereg_snapshot` (the amendment stamp). Every change below is a pre-fit correction and retracts no result.


## 1. F03-1 — the F-03 fix closed four paths and left one; the one was found by independent review and is fixed before any fit (ruling F-1)

**What the F-03 fix did and did not reach.** The ruled leak — a variable's reference-window mean/sd, estimated partly
from val-block observations, entering a fit input of other variables — was closed on the four named paths: the GBM
fit, early-stopping and forecast tables (`gbm_nwp.py:314-315, :383`), the network batch (`data_v2.py` `batch`), the
Chronos per-row omission (`chronos_cov.py:68-83`) and the two pooled scale floors (`gbm_nwp.py:270-273`,
`data_v2.py` `_clean_floor`). It left ONE cross-site constant untouched: `V2Tensors` handed the frozen tensor builder
a `frozen` dict holding only `floor`, so the per-variable static standardisation `static_stats["m_<v>"]` and
`["logs_<v>"]` — mean and sd across sites of the per-site climatological level and log scale — was computed by the
frozen code (`sonde/lstm.py:155-166`) over every fit site-variable with a climatology, including those whose 730-day
window ends inside the val block. The reviewer demonstrated it (review §1): +3.0 on ONLY the val-block observations
inside one such window moved `m_do_mgl_mean` from (10.3156, 0.3332) to (10.5867, 0.4072), `logs_do_mgl_mean` from
(0.6286, 0.05) to (0.6847, 0.1187), and site 4's standardised static inputs on train-block fit rows from −0.4206 to
−1.0100 and from −0.1198 to −0.5227. The workstream did not find this; the independent review did. The comment at
the former `data_v2.py:83-84` ("no val-block observation enters a cross-site constant") was false.

**The lead's ruling** (F-1): fix, not disclose — the same bright line as F-03, and the val block is what selects.

**The fix** (all in `sentinel/models/sonde_v2/data_v2.py`; `sonde/lstm.py` not edited, sha256
`ce5c5734dd60de2ebee3edd9636e795ac0b1492ada51e40a5475437812a2cb55` before and after):

- (a) Mechanism. The frozen code already honours the extension point: `lstm.py:146` reads
  `fz = (frozen or {}).get("static_stats")` and, when it is present, takes EVERY static key from it (`lstm.py:148,
  :161`: `lat`, `lon`, `elev_m`, `log_drain_area_km2`, `sc_*`, `m_<v>`, `logs_<v>`); `frozen_stats()` already returns
  the same dict for inference. `V2Tensors.__init__` now computes the complete dict in a new static method
  `_clean_static_stats(data, src, roles, variables, floor)` and passes `frozen = {"floor": ..., "static_stats": ...}`
  (the mechanism already used for `floor`).
- (b) Predicate. `m_<v>` / `logs_<v>` are computed over the statistics sites whose window for v satisfies the existing
  `prep.window_ends_in_train_block` (`prep.py:274-283`); no second predicate was written. The per-site level and
  scale use the frozen formulas (`lstm.py:106-110`, same `floor`), and the pooled mean/sd use the frozen rule
  (`lstm.py:162-164`: sd ≥ 0.05, unit scale below 3 sites). The non-climatological statics use the frozen formula over
  the statistics sites (`lstm.py:149-150`). Equivalence check: on the base synthetic cube, where every site-variable
  with a climatology has a train-block window, the new dict equals the frozen code's own `static_stats` key for key
  with exact float equality (14 keys); in the step-1 build (train block only) `clean == has_clim`, so step-1 constants
  are those of the unfixed code, as the review already noted for the floors.
- (c) Pooled exclusion is not blanking. Excluding a site-variable from the POOLED statistics decides who defines the
  scale; it blanks nothing. A site-variable whose window ends in the val block keeps its own static columns in the
  tensors (standardised with the clean constants; its availability flag stays 1) and those columns are blanked row by
  row in `batch` through `usable` wherever the issue day precedes ITS window end — on all its train-block rows in
  particular (that was already so). Neither the exclusion nor the blanking changes the blanking of any other
  site-variable; the regression test asserts both halves (its `usable` masks and `x_static` of every other fit site
  are identical before and after the perturbation; the perturbed site's own columns are zero on its train-block rows
  and populated in `st.static`).
- (d) The false comment is replaced. The new comment states what is guaranteed — no val-block observation enters the
  pooled scale floors or `m_<v>` / `logs_<v>`, by `window_ends_in_train_block` alone — and that the remaining
  cross-site constants (lat, lon, elev_m, log_drain_area_km2, `sc_*`, weather) carry no climatology and come from the
  fit sites as the frozen code computes them. `V2Tensors.static_stats_source` records the source string next to
  `floor_source`.
- (e) Regression test `tests/test_sonde_v2.py::test_f03_1_static_standardisation_uses_train_block_windows_only`,
  built from the reviewer's probe through the helper `_val_block_window` (site 0's DO first finite value moved to
  te − 400, so its window ends 330 days into the val block; `perturb=3.0` adds +3.0 to the 330 val-block observations
  inside that window and to nothing else, which the test checks cell by cell). It asserts: the floor and
  `static_stats` unchanged; `st.static` of every other fit site unchanged; on 1,500 train-block fit rows of the six
  fit sites (site 0 included) `usable`, `x_static` and the other sites' `x_dyn` identical. Against the unfixed code
  (package `data_v2.py`, sha256 `5a3f749d…`) it failed exactly at the reviewer's numbers:

  ```text
  >       assert a.st.static_stats == b.st.static_stats, {...}
  E       AssertionError: {'m_do_mgl_mean': ((10.315590470438796, 0.3331904372850973), (10.586686949874638, 0.407177994536538)),
                           'logs_do_mgl_mean': ((0.6285818411395347, 0.05), (0.6846558845453825, 0.11873041768336591))}
  FAILED tests/test_sonde_v2.py::test_f03_1_static_standardisation_uses_train_block_windows_only
  ```

  After the fix it passes, and it kills two further mutants of the fix (§2 table: `static_stats` not passed; the
  clean mask dropped inside `_clean_static_stats`), each failing at the same assertion with the same numbers.

**Rule of record (ruling F-1 (f)).** No write-up of this round may state that "the leakage path is closed" without
naming F03-1 — the per-variable static standardisation of the network tensors, which the F-03 fix did not reach —
and its fix (this file, `data_v2.py` `_clean_static_stats`, `frozen["static_stats"]`), and without saying that the
residual was found by independent review and fixed before any fit.


## 2. F03-2 — three guards that did not guard, now tests; and one behaviour the new test found wrong (ruling F-2)

The review found five of its 18 mutations surviving the suite: blanking the GBM fit, early-stopping or forecast table
on a COPY passed test 431 (its fit-path assertions are count equalities); the hourly-channel blanking was exercised by
no test (`hourly=False` everywhere); a reversed reassembly inside a Chronos usability group passed test 519 (each of
its two rows was its own group). Three tests were added to `tests/test_sonde_v2.py`, and every mutant was run against
a scratch copy of the current code (one copy per mutant, `PYTHONPATH` on the copy and `sentinel.__file__` asserted
inside it, one pytest at a time, 4 threads, CPU only; harness and logs in the workstream's scratch directory
`m1_f03_followup/mut/`):

| Test | Mutant | Result |
|---|---|---|
| `test_f03_1_static_standardisation_uses_train_block_windows_only` | `frozen` holds only `floor` (the reviewed code) | killed |
| same | clean mask dropped in `_clean_static_stats` (`xs = x[np.isfinite(x)]`) | killed |
| `test_f03_2_gbm_blanking_reaches_the_lightgbm_frames` | fit table blanked on a copy (`gbm_nwp.py:314`) | killed |
| same | early-stopping table blanked on a copy (`:315`) | killed |
| same | forecast table blanked on a copy (`:383`) | killed |
| `test_f03_2_hourly_channels_are_blanked` (`hourly=True`) | hourly blanking removed (`pass`) | killed |
| same | **the reviewed indexing** `xh[~ok[:, k], j]` (see below) | killed |
| `test_f03_2_chronos_reassembles_grouped_rows_in_their_own_order` | reassembly reversed inside a group | killed |

The base copy passes all four tests. What each test asserts:

- (i) GBM: `lgb.Dataset` and `lgb.Booster.predict` are wrapped (monkeypatch) to capture the frames LightGBM
  receives. With a val-block DO window on a fit site, an early-stopping site and a held site, every fit and
  early-stopping frame handed to `Dataset`, and the forecast frame handed to `predict`, must carry NaN in
  `anom0_do_mgl_mean` exactly on the rows where `clim_usable` is False and finite values elsewhere. A copy-blanked
  table fails with "blanked rows reach LightGBM unblanked".
- (ii) Hourly: two synthetic hourly parquet tables (sites 0 and 1, UTC index, Approved) are written to a temporary
  `HOURLY_DIR`; `V2Tensors(..., hourly=True)` loads them through the real `load_hourly_cube`; on rows [site 0 at
  3000, site 0 at 5700, site 1 at 5700] with site 0's DO window ending at 5558, the DO level and observed channels
  must be zero over every hour of row 0 only, while the temperature channels of row 0 and the DO channels of rows 1
  and 2 are kept. This is the test path that runs with `hourly=True`.
- (iii) Chronos: five rows of site 0 in two usability patterns, interleaved (3000, 4200, 3100, 4300, 3200); for every
  row, the prepared input returned must equal, element for element, the frozen `ChronosForecaster.prepared_inputs`
  called on that single issue day with that row's usable variables (targets, climatology covariates and the appended
  NWP rows).

**A behaviour the new test found wrong — stated plainly because the ruling said the code was correct.** Ruling F-2
and the review both describe the hourly blanking as correct by reading. It was not. The reviewed code
(`data_v2.py:243-244`, package sha256 `5a3f749d…`) read

```python
xh[~ok[:, k], j] = 0.0
xh[~ok[:, k], nh + j] = 0.0
```

on an array `xh` of shape `(B, H_HOURS, 2·nh + 2)`. Indexing a 3-d array with a row mask and one integer selects
axis 1, so the lines zeroed HOUR `j` and HOUR `nh + j` of every channel on the blanked rows, and left channel `j`
(the variable's hourly level) and channel `nh + j` (its observed flag) intact over the other 334 hours. The first run
of test (ii) against that code failed with row 0's DO level channel non-zero and exact zeros at positions 1 and 6
(= `j`, `nh + j` for DO); the mutant row "the reviewed indexing" in the table above is that code, run again against
the final test. The fix is `xh[~ok[:, k], :, j] = 0.0` and `xh[~ok[:, k], :, nh + j] = 0.0` (same file). Scope had
it reached a fit: `TrainConfig.hourly` defaults to True and the declared SONDE-HF configurations C1, C3 and C4 run
with hourly inputs (C2 does not; R-NH never does), so on every hourly-tier site the hourly level of a variable whose
window had not ended would have entered those three configurations' inputs unblanked. Nothing was fitted; the
F-03 counts of §4.4 of the package are counts of blanked daily cells and rows and are not affected. This is the
same path as F03-1 in kind — a val-block-derived normaliser reaching an input — and it is recorded here under the
same rule: no write-up may call the hourly channels blanked without naming this correction.


## 3. F03-3 — §8 of the package overstates on F-06 and F-09; the correct readings (ruling F-3)

§8 item 4 of the package says V12b now states that only the foreign-process check repeats before every booster and
that GPU wall time is counted from the end of the placement check. V12b's text does not say that: line 455 still
reads "the same check runs before every further booster" and line 457 "from the lock to the end of the process".
F-07 ("saved, then stops … the engineer reports any unit record ending `booster_over_2h`", lines 466-468) and the
five untested GPU-path behaviours (lines 478-480) ARE corrected in V12b.

The readings of record, verified against the code when this file was written (`gbm_resume.py`, sha256
`392d03da…`, in the §5 list):

- F-06: `GBMProcess.before_booster` repeats only the foreign-process check (`foreign_on(self.gpu)`) before every
  further booster, after the G-3 clock rule; the placement fit (`placement_check`) runs once, in `GBMProcess.start`,
  before the first booster. V12b's "the same check runs before every further booster" is wrong about the placement
  fit.
- F-09: the GPU wall time of a process starts at `GBMProcess.__init__` (`self.t_gpu = time.time()`), which `start`
  calls AFTER the lock and after `placement_check`; so it runs from the end of the placement check to the end of
  the process, not "from the lock". The lock-to-placement interval (a short synthetic fit) is not in the account.

Both are wordings of the package, not behaviours of the code: the code does what these readings say, and the
GPU-hour account is a compute account that carries no score. In substance nothing needs correcting in the code. The
V12b sentences themselves can only be corrected by a regenerated package (a new version with a new sha256 and a
new stamp), which this file does not propose: the lead ruled that the overstatement is recorded, not blessed, and
this file and the rulings file are where a reader finds it. If the lead wants the V12b text itself corrected, that
is a further ruling; nothing about F-06 or F-09 was changed here.


## 4. F-4 — the package's §0 second table is stale on `sentinel/core/gpu.py` (addendum 01)

The §0 second table of the package ("files this round executes but does not edit, and that the runtime guard does
not check") was checked against disk by the lead before the stamp and by the workstream when this file was written.
Fourteen of its fifteen rows match. `sentinel/core/gpu.py` does not: the lead applied a fail-closed change to that
shared module at about 03:35 EST on 2026-11-12 (registry row `3c8ae5f9288b`, experiment
`campaign/lead_gpu_helper`, `written_by: lead`, whose `extra.sha256_before` / `sha256_after` are the two values
below) while the narrow re-review was open, and told no one; the table was accurate when the reviewer checked it.
Why the value moved: `free_mb()` and `compute_pids()` now return `None` for an unreadable machine instead of an
empty mapping, `acquire_gpu` refuses the whole pass instead of treating an unreadable machine as idle, a request
lying outside the lead's cap is refused instead of widened, and a card carrying another user's compute process is
released and skipped. The change decides only whether a job is handed a GPU; it sets no prediction, score, row set
or normaliser, and M1 has fitted nothing. The §0 second table, restated with every value as on disk when this file
was written:

| File | sha256 | mode |
|---|---|---|
| `sentinel/models/sonde/gbm.py` | `3ded64d5623e8d28d71b120657cd1fee707f96fae8b0449c1a5f4de195487df5` | 664 |
| `sentinel/models/sonde/features.py` | `00914e31af524659ab43014f534d10938642a4d1729d438b79eda8a7571d7b7f` | 444 |
| `sentinel/models/sonde/common.py` | `38524bf14e43f0e8b4679389499269948eb34cf459c1b92d140ba9dd1a2a6281` | 444 |
| `sentinel/models/sonde/data.py` | `40f0226c35aef908af08a6d9978069e18ca3abb491d405a47e14e28b6d31fecd` | 444 |
| `sentinel/models/sonde/lstm.py` | `ce5c5734dd60de2ebee3edd9636e795ac0b1492ada51e40a5475437812a2cb55` | 664 |
| `sentinel/models/sonde/runner.py` | `28a1ba006b88c114a05145406251276ddcd85dfe13cbf85f8c62328036bf5ea4` | 444 |
| `sentinel/models/sonde/gpu_budget.py` | `6cd3f80f57fa8ef48a4afff4842b6cfba61be557565f5524e215489edfa2a30b` | 664 |
| `sentinel/models/sonde/chronos.py` | `4f3a4cf54bc499aa62278f50a70f6be588930e580db5fe02f1e0228917021d1f` | 664 |
| `sentinel/models/baselines/sonde_baselines.py` | `bea0955d80a49eec942e5e3b7210a0b916f33b1b71ccea8629c8a747cb14b89d` | 444 |
| `sentinel/data/sonde_splits.py` | `73634db89768b6f75f07eac01d885714986d24809c61b41bc7bfdfb8df5c83a9` | 444 |
| `sentinel/data/reserved.py` | `2ff9a4bf2e62d65db1f9a34198efd9b06b6b8e9ae25982d7928ae37a63eee1ae` | 664 |
| `sentinel/core/gpu.py` | `2a10c92c2c19f720849b022f9a86cfb897f73e98dddfbf24a301ee12d84fa1de` (package table: `a2c79b40f3a7a7d32f761a3a09bc6831a9eab00324b75201f006aa0abf9ee77d`; change row `3c8ae5f9288b`) | 444 |
| `sentinel/core/registry.py` | `8e1f1733a546b30189335403e3acfc61c9637301195c94f06dd17582a73605f7` | 444 |
| `sentinel/core/paths.py` | `9bbe6f726dfdd9d3879331de3b976c5780bb0bb27814fb48fd9171b8a6de20f3` | 444 |
| `docs/preregistration/sonde_split.json` | `fd4bb14fe7304d05310e286e9aced22675fd6d07aa4dcac6415ed039a1e06a80` | 664 |

Per addendum 01 (c): no write-up may present the §0 second table as verified without that addendum beside it; the
guard does not verify this table (it is a §7 matter), so F-4 is a disclosure matter, not a guard failure.


## 5. Code list after this follow-up (replaces §6 of the package for the guard)

Two files of the 21 changed; the other 19 are byte-identical to the package's §6 list.

| File | sha256 in the package (§6) | sha256 now |
|---|---|---|
| `sentinel/models/sonde_v2/data_v2.py` | `5a3f749d3b965d399b73a45cd066928cf09c7d4e1aabe340065d6b9e8a52c804` | `a54fa37eeea1a8d969740e439a35f49b468c2ccd07cc09d4c26aa0c59e841d3a` |
| `tests/test_sonde_v2.py` | `b814513de5646cd71718c72385c53ba11d591336f8d4e774217ff00e7fef8683` | `a8396ad029cc33149abf067c8977856edacf85c9534f56785890bc14f9920b3c` |

`data_v2.py` (+77 −8 against HEAD `3b195e0`, which holds the package's state of the 21 files): module docstring
and constructor docstring; the `frozen` dict (floor + static stats) and the corrected comment; the new
`_clean_static_stats`; `static_stats_source`; the hourly-indexing fix of §2. `tests/test_sonde_v2.py` (+198):
`_val_block_window` and the four tests of §1-§2; no existing test changed. `prep.py`, `gbm_nwp.py`,
`chronos_cov.py`, the drivers and the frozen modules are untouched. The test suite on exactly these files, CPU
only (`CUDA_VISIBLE_DEVICES=""`), `OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=4`, one suite at a time: 63 passed, 0 failed, rc 0 (63 collected; 59 of the package plus the 4 of this file).

<!-- CODE-SHA256-BEGIN -->
```
9b660f8f70c4cf40d6beb8e592f79093c019fe96591bb5506400bee4a944d88f  scripts/train/sonde_v2_counts.py
ec86d78e0662aaaca35a91ff1a73b394f104be43251188e98a2baa1e3e67b971  scripts/train/sonde_v2_cv.py
193f0439f742eecf50c984028f6a72188168b74d116f0144dcaf591eb8814f50  scripts/train/sonde_v2_gbm_timing.py
bd885d4761a3a89939e4df27ee21d6b6fe84a636e0f7a5fc202e5cde06c3a95f  scripts/train/sonde_v2_smoke.py
1a0151c640800f284d80e5efcb7d2ca5bbc068a524346735cffe60a4bbdcd92e  scripts/train/sonde_v2_step1.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  sentinel/models/sonde_v2/__init__.py
47f79a1142ad133c635adbee2cac4544e0d5a59ce3f21c3f63bf6373905d33e3  sentinel/models/sonde_v2/chronos_cov.py
a54fa37eeea1a8d969740e439a35f49b468c2ccd07cc09d4c26aa0c59e841d3a  sentinel/models/sonde_v2/data_v2.py
b2079072b81b995d4ac4e1c6b7c43ea48b702c24a810d1611d3f8ad5c038d3df  sentinel/models/sonde_v2/declared.py
83963935baaf03d80d5a8669d9e9abbc3d255e973075b31250a32bde2fcdd497  sentinel/models/sonde_v2/ensemble.py
2ce2ca461d4cdb58618f7b3dbfe27a5e8bc414747f4889249e94491591c2d3e9  sentinel/models/sonde_v2/gbm_nwp.py
392d03da0d447d8b46d19b45484c75958ff65a4694b114bdc3da59220c1f9c91  sentinel/models/sonde_v2/gbm_resume.py
a76fd98bbf624d833ab1b58cf9703ac9b87d28e79328b2c384107cdf9036a58b  sentinel/models/sonde_v2/hourly.py
15e3bb7c12e6eed85481d54108b827ab822c6826e88d3094f01e0352d5190254  sentinel/models/sonde_v2/nets.py
922881b06b2477ee1a2494c524b72366f0db5aa5bf8d49d4f386bc7bbe8d3834  sentinel/models/sonde_v2/nwp.py
21c84591183c4624560cd546a9ae693e260e597dadc33505cb1eb781feffb8fb  sentinel/models/sonde_v2/parity.py
e46ca5116af51a49826bdfe44ece765369cebdfe99367e3b0345d0429d34b36c  sentinel/models/sonde_v2/physics_features.py
cf34b936dd1b2eb3460517f56afffb29c1386a5980514d157bac12d8e2add605  sentinel/models/sonde_v2/prep.py
d881f63e9df252e5f8bc2727869573c3509218fb8d9c313d39ec137e69b25d5f  sentinel/models/sonde_v2/products.py
8f0a5dca1ffdb62440440282af395c3cc0598e09ea212bb9a4c2e0e517dff74f  sentinel/models/sonde_v2/train_v2.py
a8396ad029cc33149abf067c8977856edacf85c9534f56785890bc14f9920b3c  tests/test_sonde_v2.py
```
<!-- CODE-SHA256-END -->

`code_sha256` = `929e6778920e86fadec1d6be061edbd82455583c040152b3b6c2d91a5e470845` = sha256 of the UTF-8 text of the 21 lines above (`<sha256>`, two spaces, `<path>`,
sorted by path, joined by a single line feed, no line feed after the last line; `parity.py:77`), recomputed as
`parity.code_snapshot_sha256()` when this file was written. The stamp row carries this value and the sha256 of this
file and of the package; the sha256 of this file cannot be written inside it and is sent to the lead with the path.


## 6. What remains before the first fit

The lead's narrow re-review of `data_v2.py` (ruling F-1) and of this file; the single stamp row; and the lead's
`stamp_status()` reading after it. No fit, no run directory and no result row was produced by the work recorded here.
