# Confirmation of the entry-24 condition fixes (C-1, C-2, C-3) and two code points

**Reviewer:** the independent reviewer of the plan review, the re-check and the amendment confirmation
(AI-assisted). Written 2026-12-15.
**Scope and method**
- Read-only, CPU only, nice 15; no registry row written.
- Keys and presence columns only; I read no label value of any set.
- Supplementary literature queries went to the open OpenAlex API with a generic client name and no personal data.

**Inputs checked**
- the diff `docs/plans/round4/entry24_condition_fixes_20261215.diff`;
- the amendment as it now stands (21:24);
- pin 03, row `fea7e768fd47`: `lite_r4_codepin_03.json`, sha256 recomputed as
  `1bee39834fbf81b292f922120cffda4159a3c2e09655b072b1480bb642666a38` (matches);
- the novelty check `docs/novelty_checks/lite_round4_20261215.md`.

**Pinned files.** I re-hashed every round-4 file in pin 03 and all match: `r4.py`, `r4hist.py`, `tf25_look.py`,
`build_lite_r4_history.py`, `lite_r4_valpm7.py`, `lite_tf25_look.py`, lock 03, its keys, VAL-PM7 03, and the Clay
files.

## Verdict: PASS WITH FIXES — four text fixes before the stamp; two conditions before any C1 fit

None of the issues is label leakage. FRESH-S is untouched, and no C1, history or VAL-PM7 score row exists. All
round-4 registry rows were listed, and `/shared/data03/bcheng/lite_r4/history/` does not exist.

---

## C-1: §24.8 against the pinned `r4hist.py` and `build_lite_r4_history.py`

**Consistent (verified in code)**

| §24.8 statement | Code |
|---|---|
| Development sites: national-2b `train`, `val`, `val_n` + VAL-PM7; `assert_disjoint` against lock 03 | `r4hist.dev_chips` l.69-76 (`DEV_ROLES`, `load_dev_analogue`, `assert_disjoint`); `build…history.py` l.101 also re-checks the request table |
| FRESH-S: never extracted before the stamp; G2 counted from the catalogue only, label-free | `fresh_chips` l.79-81 reads lock keys only; `cmd_plan` l.75-77 uses `history_pairs` + `coverage`, with no extraction or label |
| P2 rows get no history | P2 rows are not in `dev_chips` |
| Items contain the site; most interior DOQQ per date; year strictly earlier; ≤ 4 most recent years | `history_pairs` l.84-98 via `naip.sites_in_items` (`sentinel/data/naip.py` l.76-78: interior rule, one per point and date); `naip_year_hist < naip_year` (l.92); `head(MAX_CYCLES = 4)` (l.94) |
| 256 m footprint at native GSD, box-resampled to 1.0 m, 256 × 256; a cell with any outside-image native pixel is 0 | `extract` l.166-171 (`size = round(256 / gsd)`); `resample_to_grid` l.114-127 (Image.BOX; `v < 0.999 → 0`) |
| DOQQ statistics stored for standardisation (the national function) | `extract` l.161-165 (`S.naip_scene_stats`) |
| G2: ≥ 70 % of national-val, VAL-PM7 and FRESH-S units | `cmd_plan` l.77 |
| Pinned before extraction | both scripts refuse to run unless the latest pin lists `r4hist.py` and every pinned hash matches (`codepin()`) |

**No label leak.**
- History images are strictly earlier years and imagery only.
- Development history footprints (256 m) cannot contain a FRESH-S site, since every development site is ≥ 2 km
  from FRESH-S.
- DOQQ statistics are image-only.
- No WQP, `y_*`, `cens_*` or `lim_*` read appears in either file.

**Still inconsistent: fix before the stamp**
1. **§24.6 table l.168 still reads "history = all earlier cycles / the last 2".** §24.8 now says C1a = ≤ 4 most
   recent and C1b = 2 most recent. Correct l.168. Plan l.109 has the same wording; the amendment binds, but align
   it too.
2. **The code keeps one item per year, not one per acquisition date.** After `sites_in_items` (one item per date),
   `history_pairs` l.96 keeps one row per (chip, year): the latest date of that year. §24.8 says "one item per
   acquisition date … at most the 4 most recent such years", which would allow two dates in one year. Reword to
   "one item per year: the latest acquisition date of that year, the most interior DOQQ on that date".

**Spec-only parts: condition before any C1 fit (not before the stamp)**
- §24.8 says "the code in `r4hist.py` and `build_lite_r4_history.py` is the specification". That holds for
  *extraction* only.
- The training-time parts are **not in any pinned code** (grep finds no implementation). They are:
  - the per-DOQQ standardisation;
  - the centre-crop and bilinear resize;
  - the median, difference and validity channels;
  - the 13-channel stem with its initialisation;
  - the missing-history indicator.
- They must be implemented to the §24.8 text, pinned (pin 04) and code-reviewed against §24.8 before any C1 fit.

**Three wording points**
- **(a) Alignment.** "Aligns pixel for pixel" (l.212) overstates it. NAIP orthorectification between cycles has
  metre-level horizontal error, and the crop/resize interpolates. Say "co-registered to within NAIP's horizontal
  accuracy".
- **(b) Ablation vs C0.** C1 standardises the *labelled* chip by its DOQQ statistics. `r3dec_cf` takes raw DN
  (`litev2/fit.py` `build_tensors`: `dn = chips`). So C1's ablation (history channels zeroed) is not C0. That is
  fine for G4, which isolates history within C1's input, but state it, so that "C1 vs C0" is not read as the
  history effect.
- **(c) Scene statistics.** `naip_scene_stats` uses a decimated (1/16) read over non-zero pixels
  (`stac.py:1002-1006`), not "all valid pixels"; reword.

## C-2: B4 chip-count draw: VERIFIED, and conservative

- **Distribution.** The FRESH-S distribution in step 1 matches lock 03 exactly:
  {1: 178, 2: 72, 3: 37, 4: 18, 5: 8, 6: 5, 7: 2, 8: 5, 9: 1, 10: 1, 12: 1} = 328; E[1/n] = 0.715.
- **Simulation of the stated scheme** on VAL-PM7 03 chip counts (keys only; R = 20; seeds 20261215 + r; n_u drawn
  from that distribution, capped at the chips available):

| Quantity | Drawn VAL-PM7 | FRESH-S |
|---|---|---|
| E[1/n] | **0.805** (range 0.786–0.835) | 0.715 |
| Mean chips/unit | 1.565 | 2.012 |
| Single-chip units | 66.7 % | 54.3 % |

- **Direction.** The cap makes VAL-PM7 *noisier* per unit than FRESH-S, so SE_c can be over-stated by up to
  ≈ √(0.805/0.715) ≈ 1.06×. That is the safe direction for a gate that can only make FRESH-S descriptive.
- **The rest is correct.** Averaging SE over 20 draws, × √(187/328), and z 1.960 + 0.842 are all correct.
- **No implementation yet.** `dev-score` refuses to run before the stamp (`lite_r4_valpm7.py:148-156`), so no B4
  number exists. The scorer must implement exactly this text. Its first B4 row should record the realised mean
  E[1/n].

## C-3: novelty check: accept OpenAlex as a disclosed substitution, but the query set is too narrow

- **The substitution is acceptable.** OpenAlex covers Crossref-registered work broadly; with Crossref, arXiv and web
  search it is adequate when disclosed. Scopus, Scholar and Semantic Scholar were unavailable, as recorded.
- **But the queries were almost all NAIP-literal or "aerial + Secchi".** A few obvious queries I ran on OpenAlex
  (2026-12-15) surface relevant prior art the file does not mention. All of the following are [S]: I saw titles and
  DOIs only.

| Missed query | Relevant hit (title-level, [S]) | Why it matters for the scope sentence |
|---|---|---|
| `WorldView Secchi`, `Pleiades Secchi` | *The QAA-RGB: a universal three-band absorption and backscattering retrieval algorithm for high resolution satellite sensors*, Remote Sens. Environ. 2021, doi:10.1016/j.rse.2021.112667 | Secchi / IOPs from **RGB-only, metre-scale** imagery: the closest in input bands. It is physics-based on corrected reflectance, so it is a different method class, but it must be named |
| `metre-scale lake water quality mapping`, `PlanetScope Secchi` | *Knowledge Distillation of PlanetScope Imagery for Metre-Scale Lake Water-Quality Mapping*, EGU26-8119 (2026), doi:10.5194/egusphere-egu26-8119; *Comparing PlanetScope to Landsat-8 and Sentinel-2 … reservoirs*, Remote Sens. 2021, doi:10.3390/rs13091847; *Feasibility of PlanetScope SuperDove … water quality*, Front. Remote Sens. 2025, doi:10.3389/frsen.2025.1624783 | 4-band (and 8-band) 3 m imagery; the EGU abstract uses **KD to metre scale**, the same design idea as Lite. It is not sub-metre aerial, so FIC survives, but it must be named |
| `aerial photograph lake water quality` | *Lake Superior water quality near Duluth from analysis of aerial photos and ERTS imagery* (1973); *Remote Sensing of Water Quality in Prairie Lakes* (1975) | Water quality from aerial photography is old. The claim must not read as "first from aerial imagery", only as the stated ML-at-unseen-water-bodies task |
| `smartphone image Secchi`, `Secchi … images deep learning` | HydroColor (Sensors 2018, doi:10.3390/s18010256); *Water Quality Measurement and Modelling Based on Deep Learning … Secchi Disk*, Sensors 2022, doi:10.3390/s22145399; *Citizen-Science Secchi Depth … Image-Classification Pipeline* (2026) | RGB camera → clarity/turbidity exists at ground level; name it beside HydroVision |
| `aerial imagery turbidity lakes machine learning` | UAV RGB/multispectral turbidity & chl-a (Remote Sens. 2026, doi:10.3390/rs18020347; Remote Sens. 2023, doi:10.3390/rs15112839; Xie et al., Drones 2024, doi:10.3390/drones8120710) | UAV class beyond Secchi; already partly known (round 3) |

**Required before the stamp** (the FIC route is fixed at the stamp, FIC 2):
1. Add these queries to the file, under the same disclosure.
2. Open at least QAA-RGB and the EGU26-8119 abstract and tag them [V].
3. Restate the conclusion.

**The scope sentence should then read, in substance:** "first *learned* Secchi estimator from single-date 4-band
sub-metre aerial DN imagery (NAIP type, no atmospheric correction) evaluated at unseen water bodies". It should name
RGB-reflectance algorithms for metre-scale satellites (QAA-RGB), metre-scale PlanetScope learning (including KD),
multispectral UAV, ground cameras and historical aerial photography as existing neighbouring classes. I do not
expect FIC to fall: none of these hits is the same task under comparable evaluation, on titles. But the file must
show that it checked them.

## Also: the VAL-PM7 scorer's row-filter read: ACCEPTABLE, with two notes

`lite_r4_valpm7.valpm7_rows` (l.85-105):
- loads the hash-verified VAL-PM7 keys (`r4.load_dev_analogue`, sha256 against lock 03);
- reads `labels_national2b.parquet` with `filters=[("naip_chip_id", "in", ids)]`, on VAL-PM7 ids only;
- checks that exactly those 843 ids come back;
- relabels the role `valpm7` and runs `assert_disjoint`.

No FRESH-S id is in the filter, since the sets are disjoint by lock, so no FRESH-S value can reach the program.

**Notes**
- **(i) Docstring accuracy.** pyarrow decodes whole row groups and filters after decoding. "No other row's values
  are materialised" is true at the pandas/Python level, not inside Arrow's scan buffers. Reword it to "no other row
  is returned".
- **(ii) Missing guards.** The reader bypasses `labels2b.role_frame`, and with it two guards:
  - the label-table hash check (`load_labels` against the split's `labels_sha256`);
  - `exclude_reserved` (VAL-PM7 excluded reserved sites at build, so this is moot today).

  Add the `labels_sha256` check. When `dev-score` is written, it must apply the same `view="v2"` rules as
  `national_rows`.
- **Labels in prediction.** `predict_rows` strips labels before building tensors (`rows.assign(y_* = NaN)` in
  `lite_tf25_look.py` `predict_rows`), so VAL-PM7 labels are not used at prediction.

## Also: the wrapper that restores CUDA_VISIBLE_DEVICES and threads: does not change prediction logic

**What the import does.** `look_module()` (l.56-70) executes the pinned look script. At import the script sets:
- `_CMD = sys.argv[1]`, which is `"dev-predict"` here;
- `_THREADS = "4"` (it is "6" only for `predict` / `rehearse-predict`);
- the four thread variables to 4;
- `CUDA_VISIBLE_DEVICES = ""`;
- `R.cpu_threads(4)` and `torch.set_num_threads(4)`.

**Effect on the device.**
- `cmd_predict` has already imported torch and called `torch.cuda.is_available()` (l.112) under the lock helper's
  single device. The CUDA runtime is initialised before the look's `""` is written, so that write cannot hide the
  GPU.
- The restore then puts the caller's value back before any further CUDA call. The device seen by `predict_rows` is
  the locked GPU, the same kind of device as the TF25 `predict`.

**Effect on threads.**
- The look ran `predict` with 6 CPU threads; this path uses 4 (look `frozen_scripts` l.130-133 and wrapper
  l.127-128).
- The GBM comparators pin their own threads: LightGBM `n_jobs = 6` in `baselines.GBM_PARAMS` and XGBoost AFT
  `nthread = 6` in `tabular.AFT_PARAMS`. Their fits and predictions do not depend on the environment.
- Only torch-CPU and BLAS reductions see 4 rather than 6 threads. That changes floating-point summation order at
  most, not the code path.
- The look's own post-claim reproduction check inside `predict_rows` still compares the refits' validation
  predictions with the registered rows at the stamped 0.01 tolerance (D23-18), and raises otherwise. Any material
  drift would therefore stop the pass.

**`_CMD` branches.** No other behaviour in the look module branches on `_CMD` besides the thread/GPU rule; the
claim/seal guards live in other functions.

**Conclusion.** The wrapper does not alter prediction behaviour beyond thread-count rounding. Record "torch/BLAS 4
threads (look: 6)" in the `valpm7_predict` row's config.

## Fixes, ranked

**Before the stamp**
1. **C-3:** extend the novelty file with the missed queries, open QAA-RGB and EGU26-8119, and narrow the scope
   sentence.
2. **C-1:** correct §24.6 l.168 ("all earlier cycles" → "≤ 4 most recent / 2 most recent"), and plan l.109.
3. **C-1:** reword "one item per acquisition date" to "one item per year (latest date; most interior DOQQ)".
4. **C-1 wording:**
   - alignment "within NAIP horizontal accuracy";
   - the labelled-chip standardisation differs from `r3dec_cf` (ablation ≠ C0);
   - decimated DOQQ statistics.

**Before any C1 fit**
5. Implement the training-time half of §24.8 (standardisation, crop/resize, median/difference/validity, 13-channel
   stem, missing-history indicator), pin it (pin 04) and have it reviewed against §24.8.

**Before `dev-score` / B4**
6. Add the label-table `labels_sha256` check to `valpm7_rows`, and apply the `view="v2"` rules.
7. Implement B4 exactly as the C-2 text, and log the realised mean E[1/n].
