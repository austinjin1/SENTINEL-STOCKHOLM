# M7 SENTINEL-Lite — lists for the lead (rulings L5 and F6/P3-1), 2026-12-07

**Written by:** M7, 2026-12-07 (`date`: Mon 07 Dec 2026 22:50:03 EST).
**Content:** exact paths, computed by script from §23.12 of entry 23 and from code-pin entries 01 and 02,
with the file mode checked on disk. No file was changed in producing this list.

## 1. Pinned files that are still writable, for the lead to set to 0444 (L5)

### 1a. Records, splits and locks (8)

- `docs/plans/round3/M7_round3_plan.md`
- `docs/preregistration/FREEZE_lite_candidate.json`
- `docs/preregistration/lite_r3dec_codepin_01.json`
- `docs/preregistration/lite_r3dec_codepin_02.json`
- `docs/preregistration/lite_round3_record_20261114.md`
- `docs/preregistration/lite_split.json`
- `docs/preregistration/lite_split_national.json`
- `docs/preregistration/lite_split_national2.json`

### 1b. Data and frozen artefacts (34; paths under `/home/bcheng/STOCKHOLM/`)

- `sentinel_data/processed/naip_matchups/lite_tf25/catalogue_light.parquet`
- `sentinel_data/processed/naip_matchups/lite_tf25/pairs_locked.parquet`
- `sentinel_runs/lite/cache/v2train_50c611c100e4.npy`
- `sentinel_runs/lite/cache/v2val_9f30acaef17f.npy`
- `sentinel_runs/lite/litev2_P3a_densenet_lr1e-4/model_seed0.pt`
- `sentinel_runs/lite/litev2_P3a_densenet_lr1e-4/model_seed1.pt`
- `sentinel_runs/lite/litev2_P3a_densenet_lr1e-4/model_seed2.pt`
- `sentinel_runs/lite/litev2_P3a_densenet_lr3e-4/model_seed0.pt`
- `sentinel_runs/lite/litev2_P3a_densenet_lr3e-4/model_seed1.pt`
- `sentinel_runs/lite/litev2_P3a_densenet_lr3e-4/model_seed2.pt`
- `sentinel_runs/lite/litev2_P3b_densenet_parity_lr1e-4/model_seed0.pt`
- `sentinel_runs/lite/litev2_P3b_densenet_parity_lr1e-4/model_seed1.pt`
- `sentinel_runs/lite/litev2_P3b_densenet_parity_lr1e-4/model_seed2.pt`
- `sentinel_runs/lite/litev2_P3b_densenet_parity_lr3e-4/model_seed0.pt`
- `sentinel_runs/lite/litev2_P3b_densenet_parity_lr3e-4/model_seed1.pt`
- `sentinel_runs/lite/litev2_P3b_densenet_parity_lr3e-4/model_seed2.pt`
- `sentinel_runs/lite/litev2_anchor_lite/model_seed0.pt`
- `sentinel_runs/lite/litev2_anchor_lite/model_seed1.pt`
- `sentinel_runs/lite/litev2_anchor_lite/model_seed2.pt`
- `sentinel_runs/lite/litev2_anchors/anchor_model.pkl`
- `sentinel_runs/lite/litev2_anchors/anchors_national_val.parquet`
- `sentinel_runs/lite/litev2_anchors/anchors_train.parquet`
- `sentinel_runs/lite/litev2_anchors/anchors_val_p2.parquet`
- `sentinel_runs/lite/litev2_context_free/model_seed0.pt`
- `sentinel_runs/lite/litev2_context_free/model_seed1.pt`
- `sentinel_runs/lite/litev2_context_free/model_seed2.pt`
- `sentinel_runs/lite/litev2_features/national_val_9f30acaef17f.parquet`
- `sentinel_runs/lite/litev2_features/teacher_means_train_11beada59e3a.parquet`
- `sentinel_runs/lite/litev2_features/train_11beada59e3a.parquet`
- `sentinel_runs/lite/litev2_features/val_p2_da8166b8dbc2.parquet`
- `sentinel_runs/lite/natstudent_mnv4s_raw_crop256_kd03_national2b_20261111-130652/model_seed0.pt`
- `sentinel_runs/lite/natstudent_mnv4s_raw_crop256_kd03_national2b_20261111-130652/model_seed1.pt`
- `sentinel_runs/lite/natstudent_mnv4s_raw_crop256_kd03_national2b_20261111-130652/model_seed2.pt`
- `sentinel_runs/lite/test_look/test_results.json`

### 1c. Not in the list, and why

- **M7 code** (pinned by code-pin entries 01 and 02, but not stamped): left writable, because P3-1 makes a fix by changing the code and registering a NEW code-pin entry. Entries 01 and 02 are themselves in 1a.
- **Other workstreams' or shared files** that M7's pins reference and that are writable. Listed for the lead only; M7 does not ask for these:
  - `docs/preregistration/hydromet_track_n_stations.json`
  - `sentinel/data/naip.py`
  - `sentinel/data/wqp_harmonize.py`
  - `sentinel/models/orbit/__init__.py`
  - `sentinel/models/orbit/split.py`
  - `sentinel/models/orbit/wqp_surface.py`

## 2. Independent `litev2` review: exact file list (F6, P3-1)

The review covers the **55 code files of code-pin entry 02** (`docs/preregistration/lite_r3dec_codepin_02.json`, sha256 `fb55bc187f68093e3ad201adb770907f03e8f396810fe8c730941a3f420843ef`, registry row `751fdb4e0623`).
That is the measured import closure of the round-3 code, plus the scripts.
Files marked **NEW** are written for project Round 3; the rest are pinned and unchanged since the L-5 record
`litev2_code_sha256_20261113.json`. Also in scope: the D3 check of the re-implementations, P2a/P2b in
`sentinel/models/litev2/tabular.py` and P3a/P3b in `sentinel/models/litev2/nets.py` and
`scripts/train/litev2_train.py`.

- `scripts/data/build_lite_tf25.py` — **NEW**
- `scripts/train/lite_r3dec_codepin.py` — **NEW**
- `scripts/train/lite_r3dec_train.py` — **NEW**
- `scripts/train/lite_r3dec_wmae.py` — **NEW**
- `sentinel/__init__.py`
- `sentinel/core/__init__.py`
- `sentinel/core/gpu.py`
- `sentinel/core/paths.py`
- `sentinel/core/registry.py`
- `sentinel/core/runlog.py`
- `sentinel/data/__init__.py`
- `sentinel/data/chips.py`
- `sentinel/data/matchups.py`
- `sentinel/data/naip.py`
- `sentinel/data/reserved.py`
- `sentinel/data/sources/__init__.py`
- `sentinel/data/sources/stac.py`
- `sentinel/data/wqp_harmonize.py`
- `sentinel/eval/__init__.py`
- `sentinel/eval/bootstrap.py`
- `sentinel/eval/metrics.py`
- `sentinel/eval/splits.py`
- `sentinel/models/__init__.py`
- `sentinel/models/lite/__init__.py`
- `sentinel/models/lite/baselines.py`
- `sentinel/models/lite/data.py`
- `sentinel/models/lite/distill.py`
- `sentinel/models/lite/evaluate.py`
- `sentinel/models/lite/features.py`
- `sentinel/models/lite/losses.py`
- `sentinel/models/lite/model.py`
- `sentinel/models/lite/national.py`
- `sentinel/models/lite/national2.py`
- `sentinel/models/lite/runner.py`
- `sentinel/models/litev2/__init__.py`
- `sentinel/models/litev2/anchor_store.py`
- `sentinel/models/litev2/checks.py`
- `sentinel/models/litev2/fit.py`
- `sentinel/models/litev2/harness.py`
- `sentinel/models/litev2/labels2b.py`
- `sentinel/models/litev2/launch.py`
- `sentinel/models/litev2/nets.py`
- `sentinel/models/litev2/p2.py`
- `sentinel/models/litev2/p2_index.py`
- `sentinel/models/litev2/r3dec.py` — **NEW**
- `sentinel/models/litev2/rows.py`
- `sentinel/models/litev2/stamp.py`
- `sentinel/models/litev2/tabular.py`
- `sentinel/models/litev2/tests_mask.py`
- `sentinel/models/litev2/tf25.py` — **NEW**
- `sentinel/models/litev2/wmae.py` — **NEW**
- `sentinel/models/litev2/wqp_rule.py`
- `sentinel/models/orbit/__init__.py`
- `sentinel/models/orbit/split.py`
- `sentinel/models/orbit/wqp_surface.py`
