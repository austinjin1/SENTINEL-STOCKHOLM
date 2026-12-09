# SENTINEL-Lite (M7): D3 deviation tables for the published-style comparators (re-review R3)

*Written 2026-12-08 by M7 (AI-assisted). This must be complete before the TF25 write-up names P2a, P2b, P3a or P3b
(part 2 D3; arch-v2 ruling Q7).*

**The rule (D3).** A faithful re-implementation counts as the published comparator only if:
- it follows the paper's architecture and training recipe;
- every deviation is listed;
- an independent reviewer checks it.

Lite is descriptive (L1), so no claim rests on these comparators. Every table, figure and sentence names them
**"HydroVision-style re-implementation on NAIP"** (P3a, P3b) and **"CyFi-style"** (P2a, P2b), never by the
published names alone.

**Sources.**
- HydroVision: Deshmukh, Wilchek and Batarseh, arXiv:2509.01882 v2 (3 Sep 2025).
- CyFi: Dorne et al. 2024; `drivendataorg/cyfi`, `cyfi/config.py`.
- The published recipes are as read by the re-review of 2026-12-08, §5
  (`reviews/lite_tf25_look_rereview_20261208.md`).
- Ours:
  - `sentinel/models/litev2/nets.py` (DenseNet regressor), `fit.py` and `scripts/train/litev2_train.py` for P3a/P3b;
  - `sentinel/models/litev2/tabular.py` (`cyfi_features`, `per_target_gbm` in `litev2_comparators.py`) for
    P2a/P2b;
  - amendment §5 of `lite_arch_v2_amendment.md`.

## P3a / P3b — HydroVision-style re-implementation on NAIP

**Shared deviations (both P3a and P3b).**

| # | HydroVision (published) | Ours (P3a, P3b) | Listed before? |
|---|---|---|---|
| 1 | Input: 224 × 224 RGB, the model's own preprocessing | 256-px NAIP chips, 4 bands (R, G, B, NIR). The NIR stem filter is the mean of the RGB filters | Yes (the 4-band stem) |
| 2 | Backbone: DenseNet121 with ImageNet weights, **last 10 layers unfrozen** | DenseNet121 with ImageNet weights; **every layer trained**, with a separate backbone learning rate | **No** |
| 3 | Head: global average pooling → **Dense 512 or 1024, ReLU, L2** → dropout (0.3–0.5 in the search) → **one linear output** | Global average pooling → `Linear(1024 → 2 per target)` (μ and log σ²); **no hidden layer, no dropout, no L2** | **No** |
| 4 | **One model per water-quality parameter** | **One multi-target model** (six targets, with an NTRU offset) | **No** |
| 5 | Loss: not stated in the paper | β-NLL plus Tobit for censored rows, on log10 targets | Yes (loss) |
| 6 | Optimiser: Adam or SGD, with learning rate (1e-5–1e-3) and batch size chosen by **Bayesian search**; ReduceLROnPlateau | AdamW: heads 1e-3, backbone {1e-4, 3e-4} (both reported; P3a lr 3e-4 is unstable, with instability counts reported), batch 32; **no search, no plateau scheduler** | **No** (the search and the scheduler) |
| 7 | **At most 50 epochs, early stopping after 5 epochs without improvement, best checkpoint by validation loss** | **A fixed 80 epochs, no early stopping**; the last checkpoint | Partly (80 epochs listed; early stopping and best-checkpoint selection not) |
| 8 | Augmentation: random horizontal flip only, none for turbidity | The candidate's crops and augmentation (geometric and radiometric), for every target | Yes (shared crops and augmentation) |
| 9 | Split: 80/20 | National-2b `train` ∪ `train_p2`; validation blocks as pre-registered | Yes (by the protocol) |

**P3b only.** The parity variant also receives the 56 [s, c] scene and context features at the head (parity
inputs). HydroVision has no such input. This is listed in amendment §5.

## P2a / P2b — CyFi-style

| # | CyFi (published) | Ours (P2a; P2b = P2a + the 56 [s, c] features) | Listed before? |
|---|---|---|---|
| 1 | Imagery: Sentinel-2 L2A, 14 bands (including WVP and AOT) | NAIP, 4 bands (R, G, B, NIR) at 0.6 m | Yes (sensor, implicitly; no AOT) |
| 2 | Box: 2,000 m around the sample | 154 m chip (256 px at 0.6 m) | Yes |
| 3 | **Feature set (27 image features):** the means of 14 bands; `percent_water`; `green95th` and `green5th`; green/red, green/blue and red/blue; green95th/blue and green5th/blue; NDVI from B04–B07; `AOT_range` | **30 features:** per-band mean, min, max, p05 and p95 for the 4 NAIP bands; B/R, G/R, B/G, NIR/R, NDVI and NDWI from the band means; green p95/p05; percent water | **No** (the feature set itself) |
| 4 | Water pixels: Sentinel-2 SCL class 6 | The frozen dark-NIR water mask (`features.water_mask`), with all pixels used if fewer than 5 water pixels | **No** |
| 5 | Metadata: `month`, `days_before_sample`, `land_cover` | `month` and **signed** days between image and sample (`dt_label_days`); **no land cover** | Partly (no land cover listed; the signed days not) |
| 6 | **Timing:** the most recent image within the 30 days **before** (and including) the sample, with under 5 % cloud | The NAIP image paired by the build: within ±1 d of the sample, on either side (Secchi ±7 d on the ±7-d and TF25 builds); no cloud filter (NAIP is aerial) | **No** |
| 7 | Model: LightGBM (31 leaves, learning rate 0.1, feature fraction 0.6, early stopping at 100 rounds, 5-fold CV) on log density | LightGBM with the frozen `GBM_PARAMS` (400 trees, 15 leaves, learning rate 0.03, subsample 0.8, colsample 0.8), seeds 0–2, one model per target, on log10 targets | Yes (frozen `GBM_PARAMS`) |
| 8 | Target: cyanobacteria density (cells/mL) | The six Lite targets (Secchi, turbidity NTU and FNU, TSS, SSC, chl-a classes) | Yes (by the protocol) |
| 9 | — | TF25 only: `dt_label_days` is key-level (the nearest locked key sample), because TF25 labels are joined after the seal | Yes (FREEZE candidate) |

## Wording for the write-up

- "P2a/P2b: CyFi-style GBMs on NAIP (deviations: table P2 of `lite_tf25_D3_deviation_tables.md`)".
- "P3a/P3b: HydroVision-style DenseNet121 re-implementation on NAIP (deviations: table P3 of the same file)".
- No sentence calls them "CyFi" or "HydroVision" without "-style", or calls them the published models.

## Addendum (C5 of the focused check, 2026-12-08 19:00 EST): three more deviations of P3a / P3b

Lines 1–63 above are the version the focused check read (sha256 `6bc590cc…`). This addendum adds the three details
its C5 asks for, so the P3 table is complete for D3's "every deviation is listed".

**Sources.**
- Code: `sentinel/models/litev2/nets.py:282–337` (`DenseNetRegressor`); `fit.py:50–64` (`BASE_CFG`, `ARMS`),
  `fit.py:264–268` (P3b's KD term), `fit.py:386–393` (normalisation statistics), `fit.py:408–420` (schedule and
  `_x_norm`) and `fit.py:485–509` (optimiser, AMP, clipping, scheduler step).
- Every value below was checked against the `cfg` stored in the seed-0 checkpoints of all four P3 runs (P3a and P3b,
  each at backbone learning rates 1e-4 and 3e-4), on 2026-12-08.

| # | HydroVision (published) | Ours | Listed before? |
|---|---|---|---|
| 10 | Head on the image features only (row 3); no auxiliary output | **P3b only.** The 56 [s, c] features are standardised with training statistics, then pass through `Linear(56 → 64)` + ReLU. That output is concatenated with the pooled 1024 features. A hidden `Linear(1088 → 256)` + ReLU layer then feeds the μ / log σ² heads and an **auxiliary chip-level KD head**, `Linear(256 → 4)`. The KD head is trained with 0.5 × the squared error to the teacher's chip-mean μ for the four teacher targets (Secchi, turbidity, TSS, chl-a; standardised with training statistics), with weight 0.3 (`kd_weight`). So row 3's "no hidden layer" holds for P3a only. P3a has no KD term (`kd_weight` 0). | Yes (amendment §5). The P3b note above names only the 56 features. |
| 11 | Input normalisation: the model's own (ImageNet) preprocessing (row 1) | Per-band mean and standard deviation of DN / 255, computed on every k-th training chip (k = max(1, ⌊n / 512⌋)), stored in the checkpoint and applied to every input (`_x_norm`) | No |
| 12 | Beyond row 6 (Adam or SGD, ReduceLROnPlateau) and the head's L2 (row 3), none stated: no weight decay, warm-up, gradient clipping or precision (re-review §5) | **AdamW** with decoupled weight decay 1e-4 on **every** parameter, backbone and heads; so row 3's "no L2" means no explicit L2 term. Learning rate: linear warm-up over 2 epochs, then cosine decay towards zero, stepped every batch. Gradient-norm clipping at 5.0. Mixed precision (AMP) in training. The TF25 look predicts in FP32 (`amp` off, `lite_tf25_look.py:342`). | Partly (AdamW is in amendment §5; the rest is not) |
