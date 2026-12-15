# M4 SENTINEL-Toxin — the C2 re-run result, and a registered prediction that MISSED

A results record, not a protocol. Experiment `chemtox_arch_v3_select`, **192 of 192 cells
complete**, seed 0, pool-validation only. Every row carries `supersedes` for the
`chemtox_arch_v2_select` cell it replaces, its per-fold `aux_leak_counters`, and the GF-4
registered prediction. **Ruling F1 still governs: T1_test, T6a_test and T6b_test are descriptive
only, so nothing here is or can become a §15.1 label.**

## 1. The registered prediction, and the verdict

GF-4, written into the amendment and into every re-run row **before the first cell ran**:

> *after the per-fold auxiliary rebuild, R3's T1 best-config fold-mean rises from 1.0057 into
> **1.15–1.30**, and its paired difference against `lightgbm_noemb` (1.2080) on T1 falls inside
> **±0.05***

**Both halves missed.**

| | predicted | realised |
|---|---|---|
| R3 T1 best-config fold-mean | 1.15–1.30 | **1.3057** — above the band |
| R3 − `lightgbm_noemb` on T1 | inside ±0.05 | **+0.0977** — twice the band, and the wrong side |

I was wrong in a specific, informative direction: I expected the fix to bring R3 back **level** with
the information control, and it brought it **0.098 behind**. The leak was not merely most of R3's
apparent advantage; it was more than all of it.

## 2. What the fix moved

Best configuration by fold-mean micro-RMSE, seed 0. The v2 column is the superseded leaky value and
the rivals are v2 arms that C2 never touched.

| track | R3 v2 (leaky) | R3 v3 (fold-clean) | shift | best clean rival | clean R3 − rival |
|---|---|---|---|---|---|
| **T1** (unseen chemistry) | 1.0057 (cfg 17) | **1.3057** (cfg 16) | **+0.3000** | 1.2080 `lightgbm_noemb` | **+0.0977** |
| **T6** (duration bands) | 0.9272 (cfg 4) | **0.9578** (cfg 1) | **+0.0306** | 0.9208 `r1_monotone_gbm` | **+0.0370** |
| **T6b** (both) | 1.1101 (cfg 4) | **1.3892** (cfg 7) | **+0.2791** | 1.3941 `rx_lightgbm_dur` | **−0.0049** |

The pattern matches the review's diagnosis exactly. The leak was worth **+0.300 on T1** and
**+0.279 on T6b**, the two blocks whose chemistry is held out, and only **+0.031 on T6**, where all
arms see the chemistry anyway and the review predicted no signature. That asymmetry is the
signature, independently reproduced.

Fold-clean auxiliary rows per fold: T1 G0 92,446 · G1 86,277 · G2 95,528 · G3 91,778 (from 121,678
at track level, i.e. 24.0–29.1 % cut, reproducing the review's measured 24.2/29.0/21.3/24.5 %);
T6 S1 27,838 · S2 36,134 · S3 19,066 · G2xTOP 23,240 (from 45,661).

## 3. What this retires

**The chronic-multitask lever has no value on unseen chemistry, measured on our own data.** Given
the same rows and the same 86k–96k fold-clean chronic rows, a GBM stacking acute + chronic with
endpoint indicators is **0.098 worse** than the same GBM family with no chronic rows at all on T1,
**0.037 worse** than the monotone-duration GBM on T6, and indistinguishable on T6b. R3 remains a
mandatory comparator under F3; it is no longer a promising direction.

With this, **four of M4's information levers are now measured and none helped**: pretrained
molecular embeddings (worse on T1), the chronic multitask stack (worse, this record), the monotone
duration law (a GBM already wins T6 inside a 0.012 spread), and interval-censored AFT as run (R2
never received a censored row — the `censor_kind` guard gap, fixed under D3).

That is the strongest possible argument for the round-3 plan's position: what is left is not a
better model on the same target but a **different target construction** — the NOEC/LOEC bracket, at
a 68 % censoring rate — on a block that can actually detect 0.05. It also sharpens the kill
criteria: P1's ablation **A1** (point targets with endpoint one-hots) is the R3 form, and this
record is a strong prior that A1 will be poor.

## 4. Honesty notes

- The prediction was mine, registered in advance, and it missed. It is reported as a miss, in the
  row extras and here, and the number it got wrong is stated.
- These are pool-validation numbers. They are never compared with ADORE-CV or T2 numbers, and no
  test block was touched: `chemtox_arch_v2_test` and `chemtox_arch_v2_look_claim` hold **0** rows.
- The 1,384 v2 rows are kept. The 192 R3 cells are superseded append-only, with a reason, per GF-7.
- The re-run changed exactly one variable, the auxiliary source. The arm, grid, folds, seed and
  ranking rule are the pinned v2 ones, so the shift is attributable (GF-2).
