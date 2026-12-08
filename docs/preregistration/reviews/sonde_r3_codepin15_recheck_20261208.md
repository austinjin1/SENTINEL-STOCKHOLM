# Static re-check: M1 SENTINEL-Sonde code-pin entry 15 (exact masked-mean losses, Padrón batch sizes, smoke fix)

**Date:** 2026-12-08, about 07:32–07:45 UTC.

**Reviewer:** the independent Claude agent of the earlier M1 reviews. The re-check was read-only:
- no file was edited except this one;
- no registry row was written;
- nothing was fitted.

**Entry under check:**
- `docs/preregistration/sonde_round3_codepin_15.md`, sha256 `c950ac2a…5b50` (equal to `extra.file_sha256`);
- registry row `2755d4fae25a` (07:31:43Z);
- it supersedes entry 14 (`eac6719c7518`), stamped `a4d5c885924d`.

**Integrity:**
- The development gate passes on entry 15's 73 pins, and every executed module is pinned.
- No fold directory exists and no CV row has been written. The snapshot gate still refuses, because the IV pull is not finalised.

**How the entry-14 code was recovered:** from the code snapshot and driver copy of run `20261208T071031Z_cv_smoke_padron_e14`. All 65 overlapping files hash to entry 14's pins. That run is the entry-14 smoke, which stopped with `KeyError: 'qh'` at the RNN-ED.

**Tests:** 4 threads, `nice -n 15`, one file at a time.

## Verdict: **PASS**

### 1. Every arm's early-stopping loss is the exact masked mean, independent of the inference batch

**The code** (`train_hx.py`):
- Every arm's loss is now Σ_k coef_k × (masked-mean term k) (`loss_terms`).
- Each term's denominator comes from the batch alone (`term_dens`):

  | Term | Denominator |
  |---|---|
  | shared pinball | Σ finite targets × weights |
  | SONDE-HX daily heads | count of finite daily targets |
  | CMAL (R1) | count of finite targets |
  | own losses: RNN-ED MAE and MF-LSTM's Hy2DL NLL | `own_loss_weight`, the count of finite forecast-hour targets |

- I checked each denominator against its loss: the stamped `pinball` and `CMALHead.nll`, the RNN-ED's `own_loss`, and Hy2DL's `NLL.forward`, which computes `sum(valid) / n_valid` with `mask = ~isnan(y_obs)`.
- `evaluate_loss` accumulates Σ term_b × den_b and Σ den_b per term over all early-stopping rows. It is the only early-stopping path: `train` and `select_stage` both call it. No arm keeps the batch-mean form.

**Tested:**
- `tests/test_sonde_r3_loss_exact.py` covers 7 model types: SONDE-HX with daily heads, R-NH with CMAL, R-NH with the quantile head, LSTM-hourly, TFT, RNN-ED and MF-LSTM.
- Each runs on synthetic rows with uneven missing targets, including a row with none. The test checks inference batches 1, 2 and 3 against the one-pass loss.
- It fails on entry 14's code for all 7 types. It also fails for all 7 when I put back the batch-mean form (a mutant that averages chunk means by row count).

**All 16 declared configurations at their declared sizes** (my check):
- The configurations: C1, C2, A1–A4, R1, R2, L1, L2, M1, M2, TFT P1 and P2, RNN-ED P1 and P2.
- At inference batches 1, 2 and 3 the early-stopping loss equals the one-pass loss within a relative **9.7 × 10⁻⁸**, which is floating-point rounding.

### 2. Micro-batch accumulation is exact for every arm

**The code:**
- `accumulate` weights term k of micro-batch *i* by den_k,i / Σ_i den_k,i. The summed gradient is therefore that of the full batch's Σ_k coef_k × masked mean, for every arm.
- Entry 14's refusal for own-loss models is replaced by this exactness.

**All 16 configurations** (my check): a 3 + 4 split against one pass of 7 rows, in eval mode, gives a global relative L2 gradient difference of at most **8.7 × 10⁻⁷**.
- For the TFT this is 4.6 × 10⁻⁷ (P1) and 5.4 × 10⁻⁷ (P2), with the absolute differences around 10⁻⁸.
- An earlier per-tensor ratio of mine looked large only because some TFT tensors have near-zero gradients.

**The gradient-equality tests fail when the weighting is reverted:**
- The tests are `test_micro_batches_give_the_full_batch_gradient` (TFT) and `test_micro_batches_are_exact_for_an_own_loss_model` (RNN-ED). Both use uneven missing targets.
- **Both fail** under a mutant that weights micro-batches by their row share.
- The RNN-ED test also fails on entry 14's code, which refused.

### 3. Padrón batch sizes, with the recipe intact

**Training batches:**
- TFT P1: `micro_batch` = None, so the full 64 trains in one pass.
- TFT P2: `micro_batch` = 32, so 2 × 32.
- RNN-ED: one pass.

**Inference batches:** TFT P1 256, P2 128, RNN-ED 1,024.
- The early-stopping loss is batch-invariant (§1).
- The models are row-separable: the TFT's row-0 output alone versus in a batch of 7 differs by at most 8 × 10⁻⁷.
- So these sizes change no result beyond rounding.

**The recipe** (read from the live `CONFIGS`) is otherwise unchanged for all four Padrón points:
- batch 64, 30 batches per epoch (1,920 rows), ≤ 200 epochs, patience 60;
- stage 2 at 67 / 45 (rulings 03);
- early stopping on the paper calendar (`paper15`) with no cap;
- fp32, Adam;
- Table S2's learning rate and clip (TFT 0.0033 and 0.204; RNN-ED 1e-3 and 0.144);
- P2 at top-of-range capacity (TFT hidden 128, hidden_continuous 32, 4 heads; RNN-ED hidden 128, 4 layers);
- the S3-2 stage choice and the A3 and exit-record logic untouched.

### 4. The smoke fix

The only change in `sonde_r3_cv.py` is inside `phase_smoke`:
- it records `finite_output` from `p["qh"]` or `p["point"]`;
- it records `output` as "quantiles" or "point (S2-2)".

This fixes the entry-14 smoke's `KeyError: 'qh'` at the point-only RNN-ED. It is smoke code only.

### 5. The diff from entry 14, and the full suite

**Code:**
- `train_hx.py`: `term_dens`, `loss_terms`, `loss_fn`, `evaluate_loss` and `accumulate`; `loss_weight` removed.
- `padron.py`: micro and evaluation batches, `own_loss_weight`, the memory note.
- `mf2lstm_ref.py`: `own_loss_weight`.
- `sonde_r3_cv.py`: the smoke hunk only.

**Tests:**
- `test_sonde_r3_loss_exact.py` is new.
- `test_sonde_r3_padron.py`: new batch expectations; the refusal test becomes an exactness test.
- `test_sonde_r3_cv.py`: P2's micro-batch expectation, 8 → 32.

**Pins:** dependencies, data, external pins and the verify map are unchanged. **Nothing undeclared.**

**Full suite on entry 15:** all **126** round-3 tests pass: templates 6, score 7, guard 18, ensemble 4, nets 9, cv 8, chronos 4, padron 21, mf2lstm 11, gbm 12, review_fixes 4, sensor_mask 15, loss_exact 7.

**What it changes downstream:** entry 15 changes every arm's early-stopping metric, so checkpoint selection differs from entries ≤ 14 on rows with uneven missing targets. No CV fit has run, so no result or registered row is affected.
