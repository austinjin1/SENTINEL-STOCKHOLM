# SENTINEL-Lite (M7) — architecture round v2: deviations recorded on 2026-11-12

**Written by:** M7 (SENTINEL-Lite workstream), 2026-11-12, 03:40 EST. Dated, numbered, append-only.

This is a **new** file. `docs/preregistration/lite_arch_v2_deviations.md` is stamped at sha256
`23e6fd8705fe4bfc102df74160e46477c8c6b31b3ee38ff504370ed3fc00642c` and is not edited or appended to; entries
continue its numbering from 11. The binding rulings of this round are
`docs/preregistration/lite_arch_v2_lead_rulings.md` (sha256
`95d5bdcbd0b2dba757fe79ab6b70be8d06fd38047db62acd91744b41be5d9c29`) and the lead's stamp row `5879088974eb`
(workstream `M7-lite`, experiment `lite/prereg_snapshot`, 2026-11-11T18:02:38+00:00).

---

## Entry 12 — the evaluation path of the v2 arms ran in fp16 autocast, and that destroyed otherwise valid rows

**What happened.** `scripts/train/litev2_train.py` evaluated a fitted arm with the configuration's own `amp` flag,
so the forward pass of every evaluation ran under `torch.autocast("cuda")` in fp16, as training did. On
2026-11-11 20:08:22 EST and 2026-11-12 01:36:17 EST the evaluations of `P3a_densenet_lr3e-4` and
`P3b_densenet_parity_lr3e-4` therefore stopped at the non-finite-prediction guard
(`RuntimeError: non-finite predictions on national_val`), and those two comparator arms had no validation rows.
Both arms' three fits had exited 0 and are registered under `litev2_fit`.

**What was measured (2026-11-12, 03:03–03:05 EST, saved checkpoints, no refit; log
`$SENTINEL_RUNS/lite/logs_arch_v2/diag_p3_nonfinite_20261112-030302.log`).**

| Arm | non-finite rows of 2,020 (`national_val`) | in which seed | the same rows in fp32 |
|---|---|---|---|
| `P3a_densenet_lr3e-4` | 5 | seed 1 only | finite, but 10^21 to 10^1494 units |
| `P3b_densenet_parity_lr3e-4` | 17 | seed 2 only | finite and ordinary (max log10 2.857) |
| `P3a_densenet_lr1e-4` | 0 | — | identical to fp16 within 0.0094 log10 |
| `P3b_densenet_parity_lr1e-4` | 0 | — | identical to fp16 within 0.016 log10 |

The two affected chip sets do not overlap (0 of 5 against 17), every weight tensor of all three seeds of all four
arms is finite (730 / 738 tensors, max |weight| 16.0–32.7, the 199.6 of P3b being a fixed buffer at both rates),
and `val_p2` is clean for all four arms at both precisions (max log10 prediction 2.29–2.92). For the stable arms
fp16 and fp32 agree to a median of 0.0002 and at most 0.016 in log10.

**Ruling (lead, 2026-11-12 03:12 EST, option (b)).** The evaluation forward pass runs in **fp32**
(`FT.predict(model, {**cfg, "amp": False}, ...)`; training keeps its AMP), and **all four DenseNet comparator arms
are re-scored in fp32 from their saved checkpoints** — no refit, no seed change, no hyperparameter change, no
checkpoint selection. The fp16 rows are **not deleted**: the registry is append-only, the fp32 rows name them in
`extra.supersedes`, both sets are reported, and the agreement figures above are quoted so a reader can see the fix
changed nothing of substance for the stable arms. The lifting of "nothing already registered is re-scored" covers
**these four DenseNet comparator arms only**, because the cause is our own evaluation path; it is not a precedent
and extends to no candidate arm, no other comparator and nothing on a test block.

**Code.** `--rescore-fp32` (eval stage only; refuses a refit, any arm outside the four DenseNet comparators, and a
second fp32 re-score); fp32 artefacts are written beside the fp16 ones with a `_fp32` suffix. Test:
`tests/test_litev2_eval_precision.py::test_evaluation_calls_the_forward_pass_without_amp`,
`::test_the_script_has_no_amp_evaluation_call_left`,
`::test_rescore_is_only_for_the_four_densenet_arms_and_only_once`, `::test_rescore_refuses_to_refit`.

## Entry 13 — the published DenseNet recipe at backbone rate 3e-4 is unstable in our hands

**What was measured.** In fp32, with every weight finite and the final epoch losses ordinary (-0.59 to -0.69
against -0.71 to -0.72 at 1e-4), both 3e-4 arms still predict absurd values on a small number of unseen chips:
`P3a_densenet_lr3e-4` seed 1 reaches **10^1494** units (7 rows past the range of the `10**x` back-transform, 22 of
2,020 rows above 10^4 units, 19 water bodies) and `P3b_densenet_parity_lr3e-4` seed 0 reaches **10^511** (5 rows
past the back-transform, 44 rows above 10^4 units, 36 water bodies). This is a property of **the published recipe
at that learning rate in our hands**, not a property of DenseNet: we do not know whether the original authors
would see it, and the 1e-4 configuration — the configuration the pre-registered tie rule of DS-11 keeps — is
stable, as is `val_p2` at both rates and both precisions.

**How it is reported (lead ruling, 2026-11-12, item 2).** Both 3e-4 arms are registered with whatever the frozen
scorer returns. **No clipping, no winsorising and no post-hoc change to any comparator's prediction.** Where the
frozen scorer returns a non-finite primary metric, the row records `mdsa_not_finite` with the counts above in
`extra.instability` (rows non-finite, rows above 10^4 units, rows past the back-transform, maximum log10
prediction, water bodies affected, per seed), plus the median |Δlog10| of the same rows, clearly labelled as a
descriptive statistic of M7 and not a protocol metric. The frozen scorer, the thresholds and the metric
definitions are unchanged, and `sentinel/models/lite/evaluate.py` is not edited.

In M7's words, and the reason this is safe: **an unusable comparator is trivially beaten, so reporting it honestly
costs the candidate nothing and hiding it would cost the record everything.** DS-11 (both seed-0 runs reported,
the tie keeping 1e-4), Q7 (both rates on P2) and open point (e) (P3a and P3b run and reported whatever they show)
are all satisfied by reporting, never by omission.

Test: `tests/test_litev2_eval_precision.py::test_the_instability_record_counts_and_changes_nothing`,
`::test_a_target_the_frozen_scorer_cannot_score_still_gets_a_row`.

## Entry 14 — no training-time instability check existed for this round's fits

**What was absent.** A non-finite loss at a single step has always raised `FloatingPointError` in
`sentinel/models/litev2/fit.py`, but nothing recorded an epoch loss that spiked and recovered. The instability of
entry 13 was visible during training — `P3a_densenet_lr3e-4` seed 0 reached an epoch label loss of **30.7 at epoch
10** and 13.3 at epoch 20 before settling to -0.65 — and the harness recorded no event, so the instability was
first seen in the predictions, after the fits had finished. **Every fit of this round up to 2026-11-12 02:00 EST
(the 8 corrected-label re-runs, the 12 DenseNet fits) ran without such a check.** No fit is repeated for this
reason, and nothing already fitted changes.

**What was added (lead ruling, 2026-11-12, item 3).** `fit.loss_event` records, in `info['loss_events']` and in
the training log, every epoch whose loss is non-finite or is more than `LOSS_SPIKE_FACTOR` = 5 times the median of
the finished epochs and above `LOSS_SPIKE_MIN` = 1 in magnitude. It is a record only: no early stop, no
learning-rate change, no checkpoint selection, so it cannot change what any later fit produces. The epoch
histories of this round's finished fits are on disk in each run's `fit_seed<s>.json`, so the events of the fits
made before the check can be reconstructed from them. Test:
`tests/test_litev2_eval_precision.py::test_a_loss_spike_and_a_non_finite_epoch_loss_are_recorded`.

## Entry 15 — a failed comparator evaluation went unreported for six and a half hours

**What happened.** M7 watched the chain status files with a 30-minute monitor that expired at 2026-11-11 14:44 EST
with nothing re-arming it, and reported the DenseNet block as healthy at 14:37 EST. The first failed evaluation
(20:08:22 EST) was found by the lead at 02:58 EST on 2026-11-12, 6.5 h later. No number was affected — the gate
held and no candidate fit started, which is what the gate exists for — but the hole in the comparator set was
invisible for that time.

**Standing rule adopted (lead, 2026-11-12, item 4): the gate, not the chain, is the acceptance test.** Before any
block of work is called done, three things are checked and quoted in the report: every job's exit code, the
registry rows per arm and target, and `H.missing_comparators` for both evaluation blocks.
