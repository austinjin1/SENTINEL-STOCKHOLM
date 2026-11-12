# SENTINEL-Lite (M7) — lead rulings 02: the fp16 evaluation defect, the 3e-4 instability, and the new code state

**Written by the lead:** Thu 12 Nov 2026 3:18 AM EST.

**Status.** Read-only (0444). Ruling R-02 of the stamped rulings file says that a change of any pinned file voids
the stamp until a new lead row exists. Three files of the pinned code record have changed under the ruling below,
so this file and its registry row are that record. **The stamp of 2026-11-11 stands**; the four stamped files are
unchanged and were re-hashed by the lead before this file was written.

## 1. The defect, as diagnosed

Two of the four DenseNet comparator arms could not be scored: `litev2_P3a_lr3e-4_eval` and
`litev2_P3b_lr3e-4_eval` both raised `non-finite predictions on national_val`. The workstream was asked four
questions and answered all four from the saved checkpoints, without refitting anything. **There are two separate
causes.**

- **Ours.** The evaluation forward pass ran under fp16 autocast, inherited from the training configuration. For
  `P3b_lr3e-4` seed 2 the 17 non-finite rows are *entirely* that artefact: in fp32 the same rows predict 0.29,
  0.698, 0.496, 0.900, 1.303 and 0.840 and the whole block is finite. For the stable arms fp16 and fp32 agree to a
  median of 0.0002 and at most 0.016 in log10, which is why the defect was invisible until it was not.
- **Not ours.** `P3a_lr3e-4` seed 1 and `P3b_lr3e-4` seed 0 predict absurd values on a handful of unseen chips
  **even in fp32** — up to 10^1,493.8 and 10^510.7 units, on 22 and 44 chips of 2,020. Every weight of every seed
  of every arm is finite and the final losses are −0.59 to −0.69 against −0.71 to −0.72 at 1e-4, so the fits did
  not diverge in the usual sense; the instability shows in the early epochs (a label loss of 30.7 at epoch 10) and
  then off the training rows.
- Scope: `national_val` only. On `val_p2` all four arms are clean at both precisions, with a maximum log10
  prediction of 2.29 to 2.92.

## 2. Rulings

### L-1 — fp32 evaluation, and a re-score of the four DenseNet arms only

The evaluation path runs in fp32. The four DenseNet comparator arms are re-scored from their **saved
checkpoints**, with no refit, no seed change and no checkpoint selection, so that the comparator set is internally
consistent in one numeric precision.

This lifts the rule that nothing registered is re-scored, for these four arms and no others. The lead's reason,
recorded so the exception cannot be cited loosely: that rule exists to stop a number being recomputed because
somebody disliked it, and to stop a spent look being reused. Neither applies here — these are comparator
**validation** rows, no look is spent, and the recomputation is forced by a defect in our own evaluation path
rather than by the result. The alternative was a comparator set scored half in fp16 and half in fp32, for a saving
of about 0.4 GPU-h.

- The fp16 rows are **kept**. The registry is append-only; their ids are recorded in the new rows'
  `extra.supersedes` per block, and both sets are reported with the agreement figures above.
- The fp32 artefacts are written beside the fp16 ones with a `_fp32` suffix, so nothing an existing row points at
  is overwritten.
- `--rescore-fp32` is refused for a candidate, for any comparator outside the four DenseNet arms, for a second
  fp32 re-score and for any stage but `eval`; each refusal has a test.
- **This is not a precedent.** It extends to no candidate arm, no other comparator, and nothing on a test block. A
  later re-score of anything else needs its own lead ruling.

### L-2 — how the instability is reported

Both 3e-4 arms are registered with whatever the frozen scorer returns. Where the primary metric is not finite, the
arm is recorded as **unstable at 3e-4 — MdSA not finite**, with the counts in the row's `extra` (rows non-finite,
rows above 10⁴ units, rows past the back-transform, maximum log10 prediction, water bodies affected, ensemble and
per seed), plus the median |Δlog10| of the same rows **clearly labelled as a descriptive statistic of ours and not
a protocol metric**. There is no clipping, no winsorising and no post-hoc change to any comparator's predictions,
and none was proposed.

The workstream's justification is adopted in its own words: an unusable comparator is trivially beaten, so
reporting it honestly costs the candidate nothing and hiding it would cost the record everything.

- Two wording conditions. The instability is stated as a property of **the published recipe at that learning rate
  in our hands**, never as a property of DenseNet: we do not know what the original authors would have seen, and
  the 1e-4 configuration — which is also the one the pre-registered tie rule keeps — is stable. And every table
  that reports the national instability also reports that `val_p2` is clean at both rates and both precisions,
  which is where Q7 requires both rates.
- A target the frozen scorer cannot score still gets a row, carrying the flag and the scorer's numbers, so the
  record exists and the H3 gate can close honestly instead of being held open for ever. The flag is not a metric
  and no comparison is computed from it.

### L-3 — the non-strict JSON tokens in the frozen writer's rows

For a target whose primary metric is finite but whose mean-based secondaries are not, the frozen `R.log_scores`
writes `Infinity` and `NaN` tokens into `extra.secondary`. Python's `json` accepts them, so nothing in this
project breaks, but they are not strict JSON and the registry is the record this project will publish.

- **The frozen writer is not touched**, and no existing row is edited. That is the whole point of a frozen scorer.
- The workstream's own rows continue to sanitise non-finite values to `null`.
- The affected rows are listed in the dated deviation file by experiment, model, metric and block, so a reader can
  find every one of them.
- **The benchmark release must emit strict JSON**: the release tooling writes those values as `null` with a
  `non_finite` flag naming the original token, and the raw registry is preserved unchanged as the archival record.
  A malformed public record is not acceptable, and neither is editing a frozen writer's output after the fact;
  emitting a clean release from an unedited archive is how both hold.

### L-4 — the diagnostic GPU time is logged

The two minutes on GPU 0 used to re-predict the saved checkpoints for the diagnosis are entered in the GPU ledger
as a line marked as a diagnosis and not a job of the closed run list. The ledger's purpose is a complete account
of the round's GPU time against the 45-hour ceiling, and a complete account includes small items; what it must not
do is make a diagnosis look like an extra run.

### L-5 — the new code record, and what the stamp's pin now means

The code record `$SENTINEL_RUNS/lite/counts_arch_v2/litev2_code_sha256_20261112.json` (sha256
`bdec91d0b66b40db415e40bfc47ec8e8bfd51b1100ae8052790ccb0c51924047`, 0444) is the description of **the code that
runs from now on**. The 2026-11-10 record (`563894b93a9e27c0bbc3db37af16fbf49be2b55641c7e7a1e0d861c3fabcafe1`) is
unchanged on disk and remains the record of **what was stamped**; the stamp row `5879088974eb` still pins it, and
that pin is correct as a historical statement. Both records are kept, and the new one names the previous record,
the three changed files and the one added file explicitly.

- Any further change to a file of the new record voids the stamp again until the lead writes another row. The
  workstream sends the hashes and waits; it does not score on changed code.
- No row written before this change is re-scored because of it, except the four DenseNet arms of L-1.

### L-6 — the dated deviation file is pinned

`docs/preregistration/lite_arch_v2_deviations_20261112.md` (entries 12 to 15: the fp16 defect and this ruling, the
instability and how it is reported, the absent training-time loss check, and the reporting failure with the
standing rule) is set **0444** at this ruling, at sha256
`8570f12f725e353d97d395c4ac7c831a2b1d37677c3cc745a03240967b52659e`. It is a new file; the stamped deviations file
is not appended to and keeps its bytes.

## 3. The code state at this ruling

| File | sha256 | |
|---|---|---|
| `scripts/train/litev2_train.py` | `6b6c1594e3cd280a4223684384a1d1d1d26b53fa41627a29872e123da3fd0f27` | changed |
| `sentinel/models/litev2/harness.py` | `ea982c47598f130b8d5731e24293177440f75cee1a4b2917cdfbd3c901922347` | changed |
| `sentinel/models/litev2/fit.py` | `0b2ca79cb3be67fdcf3de9cda6a6330e4cf086272bbd9236016803fa16231e84` | changed |
| `tests/test_litev2_eval_precision.py` | `5c22a2d46f4de1ea172d287d13b48bddc2b42cf048705d664cc07979a018e0e4` | added |
| `$SENTINEL_RUNS/lite/counts_arch_v2/litev2_code_sha256_20261112.json` | `bdec91d0b66b40db415e40bfc47ec8e8bfd51b1100ae8052790ccb0c51924047` | new record, 0444 |
| `$SENTINEL_RUNS/lite/counts_arch_v2/litev2_code_sha256_20261110.json` | `563894b93a9e27c0bbc3db37af16fbf49be2b55641c7e7a1e0d861c3fabcafe1` | what was stamped |
| `docs/preregistration/lite_arch_v2_deviations_20261112.md` | `8570f12f725e353d97d395c4ac7c831a2b1d37677c3cc745a03240967b52659e` | 0444 at this ruling |

Tests on this code state: **127 passed, 0 failed** over the twelve `tests/test_litev2*.py` files, including 7 new
ones in `test_litev2_eval_precision.py`. The known failure
`tests/test_lite.py::test_scoring_hash_covers_scorer_import_closure` still fails and remains the record of
deviation 10.

The four stamped files were re-hashed by the lead immediately before this file was written and are unchanged:
amendment `2b369018…8a56`, label addendum `bcbd86de…9049`, deviations `23e6fd87…642c`, lead rulings
`95d5bdcb…d9c29`.

## 4. How this file is read

- The stamp stands. This file records a code change made under L-1 and the rulings that go with it.
- Where this file and a lead message differ, this file wins. It changes no threshold, gate, hypothesis, comparator
  list or claim rule, and it lowers no bar: L-1 makes the comparator set stricter by making it consistent, and L-2
  keeps an unusable comparator in the tables rather than letting it vanish.
- The H3 gate is not closed by this file. It closes when every comparator row of both blocks exists, checked by
  exit code, registry row count per arm and target, and the gate's own missing list.
- The id of this file's registry row is recorded in the campaign decisions file.
