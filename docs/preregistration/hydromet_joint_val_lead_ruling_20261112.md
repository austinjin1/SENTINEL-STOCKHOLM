# SENTINEL-Hydro (M6) — lead ruling on the joint validation scoring step

**Written by the lead:** Thu 12 Nov 2026 1:02 AM EST.

**Status.** Read-only (0444). This ruling fixes **how** the joint validation step is run and what it may conclude,
before any number of it exists. It does **not** release the step: `HOLD_VAL_SCORING` stays in place and is lifted
by a separate, dated lead message once the condition of §2 is met. It is not a stamp, it authorises no test look,
and it issues no label.

## 0. What this rules on

- The lever engineer's procedure document, written 2026-11-11 13:09 EST at the lead's request, sha256
  `ee328554994206343c95ebef45f25168cb9f97bdfe4971c505f35b9191db0357`. It is a procedure, not a result; the
  engineer states that no validation prediction file has been opened or joined to labels. This ruling is read
  together with it: where the document and this ruling differ, this ruling wins.
- Terminology, as the document sets it: **Step A** is the joint VALIDATION step that `HOLD_VAL_SCORING` gates.
  **Step B** is the later T-B/N2 TEST look under a lead-written `FREEZE_hydromet_test_b.json`. This ruling is
  about Step A only. Nothing here touches Step B, and the lever engineer runs no part of it.

## 1. Why the step exists, and what it can never do

Under amendment A4 no lever model is or can become a claim candidate this round. Step A therefore decides nothing
about the levers. Its one purpose is the co-scoring condition of the arch-v2 rulings §2.2: a claim model may not
carry a label on an endpoint where its point estimate is not better than that of every lever model scored in the
same look, and that condition needs a lever number computed on the same rows as the arch-v2 number.

The validation cell has been used for selection in six earlier cycles. Every number of Step A is therefore
**descriptive**: it earns no label, supports no "state of the art" or "first in class" wording, and is reported as
a validation parity figure on a cell that has been selected on. The `split` field of every row says so, as the
document's §5 already has it.

## 2. One step, both prediction sets, and not before the arch-v2 members exist

The engineer's §3 makes the decisive technical point and the lead adopts it as the reason for this ruling: a
site-endpoint cell enters only if it is finite for every model in the look, so **the row set is a function of
which models are in the look**. Scoring the levers alone and the arch-v2 arms alone gives two different row sets,
and a §2.2 point-estimate comparison across them would not be like for like. In the engineer's words, "two runs
cannot be patched afterwards".

- **Ruling.** Step A is **one invocation** of the scorer over the lever prediction directories and the arch-v2
  prediction directories together. A run over the lever members alone is not authorised, now or later, because it
  would fix a row set that the arch-v2 comparison would then have to live with.
- It follows that Step A cannot run yet. Entry-1 lead rulings §2 says: "No validation-cell number of any arch-v2
  arm, reference or stack exists or is computed before the lead's go for that step". The arch-v2 arms have no
  validation-cell number and no release for that step, so the hold stays. Step A is released by a dated lead
  message once (a) the arch-v2 members that are to be in the look have their validation predictions on disk, and
  (b) the lead has given the go for the arch-v2 validation step itself.
- The model set of that one invocation is fixed **in writing by the lead before it runs**, not chosen by either
  engineer at the prompt. If the set has to change afterwards, that is a new invocation with a new lead ruling and
  a stated reason, and both invocations' rows stay in the registry, each marked with the set it came from. Nothing
  is silently re-run.

## 3. Who runs it, and the division of reading

- The lever engineer runs the single invocation, because the scorer is its code and takes an arbitrary list of
  prediction directories.
- The arch-v2 engineer names its prediction directories to the lead in writing; it does not run the step and does
  not read lever artefacts. The lever engineer reads the arch-v2 **prediction** files and nothing else of that
  workstream — no checkpoint, no inner table, no run record.
- Neither engineer reads a label value of any protected row at any point. The scorer joins predictions to
  validation labels, which is what it is for; no other reader of this step opens a label column.

## 4. Conditions of the single invocation

- The seven refusals of the document's §6 are conditions of this authorisation, not features: the hold check
  before anything is loaded; the prereg-snapshot equality check with the row id stored beside every result;
  refusal of any prediction file whose `split_sha256` differs from the live split or that is marked smoke; no test
  block and no test-role site; no `FREEZE_*.json` and no label; nothing of England; and no track-N cell.
- **Inputs are not identical and the tables say so.** The arch-v2 arms use the v2 US input set (26 dynamic
  channels); the lever members use v1 inputs plus upstream forcings. Every table of Step A carries a column naming
  each model's input set, and every write-up that quotes a Step A figure says in words that the compared models do
  not see the same inputs. Same rows and same metric code are the claim; same inputs is not, and must not be
  implied.
- The GBM bag's own gain from the lever data is reported next to each lever configuration, as the document's §4
  has it, so that a lever effect is never read as a model effect.
- Every row carries the per-seed signs of the three single-seed lever models, the number of basin groups and the
  bootstrap method, and `ci_method` states that the interval is descriptive.
- Cost is one CPU process at 6 threads, no GPU, no new fit. The engineer's 25-45 minute figure is an estimate
  extrapolated from the v1 cycle-6 scorer, not a measurement, and is reported as an estimate; the measured wall
  time of the invocation goes into the record.

## 5. Track N is not in this step

The track-N validation cell is a different cell with a different unit of analysis and its own script. Including it
in this authorisation would widen what one released step may touch, for no gain to the §2.2 condition on the main
cell. **Ruling:** the track-N validation cell stays on hold and gets its own lead ruling when the track-N arch-v2
numbers are due. `sota_hydromet_trackn.py` keeps its own hold check.

## 6. England

Unchanged and restated because this ruling touches a scoring step: no England reading is read, QC-summarised,
aggregated, fitted or scored before the lead's stamped T-E entry. Neither England split file exists and neither is
written by this step.

## 7. How this file is read

- This ruling fixes the procedure; a dated lead message releases the step. Neither alone is enough.
- Where this file and a lead message differ, this file wins; where it and the engineer's procedure document
  differ, this file wins.
- The id of this file's registry row is recorded in the campaign decisions file.
