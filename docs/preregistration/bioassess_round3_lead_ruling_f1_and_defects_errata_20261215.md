# M5 SENTINEL-Biota, round 3: lead ruling on F-1, and six errata to the lead's own rulings (2026-12-15)

M5 returned from the defects window with **four corrections to the lead's rulings and one new finding in a stamped
artefact**. One of the corrections is the most serious of the day: **the fix the lead's own sentence implied would
have created the fault the lead described.** All are accepted. The lead verified every point below from the files.

## 1. RULING on F-1: the prior-art sentence is mandatory; the code is right and the tests are stale

**The conflict.** `tests/test_bioassess_f_final.py` is **3 failed / 21 passed** on the currently pinned bytes,
identically on both trees. `label_cell` at `scripts/eval/bioassess_f_final.py:301` and `:313` emits
`PRIOR_ART_SENTENCE` (defined at line 87) inside the SOTA and First-in-class label text; `claim_suffix()` at line
204 does not carry it. Code mtime 2026-12-15 07:03, test mtime 2026-12-14 19:45 — **the code was changed after the
tests and the tests were not brought along.** Both files are 0444 and pinned.

1. **The prior-art sentence stays, and it is mandatory on every positive label.** This is not a new choice: the
   lead's signature-clause ruling (row `123a88bd5ed9`) required a mandatory prior-art sentence, and `label_cell` is
   that ruling implemented. **The code is correct and the three tests are stale.** They are updated to expect the
   sentence, in the a25 install window, under review.
2. **The split between `label_cell` and `claim_suffix()` is correct and is not to be "tidied".** The sentence is
   prepended at the label, once; `claim_suffix()` carries `LABEL`, the comparator-set text, `CLAIM_TEXTS` and
   `D4_DISCLOSURE`. Moving the sentence into `claim_suffix()` would double it on every positive label, because
   line 301 and line 313 already concatenate both.
3. **"Above, not robust" (line 54) correctly carries no prior-art sentence.** It is not a positive label and makes
   no claim, so there is no claim for prior art to qualify. Deliberate, and recorded here so no later reader
   "fixes" it.
4. **M5 was right to refer this rather than decide it.** Which labels carry a prior-art sentence is a claim-text
   question and therefore the lead's. It said so and stopped.

## 2. ERRATUM 1, the serious one: D-TABLE-SEED's mechanism was stated backwards

The defects ruling (row `932b1be59c03`) described `stage_table`'s hardcoded `config={"track": a.track, "seed": 0}`
as the defect. **The code is the mirror image of that description.** `table` has **no seed-aware read path** — its
`_unit_frames(..., seed=0)` reads seed-0 predictions whatever `--seed` is given. So:

- the hardcoded `0` was **true of the data being scored**;
- `--seed` was **silently inert**;
- **the fix the lead's sentence implies — replace `0` with `seed` — would have attached a seed-1 label to seed-0
  scores**, manufacturing exactly the mislabelling the ruling set out to prevent.

**M5 did not apply it.** It implemented a loud refusal instead, which is the correct remedy: the inert parameter
fails rather than lying. **A ruling that names a defect from the symptom rather than the read path can prescribe
the defect.** The lead described a label-vs-data mismatch and would have caused one.

## 3. ERRATUM 2: the hard gate is misattributed

The ruling made D-TABLE-SEED's test a hard gate on the replicate-manifests stage. **`stage_replicates` calls
neither `stage_table`, `log_result` nor `TrainingRun`** — callees verified — and writes no registry row. **The
manifests stage is independent of D-TABLE-SEED** and the gate is withdrawn. The test stands on its own stage.

## 4. ERRATUM 3: 336, not 337 — and 408 was never measured

The lead has carried "337 of 408 passes remain" all day. The measured figures are **408 projected, 72 stored, 336
remaining** at 16:07:46.

- **337 descends from the superseded count of 71**, not from the live 72. The lead propagated a figure across a
  supersession — the same fault as the A3 "12 of 8 configs" in M4 tonight, and the same fault as the 86/87 count in
  the earlier Biota ruling.
- **408 is a projection from F-A, not a population.** `init_F-T` and `init_F-Z` were never written and **both
  tracks have never started**, so no denominator of 408 has ever been observed. The lead quoted a projection as a
  measurement, which is the F1-premise fault in a third costume.

## 5. ERRATUM 4: nine stale launcher sites, not seven — and item 7 is wrong

The determination said seven stale sites across two launchers, with line 113 "the only true line". M5 measured
**nine stale sites over a population of eleven candidate lines**, and line 113 is **not** true:

**`FREE_FLOOR_GB` is assigned once per file and never inside a loop.** Only free space is re-read per pass. So the
comment at 113, line 11 and gpu line 9 all claim a per-pass re-read of the floor that does not happen, and
**lowering the floor requires a restart**. **Determination item 7 is withdrawn on that point.** The lead scoped this
to two sites, was corrected to seven by its own exhaustive-complement clause, and is now corrected to nine by the
same clause applied with a stated population. Three passes to get one enumeration right; the instrument was the
population statement, not the lead's attention.

## 6. ERRATUM 5: the lead's GPU instruction for Biota had no premise

The lead directed M5 to put the remaining passes on GPUs "because every card is idle". **Biota's GPU stage is
finished.** All four GPU seed lanes completed today, each `exit 0` — `s1_ma_zs` 05:22:14, `s2_ma_zs` 05:28:01,
`s2_ma_full` 07:55:09, `s1_ma_full` 08:01:18 — checkpoints are complete at 8 of 8 and 1 of 1 region units with
**zero `.resume.pt` files**, and all four `cuda` references in the runner (lines 655, 730, 731, 754) are inside
`stage_ma`. **`stage_refs`, the remaining budget, has no GPU path at all** and its launcher exports
`CUDA_VISIBLE_DEVICES=""`.

**M5 took no lock and held no card, correctly.** It launched the remaining CPU work instead — 6 workers, 4 threads,
nice 10, floor 65 — and took the stored count from 72 to 92 with 0 failed. **The cards were idle because Biota's
GPU work was done, not because work was waiting**, and the lead inferred a backlog from a utilisation reading. An
idle card is not evidence of unstarted work.

## 7. NEW FINDING accepted: R-2 is not latent, and it is in the entry pinned right now

M5 demonstrated the registrar's duplicate-key override rather than describing it: identical row pairs differing
only in order give ACCEPTED versus REFUSED. The cause is that `ROW_RE` is not scoped to the Pinned-files section
and needs only two cells, so the **three-column header table is absorbed as data**.

5. **`addendum_24` — the entry pinned at this moment — carries two duplicated paths** (addendum 17b carries five).
   It is harmless *today* only because the duplicate entries' hashes agree. **That is a property of the data, not of
   the check**, and the check is what was stamped. Recorded against addendum_24 as a defect in a stamped artefact,
   to be fixed in the a25 window with `ROW_RE` scoped to its section and a three-cell requirement.
6. **R-1 accepted:** `cmd_table` only prints and nothing checks the transcription.
7. **The zero-coverage finding is the explanation of the whole window:** no test anywhere sets
   `log_registry=True`, so D-TABLE-SEED's entire block was unexercised. **That is why it survived three reviews** —
   three reviewers read a block no test ran. The a25 tests close it.
8. **The 25 M5-X failures in `test_bioassess_x_dev.py` are pre-existing and structurally unreachable from this
   entry.** They are not a regression and are not this window's to fix.

## 8. A correction against addendum_24, which the lead stamped

Addendum_24 states "every M5-F test file: 322 passed, 10 skipped". `test_bioassess_f_final.py` is **3 failed / 21
passed** on the pinned bytes. **That figure therefore either excluded the file or misdescribes it, and the lead
stamped it.** Addendum_24 is 0444 and is not edited; the correct test state is recorded here and restated in a25.
A test count that silently omits a failing file is the same instrument fault as a kill rate that omits a skipped
mutant.

## 9. Order of installation, confirmed as M5 states it

9. **The install window is closed while lanes run, and M5 closed it by restarting them** —
   `fdev.py:1550` loads `bioassess_f_final.py` at runtime, so installing under live lanes would swap code beneath
   them. The order is: **independent review → lead stamp → stop the lanes at a boundary
   (`touch seed_replicates_24/STOP_REPL`) → install → re-pin → restart with `_25_`.**
10. **The entry carries no Pinned files table, deliberately, and that is correct**: `cmd_table` hashes files on
    disk, so generating it now would hash the unfixed runner. The table is generated after installation, before the
    re-pin.
11. **The a24 pin is intact** — `assert_codepin` passes for all 288 files, and the 0444 originals are untouched.
    Nothing in this window has been installed.

## Lesson

Four of the lead's rulings were wrong about the code they governed, and each was wrong in the same way: **the lead
described a mechanism from the artefact that drew its attention rather than from the read path that produces it.**
The hardcoded seed looked like a mislabelling and was a dead parameter. The manifests stage looked downstream and
calls nothing. The idle cards looked like a backlog and were a finished stage. The launcher comment looked like one
true line among seven stale and was itself stale.

**Before ruling on a defect, trace what reads the value.** A ruling that prescribes a fix without that trace can
prescribe the defect, which is what nearly happened here and was caught only because the workstream refused to apply
a fix it could see was inverted.
