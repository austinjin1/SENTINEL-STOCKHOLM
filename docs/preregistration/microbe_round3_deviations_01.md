# M3 SENTINEL-Microbe — round-3 deviations file 01: per-domain final models fitted before the NEON look (option 2)

**Date:** 2026-12-07. **Author:** M3. **Authority:** the lead's ruling of 2026-12-07 on the NEON look time, which
adopts option 2 and grants no exception to the 2-hour job rule (part 1 A8; part 3 P3-1 "the ≤ 2 h job limit"
unchanged).

**Status:** proposed. It takes effect with the lead's stamp: a lead-written `microbe/prereg_snapshot` row that maps
this path to this file's sha256. Once stamped it is never edited.

## 1. What changes

**Protocol §8 and amendment §7.7, as designed before this file:** the scorer fitted every per-domain final
configuration inside the open claim:
- on development events outside domain g;
- then predicted the holdout events of g;
- for M\*, M\*_GEO and every reference, the tuned grids included.

Development timings put that at roughly 20–30 hours at 6 threads in one claim tied to one process, which the 2-hour
rule forbids.

**Now (option 2):**
1. **Every per-domain final model and reference is fitted BEFORE the claim** by `scripts/eval/microbe_prefit.py`.
   - Families and routes:
     - family P on the `timeout` route;
     - family P on the `reserve` route, with sample descriptors off as before;
     - family G on the `timeout` route.
   - Each uses exactly the training rows the stamped protocol defines for that fold: the development (.002, before
     2024-01-01) events outside g, plus the .001 2017–18 events outside g on the `lodo_x001` track.
   - **No test row is read.** The design is the development design, `load_design()` without holdout. The GEO training
     labels come from `microbe_geo.load_dev_targets`.
   - Each job runs for at most 2 h, chunked and resumable, inside `TrainingRun`. A unit already written is never
     refitted: a state is written once.
2. **The fitted states are files.** Each is pinned by sha256 in a manifest (`prefit_manifest.json`), together with
   the model, seed, family, route, domain, targets, the sha256 of the training ids, and the code-pin row it ran under
   (P3-1). The freeze candidate pins the manifest, and the lead's FREEZE pins it.
3. **The claim only loads, predicts, seals and scores.**
   - `scripts/eval/microbe_final.py` and `sentinel/models/microbe/geo_look.py` load each pinned state, refuse when its
     sha256 differs from the manifest, and predict the test rows.
   - The manifest and every state file are verified **before** the claim, so a mismatch never burns the look.
   - Nothing is fitted inside the claim.

## 2. Why the fitted models are the same models

`sentinel/models/microbe/prefit.py` splits the existing `baselines.fit_predict` and `v4mr.fit_predict` into a fit on
the training rows and a prediction on any rows:
- same feature builders, estimators, seeds, and inner-CV selection for ridge and the tuned grids;
- feature selections stored by identity (genus or unit labels), so a design that also holds test rows rebuilds the
  same columns.

`tests/test_microbe_prefit.py` shows on synthetic data that the prediction equals `archv2.fit_predict`'s **exactly**
(`assert_array_equal`), for all 13 models the look uses. It also shows that adding rows with new sequences changes
nothing, and that a label of a non-training row never enters a fit.

## 3. Why this is allowed, and stricter rather than looser

- **The models are fixed before any test label is seen.** That mirrors the protocol §10.5 Test-B rule, under which
  the per-domain fits of the primary test are saved with their sha256 and re-used.
- **Nothing in the hypotheses, families, references, splits, seeds, metrics or Holm denominators changes.**
- The claim window shrinks to loading and predicting, and every fitted artefact is hash-pinned before the claim.

## 4. Records

- **Code-pin entry:** registered by `scripts/eval/microbe_code_pin.py` before the first pre-fit (P3-1). The id of its
  registry row (experiment `microbe_round3/code_pin`, `extra.pre_review` = true) is carried by every manifest entry.
- **Pre-fit artefacts:** `sentinel_runs/microbe/prefit/` and `prefit_manifest.json`, with their sha256 recorded in
  the execution log.
- **The independent review** (I-05; commissioned under P3-1 in parallel with the pre-fit) covers `prefit.py`,
  `microbe_prefit.py`, the pinned-state path of `microbe_final.py` and `geo_look.py`, and the candidate writer.
- **If the review finds a defect that affects a pre-fitted state,** the state is re-fitted under a new code-pin entry
  and the old manifest is superseded. Nothing is final before the review passes and the lead stamps it (P3-1 step 5).
