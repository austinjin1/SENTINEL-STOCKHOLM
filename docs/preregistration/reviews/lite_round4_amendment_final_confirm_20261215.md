# Final confirmation before the stamp of entry 24 (Lite round 4)

**Reviewer:** the independent reviewer of the earlier round-4 reviews (AI-assisted). Written 2026-12-15.
Read-only, CPU only, nice 15. Keys and file hashes only; no label value of any set was read; no registry row was
written.

**Inputs checked**
- `docs/plans/round4/entry24_recheck_fixes_20261215.diff`;
- `docs/plans/round4/valpm7_scorer_fixes_20261215.diff`;
- the amendment as it now stands; the novelty file (21:31);
- pin 04: row `20c0f319df37`, `lite_r4_codepin_04.json`, sha256 recomputed as `9f41056d…44b6` (matches);
- the coordinator's addition, pin 05: row `6b487d5200c5`, `lite_r4_codepin_05.json`, sha256 recomputed as
  `9642920fb0bf…ec88a` (matches);
- the live pin-05 `dev-predict` job.

## Verdict: PASS — entry 24 can be stamped

**For the stamp.** Every text fix is in, the novelty file is adequate, and the scorer's hash substitute is sound.
No FRESH-S label value is returned, logged, summarised or used anywhere.

**Two items bind before `dev-score` uses the VAL-PM7 predictions; neither affects the stamp:**
- **(c3)** the pin-05 pass runs no reproduction check;
- **(d)** the word "read" needs a precise definition.

---

## (a) Text fixes: all present (verified in the amendment as it stands)

| Fix | Where | State |
|---|---|---|
| 4-year cap in the §24.6 table | l.176: "up to the 4 most recent earlier years (C1a) / the 2 most recent (C1b)" | ✓. No "all earlier" remains in the amendment or the plan (grep) |
| One item per year | §24.8 l.212-213: "the latest acquisition date in that year, and on that date the most interior DOQQ (`naip.sites_in_items` … then `r4hist.history_pairs`)" | ✓ matches `r4hist.py` l.92-96 |
| Accuracy wording | l.221-223: "co-registered … to within NAIP's horizontal accuracy, which is metre-level between cycles; the crop and resize interpolate" | ✓ |
| C1 ablation ≠ C0 | l.236-238; the C0-vs-ablation difference is reported separately | ✓ (C0 takes raw DN: `litev2/fit.py` `build_tensors`) |
| 1/16 DOQQ statistics | l.226-227: "1/16-decimated read … over pixels that are non-zero in every band" | ✓ matches `stac.naip_scene_stats` (decimation 16; `valid = (a > 0).all(axis=0)`) |

The only change to the stamped content beyond these is the pin reference (pin 04) and the binding scope sentence.
Both are correct.

## (b) Novelty file: adequate for the FIC scope sentence

- **Queries.** All of my re-check queries are added, with hit counts: WorldView, Pléiades and PlanetScope Secchi;
  metre-scale; aerial photographs; smartphone; aerial turbidity ML. The two hits I found by relevance search
  (HydroColor; Sensors 2022) are carried as [S].
- **EGU26-8119 [V]** is summarised with specifics: Deng, Pan, Yang, Gharabaghi; PlanetScope SR; target total
  phosphorus; one lake; station-level hold-out. It is correctly judged not the same task. It shares the KD design,
  which Lite tested null.
- **QAA-RGB as [S+].** This is acceptable: the record was opened, but the publisher page and Crossref carry no
  abstract (as the coordinator confirmed). The "not the same task" reasoning (physics-based; needs atmospherically
  corrected Rrs; NAIP is uncalibrated DN) rests on what the algorithm *is*. That does not depend on the unread
  abstract.
  - **Minor:** the sentence "It reports no evaluation at unseen water bodies" does depend on the unread abstract.
    It should read "no evaluation at unseen water bodies is known to us (abstract not readable)". Non-blocking.
- **Scope sentence** (amendment l.27-31, novelty file conclusion): "the first *learned* Secchi estimator from
  single-date 4-band sub-metre aerial DN imagery (NAIP type, no atmospheric correction), evaluated at water bodies
  unseen in training". It names six neighbouring classes and excludes "first at these lakes" and "first from aerial
  imagery". This is honest and adequate.
- **The database substitution** is disclosed for the lead to accept: OpenAlex, Crossref and arXiv in place of
  Scopus and Scholar. **I recommend accepting it.**

## (c) The VAL-PM7 scorer (pin 04, then pin 05)

**Reconstructing the versions.** Saved copies in the session scratchpad hash to the pinned values:
- `atlas/tree15/scripts/eval/lite_r4_valpm7.py` = pin 03 (`d35866ac…`);
- `m7r4/lite_r4_valpm7_next.py` = pin 04 (`f76d942f…`).

The pin 03 → 04 diff I computed is **byte-identical** to `valpm7_scorer_fixes_20261215.diff`.

**(c1) The labels_sha256 substitute: sound.**
- `valpm7_rows` (now l.94-113) checks the sha256 of `labels_national2b.parquet` and of `lite_split_national2b.json`
  against lock 03's `inputs_sha256`. Today:
  - labels file `2969c729dc96…27e4`;
  - split file `03f0114a8683…5663`.
- Both values equal the hashes in the **stamped TF25 lock** (`lite_tf25_lock.json` `sources`, 2026-12-07). So the
  file is byte-identical to the one every stamped round-3 step used.
- A byte-level file hash implies the content hash `labels_sha256`, so it is **stronger** than the content hash, not
  weaker. It also needs no decode of label columns.
- See (d) for the caveat on M7's stated reason.

**(c2) view="v2" and the threads note: verified.**
- The filter `any(y_*) | any(cens_* ≠ 0)` (l.112-113) is exactly `labels2b.role_frame`'s `view == "v2"` rule
  (`labels2b.py` l.441-443).
- The threads note "4 (look: 6 …)" is in both the config (l.141) and the registry row extra (l.167). The docstring
  wording ("no other row is returned; Arrow may decode whole row groups internally") is now accurate.

**(c3) LightGBM memoisation: matches the look, but the pass now skips the look's reproduction check (fix before
`dev-score`).**
- `memoize_lightgbm()` is called before `frozen_scripts` and the pre-claim refit (l.147), as in the look's
  `cmd_predict` (`lite_tf25_look.py` l.969). One fit per (params, data), reused post-claim: that is D23-18. ✓
- The pin-03 pass (`37201c2aba94`, no memoisation) recorded `identical: false` for S3/S7 Secchi, with
  `tolerance_check.pass = true` over 59 cells. ✓ as stated.
- **But the look's `cmd_predict` also runs `reproduction(base, pre, read_registry())` *before* `predict_rows`, and
  refuses on failure** (`lite_tf25_look.py` l.972-975). The VAL-PM7 wrapper does not.
  - With memoisation, `predict_rows`' post-claim check is an identity: pre equals post, so `bad` is empty and no
    tolerance check runs (`predict_rows` l.380-388).
  - **So nothing in the pin-05 pass verifies that its refits reproduce the registered validation numbers.**
- **Fix (pin 06, or a recorded post-hoc check before `dev-score`):**
  - call `rep = LOOK.reproduction(base, pre, read_registry())` after the pre refit;
  - refuse if `rep["check"]["pass"]` is false;
  - store `rep` beside the predictions.

  This reads only train and validation rows. Until then, the pin-05 predictions are not usable for G3 or B4.

**Coordinator's addition, pin 04 → 05.**
- The pin-file maps differ in exactly one entry, `scripts/eval/lite_r4_valpm7.py` (`f76d942f…` → `b52d4b94…`). The
  current file hashes to the pin-05 value. All 106 pin-05 entries verify.
- The code diff is limited to the two stated items:
  1. **`--supersedes`:** the argument and its recording in the config and the registry row (`supersedes=a.supersedes`);
  2. **a per-pin prediction directory** `OUT / pin.stem` that refuses to overwrite a non-empty directory. Every
     `OUT` reference in `cmd_predict` becomes `out`.
- No row, label, model or threading logic changed. ✓

**The live pin-05 `dev-predict` (`--supersedes 37201c2aba94`; GPU job `lite_r4_valpm7_pin05`, started 21:49).**
- Its **prediction rows** are VAL-PM7 only:
  - `valpm7_rows()`: the hash-verified dev keys, a row filter on those 843 ids, and `assert_disjoint` against
    lock 03;
  - `D.load_chips` on those ids only;
  - `predict_rows` on those rows, with labels set to NaN before the tensors are built.
- Like the TF25 look, it also loads the **training and national-validation rows** for the refits
  (`base_inputs` → `RW.train_rows` / `RW.eval_rows`). `EVAL_BLOCKS` is only `national_val` and `val_p2`
  (`rows.py` l.37), and `role_frame` refuses every test role. No FRESH-S, Test-N, `test_time_n`, `test_p2` or TF25
  row is returned.
- So "reads only VAL-PM7 rows" is true for the rows it scores. It is not true for the process as a whole, which
  necessarily reads train and val rows to refit.
- **Process note.** The scorer (pinned in pin 03) was edited at about 21:46–21:48 while the pin-03 history
  extraction (started 21:26) was live. That is the same rule as R4-INC-1. It is harmless here, because the
  extractor never imports the scorer, but it should be logged.

## (d) No FRESH-S label value read: TRUE in the operational sense; one precision for the record

**What holds.**
- No round-4 code returns, logs, summarises, scores or fits on a FRESH-S label.
- Every lock and audit read key columns only.
- No FRESH-S prediction or score file exists. `valpm7_pred/` holds the pin-03 pass and the `lite_r4_codepin_05/`
  directory.
- All `lite_r4` registry rows carry `label_values_read: false` or are development rows on train, val or VAL-PM7.

**The precision.** M7's reason for the substitute ("recomputing `labels_sha256` would materialise FRESH-S label
values") is correct for that hash. But **every** Lite development process already does exactly that:
- `labels2b.role_frame` → `load_labels` (l.397-403) reads the **whole** table and hashes all rows' label columns;
- that includes FRESH-S chips (role `excluded`), every time train or val rows are loaded.

That covers:
- this VAL-PM7 pass, through `base_inputs`;
- the C2 screen;
- every national-2b development job since November.

The values exist only transiently inside an integrity hash. They are never returned, compared or used. This is not
leakage.

**Recommendation.** The stamp text should define "no FRESH-S label value read" as "no FRESH-S label value returned,
logged, summarised, scored or used in any fit or decision; the whole-file integrity hash of the national-2b label
table is the sole exception". The claim is then exactly true as stated.

## Summary for the lead

- **Stamp entry 24: yes.**
- Accept the OpenAlex/Crossref/arXiv substitution.
- Optionally soften the one QAA-RGB sentence.

**Bound before `dev-score` (and before any G3 or B4 number):**
1. add the pre-claim `reproduction` check to the VAL-PM7 pass (pin 06), or run and record it for the pin-05 refits;
2. adopt the "read" definition in (d);
3. log the pinned-file edit made while the pin-03 extraction was live.

**Still open from the previous confirmation:** C1's training-time code must be pinned and reviewed before any C1 fit.
