# M3 SENTINEL-Microbe NEON look: independent pre-freeze review (2026-12-15)

Reviewer: independent agent. I wrote none of the code reviewed here, and this review was read-only. The only file
written is this one. No registry row was written, no GPU was used, and no NEON or England test label value was
read. Experiments ran in a scratch copy of the tree under `nice 15` with 4 threads.

**Scope.** The items commissioned for the freeze:
- the GEO extension under ruling I-05, M6 (`sentinel/models/microbe/geo_look.py`, its calls in
  `scripts/eval/microbe_final.py`, `tests/test_microbe_geo_look.py`);
- the candidate `FREEZE_microbe_candidate.json`;
- the look rehearsal (E85–E88);
- the pre-claim guards;
- leakage;
- the new freeze writer `scripts/eval/microbe_write_freeze.py` (coordinator addition 2);
- M3's statement about E87 (coordinator addition 1).

## Verdict: **PASS WITH FIXES**

The GEO extension reads no test label before the claim, and no GEO label before the seal. Every pin of the
candidate matches the disk. The models named are the ones the stamped procedure selects from development rows only.
The pre-fit training rows are disjoint from every test block. The rehearsal's E87 oracle is an independent
restatement of the rule, not a call into scorer code.

There is one blocking item, **F-1**. The H-M3 Holm families are grouped by comparator *name*. Because the frozen
references vary by target, this splits the stamped 16-hypothesis family into families of 4 to 16. F-1 needs a lead
decision before the freeze. It can be settled by a ruling, with no code change (see §7).

---

## 1. GEO extension (ruling I-05; amendment §7.3, §7.4, §7.7)

**Verdict: holds, leak-free.** One deviation from the stamped wording is latent and not expected to trigger
(G-1). The other items are minor.

| Check | Evidence | Result |
|---|---|---|
| Pinned | `geo_look.py` is in the scoring import closure (`scoring_code_files`, 68 files = `TL.frozen_files()` exactly) and in code pin `52334f124db3` (45 files, all match the disk). `microbe_geo.py` is governing-pinned (`4140ac21…`). | yes |
| Predicted inside the claim, sealed with H-M3, `timeout` only (§7.7, §7.4) | `microbe_final.py:108-119`: `GEO.predict` runs before `TL.seal_predictions`; `_folds(..., "timeout", ...)` | yes |
| No label at prediction | `geo_look.predict` (`:119-150`) loads pinned states only (`seed_rule.predict_pinned_seeds` → `prefit.predict_state`, `prefit.py:242-258`). No feature builder (`_b_features`, `_vm_features`, `prefit.py:121-201`) reads a target column. The protected GEO file is never opened. | yes |
| GEO labels only in the scoring window | `scoring_labels` (`geo_look.py:153-174`) requires all of: `check_sealed`, `assert_no_scoring_rows`, not aborted, the claim's host, the freeze sha, and no `geo_not_run.json`. It returns only the sealed `timeout` ids. It is called once, before the first H-M3 row (`microbe_final.py:128-140`). | yes |
| An integrity refusal aborts; any other GEO fault leaves H-M3 intact | `microbe_final.py:115-118` (re-raise `ProtectedDataError`/`ProtectedRowError`; otherwise `geo_not_run.json`); `:285-293` (`geo_family_not_scored`) | yes |
| References (§7.4): `tier0_best` and the stronger of RF/XGB[genus-CLR], tuned or untuned | I recomputed every target from the family-G `neon_dev/lodo_cv` registry rows, independently of the writer. All 8 genus references are the per-target maximum (e.g. ph `xgb_clr_tuned` 0.5308; log_so4 `rf_clr_tuned` 0.2228; log_ca `xgb_clr` 0.3728). The `tier0_best` members match the pinned `cv_archv2/lodo/G/tier0_best_choice.json` (`2960fddeff22…`). | yes |
| Holm across 8 targets per role, both units, positive difference, ≥ 2 targets | `geo_look.py:219-226`, `:260`, `:291`. Keyed by role (tier0, genus), as are the B4 families (`:247-251`, B-1). | yes, but see G-1 |
| Sensitivity (§7.3) is descriptive and never stops the family | `:280-289` through `TL.descriptive_sensitivity` | yes |
| Tests | `tests/test_microbe_geo_look.py`: 7 of 7 pass (scratch copy). Selected end-to-end GEO cases of `test_microbe_ssb_scoring.py`: see §8. | yes |

**G-1 (minor, latent; a lead note suffices).** The amendment says an underpowered target "stays in the family, so
the Holm denominator does not move" (§7.3, `microbe_arch_v2_amendment.md:401-402`; also deviations 01 `:124`). The
code departs from this in two ways:
- `geo_look.py:205` silently drops a target with fewer than 10 finite labels;
- `:220` drops a non-finite p-value before Holm.

Either way the Holm *m* falls below 8, which is anti-conservative. The dropped target appears on no decision row:
`targets_not_logged` covers only a non-finite R², which conflicts with §7.4's "All 8 targets are reported". With
210–214 holdout labels per target (§7.3) this should not trigger. It needs no code change: the lead should state
that if any GEO target has no r2 row, the decision is recomputed with m = 8 from the logged p-values (`extra.vs`),
counting the missing target as not rejected. The same applies to H-M3, `microbe_final.py:153` (m = 16), where the
pre-2017 reserve is the realistic place for a sparse target. I did not compute reserve counts (I-04).

**G-2 (minor).** Two pinned artefacts are writable (0664):
- the GEO tier-0 choice file, which `geo_look.score` re-reads after the claim (`:192`);
- `microbe_geo_power.json`, which `underpowered()` reads (`:177-181`).

Both are verified only before the claim (`verify_artifacts`). Set them, the P tier-0 choice file and the pinned
`.py` artefacts to 0444 before the freeze. That is a file-mode change, not a code change.

**G-3 (info).** The look predicts GEO on a different design from the one rehearsed:
- the look uses the full P design (`load_design(allow_holdout=True, with_release_v1=True)`, no GEO target
  columns);
- the pre-claim B-2 exercise and the rehearsal use `attach_master(load_design())`
  (`prefit_look.py:646-655`, `:519+`).

A static read of the prediction path shows that no target column is read, so the difference is benign. If the
prediction failed anyway, the GEO family would become "not run" rather than abort.

**G-4 (cosmetic).**
- `_dev_mask` (`geo_look.py:110-116`) and `N_JOBS = 6` (`:69`) are unused.
- No unit test covers the host-mismatch and aborted refusals of `scoring_labels`. They are covered by reading the
  code only.

## 2. The candidate (`5edcf3b3b8dc…`)

I checked every item below on disk (`verify_pins.py` in the scratchpad):

| Item | Result |
|---|---|
| Candidate sha256 | `5edcf3b3b8dc303896aeb445c61e61fb8d82398da1c30b2bf0d3f499ede5d6fa`. Same as HEAD `c848fab`; the branch is level with `origin/v2-rebuild`. |
| `governing_sha256` | 31 of 31 match. `microbe_arch_v2_log.md` is unchanged since E85. |
| `artifacts` | 23 of 23 match, including `PREFIT_CLOSED.json` `52e6361c…` (0444) and `microbe_event_maps.json` `2a03cdde…` (0444). |
| `split_sha256`; `data_snapshots` | All match (`microbe_wq`, `microbe_wq_v1`, `microbe_wq_geo`). `protected_labels.parquet` is 0440 (I-03). |
| Scoring hashes | NEON `TL.scoring_code_sha256()` = `0aa7c626ad4c…` = the candidate's. England `EA.scoring_code_sha256()` = `201aa7d18743…`. Both equal the hashes named in stamp row `83e32ddba4e0`. |
| Code pins | `52334f124db3`: 45 of 45 files match. `028af755c1c1`: 61 of 61 match. The pin JSON files hash to `3c09093d…` and `58ef5e9f…` as stamped in `83e32ddba4e0`. |
| PREFIT_CLOSED | Its manifest and extra-manifest hashes equal the candidate's `prefit` block. 1577 states = 1045 + 532. All 11 `fit_modules` hashes equal the files on disk. Row `ea661a5b8b81` carries the same `closed_sha256`. |
| Stale candidate references | PREFIT_CLOSED and event-maps row `62a6187faf5b` name the older candidate `40c2f2ff` (commit `5441881`). I diffed it against the current one: model, comparators, `pass_refs`, `model_geo` and selection are identical. Only pins, governing files and `pending` changed. Harmless. |
| Selection | I recomputed all 24 H-M3 and 5 GEO ranking means from the cited registry rows. Every one matches to 1e-4, and every row is `neon_dev/lodo_cv` or `neon_dev/lodo_x001_cv`. M\* is `ens_ridge_v4clr+xgb_v4clr` (lodo 0.3250). It ties with lodo_x001 (0.3245) within 0.005, and the tie goes to the primary track (round-3 ruling M5). `xgb_v4mr` is excluded from H-M3 by B12. M\*_GEO is `xgb_v4mr` (0.3758), chosen among G1/G3/G7/G8/G9, with the B12 wording. |
| Strongest simple baselines | All 16 rows exist with the stated value and model, on development splits. |
| Dependence on test labels | None found. Selection, references, tier-0 choices, the power file and the event maps all come from development rows. |

## 3. Rehearsal validity (E85–E88)

**E85.** The refusal on the changed governing log was correct, and the regenerated candidate is consistent (§2).

**E86 (sandbox copy of the pinned GEO tier-0 file) is correct and narrowly scoped**
(`microbe_look_rehearsal.py:113-121`):
- it copies only absolute artefacts under the real runs root;
- it checks each against the record's pin first;
- it copies to the same relative path in the sandbox;
- `verify_artifacts` has already run (`:371`).

The script diffs are confined to `sandbox()`: `6bb7dd61` → `ec4e646e` → `b92feace`, with copies kept in each work
folder. The prediction half reused in the final run was produced by the accepted `6bb7dd61` (config `reuse`).

**E87: M3's statement is accurate.** The expected status lists are recomputed in the harness
(`microbe_look_rehearsal.py:259-265`) with plain numpy:
- the count of finite labels with `chem_match != 'time'` is compared with `< 10`;
- `GL ≥ 10` is required for the GEO targets that are scored.

No scorer code is called for the rule: not `seed_rule.time_match_sensitivity`, not `TL.descriptive_sensitivity`, not
`sensitivity_rows`. The look's lists are then compared with these derived lists exactly (`:287-290`). It is
therefore an independent oracle for the scorer's wiring, not the scorer checked against itself. Two limits remain:
- It restates the *implemented* rule. The "fewer than 10" floor for the sensitivity is not in the stamped text
  (protocol §2.2 says only "excluded in a sensitivity analysis"), so the oracle cannot catch a threshold that
  departs from the spec. Nor does any scenario sit at the boundary (exactly 10), so an off-by-one (`<=`) would pass
  `sparse_confirmatory_target` (4 rows outside) and `geo_short_sensitivity`, though it would fail
  `grab_target_under_10` only if a route had exactly 10.
- **`add_targets` is shared** (`:253`; `design.py:59-66`). For this rule it matters only through finiteness:
  `log10(max(v, floor))` is finite exactly when the raw value is finite. A transform bug would therefore not move
  the status lists. It would move the R² values, identically in development and at test. `add_targets` has no
  independent value test: `tests/test_microbe.py:44` only uses it to build a fixture. Its floors match protocol §3
  (`microbe_protocol.md:90-92`).

  **Independent check needed (non-blocking):** a unit test asserting `add_targets` against the protocol §3 table
  (floors, log10 and identity, NaN pass-through, a value below the floor). In the harness, count
  `np.isfinite(S[raw])` instead of the transformed column, so that the oracle shares no code with the scorer.

**E87 consequence: the rehearsal cannot distinguish the routes.** On development folds `timeout` and `reserve`
cover the same 1215 rows (`base_ids.json`), and GEO shares them as well. A scorer fault that mixed routes (for
example, scoring the reserve with the timeout's index or `chem_match`) would pass every scenario. In
`route_time_matched` the look listed 8 H-M3 and all 8 GEO targets, and that was correct. Static review of
`microbe_final.score` shows each route indexes its own prediction file (`:147-149`, `:189-193`).

The real reserve labels come from `microbe_wq_v1/samples.parquet`, a path the rehearsal never exercises: it writes
`S.iloc[:0]` there (`:318-320`). I checked that path by schema and ids only:
- both files carry the same columns, including all 8 raw targets as doubles;
- they share no sample ids, and neither has duplicates;
- v1 has 190 rows before 2017 (the reserve).

So the concat at `microbe_final.py:142-143` is structurally safe.

**R-1 (record hygiene, non-blocking).** `expected_status` in `rehearsal_results.json` and in rows `623f8b289c72`,
`d280a0d536da`, `4782ae8fcba6`, `a00c2896489c`, `07d52674f07d` and `587f0aaeecd0` still holds the hand-written,
pre-derivation sets (`:341-342`), not the derived sets that were checked. In `route_time_matched`, for example, it
shows `hm3` = 4 reserve entries and `geo` = [], while the check passed on 8 + 8. A look-window log note should say
that the derived sets governed. The results are otherwise as E88 states: 6/6 pass, 4 decision rows each, code
`0aa7c626…` at start and end, script `b92feacace85…`.

## 4. Pre-claim guards

- **Freeze gate.** `load_freeze` refuses the candidate (`NOT_A_FREEZE` marker, status, `authorised_by`;
  `testlook.py:230-232`). `FREEZE_microbe.json` does not exist, and there is no `test_looks` folder.
- **Order in `main`** (`microbe_final.py:441-457`), all before `TL.claim`:
  1. preload;
  2. `load_freeze` with the code hash;
  3. `verify_data_pins`, `verify_artifacts`, `verify_governing`;
  4. `check_event_maps`;
  5. `PLK.check_before_claim`, which covers R1–R6, the closed record (0444 and its pin), the code pins against the
     fit modules, the training rows, the libraries, the rehearsal against the OOF and the closed table, and B-2.
- **One-look rule.**
  - `claim` refuses on any registry row of the look's experiments and while another look is open
    (`testlook.py:436-455`).
  - `TEST_LOOK.json` is created with O_EXCL.
  - The real registry holds 0 M3 test rows. The rehearsal rows are `microbe_round3/look_rehearsal`,
    `rehearsal/<sc>`, and do not count as test rows.
- **No test row read before the claim.**
  - Every pre-claim design is `allow_holdout=False`.
  - `verify_data_pins` hashes the protected files' bytes and does not parse them.
  - *Info:* `load_design` (`design.py:108-115`) reads the whole `samples.parquet`, holdout raw targets included,
    into memory and then drops the holdout rows. This is a long-standing pattern and no value is used, but the P
    labels are not physically separated as the GEO labels are.
- **EDIT_HOLD_ACTIVE** has been up since 21:05:40Z. Only the freeze writer enforces it in code; the look relies on
  the hash checks, which is sufficient.

## 5. Leakage

I worked from ids and metadata columns only:
- the split's development (1215) and holdout (214) ids are disjoint and equal the date/product rules;
- for all 1577 pinned units, `train_ids_sha256` and `n_train` equal an independent recomputation of the training
  set: .002 before 2024, outside the domain;
- in no domain does a test site appear in that domain's training set.

Development selection (§2) used only development splits. The look sees no test sample during fitting or selection.

## 6. Freeze writer `scripts/eval/microbe_write_freeze.py` (new, unpinned)

**Refusals present** (all before any write):
- candidate sha differs from `--expect-candidate-sha` (`:97-98`);
- NEON hash differs from the argument or the candidate's hash (`:100-102`);
- England hash differs from the argument (`:103-104`);
- `FREEZE_microbe.json` exists (`:106-107`);
- any registry row of either look's experiments, setup rows included, or an existing look folder (`:108-112`);
- the hold is down (`:113-114`);
- pending items without `--pending-resolved` (`:70-71`);
- missing `FREEZE_KEYS` (an empty `--authorised-by` is caught here), the split pin, data pins, artefacts, governing
  files (`:116-123`).

The write is O_EXCL with mode 0444. Afterwards it runs `load_freeze` (with the code hash), the three `verify_*`
checks and `check_event_maps` (`:136-143`).

**Copy fidelity (checked).** I ran `build()` in scratch on the candidate:
- added: `authorised`, `candidate_sha256`, `frozen_utc`, `pending_at_candidate`, `pending_resolved`;
- removed: `NOT_A_FREEZE`, `pending`;
- changed: `status`, `authorised_by`;
- every other key round-trips byte-equal in value;
- no candidate marker remains; `candidate_version` is not a marker.

**Fixes (small; the writer is outside the scoring hash, so they cost no re-pin):**
- **W-1.** The candidate is read three times: `cand_text` at `:94`, then `sha(CANDIDATE)` at `:97` and in
  `build:74`. Hash `cand_text.encode()` once and use that value everywhere, so that the sha checked is the sha of
  the text written.
- **W-2.** The docstring (`:18`) says `pending` is removed. It is in fact moved to `pending_at_candidate`, which
  should be documented.
- **W-3 (info).** If a post-write check fails, the 0444 file stays. A sentence should state that the lead then
  deletes it, before any claim, and re-runs.

## 7. Blocking item

**F-1. H-M3 Holm is per comparator name, not per hypothesis family of 16** (`microbe_final.py:169-181`; B4 likewise
by name, `:233`).

The stamped rule is "Holm-corrected over 16 hypotheses = 8 targets × 2 routes" (`microbe_protocol.md:255-259`),
with intersection–union across the references. The frozen `pass_refs` fill each reference role with a different
model per target:
- tier-0: `global_mean` or `context_ridge`;
- RF: `rf_clr` or `rf_clr_tuned`;
- XGB: `xgb_clr` or `xgb_clr_tuned`.

Grouping by name gives these families:

| Comparator | Hypotheses in its Holm family |
|---|---|
| `xgb_clr_tuned` (log_doc, log_sc) | **4** |
| `global_mean` | 6 |
| `rf_clr` | 8 |
| `rf_clr_tuned` | 8 |
| `context_ridge` | 10 |
| `xgb_clr` | 12 |
| `ens_ridge_clr+xgb_clr` | 16 |

The XGB comparison for log_doc and log_sc, the two targets with the strongest development signal (protocol
`:429`), is thus corrected over 4 hypotheses, not 16: a first-step threshold of 0.0125 instead of 0.003125. H-GEO
keys by role (B-1), and the NEON delta review accepted the P grouping only as "matching its seed-mean Holm"
(`microbe_neon_delta_review_20261208.md:174`), not against the stamped 16. I found no stamped ruling that adopts
per-name families for H-M3. The events protocol does stamp "within each comparator" for events
(`events_microbe_protocol.md:95`), so `score_events` is unaffected.

**Fix, before the freeze, either:**
- **(a)** Key the H-M3 seed-mean and B4 Holm by role (tier0, rf-genus, xgb-genus, fusion), as GEO does. This means
  a code change, a new scoring hash, a re-pin, a stamp and a re-run of the rehearsal's scoring half.
- **(b)** A lead ruling, stamped before the freeze, stating that the confirmatory H-M3 decision is the role-keyed
  Holm over 16 (m fixed, covering G-1). It is recomputed after scoring from the per-reference p-values logged in
  each r2 row's `extra.vs`, with no label re-read. The logged `hm3_targets_passing` is reported as the per-name
  figure. For B4, which logs only `max_p` per reference, the ruling should require Bonferroni at 0.05/16 on the
  logged `max_p` (sufficient for role-keyed Holm), or accept option (a).

Option (b) leaves the pins intact. Either option must be settled before `FREEZE_microbe.json` is written.

## 8. Required fixes and recommendations

| Id | Severity | Action |
|---|---|---|
| F-1 | **blocking (decision)** | Role-keyed Holm over 16 for H-M3, by code (a) or by a stamped ruling (b), before the freeze |
| G-1 | minor | Lead note: Holm m fixed (8 GEO / 16 H-M3); a target without an r2 row counts as not rejected, recomputed from logged p-values |
| G-2 | minor | chmod 0444 the two tier-0 choice files, `microbe_geo_power.json` and the pinned `.py` artefacts before the freeze |
| W-1 | minor | Writer: hash the text that is written, not a re-read |
| W-2, W-3 | doc | Writer docstring: `pending_at_candidate`; what to do if a post-write check fails |
| R-1 | doc | Look-window note: the derived status sets governed E88; the logged `expected_status` is the pre-derivation set |
| E87-a | non-blocking | Independent `add_targets` unit test against protocol §3; harness counts raw finiteness |
| E87-b | info | The rehearsal cannot detect route mix-ups (the routes share rows); a static check was done here |

**Tests run (scratch copy).**
- `tests/test_microbe_geo_look.py`: 7 passed.
- `tests/test_microbe_ssb_scoring.py` with `-k "b1_geo or probe_c or geo_family_completes"`: 3 passed (rc = 0,
  456 s). The whole file (13 tests) exceeded the 10-minute per-call cap, so the other 10 were not run here.
- In §1, read "Selected end-to-end GEO cases … see §8" as these 3 passes.
