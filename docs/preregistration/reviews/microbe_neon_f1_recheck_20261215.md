# M3 SENTINEL-Microbe NEON: targeted re-check of the F-1 / G-1 fix (2026-12-15)

This is the independent reviewer's re-check of
`microbe_neon_freeze_review_20261215.md` (F-1 blocking; G-1). I reviewed:
- NEON pin `a8b9de129914`, which has 47 files;
- the look-window log entry E90.

The review was read-only, apart from this file. No registry row was written, no GPU was used, and no test label was
read. Every experiment ran in scratch copies of the tree, at `nice 15` with 4 threads.

## Verdict: **PASS**. F-1 and G-1 are closed.

**Follow-ups before the freeze.** None of these blocks it:
- the steps E90 already plans;
- the two test gaps in §6.

**Freeze order.** The current candidate `5edcf3b3…` is stale:
- it pins `scoring_code_sha256` `0aa7c626…`;
- it pins `seed_rule.py` `511074dd…`, while the disk now holds `7c413116…`;
- `verify_artifacts` would therefore refuse it.

The steps after this re-check must run in this order:
1. re-stamp;
2. rebuild the candidate;
3. re-run the rehearsal's scoring half (6 scenarios);
4. raise the full hold again.

## (1) H-M3 Holm: role-keyed over the 16 stamped hypotheses (`microbe_final.py`)

**Role assignment.**
- `hm3_role` (`:125-139`) and `hm3_roles` (`:142-157`) give each reference of the frozen `pass_refs` one of these
  roles: tier0 (from the pinned `cv/lodo/tier0_best_choice.json`), rf_genus, xgb_genus, fusion or context_genus.
- Two references in one role are refused.
- I ran this on the live candidate and the pinned choice file. Every target gets exactly
  {tier0, rf_genus, xgb_genus, fusion}, eight times each. Examples:
  - log_doc: `context_ridge`, `rf_clr_tuned`, `xgb_clr_tuned`, `ens_ridge_clr+xgb_clr`;
  - log_sc: `global_mean`, `rf_clr`, `xgb_clr_tuned`, the ensemble.
- The family of 4 that the review found (`xgb_clr_tuned`) is now inside the xgb_genus family of 16.

**Holm families.** The family is the 16 (route, target) keys. Holm runs for each role and each unit through
`holm_fixed` (`:222-248`).

**Pass rule** (`:244-248`). A target passes only if every role's comparison is Holm-rejected at both units and has
a positive difference. Every role in the target's set must also be present in `vs`.

**This is the stamped rule, neither stricter nor looser.**
- The protocol defines H-M3 by intersection–union: "a target counts only if both comparisons pass"
  (`microbe_protocol.md:23-24`).
- W5 requires both the site and the domain unit, with a positive difference (`:258-259`).
- C1 sets the Holm family at 16 = 8 targets × 2 routes (`:255-257`).
- The stamped protocol itself added the XGB genus reference (W6, §10, per target and tuned or untuned, as frozen) and
  the fusion control `ens_ridge_clr+xgb_clr` ("as well as with the H-M3 references"; "stricter comparator, never a
  weaker one", `:346-349`; also `:383`, `:460`).
- So "every role passes" is the stamped intersection–union across the stamped reference set.
- Holm per comparison over the 16 is the direct reading of "Holm-corrected across the targets (intersection–union)".

The new code is stricter than the per-name code it replaces, and equal to the stamp.

**Information only; this is not a defect of the fix.** Holm per comparison followed by intersection–union is the
stamped construction. It is not the same as Holm on the per-hypothesis maximum p-value.
- With k = 4 roles, a configuration in which different targets are null in different roles can push the
  family-wise error rate above α. The bound is at most k·α.
- This property belongs to the stamped design, and H-GEO uses the same design. Changing it would change the stamp,
  so I raise it for the record only.

## (2) m fixed; missing or NaN at p = 1; B4 keyed by role

**H-M3.**
- `holm_fixed` (`:160-173`) starts every family key at p = 1.0 and overwrites it only with a finite p.
- Each role's family is built over all 16 keys, so m = 16 always.
- `hypotheses_not_scored` and `filled_as_not_rejected` go on `hm3_targets_passing` (`:342-344`).
- A sanity run confirms it. `holm_fixed({'a':0.001,'b':nan}, [a,b,c,d])` gives `a` rejected and `b`, `c`, `d` not
  rejected; the filled entries are `[b,c,d]`.

**H-M3 B4.**
- The comparators are keyed through `hm3_role` (`:300-301`).
- `b4_check(..., family_keys=16 tuples)` builds each Holm family (role, s, s′, unit) as {all 16 keys: 1.0} and then
  adds the finite p values (`seed_rule.py:182-187`).
- The keys line up: `str((route, t))` is used on both sides.

**H-GEO.**
- The seed-mean Holm starts from {8 targets: 1.0} for each role and unit (`geo_look.py:219-231`).
- B4 runs with `family_keys=GEO_TARGETS` (`:259`).
- `holm` = {m: 8, filled_as_not_rejected, targets_not_scored} goes on `hgeo_targets_passing` (`:300-302`), so all 8
  targets are reported (§7.4).

**Untouched callers.** With `family_keys=None`, `b4_check` behaves exactly as before. No other caller passes it.

## (3) The spy in `test_b1_geo_b4_holm_families_are_keyed_by_role` still asserts

The three stand-ins in `test_microbe_ssb_scoring.py` now accept `**kw` and pass it on to the real `b4_check`. In the
B-1 test the spy still:
- records the comparator keys of every call;
- asserts exactly one GEO call;
- asserts one key set across all GEO targets that contains {tier0, genus}.

**Mutation run (scratch).** I changed `geo_look` back to keying B4 by model name (`v["ref"]`). The test fails with
`assert (2 == 1)`, so it still bites.

The spy does not assert the *value* of `family_keys`. `test_g1_b4_holds_its_family_fixed` covers that.

## (4) The strongest-simple-baseline Holm (`prefit_extra.ssb_compare`, unchanged)

**The stamped text.** Round-3 deviations 02 §6, `microbe_round3_deviations_02.md:100-102`: "the candidate against
its strongest simple baseline, at the site and domain units with Holm across the hypotheses of the family, as for
the other references".

**Grouping: consistent.**
- The baseline is one reference role whose model varies by target.
- `ssb_compare` already puts all of a family's hypotheses in one Holm per unit (`prefit_extra.py:231`).
- So F-1 never applied to it.

**Family size: not consistent with "as for the other references" after G-1.**
- The callers pass only the non-descriptive hypotheses that have a score (`microbe_final.py:262-277`;
  `geo_look.py:238-239`).
- `ssb_compare` drops a non-finite p.
- So m is 14 for H-M3 (log_tn × 2 routes is descriptive). It shrinks further if a target has no row or a NaN p.
- The B4 baseline family, by contrast, now has m = 16 (descriptive log_tn enters filled at p = 1).
- The seed-mean baseline test and its B4 counterpart therefore use different m.

**Consequence.**
- This gate decides only `label_eligible`, never the H-M3 or H-GEO pass.
- Taking out the 2 descriptive hypotheses is defensible: deviations 06 makes log_tn "descriptive for every Δ
  comparison", which is the same logic as deviations-02 §0's "leaves the Holm family".
- The variable m, however, is the G-1 pattern again.

**Fix, non-blocking.** `prefit_extra.py` may not be edited (its B-3 tie), so one line in the lead's stamp is enough:
- the baseline family is the non-descriptive hypotheses of the family (H-M3 m = 14, H-GEO m = 8), with m fixed;
- a missing or NaN entry counts as not rejected;
- if any such entry occurs, the label decision is recomputed from the logged `vs_strongest_simple_baseline` p
  values.

The other route is a code change in the callers, which would mean another re-pin.

## (5) The diff is limited to the stated changes

**Scoring files changed against HEAD.** I compared every file of both scoring sets (NEON 68, England 57). Exactly 3
changed: `scripts/eval/microbe_final.py`, `sentinel/models/microbe/geo_look.py` and
`sentinel/models/microbe/seed_rule.py`.
- England sees only the last two, through its glob.
- `microbe_code_pin.py` is a pin script and is in neither set. Its diff only adds the 2 new tests to `CODE` and
  updates the notes.
- `seed_rule.py`'s diff touches only `b4_check`, not `write_p`, `predict_*` or `combine`. The saved prediction half
  of the rehearsal therefore stays valid, and `seed_rule` is not a tied fit module (`prefit_look.py:43-51`).

**Hashes, recomputed.**
- NEON `20343b04c74f4d5505e43f753cdba3a73f499aa9cbe3825393de6e11d0e7b7f0`.
- England `6f2c66da393fbad8e8ce8999fa431dbe3dc916ab988a7efeb7b79500a7a5f68b`.
- Both are as E90 states.

**Pins.**
- Pin `a8b9de129914` (registered 2026-12-15T04:25:35Z) has 47 of 47 files matching the disk.
- Against `52334f124db3` it adds the 2 new test files and changes exactly the 4 stated files plus
  `tests/test_microbe_ssb_scoring.py`.
- Its data pins are unchanged.
- England pin `028af755c1c1` has 61 of 61 files matching, and it lists none of the changed files.

**Hold.**
- `EDIT_HOLD_ACTIVE` carries `RELEASED` lines for exactly the 4 files.
- In code, the hold is honoured only by M3's `pin_impact.py`, which lives in the session scratchpad, and by the freeze
  writer. The binding enforcement is the hash checks.
- The tree shows no scoring-file change beyond the three above.
- G-2 is done: both tier-0 choice files and `microbe_geo_power.json` are now 0444, with their hashes unchanged.
- There is no `FREEZE_microbe.json` and no `test_looks` folder.

## (6) The new tests fail on `52334f124db3`

I ran the tests in a scratch tree whose 4 files are the HEAD versions, each byte-equal to its `52334f124db3` pin,
with the new tests added:

| Test | On `52334f124db3` | On `a8b9de129914` |
|---|---|---|
| `test_microbe_f1_holm.py` (4) | **4 FAIL** (`hm3_roles` / `holm_fixed` missing; `family_keys` unknown) | 4 pass |
| `test_f1_g1_the_decision_rows_record_role_holm_with_m_fixed` | **FAIL** (`KeyError: 'holm'`) | pass |
| `test_microbe_design_targets.py` (3) | pass (existing behaviour, as E90 says) | pass |
| `test_b1_geo_…keyed_by_role`, `test_the_assertions_bite…[no_seed_rule]` | — | pass |

The new code gave 10 passed and 0 failed (377 s).

**Two test gaps (non-blocking).**
- The 4 unit tests fail on the old code because the API is missing, not because the old behaviour is wrong. The
  behavioural case (family of 4 against 16) sits inside `test_f1_the_xgb_role…` as a direct `holm_bonferroni`
  contrast.
- The end-to-end fixture has a single reference per target (`ref1` = tier0), so per-name and per-role grouping
  coincide there. Nothing end-to-end checks that `score()`, or the H-M3 B4 step, keys by role when a role holds
  different models across targets.
  - The real candidate has exactly that structure, and the planned re-run of the rehearsal's scoring half will
    exercise it.
  - Recommended: after that re-run, check that every `hm3_targets_passing` row carries `holm.m == 16`, that
    `holm.roles` equals `hm3_roles(candidate)`, and that each r2 row's `vs[*].role` is set. Alternatively, add a
    fixture variant with two models in one role.

## Summary

| Item | Result |
|---|---|
| (1) role-keyed Holm over 16; pass rule = stamped intersection–union | yes (equal to the stamp; stricter than before) |
| (2) m fixed 16/8; missing at p = 1; B4 by role | yes |
| (3) spy still asserts role keys | yes (mutation caught) |
| (4) baseline Holm grouping | grouping consistent; m variable (14, shrinking): a stamp note, non-blocking |
| (5) diff limited; hold | yes; the hold is honoured by tooling, enforced by hashes |
| (6) new tests fail on `52334f124db3` | yes (5 of 5 F-1/G-1 tests) |
