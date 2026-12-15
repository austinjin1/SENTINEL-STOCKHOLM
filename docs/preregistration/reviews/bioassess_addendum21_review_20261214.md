# Independent review: M5 SENTINEL-Biota round 3, STAGED code-pin entry addendum_21

**Date:** 2026-12-14, 19:40–20:25 EST (times from `date` on the host).

**Reviewer:** the independent reviewer of addenda 10–20a. The governing documents are:
- this reviewer's §4 items C1–C7 (`bioassess_addendum20_review_20261209.md`);
- the C7 ruling, row 03fb2d163abd;
- the published-only rulings cd0b3e328877 and da4d6bb7c3a4;
- lead rulings §2.3, "Per-target comparator" (`bioassess_f_lead_rulings.md` L102–103).

**Read-only.** Only this file was written. All tests and mutations ran in scratch copies (`tree21`, `tree21.mut`, `tree20a.a21`) under the CPU rule. No repository file changed: fdev ada0f23b, ukdev 3e260d89 and final 48c588b0 are as pinned. No registry row was written and nothing was fitted. No French test-block label was read.

**Object:** the staging tree `sentinel_runs/bioassess/round3/a21_stage`. The entry is not yet registered. Bytes reviewed (sha256):

| File | sha256 |
|---|---|
| `scripts/eval/bioassess_f_fdev.py` | `b06d13e6…` (unchanged since the first stage) |
| `scripts/eval/bioassess_f_ukdev.py` | `d3496fab…` (unchanged) |
| `scripts/eval/bioassess_f_final.py` | `5ff7ba9b5453f93f58cce877e7e8c2fb3da584b95bdbd017266e9a307ce3c1b4` (tie fix) |
| `scripts/eval/bioassess_r3_register_codepin_21.py` | `d44fd258…` (unchanged) |
| `tests/test_bioassess_r3_a21.py` | `bfee3f15df5f9d2ca19a15b34e26a8ca6c920b0dcd4373875f5e592320eb12a7` (tie tests) |
| `tests/test_bioassess_f_final.py` | `7ac0ea54…` (unchanged) |
| `docs/preregistration/bioassess_round3_addendum_21.md` | `812071ec67d7277298bb3301e1181b9d13fc3c690b915199cf41a71dd203091b` (before the pinned-file table is appended) |

## Verdict: **PASS**

The entry may be registered from these bytes.

- **Before the fix**, at the first stage (final `b2e52ef6…`), the verdict was FAIL. The per-target comparator broke ties by exact maximum, then by alphabetical name. That departed from lead rulings §2.3.
- **After the fix**, the stamped rule is implemented and tested, and every C item is implemented and tested.

## 1. The C items (review §4) and the C7 ruling

| Item | Verdict | Evidence |
|---|---|---|
| C1: a switch that cannot be evaluated withdraws its claim | **PASS** | `evaluable()` and `switch_withdraws()` in fdev. The result lists `switches_not_evaluable`. Mutation W1 (not evaluable lets the claim stand) is killed. |
| C2: #10's switch rule is "as K-DIA on the UK-design score" | **PASS** | `fz_switch_rule` in ukdev: withdrawn when `ma_zs_inv ≥ ma_zs − 0.002`, or when the score is missing or not finite. It writes `fz_switch_rule.json`. W2 (band 0.004) and W3 (a missing score lets the claim stand) are killed. |
| C3: G6 and the UK kill rule name the comparator and disclose | **PASS** | G6 has `best_comparator_model`, `comparators_run` and `BEST_RUN_DISCLOSURE`. `fz_kill_rule` has `best_single_model`, `comparators_run` and `UK_BEST_RUN_DISCLOSURE`. Tested by `test_a21_c3_…`. |
| C4: the ruled sentences reach every positive label | **PASS** | `claim_suffix()` gives LABEL + comparator set + `CLAIM_TEXTS` (N-3, M-1, the not-compared sentence) + `D4_DISCLOSURE`. It is appended to SOTA, FIC, FIC-ensemble and "Above, not robust". Descriptive cells carry `MEMLM_DESCRIPTIVE`. W5 (N-3 dropped) and W6 (D-4 dropped) are killed. |
| C5: m is read from the power file and never shrinks | **PASS** | `family_record` checks `family_size_m == 2 × n_confirmatory_cells` and keeps m when G6 fires. W4 (check removed) is killed. |
| C6: stamp | **PASS** | Row 67a89768773c was verified earlier. The a20a stamp is f5ffdf727d63. |
| C7: D-4 tie, ruling 03fb2d163abd | **PASS** | `D4_DISCLOSURE` is verbatim and rides with every label (W6). The ruling row is lead-written and its hashes match. |

## 2. Look-stage comparators (lead item 6)

| Check | Verdict | Evidence |
|---|---|---|
| Variant of each published family | **PASS** | Chosen by the highest development `selection_component` = (pooled R² + r2_anomaly)/2, seed 0. A tie goes to the family's first variant. This is the same key the runner already uses (fdev L1022) and the same rule as rulings L99–101. bio.infer has one variant. |
| Per-target comparator per co-primary metric, **tie rule** | **PASS (after fix)** | It takes `best = max`, then `tied = {x ≥ best − 0.002}`, then the first of `PUBLISHED_FAMILIES` (wapls2, knn_mat, memlm, bioinfer) that is in `tied`. This is exactly rulings §2.3: "Values within 0.002 are a tie, won by the earlier item of the §8 list (within an item, the order in which the protocol names the comparators)". The tests assert the key order. The output reports the winner's own development value and `tied_within_0.002`. At an exact 0.002 gap the check counts as a tie (checked in float at 0.300/0.302, 0.2/0.202, 0.5/0.502 and 0.71/0.712). |
| Choice is metric-specific, not on the selection score | **PASS** | W8 is killed. |
| Only published comparators; MEMLM absent on descriptive cells | **PASS** | The family set equals the runner's `PUBLISHED` (tested). Dropped models and B1 members are never comparators. A comparator with no finite development score on a target is not run there. |
| Look stage refuses a candidate row | **PASS** | `stage_look_comparators` refuses `CANDIDATE_PREFIXES`. W7 is killed. |
| Nothing chosen at test | **PASS** | It works from the development references table only, after G4. |

**The finding at the first stage (now fixed).** `look_comparators` had:
```python
best = max(cand, key=lambda x: x[0])[0]
fam = sorted(f for x, f in cand if x == best)[0]
```
This used no 0.002 band and broke ties by name. On fixtures it picked the wrong comparator in three cases:

| Fixture | First-stage code picked | Stamped rule picks |
|---|---|---|
| wapls2 0.300 vs bioinfer 0.301 | bioinfer | wapls2 |
| wapls2 = knn_mat | knn_mat | wapls2 |
| memlm = bioinfer | bioinfer | memlm |

The fix is a minimal diff confined to `look_comparators`, a comment and the `COMPARATOR_TIE` constant. The test now covers all three cases, both sides of the band (+0.0019 inside, +0.0021 outside) and the reported value.

## 3. Tests and mutations (scratch only)

**a21 tests.**
- On `tree21` (tree20a + staged bytes): 32 passed.
- The a21 tests on tree20a without the a21 code: 8 failed. Each new test is therefore load-bearing.

**Mutations: 14 of 14 killed.**

| Group | Mutations |
|---|---|
| Tie rule (the fix) | T1 band 0.0; T2 band 0.003; T3 tie by name; T4 tie by reversed order; T5 reports the best value, not the winner's; T6 exact maximum only |
| C items | W1–W8 (above) |

After the mutations, all files were restored byte-identical.

**Full suite on `tree21`.**
- First-stage bytes: the whole `tests/` tree had one failure.
- Fixed bytes: started 20:17 EST and finished 21:51.
  - Its only listed failures are in other workstreams (`test_sonde_r3_prefetch`, `test_sonde_v2`). These files are outside a21 and were not changed by it.
  - Every `tests/test_bioassess*.py` file (29 files) was then re-run on `tree21` (21:54–22:00 EST). The only failure was the scratch-registry artefact.
- The one failure, `test_the_real_stamp_row_passes_the_guard_and_names_both_files`, is a scratch-registry artefact. It reads the real stamp row through the scratch tree's registry path and fails the same way on earlier scratch trees.
- M5 reports 289 passed and 10 skipped on the staging copy.

## 4. Conditions

**At registration:**
- Register exactly the bytes listed above. The document is `812071ec…` before the pinned-file table is appended.
- Confirm that the registered `extra.files` hashes for final and the a21 tests are `5ff7ba9b…` and `bfee3f15…`.

**At the look:** run `look-comparators --track T` only after G4, from the development references table. Report `tied_within_0.002` with each per-target comparator.
