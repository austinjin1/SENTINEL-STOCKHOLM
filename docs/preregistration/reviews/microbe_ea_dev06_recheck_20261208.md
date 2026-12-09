# Re-check: M3 England pin `889ac6dba6e1`: no TabPFN, deviations 06, and re-check items N-2, N-3, N-5

**Times, all from `date -u`:**
- the review started at 21:40:50Z;
- the last check ran at 22:19:49Z;
- this file's write time is its file-system time; no write time is claimed here.

**Reviewer:** the independent Claude agent that wrote the England driver review and both of its re-checks. This is its N-6.

**Mode:** read-only.
- No file was edited except this one, and no registry row was written.
- Nothing was fitted on real data. Two read-only checks were made: model names in the regenerated NEON freeze candidate, and `plan.lists` on it.
- No England label value was read, and no NEON test-block row was read.
- Every run was one at a time, at 4 threads, `nice -n 15`, `python -B`, with no pytest cache.

**Lead texts checked.**

| Text | sha256 | Row |
|---|---|---|
| No-TabPFN ruling, revision 1 | `4b4e7a2a…` | `646092e919b2`, 21:08:40Z |
| Deviations 05 | `702d0afe…` | stamp `59f169e2047d`, 21:02:46Z |
| Deviations 06 | `53900213…` | stamp `591811d53920`, 21:38:38Z (with its rulings) |
| Deviations 06 lead rulings | `da7d46ca…` | stamp `591811d53920` |
| The replacement selection | | `7288aa7bf8bf`, 21:10:16Z |

---

## Verdict: **PASS**

- **No TabPFN can be fitted, predicted or listed for England.**
  - A TabPFN baseline in the NEON freeze is refused.
  - A TabPFN name in the EA freeze's lists is refused.
  - `tabpfn_pin.py` has left the fit modules.
- **England `log_no3` (TON) and `log_doc` are label-eligible.** Their baseline comes from the NEON freeze. On the regenerated candidate it is `xgb_v4clr_context`, which has an England day-of-year form, and `plan.lists` accepts it.
- **The rev1 N-3 sentence is on every row that `log_rows` writes, and in `RESULTS.json`.** It is checked against the ruling character for character. The withdrawn safeguard sentence appears nowhere.
- **My N-2, N-3 and N-5 are closed** (N-2 with one test gap, Z-3 below).
- **Tests.** The full England suite passed: **110 passed** in 844.5 s, exit 0, ending at 21:58:29Z.
  - Each new check fails its test when reverted, except where noted below.
- **The diff.** Nothing else changed.
- **Nothing blocks.** Z-1 to Z-6 are recommendations.

### Recommended (non-blocking)

- **Z-1 (Low). The `look_not_scored` row lacks the N-3 sentence.**
  - Where: `microbe_ea_final.py:491`.
  - That row is written if scoring fails after the seal, and the driver's own docstring calls it "one scoring row".
  - It makes no label, but the coordinator's check reads "every scoring row". Add `label_text` to its `extra`.
- **Z-2 (Info). The prediction script's own TabPFN refusal has no test.**
  - Where: `microbe_ea_predict.py:94-97`.
  - With it removed (probe PD8), `test_microbe_ea_final.py` and `test_microbe_ea_models.py` still pass.
  - The layers below still refuse: `fit_any` and `predict_any` refuse every TabPFN model, and `plan.lists` refuses every TabPFN name. A TabPFN state can therefore neither exist nor be predicted.
- **Z-3 (Low). N-2's counting path has no test.**
  - With `count_cells` reverted to call `labelled` without the head (RN2), every test passes.
  - `test_n2` checks `labelled` directly, and the X-1 count test has no "-inf" cell.
  - Add a "-inf" cell on a log10 head to the X-1 count test. It must count as labelled.
- **Z-4 (Info). Dead TabPFN code remains** in `models.py`: `fit_tabpfn`, `predict_tabpfn`, `TabPFNState`, `_tabpfn_X` and `tabpfn_features`, with `tabpfn_pin.py` still in the repository and the code pin.
  - Nothing reaches them: grep finds no M3 caller, and the two dispatchers refuse.
  - Deviations 05 §4 allows `tabpfn_pin.py` to stay. Remove the dead functions at a later pin, or make them raise.
- **Z-5 (Info). Stale wording.** The driver's docstring (`microbe_ea_final.py:26-27`) still says "TabPFN's in-context fit ran with every other prediction in the pre-claim step".
- **Z-6 (Info). `deviations_06_lead_rulings.md` is not in the England pin.** Deviations 06 and both no-TabPFN rulings are. Add the rulings file for provenance.

---

## Snapshot

- **England code-pin row `889ac6dba6e1`** (`microbe_round3/code_pin_ea`, 21:37:25Z):
  - `pre_review` true, and `supersedes` "`962f5f4cc605`; `7fd106a8af3b`";
  - 60 files, all equal to the working tree at 21:40:50Z and again at 22:19:48Z;
  - data pins unchanged; `ea_biofilm` is still None.
- **Against `962f5f4cc605`:**
  - **removed:** nothing;
  - **added:**
    - `tests/test_ea_biofilm.py` (N-5);
    - `microbe_round3_deviations_05.md` and `_06.md`;
    - `LEAD_RULING_NO_TABPFN_20261208.md` and its `_rev1.md`;
  - **changed:**
    - `plan.py`, `models.py`, `labels.py`, `counts.py`;
    - `microbe_ea_final.py`, `microbe_ea_predict.py`, `microbe_ea_ids.py`, `microbe_ea_code_pin.py`;
    - `tests/test_microbe_ea_{final,models,plan}.py`.
- **How the diff was read.** The `962f5f4cc605` versions of all 11 changed files survive in my scratch copies (hash-checked), so every hunk was read as a unified diff.
- **State.** Nothing in the England pipeline has run:
  - no label download (0 `label_pinned` rows);
  - no counts-only run (0 `counts_only` rows);
  - no EA pre-fit;
  - no EA freeze.
- **Fail-before record.** `ea_dev06_failbefore_962f5f4cc605.log` (21:37:24Z):
  - the five new tests fail on the `962f5f4cc605` files;
  - the N-3 test passes there, because it tests the existing X-2 check, and fails when that check is removed.

## TabPFN removed: nothing can fit, predict or list it

| Layer | What it refuses | Where |
|---|---|---|
| Fit | `fit_any` raises on any TabPFN name | `models.py:342-343` |
| Predict | `predict_any` raises on any `TabPFNState` | `models.py:366-367` |
| Plan | `_fittable` excludes TabPFN, including inside an ensemble (`is_tabpfn`); `lists` refuses a frozen TabPFN baseline, and any candidate or comparator without an England form | `plan.py:67-75`; `:95-97`; `:101-106` |
| EA freeze | `check_lists_against_ids` refuses a TabPFN candidate, secondary model or comparator before the claim | `microbe_ea_final.py:179-186` |
| Prediction step | refuses TabPFN names in the lists or manifests, and any GPU-needing state; always CPU; no `tabpfn_pin` import | `microbe_ea_predict.py:94-97` |
| Fit modules | `tabpfn_pin` is no longer in `FIT_MODULES` | `microbe_ea_final.py:191-192` |

- **Other paths.** The England pre-fit script has no TabPFN or GPU path; it fits through `fit_any`.
- **Tests:**
  - `test_dev06_a_tabpfn_baseline_is_refused_and_its_replacement_used` (plan);
  - `test_dev06_tabpfn_is_refused_everywhere` (models). It replaces the E3 TabPFN pin test and the TabPFN-state test, which no longer apply;
  - `test_dev06_a_freeze_listing_tabpfn_is_refused` (driver).

## England `log_no3` and `log_doc`: label-eligible, with `xgb_v4clr_context`

- **No code makes a head descriptive because of TabPFN.**
  - Deviations 05's safeguard was never pinned.
  - The ids file records the ruling (`microbe_ea_ids.py`: `tabpfn_ruling`).
  - The label-text test asserts that no `descriptive_tabpfn` entry exists.
- **The baseline is read from the NEON freeze** (`plan.lists`; deviations 06 §2). On the NEON candidate regenerated at 21:45:55Z (file time):
  - P `log_doc` and `log_no3` are `xgb_v4clr_context`, as deviations 06 §1 selects (rows `586c2a675664`, `03fbcb8e02a0`);
  - no baseline is TabPFN;
  - `plan.lists` accepts it, and `xgb_v4clr_context` is a comparator of both heads.
- **Its England form exists.** `models.DOY_FORMS["xgb_v4clr_context"] = ("v4", "xgb")`, and `_fittable` is true.
- **Ordering.** The England ids freeze can only be built from a NEON freeze without TabPFN baselines, because `plan.lists` refuses the old candidate. That matches the planned order.

## The rev1 N-3 sentence

- **The text.** `LABEL_TEXT` (`microbe_ea_final.py:71-72`) equals the sentence quoted in rev1 N-3, character for character, and deviations 06 §4 quotes the same.
- **Where it appears.**
  - Every row through `row()` carries it in `extra` (`base`, `:391-392`), which covers every row `log_rows` writes.
  - `RESULTS.json` carries it (`:479-480`).
  - The exception is the `look_not_scored` row (Z-1).
- **The withdrawn sentence.** The safeguard sentence appears nowhere in `sentinel/`, `scripts/` or `tests/`.
- **Test.** `test_dev06_every_row_and_the_results_carry_the_n3_label_text`.

## My re-check items

- **N-2: closed, with a test gap (Z-3).**
  - `labels.labelled(values, head)` is exactly `isfinite(transform(values, head))`, and `count_cells` passes the head.
  - Without the head it keeps the old parse.
  - Test: `test_n2_labelled_is_the_scorers_own_test_per_head`.
- **N-3: closed.** `test_n3_a_freeze_pinning_ea_biofilm_otherwise_is_refused` fails with the check removed (RN3, and M3's mutation in the fail-before record).
- **N-5: closed.** `tests/test_ea_biofilm.py` is in the England pin.

## The diff: nothing else changed

- **Every hunk belongs to one of these:**
  - the TabPFN removal;
  - the label text;
  - N-2, N-3, N-5;
  - the ids file's ruling record;
  - the pin row's own fields (`fixes`, `supersedes`, notes).
- **Test changes.**
  - The X-1 count test now names real heads (`log_no3`, `log_tp`), because counting uses each head's transform. Its assertions are unchanged.
  - Two TabPFN tests were removed (above).
- **Suite size.** The suite grew from 106 to 110 tests: −2 TabPFN tests, +1 models, +1 plan, +4 driver.

## Tests

**Full England suite** (current tree; one run, 21:44 to 21:58:29Z): **110 passed** in 844.5 s, exit 0. It covered the 11 pinned England test files and `test_ea_biofilm.py`.

**Reversions** (`scratchpad/dev06/revert_d6.py`; 21:58:37 to 22:19:38Z). Each case is a scratch copy of the current tree with one change reverted, running its tests.

| Case | Change | Result |
|---|---|---|
| S0 | none | label-text test passes |
| RD1 | no explicit TabPFN-baseline check in `lists` | plan test **fails**: the baseline is still refused by `_fittable`, but not with the explicit message |
| RD2 | TabPFN fittable again | plan test **fails** |
| RD3 | `fit_any` fits TabPFN | models test **fails** (`DID NOT RAISE`) |
| RD4 | `predict_any` runs TabPFN | models test **fails** |
| RD5 | the EA freeze may list TabPFN | driver test **fails** (`DID NOT RAISE`) |
| RD6 | rows without the label text | label-text test **fails** |
| RD7 | `RESULTS.json` without the label text | label-text test **fails** (`KeyError`) |
| RN2 | `count_cells` without the head | `test_n2` and the X-1 test **pass (survives, Z-3)** |
| RN3 | no freeze-spec check | `test_n3` **fails** |
| PD8 | the prediction script's TabPFN refusal removed | both whole files **pass (survives, Z-2)** |

## Outside this pin (for the coordinator)

**The NEON tree moved during this review.** This is the deviations 06 D6-3 work, which comes to me next as pin `29a1496307bc`.
- **21:40:52–21:41:22Z.** Four NEON look files were edited (file times), so the tree stopped matching `fdc37cc47896`.
- **21:45:35Z.** NEON pin `3277105b9389` was registered.
- **21:45:55Z.** The candidate was regenerated.
- **21:46:32Z.** `microbe_prefit_extra.py` changed after that pin.
- **22:00:15Z.** NEON pin `29a1496307bc` was registered, and the tree matched it at 22:01:25Z.
- **Throughout:** `prefit_extra.py` was untouched.

Scratch: `/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/dev06/`.
