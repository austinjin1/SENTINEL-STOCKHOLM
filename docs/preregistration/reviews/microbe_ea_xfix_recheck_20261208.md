# Re-check: M3 England fixes X-1 to X-4, X-5 and E9 under England pin `962f5f4cc605` (against `microbe_ea_fixes_recheck_20261208.md`)

**Date:** 2026-12-08, 12:48–13:25Z (07:48–08:25 EST).
**Reviewer:** the independent Claude agent that wrote the England driver review and its first re-check.
**Mode:** read-only.
- No file was edited except this one, and no registry row was written.
- Nothing was fitted. One read-only computation ran on the NEON development tokens (the E9 vote, label-free).
- No England label value was read, and no NEON test-block row was read.
- Every run was one at a time, at 4 threads, `nice -n 15`, `python -B`, with no pytest cache.

**Lead texts checked.**
- `microbe_ea_lead_rulings_20261208.md` (sha256 `8b59e917…`, 0444): ruling EA-2.
- `docs/plans/round3/LEAD_RULING_NO_TABPFN_20261208.md` (sha256 `56d12cb6…`, 0444; lead row `e84863dd805e`, 12:46:18Z): TabPFN is used nowhere.
  - M3 removes the England TabPFN comparators in a later pin.
  - As the coordinator asked, no TabPFN item (X-5) blocks here.

---

## Verdict: **PASS**

- **X-1 to X-4 are fixed as asked.** Each fix's test fails when only that fix is reverted on the current code, and passes on the unmodified copy.
  - X-4 is judged on its own behaviour: with only its hunk reverted, its test fails at the missing `oov_share` summary.
- **E9 is fixed per ruling EA-2.** Unassigned reads are now a category in the window vote.
  - The tie order differs from `niche._majority` in one family window of 73,353 on the NEON development tokens (N-1).
- **X-5:** the TabPFN wording is fixed. Not blocking, per the coordinator.
- **Pins.** The 11 England test files and the synthetic simulator are pinned. The stream's own test, `test_ea_biofilm.py`, is not (N-5).
- **The diff.** Nothing else changed.
- **Timing.** Nothing in the England pipeline has run yet:
  - no label download (0 `label_pinned` rows);
  - no counts-only run (0 `counts_only` rows, no counts file);
  - no EA pre-fit (`sentinel_runs/microbe/ea_prefit` is absent);
  - no EA freeze.

  So X-1 is in place before the one-shot count, and E9 before the first England input.
- **Tests.** The full England suite passed: **106 passed** in 649 s, exit 0.

### Recommended (non-blocking)

- **N-1 (Low). E9's tie order is not `niche._majority`'s.**
  - `niche._majority` maps unassigned to `""`. That sorts first in label order, so unassigned wins every tie.
  - `design.py:49` uses the sentinel `"__unassigned__"`. That sorts after capitalised names, so a genus with a capitalised name wins a tie against unassigned.
  - EA-2 says this "is `niche._majority`'s reading", and `design.py` "changes to match it".
  - **Measured on the NEON development tokens:** 1 family window of 73,353 differs (read mass ≈ 0); no genus or order window differs.
  - Either align the tie order the next time `design.py` changes anyway (sentinel `""`, then map it to None), or record the deviation.
  - It does not justify a re-pin by itself: `design.py` also sits in the R3-A pins `0aa0cc1c74a8` and `1d912b75f92b`.
- **N-2 (Info). X-1's exactness.**
  - I tested `labels.labelled` against the scorer's own test, `isfinite(labels.transform(·, head))`, on 20 edge-case cells for all 10 England heads.
  - They agree everywhere except a literal "-inf" on the 7 log10 heads. The scorer floors that cell to a finite value; `labelled` counts it as unlabelled.
  - "-inf" is not a realistic EA cell. For exactness, `labelled` could be defined per head as `isfinite(transform(values, head))`.
- **N-3 (Info). X-2's freeze-spec check has no test.**
  - With the check (`look.py:253`) removed, the whole `test_microbe_ea_final.py` still passes (probe PX2d).
  - Add a case: a freeze whose `ea_biofilm` snapshot uses other patterns must be refused.
- **N-4 (Info). The `ea_biofilm` data pin covers every top-level `*.parquet` of `processed/ea_biofilm`.**
  - That includes `run_stats.parquet` and `run_stats_this_pass.parquet`, which the stream rewrites on every pass.
  - Re-running the stream after the predictions, even a pass that adds no run, changes the pin and refuses the look until a re-prediction. So do not re-run it once the predictions exist.
  - The England code pin's own `ea_biofilm` entry uses three named files (`microbe_ea_code_pin.OPTIONAL_DATA`). That is a different pin from the freeze's, and nothing compares the two: `check_code_ties` compares modules only. So the two shapes do not conflict.
- **N-5 (Info). Pin `tests/test_ea_biofilm.py`** with the England tests at the next pin. It tests the stream script (window extraction, quality and counts), and that script is itself in the England pin.
- **N-6 (Info). Re-check the later TabPFN pin.**
  - Removing the England TabPFN comparators changes `FIT_MODULES` (`tabpfn_pin.py`) and the frozen lists.
  - No England unit exists yet, so nothing is stranded, but that pin needs the same re-check.

---

## Snapshot

- **England code-pin row `962f5f4cc605`** (`microbe_round3/code_pin_ea`, 08:12:34Z):
  - `pre_review` true, `supersedes` `7fd106a8af3b`, and `fixes` names X-1..X-4, the X-5 wording, E9 and the test pinning;
  - 55 files, all equal to the working tree at 12:48Z and again at 13:21Z;
  - data pins unchanged: `microbe_wq` `c43a6855…`, `microbe_wq_geo_dev` `b0c8e11f…`, `silva_138_2` `c779f51f…`;
  - `ea_biofilm` is still None, because the stream has not run.
- **Against `7fd106a8af3b`:**
  - **removed:** nothing;
  - **added:** 11 England test files and `tests/microbe_synth.py`;
  - **changed:**

    | File | Before | After | Item |
    |---|---|---|---|
    | `scripts/data/microbe_ea_counts_only.py` | `d0b54fe2…` | `feecbc87…` | X-1 |
    | `sentinel/models/microbe_ea/counts.py` | `37e1c1ba…` | `e9e82ec0…` | X-1 |
    | `sentinel/models/microbe_ea/labels.py` | `30cb739b…` | `5d6c1578…` | X-1 |
    | `sentinel/models/microbe_ea/look.py` | `b1efb130…` | `135ffe67…` | X-2 |
    | `scripts/eval/microbe_ea_final.py` | `61b0a0df…` | `ccbde01b…` | X-3, X-4 |
    | `sentinel/models/microbe_ea/design.py` | `798ccbfd…` | `503cb8f1…` | E9 |
    | `sentinel/models/microbe_ea/tabpfn_pin.py` | `c77a7d0d…` | `997a187c…` | X-5 |
    | `scripts/eval/microbe_ea_code_pin.py` | `33728aac…` | `2f86fe13…` | pins |
- **How the diff was read.** The `7fd106a8af3b` versions of all eight changed files survive in my scratch copies (hash-checked), so every hunk was read as a unified diff.
- **Fail-before record.** `ea_xfix_failbefore_7fd106a8af3b.log` (08:11:08Z): the four X tests fail on the old files:

  | Test | Failure on the old files |
  |---|---|
  | X-1 | `AttributeError: … no attribute 'count_cells'` |
  | X-2 | `DID NOT RAISE PinError` |
  | X-3 | `DID NOT RAISE ProtectedDataError` |
  | X-4 | `KeyError: 'non_empty_by_head_group'` |

  X-4 stops at the fixture's renamed counts key, as M3 says, so it is judged by reversion below.

## X-1: fixed

- **The parse.** `labels.labelled` (`labels.py:48-52`) parses with `pd.to_numeric(errors="coerce")` to float, exactly as `transform` does (`:38-45`). It accepts a cell only if the parsed value is finite.
- **The counts.** `counts.count_cells` (`counts.py:18-35`) works per head and letter group, over the linked runs:
  - **labelled:** cells that are non-empty and accepted by `labelled`;
  - **non-numeric:** cells that are non-empty but not labelled ("NA", "<0.01", "inf", other text).
- **The decisions.** `decisions` (`:38-48`) now reads `labelled_by_head_group`. `check_against` uses it to recompute the §4.5 decisions before the claim.
- **The record.** The counts-only script (`microbe_ea_counts_only.py:77-81`, `:99`) records both counts:
  - in the 0444 counts file;
  - in the `counts_only` row (`labelled_by_head_group`, `non_numeric_by_head_group`).

  It still emits counts only.
- **Exactness.** `labelled` agrees with the scorer's `isfinite(transform())` (the count `heads_table` makes) on every edge case tested, except "-inf" on log10 heads (N-2).
- **Tests.**
  - `test_x1` checks 1.2, 3 and 0.5 as labelled; "NA", "<0.01" and "inf" as non-numeric; blanks and None as neither. It also checks that a head with 120 labelled cells is demoted.
  - Reversion RX1 (count any non-empty text): **fails** (`{'A': 3, 'B': 3} != {'A': 1, 'B': 2}`).

## X-2: fixed

- **The data pin.** `look.EA_DATA = ("processed/ea_biofilm", ["*.parquet"])` and `ea_data_pin()` (`look.py:173-180`).
- **What the prediction manifest records** (0444, `:226-227`): the state-manifest pins, the pre-fit inputs, `data.ea_biofilm` and its spec.
- **What `verify_predictions` checks before the claim** (driver `:262`):
  1. The manifest's inputs equal the freeze's `ea_prefit.inputs` (`:248-250`).
  2. The freeze pins `ea_biofilm` as exactly `("processed/ea_biofilm", ["*.parquet"])` (`:253-254`).
  3. The manifest's data pin equals the freeze's pin and a fresh recomputation (`:255-256`).
- **The chain is closed.**
  - `check_states` → `verify_pinned` re-hashes every input the freeze pins (driver `:501`).
  - `verify_data_pins` re-verifies every freeze snapshot by its own spec (`:492`).
  - The prediction script reads its inputs through `input_path`, which checks their sha256.
- **The data pin's scope** is the five top-level parquet files the stream writes. `content_pin`'s glob is not recursive (N-4).
- **Tests.**
  - `test_x2` checks that a changed freeze input is refused, and that changed England data is refused.
  - Reversions, each **failing** (`DID NOT RAISE PinError`):
    - RX2a: no inputs check;
    - RX2b: no data check;
    - RX2c: the manifest compared with the freeze only, without the recomputation.
  - Probe PX2d (the spec check removed): **survives** (N-3).

## X-3: fixed

- **The fix.** `FIT_MODULES` now includes `sentinel/data/microbe_geo.py` (`microbe_ea_final.py:180-185`).
- **Today's rows pass.** Both England pins (`7fd106a8af3b`, `962f5f4cc605`) carry it at the current hash, `4140ac21…`. `check_code_ties` compares the modules of the FREEZE's row and every unit's row, and no England unit exists yet.
- **Tests.**
  - `test_x3` refuses a row whose `microbe_geo.py` differs.
  - Reversion RX3: **fails** (`DID NOT RAISE ProtectedDataError`).

## X-4: fixed (judged on its own behaviour)

- **The summary.** `oov_summary` (`microbe_ea_final.py:430-442`) is read from the sealed `oov_share.parquet`, reindexed to the look's runs, finite values only. It gives n, min, the quartiles (25/50/75 %), max and mean. It is descriptive.
- **Where it lands.** `facts["oov_share"]` (`:465`) goes into `RESULTS.json` and, through `**facts`, into the `h3_added_claims` summary row.
- **The file is sealed.** `oov_share.parquet` is written before the claim as an extra frame of `write_predictions` (`microbe_ea_predict.py:109-111`). It is listed in the prediction manifest, so it is verified, copied and sealed with the predictions.
- **The value is the out-of-vocabulary share.** `design.unit_overlap` does return the share of reads outside the vocabulary, whatever its name suggests.
- **Tests.**
  - `test_x4` runs the whole synthetic look, then checks n, the three quartiles, min ≤ median ≤ max, and the same quartiles in the summary row.
  - Reversion RX4 (only the `facts` entry removed, on the current code): **fails** with `KeyError: 'oov_share'`. So the test catches X-4 on its own, independently of the X-1 key rename.

## E9: fixed per ruling EA-2

- **The fix.** `design.neon_window_taxonomy` (`design.py:35-56`) makes unassigned (NaN or empty) a category in the read-weighted vote of each 230-bp window and rank.
  - A window whose plurality is unassigned stays None at that rank.
  - Ties go by label order.
  - This is EA-2's rule. The tie order differs from `niche._majority` (N-1).
- **The literal unassigned label.** `F.UNASSIGNED` is the same `"__unassigned__"` string, so a literal unassigned label is treated alike.
- **The effect, measured read-only on the NEON development tokens** (1,215 events, 3.52 M tokens, 73,353 windows; my reproduction equals the pinned function at every rank):

  | Rank | Windows that become unassigned where the old rule named one | Share of NEON read mass |
  |---|---|---|
  | genus | 0 (every NEON development token carries a genus) | 0 % |
  | family | 4 | 0.28 % |
  | order | 9 | 0.34 % |

- **Cross-stream.** `design.py` is also in the R3-A pins. `0aa0cc1c74a8` (07:07:58Z) and `1d912b75f92b` (07:23:51Z) already carry this version (`503cb8f1…`), so the England and R3-A pins agree. The older R3-A pin `742af654ad9f` held the old version.
- **No input was built with the old vote.** No England pre-fit input exists yet.
- **Tests.**
  - `test_e9` checks a window of 90 unassigned and 10 assigned reads: genus None, family kept, order None.
  - Reversion RE9 (unassigned dropped before the vote): **fails** (the window takes `GenusMinor`).

## X-5: wording fixed (TabPFN; not blocking)

`tabpfn_pin.py` now says the checkpoint sha256 is pinned through its `CKPT_SHA256` constant, which is in the England code pin and in `FIT_MODULES`. This is a docstring change only. The no-TabPFN ruling supersedes the topic (N-6).

## Pins and the diff

- **Pinned:** `test_microbe_ea_{150_loss,design,final,labels,models,plan,power,rdp,scoring,testlook,warren}.py` and `microbe_synth.py`.
- **Not pinned:** `test_ea_biofilm.py` (N-5). The `test_hydromet_*_ea*` files belong to M6.
- **Nothing else changed.**
  - Every hunk of the eight files belongs to X-1..X-5, E9, the test pinning, or the pin row's own fields (`fixes`, `supersedes`, notes).
  - `unit_overlap`'s docstring was updated; its code is unchanged.
- **The test files.**
  - `test_microbe_ea_final.py`, against my first re-check's copy (06:34Z), adds the X tests and adapts its fixture in three places: the counts key, the England data created before predicting, and the OOV frame passed as the prediction script passes it.
  - `test_microbe_ea_{models,plan,scoring}.py` and `microbe_synth.py` are byte-identical to the first re-check's copies.
  - The other six England test files are byte-identical to a copy taken at 07:54Z, before the X fixes. `test_microbe_ea_design.py` had gained `test_e9` at 06:42Z.
  - The suite grew from 101 tests at the first re-check to 106: exactly the five new tests. No test was removed, and no assertion I could compare was weakened.

## Tests

**Full England suite** (current tree; one run): **106 passed** in 649 s, exit 0. It covered the 11 pinned England test files and `test_ea_biofilm.py`.

**Reversions** (`scratchpad/xfix/revert_x.py`). Each case is a scratch copy of the current tree with one hunk reverted, running its matching test.

| Case | Change | Result |
|---|---|---|
| S0 | none | `test_x2` passes |
| RX1 | any non-empty text counts as labelled | `test_x1` **fails** |
| RX2a | no inputs check | `test_x2` **fails** |
| RX2b | no data check | `test_x2` **fails** |
| RX2c | no recomputation of the data pin | `test_x2` **fails** |
| PX2d | no freeze-spec check (whole `test_microbe_ea_final.py`) | **all pass (survives, N-3)** |
| RX3 | `microbe_geo.py` removed from `FIT_MODULES` | `test_x3` **fails** |
| RX4 | no OOV summary in `facts` | `test_x4` **fails** (`KeyError: 'oov_share'`) |
| RE9 | unassigned dropped before the vote | `test_e9` **fails** |

**Read-only computation.** `scratchpad/xfix/e9_ties.py`: the E9 vote on the NEON development tokens, the same inputs as `microbe_ea_prefit.stage_inputs` (track `lodo`). It writes nothing.

Scratchpad: `/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/xfix/`.
