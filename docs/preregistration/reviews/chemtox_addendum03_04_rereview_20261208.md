# M4 SENTINEL-Toxin — focused re-review of addenda 03 and 04 (2026-12-08)

**Reviewer:** independent code reviewer, continuing the review commissioned under **P3-1 step 4**.
**Predecessor:** `docs/preregistration/reviews/chemtox_addendum01_review_20261207.md` (F1–F12).

**Snapshot.** Every statement below describes the working tree as of **2026-12-07 23:57 ET /
2026-12-08 04:57 UTC**. This matters: **the tree changed four times while I was reviewing it**, and
several findings flipped from "not fixed" to "fixed" between my first and last reading of the same
file. Where that happened I say so, because the lead is being asked to stamp a *state*, and no
registered entry currently describes this one (§1).

**Under review.**

| entry | registry row | files | drift vs this snapshot |
|---|---|---|---|
| addendum 01 | `a07cee992441`, `ad6af09e7e45` | 23 | 4 / 3 |
| addendum 02 | `d92d86e24de6` | 29 | 6 |
| **addendum 03** | `5fc6c582faab` | 39 | **8** |
| **addendum 04** | `80ee950ade00`, `b98db43c312b` | 47 | **10** |
| addendum 05 | `97ca2a7c7e2b` (04:53:07Z) | 47 | **9** |
| re-issue 01 | stamped `bbc8c34e3963` | — | rulings R1–R7 |
| re-issue 02 | stamped `cdc329f62051` | — | T7x/T8x |

**Method.** Read-only; nothing edited but this file, no registry row written, nothing fitted. All
figures re-derived independently with `/home/bcheng/miniconda3/envs/sentinel2/bin/python -B`,
`CUDA_VISIBLE_DEVICES=""`, and — per the host constraint relayed mid-review (load 130 on 48 cores) —
`OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4` under
`nice -n 15`, one run at a time, targeted files only. **No label value of any sealed or reserved
block was read.**

---

## Verdict: **FAIL**

Most of the engineering is now right, and some of it is very good. Between my first review and this
snapshot the workstream fixed **F1, F2, F3, F6, F7, F8, F9, F11, F12** and the `exact`-definition
defect I found in re-issue 02 — including the two I had flagged as blocking. The T7x/T8x design,
`block_safe`, and the MMoE fit-v2 fix are all correct and I verified them against what actually ran.

It fails on three things, and the first is the one that matters most:

1. **No code-pin entry describes the code.** All five entries, including addendum 05 registered at
   04:53Z, are drifted — 3 to 10 files each. `ladder_data.py` was last written at 23:55 and
   `chemtox_round3_p1x.py` at 23:57, one minute before my snapshot. **P3-1 step 3 cannot be
   satisfied by any row written in this state**, because the sha256 a row carries no longer names
   the code that ran. Review of a moving tree cannot certify anything, and I decline to.
2. **The test suite is red.** 12 failures in `tests/test_chemtox_ladder.py` on the current code
   (§8). The tests lag `ladder_data.py` by five minutes and its new fail-closed column check refuses
   their synthetic frames. Addendum 02 §7's "31 tests, all passing" is no longer true.
3. **F4, the mechanical parity gate, is still not implemented** — the only genuinely unfixed finding
   from my first review, now unfixed through three addenda that each claim it is done (§5).

Plus two carried items: **F10** (four counted assertions) is still not done, and the **frozen
T7x/T8x blocks still contain the 17 + 19 non-exact rows** even though the mask that admitted them is
now fixed, which breaks the equal-k basis of their stamped MDEs (§7).

### What must happen before anything is stamped or becomes final

1. **Stop editing, then pin.** Register one entry whose 47-odd files all hash to the tree, with no
   edit after it. Nothing registered under a drifted entry can be treated as final.
2. **Make the tests green** and add the two that are missing: one asserting the five-component cell
   key on a real frame, one calling `assert_parity` through a runner path.
3. **Wire `assert_parity`** into `chemtox_round3_p1x.py` and `chemtox_mmoe2.py`, over all
   parity-bound arms of a fold, **before** any of them is scored, and let it raise.
4. **Redraw T7x/T8x** under the corrected `exact_mask`, or have the lead accept the unequal-k
   blocks with their recomputed MDEs of **0.0480 / 0.0491** and withdraw the
   `unit_sizes_all_equal_k` claim.
5. **Supersede the 6 live T7x/T8x rows** — they ran under the superseded bracket key.
6. Close **F10**; write the **F5** disclosure row that R6 made mandatory.

---

## 1. Pin coherence — the blocking problem

Re-hashing every file of every chemtox code-pin entry against this snapshot:

| entry | registered | files | drifted files |
|---|---|---|---|
| add01 `a07cee992441` | 03:37:12Z | 23 | `arch_v3_mmoe.py`, `chemtox_arch_v3_mmoe.py`, `chemtox_round3_build_blocks.py`, `chemtox_round3_register_codepin.py` |
| add01 `ad6af09e7e45` | 03:37:43Z | 23 | 3 of the above |
| add02 `d92d86e24de6` | 03:52:50Z | 29 | + `ladder_data.py`, `ladder.py`, `trident2_reimpl.py`, `test_chemtox_ladder.py` |
| **add03** `5fc6c582faab` | 04:25:06Z | 39 | 8, incl. `mmoe_fit2.py`, `chemtox_mmoe2.py` |
| **add04** `b98db43c312b` | 04:39:20Z | 47 | 10, incl. `chemtox_round3_p1x.py`, `chemtox_round3_build_blocks_x.py` |
| add05 `97ca2a7c7e2b` | 04:53:07Z | 47 | **9 — already drifted four minutes after registration** |

Two of these are new since the coordinator's brief: a second addendum-04 row (`80ee950ade00`,
04:33:46Z) and an addendum 05 (04:53:07Z) that I was not asked about and that is itself already
stale.

`scripts/eval/chemtox_round3_build_blocks.py` and `sentinel/models/chemtox/arch_v3_mmoe.py` are
drifted from **every** entry including the newest, so the drift is not simply "the latest work is
ahead of the latest pin" — files pinned five times over are no longer what was pinned.

**Consequence.** `validate_codepin` (now correct, §6) re-hashes the entry at process start and
refuses on mismatch. Any new run with any registered sha will therefore now **refuse to start**. The
six live T7x/T8x rows carry `16dda2aaa0…` (addendum 04), whose entry has since drifted in 10 files
including `ladder_data.py` and `chemtox_round3_p1x.py` — the two that define what those rows mean.
Their provenance is unrecoverable from the registry alone.

This is not a nitpick about hashes. P3-1's entire mechanism is that a pre-review row names the code
it ran under so that a defect can be traced to the rows it contaminated. With the tree ahead of
every entry, that mechanism is off.

## 2. Finding-by-finding status at this snapshot

| # | status | note |
|---|---|---|
| **F1** A1 not a point-target ablation | **FIXED** | `ladder.py:333-340` calls `as_point_targets`, sets `lo = hi = pt`, forces `code = 0`; `:373-378` returns plain MSE `mean((mu - lo_b)**2)`. `as_point_targets` exported. |
| **F2** bracket key | **FIXED late** | §3 |
| **F3** cumulative-softplus ordering | **FIXED late** | §4 |
| **F4** parity gate | **NOT FIXED — BLOCKING** | §5 |
| **F5** 192 C2 rows | **PARTIAL** | R6 says they "stand, with one disclosure row". I searched the registry: **no such row exists**; the 192 still carry no `pre_review` and no `codepin_sha256`. |
| **F6** stale MMoE runner pin | **FIXED** | pinned at its current hash from addendum 03 onward. |
| **F7** incomplete entries | **FIXED for the named modules** | §6 |
| **F8** unvalidated `--codepin-sha` | **FIXED** | §6 |
| **F9** metric scored censored rows as points | **FIXED** | §6 |
| **F10** one counted assertion, not four | **NOT FIXED** | `round3.py` is byte-identical to the addendum-01 version (`d582a133…`, mtime 16:13); it holds two `raise Round3Error`, which are the original `removed_sealed == 0` and `cap < 1`. Re-issue 01 §5 says "All four subtractions now assert their counts". None of the other three does. |
| **F11** both rows labelled addendum 01 | **FIXED** | each entry carries its own `model`. |
| **F12** `trident2_reimpl` encoder docstring | **FIXED late** | now reads *"a trainable MLP on **the parity block only - no pretrained embedding at all**"*, matching what `p1x` passes. |

## 3. The bracket key (coordinator item 2) — now implemented, not yet pinned

**At my first reading** (≈04:40Z) `ladder_data.py` still carried the superseded key and the three
required columns appeared in no chemtox source file. **At this snapshot** the stamped key is in
place:

```python
CELL_KEYS = ("test_id", "effect_norm", "measurement_norm", "duration_h", "conc1_type_norm")
CELL_KEY_EXTRA_COLUMNS = ("test_id", "measurement_norm", "conc1_type_norm")
```

(`ladder_data.py:74, 80`) — exactly re-issue 01 §2 and **R2**. It is **fail-closed**: a frame
missing any of the three is refused with an explicit message rather than falling back
(`ladder_data.py:146-152`), and since `round3.build_universe` is pinned and cannot be edited,
`ladder_data.py:424` joins the three columns itself. That is the right way to do it.

**The widening rule (R3) is correct** and was correct before: `lo = max`(NOEC-side),
`hi = min`(LOEC-side), and on `lo >= hi` keep `lo`, set `hi = +inf`, set `kind = "lower"`, increment
`inconsistent_brackets`. Nothing averaged, nothing reconciled.

**I verified independently that the new key delivers what re-issue 01 §1 promises.** Computed on the
T7x training side with **both** frozen blocks' rows removed first (stricter than S3 requires), no
per-row value inspected:

| key | nominal | inconsistent | share | valid two-sided | rows in valid |
|---|---|---|---|---|---|
| old (`cas·species·duration·effect`) | 11,124 | 6,112 | **54.9 %** | 5,012 | 12,898 |
| **new (`test_id·effect·measurement·duration·conc1_type`)** | 14,831 | 3,222 | **21.7 %** | **11,609** | **24,462** |
| looser (`test_id·effect·duration`) | 12,195 | 5,327 | 43.7 % | 6,868 | 15,694 |

My frame is smaller than re-issue 01 §1's T7 training side (116,029 against 165,748, because T7x
holds out different, exact-rich units), so the absolute counts differ — but the **ratio and the
ordering reproduce exactly**: 21.7 % against the reported 23.4 %, and the same-test key more than
doubles the valid brackets while the looser key only partly closes the gap. `test_id`,
`measurement_norm` and `conc1_type_norm` have **zero** missing values on that frame. **R2 is a sound
choice and the implementation now matches it.**

**But the six live rows did not run under it.** Their `interval_report`s record the old key's rates
— 54.4–55.5 % inconsistent on T7x, 57.7–60.6 % on T8x, against the new key's ~22 % — with 2,993 to
4,160 valid two-sided cells per fold. They must be superseded and re-run.

## 4. F3 — the MATC constraint is now implemented

`ladder_data.py:208-220` and `:318-330` add `_constrain_matc`, which replaces a MATC's degenerate
`lo == hi` interval with the **intersection** of that interval and its own cell's bracket, so
`NOEC <= MATC <= LOEC` holds by construction. That is **R4(i)**, and it was absent at my first
reading. Combined with `chronic <= acute` via `acr = softplus(u_acr(z))` (`ladder.py:227-231`,
checked at `:414-417`), R4's narrowed definition of "ordering by construction" is now met in code.

## 5. F4 — the parity gate is still a dead variable (coordinator item 1)

`grep -rn "assert_parity"` over `scripts/` and `sentinel/` at this snapshot returns **one line**:

```
scripts/train/chemtox_round3_p1x.py:12:* **F4 mechanical parity**: `arch_v2_arms.assert_parity` runs per fold over every parity-bound arm
```

— a **docstring**. There is no call. `chemtox_round3_p1x.py` was rewritten at 23:57, after F2 and F3
were fixed, and the parity block is still:

```python
pkey = f"{fname}"
if pkey not in parity_done:
    recs = {arm: {"n_rows": ..., "features": list(feats), "aux_targets": (),
                  "published_form": arm in PUBLISHED_FORM}}
    parity_done.add(pkey)
    run.note(f"parity seed for {fname}: {arm} {len(feats)} features")
```

`recs` is a local that is never read; it holds one arm, and `assert_parity` refuses fewer than two
(`arch_v2_arms.py:218`); and it executes after `score_exact_only` and once per fold, so it can
neither compare arms nor refuse. `chemtox_mmoe2.py` has no parity code at all.

Amendment §3's *"Parity is checked in code, not promised… **refuses to score**"* and re-issue 01 §5's
*"Wired into **every** runner"* both remain unmet, across three addenda that assert otherwise. No
live row is yet affected — every T7x/T8x row so far is `p1_ladder_A3`, so no cross-arm mismatch can
have occurred — but the gate must exist before A0, A1, A2, A4 or `trident2_reimpl` enters the same
folds, which the live `ARM_LIST` schedules next.

## 6. F7, F8, F9 (coordinator item 1) — fixed

**F7.** Both addendum 03 and 04 pin `arch_v2_folds.py`, `arch_v2_grid.py`, `arch_v2_harness.py`,
`arch_v2_selection.py` **and** `arch_v2_driver.py`, with the list in JSON
(`chemtox_round3_addendum_0{3,4}_files.json`, registered by
`scripts/eval/chemtox_round3_register_codepin_json.py`). The GF-2 breach is closed. Addendum 04 is a
strict superset of 03. Residual: `sentinel/models/chemtox/features.py` is pinned **nowhere** (it is
0444), and `configs/chemtox/arch_v2.yaml`, `chemtox_arch_v2_spent_adore_ids_v2.json`,
`chemtox_t1_clusters_v2.csv`, `prospective.parquet` and `adore/split_assignments.parquet` are
covered only indirectly through `chemtox_arch_v2_pins.json`, which is in the entry and whose 28 repo
pins and 6 data pins I re-verified as matching.

**F8.** `chemtox_round3_p1x.py:74-96` and `chemtox_mmoe2.py:50-76` each reject non-64-hex input,
require the sha to name a **registered** `codepin_entry` row, and re-hash every file in that entry,
exiting on mismatch. Two residuals: `chemtox_mmoe2.py:68-69` skips `$DATA` entries (so the frozen
blocks are not re-verified by that runner; `p1x` does check them), and validation happens **once at
process start** — the addendum-03 drift occurred mid-run and went undetected.

**F9.** `score_exact_only` (`chemtox_round3_p1x.py:139-162`) makes `micro_rmse_exact` the registry
`value`, `n_exact_scored` the `n`, and puts interval coverage in `extra.censored_coverage`, never
mixed in. Confirmed on the live rows: `n` is 3,766–6,526 against fold sizes of 30,814–47,302, i.e.
the 12–17 % exact share. R5 was also followed through to the test statistic by re-sizing the blocks
rather than leaving T7/T8 mis-sized — the right response.

## 7. T7x / T8x (coordinator item 3) — draw exact; the blocks need a redraw

**The draw is label-free and reproduces exactly.** I re-implemented the four declared steps and
compared with the frozen files:

| | T7x | T8x |
|---|---|---|
| units with any exact row | 1,616 | 1,251 |
| **eligible (≥ 3 exact)** | **918** | **881** |
| **U drawn** (50 %) | **459** ✓ | **440** ✓ |
| **rows** | **1,377** ✓ | **1,320** ✓ |
| rows per unit min / max | **3 / 3** ✓ | **3 / 3** ✓ |
| **`result_id` set identical to the frozen block** | **yes** | **yes** |
| target column present | no ✓ | no ✓ |
| chemicals / species / references | 604 / 221 / 559 ✓ | 324 / 440 / 638 ✓ |

**MDEs, recomputed from the declared formula** (s = 1.2, ρ = 0.9, α = 0.05): T7x **0.0338** (icc 0.5)
and **0.0479** (icc 1.0); T8x **0.0346** and **0.0489**. Both match re-issue 02 §4 and
`BLOCKS_X.json`, and both equal `1.0253/√U` exactly because the unit sizes are equal. The universe
holds **39,223** exact rows, matching §2. The rejected designs in §4 are consistent, and declining
the one-row-per-unit route was correct — the formula would have credited the balance without
charging for the lost averaging.

**The `exact` defect I found is now fixed in code but not in the blocks.** `exact_mask` has moved
into `ladder_data.py:110-126` as the single shared definition and now tests the qualifier properly
(`censor_kind` empty **and** `censored` false), with the docstring citing the 592 / 17 / 19 counts I
measured. But **the frozen blocks are unchanged** — both still hash to re-issue 02 §8
(`39a9e98be650c691…`, `d04183cc9dcca2d9…`) and still contain the non-exact rows. Under the corrected
mask:

| | rows passing | dropped | units | 3-row / 2-row / 1-row units | **MDE icc 1.0** | clears 0.05 |
|---|---|---|---|---|---|---|
| T7x | 1,360 | 17 | 459 | 443 / 15 / 1 | **0.0480** | yes |
| T8x | 1,301 | 19 | 438 | 427 / 9 / 2 | **0.0491** | yes |

So the blocks remain usable — both still clear the committed 0.05 — but **`unit_sizes_all_equal_k`
is now false in effect**, so re-issue 02 §3's claim that the icc-1.0 MDE is "exact, not a bound" no
longer holds, T8x loses 2 units outright, and the margins thin to 0.0480 and 0.0491. Either redraw
under the corrected mask or declare the unequal-k blocks with these numbers; re-issue 02 §4 already
anticipates this ("if any drawn row proves unusable at the look, the block falls back to
descriptive").

## 8. `block_safe` (coordinator item 4) — correct

**Per-track and scoped to the live blocks.** `BLOCK_PATHS` lists only `chemtox_round3_T7x.parquet`
and `chemtox_round3_T8x.parquet`, with the reasoning for excluding the superseded T7/T8 draws in the
comment — those were never looked at, hold no test row and no FREEZE, so returning their rows to the
universe is the right reading. `drop_block_rows` accepts a per-track subset and
`chemtox_round3_p1x.py:111-116` passes **only the track's own block**, which is what S3 requires.
`round3_universe` refuses `block_safe=False` unless `purpose="look"` and refuses `purpose="look"`
with `block_safe=True`; both refusals, the default and `drop_block_rows` are covered by tests
(`tests/test_chemtox_ladder.py:291-346`), satisfying R1's mandatory-test condition.

**Counts re-derived — exact to the row:**

| | T7x | T8x |
|---|---|---|
| **training rows** | **116,452** ✓ (§5 states 116,452) | **139,394** ✓ |
| **chemicals** | **2,751** ✓ | **2,815** ✓ |
| **species** | **1,265** ✓ | **1,490** ✓ |
| units on the training side | 1,910 ✓ | 1,490 ✓ |
| own block `result_id`s in training | **0** | **0** |
| own drawn unit keys in training | **0** | **0** |
| other track's block rows retained (S3 permits) | 423 | 557 |

**Against what actually ran:** every completed T7x/T8x prediction artefact (12 cells) contains
**zero** own-track block rows; the other track's appear in small numbers (111–235), which S3 allows.
`assert_track_isolation` runs per fold on the exact fitted frame (`:240-242`) and `load_track`
raises on any residual overlap (`:115-117`). **No own-track block row is in any training, selection
or fitted frame.**

Also confirmed: **no look has been taken.** No `chemtox_round3_t7*/t8*` row has a split outside
`pool_val`, no FREEZE exists, and the blocks plus `BLOCKS_X.json` are 0444 (an improvement on
`BLOCKS.json`, still 0664).

## 9. MMoE fit-v2 (coordinator item 5) — correct

`sentinel/models/chemtox/mmoe_fit2.py`, `scripts/train/chemtox_mmoe2.py`.

* **Budget:** `max_epochs = 300`, `patience = 25` (`:56-57`), against v1's hard 60.
* **Grouped early stopping:** `_grouped_inner_split` (`:95-109`) holds out whole `holdout_unit`
  groups, matching what the fold holds out, with a documented row-split fallback when a frame has
  too few groups. Both are in `DEVIATIONS` (`:41-42`).
* **It works.** Across the 30 registered `chemtox_arch_v3_mmoe2` rows, `epochs_run` is **29–136**
  against a 300 cap, **none at the cap**, `stopped_early` is `True` for all 30, and `inner_split` is
  `"grouped by holdout_unit"` for all 30. The v1 pathology — 17 of 21 cells stopped by the budget —
  is gone, and the rows record enough to prove it. Best T1 fold-means 1.2978 / 1.4630 / 1.3440 /
  1.3449 against `lightgbm_noemb`'s 1.2080: no longer handicapped by its budget, which is what the
  fix had to achieve.
* The 21 v1 rows and the 28 stopped P1 rows were superseded append-only
  (`superseded_under_trained`, `superseded_pre_review_code`). GF-7 holds.

Residual: these 30 rows carry addendum 03's sha, whose entry is now drifted in 8 files. The arm does
not import any of the drifted modules it depends on being stable, so **the numbers stand**; the
exposure is provenance (§1).

## 10. TRIDENT-2 retrain from source (coordinator item 6) — not in these addenda

Neither entry contains a retrain-from-source harness; `trident2_reimpl.py` is the only
implementation and `chemtox_round3_p1x.py:247` calls it. Nothing to review for S4 yet. The reading
in re-issue 01 §5 F12 is right, and I confirm it: the clone at HEAD
`e5ad83a5fd5a71686dfe83d993924f5e7bba8e2b` (clean, Apache-2.0) builds its base encoder in
`extend_tokenizer_and_model.py` by adding tokens and resizing embeddings only, with **no training**,
so it is label-free and S4-compatible. Retraining from that source is the correct resolution. Until
it exists, `trident2_reimpl` is the fallback and no result may read as "we beat TRIDENT-2" — which
the module and addendum 02 §4 both already require, and whose encoder declaration is now accurate
(F12).

## 11. Tests (coordinator item 7) — RED

Run under the host constraint: `CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 nice -n 15 python -B -m pytest -q -p no:cacheprovider
<7 targeted files> -o addopts=`, one run, 13.0 s.

**12 failed, 166 passed.** All 12 are in `tests/test_chemtox_ladder.py`:

```
test_noec_is_a_lower_bound_and_loec_an_upper_bound
test_a_noec_loec_pair_collapses_to_ONE_two_sided_interval
test_the_tightest_bounds_win_within_a_cell
test_an_inconsistent_bracket_is_widened_and_counted_not_silently_fixed
test_explicit_qualifiers_become_one_sided_intervals
test_matc_and_ec10_stay_exact_and_separate
test_acute_and_chronic_families_are_labelled
test_A0_drops_bound_only_observations
test_the_censored_fraction_is_reported_and_is_the_68_percent_claim
test_an_unknown_censor_kind_is_refused_not_guessed
test_a_missing_target_is_refused
test_vectorised_collapse_matches_the_reference_loop
```

**Cause.** `tests/test_chemtox_ladder.py` (23:50) predates `ladder_data.py` (23:55). Its synthetic
frames omit `test_id`, `measurement_norm` and `conc1_type_norm`, and the new fail-closed check
refuses them:

> `build_intervals needs columns ['conc1_type_norm', 'measurement_norm', 'test_id']. The cell key is
> the stamped five-component one …`

The refusal is **correct behaviour** — this is the F2 fix working — but it means the suite no longer
exercises the interval semantics, the collapse, the tightest-bound rule, the widening rule, A0, or
the censored-fraction claim at all. Two failures are worse than cosmetic:
`test_an_unknown_censor_kind_is_refused_not_guessed` and `test_a_missing_target_is_refused` now pass
their `pytest.raises` but match the **wrong** error, because the column check runs before the checks
they are testing — so the refusals they guard are currently untested.

Addendum 02 §7's "31 tests, all passing" and "38 tests pass" are no longer true of the pinned tree.
Still missing: no test asserts the five-component key on a realistic frame, none calls
`assert_parity` through a runner path, and `test_A1_has_no_latent_or_duration_law_path:226` still
inspects only the network, not the A1 loss.

I did not re-run the other 15 `tests/test_chemtox*` files, per the host constraint and the brief's
"targeted files only". In my first review the full chemtox suite was green (549 passed / 13 skipped,
plus 122 in a second selection).

## 12. Rows affected

| rows | experiment | finding | action |
|---|---|---|---|
| **6** | `chemtox_round3_t7x_select`, `_t8x_select` | ran under the superseded bracket key (§3); scored under the uncorrected `exact_mask` (§7); code-pin now drifted (§1) | **supersede and re-run.** Their S3 isolation, `pre_review` marking and exact-only metric are all correct. |
| **30** | `chemtox_arch_v3_mmoe2` | addendum-03 entry now drifted | **no re-run** — the arm does not import the drifted modules; record the entry's final state. |
| **192** | `chemtox_arch_v3_select` | **F5** | stand per R6, but the mandated disclosure row must be written. |
| **21 + 28** | `chemtox_arch_v3_mmoe`, `chemtox_round3_t7/t8_select` | already superseded | none; correctly done. |
| **0** | — | F4, F10, F7 residuals | no row's value affected yet. F4 must be in place before a second arm enters any fold. |

**Nothing may become final** — no final selection, no seeds-for-the-look, no FREEZE, no test look —
until items 1–6 of the verdict are closed. The T7x/T8x draw procedure, the two training-side
definitions and `block_safe` need no change; the blocks themselves need a redraw or a declared
fallback.
