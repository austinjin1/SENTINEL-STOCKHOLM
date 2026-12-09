# Lite TF25 look: focused check of pin 21 (2026-12-08)

*Independent reviewer, the same as for the review (`lite_tf25_look_review_20261208.md`, FAIL) and the re-review
(`lite_tf25_look_rereview_20261208.md`, PASS WITH FIXES). Every clock time below comes from `date` (EST) unless it is
marked as a registry time (UTC).*

**What was asked.** The coordinator asked for a focused check of M7's fixes after the re-review and the lead's R8
ruling: rev1's N-2 applies to M7, S5 `gbm_ctx` takes Secchi's slot and S8 takes TSS's, the Holm family returns to 6,
and the selection is unchanged.
- The brief first named pin 19. The check started at 16:37:45, and pin 19 appeared at 16:49:39.
- M7 then cut pin 20 (seen 17:53:27) and pin 21 (seen 18:05:11). The pin-20 rehearsal had found LightGBM refits that
  were not bit-identical.
- The brief moved to pin 21 and the candidate. The candidate was seen at 18:45:31.

**Rules kept.**
- I modified no file except this one.
- I did not run the look, read a TF25 label or open a protected file.
- Python ran with `-B` and 4 threads. pytest ran under `nice -n 15`, one run at a time, on the three TF25 test files
  only.
- Every run used scratch copies of the code, a scratch `SENTINEL_DATA`/`SENTINEL_RUNS` (with no WQP file) and an
  empty scratch registry. No GPU was used.
- The only run outputs I read are those of the validation rehearsal (`tf25_look_rehearsal_v3`).

## 0. Verdict: PASS. Freezable on candidate `bbbe96270f9a8d2d5b678e7b08e2564fec3fb099534ff0e7f72d7d7c46a1791a`

**Conditions for the FREEZE:**
1. The lead accepts D23-18's post-claim fallback (§3), and D23-17 and D23-18 are stamped.
2. The 103 listed files are set to `chmod 0444`.
3. `freeze --expect-candidate bbbe9627…` is run with the full sha above.

No item below blocks the FREEZE.

| Asked | Result |
|---|---|
| Rows | All verified (§1): pin 21 `02db1681608d`; candidate `359262d5d2dc` (sha `bbbe9627…`, 176 pinned files); label-free `c9a38d33fbb5`, predict `2eb4225ff181`, and score `a33f8127c4c2` (759 rows, 0 skipped). All pass and all name pin 21. |
| D23-18 | Sound. Within the look's process, every LightGBM model is fitted once and reused. **No path refits a LightGBM model after the claim.** Every post-claim fit has the same parameters and the same training bytes as a pre-claim fit, so it is a cache hit. The rehearsal shows it: its national_val post-claim pass added no fit (630 cached before and after), and identity held on both blocks. Non-LightGBM differences go to the stamped 0.01 tolerance and are recorded. That tolerance covers only `REQUIRED_REFITS` and the S8 nested anchor (C3). |
| R1, R2, R4-R6, R8 | All verified on pin 21 (§4). |
| M2b | Accepted. The primary guard holds: `load_labels` refuses without a sealed row, so before the claim and before the seal, and reaches no loader. A Python audit hook does not see `pyarrow.parquet.read_table` opens; I checked this. Before the claim the only parse of the label source is the precheck's presence-only frame. The pinned predict path contains no other read. |
| M3d | **Redundant, confirmed by probe (§5).** With the mutant, a second scoring attempt is still refused. A lock without a row is refused by `start_scoring`'s O_EXCL lock; a failed attempt is refused by the registry's scoring rows. In both cases no label is read and no record is written. |
| R3 tables | Complete against the re-review's lists. Three more details are needed before the write-up names P3a/P3b; they do not block the FREEZE (C5, §6). |
| Labels | The label path is unchanged from pin 18 to pin 21. Holm has 6 tests: Secchi {S5, P3b}, turbidity {S8, P3a} and TSS {S8, P3b}. The N-3 sentence is verbatim and appears on every Secchi score and comparison row. See §7. |
| Diff, pin 19 → 21 | Pin 20 changes one test line. Pin 21 adds the memo, the fallback, the rehearsal's identity rule and three tests. Nothing else changed (§2). |
| Original four checks | Pin 21's tests on pin 18's code: 13 fail and 84 pass (§8). R1's SIGTERM probe now leaves the abort record. Nothing else changed. The chmod list is exact: 103 = 103. |

**Open items. None blocks the FREEZE.**
- **C3 (Low; the lead accepts or tightens): the fallback relaxes M6f.**
  - **What changed.** Bit identity used to be the only test. Now, if it fails, the stamped tolerance decides
    (`scripts/eval/lite_tf25_look.py:381-389`).
  - **Why it is acceptable.**
    - Look rows carry no label at predict time, since `look_rows` sets `Y_COLS` to NaN. The fallback therefore
      cannot admit label leakage.
    - Every LightGBM fit is a cache hit.
    - The outcome goes into the sealed `reproduction.json`.
  - **Gap.** `check_reproduction` checks only `REQUIRED_REFITS` and the S8 nested anchor. A non-identical cell
    outside them would be recorded but not checked: the P1 OLS forms, P2a/P2b (memoised GBMs) or S6 (loaded).
  - **Optional one-line tightening:** raise if any non-identical cell lies outside `REQUIRED_REFITS`.
- **C4 (Info): memo test gaps.**
  - Two mutants survive:
    - Q6, a memo key without `y`;
    - Q7, a memo key without `X`.
  - The code hashes both, and every LightGBM call in the closure is a plain `fit(X, y)` with empty
    `args`/`kwargs`. A wrong key would also fail the pre-claim reproduction.
  - Q5 and Q9 (rehearsal-only) survive too.
  - **Optional:** in `test_one_lightgbm_fit_per_model`, add fits with a different `y` and a different `X`. Also
    record the cache size before the post-claim pass, so the look itself shows zero new fits.
- **C5 (Low; before the write-up): R3 details** (§6).
- **C6 (Info): the N-3 sentence is absent from the 8 Secchi `tf25_test_every_seed` summary rows.** The every-seed
  rows never carried a sentence, in pin 18 either. N-3 is met by the results, the FREEZE's `sentences` field and the
  Secchi score and comparison rows. **Optional:** add it if the every-seed rows are quoted.
- **C2 (Info): P9 is equivalent on the look path.** P9 removes the handler that `signals_blocked` installs for
  itself. `install_handlers()` always runs first in predict and score.
- **C1: fixed in pin 20.** In pin 19 the refused-claim test did not isolate the ownership check (P1 survived). Pin
  20's test kills P1.

## 1. Rows and objects

| Object | Registry time (UTC) | Verified |
|---|---|---|
| Pin 21 `02db1681608d` | 23:01:10 | sha `e0fd5bf6…` equals the file. 104 files: 82 code and 22 data. My scratch copy matches all 82 code hashes. |
| Label-free `c9a38d33fbb5` | 23:01:47 | Pass. Pin 21. Keys, metadata and value presence only. |
| Predict `2eb4225ff181` | 23:20:56 | Pass. Reproduction 59/59. `r3dec_cf` seed 0 equals its saved predictions (0.0) on `val_p2` and `national_val`. `rehearsal_predict.json`: `post_claim.identical` is true on both blocks, and `lightgbm_fits_cached` is 630 after each block. |
| Score `a33f8127c4c2` | 23:42:15 | Pass. 759 rows: `val_p2` 92 (`turb_fnu`), `national_val` 667 (all six targets). 0 skipped. |
| Candidate `359262d5d2dc` | 23:43:51 | sha `bbbe9627…`. 176 pinned files: 67 code and 109 data. Its code pin is pin 21, matching sha. `code_sha256` equals the look's own `closure_sha(code_closure())` on the pin-21 tree. Every code entry equals pin 21. Every pinned file's current hash matches. Selected `r3dec_cf`; counted arms `r3dec_cf`, `r3dec_cf_mt`. |

## 2. The diff, pin 18 → 19 → 20 → 21

**Pin 18 → 19** (R-items and N-3):
- **Added:** the six closure modules R4 named.
- **Changed:**
  - `tf25_look.py`: flag deferral (111-150); `claimed_by_me` and `scoring_lock_mine` (566-587); `FIXED` with N-2 and
    `N2_REPLACEMENTS` (374-380); `SECCHI_SENTENCE` (382-384).
  - `lite_tf25_look.py`: claim and lock inside the recording `try`; ownership-gated records; every scoring row and
    `SCORED.json` in one protected section; the rehearsal on both blocks; the candidate's N-2 fields.
  - `tf25_precheck.py`: `PRESENCE_ONLY` (R5).
  - `lite_r3dec_codepin.py`: the run-time modules (R4).
  - The three test files: 25 new tests (two replace removed tests with stricter versions) and 1 extended.

**Pin 19 → 20:** one line, `tests/test_lite_tf25_look_flow.py:663`. The refused-claim test's prior row becomes
`CLAIM_EXP`.

**Pin 20 → 21:**
- `lite_tf25_look.py`:
  - `_lgb_key` and `memoize_lightgbm` (166-213);
  - the fallback and its record (381-389, 398-399);
  - the memo installed in `cmd_predict` before the pre-claim refits (969) and in `rehearse-predict` (743);
  - the rehearsal's pass rule requires identity (773-774).
- The flow tests: two new tests, and the post-claim test rewritten for both outcomes.

**Unchanged from pin 18 to pin 21:**
- the label path: `tf25_labels`, `wqp_v2`, `wqp_rule`, `wqp_surface`, `matchups` and `labels2b`;
- `tf25_stats`;
- `selection()`;
- the bodies of `claim`, `seal`, `start_scoring`, `mark_aborted` and `mark_score_failed`;
- `cmd_freeze`;
- `REQUIRED_REFITS` and `REFIT_TOL`;
- the environment checks;
- all 22 data pins.

**Against the pin-18 candidate (`760b0b15…`).**
- **Pinned files:** the same 176 paths. Only the six changed code files differ; no data pin differs.
- **Changed fields:** the code pin and hashes, the comparators (`fixed_s23_7a_with_N2`, `n2_replacements`, "6
  tests"), `created`, the label-free and rehearsal row ids, the `rulings` text, `sentences` (N-3) and the selection.
  The selection only gains the S5 and S8 fence entries: its passes, counted arms, S values, tie and `selected` are
  identical.
- **Added:** `censored_values_cleared` (D23-14).
- **Identical:** `environment` and `carrier`.

## 3. D23-18: one LightGBM fit per model, and no refit after the claim

**Cause.** The pin-20 rehearsal failed the post-claim identity check on `S7_gbm_parity_unit/secchi`. D23-18 explains
it: LightGBM chooses col-wise or row-wise histograms by timing both. That is LightGBM's documented reason to set
`force_*_wise` and `deterministic` for reproducibility. The diagnosis is plausible.

**The memo.**
- **The key:** the sha256 of `get_params()`, the column names, the shapes, the float64 bytes of `X` and `y`, and
  `repr(args, kwargs)`. A hit copies the first fitted state, including the booster.
- **Every LightGBM fit in the look's closure** is `tabular.fit_gbm` (`tabular.py:172`) or `baselines.gbm`
  (`lite/baselines.py:73`). Both are a plain `fit(X, y)` on numpy arrays, so `args` and `kwargs` are empty. No
  weights, `eval_set` or callbacks exist that a truncated `repr` could confuse. XGBoost (S9) is not memoised.
  TabPFN is never imported: `no_tabpfn()` refuses if it was.

**No path refits a LightGBM model after the claim.**
- After the claim, LightGBM is fitted only inside `refit_pass(extra=…)`:
  - `tabular_group`: S3-S5, S7, S8 and P2a/P2b;
  - `s8_nested`: inner folds of the training rows;
  - `_s11`: training features plus the PCA of the saved training embeddings.
- None of these fits reads `extra`. The look rows enter only the evaluation frames. Each post-claim call therefore
  has exactly the inputs of a pre-claim call, and the memo returns the pre-claim model.
- I grepped the rest of the post-claim path for fits and found none: `load_look_inputs`, `look_features`,
  `network_pass`, `AS.load_model`, `seal`.
- **Empirically:** the national_val post-claim pass added no cache entry (630 → 630), and identity held on both
  blocks.

**The fallback.**
- If identity fails, `reproduction()` runs on the post-claim refits. Each `REQUIRED_REFITS` cell must be within 0.01
  of its registered row, and the S8 nested anchor must be exact. Only a failure stops the look.
- The outcome is written to `reproduction.json` before the seal.
- This relaxes M6f from "identical" to "identical, else the stamped standard", the same standard the pre-claim
  reproduction applies. With labels absent at predict time, what it can let through is a feature-level difference
  within tolerance, never label information.
- C3 records the coverage gap. The lead should accept the fallback as recorded in D23-18.

**Mutants on pin 21:**

| Mutant | Result |
|---|---|
| M6f, re-anchored: identity never detected | killed: `test_post_claim_validation_identity` |
| Q1 memo installs nothing | killed: `test_one_lightgbm_fit_per_model` |
| Q2 memo installed after the refits | killed: `test_predict_makes_one_fit_per_model_before_the_refits` |
| Q3 fallback always passes | killed: `test_post_claim_validation_identity` |
| Q4 no fallback | killed: `test_post_claim_validation_identity` |
| Q8 key without the parameters | killed: `test_one_lightgbm_fit_per_model` |
| Q6 key without `y` / Q7 key without `X` | survive (C4) |
| Q5 rehearsal rule ignores identity / Q9 no memo in `rehearse-predict` | survive (rehearsal only; its own record is the evidence) |

## 4. R1, R2, R4-R6 and R8 on pin 21

**R1: probes in a child process.** The real `cmd_predict` / `cmd_score` and TL functions run; checks before the claim
are stubbed; `kill -TERM` is sent during a slowed registry write.

| Probe | Pin 18 | Pin 21 (same on 19 and 20) |
|---|---|---|
| SIGTERM during the claim row | exit 143; marker only; registry empty | exit 143; marker + `ABORTED.json`; rows: claim, aborted |
| SIGTERM during the `score_started` row | exit 143; lock only; rows: claim, sealed | exit 143; lock + `SCORE_FAILED.json`; rows: claim, sealed, score_started, score_failed |
| Signal in a section, then a GIL release | `SystemExit` inside the section, 3/3 | `SystemExit` after the body, 3/3 |
| Claim refused because another pid holds the marker | — | `LookError`; no abort file or row. The P1 mutant marks the other process's look aborted. |

**R1: other handlers.** The only other SIGTERM handler in the closure belongs to `S2Extractor` (`matchups.py`), which
the look never constructs. `lite_r3dec_train.budget()`'s SIGALRM is not reached from the look.

**R2: all 20 listed guards are killed on pin 19+, each by its own new test.**
- Pin-19 run: 88 mutants, 85 killed. The survivors were M3d, P1 and P9.
- Pin 20 kills P1.
- Pin 21: 97 mutants, 91 killed. The survivors are M3d, P9, Q5, Q6, Q7 and Q9.
- Where I did not re-run a mutant on pin 21, the pin-19 result carries over: both its code and its killing test are
  unchanged.

**R4 (code closure).**
- The look's `code_closure()` on the pin-21 tree finds 67 files, every one in pin 21 with the same hash.
- The candidate holds the same 67.

**R5 (presence only).** `detection_limit` is reduced to presence inside Arrow. The test fails on pin 18 and kills P6.

**R6 (rehearsal coverage).** The score rehearsal covers all six targets on national_val, and its pass rule requires
it. See §1.

**R8 (rev1 N-2).**
- **Comparators.** `FIXED` is the stamped set without S10, plus:
  - S5 `gbm_ctx` for Secchi (`41d666b6c7a0`, 36.511);
  - S8 for TSS (`6a6139dd97ba`, 90.373).

  Both rows are in the registry as `litev2_val_national` val rows. The other four stamped rows are unchanged.
- **Selection.** Recomputed from the registry with pin-21 `selection()`:
  - **N-2:** `r3dec_cf` passes on {Secchi, turbidity}; `r3dec_cf_mt` on {Secchi}.
  - **Outcome:** ΔS 0.01173 against tolerance 0.03163, a tie, so `r3dec_cf` is selected.
  - **Compared with pin 18's comparators** (no S10): the same passes and the same outcome.

## 5. M2b and M3d

**M2b (optional audit hook; not done).**
- **The primary guard.** On pin 21, `load_labels` refuses with an empty registry and with a claim row only. In both
  cases it makes 0 `load_wqp_v2` calls. It proceeds only with a sealed row (`fc/probe_label_guard.py`).
- **Why the hook would not help.** In a scratch test, Python's audit hook saw no `open` event for
  `pq.read_table`, `pq.ParquetFile` or `pq.read_table(filters=…)`. It did see one for `pd.read_parquet` and for the
  built-in `open`. `load_wqp_v2` reads with `pq.read_table`, so a hook would miss exactly that read.
- **What remains on the predict path.**
  - `verify_pins` hashes the WQP partitions as bytes; it does not parse them.
  - The precheck reads the label source before the claim with values and detection limits reduced to presence
    inside Arrow.
  - `load_labels` is reached only from `cmd_score` after `check_sealed`.
- **Conclusion.** No other read exists in the pinned code. M2b stays as the re-review accepted it.

**M3d (check_sealed's lock and failure-file refusal removed).** Probe `fc/probe_m3d.py`, on a sealed look in a
sandbox:

| Case | Pin 21 | M3d mutant |
|---|---|---|
| `SCORING.lock` from another pid, no scoring row | refused by `check_sealed` (lock) | refused by `start_scoring` (O_EXCL on `SCORING.lock`). No failure record, because the lock is not ours. |
| `SCORE_FAILED.json` + lock + `score_started`/`score_failed` rows | refused by `check_sealed` (registry) | refused by `check_sealed` (registry) |

In every case 0 labels were read and no row was written, so M3d is redundant.

## 6. R3: the D3 tables (`docs/preregistration/lite_tf25_D3_deviation_tables.md`, sha `6bc590cc…`)

**Complete against the re-review's lists.**
- **P3:** 224-px RGB vs 256-px 4-band; 10 unfrozen layers vs full fine-tuning; the head; one model per parameter;
  search and scheduler; early stopping and best checkpoint; augmentation.
- **P2:** the feature set (checked against `tabular.cyfi_features`: 30 columns, ratios from band means, statistics on
  water pixels with all pixels below 5); the dark-NIR water mask; signed days and no land cover; the ±1-day /
  ±7-day timing against 30 days before; `GBM_PARAMS` with seeds 0-2.
- **Wording:** the "-style" wording is required throughout.

**Still to add for D3's "every deviation is listed" (C5, before the write-up):**
1. **P3b's auxiliary chip-level KD head** on the teacher μ, weight 0.3, and its `[s, c]` MLP 64 → 256. These are
   `fit.py:50,64` and `nets.py:282-337`, and amendment §5 lists them. The table's P3b note names only the 56
   features.
2. **Input normalisation.** Ours uses per-band training mean and std (`fit.py:390-391,420`), not the backbone's
   ImageNet preprocessing.
3. **Optimisation details.**
   - AdamW applies decoupled weight decay 1e-4 to every parameter, so "no L2" holds only for the head's L2 term.
   - The schedule is 2 warm-up epochs plus cosine.
   - Gradients are clipped at 5.0, and training uses AMP.

## 7. Labels, Holm 6, the S5 and S8 slots, and N-3

**The label path is unchanged from pin 18 to pin 21.** Its D23-14 clearing and the M17 sample-key test were reviewed
before. `load_labels` runs only after the seal (§5).

**Holm 6.**
- **In the code:** the carrier's Holm family is built from `FIXED`, so it has 6 tests. The score end-to-end test
  asserts 6 `carrier_fixed` a2 rows with Holm.
- **In the score rehearsal (validation labels):** exactly 6 `carrier_fixed` a2 rows: Secchi vs S5 and P3b,
  turbidity vs S8 and P3a, TSS vs S8 and P3b. The Holm decisions match a step-down at α = 0.05 over 6 one-sided
  p-values. The rehearsal is descriptive; its numbers are not results.
- **No S10.** No row names S10 or TabPFN outside the sentence.

**N-3.**
- `SECCHI_SENTENCE` is byte-identical to rev1's N-3 quote; rev1's sha `4b4e7a2a…` is unchanged.
- It is used for Secchi only.
- In the rehearsal it is on all 47 Secchi score rows and all Secchi comparison rows, and on no other target.
- The FREEZE candidate's `sentences` field carries it.
- It is absent from the 8 every-seed rows (C6).

## 8. The original four checks

1. **New tests against pin 18.** I ran pin 21's three test files on pin 18's code: 13 failed and 84 passed.
   - **The 13** test changed code: R1 ×5, R5, R8 / N-3 ×4, and pin 21 ×3. The three pin-21 tests also fail on pin
     20.
   - **The 15 new tests that pass on pin 18** cannot fail there by construction:
     - 12 pin guards pin 18 already had (R2). On pin-18 code with the new tests, all 15 R2 mutants are killed, each
       by its own new test (`fc/mutation_p18new19.tsv`). These 12 tests kill 14 of them. M6f was killed by the
       post-claim test in its pin-19 form; in its pin-21 form that test fails on pin 18 outright and is among the 13.
     - 3 pin R1 conditions pin 18 never reaches. On pin 21 they kill P10, P2 and P1.
2. **R1's SIGTERM probe** now leaves the claim row, an abort row and `ABORTED.json` (§4).
3. **Nothing else changed** beyond pin 21's D23-18 change (§2, §3). I took a snapshot of the 207 pin-21, candidate
   and governing files (18:51:46-18:52:22) and re-took it at the end (§9).
4. **The chmod list.** `M7_tf25_chmod_list_pin21_20261208.md` lists 103 paths. They are exactly the 103 writable
   pinned files of candidate `bbbe9627…`; 73 pinned files are already read-only (checked 18:53:30). `cmd_freeze` is
   unchanged since pin 18: it checks `--expect-candidate`, runs `verify_pins`, refuses any writable pinned file and
   writes once, O_EXCL 0444.

## 9. Evidence and stability

**Scratch root:**
`/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/lite_tf25_rr/`

| What | Where |
|---|---|
| Copies of each pin | `p18/`, `p19/`, `p20/`, `p21/`; mixed trees `p18new19/`, `p18new21/`, `p20new21/` |
| New tests on pin 18 | `fc/p18_with_p19_tests.txt`, `fc/p18_with_p21_tests.txt` |
| Probes | `fc/run_window_probes.sh`, `fc/probe_score_window.py`, `fc/probe_refused_claim.py`, `fc/probe_label_guard.py`, `fc/probe_m3d.py`, `fc/audit/`, `probes/probe_claim_window.py`, `probes/probe_sigmask3.py` |
| Mutants | `fc/mutants19.py`, `fc/mutants21.py`, `fc/run_mut.sh` |
| Mutation results | `fc/mutation19_results.tsv`, `fc/mutation19_p10.tsv`, `fc/mutation20_survivors.tsv`, `fc/mutation21_results.tsv`, `fc/mutation_p18new19.tsv` |
| Closure, candidate and chmod scripts | `fc/closure_check.py`, `fc/fc_cand.py`, `fc/fc_cand2.py` |
| Saved candidates | `fc/candidate_pin18.json`, `fc/candidate_pin21.json` |
| Snapshots | `fc/snap21_a.json` and the end snapshot `fc/snap21_b.json` |

**The look is unused** (18:52:22): 0 `lite_r3dec/tf25_test_*` rows, 0 authorisation rows, no
`FREEZE_lite_tf25.json`, no `sentinel_runs/lite/tf25_look`.

**End snapshot** (`fc/snap21_b.json`, 18:55:26-18:56:05): all 207 files are identical to the start snapshot, in
both hash and mode. The look is still unused: 0 TF25 look rows, 0 authorisation rows, no FREEZE, no look directory.
Nothing pinned changed during this check.
