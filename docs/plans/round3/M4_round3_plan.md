# M4 SENTINEL-Toxin (registry `chemtox`) — round-3 plan

**Phase 1 deliverable** under `docs/plans/round3/ROUND3_BRIEF.md`. Written 2026-12-07 by the M4
workstream agent. **No model was fitted, no validation metric computed on any new arm, no registry
row written, no reserved label value read, nothing downloaded, no existing file edited.** Every
number marked **[M]** was computed read-only in this session from files already on disk; the
appendix gives the script paths. Numbers marked **[R]** are quoted from a registry row and carry its
id. Numbers marked **[REV]** are quoted from `REVIEW_REPORT_CODEBASE_2026-11-24.md`.

Governing texts, in precedence order, all re-read for this plan:
`chemtox_arch_v2_lead_rulings.md` (`553be413…`), `chemtox_arch_v2_lead_guard_rulings_01.md`,
`chemtox_arch_v2_addendum_01_rev1.md`, the stamped `chemtox_arch_v2_amendment.md` (`fb52cd4b…`),
`LEAD_DECISIONS_20261110.md`, `sota_campaign.md`, `RESEARCH_PLAN.md` §15.

---

## 0. The one thing the lead must decide

**Ruling F1 says all three arch-v2 blocks are descriptive only: `T1_test`, `T6a_test` and `T6b_test`
can never carry a §15.1 label.** The governing MDEs are 0.0959 / 0.1027 / 0.1033 at icc 0.5 and
0.1911 / 0.2047 / 0.2044 at icc 1.0. Lead point (f) says a powered claim needs a **new, separately
stamped track** whose label-free governing MDE at icc 1.0 is at or below an effect size the
workstream commits to **in writing before the power table is computed**, and it refuses the three
cheap fixes (lower icc, finer unit, tighter cut-off).

I now know exactly why those blocks are underpowered, and it is not the amount of data:

| Block | rows | hold-out units | Kish effective n at icc 1.0 | largest unit |
|---|---|---|---|---|
| `T1_test` | 11,363 | 546 | **33.4** | 1,115 rows (9.8 %) |
| `T6a_test` | 11,249 | 694 | **25.1** | 1,617 rows (14.4 %) |
| `T6b_test` | 4,106 | 289 | **30.5** | 555 rows (13.5 %) |

(`t1t6_mde_v2.json`, `f67d0376…`.) 546 units behave like 33 because the unit sizes are wildly
unequal. The analytic MDE is `z·s·√(1−ρ²)·√(Σ nᵤ²)/N`, so for a block whose units are **equal in
size** it collapses to `z·s·√(1−ρ²)/√U` = **1.0253/√U** at s = 1.2, ρ = 0.9. At 546 equal-sized
units that is **0.0439**, four times better than the 0.1911 actually on the books, with the same
chemistry and the same number of units.

**Decision needed (D1).** May a round-3 track define its test block *a priori* as a seeded,
pre-declared draw of **at most k rows per hold-out unit** — balanced by design — with full-block
row-weighted micro-RMSE reported beside it with equal prominence and required to agree in sign?

**A second decision is now almost as urgent (D9).** A dated search today found **TRIDENT-2**
(posted 2026-09-29): 560,780 assays, 82,775 chemicals, 6,793 species, public Apache-2.0 code and
weights, a multi-task **NOEC/LOEC/EC10/EC50** head with an endpoint-**ordering** loss and a
**taxonomic-ranking** loss, and training code that consumes **ADORE's own `split_occurrence`
column**. bioRxiv returned 503 on roughly ten attempts, so **its numbers are unread**. It is
simultaneously the new strongest published method, a direct narrowing of proposal P1, and a
comparator we cannot run from its weights without measuring memorisation. **Nothing in round 3
should be stamped before its results section has been read.**

This is not one of the three options point (f) refused, and it is not the statistics lens's
re-weighting of an existing block: it is a block-composition choice made before any fit, on a block
that does not yet exist. It is also arguably the better estimand — one chemical family should not
own 10 % of the metric.

Measured consequence **[M]**, on the round-3 universe of §6 with the project's own pinned clustering
and power helper: a 30 % unit hold-out gives **711 units / 67,012 rows** with MDE **0.2889** at
icc 1.0 as it stands, and **0.0444** balanced at ≤ 10 rows per unit — same chemistry, same units,
6.5× the resolution.

**If the lead refuses D1, M4 cannot carry a §15.1 label on any block it can build from ECOTOX.**
Reaching MDE ≤ 0.05 at icc 1.0 with natural unit sizes needs roughly 8,000 equal-sized hold-out
units; the entire clean frame yields **2,369**. In that case the honest round-3 output is a set of
measured nulls plus the closure work in §3, and this plan says so rather than pretending otherwise.

---

## 1. Where the model stands

### 1.1 Test looks and labels

Two test looks have been spent. **M4 has never earned a §15.1 label.**

| # | Look | Date | Registry | Outcome |
|---|---|---|---|---|
| 1 | **ADORE**, 8 challenge × split partitions (28,265 `result_id`s) | 2026-10-24 | `adore_chemtox_test` (225 rows), `adore_published_baseline` (51), `adore_trivial_baselines` (149) | **competitive, no label** |
| 2 | **Prospective**, 9 tracks | 2026-11-09 | `chemtox_prospective_test` (189 rows), `chemtox_prospective_test_posthoc` (44) | **competitive, no label**; one within-track Holm rejection withdrawn as a training-data effect |

Look 1 headline, ADORE `t-F2F/split_occurrence/test`, n = 4,133, micro-RMSE **[R]**:
chemprop **0.8725** [0.736, 0.986] (`78fc4bf29bd3`), NNLS stack 0.8741 (`e2601f528b45`),
XGBoost 0.9167 (`d533f2fb015d`), RF 0.9572 (`37bbdb908d34`), reproduced published
`gasser2024_xgboost_maccs` **0.9219** (`0077d9826c91`), `gasser2024_rf_toxprint` 0.9547
(`f820fea8ff2a`). The published 0.927 lies inside every CI. On the cross-taxa partition
`a-CA2F-diff` chemprop is the **worst** model, 1.2573 (`4e43fd767802`), against `ensemble_mean`
1.0712 (`02555d175206`) — a graph representation carries across chemistry, not across taxonomy.

Look 2 headline, `prospective/fish_novel/test`, n = 1,912 **[R]**: NNLS stack **1.2079**
(`75eca442cc4a`) vs re-tuned XGBoost 1.2179 (`dabcc5d8eeb1`) and published
`rf_published_mwlogp` 1.2366 (`5c4ea44e6563`). Δ vs reference −0.029 [−0.095, +0.039]; no Holm
rejection. On `crust_novel` `gpboost_multitaxa` 1.3060 (`fe657ee95afd`) was Holm-rejected within
that track only and then withdrawn: it is the only arm trained on ADORE crustacean rows, and a
post-hoc refit of the published RF on the same rows scores 1.271 against its 1.306. `algae_novel`
has n = 3 and carries nothing.

**The decisive number across the two looks:** the masked-CV ensemble gain was
−0.062 [−0.096, −0.031]; on new chemicals it halved to −0.029 and lost significance. Ensembling five
members built on one representation buys variance, which CV rewards, and not bias, which a novel
chemistry block demands.

### 1.2 Best live numbers against the bar

Architecture round v2 completed its **CPU** selection queue: 1,384 `chemtox_arch_v2_select` rows,
all seed 0, pool-validation only. Governance rows: `4919db34bd46` (`chemtox/prereg_snapshot`,
pins), `0b9c47f967e9` (amendment stamp), one `chemtox/lead_guard_rulings` row. **0 test rows on all
three blocks; no FREEZE, no `AUTHORISED.json`, no protected-labels file.** Best configuration by
fold-mean micro-RMSE, recomputed **[M]** (and reproducing the review's figures exactly):

| arm | role | T1 (4 folds) | T6 (S1–S3) | T6b (G2xTOP) |
|---|---|---|---|---|
| `r3_multitask_stack_gbm` | comparator | **1.0057 (LEAKS — C2)** | 0.9272 | **1.1101 (LEAKS)** |
| `lightgbm_noemb` (information control) | comparator | **1.2080** | — | — |
| `r1_monotone_gbm` | comparator | 1.2595 | **0.9208** | 1.3970 |
| `rx_lightgbm` / `rx_lightgbm_dur` | **candidate** | 1.2650 | 0.9243 | 1.3941 |
| `xgboost_emb` / `_dur` | comparator | 1.2766 | 0.9274 | 1.4216 |
| `rx_catboost` | **candidate** | 1.2851 | — | — |
| `r2_aft_gbm` | comparator | 1.3022 | 0.9290 | 1.4614 |
| `rf_emb` / `rf_emb_dur` | comparator | 1.3152 | 0.9324 | 1.5453 |
| `nearest_duration_carry_forward` | comparator | — | 1.0585 | 2.0226 |
| `trivial_per_chemical_mean` | comparator | 1.7532 | 1.1399 | 2.0226 |
| `haber_rule` | comparator | — | 1.7590 | 1.9379 |

Against the bar: the governing MDE on T1 is 0.0959 (icc 0.5). The **entire clean spread** across
eight tuned GBM/embedding arms on T1 is 0.107, and on T6 it is **0.012**. Even with a label
available, T6 could not resolve its own arm spread.

T2 (unseen taxa) is **stalled**, not finished: 54 `chemtox_unseen_taxa_select` rows, 13 entries with
a complete rotation, last row 2026-11-11T22:50. The leader is still a **channel-matched comparator**,
`xgboost_chan` **1.0977** (`db0509c644e9`), ahead of every candidate — best candidate
`lightgbm_resid_surrogate` 1.1016 (`b7939f670740`), chemprop 1.1679 (`2224fa8fd068`),
`gpboost_published_chan` 1.1259 (`222598f61e28`). Claim condition (d2) is failing. `LEAD_DECISIONS`
ordered T2 to run to completion and be reported; it has not.

### 1.3 Spent blocks (never reusable)

- 8 ADORE challenge × split test partitions, **28,265 `result_id`s**, frozen as
  `chemtox_arch_v2_spent_adore_ids_v2.json` (`3fa94b68…`).
- The prospective block, **11,437 `result_id`s** (`prospective.parquet`, `3b2fc439…`).
- 97 ADORE challenge × split partitions remain **unscored** (4,632 rows; 3,176 pool / 1,456
  `T1_test` / 0 T6). Lead point (b) keeps them in the universe and forbids scoring them before all
  three arch-v2 looks complete.

### 1.4 Reserved unseen blocks still available

| Block | rows | units | Status / power |
|---|---|---|---|
| `T1_test` (`chemtox_t1t6_split_v2.parquet`, `ab71aace…`) | 11,363 | 546 | unspent; **descriptive only (F1)**, MDE 0.0959 / 0.1911 |
| `T6a_test` | 11,249 | 694 | unspent; **descriptive only**, 0.1027 / 0.2047 |
| `T6b_test` | 4,106 | 289 | unspent; **descriptive only**, 0.1033 / 0.2044 |
| T2 unseen-taxa blocks (`test_blocks.parquet`, `649dc7d1…`) | 15,726 | — | unspent, `registry_rows()` 0/0/0; selection stalled |

**The unspent, unsealed data that no M4 model has ever been fitted on or scored against [M]**
(sealed `T1/T6a/T6b` ids, spent ADORE ids and spent prospective ids all removed first; "usable" =
RDKit-parseable SMILES present and molar concentration present):

| Endpoint family | uncensored rows | censored rows | chemicals | species | references |
|---|---|---|---|---|---|
| acute (LC50/EC50) | 57,983 | 11,719 | 2,963 | 2,190 | 5,707 |
| **chronic (NOEC/LOEC/EC10/MATC/NOEL/LOEL)** | **225,081** | 6,195 | **3,298** | **2,018** | 9,200 |
| both, with T2's six classes also excluded | **223,352** | 14,559 | 3,793 | 1,887 | 9,975 |

The arch-v2 **training pool is 32,106 rows**. The clean unspent frame is **7.0× larger** and
**M4 has never scored a single chronic number** — zero prior exposure on 225,081 rows.

---

## 2. What round v2 tried, and what it showed

Per arm, pool-validation only, all under `chemtox_arch_v2_select`:

| Arm | What it tested | Outcome | Information vs capacity |
|---|---|---|---|
| `lightgbm_noemb` | the information control: no pretrained block | **best clean arm on T1, 1.2080** | the control wins. Everything added on top of it is worth ≤ 0 on novel chemistry |
| `rx_lightgbm`, `rx_catboost`, `xgboost_emb`, `rf_emb` | **ChemTox-RX**: MoLFormer-XL 768-d embeddings *concatenated* (never substituted), given to every comparator (parity R4) | **negative on T1**: 1.2650 / 1.2851 / 1.2766 / 1.3152 against the control's 1.2080; **neutral on T6** (0.9243–0.9324 vs R1's 0.9208) | The highest-expected-gain item of the v2 plan is **falsified**. The embedding is 2,010 unique structures × 768 d, 0 unmatched rows (`embedding_cache_report.json`); it is not a build failure. Pretrained chemical representations do not carry information this task's GBM lacks |
| `r1_monotone_gbm` | monotone-constrained GBM on continuous duration + log-duration hinge basis | **best arm on T6, 0.9208**, and best on T6b among clean arms after `rx_lightgbm_dur` | The "trees cannot be monotone in time" argument was already known false; R1 now also **wins** the duration track. A mechanistic time law has ≤ 0.012 to take from it |
| `r2_aft_gbm` | interval-censored AFT GBM | 1.3022 / 0.9290 / 1.4614 | **The censoring lever was never actually tested.** The guarded H2 reader returns no `censor_kind`, so the harness refuses H2 rows and R2 ran as an AFT-loss GBM on uncensored pool rows only (disclosed guard gap). 11,719 censored acute rows are still untouched |
| `r3_multitask_stack_gbm` | acute + chronic in one GBM with endpoint indicators | 1.0057 on T1, 1.1101 on T6b — **both invalid (C2)** | The apparent 0.20 gain is the leak. R3 scores 0.947–1.042 on aux-covered rows and 1.103–1.400 on uncovered rows **[REV]**; uncovered is exactly the `T1_test` condition. **Expected clean effect ≈ 0.** The one lever that looked big is the one that leaked |
| trivials, `haber_rule`, `nearest_duration_carry_forward` | floors | 1.7532 / 1.7590 / 1.0585 (T6) | Carry-forward at 1.0585 against 0.9208 shows the duration axis is largely a per-chemical offset problem, not a shape problem |
| `ted`, `timehead`, `rx_chemprop`, `mmoe`, `gpboost_published`, `rf/xgboost_published_adore`, `readacross`, `r5_trident_released_errors`, all 4 ensembles | the 176 GPU configurations and every published arm | **NOT RUN** — 0 registry rows | **Blocking:** F2 reads claim condition (a) against whichever of `mmoe` and `gpboost_published` scores lower at pool validation. Neither exists. Condition (a) cannot be read on any block |

**The round-v2 verdict on the SYNTHESIS hypothesis.** SYNTHESIS said simple ML ties because of
information and test power, not capacity. Round v2 tested four information levers and **three
came back empty, one leaked, and the fifth (censoring) was never delivered**; meanwhile the measured
test power is 4–20× too coarse to resolve the arm spread. Both halves of the hypothesis are now
confirmed with M4's own numbers, and capacity was never the binding constraint.

---

## 3. Open defects from the review, with a fix plan (these go first in phase 2)

### 3.1 C2 (critical) — the arch-v2 CV selection leaks

**Mechanism, confirmed by reading the code.** `arch_v2.auxiliary_rows()`
(`sentinel/models/chemtox/arch_v2.py:622-640`) builds `held_units` from the **sealed blocks only**:

```python
held_units = set(split.loc[split["block"].isin(("T1_test", "T6b_test")), "holdout_unit"].astype(int))
```

The function takes **no fold argument at all**. `arch_v2_driver.py:176` (`ctx.aux(need, track)`,
cache key `(target, track)`, definition at `arch_v2_driver.py:64-78`) therefore loads one auxiliary
set per *track* and reuses it for every fold, and `arch_v2_harness.py:473-490` concatenates it into
`r3_multitask_stack_gbm`'s design matrix. The pool-validation folds (T1 G0–G3 = leave-one-unit-group-out;
T6 S1–S3 = duration bands; G2xTOP = both) hold out **train_pool** units, which are not in
`held_units` — so each fold's held-out chemistry is present in the auxiliary rows of the model
being scored on it. Confirmed against the per-track reports: `aux_H3_T1.3.json` removes 43,759 rows
of held-out-unit chemistry and 13,586 of unassigned chemistry, leaving **121,678** admissible rows
(T6: 45,661) — exactly the figure the review reproduces.

**Registry-level proof, independent of reading the code [M].** Every R3 cell records its
`aux_leak_counters` in `extra`. Across all four T1 folds the 32 cells per fold carry a **single,
byte-identical** signature —
`admissible_rows 121678, removed_t2_reserved_classes 35493, removed_held_out_unit_chemistry 43759,
removed_chemistry_not_in_split 13586, removed_same_cell_as_sealed_row 10565, removed_spent_* 0`
(e.g. `ca2df4b79809` G0, `d8dd7288cbc0` G1, `91b752386d76` G2, `0f7db7a84856` G3) — and the four T6
cells likewise. If the auxiliary set had been rebuilt per fold, the counters **could not** be
identical across folds that hold out different chemistry. That single fact is both the proof and the
cheapest possible guard: **assert that the per-fold counters differ**.

Only R3 is affected. `needs_aux()` returns `"H3"` for R3 and `"H2"` for R2, and the H2 path returns
`None`; the R2 rows confirm it in the registry — `aux_leak_counters = {"H2": "not used: the guarded
reader returns no censor_kind …"}`, `parity.n_aux = None`. **R2 received no auxiliary rows at all**,
so R2 is not leaky and the censoring lever was never exercised.

**The exact fix (5 changes, in this order).**

1. **`arch_v2.auxiliary_rows()`** — add two **required** keyword arguments (required, not
   defaulted, so no caller can silently omit them):
   - `exclude_units: Collection[int]` → `held_units |= set(exclude_units)`;
   - `exclude_cells: Collection[tuple]` → unioned into the `same_cell_as_sealed_row` cell set;
   and, for `track == "T6"`, `exclude_duration_bands` → drop auxiliary rows inside the fold's
   validation duration range (`G2xTOP` passes both its unit group and the > 72–96 h band). Extend
   the existing fail-closed assertions at the end of the function to `exclude_units` and
   `exclude_cells` so the filter cannot become a silent no-op.
2. **`arch_v2_guard.load_auxiliary_rows()`** — accept `fold_units` / `fold_cells` / `fold_bands`.
   `_no_caller_paths()` keeps refusing paths; these are ids derived from the already-pinned split,
   not new inputs. Add an **eighth** exclusion, `validation_fold_chemistry`, to `_recheck_seven()`
   (rename to `_recheck_exclusions`) so the guard re-derives the cut in separate code, and write the
   per-fold report to `aux_exclusions/aux_H3_<track>_<fold>.json`.
3. **`arch_v2_driver.Context.aux()`** — cache key becomes `(target, track, fold_name)`; `run_fold`
   passes `fold_name`. Cost: the guarded H3 load runs 8× instead of 2× (≈ 80 s each, so ≈ +10 min).
4. **Re-run R3's 192 cells** — T1 32 × 4 = 128, T6 16 × 3 = 48, G2xTOP 16 = 16 — under a **new
   experiment key** `chemtox_arch_v3_select`, wrapped in `sentinel.core.runlog.TrainingRun` (the v2
   round has no `TrainingRun` entries, review O8). R3's measured upper fit is 225.2 s, so ≈ 12 CPU-h
   worst case, ≈ 5 h central, 1 job, 6 threads.
5. **Supersede, never delete.** Append `supersedes` rows marking the 192 R3 T1/T6b cells
   inadmissible for selection, and record the whole thing as a dated deviation **before** any stamp,
   as the review requires.

**The test that would have caught it** — and, more importantly, that catches the *next* one. The
leak was possible because the auxiliary concatenation happens inside each arm's branch of
`fit_entry`, where no containment check can see it. So the fix is structural:

- Split `fit_entry` so the assembled training frame is inspectable:
  `assemble_training_rows(entry, track, fold) -> DataFrame`, and route **every** arm's extra rows
  through it.
- New `tests/test_chemtox_arch_v2_foldleak.py`, parameterised over **every** entry of
  `CPU_ENTRIES` *and* the GPU entries, and every fold of both tracks:

  ```
  val_units = set(pool[fold.val].holdout_unit); val_cells = cells(pool[fold.val])
  rows = assemble_training_rows(entry, track, fold)
  assert not set(rows.holdout_unit) & val_units
  assert not cells(rows) & val_cells
  assert not rows.duration_h.between(*fold.val_band)     # T6 folds only
  ```
- A unit test on `auxiliary_rows()` with a synthetic split: passing a fold's units must leave
  **zero** rows from those units, and omitting `exclude_units` must raise `TypeError`.
- A **driver-level assertion** that the `aux_leak_counters` written for two different folds of the
  same track are not equal — the one-line check that would have failed on cell 2 of the queue.
- A **standing selection-time diagnostic**, not just a test: for every arm that consumes auxiliary
  rows, register the fold's validation RMSE split by whether the row's chemistry is auxiliary-covered,
  and refuse the arm if the gap exceeds a threshold declared before the re-run. This is exactly the
  statistic the reviewer used; registering it makes the detector permanent.

The existing `test_r3_stacks_chronic_rows_with_an_endpoint_indicator` checks that stacking happened,
never that it was admissible — that is the gap.

**How the re-run stays honest: the garden-of-forking-paths control.** The leaky selection has been
seen, and not only for R3: the complete ranking of all 11 T1 and 12 T6 entries, every configuration,
every fold, is now known to me. Eight controls, all to be written into the round-3 amendment
*before* the re-run:

- **GF-1 Full exposure disclosure.** The amendment carries the §1.2 table and names it prior
  exposure. The round-v2 pool-validation ranking may not be cited as evidence for any round-3
  choice.
- **GF-2 The re-run does not select.** Arm set, grid, fold-mean statistic, tie-break and
  `select_winner(scores)` are fixed in code and pinned by sha256 before the first cell. No human
  step between scores and winner.
- **GF-3 Nothing is carried forward on rank.** Round-3 arms come from the literature and the
  mandatory-comparator rules, not from round-v2 ranks. Any arm kept *because* it ranked well is
  named as such and counted as a forking-path cost.
- **GF-4 A registered directional prediction.** Mine, written now: *after the per-fold rebuild, R3's
  T1 fold-mean rises from 1.0057 into 1.15–1.30, and its paired difference against `lightgbm_noemb`
  on T1 falls inside ±0.05.* This makes the re-run a test rather than a search, and a miss is
  informative in either direction.
- **GF-5 New folds, new seed, new experiment key** for round 3's own selection, so the exposed
  per-fold numbers carry no information about the new folds and nothing mixes in the registry.
- **GF-6 The exposed selection cannot reach a label.** F1 already forbids a label on
  T1/T6a/T6b. The round-3 claim track is a different block on data M4 has never scored. That bounds
  the damage: exposure can bias the *arm set*, never the claim.
- **GF-7 Append-only record.** The 1,384 rows stay; the 192 R3 cells are superseded with a reason.
- **GF-8 Independent re-derivation.** A reviewer re-derives the per-fold auxiliary counts from the
  pinned split before any score exists, as this round already does for every other counted quantity.

### 3.2 W2 — RESULTS.md sentences that overstate or contradict the registry

**(a) "CV (equal 32-config budgets): tuned chemprop ties RF (Δ −0.002, CI ±0.045)"** (RESULTS.md:29).
Both halves are wrong. `rf` was frozen with **`n_configurations: 8`** (row `37bbdb908d34`, config
block) **[M]**, and `adore_chemtox_search` holds 8 rows each for chemprop, tabpfn and embeddings
**[M]** — while `chemtox_test_plan.md:72` speaks of "the 32 screened chemprop configurations". The Δ
itself exists only as prose at `chemtox_test_plan.md:65-67`: "chemprop 0.9575 vs RF 0.9605 vs
XGBoost 0.9929; chemprop−RF −0.0017, 95 % CI [−0.046, +0.043], p = 0.93 (chemical clusters)".
**Fix:** state the true budgets, and register the Δ append-only from the existing out-of-fold
artefacts through `registry.log_result` from a script under `scripts/adhoc/` with its sha256 in the
row notes (W3 rule).

**(b) "Train–test chemical overlap 0"** holds for CAS and full InChIKey only. Re-derived
independently here from `processed/adore/split_assignments.parquet` on `t-F2F/split_occurrence`
(21,981 train / 4,133 test rows; 21,503 / 3,906 join a SMILES) **[M]**:

| key | shared keys | test rows covered |
|---|---|---|
| CAS | **0** | 0 |
| full InChIKey | **0** | 0 |
| InChIKey skeleton (first 14 chars) | **10** | **682** (17.5 % of the joined rows) |
| `prospective.parent_key` (salt/stereo stripped) | **27** | **1,095** (28.0 %) |

which reproduces the review's 682 and ≈1,110 almost exactly (it reports 28 parents / 1,110 rows over
the full 4,133 denominator). Identical (test_cas, latin_name) cells: **0** here; the review's **295**
is at the structure-normalised level **[REV]**. Those rows are harder (chemprop 1.052 vs 0.833
**[REV]**), so the headline is conservative, and the published reference used the same split.
**Fix:** add the qualifier plus a clean-subset sensitivity line, and extend
`data.py:321 assert_no_chemical_leakage` — currently CAS only — to `parent_key`. The file is not
frozen and the ADORE look is spent, so this is a reporting and future-use fix, not a re-score.

**(c) `crust_novel`.** "0 of the 9 crustacean species occur in their training data" is true of the
comparators only: `lightgbm_aug` trained on **154 ECOTOX crustacean rows covering 6 of the 9
species** **[REV]**. Direction is conservative (it scores 1.4859 on `crust_novel_strict`,
`ea5ba447edde`). **Fix:** one sentence in RESULTS.md and in `docs/handoff/chemtox.md`.

**(d) Unreported results (W1).** The 1,384 `chemtox_arch_v2_select` rows have no narrative anywhere.
**Fix:** a RESULTS.md entry reporting §1.2 and §2 as the negatives they are, written after the C2
re-run so no leaky number is published.

### 3.3 W6 — data-layer defects

**(i) The ECOTOX `ion1` molar-mass bug** (`sentinel/data/chemtox_ecotox.py:382-388, 413-414`).
`has_ion` is set whenever `ion1` names an element with a known atomic mass, and that mass is then
used as the substance's molecular weight **unconditionally** — even when the element is not in the
molecule. 400 of 87,834 ion-basis rows, median shift ≈ 0.7 log10; **10 rows in the frozen
prospective set and 87 in the T2 test blocks** **[REV]**.
**Fix:** gate `has_ion` on the element actually appearing in the molecule's RDKit formula (from
`smiles_canonical`); otherwise fall back to `chemical_mw` with `mw_source =
"chemical_mw_ion_mismatch"`, and leave NaN where neither resolves. Test: for every row with
`mw_source == "ion_atomic_weight"`, the `ion1` symbol appears in the formula of the row's SMILES.
**Two constraints:** `sentinel/data/chemtox_ecotox.py` is shared data-layer code (**lead OK
required**), and `processed/ecotox/ecotox_aquatic.parquet` is pinned 0444 by the arch-v2 stamp
(`beec1f81…`), so the fix writes a **new** `ecotox_aquatic_v2.parquet` with its own manifest and
sha256, used only by round-3 tracks, plus a counted sensitivity report on the 10 + 87 affected rows
of the spent and reserved blocks. The arch-v2 pins are untouched.

**(ii) ADORE curation replicated as mortality-only** (`prospective.py:84` `EFFECTS = ("MOR",)`;
`unseen_taxa.py:83`). Correct for fish; wrong for the crustacean and algae tracks, where ADORE keeps
immobilisation and growth. `unseen_taxa.py` is pinned and **not edited** (L5). **Fix:** a dated
deviation entry for the two spent tracks; round-3 code selects effects per taxon group with the
counts reported.

### 3.4 W8 / O8 — guards, provenance, protocol hygiene

| Item | Fix |
|---|---|
| `selection_report` bootstraps only `top_k − 1` rivals (`arch_v2_selection.py:168-186`), capping the "not separable" set at 4 of 259 | Bootstrap every configuration within a pre-declared margin of the winner, or state the cap in the report. Already-written reports are re-issued, not edited |
| The arch-v2 code files are pinned but still mode 664 | `chmod 0444` the 28 pinned files (lead action) |
| 1,384 rows written from untracked code; `package_hash` changed 4× in 31 minutes; no `TrainingRun` entries | Commit the tree; wrap every round-3 job in `TrainingRun`; call `registry.snapshot_code()` when the tree is dirty |
| No data manifest for `chemtox_arch_v2` (O4) | Write one for the split, the cluster table, the spent-id list and the embedding cache |
| R2 has never seen a censored row (`censor_kind` guard gap) | Re-pin `load_auxiliary_rows` to return `censor_kind`, or declare R2 permanently the uncensored-pool AFT. **Lead ruling needed (D3)** |
| T2 stalled at 13 of 27 entries since 2026-11-11, against the standing order to finish it | **Lead ruling needed (D4)**: finish on CPU (≈ 20–30 CPU-h) and take the look, or close the track and report it as abandoned with its reserved blocks released or retained |

---

## 4. Literature check, dated 2026-12-07

**Tool status, stated plainly.** Section 4 rests on two things. (a) This repository's own dated
sources: `docs/research/04_ecotox_bioassessment.md` (verified 2026-10, every row carrying a DOI
checked in that session), `docs/novelty_checks/chemtox_prospective.md` (searched 2026-10-24) and
`chemtox_unseen_taxa.md` (2026-11-09), and `M4_architecture_plan.md` §2 (Crossref-verified
2026-11-10). (b) **Three targeted `WebSearch` queries I ran today, 2026-12-07**, on the points where
a wrong answer would change a proposal: the ADORE regression bar, censored NOEC/LOEC modelling, and
low-rank chemical × species factorisation. (c) **A delegated dated sweep that returned while this
file was being written** (molecular foundation models, duration/GUTS/DEBtox, species embeddings,
censored-data QSAR), folded in below.

**Three findings from (b) and (c) changed this plan, and they are why §4 exists:** published
factorisation on ECOTOX **withdrew P2's original claim**; **TRIDENT-2** (posted 2026-09-29, public
Apache-2.0 code and weights, multi-task NOEC/LOEC/EC10/EC50 with an endpoint-**ordering** loss and a
**taxonomic-ranking** loss) **narrowed P1 and eroded P2 further**; and **Huang et al. 2026** already
published the monotone duration law M4 had planned, measuring it as **not significant on its own**.
Everything downstream (§4.3–§4.4, §5, §6) is written accordingly. Before any round-3 amendment is
stamped, the full dated search goes into `docs/novelty_checks/chemtox_round3.md` and every
**[UNVERIFIED]** item below must be resolved — **TRIDENT-2's results section first** (see D9).

### 4.1 Strongest published methods for the exact task and metric

| Work | Task / split | Reported number | Code? |
|---|---|---|---|
| **Gasser et al. 2024**, *Environ. Sci.: Adv.* 3(8):1124-1138, DOI 10.1039/D4VA00072B | ADORE `t-F2F`, fish acute LC50, occurrence split, 26,114 pts | **micro-RMSE 0.927** (XGBoost+MACCS); RMSE_M 0.904 (RF+MACCS); RMSE_C 0.845 (RF+ToxPrint). A phylogenetic-distance GP kernel **did not help** | Yes, classical ML. **Already re-run on our split**: 0.9219 (`0077d9826c91`) |
| **TRIDENT** — Gustavsson et al. 2024, *Sci. Adv.* 10:eadk6669, DOI 10.1126/sciadv.adk6669 | EC50 + EC10, fish / invertebrates / algae; 147,864 pts, 6,473 structures; 10×10-fold CV **blocked by structure** | **fish RMSE 0.56 (EC50) / 0.65 (EC10)**; median fold error 2.66 / 3.51; beats ECOSAR, VEGA, T.E.S.T. | Code MIT, data CC BY, weights released; Zenodo 10.5281/zenodo.10260621 incl. per-SMILES 10×10-CV errors **[UNVERIFIED deposit]**. **Must not be re-run on our rows** — its training data covers them, so a re-run measures memorisation. The released per-SMILES errors (R5) are the only admissible head-to-head |
| **TRIDENT-2** — Käll, Gustavsson, Svedberg, Dalman, Henriksson, Backhaus, Kristiansson, "Assessing chemical toxicity across Eukaryota using multimodal transformers", **bioRxiv, posted 2026-09-29**, DOI 10.64898/2026.09.23.753795 — **found today, and the most important item in this table** | **560,780 assays, 82,775 chemicals, 6,793 species** (≈ 3.8× TRIDENT-1). Trains on **ADORE's own `split_occurrence` column** verbatim — the first model found that uses ADORE's prescribed split machinery rather than re-splitting | average median absolute error **1.76–3.80 fold-change** across Eukaryota (abstract). **Its RMSE on `t-F2F`, and whether it still drops limit tests, are [UNVERIFIED]** — bioRxiv returned 503 on ~10 attempts at the landing page, `.full` and `.full.pdf` | **Yes, and this is the problem.** Code `github.com/StyrbjornKall/TRIDENT_2` (Apache-2.0, pushed 2026-10-05) incl. `scripts/train_adore.py` and `scripts/train_posthuma_bench.py`; weights `huggingface.co/StyrbjornKall/TRIDENT_2`. Multi-task **EC50/EC10/NOEC/LOEC** head, taxonomic embeddings, exposure metadata, `log10` duration, a **taxonomic-ranking auxiliary loss** and a **toxicity-endpoint ordering loss** |
| **Huang, Zheng, Zheng, Xu 2026**, *Molecules* 31(13):2203, DOI 10.3390/molecules31132203 — **found today** | ECOTOX fish EC50 mortality, 52,665 records / 3,542 SMILES; train ≤ 96 h (48,728), gap 97–168 h (1,847), **extrapolation > 168 h (2,090)** | duration as a **bounded first-order TK saturation `f = 1 − exp(−t/τ)` with learnable τ** + Deep Evidential Regression. Extrapolation RMSE: baseline (`log10 t`) **1.203 ± 0.022** → **TK only 1.196, p = 0.171 (not significant)** → DER only 1.188 (p = 0.012) → **TK+DER 1.182 (p = 0.0025)**; learned τ 221–232 h | **Yes** — code, data and weights Zenodo 10.5281/zenodo.20470879 (CC BY). MDPI, single-creator deposit, no citations found. **Prior art for the exact monotone duration law M4 planned, and it measures the lever at ≈ 1.7 % with the TK term alone insignificant** |
| **Wu et al. 2026**, *J. Chem. Inf. Model.* 66(20):13302-13312, DOI 10.1021/acs.jcim.6c02487 | 6 tasks (3 groups × EC50/EC10), scaffold/acyclic-cluster 5-fold | claims **lower error than TRIDENT on all 6** and than Uni-Mol on 4 of 6; numbers paywalled **[UNVERIFIED]** | No code found. MMoE over fused representations, EC50 ≥ EC10 output constraint, heteroscedastic σ |
| **Yang et al. 2026 (GTGT)**, *ES&T* 60(3):2556-2565, DOI 10.1021/acs.est.5c12494 | species-resolved fish LC50, 2,860 compounds × 297 species, "external test" (**protocol unverified**) | **R² 0.83, RMSE 0.49** | web platform; code not confirmed. **Chemical descriptors + duration + taxonomy embeddings + mitochondrial cytochrome-*b* embeddings** — the closest prior art to §6's P1 |
| **Zubrod et al. 2024 (Bio-QSARs 2.0)**, *Environ. Int.* 186:108607 | cross-chemical **and cross-species** sensitivity | GPBoost = boosted trees + grouped random effects; benchmarked as **best 2D model** by Yuan 2026 | Released models with verbatim hyper-parameters. Already M4's mandatory `gpboost_published` (3 disclosed adaptations, all weakening it) |
| **Viljanen et al. 2023**, *SAR QSAR Environ. Res.* 34(10):765-788, DOI 10.1080/1062936X.2023.2254225 — **found today** | **factorization machines** over species × chemical LC50 pairs; 2,431 organic chemicals × 1,506 aquatic species **from ECOTOX** | reports that the approach **"can match well-tuned, complex, ML approaches"**; per-split numbers not retrieved **[UNVERIFIED]** | **Yes — Zenodo record 13284001.** The strongest published method for the cross-species question, and now a mandatory comparator. See §4.3 |
| **Posthuma, Price & Viljanen 2025** (RIVM repository) — **found today** | **Bayesian matrix factorization** (`libfm`), 3,295 chemicals × 1,267 species, ≈ **0.5 % of pairs observed**, explicit chemical × species "lock and key" interaction; predicts all pairs for hazard heat-maps and SSDs | numbers not retrieved **[UNVERIFIED]** | repository record found; code/data availability unconfirmed. Mandatory comparator |
| **Yuan et al. 2026**, *Environ. Toxicol. Chem.* 45(9):2466-2482, DOI 10.1093/etojnl/vgag081 | 50,603 records / 5,889 compounds / 2,285 species, 7 sources; structure-aware splitting | **3DMol-Tox only matches GPBoost on regression**, better within-one-bin | `tox-learn` released. The key negative for architecture-first plans |
| **Liang et al. 2026**, *ES&T*, DOI 10.1021/acs.est.6c12447 | multitask over fragmented ECOTOX with shared chemical / biological / experimental context | pooled aquatic R² ≈ 0.75 **[UNVERIFIED]**; multitask gains reportedly **shrink as structural separation grows** | unknown. Published 2026-11-02; must enter the comparator set and the novelty check |
| **Karamertzanis et al. 2026 (ECHA)**, *Comput. Toxicol.* 39:100436 | REACH-curated fish: acute 2,315 structures; **chronic only 418, modelling subset 135 NOEC/EC10** | ≤ 94 % within 1 log unit at 30 % AD coverage, ≈ 80 % at 85 %; **chronic much worse** | regulatory "within 1 log unit" yardstick |
| **Schür et al. 2025**, *Comput. Toxicol.* 35:100367 | meta-review | **no two fish-acute ML studies fully meet** the five comparability criteria | the published justification for using ADORE's splits verbatim |
| **GUTS** — Jager et al. 2011, *ES&T* 45(7):2529-2540 | TKTD survival; time-dependent LC50 follows | — | openGUTS / BYOM / `morse`. The correct citation for any mechanistic time law, and the reason such a law is **not novel as mechanism** |

### 4.2 Searched today, 2026-12-07

| Question | Result |
|---|---|
| **Has anything beaten Gasser 2024's 0.927 on ADORE `t-F2F` regression since?** | **Nothing readable has — but the slot is no longer empty.** The only 2025 ADORE work found is Lou et al., *ACS Omega* 10(33):37549-37560 (GAT / GCN / MPNN / AttentiveFP), **classification only**. However **TRIDENT-2's code trains on ADORE's `split_occurrence` column verbatim**, so it is a live claimant whose number could not be read (bioRxiv 503 throughout). **Revised verdict: the bar is unbeaten in anything we could read, and we must not assert the slot is empty until TRIDENT-2's results section is read** (D9) |
| **Does anyone impose a monotone duration–response form inside an ML toxicity model?** | **Yes, once, and it barely works.** Huang et al. 2026 (§4.1) is the exact construction — `1 − exp(−t/τ)`, learnable τ, duration extrapolation on ECOTOX fish EC50 — with the **TK term alone at p = 0.171** and the full model gaining 1.7 %. Otherwise: no ML paper found imposes isotonic / shape-constrained / Haber-parameterised duration–response on aquatic LC50/EC50; searches covered "Haber's law QSAR", "time-dependent QSAR", "dose-time-response surface". Scholz et al., *JCIM* 66(21):13809-13826 (2026), DOI 10.1021/acs.jcim.6c01812, is the best precedent for ODE-constrained kinetics as inductive bias, but on **soil dissipation**, not toxicity |
| **Does anyone model `NOEC`/`LOEC` as interval-censored bounds with ML?** | **No — and the gap is now well evidenced.** See §4.3 |
| **Does anyone learn a low-rank chemical × species interaction on ECOTOX?** | **Yes — this pre-empts P2 as originally drafted.** See §4.3 |

### 4.3 Prior art found today that changes a proposal

#### (a) The censoring gap is real, and better evidenced than §4.2 could show

Four arXiv API queries (`censored AND ecotoxicology`, `censored AND QSAR`, `Tobit AND toxicity`,
`censored AND LC50`) returned **zero** entries. **Every major ECOTOX-derived ML effort discards
censored records, verbatim:** TRIDENT-1 — *"All limit tests (data reported as 'greater than' or
'less than') were excluded from the analysis"*; Viljanen — *"we excluded data … where reported
exposure concentrations or durations were ambiguous ('>', '<' or '~')"*. Schlender et al. state the
cost explicitly without using the word "censored": *"End points that indicate bounds (more than,
less than, and in between) are disregarded… The data with bounded LC50 values could serve as a very
useful validation set for toxicity models."* The semantics are standard — CPCAT
(Delignette-Muller et al., *Environ. Sci. Eur.* 2018, DOI 10.1186/s12302-018-0178-5): a NOEC is the
highest concentration with no detected effect and a LOEC the lowest with one, **so the true
threshold lies between them**.

**The asymmetry is the story.** The species-sensitivity-distribution side of the same field does
censoring properly and says so loudly: MOSAIC_SSD (Kon Kam King, Veber, Charles &
Delignette-Muller, *ETC* 33(9):2133-2139, 2014; preprint arXiv:1311.5772) — censored data are *"not
doubtful or questionable data… they contain information as valid as non-censored data"*, and *"in
spite of their ubiquity, censored data appear to be very much ignored in ecotoxicology"*; discarding
biases HC5 **bidirectionally** and *"severely underestimate[s] the width of the confidence
interval"*. Hickey, Craig, Luttik & de Zwart, *ETC* 31(8):1903-1910 (2012),
DOI 10.1002/etc.1891: *"the value of data in ecotoxicity databases is maximized by using
(interval-)censored data."* Tooling confirms it: `ssdtools` v2 (JOSS 2025,
DOI 10.21105/joss.07492) moved to TMB for *"improved handling of censored data"*; the EPA SSD
Toolbox manual states *"only linearization can accommodate censored data in this version"*.
**So: SSD fitting treats these as intervals; QSAR/ML regression throws them away.** That is P1's
opening, and it is now cited rather than assumed.

**Methods to adapt, all from pharma/ADMET, none from ecotoxicology.** Svensson, Friesacher,
Winiwarter, Mervin, Arany & Engkvist, *Artificial Intelligence in the Life Sciences* **7:100128
(2025)**, DOI 10.1016/j.ailsci.2025.100128 (preprint arXiv:2409.04313) gives both losses in closed
form — a one-sided hinge ("censored MSE", originating in SparseChem, arXiv:2203.04676) and a proper
**censored NLL / Tobit** using log-CDF and log-survival terms. Its single most transferable finding,
verbatim: for aleatoric models *"gains were mainly seen when censored labels exceeded about 35 %."*
No peer-reviewed paper applies Cox or AFT losses to QSAR potency or toxicity; the runnable
transferable method is Hu & Nan, *JMLR* 24 (2023), code `github.com/bingqing0729/NNCDE`. Two 2026
ChemRxiv preprints (CensorADMET, 10.26434/chemrxiv.15006239/v1; UAC-GNN,
10.26434/chemrxiv.15000970/v1) are **unreviewed, two-author, no named institution** — do not cite
without verification.

**⚠️ The implementation trap, and it lands directly on P1.** Chemprop ships
`bounded-mse`/`bounded-mae`/`bounded-rmse` with per-datapoint `lt_mask`/`gt_mask`, but
`chemprop/nn/metrics.py` implements it as **residual clipping**
(`preds = torch.where((preds < targets) & lt_mask, targets, preds)`). **That is a hinge, not a Tobit
likelihood** — no normal-CDF or survival term, so it is not a proper likelihood and gives no
calibration at censored rows. A calibrated version must be written with `torch.special.log_ndtr`;
naive clamping of the survival probability gives **zero gradient on confident errors at censored
rows**. The failure signature to watch for: Suen & Cheng (Merck), ICML 2025 workshop — standard
Chemprop *"degrade[s] significantly at ~50 % censoring, predicting values clustered around the
censoring threshold even when true values lie well above."*

#### (b) TRIDENT-2 narrows P1 and erodes P2 — and we could not read its numbers

TRIDENT-2 (§4.1) predicts **EC50, EC10, NOEC and LOEC** from one multi-task head with a
**toxicity-endpoint ordering loss** and a **taxonomic-ranking auxiliary loss** over 6,793 species,
on 560,780 assays, with public Apache-2.0 code and public weights. It is the strongest published
method for M4's task as of today, and it occupies much of the ground §6 aimed at.

**What survives for P1, stated precisely.** An *ordering loss* penalises violations of
NOEC ≤ LOEC between two **point** predictions. An *interval likelihood* says the single latent
threshold lies in (NOEC, LOEC] and consumes both rows as **one** observation of it. Those are
different objects: the first regularises two estimates, the second changes what is being estimated
and recovers information from rows that carry no point value at all. P1's claim is the second, it
stands, and it is now **much narrower** — and it has a strong, re-runnable rival.

**What this does to P2.** TRIDENT-2's taxonomic-ranking loss is close to P2's nested-rank shrinkage,
over 3.6× more species. P2's remaining ground is cold start specifically, and it is thin. P2's
P(label) drops to **0.10**.

**The comparator problem, and it is serious.** TRIDENT-2 trained on 560,780 ECOTOX-derived assays
that almost certainly cover our rows, so **running the released weights on any M4 block measures
memorisation**, exactly as for TRIDENT-1. There is no released per-structure error file for
TRIDENT-2. The only admissible route is to **retrain it from its Apache-2.0 code on our training
side only** — feasible, and now a real line item (≈ 10–20 GPU-h, see D9). Its repo also contains
`scripts/train_posthuma_bench.py`, a LibFM/Posthuma benchmark on ADORE, so the
factorisation-vs-transformer comparison of §4.3(c) may already have been run by that group.

#### (c) Published factorisation on ECOTOX — withdraws P2's original claim

- **Viljanen, M. et al. (2023)**, "What is the ecotoxicity of a given chemical for a given aquatic
  species? Applying factorization machines", *SAR and QSAR in Environmental Research*
  **34(10):765-788**, DOI 10.1080/1062936X.2023.2254225; code/data Zenodo record **13284001**.
  **Factorization machines over species × chemical LC50 pairs**, 2,431 organic chemicals × 1,506
  aquatic species **from ECOTOX**. Reported conclusion: the factorization-machine approach **"can
  match well-tuned, complex, ML approaches"**.
- **Posthuma, L., Price, O. & Viljanen, M. (2025)** follow-up (RIVM repository): **Bayesian matrix
  factorization** via `libfm` on **3,295 chemicals × 1,267 species**, with **only ≈ 0.5 % of pairs
  observed**, including an explicit chemical × species interaction the authors call a **"lock and
  key" effect**; predicts every pair, for hazard heat-maps and species-sensitivity distributions.
- An earlier SAR/QSAR note records that **simple collaborative-filtering baselines work very well
  for pairwise learning unless predictions are needed for items with very few interactions** —
  i.e. the known failure mode is exactly **cold start**.

**Consequences, stated plainly.**
1. "Low-rank chemical × species interaction on sparse ECOTOX toxicity data" is **published, twice,
   with released code, on the same database and the same geometry**. P2's original novelty claim is
   **withdrawn**; §6/P2 is rewritten around cold start.
2. Both works become **mandatory published comparators** on any cross-species axis, alongside
   GPBoost and Web-ICE. Viljanen's Zenodo deposit makes a genuine re-run on our split feasible —
   licence check needed (D7).
3. Viljanen's own finding — a factorisation approach **matches** well-tuned ML — joins Yuan 2026
   (3D ≈ GPBoost), Huang 2026 (TK term p = 0.171) and M4's own measured embedding negative. **Four
   independent readings, four ties.** The SYNTHESIS hypothesis is not a cautious prior any more; it
   is the field's repeated result.
5. Three external replicate-noise floors corroborate ours: Viljanen **0.54**, Posthuma **0.51**,
   Minnema **0.54**, against M4's measured **0.511** on the T1 universe. The floor is right, so the
   ~1.10 log units of systematic error in §5 is real headroom, not mis-measurement.
4. What is **not** published, and is the sharpened P2 claim: pure factorisation **structurally
   cannot predict a species with zero records** — a latent vector must be estimated from at least
   one observation, so cold start falls back to a mean. Taxonomy-rank shrinkage fixes exactly that,
   and the T8 block is the cold-start regime.

### 4.4 What the literature implies, given §2's measurements

1. **The multitask lever is published and being mined by three 2026 groups** (Liang, Wu, Zhu). It is
   a mandatory comparator, never a novelty claim — and our own R3 evidence says its gain here was
   mostly leak.
2. **The representation lever is tapped out** (Yuan 2026: a 3D model only matches GPBoost; T.E.S.T.
   ladder: a plain GNN lands *below* a multitask descriptor model), and §2 now adds a direct
   measurement on our hardest clean track: MoLFormer-XL concatenation is **worse** than no
   embedding.
3. **Duration is closed, three ways over.** The published bar conditions on log duration (TRIDENT-1
   and -2); a GBM wins it on our data (R1 best on T6, total arm spread 0.012); and the exact
   monotone saturating law M4 planned is **already published and measured as insignificant on its
   own** (Huang 2026: TK alone p = 0.171, full model +1.7 %). There is nothing here, and that is now
   three independent confirmations rather than one.
4. **The open niche is chronic effect concentrations and their censoring structure.** The strongest
   curated regulatory chronic benchmark has **135 NOEC/EC10 modelling points**; TRIDENT-1's chronic
   arm is its weakest (RMSE 0.65 vs 0.56); the SSD half of the field treats these values as
   intervals and says the QSAR half should too (Hickey 2012, MOSAIC_SSD 2014); and **every major
   ECOTOX-derived ML effort discards them verbatim** (§4.3a). TRIDENT-2 predicts NOEC and LOEC as
   two point tasks with an ordering loss — close, but not the same object. We hold 225,081
   uncensored chronic rows, of which **152,517 rows in 25,957 (chemical, species, duration, effect)
   cells carry both a NOEC-side and a LOEC-side bound** **[M]**, plus 14,559 explicit `>`/`<` rows.
   That is the niche, and it is now a narrow one.
5. **The matrix geometry is real but already mined.** The unspent frame has **31,982 observed
   (chemical, species) cells of 13.7 M possible — 0.233 % fill** **[M]**, matching Posthuma 2025's
   ≈ 0.5 % on a comparable ECOTOX slice. Web-ICE fits pairwise regressions, GPBoost adds a random
   *intercept*, MarineTox hard-shares parameters, GTGT embeds species from genetics — and
   **Viljanen 2023 / Posthuma 2025 already learn the low-rank interaction itself** (§4.3). The
   remaining gap is narrow and specific: **cold start**, a species with zero records, where a latent
   factor cannot be estimated at all.

---

## 5. Diagnosis: why M4 is not SOTA

Ranked by how much each costs, with the evidence:

1. **Test power, and it is now the binding constraint.** Effective n at icc 1.0 is 25–33 on blocks
   of 546–694 units; F1 has already closed all three to labels. Root cause measured: unit-size
   imbalance, not data volume (§0).
2. **The training pool is small, and the loss was self-inflicted.** 32,106 rows, against 223,352
   clean unspent rows. The universe shed 26,808 rows to spent ADORE, 11,437 to the spent prospective
   block and 24,219 to T2's class exclusion. "More data" was authorised in round v2 and never
   delivered to a model.
3. **Inductive bias: three levers tested, three empty.** Pretrained representations negative on
   T1; monotone duration already a GBM capability and the GBM wins it; multitask chronic stacking
   leaked. Capacity was never the issue — the clean arm spread is 0.107 (T1) and 0.012 (T6).
4. **Information still untouched.** Censoring (11,719 acute + 6,195 chronic rows; R2 never received
   one); the chronic endpoint as a *target* (225,081 rows, zero exposure); the NOEC/LOEC bracketing
   structure (152,517 rows); the acute-to-chronic ratio (5,514 identifiable (chemical, species)
   pairs on the unspent frame **[M]**); water chemistry (hardness on 29.3 % of 73,293 inorganic
   rows **[M]**, where it physically governs metal toxicity).
5. **Not a noise problem.** Replicate floor 0.511 on the T1 universe against a target SD of 1.768,
   with models at 1.21: about 1.10 log units of *systematic* error remain. The task is far from
   saturated; nothing tried so far touches the bias.

**Conclusion.** The task as posed is a tabular regression on ~310 fixed columns, and a tuned GBM is
close to optimal for it. Round 3 must change the target and the block, not the network: a target
whose *measurement semantics* a GBM cannot represent (an ordered censored ladder), a geometry a GBM
cannot share parameters across (the sparse chemical × species matrix), 7× the data, and a block that
is balanced by design so a realistic effect is detectable.

---

## 6. Proposals, ranked by expected P(scoped label) per GPU-hour

Shared across all of them — and this is where most of the honesty lives:

- **Universe (new, label-blind):** acute + chronic, uncensored **223,352 rows / 3,793 chemicals /
  1,887 species / 884 genera / 9,975 references**, plus **14,559 censored rows** **[M]**, after
  removing (i) the three sealed arch-v2 block `result_id`s, (ii) the 28,265 spent ADORE ids,
  (iii) the 11,437 spent prospective ids, (iv) T2's six reserved classes wholesale (a strict
  superset of T2's reserved ids, so **no sealed file is read**). Every exclusion asserted with counts
  in the builder, as in round v2.
- **Hold-out unit:** connected component over (ECFP4-Butina cluster at 0.4, `parent_key` family) —
  the L2 definition, re-derived over the new chemical set with the project's own pinned
  `arch_v2.cluster_chemicals` / `arch_v2.holdout_units`, and frozen with its sha256 before any fit.
  Already computed read-only for this plan **[M]**: 3,793 chemicals (2 unparseable) → **2,508
  clusters → 2,369 hold-out units**, largest 15,343 rows (6.87 %), median 8 rows, 1,104 units with
  ≥ 10 rows. 223,284 of 223,352 rows receive a unit.
- **Comparator parity (R4), mechanically asserted:** every input, every extra row and **every
  target construction** a candidate receives goes to each mandatory comparator on identical rows,
  with the row-count and column diff logged per fold. In particular the interval target of P1/P2
  goes to the AFT GBM. If a candidate wins only because it alone got the new likelihood, it does not
  qualify.
- **Mandatory comparators:** R1 monotone GBM, R2 **real** interval-censored AFT GBM, R3 fold-clean
  multitask GBM, `gpboost_published` (Zubrod 2024, adaptations disclosed), **TRIDENT-2 retrained
  from its Apache-2.0 code on our training side only** (§4.3b — never its released weights, which
  would measure memorisation), **the Viljanen 2023 factorization machine re-run from its Zenodo
  deposit** (§4.3c), **Huang 2026's TK-saturation model from its Zenodo deposit** (§4.1 — the
  published monotone duration law, so M4 never claims it), Web-ICE-form regression,
  `lightgbm_noemb` information control, MMoE (Wu 2026 form), R5 TRIDENT-1 released per-SMILES errors
  on the intersecting SMILES, trivial / per-chemical / per-species / carry-forward floors, and the
  **matched baseline-only ensemble (X8)**.
- **Claim discipline:** 3 seeds, `all_seeds_better` reported, seed-mean paired difference, two-sided
  95 % cluster bootstrap with B = 10,000, **both** clusterings (hold-out unit and `reference_number`),
  Holm across the family, one look per block, the four scorer-side hardenings of `sota_campaign.md`
  §4, write-ups to `*_test_results.md`.
- **Committed effect size, in writing before any power table is recomputed** (lead point (f)):
  **0.05 log10 units** of micro-RMSE. Justification from counts and spent looks only: the published
  ADORE gap XGBoost → chemprop was 0.049 (`0077d9826c91` → `78fc4bf29bd3`), and the whole clean arm
  spread on T1 was 0.107. A track that cannot detect 0.05 cannot resolve this field's real effects.
- **Disk:** M4's total footprint today is ~165 MB against a 10 GB cap; 142 GB free, above the 60 GB
  floor **[M]**. MoLFormer-XL and ChemBERTa-77M (MLM and MTR) are **already in the local HF cache**
  — no download. Nothing in this plan needs more than ~1 GB.

---

### P1 — **ChemTox-LADDER**: the endpoint ladder as an interval-censored latent threshold surface. Rank 1.

**What is new.** ECOTOX `NOEC` means "no effect observed **at or below** this concentration" and
`LOEC` means "effect observed **at** this concentration": together they bracket one latent threshold,
and `MATC` is their geometric mean. The entire literature — TRIDENT, Wu 2026, Liang 2026, ADORE —
treats all of them as **point** targets with an endpoint one-hot. P1 instead models one latent
log-concentration surface `θ(chem, species, duration)` and treats each row as an **interval
observation** of it. The pre-declared ordering is only what is actually true by definition —
**NOEC ≤ MATC ≤ LOEC** within a cell (and NOEL ≤ LOEL), and **chronic ≤ acute** through a
non-negative acute-to-chronic offset, `log10 EC50 = θ_chronic + softplus(u_acr)`, which is itself a
reported output with an interval. `EC10`'s position relative to `LOEC` is **not** fixed, because it
is not ordered by definition; it is estimated. The chain is built from cumulative `softplus`, so
every ordering that is declared holds **by construction**, not as a penalty, and the `>`/`<`
qualifier rows (14,559) enter the same likelihood as one-sided intervals. Duration enters only through
the monotone saturating law `θ(t) = θ_∞ − log10(1 − e^{−kt})` (clamped, fp32-forced, unit-tested
against an fp64 reference over 1 h – 26,298 h), never into the trunk.

**Falsifiable claim.** Row-level interval information that point regression discards is worth ≥ 0.05
log10 RMSE on unseen chemistry, and the *ordering-from-one-latent* construction is worth more than
giving the same intervals to an AFT GBM.

**Why the censored fraction says this should work, quantitatively.** Svensson et al. 2025's
transferable finding is that censored-label gains appear *"mainly … when censored labels exceeded
about 35 %"* (§4.3a). M4's explicit `>`/`<` rows are **14,559 of 237,911 ≈ 6.1 %** — far below that
threshold, which is exactly why a bolt-on censored loss would have been a waste. But P1's target
construction makes the **NOEC/LOEC bracket** the censoring mechanism, and that covers **152,517 of
223,352 rows ≈ 68 %**. P1 therefore operates at a censoring rate roughly **double** the published
threshold where gains start, on a mechanism nobody has used. **This is the single strongest
quantitative argument in this plan**, and it is also the honest reason the lever is worth trying
where the others were not.

**Ablation set — a three-way comparison, pre-declared.** The ablations must separate *the data
construction* from *the likelihood*, because §4.3a shows the field conflates them:

| arm | what it isolates |
|---|---|
| **A0 drop-censored** | the status quo: discard bound-only rows (TRIDENT-1 / Viljanen behaviour) |
| **A1 point targets + endpoint one-hots** | TRIDENT-2 / Wu / R3 form — *is the interval doing anything?* |
| **A2 hinge loss** (`bounded-mse`-style residual clipping) | the cheap, already-shipped version — *is a proper likelihood needed, or does clipping suffice?* |
| **A3 proper Tobit** (`log_ndtr` CDF/survival terms) | the full candidate |
| **A4 ordering loss instead of the chain** | TRIDENT-2's regulariser against ordering-by-construction |
| **A5 intervals handed to the AFT GBM** | **not an ablation — this is R2, a mandatory comparator** |

If A1 or A5 lands within the MDE of A3, the mechanism is not what is working and the plan says so.
If A2 ≈ A3, the contribution is the data construction alone, which is a smaller but still reportable
result. Every arm reports its realised censored fraction, and the Suen & Cheng failure signature
(predictions clustering at the bound) is checked and reported for each.

**Why a GBM cannot copy it, honestly stated.** A GBM *can* take a row-level interval
(`xgboost survival:aft`), and the interval construction is a data step that parity gives it. What it
cannot do is tie a cell's endpoint levels to **one** latent through a monotone chain, share the
duration rate across endpoint families, and report the acute-to-chronic offset as a coherent derived
quantity — from a single fit. That is the whole of the claim, and R2-with-intervals is the arm that
tests it. **This is the honest weak point of P1** and the reason its P(label) is not higher.

**Data.** 223,352 uncensored + 14,559 censored rows; 152,517 rows in 25,957 bracketing cells **[M]**.
No download.

**Block (T7, primary, defined a priori now).** Unseen chemistry: 30 % of the 2,369 hold-out units,
drawn at seed 20261207, **balanced at ≤ 10 rows per unit** by a seeded, pre-declared draw. Computed
exactly for this plan with `arch_v2_power.mde_closed_form` at its pinned defaults (s = 1.2, ρ = 0.9,
α = 0.05) **[M]** — **U = 711 units, 67,012 natural rows, 1,156 chemicals, 1,080 species,
4,114 references**:

| estimand | rows in the block | MDE at icc 0.5 | MDE at icc 1.0 |
|---|---|---|---|
| natural, row-weighted (reported; sign must agree) | 67,012 | 0.1445 | 0.2889 |
| **balanced, ≤ 10 rows/unit (proposed primary)** | **4,625** | **0.0257** | **0.0444** |
| balanced, ≤ 20 rows/unit (reported) | 7,434 | 0.0263 | 0.0483 |
| balanced, ≤ 5 rows/unit (best powered) | 2,760 | 0.0267 | 0.0414 |

Every balanced variant clears the committed 0.05 **at the conservative icc 1.0**; the natural
estimand misses it by about 6×. That contrast is the whole case for D1. The **training side** is
**156,272 rows / 2,635 chemicals / 1,669 species — 4.9× the arch-v2 train_pool**. Block
composition: NOEC 29,080, LOEC 22,291, LC50 6,401, EC50 4,636, NOEL 1,944, EC10 1,242, LOEL 874,
MATC 544. The table is recomputed from the frozen split, and the cap fixed in writing, before any
fit.

**Cost.** Chemical features precomputed once (MACCS + RDKit descriptors; optional frozen MoLFormer
block, cached, as a declared variant with `lightgbm_noemb`-style control). Model = embedding tables
+ shallow MLP + ladder: **16 configs × 3 folds = 48 jobs, ≈ 15–25 min each → 12–20 GPU-h**, plus
2 GPU-h for 3-seed refits. **Cap 24 GPU-h**, ≤ 4 GB VRAM, every job ≤ 2 h. **Plus ≈ 10–20 GPU-h to
retrain TRIDENT-2 from its own Apache-2.0 code on our training side only** (§4.3b) — this is not
optional: it is the only admissible way to compare against the strongest published method without
measuring memorisation. **Revised total cap 44 GPU-h.** References on CPU ≈ 40–60 CPU-h. Wall clock
≈ 8–12 days including the §3 closure work.

**Kill criteria.** (1) The timed smoke exceeds 30 min/job → fall back to the precomputed-feature
trunk, not to fewer configs. (2) A1 within the MDE of A3 at pool validation → no mechanism claim;
report and stop. (3) R2-with-intervals within 0.02 of the candidate at pool validation → the
likelihood is the whole story; publish that and cancel the test look. (4) Any fold-leak test red →
stop. (5) **TRIDENT-2's results section, once read, already reports an interval-censored chronic
likelihood → P1's novelty claim is withdrawn before any fit and the arm becomes a reproduction.**
**P(label) 0.20**, revised down from 0.25 after §4.3b. **Up:** T7 is the first M4 block that can
detect a realistic effect at the conservative icc; the chronic endpoint has **zero prior exposure**;
P1 runs at a **68 % censoring rate against a published 35 % threshold** where gains begin; the
training side is 4.9× the current pool; and the SSD half of this field has been saying for 14 years
that these values should be treated as intervals. **Down:** TRIDENT-2 already predicts NOEC and LOEC
jointly with an ordering loss, on 3.6× the data, with public weights — and **we could not read its
numbers**; R2-with-intervals gets the same construction by parity and is cheap; Liang 2026 reports
that multitask gains *shrink* with structural separation, which is exactly this block; and four
independent readings of this field's "better structure" levers have all tied (§4.3c). **This number
is conditional on D9**: if TRIDENT-2 turns out to use a censored chronic likelihood, P1's claim is
withdrawn and P(label) is ≈ 0.05.

---

### P2 — **ChemTox-XSL**: cold-start cross-species prediction by taxonomy-rank shrinkage. Rank 2.

**Rewritten 2026-12-07 after §4.3.** The original claim — "a low-rank chemical × species
interaction carries information a GBM cannot express" — is **withdrawn as prior art**:
Viljanen 2023 (factorization machines, 2,431 chemicals × 1,506 ECOTOX species, code on Zenodo) and
Posthuma 2025 (Bayesian matrix factorization, 3,295 × 1,267, ≈ 0.5 % fill, explicit "lock and key"
interaction) already do exactly that, and Viljanen reports it only **matches** well-tuned ML. Those
two are now **mandatory published comparators**, not prior art to differentiate from.

**What is left that is ours, and it is narrow and sharp.** A factorisation model must estimate a
latent vector for each species from that species' own observations. For a species with **zero**
records there is nothing to estimate, so every such method falls back to a mean — the cold-start
failure the collaborative-filtering literature itself names. P2 replaces the free species vector
with a **sum of per-rank embedding tables** (kingdom → phylum → class → order → family → genus →
species) under learned per-rank gates and nested shrinkage, so a species with zero records is still
represented by its **genus, family and order** vectors, and the interaction term
`⟨u(chem), v(species)⟩` remains defined. `u(chem)` comes from the P1 trunk; the ladder and the time
law are shared with P1.

**Falsifiable claim.** On species held out entirely, taxonomy-rank shrinkage beats (i) a
factorisation model at its own cold-start fallback, (ii) GPBoost's species random intercept,
(iii) Web-ICE's surrogate regression, and (iv) a GBM given genus/family one-hots on identical rows.
The claim is specifically about **cold start**, not about the interaction term, and it is scoped to
unseen species within seen classes.

**Ablations that switch the novelty off.** (i) free species vector, no rank sum — the published
factorisation form, which must fall back to a mean on the block; (ii) rank r = 0 — GPBoost's
structure in neural form, isolating the interaction; (iii) genus-level-only `v`, measuring how far
up the ranks the signal survives; (iv) species one-hot, measuring the shrinkage alone. If (iv) is
within the MDE of the full model, there is no claim.

**Block (T8, secondary, defined a priori now).** Unseen species, within seen classes — the Web-ICE
use case. **[M]** 922 species carry ≥ 10 rows in the round-3 universe; 30 % held out = **277 species
/ 116,702 natural rows**; natural MDE at icc 1.0 = 0.4550, **capped at 10 rows/species: 2,770 rows,
MDE 0.0616 (icc 1.0), 0.0351 (icc 0.5)**. Of the 199 held-out genera, 127 also appear in the
remainder, so the honest label is "unseen species", never "unseen genus". Genus-level
(159 units, 0.0813) and family-level (80 units, 0.1146) hold-outs were measured and are **too weak
to carry a label**; they are reported as strata. At icc 1.0, T8 at 0.0616 is **above** the committed
0.05 — so T8 carries a label only under the icc 0.5 reading, or with k = 10 over a wider species
set. **This must be settled before the stamp, not after.**

**Comparators.** **Viljanen 2023 re-run from its Zenodo deposit** (the strongest published method
for this exact question, and the one P2's claim is aimed at — licence check under D7),
`gpboost_published`, Web-ICE-form regression, a GBM with genus/family one-hots on identical rows
(the strongest simple baseline), the trivial per-genus and per-family means, and the matched
baseline-only ensemble. GTGT (Yang 2026, R² 0.83 / RMSE 0.49 on an unverified protocol) cannot be
re-run — no confirmed code and its species channel is genetic — so it is cited as prior art with the
difference stated: taxonomy-rank shrinkage, not sequence embeddings. Species embeddings from genetic
sequence stay deferred by the standing lead decision.

**Cost.** Shares P1's trunk and cache; **+6–10 GPU-h** if run as a second head on the same arm set,
**cap 12 GPU-h** standalone, plus ≈ 10 CPU-h for the Viljanen re-run.

**Kill criteria.** Ablation (iv) (species one-hot) within the MDE of the full model at pool
validation → no claim, report and stop. The factorisation comparator ahead of the candidate on T8
pool validation → report the negative, cancel the look. Viljanen's deposit not licence-cleared or
not reproducible → P2 has no admissible published comparator for its own claim and is **not run**.

**P(label) 0.10**, down from 0.20 before §4.3. The cold-start framing is sharper than the original,
but the novelty is now a *fix to a known failure mode of published methods* rather than a new
structure; **TRIDENT-2 carries a taxonomic-ranking auxiliary loss over 6,793 species**, which is
close to P2's nested-rank shrinkage on 3.6× the species; the T8 power ceiling (0.0616 at icc 1.0,
above the committed 0.05) binds; and Viljanen's "matches well-tuned ML" is one more reading of the
hypothesis that nothing in this field separates. **Recommendation: run P2 only as a second head on
P1's trunk**, never as a standalone allocation. If the lead wants to cut something, cut this.

---

### P3 — **T9 cross-source transfer** (EnviroTox / OpenFoodTox). Rank 3, gated, no GPU.

`sota_campaign.md` rule 1 names "a new source" as an allowed unseen block, and surviving a different
curation pipeline is the strongest generalisation evidence available. EnviroTox claims ~91k curated
aquatic records (Connors et al. 2019, DOI 10.1002/etc.4382, **metadata verified, licence
[UNVERIFIED]**); OpenFoodTox is a second candidate. **Deliverables before anything else: a licence
check recorded in `docs/licenses.md`, then an overlap audit (counts only) against our frame.** No
claim may be promised before the audit. **P(label) 0.15**, cost ≈ 10 CPU-h plus the licence work,
≤ 1 GB.

---

### P4 — Round-v2 closure. Not a label; **first in phase 2** because everything else depends on it.

1. The C2 fix, the fold-leak test, the R3 re-run under `chemtox_arch_v3_select`, the superseding rows
   and the deviation entry (§3.1). ≈ 12 CPU-h.
2. The missing published arms: `gpboost_published`, `rf/xgboost_published_adore`, `readacross`,
   `mmoe`, and R5's TRIDENT per-SMILES errors. **Without `mmoe` or `gpboost_published`, F2's claim
   condition (a) cannot be read on any block, in this round or the next.** ≈ 8–14 GPU-h (MMoE) +
   ≈ 10 CPU-h.
3. One pass of the three descriptive looks, reported as the measured nulls they will be, closing the
   unreported 1,384 rows (W1). Needs the >2 h single-exception.
4. The W2 / W6 / W8 reporting and data-layer fixes.

### Portfolio summary

| | GPU-h cap | CPU-h | P(label) | unseen block | MDE at icc 1.0 / 0.5 |
|---|---|---|---|---|---|
| **P1 ChemTox-LADDER** (incl. the TRIDENT-2 retrain) | **44** | 40–60 | **0.20** | T7, unseen chemistry, 711 units balanced @10 | **0.0444 / 0.0257** |
| **P2 ChemTox-XSL** (second head on P1's trunk) | +12 | +10 | 0.10 | T8, unseen species, 277 species balanced @10 | 0.0616 / 0.0351 |
| P3 T9 cross-source | 0 | ~10 | 0.15 | EnviroTox / OpenFoodTox, size unknown | not estimable before the audit |
| P4 round-v2 closure | 8–14 | ~30 | — (no label available: F1) | the three descriptive blocks | 0.19–0.20 / 0.096–0.103 |

**M4 overall, at least one §15.1 label within ~4 weeks: ≈ 0.25**, revised down from ≈ 0.30 after
§4.3 — the union of P1 and P2, discounted heavily for their shared trunk, shared data and shared
comparator set. The **dominant single outcome (≈ 0.50)** remains the one the v2 plan already named,
and today's literature strengthened it: **the references win.** That would be an honest, cheap and
reportable result — *a monotone, interval-censored, multitask GBM on all of ECOTOX is as good as
anything we can build* — and it is now backed by four independent published ties (Yuan 2026,
Viljanen 2023, Huang 2026, and M4's own embedding negative). Conditional on the lead refusing D1,
P(label) is **0.00** by construction and round 3 is §3 plus measured nulls.

### Round-v2 arms: continue or kill

| Arm | Decision | Why |
|---|---|---|
| R1 monotone GBM, R2 AFT GBM, R3 multitask (fold-clean), `lightgbm_noemb`, trivials, Haber, carry-forward | **continue** — they are the round-3 reference ladder | R1 is the best arm on T6; the control is the best clean arm on T1 |
| `mmoe`, `gpboost_published`, `rf/xgboost_published_adore`, `readacross`, R5 | **continue, highest priority** | mandatory under F2/F3; condition (a) is unreadable without them |
| **`ted`** | **KILL as designed** | Its whole claim is duration *shape*. R1 already wins T6 at 0.9208 against a 0.012 total spread; T6a/T6b are descriptive-only; carry-forward at 1.0585 shows the axis is a per-chemical offset. **And the law itself is now published and measured**: Huang 2026 fits the identical `1 − exp(−t/τ)` form on 52,665 ECOTOX fish rows with a genuine > 168 h extrapolation block, and the TK term alone scores **p = 0.171** (1.196 vs 1.203). 22–30 GPU-h for an effect the literature has already shown to be insignificant. Its Tobit component is **reused inside P1**, where the censoring rate is 68 % rather than 6 % |
| **`timehead`** | **KILL** | Same reason; it existed only to de-risk TED, and Huang 2026 has now done that de-risking for free |
| **the SYNTHESIS-ordered per-pair DEBtox-style LC50(t) baseline for T6a** | **KILL with the track** | It was required only as T6a's published mechanistic comparator. Also, the toolchain has reached end of life: Tjalling Jager retires 2026-12-01, **BYOM and openGUTS are both archived** (BYOM v6.9a, 11 Apr 2025, "no updates, bug fixes or support anymore"), and EFSA 2018 already states DEBtox is *"currently limited to research applications"*. If a GUTS baseline is ever needed, the maintained route is CRAN **`morse` 3.6.1** (2026-11-24, splitting into `morseTKTD`/`morseDR`); the ibacon Python ports (`pyGUTSred`, `pyDEBtox2019`) **declare no licence** and must not be vendored |
| **`rx_chemprop`** | **KILL** | The embedding/representation lever is measured negative on T1 (1.2650 vs 1.2080) and neutral on T6; Yuan 2026 independently finds a 3D model only matches GPBoost |
| `rx_lightgbm`, `rx_catboost`, `rf_emb`, `xgboost_emb` | **complete, then retire** | Already complete; they are the evidence for the negative and must be reported, not extended |
| `ensemble_*` | **continue** at the fixed rule, always beside the matched baseline-only control (X8) | credit rules |
| **T2 unseen taxa** | **lead ruling D4** | Stalled 26 days against a standing order; a comparator still leads |

---

## 7. Needs — decisions from the lead or the user

| # | Decision | Blocks |
|---|---|---|
| **D1** | **May a round-3 block be balanced by design** (≤ k rows per hold-out unit, declared a priori, full-block micro-RMSE reported with equal prominence and required to agree in sign)? And is the governing icc 0.5 or 1.0? | **Everything.** Refused ⇒ no M4 track can be powered and round 3 is closure plus measured nulls (§0) |
| **D2** | Go / no-go and a GPU allocation for **P1 (cap 24 GPU-h)** and **P2 (+12)**; approval of the committed effect size **0.05 log10** *before* any power table is recomputed | P1, P2 |
| **D3** | Re-pin `load_auxiliary_rows` to return `censor_kind`, so R2 and P1 can use 14,559 censored rows — or declare R2 permanently the uncensored-pool AFT | P1's censored arm; R2's validity as a comparator |
| **D4** | **T2:** finish on CPU and take the look, or close the track and rule on its 15,726 reserved rows | T2's reserved blocks; the round-v2 record |
| **D5** | Lead OK to change shared data-layer code `sentinel/data/chemtox_ecotox.py` for the `ion1` bug, writing a **new** `ecotox_aquatic_v2.parquet` so the arch-v2 pins stay intact | W6(i); P1/P2 data |
| **D6** | Authorise the round-v2 closure pass (P4), including the single >2 h exception for the three descriptive looks and MMoE's GPU time | P4, W1 |
| **D7** | Licence rulings and `docs/licenses.md` entries for: the **TRIDENT-1 Zenodo deposit** (10.5281/zenodo.10260621, 2 xlsx, ≈ 36 MB, CC BY 4.0 **[UNVERIFIED]**); **TRIDENT-2's code and weights** (`github.com/StyrbjornKall/TRIDENT_2`, Apache-2.0 — **verified**; HF weights Apache-2.0); the **Viljanen 2023 Zenodo deposit** (record 13284001); the **Huang 2026 Zenodo deposit** (10.5281/zenodo.20470879, CC BY — **verified to resolve**); **EnviroTox**; **EPA Web-ICE v4.0**. All are small; none approaches the 10 GB cap | R5's head-to-head; **P1 cannot run without the TRIDENT-2 retrain and the Huang comparator**; P2 cannot run without Viljanen; P3; upgrading Web-ICE from an adapted surrogate to the published coefficients |
| **D9** | **Read TRIDENT-2's methods and results** (bioRxiv DOI 10.64898/2026.09.23.753795). bioRxiv returned **503 on ~10 attempts** from two independent agents today. Routes: wait and retry; PMC/Europe PMC once deposited; the repo's own README and configs; or the user fetches the PDF. **Two things must be established: (i) its `t-F2F` / ADORE RMSE, (ii) whether it uses a censored likelihood for NOEC/LOEC or only an ordering loss over point predictions.** Then rule on the comparator route: retrain from source on our training side (≈ 10–20 GPU-h) versus any released error file | **P1's entire novelty claim, and the §4.2 statement that the ADORE regression bar is unbeaten.** Nothing in round 3 should be stamped before this is resolved |
| **D8** | `chmod 0444` the 28 pinned arch-v2 code files, and permission to commit the working tree plus a registry snapshot (W4: 26,476 rows exist only on this machine) | governance hygiene |

**One hypothesis I decline to build on, recorded so it is not lost.** It was suggested that
Huang 2026's long-duration residuals (mean −0.624, 75.1 % negative — systematic *under*-prediction
of toxicity) are caused by discarding `>` records. I do not accept the sign: dropped `>` records are
**high-LC50, low-toxicity** compounds, so removing them enriches training in toxic compounds and
should bias predictions toward *lower* LC50 — i.e. *over*-predicting toxicity, the opposite
direction. The two facts may both be real and still not causally linked. It is a hypothesis to test
inside P1's A0-vs-A3 ablation, not a result to cite.

**Not requested:** any new GPU before the §3 fixes land; any download over 1 GB; any edit to a frozen,
0444 or sha-pinned file; any change to `unseen_taxa.py`, `unseen_taxa_guard.py` or the stamped
amendment; any reuse of a spent block.

---

## Appendix — provenance of the [M] numbers

Read-only scripts, `/home/bcheng/miniconda3/envs/sentinel2/bin/python -B -I`, in
`/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/`:
`m4_inv.py`, `m4_inv2.py`, `m4_inv3.py`, `m4_sel.py`, `m4_sel2.py`, `m4_t2.py`, `m4_w2.py`,
`m4_schema.py`, `m4_universe.py`, `m4_power.py`, `m4_power2.py`, `m4_block.py`, `m4_units.py`,
`m4_r2.py`, `m4_r3.py`, `m4_adore_overlap.py`, `m4_adore_overlap2.py`.
`m4_units.py` is the only one that calls project code (`arch_v2.cluster_chemicals`,
`arch_v2.holdout_units`, `arch_v2_power.mde_closed_form`); it imports, never edits, and writes
nothing outside the scratchpad.

Frames read: `results/registry.jsonl` (92,109 rows, last 2026-11-14T23:21);
`processed/ecotox/ecotox_aquatic.parquet` (`beec1f81…`, 471,097 rows);
`processed/chemtox_arch_v2/chemtox_t1t6_split_v2.parquet` (`ab71aace…`, 58,824 rows — label-free
columns only, it carries no target); `processed/chemtox_prospective/prospective.parquet`
(`result_id` only); `docs/preregistration/chemtox_arch_v2_spent_adore_ids_v2.json`;
`docs/preregistration/chemtox_t1_clusters_v2.csv` (3,210 chemicals);
`processed/adore/split_assignments.parquet` (`e878bbc5…`, structures and roles only, on a **spent**
block, so no reservation is touched);
`$RUNS/chemtox/arch_v2/t1t6_counts_v2.json`, `t1t6_mde_v2.json`, `aux_exclusions/*.json`,
`pool/embedding_cache_report.json`.

**Literature.** Three `WebSearch` queries run by me on 2026-12-07 plus a delegated dated sweep that
returned the same day (≈ 144 tool calls: arXiv API, Crossref, CRAN, GitHub, Hugging Face,
`debtox.info`, publisher pages). Items marked **[UNVERIFIED]** in §4 were not read at source —
above all **TRIDENT-2's results**, where bioRxiv returned 503 to two independent agents. One
2.8 MB arXiv PDF was fetched and did not parse; no project data was downloaded, and no personal or
project detail was sent to any external service.

**Label hygiene.** `test_blocks.parquet`, the T2 pins, `protected_labels_v2.parquet` (absent),
`AUTHORISED.json` and every FREEZE record were **not** read. The three sealed arch-v2 `result_id`
sets and the two spent id sets were subtracted **before** any count that touches
`log10_conc_mol_L`, so no statistic here — not even a missingness rate — is derived from a reserved
or spent label. Every MDE comes from `sentinel.models.chemtox.arch_v2_power.mde_closed_form`, which
takes unit-size vectors only, at its pinned defaults (s = 1.2, ρ = 0.9, α = 0.05).

Key counts, for re-derivation: unspent/unsealed usable acute 57,983 uncensored + 11,719 censored;
chronic 225,081 + 6,195; round-3 universe (T2 classes also out) 223,352 + 14,559 over 3,793
chemicals / 1,887 species / 884 genera / 374 families / 9,975 references; chronic endpoint counts
NOEC 115,562, LOEC 91,395, NOEL 10,839, LOEL 6,361, EC10 4,274, MATC 2,845; chronic cells 67,230 of
which 51,344 carry a NOEC-side bound, 39,711 a LOEC-side bound and **25,957 both** (152,517 rows /
1,851 chemicals / 1,383 species); ACR-identifiable pairs 5,514; observed (chemical, species) cells
31,982 of 13,733,856; round-3 unit structure 2,508 ECFP4-Butina clusters → **2,369 hold-out units**,
largest 15,343 rows (6.87 %), median 8, 1,104 with ≥ 10 rows and 776 with ≥ 20; species with ≥ 10
rows 922; disk 142 GB free, 96 % used; GPUs 0–9 all idle at 5 MiB used.
