# SENTINEL-Orbit v1 looks: re-review of the per-seed regeneration, with a binding-rules coverage pass

**Reviewer:** independent reviewer (AI-assisted). This follows `orbit_v1_rereview_20261207.md` (FAIL) and
`orbit_v1_focused_rereview_20261208.md` (PASS WITH FIXES).
**Date:** 2026-12-08, 07:47–08:05 EST.
**Candidate under review:** `docs/preregistration/orbit_freeze_candidate.json`
- sha256 `3a7eab0b305fe2d42c278040c030c021458d05d38abaa25af7a3b80fa0244745`
- scoring code `82dc0acaddc97be8bb39c9051bb84ab9a3c92c676e76df29af5dff906c850e9b`
- code change: `scripts/eval/orbit_test.py` `21840edf…` → `914cbd3a…`
- records: binding row `58c6fc7d5912`; deviation record `orbit_round3_deviations_01.md` (`a249e54a…`)

**Mode:** read-only.
- I edited nothing except this file, wrote no registry row, fitted nothing, and read no test-block label value.
- Every run used `python -B`, `CUDA_VISIBLE_DEVICES=""`, 4 threads and `nice 15`, one at a time.
- Mutations were applied only to a scratch copy of the repository.
- Every file in scope had the same sha256 at the start and at the end of the review.

---

## 0. Verdict: **FAIL as it stands. Do not freeze `3a7eab0b…` until C-1 and C-2 are resolved.**

**The per-seed change itself is correct**, and checks 1–4 and 6 pass:
- **Sealing.** Each network's mixture is an exact split of the ensemble mixture. The deviation is at most 6e-8, at float32 precision, against running each checkpoint alone. No extra inference is run.
- **Scoring.** Per-seed scoring uses exactly the confirmatory paired rows, and its sign convention is correct.
- **End-to-end reproduction.** On the sealed development dry run, the look's code reproduces the registered validation fact: chl-a against MDN_B, 2 of 5 networks better, with each seed's difference within 0.07 MdSA points of row `903323f1393c`.
- **Registration** follows E1.
- **The old FREEZE cannot unlock** from this working tree.
- **No look state exists.**

**The coverage pass (check 5) found binding rules that the look still cannot evaluate from its sealed outputs.** The first, C-1, is the same class of gap as the one just fixed:

| ID | Severity | Rule the look cannot evaluate |
|---|---|---|
| **C-1** | **Blocking** | **The per-seed rule for the stamped event SOTA route.** The stamped route table gives "Events E4a … **SOTA**, as stamped". §15.1(iii) and R-5 ("at every look") therefore require each frozen network's derived-route gain. The look seals event probabilities for the ensemble only (`orbit_test.py:224-235`). The per-network quantiles at 5 levels cannot give P(chl-a > 12 / 20 / ≥ 50 µg/L). |
| **C-2** | **Blocking (decision)** | **The pre-registered secondary test cells are never predicted or sealed.** These are "non-lake test rows; train role × test years" (protocol §2.2 cell table); §7 S "… later × test years", with the seen-lake site mean as reference; and arch-v2 §1.1, which says the headline look scores "its non-lake cell". The look builds in-lake cells only (`orbit_test.py:152`). Once the predictions are sealed, test access closes, so these can never be computed. |
| C-3 | Required decision | §7 T (within-lake skill): the season-only reference is not sealed. §7 B (placebo, part of H3): the shuffled-imagery predictions need protected-row inference, which is impossible after the seal. |
| C-4 | Required | The **water-body bootstrap sensitivity** for H1, H2 and Track U (protocol §1 H1, §5, §11.2) is computed by no code. It *is* computable from the sealed files. |

**Remedies.** Each item takes either code, which means a new candidate and a focused review of the diff, or a dated **pre-look** lead ruling or deviation record.
- C-1 is a change to a stamped route, so it falls under FIC item 2 and needs the lead's ruling to restrict it.
- C-4 can also be met by a script that is hashed and registered before the claim and runs after the look on the sealed predictions.
- If the lead settles C-1 to C-4 by rulings and records alone, **this candidate can be frozen unchanged**.

**Also required, without regenerating the candidate:** the tests in N-2, and the runbook item in N-3.

---

## 1. Checks requested by the coordinator

### 1.1 Sealing (check 1)

**What is sealed.** `predict_cells` (shared by both looks through `_predict_and_seal`) now seals:
- per target and network, the columns `seed|<t>|<s>|q<q>` (5 quantiles) and `seed|<t>|<s>|pred`, at lines 181 and 204-214;
- `seeds.json`, at line 246, which is sealed under `PRED_SUFFIXES` and is in `SHA256SUMS`.

**The split is exact, with no extra inference.**
- `seed_mixtures` (line 260) slices the already computed mixture. `satwq_mixture_embedding` concatenates components network by network and divides the weights by S.
- `mixture_quantiles` renormalises the weights (`satwq.py`, line 111).
- I ran each of the 5 real checkpoints **alone** on 60 development rows. The split of the 5-network mixture matched each network to 5.96e-08 (float32 epsilon) in weight × S, μ and σ.

**The confirmatory statistics are unchanged.**
- `score_sealed` reads only `pred|`, `q|`, `y|` and `event|` columns, never `seed|`.
- The `pred|<t>|SENTINEL` expression was rewritten but is the same, because `blend_with` is null.
- The r3_perseed_check dry-run parquet carries the same 142 non-seed columns as the 11-14 dry run, in the same order, and all are identical except `pred|chla|mdn_official` and `pred|tss|mdn_official`.
  - Those two differ by at most 6.7e-16, which is BLAS summation order (N-7).
  - `mdn_official` is descriptive.
- The workstream's own test `test_confirmatory_statistics_do_not_change_with_seed_columns` passes.

**R-5's blend clause holds.** `seed|<t>|<s>|pred` is the network's own mixture median, blended exactly as the reported model is; this freeze has no blend.

### 1.2 Scoring (check 2)

**The rows are the confirmatory paired rows.** `score_seeds` (line 270) scores stratum `all` for every cell and for every target above the label floor. Its rows are `common & finite(comparator)` (line 294), which is identical to the rows `score_sealed` pairs on (`ok & finite(comp)`, line 403).
- On the real dry run, chl-a against MDN_B: n = 1,374 = `n_confirmatory_rows` = the ensemble comparison's n = the validation row's n.

**Sign convention.**
- `diff = MdSA(seed) − MdSA(comparator)`, and `better = diff < 0` (line 311).
- This is the same convention as `paired_mdsa` and the ensemble rows: negative favours SENTINEL.

**Rule.** `all_seeds_better = (n_better == n_scored) & (n_scored ≥ 3)` (line 323).
- This matches §15.1(iii), protocol §1 H1 and R-5 whenever all frozen networks are scored, which is always true with the current `predict_cells`.
- **R-17 exactness (N-1).** R-17 says "every frozen single network, with the seed count recorded in `FREEZE_orbit.json`". The code counts only the networks it *scored*. A synthetic case with 5 frozen networks and 3 sealed, all better, returns `all_seeds_better = True`, with `n_seeds = 3` and 6 declared `per_seed_not_sealed` skips. This cannot happen with the current sealing, but the code should compare against `seeds.json` `n_seeds`.

**End-to-end, on development rows only.** I ran `score_seeds` on the sealed `r3_perseed_check` predictions (2,688 val × val rows).

| Source | chl-a vs MDN_B, per network (MdSA points) |
|---|---|
| Look's code | −4.587, +1.066, +0.992, −1.403, +0.523 |
| Validation row `903323f1393c` `seed_diffs` | −4.569, +1.089, +0.991, −1.398, +0.456 |

The signs agree and 2 of 5 networks are better in both; the largest gap is 0.067 points. The dry run's summary: chl-a vs MDN_B 2/5 → False; turbidity vs MDN_B 1/5 → False; every other cell 5/5 → True.

### 1.3 Registration (check 3)

- **Rows.** One row per network × claim comparator (`SENTINEL:seed<s>` / `mdsa_diff_vs_<comparator>`, point estimate, no CI). One `SENTINEL:seeds` / `n_seeds_better_vs_<comparator>` row per (cell, target, comparator), with `all_seeds_better` in `extra`.
- **Validation.** Both go through `plan_registration`'s `add()`, so a non-finite value becomes a declared `seed_metric_undefined` skip. Per-seed skips are appended to the single `n_skipped_cells` list. All of this is validated before any CSV or print (main: plan at line 1034, validate at line 1038, CSVs from line 1042).
- **On the dry run:** 72 per-seed rows and 12 summary rows, all finite and without CI. Together with the earlier rows they give 1,712 planned rows, the count in its `SCORED.json`.
- **The dry run registered nothing.** `orbit_dryrun_dev_v5` still holds 4,917 rows.

### 1.4 The old FREEZE (check 4)

**It cannot unlock.**
- `FREEZE_orbit.json` (`1aa51a15…`, 0444, status FROZEN, `candidate_sha256` `cc2d1376…`, code `06e38458…`) is still in the working tree.
- `guard.load_freeze()` and `guard.check_rows(…, allow_test=True)` both **refuse**: "candidate_sha256 does not match".
- The current candidate is `3a7eab0b…`.

**No look state exists.**
- `sentinel_runs/orbit/test_looks/M2_test/` is empty (as R-24 requires), and `M2U_test/` is absent.
- There is no `TEST_LOOK.json` under `test_looks/`.
- The registry holds `orbit_TEST_dev_v5`: 0 rows and `orbit_TEST_dev_v5_trackU`: 0 rows.

**The records are consistent.**
- Binding row `58c6fc7d5912` supersedes `84843641c426` and binds candidate `3a7eab0b…` to code `82dc0aca…` and selection `cd8afa764afb`. Nothing supersedes `58c6fc7d5912` or the selection row.
- The E1 addendum 01 (`5b302de3…`) now names both supersessions, so my earlier R2 is done.
- **The candidate.** Against `cc2d1376…`, only `created` and `scoring_code_sha256` differ; pins, environment, weights and the 58-file list are identical. Of the frozen files, only `orbit_test.py` changed since `cc2d1376…`, and the code re-hashes to `82dc0aca…`.

**A latent hazard (N-3).** Commit `c0606d7` holds the old FREEZE, the `cc2d1376` candidate and the `06e38458` code, which are mutually consistent.
- `results/registry.jsonl` is not tracked by git, and the claim marker lives in the shared runs root.
- So a checkout of `c0606d7` would pass `load_freeze`, find no claim, and could **claim the real look with the old scorer**.
- Only procedure can prevent this. See N-3.

### 1.5 Tests (check 6)

**Real repository, one file at a time.**

| File | Result |
|---|---|
| `tests/test_orbit_perseed.py` | 5 passed |
| `tests/test_orbit_testlook.py` | 33 passed |
| `tests/test_orbit_look_closure.py` | 4 passed |
| `tests/test_orbit.py` | 27 passed, 1 failed: `test_freeze_file_absent_in_repo`, the development invariant D-2 discloses, which fails whenever a FREEZE file exists |

There were no side effects: the look trees were identical before and after, and no registry row was added.

**Mutations** (in a scratch copy, run against `tests/test_orbit_perseed.py`):

| Mutation | Caught? |
|---|---|
| M1: sign flip, `better = diff > 0` | **Yes** (1 test fails) |
| M5: per-seed rows not registered | **Yes** |
| M2: drop the "≥ 3 networks" condition | No |
| M3: score each network on rows other than the confirmatory paired rows | No |
| **M4: seal the *ensemble* median as every network's prediction** | **No** |
| **M6: `main` never calls `score_seeds`** | **No** |

The current code is correct, as §1.1 and §1.2 show. The tests, however, would miss four of the six ways to break the rule (N-2).

---

## 2. Binding-rules coverage (check 5)

**Sources.** I read all of these:
- the protocol v0.4 with its change log;
- RESEARCH_PLAN §15.1 and the §15.5 amendments;
- the arch-v2 amendment and its lead rulings R-1 to R-25;
- rulings 03 (R-01 to R-06);
- part 1 (A1–A9) and part 2 (E1–E9) of the round-3 rulings, and the E1 correction with its addendum;
- the round-3 amendment, the stamped route table, O1–O9, O10–O13 and O14–O15.

**Columns.**
- **Code** means the frozen look computes and registers the item.
- **Sealed** means the item is computable after the look from the sealed files or registered rows alone.
- ✗ in both columns means the item can never be evaluated once access closes.

| # | Rule (source) | Applies to | Code | Sealed | Note |
|---|---|---|---|---|---|
| 1 | H1 chl-a: MdSA < each of MDN_B, GBM imagery + context, location kNN; paired **role-block** 95% CI excluding 0; intersection–union (§1, §5) | M2/test headline | ✓ | ✓ | `mdsa_diff_vs_*` with CI |
| 2 | H1 **water-body** bootstrap, "a reported sensitivity" (§1, §5) | headline, Test-B, pooled | ✗ | ✓ | **C-4.** The MdSA path uses role blocks only (line 403). Validation did report it (`waterbody_ci` in `903323f1393c`). |
| 3 | Per-seed, each frozen network individually, point estimate (§1 H1, §7a, §15.1(iii), R-5, R-17) | H1, H2, Track U | ✓ | ✓ | Fixed by this change; N-1 is an edge case |
| 4 | H2 TSS, turbidity, Secchi: same test, Holm across the 3 targets (§1) | M2/test | ✓ tests; Holm ✗ | ✓ | Holm follows from the registered p-values (N-6) |
| 5 | H3 T, within-lake temporal skill with season-only references (§7) | scored cells | ✗ | partly | **C-3.** SatWQ and comparator anomalies are computable; the season-only reference (`gbm_season_location` / global median) is not sealed. |
| 6 | H3 B, bloom classes at 10 and 50 µg/L **with a placebo** (§1 H3, §7) | test cells | events ✓; placebo ✗ | ✗ | **C-3.** The §12 event track covers detection (E4a > 20, t12, t50; 10 µg/L is not a code). The placebo needs shuffled-imagery inference on protected rows, which is impossible after the seal. |
| 7 | H3 S, seen lakes × **test** years (train role × test years), seen-lake site mean and kNN as references (§2.2 cell table, §7 S) | M2/test | ✗ | ✗ | **C-2.** Not a look cell; the rows are never predicted. |
| 8 | Non-lake test cell, descriptive (§2.2 cell table; arch-v2 §1.1 "as the headline look does for its non-lake cell") | M2/test | ✗ | ✗ | **C-2.** The look predicts in-lake cells only (line 152). |
| 9 | Interval coverage and width, role-block CI, SatWQ and MDN_B (§5) | all cells and strata | ✓ | ✓ | |
| 10 | Split-conformal coverage and width (§5b) | all | ✓ | ✓ | |
| 11 | Secondary metrics: SSPB, slope, RMSLE ✓; log-MAE and log R² CSV-only; n_waterbodies not computed; dropped-row counts CSV-only (§5) | all | partly | ✓ | N-4 |
| 12 | Sensitivity: rows more than 10 km from any train-role point (§2.2) | all | ✓ | ✓ | `isolated_gt10km` |
| 13 | Test-B and pooled reported with the same models, comparators, metrics, strata and CIs; H1 decided on the headline (§9a) | M2/test | ✓ | ✓ | Per-seed is also scored there |
| 14 | Track E strata, MdSA and SSPB with H1 comparators (§11.1) | headline and U-test | ✓ | ✓ | |
| 15 | Track E detection at 20 and 50 µg/L, AUROC, AUPRC, recall at the frozen cut; Clopper–Pearson when counts are under 30 (§11.1) | same | ✓; CP ✗ | ✓ | CP follows from `n_pos` and recall (N-6). Note "≥ 20" (Track E) vs E4a "> 20". |
| 16 | Track U: same H1 comparison against refitted comparators, ≥ 3 seeds, single look (§11.2; route **SOTA**) | M2U/test | ✓ | ✓ | Per-seed ✓; water-body sensitivity as #2 |
| 17 | Small-lake family: 4 targets × 3 comparators, Holm per cell; complement reported (§11.4) | M2/test | ✓ | ✓ | `holm_p_smalllake`; descriptive |
| 18 | E-H1: recalibrated derived-route BSS vs climatology > 0, CI excluding 0 (§12.4) | headline | ✓ | ✓ | |
| 19 | E-H2: ΔBrier and ΔAUPRC, derived − comparators 1–4, CI excluding 0 (§12.4) | headline (+ secondary cells) | ✓ | ✓ | |
| 20 | **E-H2 as an event SOTA label → §15.1(iii) per seed** (§12.4, stamped route table, R-5) | headline events | ✗ | ✗ | **C-1** |
| 21 | Event CIs: water-body primary, **role-block sensitivity** (§12.4) | events | partly | ✓ | Role-block is computed only for derived, direct and climatology, not for comparators 1–4 (line 483) (N-5) |
| 22 | Derived vs direct, Holm across E4a tiers (§12.4) | events | ✗ | ✓ | From the registered p-values (N-6) |
| 23 | Event power rule, descriptive below 30 positives or 10 clusters (§12.4) | events | ✓ | ✓ | `power_flag` in `extra` |
| 24 | §15.1(i): strongest published method and strongest simple baseline | H1/H2/U | ✓ | ✓ | MDN_B, GBM |
| 25 | §15.1(iv), §9, §9b: a single look after the freeze; R-07/R-08/B-02; E1 + addendum; E2 | all | ✓ | n/a | Earlier reviews |
| 26 | R-2: nothing written, logged, sealed or scored from a test-role row dated ≤ 2023 | both | ✓ | n/a | Cells are 2024+ (line 152; `track_u.test_mask`: `tblock == "test"`) |
| 27 | R-4: a post-seal edit to v1 inference needs a reproduction check | after the look | n/a | n/a | Process |
| 28 | R-22: no use of M2/test outputs in v2 decisions | after the claim | n/a | n/a | Process |
| 29 | R-24: look folders empty or absent before the claim | both | ✓ | n/a | §1.4 |
| 30 | E3: round-3 amendment stamped before the claim; v1 keeps its stamped families | M2/test | ✓ | n/a | Stamp row `50b4ded1e96d`. The expanded set is reported at M2S/test (amendment §3.3 item 3), not here. |
| 31 | A5 / FIC 3: matched baseline-only ensemble, "whenever an ensemble is credited" | labelled tracks | ✗ | ✓ | E3 governs v1's claim families; the MDN_B + GBM average follows from the sealed `pred|` columns, if reported |
| 32 | §15.5 amendment item 2: configurations tried and selection effects stated beside any claim | all | n/a | ✓ | `selection.configs_tried` 97 |
| 33 | §11.6: the SSL asymmetry is stated in the claim | all | n/a | n/a | Wording |
| 34 | O10–O13 (wqp_v2, K4 turbidity class, USGS RSR, A-d) and O14–O15 (AquaCorr `rrs_*` as ρ; \|ρ\| > 2 missing) | Atlas / round-3 | n/a | n/a | They do not bind the v1 looks. v1 reads Sen2Cor chips, not `rrs_*`. |
| 35 | R-10, R-13a, R-17's v2 clauses, R-18, R-18b (Test-S families) | M2S/test | n/a | n/a | Not these looks |

Rows 20, 7 and 8 are lost for good once the predictions are sealed, and rows 5 and 6 in part. Rows 2, 11, 15, 21 and 22 are computable afterwards from sealed or registered outputs, but no frozen code computes them.

---

## 3. Findings

### C-1 — Blocking. The stamped event SOTA route cannot be checked against §15.1(iii)

**The stamped texts.**
- The route table (stamped with the round-3 amendment) lists "Events E4a (headline, stamped §12; …) | E4a tiers | v1 / v2 | **SOTA**, as stamped".
- Protocol §12.4 gives E-H2 "for an event 'SOTA' label".
- §15.1(iii) applies to every "State of the art" label.
- R-5 applies the v1 per-seed rule "at every look" to "the reported model".

**What the look seals.**
- Event scores come from the **ensemble** mixture only: `mix = (w[:, jt["chla"]], …)` at line 224, then `event_scores` and `calibrate_all` at lines 228-235.
- No network's own derived P is sealed.
- The per-network `seed|chla|<s>|q*` columns hold 5 quantiles, which cannot give exceedance probabilities at 12, 20 or 50 µg/L.

**Consequence.** The look cannot evaluate whether each frozen network's gain holds for E-H2. An event SOTA label from M2/test would then be either impossible, or issued without (iii).

**Fix. Either of these, before the FREEZE:**
- **(a) Code.** For each network and each E4a code, seal the derived-route P, raw and with the frozen derived calibrator. The per-network mixtures are already at hand from `seed_mixtures`. Then score the per-network point estimates of ΔBrier and ΔAUPRC against comparators 1–4, with the same "all frozen networks" rule and E1 registration, plus tests. This means a new candidate and a focused review.
- **(b) Ruling.** A dated pre-look lead ruling that no event SOTA label is issued from M2/test or M2U/test, and that E-H2 is reported descriptively, with this reason. Because FIC item 2 says a route never changes after validation numbers exist, the ruling must address it explicitly.

### C-2 — Blocking decision. Pre-registered secondary test cells that the look never predicts

**The stamped texts.**
- The protocol §2.2 cell table lists "**Secondary (test)** | non-lake test rows; train role × test years".
- §7 S evaluates seen lakes "… later × test years", with the seen-lake site mean and kNN as references.
- The stamped arch-v2 amendment §1.1 says the M2S/test non-lake cell is scored "descriptive only, **as the headline look does for its non-lake cell**".

**What the look does.**
- `_predict_and_seal` builds `base = (df.role == "test") & df.in_lake & ~df.buffer_excluded` (line 152), giving the headline, Test-B and pooled only.
- No change-log entry or ruling drops these cells.
- §9b's look list ("headline + Test-B + pooled + track E strata + event track") omits them, so the stamped texts conflict.
- After the seal, these protected rows can never be predicted again.

**Fix.** The lead decides before the claim:
- **(a)** add the cells, and for S the seen-lake site-mean predictions, with a new candidate and a focused review; or
- **(b)** a dated deviation record that descopes them before the look, with the reason, which the look's report repeats.

### C-3 — Required decision. H3's within-lake skill and placebo

- **§7 T.** The season-only reference (`gbm_season_location` or the global median) is not sealed. The SatWQ and comparator anomaly correlations are computable afterwards; the reference is not.
- **§7 B placebo.** Shuffled-imagery predictions need protected-row inference inside the claim.
- **Fix.** The same two options as C-2: seal the reference and placebo predictions inside the claim; or descope before the look, by record.

### C-4 — Required. The water-body bootstrap sensitivity

- **The requirement.** Protocol §1 H1 and §5 ("the water-body bootstrap is a reported sensitivity"; "Paired comparisons … water bodies are a sensitivity"); Track U by §11.2.
- **The gap.** No frozen code computes it. Validation reported it (`903323f1393c.extra.waterbody_ci`).
- **What is available.** The sealed parquets carry `waterbody`, `block`, `y|*` and `pred|*`, so it is fully computable after the look.
- **Fix.** Either:
  - add it to the scorer, with code; or
  - write `scripts/eval/orbit_wb_sensitivity.py` now, hash it, and register its sha before the claim. After the seal it reads only the sealed files and registers the results. It can also carry N-4, N-5 and N-6.

### N-1 — Low. R-17 exactness

- `seed_summary` counts the networks *scored*, not the networks *frozen*.
- Demonstrated: 5 frozen networks, 3 sealed and all better, gives `all_seeds_better = True`.
- It cannot happen with the current sealing, which always writes all 5 on shared rows.
- **Fix at any regeneration:** require `n_scored == seeds.json n_seeds`, and register that count.

### N-2 — Medium (tests). Four of six rule-breaking mutations survive

- The surviving mutations are M2, M3, M4 and M6 (§1.5).
- **Tests to add** (`tests/` is outside the frozen set, so no regeneration is needed):
  - `predict_cells` with a stubbed 3-network `satwq_mixture_embedding`: each `seed|` column must equal its own network's quantile and median (catches M4);
  - a `main`-level dry run on a stubbed sealed directory, asserting that `score_seeds` output reaches `plan_registration` (catches M6);
  - 2 networks scored, both better, must give False (catches M2);
  - a claim comparator that is NaN on some rows: per-seed n must equal the confirmatory paired n (catches M3);
  - 5 frozen and 3 sealed must give False (N-1).

### N-3 — Medium (operational). A stale checkout could claim the look

- **The hazard.** Commit `c0606d7` is a self-consistent frozen state. The registry is untracked and the marker sits in the shared runs root. A checkout or worktree of `c0606d7` could claim the real look with the old, seed-blind scorer.
- **Fix (runbook).**
  - Run the look only from the commit that holds the new FREEZE. Immediately before the claim, verify `git rev-parse HEAD` and `sha256sum FREEZE_orbit.json`.
  - The lead's go names both values and records `1aa51a15…` as revoked.

### N-4 to N-7 — Low / Info

- **N-4.** log-MAE and log R² are written to the CSV but not registered. n_waterbodies is not computed. Dropped-row counts are CSV-only. All three are computable afterwards.
- **N-5.** The event role-block sensitivity is computed only for derived, direct and climatology. For comparators 1–4 it is computable afterwards from the sealed `event|` columns.
- **N-6.** Several items follow deterministically from registered numbers:
  - Holm across H2 targets and across E4a tiers, from the registered p-values;
  - Clopper–Pearson for detection counts under 30, from `n_pos` and recall;
  - the ECE reliability table, from the sealed event columns.
- **N-7.** `mdn_official` predictions differ between runs at ≤ 7e-16, from BLAS thread order. It has no effect, because the comparator is descriptive.

---

## 4. Path to a FREEZE

1. **The lead rules on C-1 to C-4.**
   - If every item is settled by rulings and records, **`3a7eab0b…` is frozen unchanged**:
     - C-1 (b), C-2 (b), C-3 by descoping;
     - C-4 by the pre-registered post-look script.
   - If any item is settled by code, regenerate once and send the diff for a focused review.
2. **Add the N-2 tests**, including the N-1 case. They change no frozen file.
3. **Follow the earlier R3 runbook, plus N-3.**
4. **Pre-claim listing (R-24).**
   - `test_looks/M2_test` is empty, `M2U_test` is absent, and the registry holds 0 rows of both look experiments.
   - All of these held at 08:04.

---

## 5. Evidence

All paths are under `/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/ps/`.

| File | Contents |
|---|---|
| `snap_start.txt` | sha256 of every file in scope at the start |
| `my_diff.patch` | equals the workstream's patch, line for line |
| `probe_perseed.py`, `probe_perseed_out.json` | look-code per-seed diffs vs `903323f1393c`; exact split; sealed-column equality; E1 rows; the R-17 case |
| `mutate.py`, `mutation_results.txt` | M1–M6 against `tests/test_orbit_perseed.py` |
| `real_*.log` | the targeted test runs in the real repository |
