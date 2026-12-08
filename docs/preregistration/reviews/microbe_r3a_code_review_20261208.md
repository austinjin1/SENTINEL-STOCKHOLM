# Independent review: M3 R3-A (SeqShare-X) code before its development gate DG-A

**Date:** 2026-12-08, about 00:55–01:45 EST.
**Reviewer:** an independent Claude agent commissioned by the lead (round-3 ruling M6; part-3 ruling P3-1).
**Mode:** read-only.
- No file was edited except this one. No registry row was written.
- Neither `scripts/train/microbe_r3_gates.py` nor `scripts/train/microbe_r3_dga.py` was run.
- Probes ran from my scratch directory, either on SYNTHETIC designs (`tests/microbe_synth.py`) or label-free on real
  NEON development windows. No target value was read.

**Code under review.** Code-pin row `742af654ad9f`: experiment `microbe_round3/code_pin_r3a`, `pre_review` = true,
31 files. All 31 were re-hashed at 00:57 and again at 01:29 EST, and all match.
- The six `tests/test_microbe_r3_*.py` files and `tests/microbe_synth.py` are **not** in the pin (F10).
- The governing texts hash to their lead stamps:
  - amendment and route: `4df0147dcb8a`;
  - deviations 03 and its rulings: `ab77d61a2861`;
  - budget ruling: `ca148356aa77`;
  - EA rulings: `78f32c5520b5`.

**State at 01:29 EST.**
- No `microbe_round3/r3a_dga` row, no `microbe_round3_gates` row and no DG-A output exist.
- The label-free prep has run once under this pin (`sentinel_runs/microbe/r3a/prep/`). Its three outputs match
  `prep_record.json`.
- The NEON pre-fit `P:timeout` holds M\* states for 4 of the 19 domains at 01:34 EST (D01–D04), so DG-A (b) cannot
  start yet. The driver refuses that correctly.

## Verdict: **FAIL**

**DG-A must not run on code pin `742af654ad9f`.** Four defects can make the kill gate wrong, or stop R3-A for reasons
other than its merit. Each fix needs a test that fails on the current code, and a focused re-review before DG-A
starts.

1. **F1 (blocker): DG-A's predictions are silently corrupted by the shared feature caches.**
   - `features._all_genus_counts` and `baselines.v4_tokens` key their caches on `id()` plus length.
   - DG-A alternates two live designs, `red` and `nn_design`, that have the same token count but different content.
   - A freed table's address is reused, so a design is scored with the other design's counts.
   - **Reproduced** with the real `dga.run_unit`, uninstrumented, on 18 synthetic units run back to back: 18 of 54
     (unit, seed) outputs, in 16 of the 18 units, differ from a cold-cache recomputation from the same fitted
     states, by 0.13–0.64 log10 units.
     - V4-XGB-nn is wrong in 11 of them.
     - The anchor, and therefore R3-A, is wrong in 7.
2. **F2 (high): DG-A is under-sized several-fold.**
   - Measured at full size, the residual MLP costs 3.6 s wall and 4.6 CPU-s per epoch. Each fit runs at least 21
     epochs.
   - Log E54 assumed about 30 CPU-s per fit. The 1,368 fits are at least 2.7× that estimate, and possibly 25×.
   - DG-A may cross the 35 job-hour kill. With slow early stopping, a single unit may not fit in a 2-hour job.
3. **F3 (high): the driver's review check accepts reviews that did not pass.**
   - It accepts a FAIL line that also contains "passes", "bypass" or "compass", and it accepts "NOT PASS" and
     "PASS WITH FIXES".
   - It is not bound to the code it reviewed: a new code-pin row for changed code still runs with an old review.
4. **F4 (high): failed or killed jobs are never charged to the R3-A budget line.**

The design itself is faithful to amendment §3 and deviations 03, with the declared and minor exceptions listed below.
The nested cross-fit, the statistics, the two-line ledger, the clustering and the PCA inputs were verified directly.
Twelve further findings (F5–F16) and three notes (N1–N3) follow; F5–F9 should land in the same change.

---

## 1. Design fidelity (amendment §3; deviations 03 §2)

| Component | Stamped | Code | Holds? |
|---|---|---|---|
| φ | 5-mer profile of the 150-bp window, L1-normalised, PCA to 64. Fitted once on NEON-dev + EMP-freshwater windows (2,969 samples); no England window | `embed.py:34-76`; `microbe_r3_prep.py:96-102` | **Yes.** 72,582 NEON-dev ∪ 67,133 EMP = 129,981 distinct windows (matches the record). Kept EMP ids hash to `included_ids_sha256` (2,969). EMP windows are 150 bp and aligned with NEON's: 63 % of EMP read mass falls in NEON windows, and both start TACG/TACA. The PCA is unweighted over distinct windows; the amendment is silent on weighting, and the docstring declares it. |
| Clusters | Greedy, abundance-ordered, ungapped Hamming ≤ 4 over 150 bp, NEON-dev windows, once | `hamming.py:60-116`; `microbe_r3_prep.py:97-99` | **Yes.** The radius search equals brute force on 400 random windows (400/400). The greedy rule holds on 3,000/3,000 sampled windows. The prep's clusters reproduce exactly. The 72,582 → 66,681 clusters (62,721 singletons) are a property of the data: 83 % of windows have no other window within 4 mismatches. |
| NN reassignment | OOV window → nearest NEON-dev window by ungapped Hamming; ties to the more abundant; tables then applied | `hamming.py:128-150`; `nn_tables.py:22-84` | **Yes.** Done at the tables' 230-bp unit, as `nn_tables.py` declares. In DG-A the reference set is the reduced training windows. |
| g_θ | Linear(64,32)–ReLU–Linear(32,T); AdamW 1e-3/1e-3; batch 64; ≤ 200 epochs; patience 20 on 15 % of training domains (≥ 2; seed 0) | `residual.py:39-47, 104-125, 157-208` | **Yes.** The validation loss is computed without VD; this is declared at `residual.py:14`. T = 8 in DG-A (N3). |
| Targets | Nested out-of-fold anchor residuals, standardised per target on the training fold; masked MSE | `dga.py:74-87, 105-107`; `residual.py:164-185` | **Yes**, as deviations 03 §2.1–2.3: inner `ridge_v4clr` + `xgb_v4clr` seed 0, `GroupKFold` by domain, k = 5. |
| VD | Per epoch, per training sample, the windows of a random 30 % of clusters removed; π renormalised; draw seed = training seed | `residual.py:128-143, 187-195` | **Yes, with one undeclared reading (F12):** each cluster is dropped independently with p = 0.30, rather than an exact 30 % of clusters. |
| Bound s | {0, 0.25, 0.5, 1}; 5-fold inner CV grouped by domain; mean pooled Spearman under the VD draw of the same seed; ties to the smaller s | `residual.py:224-254` | **Yes.** The anchor term is the inner cross-fit prediction (deviations 03 §2.6). The residual targets inside this CV are not re-nested (N2). |
| Outer anchor | (a) refitted on the reduced vocabulary, ridge + XGB seeds 0–2; (b) the pinned pre-fit M\* states on `timeout` | `dga.py:108, 124`; `microbe_r3_dga.py:99-116, 204` | **Yes.** The pre-fit M\* training-id hashes equal DG-A's training ids for all 12 states that existed at 01:00 EST (D01–D03). M\* is the unweighted mean, as in `archv2.ensemble`. |
| G-A1 / G-A2 | Median per-sample OOV read share at 150 bp ≥ 0.25; ≥ 0.30 of pooled OOV mass more than 3 mismatches from every NEON-dev window | `gates.py:23-59` | **Yes** (definitions). For the driver's obligations, see F7. |

**The PCA-64 question (asked in the brief).**
- **It is label-free.** `fit_pca` reads window strings only. The EMP sample set is fixed by the exclusion record, which
  uses coordinates and dates, never chemistry.
- **It is allowed by the amendment.** §3.2 fixes exactly this fit: "fitted once on the union of the NEON-development
  and EMP-freshwater windows".
- **The DG-A consequence (N1).** "Once" means the held-out domain's windows are inside the PCA and the clusters in
  every DG-A unit. DG-A is therefore transductive on the held-out domain's *sequences*, though not on its labels. On
  England, by contrast, no England window enters.
- **Measured size of the effect.** Windows that occur only in one domain, and in no other domain or EMP, are 0.09–2.7 %
  of the PCA set and carry 0.08–3.4 % of that domain's reads (D12 lowest, D04 highest). The effect is small.
- **Required:** disclose it in the DG-A report. No code change.

## 2. Leakage

- **The nested cross-fit holds** (deviations 03 §2.2). No held-out row enters any fit routed through `fit_fn`:
  - the inner fits (`dga.py:83-86`);
  - the outer anchor (`dga.py:108`).

  The spy test `test_the_outer_domain_never_enters_an_inner_fit` fails on a leaking call, for both mutations (§7).
- **The residual MLP and the s selection are trained on outer training rows only** (`dga.py:125-127`;
  `residual.py:164-177, 236-238`). This is correct by reading, but **no test protects it**: both leak mutations
  survive (F6).
- **Vocabulary.**
  - `GenusCLR.fit` selects units on the training ids only (`features.py:67-75`).
  - The reduction drops training tokens only (`dga.py:43-53`; tested).
  - The bags drop the same clusters for training samples only (`dga.py:110-114`; untested, F6).
  - The NN targets are the reduced training windows (`nn_tables.py:66-78`; untested, F6).
- **F1 voids these guarantees at random.** A stale count matrix belongs to another live or just-freed design. In
  part (a) that is the other design of the same unit, or the previous unit's. In part (b) it could be the previous
  unit's `nn_design`, whose reassignment targets included the current held-out domain's windows. Leakage-freedom of
  DG-A is therefore not established until F1 is fixed.
- **No England row enters any fit.** DG-A reads `load_design()` development rows only (1,215, equal to
  `microbe_split.json`). The PCA has no England window. The gates script reads England windows only, and fits
  nothing.
- **The training and test sets equal the stamped `lodo` scheme** for all 19 folds.

## 3. DG-A statistics

- **The code matches deviations 03 §3** (`dga.py:135-179`).
  - (a): per (draw, seed), the mean over the 8 primary targets (`TARGET_NAMES`) of the Spearman pooled over the 19
    held-out domains. R3-A minus V4-XGB-nn, averaged over the 9 pairs; pass at ≥ 0.02; every pair is reported.
  - (b): the mean over seeds of [pooled R² of anchor + residual minus the anchor's]; pass at ≥ −0.01.
  - `--score` refuses until every unit exists, and re-hashes every prediction file (`microbe_r3_dga.py:157-172`).
- **Removal.** A random 30 % of clusters is removed per draw (`dga.py:37-40`; `rng(draw)`, exactly
  `round(0.3·n)`), with the same set for every domain. The anchor and V4-XGB-nn are refitted on the reduced
  vocabulary (`dga.py:104-108, 118, 130`).
- **Seed pairing.** R3-A seed s uses outer XGB seed s in its anchor and in V4-XGB-nn (`dga.py:124, 130`), as
  deviations 03 §2.4 states.
- **Weaknesses:**
  - nothing in the tests protects the aggregation or either threshold (F5);
  - the two arms may average over different target sets when a target is dropped (F13);
  - gate (a) carries the anchor's ensembling gain (F8).

## 4. Budget ledger

- **Unit.** (user + sys of the process and its children) / 6 / 3600 (`budget.py:38-45`), recorded per job with
  threads and wall time.
- **Two lines, and the kill on the R3-A line only.**
  - `require_headroom` refuses at ≥ 35 job-hours or ≥ 2 GPU-h (`budget.py:80-85`).
  - The comparator line only reports, at more than twice 0.3 + 20.8·c (`budget.py:93-98`).
  - Five kill mutations are caught (§7).
- **Defects:**
  - failed and killed jobs are never charged (F4);
  - the `"line"` field is wrong (F14);
  - the DG-A sizing behind the kill is understated (F2).

## 5. Refusals

- **DG-A.** It refuses without:
  - the round-3 stamp (`microbe_r3_dga.py:137`);
  - the deviations-03 stamp at its current hash (`:138`, `:79-86`);
  - a review file (`:139`, `:68-76`);
  - headroom (`:140`, and `:201` before each unit);
  - the latest code pin matching the current files and data (`:141-143`).

  No flag skips any of these. However, `--max-hours` is unbounded (F11), and the review check is weak and unbound
  (F3).
- **Prep.** It refuses without the stamp, headroom and a matching pin, and it writes once (`microbe_r3_prep.py:83-90`).
- **Gates.** It checks the stamp and headroom only. There is no code-pin check, and print-only runs are unlimited (F7).
- **Tests.** The round-3 stamp guard has its own tests (`tests/test_microbe_r3_guard.py`, 12 cases). No test covers
  any other driver refusal.

## 6. Determinism

- **Seeds are set everywhere:**
  - removal `rng(draw)`;
  - `inner_validation` seed 0;
  - `torch.manual_seed(seed)` per net;
  - the VD `rng(seed)`, and `rng(vd_seed)` for the s criterion;
  - the XGB `random_state`.

  `GroupKFold`, ridge, the greedy order and the PCA (sorted input, sign rule) are deterministic.
- **Measured.** `fit_g` is bitwise reproducible at full size (1,215 bags × 72,582 windows; 5 epochs with VD; same seed,
  twice), and so is `residual`. The prep's clusters reproduce exactly.
- **Reproducible, not invariant.**
  - Thread counts are fixed: `N_JOBS = 4`, and torch at 4 threads.
  - Row order is fixed by the content-pinned data.
  - The results would change with either, which is acceptable while both are pinned.
- **F1 breaks determinism.** A unit's output depends on which units ran earlier in the same process. A resumed DG-A
  can therefore differ from a single-process one.
- **Prep: written once, with checksums.** However, its outputs are 0664, and neither the record's hash nor its code
  pin is carried into DG-A (F9).

## 7. Tests: mutation results

Each mutation was applied in memory by a scratch pytest plugin, which exec'd a text-substituted module source into the
loaded module. No repository file was written. One pytest run at a time, under `nice 15` with 4 threads. The
unmutated R3 tests give 29 passed.

| Rule | Mutation | Caught? |
|---|---|---|
| Held-out domain in the inner cross-fit | `inner_oof(red, train ∪ test)` | caught |
| Held-out domain in the outer anchor | `anchor_fit(red, train ∪ test)` | caught |
| Held-out labels as g_θ targets | `fit_g` on train ∪ test, with test residuals | **no** |
| Held-out labels in the s selection | `select_s` on train ∪ test | **no** |
| Training bags keep the removed clusters | removal block skipped | **no** |
| Removal touches test tokens | drop on all samples | caught |
| V4-XGB-nn against the unreduced vocabulary | `reassign_tokens(design, …)` | **no** |
| Seed pairing, nn and anchor | seed 0 for every s | **no** (both) |
| Removal rate | 0.30 → 0.10 | caught |
| (a) pooled → per-domain mean; seed 0 only; median of pairs; max of pairs | 4 mutations | **no** (all) |
| (a) threshold 0.02 → 0.0 or 0.20 | 2 mutations | **no** (both) |
| (b) threshold −0.01 → −0.5 or 0.0; R² → Spearman | 3 mutations | **no** (all) |
| Budget: cap 36; `>=` → `>`; /6 → /4; comparators on the R3-A line; GPU cap 3 | 5 mutations | caught (all) |
| Budget: child CPU dropped | 1 mutation | no (low: DG-A spawns no children) |
| VD rate 0.30 → 0 | — | **no** |
| s grid without 0; ties to the larger s | 2 mutations | caught (both) |
| Inner folds 5 → 3; no standardisation; s criterion without VD; early-stopping fraction 0.50 | 4 mutations | **no** (all) |
| G-A1 / G-A2 thresholds → 0; G-A2 "more than 3" → "more than 2" | 3 mutations | **no** (all) |
| Cluster radius default 4 → 3 | — | uninformative: every caller passes 4 explicitly; checked on the real prep output instead |

**Rules that no test protects:**
- the MLP, s-selection, bag and NN-vocabulary leak paths;
- seed pairing;
- the DG-A aggregation and both thresholds;
- the VD rate;
- the inner-CV fold count;
- target standardisation;
- the VD-based s criterion;
- the early-stopping fraction;
- both gate thresholds and the G-A2 boundary;
- every driver refusal;
- F1 (cache safety).

**The four rules the brief names:**

| Rule | Protected? |
|---|---|
| Leak | Partly protected |
| Aggregation | **Not protected** |
| Threshold | **Not protected** |
| Budget kill | Protected |

---

## Findings

### F1 — BLOCKER — id()-keyed feature caches corrupt DG-A predictions

**Where.**
- The caches: `sentinel/models/microbe/features.py:35-44` and `sentinel/models/microbe/baselines.py:73-80`.
- Where DG-A triggers them: `sentinel/models/microbe_r3/dga.py:118-131`, with `nn_tables.py:80-82`.

**Mechanism.**
- `_GC_CACHE` is keyed on `(id(tokens), len(tokens), rank)`, where `tokens` is the V4 frame held by `_V4_CACHE`.
- In the seed loop, `anchor_predict(outer, red, …)` and `predict_state(outer["xgb"][s], nn_design, …)` alternate.
- `nn_design.tokens` has exactly `len(red.tokens)` rows, because `rest` is empty when train ∪ test is the whole
  design.
- Each switch runs `_V4_CACHE.clear()`, which frees the previous V4 frame. The new frame is often allocated at the
  same address, with the same length, so `_GC_CACHE` returns the previous design's count matrix.

**Evidence.**
- Synthetic set-up: `make_design(seed=21, n_domains=6, sites_per_domain=2, per_site=8, n_units=50)`, targets
  `log_sc` and `log_tn`, `RS.MAX_EPOCHS = 3`.
- I ran `dga.run_unit` for 6 domains × draws 0–2 back to back. Afterwards I recomputed `anchor_predict` and the
  V4-XGB-nn prediction from the same fitted states, after clearing both caches.
- 18 of 54 outputs differ, by 0.13–0.64. 16 of the 18 units are affected (D03 draw 2 and D04 draw 0 were clean):
  - V4-XGB-nn is wrong in 11;
  - the anchor, and R3-A with it, is wrong in 7.
- An instrumented run separately counted 5 stale `_GC_CACHE` hits.
- In part (b) mode, two back-to-back passes over the 6 units showed no corruption of the anchor or the inner fits.
  The mechanism is present there too: part (b) builds and alternates with an `nn_design` it never uses. "Not
  observed" is not "safe".
- Consequence: both arms of gate (a) are silently wrong at random, in either direction, and the output depends on
  process history.

**Fix.**
- In `dga.py`, clear `baselines._V4_CACHE` and `features._GC_CACHE` whenever the design passed to `fit_fn` or
  `predict_state` changes. Hold a strong reference to the current design, so its id cannot be recycled while it is
  tracked. This costs nothing extra: today every switch already recomputes the V4 table.
- Skip `nn_design` in part (b), where gate (b) does not use it.
- Add a regression test: two back-to-back `run_unit` calls must equal cold-cache recomputation. This test fails on the
  current code.
- Lead decision: make the caches identity-safe at the source (store the keyed object and check `is`). These files are
  in the NEON frozen globs.
- Tell the England-driver reviewer: any driver that alternates two equal-length designs on the same rank is exposed.
  `nn_tables.reassign` produces exactly such a pair for V4-XGB-nn and V4-Ridge-nn.
- I checked the NEON pre-fit drivers briefly. Their equal-length designs have identical tokens, so a stale hit there
  returns identical counts. I did not review them further.

### F2 — HIGH — DG-A compute under-sized; a unit may not fit a 2-hour job

**Where.**
- `sentinel/models/microbe_r3/residual.py:43-44, 142-143, 187-204`;
- `scripts/train/microbe_r3_dga.py:133, 198`;
- the sizing in log E54 and deviations 03 §4.

**Measured.**
- Real bags (1,215 × 72,582), random targets, 4 threads, held-out D01, with VD: **3.63 s wall and 4.63 CPU-s per
  epoch**. Without VD: 1.41 s wall and 2.29 CPU-s. The VD mask is about 60 % of an epoch's wall time and about half
  of its CPU time.
- With patience 20, every fit runs **at least 21 epochs**.
- E54 assumed 1.9 job-hours for all 1,368 MLPs (0.8–4), which is about 30 CPU-s per fit.

**Projection.** At about 3.85 CPU-s per epoch, averaging the inner fits (about 4/5 of the rows) and the full fit, the
MLPs alone cost:

| Epochs per fit | MLP cost (job-hours) | DG-A total (job-hours) |
|---|---|---|
| 21 | 5.1 | ≈ 13 |
| 60 | 14.6 | ≈ 23 |
| 200 | 48.8 | ≈ 57 |

The totals add E54's XGB and ridge figures. E54 projected DG-A at 10.2 job-hours.

**Per-unit wall time in part (a).** Eight XGB fits take about 13 min, plus about 4 min of feature rebuilds and the NN
search, plus 18 MLP fits at about 3.0 s × E each:
- about 35 min at 21 epochs;
- about 70 min at 60 epochs;
- more than a `timeout 6900` slice at about 110 epochs or more.

**Consequences.**
- The stop rule starts a unit up to 1.31 h into a job, so a job can overrun 2 h.
- A killed job loses its unit and, through F4, is never charged.
- DG-A may hit the 35 job-hour kill, or never complete.

**Fix.**
- Re-size under DG-3 with the measured per-epoch cost and the 21–200 epoch range. Report to the lead before any DG-A
  compute; the upper range exceeds 35.
- Make DG-A resumable below the unit, per seed, and stop a job when the elapsed time plus the slowest unit so far
  would exceed the cap.
- Optional, for the lead: draw the VD mask only over the clusters present in the batch, or use the 2 GPU-h allowance.

### F3 — HIGH — The review check passes non-passing reviews and is not bound to the reviewed code

**Where.** `scripts/train/microbe_r3_dga.py:68-76`, and `:141-143`.

**What is wrong.**
- The regular expression at `:74` searches the first 4,000 characters case-insensitively. It accepts:
  - a FAIL heading whose line also contains "passes", "bypass" or "compass";
  - "NOT PASS";
  - "PASS WITH FIXES".
- Any file named `microbe_r3a_*review*.md` in the reviews folder qualifies.
- The check is not tied to the code-pin row the review covered. M3 can change code, register a new pin (allowed by
  P3-1) and run DG-A with an old review.

**Fix.**
- Require an exact PASS heading. If PASS WITH FIXES is to be accepted, require a separate re-check file that records
  the fixes as verified.
- Require the review to name the code-pin row id, and refuse unless the current pin row is that id, or the lead has
  stamped a post-review pin.
- Add tests for each refusal.

### F4 — HIGH — Failed and killed jobs are not charged to the budget

**Where.**
- `sentinel/models/microbe_r3/budget.py:66-76`: lines without `job_hours_dg2` are skipped.
- `BU.record` is called only on the success path, at:
  - `scripts/train/microbe_r3_dga.py:183, 227`;
  - `scripts/train/microbe_r3_prep.py:112`;
  - `scripts/train/microbe_r3_gates.py:103`.
- `sentinel/core/runlog.py:78-93` writes Failed entries without that metric. A `timeout` SIGTERM writes nothing.

**Shown.** In a two-row ledger with one completed job and one failed job, the ledger counts 1 job.

**Fix.**
- Record in a `finally` inside the `with` block.
- Install a SIGTERM handler that raises `SystemExit`.
- Write a start row carrying the CPU snapshot, and charge any started job with no end row conservatively, as wall ×
  threads / 6 up to the timeout.
- Add a test in which a raising job is still charged.

### F5 — MEDIUM — The DG-A aggregation and thresholds are untested

**Where.** `tests/test_microbe_r3_dga.py:92-106`, which tests `dga.py:156-179`.

**What is wrong.** The test uses near-perfect against random predictions, so every alternative survives:
- per-domain averaging;
- seed 0 only;
- the median or the maximum of the pairs;
- a threshold of 0.0 or 0.20 for (a), and −0.5 or 0.0 for (b);
- Spearman in place of R² for (b).

**Fix.**
- Add hand-computed fixtures whose pass/fail flips under each alternative. For example: pooled and per-domain
  Spearman of opposite sign; one dominating (d, s) pair; mean differences of 0.0199 and 0.0200; and −0.0101 and
  −0.0100 for (b).
- Assert the 9 pair keys and the exact means.

### F6 — MEDIUM — Leak and pairing paths outside `fit_fn` are untested

**Where.**
- `tests/test_microbe_r3_dga.py:39-74`;
- the untested code: `dga.py:110-114, 118, 124-130`.

**What is wrong.** These mutations survive:
- held-out labels used as g_θ targets;
- held-out labels used in the s selection;
- bags that keep the removed clusters;
- V4-XGB-nn reassigned against the full vocabulary;
- seeds unpaired, for nn and for the anchor.

**Fix.** Add tests that:
- spy on `RS.fit_g` and `RS.select_s`, and assert that no held-out id is among the training ids and that no
  held-out row has a finite target;
- assert that the training bags carry no window of a removed cluster;
- assert that every NN target window occurs in the reduced training tokens;
- assert that `xgb_nn[s]` and `anchor[s]` equal the seed-s outer states' predictions.

### F7 — MEDIUM — The G-A1/G-A2 driver lacks the code-pin check, allows unlimited peeks and ignores EA-3

**Where.** `scripts/train/microbe_r3_gates.py:83-106`.

**What is wrong.**
- **No code-pin check.** The prep and DG-A have one; the gates driver does not.
- **Unlimited peeks.** Print-only mode computes both kill-gate values any number of times, and logs them in
  `training_runs.jsonl`, before the once-only `--log`.
- **EA-3 is ignored.** Ruling EA-3 says the England 150-bp view loses the reads in 230-bp singleton windows, and that
  re-streaming is the default if the median sample loses more than 5 %. G-A1 and G-A2 are defined on that view. If
  they are logged before EA-3 is resolved, they may be locked in on a view that is later replaced. The direction of
  the bias is unknown.

**Fix.**
- Add the pin check.
- Make every computation the logged one.
- Refuse until the EA-3 loss report exists, and, if it is above 5 %, until the re-streamed view exists.

**Also.** `sentinel/models/microbe_ea/design.py:85-87` (pinned) calls its 230-bp `unit_overlap` "the input of gate
G-A1". G-A1 is defined at 150 bp. Correct the docstring, and make sure the EA-1 report states which view it uses.

### F8 — MEDIUM, a design point for the lead — Gate (a) includes the anchor's ensembling gain

**Where.** `dga.py:124-130` against amendment §3.4.

**The facts.**
- R3-A's anchor is Ens[ridge + XGB]; the comparator is a single XGB-nn.
- On the registered full-vocabulary LODO numbers (cycle 3, pooled n ≈ 1,181), Ens scores 0.5942 and V4-XGB scores
  0.5825 in mean Spearman over the 8 targets: **+0.012**.
- That is more than half of the 0.02 margin before any residual. Gate (a) can therefore pass with s = 0 in most
  units. The s = 0 kill applies only to the final fit.

**Fix (reporting only; no threshold change).**
- Add to the gate (a) row: the anchor-only Spearman per pair, R3-A minus the anchor, and the share of units with
  s = 0.
- The lead may wish to rule how the gate is read.

### F9 — MEDIUM — DG-A outputs are not tied to their code, prep or pre-fit

**Where.** `scripts/train/microbe_r3_dga.py:149-150` (config), `:216-220` (unit entries) and `:157-185` (score).

**What is wrong.**
- Neither the units nor the config record:
  - the code-pin row;
  - the prep record's sha256;
  - the pre-fit manifest and state hashes for (b).
- `--score` can be repeated.
- A resume after the F1 fix would silently mix units computed under two code versions.
- The prep outputs are writable (0664), and their record is not registered anywhere.

**Fix.**
- Record those values per unit.
- Refuse to resume or score on a mismatch, and refuse a second score row.
- Set the prep outputs to 0444, and carry the prep record's sha256 in the DG-A config.

### F10 — LOW — The code pin omits the tests and `prefit_look.py`

**Where.** `scripts/train/microbe_r3_code_pin.py:29-42`.

**What is wrong.** These files are not pinned:
- `tests/test_microbe_r3_*.py`;
- `tests/microbe_synth.py`;
- `sentinel/models/microbe/prefit_look.py`, whose `domains()` DG-A uses.

**Fix.** Add them to the pin.

### F11 — LOW — `--max-hours` is unbounded

**Where.** `scripts/train/microbe_r3_dga.py:133, 198`.

**What is wrong.** Any value is accepted, so the 2-hour job rule can be bypassed by a flag.

**Fix.** Cap the value at 1.9, and use the stop rule of F2.

### F12 — LOW — VD drops clusters independently, not "a random 30 %"

**Where.** `residual.py:142-143`; contrast `dga.py:37-40`, which takes an exact 30 %.

**What is wrong.** An undeclared reading. With about 66,681 clusters, the realised share varies by about 0.18
percentage points (one sd), so the effect is small.

**Fix.** Declare it in the log, or draw exactly `round(0.3·n)` clusters per sample. Add a test that pins the rate.

### F13 — LOW — The two arms may average over different targets

**Where.** `dga.py:135-142`.

**What is wrong.** `_pooled` drops a target per arm independently: below 3 finite rows, or a NaN Spearman.

**Fix.** Fix the target set from y once, and refuse or report when either arm has a NaN for a target.

### F14 — LOW — The ledger's `"line"` field is wrong

**Where.** `budget.py:68, 77`.

**What is wrong.** The loop variable shadows the parameter, so `"line"` returns the last raw log line.

**Fix.** Rename the loop variable.

### F15 — LOW — The prep's write-once guard is a convention

**Where.** `scripts/train/microbe_r3_prep.py:88-115`.

**What is wrong.**
- Deleting the record allows a silent rewrite.
- Two concurrent runs both pass the check.

**Fix.** Use an exclusive lock or create-file, set the outputs to 0444, and register the record's sha256 (with F9).

### F16 — LOW — The deviations 03 §5 "results file" CPU entry is missing

**Where.** `scripts/train/microbe_r3_dga.py:177-181`.

**What is wrong.** The score row carries no per-job user + sys.

**Fix.** Add the R3-A ledger lines of the DG-A jobs to the score row's `extra`.

### Notes (no change required)

- **N1 — Transductive, label-free fit of the PCA and clusters.** See §1. Disclose it with the measured shares.
- **N2 — The residual targets inside the s-selection CV are not re-nested.**
  - g_θ trained on inner folds i ≠ j uses residuals from inner anchors that saw fold j's labels.
  - This happens only inside the outer training rows; the held-out domain is never involved.
  - The effect is a slightly optimistic choice of s.
  - Deviations 03 §2.6 fixes only the anchor term. Disclose it.
- **N3 — T = 8 in DG-A.**
  - Amendment §3.2 says "T is the number of heads of the family", while dev02 §4.2 gives the primary family 4
    England heads plus TON.
  - DG-A uses the 8 NEON targets, as §3.4 requires.
  - Record now that the England R3-A fit also uses T = 8, the family's targets, so that DG-A validates the
    configuration that is shipped.
- The kill rule "the inner CV selects s = 0" has no implementation yet. It belongs to the England driver.

---

## What a re-review needs to see

- **F1–F4 fixed**, each with a test that fails on code pin `742af654ad9f`. The F1 test should be the back-to-back
  `run_unit` comparison against cold caches.
- **F5, F6 and F9 tests in place**, and the F2 re-sizing reported to the lead under DG-3.
- **A new code-pin row** that pins the tests (F10).

## How to reproduce my probes

All probes are synthetic or label-free.
- **F1.** Build the synthetic design of F1. Run `dga.run_unit` for each (g, d) in sequence with a `fit_fn` that keeps
  the states. Then recompute `anchor_predict(outer, red, te, s)` and `predict_state(outer["xgb"][s], nn_design, te)`
  after `B._V4_CACHE.clear(); F._GC_CACHE.clear()`, and compare.
- **F2.** Use `make_bags` on `view150(load_design())` development tokens with the prep's φ and clusters, and random
  8-column targets. Time `fit_g` with `MAX_EPOCHS = 5` and patience disabled, with and without VD. Run it twice with
  the same seed, for reproducibility.
- **Clusters.** Brute-force `hamming.distances` for 400 random windows against all 72,582 windows. Check the greedy
  rule on 3,000 windows, and recompute `greedy_clusters` from the prep's windows and mass.
