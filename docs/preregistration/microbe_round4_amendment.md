# M3 SENTINEL-Microbe — round-4 amendment (DRAFT, for lead review)

**Date:** 2026-12-15
**Author:** M3.
**Status: DRAFT. NOT STAMPED. NOT IN FORCE.** It becomes effective only when the lead writes a registry row with
experiment `microbe/prereg_snapshot`, workstream `M3-microbe`, `extra.written_by` = "lead", and `extra.sha256`
mapping `docs/preregistration/microbe_round4_amendment.md` to this file's sha256. M3 does not stamp it, does not
write a FREEZE, and does not set it 0444.

**What is already closed and is not reopened by this file.** Round 3 is closed with **no label on either unit**.
The NEON look `M3/test` is **spent** — claimed 2026-12-15T09:53:52Z, sealed 11:49:37Z, scored 12:03:41Z, once — and
can never be re-scored. The England look `M3E/test` is **held and unread** by
`microbe_round3_lead_determination_england_hold_20261215.md`. **No round-3 rule, estimand, committed effect, α or
power rule is changed here**; round 3's results exist and its rules are closed. Nothing in this file touches
`sentinel/models/microbe/*.py`, any 0444 file, or any pin covering a live run.

---

## 0. The MDE first, before any arm — and the plain consequence

The lead asked not to be shown a round whose MDE says the result is unattainable before it starts. So the power
arithmetic comes first, on the **stamped** formula of `microbe_arch_v2_deviations_02.md` §0, unchanged:

> SE(ρ) = (1 − ρ²)/√(n_eff − 3) at ρ = 0.2; MDE(Δρ) at 80 % power = (z_{1−α/2} + z_{0.8}) · SE(ρ) · √(2(1 − r)),
> where *r* is the rank correlation between the two models' predictions.

England's n_eff comes from the same label-free counts (`ea_partition.json`: 1,643 grouped runs, 22 letter groups of
14–135, about 1,620 linking by id). This reproduces the stamped table exactly (the r = 0.8 column at m = 8 is
0.089 / 0.125 / 0.168 / 0.233, i.e. the stamped 0.09 / 0.12 / 0.17 / 0.23).

| ICC | design effect | n_eff | SE(ρ) | m=4, r=0.8 | m=4, r=0.5 | m=8, r=0.8 | m=8, r=0.5 |
|---|---|---|---|---|---|---|---|
| 0.02 | 2.7 | 598 | 0.0394 | 0.083 | **0.131** | 0.089 | **0.141** |
| 0.05 | 5.3 | 307 | 0.0551 | 0.116 | **0.184** | 0.125 | **0.197** |
| 0.10 | 9.5 | 170 | 0.0743 | 0.157 | **0.248** | 0.168 | **0.266** |
| 0.20 | 18.1 | 90 | 0.1029 | 0.217 | **0.344** | 0.233 | **0.368** |

**Three things this table says, and M3 states all three before proposing anything.**

1. **Narrowing the family is almost worthless.** Cutting the confirmatory family from 9 determinands to 4 moves the
   ICC-0.02, r = 0.8 MDE from 0.090 to 0.083. Family size is not a lever and this file does not pretend it is.
2. **A more different architecture makes the paired MDE *worse*, not better.** The paired SE carries
   √(2(1 − r)). Round 3's arms were close relatives of their comparators, so r ≈ 0.8 was defensible. R4-A (§2) is a
   set encoder against genus-table GBMs; its predictions will not correlate at 0.8 with theirs. **The honest column
   for round 4 is r = 0.5**, which is the bold column above: **0.13 at ICC 0.02, rising to 0.34 at ICC 0.20.** M3
   will not quote the r = 0.8 column for a model that does not earn it.
3. **Therefore the committed effect for round 4 is Δρ ≥ 0.20**, not 0.10. At r = 0.5 a committed effect of 0.10 is
   below the MDE at *every* ICC in the grid, which is exactly the trap round 3 fell into. 0.20 is attainable at
   ICC ≤ 0.05 and not above it, and the stamped dev02 §0 rule — a determinand whose realised MDE exceeds 0.20 is
   **descriptive outright** — is kept as stamped and does the rest of the work.

**The consequence, fixed here.** **P(England label | this file alone) = 0.** This amendment authorises **no test
look of any kind.** It authorises development work and it sets a development gate (§3). Spending the England look
needs a *separate* lead authorisation, written after the gate result is known, plus everything item 5 of the
England-hold determination requires (the §5 build, the ids freeze, the label-free ICC bound, the EA freeze and its
independent review, in that order). If the gate fails, round 4 reports a measurement and spends nothing.

---

## 1. Why round 3 produced no label: power or mechanism, from the registry

Every number below is from `results/registry.jsonl` or from `SCORED.json` on disk, with its row id. Denominators
are stated.

### 1.1 What the spent NEON look actually showed

`hm3_targets_passing` = **0** of **16** stamped (route × target) hypotheses (row `5f58860104db`, `holm.m == 16`;
15 scored, `reserve|log_chla` entering at p = 1 as not rejected). `hm3_label_eligible` = 0 (row `c92c5b920e4a`).
`hgeo_targets_passing` = **1** of **8** (row `a6053a974623`, `holm.m == 8`; the one pass is `log_dic`).
`events_claims` = 1, every event flagged `underpowered` (row `bacdf55cdcd1`).

The candidate was **not** beaten by the trivial references. Against tier-0 the margins on the timeout route are
+0.12 to +0.81 ΔR² with p_site = 0.000–0.03 on five of eight targets. The design failed against the **matched**
comparators — the genus-table GBMs and the genus-level ensemble, which are the comparators that isolate the
novelty. Over the 24 matched comparisons on the timeout route the margin is **median +0.062** (min −0.006, max
+0.389, 5 of 24 ≥ 0.10); over the 8 on GEO it is **median +0.022** (2 of 8 negative).

The binding comparator is almost always `fusion` — `Ens[Ridge[genus-CLR]+XGB[genus-CLR]]`, the *same ensemble on
genus features*. That comparison is the claim, stripped of everything else, and its margins are +0.016 to +0.085
with one p_site below 0.05 (log_doc, 0.006) out of eight.

### 1.2 The design could not detect even its own committed effect

Backing the clustered SE out of each (diff, p_site) pair — SE = |diff| / z(1 − p/2) — over the 30 matched
comparisons on the timeout and GEO routes gives **median SE = 0.047** (IQR 0.035–0.071). With that SE:

| family | α₁ (most conservative Holm step) | z | **MDE80(ΔR²)** |
|---|---|---|---|
| H-M3, m = 16 | 0.00313 | 2.955 | **0.180** |
| H-GEO, m = 8 | 0.00625 | 2.734 | **0.170** |
| uncorrected, m = 1 | 0.05 | 1.960 | **0.133** |

Round 3's committed effect was **0.10**. Its design could not detect 0.10 **even with no multiplicity correction at
all**. That is a power failure, and it was knowable before the look: dev02 §0 said in writing that H3 "cannot
separate SENTINEL candidates from one another" and that only "Δρ of roughly 0.1–0.25 or more" was visible, and
§4.5 of the round-3 amendment asked the lead which rule governed precisely because every H3 determinand looked
descriptive.

### 1.3 But power is not the binding constraint — mechanism is

Fixing power would not have produced a label, because **the effect is not 0.10.** Taking the best sequence-level
(V4 / harmonised-ESV / set / k-mer) arm and the best genus-level arm per target on `neon_dev/lodo_cv`, over all
16 development targets (TabPFN excluded throughout, per `LEAD_RULING_NO_TABPFN_20261208_rev1`):

| evidence set | n targets | median ΔR² (seq − genus) | ≥ 0.10 | ≤ 0 |
|---|---|---|---|---|
| `neon_dev/lodo_cv` (primary development) | 16 | **+0.0150** | 1 / 16 (pH, +0.109) | 6 / 16 |
| `neon_dev/lodo_x001_cv` (secondary) | 8 | **+0.0123** | 0 / 8 | 2 / 8 |
| `M3/test/timeout`, matched comparators | 24 | +0.0620 | 5 / 24 | 1 / 24 |
| `M3/test/geo`, matched comparator | 8 | +0.0224 | 0 / 8 | 2 / 8 |

The development figure is a **best-of-N against best-of-fewer** comparison, so it is biased in the novelty's
favour, and it is still +0.015. To detect +0.015 at the measured SE would need, at m = 16, an SE of 0.0040 —
**144× the site clusters, about 4,759 of them. NEON's test block has 33.** At m = 1 it is still 79×.

**So the answer to the lead's question is: both failed, and the binding one is mechanism.** Plainly:

- If the committed effect stays at 0.10, round 3's architecture has a **mechanism shortfall**: it delivers ~0.015
  to 0.025, measured favourably. No amount of extra data, no better statistics and no larger block fixes that.
- If the committed effect is lowered to match what the architecture delivers (~0.02), it becomes a **pure power
  problem that no feasible collection closes** (79–144× the clusters).
- Either way **round 4 must not re-run the round-3 claim with a bigger n or a cleverer estimator.** This file
  therefore proposes no enlargement of any block and no change to any estimator.

### 1.4 The finding that redirects round 4, and a correction to the round-3 justification

The round-3 committed effect was justified (§3.6(ii)) by: "under the cross-release (primer) shift, a change of
representation moved SC R² by +0.16 to +0.34 … Effects of 0.1 and above are the scale that representation changes
have produced under transfer", citing rows `da6407251f37` vs `90a528aaaaf8` / `3e1d2b5b7768`. Those three rows are
real and reproduce — and **all three are `log_sc`**, the single target of eight where the cross-release shift
favours the sequence representation. Across the full cross-release tables the sign reverses:

| scheme | n targets | median ΔR² (seq − genus) | ≥ 0.10 | ≤ 0 |
|---|---|---|---|---|
| `neon_dev/release_001_to_002_cv` | 8 | **−0.0082** | 1 / 8 | 5 / 8 |
| `neon_dev/release_002_to_001_cv` | 8 | **−0.1231** | 1 / 8 | 5 / 8 |

And the absolute collapse of the round-3 candidate representation under that shift is very large (best non-TabPFN
V4/ESV arm per target):

| target | `lodo` R² | `002→001` R² | drop | `001→002` R² |
|---|---|---|---|---|
| log_tp | +0.319 | −1.354 | 1.673 | −0.269 |
| log_doc | +0.398 | −0.248 | 0.645 | +0.032 |
| log_turb | +0.235 | −0.374 | 0.609 | −0.351 |
| do | +0.457 | −0.075 | 0.533 | −0.137 |
| log_no3 | +0.307 | −0.102 | 0.408 | +0.031 |
| log_tn | +0.152 | −0.221 | 0.372 | +0.152 |
| log_sc | +0.814 | +0.479 | 0.336 | +0.539 |
| log_chla | +0.241 | +0.045 | 0.196 | +0.033 |

This is why the England pre-claim case found 0 of 9 determinands attainable, and it is a stronger reason than the
small margin alone: **under the exact kind of shift England represents — a different pipeline and a different
variant vocabulary — the round-3 novelty is net harmful, not merely small.** The round-3 reserve route says the
same thing on the spent look: 15 of 21 matched comparisons negative, median −0.149, R² down to −0.846.

**The one place in M3's own numbers where an effect larger than the design MDE exists is the transfer collapse
itself: 0.20 to 1.67 ΔR² of head-room, against a design MDE of 0.13–0.18.** Round 4 aims there, and only there.

**M3 asks the lead to note** that §3.6(ii) of the stamped round-3 amendment rests on a single target. M3 is **not**
proposing to change it — round 3 is closed and its text stands as written. It is recorded here so that the round-4
committed effect is not justified from the same place.

---

## 2. R4-A: VIA-E, a vocabulary-invariant assemblage encoder

**The information claim (parity rule A4).** Every round-3 arm *indexes the vocabulary*: an ESV-CLR column per
window, or a genus column per taxonomy assignment. A window the training set never saw therefore contributes
nothing — it is dropped, pooled into "other", or left unassigned. On the round-4 prep (§2.3) **43.6 % of the
distinct 150-bp windows across the two releases are outside the round-3 development vocabulary**
(72,582 of 128,724 inside; `/shared/data03/bcheng/microbe_r4/prep/meta.json`). That hole is the mechanism.

VIA-E treats a sample as a **weighted set** `{(φ_k, π_k)}` and has **no per-window parameter at all**: φ_k is the
frozen label-free 64-d embedding of the window and π_k its relative abundance. An unseen variant lands near its
neighbours in φ-space and still contributes, so skill should survive a vocabulary change.

### 2.1 Model (constants fixed here)

- **φ:** reused unchanged from R3-A (round-3 amendment §3.2) — 5-mer profile of the 150-bp harmonised window,
  L1-normalised, PCA-64 fitted once on NEON-development ∪ EMP-freshwater windows. **No England sequence entered
  that fit and none enters anything here.** The PCA is a fixed linear map; windows outside R3-A's vocabulary are
  projected through it, which fits nothing. Its sha256 is checked against R3-A prep v2's registered record on every
  run (`scripts/train/round4/r4a_prep.py`).
- **Encoder:** per-element MLP 64→128→128 (GELU); abundance-weighted pooling to the concatenation of the weighted
  mean, weighted standard deviation and an attention-weighted mean (3 × 128); trunk 384→128→128 with dropout 0.1.
  Permutation-invariant and independent of how many windows a sample carries.
- **Heads:** one linear layer to **all 16 determinands at once** (8 primary + 8 GEO). Round 3 fitted every arm per
  target; seven of the 16 sit below development R² 0.27, and a shared trunk lets those borrow from the strong ones.
- **Training:** AdamW, lr 1e-3, weight decay 1e-3, batch 24, at most 200 epochs, early stopping patience 20 on an
  inner validation set of 15 % of the training **domains** (`splits.inner_validation(unit="domain")`, so early
  stopping mimics the outer shift). Targets standardised per target on the fit rows; masked MSE.
- **Clustered vocabulary dropout (VD):** each epoch, for each sample, every window of a random 30 % of sequence
  clusters is removed before pooling and the sample renormalised. Clusters are R3-A's (greedy abundance-ordered,
  ungapped Hamming ≤ 4, about 97 % identity); a window outside R3-A's vocabulary is its own cluster. **No
  clustering is fitted in round 4.**
- **Cap:** the top 4,096 windows per sample by read count, which retains **0.9952** of read mass on average
  (recorded per run). Median windows per sample 994, max 9,781.
- **Seeds 0–2.** Ruling B4 applies: every seed must clear every comparator.

### 2.2 Arms — 4 counted configurations, no spare

| Arm | What it switches off |
|---|---|
| `viae` | the claim configuration |
| `viae_seqoff` | **the novelty.** φ is replaced by a learned per-window vector; a window unseen in the fit rows contributes 0. This is round 3's information regime inside round 4's architecture. |
| `viae_vdoff` | clustered vocabulary dropout |
| `viae_single` | the shared trunk: per-target heads, no borrowing |

All four are counted and reported; none is selectable. `viae_seqoff` is the decisive ablation — if `viae` does not
beat it under the cross-release shift, the invariance claim is empty whatever the comparators say.

### 2.3 Code, data and the guard

- Code lives in **`sentinel/models/microbe_r4/`** and **`scripts/train/round4/r4a_*.py`**. Nothing here imports
  `testlook` or `testlook_ea`.
- **Correction, recorded rather than quietly fixed (2026-12-15).** An earlier draft of this section placed the
  scripts at `scripts/train/microbe_r4_*.py` and claimed they were "outside the guard globs
  `sentinel/models/microbe/*.py`". That was wrong in a way that mattered: `testlook.FROZEN_GLOBS` holds **seven**
  globs, not one, and the fourth is `scripts/train/microbe_*.py`. Both scripts matched it, which put them inside
  the NEON frozen set and moved `scoring_code_sha256()` from the stamped `20343b04…` to `68bea25f…`, so
  re-verification of the **spent** NEON look refused. M3 had verified against the single glob quoted here instead
  of against `FROZEN_GLOBS`, which is how the false claim passed its own check.
  - **Remedied.** Both files were moved to `scripts/train/round4/` (pathlib's single `*` does not cross `/`, so a
    subdirectory escapes the non-recursive glob), after stopping every running fit. Measured, not inferred:
    `scoring_code_sha256()` is `20343b04c74f4d5505e43f753cdba3a73f499aa9cbe3825393de6e11d0e7b7f0`, equal to
    `TEST_LOOK.json` and to `FREEZE_microbe.json`, and `frozen_files()` equals the stamped
    `scoring_code_files` set exactly. England's scoring hash is unchanged at `6f2c66da…`.
  - **No file in round 4 may match any of the seven globs.** Any future round-4 script is checked against
    `FROZEN_GLOBS` itself, and the stamped hash is re-measured after it is added.
  - **The frozen set did not change size.** The stamped manifest is **68** files = the 7 globs (43 files) plus 25
    import-closure files (`sentinel/core/*`, `sentinel/eval/*`, `sentinel/events/*`, `sentinel/data/microbe_*`,
    `scripts/eval/microbe_final.py`, `scripts/eval/events_microbe.py`, `sentinel/models/chemtox/*`). It is 68
    stamped and 68 now. The "70" and "45" counts in circulation were both measurements of the contaminated tree at
    two different scopes — 68 + 2 and 43 + 2 — not evidence of a frozen set that grew.
- Rows: `design.load_design(with_release_v1=True)` — development events plus the DP1.20141.001 release events the
  cross-release schemes test on. `allow_holdout` is never passed and `microbe_geo.load_dev_targets` refuses
  protected ids, so a holdout or reserve label cannot enter. `TEST_EXPERIMENTS` / `SPLIT_PREFIXES` of
  `testlook_ea.py` (`M3E/`, `ea_england`, `microbe_ea_test`) are not touched by any experiment or split name here.
- Prep output `/shared/data03/bcheng/microbe_r4/prep/` (0444): 1,732 samples, 128,724 windows, 3,730,522 nonzeros;
  59,259 of 3,824,722 tokens (1.55 %) carry no harmonised window and are dropped, as for every table arm.
- Registry: experiment `microbe_round4/r4a_dev`, split `neon_dev/<scheme>_cv`, rows only from script files.

---

## 3. The gate — what round 4 must clear before any look is proposed

Development only, grouped by domain, all three schemes, all four arms, seeds 0–2.

**DG-R4 (all four conditions, or no England look is proposed):**

- **(a) Transfer margin.** On **both** cross-release directions, `viae`'s pooled out-of-fold R² exceeds the best
  published comparator of §4 by **≥ 0.20** on at least **two** determinands, in **every** seed.
- **(b) The novelty carries it.** On the same determinands and directions, `viae` − `viae_seqoff` ≥ 0.10. If the
  gain survives switching φ off, it is not a vocabulary-invariance result.
- **(c) No in-release regression.** On `lodo`, `viae`'s mean pooled R² over the 16 determinands is within 0.02 of
  the best comparator's. A model that only transfers because it learned nothing is not a result.
- **(d) Positive absolute skill.** The qualifying determinands have cross-release R² > 0 in every seed. Round 3's
  cross-release R² was negative on 6 of 8 targets; "less negative" is not a claim.

**If DG-R4 fails, round 4 ends as a measurement.** It is written up with its numbers and the words "not separable
at this power" wherever they apply, the England look stays unread, and M3 proposes no claim. M3 commits to that
outcome here, before the numbers exist.

**If DG-R4 passes**, M3 brings the lead a *separate* request to authorise the England look, carrying a fresh
binding MDE computed on then-current models **before any England read**, the §5 build, the ids freeze, the
label-free ICC bound, the EA freeze and its independent review, in that order, exactly as item 5 of the
England-hold determination requires. **This file does not authorise that look.**

### 3.1 The bar, if a claim is ever made

- **Committed effect: Δρ ≥ 0.20** against **every** comparator of §4 (intersection–union), per determinand.
- Holm over the confirmatory family, α = 0.05 two-sided, m **fixed** at the family size declared at the ids
  freeze; a missing, untested or NaN hypothesis enters at p = 1 and is recorded (ruling G-1, kept).
- Every seed 0–2 must clear every comparator (ruling B4, kept).
- A determinand whose realised MDE(Δρ) at the bounded ICC and **r = 0.5** exceeds 0.20 is **descriptive outright**
  (dev02 §0, kept as stamped). If fewer than two determinands remain confirmatory, the family is descriptive in
  full and no comparative claim is made.
- The disclosure that per-role Holm followed by intersection–union has family-wise error bounded by 4α, not α,
  stands beside any label (round-3 F-1 ruling §6).

---

### 3.2 First-pass development result, disclosed before review

The first VIA-E fits were launched before this file was written, as development-track work. By
2026-12-15T16:35Z one scheme was complete for the claim arm at seed 0: `release_001_to_002`, 19 of 19 folds,
`viae`. Against the best registered non-TabPFN comparator per target on that split it is **behind on 7 of the 8
targets that have one**, by 0.13 to 0.55 R² (log_sc −0.547, do −0.350, log_no3 −0.314, log_tn −0.262, log_doc
−0.234, log_turb −0.170, log_chla −0.135; log_tp +0.002). Nowhere near DG-R4(a)'s +0.20.

M3 reports this rather than waiting for a better number. It is one seed, one direction, one untuned
configuration, and the other direction and the ablations are still fitting — but the lead should review §3 knowing
that the gate's first measurement points at a **failure**, not a pass. If it holds, round 4 ends as a measurement
under §3 and the England look stays unread, which is the outcome this file commits to.

**A gap this exposes.** The 8 GEO determinands have **no registered comparator on either cross-release split** (0
of 8; the existing cross-release rows cover only the 8 primary targets). Fitting them on those schemes, under the
parity rules of §4, is a prerequisite of any gate decision and is inside the §5 CPU budget.

---

## 4. Comparators (published; same data, splits, preprocessing and budget)

Every comparator is fitted on the **same rows, the same folds, the same 150-bp harmonised windows and the same
seed rule** as R4-A, and gets the **same wall-clock budget per fold**. Row counts per fold are logged for all.

- **Published inverse family:** WA-PLS[V4] (ter Braak & Juggins 1993).
- **Published method for this task:** the Warren et al. 2026 recipe at its published hyperparameters, in both genus
  versions fixed by round-3 amendment §4.3–§4.4 (the stamped exact-window mapping, and the RDP-classifier genus).
- **Matched-architecture table arms**, which are the comparators that actually bind: `Ridge[genus-CLR]`,
  `XGB[genus-CLR]`, `RF[genus-CLR]` and the genus ensemble `Ens[Ridge[genus-CLR]+XGB[genus-CLR]]`, plus the
  V4/ESV-CLR arms of round 3 — the round-3 candidate is itself a round-4 comparator.
- **Same-information controls from R3-A:** `V4-XGB-nn` / `V4-Ridge-nn` (each out-of-vocabulary window reassigned
  label-free to its nearest development window by ungapped Hamming) and `SeqBin-XGB` (abundance histograms over
  256 k-means bins of φ). These hand a table exactly the information VIA-E uses, in fixed featurisation.
- **Tier-0:** GlobalMean and Ridge[DOY] (England has no coordinates, so the DOY-only form, as M3E §3).
- **Matched ensemble control (X8):** `Ens[V4-Ridge-nn + V4-XGB-nn]`.

**No TabPFN anywhere, in any role, not as a yardstick** — `LEAD_RULING_NO_TABPFN_20261208_rev1`, deviations 06.
M3 confirms `FREEZE_microbe.json` contains no TabPFN entry and that round 4 adds none. The round-3 amendment's
§4.1 table still prints `tabpfn_v4clr` / `tabpfn_clr` for `log_doc` and `log_no3`; that table was superseded by
deviations 06 (row `7288aa7bf8bf`, 2 of 16 baselines changed) before the freeze, and the live freeze carries
`xgb_v4clr_context` for both. Round 4 reads the live freeze, never that table.

---

## 5. Compute budget

**GPU.** 2080 Ti class, through `sentinel/core/gpu.py` with `--min-free-mb 4000`, never GPU 2, segments ≤ 2 h,
chunked and resumable at (scheme, arm, seed, fold) granularity.

| item | units | measured / estimated per unit | **GPU-h** |
|---|---|---|---|
| R4-A, 4 arms × 3 schemes × 3 seeds × 19 folds | 684 folds | 5–50 s measured (median ≈ 15 s) | **≈ 3.5** |
| headroom for re-fits, a fourth seed if the lead asks, and the §4 nn/SeqBin controls on GPU | — | — | 1.5 |
| **total GPU** | | | **≤ 5.0** |

The first 228 folds (all 4 arms, 3 schemes, seed 0) were launched 2026-12-15T16:26Z on **cards 0, 1, 3, 6 and 7**
and are development-track work needing no stamp.

**CPU.** ≤ 20 h at 4 threads per process, nice 10, ≤ 5 concurrent: the published comparators on the three schemes
(≈ 12 h, the Warren searches sized on one determinand before the rest), the nn-reassignment and SeqBin featurisers
(≈ 4 h), scoring and tables (≈ 2 h), headroom 2 h.

**Disk.** ≈ 1.2 GB under `/shared/data03/bcheng/microbe_r4/` (prep 0.1 GB measured, predictions ≈ 1 GB). Nothing is
written to the root filesystem, which is at 98 %. At least 65 GB of RAM is kept free.

**Kill rules.** Any one stops R4-A: DG-R4 fails; the budget is exceeded (5 GPU-h or 25 CPU-h); any England
prefix (`M3E/`, `ea_england`, `microbe_ea_test`) is touched; or `viae` − `viae_seqoff` ≤ 0 on both cross-release
directions in every seed, which falsifies the information claim outright.

---

## 6. What this file does not do

- It does **not** authorise any test look, on any block, nor any England read, computation or file.
- It does **not** change any round-3 rule, committed effect, estimand, α, power rule, family, split or scorer.
- It does **not** create, enlarge or reserve a block, and proposes no new data acquisition.
- It does **not** release any architecture-v2 guard key and is not scanned by `stamp.py`.
- It contains no "state of the art" or "first in class" wording, and round 4 will contain none unless a stamped
  claim survives §3.1.

## 7. What the lead can check

- §0's table reproduces from the dev02 §0 formula and `ea_partition.json` counts; its r = 0.8 / m = 8 column equals
  the stamped 0.09 / 0.12 / 0.17 / 0.23.
- §1's rows exist with the quoted values: `5f58860104db` (0 of 16, m = 16), `c92c5b920e4a` (0),
  `a6053a974623` (1 of 8, m = 8), `bacdf55cdcd1`, `7288aa7bf8bf`, `da6407251f37` / `90a528aaaaf8` /
  `3e1d2b5b7768` (all three `log_sc`).
- §1.3's margins recompute from `neon_dev/lodo_cv`, `neon_dev/lodo_x001_cv` and the two
  `neon_dev/release_*_cv` splits with TabPFN rows dropped.
- No `microbe_round4/*` row existed before 2026-12-15T16:26Z, and every one since carries a `neon_dev/` split.
- `sentinel/models/microbe/` is unchanged by round 4 (its hashes are those of the round-3 freeze).
- The prep checks R3-A prep v2's sha256 against its registered record and refuses otherwise.
