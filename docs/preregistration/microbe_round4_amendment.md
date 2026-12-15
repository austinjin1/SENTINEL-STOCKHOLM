# M3 SENTINEL-Microbe — round-4 amendment (DRAFT rev 2, for lead review)

**Date:** 2026-12-15 (rev 2, written against the independent review
`docs/preregistration/reviews/microbe_round4_amendment_review_20261215.md`, sha256
`09cf0f420602d1aaa426353ec229fe4d3468cf73609d87ae7c986137aa25cd18`, verdict **FAIL**)
**Author:** M3. **Supersedes** rev 1, sha256 `c99a481a08540a039f0148db199884783fec2cf5ae139787008595e3dde5e39a`.
**Status: DRAFT. NOT STAMPED. NOT IN FORCE.** It becomes effective only when the lead writes a registry row with
experiment `microbe/prereg_snapshot`, workstream `M3-microbe`, `extra.written_by` = "lead", and `extra.sha256`
mapping this path to this file's sha256. M3 does not stamp it, does not write a FREEZE, and does not set it 0444.

**What is already closed and is not reopened by this file.** Round 3 is closed with **no label on either unit**.
The NEON look `M3/test` is **spent** — claimed 2026-12-15T09:53:52Z, sealed 11:49:37Z, scored 12:03:41Z, once — and
can never be re-scored. The England look `M3E/test` is **held and unread**. **No round-3 result or rule is changed
here** except the one deviation declared in §0.4, which is stricter in both directions.

---

## 0. Read this section first

### 0.1 The honest headline: **R4-A as specified has already failed its own gate, and this file does not ask for a claim**

Rev 1 set a development gate, DG-R4, and disclosed one failing scheme. The review established — and M3 confirms
from the now-complete runs and **224 registry rows** under `microbe_round4/r4a_dev` — that **three of the four gate
conditions are already failed on evidence in hand**:

| condition | requirement | measured (seeds complete, 19/19 folds) | verdict |
|---|---|---|---|
| **(c)** no in-release regression | `viae` mean pooled R² over the 16 determinands on `lodo` within **0.02** of the best comparator | `viae` **0.0900 / 0.1392 / 0.0927** (seeds 0/1/2) vs **0.3472** (`V4-MR-XGB[V4-3000 + genus + family + order]`; 27 of 43 non-TabPFN `lodo_cv` models carry all 16, top six 0.3295–0.3472) → gap **−0.257 / −0.208 / −0.254** | **FAILED by 10–13×** |
| **(a)** transfer margin ≥ 0.20 | on both cross-release directions, two determinands, every seed | `release_001_to_002` seed 0: behind on **7 of the 8** targets with a comparator (−0.135 to −0.547); `release_002_to_001` seed 0: behind on **8 of 8** (−0.023 to −0.319) | **FAILED** where evaluable; **not evaluable at all** on 8 of 16 (§0.3) |
| **(d)** positive absolute skill | qualifying determinands R² > 0 in every seed | `viae` seed 0: **3 of 16** (001→002), **5 of 16** (002→001) | **FAILED** |
| **(b)** the novelty carries it | `viae` − sequence-free control ≥ 0.10 | **not yet measurable** — the control that can answer it did not exist until this revision (§0.2) | open |

**So the conclusion this file reaches is the one the gate was built to force: on the evidence in hand, VIA-E as
specified does not clear its own bar, and no England look is in prospect.** M3 is not lowering the bar to fit the
result. This file therefore asks the lead to stamp a **bounded measurement programme**, not a claim: finish the
decisive control, run the oracle bound of §3.3, and close or continue the line on what they say. **P(England label
| this file) = 0**, with no conditional anywhere.

Rev 1 disclosed the cross-release miss but not the larger in-release miss, which was already on disk when rev 1 was
written. That omission was the review's M2 and it was a real one: the file reported the scheme that had just
finished rather than the scheme that most damaged its own case.

### 0.2 The decisive ablation of rev 1 could not have answered anything, and has been replaced

Rev 1 called `viae_seqoff` "the decisive ablation" and described it as "a window unseen in the fit rows
contributes 0". Both parts were wrong, and both errors ran **toward** the claim:

- It adds `128,724 × 64 = **8,238,336**` free trainable parameters to a model fitted on ~1,300 samples, where
  `viae` has **no per-window parameter at all**. Measured by handing each arm to the optimiser: `viae` and
  `viae_randphi` both expose **92,817** trainable parameters, `viae_seqoff` **8,331,153** — a **89.8×** capacity
  increase, so `viae − viae_seqoff` confounds sequence information with capacity. (Rev 2 printed 8,239,936, wrong
  by 1,600, twice; and "~70×", which was the wrong ratio. Re-review C4.)
- "Contributes 0" is false as implemented. The embedding *row* is zeroed, but `SetEncoder.forward` computes
  `h = self.phi(φ)`, and `self.phi(0)` is the nonzero constant `GELU(W₂·GELU(b₁) + b₂)`. That constant enters the
  weighted mean, the weighted sd and the attention softmax, **and the unseen window's abundance still enters
  `wsum`**, which is not renormalised. A round-3 table genuinely drops the column and renormalises; `viae_seqoff`
  is handicapped relative to round 3.

The symptom was already visible: `viae − viae_seqoff` at seed 0 is median **−0.0396** on 001→002 and **+0.1843**
on 002→001. **A mechanism contrast whose sign flips with the direction of the same shift is not a mechanism
contrast.**

**Replacement (implemented, smoke-tested).** The decisive arm is now **`viae_randphi`**: each window carries a
**frozen random** 64-d vector drawn once per fold from the real φ's own per-dimension mean and standard deviation.
Trainable parameters added: **0**, measured as the difference in the optimiser's parameter list — `viae` and
`viae_randphi` both 92,817, identical to the parameter — and the random table carries `requires_grad=False` and
never enters `params`. **This is the evidence, not the `extra_params` field**: rev 2 cited that field, and it is
absent from 274 of 274 folds on disk and from 224 of 224 row configs, because every existing fold was fitted by
the pre-move script. The field is written from this revision onward (§2.2). Re-review C3. The pooling arithmetic is
identical, the input scale is matched, and the *only* thing that differs is whether a window's vector carries
information about its sequence. `viae_seqoff` is demoted to `viae.ARMS_DESCRIPTIVE`: **not counted, not usable for
attribution**, retained only because folds were already fitted and the defect is instructive.

### 0.3 The MDE, at the family size the design actually carries

The stamped formula of `microbe_arch_v2_deviations_02.md` §0, unchanged:

> SE(ρ) = (1 − ρ²)/√(n_eff − 3) at ρ = 0.2; MDE(Δρ) at 80 % power = (z_{1−α/2} + z_{0.8}) · SE(ρ) · √(2(1 − r)).

England's n_eff from the same label-free counts (1,643 grouped runs, 22 letter groups of 14–135, ~1,620 linking by
id). The `m = 8, r = 0.8` column reproduces the stamped table exactly (0.089 / 0.125 / 0.168 / 0.233 → 0.09 / 0.12 /
0.17 / 0.23).

| ICC | n_eff | SE(ρ) | m=8, r=0.8 | **m=8, r=0.5** | **m=9, r=0.5** |
|---|---|---|---|---|---|
| 0.02 | 598 | 0.0394 | 0.089 | **0.141** | **0.142** |
| 0.05 | 307 | 0.0551 | 0.125 | **0.197** | **0.199** |
| 0.10 | 170 | 0.0743 | 0.168 | **0.266** | **0.269** |
| 0.20 | 90 | 0.1029 | 0.233 | **0.368** | **0.372** |

Four statements, all of which rev 1 got wrong or soft:

1. **The round-4 bar is the `m = 8` / `m = 9`, r = 0.5 column — 0.141–0.368 / 0.142–0.372.** Rev 1's headline
   "0.13 … 0.34" was the **m = 4** column, the smallest family size it discussed, one paragraph after arguing that
   family size is not a lever. Corrected. (Rev 1's "0.090" comparator was itself the m = 9 value, absent from the
   printed table.)
2. **√(2(1 − r)) means a more different architecture has a *worse* paired MDE.** For paired estimates of equal
   variance σ² and correlation r, Var(ρ₁ − ρ₂) = 2σ²(1 − r). Round 3's arms were close relatives of their
   comparators; a set encoder against genus-table GBMs is not, so r = 0.5 is the column round 4 has earned. This
   makes the bar harder, not easier.
3. **The committed effect is Δρ ≥ 0.20, and at ICC 0.05 it clears its own MDE by 0.003 (m = 8) or 0.001
   (m = 9).** That is a rounding artefact, not a design margin. **A comparative claim at Δρ = 0.20 is possible only
   in the ICC ≤ 0.02 band with any real margin, and is impossible at ICC ≥ 0.10 for every determinand.** The ICC is
   **unknown**: dev02 §5.3 bounds it label-free only at the ids freeze, which has not happened. So the England
   look's entire claim value is contingent on a label-free ICC bound of roughly 0.05 or below, and that bound does
   not exist today.
4. **Family size is not a lever** — 9 → 4 moves the ICC-0.02, r = 0.8 MDE only from 0.090 to 0.083 — and this file
   does not use it as one.

### 0.4 Declared deviation from a stamped power rule (review B2)

Rev 1's §3.1 applied the dev02 §0 descriptive-outright rule at **r = 0.5** while calling it "kept as stamped", and
rev 1's §6 denied changing any power rule. dev02 §0 stamps **r = 0.8**. That was an undeclared change to a stamped
rule, which is the one thing it could not be. **Declared here, as a round-4 deviation:**

> **D4-1.** For round 4 only, the dev02 §0 descriptive-outright trigger (MDE(Δρ) > 0.20 ⇒ descriptive for every Δρ
> comparison) is evaluated at **r = 0.5** instead of the stamped r = 0.8, because round 4's arm is not a close
> relative of its comparators. **Effect:** the trigger fires at ICC 0.10 as well as 0.20 (0.266 > 0.20), where at
> r = 0.8 it fired only at 0.20 (0.233 > 0.20). **Direction: strictly more conservative** — it converts more
> determinands to descriptive and can never manufacture a label. Round 3's own evaluations are untouched.

Also declared: the committed effect is raised from the stamped **0.10** to **0.20**. §6 is corrected accordingly.
Both changes are stricter. **Ruled 2026-12-15: stricter does not satisfy item 5's "as stamped".** A stricter rule
is a different rule, so D4-1 and the committed-effect raise are **declared deviations, permitted because neither
can manufacture a claim, and not compliance.** This file therefore does not assert item-5(i) compliance anywhere.
Item 5's seven requirements in full are enumerated in §3.4 — rev 1 quoted 6 of 7 in one place and 5 of 7 in another
while claiming to quote it exactly.

---

## 1. Why round 3 produced no label: power or mechanism, from the registry

The review reproduced every load-bearing number in this section, most of them exactly. The corrections below are
the four figures it found that did not reproduce; **three of the four made this section's own argument look
stronger than it is**, which is the direction an author is least likely to notice.

### 1.1 What the spent NEON look showed

`hm3_targets_passing` = **0** of **16** stamped (route × target) hypotheses (row `5f58860104db`, `holm.m == 16`;
15 scored, `reserve|log_chla` entering at p = 1 as not rejected). `hm3_label_eligible` = 0 (row `c92c5b920e4a`).
`hgeo_targets_passing` = **1** of **8** (row `a6053a974623`, `holm.m == 8`; the one pass is `log_dic`).
`events_claims` = 1, every event flagged `underpowered` (row `bacdf55cdcd1`).

Against tier-0 the candidate is **not significantly beaten** — the right wording, corrected from rev 1's "not
beaten". Over 8 of 8 tier-0 comparisons on the timeout route the margin lies in [+0.12, +0.81] on **7 of 8**, and
`do` is **−0.091** (p_site 0.552), i.e. the candidate *is* beaten by `context_ridge` on one of eight, not
significantly. `p_site ≤ 0.03` on **3 of 8**, not the five rev 1 printed.

The design failed against the **matched** comparators. Over the 24 of 24 matched comparisons on the timeout route
(8 targets × 3 roles) the margin is **median +0.062** (min −0.006, max +0.389, 5 of 24 ≥ 0.10); over the 8 of 8 on
GEO, **median +0.022** (2 of 8 negative).

The binding comparator is almost always `fusion` = `Ens[Ridge[genus-CLR]+XGB[genus-CLR]]`, the *same ensemble on
genus features* — the claim stripped of everything else. Over **8 of 8** fusion comparisons the margins run
**−0.0058 to +0.3891**, with one p_site below 0.05 (`log_doc`, 0.006). Rev 1 printed "+0.016 to +0.085", which was
the **middle 6 of 8**: it dropped the maximum (+0.389, `log_chla`, n = 25) and the one negative. The misstatement
made the novelty look smaller, i.e. it strengthened this file's own diagnosis; it is still a number that did not
reproduce.

### 1.2 The design could not detect even its own committed effect

Backing the clustered SE out of each (diff, p_site) pair — SE = |diff| / z(1 − p/2) — over the matched comparisons:
**30 of 32** are usable, the two excluded being `log_doc` vs `rf_clr_tuned` and `log_dic` vs `genus`, where
p_site = 0.000 makes z infinite. Median SE **0.047** (IQR 0.035–0.071). With that SE:

| family | α₁ | z | **MDE80(ΔR²)** |
|---|---|---|---|
| H-M3, m = 16 | 0.00313 | 2.955 | **0.180** |
| H-GEO, m = 8 | 0.00625 | 2.734 | **0.170** |
| uncorrected, m = 1 | 0.05 | 1.960 | **0.133** |

Round 3's committed effect was **0.10**. Its design could not detect 0.10 **even with no multiplicity correction**.

### 1.3 But power is not the binding constraint — mechanism is

Best sequence-level minus best genus-level arm per target on development (TabPFN excluded throughout per
`LEAD_RULING_NO_TABPFN_20261208_rev1`):

| evidence set | n targets | median ΔR² | ≥ 0.10 | ≤ 0 |
|---|---|---|---|---|
| `neon_dev/lodo_cv` | 16 of 16 | **+0.0150** | 1/16 (`ph`, +0.1086) | 6/16 |
| `neon_dev/lodo_x001_cv` | 8 of 8 | **+0.0123** | 0/8 | 2/8 |

Both figures are **best-of-N against best-of-fewer** (of 45 distinct non-superseded `lodo_cv` models, 20 are
sequence-level and 12 genus-level), so they are biased in the novelty's favour, and they are still +0.015. The
review confirmed them robust to the classification boundary: widening the sequence class from 20 arms to 23 changes
neither median nor either count.

To detect +0.015 at the measured median SE needs SE = 0.00395 — **144× the clusters, about 4,759, against the
block's 33**; at m = 1, still **79×**.

**The answer: both failed, and the binding one is mechanism.** At a committed effect of 0.10 the architecture has a
mechanism shortfall (it delivers ~0.015–0.025, measured favourably), which no extra data fixes. Lowered to match
what it delivers, it becomes a power problem no feasible collection closes. **Round 4 must not re-run the round-3
claim with a bigger n**, and proposes no enlargement of any block.

### 1.4 The finding that redirected round 4, and a correction to the round-3 justification

Round 3's committed effect was justified (§3.6(ii)) by "under the cross-release (primer) shift, a change of
representation moved SC R² by +0.16 to +0.34", citing rows `da6407251f37` vs `90a528aaaaf8` / `3e1d2b5b7768`. All
three rows reproduce and **all three are `log_sc`** — the single target of eight where that shift favours the
sequence representation. Across the full tables the sign reverses:

| scheme | n targets | median ΔR² | ≥ 0.10 | ≤ 0 |
|---|---|---|---|---|
| `neon_dev/release_001_to_002_cv` | 8 of 8 | **−0.0082** | 1/8 | 5/8 |
| `neon_dev/release_002_to_001_cv` | 8 of 8 | **−0.1231** | 1/8 | 5/8 |

**Absolute collapse of the round-3 representation, like-for-like.** Only two sequence-level arms —
`V4-Ridge[harmonised-ESV-CLR]` and `V4-XGB[harmonised-ESV-CLR]` — were ever fitted on the cross-release splits
(8 models × 8 targets = 64 rows per direction). Rev 1's table compared best-of-**all** V4/ESV arms on `lodo`
against best-of-**those two** on the shift, which inflated the drop by 0.005–0.053. **This table is restricted to
the same two arms on both sides:**

| target | `lodo` R² (same 2 arms) | `002→001` R² (same 2 arms) | **like-for-like drop** | rev 1 printed |
|---|---|---|---|---|
| log_tp | +0.3107 | −1.3540 | **1.665** | 1.673 |
| log_doc | +0.3536 | −0.2475 | **0.601** | 0.645 |
| log_turb | +0.2119 | −0.3737 | **0.586** | 0.609 |
| do | +0.4339 | −0.0753 | **0.509** | 0.533 |
| log_no3 | +0.2537 | −0.1015 | **0.355** | 0.408 |
| log_tn | +0.1011 | −0.2208 | **0.322** | 0.322* |
| log_sc | +0.7755 | +0.4786 | **0.297** | 0.336 |
| log_chla | +0.2356 | +0.0448 | **0.191** | 0.196 |

\* rev 1 printed 0.372 for `log_tn`, taking `V4-XGB[multi-output]` (0.1516) as the `lodo` side; restricted to the
two arms actually fitted on the shift, the `lodo` side is 0.1011 and the drop is 0.322.

The head-room is therefore **0.19 to 1.67 ΔR²**, not 0.20 to 1.67. §1.3 flagged its own best-of-N bias where the
bias ran against the novelty and rev 1 did not flag it here, where it ran for the argument. Corrected.

The conclusion survives: **under the exact kind of shift England represents, the round-3 novelty is net harmful**,
and the only place in M3's numbers where an effect larger than the design's MDE exists is the transfer collapse
itself. **M3 asks the lead to note** that §3.6(ii) of the stamped round-3 amendment rests on a single target. M3 is
**not** proposing to change it; round 3 is closed and its text stands as written.

---

## 2. R4-A: VIA-E, a vocabulary-invariant assemblage encoder

**The information claim.** Every round-3 arm *indexes the vocabulary*: an ESV-CLR column per window, or a genus
column per taxonomy assignment, so a window the training set never saw contributes nothing. **43.6 % of the
distinct 150-bp windows across the two releases are outside the round-3 development vocabulary** (72,582 of
128,724). VIA-E treats a sample as a weighted set `{(φ_k, π_k)}` with **no per-window parameter at all**.

### 2.1 Model (constants fixed here)

- **φ:** reused unchanged from R3-A — 5-mer profile of the 150-bp window, L1-normalised, PCA-64 fitted once on
  NEON-development ∪ EMP-freshwater windows. **No England sequence entered that fit and none enters anything
  here.** The PCA is applied as a fixed linear map, so out-of-vocabulary windows are projected and **nothing is
  fitted in round 4**. `scripts/train/round4/r4a_prep.py` **raises `SystemExit`** if `pca.npz` or
  `windows150.parquet` fails R3-A prep v2's recorded sha256. *Precision the review asked for:* that is the
  **local** record, not a registry row; row `5da4d464a01e` (`microbe_round3/r3a_prep`, `n_neon_windows` = 72,582)
  corroborates the vocabulary size independently.
- **Encoder:** per-element MLP 64→128→128 (GELU); abundance-weighted pooling to [weighted mean ‖ weighted sd ‖
  attention-weighted mean] (3 × 128); trunk 384→128→128, dropout 0.1. Permutation-invariant.
- **Heads:** one linear layer to **all 16 determinands at once**. Seven of the 16 sit below development R² 0.27;
  round 3 fitted every arm per target.
- **Training:** AdamW, lr 1e-3, weight decay 1e-3, batch 24, ≤ 200 epochs, early stopping patience 20 on 15 % of
  the training **domains** (`splits.inner_validation(unit="domain")`, so early stopping mimics the outer shift).
  Target standardisation uses `nanmean`/`nanstd` over the **fit rows only**.
- **Clustered vocabulary dropout:** each epoch, per sample, every window of a random 30 % of R3-A sequence clusters
  is removed and the sample renormalised. Applied in training batches only, never at validation or test.
- **Cap:** top 4,096 windows per sample by read count, retaining **0.9952** of read mass (recorded per fold;
  median 994 windows per sample, max 9,781).
- **Seeds 0–2.**

### 2.2 Arms — 4 counted, 1 descriptive

| Arm | φ carries | What it switches off |
|---|---|---|
| `viae` | the frozen label-free embedding | — (claim configuration) |
| **`viae_randphi`** | **a frozen random vector, moments matched** | **the sequence information, at equal capacity (0 extra parameters) and identical pooling arithmetic. The decisive ablation.** |
| `viae_vdoff` | the real embedding | clustered vocabulary dropout |
| `viae_single` | the real embedding | the shared trunk (per-target heads) |
| `viae_seqoff` *(NOT counted)* | a free `nn.Embedding` | **Descriptive only.** Adds **8,238,336** free parameters (optimiser total 8,331,153 against 92,817, i.e. 89.8×) and an unseen window does **not** contribute 0 (§0.2). Not usable for attribution, and excluded by name from every comparator pool (§3.1). |

`--arm` is constrained to these five names, so no sixth arm can be run; `viae.ARMS` holds the four counted,
`viae.ARMS_DESCRIPTIVE` the one that is not. **From this revision onward** each fold records `phi_mode` and
`extra_params`; folds fitted before it do not carry them (274 of 274 lack both — re-review C3), so the capacity
claim above is evidenced by the parameter count, not by those fields. `frozen_random_phi` draws the table once
per **seed**, not per fold (identical across a seed's 19 folds, different between seeds — re-review C7), and
matches per-dimension mean and sd only: on the real 128,724 × 64 table, max |Δmean| 5.3e-05 and max |Δsd| 4.0e-05,
the latter 0.49 % of the largest dimension's sd, over 64 of 64 dimensions. Higher moments and each PCA
component's distributional shape are **not** matched (re-review C8); capacity is exactly equal, so this is not a
capacity confound, but any `viae` win over `viae_randphi` must be reported with that qualification.

### 2.3 Code, data and the frozen-glob guard

- Code lives in **`sentinel/models/microbe_r4/`** and **`scripts/train/round4/r4a_*.py`**. Nothing here imports
  `testlook` or `testlook_ea`; nothing under `sentinel/` imports the package, so no England entry point's import
  closure can reach it.
- **The seven NEON globs** (`testlook.FROZEN_GLOBS`), enumerated rather than summarised:
  `sentinel/models/microbe/*.py`, `configs/microbe/*.yaml`, `configs/events/microbe.yaml`,
  **`scripts/train/microbe_*.py`**, `docs/preregistration/microbe_protocol.md`,
  `docs/preregistration/events_microbe_protocol.md`, `docs/preregistration/microbe_split.json`.
  **The eight England globs** (`testlook_ea.FROZEN_GLOBS`): `sentinel/models/microbe/*.py`,
  `configs/microbe/*.yaml`, `scripts/data/download_ea_biofilm.py`, `scripts/data/microbe_ea_partition.py`,
  `docs/preregistration/microbe_ea_protocol.md`, `docs/preregistration/microbe_arch_v2_amendment.md`,
  `docs/preregistration/microbe_arch_v2_deviations_02.md`, `docs/preregistration/microbe_ea_ids.json`.
- **Incident, recorded not quietly fixed (row `7fddec3997e3`).** Rev 1 placed the scripts at
  `scripts/train/microbe_r4_*.py` and claimed they were outside "the guard globs
  `sentinel/models/microbe/*.py`". There are **seven**, and the fourth captures any file whose name begins with
  `microbe_`. Both scripts matched it, moving `testlook.scoring_code_sha256()` from the stamped `20343b04…` to
  `68bea25f…`, so re-verification of the **spent, unrepeatable** NEON look refused. M3 had verified against the
  single glob it had quoted in prose instead of against `FROZEN_GLOBS`.
  - **Remedied and measured.** Both files were moved to `scripts/train/round4/` and renamed, after stopping every
    running fit; the 274 fitted folds were preserved. `testlook.scoring_code_sha256()` is
    `20343b04c74f4d5505e43f753cdba3a73f499aa9cbe3825393de6e11d0e7b7f0`, equal to `TEST_LOOK.json` **and** to
    `FREEZE_microbe.json`; `frozen_files()` equals the stamped `scoring_code_files` **as a set**, not only in
    count; England's hash is unchanged at `6f2c66da…`.
  - **The frozen set did not change size.** The stamped manifest is **68** files = the 7 globs (**43** files) plus
    **25** import-closure files (`sentinel/core/*`, `sentinel/eval/*`, `sentinel/events/*`,
    `sentinel/data/microbe_{geo,wq}.py`, `scripts/eval/microbe_final.py`, `scripts/eval/events_microbe.py`,
    `sentinel/models/chemtox/*`). 68 stamped, 68 now. The "70" and "45" counts in circulation were both
    measurements of the contaminated tree at different scopes — 68 + 2 and 43 + 2. Note for whoever measures next:
    `import_closure()` also returns 43 files, a coincidence of size — `globs == import_closure()` is **False**.
  - **A test now enforces this, so no future file depends on prose.**
    `tests/test_microbe_r4_frozen_globs.py` (**19 tests**, all passing) asserts every round-4 file matches **none** of
    the 15 globs of **both** sets individually, that neither `frozen_files()` contains a round-4 path, that the
    NEON hash equals the stamped value and is not the breach value, that the frozen set equals the stamped manifest
    as a set, and that England's hash is unchanged — with **two positive controls**, one on the incident path
    itself and one that plants a matching file in a temporary tree and confirms the glob expansion catches it.
    Verified to fire on `scripts/train/microbe_r4_dev.py`, `sentinel/models/microbe/r4a.py`,
    `configs/microbe/r4a.yaml` and `scripts/data/microbe_ea_partition.py`.
- **A second "trusts the name instead of checking the registry" defect, found and closed (re-review C1).** `score()`
  split four tokens out of each filename and validated three of them only incidentally — an unknown `scheme` has no
  fold count so `complete` is False; a malformed `seed` raises on `int()`; `fold` is unused. **`arm` was the one
  unguarded axis**, used directly as `model=arm`, with `counted_arm: False` recording the problem rather than
  preventing it. It now **refuses**: an arm outside `ARMS ∪ ARMS_DESCRIPTIVE` aborts the whole scoring run and
  writes nothing. This is the same shape as the glob error — a string treated as evidence of membership in a set,
  when membership is a question only a lookup can answer — and the repair is the same: a lookup against the
  authoritative set, plus a planted negative that proves the lookup runs.
- **Rows:** `design.load_design(with_release_v1=True)` returns `includes_holdout == False` (1,732 rows); both
  scripts `raise SystemExit` if it were ever True; `allow_holdout` is never passed. `microbe_geo.load_dev_targets`
  refuses protected ids. **Review m6 fixed:** the GEO target load no longer sits behind a bare `except Exception`
  that silently continued on 8 targets; it propagates, and the script refuses unless exactly 16 targets load.
- Prep output `/shared/data03/bcheng/microbe_r4/prep/` (0444): 1,732 samples, 128,724 windows, 3,730,522 nonzeros;
  `tokens_kept` 3,765,463 + `tokens_dropped_no_window` 59,259 = 3,824,722, i.e. **1.55 %** carry no harmonised
  window and are dropped, as for every table arm.
- **Registry: 224 rows now exist** under experiment `microbe_round4/r4a_dev`, split `neon_dev/<scheme>_cv`, all
  from a script file. Rev 1 declared this namespace while **0** rows existed, which made §3.2 unverifiable from the
  registry and §7's check vacuous. **Only complete cells are registered**: `--score` refuses to log a
  (scheme, arm, seed) cell whose fold count is below the scheme's (19 for all three), prints it as `INCOMPLETE`,
  and records `folds`, `folds_expected` and `counted_arm` in every row.

---

## 3. The gate, the measurement, and what happens next

### 3.1 DG-R4, unchanged as a decision rule — and already failed

The four conditions stand exactly as rev 1 wrote them, because weakening a gate after seeing it fail is the one
move this round must not make. §0.1 records that (a), (c) and (d) are already failed and (b) is open pending the
new control. **If the remaining measurements confirm this, round 4 ends as a measurement**, written up with its
numbers and the words "not separable at this power" wherever they apply, with the England look unread and no claim
made. M3 commits to that outcome here.

**DG-R4(a), operationalised (review M3).** Rev 1's "the best published comparator of §4" was ambiguous (§4 has six
bullets, two published and four not), named a quantity that did not exist, and borrowed its 0.20 threshold across
metrics. Fixed:

- **Every comparator query names its allow-lists, in code, not in prose** (re-review C1). They are
  `sentinel/models/microbe_r4/comparators.py`: `COMPARATOR_EXPERIMENTS` = (`microbe_phase1_cv`,
  `microbe_arch_v2_cv`); `CANDIDATE_EXPERIMENTS` / `CANDIDATE_EXPERIMENT_PREFIXES` = round-4's own, never a
  comparator, by name **and** by prefix; `NAMED_COMPARATORS` = the (a) model set below; and the oracle namespace,
  excluded by name and by directory both. Every round-4 row now also carries `config["side"] = "candidate"` and
  `config["label_leaking"] = False`, so a query can filter on a **declared** field.
- The comparator set for (a), **named by model**, the same set as the claim bar so gate and bar compose — **ten**
  names, correcting rev 2's nine (re-review C5): `Ridge[genus-CLR]`, `XGB[genus-CLR]`, `RF[genus-CLR]`,
  `Ens[Ridge[genus-CLR]+XGB[genus-CLR]]`, `V4-Ridge[harmonised-ESV-CLR]`, `V4-XGB[harmonised-ESV-CLR]`,
  `WA-PLS[V4 units, sqrt]`, `GlobalMean`, `Ridge[DOY+location]`, **`RF[DOY+location]`**.
  - `RF[DOY+location]` is added because it is the third tier-0 context baseline beside the other two, it **is**
    registered on both directions, and rev 2's §3.2 already measured against it while §3.1 did not name it. Naming
    it keeps §3.2's `do` margin at **−0.3496**; had it been excluded instead, that margin would read −0.3137
    against `Ridge[DOY+location]`. Both are stated so the choice is visible rather than buried.
  - **Of the ten, 7 are registered on both cross-release directions** (`GlobalMean`, `RF[genus-CLR]`,
    `Ridge[DOY+location]`, `Ridge[genus-CLR]`, `V4-Ridge[harmonised-ESV-CLR]`, `V4-XGB[harmonised-ESV-CLR]`,
    `XGB[genus-CLR]`), **plus `RF[DOY+location]` = 8 of the 8 comparator models actually on disk**. **Two are
    named but not yet fitted on either direction:** `Ens[Ridge[genus-CLR]+XGB[genus-CLR]]` and
    `WA-PLS[V4 units, sqrt]`. They are fitted and registered before (a) is evaluated.
- **The 8 GEO determinands have no registered comparator on either cross-release direction (0 of 8; the 64
  comparator rows per direction are 8 models × 8 primary targets).** They are fitted and registered **before** (a)
  is evaluated. Until then **(a) is undefined on half the family** and no gate decision is possible.
- **The ΔR² gate threshold and the Δρ committed effect are separate quantities and neither implies the other.**
  DG-R4(a)'s 0.20 is a development ΔR² on NEON, out-of-fold, grouped by domain; §0.3's 0.20 is a Δρ on England
  clustered by letter group. The numerical coincidence in rev 1 read as a derivation and was not one. The
  development threshold is set at 0.20 ΔR² because it is above the realised NEON design MDE of 0.133–0.180
  (§1.2) — that is its only justification.

**Kill rule, operationalised (review Mo4).** Rev 1's "`viae` − `viae_seqoff` ≤ 0 on both cross-release directions
in every seed" named no aggregate; read literally all 96 differences had to be ≤ 0, so it could never fire.
Replaced: the statistic is the **median over the 16 determinands, per direction, per seed**, computed against
**`viae_randphi`** (not the confounded `seqoff`), and the arm is killed if that median is ≤ 0 on either direction
in any seed, **or if its sign differs between the two directions in any seed** — the direction-inconsistency that
is itself the finding.

### 3.2 Current development state, in full

All figures from 274 fitted folds and the 224 registered rows. `viae_randphi` has no fitted folds yet; its 4 smoke
folds were removed with the smoke directories.

| scheme | arm | seed | folds | mean pooled R² over 16 |
|---|---|---|---|---|
| `lodo` | viae | 0 / 1 / 2 | 19/19 | **+0.0900 / +0.1392 / +0.0927** |
| `lodo` | viae_single | 0 | 19/19 | +0.1139 |
| `lodo` | viae_vdoff | 0 | 19/19 | +0.0826 |
| `lodo` | viae_seqoff *(descr.)* | 0 | 19/19 | +0.0989 |
| `release_001_to_002` | viae | 0 | 19/19 | **−0.1378** |
| `release_001_to_002` | viae_single / vdoff / seqoff | 0 | 19/19 | −0.1164 / −0.1134 / −0.0816 |
| `release_002_to_001` | viae | 0 | 19/19 | **−0.0754** |
| `release_002_to_001` | viae_single / vdoff / seqoff | 0 | 19/19 | −0.0901 / −0.1232 / −0.3004 |

`release_002_to_001` / viae / seed 1 is at 8 of 19 folds and is **not registered**.

**The comparator query, stated exactly (re-review C1).** Rev 2 said "the best registered non-TabPFN comparator on
this split" and applied **no experiment or model allow-list**. Once R4-A's own 224 rows were registered — same
workstream, same `metric`, same `neon_dev/*_cv` splits — that query began returning **a VIA-E arm as the "best
comparator" on 9 of 16 determinands**: `viae_seqoff` on six (`log_ca`, `log_cl`, `log_dic`, `log_nh4`, `log_so4`,
`log_uv254`), `viae_single` on two (`do_sat`, `log_tp`), `viae_vdoff` on one (`ph`). **Six of those are
`viae_seqoff`, the arm §2.2 demotes as "not usable for attribution".** An arm cannot be excluded from attribution
in §2.2 and be the yardstick in §3.2. Directory and experiment separation cannot fix this — those rows are
legitimately in `dev/` and in `r4a_dev` — so the fix is the named allow-list of §3.1.

**All figures below are computed through `comparators.best_per_target(..., named_only=True)`**, i.e. restricted to
`COMPARATOR_EXPERIMENTS` and the ten `NAMED_COMPARATORS`, with round-4's own arms, the oracle and TabPFN excluded
by name.

`release_001_to_002`, `viae`, seed 0 — **8 of 16 determinands have an allow-listed comparator; behind on 7 of
those 8**:

| target | VIA-E | best allow-listed comparator | margin |
|---|---|---|---|
| log_sc | −0.0079 | +0.5387 `V4-Ridge[harmonised-ESV-CLR]` | **−0.5466** |
| do | −0.1523 | +0.1973 `RF[DOY+location]` | **−0.3496** |
| log_no3 | −0.1932 | +0.1205 `Ridge[DOY+location]` | **−0.3137** |
| log_tn | −0.1100 | +0.1518 `V4-Ridge[harmonised-ESV-CLR]` | **−0.2618** |
| log_doc | −0.0374 | +0.1962 `Ridge[DOY+location]` | **−0.2336** |
| log_turb | −0.5205 | −0.3510 `V4-XGB[harmonised-ESV-CLR]` | **−0.1696** |
| log_chla | −0.1013 | +0.0334 `Ridge[genus-CLR]` | **−0.1346** |
| log_tp | −0.2506 | −0.2527 `Ridge[genus-CLR]` | **+0.0021** |

`release_002_to_001`, `viae`, seed 0 — **8 of 16 have one; behind on 8 of 8**: `log_doc` −0.3188, `log_no3`
−0.2182, `log_tp` −0.1787, `do` −0.1643, `log_tn` −0.1639, `log_chla` −0.0818, `log_sc` −0.0677, `log_turb`
−0.0225.

**`log_tp` is the one figure that moves with the filter, and it is the one target where VIA-E was not behind.**
Under the allow-listed query it is **+0.0021** against `Ridge[genus-CLR]`. Under rev 2's unfiltered query the best
entry is `viae_single` at −0.2469, giving **−0.004** — a sign flip produced entirely by comparing the candidate
against its own ablation. The allow-listed value is the correct one; rev 2 did not say which filter it used, which
is the defect. **The "behind on 7 of 8 / 8 of 8" headlines hold under either reading.**

### 3.3 The oracle bound — specification (stamped as a specification; **may not run** until its guard is reviewed)

**Status, per the lead ruling of 2026-12-15.** This section is a *specification*. **No oracle code exists** and the
oracle **may not run** until its guard is built, pinned and independently reviewed as its own artefact, on the
route M1's counts guard took. Rev 2 called the instrument "descriptive **by construction**", which names a property
of an artefact that does not exist; that was an undertaking, not a guard. The three defects the re-review found are
fixed below, so that a guard reviewer can judge compliance against something specific rather than against prose.

**(1) The model family, by name.** The oracle is fitted over **exactly** the ten `NAMED_COMPARATORS` of §3.1, no
more and no fewer. Rev 2 claimed it "bounds what **any** vocabulary-invariant model could achieve". **That is
withdrawn.** An oracle fitted over the comparator family bounds **that family's label-supervised ceiling** and
nothing else. It is **not** an information-theoretic bound and it does **not** constrain a model of a different
class — a set encoder could in principle exceed a label-supervised genus-table ridge. Every statement of the result
says "the comparator family's label-supervised ceiling", never "any model".

**(2) What "with target-release labels" does, operationally.** The ambiguity rev 2 left — refitting on
target-release rows *inside the training fold* versus fitting on the *scored* rows — is resolved explicitly,
because the two differ by a great deal:

> **The oracle refits each comparator on the target-release rows of the training domains of the same fold, and is
> scored out-of-fold on the held-out domain, exactly as every other arm.** The fold definitions are
> `splits.release_out(...)` unchanged. **The scored rows never enter any fit.** It is therefore an *out-of-fold*
> quantity whose only privilege is seeing target-release labels during training, which no legitimate model may do
> — not an in-sample ceiling.

**(3) The quantity bounded, as a formula.** The gate quantity is a **margin**; the oracle yields an **absolute**
out-of-fold R². Rev 2's "if the oracle bound is itself below the bar, no architecture can clear it" compared an
absolute ceiling against a margin threshold and **does not follow**. It is withdrawn and replaced by the valid
form, per determinand *t* and direction *d*:

> **`margin_bound(t, d) = oracle(t, d) − best_comparator(t, d)`**, where `best_comparator` is
> `comparators.best_per_target(..., named_only=True)` on that direction. The inference is:
> **if `margin_bound(t, d) < 0.20`, then no model of the comparator family can clear DG-R4(a) on (t, d)** — and
> that determinand closes with a published bound rather than a null. If `margin_bound(t, d)` is far above 0.20,
> the gap is addressable and round 4 has somewhere to go.

**(4) Namespace — the guard's required properties, named here and not only in the implementation plan.** All four
are already declared as constants in `sentinel/models/microbe_r4/comparators.py`:

| property | value |
|---|---|
| experiment | `microbe_round4/r4a_oracle` — distinct from `r4a_dev` |
| output directory | `/shared/data03/bcheng/microbe_r4/oracle/` — **outside** the `dev/*.npz` glob `score()` reads |
| arm-name prefix | `oracle_` |
| mandatory row flag | `label_leaking: True` on **every** row, with `side: "oracle"` |
| splits | `neon_dev/<scheme>_cv` only; never an `M3E/` or `ea_england` prefix |

**(5) How "never a claim" is enforced, in code and in tests** — not asserted:

- **Excluded from every comparator pool by name *and* by directory both.** `comparators.is_oracle()` refuses a row
  on its experiment **or** its arm-name prefix; `comparators.eligible()` refuses it on either, and also refuses
  anything outside `COMPARATOR_EXPERIMENTS`.
- **`score()` refuses an arm outside `ARMS ∪ ARMS_DESCRIPTIVE`** and writes nothing at all — the single unguarded
  axis of the filename, now closed.
- **Excluded from the freeze candidate by name.** The 23-name `PARITY` allow-list in
  `scripts/eval/microbe_freeze_candidate_v2.py` is the declared barrier and is asserted by name. The *second*
  barrier — that `registry_table()` requires `config["model"]` while `score()` writes `config["arm"]`, so all 224
  rows drop, 0 of 90 entries — is a **field-name mismatch, not a decision**, and would vanish silently if anyone
  tidied the key. That file is covered by live NEON code pin `a8b9de129914`, so M3 does not edit it; the exclusion
  is instead asserted **by name** in the test below, which survives such a rename.
- **Tests** (`tests/test_microbe_r4_frozen_globs.py`, 19 passing): a planted unknown arm makes `score()` refuse and
  write no scores file (the positive control — this is the promoted form of the `oracle_label_leaking` probe that
  found the defect); known arms still score; every arm in `ALL_ARMS` is refused as a comparator; an oracle row is
  refused via its experiment **and** via its arm name; no oracle row or directory exists yet; and no round-4 arm
  reaches `PARITY`.

**Cost.** It reuses the registered comparator fits and the existing folds; it is inside the §5 budget.

### 3.4 If the gate were ever passed: item 5 in full

A gate pass would bring the lead a **separate** authorisation request. Item 5 of
`microbe_round3_lead_determination_england_hold_20261215.md` requires **seven** things, in order — enumerated here
exactly, which rev 1 did not do:

1. a new stamped amendment **that leaves the committed effects as stamped**. **Ruled 2026-12-15: stricter does NOT
   satisfy "as stamped".** "As stamped" means the stamped rule, and a stricter rule is a different rule even when
   it can only reduce false positives. So this file does **not** comply with item 5(i), and does not claim to:
   D4-1 and the committed-effect raise are **permitted declared deviations** — permitted because neither can
   manufacture a claim — **not compliance**. M3 asked rather than asserted, which is what made the ruling
   possible, and the asking stands in the record (§0.4).
2. a fresh binding MDE on then-current models, computed **before any England read**;
3. the §5 build;
4. the ids freeze;
5. the label-free ICC bound;
6. the EA freeze;
7. its independent review.

**This file authorises none of them.**

---

## 4. Comparators (published; same data, splits, preprocessing and budget)

Every comparator is fitted on the same rows, folds, 150-bp windows and seed rule as R4-A, with the same wall-clock
budget per fold. Row counts per fold are logged for all.

- **Published inverse family:** WA-PLS[V4] (ter Braak & Juggins 1993).
- **Published method for this task:** the Warren et al. 2026 recipe at its published hyperparameters, in both genus
  versions fixed by round-3 amendment §4.3–§4.4.
- **Matched-architecture table arms** (the comparators that bind): `Ridge[genus-CLR]`, `XGB[genus-CLR]`,
  `RF[genus-CLR]`, `Ens[Ridge[genus-CLR]+XGB[genus-CLR]]`, and the round-3 V4/ESV arms — the round-3 candidate is
  itself a round-4 comparator.
- **Same-information controls from R3-A:** `V4-XGB-nn` / `V4-Ridge-nn` (OOV windows reassigned label-free to the
  nearest development window by ungapped Hamming) and `SeqBin-XGB` (256 k-means bins of φ).
- **Tier-0:** GlobalMean and Ridge[DOY] (England has no coordinates).
- **Matched ensemble control (X8):** `Ens[V4-Ridge-nn + V4-XGB-nn]`.

**No TabPFN anywhere, in any role, not as a yardstick** (`LEAD_RULING_NO_TABPFN_20261208_rev1`, deviations 06).
Denominators, since this has now been miscounted five times by four parties including M3 twice:

- `FREEZE_microbe.json` contains the string `tabpfn` on **8** lines; **0 of 8** is a comparator, baseline,
  reference role or yardstick. They are: one path in the frozen **file list**
  (`sentinel/models/chemtox/tabpfn_model.py`, reached through another workstream's import closure — which means the
  microbe NEON scoring hash depends on a chemtox file, a fragility worth a separate look), two `governing_sha256`
  entries for the rulings that **exclude** TabPFN, four `stamp_rows` entries for that exclusion, and the
  `label_text` declaring it. `model.comparators` (7 names), `model.pass_refs` (8 × 4 = 32),
  `model_geo.pass_refs` (8 × 2 = 16) and `model_geo.strongest_simple_baseline` (8 of 8) contain none.
- The live freeze carries `xgb_v4clr_context` for `log_doc` (0.3976, row `586c2a675664`) and `log_no3` (0.2625,
  row `03fbcb8e02a0`), and `xgb_clr_tuned` for `log_cl` (0.2096, row `b0cf60448878`).
- **The superseded round-3 §4.1 table prints TabPFN on 3 lines, not 2** — `log_doc | P | tabpfn_v4clr`,
  `log_no3 / TON | P | tabpfn_clr`, **and `log_cl | G | tabpfn_clr (0.209)`**. Rev 1 named only the two P-family
  ones. Deviations 06 (row `7288aa7bf8bf`, `n_targets_changed` 2.0, `extra.changed == ["P:log_doc","P:log_no3"]`)
  changed the two whose baseline the removal actually moved; the live freeze is clean for all three.
- Round-4 code: **0** TabPFN references in 5 of 5 files.
- **"Round 4 reads the live freeze, never that table" is an undertaking, not yet code** — no round-4 comparator
  script exists, so nothing yet reads `FREEZE_microbe.json`. Restated as an undertaking, per the review.

---

## 5. Compute budget, re-measured

**GPU.** 2080 Ti class, through `sentinel/core/gpu.py` with `--min-free-mb 4000`, segments ≤ 2 h, chunked and
resumable at (scheme, arm, seed, fold). **Never GPU 2**, which is *structurally* excluded: the lead's hard cap
`sentinel_runs/.gpu_locks/ALLOWED` is `0,1,3,4,5,6,7,8,9` and `--prefer` is a preference that cannot widen it.
Cards 0, 1, 3, 6, 7 are M3's convention, not an enforcement.

Rev 1 declared "median ≈ 15 s, ≈ 3.5 GPU-h, ≤ 5.0 total" against in-flight evidence that already contradicted it.
Re-measured from `info.fit_s` over the **274** units on disk:

| | rev 1 declared | **measured** |
|---|---|---|
| min / median / mean / max | 5 s / ≈15 s / — / 50 s | **3.4 s / 29.4 s / 38.1 s / 171.8 s** |
| consumed so far (274 units) | — | **2.90 GPU-h** |

| item | units | **GPU-h at the measured mean** |
|---|---|---|
| 4 counted arms × 3 schemes × 3 seeds × 19 folds | 684 | **7.24** (5.58 at the median) |
| `viae_seqoff`, descriptive, already largely fitted | 171 | 1.81 |
| oracle bound (§3.3) and the GEO comparators, on GPU where applicable | — | 1.0 |
| **total GPU** | | **≤ 10.0** |

**CPU.** **≤ 20 h**, one bound, at 4 threads per process, `nice 10`, ≤ 5 concurrent: the published comparators on
the three schemes (≈ 12 h, the Warren searches sized on one determinand before the rest), the nn/SeqBin featurisers
(≈ 4 h), scoring and tables (≈ 2 h), headroom 2 h. Rev 1 declared ≤ 20 h and then set its kill rule at 25 CPU-h;
there is now one number.

**Disk.** Measured, not estimated: prep **61 MB**, 274 prediction files **4.2 MB** → ≈ **11 MB** at 684 units, so
≈ **0.1 GB** total under `/shared/data03/bcheng/microbe_r4/`. Rev 1 said "≈ 1.2 GB … measured", ~17× the
measurement. Nothing is written to `/`. **The project constraint is at least 65 GB of free disk on `/`** (83 GB
free, 98 % used) — rev 1 wrote "65 GB of RAM", which misstates a hard constraint in a way that invites applying it
to the wrong resource.

**Kill rules.** Any one stops R4-A: DG-R4 confirmed failed after the §3.1 measurements; the budget is exceeded
(10 GPU-h or 20 CPU-h); any England prefix (`M3E/`, `ea_england`, `microbe_ea_test`) is touched; or the §3.1
`viae` − `viae_randphi` median rule fires.

---

## 6. What this file does and does not do

- It does **not** authorise any test look, on any block, nor any England read, computation or file. There is no
  conditional and no automatic trigger.
- It does **not** create, enlarge or reserve a block, and proposes no new data acquisition.
- It does **not** release any architecture-v2 guard key and is not scanned by `stamp.py`.
- It changes **two** stamped quantities, both declared in §0.4 and both strictly more conservative: the
  descriptive-outright `r` (0.8 → 0.5, deviation **D4-1**) and the committed effect (0.10 → 0.20). Rev 1 denied
  changing any power rule while changing one; that denial is withdrawn. **Nothing else** — no estimand, α, family,
  split or scorer — is changed, and no round-3 evaluation is re-run or re-scored.
- It contains no "state of the art" or "first in class" wording, and round 4 will contain none.

## 7. What the lead can check

- **`testlook.scoring_code_sha256()` equals `20343b04c74f4d5505e43f753cdba3a73f499aa9cbe3825393de6e11d0e7b7f0`**,
  the freeze's and `TEST_LOOK.json`'s value, and `frozen_files()` equals the stamped 68-file `scoring_code_files`
  as a set. (Rev 1's bullet checked that `sentinel/models/microbe/` was unchanged, which was true and did not test
  the thing that broke.)
- `pytest tests/test_microbe_r4_frozen_globs.py` — **19 tests**, none skipped, including **three** positive
  controls: the incident path under `fnmatch`, a planted matching file in a throw-away tree, and a planted
  unknown arm that must make `score()` refuse and write no scores file.
- §0.3's table reproduces from the dev02 §0 formula; its `m = 8, r = 0.8` column equals the stamped
  0.09 / 0.12 / 0.17 / 0.23.
- §0.1's gate figures reproduce from the 224 `microbe_round4/r4a_dev` rows and from
  `/shared/data03/bcheng/microbe_r4/dev/scores.json`.
- §1's rows exist with the quoted values: `5f58860104db`, `c92c5b920e4a`, `a6053a974623`, `bacdf55cdcd1`,
  `7288aa7bf8bf`, and `da6407251f37` / `90a528aaaaf8` / `3e1d2b5b7768` (all three `log_sc`).
- **§3.2's per-target margins reproduce only through the named allow-list**, i.e.
  `comparators.best_per_target(REG, split, named_only=True)`. Without it the query returns a VIA-E arm on 9 of 16
  determinands and `log_tp` flips sign (+0.0021 → −0.004). Every comparator figure in this file states its filter.
- **No `microbe_round4/r4a_oracle` row and no `/shared/data03/bcheng/microbe_r4/oracle/` directory exists**, and
  the tests assert both.
- Every `microbe_round4/*` row carries a `neon_dev/` split, `folds == folds_expected`, and
  `side: "candidate"` with `label_leaking: False` on rows written from this revision onward.
- `M3_test/` holds exactly three files, all 0444, at 09:53:52Z / 11:49:37Z / 12:03:41Z; no `M3E_test` exists.
