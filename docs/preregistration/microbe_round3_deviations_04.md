# M3 SENTINEL-Microbe — round-3 deviations file 04: R3-A after its failed code review (disclosures and fixes)

**Date:** 2026-12-08. **Author:** M3.

**Authority:**
- the independent R3-A code review of 2026-12-08, verdict **FAIL**
  (`docs/preregistration/reviews/microbe_r3a_code_review_20261208.md`);
- the lead's rulings of the same day.

**Status:** proposed. It takes effect with the lead's stamp, a lead-written `microbe/prereg_snapshot` row that maps
this path to this file's sha256. It is stamped **before DG-A runs**. Once stamped it is never edited.

**What had been seen.** No R3-A number of any kind and no England label. Only the label-free prep (v1, pin
`742af654ad9f`) had run.

## 1. Disclosures the review asked for

- **N1 — the PCA and the clusters are fitted once, transductively, on all development windows.**
  - The 5-mer PCA-64 and the ≤ 4-mismatch clusters are fitted once on every NEON-development window, plus EMP for
    the PCA.
  - In DG-A they therefore contain each held-out domain's own windows.
  - The fit is label-free. Measured by the reviewer, a held-out domain's windows are 0.1–2.7 % of the fit set and
    carry 0.1–3.4 % of that domain's reads.
  - Nothing label-derived enters, and the England fit is unaffected.
- **N2 — the residual targets inside the s-selection CV are not re-nested.**
  - g_θ fitted on inner folds i ≠ j uses residuals from inner anchors that saw fold j's labels.
  - This stays inside the outer training rows; the held-out domain is never involved.
  - The likely effect is a slightly optimistic choice of s.
  - Deviations 03 §2.6 fixes only the anchor term of the criterion. That stays as it is.
- **N3 — T = 8.**
  - g_θ predicts the family's 8 NEON targets (T = 8) in DG-A, as amendment §3.4 requires.
  - **The England R3-A fit uses the same T = 8**, so DG-A validates the configuration that is shipped. The England
    heads (dev02 §4.2) are read from those 8 outputs.

## 2. Readings and implementation choices, fixed before any number

- **VD rate (review F12).** Each (sample, cluster) is removed independently with probability 0.30, in each epoch.
  - Amendment §3.2's "a random 30 % of clusters" is read as this Bernoulli rate, as pin `742af654ad9f` already did.
  - For a sample with n clusters present, the share of them that is removed has a standard deviation of √(0.21 / n),
    for example 2.6 points at n = 300.
  - DG-A's removal from the training folds (§3.4) stays an exact 30 % of the clusters in each draw.
- **VD draw (review F2).** The mask is a counter-based hash of (seed, epoch, sample row, cluster).
  - It is evaluated only for the clusters present in a batch, and it equals the full draw exactly, which a test
    proves. Only the speed changes, not the mathematics.
  - It replaces the pseudo-random generator of pin `742af654ad9f`. Both draws are Bernoulli(0.30), and no number had
    been computed with either.
- **Feature caches (review F1).**
  - `baselines.v4_tokens` replaces its one entry when the design changes, which frees the old V4 table.
    `features._all_genus_counts` keys on the table's address and length, so a new table of the same length can be
    given the freed table's counts. DG-A's `red` and `nn_design` have the same token count.
  - R3-A code clears every id-keyed cache of the NEON featurisers whenever the design object changes, or when the V4
    cache holds another design's entry. It also holds the current design, so its tables cannot be freed while in use.
  - The NEON modules are not edited.
  - A test runs nine DG-A units back to back through the public `run_unit` and checks every anchor and V4-XGB-nn
    output against a cold recomputation from the same fitted states. That test fails on pin `742af654ad9f`.
- **DG-A part (b) anchors (review F9).** The pre-fitted M\* states of domain g are used only if their recorded
  training rows equal DG-A's outer training rows, by order hash and count.
- **Stamps.** The DG-A driver refuses unless deviations 03 and this file both carry the lead's stamp at their
  current sha256.
- **Prep v2 (review F15).** The prep code changed (versioned, write-once, registered record), so the label-free prep
  re-runs into `sentinel_runs/microbe/r3a/prep/v2/`. Version v1, written under pin `742af654ad9f`, is superseded for
  that reason. Its three outputs are expected to be byte-identical, and the v2 record shows whether they are.
- **Gate (a) reporting (review F8; no threshold change).** The gate (a) row also reports:
  - the anchor-only Spearman per (draw, seed) pair;
  - R3-A minus the anchor;
  - the share of units with s = 0.

  The anchor is an ensemble and V4-XGB-nn is a single model, so part of the 0.02 margin can come from ensembling
  alone. The lead may rule how the gate is read; the stamped rule is unchanged.
- **Fixed target set (review F13).** Both arms average over the same 8 targets. A missing value in either arm
  stops the computation; no target is dropped silently.

## 3. Compute (DG-3)

DG-A is re-sized with the measured MLP cost before any DG-A compute; see the projection sent to the lead. If the
projection exceeds 35 six-thread job-hours, nothing starts until the lead rules.

## 4. What the lead can check

- `tests/test_microbe_r3_dga.py::test_f1_back_to_back_units_equal_a_cold_recomputation`
- `tests/test_microbe_r3_residual.py::test_f2_the_vd_mask_over_present_clusters_equals_the_full_draw`
- `tests/test_microbe_r3_residual.py::test_f12_vd_removes_each_cluster_independently_at_rate_030`
- the F8 fields of a gate (a) row.
