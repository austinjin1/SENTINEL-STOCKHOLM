# M3 SENTINEL-Microbe — round-3 deviations file 03: DG-A residual targets by a nested cross-fit

**Date:** 2026-12-08. **Author:** M3. **Authority:** the lead's approval of 2026-12-08 of the nested design, which M3
proposed after finding a leak in the stated shortcut.

**Status:** proposed. It takes effect with the lead's stamp: a lead-written `microbe/prereg_snapshot` row that maps
this path to this file's sha256. It is stamped **before DG-A runs**. Once stamped it is never edited.

**What had been seen when it was written.** No R3-A number of any kind and no England label. DG-A has not run. The R3-A
code is not yet reviewed (ruling M6).

## 1. What the amendment says, and the leak

- **Training targets (amendment §3.2).** "The anchor's development-LODO out-of-fold residuals on its family's
  targets, standardised per target on the training fold."
- **DG-A (a) (§3.4).** On `lodo`, for each held-out domain g and draw seed 0–2, a random 30 % of clusters is removed
  from the training folds. The anchor and every table comparator are refitted on the reduced vocabulary. R3-A must
  beat V4-XGB-nn by 0.02 in mean pooled Spearman.
- **The leak.** The development-LODO out-of-fold residual of a training row in domain h comes from the anchor fitted
  on every domain except h, and that anchor saw domain g's labels. Residual targets taken from it would carry the
  held-out domain's labels into the residual that is then scored on g.

## 2. The change (approved by the lead on 2026-12-08)

1. **Nested cross-fit.** For each outer held-out domain g and draw d, the residual's training targets are the
   anchor's out-of-fold residuals from a **domain-grouped 5-fold cross-fit inside the outer training rows**, on the
   reduced vocabulary of that draw.
2. **The held-out outer domain never enters any inner anchor fit.** A unit test fails if it does.
3. **The inner anchor recipe** is exactly the anchor's recipe: `ridge_v4clr` + `xgb_v4clr`, `baselines.DEFAULTS`, the
   same features and descriptors. XGB runs at **seed 0** for the inner fits (the targets).
4. **The outer anchor** of g, whose prediction R3-A adds to, keeps the full recipe: ridge plus XGB at seeds 0–2, with
   the R3-A seed s paired with XGB seed s.
5. **DG-A (b)** uses the same nested targets, with no removal. Its outer anchors are the NEON pre-fit's per-domain
   M\* states on the `timeout` route, which have exactly these training rows.
6. **The bound s** is chosen, as stamped, by 5-fold inner CV grouped by domain on the outer training rows. The
   anchor term of the criterion is the inner cross-fit prediction.
7. **The final England model is unchanged** (§3.2). Its residual targets are the development-LODO out-of-fold
   residuals on all NEON development rows. No England row enters them, so there is no leak there.

## 3. Statistics fixed here (the amendment did not state the aggregation)

- **DG-A (a).** For each (draw d, seed s), compute the mean over the 8 primary targets of the pooled Spearman over
  the 19 held-out domains, for R3-A and for V4-XGB-nn. The gate passes when the **mean over the 9 (d, s) pairs** of
  R3-A minus V4-XGB-nn is **≥ 0.02**. Every pair is reported.
- **DG-A (b).** For each seed, compute the mean over the 8 primary targets of the pooled R² of anchor + residual and
  of the anchor. The gate passes when the mean over seeds of the difference is **≥ −0.01**.
- No threshold changes.

## 4. Cost (CPU time recorded as user + sys for every job)

- **XGB fits.** About 551 `xgb_v4clr` fits:
  - (a): 19 domains × 3 draws × (5 inner + 3 outer);
  - (b): 19 × 5 inner.

  At about 100 s each (4 threads; pre-fit manifests: 79–84 s at 6 threads), that is about 15 CPU-h.
- **Ridge fits:** under 1 CPU-h.
- **Residual MLPs:** 1,368 small fits, about 2–5 CPU-h.
- **DG-A total:** about 18–21 CPU-h, against about 10 in §3.8. The lead accepted about 5 CPU-h over. The rest is
  stated here for the lead.
- **R3-A as a whole against the kill rule (35 CPU-h, §3.8):**
  - embeddings and clusters, 1–2 h;
  - nearest-neighbour reassignment, about 1 h;
  - SeqBin and the -nn tables, 6–8 h;
  - DG-A, 18–21 h.

  That is about 26–32 CPU-h before the classifier genus and the Warren recipe, which §3.8 sizes separately and which
  also serve H3.
- **If the running total reaches 35 CPU-h,** R3-A stops under its kill rule and is reported as stopped.

## 5. What the lead can check

- §2.2 against `tests/test_microbe_r3_dga.py::test_the_outer_domain_never_enters_an_inner_fit`.
- §3 is the only aggregation used by `sentinel/models/microbe_r3/dga.py`.
- The CPU time of each DG-A job is in `TRAINING_LOG.md` and in the DG-A results file.
