# M3 SENTINEL-Microbe, round 3: lead stamp and rulings on deviations file 03 (2026-12-08)

**What is stamped.** `docs/preregistration/microbe_round3_deviations_03.md`, sha256 `60cfae4f59fd24cfd74b02dfa8fa31dc03b679bf7ddfc02a75f18bf2f38abce9`. The lead read it in full on 2026-12-08.

**What existed when it was ruled.** No R3-A number of any kind, and no England label.

## Rulings

**DG-1. Deviations file 03 is accepted.**
- **§2, the nested cross-fit.** It replaces a shortcut that would leak the held-out domain into the residual targets.
- **§3, the aggregation.**
  - DG-A (a) passes on the mean over the 9 (draw, seed) pairs of R3-A minus V4-XGB-nn, at ≥ 0.02, with every pair reported.
  - DG-A (b) passes on the mean over seeds, at ≥ −0.01.
  - Both are fixed here, before any number, where the amendment was silent. No threshold changes.

**DG-2. Amendment §3.8 is counted in six-thread job-hours.**

The texts:
- §3.8 plans R3-A's CPU as "≈ 30 h, at ≤ 6 threads per job".
- The kill rule's "35 CPU-h" is in the same unit. Read as core-hours, it would contradict §3.8's own estimate.

The rule:
- Each R3-A job counts its CPU time (user + sys) divided by 6.
- The R3-A total is the sum of these over every R3-A job.
- Each job records its user + sys, its thread count and its wall time.
- GPU time is counted as card-hold time against the 2 GPU-h.

**Why this unit.** It measures CPU time rather than wall time, so host contention does not count against the method. It keeps the budget's meaning independent of the lead's 12-08 host cap of 4 threads. It is the unit that M5's amendment states explicitly ("six-thread job-hours").

**DG-3. Size everything before any R3-A compute runs.**
- §3.8 requires the classifier genus and the Warren recipe to be "sized before they run". Size them now.
- Report to the lead the projected R3-A total in the DG-2 unit: embeddings and clusters, nearest-neighbour reassignment, SeqBin and the -nn tables, DG-A, the classifier genus and the Warren recipe.
- If the projection exceeds 35, no R3-A compute starts until the lead rules on the options.
- The kill rule itself is unchanged: R3-A stops if the counted total reaches 35.
