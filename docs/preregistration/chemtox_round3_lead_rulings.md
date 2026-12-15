# M4 SENTINEL-Toxin round-3 amendment: lead stamp and rulings (2026-12-07)

**What is stamped.** `docs/preregistration/chemtox_round3_amendment.md`, sha256
`e37a1d32d7a93b7dcf6aca85e6bc4323ae464427e97b6aedfcbbd3b9b67ae3bc`.

**How it was checked.**
- The lead read it in full on 2026-12-07.
- All 15 entries pinned in its §12 were re-hashed by the lead, and all match.

**What governs.** This file is read together with:
- the amendment;
- `docs/plans/round3/LEAD_RULINGS_ROUND3_20261207.md` (part 1);
- `docs/plans/round3/LEAD_RULINGS_ROUND3_20261207_part2.md` (part 2).

Where this file differs from the amendment, this file wins.

## Rulings attached to the stamp

**S1. Route (part 2, FIC.1): SOTA, fixed now.** Published methods exist for the task, so:
- the strongest published method is TRIDENT-2, retrained from source;
- `gpboost_published` and the Viljanen 2023 factorisation machine (for P2) are published comparators.

P1's *method* novelty, an interval likelihood with ordering by construction, rests on the D9 code finding of
amendment §2.

**S2. Label rule.** A §15.1 label for P1 on T7 or T8, or for P2 on T8, requires **all** of the following:

| # | Condition |
|---|---|
| (a) | The frozen draw's realised icc-1.0 MDE is ≤ 0.05. Otherwise the block is descriptive. |
| (b) | On the balanced primary estimand, the seed-mean paired improvement has a 95 % CI excluding 0 after Holm against **each** designated comparator: TRIDENT-2-retrained **and** R2-with-intervals on T7. On T8, those two plus the GBM with genus/family one-hots, and the Viljanen factorisation machine for P2. |
| (c) | Each of seeds 0, 1 and 2 is individually better (point estimate), so the gain holds in ≥ 3 seeds. |
| (d) | The CI excludes 0 under **both** clusterings, hold-out unit and `reference_number`, as the amendment declares. This is the conservative reading. |
| (e) | The natural row-weighted estimand has the same sign. It need not be significant. |
| (f) | The matched baseline-only ensemble control (X8) is reported whenever an ensemble is credited. |

**S3. Strict isolation between tracks.** T7's training side contains T8 block rows, and T8's contains T7 block rows.
That is admissible only because each track is a separate experiment:
- Every fitted object of a track is fit only on that track's training side. This covers model weights, selected
  configurations, early-stopping points, scalers, encoders, imputations, ensembles and stacking weights.
- No fitted object, and no selection outcome, is shared or reused across T7 and T8. That includes "the config chosen
  for T7".
- Label-free features may be shared: fingerprints, RDKit descriptors, and frozen external embeddings that were never
  trained on our labels.
- The runner asserts per fold that the scored track's block ids are absent from every row used to fit or select
  anything for that track.

**S4. TRIDENT-2 retrain.**
- It starts only from label-free pretrained components. There is no initialisation from any toxicity-trained weights,
  whether TRIDENT-1, TRIDENT-2 or our own.
- It runs per track, on the same training side as P1.
- Its tuning budget is pre-declared, stays within the 44 GPU-h cap, and is recorded.
- Its released weights are never scored on our blocks.

**S5. Pre-fit addendum (gate).** No fit of P1, P2, the ablations or the round-3 comparators happens until all of
the following are done:
1. The workstream writes `docs/preregistration/chemtox_round3_addendum_01.md`, pinning:
   - the P1/P2 module and its tests;
   - the round-3 selection driver;
   - the `ecotox_aquatic_v2` builder, with its counted sensitivity report;
   - the D3 censored loader;
   - the frozen T7/T8 block parquets and `BLOCKS.json`.
2. An independent reviewer checks:
   - the P1 module against amendment §1 and §4;
   - the block builder against §7;
   - the per-fold auxiliary counts (GF-8).
3. The lead stamps the addendum after reading that review.

If `ecotox_aquatic_v2` changes any count in amendment §5, the amendment is re-issued, never edited.

**S6. Erratum.** The "M5-X lesson" sentence in amendment §3 rests on a premise that part 2 D2 corrects. The parity
rule it supports stands unchanged.

**S7. Confirmations.**
- Kill rules 1–6 (§9) and the forking-path controls GF-1 to GF-8 (§10) are confirmed.
- The C2 directional prediction GF-4 is on the record.

**S8. Compute.**
- P1: cap 44 GPU-h. P2: +12 GPU-h.
- Home GPUs 4 and 5.
- No job longer than 2 h, with no exception.
- At most 4 concurrent CPU jobs of 6 threads each.

**S9. What this stamp unlocks.**
- **Once S5 is done:** pool-validation work on the round-3 training sides.
- **Not unlocked:**
  - no access to block labels;
  - no look;
  - no change to the arch-v2 round. T1/T6a/T6b stay descriptive under F1.
