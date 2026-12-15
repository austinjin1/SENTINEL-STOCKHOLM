# M4 SENTINEL-Toxin: lead stamp and rulings on amendment re-issue 01 (2026-12-07)

**What is stamped.** `docs/preregistration/chemtox_round3_amendment_reissue_01.md`, sha256 `55fabcebea46e858…`. The
lead read it in full on 2026-12-07.

**What governs.** Where they differ, the re-issue governs the stamped amendment (`e37a1d32…`), and this file governs
the re-issue.

## Rulings

**R1. The A2 disclosure is accepted, and T7 and T8 stay label-eligible.**
- **What happened.** Block label values (83,942 block ids) entered six aggregate counts per key, computed to compare
  bracket definitions. Nothing per-row was stored, fitted or inspected, and no block was changed.
- **The test that matters was passed.** The key choice is reproduced, by the same margin, on each track's training
  side alone, with block rows removed first. The definition rests on ECOTOX's schema, and no estimate, selection or
  test metric depends on the exposed aggregates.
- **Conditions:**
  - Any T7 or T8 result carries this sentence: *"Before the look, aggregate bracket-consistency counts were computed
    over all rows including block rows (2026-12-07); the bracket definition was re-confirmed on training rows only; no
    block value was used in any model, selection or block definition."*
  - The `block_safe` guard of `ladder_data.round3_universe` is mandatory. It refuses block rows unless
    `purpose="look"`, it is pinned in addendum 03, and it has a test.

**R2. The bracket key is accepted** (§2): `test_id` + `effect_norm` + `measurement_norm` + `duration_h` +
`conc1_type_norm`.

**R3. The widening rule is accepted** (§3): when `lo ≥ hi`, keep `lo`, set `hi = +inf`, and count the case. Nothing
is reconciled.

**R4. F3 deviation: accepted, and P1's claim is narrowed accordingly.** "Ordering by construction" now means exactly
three things:
- **(i)** one interval-censored latent per test cell, with NOEC, LOEC, NOEL and LOEL entering as bounds and MATC
  constrained inside its own cell's bracket;
- **(ii)** chronic ≤ acute through the non-negative softplus acute-to-chronic offset;
- **(iii)** nothing more.

Ablation A4, the ordering penalty between point predictions (TRIDENT-2's form), remains the contrast. Claim wording
uses this narrowed form.

**R5. F9 is accepted, and the test metric is fixed to match it.**
- **Development selection:** micro-RMSE on **exact** observations only.
- **The T7 / T8 primary statistic is the same:** micro-RMSE on the **exact** observations among the frozen draw's
  rows, on the balanced estimand. The censored observations' interval coverage is reported beside it and never mixed
  in.
- **Consequence for S2(a).** Only exact rows are scored, so the **realised** icc-1.0 MDE of each block is recomputed
  label-free. It uses endpoint-type counts per unit of the frozen draw, which is metadata and not label values. This
  is done now and reported to the lead. It is written into the FREEZE.
- If a block's realised MDE exceeds 0.05, that block is **descriptive**.

**R6. The other fixes are accepted as listed:** F1, F4, F6, F7, F8, F10, F11 and F12.
- F5: the 192 C2 rows stand with their disclosure row.
- TRIDENT-2 is retrained from its own Apache-2.0 source (S4).

**R7. Restart.** P1 restarts under part 3 P3-1 once addendum 03 is registered with `pre_review = true`. Rows written
before this re-issue are superseded with their reason.
