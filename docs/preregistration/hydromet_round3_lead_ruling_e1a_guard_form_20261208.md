# M6 SENTINEL-Hydro, round 3: ruling E-1a, the form of the amplitude guard (2026-12-08)

**Rules under:** E-1 (row `94e23d91c498`).

**Basis.** M6's proposal, from US development data only: row `f77c3e99b658`, `hydromet_r3_e1_amplitude_stats_v2.py`, record `ed665232…`. No England value was read.

| Quantity, C1-B, six folds | Fit | Early-stopping | Scored |
|---|---|---|---|
| θ^−a4 maximum | 5.048 | 3.68 | 3.538 |
| Predicted dmax maximum | 40.9 | 42.30 | 38.54 |
| Predicted tw maximum | 36.32 | 34.56 | 35.52 |

The observed US maxima are temp_c_max 39.8, temp_c_mean 34.6 and diel amplitude 18.1.

**The ruling: F1 + F3′ + F4′, as proposed, with these conditions.**
1. **F1.** The factor θ^−a4 is capped at the exact float32 US maximum over fit, early-stopping and scored cells, 5.047735691070557. The cap sits on the one DielHead path that C1-B and C2 share.
2. **F3′ and F4′.**
   - dmax, and so d7, is capped at D; tw is capped at T.
   - D and T are the float32 maxima over every arm's registered US development predictions (fit, early-stopping and scored) **and** the observed US maxima. They are computed after the GBM selections, so the GBM arms are included.
   - D and T are registered in a row with a record sha256 and frozen before any England-derived θ is used.
   - Current values: D = 42.302757…, T = 36.324….
3. **Symmetry.** F3′ and F4′ apply identically to **every** arm's England output, candidates and comparators alike, at the final output stage. No arm gets a guard the others lack.
4. **The v12 proof, verified by the independent reviewer:**
   - a bitwise US re-prediction with the full guard installed: C1-B/C2 through F1, and every arm's output path through F3′/F4′, in all six folds, on the registered device and precision;
   - a range test at θ = 10⁻³ on US sites, with their own drange and cloud, showing tw ≤ T and d7 ≤ D.
5. **Disclosure.** The England label text states the guard, and the share of England cells on which each cap binds is reported per arm (counts only).

**Why this form.** Each cap is set from US development data only and is bitwise-neutral on every US prediction by construction. Together they bound d7 and tw physically, which F1 alone does not. Applying them to every arm keeps the England comparison fair.
