# SENTINEL-Orbit (M2): route per labelled cell (rule FIC, lead rulings round 3 part 2)

**Status.** DRAFT. It is part of the round-3 amendment package (`docs/preregistration/orbit_round3_amendment.md`) and
is fixed at the lead's stamp.

**Basis.** The dated novelty check `docs/novelty_checks/orbit_round3_20261207.md`.

**Rule.**
- A route never changes after any validation number on its track exists (FIC item 2).
- The first-in-class route removes only the published-method comparator, and only where none exists. Every
  applicable baseline stays mandatory (FIC item 3): the tuned GBM with the same inputs and signal, and the matched
  baseline-only ensemble (R-10's MDN_B + GBM average).

## Labelled cells

| Look / track | Cell (target × block) | Arm(s) | Route | Mandatory published-method comparator |
|---|---|---|---|---|
| `M2/test` headline (stamped v0.4) | H1 chl-a; H2 Secchi, TSS, turbidity × test-role lakes 2024–25 | v1 | **SOTA**, as stamped; §7a ties the label to H1 | MDN_B (retrained MDN, after Pahlevan 2020/2022) |
| `M2U/test` Track U (stamped) | chl-a, Secchi × held-out regions | v1 | **SOTA**, as stamped | MDN_B |
| `M2S/test` Test-S (stamped arch-v2; E3, E5) | H1-S chl-a | v1 and v2 (v2 ∈ A0, A1 c1–c3, Atlas, SceneRef-if-gated) | **SOTA** | MDN_B family; for Atlas, also MDN_B on ACOLITE (E7) |
| `M2S/test` | H2-S Secchi (label-eligible, E5), TSS; turbidity-NTU by R-18 | v1 and v2 | **SOTA** | as H1-S |
| `M2S/test` | small-lake stratum, if confirmatory by R-15 | v1 and v2 | **SOTA** | as H1-S |
| `M2S/test` Track N (stamped) | TP, TN | the A1 multi-target configuration (amendment §2.7) | **First-in-class** (novelty check, conclusion 2) | none exists; the stamped §2.5 baselines stay: MDN_B, GBM, kNN, season + location GBM, trophic-chain OLS, MDN_B + GBM average |
| `M2S/test` Track N | DOC | as above | **SOTA** (conclusion 3) | RF re-implemented after Hanly, Webster, Soranno 2025 (part 2 D3), plus the §2.5 set |
| `M2L/test` Test-L (new) | chl-a, Secchi × test-role lakes × Landsat ≤ 2023 | Atlas | **SOTA**. Confirmatory per cell only under A3 (amendment §6.5) | MDN_B on Landsat ACOLITE (after Smith 2021), RF after Hanly 2025, Secchi RF after Rubin 2021 (their code, if it runs on our inputs; otherwise re-implemented under D3) |
| Events E4a (headline, stamped §12; Test-S secondary) | E4a tiers | v1 / v2 | **SOTA**, as stamped | comparators of protocol §12.3 |

## Ecological signature, why a GBM cannot exploit it, and the switch-off ablation

| Arm | Signature, i.e. the information or inductive bias | Why a tuned GBM cannot exploit it | Ablation that switches it off |
|---|---|---|---|
| **v1 / A0** (SatWQ-Net, stamped) | Per-pixel spectral sets (up to 64 water pixels), wavelength-continuous band tokens, masked-band self-supervision on unlabelled train-role water pixels, mixture output. No new signature is claimed for round 3; A0's seed units are variance control, not a signature | A GBM takes fixed per-band window medians, not a variable-size pixel set, and cannot use unlabelled pixels | not claimed (no route depends on it) |
| **A1 c1/c2** (LakeSet-MT, stamped) | The same lake's **other acquisitions** as an unordered set, from the pinned matchup chip stores (≤ 6 dates, 3–183 d); the shore land ring and per-pixel distance to shore; multi-target heads (TP, TN, DOC) | Set-valued, variable-length input. The parity GBM gets fixed per-band median/IQR summaries of the same set (amendment §3.5) but cannot learn per-member weighting or co-variation across members | **c3** (no context set) switches off the set; **A0 vs c3** switches off ring + multi-target |
| **Atlas** (new) | (1) **A lake's multi-decade, multi-sensor history of matchup spectra** (L5/7/8/9 and S2, 1984–2023, ACOLITE-DSF), as a set conditioning a single-date retrieval. (2) **Two atmospheric-correction views of one acquisition** (Sen2Cor pixels and ACOLITE window statistics). (3) **SRF-continuous band tokens shared across six sensors**. In the novelty check, no published retrieval method uses (1) or (2) | (1) Members differ in band set, date and sensor, and their number varies; a GBM needs fixed-length summaries, which parity gives it (per-band median / IQR / p10–p90, harmonised bands), but cannot weight members by quality or use cross-date co-variation. (2) A GBM can take both views as columns, which parity gives it; the claim is learned, wavelength-aligned use of the disagreement, tested by (A-d). (3) A pooled GBM learns every red-edge split from S2 rows only, and transfers across sensors only through harmonised shared columns | (A-c) history off; (A-d) ACOLITE view off at inference; (A-b) per-(sensor, band) one-hot band embedding in place of λ; (A-a) S2 rows only (data-size control). Falsification rules: amendment §8 |
| **SceneRef** (gated) | Same-scene reference waters as an atmospheric-correction (AC) residual prior | Variable set of other water bodies in the scene. Parity gives the GBM the per-band median reference anomaly | references shuffled across scenes |
