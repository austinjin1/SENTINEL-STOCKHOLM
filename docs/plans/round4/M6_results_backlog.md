# M6 SENTINEL-Hydro: round-4 RESULTS.md backlog (draft for the lead to merge)

**Drafted** 2026-12-15, 00:45 EST, by the M6 workstream agent (AI-assisted).

**Rules for these drafts:**
- Registry ids only. No new number is introduced.
- Every value is a registered row value.
- Negatives are reported as plainly as positives.
- Everything below is development evidence on a re-used LORO-dev cell (US). It estimates no generalisation.

---

- **2026-12-15: SENTINEL-Hydro round 4, screening gate G-S: STOP. R4-A (PI-GBM) is not promoted.**
  - **Records:** amendment `hydromet_round4_amendment.md` (stamp `ec89ffbcf235`); gate record `gates/gate_s.json`
    (sha256 `7974ad9d…5035`); decision row `3aba5953df3f`.
  - **R4-A** is the G1c recipe plus a nested out-of-region donor air2stream series. Its nested selection chose A1
    (feature form) in all six folds.
    - Pooled J_T 0.102738 (`7fc4f72e10f4`), against the bar 0.098942.
    - G1c 0.103196 (`9bb8a2f8de41`); X-EW (G1c + Pc-Q equal weight) 0.100961 (`5d40cf138fe5`).
    - X-STACK 0.101995 (`a0033b523a10`); X-KNN 0.102823 (`89e24968bd4a`).
    - The residual form A2 scored 0.110619 (`8d0c2b9599d7`).
  - **Wording:** "A GBM given an out-of-region donor air2stream series as input did not reach the pre-registered
    screening bar on US leave-one-region-out development data. A parameter-free average of the tuned GBM and the
    flow-scaled donor air2stream was better than every learned combination tried. Stage K, the U-1 check and the
    England look were not run; England remains unseen."
- **2026-12-14: round-4 S3 check L-4: PASS** (`0f9c52234124`, `5d41e3e02c8e`). The per-fold donor calibrations
  reproduce round-3 Pc's scored predictions bit-for-bit (max |Δ| 0.0 °C).
- **2026-12-14: round-4 S2.**
  - X-STACK cross-fitted 0.10199 (`09cfbfa34ba5`).
  - G1c nested selection 0.10320 (`5702be851bf9`): δ_G1c ≈ 0, so the margin m = 0.02.
- **2026-12-14: round-4 diagnosis** (`M6R4/diag_k2`, 89 rows; record `1884350b…031a`).
  - 77–82 % of every model's squared error is site-level, split between site offset and seasonal cycle. Examples:
    G1c shares `12bea5f43266`, `e0e59f0fec29`, `9ee3adce4aff`.
  - Day-to-day residuals are shared across families.
- **2026-12-14: X-ABL reproduction check** (`297f3ed84691`, superseding the defective `595e8b45e3f7`).
  `temp_c_mean` is bit-identical; `temp_c_7dadm` max |Δ| is 0.0949 °C.
