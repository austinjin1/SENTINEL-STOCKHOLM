# M2 SENTINEL-Orbit, round 3: lead ruling O43, the D3 readings and the protected-row read (2026-12-14)

**Source.** M2's D3 code milestone, 2026-12-14. No D3 fit exists and no Test-L number exists.

1. **R1, Rubin's thresholds on ρ: CONFIRMED.** Rubin 2021 states the ρ form itself ("ρλ > 0.025"), and AquaCorr's columns hold ρ (O14, O15). The rules are SWIR2 > 0.025 and red < 0.0003, which is 3 in the 10⁻⁴ scale.
2. **R2, the IQR quartiles: the paper's order.** This clarifies O40 Q4: "the fit rows" means the fit rows that remain after Rubin's earlier filters, in the order the paper applies them (SWIR2 and red first, then the IQR rule).
   - The ruling follows the paper's text, the principle O40 already applied.
   - It is not chosen by any comparator score: neither variant has been fitted.
3. **Test-L band values decoded in memory during a D3 fit: NOT acceptable as is.** A fit must not decode protected rows, even transiently.
   - **Preferred:** the D3 fits read the Landsat band statistics from the same Test-L-free source that Atlas's fit cell was built from (dev_v6a), so the raw AquaCorr file is not opened by any fit.
   - **Otherwise:** a single Test-L-free and test-role-free copy is built once, by a reviewed script. It is pinned (sha256) before the fits, and its build log states that nothing beyond keys from the protected rows is written. All D3 fits and the materialisation refits read only that copy.
   - The same requirement applies to the materialisation script (O41 Q2).
4. **The two sklearn-versus-R differences** are recorded in the D3 deviation list: node-size counting, and the feature redraw on constant features.
