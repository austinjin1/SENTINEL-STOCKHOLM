# M2 SENTINEL-Orbit, round 3: lead rulings 03 (2026-12-08)

**What had been seen.** No Atlas or comparator validation number. The failed Atlas jobs logged only train-role inner-cell scores, and they registered nothing.

## O14. AquaCorr's `rrs_*` columns are reflectance (ρ): no π factor in §2.3

**The evidence** (M2, from 22,389 matched dev rows):
- AquaCorr's view-A medians run 0.69–0.85 × the Sen2Cor ρ of the same scenes (B02 0.69, B03 0.85, B04 0.81).
- Rrs would sit near 1/π ≈ 0.32 × ρ.
- So the stored values are ρ, although AquaCorr's metadata labels them Rrs.
- Applying amendment §2.3's literal "ρ = π·Rrs" would put view A at 2.2–2.7 × view S, which contradicts §2.3's purpose of placing both views on one reflectance scale.

**Ruling.**
- **Atlas** uses the stored `rrs_*` values as ρ, with no π factor.
- **The MDN_B comparators** receive Rrs = ρ/π, the input scale of the published method.
- This corrects §2.3's premise (the mislabelled metadata), not its intent, and it is fixed before any validation number.
- M2 records it with the evidence in its next round-3 record, and the claim text states it.

## O15. Corrupt reflectance values

- A band value with |ρ| > 2 is treated as missing. The one known case is 9.97e36 in an S2A SWIR2 band; the next-largest value in the set is 1.92.
- The rule applies to Atlas and to every comparator that reads the same columns, at fit and at prediction.
- A test covers it.
