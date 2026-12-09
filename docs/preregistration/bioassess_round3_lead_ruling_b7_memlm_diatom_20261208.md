# M5 SENTINEL-Biota, round 3: lead ruling on review item B7, MEMLM's diatom variants (2026-12-08)

**The stamped text.** Lead rulings §2.3 (`bioassess_f_lead_rulings.md` L106–114), "Diatom-trained transfer functions", reads:

> WA-PLS2 and kNN-MAT, and MEMLM if it is implemented (all §8 item 2), each get two further variants … (i) fitted on the diatom Hellinger features of all labelled training rows that have a diatom sample (diatom-only rows included); (ii) fitted on both assemblages together, on training rows that have both. A variant predicts the rows that have the assemblage(s) it needs; for every other scored row it returns the prediction of the same method's invertebrate variant (not the pool mean). The variant is chosen per target with the other variants (L557–558). On the F-MA stratum the diatom-trained variants are also reported as named comparators.

**The ruling.** MEMLM is implemented (the authors' code is the comparator of record). Its variants (i) and (ii) are therefore **required**, and they are implemented exactly as §2.3 states.

**Why they are not dropped for cost.** Every candidate configuration except #1 (and the switch #10) reads diatoms. If MEMLM read invertebrates only, the input asymmetry would favour BioSet-MA over the comparator of record.

**Cost and order.**
- Addendum_17c's probes measure the cost. That measurement sets only the scheduling (lanes and order), not whether the variants run.
- No French candidate number is read until MEMLM's chosen variant exists on every confirmatory cell.
