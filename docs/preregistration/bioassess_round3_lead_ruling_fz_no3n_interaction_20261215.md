# M5 SENTINEL-Biota, round 3: lead ruling on the F-Z nitrate-N interaction (2026-12-15)

**The conflict** (found by M5 while building the freeze candidate, before any French test row was read).

Two stamped records cover the same two cells, F-Z `log10_no3n` on `pooled_r2` and on `r2_anomaly`:
- **No label.** `bioassess_round3_addendum_13.md` line 20, row 2: "Accepted by the lead: **the F-Z cells of those four analytes carry no label this round**, and their results carry the ruling's sentence (comparator-table line). F-Z chloride and ammonium, F-A and F-T are unaffected." The four analytes are pH, conductivity, nitrate-N and orthophosphate-P, because a TabPFN ensemble was strongest on `r2_anomaly` for them on the X-U development rows, and TabPFN is barred.
- **Confirmatory.** `power_f_v1.json`, stamped with the G4 row, marks F-Z `log10_no3n` confirmatory on both metrics (MDE 0.0171). The lead verified the file: exactly 10 cells carry `confirmatory: true`, including these two.

The other three label-ineligible F-Z analytes are descriptive in the power file, so they raise no interaction. F-Z ammonium is confirmatory and label-eligible, as the quoted sentence says.

## Ruling

1. **The no-label rule governs the LABEL. F-Z nitrate-N gets no label this round on either metric**, whatever the look shows. Its reason is the quoted sentence from addendum_13.
2. **The power file governs the FAMILY. Both cells stay confirmatory and stay in the Holm family**, so `holm_family` is 72 and the realised m stays 20. `bioassess_f_lead_rulings.md` §2.2 fixes membership at G4: "Family membership is fixed from the masks at G4 and does not change if the realised count is lower."
3. **There is no contradiction to resolve by choosing between them.** The records answer different questions: one fixes which cells may carry a label, the other fixes the multiplicity family. Keeping both is the conservative reading. It tests the hypothesis and pays its multiplicity cost, while awarding no label.
4. **Reporting.** Both cells are reported with their numbers, their Holm-adjusted p-values and the no-label sentence, under "Competitive" or "Descriptive" wording as the decision table provides. No "State of the art" or "First in class" wording is used for them.
5. **The freeze candidate** records, per cell: `confirmatory: true`, `label_eligible: false`, the reason quoted verbatim with its source, and this ruling's row. The look's label code must refuse a label there even if its own gates pass.
