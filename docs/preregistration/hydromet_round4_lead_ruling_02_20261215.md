# M6 SENTINEL-Hydro, round 4: lead ruling 02, R-SDc on the 7-DADMax endpoint (deviation j) (2026-12-15)

**The question.** Siddik et al. 2026 model the daily mean only. M6 proposes deriving R-SDc's 7-DADMax from its predicted daily mean plus the frozen monthly offset, as the Pc rule does. That rule is not in the stamped amendment. No S4, K or R-SDc result exists.

**Ruling.**
1. **Primary:** R-SDc's 7-DADMax comes from **the same published recipe trained directly on the 7-DADMax target.** It is a separate model with identical architecture, window, dropout, optimiser, batch and step count, at matched seeds. This applies the published method to our endpoint without handicapping it with a fixed offset rule. It is listed as deviation (j).
2. **Sensitivity:** the derived form (trailing-7 mean of the predicted daily mean plus the monthly offset) is reported beside it, and is descriptive only.
3. **Compute:** if the direct form pushes R-SDc beyond the budget the timing smoke shows (more than 18 GPU-h in total), M6 returns to the lead before Stage K. Steps are never cut.
4. **Release:** the full run still needs the lead's "M6R4/K" release row and the U-1 input-only loader (F-3).
