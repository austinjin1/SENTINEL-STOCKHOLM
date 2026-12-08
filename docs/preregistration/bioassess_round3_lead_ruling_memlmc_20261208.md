# M5 SENTINEL-Biota, round 3: final lead ruling on MEMLM / MEMLMc cost (2026-12-08)

**The facts.** M5's measurement on its current inputs (probe finished 11:48; all 7 units measured as CPU time):
- MEMLMc costs 5.75 six-thread job-hours per fit at 40,216 rows.
- G3 fixes 6 targets per French track. At confirmatory scope (8 units × 2 D-4 forms + 3 look seeds per target = 114 fits per track), MEMLMc projects to **900–2,450 job-hours for ONE track**, against the whole 1,100 job-hour comparator line, of which 38.2 is used.
- MEMLM (the authors' code) projects to 92–252 job-hours.

No candidate validation number exists (B2), and no French fit has run.

## Rulings

**M-1. MEMLMc: "not compared, reason: cost", on every cell.**
- One track alone would take up to 2.2 times the whole comparator budget, and the wall time is not feasible this round.
- Each claim's text names it: "MEMLMc (the authors' learned-taxon variant) was not compared, for cost: measured 5.75 job-hours per fit, projected 900–2,450 job-hours per track."

**M-2. MEMLM runs** with the authors' code on every confirmatory cell, under ruling 1 and the D-4 forms. It counts in the six-thread job-hour ledger, which stops at 1,100.

**M-3. This ruling is made before any candidate number,** and it supersedes ruling 1's MEMLMc clause. The MEMLM clause stands.

**M-4. Scheduling.** The UK tuned-GBM worker (x2) may run a CPU process for up to 3 h, because one tuned `_2a` unit takes about 100 min and cannot checkpoint mid-unit.
- It runs at nice 10 with 4 threads, and the ledger counts it.
- The project's 2-hour limit governs GPU jobs. CPU jobs are bounded by this ruling.
