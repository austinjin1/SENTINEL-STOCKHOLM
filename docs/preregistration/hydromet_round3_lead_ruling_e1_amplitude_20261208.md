# M6 SENTINEL-Hydro, round 3: lead ruling on review finding E-1, the C1-B/C2 diel amplitude at low flow (2026-12-08)

**Source.** `reviews/hydromet_r3_codepin_v8postrun_v9_verify_20261208.md`, finding E-1. It was written at 23:40:56Z and stamped with v8/v9 in row `770aecdb62b7`.

**The finding.**
- C1-B's diel amplitude is multiplied by θ^−a4 (`a2s.py:109`). The v9 stable step does not touch this term, which is part of the model's equation, not a numerical step.
- At θ = 10⁻³, on synthetic inputs and a registered checkpoint, v9 gives Tw 32.6 °C but d7 2,559 °C.
- On every US scored and early-stopping cell the factor is at most 3.68. So no US result and no K2 input is affected.

**The ruling.**
1. **No England number from C1-B or C2** (C2 inherits the term through C1-B) until an amplitude guard is coded, independently verified and stamped. This rule does not touch K2 or any US number.
2. **Requirements on the guard.**
   - (a) It is derived from US development data only. No England value or England-derived θ is read to set it.
   - (b) It leaves every registered US development prediction bitwise unchanged: tw, dmax, d7 and amp, for scored and early-stopping cells, in all six folds. This is proven as v9's proof 1 was.
   - (c) It is applied identically to every arm that uses the term.
   - (d) It passes a range test at θ = 10⁻³ for d7 as well as Tw, against a stated physical bound. The bound is derived from US development observations.
   - (e) It is in place before any England-derived θ is used to predict.
   - (f) The England label text states the guard. The share of England cells on which it binds is reported as a count only.
3. **What M6 proposes first.** Before coding, M6 sends a proposal with measurements from US development data only:
   - the distribution of θ^−a4 on fit, early-stopping and scored cells;
   - the maxima of predicted and observed diel amplitude;
   - the candidate guard forms, such as a cap on the factor or a physical bound on d7, and whether each satisfies (b).

   The lead then rules on the form.
4. **C-2 (installed() nesting)** is fixed in a later entry with a test. It must be fixed before any training run that wraps the pinned runner.
