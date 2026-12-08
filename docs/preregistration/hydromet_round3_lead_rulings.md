# M6 SENTINEL-Hydro round-3 amendment: lead stamp and rulings (2026-12-07)

**Stamped together** (the lead read every file in full on 2026-12-07):

| File | sha256 |
|---|---|
| `docs/preregistration/hydromet_round3_amendment.md` | `bb8859c406b0a5134f44de02b79bcf7acdf84689567f6e471fa181841b5bfc26` |
| `docs/preregistration/hydromet_round3_route.md` | `f556eb1a9c7cab466d41ac9f5bf58e3415912e1a416fe00729ea0a7b7e2c988c` |
| `docs/novelty_checks/hydromet_round3_20261207.md` | `938cac9f75a7d553d91657bf28b0905f9b91956a23de17a8994601f638217846` |

**Checks made by the lead.**
- All 47 entries pinned in amendment §11 were re-hashed, and all match.
- EA protocol v1.1 in git (`3b195e0`) hashes to `317ca4e0…`.
- No module under `sentinel/hydromet_sota` reads `raw/uk_ea`. Its readers are M5 modules and two shared modules
  outside M6.

**What governs.** These files are read with part 1 and part 2 of the round-3 rulings. Where this file differs, this
file wins.

## Rulings attached to the stamp

**H1. Decision rule (amendment §3.3).** "One-sided, sign-enforced" means:
- the two-sided 95 % percentile interval must lie entirely above 0;
- only a positive Δ can reject.

It never means a one-sided test at α = 0.05.

**H2. Power re-check before the freeze.**
- After gate K3, recompute each endpoint's planning MDE using the **larger** of two between-group variances:
  - the US-based one of §3.4;
  - the one observed across groups on the England zero-shot go/no-go cell (train- and val-role groups × EA-val; all
    models; no test value).
- Re-apply A3 per cell with that MDE, and write the outcome into the FREEZE.
- A cell that fails becomes descriptive before the look.

**H3. England-data exposure.**
- Before the freeze, run a script-file audit that confirms no M6 artefact, cache or log has read `raw/uk_ea/wq`. M5's
  EA Water Quality Archive holds EA temperature and DO through 2026.
- Round-3 loaders refuse that path, with a unit test.

**H4. Closest prior art: δSNTEMP (Rahmani et al. 2023).**
- Before K2, assess whether its code can run on our inputs within 1 day and 6 GPU-h. If it can, it joins the
  temperature cells as an applicable baseline.
- If it cannot, a new dated note says why.
- Either way, any first-in-class wording names δSNTEMP as the closest prior art and states the difference: a
  cross-country zero-shot evaluation, and learned air2stream thermal-inertia parameters.

**H5. Routes (FIC), fixed now** as in the route file:

| Cells | Route |
|---|---|
| Temperature mean and both heat-wave cells | First-in-class, with R-TDc kept as a baseline. C1 must beat all three ablations: free head, Pc and G1c-Ta. |
| DO mean and DO minimum | SOTA, with R-DOT mandatory. They become descriptive if R-DOT cannot be re-run within 3 GPU-h. |
| 7-DADMax | Descriptive |
| ERA5-Land everywhere | A secondary arm, never labelled |

**H6. Pre-fit code-pin entry (gate).** Before the first non-smoke fit:
1. The workstream writes a code-pin entry covering every round-3 code file, the US common-pool tables, the England
   daily tables and the combined ERA5-Land table.
2. An independent reviewer reads the C1 model code and the LORO-dev runner.
3. The lead stamps the entry after reading that review.

K1 smoke runs are allowed before it.

**H7. Lead actions after this stamp.**
- **(a)** Re-pin `B2_HASHES` at `be352230` (verified 2026-12-07; registry `ab31e9602941`).
- **(b)** Run the split writer once (`scripts/data/sota_hydromet_ea_build.py split --i-have-the-lead-ruling`). The
  expected core sha256 is `1395957e…0246`; if it differs, stop and report.
- **(c)** Run the discharge-input J_sonde scorer after `CHAIN DONE`.
- **(d)** M1 then draws `sonde_ea_split.json`.
