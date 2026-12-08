# M1 SENTINEL-Sonde round-3 amendment: lead stamp and rulings (2026-12-07)

**Stamped together** (the lead read every file in full on 2026-12-07):

| File | sha256 |
|---|---|
| `docs/preregistration/sonde_round3_amendment.md` (DRAFT v0.1) | `dc87b5dbe42bad0c027978f8342660bbaa849879ad6d7e96ba6f6ecd6e6ef6ed` |
| `docs/preregistration/sonde_round3_route.md` | `d1450363312f2b72b3487c44b729b2bae59473d6265a123d194366286c500495` |
| `docs/novelty_checks/sonde_round3_20261207.md` | `e89797a76282ac75b6caa39d638573c83baf0225cc341ff29b73bff894ff8e80` |

**Checks made by the lead.**
- All 42 plain-file pins of amendment §14 and §14.1 were re-hashed, and all match.
- The two aggregate pins were checked separately: the stamped round-v2 code snapshot is `12bf70d8…` over 22 files.
- The Hy2DL `mf2lstm.py` source hash matches.
- The Padrón et al. 2025 citation (*HESS* 29:1685–1702, doi 10.5194/hess-29-1685-2025) was verified by the lead.

**What governs.** These files are read with part 1 and part 2 of the round-3 rulings. Where this file differs, this
file wins.

## Rulings attached to the stamp

**S1. Rulings G1 confirmed.**
- RQ-1: training on WY2008–2023 for SONDE-HX and its references, on this track only.
- RQ-2: δ\* = 0.015.
- RQ-4: M1-N DV is **descriptive only** and is scored in the same single joint look as M1-H3. This answers amendment
  §9(3). One unsealing of the block.

**S2. Routes (FIC), fixed now** as in the route file:

| Cell | Route |
|---|---|
| Hourly-IV DO | First-in-class |
| Hourly-IV specific conductance | First-in-class |
| Hourly-IV water temperature | **SOTA**, with Padrón et al. 2025 (TFT and LSTM encoder–decoder, re-run on our split) mandatory |

- The Padrón comparator joins the reference set of **all three** cells, which only makes the bar higher.
- The DO cell stays confirmatory only if its exact pre-freeze HUC4 count is ≥ 53 (§2.6). That count is computed
  mechanically and registered as a counts row.

**S3. Padrón code.**
- Open the scripts (doi 10.3929/ethz-b-000718530) before the CV, and record their path, version and licence.
- If they cannot run on our inputs, re-implement under part 2 D3, with an independent review before its first fit.

**S4. Decision rule.** "One-sided α = 0.025" (§2.3) means the lower bound of the two-sided 95 % interval is above 0,
at every lead, against every reference, in each of 3 seeds, with Holm across the confirmatory variables.

**S5. Pre-fit code freeze (gate).** Before the first fit of any new arm:
1. The follow-up file of §13 pins every round-3 code file (drivers, nets, data builders, tests) and the dependency
   table.
2. The stamp guard is extended to that list.
3. An independent reviewer reads the SONDE-HX, GBM-hourly and data-builder code.
4. The lead stamps the follow-up after reading the review.

SONDE-HX and every new reference live in **new** modules. The 22 stamped round-v2 code files are now 0444 and are not
edited (§13).

**S6. Step 1.** It may now be completed **exactly as stamped** (§9): `--phase gbm`, then `--phase eval`, then the
reading rule `191e2c57…`. Report it whichever way it falls. The daily CV then stops.

**S7. Compute.**
- S-4 caps the M1 round-3 total at 170 GPU-h, including the Padrón comparator.
- The fold-1 stop rule S-1 stands.

**S8. Records.**
- The §11 disclosure stands: the original Test-A cell is report-only in every variable.
- The CIROH NEXT scooping risk is noted. Routes stay fixed whatever it publishes (FIC.2).

**S9. Files made 0444 by the lead at this stamp:**
- the † files of §14;
- the 22 stamped round-v2 code files.
