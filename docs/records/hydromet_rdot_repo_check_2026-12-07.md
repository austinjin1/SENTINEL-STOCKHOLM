# M6 round 3: the R-DOT code cannot be re-run, so the DO cells are descriptive

**Date:** 2026-12-07. **Written by** the M6 workstream agent (AI-assisted).

**Rules applied:**
- Round-3 amendment §6 (stamped, row `db6424d853f4`): R-DOT is re-run "from its public code, opened before its fit; if it cannot be re-run within 3 GPU-h, the DO endpoints of the round-3 families are descriptive".
- Lead ruling H5 (`hydromet_round3_lead_rulings.md`): "DO mean and DO minimum: SOTA, with R-DOT mandatory. They become descriptive if R-DOT cannot be re-run within 3 GPU-h."
- Route file: D3's re-implementation option is not invoked; the amendment's stricter rule stands.

## What was opened

| Source | How | Result |
|---|---|---|
| The paper: Tan, Yi, Ma & Shan 2026, *Water* 18(21):2757, doi:10.3390/w18212757 | Opened 2026-12-07 [F] | Its code statement points to `https://github.com/standardR/Global-Daily-River-Dissolved-Oxygen-Reconstruction` |
| That repository | Opened 2026-12-07 through GitHub's public REST API | One file, `README.md` (155 bytes). One commit, `d83dac4f73`, "Initial commit", 2025-08-14T11:05:48Z. **No model code, training scripts, data or weights** |
| GitHub web page | Opened the same day | Agrees: description only ("Coupling Deep Learning and Google Earth Engine for Global Daily River Dissolved Oxygen Reconstruction"), no licence, a single README |

## Consequence, applied mechanically

- **There is no published code to re-run** within 3 GPU-h, or at all.
- Under amendment §6 and H5, the **DO mean and DO minimum cells of the round-3 England families are descriptive**. They stay in their Holm family with p = 1, and they are reported for every model.
- **The temperature cells are unaffected:** temperature mean and both heat-wave cells stay first-in-class; 7-DADMax stays descriptive (A3).
- **This is not a judgement about the paper.** It is the stamped rule applied to the code that exists today.
- **If the authors publish code before any England number exists,** the lead may re-rule. After that point the cells stay descriptive (FIC.2 spirit).
