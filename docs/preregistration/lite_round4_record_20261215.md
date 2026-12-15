# SENTINEL-Lite (M7), round 4: round record (closed 2026-12-15) — for the lead's stamp

*Written by M7 (AI-assisted) on the lead's instruction of 2026-12-15 (option b: close round 4 for Lite). Every number
is a registered row or a field of its `extra`. No FRESH-S label value has been read.*

## Outcome

**No label.** Lite has no label route in round 4. Under the stamped entry 24 (stamp row `a3d966ccd489`):
- gate G3 fails for both carried arms;
- the B4 power check makes FRESH-S descriptive;
- candidate C2 was killed at its gate;
- C1 HistLite was stopped before any fit.

**FRESH-S stays UNREAD**, as a reserve. Any future use needs a new pre-registered entry, written before any FRESH-S
read and not informed by these validation results beyond what entry 24 already disclosed.

## What was tested (development only)

| Item | Result | Rows |
|---|---|---|
| FRESH-S lock 03 (keys only) | 660 chips, 328 water bodies, stamped-rule MDE 3.478; audit clean | lock `35f64059d47e`, audit `e09c63f368d8` (supersede `fa0e3d415404`/`deb936ea7590`, `077969367fd3`/`b36f78f47166`) |
| C2 Clay v1.5 foundation-model screen | **Killed at G1**: Secchi 36.449 / 36.832 against a bar of 33.623 | `9e40bf98406e`, `9b3d3102ff13`, gate `9a98dd38c8bc` |
| VAL-PM7 prediction pass (pin 06) | reproduction 59/59, S8-nested exact, refits identical | `751cfcb80613` (supersedes `37201c2aba94`) |
| **G3, `r3dec_cf` (C0)** | **FAIL.** National val: edge 0.872 over the anchor alone, 1.341 over P3b. VAL-PM7: **S8 32.889 beats Lite 34.484** | `b83ff2708502` |
| **G3, `r3dec_cf_mt`** | **FAIL.** National val: edge 1.446 over the anchor alone. VAL-PM7: **S8 32.889 beats Lite 33.607** | `819199302746` |
| **B4** (carrier `r3dec_cf` INT8 seed 0) | binding MDE **160.586** (P3b-3e-4) > 3.5, so **FRESH-S is descriptive**. Without that arm the binding MDE is still above 3.5: P3b-1e-4 6.730, S8 3.912 | `bde99c398c6a` |
| C1 HistLite | spec stamped (§24.8); history plan registered (G2 provisional 0.84–0.95 coverage); extraction stopped at 5,050 / 13,221 DOQQs (1.2 GB kept on `/shared/data03/bcheng/lite_r4/history`); no fit | plan `472aba1b65e7` |

**Reading.** Under FRESH-S's own label regime, samples 2–7 days from the image, the multi-target GBM S8 beats
Lite's image residual. On ±1-d validation Lite's edge was at most ~2 points. It does not survive the longer
image–label gap.

## Incidents

- **R4-INC-1:** `sentinel/models/litev2/r4.py` (pin 01) was edited for ≈ 2 min while the pin-01 Clay embed ran. It
  was restored byte for byte (sha256 `c2d7847b…7b52`). The live job was unaffected: the module was imported at
  start-up.
- **R4-INC-2:** `scripts/eval/lite_r4_valpm7.py` (pin 03) was edited at ≈ 21:46–21:49 while the pin-03 history
  extraction was live. The extraction does not use that file. The extraction was stopped, and the scorer changes
  went into pins 04–06.
- **Process note:** the first VAL-PM7 pass ran without the look's LightGBM memoisation, and the pin-05 pass lacked
  the reproduction check. Both are superseded or unused; pin 06 is the scored pass.

## Design lessons (for any future entry; none applied retroactively)

1. **B4 "max over c" ignores the expected difference.** An unstable comparator that Lite beats by 154 points
   (P3b-3e-4, A2 −154.08) sets the binding MDE at 160.6. A power rule should weigh each comparator's MDE against its
   expected gap (or exclude comparators beaten far beyond their MDE on development), and that must be decided
   **before** any B4 number.
2. **A development set must share the test block's label regime.** The ±1-d national validation overstated Lite's
   edge for a 2–7-d block. VAL-PM7 showed it.
3. **Unlabelled-image representations** (WaterMAE in round 3, Clay v1.5 here) gave no gain over the parity features
   for NAIP Secchi.
4. Chip-count-matched draws capped at the chips available raise E[1/n] (0.800 against 0.715), so the B4 SE was
   slightly overstated. A future rule should match without the cap, or say so.

## Compute

GPU: Clay embed 0.27 GPU-h; VAL-PM7 passes 1,078 s (pin 03), the interrupted pin-05 pass, and 536 s (pin 06), all on
GPU 9 via the lock helper. CPU: locks, audits, scoring and ≈ 0.5 h of history extraction. New data on
`/shared/data03/bcheng/lite_r4`: Clay 5.2 GB, NLCD 4.19 GB, history 1.2 GB, embeddings and predictions < 0.2 GB.
Nothing large was written to `/`.
