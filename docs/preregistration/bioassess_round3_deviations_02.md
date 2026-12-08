# SENTINEL-Biota (registry `bioassess`): round-3 deviation 02, TabPFN replacements under N-2

**What this is.**
- The deviations entry that ruling N-2 of the TabPFN ruling, revision 1, asks for: "Each workstream records the
  replacement, with the rows it used, in a deviations entry stamped before its FREEZE"
  (`docs/plans/round3/LEAD_RULING_NO_TABPFN_20261208_rev1.md`, row `646092e919b2`).
- It covers the lead's ruling of 2026-12-08 on the G4 power anchors ("use the REPLACEMENT anchors").
- It takes effect when the lead stamps this file. Code-pin entry: `bioassess_round3_addendum_14.md`.
- **It is written before any French result.** No M5-F development row is scored, and no candidate validation number
  exists. It uses only round-2 (M5-X) rows that were already registered.

## 1. Where a stamped "strongest baseline" was a TabPFN model

| Place | Stamped rule | TabPFN in it? | Replacement |
|---|---|---|---|
| `bens_top3` (comparator table §6) | the three item-6 families with the highest development pooled R² | no; TabPFN v2 left the item-6 list in addendum_13 | none needed |
| Strongest baseline ensemble (region-offset model) | the formed item-7 ensemble with the highest selection score | no; the TabPFN ensembles were cancelled in addendum_13 | none needed |
| Swap partners of the matched controls (`fxr_swap`, `fzr_swap`) | the listed single comparator chosen by the stamped rule | no; F8's TabPFN partner role was cancelled in addendum_13 | none needed |
| F-Z kill rule (amendment §5) | the best single UK-design comparator | no; the UK reference set holds no TabPFN model | none needed |
| **G4 SE anchors (amendment §4.3)** | the realised M5-X X-U confirmatory rows, that is, the candidate against the per-target strongest comparator by development `r2_anomaly` | **yes, four of six** | **§2** |

## 2. The G4 SE anchors

The power rule is unchanged: MDE = 4.233 × SE × √(2,149 / n), confirmatory if n ≥ 650 and MDE ≤ 0.02, with SE =
(CI high − CI low) / 3.92 of the anchor row. Only the anchor rows change.

**The rule for the replacement.** M5-X's per-target comparator is "the strongest of all the above by development
`r2_anomaly`" (`bioassess_x_protocol.md`, the per-target comparator). Applied without TabPFN, it picks a
comparator from the same registered X-U development rows (`bioassess_x_dev`, seed 0, `is_baseline`). The anchor is
that comparator's registered X-U test row `delta_r2_anomaly_listed_comparator`. That row has the same candidate
(`ens_top2`), the same look and the same CI method as the stamped row.

| Analyte | Stamped row (comparator, SE) | X-U development row of the replacement | Replacement row (comparator, SE) |
|---|---|---|---|
| pH | `4e68012cf38c` (`bens_rfg_gbm_tabpfn`, 0.00835) | `280091f877ae` (`gbm_community`, multi-source, 0.1696) | `71152318149e` (`gbm_community`, 0.01351) |
| conductivity | `938518145c42` (`bens_rfctx_tabpfn`, 0.00746) | `f4d10ce01ea7` (`rf_community_geography`, 0.4851) | `8c476c403cdd` (`rf_community_geography`, 0.00874) |
| chloride | `9d8e98fa29b0` (`idx_linear_geo`, 0.01276) | (unchanged: not TabPFN) | `9d8e98fa29b0` |
| nitrate-N | `222a5f5f336c` (`bens_rfctx_tabpfn`, 0.00638) | `68f5eaf98e26` (`rf_community_context`, 0.3434) | `86ab684cf57b` (`rf_community_context`, 0.00586) |
| ammonium-N | `5794448dd2b4` (`idx_linear_geo`, 0.00530) | (unchanged: not TabPFN) | `5794448dd2b4` |
| orthophosphate-P | `d7a178c7a610` (`bens_rfg_gbm_tabpfn`, 0.00522) | `37cbabe253ae` (`gbm_community`, 0.3154) | `70dc458503fa` (`gbm_community`, 0.00784) |

**Why (the lead's ruling).** The power file must describe the comparisons M5-F will actually make. With TabPFN
excluded, each analyte's confirmatory comparison is against its strongest non-TabPFN comparator. An SE measured
against a TabPFN ensemble would mis-state power for a comparison that never runs.

**Effect** (G4 split counts; per cell, both metrics):

| Track | Confirmatory with the stamped anchors | Confirmatory with the replacement anchors |
|---|---|---|
| F-A | conductivity, nitrate-N, ammonium-N, orthophosphate-P | nitrate-N, ammonium-N |
| F-T | ammonium-N, orthophosphate-P | nitrate-N (MDE 0.0199), ammonium-N |
| F-Z | conductivity, nitrate-N, ammonium-N, orthophosphate-P | nitrate-N, ammonium-N |

- **F-T nitrate-N** is confirmatory by the stamped rule as written (MDE ≤ 0.02).
- **Every other cell is descriptive.** Its claim text gives the reason the power file records (`descriptive_reason`).
- **Both power files are kept:**
  - the addendum_13 build (stamped anchors), at `sentinel_runs/bioassess/round3/g4/power_f_v1_a13_stamped_anchors.json`;
  - the addendum_14 build (replacement anchors), at `docs/preregistration/power_f_v1.json`. The lead's G4 stamp
    cites this one.

## 3. What does not change

- The rows of the record: the M5-X rows, including those where TabPFN was strong, stay as registered.
- The power rule, the merge rule, the split and the code tabulation.
- No label is read for this entry.
