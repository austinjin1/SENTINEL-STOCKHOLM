# Erratum 01 to the M5-X lead record (lead, 2026-12-07)

**What this corrects.**
- `docs/preregistration/bioassess_x_result_lead_record.md`: sha256 `8338c875f749cd25…`, mode 0444, registry row
  `755fd94b7bd6`.
- The same sentences repeated in `docs/plans/architecture_research/LEAD_DECISIONS_20261110.md` Part 21, lines
  1871–1872.

Neither file is edited. This erratum governs wherever they differ from it.

**Source of the corrections.** The M5 workstream (`docs/plans/round3/M5X_lead_record_corrections.md`). The lead
re-read every cited row of the spent look on 2026-12-07 (experiment `bioassess_x_test`; claim `39b0d8c3b72c`; seal
`f766a1b72ab2`). Δ is candidate minus comparator, on `r2_anomaly`.

## 1. X-U pH: not "outright negative", and not "beaten by 4 listed comparators"

**The record said:** `uk_ph` is "outright negative … beaten by 4 listed comparators".

**The registry says** (confirmatory row `4e68012cf38c`, candidate `ens_top2`):
- Δ = −0.0043 [−0.0201, +0.0126] against its per-target comparator.
- `listed_above_candidate` = **[]**: no listed comparator is significantly above the candidate.
- The candidate fails to *beat* four listed comparators, each with a CI that includes 0:

| Comparator | Δ [95 % CI] | Row |
|---|---|---|
| `gbm_community` | −0.0023 [−0.0277, +0.0252] | `71152318149e` |
| `tabpfn_community` | +0.0140 [−0.0083, +0.0385] | `1322d211d79e` |
| `bens_rfg_gbm_tabpfn` | −0.0043 [−0.0201, +0.0126] | `b3d25717c183` |
| `bens_rfctx_tabpfn` | +0.0033 [−0.0101, +0.0170] | `0b24e0243208` |

**Correct statement.** X-U pH has a negative point estimate and a CI that includes 0. It is not separable from its
comparators at this power; no comparator is significantly better. Against two of the four, the point estimate favours
the candidate.

## 2. X-L turbidity and X-U nitrate: "above, not robust", and the record reversed the pairing

**The record said:** each "loses to one listed comparator (bens_rfg_gbm_tabpfn, tabpfn_community)", which pairs
turbidity with `bens_rfg_gbm_tabpfn` and nitrate with `tabpfn_community`.

**The registry says:**

| Cell (confirmatory row) | Not beaten: CI includes 0 | Comparator the record named, which the candidate **beats** |
|---|---|---|
| X-L turbidity (`351a77d4410a`, `ens_c_form`) | `tabpfn_community`: −0.0000 [−0.0236, +0.0245] (`9aeac8d3802e`) | `bens_rfg_gbm_tabpfn`: +0.0301 [+0.0156, +0.0447] (`bac09b277ee5`) |
| X-U nitrate (`222a5f5f336c`, `ens_top2`) | `bens_rfg_gbm_tabpfn`: +0.0133 [−0.0005, +0.0279] (`226c86e1c265`) | `tabpfn_community`: +0.0517 [+0.0311, +0.0739] (`216d947d1e85`) |

In both cells, `listed_above_candidate` = [].

**Correct statement.**
- Turbidity fails to beat `tabpfn_community`.
- Nitrate fails to beat `bens_rfg_gbm_tabpfn`.
- Neither comparator is significantly above the candidate. "Loses to" overstated the result, and the pairing was
  reversed.

## 3. Clarification (not an error)

"All 11 sealed files re-verify" refers to the **scored-results** seal: `results/SHA256SUMS`, 11 lines, sha256
`831aceb923d4977e…`. The prediction seal of row `f766a1b72ab2` is a different file: `predictions/SHA256SUMS`, 141
lines, sha256 `39617133f01afcf9…`. Both statements are correct.

## Direction of the errors

Both errors **overstated negatives**, so they were conservative. They are corrected because they sit in the only
narrative of the project's only positive look, and a reader must be able to trust it. No number, label or claim of
the M5-X look changes.
