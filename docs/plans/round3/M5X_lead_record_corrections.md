# M5-X lead record: errors found against the registry (input for the lead's erratum)

**Written:** 2026-12-07 by the M5 workstream (AI-assisted), at the lead's request (round-3 lead rulings, B, M5).

**Record checked:** `docs/preregistration/bioassess_x_result_lead_record.md`, sha256 `8338c875…`, mode 0444, registry
row `755fd94b7bd6`. The record is not edited; the lead writes the erratum from this file.

**Method.** Every statement below was compared with the sealed registry rows of the spent look:
- experiment `bioassess_x_test`;
- claim `39b0d8c3b72c`;
- prediction seal `f766a1b72ab2`.

Each confirmatory row carries the scorer's own lists `listed_above_candidate` (paired CI upper bound < 0) and
`listed_not_beaten` (paired CI lower bound ≤ 0). The per-comparator rows (`delta_r2_anomaly_listed_comparator`)
give each paired CI. Δ is candidate minus comparator, on `r2_anomaly`.

---

## Error 1: X-U pH is not "outright negative" and is not "beaten by 4 listed comparators"

**What the record says.**
- §3(c): "One target is outright negative. `uk_ph` at -0.0043 [-0.0201, +0.0126], Holm p = 1.0000, beaten by 4
  listed comparators. On that target our model is worse than the alternatives, and that sentence travels with the
  result."
- The same wording is in `LEAD_DECISIONS_20261110.md` Part 21 (lines 1871–1872): "UK pH is outright negative
  (−0.0043, beaten by 4 comparators)".

**What the registry says.** Confirmatory row `4e68012cf38c` (X-U, `uk_ph`, candidate `ens_top2`):
- Δ −0.0043 [−0.0201, +0.0126]; Holm p 1.0; realised MDE 0.0310.
- **Label: Inconclusive (underpowered).**
- `listed_above_candidate` = **[]**: no listed comparator is significantly above the candidate.
- `listed_not_beaten` = `gbm_community`, `tabpfn_community`, `bens_rfg_gbm_tabpfn`, `bens_rfctx_tabpfn`.

The four "not beaten" comparisons, every one with a CI that includes 0:

| Comparison | Δ [95 % CI] | Row |
|---|---|---|
| `ens_top2` − `gbm_community` | −0.0023 [−0.0277, +0.0252] | `71152318149e` |
| `ens_top2` − `tabpfn_community` | **+0.0140** [−0.0083, +0.0385] | `1322d211d79e` |
| `ens_top2` − `bens_rfg_gbm_tabpfn` | −0.0043 [−0.0201, +0.0126] | `b3d25717c183` |
| `ens_top2` − `bens_rfctx_tabpfn` | **+0.0033** [−0.0101, +0.0170] | `0b24e0243208` |

**Correct statement.** X-U pH has a negative point estimate against its per-target comparator, −0.0043
[−0.0201, +0.0126], and is Inconclusive (underpowered). The candidate does not beat 4 listed comparators, and none of
them is significantly above it. Against two of those four the point estimate is positive.

---

## Error 2: the two "above, not robust" cells do not "lose to" a comparator, and the pairing is reversed

**What the record says.** §3(b): "`log10_turbidity_ntu` and `uk_log10_nitrate_mg_l` have intervals excluding zero and
three positive seeds, yet each loses to one listed comparator (bens_rfg_gbm_tabpfn, tabpfn_community)."
- Read in order, this pairs turbidity with `bens_rfg_gbm_tabpfn` and nitrate with `tabpfn_community`.
- `LEAD_DECISIONS_20261110.md` Part 21 (line 1871) repeats "each losing to one listed comparator".

**What the registry says.**

| Cell (confirmatory row) | `listed_above_candidate` | Not beaten (CI includes 0) | The comparator the record names instead |
|---|---|---|---|
| X-L turbidity (`351a77d4410a`, candidate `ens_c_form`) | [] | `tabpfn_community`: −0.0000 [−0.0236, +0.0245], row `9aeac8d3802e` | `bens_rfg_gbm_tabpfn`, which the candidate **beats**: +0.0301 [+0.0156, +0.0447], row `bac09b277ee5` |
| X-U nitrate (`222a5f5f336c`, candidate `ens_top2`) | [] | `bens_rfg_gbm_tabpfn`: +0.0133 [−0.0005, +0.0279], row `226c86e1c265` | `tabpfn_community`, which the candidate **beats**: +0.0517 [+0.0311, +0.0739], row `216d947d1e85` |

**Correct statement.**
- X-L turbidity and X-U nitrate are "above, not robust". Each fails to beat one listed comparator, whose paired CI
  includes 0:
  - turbidity fails to beat `tabpfn_community`;
  - nitrate fails to beat `bens_rfg_gbm_tabpfn`.
- Neither comparator is significantly above the candidate.
- In the record the pairing is reversed, and "loses to" overstates the result.

---

## Not an error, but worth a clarifying clause

The record's §1 says "All 11 sealed files re-verify against `SHA256SUMS` (`831aceb923d4977e…`)", while the
prediction seal row `f766a1b72ab2` covers 141 files. Both are right; they are two different seals:

| Seal | File | Lines | sha256 prefix |
|---|---|---|---|
| Scored results | `x_final_20261112T012217/results/SHA256SUMS` | 11 | `831aceb923d4977e` |
| Predictions (row `f766a1b72ab2`) | `x_final_20261112T012217/predictions/SHA256SUMS` | 141 | `39617133f01afcf9` |

A clause naming the results seal would stop a reader from taking the two counts as a conflict.

---

## Checked and correct

- The 12-row table of §2: every Δ, CI, Holm p and label matches its confirmatory row. The rows are listed in
  `M5_results_backlog.md`.
- The NH4 tolerance flag.
- The 973 / 8,121 loaded rows.
- The GJAM and TRPI "not compared" reasons.

## Direction of the errors

Both errors **overstate negatives**, so they are conservative. They are still errors, and they sit in the only
narrative of the project's only positive look. This workstream's round-3 plan first repeated error 1 from the
record, and corrected it on 2026-12-07 (plan §3.1 item 7).
