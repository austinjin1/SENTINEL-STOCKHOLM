# M3 SENTINEL-Microbe — round-3 deviations file 06: the strongest non-TabPFN baselines (NO_TABPFN ruling rev1)

**Date:** 2026-12-08. **Author:** M3.

**Authority.**
- The user's clarification of 2026-12-08, and the lead ruling `docs/plans/round3/LEAD_RULING_NO_TABPFN_20261208_rev1.md`
  (row `646092e919b2`). It supersedes `e84863dd805e`.
- The rule stands: no TabPFN anywhere, in any role.
- The integrity safeguard is withdrawn.

**Status.** Proposed. It takes effect with the lead's stamp. It supersedes deviations 05 (row `59f169e2047d`) on one
point only: the descriptive status of England `log_no3` and `log_doc`. Every other point of 05 stands. Once
stamped it is never edited.

**What had been seen.**
- No England label, and no NEON test-block label.
- No England prediction file exists.
- The selection below reads only the registry's development rows and the freeze candidate's model names.

## 1. The replacement (ruling rev1 N-2)

**The stamped rule, unchanged.** Amendment §6 and deviations 02 §1: per target and family, the best
development-LODO model of the parity list that is not the candidate. That is
`microbe_freeze_candidate_v2.stronger` over `PARITY`, on the registered development rows (`registry_table`).

**The only change.** The TabPFN entries (`tabpfn_clr`, `tabpfn_v4clr`) leave the parity list.

**Computed** by `scripts/eval/microbe_ssb_no_tabpfn.py`, registry row **`7288aa7bf8bf`**. Two of the 16 targets
change; every other baseline is the same model as before.

| Family | Target | Was (TabPFN) | Dev R², row | Now (strongest non-TabPFN) | Dev R², row |
|---|---|---|---|---|---|
| P | `log_doc` | `tabpfn_v4clr` | 0.4041, `b2f88f8432b2` | `xgb_v4clr_context` | 0.3976, `586c2a675664` |
| P | `log_no3` | `tabpfn_clr` | 0.2637, `9d96c8440155` | `xgb_v4clr_context` | 0.2625, `03fbcb8e02a0` |

The registered development rows where TabPFN was strong stay in the record.

## 2. England H3 (ruling rev1 N-1, N-4)

- `log_no3` (TON, the registered head) and `log_doc` are **label-eligible**. This supersedes deviations 05 §3's
  descriptive status.
- Their strongest simple baseline is `xgb_v4clr_context`, through the NEON freeze, in its England day-of-year form
  (`models.DOY_FORMS`).
- `plan.lists` refuses a TabPFN baseline in the freeze. No TabPFN model is fittable or predicted. A TabPFN name in
  the EA freeze's lists is refused.
- Implemented in the next England code pin.

## 3. NEON look (ruling rev1 N-4)

**There is a pre-fit path.**
- `log_doc` and `log_no3` were descriptive only because their TabPFN baselines had none.
- `xgb_v4clr_context` already has a pre-fit path, and its states exist for `log_chla` (deviations 02).
- Both targets therefore become **label-eligible**, once their baseline states are pre-fitted before the NEON
  FREEZE. `log_tn` stays descriptive: its baseline `xgb_v4clr_mo` has no pre-fit path, for a reason unrelated to
  TabPFN.

**How**, proposed for the lead's ruling:
1. The look's descriptive list and its baseline plan move out of `prefit_extra.py`, into the non-fit module
   `seed_rule.py`, with the descriptive list `("log_tn",)`. `prefit_extra.py` stays untouched, so every extra
   unit's code tie (B-3) holds.
2. The freeze candidate is regenerated without TabPFN in `PARITY`. It is regenerated, never edited.
3. Each extra unit is keyed by model and holds all the targets that the model serves.
   - The 114 P units of `xgb_v4clr_context` (2 routes × 19 domains × 3 seeds) hold `log_chla` today, and must hold
     `log_doc`, `log_no3` and `log_chla`.
   - They are therefore superseded and re-fitted with the three targets, before the pre-fit closes. The old states
     are archived, not deleted, and the manifests record what each entry superseded and why.
   - XGB fits one model per target, so the re-fitted `log_chla` predictions equal the archived ones. The rehearsal
     checks this before the archive is final.
   - Cost: about 2–3 CPU-h in M3's third slot.

## 4. Label text (ruling rev1 N-3)

Every label text, NEON and England, carries the ruling's sentence verbatim:

"Comparisons are against the published methods for this task and the stamped baselines; TabPFN, a general-purpose
tabular model not used for this task, was excluded by project decision."

The withdrawn safeguard sentence is used nowhere.
