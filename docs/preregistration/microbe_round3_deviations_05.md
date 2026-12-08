# M3 SENTINEL-Microbe — round-3 deviations file 05: no TabPFN anywhere (England H3 and the NEON look)

**Date:** 2026-12-08. **Author:** M3.

**Authority.**
- The user's decision of 2026-12-08: "wait no don't compare against tabpfn don't use it at all go".
- The lead ruling `docs/plans/round3/LEAD_RULING_NO_TABPFN_20261208.md` (row `e84863dd805e`). It supersedes M5 ruling
  T-5 (row `cbb21cd224e0`) for M3 too.

**Status.** Proposed. It takes effect with the lead's stamp: a lead-written `microbe/prereg_snapshot` row that maps
this path to this file's sha256. Once stamped it is never edited.

**What had been seen.** No England label. No NEON test-block label. No England prediction file exists. TabPFN has not
been run by M3 for England or for the look.

## 1. The rule, as it applies to M3

TabPFN, in every version, is used nowhere in M3's round 3: not as a model, comparator or reference; not in any
ensemble or control; not in any look. M3 neither downloads nor runs it.

## 2. NEON look (`M3/test`)

- The frozen strongest simple baselines of `log_doc` (`tabpfn_v4clr`) and `log_no3` (`tabpfn_clr`) are TabPFN
  models.
- Both targets are already descriptive under deviations 02 (F16 option 2), and they stay descriptive. Their
  baseline frames are not compared, and they carry no label.
- No other NEON comparator, candidate or baseline is a TabPFN model. The descriptive status is checked by the
  scorers (`prefit_extra.DESCRIPTIVE`).

## 3. England H3 (`M3E/test`)

**Removed.** Every TabPFN comparator (`tabpfn_clr`, `tabpfn_v4clr`), with its pre-fit states and its pinned England
predictions.
- In `plan.lists`, a TabPFN model can enter only as a head's frozen strongest simple baseline. It is dropped from
  that head's comparators.
- `models.TABPFN` is no longer a fittable name (`plan._fittable`). The England prediction step no longer verifies,
  loads or runs the TabPFN package or checkpoint.

**Descriptive heads (the integrity safeguard).** An England head whose frozen strongest simple baseline is a TabPFN
model is descriptive. It is scored and reported, never claimed.
- From the NEON candidate's frozen baselines, these heads are:
  - `log_doc`;
  - **`log_no3`, the registered head (TON)**.
- Their report carries the ruling's sentence verbatim: "TabPFN, the strongest comparator on development for this
  target, was not compared at test by the project's decision not to use TabPFN."
- The set is recomputed from the NEON FREEZE at the ids freeze, and the ids file records it.

**Consequence the lead should see.** H3's registered head becomes descriptive.
- The confirmatory England family then holds only the added heads that pass the dev02 §0 power rule and the §4.5
  counts: `log_tp`, `log_sc`, `do` in P; `ph`, `log_cl`, `do_sat`, `log_nh4` in G.
- Dev02 §0 still applies: with fewer than two confirmatory heads, no comparative claim is made.

## 4. Records

- The next England code-pin entry carries this change.
- `tabpfn_pin.py` stays in the repository, but no code path calls it. It leaves the England driver's fit modules
  (`microbe_ea_final.FIT_MODULES`).
