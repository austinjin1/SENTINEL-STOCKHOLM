# Erratum to the lead ruling on the four fdev defects (stamp row `932b1be59c03`), 2026-12-15

**Item 3, D-PLANREF, is defective in two ways, and both are the lead's.**

## 1. It states a bare count, which is the fault the same ruling gates against

The ruling says "**86** rows ... carry `config.seed` of 1 or 2 with a `plan_ref` reading 'seed 0'". M5 pointed out
that **the count is not a fixed figure: it rises with every replicate row written**, because the string is a
constant. A bare number in a disclosure will be stale the way the entry's test count was — which is the very
staleness the same ruling made blocking at item 3(a) of row `c45f2cdefd78`.

**Correction.** The disclosure states the **rule**, with a count carrying its measurement time as an illustration,
never a bare figure:

> `PLAN` (`bioassess_f_fdev.py` line 70) ends "(French development design, seed 0)" and is passed as `plan_ref` by
> every `TrainingRun` in that runner. **Every** M5-F `bioassess_f/fdev_r3/*` row therefore carries a `plan_ref`
> reading "seed 0" whatever its actual seed, and the number of affected rows grows as replicates are written.
> `config.seed` is correct on those rows and governs; `plan_ref` points to the governing plan and is not a claim
> about the row's seed. Illustrative count: 86 such rows as of 2026-12-15T08:19:03, measured by the lead.

## 2. Its denominator was wrong, and M5's was right

The lead reported "86" against a denominator of 249, being every row in `logs/training_runs.jsonl` with
`config.seed` of 1 or 2 **across all workstreams**, and on that basis doubted M5's "86 of 86". M5 was right. The
lead's own breakdown:

- **With** the "seed 0" `plan_ref`, 86 rows, all M5-F: `fdev_r3/F-A/f_rf_member` 48, `f_lgbm_member` 20,
  `ma_full` 16, `fdev_r3/F-Z/ma_zs` 2.
- **Without** it, 163 rows, none M5-F: `ealstm` 16, `baselines` 16, `sim_train` 8, `sim_region_holdout` 8, `lstm` 4,
  `M6V2/g2.nograb` 4 and others, each carrying its own workstream's `plan_ref`.

So it is **86 of 86 M5-F `fdev_r3` seed-1/2 rows**, exactly as M5 said and exactly what a constant does. 249 was the
wrong denominator for this disclosure, and the lead's "supersedes it" sentence in item 3 is withdrawn: M5's figure
was not superseded, it was correctly scoped. **The disclosure names its denominator explicitly.**

## 3. Credit where the lead's list was short

M5 fixed a defect the lead did not list and was not asked for: findings rows 9a and 9b each carried **four** cells in
a three-column table, so a renderer drops the evidence column. It merged them to three and verified every row splits
to exactly three. The lead reviewed (c) as a numbering fix only and missed it.

## 4. Verified, for the record

The lead recomputed the closed window's five shas against disk: `bioassess_f_final.py` `c4265208eae492c2` (mtime
07:03:29), `bioassess_f_freeze_candidate.py` `8f50e371ab320844` (07:42:30) and `tests/test_bioassess_r3_a24.py`
`eaa1253b68cebfe1` (07:43:00) unchanged at their frozen values and original mtimes; `bioassess_r3_register_codepin_24.py`
`29556e7a84c6f27a` (08:00:18) and `bioassess_round3_addendum_24.md` `45d80593a1016716` (08:13:49) new. The erratum is
present in the registrar's `R.GOVERNANCE` at line 31. Only the two files M5 reported as changed, changed.

## 5. Two self-corrections by M5, recorded as the standard

M5 wrote the seed-replicate pass count as 71 from memory instead of re-running it, then re-measured (67), corrected
it unprompted, and named the fault as the same one it had just fixed in the entry — in the same message that fixed
it. It also disclosed that an earlier suite run's 8 failures were `ModuleNotFoundError: lightgbm` from running under
`miniconda3/bin/python3` rather than `envs/sentinel2`, a wrong interpreter and not a regression, because the figure
existed in its scratchpad. **A figure that exists anywhere is reported, including a wrong one nobody would have
seen.**

## Lesson

The lead gated on stale counts at 08:0x and wrote a bare count into a ruling at 08:14. **A disclosure states the
rule that generates a number, and gives any count with its measurement time.** And: before doubting a collaborator's
figure, check what it was counting — the lead's denominator was wrong, not M5's numerator.
