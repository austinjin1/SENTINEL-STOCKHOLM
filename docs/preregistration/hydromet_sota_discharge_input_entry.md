# M6 SENTINEL-Hydro — pre-registration entry: discharge as an input (flow-scaled thermal members)

**Status: submitted for the lead's stamp. NOT stamped, and no fit of this entry has run.** Written by the lever
engineer from the lead's design specification `docs/plans/architecture_research/LEAD_DESIGN_discharge_input_20261113.md`
(sha256 `c920c1b92f95285dab37bf542a364b4fadb1979f5603d3f183d4ff80dbc270e2`, registry row `ea6f8bfa0788`) and its
addendum 01 (sha256 `ea77e881798704a6f83cdea20bb31dea465bcace2dff21a427b35c8ecb368b7f`, row `5281441b0a04`), both
0444. Where this entry and those files differ, they win; where this entry is silent, they govern.

Evidence this entry rests on: the shared-residual diagnostic of 2026-11-13 (rule `1414b7e3…6d9be` mtime 16:44:08,
addendum `756fd3eb…8b6f` mtime 16:53:25, both sealed before any statistic existed) — S = 0.734 / 0.733 of the error
variance common to three unrelated families, K = 0.512 / 0.567, R²_cv **negative** (−0.228 / −0.497) against
in-sample 0.132, verdict **indeterminate** on both temperature endpoints and **not computable** on both DO endpoints
(13 basin groups against the pre-registered minimum of 15).

## 1. The two checks the addendum requires, done before this entry was written

**(a) Provenance of the Q̂ on disk — PASSES on split and coverage, and FAILS one leakage test.** The three artefacts
`sota_gbm_C2a_s{0,1,2}/qhat.npy` (40,019,840 B each, float32, shape 1712 × 5844, dates 2005-10-01 … 2021-09-30) were
produced by the pinned lever code during the C2a runs on 2026-11-10 (TRAINING_LOG entries
`SOTA/sota_gbm_C2a_qstack`), under the same FINAL split `docs/preregistration/sonde_split.json` and the same 1,712
FINAL train-role site set the inner cell comes from. All 256 inner sites are present. No registry result row names
any `qstack` or `air2stream_q` model, consistent with the addendum's finding that this pathway has never been
evaluated.

**But the discharge GBM's early stopping used inner-cell observations.** In `sentinel/hydromet_sota/gbm.py`,
`QStack.fit_oof` builds its early-stopping validation set from the **inner** sites' discharge rows
(`vs, vt = _q_rows(aux_q, inner_idx, tmask, None, seed)`; `qstack_info.json` records `n_inner_rows` = 712,559), and
the resulting `best_iteration` — 755 / 649 / 411 for seeds 0 / 1 / 2, so demonstrably data-dependent — then sets
`n_estimators` for every fold model. Inner sites themselves receive Q̂ from that full model
(`qhat[others] = _predict_full(...)`, inner sites being outside `fit_idx`).

No inner-site **row** entered the discharge model's training set, and no temperature or DO label was involved: the
leak is one scalar, the stopping iteration, selected on inner-cell **discharge** observations. It is small. It is
also exactly the kind of optimism this campaign has refused elsewhere, and the decision cell for this experiment is
the inner split. **Therefore: the Q̂ on disk is not used to produce any claim-form number of this entry.** §4 states
what is used instead.

**(b) Coverage over the inner cell — complete, counts only, no value read.** Of 256 × 5,114 = 1,309,184 inner-cell
site-days, **1,309,184 (100.00 %) carry a finite Q̂**, identically for all three seeds; 256 of 256 inner sites have
≥ 60 finite days. Within the diagnostic's approved cells: 463,000 of 463,000 for `temp_c_mean`, 483,786 of 483,786
for `temp_c_7dadm`, 144,500 and 143,616 for the two DO endpoints — 100 % in every case. This is expected rather than
lucky: Q̂ is a model output from forcings, which exist everywhere, which is also why the member needs no gauge at the
prediction reach. Coverage of *observed* discharge over the inner cell is a separate count and is reported before
step 2 if step 2 is ever reached.

## 2. Scope, and what this entry may never conclude

- **Inner split only.** The 256 reference inner sites × train block. No validation number, no test number, no
  track-N cell, no England row. `HOLD_VAL_SCORING` is untouched and this entry does not ask for it to be lifted.
- **G-DO stays closed** whatever any number here returns, and this entry does not reopen it, the D2 stop, or the
  arch-v2 round's negative.
- **The DO endpoints are out of scope**, because the diagnostic returned *not computable* for them (13 groups
  against a minimum of 15). DO is **unanswered, not answered negatively**; my earlier reading that DO carries the
  headroom remains untested and needs more groups, not a different model. No sentence of this entry's reporting may
  treat "not computable" as "no effect".
- **No claim is made by this entry.** A claim needs a separate stamped decision, and under amendment A4 no lever
  model is or can become a claim candidate this round; whether the flow-scaled member is claim-*eligible by
  construction* (it needs no gauge) is a property of the member, not a licence.
- **Lever budget.** Step 1 calibrates **physics** members; it trains no EA-LSTM and spends none of the ≤ 8 EA-LSTM
  configurations (4 used). If step 2 is ever authorised it introduces a neural configuration and the entry for it
  must say which budget it draws on.

## 3. The arms

**Step 1 — DEPLOYABLE, first (addendum §2).** The two flow-scaled physics members already implemented and never
evaluated: `air2stream_q_regional_ws` (`sentinel/hydromet_sota/physics.py::Air2StreamQ`, the θ^a4 flow scaling of
Toffolon & Piccolroaz 2015 driven by Q̂) and `dosat_ratio[air2stream_q_regional]_ws`. Calibrated, not trained by
gradient descent; no new architecture; no GPU in the ordinary case. Comparators: the unscaled
`air2stream_regional_ws` and `dosat_ratio[air2stream_regional]_ws` on identical rows, so the flow scaling is the
only difference.

**Step 2 — ORACLE, contingent and never a claim.** Run only if step 1 fails, and only under a further stamp. Its
purpose is to separate *"discharge carries no information for this residual"* from *"our Q̂ is too poor a
reconstruction of it"* — opposite consequences, otherwise indistinguishable. Every condition of the specification
binds: observed in-situ discharge at the prediction reach, the oracle label on every row and in every sentence
(*this configuration uses observed in-situ discharge at the prediction reach and is therefore not a deployable
claim; it measures available headroom only*), and a code refusal to register it as a claim candidate.

## 4. Q̂ for the claim-form number

Because of §1(a), the claim-form number is computed with a **rebuilt Q̂ whose early stopping never sees an inner-cell
row**: the stopping set is drawn from held-out **fit** basin groups instead of the inner sites, everything else
identical (same features `QHAT_NAMES`, same LightGBM settings, same 5 folds by basin group, same seeds 0/1/2). This
is a declared change to `QStack.fit_oof`, made before any number of this entry exists, and the rebuilt artefacts are
written beside the originals rather than over them.

The existing Q̂ is used only as a **smoke check** that the pipeline runs end to end, and any number it produces is
labelled `qhat_leaky_stop` and may not be quoted as a result. If the lead prefers, both can be scored and the
difference reported as the size of the leak; that doubles the step-1 cost and I do not propose it by default.

## 5. The bar, and an unresolved comparability question the lead must settle before the stamp

**The bar is computed, not chosen: 3-seed claim-form J_sonde ≤ 0.10958**, the G1 single-reference level
(`g1.sel` 3-seed mean, registry rows `bb41e4263398` / `e370326c424b` / `5f702b67b37e`), 0.01040 below our 0.11998
claim form, 8.67 % of it. A claim must beat R-TD (0.12085) **and** G1 (0.10958) **and** G2 (0.10976) **and** P
(0.14544), so G1 binds. All figures are 3-seed means with superseded rows dropped.

**Unresolved, and I will not fit until it is settled:** J_sonde is the arch-v2 inner criterion, and the comparator
figures were produced by arch-v2 code on arch-v2's inner rows with its standardisation. A J_sonde I computed myself
for a physics member would not be guaranteed to be the same statistic on the same rows — the same objection the lead
upheld for the joint validation step, where the cell-entry rule makes the row set a function of the model set. So
**the claim-form J_sonde for these members is produced by the same code and rows that produced G1's figure**, either
by the arch-v2 engineer through the lead or by the lead's own scorer; I supply the members and their inner-row
predictions. If the lead rules instead that I compute it, the entry needs the exact criterion definition,
standardisation constants and row set in writing first, and that ruling is recorded here before the first fit.

I report in parallel, on my own inner cell and in my own metric, the primary inner MSE of the flow-scaled member
against the unscaled one. That number is mine, it is honest, and it is **not** the bar.

## 6. Stop rule, written with its arithmetic before the first fit

A `stop_rule.json` is written before the first calibration starts, holding: the bar 0.10958 with the arithmetic above;
the comparator rows; the rule that an arm continues only if its 3-seed claim-form J_sonde is ≤ the bar; the smoke
label `qhat_leaky_stop`; and the declared cost and bound of §7. The lead checks its mtime against the first fit's
start time, as with D2's `stop_rule.json` at 14:39:32 against the first fit at 14:39:45.

## 7. Cost, declared with its basis and bounded

Step 1, CPU only, ≤ 6 threads, sequential, no GPU in the ordinary case. Basis, from this machine's own logs rather
than an estimate: the three C2a discharge-stack (`gbmq`) jobs took **34.7, 34.6 and 40.8 min** (2026-11-10
18:35:41→19:10:21, 18:35:43→19:10:17, 22:29:35→23:10:21), under a 1-minute load of 24.7–39.2; the C2a physics job,
which calibrates four members including the flow-scaled pair, took **35.3 min** (2026-11-11 00:07:42→00:43:02) with
one GPU; the CPU-only `phys:C1a` job, two members, took **18.5 min** (2026-11-10 22:10:53→22:29:25).
**Declared expectation: ≈ 1.8 h wall clock for the three rebuilt Q̂ seeds run sequentially, plus ≈ 0.6 h for the two
members and their scoring, so ≈ 2.4 h in total. Bound: 5 h, after which the job stops and reports.** A CPU-only
air2stream calibration may run longer than the GPU-assisted 35.3 min above, which the bound absorbs.

**Correction, 2026-11-14 01:58 EST:** the first write of this section said "about 1.4 h per seed" for the
discharge-stack rebuild, with a 4.5 h expectation and an 8 h bound. That came from my recollection of the C2a lane
rather than from its logs; the logs give 34.7–40.8 min per seed, so the expectation and the bound are replaced with
the figures above and the error is left visible rather than silently fixed. No other paragraph was touched and no
number of this entry exists. If a GPU is ever used for the air2stream calibration, rule 7 applies at launch — an explicit permitted
card list and a memory figure, the list holding every card passing all three tests, and no launch if none passes.
GPU 2 is never ours, and the current holder of GPUs 2, 3, 4, 6, 7, 8 and 9 is another user.

## 8. Registry and reporting

Experiment `M6SOTA/discharge_input_v1`, workstream `M6-hydromet`. Every row carries: the member name, the seed, the
Q̂ provenance (`qhat_clean_stop` or `qhat_leaky_stop`), the inner-cell row counts, the bar and whether it was met,
the sha256 of this entry and of the stop rule, and the prereg snapshot row. Rows produced under step 2, if it ever
runs, additionally carry the oracle label of §3 and are refused as claim candidates in code.

Reported whatever it returns, including a null result, and with these standing bounds attached: that the inner split
decides nothing about validation or test performance; that DO is unanswered rather than negative; and that the
references-only stack and the G1/G2 single references are reported wherever an arm's number is reported.

## 9. Times

Written 2026-11-14, with the filesystem mtime of this file authoritative and reported to the lead with its sha256.
No fit, no calibration and no scoring of this entry has run at the time of writing; the only computation done is the
two counts-and-provenance checks of §1, which read no observation value.
