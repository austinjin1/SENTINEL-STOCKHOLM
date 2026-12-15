# Independent review: M2 Orbit round-4 model plan (draft of 2026-12-14)

**Reviewed file.** `docs/plans/round3/M2_round4_orbit_model_plan_draft_20261214.md`, sha256
`b3bd23cd20b0b6c56353b1ea7d31d8e0b5ed7b9c84c1bea95a5d04a84f82327e` (verified before reading).

**Verdict: PASS WITH CHANGES.**
- Test-L stays untouched.
- The protocol does not reuse the K2 cell for selection.
- No committed effect, A3 rule or estimand is changed.
- Seven findings (M-1 to M-7) must be fixed in the plan text before the stamp. Each is a fix to the plan text and
  needs no new data.
- The most important is M-1: the oracle "floor" is not a floor. The plan's §5 expectation rests on it.

**Read against.**
- Amendment `docs/preregistration/orbit_round3_amendment.md`: §2.3, §3, §6.3–§6.6.
- Ruling O41 `orbit_round3_lead_ruling_o41_m2l_design_20261214.md`.
- Options note `M2_round4_landsat_power_options_20261214.md`.
- The lead's round-4 decisions as relayed in the review brief.
- Code read for the leakage questions:
  - `scripts/train/orbitv3_atlas.py`;
  - `sentinel/models/orbit_v3/atlas_train.py` and `atlas_data.py`;
  - `sentinel/models/orbit/features.py` (`fit_and_inner`, `inner_block`);
  - `scripts/train/orbitv3_comparators.py`;
  - `sentinel/core/gpu.py`;
  - `scripts/train/orbitv3_atlas_queue.py`.
- Atlas segment timings (`sentinel_runs/orbit/v3/atlas/main/u*/part_*.json`) and the GPU cap file
  (`sentinel_runs/.gpu_locks/ALLOWED`) were read only.

**Information used: development only.**
- No Test-L, test-role or WQP 2024+ row (value or key) was read.
- Data inputs were the validation extracts `r4_options/valcell.npz` (`2bbe8ed6…`) and `r4_plan/valaux.npz`
  (`a400f0ed…`), plus the draft's JSON outputs. All three hashes match the draft's citations.
- The K2 cell spans 1984-05-02 to 2023-12-12.
- Everything ran on CPU at nice 10 with `OMP_NUM_THREADS=4`. Nothing was written outside the scratchpad except this
  file.

**Review scratch** (`/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/r4_review/`):

| File | sha256 (first 12) | Contents |
|---|---|---|
| `recheck.py` → `recheck.json` | `b816162ad16c` → `93f520694162` | Own block bootstrap (B 10,000, seed 20261214, not `E._boot_indices`); three oracle definitions; non-linear concentration check |
| `selrule.py` → `selrule.json` | `73cd087f8d0b` → `d00c15c13b56` | Selection-noise analysis: with vs without replacement, and a seed-unit null for rule 3 |
| `transfer.py` → `transfer.json` | `600a5cae4933` → `66f9f5963b7d` | How well a real SD_block ratio carries from one 150-block cell to another |

---

## 1. Independent recomputation (what checks out)

### Formula

The scripts implement §6.5 / O41 Q5 correctly:
- MDE80 = (z₀.₉₈₇₅ + 0.8416) × SE × √(B_val / B_test);
- z₀.₉₈₇₅ = 2.241403 (checked against `scipy.stats.norm.ppf`);
- B_test = 245 / 229.

### Binding and oracle values

All values below come from my own bootstrap implementation, with a different seed from the draft's.

| Cell | Draft (via `E._boot_indices`) | This review | Difference |
|---|---|---|---|
| Atlas, chl-a against gbm_pooled | 13.31 | **13.49** | 1.3%, Monte Carlo |
| Oracle, chl-a against gbm_pooled | 6.03 | **6.08** | |
| Oracle, chl-a against Hanly | 7.07 | **7.12** | |
| Oracle, Secchi against Hanly | 6.03 | **6.01** | |

The oracle numbers are arithmetically right **for the oracle the draft defines**. See M-1 for why that oracle is not a
floor.

### Concentration claim: confirmed non-linearly

I ran a second bootstrap that holds the top-10% blocks (by linear share) fixed and resamples only the rest, and the
reverse.

| Cell | Variance from resampling only the top 25 blocks | Variance from resampling only the other 90% | SD_block from the other 90%: draft (linear) | SD_block from the other 90%: this review (non-linear) |
|---|---|---|---|---|
| chl-a, gbm_pooled | 0.96 | 0.02 | 11.5 | 9.9 |
| chl-a, Hanly | 0.95 | 0.04 | 13.7 | 13.2 |
| Secchi, Hanly | 0.95 | 0.01 | 6.6 | 5.4 |

The draft's 0.95–0.99 shares therefore hold qualitatively.

### Linearisation (influence function of the median)

The derivation is correct:
- IF = 100·e^m·(½ − 1[e ≤ m]) / f(m), with block totals T_b;
- Var ≈ ΣT_b² / N², because ΣIF ≈ 0 at the sample median.

**It is adequate for ranking blocks, not for exact decomposition.**
- The Bahadur expansion assumes small perturbations of the median.
- Here one block is 24% of chl-a rows (`300_136`, 3,554 of 14,632) and 19% of Secchi rows. A resample holding that
  block 0, 1, 2 or 3 times moves the median well outside the local linear range. The random denominator N* adds a
  further second-order error.
- The resulting 0.83–0.96 SE ratio means 8–31% of the bootstrap variance is not represented in the linear shares.
- The draft says the shares are "a good guide, but not exact". That is fair, but the "SD_block from the other 90%"
  column should use the non-linear values above, or be marked as linear.

### Spot-checked figures, all matching `diag.json` / `floors.json`

- Per-block quantiles: −281 / −55 / −18.5 / +4.9 / +95.
- Blocks where Atlas is worse: 76 of 249 (8.6% of rows) for chl-a; 53 of 253 (2.4%) for Secchi.
- No loss in any block of 1,000 rows or more.
- Meso trophic stratum: variance share 0.90, row share 0.79.
- Meso chl-a tie: 50.9 vs 51.3.
- Sensor strata: −18.6 / −22.7 / −24.7 / −19.1.
- Signed biases: +0.38 / +0.50 and −0.35 / −0.70.
- Western Secchi blocks: +11.9 (23 of 38 blocks worse).
- No-member rows: −4.7.

---

## 2. Findings (by severity)

### MAJOR (fix before the stamp)

**M-1. The "oracle floor" is a property of one chosen definition of uniformity, not a floor. §1's "even a perfectly
uniform Atlas stays above 5.0 / 3.5", "uniformity can at most halve the ratio" and §5's expectation are not
supported.**

*What the draft's oracle is.* It sets |lnQ_o| = s·|lnQ_c|. That makes it a monotone transform of the comparator's own
errors, so 1[e_o ≤ m_o] = 1[e_c ≤ m_c] row for row. Its block contribution is then

T_b = k · Σ_{i∈b} (½ − 1[e_c,i ≤ m_c]),

which depends only on how each block's rows sit around the comparator's median, i.e. on lake **difficulty**. It does
not depend on any heterogeneity of gain.

Its SD_block is the comparator's own between-block median variability, times dD/dm = 100(s·e^{sm} − e^m). That
derivative grows with the gain, and that is the whole source of "MDE ≈ 0.23–0.33 × gain".

*Other equally "uniform" oracles with the same point estimate give very different values* (my bootstrap, B 10,000):

| Cell (point) | Uniform **relative** gain (draft) | Uniform **log-additive** gain, e_o = max(e_c − Δ, 0) | Uniform gain in **MdSA points**, e_o = ln max(e^{e_c} − δ/100, 1) |
|---|---|---|---|
| chl-a, gbm_pooled (−21.4) | 6.08 | **2.45** | 0.00 |
| chl-a, Hanly (−30.4) | 7.12 | **3.04** | 0.00 |
| Secchi, Hanly (−18.3) | 6.01 | **1.68** | 0.00 |

- The log-additive oracle is below 5.0 / 3.5 in every cell.
- The points oracle has zero variance by construction, because the median commutes with the monotone transform.
- None of the three is a bound. Which one a real model resembles is an empirical question the plan cannot answer from
  this cell.
- The oracle is also defined against **one** comparator at a time. The binding MDE is a maximum over 7–8
  comparators, and no single arm can be proportional to all of them, so even the draft's "floor" for the binding
  value is at least max(6.08, 7.12) ≈ 7.1 for chl-a, not "about 6–7".

*Implication.* The reading in the box at §1 is that a confirmatory cell needs gains of at most about 18 / 21 / 11
points, and that larger gains raise the MDE. That reading holds only under proportional error scaling. It is
directionally plausible, because MdSA-point gains scale with block difficulty, but it is not a property of §6.5.

*Fix.*
- Rename the "floor" to "proportional-gain reference".
- Report the three-oracle bracket above (6.0–7.1 / 1.7–3.0 / 0).
- Delete "at most halve" and "even a perfectly uniform Atlas stays above 5.0 / 3.5".
- Restate §5 as "the binding MDE could fall below 5.0 / 3.5 only if per-block gains in MdSA points become
  near-constant across difficulty levels; the plan has no evidence on whether any candidate does this."
- Remove the "Bounded by the oracle" wording from L1.

**M-2. The concentration and "gain heterogeneity, not losses" claims are overstated; part of the concentration is
mechanical.**

*The concentration is partly mechanical.*
- The draft's own proportional oracle, which has no gain heterogeneity at all, puts **0.97–0.99** of its variance in
  its top 10% of blocks.
- The same heavy blocks lead (`300_136` share 0.36–0.37; `302_130`; `262_191`; `260_195`).
- Concentration in a few heavy blocks is what a row-weighted median does under a block bootstrap when blocks hold up
  to 24% of rows. On its own it is not evidence about gains.

*Decomposition of Atlas's linear variance* (T_Atlas = T_oracle + R; recheck.json):

| Component | chl-a, gbm_pooled | chl-a, Hanly | Secchi, Hanly |
|---|---|---|---|
| Proportional (difficulty) part | 0.23 | 0.32 | 0.34 |
| Gain beyond proportional | 0.42 | 0.40 | 0.20 |
| Positive cross term | 0.35 | 0.28 | 0.46 |

The statement "the variance comes from how much the gain varies across a few heavy blocks" is therefore only partly
right: about a quarter to a third of it would remain under perfectly uniform relative gains.

*"Not from losses" is too strong for chl-a.* The Ozarks block `281_154`, where Atlas loses (+16.3), carries:
- variance share 0.14 against gbm_pooled;
- 0.11 against Hanly;
- 0.20 against gbm_viewA, where it is the single largest contributor.

*Fix.*
- Report the decomposition above.
- Say "mostly not from losses; one losing block carries 11–20% of chl-a variance".
- Note that the sensor-mix (0.98–0.99 "mixed") and history-member (0.97–0.99 at 24–32) block strata are confounded
  with block size: large blocks have long multi-sensor records and full member sets. The L5 and L6 dismissals should
  rest on the row-level checks, which the draft also gives, not on these block strata.

**M-3. Leakage into the fresh selection cell: the inner (early-stopping) cell and two other shared inputs are not
handled.**

*Inner blocks.*
- `features.inner_block` assigns 15% of train-role blocks (hash `inner|0|<block>`) to the inner cell.
- Every Atlas network early-stops on the dev_v5m S2 rows of those blocks (`atlas_data.cells`).
- Every GBM seed of the comparators also stops early on them (`orbitv3_comparators.py`).
- Their AquaCorr Landsat rows are never fitted, but the draft's train-role counts (33,295 / 739; 86,949 / 757, from
  `extract_aux.py`) **include** them.
- An independent 20% hash would put about 0.2 × ≈ 111 ≈ 22 inner blocks (expected value, not computed) into the
  selection cell. Those blocks' S2 labels would have chosen every candidate's and comparator's stopping epoch.
- The "fit set keeps about 590 / 605 blocks" figure is also wrong: about 739 × 0.85 × 0.8 ≈ 500 blocks remain in the
  fit if the inner cell is kept as it is.

*SSL / v1 initialisation.*
- The acquisition encoder starts from `ARM.pretrained_v1`. Its cache key depends on `norm4`, the label mean and SD of
  the dev_v5 fit rows, which include the hold-out lakes' S2 labels.
- Its SSL pixels are label-free but include hold-out lakes.
- Keeping the cache is a negligible, disclosable leak (two moments). Recomputing it is clean but changes the cache key
  and adds SSL compute the plan has not costed. The plan must choose one.

*Head standardisation* (`norm_of` on the fit cell) must be recomputed on the reduced fit set.

*Cross-block pseudo-replicates.* The §5 item 4 analogue is missing: a held-out row with a fit-set row within 100 m
on the same date.

*Fix.* Before any fit, state all of the following:
- (a) the hold-out is drawn **only from non-inner train-role blocks**. The inner cell stays as it is, for stopping
  only, and no inner block is scored.
- (b) the choice on the `pretrained_v1` cache: keep it and disclose, or recompute and cost it.
- (c) head and GBM normalisation recomputed on the reduced fit set.
- (d) held-out rows with a fit-set row within 100 m on the same date are dropped, with their count registered.
- (e) the exact hash: string format, then `int(hexdigest[:12], 16) / 16**12 < 0.2`, as `inner_block` does it.
- (f) the realised hold-out's keys-only composition (blocks, rows, block-size quantiles, number of blocks with 1,000
  rows or more) is recorded at the stamp, with **no re-draw allowed**.
- (g) round-4 runs write to a new run root, for example `orbit/v4/…`, never to `v3/atlas` or `v3/comparators_L`.

**M-4. The candidate set is not fixed in advance.**

*Under-specified candidates.*
- C1 is "a regime-gated head ... **or** GBM-residual stacking". That is two recipes behind one label.
- The GBM-residual form also builds a comparator into the arm, the same objection as C4. It needs cross-fitted
  (out-of-fold) GBM residuals, or the in-sample GBM residuals leak.
- These constants are unspecified:
  - C1: the number of experts, the gate inputs and the gate architecture;
  - C2: the weight of the median term;
  - C3: the cap and normalisation of the weights.
- §2.3 set the standard that "every constant is fixed now; none is tuned".

*C4.* It is defined as "the C-winner + gbm_pooled", so it is a second-stage candidate chosen after the first-stage
selection.

*Fix.*
- Make C1 the MoE gate only. Drop the stacking alternative, or make it its own candidate.
- Write every constant of C1–C3 into the stamped plan.
- Pin the candidate code (code pin plus smoke test plus review) before the first fit, as the round-3 driver's
  `require_round3_stamp` / `require_code_pin` already require for Atlas variants.
- Record each candidate in `configs_tried` as a selectable configuration.

**M-5. C4 and C3 are in the wrong roles.**

*C4 (ensemble with gbm_pooled).*
- It is a legitimate predictor, but not a legitimate way to make a claim against gbm_pooled while still calling the
  arm "Atlas".
- Half of its error is gbm_pooled's, so its paired difference against gbm_pooled has SD_block shrunk mechanically.
  That is the degenerate route rule 1 is meant to block.
- It changes the §6.3 arm ("Arm: Atlas only").
- It sits outside the lead's remit, which is model work towards more uniform per-lake gains.
- On the K2 cell, the draft's own L2 numbers show it would **fail rule 1**, but the L2 row does not say so: Secchi
  gain −1.96 against R-10 and −3.41 against gbm_hist, both short of 3.5 (`floors.json`).
- The A5 "baseline-only control" it would need already exists: the R-10 average.

*C3 (block reweighting).*
- It is called a "negative control", yet it is selectable and is first in the tie-break order.
- It is also not a negative control: reweighting is a direct attempt at uniformity, so it is a lever test.
- A negative control for rule 3 is a change that should **not** alter uniformity, namely R0 at a second seed unit.

*Fix.*
- Remove C4 from the selectable set; keep it at most as a descriptive row.
- Keep C3 as a selectable lever, without the "negative control" label.
- Add **R0′ = R0 at unit 1** as a non-selectable negative control (about 9 GPU-h). It calibrates rule 3 on the actual
  selection cell. On the K2 cell, the seed-unit null gives P(SD ratio ≤ 0.75) ≈ 0.0003 (`selrule.json`), so R0′
  passing rule 3 against R0 would show a broken pipeline, not chance.

**M-6. The selection metric ignores the registered primary estimand.**

The binding MDE uses the **natural** statistic, as O41 Q5(a) rules. But the label (O41 Q6) needs the primary
**unit-balanced k ≤ 10** intersection–union test (IUT) to reject. Its validation MDE80 is larger:

| Target | Natural MDE80 | Unit-balanced k ≤ 10 MDE80 |
|---|---|---|
| chl-a | 13.31 | **18.42** |
| Secchi | 10.33 | **10.84** |

Its variance structure also differs: it down-weights the heavy blocks the plan targets.

A candidate selected to make the natural binding pass could leave the primary test badly underpowered. That is the
outcome A3 exists to prevent.

This does not change any rule; the plan simply needs to report the registered estimand.

*Fix.*
- Add the unit-balanced k ≤ 10 SD_block and MDE80 (O39 rank rule on the selection-cell keys) as a co-reported metric
  for every candidate.
- Either require it to improve on R0 as well, or state in §5 the expected power of the primary test at the selected
  candidate's unit-balanced MDE.

**M-7. The post-selection path is not fixed in advance.**

*Rule 2 at three units.* If the selected candidate fails rule 2 when units 2–3 are added, the plan does not say what
happens: fall back to the runner-up, or stop.

*Rule 3 at three units.* The 3-unit check of rule 3 compares a 3-unit ensemble with R0 at one unit. That is not like
for like. On the K2 cell, the ensemble's SD_block is 1–4% lower than single units (56.4 vs 56.8–58.4), so the
comparison mildly favours the candidate.

*The K2 confirmation has no decision attached.*
- That step is the one use of a cell already spent on K2, on the binding computation, on this diagnosis and on the
  options note's seven estimands.
- The plan does not say which K2 outcome leads to which action. "No further selection follows" is not enough,
  because a go/no-go on an amendment is itself a selection.
- The new arm would also need the §6.6 K2 kill: every seed unit beats every claim comparator on the K2 cell.

*Fix.* Pre-declare all of the following:
- (a) if the 3-unit re-check fails, **stop** (null result), with no fallback;
- (b) re-check rule 3 like for like: units 2–3 of R0 (+≈ 18 GPU-h), or each candidate unit against the matching R0
  unit;
- (c) a decision table for the K2 confirmation:
  - the new arm's binding MDE80 > effect, or the K2 kill fails: Test-L stays Atlas-descriptive and round 4 is reported
    as a development result;
  - otherwise: the result goes to the lead as an input for an amendment, and no Test-L action follows automatically;
- (d) Atlas's registered binding (13.31 / 10.33) and Test-L's descriptive status are unaffected whatever the outcome;
- (e) disclosure that the K2 number is a development estimate on a cell that shaped the levers. It is not
  independent.

### MINOR

**m-1. Selection noise is understated.**
- `selnoise.py` draws 150 of the **same** 249 blocks without replacement. That shares about 60% of the blocks and
  ignores the finite-population correction.
- Drawn with replacement, which is closer to an independent train-role cell, one model's SD_block CV is **20–27%**,
  not 13–19% (`selrule.json`).
- The 25% margin of rule 3 is not "beyond the one-model noise band". It is justified by the **paired** noise
  instead:
  - two equal recipes (seed units) give an SD_block ratio with p05–p95 of 0.86–1.16, and P(≤ 0.75) ≈ 0.0003;
  - a genuinely different model's ratio carries between 150-block cells with a 90% interval of about ±0.12–0.18
    (`transfer.json`; for example, a true ratio of 0.80 passes 11% of the time and 0.68 passes 86%).
- *Fix:*
  - restate the justification in these terms;
  - report a block-bootstrap CI of the candidate / R0 SD_block ratio on the selection cell;
  - correct the CV figures.

**m-2. The selection cell differs from the K2 cell.**
- It covers train years only (≤ 2021). The K2 cell runs to 2023 (2022–23 rows: 7.2% chl-a, 3.7% Secchi).
- Its heavy blocks are different lakes, whereas K2's variance comes from `300_136`, the Florida blocks and
  `281_154`.
- The lead asked for round 4 to be "judged on validation". A train-role hold-out with one K2 confirmation is a
  defensible departure, and in my view a better one, but it is still a departure.
- *Fix:* state both differences as limitations, and ask the lead to accept the hold-out design explicitly at the stamp.

**m-3. Lever–diagnosis ties.**
- L1 ties to the meso finding, but meso's 0.90 variance share comes with a 0.79 row share, so it is mostly a matter
  of row volume. Raising meso gains may also *raise* the proportional part (M-1).
- L4 is labelled "small or negative" while C3 is funded.
- *Missing candidates:*
  - (i) a direct uniformity objective, for example a group-DRO or per-block loss-dispersion penalty over training
    blocks. It is the most direct lever for "more uniform per-lake gains", and C3 is a weak proxy for it;
  - (ii) any lever for the one losing heavy block (`281_154`, the Ozarks reservoir; 11–20% of chl-a variance) or for
    the western Secchi losses.
- Seed averaging is rightly not funded: per-unit and 3-unit SD_block differ by only 1–4%.
- *Fix:* either replace C3 with (i) or add (i) under the cap, and note (ii) as unaddressed.

**m-4. Compute and GPU rules.**
- *What holds:*
  - 33.1 GPU-h for 9 networks: 23 segments, longest 1.82 h, `budget_minutes: 105`.
  - The host cap file is `0,1,3,4,5,6,7,8,9`. `sentinel.core.gpu` fails closed and the queue strips any wider
    `SENTINEL_GPUS`, so GPU 2 is safe.
  - The ≈ 90 GPU-h sum is arithmetically right for the listed steps.
- *What is missing:*
  - R0 units 2–3 (≈ 18; M-7);
  - R0′ (≈ 9; M-5);
  - any SSL re-pretraining (M-3);
  - code-pin and smoke runs;
  - Hanly / Rubin refit time, recorded as "not recorded".
- A realistic total is **≈ 115–120 GPU-h**.
- The "8 GPUs" wall-clock assumes 8 concurrent cards. The cap has 9 cards shared with other workstreams, and the
  queue's documented default is 3 at once. At 3 cards, the GPU wall clock is about 1.5–2 days before review gates.
  The draft's "2–3 days" is plausible only at 5–8 cards.
- One stale comment in `orbitv3_atlas.py` line 79 reads "SENTINEL_GPUS=2,3,4,5". It is not used, because the cap
  file governs, but it should not be copied into round-4 launch commands.
- *Fix:* update the table, state the concurrency assumption, and launch with `--gpus 0,1,3,4,5,6,7,8,9` or narrower.

**m-5. Small numeric and wording points.**
- "Atlas today runs at about 0.61–0.62 × the gain": for the Secchi binding comparator, 10.33 / 18.3 = 0.56. The 0.61
  is the maximum over comparators (R-10), so say which.
- §5's "about 6–7 for chl-a" should be "≥ 7.1 at the binding maximum, under proportional scaling" (M-1).
- §3's hold-out block counts are expected values from an unrealised hash, so mark them "≈ expected".

---

## 3. Answers to the brief's questions

1. **Does the diagnosis support its claims?**
   - Concentration: yes, confirmed non-linearly.
   - "Gain heterogeneity, not losses": partly. It is overstated (M-2).
   - The floor: the formula is right and the numbers reproduce (6.08 / 7.12 / 6.01), but it is not a floor (M-1).
   - The influence-function linearisation is valid for ranking. The 0.83–0.96 agreement is adequate for that, not for
     exact shares.
2. **Leakage and forking.**
   - Test-L is untouched: yes. `guard_table` is used, the lock / draw / pins / bundle are unchanged, and no test-role
     path is involved.
   - The K2 cell is not reused for selection: yes.
   - The fresh cell is clean only after M-3 (inner cell, SSL `norm4`, standardisation, pseudo-replicates).
   - Refitting the comparators on the reduced set is correct and necessary.
   - The candidate count and rule are fixed in form but not in content (M-4).
   - The K2 confirmation is procedurally consistent with §6.5 as a development step, but needs M-7's decision table
     and disclosure.
3. **The eligibility rule.**
   - It is coherent with §6.5 and A3. Using the committed effect as a gain floor is a stricter development use, not a
     change.
   - No effect, estimand or rule is altered.
   - It does, however, optimise the natural binding while ignoring the registered primary estimand (M-6).
   - Rule 3's margin is sound, for the paired reason given in m-1.
4. **Levers.**
   - L1 and L3 are tied to the diagnosis, though their direction on SD_block is uncertain.
   - C4 is not legitimate as an Atlas claim against gbm_pooled, and would fail rule 1 anyway (M-5).
   - C3 is not a negative control (M-5).
   - Missing: a direct dispersion objective and a fix for the losing block (m-3).
5. **Feasibility.** GPU rules are satisfied and enforced in code. The compute is about 25–30 GPU-h short once the
   M-3, M-5 and M-7 fixes are in, and the wall clock depends on concurrency (m-4).
6. **Honesty.**
   - The draft discloses a great deal.
   - Over-claimed: the floor (M-1); concentration as gain heterogeneity (M-2); the selection-noise CV (m-1).
   - Omitted: L2's failure of rule 1 (M-5); the primary estimand's power (M-6); the inner-cell overlap (M-3).
