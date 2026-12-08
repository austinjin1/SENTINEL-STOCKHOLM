# M6 SENTINEL-Hydro, round 3: deviations and records, entry 01 (2026-12-07)

**Written by** the M6 workstream agent (AI-assisted). Append-only: a later correction is a new entry.

**Scope:** what changed or went wrong between the stamp of the round-3 amendment (row `db6424d853f4`) and the first LORO-dev fits. No entry here changes a claim rule, test block, estimand, comparator or committed effect.

---

## D1. Erratum in the K2 stop rule (noted by the lead, 2026-12-07)

- `$SENTINEL_RUNS/hydromet/round3/gates/stop_rule_K2.json` (written 22:42:12 EST, 0444, pinned in code-pin entries v1 and v2) says "amendment §8 budgets".
- **The Budgets table is in amendment §9** ("Compute, provenance and order of work").
- The budget values in the file are copied from the §9 table and are correct.
- The file is not edited.

## D2. US common pool rebuilt before any fit: the mixed-sensor DO rule

- **What went wrong:** the first build (17:40 EST) flagged a site as "mixed-sensor DO" whenever its DO statistics carried different NWIS `ts_id`s. NWIS gives each statistic (mean, min, max) its own `ts_id`, so this flagged 517 sites, nearly every DO site.
- **The fix:** the rule now maps each `ts_id` to its sensor (`loc_web_ds` in `raw/usgs_dv/dv_series_catalog.parquet`). A site is mixed if, on some day, its DO statistics come from more than one sensor. That leaves **8 sites**.
- **The rebuild:** about 22:35 EST, in `scripts/data/hydromet_r3_us_pool.py`.
  - Only `locations.parquet` changed (`d3ea1ca2…`). The statics and the grab-duplicate tables are byte-identical.
  - The first build is archived in `processed/hydromet_r3_pool/superseded_20261207T2240/`, with a README. No fit ever read it.

## D3. K1: attempt 1 failed, one fix, attempt 2

- **Attempt 1** ran at 22:43 EST, before any code-pin entry existed. It failed:
  - At C1-A step 0 the loss was finite, but the gradients were NaN. `train.loss_fn` squared NaN differences and selected the observed cells *after* the square, so 0 × NaN reached the backward pass.
  - Adam then made every parameter NaN, and step 1 crashed with loss None.
  - **The cause was confirmed:** a replay on GPU 8 showed the non-finite gradients in the encoder at step 0 and all predictions NaN at step 1; a toy check reproduced 0 × NaN.
- **The one allowed fix** (`gates/stop_rule_K1.json`):
  - `train._masked_sq` masks the difference before the square.
  - The sampler and station weights count a grab row only if it has a time; the loss cannot use one without.
  - Regression tests are in `tests/test_hydromet_r3_train.py`.
- **Attempt 2** ran under code-pin entry v2. Its result is in D7.

## D4. Code-pin entry v1 superseded by v2 before any fit

- **v1** (row `26c23ea2fa0b`): its computed import closure missed modules that the pool loader and the frozen references import inside functions (`gso_mt.data` and its imports).
- **v2** (row `84f68781cb23`, sha `b03086e8…`, 79 files) supersedes it with that reason. No fit ran under v1.
- `r3/pins.verify_entry` refuses a superseded entry. It also refuses an entry that lacks a registry row with `pre_review = true`, or that does not pin the calling script and its gate rule.

## D5. Order inside the C1 stage (cap of 3 neural configurations)

- **Configuration B** needs the fold's clean-stop Q̂ in the common schema. That Q̂ is built in a later entry, and B fits only after it exists.
- **The free head** is fitted after the A/B selection, in the selected configuration. Fitting a free head for both A and B would make four neural configurations, over the amendment's cap of 3.
- **C1-A** starts first, on all six folds.

## D6. Pc: donor candidates follow the frozen contract

- The frozen `Air2StreamRegional.fit(data, fs, fit_idx, inner_idx)` makes both sets donor candidates.
- So in each fold, Pc's donors come from the fit locations **and** the early-stopping sonde sites.
- C1 does not train on the early-stopping sites; they only pick its epoch. This makes the comparator slightly stronger, which is conservative against C1.
- Pc's early-stopping J_T is therefore descriptive. Its own donor sites are excluded from their own predictions, as the frozen code does.

## D7. Records of the order of work

- **R-DOT:** the paper's repository holds only a README, so the DO cells of the round-3 families are descriptive (`docs/records/hydromet_rdot_repo_check_2026-12-07.md`). The lead accepted this on 2026-12-07.
- **England daily QC:** blocked until M1 resealed `sonde_ea_split.json` into the E-3 contract (lead row `0942e7130464`). It was then run, counts only.
- **K1 attempt 2** (23:0x EST, under entry v2, GPU 8; `$SENTINEL_RUNS/hydromet/round3/smoke/k1_smoke.json`):
  - Gradients were finite in every arm, so the D3 fix works.
  - **Speed:**

    | Arm | s/step | K1 |
    |---|---|---|
    | c1_A | 0.348 | FAIL (limit 0.30) |
    | c1_B | 0.489 (synthetic θ) | FAIL |
    | free_head_A | 0.026 | pass |

  - **Strict reading** of `stop_rule_K1.json`: c1_A has now failed twice, so it is dropped. c1_B failed for the first time, so it gets its one fix.
  - **Alternative reading:** attempt 1 crashed the harness before any arm was assessed, so both C1 configurations get one fix.
  - **Put to the lead for a ruling** on 2026-12-07. No C1 fit has started.
