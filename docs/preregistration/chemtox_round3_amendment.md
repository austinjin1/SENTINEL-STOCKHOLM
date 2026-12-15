# M4 SENTINEL-Toxin (registry `chemtox`) — round-3 amendment

**Written by:** the M4 workstream, 2026-12-07, under `docs/plans/round3/LEAD_RULINGS_ROUND3_20261207.md`
(sha256 `d27480bd…b928`), section A and section B "M4 SENTINEL-Toxin".
**Status:** UNSTAMPED. **No validation number exists on any new arm, and none may be computed until
the lead stamps this file.** At writing, `results/registry.jsonl` holds 0 rows whose experiment
starts with `chemtox_round3`.

Governing texts, in precedence order: the round-3 rulings above; `chemtox_arch_v2_lead_rulings.md`
(`553be413…`, whose **F1** keeps `T1_test`/`T6a_test`/`T6b_test` descriptive and whose **L1–L11**
still bind); `RESEARCH_PLAN.md` §15; `docs/plans/sota_campaign.md`.

This amendment opens **two new tracks, T7 and T8**, and one candidate, **ChemTox-LADDER (P1)**, with
**ChemTox-XSL (P2)** as a second head on the same trunk. It changes nothing about the arch-v2 round:
its pins, its blocks and its descriptive status stand.

---

## 1. What is claimed, and the information a GBM cannot use (A4)

**P1 ChemTox-LADDER.** ECOTOX `NOEC` means "no effect observed at or below this concentration" and
`LOEC` means "effect observed at this concentration". Together they **bracket one latent threshold**;
`MATC` is their geometric mean. Every published method treats them as **point** targets. P1 models a
single latent log-concentration surface `θ(chem, species, duration)` and treats each row as an
**interval observation** of it, with:

- a declared ordering that holds **by construction** through a cumulative-`softplus` chain —
  **NOEC ≤ MATC ≤ LOEC** within a cell, **NOEL ≤ LOEL**, and chronic ≤ acute via a non-negative
  acute-to-chronic offset `log10 EC50 = θ_chronic + softplus(u_acr)`, itself a reported output with
  an interval. **`EC10`'s position relative to `LOEC` is NOT fixed**, because it is not ordered by
  definition; it is estimated;
- a proper **Tobit** likelihood — Gaussian log-density for exact rows, `log Φ` / `log(1−Φ)` for
  bounded rows, implemented with `torch.special.log_ndtr`, never by clamping a survival probability
  (which gives zero gradient on confident errors at bounded rows);
- the 14,559 explicit `>`/`<` rows entering the same likelihood as one-sided intervals;
- duration entering **only** through a monotone saturating law `θ(t) = θ_∞ − log10(1 − e^{−kt})`,
  clamped, force-cast to fp32 inside an autocast-disabled block, and unit-tested against an fp64
  reference from 1 h to 26,298 h.

**The falsifiable claim.** Row-level interval information that point regression discards is worth
≥ 0.05 log10 micro-RMSE on unseen chemistry, and **ordering-by-construction from one latent** beats
giving the same intervals to an interval-AFT GBM.

**What a tuned GBM cannot do, stated honestly.** A GBM *can* take a row-level interval
(`xgboost survival:aft`), and the interval construction is a data step that parity hands it — that
arm is **R2-with-intervals** and it is a mandatory comparator, not an ablation. What it cannot do is
tie a cell's endpoint levels to **one** latent through a monotone chain, share the duration rate
across endpoint families, and emit the acute-to-chronic offset as a coherent derived quantity, from
a single fit. That, and nothing wider, is P1's claim.

**Why the censoring rate makes this worth trying.** Svensson et al. 2025 (*AI in the Life Sciences*
7:100128) report that censored-label gains appear mainly once censored labels exceed about **35 %**.
M4's explicit `>`/`<` rows are **14,559 of 237,911 ≈ 6.1 %**, which is why a bolt-on censored loss
would have been wasted. P1's NOEC/LOEC bracket instead covers **152,517 of 223,352 rows ≈ 68 %**.

**P2 ChemTox-XSL**, as a second head on P1's trunk only. `θ` gains
`a(species) + ⟨u(chem), v(species)⟩`, where `v(species)` is a **sum of per-rank embedding tables**
(kingdom → species) under learned gates, so a species with **zero** records is still represented by
its genus, family and order vectors. The claim is **cold start** specifically: a factorisation model
must estimate a species vector from that species' own rows and therefore falls back to a mean. The
low-rank interaction itself is **not** claimed — it is published (§3).

---

## 2. D9 — settled from TRIDENT-2's own code, before this novelty section was written

Ruling D9 required the question be settled from the code, with the code quoted. The repository was
cloned into the session scratchpad (**not vendored**, nothing executed):
`github.com/StyrbjornKall/TRIDENT_2`, Apache-2.0, HEAD **`e5ad83a5fd5a71686dfe83d993924f5e7bba8e2b`**
(2026-10-05, "Uploading training data").

**Finding 1 — the regression criterion is a plain point loss.**
`src/trident2/training/train_utils.py:742-748`:

```python
if config.loss_function == "MSELoss":
    loss_function = nn.MSELoss()
elif config.loss_function == "L1Loss":
    loss_function = nn.L1Loss()
else:
    logger.warning("Loss function not matching, defaulting to L1Loss.")
    loss_function = nn.L1Loss()
```

**Finding 2 — the ordering is a hinge penalty between two point predictions**, not a statement about
one latent. `src/trident2/model/model_utils.py:58-81`:

```python
def endpoint_constraint_loss(preds, wrong_ordering_penalty_weight=0.1, margin=1e-3):
    """
    Enforces the biological ordering NOEC <= LOEC <= EC10 <= EC50.
    Each penalty fires when the lower endpoint exceeds the higher one:
      relu(lower + margin - higher)
    """
    penalty_noec_loec = (F.relu((preds["NOEC"] + margin - preds["LOEC"])).mean() ...)
    penalty_ec10_ec50 = (F.relu((preds["EC10"] + margin - preds["EC50"])).mean() ...)
    return wrong_ordering_penalty_weight * (penalty_noec_loec + penalty_ec10_ec50)
```

**Finding 3 — no censoring anywhere in the source tree.** `grep -ni` for
`censor|tobit|interval_|survival|log_ndtr|lt_mask|gt_mask|bounded` over `src/`, `scripts/` and
`preprocess_tox_data/` returns **zero** matches. A `conc_sign` column (`'='`, `'>'`, `'<'`) survives
preprocessing and is filterable (`preprocess_data.py:53, 97`), but it is only a **filter**: whatever
passes is scored by `MSELoss`/`L1Loss` on its point value, so a `>` row would be treated as an exact
observation. There is no censored likelihood.

**Conclusion, per D9: it is points plus an ordering penalty, so P1's novelty claim stands, scoped
to "interval likelihood with ordering by construction".** The contrast is now in code, not prose:
TRIDENT-2 penalises a violation *between two estimates*; P1 changes *what is estimated*.

Still **[UNVERIFIED]**: TRIDENT-2's reported numbers. bioRxiv `10.64898/2026.09.23.753795` returned
503 to every automated fetch. Per D9 its ADORE number is not needed for T7, and no statement in this
amendment depends on it. The user has been asked for the PDF.

---

## 3. Comparators (A5), and mechanical parity (A4)

Every labelled track runs all of these, on **identical rows with identical target constructions**:

| Arm | Role | Note |
|---|---|---|
| **R2-with-intervals** — `xgboost survival:aft`, `label_lower_bound`/`label_upper_bound` from the **same** NOEC/LOEC bracket P1 uses | **strongest simple baseline**, and the arm that tests P1's claim | **The parity arm that matters.** If it lands within 0.02 of P1 at pool validation, the likelihood is the whole story (kill rule 3) |
| R1 monotone-duration GBM | comparator | best arm on T6 at 0.9208 (`chemtox_arch_v2_select`) |
| R3 multitask stack GBM, **fold-clean** | comparator | the C2 re-run, experiment `chemtox_arch_v3_select` |
| `lightgbm_noemb` | **information control** | best clean arm on T1 at 1.2080 |
| **TRIDENT-2, retrained from source on the T7/T8 training side only** | **strongest published method** | Apache-2.0, HEAD `e5ad83a5`. **Its released weights are never scored on our blocks**: it trained on 560,780 ECOTOX-derived assays that cover our rows, so that would measure memorisation |
| `gpboost_published` (Zubrod et al. 2024) | published comparator | three adaptations already disclosed, all weakening it |
| **Viljanen 2023 factorization machine**, re-run from Zenodo 13284001 | published comparator, **mandatory for P2** | P2 is not run if this is not licence-cleared and reproducible (D7) |
| Web-ICE-form regression | published comparator | T8 only |
| GBM with genus/family one-hots | strongest simple baseline on T8 | same rows |
| trivial global / per-chemical / per-species / per-species×band means, `nearest_duration_carry_forward` | floors | |
| **matched baseline-only ensemble (X8)** | required whenever an ensemble is credited | |

**Parity is checked in code, not promised.** Per fold, the runner logs the row-count diff and the
column-name diff between the candidate's design and each comparator's, and **refuses to score** if
any comparator sees fewer rows, a different target construction or a different row cap. The M5-X
lesson (A4) is explicit: no comparator is capped while the candidate trains on everything.

**Not used:** the Zenodo 20470879 deposit and the "Huang 2026, *Molecules* 31:2203" citation, per
A6. The duration-law kill rests only on our own evidence (R1 wins T6 at 0.9208 inside a 0.012 arm
spread; T6a/T6b descriptive under F1).

---

## 4. Ablations (A4) — pre-declared, and a win cannot be attributed without them

| Arm | What it isolates |
|---|---|
| **A0 drop-censored** | the status quo: discard bound-only rows, as TRIDENT-1 and Viljanen do verbatim |
| **A1 point targets + endpoint one-hots** | the TRIDENT-2 / Wu / R3 form — *is the interval doing anything?* |
| **A2 hinge loss** (residual clipping, Chemprop's `bounded-mse` form) | *is a proper likelihood needed, or does clipping suffice?* |
| **A3 proper Tobit** (`log_ndtr`) | the full candidate |
| **A4 ordering penalty instead of the chain** | TRIDENT-2's regulariser against ordering-by-construction |

Reading rules, fixed now: if **A1** lands within the block's MDE of **A3**, the mechanism is not what
is working and the write-up says so. If **A2 ≈ A3**, the contribution is the data construction alone
— a smaller but still reportable result. Every arm reports its realised censored fraction, and each
is checked for the Suen & Cheng failure signature (predictions clustering at the bound).

P2 adds: free species vector with no rank sum (the published factorisation form, which must fall
back to a mean on T8); rank r = 0 (GPBoost's structure in neural form); genus-level-only `v`;
species one-hot. If the species one-hot is within the MDE of the full model, **there is no P2 claim**.

---

## 5. The round-3 universe (label-free)

Acute **and** chronic ECOTOX rows, after removing, each with a counted assertion in
`round3.build_universe`:

1. the three sealed arch-v2 block `result_id`s (`T1_test`, `T6a_test`, `T6b_test`);
2. the 28,265 spent ADORE `result_id`s;
3. the 11,437 spent prospective `result_id`s;
4. T2's six reserved classes **wholesale** — a strict superset of T2's reserved ids, so **no sealed
   file is read**.

Measured by `scripts/eval/chemtox_round3_build_blocks.py --dry-run` on 2026-12-07:

| | value |
|---|---|
| uncensored usable rows | **223,352** |
| censored usable rows (available to P1, A0–A4) | **14,559** |
| chemicals / species / genera / references | 3,793 / 1,887 / 884 / 9,975 |
| endpoint counts | NOEC 95,264, LOEC 76,325, LC50 20,473, EC50 13,291, NOEL 7,743, LOEL 4,768, EC10 3,243, MATC 2,245 |
| NOEC/LOEC **bracketing** cells | 25,957 cells covering 152,517 rows (68 %) |
| ECFP4-Butina clusters (cut-off 0.4) → **hold-out units** | 2,508 → **2,369** |
| largest unit | 15,343 rows (6.87 %); median 8 |

**Hold-out unit:** the **L2** definition unchanged — the connected component over (ECFP4-Butina
cluster at Tanimoto 0.4, `parent_key` family) — re-derived over the round-3 chemical set with the
**pinned** `arch_v2.cluster_chemicals` and `arch_v2.holdout_units`.

**The `ion1` fix (D5).** A new, versioned `ecotox_aquatic_v2.parquet` is built from a new builder
version; the pinned v1 (`beec1f81…`) stays intact and is what the counts above were computed from.
A counted sensitivity report covers the 10 affected rows in the spent prospective set and the 87 in
the T2 blocks. **If v2 changes any count in this section, the amendment is re-issued before any
fit**, never edited in place.

**The censored-row loader (D3).** A **new** loader version returns `censor_kind`; the pinned
`arch_v2_guard.load_auxiliary_rows` is untouched. R2 receives the censored rows by parity.

---

## 6. The committed effect (A3), written before the power table

**The smallest effect that matters is 0.05 log10 units of micro-RMSE**, approved by D1.
Justification from the field, and from spreads this project has already measured:

- the published ADORE `t-F2F` gap between the reproduced XGBoost baseline (0.9219, registry
  `0077d9826c91`) and our best model (chemprop 0.8725, `78fc4bf29bd3`) is **0.049**;
- the entire clean arm spread across eight tuned GBM/embedding arms on T1 pool validation was
  **0.107**, and on T6 **0.012**.

A track whose icc-1.0 MDE exceeds 0.05 is **descriptive only**.

---

## 7. T7 and T8 — the a-priori balanced draw (A2, D1)

**Form:** A2 form 1, *a seeded draw of at most k rows per independent unit*. Declared here before any
fit; executed and frozen with its sha256 by `scripts/eval/chemtox_round3_build_blocks.py` before any
fit; block label values are never read before the look.

**Seed: 20261207** for both blocks and for both the unit draw and the row draw. The draw is
deterministic: units in sorted order, rows sampled without replacement from each unit's
`result_id`s sorted as strings.

### T7 — unseen chemistry (primary)

- **Unit:** `holdout_unit`. **Share:** 30 % of the 2,369 units. **Cap k = 10.**
- Justified from counts alone: `MDE = z·s·√(1−ρ²)·√(Σ nᵤ²)/N`, which for equal unit sizes is
  `1.0253/√U` at s = 1.2, ρ = 0.9, α = 0.05. k = 10 keeps the median unit (8 rows) essentially
  whole while cutting the 15,343-row unit down to 10.

| estimand | units | rows | MDE icc 0.5 | **MDE icc 1.0** | clears 0.05? |
|---|---|---|---|---|---|
| **balanced, k = 10 (primary)** | **711** | **4,625** | 0.0257 | **0.0444** | **yes** |
| natural, row-weighted (reported; sign must agree) | 711 | 67,012 | 0.1445 | 0.2889 | no |

Composition: 1,156 chemicals, 1,080 species, 4,114 references. **Training side: 156,272 rows /
2,635 chemicals / 1,669 species — 4.9× the arch-v2 training pool.**

### T8 — unseen species, cold start (secondary, and now label-eligible)

D1 made T8 descriptive at k = 10 (MDE 0.0616). It is therefore **defined a priori on a wider
species set**, from counts alone, so that it clears 0.05:

- **Unit:** species (`latin_name`). **Eligible:** species carrying **≥ 5 rows** (1,224 of 1,887).
  **Share:** **40 %**. **Cap k = 5.**

| estimand | units | rows | MDE icc 0.5 | **MDE icc 1.0** | clears 0.05? |
|---|---|---|---|---|---|
| **balanced, k = 5 (primary)** | **490** | **2,450** | 0.0293 | **0.0463** | **yes** |
| natural, row-weighted (reported; sign must agree) | 490 | 55,567 | — | 0.3371 | no |

The sweep this choice was made from, **before** any fit, is in the amendment record: at 30 % the
same definition gives U = 367 and MDE 0.0535 (fails), and at k = 10 / 30 % it gives U = 277 and
0.0616 (D1's figure). **40 % at k = 5 is the smallest hold-out in the sweep that clears 0.05**, and
it is chosen for that reason and no other. Margin is thin (0.0463 against 0.05): if the frozen draw
realises above 0.05, **T8 reverts to descriptive** and the write-up says so.

Composition: 2,265 chemicals, 321 genera, 3,686 references; training side 167,782 rows / 1,397
species. The honest label is **"unseen species"**, never "unseen genus": many held-out species'
congeners remain in training, and the count is reported beside the result.

### Inference (A2)

Cluster bootstrap over units, **B = 10,000**, two-sided 95 %, paired on identical rows; seed-mean
paired difference over seeds 0, 1, 2 with `all_seeds_better` reported; **both** clusterings
(hold-out unit and `reference_number`); Holm across the family of (2 blocks × candidate arms); one
look per block; write-ups to `*_test_results.md`.

---

## 8. Compute and caps (A8)

- **P1: 44 GPU-h cap**, including the TRIDENT-2 retrain from source on the training side only.
  **P2: +12 GPU-h**, as a second head on P1's trunk.
- Home GPUs **4 and 5**, through `python -m sentinel.core.gpu --min-free-mb`, never a card carrying
  another user's process.
- **No job exceeds 2 h. There is no exception.** Selection is 16 configurations × 3 folds = 48 jobs
  of one configuration × one fold; every long pass and every look is chunked, with resume markers.
- At most 6 CPU threads per job and at most 4 concurrent CPU jobs.
- Disk: M4's footprint is ~165 MB against a 10 GB cap; `df -h /home/bcheng` before every build, hard
  stop below 60 GB free.

## 9. Kill criteria

1. Timed smoke over 30 min/job → fall back to the precomputed-feature trunk, **not** to fewer
   configurations.
2. **A1 within the block MDE of A3** at pool validation → no mechanism claim; report and stop.
3. **R2-with-intervals within 0.02 of P1** at pool validation → the likelihood is the whole story;
   publish that and cancel the test look.
4. Any fold-leak test red → stop.
5. TRIDENT-2's results, once read, already report an interval-censored chronic likelihood → P1's
   novelty claim is withdrawn **before any fit** and the arm becomes a reproduction.
6. P2: species one-hot within the MDE of the full model, or the Viljanen comparator not
   licence-cleared/reproducible → P2 is not run and no P2 claim exists.

## 10. Garden-of-forking-paths controls

The arch-v2 pool-validation ranking has been seen in full — all 1,384 cells, every arm, every
configuration, every fold. Therefore:

- **GF-1** The exposure is disclosed in full in `docs/plans/round3/M4_round3_plan.md` §1.2. The v2
  ranking may not be cited as evidence for any round-3 choice.
- **GF-2** Arm set, grid, fold-mean statistic, tie-break and the winner function are fixed in code
  and pinned below before the first cell. No human step between scores and winner.
- **GF-3** Round-3 arms come from the literature and the A5 comparator rules, not from v2 ranks. Any
  arm kept *because* it ranked well is named as such.
- **GF-4** A registered directional prediction for the C2 re-run, written before its first cell:
  *"R3's T1 best-config fold-mean rises from 1.0057 into 1.15–1.30, and its paired difference
  against `lightgbm_noemb` (1.2080) on T1 falls inside ±0.05."* It is recorded in every
  `chemtox_arch_v3_select` row as `extra.registered_prediction`.
- **GF-5** New blocks, new seed (20261207), new experiment keys; nothing mixes in the registry.
- **GF-6** F1 still forbids a label on T1/T6a/T6b, so the exposed selection cannot reach a label.
  Exposure can bias the arm set, never the claim.
- **GF-7** Append-only: the 192 leaky R3 cells are superseded with a reason, never deleted.
- **GF-8** An independent reviewer re-derives the per-fold auxiliary counts before any score.

## 11. Deviations recorded at this amendment

1. **C2** (review `REVIEW_REPORT_CODEBASE_2026-11-24`): the arch-v2 auxiliary rows carried each
   validation fold's held-out chemistry; only `r3_multitask_stack_gbm` consumed them. Fixed by
   `arch_v3_aux` (per-fold rebuild; the pinned readers are unchanged and still apply). The 192 R3
   T1/T6b cells are inadmissible for selection and are superseded. R2 is unaffected: its rows record
   `aux_leak_counters = {"H2": "not used: the guarded reader returns no censor_kind …"}`.
2. **W6(ii)** ADORE curation replicated as mortality-only (`EFFECTS = ("MOR",)`), correct for fish
   and wrong for the crustacean and algae tracks. Round-3 code selects effects per taxon group with
   the counts reported. `unseen_taxa.py` is pinned and not edited (L5).
3. **W8** `selection_report` bootstraps only `top_k − 1` rivals, capping the "not separable" set at
   4 of 259. Round-3 selection bootstraps every configuration within a pre-declared margin.
4. **R2 never saw a censored row** in the v2 round (the `censor_kind` guard gap). Fixed under D3 by
   a new loader version.

## 12. Pinned files and their sha256

Computed 2026-12-07. Any change to any of these before the stamp means this amendment is re-issued,
not edited.

| File | sha256 |
|---|---|
| `sentinel/models/chemtox/arch_v3_aux.py` | `befe0790b89b0e1e15aacc0eb6a90f046d12591b54af5d93715055f3b36c542d` |
| `sentinel/models/chemtox/arch_v3.py` | `daaffda07e027bdd2ed75340b15da205db28120bf58c0c33520caee939e88009` |
| `sentinel/models/chemtox/round3.py` | `d582a133599dbebfb64dc2577c596377ac4078a46feb26992aa2bdff324b0863` |
| `scripts/train/chemtox_arch_v3_rerun.py` | `3ce68ed9e13e7b518b3b03a7c3da9cb59351196d117713781d5fb60c2288219f` |
| `scripts/eval/chemtox_round3_build_blocks.py` | `b195512263333bda33b10a1ea34d5726b508b404cf75f42f0060bd592e4d9f2a` |
| `tests/test_chemtox_arch_v3_foldleak.py` | `f328ae47276555ada4b4fbdc6e777a696e2c9f9e605284598357aeedd0b6c0a4` |
| `configs/chemtox/arch_v2.yaml` | `d59caab6f68abe6491cffe7bd144107f3db0a1ac75e143cdcdb35b044626a3ef` |
| `docs/preregistration/chemtox_arch_v2_pins.json` | `e7856862a6a679f7d06e3f43a25652502601a1bddd90fc5b003b0d04382e2454` |
| `docs/preregistration/chemtox_arch_v2_lead_rulings.md` | `553be413bef252e5900023dc1dc983dd8f228a5825194ca70505cf6649c7f060` |
| `docs/plans/round3/LEAD_RULINGS_ROUND3_20261207.md` | `d27480bd9ca6631da200f2227b362c9f95c590e92a8344e53e9328739e9bd928` |
| `docs/plans/round3/M4_round3_plan.md` | `2a718a062b9715440af2030fbb76333772075aa14db64cec79fb2740dab4266c` |
| `$DATA/processed/ecotox/ecotox_aquatic.parquet` (pinned v1, 0444) | `beec1f81769aecad423e952c21bca2d0b3c899b2f0f40d80143fdab3cbf4fc9e` |
| `$DATA/processed/chemtox_arch_v2/chemtox_t1t6_split_v2.parquet` (0444) | `ab71aace46260980a6f011a561c2280fe0025226978508daa57f96493c5323a3` |
| `docs/preregistration/chemtox_arch_v2_spent_adore_ids_v2.json` (0444) | `3fa94b68ad96c9018737886430ae6d1efd3b1c52dc33b2d98b4857a87f5bd1d8` |
| `docs/preregistration/chemtox_t1_clusters_v2.csv` (0444) | `a906aac1f9dd97577ff473981a1fce5aae1a509e3fb2dcb42f8726dea2d821f5` |
| TRIDENT-2 clone (scratchpad, not vendored) | git HEAD `e5ad83a5fd5a71686dfe83d993924f5e7bba8e2b` |

**Not yet pinned, because they do not exist at writing** and must be pinned by an addendum before
any fit: the P1/P2 model module and its tests, the round-3 selection driver, the `ecotox_aquatic_v2`
builder and the D3 censored loader, and the frozen `T7`/`T8` block parquets with the sha256 that
`BLOCKS.json` will carry.

## 13. What the stamp would unlock, and what it would not

It would fix the design — universe, unit, blocks, estimands, committed effect, comparators,
ablations, statistics and outcome wording — and allow **pool-validation** work on the round-3
training side. It would **not** release any block label, authorise any look, or change the arch-v2
round: `T1_test`, `T6a_test` and `T6b_test` stay descriptive under F1, and the three descriptive
looks stay governed by the arch-v2 pins.
