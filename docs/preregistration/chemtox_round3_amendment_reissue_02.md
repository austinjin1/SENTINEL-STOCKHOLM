# M4 SENTINEL-Toxin — amendment re-issue 02: the exact-observation blocks T7x and T8x

**Written by:** the M4 workstream, 2026-12-07, for the lead's stamp.
**What this is:** the deviation entry ruling **R5** requires. It supersedes the T7/T8 blocks with
blocks sized on the population the primary statistic actually scores, and it is **stamped before any
fit on them**.

Precedence: part 3; `chemtox_round3_reissue_01_lead_rulings.md` (R1–R7); re-issue 01
(stamped, row `bbc8c34e3963`); `chemtox_round3_lead_rulings.md` (S1–S9); the stamped
`chemtox_round3_amendment.md` (`e37a1d32…`). Earlier stamped files are **not edited**.

**No fit has run on T7x or T8x.** The P1 queue was stopped when the review landed and its rows are
superseded; `chemtox_round3_t7x_select` and `chemtox_round3_t8x_select` hold 0 rows.

---

## 1. Why the blocks are re-sized

**R5 fixed the primary statistic:** micro-RMSE on **exact observations only**, among the frozen
draw's rows, with censored coverage reported beside it. T7 and T8 were sized on **all** rows, which
is a design error of mine — I sized a block on rows that cannot be scored as points. The realised
consequence, computed label-free from endpoint-type counts per unit of the frozen draws:

| block | declared MDE icc 1.0 (all rows) | **realised (exact only)** | exact rows | units retaining any exact row |
|---|---|---|---|---|
| T7 | 0.0444 | **0.0633** | 1,263 / 4,625 | 427 / 711 |
| T8 | 0.0463 | **0.0684** | 932 / 2,450 | 279 / 490 |

Both exceed the committed 0.05, so **T7 and T8 are descriptive as frozen**. This is a sizing error,
not an outcome, which is why R5 permits re-sizing.

**I declined the one-row-per-unit route.** Capping the old draws at one exact row per unit reaches
0.0466 (T7) by maximising the balance term while removing all within-unit averaging. The MDE formula
credits the balance and does not charge for the lost averaging, so the number would be compliant and
hollow. R5's `k >= 3` floor forecloses it, and I would not have proposed it.

## 2. "Exact", precisely

An observation is **exact** iff **both** hold:

1. its concentration qualifier is **`=`** — `censored` is false, so no `>`, `<` or `~`; and
2. its endpoint type is a **point estimate**: **`LC50`, `EC50`, `EC10` or `MATC`**.

`NOEC`/`NOEL` are **lower** bounds and `LOEC`/`LOEL` **upper** bounds on the latent threshold, so
neither is a point estimate and neither is scored by the R5 statistic. They remain full training
signal through the interval likelihood and are reported as censored coverage beside the primary.

The universe holds **39,223 exact rows** of 236,837.

## 3. The seeded draw, exactly as executed

`scripts/eval/chemtox_round3_build_blocks_x.py`, seed **20261207**, 2026-12-07:

1. **Units** are keyed by the track's own unit: the (ECFP4-Butina cluster at 0.4, `parent_key`
   family) connected component for **T7x**, `latin_name` for **T8x**.
2. A unit is **eligible** iff it holds **≥ 3 exact rows**.
3. Eligible unit keys are **sorted**, then permuted at seed 20261207, and the **first 50 %** drawn.
4. Within each drawn unit, its exact rows are **sorted by `result_id`**, then permuted at seed
   20261207, and the **first 3** taken. **Exactly 3, never fewer** — a unit that cannot supply 3 is
   not eligible — so unit sizes are all equal and the icc-1.0 MDE is **exact, not a bound**
   (`unit_sizes_all_equal_k: true` in `BLOCKS_X.json`).

Label-free: no concentration value is read, and the written parquets carry **no target column**
(asserted in the builder after writing).

## 4. U, rows and MDE — including the designs that fail

Realised, from the executed draw:

| block | eligible units (≥3 exact) | share | **U** | rows | **MDE icc 1.0** | MDE icc 0.5 | clears 0.05 |
|---|---|---|---|---|---|---|---|
| **T7x** | 918 | 50 % | **459** | **1,377** | **0.0479** | 0.0338 | **yes** |
| **T8x** | 881 | 50 % | **440** | **1,320** | **0.0489** | 0.0346 | **yes** |

The designs considered and **rejected**, so the choice is visibly forced and not a preference
(`MDE = 1.0253/√U` at equal sizes, s = 1.2, ρ = 0.9, α = 0.05):

| k | share | T7x U / MDE | T8x U / MDE | |
|---|---|---|---|---|
| 3 | 30 % | 275 / 0.0618 | 264 / 0.0631 | fails both |
| 3 | 40 % | 367 / 0.0535 | 352 / 0.0546 | fails both |
| **3** | **50 %** | **459 / 0.0479** | **440 / 0.0489** | **the only passing design** |
| 5 | 30 % | 196 / 0.0732 | 203 / 0.0720 | fails both |
| 5 | 40 % | 262 / 0.0633 | 271 / 0.0623 | fails both |
| 5 | 50 % | 327 / 0.0567 | 338 / 0.0558 | fails both |

`k = 5` fails at every share because raising k shrinks the eligible set faster than it helps; `U ≥ 421`
is required at any k, and only k = 3 at 50 % reaches it.

**The margins are thin — 0.0479 and 0.0489 against 0.05.** They are exact rather than approximate
because the unit sizes are equal, but there is no room: if any drawn row proves unusable at the
look, the block falls back to descriptive and the write-up says so.

## 5. The new training sides, and the loss, plainly

| | T7 (old) | **T7x** | change | T8 (old) | **T8x** | change |
|---|---|---|---|---|---|---|
| rows | 165,748 | **116,452** | **−49,296 (−29.7 %)** | 176,324 | **139,394** | **−36,930 (−20.9 %)** |
| chemicals | 2,635 | 2,751 | +116 | 2,815 | 2,815 | 0 |
| species | 1,669 | 1,265 | **−404** | 1,397 | 1,490 | +93 |
| units | — | 1,910 | — | — | 1,490 | — |

The row cost is real and it is the price of holding out 50 % of the **exact-rich** units: those units
carry disproportionately many rows, so T7x removes 120,385 universe rows against T7's 71,089. T7x
also costs 404 species from the training side, which is the sharpest single loss here and is
expected to hurt P1's absolute accuracy. **Detectability improves; expected performance does not.**

## 6. Label scope — never generalised

A §15.1 label from these blocks is scoped exactly as follows, in the claim text and the model card:

- **T7x:** *"unseen chemistry among chemical families with ≥ 3 exact observations"*.
- **T8x:** *"unseen species with ≥ 3 exact observations"*.

Neither is ever stated as "unseen chemistry" or "unseen species" without that qualifier. The
eligibility rule is part of the population the label describes: units with fewer than 3 exact
observations are **outside** the claim, and their counts (698 units for T7x, 370 species for T8x,
plus every unit with none) are reported beside any result.

## 7. Supersession, isolation and the carried disclosure

- **T7 and T8 are superseded and were never looked at.** `chemtox_arch_v2_test`,
  `chemtox_round3_t7_select` and `chemtox_round3_t8_select` hold no test row; no FREEZE exists; no
  block label value has been read at the look. Their frozen parquets stay on disk, 0444, as the
  record. They are never scored.
- **The P1 rows from the stopped queue are superseded** append-only, with the reason (they ran under
  code the review found did not implement the stamped design).
- **S3 isolation is unchanged and strict.** Each training side is the universe minus **every** row
  of that track's drawn units, by the structural key — `holdout_unit` for T7x, `latin_name` for T8x
  — and `ladder_data.assert_track_isolation` is called **per fold on the exact frame that is
  fitted**. One track per process; no fitted object or selection outcome crosses tracks.
- **The R1 disclosure is carried over.** The sentence that travels with any T7x or T8x result:

  > *When the bracket cell key was chosen, per-cell `max`/`min` aggregates of
  > `log10_conc_mol_L` were computed over a frame that still contained the then-current T7/T8 block
  > rows (83,942 bound-side `result_id`s). No per-row value was inspected, no model was fitted on
  > them, and the key choice was re-confirmed on each track's training rows alone, where it is the
  > same choice. The `block_safe` guard now makes block rows unreachable in development.*

- **The `block_safe` guard is implemented and tested** (R1, mandatory):
  `ladder_data.round3_universe` removes every frozen block's rows by default and refuses
  `block_safe=False` unless `purpose="look"`; two tests cover the default, both refusals, and
  `drop_block_rows`.

## 8. The frozen blocks

Built before any fit, 0444, label-free:

| file | sha256 | rows | units |
|---|---|---|---|
| `$DATA/processed/chemtox_round3/chemtox_round3_T7x.parquet` | `39a9e98be650c691c416bf760a962b4078d46eb736b3e8ea550b4c76c72af72c` | 1,377 | 459 |
| `$DATA/processed/chemtox_round3/chemtox_round3_T8x.parquet` | `d04183cc9dcca2d95818cfd7a4fb895d83719e1c2febb3373a7af703af446154` | 1,320 | 440 |
| `$DATA/processed/chemtox_round3/BLOCKS_X.json` | *(registered with addendum 04)* | — | — |

T7x composition: 604 chemicals, 221 species, 559 references.
T8x composition: 324 chemicals, 440 species, 638 references.

## 9. Unchanged

The universe and its four counted subtractions, the hold-out unit definition, the committed effect
of **0.05**, the comparator ladder including the TRIDENT-2 retrain from source, the claim rule S2,
the ablations A0–A4, the kill rules, GF-1 to GF-8, and the R5 statistic itself. `T1_test`,
`T6a_test` and `T6b_test` stay descriptive under F1 of the arch-v2 rulings. **P(label) stays 0.20**
— detectability is now adequate, which was the blocker, but nothing here is evidence that P1 wins,
and the training side is smaller than it was.
