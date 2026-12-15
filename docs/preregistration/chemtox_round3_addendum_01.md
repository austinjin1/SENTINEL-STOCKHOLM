# M4 SENTINEL-Toxin — round-3 addendum 01: the code-pin entry

**Written by:** the M4 workstream, 2026-12-07, under **P3-1** of
`docs/plans/round3/LEAD_RULINGS_ROUND3_20261207_part3.md`.
**Status:** registered **pre-review** (`extra.pre_review = true`). Development fits run under it
immediately; **nothing is final until the independent review passes and the lead stamps it** — no
final selection, no seeds-for-the-look, no FREEZE, no test look (P3-1 step 5).

Governing texts, in precedence order: part 3; `docs/preregistration/chemtox_round3_lead_rulings.md`
(`433ca0fb…`, S1–S9); the stamped `chemtox_round3_amendment.md` (`e37a1d32…`); part 1 and part 2;
`chemtox_arch_v2_lead_rulings.md` (`553be413…`, whose **F1** keeps T1/T6a/T6b descriptive).

This addendum replaces the amendment §12 sentence "Not yet pinned, because they do not exist at
writing" for the files it lists. The amendment itself is **not edited**.

---

## 1. What this entry covers, and what it does not yet

**Pinned and in use now** (§3): the C2 fold-clean auxiliary loader and its re-run, the MMoE
comparator's fit loop and runner, the round-3 universe/unit/draw module, the block builder, the
frozen T7/T8 blocks and `BLOCKS.json`, the protected-labels caller, and the fold-leak tests.

**Not yet written, and therefore not pinned.** Each needs its own addendum before its first fit:

| Item | Addendum |
|---|---|
| the P1 **ChemTox-LADDER** module and its tests | 02 |
| the round-3 selection driver (T7/T8, with the S3 isolation assertion) | 02 |
| the `ecotox_aquatic_v2` builder (`ion1` fix, D5) and its counted sensitivity report | 03 |
| the D3 censored loader returning `censor_kind` | 03 |
| the TRIDENT-2 retrain harness (S4: label-free pretrained components only) | 04 |
| the CPU published arms: `gpboost_published`, `rf/xgboost_published_adore`, `readacross` | 04 |
| the P2 **ChemTox-XSL** head | 05 |

The blocks are already frozen because the amendment required the draw to be executed and hashed
before any fit (A2), and because the draw is label-free.

## 2. The frozen T7/T8 blocks, as built

`scripts/eval/chemtox_round3_build_blocks.py`, seed **20261207**, 2026-12-07. Label-free: the
written parquets carry **no target column** (`result_id`, `test_cas`, `latin_name`, `class`,
`genus`, `family`, `duration_h`, `endpoint_norm`, `censored`, `censor_kind`, `chem_smiles`,
`chem_inchikey`, `reference_number`, `effect_norm`, `holdout_unit`), all 0444.

Universe 223,352 rows / 3,793 chemicals / 1,887 species; 2,508 ECFP4-Butina clusters → **2,369
hold-out units**.

| block | estimand | units | rows | MDE icc 1.0 | clears 0.05 |
|---|---|---|---|---|---|
| **T7** | balanced, k = 10 (primary) | **711** | 4,625 | **0.0444** | **yes** |
| T7 | natural, row-weighted | 711 | 67,012 | 0.2889 | no |
| **T8** | balanced, k = 5, ≥5-row species, 40 % (primary) | **490** | 2,450 | **0.0463** | **yes** |
| T8 | natural, row-weighted | 490 | 55,567 | 0.3371 | no |

Both realised draws clear the committed effect of 0.05 at icc 1.0, so **T8 does not revert to
descriptive** (amendment §7, ruling G3).

## 3. The pinned file list (sha256, 2026-12-07)

### Code

| File | sha256 |
|---|---|
| `sentinel/models/chemtox/arch_v3_aux.py` | `befe0790b89b0e1e15aacc0eb6a90f046d12591b54af5d93715055f3b36c542d` |
| `sentinel/models/chemtox/arch_v3.py` | `daaffda07e027bdd2ed75340b15da205db28120bf58c0c33520caee939e88009` |
| `sentinel/models/chemtox/arch_v3_mmoe.py` | `bdd665b7a69abf8090724e37cd1d15b856f3a851f770b473f1ec9b50b76f97ed` |
| `sentinel/models/chemtox/round3.py` | `d582a133599dbebfb64dc2577c596377ac4078a46feb26992aa2bdff324b0863` |
| `scripts/train/chemtox_arch_v3_rerun.py` | `3ce68ed9e13e7b518b3b03a7c3da9cb59351196d117713781d5fb60c2288219f` |
| `scripts/train/chemtox_arch_v3_mmoe.py` | `d9c77d169f8727451bd928ad38493bd19bf12447b0d6fafa50666be4bb1b0660` |
| `scripts/eval/chemtox_round3_build_blocks.py` | `b195512263333bda33b10a1ea34d5726b508b404cf75f42f0060bd592e4d9f2a` |
| `scripts/eval/chemtox_arch_v2_build_protected_labels.py` | `12dbc74fb666acf8f1598b69ac846a5013c8420fde5d5c9aa6f1ab6c7cbaa1dd` |
| `tests/test_chemtox_arch_v3_foldleak.py` | `f328ae47276555ada4b4fbdc6e777a696e2c9f9e605284598357aeedd0b6c0a4` |

### Data written by this round

| File | sha256 |
|---|---|
| `$DATA/processed/chemtox_round3/BLOCKS.json` | `c04edcfaea31965a09b9058999a71bb7948b739dfd6f25b4e3dda110364ba6f4` |
| `$DATA/processed/chemtox_round3/chemtox_round3_T7_balanced.parquet` | `ad058bcf8f89f76cc578abd29b9ef869d2e0966a2e93cfb96eed8e63e3c01c0a` |
| `$DATA/processed/chemtox_round3/chemtox_round3_T7_natural.parquet` | `b763402091a27fdbc3bf33c0f369c7b1768dfc417d6ec1b149a8069e3923561c` |
| `$DATA/processed/chemtox_round3/chemtox_round3_T8_balanced.parquet` | `9fd5729be7a77d1d6253cc76366b902c1503ebfb0c79fad127d0c5c1caf78980` |
| `$DATA/processed/chemtox_round3/chemtox_round3_T8_natural.parquet` | `b639da0cebc112dccc5eeca02defc3254faeaea80b049f75a69f1ee7fe61a737` |

### Inherited data and governance (unchanged, re-verified today)

| File | sha256 |
|---|---|
| `$DATA/processed/ecotox/ecotox_aquatic.parquet` (pinned v1, 0444) | `beec1f81769aecad423e952c21bca2d0b3c899b2f0f40d80143fdab3cbf4fc9e` |
| `$DATA/processed/chemtox_arch_v2/chemtox_t1t6_split_v2.parquet` (0444) | `ab71aace46260980a6f011a561c2280fe0025226978508daa57f96493c5323a3` |
| `docs/preregistration/chemtox_arch_v2_spent_adore_ids_v2.json` (0444) | `3fa94b68ad96c9018737886430ae6d1efd3b1c52dc33b2d98b4857a87f5bd1d8` |
| `docs/preregistration/chemtox_t1_clusters_v2.csv` (0444) | `a906aac1f9dd97577ff473981a1fce5aae1a509e3fb2dcb42f8726dea2d821f5` |
| `docs/preregistration/chemtox_arch_v2_pins.json` | `e7856862a6a679f7d06e3f43a25652502601a1bddd90fc5b003b0d04382e2454` |
| `docs/preregistration/chemtox_round3_amendment.md` (stamped) | `e37a1d32d7a93b7dcf6aca85e6bc4323ae464427e97b6aedfcbbd3b9b67ae3bc` |
| `docs/preregistration/chemtox_round3_lead_rulings.md` (0444) | `433ca0fb632bf2e48fac3d298b2c2214fb0fb91760b4bbb919abd598bd67ad4b` |
| `docs/records/chemtox_c2_deviation_2026-12-07.md` | `36d3021ec48bdac763d837b70052668a66bc5c570e4cb4b152eed09166d7c22b` |

All **34** repo files pinned by `chemtox_arch_v2_pins.json` were re-hashed today and match; 23 are
now 0444 (D8). Nothing pinned has been edited by this workstream.

## 4. What the reviewer should look at first

1. **`arch_v3_aux.py`** against the amendment's C2 account and GF-8: the per-fold exclusion, the
   **derived** unit cut (`validation units − training units`) and why a blanket cut on T6's duration
   folds would be wrong, the fail-closed `assert_clean`, and `counters_differ_across_folds`.
2. **`arch_v3_mmoe.py`** against amendment §3 and ruling **D3**: fidelity to Wu et al. 2026, the
   declared `DEVIATIONS`, parity of its feature set with the GBM comparators, and above all whether
   the comparator is **unfairly weak** (grid, epochs, early stopping, NLL, sigma clamping, scaling).
   The first commissioned reviewer stopped early on a usage limit, so this is unreviewed.
3. **`round3.py` and the block builder** against amendment §5 and §7: the four counted
   subtractions, the L2 unit definition, the seeded balanced draw, and that no target column reaches
   a written block.
4. **The per-fold auxiliary counts** (GF-8), which are in every `chemtox_arch_v3_select` row's
   `extra.aux_leak_counters` and in
   `$RUNS/chemtox/arch_v2/aux_exclusions/aux_H3_*_foldclean.json`.

## 5. Results already registered under this entry

- **`chemtox_arch_v3_select`** — the C2 re-run, **192/192 cells complete**, each row carrying
  `supersedes` for the v2 cell it replaces, the per-fold counters, and the GF-4 registered
  prediction. Outcome in `docs/records/chemtox_c2_result_2026-12-07.md`.
- **`chemtox_arch_v3_mmoe`** — the MMoE comparator, in flight, every row marked
  `extra.pre_review = true` with this entry's sha256.
