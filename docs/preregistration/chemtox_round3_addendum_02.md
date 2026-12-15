# M4 SENTINEL-Toxin — round-3 addendum 02: P1 LADDER, the TRIDENT-2 comparator, the selection driver

**Written by:** the M4 workstream, 2026-12-07, under **P3-1** of
`LEAD_RULINGS_ROUND3_20261207_part3.md`.
**Status:** registered **pre-review** (`extra.pre_review = true`). Development fits run under it at
once; **nothing is final until the independent review passes and the lead stamps it** — no final
selection, no seeds-for-the-look, no FREEZE, no test look.

Precedence: part 3; `chemtox_round3_lead_rulings.md` (`433ca0fb…`, S1–S9); the stamped
`chemtox_round3_amendment.md` (`e37a1d32…`); addendum 01 (`chemtox_round3_addendum_01.md`); parts 1
and 2; `chemtox_arch_v2_lead_rulings.md` (`553be413…`).

**Addendum 01's 23 pinned files are untouched.** Everything here is new. Two changes that would have
required editing a pinned file are declared in §5 instead, as part 3 and the lead's instruction
require.

---

## 1. What this addendum pins

| File | sha256 |
|---|---|
| `sentinel/models/chemtox/ladder_data.py` | `2d6972fe8e954ab1179285f6aeef7b76922b5f6d142275ca924df190ff1666dd` |
| `sentinel/models/chemtox/ladder.py` | `a5527a7bb9712848bd3da9675b92a364978783962ea818ea9838335055aa5a5c` |
| `sentinel/models/chemtox/trident2_reimpl.py` | `89869c98039ce000a0a77f1e1ea2bb817248d929e1e489a63f65cc1031c196c9` |
| `scripts/train/chemtox_round3_p1.py` | *(re-hashed at registration; see the code-pin row)* |
| `tests/test_chemtox_ladder.py` | `44fb59a79e1d7c40a3b2e325ba9f5562aad7c794f1bfd2ea950b4b4b7ff7d62f` |

The registered code-pin row carries the authoritative hash of every file, re-computed at
registration time.

## 2. P1 ChemTox-LADDER — how the claim is implemented

**The interval construction** (`ladder_data.build_intervals`) reads the endpoints literally:

| endpoint | semantics | interval |
|---|---|---|
| `NOEC`, `NOEL` | highest concentration with **no** effect | `theta > value` (lower bound) |
| `LOEC`, `LOEL` | lowest concentration **with** an effect | `theta <= value` (upper bound) |
| `MATC` | geometric mean of a NOEC and a LOEC | exact |
| `EC10` | fitted 10 % effect concentration, **not** ordered against LOEC by definition | exact, with a **free** offset |
| `LC50`, `EC50` | acute | exact, on `theta + softplus(u_acr)` |
| `>` / `<` qualifier | explicit bound | one-sided |

A cell `(test_cas, latin_name, duration_h, effect_norm)` carrying both a NOEC-side and a LOEC-side
bound **collapses to ONE two-sided observation** of one latent. That is the whole of P1's novelty.
The tightest bounds win (largest NOEC, smallest LOEC); an inconsistent bracket (NOEC ≥ LOEC) is
**widened to the one-sided bound the data supports and counted**, never silently repaired.

**Measured on the T7 training side** (smoke, 2026-12-07): 165,748 training rows → **47,494 interval
observations**, of which **4,689 are two-sided NOEC/LOEC cells**, at a **censored fraction of
0.60**. Against the published ~35 % threshold where censored-label gains begin (Svensson et al.
2025), P1 operates at roughly double it.

**Ordering by construction, not by penalty.** `NOEC ≤ theta ≤ LOEC` holds because they are *bounds
on* `theta`, so there is nothing to violate. `log10 EC50 = theta + softplus(u_acr)` makes
chronic ≤ acute non-negative by construction. This is the precise contrast with TRIDENT-2, whose
`endpoint_constraint_loss` is a `relu` hinge **between two point predictions** (D9, §4).

**The duration law.** `theta(t) = theta_inf - log10(1 - exp(-k t))`, monotone **non-increasing** in
`t`, computed in fp32 with autocast disabled, and pinned by a unit test against an fp64 reference
from 1 h to 26,298 h. **The test caught a sign error in the first implementation** that made the
law *increasing* in `t`, i.e. "longer exposure is less toxic". That is recorded here because it is
exactly the class of bug the amendment's fp64-reference requirement exists to catch.

**The ablations** (amendment §4) are five modes of one trunk and one data pipeline, so a difference
is attributable:

| mode | what it isolates |
|---|---|
| `A0` | drop-censored — bound-only observations discarded, as every published ECOTOX model does |
| `A1` | point targets + endpoint one-hots, no latent, no chain — the TRIDENT-2 / Wu / R3 form |
| `A2` | the interval with a **hinge** (residual clipping), Chemprop's `bounded-mse` form |
| `A3` | **the candidate**: a proper Tobit likelihood via `torch.special.log_ndtr` |
| `A4` | intervals and Tobit, but the ordering as a `relu` **penalty** between separate heads |

Two tests assert the contrast that motivates A2: the Tobit gradient is non-zero on a confident
error at a bounded row, and the hinge gradient is exactly zero once a bound is satisfied.

**Prior expectation, registered now.** The C2 result
(`docs/records/chemtox_c2_result_2026-12-07.md`) showed the chronic-multitask lever is *negative*
on unseen chemistry once clean. A1 is that same form, so **A1 is expected to be poor**; if A1 wins,
the mechanism is not what is working and §9 kill rule 2 fires.

## 3. Strict S3 isolation, and a bug it caught

The training side is the round-3 universe minus **every** row of that track's block, excluded by the
structural key — hold-out unit for T7, species for T8 — not merely by `result_id`, because a
different row of a held-out unit is still that unit's data.
`ladder_data.assert_track_isolation` is called **per fold on the exact frame that is fitted**.

**It immediately caught a real bug.** `round3.assign_units` re-derives the ECFP4-Butina clustering
over whatever chemical set it is given, and unit ids are positional in that clustering. The frozen
blocks were built from the **uncensored** universe; adding the 14,559 censored rows first enlarged
the chemical set, **renumbered every unit**, and the unit-based exclusion then removed the wrong
units — 46,679 block `result_id`s were still in the training side. Fixed by
`ladder_data.round3_universe`, which clusters the uncensored universe (reproducing the block build
exactly), takes the `test_cas → holdout_unit` map from it, and maps the censored rows into that same
space; censored chemistry with no unit is dropped, the conservative reading the pinned auxiliary
loader already uses. **Had the assertion not been there, every round-3 number would have been
invalid.**

Pool-validation folds are drawn **inside the training side**, by the track's own unit (units for T7,
species for T8), so development mirrors the block's generalisation question rather than an easier
one. One track per invocation; no fitted object and no selection outcome crosses tracks.

## 4. The TRIDENT-2 comparator (S4, D3)

Retrained from source on the training side, never scored from its released weights, because it
trained on 560,780 ECOTOX-derived assays that cover our rows. Reproduced from its own code at HEAD
`e5ad83a5`: the `MSELoss`/`L1Loss` criterion, `endpoint_constraint_loss`'s `relu` hinge with its
default weight 0.1 and margin 1e-3, the taxonomic-ranking consistency loss, and `log10(duration)`
as an input feature. Four heads (`NOEC`, `LOEC`, `EC10`, `EC50`).

**Declared deviations (D3).** The encoder is the largest: S4 forbids any toxicity-trained
initialisation, so there is no fine-tuned ChemBERTa; the trunk is an MLP on the same parity features
every other arm gets. This may make the comparator **weaker than the paper's**, it is disclosed
beside every result, and **no claim may read as "we beat TRIDENT-2"** — only "re-implemented after
Käll et al. 2026, retrained on our training side". The other deviations are scale, the four-task
head set, and the schedule. The tuning budget is pre-declared at **8 configurations**, index 0 being
the paper's defaults.

## 5. Two declared changes that would otherwise edit a pinned file

**S1. The MMoE comparator is under-trained and its 21 pre-review rows will be superseded.** All five
complete T1 configurations of `chemtox_arch_v3_mmoe` ran to the **60-epoch cap** without early
stopping, so the epoch budget bound rather than convergence, and the best fold-mean was 1.4192
against `lightgbm_noemb`'s 1.2080. **A comparator capped while still improving is exactly the
"unfairly weak comparator" failure mode**, and F2 reads claim condition (a) against it, so a weak
MMoE would quietly flatter us. I stopped the queue rather than spend ~6 GPU-h on numbers I already
knew were handicapped. The fix is one parameter (`max_epochs`, `patience`), both already fields of
the pinned `MMoETrainConfig`, so it needs a **new runner** that passes them, not an edit to
`arch_v3_mmoe.py`. The 21 rows are kept and superseded append-only with this reason, per P3-1
step 4. **The new runner is listed in §6 as not-yet-written.**

**S2. Round-3 arms use no pretrained embedding.** On the T7 training side, **50,952 of 165,748 rows
(31 %) had no cached MoLFormer vector** — the cache covers the 2,010 structures of the arch-v2 pool,
not the round-3 universe's 3,793 chemicals — and were silently zeroed, which is a worse input than
none. The lever is also already measured **negative** on T1 (`rx_lightgbm` 1.2650 vs
`lightgbm_noemb` 1.2080). Round-3 arms therefore receive the parity block only. **Parity (A4) is
preserved because no arm receives it, candidate or comparator.** If the lead prefers, the cache can
instead be extended to the round-3 chemical set under a later addendum; that is a data build, not a
code edit.

## 6. Not yet written, and therefore not pinned

| Item | Addendum |
|---|---|
| the new MMoE runner with a fair epoch budget (§5 S1) | 03 |
| the CPU published arms: `gpboost_published`, `rf/xgboost_published_adore`, `readacross` | 03 |
| the `ecotox_aquatic_v2` builder (`ion1` fix, D5) and its counted sensitivity report | 04 |
| the D3 censored loader returning `censor_kind` | 04 |
| the P2 ChemTox-XSL head | 05 |

## 7. Tests

`tests/test_chemtox_ladder.py` — **31 tests, all passing**, synthetic frames only: the interval
semantics of every endpoint; the NOEC/LOEC collapse to one two-sided observation; tightest-bound
selection; inconsistent brackets widened and counted; explicit qualifiers; A0's drop; refusal of an
unknown `censor_kind` and of a missing target; the duration law's monotonicity and fp64 agreement;
the Tobit terms' direction and the non-vanishing gradient; the hinge's vanishing gradient; every
mode building finite output; acute ≥ chronic by construction in A3 and a separate head in A4; grid
determinism; and S3 isolation, including refusal of a block that carries a target column.

Together with `tests/test_chemtox_arch_v3_foldleak.py` (7 tests), **38 tests pass**.

## 8. What the reviewer should look at first

1. **`ladder_data.build_intervals` and `_collapse`** — is the endpoint semantics right, is the
   collapse correct, and is anything silently repaired?
2. **`ladder.tobit_nll`** — is the two-sided term numerically sound, and is the `log_ndtr` route
   genuinely free of the vanishing-gradient failure?
3. **`ladder.DurationLaw`** — the sign, the clamps, and the fp64 agreement. A sign error was already
   found here once.
4. **`ladder_data.round3_universe` and `assert_track_isolation`** — the unit-space fix of §3, which
   is the most consequential thing in this addendum.
5. **`trident2_reimpl`** — fidelity to the quoted code, and whether the frozen-encoder deviation
   makes the comparator unfairly weak.
6. **The A0–A4 modes** — do they differ only in the target construction and the loss, or does
   something else change with them?
