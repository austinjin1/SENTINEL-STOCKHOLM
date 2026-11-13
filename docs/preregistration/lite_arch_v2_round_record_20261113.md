# SENTINEL-Lite (M7) — entry 20: the record of architecture round v2 (selection, the fence, the ablations)

**Written by:** M7, 2026-11-13, 00:45 EST, at the lead's direction. Dated, numbered, append-only; a **new** file.
Entries 16 (`lite_arch_v2_reporting_note_20261112.md`, `62139ea4…d5c8`), 17
(`lite_arch_v2_decision_rule_20261112.md`, `bde9b3e2…4722`) and 18–19
(`lite_arch_v2_anchor_weight_20261112.md`, `309d2ffa…929e`) are **not edited** and keep their bytes.

Governing records: stamp row `5879088974eb`; rulings `lite_arch_v2_lead_rulings.md` (`95d5bdcb…d9c29`) and
`lite_arch_v2_lead_rulings_02.md` (`c95bffe0…eb14`); code-state rows `9a52a3b70870` and `0d077940fc5d`; GPU helper
row `3c8ae5f9288b`; pin row `3ff4e4948452`.

---

## 20.1 The headline

**No configuration of this round earns the frozen §8a label.** Selection rule S, applied once to the corrected
validation rows, selects **slot 8 (A1)** with **S = 0.8002**; slot 8 then fails the H1 Secchi fence against **eight
of twenty-six applicable baselines on point estimates alone**. The paired comparisons would only make the fence
harder — they add interval exclusion and an all-seeds condition — so the negative rests on no statistical
judgement at all.

**Slot 7 would also have failed**, against S10 TabPFN (34.646 against 35.702). The selection rule therefore did not
cost the claim: had S picked the other way, the label would still have failed.

## 20.2 Selection rule S, applied once

S = mean over Secchi, turbidity and TSS of (configuration MdSA ÷ `gbm_rgbn` MdSA); lower is better; the unit is the
3-seed ensemble mean (D-0). Applied once, to all eight counted configurations, on the corrected validation rows.

| Configuration | Secchi | turbidity | TSS | S (denom A) | S (denom B) | Secchi row id |
|---|---|---|---|---|---|---|
| **slot 8 A1 (selected)** | 37.624 | 93.822 | **77.802** | **0.8002** | **0.8002** | `7f34436f2129` |
| slot 7 ANCHOR-Lite | 35.702 | 97.757 | 97.393 | 0.8619 | 0.8619 | `4e9e16572c0e` |
| config 6 crop256_ctx | 40.435 | 96.476 | 89.107 | 0.8649 | 0.8649 | `5ea926bf3a91` |
| config 3 crop256_kd03 | 48.354 | 93.220 | 94.081 | 0.9279 | 0.9279 | `61757e154160` |
| config 2 crop192_kd03 | 51.438 | 99.050 | 90.433 | 0.9553 | 0.9553 | `aeb91f1979ac` |
| config 5 crop256_ssl | 50.253 | 93.805 | 98.967 | 0.9591 | 0.9591 | `8645dfab1f71` |
| config 1 crop128_kd03 | 51.574 | 98.312 | 96.556 | 0.9741 | 0.9741 | `e2bbb2b60fa9` |
| config 4 crop128_ssl | 55.380 | 100.111 | 103.393 | 1.0288 | 1.0288 | `48f6c8a3e31c` |

**Denominators.** A = `lite_gbm_rgbn` refitted on the corrected rows (order 2(c), ruling M0): Secchi **46.7401**
(`d882e58fe100`), turbidity **112.2931** (`50741018fe5e`), TSS **102.3647** (`9d7cfb00c01c`). B =
`litev2_S4_gbm_rgbn` on the v2 rows: **the same three numbers to four decimals, with the same n**. S and the
ranking are therefore identical under both columns, which makes the ranking **provably** denominator-proof rather
than arguably so. The identity is not luck: it is the same frozen GBM-RGBN code on the same evaluation rows under
the same label version, which is also why the n values match. Rule S as written reads `gbm_rgbn` from the
corrected-label baselines run, so column A is the rule; column B is shown only so a reader can see the check was
made.

**Both experiment families sit on identical evaluation rows**: `lite_val_national2b` and `litev2_val_national`
both report n = 1310 for Secchi and n = 451 for TSS, the same metric, the same split and the same 3-seed ensemble
unit. That is the fact that makes comparing re-runs with slots 7–8 legitimate at all.

**No re-ranking.** S is pre-registered and was applied once. That it selects the arm further from the claim is not
grounds to reach for slot 7: choosing a tie-break after seeing which arm the fence favoured would be the defect
the rule exists to prevent.

## 20.3 The H1 Secchi fence for the selected configuration

Applicable baselines = the frozen list refitted on the corrected rows **plus** the widened Q1b list (S1–S11, P1
forms, P2a/b, P3a/b); superseded fp16 DenseNet rows excluded (ruling L-1). **Twenty-six baselines.** Slot 8
(37.624, CI 32.52–40.39, n = 1310) beats **18** and **fails against 8**:

| Baseline it does not beat | Secchi MdSA | row id |
|---|---|---|
| S10 TabPFN | 34.646 | `0675c6c5e811` |
| P3b DenseNet-parity 1e-4 | 36.092 | `3e3ae4cdd305` |
| S11 GBM-stacked | 36.308 | `d5cf37cc98b6` |
| S5 GBM-ctx | 36.511 | `41d666b6c7a0` |
| **`gbm_rgbn_ctx` (frozen list)** | **36.511** | **`dfbd4e66ca9c`** |
| S6 GBM-parity | 36.517 | `8f2aa0c7c3db` |
| S7 GBM-parity-unit | 36.517 | `a2f81991f577` |
| S8 GBM-parity-mt | 36.664 | `e726543adc92` |

H1 requires diff < 0 against **every** applicable baseline, for **each** of the three seeds (F6, DS-10). It fails at
the first fence. For contrast, slot 7 beats 25 of 26 and fails only against S10 TabPFN.

**R-04 does not trigger**: the selected configuration is a v2 arm, not one of configurations 1–6, so the
rerun-view refits of S6–S11, P1 and P2a/b are not required before the freeze.

## 20.4 A design finding about our own protocol

**A three-target mean of ratios selected an arm that loses a one-target fence another arm nearly clears.** S
rewarded slot 8's TSS of 77.802 — the best in the entire round, comparators included — while H1 is decided on
Secchi. On Secchi slot 8 is the **second best of the eight counted configurations** (37.624, behind only slot 7's
35.702) and **still falls behind eight of the twenty-six applicable baselines**. That is the actual point, and the
more interesting one: the fence is hard because the baselines are good, not because the selected arm is weak.
**Either the selection rule or the claim fence should be reconciled before a round is designed around both
again.** This is a finding about protocol design, not
about either architecture, and it is recorded as one.

## 20.5 The honest frame for every SENTINEL-Lite number

**A context-aware GBM on RGB+NIR reaches 36.511 MdSA on Secchi — within 0.81 of our best counted architecture,
ahead of the selected one, and beating several of the six re-run students outright on all three targets**
(`gbm_rgbn_ctx` 36.511 / 110.222 / 95.270 against, for example, config 1 at 51.574 / 98.312 / 96.556 and config 4
at 55.380 / 100.111 / 103.393). `gbm_rgbn_ctx` is the **binding baseline on Secchi** for this round, row
`dfbd4e66ca9c`. It is in the frozen list, it stays, and nothing in this round reclassifies it. **Any write-up that
reports a SENTINEL-Lite number reports that sentence with it.**

## 20.6 The uncounted arms

Twins are uncounted H2 comparators and never selectable (F5); ablations are uncounted and never selectable. All are
3-seed ensemble means on the same rows, `loss_events: []` throughout, instability records clean on both blocks.

| Arm | Secchi | turbidity | TSS | chl-a | `val_p2` FNU | note |
|---|---|---|---|---|---|---|
| slot 7's no-KD twin | 34.971 | 99.525 | 94.587 | 0.421 | 278.207 | every target inside slot 7's half-width |
| slot 8's no-KD twin | 37.318 | 89.242 | 77.952 | 0.426 | 294.631 | every target inside slot 8's half-width |
| ANCHOR-Set | 35.517 | 95.982 | 102.667 | 0.406 | 302.218 | everything inside slot 7's half-widths — a result, not an absence |
| A3 (context removed) | **34.307** | **80.389** | 92.183 | 0.419 | **137.309** | the only movement of the round outside slot 7's half-width |
| A4 (reduced rows) | 36.015 | 109.920 | 87.414 | 0.433 | 151.458 | its own anchor's P2 is 150.284 |
| A5 (centre-window only) | 34.761 | 97.103 | 94.224 | 0.407 | 290.952 | inside the half-widths |

Row ids: twin of 7 `ea05e445c190` / `9e3cd3dac0ff` / `15e5e0ed6565` / `3a5309a6e496` / `d66da8fd7d6b`; twin of 8
`474d7e88b1b8` / `919ac6eb70e9` / `b1ff658253c0` / `5d1c8e6a9363` / `af69a0a81465`; ANCHOR-Set `9cac138d4f4e` /
`9ec57c1a8617` / `685a2cb5117a` / `ebfb360feb90` / `8452eef3a772`; A3 `54d26101d704` / `9ddcc4e02ff8` /
`80773ad064ae` / `ea7a1ee6599e` / `43f9f9b4ddbe`; A4 `abd71b1f852c` / `a672f8995765` / `67ba56a4be6e` /
`604c03f0e7d3` / `eba99b743c9a`; A5 `f0b5c4553962` / `3747e4179513` / `0b88ae1e2ab2` / `9178c96072f8` /
`9b2e306157a9`.

**Branch 1 of entry 17 holds on two independent arms**: both no-KD twins move every target by less than their
parent's CI half-width, and on three of the four confirmatory targets each twin is *better*. The KD term is
indistinguishable from nothing, and dropping it also removes the entire Test-S masking surface (308 masked
pairings, the C2 conflict, the reconciliation with M2's 242).

**A3 is the sharpest architectural finding of the round on the development block**: removing the context from the FiLM and the heads improves
Secchi, turbidity and `val_p2` together, and its P2 figure (137.309) beats S11 (141.425), the anchor alone
(163.844) and slot 7 (283.492). It is an **ablation**: uncounted, not selectable, no label, and its P2 number is
descriptive under F8 like every P2 number this round. The paired comparisons that could make it a claim have not
been run. Read plainly: most of slot 7's P2 collapse was the context FiLM carrying national scene statistics into
a domain where they do not apply.

## 20.7 The anchor-alone diagnostic and the branch call

The diagnostic of A4's own reduced-row anchor was authorised by the lead at 2026-11-12 08:02 EST, **before any A4
number existed** (pin row `3ff4e4948452` independently records `A4_rows: 0` at 08:00 EST), computed blind with the
blindness enforced in code, loaded through the D-5 hash check, and written to
`$SENTINEL_RUNS/lite/counts_arch_v2/a4_anchor_alone_diagnostic.json`. It is **descriptive: never a comparator,
never in an H1 comparison, never a Holm family member, never a selection candidate**, and it carries no registry
row because a row would read as a comparator.

| Block / target | anchor, full rows (S6) | anchor, reduced (diagnostic) | slot 7, full | A4, reduced | anchor's cost | model's cost |
|---|---|---|---|---|---|---|
| Secchi | 36.517 | 36.517 | 35.702 | 36.015 | **+0.000** | +0.313 |
| TSS | 104.392 | 104.392 | 97.393 | 87.414 | **+0.000** | −9.979 |
| chl-a | 0.367 | 0.367 | 0.421 | 0.433 | **+0.000** | +0.013 |
| turbidity | 97.431 | 103.087 | 97.757 | 109.920 | +5.655 | +12.162 |
| `val_p2` FNU | 163.844 | 150.284 | 283.492 | 151.458 | −13.560 | −132.034 |

The reduced anchor is a different model (`0f9d45c8…`, 7,186,563 bytes against `63ef5fe5…`, 7,831,511) that predicts
**identically** on Secchi, TSS and chl-a, because `reduced_labels` blanks only the non-original columns and those
three targets' training labels are unchanged.

**The branch call: branches 2 and 3 of entry 17 are NOT SEPARABLE by this round's arms.** Both presuppose that the
reduction degrades something that can then be apportioned. On the three targets where the comparison is clean the
anchor's cost is exactly zero and the model's cost is +0.313, −9.979 and +0.013 — two improvements and one
negligible loss, all far inside slot 7's half-widths — so there is nothing to attribute. On the two targets where
something moves, the anchor itself moved, so attribution is confounded. This was the **pre-committed** outcome for
exactly this case (lead, 2026-11-12 08:02 EST), and it is recorded instead of the more plausible branch.

What A4 does answer, which is its own pre-registered question (amendment l.240): **the recovered labels and the two
auxiliary targets are worth approximately nothing on the national block**, and on P2 they are actively harmful —
A4 sits +1.17 from its own anchor where slot 7 sits +119.65, and the reduction improves the model on P2 by 132
MdSA points.

## 20.8 Round 3, and what this round did not predict

**A3's result was not predicted by the reasoning that produced entry 19.** Entry 19 (`anchor_gate`) rests on the
§18.3 decomposition — that the anchor's usefulness varies by target — and proposes a learned per-target anchor
weight. A3 says something simpler and larger: remove the context from the residual. Round 3's priority is
therefore an **open question** between the gate, context removal and their combination, to be settled by a
pre-registered entry written before any of those arms runs, **not by this round's table**. Entry 19 is not amended;
it stays pinned as the record of what we believed when we believed it.

For whoever writes that entry, the lead's design note, verbatim:

> **The FiLM layer is zero-initialised, so it starts as the identity and must learn its way in, while the heads'
> context is present from step one — so a heads-only arm is not half of A3.**

Separating A3's two effects is not expressible in the current code: `use_context` gates both the FiLM MLP
(`nets.py:128`) and the heads' context input (`nets.py:136`, concatenated at `:190`). It would take two flags —
3–4 lines in `nets.py`, 2–3 in `fit.py` and about 5 in `export.py`, which reads `model.use_context` in three places
including the INT8 concatenation and is the one place where an error breaks export parity rather than training —
plus a code-state row, at about 1.05 GPU-h per arm. The constraint is pre-registration, not compute.

## 20.9 Compute and conduct

**24.38 of the 45 GPU-h ceiling**, 66 ledger jobs, none open: re-runs 5.236, DenseNet 12.211, v2 networks 5.175,
slot twins 1.514, TabPFN 0.187, S11 embeddings 0.033, diagnosis 0.021. No job exceeded its budget. Two failures
occurred and both are recorded: the fp16 evaluation defect of entries 12–13 (lead rulings 02) and the reduced-arm
`IndexError` that stopped `litev2_A4_eval` on 2026-11-12, fixed under code-state row `0d077940fc5d` with a
regression test that fails on the unfixed code. The corrected-label baselines were refitted late — M7 omitted them
from the re-run chain and found the omission by checking what selection needs rather than the chain's exit codes;
24 baseline rows now stand under `lite_val_national2b`. Nothing in this entry changes a threshold, a gate, a
metric, a comparator list or a claim rule, and the comparator set has been frozen since 2026-11-12 03:43 EST.
