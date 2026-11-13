# DRAFT — SENTINEL-Lite round 3 pre-registration (not pre-registration until the lead stamps a dated entry)

**Status: DRAFT by M7, 2026-11-13, 00:45 EST, for the lead to direct.** This file is **not** a numbered entry and
binds nothing. It becomes pre-registration only when the lead stamps it as a dated, numbered entry; until then no
arm described here is fitted, queued or budgeted. Nothing in it is declared by naming a number it should beat.

Prior record it rests on, all pinned: entry 17 (`bde9b3e2…4722`), entries 18–19 (`309d2ffa…929e`), entry 20
(`9a0f7f40…62ca`, lead row `eac1d713648f`).

---

## 1. The open question, stated before any arm runs

Round v2 produced two candidate directions, and §20.8 records that **this round cannot choose between them**:

- **The gate** (entry 19, `anchor_gate`): a per-target, input-conditioned weight on the bounded residual, with an
  out-of-domain term, from the §18.3 decomposition — the anchor's usefulness varies by target.
- **Context removal** (from ablation A3): removing the context from the FiLM **and** the heads improved Secchi,
  turbidity and `val_p2` together, and was the only movement of the round outside slot 7's CI half-width.
- **Their combination**: a gate on a context-free residual.

**A3's result was not predicted by the reasoning that produced entry 19.** The two directions are not variants of
one hypothesis: the gate says *how much* to trust the anchor, context removal says the residual's **inputs** are
the problem. A round designed around one of them is not a weaker version of a round designed around the other.

## 2. What each arm would establish, and what it would not

| Arm | Change | Establishes | Does not establish |
|---|---|---|---|
| R3-a `context_free` | `use_context=False` as A3, as a **counted** configuration with export and the full fence | whether A3's development-block finding reproduces as a pre-registered arm | why it helps; nothing about the anchor's weight |
| R3-b `anchor_gate` | entry 19 §19.2 unchanged | whether a learned per-target anchor weight helps where a fixed κ does not | nothing about the context pathway |
| R3-c `gate_context_free` | R3-b on a context-free residual | whether the two compose | which of the two carries the effect, unless a and b also run |
| R3-d `context_heads_only` | context removed from the heads, kept in the FiLM | whether the cheaper half of A3 recovers most of the gain | — |

**R3-d needs code that does not exist.** `use_context` gates both pathways through one flag: the FiLM MLP
(`nets.py:128`) and the heads' context input (`nets.py:136`, concatenated at `:190`). Separating them needs two
flags — about 3–4 lines in `nets.py`, 2–3 in `fit.py` and 5 in `export.py`, which reads `model.use_context` in
three places including the INT8 concatenation and is the one place where an error breaks export parity rather than
training — plus a code-state row. And the lead's design note, which must appear in the stamped entry verbatim:

> **The FiLM layer is zero-initialised, so it starts as the identity and must learn its way in, while the heads'
> context is present from step one — so a heads-only arm is not half of A3.**

## 3. Proposed order, and the reasoning for it

**M7's recommendation: R3-a first, alone, as a counted configuration.** The reasoning, which the lead should accept
or replace:

1. A3 is the **largest** effect the round produced and the **only** one outside a half-width, so it is the most
   likely to reproduce. Using a development-block finding to choose what to test next is what that block is for
   (entry 19 §19.1); it is not the same as declaring an arm by a number it must beat.
2. A3 is **one ablation, three seeds, one development block**, and its mechanism is unestablished. The reading in
   entry 20.6 — that the context FiLM carries national scene statistics into a domain where they do not apply — is
   a plausible account, not a demonstration. A counted, pre-registered arm with export and the full fence is the
   cheapest way to find out whether the effect is real.
3. The gate is the more elaborate change and rests on a decomposition that A3 complicates: if the context pathway
   is what hurts, a learned weight on the anchor may be solving a problem that does not exist once the inputs are
   fixed. Running R3-b first risks a null result that teaches nothing about either hypothesis.
4. R3-c is only interpretable with a and b beside it, so it is third at the earliest and may not be worth a slot.

**An alternative the lead may prefer**: R3-a and R3-b together, which costs one extra arm (~1.05 GPU-h) and buys a
clean two-way comparison instead of a sequence. M7 does not recommend it only because the cap, not compute, is the
binding constraint — see §5.

## 4. What is fixed before any fit (whichever arms are chosen)

Three seeds 0/1/2; the unit of selection the 3-seed ensemble mean; the carrier the INT8 seed-0 pipeline; the same
two evaluation blocks, the same metrics, the same thin-strata rules (`turb_fnu` n=15 and `ssc` n=41 descriptive,
always with n and interval); **KD weight 0** on every arm, under branch 1 of entry 17 — the KD term was
indistinguishable from nothing on **both** twins, and dropping it removes the whole Test-S masking surface, which
is stated as the reason rather than as convenience. All three seeds are reported whatever they show, and a failure
is reported in the words the round-v2 failures were reported in.

**Two questions this draft deliberately leaves to the lead**, because they are protocol and not architecture:

- **Selection rule against claim fence** (entry 20.4). A three-target mean of ratios selected an arm that lost a
  one-target fence another arm nearly cleared. Round 3 should not be designed around both until one is
  reconciled. M7 has no recommendation and will not form one unprompted: it decides what a round can claim.
- **The comparator set.** The round-v2 set is frozen. Round 3 needs a stated rule for which comparators it
  inherits, which must be fixed before its first arm runs; the honest frame of entry 20.5 holds regardless, since
  `gbm_rgbn_ctx` at 36.511 on Secchi remains the binding baseline until something beats it.

## 5. The cap, which is the binding constraint

Ruling F6 fixes **eight counted national-2 configurations** and all eight are spent (configurations 1–6 plus slots
7 and 8). **Every arm here needs round 3 to have its own cap, set by the lead when the round is stamped.** Entry
19 §19.5 recorded the same point and the lead ruled option (1), round 3, for exactly this reason. Compute is not
the constraint: ~1.05 GPU-h per arm against a ceiling the lead will set, with 20.6 GPU-h unused in round v2.

## 6. What this draft is not

It declares no arm, fixes no threshold, names no number any arm should beat, and changes nothing stamped. Entry 19
stays as pinned, including its gate specification, and is **not** amended by anything here; if round 3 tests
context removal first, the stamped entry says so and why, with entry 19 keeping its bytes as the record of what we
believed when we believed it.
