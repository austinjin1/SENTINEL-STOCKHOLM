# SENTINEL-Lite (M7) — entry 18: a correction and the A1 record; entry 19: pre-registration of a per-target anchor weight

**Written by:** M7, 2026-11-12, 08:00 EST, at the lead's direction (messages of 07:52 and 07:58 EST). Dated,
numbered, append-only; a **new** file. Entry 17 (`lite_arch_v2_decision_rule_20261112.md`, sha256
`bde9b3e28677399ded8b92904eef25c9846b9920d94790f5fe8d2c342ef94722`, 0444) and entry 16
(`lite_arch_v2_reporting_note_20261112.md`, `62139ea4…d5c8`, 0444) are **not edited**.

**Entry 19 is written before the arm it describes has been run or fitted.** At the time of writing no checkpoint,
prediction or registry row exists for it, and it is not declared by naming any number it should beat.

---

## Entry 18 — correction of a sentence in entry 17, and the A1 record

### 18.1 The corrected sentence (a correction of the lead's adopted wording)

Entry 17 §2 carries, as a sentence the **lead adopted** after M7 offered it: *"κ is not what binds. The bounded
residual … limits how far the network can move the anchor, yet on P2 it moved far enough to lose 120 MdSA points.
The correction is wrong out of domain rather than too small."*

**That sentence is wrong in its first clause and is corrected here.** Ablation A1 (`use_anchor: False`, the same
network without the anchor and without the bounded residual) scores **350.672** MdSA on `val_p2` where the bounded
hybrid scores **283.492** and the anchor alone scores **163.844**. The bound therefore removes about **67 MdSA
points** of damage: it does bind, and it binds usefully. The accurate sentence, adopted by the lead verbatim on
2026-11-12 at 07:58 EST, is:

> **The correction is wrong out of domain, and κ bounds how much that wrongness costs without being able to
> recover the anchor's own accuracy.**

Entry 17 is 0444 and keeps its bytes; a reader of entry 17 §2 is to read this correction with it. The error was
the lead's to adopt and M7's to offer; it was found by the evidence of an arm that had not yet run when entry 17
was written, which is the reason entry 17 was dated before the numbers existed.

### 18.2 A1 (slot 8), recorded with its caveats

A1 is **ANCHOR-Lite without the anchor**: `use_anchor: False`, context and attention unchanged, no GBM anchor and
no bounded residual. Three seeds, warm-started from the registered config-3 re-run
(`natstudent_mnv4s_raw_crop256_kd03_national2b_20261111-130652`), 3-seed ensemble mean (D-0), fits 0.2588, 0.2571
and 0.2861 GPU-h, all exit 0, `loss_events: []` on every seed, instability record clean on both blocks.

| Block / target | A1 | rank in the set | row id |
|---|---|---|---|
| national Secchi MdSA | 37.624 (CI 32.52–40.39, n=1310) | 9 of 23 | `7f34436f2129` |
| national turbidity MdSA | 93.822 (78.63–114.07, n=597) | 8 of 22 | `8cb132b05407` |
| national TSS MdSA | **77.802** (64.90–91.81, n=451) | **1 of 23** | `52f321a9a51c` |
| national chl-a bal-acc | 0.417 (0.374–0.466, n=495) | 3 of 22 | `98a398b0d20b` |
| `val_p2` FNU MdSA | 350.672 (105.81–479.83, n=153) | 21 of 22 | `c33afcd8a68e` |
| national `turb_fnu` **[descriptive, n=15]** | 307.917 (42.69–1091.37) | 10 of 22 | `b7f97c2fca00` |
| national `ssc` **[descriptive, n=41]** | 229.637 (192.65–644.60) | 9 of 22 | `110fff58827f` |

**On the TSS result, in full:** A1 has the lowest TSS MdSA of any model in this round, comparators included. That
is **a development-block ordering, not a claim.** The paired comparisons have not been run — they happen once, at
selection, as pre-registered — and the frozen §8a label still fails at the first fence, because H1 requires Secchi
**and** turbidity or TSS against every applicable baseline and A1's Secchi is 9 of 23. **No "best in class",
"state of the art" or "first-in-class" wording is used of this or any other arm of this round.** Against slot 7,
every A1 target is inside slot 7's CI half-width, so formally nothing moves; TSS at −19.59 against a half-width of
20.52 is a hair inside and is reported as **marginal**, never as "no difference".

### 18.3 The decomposition, which is the finding

Net-only (A1), hybrid (slot 7) and anchor-only (S6 = the anchor's own evaluation table) order **differently per
target**:

| Target | net-only A1 | hybrid slot 7 | anchor alone S6 | what it says |
|---|---|---|---|---|
| national TSS | **77.8** | 97.4 | 104.4 | the anchor **hurts**; the bounded residual cannot escape it |
| national Secchi | 37.6 | **35.7** | 36.5 | the combination genuinely helps, modestly |
| national turbidity | **93.8** | 97.8 | 97.4 | net-only best; anchor and hybrid indistinguishable |
| `val_p2` FNU | 350.7 | 283.5 | **163.8** | the anchor **carries** it; the network is harmful out of domain |

**The anchor's contribution is a property of the target, not of the architecture.** A single global bounded
residual is the wrong shape for that, and tuning κ cannot fix it, because the sign of the anchor's usefulness
differs between TSS and `val_p2`.

---

## Entry 19 — pre-registration: a per-target, input-conditioned anchor weight (proposed arm)

**Status: proposed, not run.** No fit, checkpoint, prediction or registry row for this arm exists at the time of
writing. It runs only after the lead stamps this entry, and **only under a ruling on §19.5 below**.

### 19.1 Where the hypothesis came from, written out

From the decomposition of §18.3, measured on the **development (validation) block**, which is what that block is
for. The ordering of net-only, hybrid and anchor-only reverses between TSS (anchor hurts) and `val_p2` (anchor
carries), so a model that trusts the anchor by one fixed amount for every target and every input cannot be right
for both. The hypothesis is therefore not "a bigger residual" or "a different κ"; it is that **how far to trust the
anchor is itself something to be learned per target, and to depend on how far the input is from the rows the
anchor was fitted on.** The hypothesis was formed from these numbers; it is **not** declared by naming a number it
should beat, and no threshold it must clear is stated here.

### 19.2 The arm, specified

Name `anchor_gate`. Identical to ANCHOR-Lite in every respect — same backbone, crop, context FiLM, attention,
training rows (10,651), label version national-2b, 40 epochs, batch 32, three seeds 0/1/2, 3-seed ensemble mean —
with one change:

- **Per-target gate.** μ_t = (1 − w_t)·(a_t + κ·tanh(Δ_t/κ)) + w_t·g_t is replaced by the single form
  **μ_t = a_t + s_t · κ·tanh(Δ_t/κ)**, where **s_t ∈ [0, 1]** is a learned per-target scalar gate produced by a
  2-layer head from the same context vector the FiLM already sees (scene statistics, lat, lon, DOY — no new
  input), passed through a sigmoid. s_t = 0 is anchor-only, s_t = 1 is the current bounded residual. κ is
  unchanged (0.3 Secchi, 0.5 otherwise).
- **Out-of-domain term.** The gate's logit gains **−λ·d(x)**, where d(x) is the Mahalanobis distance of the context
  vector to the training distribution, standardised on training rows only, clipped at the 99th training percentile;
  λ is fixed at **1.0** before any fit and is not tuned. As the input leaves the fitted distribution the gate
  closes toward the anchor, so the arm **cannot do worse than its own anchor far from the training rows** — which
  is the P2 failure mode of §18.3 stated as a design requirement.
- Everything else — losses, KD (see §19.3), optimiser, schedule, warm start from the registered config-3 re-run —
  is unchanged, so the comparison against slot 7 isolates the gate.

### 19.3 KD

The KD term is **dropped** from this arm (weight 0), under branch 1 of entry 17: the no-KD twin moved no target by
more than slot 7's CI half-width, so the teacher term is indistinguishable from nothing, and dropping it also
removes the Test-S masking surface. The arm therefore needs no teacher tensors and no Test-S mask, and it is
stated in every write-up that KD was dropped **because the twin showed it did nothing**, not for convenience.

### 19.4 What is fixed now, before any fit

Three seeds (0, 1, 2); selection unit the 3-seed ensemble mean (D-0); carrier INT8 seed 0 (DS-09); the same two
evaluation blocks and the same metrics; the same comparator set, **frozen since 2026-11-12 03:43 EST and not
extended for this arm**; λ = 1.0; κ unchanged; the gate head's width (2 × 32) and its inputs; no tuning of any of
them. If the arm is run, **all three seeds are reported whatever they show**, and a failure is reported in the same
words as slot 7's and A1's failures.

### 19.5 The question the lead must rule on before this arm runs

**Ruling F6 fixes the cap at 8 counted national-2 configurations**, and the eight are configurations 1–6 plus slot
7 (`anchor_lite`) and slot 8 (`A1`). `anchor_gate` would be a ninth. M7 therefore does **not** propose it as a
selectable configuration of this round. The options, for the lead to choose, are:

1. **Round 3.** The arm is pre-registered now and run under a new stamp after this round's freeze, with its own
   cap, so nothing of this round changes.
2. **Uncounted and unselectable this round**, like a no-KD twin: run, reported with all three seeds, named in
   every write-up as uncounted, never selected and never carrying a label.
3. **Not run.** The decomposition stands as the finding and the arm waits for a later round.

M7's recommendation is **(1)**: the finding is reported in this round either way, and running a ninth arm here
would either breach the cap or require an exception to the rule the cap exists to enforce — exactly the kind of
exception that is cheap to grant and expensive to explain.

### 19.6 What this entry does not do

It changes no threshold, gate, hypothesis, comparator list, metric or claim rule of the stamped round; it lowers
no bar; it adds no comparator and re-scores nothing. Selection for this round remains rule S on the corrected
validation rows, applied once, over the eight counted configurations.
