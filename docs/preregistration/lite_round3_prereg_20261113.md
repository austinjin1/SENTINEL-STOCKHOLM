# SENTINEL-Lite — entry 21: round 3 pre-registration (two counted arms, the fence-then-S rule, inherited comparators)

**Written by:** M7, 2026-11-13, **16:12 EST** (file mtime 16:12:15 EST; `date` at this correction reads 16:18:33 EST), to the lead's decisions of about 16:10 EST. An earlier draft of this header read "00:50 EST … decisions of 00:47 EST", which was wrong by about fifteen and a half hours; it was corrected in place before this entry was stamped or cited, under the campaign rule that a time is read from `date` immediately before it is written. Dated, numbered, append-only; a
**new** file. Entries 16–20 are not edited and keep their bytes; entry 20
(`lite_arch_v2_round_record_20261113.md`, `9a0f7f40…62ca`, lead row `eac1d713648f`) is the record this round
follows.

**Written before any round-3 arm exists.** No checkpoint, prediction or registry row for `context_free` or
`gate_context_free` exists at the time of writing, the code for neither arm is written, and **no arm here is
declared by naming a number it should beat.**

---

## 21.1 The context this round's results will be read against

Round 3 runs **after a round in which no configuration earned a label**, in which selection chose an arm that then
failed the H1 Secchi fence against 8 of 26 applicable baselines on point estimates alone, and in which **a
context-aware GBM on RGB+NIR (`gbm_rgbn_ctx`, 36.511 MdSA on Secchi, row `dfbd4e66ca9c`) came within 0.81 of our
best counted architecture and ahead of the selected one**. That is the baseline a round-3 win must be read
against, and the reason a round-3 loss would be no surprise. The sentence travels with every number this round
produces, as entry 20.5 requires.

## 21.2 The two counted arms. The round-3 cap is 2

**R3-1 `context_free` — first, and alone in the queue.** ANCHOR-Lite with the context removed from the FiLM and
the heads (`use_context=False`), **KD weight 0**, everything else unchanged. Why it is first: ablation A3 produced
the largest effect of round 2 and the only movement outside a CI half-width, so it is the hypothesis with the
strongest evidence behind it; and a counted arm with export and the full fence is the cheapest way to learn
whether a development-block ablation reproduces as a pre-registered configuration.

**R3-2 `gate_context_free` — second.** The entry-19 gate (per-target sigmoid gate s_t ∈ [0,1] on the bounded
residual from a 2×32 head on the context vector, plus the out-of-domain term −λ·d(x) with λ = 1.0 fixed) applied
**on a context-free residual**. Why in this form and not standalone: after A3, the only live version of the gate
question is **whether the gate adds anything on top of the change that actually worked**.

**Standalone `anchor_gate` is dropped from round 3, and the reason is recorded rather than the arm quietly
disappearing.** Its premise was the §18.3 decomposition — that the anchor's usefulness varies by target — and A3
complicated that premise by showing the **context pathway**, not the anchor weighting, carried most of the P2
failure. A hypothesis that loses its motivation is recorded as having lost it. **Entry 19 keeps its bytes** and
stands as the record of what we believed when we believed it.

**`context_heads_only` is not in round 3.** The two halves of A3 are not symmetric — *the FiLM layer is
zero-initialised, so it starts as the identity and must learn its way in, while the heads' context is present from
step one, so a heads-only arm is not half of A3* — which makes it a **mechanism** question rather than a
performance one, and it costs a change to `export.py` at the one place where an error breaks export parity rather
than training. It waits for a round where the mechanism matters.

## 21.3 Selection: the fence filters, S orders within it

**Round 3's rule, fixed here before any arm runs: among the arms that clear the H1 fence, select by S; if no arm
clears the fence, select by S among all arms and report plainly that no arm cleared it.**

The worked example is round 2 (entry 20.2–20.4): S selected slot 8 at S = 0.8002 while slot 7 at 0.8619 was the
arm that came within one baseline of clearing the Secchi fence — a three-target mean of ratios choosing an arm
that loses a one-target fence another arm nearly clears. The new rule removes that pathology **without inventing a
metric or weakening either test**: the fence is unchanged (H1 against every applicable baseline, diff < 0 on each
of the three seeds, F6 and DS-10), S is unchanged (mean over Secchi, turbidity and TSS of MdSA ÷ `gbm_rgbn`), and
only their order of application changes. Selection is applied **once**, after both arms have been evaluated.

## 21.4 Comparators: the frozen set, inherited unchanged

Round 3 inherits the round-2 comparator set **unchanged**: nothing re-scored, nothing added, nothing dropped. The
set has been frozen since 2026-11-12 03:43 EST. `gbm_rgbn_ctx` at 36.511 remains the binding baseline on Secchi
until something beats it, and the honest frame of entry 20.5 travels with every number.

## 21.5 Fixed before any fit

Seeds 0, 1, 2; the selection unit the 3-seed ensemble mean (D-0); the carrier the INT8 seed-0 pipeline (DS-09);
the same two evaluation blocks, the same metrics and the same scorer; the thin strata (`turb_fnu` n = 15, `ssc`
n = 41) descriptive, always reported with n and interval; **KD weight 0 on both arms**, under branch 1 of entry 17
— the KD term moved no target by more than its parent's CI half-width on **both** no-KD twins, and dropping it
also removes the entire Test-S masking surface, which is stated as the evidence for the choice and not as its
convenience; 40 epochs, batch 32, and every other hyperparameter as `BASE_CFG`; no tuning of any of them. All
three seeds of both arms are reported whatever they show, and a failure is reported in the words round 2's
failures were reported in.

## 21.6 The code these arms need, and the rule it is written under

Neither arm exists in code today.

- **R3-1** needs one `ARMS` entry — `"context_free": dict(net="anchor", use_context=False, kd_weight=0.0)` — plus
  a unit test. `export.py` already branches on `use_context` (l. 53, 100, 113), so the INT8 carrier and the
  export-parity path need no change.
- **R3-2** needs the gate itself: the per-target gate head and the out-of-domain term in `nets.py`, its
  passthrough in `fit.py`, and the matching export path in `export.py`, with export-parity tests. This is the
  larger change and it is **not** written until R3-1 has run.

**Both are written under L-5**: any change to a file of the code record voids the stamp until the lead writes a
new code-state row; M7 sends the hashes and waits, and **no arm is fitted on changed code before that row
exists**.

## 21.7 What this entry does not do

It authorises no claim, no look, no freeze and no third arm; it changes no threshold, metric or comparator; it
lowers no bar. The §8a labels remain the only labels available, under the fence as written. Round 3's cap is **2
counted configurations**, set by the lead at this entry, and the F6 cap of 8 for round 2 is untouched and spent.
