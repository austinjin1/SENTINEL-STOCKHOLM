# SENTINEL-Lite (M7) — architecture round v2: slot 7's verdict and the pre-committed decision rule (entry 17)

**Written by:** M7, 2026-11-12, 05:25 EST, at the lead's direction (message of 05:22 EST). Dated, numbered,
append-only; a **new** file. Numbering continues entry 16
(`lite_arch_v2_reporting_note_20261112.md`, sha256 `62139ea4…d5c8`, 0444), which is not edited.

**Written before the numbers it governs exist.** At the time of writing, slot 7's no-KD twin was in its first seed
(`litev2_anchor_lite_nokd_fit_s0`, started 05:15 EST) and ablation A4 had not started; **no validation row for the
twin or for A4 existed in the registry**, and none of the four branches below could be chosen by looking at a
table. That is the point of the entry: the lead pre-committed the rule rather than picking an architecture after
seeing which numbers would flatter it.

---

## Entry 17

### 1. Slot 7's verdict, which is negative and is not softened

ANCHOR-Lite (slot 7), 3-seed ensemble mean on the corrected national-2b validation rows (rows `4e9e16572c0e`,
`fbe34abaa457`, `2097cc231ef1`, `609a40405e16`; `daf7bb0e03ce` on `val_p2`): Secchi MdSA **35.70** (2nd of 22,
behind S10 TabPFN 34.65), turbidity **97.76** (10th of 21, best S11 83.13), TSS **97.39** (13th of 22, best
P3b 1e-4 78.06), chl-a bal-acc **0.421** (3rd of 21), `val_p2` FNU MdSA **283.49** (18th of 21, best S11 141.43).
The frozen §8a label needs H1 for Secchi **and** for turbidity or TSS against every applicable baseline with
diff < 0 for each of the three seeds; this fails at the first fence. **Nothing from slot 7 is written anywhere as
an achievement**, and no "state of the art" or "first-in-class" wording is used. The paired comparisons are run at
selection, as pre-registered, and are not pre-empted here.

### 2. The architecture's own verdict: the network against its own anchor (belongs in the body of the write-up)

Comparator `S6_gbm_parity` **is** the §4.2 anchor's own evaluation table — one registered artefact (experiment
`lite/v2_anchor_artefact`, sha256 `63ef5fe5…a921`), the same three GBM seeds, the same rows by uid, the same
metric, and the same table the hybrid reads as its `a_t` term (`litev2_comparators.py:75`). So the effect of the
network is directly measurable and no extra arm was needed:

| Block / target | S6 = anchor alone | ANCHOR-Lite | effect of the network |
|---|---|---|---|
| national Secchi MdSA | 36.517 | 35.702 | **−0.82, helps** |
| national turbidity MdSA | 97.431 | 97.757 | +0.33, hurts |
| national TSS MdSA | 104.392 | 97.393 | **−7.00, helps** |
| national chl-a bal-acc | 0.367 | 0.421 | **+0.053, helps** |
| `val_p2` FNU MdSA | 163.844 | 283.492 | **+119.65, hurts badly** |

Descriptive strata, never quoted as results and always with n and the interval beside the point estimate: national
`turb_fnu` S6 170.62 against 244.36 at **n=15, CI 87–1,326**; `ssc` 210.86 against 208.51 at **n=41**.

Two sentences that go with the table, in the body and not in a footnote:

- **The hybrid is beaten by a GBM on its own embedding.** S11 (GBM stacked on the pooled embedding of the config-3
  network) scores 141.43 on `val_p2` where the hybrid scores 283.49 and its own anchor 163.84. The useful signal in
  the CNN embedding is better exploited by a GBM on top of it than by a bounded residual inside the network. This
  is the most important thing slot 7 produced.
- **κ is not what binds.** The bounded residual μ_t = a_t + κ·tanh(Δ_t/κ) (κ = 0.3 Secchi, 0.5 otherwise) limits how
  far the network *can* move the anchor, yet on P2 it moved far enough to lose 120 MdSA points. The correction is
  wrong out of domain rather than too small: it is learned on ~10,651 national rows against 60 P2 rows and applied
  to 153 river FNU rows at another scale, while the GBM anchor degrades gracefully.

### 3. A design weakness, stated as a reason and not as a result

**60 P2 training rows against 153 P2 evaluation rows** is a design weakness of this round. It is not a finding; it
is why the P2 outcome was predictable in advance, and it is stated in its own line wherever the P2 numbers appear.

### 4. The lead's pre-committed decision rule (declared 05:22 EST, before the twin and A4 reported)

- **If the no-KD twin ≈ slot 7 on every target** — no target moving by more than its CI half-width — the KD term is
  doing nothing, and the 0.3 KD weight and the teacher machinery come out of the next arm rather than being
  carried forward unexamined.
- **If A4 (reduced-row anchor) degrades much more than slot 7 does under the same reduction**, the anchor carries
  the result and the network is a small correction on top; the redirect is toward the S11 shape — embedding plus a
  GBM head — not toward a larger residual network.
- **If A4 degrades about as much as slot 7**, the network carries real weight on the national block and the P2
  failure is domain shift rather than architecture; the redirect is an out-of-domain shrinkage of the residual, the
  correction pulled toward zero as the input leaves the fitted distribution so the architecture cannot do worse
  than its own anchor, plus more P2 training rows — which is the standing instruction whenever a stratum has 60
  rows.
- **In every branch:** no arm is declared by pointing at the validation table it should beat. Each new arm gets its
  own pre-registration entry, with its reason written from this reasoning and **dated before it runs**, and the
  lead stamps it as usual.

Nothing in this entry changes a threshold, a gate, a metric, a comparator list or a claim rule, and it lowers no
bar. The comparator set has been frozen since the gate closed at 03:43 EST: nothing has been added or re-scored.
