# M3 SENTINEL-Microbe — round-3 routes per labelled cell (rule FIC)

**Date:** 2026-12-07. **Author:** M3.
**Governing texts:** lead rulings part 2 (`docs/plans/round3/LEAD_RULINGS_ROUND3_20261207_part2.md`, sections C4, FIC,
D1 and G2) and the novelty check `docs/novelty_checks/microbe_round3_20261207.md`.
**Status: DRAFT, stamped by the lead together with `docs/preregistration/microbe_round3_amendment.md`.** After the
stamp it is 0444 and never edited. **FIC.2: no route changes after any validation number exists on its track.**

No England label exists, and no number exists on any cell below.

---

## 1. Cells

The nine England heads are those of dev02 §4.2:
- **TON → `log_no3`:** the registered M3E analysis;
- **eight added determinands:** TP, DOC, conductivity, DO (primary family); pH, chloride, DO % saturation, NH4 (GEO
  family).

**Which cells can be labelled.**
- **Track H3** keeps its stamped criteria (D1). A cell can carry a label only if it is **confirmatory** under dev02 §0,
  decided label-free at the ids freeze from the ICC bound (MDE(Δρ) ≤ 0.20 at r = 0.8). TON follows its registered
  M3E §4 rule.
- **Track R3-A** is a new round-3 family and is **descriptive in every cell** (A3 per D1, amendment §3.6). Its rows
  below record the FIC.4 items for the record only. **No R3-A cell is labelled.**

---

## 2. Track H3 (NEON-frozen models, England transfer): route **first-in-class (§15.1)**

**Route basis.** Novelty check C1 found no published method for 16S → river chemistry trained on one national network
and tested on another.

**Comparators for every H3 cell** (FIC.3; stamped and part-1 lists unchanged; additions marked NEW). All are trained on
NEON only, on the same rows and inputs, under the same seed rule. A label needs Δρ > 0 with the 22-group cluster CI
excluding 0 against **each** of them, in each seed, after Holm.

1. **Published method**, kept although the route is first-in-class. This is stricter than FIC.3 requires.
   - The Warren et al. 2026 recipe, RF and XGB:
     - genus from the stamped exact-window mapping (dev02 §4.3);
     - genus from the classifier (amendment §4.3).
   - Published hyperparameters for TON; the authors' search for the other determinands (amendment §4.4).
2. RF/XGB[genus-CLR], the stronger of tuned and untuned as frozen.
3. Tier-0: GlobalMean and Ridge[DOY].
4. WA-PLS[V4] (part 1).
5. The per-head strongest simple baseline frozen at the NEON freeze (part 1).
6. **NEW, the tuned GBM given the same inputs and the same signal** (FIC.3, A4):
   - **`xgb_v4clr_tuned`** for M\* cells: XGB on the same V4-unit CLR table, with the W6 grid of
     `baselines.TUNE_GRIDS["xgb_clr_tuned"]` (`max_depth` {2, 4, 6} × `learning_rate` {0.03, 0.1}), chosen by
     site-grouped inner CV on NEON development rows;
   - **`xgb_v4mr_tuned`** for M\*_GEO cells: the same grid on the V4-MR features.
   - Each is fitted once on NEON, after the stamp and before the EA freeze.
7. **Matched baseline-only ensemble** (X8), wherever the candidate is an ensemble: Ens[Ridge + XGB] on genus-CLR.

**The cells.**

| Cell (England head) | NEON family; candidate | Signature (ecological information used) | Can a tuned GBM on the same inputs use it? | Switch-off ablation |
|---|---|---|---|---|
| TON (`log_no3`), registered | P; M\* = Ens[V4-Ridge + V4-XGB] | The **primer-harmonised exact-sequence assemblage**: every read's 230-bp V4 window after the 515F core, read across two networks without any taxonomy. No published method has used exact-sequence harmonisation for cross-network chemistry transfer; published recipes use SILVA genera (novelty check C1). | **Yes.** V4 units are table columns, so `xgb_v4clr_tuned` (item 6) uses the same signal and is a mandatory comparator. H3's novelty is the **task**, the first cross-network transfer, not information beyond a GBM's reach. | V4 units → genus labels, the same models and rows: Ens[Ridge + XGB] on genus (item 7) |
| TP (`log_tp`) | P; M\* | as TON | as TON | as TON |
| DOC (`log_doc`) | P; M\* | as TON | as TON | as TON |
| Conductivity (`log_sc`) | P; M\* | as TON | as TON | as TON |
| DO (`do`) | P; M\* | as TON | as TON | as TON |
| pH (`ph`) | G; M\*_GEO = `xgb_v4mr` ("table model with taxonomy labels", B12) | The **multi-resolution assemblage**: V4 units (3,000-unit cap) plus genus, family and order aggregates of the same reads | **Yes. The candidate is itself a GBM on that signal.** It can earn the cell only by beating its own tuned twin `xgb_v4mr_tuned` (item 6). The plan's expectation for that is ≈ 0, and it is stated now. | V4-MR → genus-CLR tables (RF/XGB[genus-CLR], item 2); unit cap → 500 (`xgb_v4clr`) |
| Chloride (`log_cl`) | G; M\*_GEO | as pH | as pH | as pH |
| DO % sat (`do_sat`) | G; M\*_GEO | as pH | as pH | as pH |
| NH4 (`log_nh4`) | G; M\*_GEO | as pH | as pH | as pH |

**Plain statement.** On H3, neither candidate uses an ecological signature that a tuned GBM cannot use.
- For the primary heads the candidate is an ensemble of two table models on V4 units.
- For the GEO heads the candidate is a GBM.

**The first-in-class claim, if earned, is a scoped claim about the task:** "first NEON → England transfer of 16S →
<determinand>, beating every comparator including the tuned GBM on the same signal". It is not a claim about a new
signature.

---

## 3. Track R3-A (SeqShare-X): no route; descriptive in every cell

Recorded under FIC.4 so the signature is on file before any number exists.

| Cell (England head) | Candidate | Signature | Why a tuned GBM on the same inputs cannot use it | Switch-off ablation |
|---|---|---|---|---|
| All nine heads above | anchor (M\* or M\*_GEO, frozen) + bounded sequence residual `s · Σ_k π_k g_θ(φ_k)` (amendment §3.2) | **ASV (window) sequence information for unseen taxa**: reads whose exact 150-bp window never occurs in NEON contribute through a response learned as a function of their 5-mer content, trained under clustered vocabulary dropout | A table has **no column for a window never seen in training**. The parity controls hand that information to tables in fixed form: nearest-neighbour reassignment (V4-XGB-nn, V4-Ridge-nn) and 256-bin sequence histograms (SeqBin-XGB). What a GBM cannot reproduce is a **learned, smooth per-window response** over sequence space, trained to survive vocabulary loss. Whether that matters is what R3-A measures. | (i) residual off (`s = 0`, i.e. M\*); (ii) vocabulary dropout off; (iii) sequence off: per-unit vectors, so unseen windows contribute 0 |

Why there is no route: R3-A is a new round-3 family; at icc 1.0 the 22 England groups give MDE(Δρ) ≥ 0.195, above
the committed effect of 0.10 (amendment §3.6; part-2 D1). **P(label) = 0**, and the number is reported as a
measurement.

---

## 4. What the lead can check

- Every candidate, comparator and ablation named here is defined in the stamped arch-v2 files, in amendment §3–§4,
  or in item 6 of §2 (the only additions).
- The route basis is novelty check C1, and its sources are tagged by who opened them.
- No validation number exists on any cell (registry: no `M3E/test`, `microbe_ea_test` or `microbe_round3*` row).
