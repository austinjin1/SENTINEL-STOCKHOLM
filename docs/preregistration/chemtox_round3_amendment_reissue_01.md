# M4 SENTINEL-Toxin — amendment re-issue 01: the bracket cell, the review fixes, and a disclosure

**Written by:** the M4 workstream, 2026-12-07, for the lead's stamp.
**What this is:** the re-issue amendment §5 requires when a count changes, covering the F2 bracket
redefinition, the F1–F9 review fixes, and one **A2 disclosure**. The stamped
`chemtox_round3_amendment.md` (`e37a1d32…`) is **not edited**; this file governs where it differs.

Precedence: part 3; `chemtox_round3_lead_rulings.md` (`433ca0fb…`); the stamped amendment; the
independent review `docs/preregistration/reviews/chemtox_addendum01_review_20261207.md`.

**No P1 fit runs until the lead stamps this file.** The P1 queue was stopped on both GPUs when the
review landed; its rows are superseded under P3-1.

---

## 1. DISCLOSURE: block label values were read as aggregates when the key was chosen

**What happened.** The first bracket computation ran on the **whole** round-3 universe
(`ladder_data.round3_universe(include_censored=True)`), which contains the T7 and T8 block rows. For
every bound-only row it took a per-cell `max` of the NOEC-side and `min` of the LOEC-side
`log10_conc_mol_L`, then compared `lo >= hi`. **Block row label values therefore entered those
aggregates**, which **A2** forbids before the look.

**Scope, stated exactly.**

| | |
|---|---|
| distinct block `result_id`s on the NOEC/LOEC side whose value entered a `max`/`min` | **83,942** (T7 natural 54,189 of 67,012 rows; T8 natural 40,873 of 55,567) |
| what was derived | six integers and one ratio per candidate key — cell counts, nominal counts, inconsistent counts, valid counts, row counts |
| what was **not** done | no per-row value was printed, stored or inspected; no model was fitted on them; no selection or block definition was changed; the frozen blocks and their hashes are untouched |

**Remedy, carried out before this entry was written.** The three-key comparison was re-derived on
**each track's training side only**, with every block row removed first by the same structural key
S3 uses (`holdout_unit` for T7, `latin_name` for T8). **The same key is clearly chosen, by the same
margin:**

| track / side | key | nominal | inconsistent | valid two-sided | rows in valid |
|---|---|---|---|---|---|
| **T7 training side** (165,748 rows) | old (cas·species·duration·effect) | 15,818 | 8,988 (**56.8 %**) | 6,830 | 17,660 |
| | **new (same test)** | 20,734 | 4,858 (**23.4 %**) | **15,876** | **33,381** |
| | looser (test·effect·duration) | 17,634 | 7,573 (43.0 %) | 10,061 | 22,591 |
| **T8 training side** (176,324 rows) | old | 16,248 | 9,626 (**59.2 %**) | 6,622 | 17,124 |
| | **new (same test)** | 22,264 | 5,611 (**25.2 %**) | **16,653** | **35,140** |
| | looser | 18,270 | 8,464 (46.3 %) | 9,806 | 22,163 |

**The choice was re-confirmed on training rows only, and it is the same choice.** The key follows
from ECOTOX's definitions (§2), not from any outcome, so the breach changed nothing about the
design; it is disclosed because A2 is a bright line and an aggregate is still a read.

**Prevention.** `ladder_data.round3_universe` gains a `block_safe` mode that refuses to return block
rows unless the caller passes an explicit `purpose="look"`, so an exploratory computation cannot
reach them by default. Pinned in addendum 03.

## 2. The bracket cell, and why it follows from ECOTOX's definitions

**The key is `test_id` + `effect_norm` + `measurement_norm` + `duration_h` + `conc1_type_norm`.**

A NOEC and a LOEC bracket **one** latent threshold only if they come from **one dose–response
series**. ECOTOX's own schema says when that holds:

* **`test_id`** is ECOTOX's identifier for a single test — one chemical, one species, one
  laboratory, one experimental setup. Two different `test_id`s are two experiments, and nothing in
  the database makes one study's NOEC comparable with another's LOEC. This is the component that
  matters: it is why the old key failed.
* **`effect_norm`** — a NOEC for mortality and a LOEC for growth are thresholds of different
  responses.
* **`measurement_norm`** — within one effect, the measured response must be the same quantity.
* **`duration_h`** — the threshold is duration-dependent; that is what P1's duration law models, so
  two durations are two thresholds by construction.
* **`conc1_type_norm`** — the concentration basis (active ingredient, formulation, total) must
  match or the two numbers are not on one scale.

The previous key, `test_cas · latin_name · duration_h · effect_norm`, pooled **across studies**: it
took the largest NOEC from any laboratory and the smallest LOEC from any other, so disagreement
between studies presented as an inconsistent bracket. That is why **56.8–59.2 %** of nominal
brackets were inconsistent, and why the fix more than doubles the valid ones.

Every component is chosen from definitions. **No component was selected by looking at how many
brackets it produced**; the looser key is reported above precisely so the lead can see the
definitional components earn their place rather than being tuned for yield.

## 3. The exact rule for a residual inconsistent pair

Within one test, `max(NOEC-side) >= min(LOEC-side)` still occurs for **23.4 % (T7) / 25.2 % (T8)**
of nominal brackets — non-monotone dose series, several response measures under one
`measurement_norm`, or transcription error. The rule, fixed now and applied without exception:

1. compute `lo = max` of the cell's NOEC-side values and `hi = min` of its LOEC-side values;
2. if `lo < hi`, the observation is **two-sided**: `theta in (lo, hi]`, `kind = "both"`;
3. if `lo >= hi`, the observation is **widened to the lower bound only**: `lo` is kept, **`hi` is
   set to `+inf`**, and `kind` becomes `"lower"`. The upper bound is discarded, never averaged,
   never reconciled, never used to adjust `lo`;
4. every such cell is **counted** in `interval_report["inconsistent_brackets"]` and the count is
   registered in `extra.detail.interval_report` on every row.

Why the lower bound and not the upper: a NOEC is evidence that no effect was seen at that
concentration, which survives a disagreement about where the effect starts. Keeping the upper bound
instead would assert an effect threshold below a concentration at which none was observed. The
choice is conservative — it widens the interval rather than narrowing it — and it is declared before
any fit.

## 4. The restated P1 premise

| | stamped amendment §5 | **re-issued** |
|---|---|---|
| bracket cells | 25,957 "cells covering 152,517 rows (68 %)" | **nominal** 20,734 (T7) / 22,264 (T8) on the training side |
| **valid two-sided brackets** | not distinguished | **15,876 (T7) / 16,653 (T8)** |
| rows in valid brackets | — | **33,381 (T7) / 35,140 (T8)** |
| inconsistent, widened to one-sided | not reported | **4,858 (23.4 %) / 5,611 (25.2 %)** |
| censored fraction of observations | 68 % of rows | **≈ 0.60** of observations |

**Honest restatement.** The stamped figure counted **nominal** brackets and did not distinguish the
ones that survive; the reviewer was right that it overstated the premise. Corrected, under the
same-test key, **P1 operates on ~16k genuinely two-sided observations per track** — 2.3× the
reviewer's corrected figure under the old key, and the censoring rate stays ≈ 0.60, roughly double
the ~35 % threshold at which published work finds censored-label gains begin. **The premise holds.**

**P(label) stays 0.20.** The fix repairs a premise I overstated; it does not make the model better,
and nothing here is evidence that P1 will win. The prior from the C2 result still applies: the
chronic-multitask lever was negative once clean, so A1 is expected to be poor, and if it is not,
kill rule 2 fires.

## 5. The F1–F9 review fixes

| # | Finding | Fix |
|---|---|---|
| **F1** | `p1_ladder_A1` optimised A3's censored likelihood, so it was not the declared point-target ablation; `as_point_targets` was dead code | A1 now reads **every** observation at its reported value via `as_point_targets`, forces all kind codes to `exact`, and scores plain **MSE**; `as_point_targets` is exported. A1 is the TRIDENT-2 / Wu / R3 form, so kill rule 2 compares the right things |
| **F2** | 55.9 % of nominal brackets inconsistent; the cell did not identify one latent | §2 and §3 above |
| **F3** | amendment §1's cumulative-softplus chain is not implemented | Declared deviation, for the lead to rule: **chronic ≤ acute** is implemented exactly as §1 says (`acr = softplus(u_acr)`), and **NOEC ≤ theta ≤ LOEC holds because they are bounds on theta**, so there is no chain to violate. Additionally implemented now: **MATC is constrained into its own cell's bracket** where one exists, which is the one within-cell ordering available for free, and the NOEL/LOEL family is explicitly folded into the NOEC/LOEC latent, as the reviewer noted was undeclared |
| **F4** | `assert_parity` had no production caller | Wired into **every** runner before the first fit of a cell, which **refuses to score** on a mismatch |
| **F5** | the 192 C2 rows predate P3-1 | Per the lead: they **stand**, with one disclosure row recording that they ran under the D6 closure authority before part 3 existed and therefore carry no `pre_review` marking |
| **F6** | addendum 01 pinned the MMoE runner at a stale hash | Re-pinned in addendum 03; the MMoE arm re-runs as fit v2 |
| **F7** | both code-pin entries incomplete — four executed modules unpinned (the GF-2 breach) | Addendum 03 pins `arch_v2_folds.py`, `arch_v2_grid.py`, `arch_v2_harness.py`, `arch_v2_selection.py` and every other executed module, with the list in **JSON** |
| **F8** | `--codepin-sha` accepted unvalidated | Validated against a **registered** code-pin row, and every file re-hashed; the runner refuses on a mismatch |
| **F9** | the development metric scored censored rows as exact points | **Named statistic:** the development selection metric is **micro-RMSE on exact observations only**, with the censored observations' interval coverage reported beside it and never mixed in. Censored rows are not scored as points anywhere |
| F10 | one counted assertion, not four | All four subtractions now assert their counts |
| F11 | both code-pin rows labelled addendum 01 | Addendum 03's row carries its own label |
| F12 | `trident2_reimpl` declared an encoder it no longer receives | Docstring corrected; and under the lead's question the arm is **retrained from TRIDENT-2's own Apache-2.0 source**, whose base encoder `extend_tokenizer_and_model.py` builds by adding tokens and resizing embeddings only — **no training**, so it is label-free and S4-compatible |

## 6. What this re-issue does not change

The universe, the hold-out unit, the frozen T7/T8 blocks and their sha256, the balanced draw, the
committed effect of 0.05, the comparator ladder, the claim rule S2, the S3 isolation requirement,
the kill rules, and GF-1 to GF-8. `T1_test`, `T6a_test` and `T6b_test` stay descriptive under F1 of
the arch-v2 rulings.
