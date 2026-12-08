# M3 SENTINEL-Microbe — round-3 deviations file 02: the NEON look's strongest simple baselines (review F16, option 2)

**Date:** 2026-12-08. **Author:** M3.

**Authority:**
- the independent NEON-path review of 2026-12-07, finding F16
  (`docs/preregistration/reviews/microbe_neon_look_path_review_20261207.md`);
- the lead's ruling of 2026-12-08, which adopts **option 2**.

**Status:** proposed. It takes effect with the lead's stamp: a lead-written `microbe/prereg_snapshot` row that maps
this path to this file's sha256. It must be stamped **before** `FREEZE_microbe.json` is written. Once stamped it is
never edited.

**What had been seen when it was written.**
- No NEON test row and no NEON test label had been read.
- No FREEZE existed, and no look had been claimed.
- The decision below uses only the freeze candidate's lists and the pre-fit plan.

## 1. The rule this file applies

- **Amendment §6 fixes the strongest simple baseline at the freeze.** It is the best development-LODO model of the
  parity list that is not the candidate, per target. Any SOTA or architecture label on a target needs a win over it
  **on the test block**.
- **§7.4 states this for M\*_GEO.** The same rule governs M\* for any H-M3 label.
- **Why it is now binding.** Under round-3 deviations 01 (option 2), nothing is fitted inside the claim. A model
  without a pinned, pre-fitted state can therefore never be scored on this block, and after the look the block is
  spent (sota_campaign rule 1).

## 2. The finding (F16): the 16 per-target baselines of the freeze candidate

| Family | Target | Strongest simple baseline | Pre-fit status on 2026-12-08 |
|---|---|---|---|
| P | `log_tn` | `xgb_v4clr_mo` | no path: a joint multi-output model; new code, and about 11–15 CPU-h |
| P | `log_tp` | `ridge_v4clr` | already in the plan (a member of M\*) |
| P | `log_doc` | `tabpfn_v4clr` | no path: TabPFN must run inside the claim on a GPU |
| P | `log_no3` | `tabpfn_clr` | no path: TabPFN must run inside the claim on a GPU |
| P | `log_sc` | `xgb_v4clr_3000` | a `prefit` path exists; not planned |
| P | `log_turb` | `wa_pls` | a cheap new path (WA-PLS state) |
| P | `do` | `xgb_clr_context` | a `prefit` path exists; not planned |
| P | `log_chla` | `xgb_v4clr_context` | a `prefit` path exists; not planned |
| G | `ph` | `wa_pls` | a cheap new path |
| G | `log_cl` | `xgb_clr_tuned` | already in the plan (a G comparator) |
| G | `log_so4` | `ridge_clr` | a `prefit` path exists; not planned for G |
| G | `log_ca` | `ridge_clr` | a `prefit` path exists; not planned for G |
| G | `log_dic` | `wa_pls` | a cheap new path |
| G | `do_sat` | `rf_clr_tuned` | already in the plan (a G comparator) |
| G | `log_nh4` | `xgb_clr_context` | a `prefit` path exists; not planned for G |
| G | `log_uv254` | `xgb_v4clr_context` | a `prefit` path exists; not planned for G |

The values are those of the freeze candidate; the FREEZE fixes them. If the FREEZE names another baseline for a
target, the classification above is redone by the same rule before the FREEZE is written.

## 3. The options put to the lead

| Option | Targets that can carry a label | Cost |
|---|---|---|
| 1. Pre-fit all 16 | 16 | About 2 CPU-h, plus 11–15 CPU-h for `xgb_v4clr_mo`. About 40–50 GPU-minutes of TabPFN **inside** the claim (114 fit-and-predicts per TabPFN model at about 13 s), which pushes the claim toward the 2-h limit. New code for TabPFN, the multi-output model and GPU locking in the NEON driver; a review. |
| **2. Pre-fit the 13 with a path or a cheap one (ruled)** | **13** | About 2 CPU-h at nice 10. One new state class (WA-PLS). No GPU. A review of the added NEON-path code. |
| 3. Pre-fit none | 0 | The NEON look is descriptive for every label. |

## 4. The decision (option 2)

1. **Pre-fitted and scored.** The 13 baselines of §2 that have a path, or a cheap one, are pre-fitted before the claim
   and pinned like every other state (deviations 01; review fixes R1–R6), on exactly the protocol's training rows:
   - family P on both routes (`timeout`, and `reserve` with sample descriptors off);
   - family G on `timeout`.

   Each new unit is fitted on its own target(s) only. This is exact for these per-target learners: XGB, ridge and
   WA-PLS fit each target independently, with the same features and the same seed. On the test block, each is
   scored against the candidate of its family by the same paired comparisons as the other references.
2. **Descriptive.** `log_tn`, `log_doc` and `log_no3` are **descriptive** on the NEON look, on both routes, for every
   SOTA or architecture wording:
   - their results are reported;
   - no label is attached to them.
3. **Unchanged.**
   - The H-M3 (16 hypotheses) and H-GEO (8) pass rules, their references and their Holm families.
   - Every other target's comparators.
   - The England track H3. Its comparator plan already contains a full-NEON fit of every strongest simple baseline,
     the TabPFN models included (log E50).

## 5. Why this lowers no bar

- **It is a pre-look decision.** It is made from the plan and the candidate's lists only, before any NEON test row
  or label is read.
- **It withholds labels.** On 3 targets it removes the possibility of a label. It does not replace their strongest
  simple baseline by a weaker comparator, and it does not drop the requirement.
- **Nothing else changes:**
  - no comparator is removed from any target that can still carry a label;
  - no threshold, interval or Holm family is changed.
- **Test-B.** These 3 targets may carry a label only on a later block whose look pre-fits their baselines, e.g.
  Test-B (NEON RELEASE-2027). That is not decided here.

## 6. What changes in code (written now; the new units are fitted only after the stamp; reviewed before the FREEZE)

- **New units.** The 13-baseline units go in a separate plan and separate per-part manifests (`extra`), written by
  a separate driver. The running pre-fit plan and manifests stay as they are.
- **WA-PLS.** It gets a pinned state class whose predictions equal `wa.fit_predict` exactly.
- **Pre-claim checks** (`prefit_look.py`, R1–R6). They cover the extra units: coverage by key, seed set and target
  list; code-pin and data ties; training rows; the rehearsal against the development OOF; the closed record.
- **Scoring** (`microbe_final.py` and `geo_look.py`). Every target reports the candidate against its strongest
  simple baseline, at the site and domain units with Holm across the hypotheses of the family, as for the other
  references. A target's label is eligible only if it also passes this comparison and is not one of the 3 in §4.2.
- **The FREEZE** pins the extra manifests and lists the 3 descriptive targets together with this file's stamp row.

## 7. Cost and limits

- **Units:**
  - P, per route × 19 domains: `xgb_v4clr_3000` (`log_sc`; seeds 0–2), `wa_pls` (`log_turb`), `xgb_clr_context`
    (`do`; seeds 0–2) and `xgb_v4clr_context` (`log_chla`; seeds 0–2);
  - G × 19 domains: `wa_pls` (`ph`, `log_dic`), `ridge_clr` (`log_so4`, `log_ca`), `xgb_clr_context` (`log_nh4`;
    seeds 0–2) and `xgb_v4clr_context` (`log_uv254`; seeds 0–2).
- **Size:** 532 states in all. About 2 CPU-h at nice 10, 4 threads, inside the M3 limit of 2 concurrent jobs. Under
  0.2 GB of disk (M3 cap 20 GB).

## 8. What the lead can check

- §2 against the candidate's `model.strongest_simple_baseline` and `model_geo.strongest_simple_baseline`, and
  against review F16.
- §4.2. The 3 descriptive targets are exactly those whose baselines have no pre-fit path without new code and GPU
  time inside the claim.
- The FREEZE lists the 3 descriptive targets and pins the extra manifests.
