# M5 SENTINEL-Biota round-3 amendment: lead stamp and rulings (2026-12-07)

**Stamped together** (the lead read every file in full on 2026-12-07):

| File | sha256 |
|---|---|
| `docs/preregistration/bioassess_round3_amendment.md` (revision 2) | `40338044b6451edcf766761ef12cc4ffad014a51f79b29ccecf2ec9b247498b8` |
| `docs/preregistration/bioassess_round3_route.md` | `2d6c19e3c248c14b762286a79f9efb14a69ea3bb077e90a0f4b2da9f1ae50559` |
| `docs/novelty_checks/bioassess_round3_20261207.md` | `be554ffd00639d2039a539455ba50e0e0da396bde0cc00776c7177753f6b1fa7` |

**Pin check.** All 40 entries in amendment §9 were re-hashed by the lead, and all match.

**What governs.** These files are read with part 1 and part 2 of the round-3 rulings. Where this file differs, this
file wins.

## Rulings attached to the stamp

**B1. TabPFN v2 leaves the credited ensembles.** The lead takes the §6.3 option.
- In `ens_f` / `ens_zs` and in the matched controls `fxr_noset` / `fxr_swap` (`fzr_*`), the TabPFN v2 member is
  replaced by `lgbm_full_tuned`. Each control's rule is otherwise unchanged; for example, `fxr_swap` adds the best
  listed single baseline that is not a member.
- TabPFN v2 stays a **listed comparator**.
- Reason: the user's decision of 2026-12-07 (TabPFN as comparator only), and the Section 10 clause of v2's licence.
  That clause would put "TabPFN" at the start of a SENTINEL-credited model's name, which is unacceptable.

**B2. TabPFN-2.5 / 3.5 as comparators.**
- They run in a separate environment, never `sentinel2`.
- The lead asks the user to accept Prior Labs' licence on Hugging Face. The lead downloads the weights; agents handle
  no credentials.
- The §6.1 precondition stands: **no candidate validation number on any track before these comparators can run.**
  Code, G3, G4, the MEMLM probe and the non-TabPFN comparator development may proceed.

**B3. Route.** **First-in-class** for every labelled cell, fixed now (route file). The switch rules and the
signature-sentence rule are fixed as written.

**B4. Novelty pass.**
- The human Scopus/Scholar pass is done before the FREEZE, and before any first-in-class wording leaves the
  repository.
- If it finds a published method for a cell's exact task, the first-in-class route of that cell is **void**. The cell
  can then earn only a SOTA label, by beating that method added as a comparator.
- This change can only be stricter, so it is allowed after validation numbers exist.

**B5. Pre-fit code-pin entry (gate).** After the §8 step-1 code changes and before the first candidate validation fit:
1. The workstream writes `docs/preregistration/bioassess_round3_addendum_01.md`, pinning every changed module:
   - `ftrack`, `fdev` and `bioset_ma`, including #4′, #9 and #10;
   - the comparator wrappers;
   - the parity log;
   - `scripts/eval/bioassess_f_final.py`, with its sign-rule tests.
2. An independent reviewer reads it.
3. The lead stamps it after reading the review.

**B6. Other confirmations.**
- A3 is applied per cell at G4 (amendment §4). A2 does not apply (existing block).
- The committed effect is 0.02.

**B7. The K-GBM parity outcome is noted as descriptive evidence.** On the spent M5-X development design, BioSet-MA's
edge over a tuned GBM with the same inputs disappears: −0.003 (UK) and −0.039 (lakes).
- It does not change this design. France is a new block at about 260–300k training rows per fold.
- It raises the bar the candidate must clear: `lgbm_full_tuned_2a` is mandatory in every cell.
- The kill rules, G6 and the cost stops apply as written.

**B8. Lead gates in the order of work (§8).**
- the G4 stamp: split file, codes tabulation, `power_f_v1.json`;
- the MEMLM / MEMLMc cost ruling;
- the FREEZE, after the independent pre-test review and the commit and push (part 2, C1).
