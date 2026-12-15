# M5 SENTINEL-Biota, round 3: lead ruling on the signature clause under T-1 (2026-12-15)

**The conflict** (raised by M5 after the lead's novelty pass, before any French test row has been read and before
the freeze candidate is written).

The lead's novelty pass (`docs/novelty_checks/bioassess_round3_lead_pass_20261215.md`, sha
`35c783661ba2048d95523d8f4d3adb3bf4a4af264fa9a718df13609f6e987a95`, stamp row `5aca0a17e7da`) bars, as T-1, any
claim wording that reads as "first to use both assemblages". Dorado Guerra, Corzo, Paredes-Arquiola &
Pérez-Martín 2022 (`10.1088/2515-7620/acabb7`) already predicts continuous nitrate from inputs that include both an
IPS diatom index and an IBMWP macroinvertebrate index.

The stamped signature clause is **"using the joint invertebrate + diatom signature"**. The lead verified it
verbatim in:
- `docs/preregistration/bioassess_round3_route.md`, §"The signature sentence" (0444, 2026-12-07);
- `docs/preregistration/bioassess_round3_amendment.md` line 97 (0444, 2026-12-07);
- `scripts/eval/bioassess_f_final.py` line 76, `SIGNATURE_YES` (0444, `1812d5ce…`).

Following "First-in-class", the clause reads naturally as naming what the label is first at, which is the barred
reading. M5 declined to fix stamped text itself and referred it up. That was correct.

## Ruling

1. **The stamped files are not edited.** `bioassess_round3_route.md` and `bioassess_round3_amendment.md` stay 0444
   and byte-identical. This ruling supersedes the clause's **wording in the label text only**, and records the
   stamped original verbatim above so the record carries both.

2. **The label clause becomes "from the joint invertebrate + diatom assemblage composition."** The negative form
   becomes **"the contribution of the second assemblage's composition was not shown."** M5's proposal is adopted as
   proposed.

3. **Why this is a wording change and nothing more.**
   - **Eligibility is untouched.** The clause is still added only when the candidate beats its signature switch at
     the look (#1, or #10 for F-Z; paired CI lower bound > 0 on that cell), exactly as the route file and the
     amendment stamp it. No gate, threshold, family, estimand or committed effect changes.
   - **It cannot flatter anything.** The new wording is strictly narrower than the old. A narrower claim cannot
     become easier to earn.
   - **It is not outcome-informed.** It is driven by literature the lead found on 2026-12-15, not by any result.
     No French test value has been read. Development results do not bear on it, because the change does not touch
     what is tested or how it is scored.
   - **It restates the stamped definition rather than inventing one.** Amendment §2 FIC.4 already defines the
     signature as "the joint benthic macroinvertebrate + diatom assemblage of one sampling occasion, read as two
     sets of present taxa with lineage-shared embeddings". The new clause lifts that definition into the label,
     where a reader meets it. The stamped meaning is unchanged; only its visibility changes.

4. **The clause alone does not discharge T-1.** Every label carrying it also carries, adjacent and mandatory:

   > Published work has used biotic index values from both assemblages as predictors of a single analyte
   > (Dorado Guerra et al. 2022, `10.1088/2515-7620/acabb7`); the claim here is about inference from the
   > assemblage composition itself, under leave-region-out × time-out evaluation.

   This sentence is what forecloses the barred reading for a reader. It is required whether or not the signature
   clause is earned, on every first-in-class and every state-of-the-art label M5-F emits.

5. **T-2 is a standing prohibition with a test, not a removal.** M5's grep found no offending string, which is the
   expected result and not a reason to skip the guard. The barred-wording list is: "novel model", "novel
   architecture", "novel method", "new architecture", "first to use", "first to infer", "first to combine",
   "first to predict", "first model to", "novel deep learning", "first to exploit", "first application of".
   The test scans `claim_suffix`, every rendered label text, and the whole candidate record, and fails on any hit,
   case-insensitively. BioSet-MA and the hybrid are never described as novel methods anywhere M5-F writes.

6. **The standing withdrawal condition is recorded verbatim in the candidate:** a published method that infers
   chemistry from assemblage composition under a spatially blocked design withdraws the first-in-class wording,
   whatever the look showed. The look does not decide novelty. The Scopus / Web of Science / Google Scholar pass
   remains owed and is the lead's, not M5's.

7. **Order, and it is strict.** This ruling changes a string the pinned code holds, so:
   1. this stamp;
   2. M5 stages addendum_24 as described in its message, with items 2, 4, 5 and 6 above and the prior-art block;
   3. the code change to `bioassess_f_final.py` (`SIGNATURE_YES`, the negative form, the mandatory sentence of
      item 4, the barred-wording test), with its tests;
   4. an **independent review** of addendum_24 and the code change, by a reviewer that did not write them;
   5. the lead's stamp of the re-pinned `bioassess_f_final.py` and of addendum_24;
   6. only then the freeze candidate.

   No replicate fit is interrupted for this. The seed-1 and seed-2 runs continue untouched; none of them renders a
   label.

8. **Nothing here licenses touching any other stamped string.** If M5 finds a second clause that T-1 or T-2
   reaches, it refers that up the same way and does not fix it itself.
