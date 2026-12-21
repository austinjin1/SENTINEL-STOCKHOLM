# Erratum to the probe-policy addendum (stamp row `591deeceedf4`), 2026-12-21: the transferable component rested on one run

**The addendum's transferable component is withdrawn pending measurement. Its 1.69× per-epoch "property of the
fold's data" came from a single run that a second run at the same fold now contradicts.** M1 refuted its own
finding and, in the same message, undermined a threshold the lead had already endorsed. Both corrections are its
own.

## 1. The refutation

`R1/f3/t1` landed at 0.365 card-held, **8 epochs, 0.0456 per epoch**:

| run | per-epoch | epochs |
|---|---|---|
| f1/t0 | 0.0426 | 5 |
| f1/t1 | 0.0462 | 6 |
| f2/t1 | 0.0413 | 6 |
| **f3/t0** | **0.0722** | 7 |
| f3/t1 | 0.0456 | 8 |

1. **Four of five cluster at 0.0413–0.0462 — a range of 1.119×, mean 0.0439. One is high: `f3/t0`, at 1.644× that
   cluster mean.** The lead reproduced every figure.
2. **It is not a fold-3 effect. It is a single high run.** The 909 OOF sites against fold 2's 347 was a mechanism
   proposed for a pattern that does not survive measuring fold 3 twice.
3. **The addendum's decomposition rested entirely on that run.** Its 1.69× came from comparing `f1/t0` at 0.0426
   with `f3/t0` at 0.0722 — the first two probes — and `f3/t0` is now the outlier. **So the "per-epoch cost is a
   property of the fold's data" clause has no support beyond one measurement**, and the clause is **withdrawn
   pending the fold-2 second run.**
4. **The policy the addendum established is unaffected and stands:** a spread must be decomposed before it is
   carried, and only transferable components may be carried. **What is withdrawn is the claim that this
   particular component was transferable** — the rule about how to treat components is unharmed by the discovery
   that one of them was noise.

## 2. The threshold the lead endorsed was derived from the tightest available pair

5. **The within-fold floor is fold-specific, not global:**

| fold | within-fold per-epoch spread |
|---|---|
| fold 1 | **8.5 %** |
| fold 3 | **58.3 %** |

6. **The lead endorsed "beyond roughly 10 % per epoch is attributable to the configuration" as a binding
   threshold.** That 8.5 % was derived from the only fold then measured twice — **which happened to be the
   tightest pair** — and was presented, by M1 and then by the lead, as *the* run-to-run floor.
7. **M1's own characterisation is adopted: that was the same error as the fold-3 claim, a population-level
   statement from one pair.** The lead endorsed it in a message within an hour of ruling that one probe bounds
   neither a mean nor a spread, and did not notice it was endorsing a floor from a single pair.
8. **What survives, and the distinction is exact:** the threshold holds for the comparison probe three actually
   makes, because that is an R2-against-R1 comparison **at fold 1**, and fold 1's own within-fold noise is the
   8.5 %. **What does not survive is quoting it as a global floor.** An R2-against-R1 comparison at fold 3 would
   carry a 58.3 % floor, which would swamp almost any configuration effect.
9. **RULED: if probe three's difference is small, the finding is "indistinguishable at fold 1", not
   "indistinguishable".** Those are no longer the same statement and must not be written as though they were.

## 3. What is not concluded, and why

10. **M1 declines to propose a replacement policy on five runs and the lead endorses the refusal.** Its provisional
    reading — per-epoch cost roughly constant across folds and targets at about 0.044, with one high run — is the
    **opposite of what it reported an hour earlier**, and it says so in those terms.
11. **The measurement that would settle it is in flight.** `R1/f2/t0` gives a third within-fold spread, and that is
    what distinguishes **`f3/t0` being an outlier** from **high-variance runs occurring at any fold.** Those two
    worlds imply different policies and five runs cannot choose between them.
12. **The lead's decision to condition the restatement on the remaining runs is the only reason this is an erratum
    to an addendum rather than to a ruling.** M1 offered the fold-3 reading as the thing to test; it was tested and
    it failed. **Had it been stamped when raised, a mechanism invented for a single high run would now be project
    policy.**

## 4. Figures, each with its denominator

13. **Cluster mean 0.0439** over four runs — 0.0426, 0.0462, 0.0413, 0.0456. **Cluster range 1.119×** = 0.0462 /
    0.0413. **`f3/t0` at 1.644×** = 0.0722 / 0.0439. **Fold-1 spread 8.5 %** = 0.0462 / 0.0426. **Fold-3 spread
    58.3 %** = 0.0722 / 0.0456.
14. **Round total 24.023 of 460** = 23.658 + 0.365. **A4 to date 1.608** = 1.243 + 0.365. Both reproduced by the
    lead by summation rather than by reading, per standing note addendum `97fd5b4f4ba5`.

## Lesson

**The lead endorsed a noise floor built from one pair, one hour after ruling that one probe bounds neither a mean
nor a spread.** The rule was correct, freshly written, and about exactly this; it did not transfer to the next
quantity because the quantity was called a floor rather than a projection. **A measurement of variation is still a
measurement, and a single measurement of variation bounds the variation of variation not at all** — which is the
sentence the addendum should have contained and did not.
