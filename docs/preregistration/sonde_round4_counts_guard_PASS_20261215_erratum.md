# Erratum to the counts-guard PASS stamp (row `2d4c819d0e93`), 2026-12-15: the equivalence claim rested on the defect

**M1 has withdrawn the M20 equivalence claim, and its reason invalidates a finding the lead stamped as settled.**

## 1. What was stamped

The guard-PASS stamp recorded the M20 mutant as an **equivalent mutant**, on M1's argument that "no path through the
loop increments `n_read` for fewer than `len(ordered)` sites without an exception propagating, so the final
comparison cannot fire". The reviewer attacked it with **eight constructed routes**, found that seven failed to
distinguish the mutant and one — **R2** — succeeded only by "fabricating a state the program cannot reach", and
concluded that "30 of 31 with the 31st equivalent" was the right characterisation rather than an escape hatch. The
lead accepted that and stamped it.

## 2. Why it was wrong

1. **The condition was unreachable because the loop raised, not because the design prevented it.** The fourth review
   found the per-site loop refusing on a missing hourly file — a refusal that fires **after** the ledger write and
   that would have spent the single authorised run against the real block's 64 recorded absences. **With that
   refusal in place, `n_read` could never diverge from `n_expect`, because the function exited before it could.**
2. **So the equivalence argument was a property of the bug.** M1's own words, which the lead adopts as the record:
   "I built an equivalence argument on top of the very bug the review was looking for, and then defended it against
   your reviewer's eight routes. … **An equivalence argument that rests on a defect elsewhere is not an equivalence
   argument.**"
3. **It explains the reviewer's result rather than contradicting it.** Seven of eight routes were blocked **by the
   defect**, and the eighth needed an "unreachable" state that was in fact reachable in the real block all along —
   64 times over. The reviewer's instruments were sound and its arithmetic was right; **what neither party
   questioned was whether the barrier doing the blocking was supposed to be there.**
4. **The claim is WITHDRAWN and the finding reversed: M20 is killable and a test kills it.** With the loop now
   skipping a recorded absence, the end-of-run `n_read != n_expect` check is **live and correct at 665**, where it
   had been vestigial. The honest mutation score is no longer "30 of 31 with the 31st equivalent"; the 31st is
   killed.
5. **The lead stamped an equivalence finding without asking what made the condition unreachable.** The reviewer was
   told to attack the claim and did so thoroughly, within the premise. **Nobody tested the premise.** Attacking a
   claim by constructing routes assumes the obstacles are intended; the question that would have found this is
   simply *"why can't this happen?"* rather than *"can I make it happen?"*

## 3. What stands

6. **The guard-PASS stamp is not withdrawn.** Revision 3 passed on its merits, and the defect it contained was found
   by the route that stamp authorised — a run against the real tier, which refused cleanly before the ledger write
   and exposed the expectation, then the fourth review, which found the premise's second home.
7. **Everything else in that review stands**: B1 closed on 8 of 8 routes, B2 measured end-to-end, C1's anchors, N3
   killed, N11's tiers check exercised in both directions, and the provenance prover shown able to fail.
8. **The two instruments remain exactly as valuable** — `if True:` failing many tests to prove a statement executes,
   and a canary silent over 65 tests but firing once over 8 adversarial routes. **They correctly characterised the
   code as it then stood.** An instrument that measures a defective program accurately is not a defective
   instrument.

## 4. A nuance M1 added to the C2 lesson, which the lead accepts

9. C2 required a matcher tightened onto the single mechanism each test names, and the reviewer later found that very
   matcher helped freeze the superseded branch in place. **M1's reading is right and is recorded:** "a matcher
   tightened onto a *correct* mechanism becomes a lock on it when the mechanism later turns out to be wrong; that is
   a cost of tight matchers, not an argument against them." The C2 ruling stands — two guards that mask each other
   are pinned by neither — with that cost now stated beside it.

## 5. The fixture gap is the finding to keep

10. **`block` always wrote `n_files = len(SITES)` for every tier, so the suite was structurally blind rather than
    merely missing a case.** Eighty-two passing tests could not express a block with recorded absences. The new
    `short_block` — 3 pinned sites, 2 hourly files, manifest recording 2 — is used by four tests: the run completes
    and returns counts; the ledger records exactly one run and a second is refused; a file missing **beyond** the
    recorded absences is still refused; and a file vanishing between snapshot and read is caught by the now-live
    backstop. Tests 82 → 86.
11. **A test suite that cannot express the shape of the real data is not a weak suite, it is a suite about a
    different object.** That is the generalisation, and it is the most transferable thing in four reviews.

## Lesson

**The lead asked the reviewer to attack a claim and never asked why the claim was true.** Eight routes were
constructed against a premise nobody examined, seven were blocked by a defect, and the answer was recorded as
settled. *"Can I make this happen?"* is a weaker question than *"why can't this happen?"* — the first explores a
space bounded by whatever is in the way, and only the second asks whether what is in the way belongs there.
