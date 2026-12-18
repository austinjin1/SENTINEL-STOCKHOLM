# Erratum 02 to the Stage-1 line-guard ruling (stamp row `602053b8ca31`), 2026-12-18: the formula as written is wrong

**The ruling's shorthand `min(own high, headroom now)` is wrong, and read literally it throttles lines that are not
in danger.** The correct guard, which is what the ruling's own arithmetic computed, is
**`min(own high, own point estimate + headroom now)`**. M1 applied the correct form. The lead is recording the
defect in the wording rather than letting a later reader obey the shorthand.

## 1. Why the shorthand is wrong

1. **Headroom is defined as `cap − spent − Σ(points of unfinished lines)`, and a line's own point estimate is
   already inside that sum.** The projection therefore passes the cap when a line exceeds **its own point estimate
   plus the headroom**, not when it exceeds the headroom alone.
2. **The ruling that introduced this got the arithmetic right and the wording wrong.** The counts determination
   (row `233ebfa16293`) ruled A1's trigger at **41.9 = 33 + 8.9** — point estimate plus headroom, explicitly. The
   line-guard ruling then compressed that into `min(own high, headroom now)`, which is a different and stricter
   quantity.
3. **At the time it made no visible difference, which is why it survived.** With headroom at 8.9 both readings
   trapped the same four lines. It separates the moment headroom moves.

| line | own point | own high | literal shorthand `min(high, 26.6)` | **correct `min(high, point + 26.6)`** |
|---|---|---|---|---|
| A3 | 11 | 25 | 25 | **25** — same |
| A4 | 18 | 35 | 26.6 | **35** |
| A5 | 10 | 22 | 22 | **22** — same |
| A6 | 24 | 48 | 26.6 | **48** |
| A7 | 30 | 90 | 26.6 | **56.6** |
| A8 | 54 | 75 | 26.6 | **75** |

4. **The literal shorthand would cap A4, A6, A7 and A8 at 26.6 GPU-h each** — A8 at a third of its own high — and
   would stop four lines mid-run for no reason, which is a different failure from the one the ruling was written to
   close but a failure all the same.

## 2. The headroom moved, and it moved the right way

5. **A1 came in at 15.34 GPU-h against a point estimate of 33, an underrun of 17.66.** Recomputed:
   `460 − 0.1 − 15.34 − 418 = 26.56`, so **headroom is 26.6, up from 8.9**. The lead reproduced the arithmetic.
6. **A1's underrun un-traps A3, A4, A5, A6 and A8** — each is now bounded by its own high rather than by the cap.
   Only A7 stays headroom-bound, at 56.6 against its own 90.
7. **This is the rule working in the loosening direction**, which neither the ruling nor M1 anticipated. A fixed
   table would now be throttling five lines that have room. **The case for recomputation was argued from the risk of
   overrun; its first real exercise was an underrun.**

## 3. Two things M1 did that the lead is recording

8. **It reported 15.34 GPU-h, not the 27.16 hours of segment wall time**, because `gpu_entry` acquires the card
   after the CPU build and build minutes hold no card. **The larger figure would have been the flattering one
   against a 33-hour estimate** and it is not the GPU-h. Reported against its own interest.
9. **It refused to route the fold-2 and fold-3 forecasts to a GPU.** Stamped §9 puts GBM forecasting on CPU through
   a forecast-only load, and the lead's instruction to use the idle cards did not override it. **Taking a card to
   make a card look busy would contradict the amendment**, and M1 said so rather than complying. Correct, and the
   lead's instruction should have carried that exception on its face.

## 4. Completeness, verified as a proof rather than a count

10. **Folds 2 and 3 each hold 285 of 285 Q19 boosters, 15 units complete, 0 partial, 0 missing**, and E1's
    `config_store_sha` now computes for both folds. **That is a completeness proof, not a tally** — the hash refuses
    unless every unit record and booster is present. Fold 2's 258 new boosters match the 258-remaining figure
    measured before launch.

## 5. Ruling

11. **The guard is `min(own high, own point estimate + headroom now)`**, recomputed before each line starts and as
    each lands, in every Stage-1 line and in any workstream that adopted this schema. The shorthand in
    `602053b8ca31` §2.4 is struck.
12. **A3 proceeds at a working figure of 25 GPU-h**, its own high, which both readings agree on. A7's figure is
    **56.6**, not 26.6 and not 90.
13. **Everything else in the line-guard ruling stands** — the reporting duties at 25, 50 and 75 %, the report before
    any projection passes 460, two-hour segments, exit-75 resume, `NoCardError` waiting rather than substituting a
    card, and both disk floors checked before every segment rather than at launch.

## Lesson

**The ruling computed the right number and then wrote down a different rule.** 41.9 came from `33 + 8.9`; the
sentence that generalised it dropped the `33`. For nine days the two readings agreed, because headroom was small
enough that every trapped line was trapped either way — **a wrong rule and a right rule are indistinguishable until
the quantity they disagree about moves.** It moved by an underrun, in the direction nobody was watching for, and
the only reason it was caught is that M1 applied the arithmetic the determination had shown rather than the
sentence the ruling had written.
