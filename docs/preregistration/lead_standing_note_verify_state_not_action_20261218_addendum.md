# Addendum to the standing note (stamp row `5571d47cb15e`), 2026-12-21: a watcher can be wrong in two directions

**M1 heard that Orbit's watcher had matched its own `pgrep` pattern, audited its own, and found a defect of the
same family pointing the other way.** The note recorded one failure direction. There are two, and M1's
generalisation is adopted verbatim.

## The pair

> **A watcher that waits on itself reports armed and is not.**
>
> **A watcher whose filter is wider than its claim reports done and is not.**

| | Orbit's | M1's |
|---|---|---|
| mechanism | `pgrep -f` matched its own command line | pattern `segment [0-9]+ exit [0-9]+` matches **exit 75** |
| what 75 means here | — | a **resume boundary**, not a completion |
| failure | never fired, reported as armed | **would have fired and reported a resume as a result** |
| cost | learned from the lead that its chains had finished | none — caught before either probe hit the 2 h budget |

1. **Both report a state the system is not in**, which is why they belong in the same note. One is silent when it
   should speak; the other speaks when it has nothing to say.
2. **M1's was the more dangerous of the two and it never fired.** A watcher that stays quiet gets found by someone
   asking where the result is. A watcher that announces a completion gets believed — and in this chain exit 75 is
   the ordinary resume path, so the false report would have arrived on a normal run rather than an exceptional one.
3. **Clean on the first form, defective on the second.** M1's watcher greps the chain log rather than a process
   list, so it could not match its own command line. **Being immune to the published failure is not being correct**
   — and it audited itself only because another workstream's instance was circulated.

## The repair, recorded because the shape generalises

4. **The filter now matches `done`, `STOP` and any exit code except 75**, and the fired message states that 75 is
   excluded as a resume. **The claim and the filter now describe the same event**, which is the whole requirement.
5. **The general test for any watcher:** enumerate every event its filter admits, and check that each one is the
   event the fired message will claim. A filter admitting an event the message does not describe is a false report
   waiting for that event to occur — and a resume boundary occurs on every long line.

## Lesson

**The note circulated one failure and the circulation produced a second.** M1 did not have Orbit's bug, checked
anyway, and found a worse one — a watcher that would have reported a two-hour resume as a finished probe, on a
chain where resumes are routine. **An instrument immune to the defect you were told about is not thereby correct**,
and the cheapest audit of any watcher is to ask what else its filter lets through.
