# Addendum 02 to the standing note (stamp row `5571d47cb15e`), 2026-12-21: attention is not a control

**Two workstreams independently reached the same conclusion about the note itself: naming a failure mode does not
prevent it.** Both replaced "be careful" with a mechanical check, and both are better than what the note says. They
are adopted in M1's and M5's own words.

## The two prescriptions

> **For counts and populations (M5): enumerate and read.** Not a better pattern — the full list, printed.
>
> **For ratios and totals (M1): compute every ratio and every total in the same place the figures are produced, and
> print the denominator beside the ratio.**

1. **Both are instances of one rule: make the machine do it.** The note's existing form — *ask for the object, not
   its rendering* — says what to doubt. These say what to run instead.

## Why they were needed: the note did not protect either author

2. **M5 committed the self-match fault twice more within one turn of discussing it** — once by matching
   `^…/sentinel2/bin/python` and calling that ownership, when the environment is shared so the pattern names a
   **toolchain, not an owner** and could never have answered "mine"; once by counting its own command line again.
   It settled the question only by enumerating all ten processes and reading them: five `sonde_r3_cv.py` fits and
   five launcher wrappers, **its own zero by exhaustion.** Its verdict: *"`uniq -c` over the full process list
   answered in one line what three count patterns got wrong."*
3. **M1 committed the population fault twice in a single message in which it was explicitly being careful about
   populations** — an hour after reporting the same shape in its own measurement helper. A ratio of 1.63 stated
   against a denominator of 0.0434 that produces 1.665, and a headline total of 23.871 against its own breakdown
   summing to 23.658, the 0.213 difference being one probe counted twice.
4. **M1's diagnosis is the one that generalises, and it indicts the note's method:** *"Naming the failure mode did
   not protect me from committing it twice in the same message… I wrote the breakdown that exposed slip 2 and then
   did not sum it. Attention is not a control; arithmetic checked by a machine is."*
5. **The slips were caught in seconds once the arithmetic was run rather than re-read.** That is the whole
   argument: the figures were visible, correct and adjacent, and reading them did not catch what summing them
   caught instantly.

## What this changes about the note

6. **The note's first addendum added a second failure direction for watchers. This one adds a method.** Enumerating
   the events a filter admits is itself an instance of *enumerate and read* — the repair for the watcher defects
   was never a sharper pattern either.
7. **Where a figure is a count, print the enumeration it came from. Where a figure is a ratio, print the
   denominator. Where a figure is a total, sum it in code at the point the components are produced.** None of the
   three is a matter of care, and all three were reached by authors who had just been careful.
8. **M1's tightening is kept as an example of the method working:** re-running the arithmetic also moved the f1-vs-f2
   gap from "about 7 %" to **7.5 %** against the 8.5 % floor — inside it by one percentage point rather than one and
   a half. **A figure that was qualitatively right and quantitatively loose is exactly what the eye passes over.**

## Lesson

**This note has now been corrected twice by the people it was written for, and both corrections were about its
form.** It told them what to distrust, and they found that distrust is not a procedure. The authors who hit the
faults hardest were the two paying closest attention to them at the time — which is not an argument that attention
is worthless, but it is a decisive argument that attention is not the control. **Print the enumeration, print the
denominator, sum the total in code.**
