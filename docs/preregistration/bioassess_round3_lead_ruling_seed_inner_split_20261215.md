# M5 SENTINEL-Biota, round 3: lead ruling on what a replicate seed drives (2026-12-15)

**The question** (raised by the independent reviewer of addendum_22, before any replicate fit has run). The French development runner stages `MA.inner_split(..., seed=0)` for every replicate, so seeds 1 and 2 would reuse the seed-0 inner partition. The UK runner, `bioassess_f_ukdev.py` (`d3496fab…`, pinned in rows `b029f2f5a9e2` and `6e0509b168af`), passes `seed=a.seed` to the same function. The lead verified both readings in the source.

The stamped §7 text defines the seed mean and the per-seed pairing. It does not say which stochastic parts of a fit a replicate reseeds. The M5-X analogy fixes an **outer** fold file, which corresponds to M5-F's stamped split, not to a partition drawn inside training.

## Ruling

1. **A replicate seed drives the inner split: `seed=seed`,** matching the installed, stamped `bioassess_f_ukdev.py`. The French runner is brought into line with its UK sibling; the UK runner is not changed.
2. **Why.** Holding the inner partition fixed removes a real source of run-to-run variance, so the three seeds would agree more closely than the procedure warrants. That narrows the per-seed deltas and flatters the seed mean, on exactly the robustness conditions a positive label depends on. The conservative reading reseeds it.
3. **The stamped split is untouched.** Only the inner partition drawn inside training is reseeded. The outer split and its sha stay as stamped.
4. **This is recorded as a dated line in addendum_22,** citing this ruling's row, before any seed-1 or seed-2 fit.
5. **The reviewer's other two conditions are required before registration,** because registration pins the tests:
   - the `stage_ma` replicate path is tested, so that mutations S6 (a hardcoded seed-0 checkpoint tree) and S10 (dropping the seed from the ma fit) fail the suite;
   - the real-file test is restated as an invariant, namely that no replicate path collides with a seed-0 path and that the seed-0 set matches a recorded fingerprint, with the same skipif on both real-file tests. The present test asserts the pre-state and would go red as soon as the entry's own work runs, and its digest is only length-checked.
