# M5 SENTINEL-Biota, round 3: comparators limited to published methods (user decision, 2026-12-09)

**Decision.** The project owner directed, before any French candidate number exists: "don't do that comparison then, focus on our models and pushing them to SOTA, just compare with published models."

**The ruling.**
1. **Confirmatory comparators:** published methods only, run with their authors' code or published recipe. Examples are MEMLM (the authors' code, including the B7/B7a diatom variants), WA-PLS2 and kNN-MAT, and bio.infer.
   - M5 lists every comparator it classes as published, with its citation. The lead confirms the list before any candidate table.
2. **Dropped:** every non-published reference model is dropped with no further fitting. That covers the tuned and untuned GBM and RF references, the B1 members, bens_top3, the region-offset model, the pool mean, the climatology and the nearest station.
   - Rows already stored may be reported descriptively, with no claim role.
3. **G5 and the candidate tables** require only the published set.
4. **Labels change in consequence.** RESEARCH_PLAN §15.1(i) also required "the strongest simple baseline", and that condition no longer holds for M5.
   - The label is stated as "best among the published methods for this task".
   - The comparator set is named in full, with the sentence: "Non-published baselines were not compared, by project decision."
   - The rev1 N-3 TabPFN sentence still applies.
5. **Compute:** the freed compute goes to M5's own models.
6. **Implementation:** a new entry, reviewed and stamped before any candidate number. Addendum 19a is withdrawn, since it only scheduled the dropped tuned references.
