# Round 3: no TabPFN; claims are judged against the domain's state of the art (lead ruling, revision 1, 2026-12-08)

**The user's decision**, 2026-12-08 (verbatim): "we dont even want to comapre with TabPFn we should be makign novel models adn comarpign to current SOTAs, which is not TabPFN as that model is not utilzeid forh tis".

**What is revised.** `LEAD_RULING_NO_TABPFN_20261208.md` (row `e84863dd805e`). Its rule stands: no TabPFN anywhere, in any role. Its **integrity safeguard is withdrawn.**

## The principle

A SOTA or first-in-class label in this project is judged against:
- the current state-of-the-art methods published for the task;
- the other stamped comparators that are not TabPFN.

TabPFN is a general-purpose tabular model. It is not used for these tasks, so it is not part of the state of the art that a label is measured against.

## Rulings

**N-1. No target loses label eligibility because of TabPFN.**

**N-2. Where a frozen "strongest simple baseline" is a TabPFN model, it is replaced** by the strongest non-TabPFN simple baseline.
- It is chosen by the same stamped rule, from the same registered development rows, before any test label is read.
- Each workstream records the replacement, with the rows it used, in a deviations entry stamped before its FREEZE.

**N-3. Every label text says:** "Comparisons are against the published methods for this task and the stamped baselines; TabPFN, a general-purpose tabular model not used for this task, was excluded by project decision."

The registered development rows, including any where TabPFN was strong, stay in the record.

**N-4. Consequences:**
- **M3 Microbe, England H3:** `log_no3` (TON, the registered head) and `log_doc` are label-eligible again, against their strongest non-TabPFN baselines.
- **M3 Microbe, NEON:** `log_doc` and `log_no3` were made descriptive (deviations 02) only because their TabPFN baselines had no pre-fit path. If their strongest non-TabPFN baselines have a pre-fit path, they are pre-fitted before the NEON FREEZE, and the two targets become label-eligible.
- **M5 Biota:** the F-Z cells of pH, conductivity, nitrate-N and orthophosphate-P are label-eligible again.
- **M7 Lite:** the Secchi sentence becomes the N-3 text. The look is descriptive in any case.
- **M1, M2, M6:** unaffected.
