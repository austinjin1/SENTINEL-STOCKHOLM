# Round 3: no TabPFN anywhere (lead ruling, 2026-12-08)

**The user's decision**, 2026-12-08, in the conversation (verbatim): "wait no don't compare against tabpfn don't use it at all go".

This supersedes the same day's earlier choice to keep TabPFN v2 as a yardstick (M5 ruling T-5, row `cbb21cd224e0`). The cancellation of TabPFN-2.5 / 3.5 (T-1, row `3ab7fb64373e`) stands.

## The rule

TabPFN, in every version, is used nowhere in SENTINEL round 3:
- not in any model;
- not as a comparator or reference;
- not in any ensemble or control;
- not in any look.

No agent downloads or runs it.

## The integrity safeguard

Where registered development results show a TabPFN model as the strongest comparator for a target, dropping it would lower the bar after the fact. Such a target carries **no SOTA or first-in-class label this round**. Its results are reported with this sentence:

"TabPFN, the strongest comparator on development for this target, was not compared at test by the project's decision not to use TabPFN."

Every other target is unaffected.

## Per workstream

- **M5 Biota:**
  - the §6.3 TabPFN v2 references are cancelled before any candidate validation number;
  - so are the item-7 ensembles that contain TabPFN, the swap-partner role of F8, and the item `b2_tabpfn_zs`;
  - M5 checks its registered development rows under the safeguard above;
  - the comparator table records this ruling.
- **M3 Microbe:**
  - **NEON:** `log_doc` and `log_no3` (strongest simple baseline TabPFN) stay descriptive, as ruled under F16 option 2.
  - **England H3:** the TabPFN comparators are removed, and their pinned predictions are not used. Any England head whose frozen strongest simple baseline is a TabPFN model is descriptive.
- **M7 Lite:** S10 is removed from the TF25 look, which is descriptive in any case. The registered validation rows against TabPFN stay in the development record, and the look report carries the safeguard sentence.
- **M1, M2, M6:** no TabPFN in their plans.
- **M4:** paused; not applicable.
