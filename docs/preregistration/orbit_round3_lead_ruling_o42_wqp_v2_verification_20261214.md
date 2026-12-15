# M2 SENTINEL-Orbit, round 3: lead ruling O42 on the wqp_v2 verification (O41 Q8) (2026-12-14)

**Source.** `reviews/wqp_v2_verification_20261214.md` (`34db17f8…`), verdict PASS WITH FIXES.
- W-1 to W-6 are fixed. The current code reproduces every dev_v6a WQP-path label exactly: there is no defect relative to O10.
- V-1 and V-2 are effects of the rule itself, not of the code.
- No Test-L number exists, and no M2S result is used.

## Rulings

1. **V-1 and V-2: option (a), ACCEPT and DISCLOSE, for dev_v6a and for Test-L alike.** The stamped label rule stays as written: §6.2 / E9 through `load_wqp_v2` under O10, and dev_v6a's consumer.
   - **No rebuild.** Rebuilding dev_v6a would change the training labels of Atlas and of every comparator, so all of them would need refitting.
   - **Symmetric effect.** The effect is small (0.3–1.0% of selection labels touched) and the same for every model, because all are scored on the same labels.
   - **Same rule for training and test.** Test-L uses the same rule as training, so labels are built the same way on both sides.
   - **Disclosed counts:** dev_v6a's counts as the review gives them.
     - V-1: 102 chl-a values changed and 3 turbidity labels added.
     - V-2: 321 chl-a, 458 Secchi, 543 TSS and 1,180 turbidity measurements lost.
2. **The Test-L descriptive sensitivity, declared now.**
   - **Count inside the claim:** the look counts, per target, the locked rows whose label is touched by V-1 (a same-target sample dropped as a cross-station duplicate) or by V-2 (an identical sample kept at a partner station that carries no row).
   - **Re-score:** it reports the primary and natural estimates with those rows excluded.
   - **Descriptive only.** It does not change the label rule in O41 Q6.
3. **The K2 re-examination.**
   - **Count:** M2 counts, keys only, the touched rows inside K2's cell (val-role × Landsat AquaCorr × ≤ 2023), per target.
   - **Re-run:** M2 recomputes K2's per-unit point estimates with those rows excluded, from the stored validation predictions, with no refit. This is validation data, already read for K2.
   - **Outcome:** if every unit still beats every comparator, K2 stands. If not, M2 stops and the lead rules.
   - **Disclosure:** the counts and the re-run are disclosed.
4. **V-3:** the Test-L row and label code must exclude null-date WQP rows before any merge. A guard and a test cover it.
5. **V-4:** tests are added for the 4 untested lines, in test files only.
6. **wqp_v2's docstring claim** that "a station's daily median can never change" is false per target. It is corrected in the record by this ruling. The docstring itself is edited only after the round-3 looks, because the file sits inside pinned closures.
