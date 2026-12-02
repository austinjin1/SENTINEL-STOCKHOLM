# Addendum 01 to the comparator stop rule — corrected member arithmetic

**Written by M2:** Sat 14 Nov 2026. The stop rule itself
(`orbit_comparator_stop_rule_20261113.md`, sha256 `416d0b42b48089541d43f0a281d292beabd2c94e2c70bfbb3bf2efecbddf94a7`,
mtime 2026-11-13 16:42:39, mode 0444) is **not edited**: it stands as written, and its timestamp is the evidence
that it preceded the numbers it governs. This addendum corrects one arithmetic figure in it.

## 1. The correction

The stop rule declared completion as **1,627 member files**. The correct figure is **1,528**, and all 1,528 exist.

| Stage | Rule said | Owed | On disk |
|---|---|---|---|
| `knn` | 28 | 28 | 28 |
| `desc` (§6.4 block) | 17 | 17 | 17 |
| `season` | 160 | 160 | 160 |
| `gbm_single` | 768 | **672** | 672 |
| `stack` | 30 | **27** | 27 |
| `gbm_stacked` | 480 | 480 | 480 |
| `mdn` | 144 | 144 | 144 |
| **total** | 1,627 | **1,528** | **1,528** |

## 2. The cause, which is mine

I computed the owed members from the amendment's six new targets, **assuming ten arm heads**, instead of
evaluating `arm.heads()` on the real dev_v5m cache. A live check of the head list timed out at 110 s while I was
writing the rule and I let the assumption stand rather than re-running it.

`arm.heads()` is a function of the data: §3.4 item 8 drops any new-target head whose fit cell holds fewer than
`MIN_HEAD_FIT = 200` values — a pre-registered rule applied mechanically, not a judgement made after seeing a
result. On dev_v5m the head list is therefore **nine**: `chla`, `tss`, `turbidity`, `secchi`, `tp` (9,536 fit
values), `tn` (4,238), `doc` (1,512), `turbidity_fnu` (571), `ssc` (466). **`acdom440` is dropped at 29 fit
values.** Nine heads give `gbm_single` 4 × 48 + 5 × 96 = 672 and `stack` 3 × 9 = 27; the claim-target stages
(`knn`, `season`, `gbm_stacked`, `mdn`, `desc`) are unaffected because all seven claim targets remain heads.

## 3. The direction of the error, stated so no reader has to assume the worst

**The error was conservative.** The rule demanded **more** members than were owed: 1,627 against 1,528. An
over-count can only make the campaign look *incomplete* — it cannot declare completion early and it cannot let a
missing member through. Had the error gone the other way, the chain could have been called complete with members
absent, and that would be an integrity problem rather than a bookkeeping one. It did not.

## 4. `acdom440`: a declared skip, not an absence

`acdom440` has 29 fit values against the pre-registered 200-value threshold, so it is not an arm head and no
single-target GBM or stacking member exists for it. It is a §6.4 **descriptive** target, not a claim target, so no
claim target loses a family and no endpoint is affected. Under §3 of the stop rule — and the same rule the lead
wrote in R-06 and for the D7 empty evaluation frame — it is recorded as a **declared skip with its count**, in the
registry and in every write-up that lists the new targets, never as a silent absence.

## 5. What is unchanged

Completion remains a file count, not a judgement; the gap rule of §3, the stop conditions of §4 and the conditions
of §5 stand as written. No comparator validation number existed when the stop rule was written, and none exists
now: `select` and `finalize` remain refused while the arm files name no fit scheme (R-19).
