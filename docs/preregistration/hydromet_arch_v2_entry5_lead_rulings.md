# SENTINEL-Hydro — lead rulings and stamp of deviations entry 5 (the D2 ThermOx-T stop)

Written by the campaign lead, 2026-11-13 16:33 EST (time from `date` in the same command). Entry 5 was appended to
`docs/preregistration/hydromet_arch_v2_deviations.md` **byte for byte and unedited** from
`hydromet_arch_v2_entry5_draft.md` (sha256 `f4b061068b8d136f89249ad516fdaef107820cc695e68dafda9e0ec941a03393`,
9127 bytes, 110 lines). The deviations file moves
`d0d25c6b158749aee5a7e1c20bf1d49db9d12a4f16f4d37b31f1afbc869841f9` →
`186dd8f9910bc097a9177dc6daa8142b9226cd5fb89a190454577fc1da75d8ec`. The amendment is unchanged at
`a65e6eb578f5bebe001dada100cd8ea49f2383b80987cd3927014f759696e656` and stays read-only, so the arch-v2 gate is not
disturbed by this append.


## 1. The ruling: the stop is accepted as applied

**D2 ThermOx-T is stopped at three fits, and the stop stands.** The point selected by J (g3) had seed-0 J_sonde
**0.12439** against a bar of **0.1189**. The lead accepts the rule, the k = 1 bar and the outcome as recorded in
§2 and §4 of the entry.


**Why the stop is credible, and this is the part that matters:** the rule was not chosen after the numbers. The
bar was derived from D1's own measured grid-to-claim ratio — 0.11998 / 0.11717 = 1.024 — rather than picked, the
three candidate k values were written down **with their error rates** so the choice was visible as a choice (k = 1
stops an arm equal to D1 about 16 % of the time and lets an arm 2 % worse continue about 16 % of the time, chosen
for that symmetry), and a prior of about one in five was recorded before the fits. The outcome landed inside the
pre-recorded 0.120–0.130 band.


**The lead verified the one claim everything else rests on**: `sota_v2/d2/stop_rule.json` has mtime **2026-11-13
14:39:32.222825**, which is **before the first fit at 14:39:45** — thirteen seconds before it. A stop rule written
after the first number is not a stop rule. This was checked against the filesystem, not taken from the entry.


**No reading of the grid would have continued the arm.** The selected point is above the bar, and so is the grid's
*lowest* J_sonde (g1, 0.12029), which is also above D1's g1 (0.11717) and above the translated G2 mark (0.11587).
The stop therefore does not depend on the selection rule: it is not the case that a different defensible choice of
point would have kept D2 alive. The lead confirmed this by recomputing the minimum over all three points rather
than accepting the selected one.


Note, as the entry does, that **J selects a different point from the one with the best J_sonde** — g3 by J, g1 by
J_sonde — exactly as happened in D1. The selection rule is J, not the reported metric, and it was fixed before the
round. We do not get to switch to the metric that reads better.


## 2. The round's answer, accepted and stated plainly

**No arch-v2 arm adds skill over a stack of the references on the inner rows.** The references-only stack scores
0.11129 and with R-TD-W 0.10996, both below D3 at 0.11186; G2's no-grab form (0.11865) is below D1's claim form
(0.11998). Gate G-D1a failed at 0.0205 against 0.03, so every claim configuration is its no-grab variant. This is
a negative round for the novel architecture, and it is reported as one.


That is worth something rather than nothing: a physics-structured temperature stage was measured, at one seed and
three grid points, and found not to beat a stack of existing references on this task. The cost of learning it was
**0.8 GPU-hours against a 1.5–3 hour budget**, because the stop rule did its work. A round that ends early with a
clear negative is a better outcome than one that spends its budget confirming the same thing slowly.


## 3. The second question the entry puts to the lead

**No validation-cell scoring of this round is opened.** The entry does not request it and the lead does not open
it. With no arch-v2 arm ahead of a reference stack on the inner rows, a validation number would spend an
irreversible resource to measure something the inner rows have already answered. The rule that no validation
number is taken on a new arm before its stamp is untouched, and so is the separate question of whether a
validation go/no-go is ever scored for this round — it stays closed, not deferred to a later convenience.


## 4. What this stamp does not do

It releases nothing: the entry carries no `PIN CHANGE`, no `CODE PIN CHANGE` and no `D2 RELEASED` line, which the
lead verified by searching the draft — the only occurrences of those strings are prose stating their absence and
naming the route not taken. No seed, ablation, no-grab variant or refit of D2 is authorised; D3's membership is
unchanged with D2 absent; the DO stage and gate G-DO stay closed and keep their own entry if ever opened; D2's
learned depth and exchange scale are not reported, under entry-2 ruling E-4. The stamped code states are unchanged
from entry 4 and were re-read from the guard, not assumed.


## 5. What the lead verified independently

Over 88388 registry rows, by a generator that refuses to write if any check fails: the three D2 grid rows in
`M6V2/inner_v1` match the entry's table to five decimals on J, J_sonde and J_grab; the selection row
`1571ad368d84` and the stop-outcome row `1458e5a6dc86` exist, the latter carrying 0.12439 to within 1e-5; the
three record files match their quoted sha256 and `stop_rule.json` predates the first fit; the six arithmetic steps
of the bar's derivation were recomputed and all six agree; the amendment is unchanged and read-only; and the
stamped code states equal entry 4's.


One check initially appeared to fail and did not: a scan for validation or test numbers under `M6V2/` matched row
`afc1fbaebe0d`, whose split text contains the word *"validation"* **inside the phrase "no validation number"**. It
is a kill-rule timing measurement from a train-only smoke run. This is the same substring-filter error this
campaign has now logged several times, caught here by reading the row rather than trusting the count. §5's claim
stands.

