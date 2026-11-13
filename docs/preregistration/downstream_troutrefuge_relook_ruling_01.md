# AEGIS-TroutRefuge (D7) — lead ruling: the look spent on 2026-11-13, and the one re-authorisation

Written by the campaign lead, 2026-11-13 14:04 EST (time from `date` in the same command). The D7 test look
authorised by `docs/preregistration/FREEZE_downstream_troutrefuge.json` (sha256
`b5fac9e07f36675579fda3382bb372508ee21e2e20ac5256a81b9b23a24f896f`, registry row `6054bb550d40`) was **claimed and
then aborted**. It is spent. This ruling records what was and was not produced, authorises **one** re-look under a
narrow condition, and states the general rule so that this cannot become a precedent for re-running a look whose
answer was disliked.


## 1. What happened

Claim row `e522eacac72d` at 2026-11-13T05:38:33+00:00; abort row `fb05a7371d68` at 2026-11-13T05:50:21+00:00. The
run failed in `troutrefuge_test.numeric_predictions`, where a quantile LightGBM was handed an **empty evaluation
frame** and refused it: `ValueError: Input data must be 2 dimensional and non empty.` The evaluation mask for that
track is role `test` **and** month July–August **and** `temp_field_degc` present, and on the test cycle that mask
selected no rows. On validation it selects 884, which is why five dry runs through the identical path never
touched it.


The track that failed is the **numeric track**: secondary, descriptive, and by the frozen record never in
`claim_met` or H-G4. It is neither of the two occupancy tracks. The failure occurred after the test rows were read
and **before the seal**, so no occupancy prediction was written, no metric was computed and no comparator was
evaluated.


## 2. What the lead verified independently, because the whole ruling turns on it

Not taken from the workstream's report. Checked against the live registry and the look folder by the generator of
this file, which refuses to write if any of it fails, over 87556 registry rows:


(a) The D7 test-look rows are **exactly two**: the claim `e522eacac72d` and the abort `fb05a7371d68`. No metric
row, no sealed row, no scoring row, no row of any other metric under the `troutrefuge/` experiments.

(b) The look folder holds **exactly** `TEST_LOOK.json` and `ABORTED.json` — no `PREDICTIONS_SAVED.json`, no
`predictions.parquet`, no `SHA256SUMS`, no `results.json`, no `SCORED.json`.

(c) `ABORTED.json` (sha256 `06e44a6f65c1b43cc406b295e8c2103e82a14b50b42d32a2c25eb2f4ade4fd0c`) carries three keys
only — a reason, a pid and a timestamp — and the reason is a shape error. The generator asserts that **no decimal
number appears anywhere in it**, so it cannot be carrying a metric.


**Conclusion of fact: the spent look produced no information whatever about the outcome of either occupancy
track.** Nobody has seen a result, because no result was computed.


## 3. The ruling, and the general rule it rests on

**One re-look of D7 is authorised**, under a new candidate and a new lead freeze.


The general rule, which is what keeps this from being a licence: **a spent look may be re-authorised only when it
is demonstrated — not asserted — that no outcome information was produced.** The test is checkable and narrow: no
sealed artefact, no metric row, no scoring row, and nothing in the abort record beyond a mechanical error. *"We
did not like the answer"* can never satisfy it, because where there is an answer the condition fails at the first
clause.


**Why this is not a lowered bar.** The single-look rule exists to stop anyone looking until the result pleases
them. Its protection is intact exactly when no outcome has been seen, and here none was computed. To refuse a re-
look would forfeit the reported result of **both primary tracks** for a reason wholly unrelated to what those
tracks show — a real scientific loss bought with no gain in integrity.


**And it is distinguishable from the calls this campaign has held firm on.** The 0.032-point selection margin, the
event-track cost, the branch that would not separate: in each of those a *result existed* and the temptation was
to set it aside. Here there is no result to set aside. That is the whole difference, and it is why the condition
is phrased as a fact to be demonstrated rather than a judgement to be made.


## 4. Conditions, all binding

(a) **The fix is containment, not just a guard.** An empty evaluation set in the numeric track becomes a
**declared skip** recorded in the output, not an exception. And the design rule, which is the real lesson: **no
secondary, descriptive track may ever abort a primary track.** Each track's failure is contained to that track,
and the look proceeds and reports the others. A secondary metric that carries no claim must not be able to destroy
a look that both claim-bearing tracks were ready for.

(b) **The count is authorised; the values are not.** The workstream may read the **count** of rows the numeric
track's test-cycle mask selects — counts of protected rows have always been permitted, values never — and that
count is **declared in the new freeze before the second look**, so that an empty set is a stated fact rather than
a discovery.

(c) **Independent review of the fix**, scoped to the containment change and the skip path, before the new
candidate is generated.

(d) **A new candidate and a new lead freeze.** The freeze records the spent look by row id, the verified absence
of outcome information, and that the reported result comes from the second look.

(e) **A sentence that travels with every D7 number**, in the row and in every write-up: *the first authorised look
of D7 aborted before the seal on a defect in a secondary descriptive track, produced no result of any kind, and
the reported result comes from the second look.* Readers are entitled to know a look was spent; burying it would
be the dishonest version of this ruling.

(f) **This is the only re-authorisation available to D7 in this round.** A second abort ends the track here,
whatever its cause.


## 5. The class of defect, now the fourth instance in two days

The numeric track's test-cycle evaluation set was never checked for emptiness, in a path whose only exercise was a
case that could not fail: on validation the mask selects 884 rows. That is the same family as the three recorded
on 2026-11-12 — an ordering test defined twice under one name so its assertions never ran, a parse whose error
path printed a protected value with no test guarding it, and a distance helper that worked only when its origin
held exactly one point. **A code path exercised only where it cannot fail is not tested.** The lead will go on
asking that question of other guards, and it is now asked of every path that behaves differently on the test cycle
than on validation.


## 6. What this ruling does not do

It does not reopen `docs/preregistration/FREEZE_downstream_troutrefuge.json`, which stands as the record of the
first authorisation, and it does not delete or edit the claim or abort rows, which stand in the append-only
registry as a spent look. It authorises no second look of any other track or application, and it changes no
threshold, metric, comparator or claim rule. The expected label recorded before the first look — negative or
competitive on both tracks — is unchanged and is not revisited: nothing was learned that could revise it.

