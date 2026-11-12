# AEGIS-TroutRefuge (D7) — lead rulings on the ecoregion-transfer design

**Written by the lead:** Thu 12 Nov 2026 1:11 AM EST.

**Status.** Read-only (0444). These are the four decisions §11 of the design note asks of the lead, plus the
conditions on them. Where this file and the design note differ, **this file wins**; the note is frozen as written
and is not edited. No transfer number of any kind exists when this file is written (0 registry rows of any
`troutrefuge` transfer experiment), so every choice here is made blind to the result.

## 0. The file ruled on

`docs/preregistration/downstream_troutrefuge_ecoregion_transfer_design.md`, sha256 `c7404951532ad0e35eddd9904232dbb7d812f042db0937915914ade24677d35d`.

## 1. Decision 1 — the primary metric is the WITHIN-ecoregion AUROC, not the pooled AUROC

The note offers pooled AUROC as primary with a within-ecoregion guard, or within-ecoregion AUROC as primary, which
it calls "cleaner, no prior knowledge on it, lower power". **Ruling: within-ecoregion AUROC is the primary metric
of the transfer track.** Pooled AUROC is reported, with its interval, as a secondary with no decision weight.

Three reasons, and the first two come from the note itself.

- **The pooled metric does not answer the question the track asks.** §6 records that only 7 % of the 460,485
  pooled pairs are within an ecoregion, and warns in terms: "Without this guard, a 'transfer' win could be purely
  a better ordering of whole ecoregions." A model deployed in an ecoregion with no fish surveys is used to rank
  reaches **inside that ecoregion**; how it orders one ecoregion against another is not the use. I will not put a
  headline on a metric whose own author flags that it may measure something else.
- **The pooled metric has been selected on; the within-ecoregion metric has not.** §5 says pooled AUROC "is
  exactly the inner-CV selection criterion already pre-registered and implemented". Validation numbers on it have
  therefore been seen and acted on, while the within-ecoregion metric carries no prior knowledge. Between two
  metrics, the unselected one is the honest primary.
- **The power cost is accepted, and it is the right cost to pay.** 33,644 within-ecoregion pairs against 460,485
  pooled is a real loss of power, so this ruling makes a null result more likely. That is the correct outcome if
  the effect cannot be shown within ecoregions: the answer is then "not detected", not "detected on a metric
  dominated by between-region contrast". No floor, threshold or interval is relaxed to compensate.

Conditions that come with it:

- The within-ecoregion AUROC is the pair-weighted mean of the per-block AUROCs, as §6 defines it. Every table that
  reports it also reports the per-ecoregion pair counts and states that NAP, UMW and SAP hold 73 % of the
  within-ecoregion pairs, so no reader can mistake it for a nine-ecoregion average.
- The decision rule of §8 is applied with the within-ecoregion AUROC in the place of the pooled AUROC: paired Δ >
  0 with the interval excluding 0 against **each** of the six comparators, Holm over six, and the per-seed point
  estimate > 0 for each of the 3 LightGBM seeds. The resampling unit stays HUC4, B = 2,000, percentile interval,
  with the HUC2 sensitivity reported and carrying no weight.
- The pooled AUROC now takes the place the within-ecoregion metric had: it is reported with its interval and its
  direction, it is **not** a condition of the claim, and a pooled win with a within-ecoregion null is written up
  as what it is — better ordering across ecoregions, not demonstrated transfer.
- The events power rule is unchanged and still binds: at least 30 positives and at least 10 HUC4 with positives in
  the scored set. If the within-ecoregion pair set does not meet it, the track is descriptive and no claim is
  made.
- The claim stays conditional on the nine ecoregions, worded "each of these nine ecoregions held out in turn",
  never "any new region" (§7).

## 2. Decision 2 — Bonferroni over the two tracks

**Ruling: the engineer's recommended rule, adopted as written.** Each track is tested at 2.5 % (97.5 % intervals,
Holm within each track at 2.5 %); D7 counts toward H-G4 if **either** track meets its full rule at that level, and
the write-up names the track. The outcome table of §8 is adopted as it stands.

The engineer's reason is the decisive one and I adopt it in its own words: it "does not depend on which track is
called primary after the validation numbers were seen". D7 gets two chances at the same headline, and two chances
must cost something; choosing a primary track after the fact would be the one move that makes the 5 % figure
meaningless. The alternative — both tracks at 5 % with only the main track counting — is refused, because it would
make the transfer result a free shot that can never cost anything and can still be quoted.

## 3. Decision 3 — the configuration log stays at 36 of 40, with a condition

The note states: "The log stays at 36 of 40. If the lead prefers to count the four re-fitted learned families, it
is 40 of 40. Either way nothing is tuned in this track." **Ruling: 36 of 40 stands.** The four re-fits are frozen
configurations evaluated on a different training row set — the fit cell with one ecoregion held out — with no
hyperparameter, feature set or selection choice changed. That is what a cross-validation fold is, and the project
does not count a fold as a configuration. Four of them are also comparator re-fits, and counting a comparator
against a **candidate** budget would conflate two different things.

The condition is what makes this safe, and it is a hard one: **the four unused slots may not be used to add any
configuration to either D7 track once any transfer number exists**, validation or test. The configuration log
states, in writing, that the four re-fits were made and were not counted, and why, so a reader can check the
arithmetic rather than take it on trust. Nothing in this track is tuned.

## 4. Decision 4 — the validation transfer event is approved, under five conditions

**Ruling: go ahead.** The design is pre-specified, the primary metric is now fixed blind, and §9 already binds the
engineer to the right discipline: "Its result cannot change this design". Conditions:

- The design note is set **0444 before the event runs**, and this rulings file and the note each get a registry
  row, so the design that the event is run under is on disk and hashed first.
- The validation transfer event runs **once**. Its result cannot change the design, the metric, the comparator
  list, the decision rule or the configuration count. Any change after it is a dated, disclosed amendment that I
  approve in writing before anything is re-run, and the validation numbers already seen are disclosed in it as
  prior knowledge.
- Nothing of the **test** transfer event runs: no test-cycle row is read, scored or summarised, and both tracks'
  test predictions are written and sealed together under one FREEZE record, which I write.
- Every number of the validation event is registered as a validation number, under a `transfer` experiment name
  that cannot be mistaken for a test row, and no write-up calls any of it a claim.
- The engineer reports to me, in one message: the within-ecoregion and pooled Δ against each of the six
  comparators with their intervals, the per-seed signs, the per-ecoregion pair counts and positives, whether the
  events power rule is met, and the measured cost. I then decide whether D7 goes to a freeze.

## 5. How this file is read

- This file wins over the design note wherever they differ, and the note is not edited.
- Decision 1 changes the primary metric of a track that has no number yet; that is pre-specification, not a
  deviation, and it is recorded as a lead decision made blind.
- Nothing here lowers a bar. Decision 1 makes the claim harder to earn, Decision 2 halves the error rate each
  track may spend, and Decision 3 is bounded by a condition that forbids growing the search.
- The id of this file's registry row is recorded in the campaign decisions file.
