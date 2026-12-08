# M3 SENTINEL-Microbe, England H3 look: lead rulings on review E8, E9 and E10 (2026-12-08)

**Source.** The independent review `docs/preregistration/reviews/microbe_ea_driver_review_20261208.md`.

**What had been seen.** No England label had been downloaded or read, and nothing in the England pipeline had run.

Each ruling below is fixed before the EA freeze and is declared in it.

## EA-1 (E8). England reads out of vocabulary are pooled, as the frozen featurisation does

**The texts.**
- Amendment §3.2 applies the anchor "with OOV windows dropped, as stamped for H3".
- M3E §3 says "unmatched = unassigned" for genus.
- The frozen NEON featurisation (`GenusCLR.counts`; `models.vm_features`) sends every read outside the kept vocabulary to the CLR table's "other" column.

**How they fit together.** "Dropped" is read as "an OOV window gets no column of its own". Its reads go where the frozen featurisation sends every read outside the vocabulary: "other" or "unassigned". This reading fits all three texts.

**Why not the alternative.** Removing OOV reads would feed the frozen models a featurisation they never saw in training.

**Required.**
- Correct the docstring at `models.py:11-12`.
- The look's report gives each England sample's OOV read share. This is descriptive, and its distribution is already computed for the gates.

## EA-2 (E9). The exact-window genus majority counts "unassigned" as a category

**The rule.** An England read takes the genus of its exact NEON window by majority over that window's NEON reads, with "unassigned" counted as a category. This is `niche._majority`'s reading. `design.py:46` changes to match it.

**Why.**
- For a window whose NEON reads are mostly unassigned, this keeps the larger part of NEON's own read mass where NEON put it.
- Dropping the unassigned reads before the vote would move all of that window's England reads into a genus that only a minority of its NEON reads carried.

## EA-3 (E10). The England 150-bp view: declare it and measure it

The England stream stores only 230-bp windows. Its 150-bp view truncates the windows that survive filtering, so a read in a 230-bp singleton window is lost from that view.

**Required, before the EA freeze:**
- Declare this against M3E §2.3 ("two views stored").
- Report, label-free, each sample's fraction of reads lost this way.

**If the median sample loses more than 5 %,** bring it to the lead before the freeze is written. Re-streaming the 150-bp view is then the default.
