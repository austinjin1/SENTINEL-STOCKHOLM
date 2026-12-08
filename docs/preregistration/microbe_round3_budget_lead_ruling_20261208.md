# M3 SENTINEL-Microbe, round 3: lead ruling on the §3.8 budget's scope (2026-12-08)

**The facts.** M3's sizing, in the DG-2 unit (six-thread job-hours; log E54), was made before any R3-A or comparator compute and before the ids freeze. It projects R3-A at about **10.9 + 20.8·c** job-hours, where c is the number of confirmatory added determinands. c is known only at the ids freeze.
- Nearly all of the 20.8·c is the Warren recipe: the authors' random-forest and XGB searches, 5,000 fits each, in two genus versions per confirmatory determinand.
- R3-A's own stages come to about 10.6.

Amendment §3.8 lists the classifier genus and the Warren recipe under R3-A's compute, "sized before they run", and kills R3-A at 35.

## Rulings

**MB-1. R3-A's automatic kill at 35 job-hours, or 2 GPU-h, covers R3-A's own stages only:**
- embeddings and clusters;
- nearest-neighbour reassignment;
- SeqBin and the -nn tables;
- DG-A, including the comparator refits inside it, since DG-A is R3-A's own development gate;
- R3-A's own fits and predictions.

**MB-2. The classifier genus and the Warren recipe (§4.3–§4.4) are H3's comparators.**
- They run **in full, as published** (OQ8): no reduced search.
- They are counted in the DG-2 unit on a **separate comparator line**, and they never trigger R3-A's kill.
- **Report threshold.** At the ids freeze, M3 records c and the comparator projection (about 0.3 + 20.8·c). If the comparator line passes twice that projection, M3 reports to the lead before continuing. Nothing else stops it.

**Why.**
- **Consistency.** This is the same principle as M6 ruling (c), 2026-12-08: automatic stops apply to candidate stages, and mandatory comparators report.
- **The kill rule's purpose.** A kill rule driven by a comparator's cost cannot do its job, which is to stop a runaway candidate. It would also remove H3's published-method comparator from the confirmatory determinands, which weakens H3.
- **The planning figure.** §3.8's ≈ 30 h did not size the authors' 5,000-fit searches.

The ruling is decided before any R3-A or comparator number, and it changes no statistical gate (G-A1, G-A2 and DG-A stand).

**MB-3. The budget ledger keeps two lines.**
- **R3-A:** refuses any new R3-A job at 35 job-hours, or 2 GPU-h.
- **H3 comparators:** reports at twice the recorded projection.

Each line has a test.
