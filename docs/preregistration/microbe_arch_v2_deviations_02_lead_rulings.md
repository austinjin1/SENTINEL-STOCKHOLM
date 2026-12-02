# SENTINEL-Microbe — lead stamp of deviations file 02 (track H3, design A)

Written by the campaign lead, 2026-11-14 02:43 EST (time from `date` in the same command). **Deviations file 02
(`microbe_arch_v2_deviations_02.md`, sha256 `dc25373c1f51424fc7f108203799819a4b76e3531fc5ed8f22a4c9efa78c02f8`,
314 lines) is STAMPED**, releasing the **EA** key only. The registry row carrying this file's sha256 with
`extra.written_by = "lead"` is what puts it in force, as its own Status section requires.


## 1. What is released, and the sentence that governs it

**The EA key, and nothing else.** Not H4, not D2, not GAS, not slot #6, not slot #8. The cap stays 8 and no
architecture arm is added or licensed.


**H3 is an evaluation-only transfer test. It adds no development rows and cannot move the development ceiling, and
it is never reported as satisfying the project owner's directive to enlarge or harden the dataset.** That sentence
is binding, it is written into §4.4 of the stamped file, and it travels with every H3 number. The workstream
raised this limitation against its own draft rather than letting it pass, which is why I am stamping the file
rather than returning it.


## 2. Why H4 is not run, verified rather than accepted

Ruling A2/OQ6 says H4 does not run if the label file carries no site key. I read the header evidence directly:
**19 columns**, one with an empty name and the rest chemistry determinands plus `Water_temp` —
`Alkalinity_combined, Alkalinity_grans, Alkalinity, Ammonia_N_unionised, Ammoniacal_N` and so on. The generator of
this ruling asserts that **no column name contains "site", "date", "sample", "id", "easting", "northing" or
"ncgr"**. There is no site key and no date key. **H4 cannot be run on this file, and the question is closed on the
data rather than on a judgement.**


This is the finding that makes H3 evaluation-only: the only design that would train on second-network rows is the
one the data cannot support.


## 3. The power section is the reason this file is stampable

It states the limit **first**, as a label-free table derived from counts, and then states plainly what H3
**cannot** show: that it cannot separate SENTINEL candidates from one another, because the leading ten NEON
configurations sit within 0.022 of mean R² and differences of that size fall far below every row of the MDE table.
A pre-registration that says in its own opening section what it is unable to detect is worth more than one that
says what it hopes to find.


**The pre-declared consequence is adopted as binding:** a determinand whose MDE(Δρ) exceeds **0.20** is
descriptive for every Δρ comparison and **leaves the Holm family before the label file is downloaded**; if fewer
than two remain confirmatory the added family is reported as descriptive in full and H3 makes **no comparative
claim**. That the ICC is bounded label-free from the models' own predictions, at the ids freeze, is what makes
this checkable rather than hoped — the judgement is made from counts and predictions, before a single label is on
disk.


**And the reporting rule stands: a Δρ interval such as [−0.10, +0.30] is reported as "not separable at this
power", never as a tie, a win or a loss.** Of everything in this file that is the sentence most likely to be
quietly softened later, and it is binding.


## 4. Rulings on the declared changes

**NicheInvert-S removed from the EA model list: approved.** Slot #6 failed its pre-declared gate by 0.09–0.25 on
every target; a secondary EA score of a failed arm supports no stamped claim and costs one Holm comparison per
determinand. **Fewer comparisons, more power for the rest** — this is tightening, not loosening. I am not
restoring it.

**TON from `water_chem.csv` rather than the unlicensed GitHub table: approved**, so that one label file serves one
look and no unlicensed table enters the record. **The Warren comparators and the ≤ 5 model list: approved** as
declared deviations under I-02, to be stated in every report.

**The within-group figure beside every pooled figure (§4.4) is adopted** — that is the campaign rule I set on
2026-11-14 after this workstream's own finding that a pooled score can be between-region contrast, and it applies
here as everywhere.


## 5. What I verified on disk before stamping

The draft at `dc25373c1f51424f…` containing verbatim the four sentences this ruling relies on; the header evidence
as above; **nothing in §5 started** — the raw stream directory empty, the processed parts directory holding only
the five parts of 2026-11-10, **no** `microbe_ea_ids.json`, **no** `FREEZE_microbe_ea.json`, and **no**
`water_chem.csv` anywhere under the tree; and `stamp.release_status("EA")` returning `released = False` with the
file under `declared_in` only. The M3E guard exists at `edf4f63d3c196b9d…` with its review brief at
`7bdad31e24465f24…`.


## 6. What this stamp does not authorise

**No acquisition yet.** The order of §5 binds: the M3E guard must pass an **independent review** before any label
is downloaded; then the label-free read stream under the 10.5 h bound and the 60 GB disk floor; then the ids
freeze; then the label download; then one look. **The guard review is a separate gate and I commission it
separately.**

No look is authorised by this stamp, no freeze is written by it, and the NEON freeze must precede the ids freeze
because the predictions that bound the ICC come from the frozen models. The NRSA/USGS site-and-date-key scoping I
commissioned stays deferred until after this stamp, and is a **feasibility question only** — the enlargement
directive remains unsatisfied and is not satisfied by H3.


## 7. A process lapse, recorded on both sides

The workstream reported a hash for this file, then edited it and reported the new hash only in its next message,
leaving me holding a stale hash for seven minutes. The edit was **correct** — it added the binding sentence of
§4.4 at my own instruction — but had I stamped the hash I was given, the registry row would have pointed at a file
that no longer existed. It is recorded against M3 with the durable rule adopted.


**I broke the same rule first**, changing `sentinel/core/gpu.py` during an open review on 2026-11-13 and telling
nobody, which is recorded against me as F-4. The rule is: before changing a file, check whether it is under an
open review or stamp; if you change it, say so **in the same message that makes the change**. It binds the lead
exactly as it binds a workstream, and that is why this paragraph names my instance first and the workstream's
second.

