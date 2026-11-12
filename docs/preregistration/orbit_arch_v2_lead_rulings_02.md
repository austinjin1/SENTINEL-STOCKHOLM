# SENTINEL-Orbit (M2) — lead rulings 02: the nine readings, and the loader review

**Written by the lead:** Thu 12 Nov 2026 3:15 AM EST.

**Status.** Read-only (0444). This file answers the nine readings M2 put to the lead in its step-5 report and
rules the three findings of the independent loader-leakage review that need a lead decision. It is not a stamp and
releases no arm. It changes no gate, threshold, hypothesis, comparator list or family of the stamped amendment or
the stamped lead rulings; where a stamped text can be read in more than one way it takes the stricter reading.
Where this file and a lead message differ, this file wins.

## 0. Files read, with their sha256 at writing

| File | sha256 |
|---|---|
| `docs/preregistration/orbit_arch_v2_amendment.md` | `5001373da42652926c6ea4a84028ac46628aa0e6d8b6e99380244417aeb8df8a` |
| `docs/preregistration/orbit_arch_v2_lead_rulings.md` | `0a554541e465cc5dd5e778049a8a2d74d7bff1fa8bc14d0e90d88f6457b81761` |
| `docs/preregistration/orbit_arch_v2_lead_clarification_01.md` | `34f85b83fe8580d91996d207b33d5b55da462bbb5282cc0cd2534449b79761a3` |
| `docs/preregistration/orbit_protocol.md` (frozen reference) | `70225c353a4db429750571f713cb6caefd5fe6a386cf44b12992deb72346c556` |
| `scripts/train/orbitv2_comparators.py` (at writing) | `450d722d27bd1728761f2d2677606dd7683f2c4672a3e8bd82edf9b0057fac62` |
| `scratchpad/review_m2v2_loader/review.json` | `862863ef4668d1d2a22558f8e659662950ad4106ba6982b13daf1781ad7942fd` |

## 1. The nine readings

M2 reported nine readings of the stamped texts and asked the lead to object where it disagreed. Each is ruled
below. "No objection" means the reading is the lead's reading too and M2 may act on it; where the lead attaches a
condition, the condition is part of the ruling.

### (a) Select and finalize gated on the R-19 fit scheme; member fitting allowed before it

**No objection, as already settled by clarification 01 §K-2.** R-19 binds a *network*: "No A0 or A1 network
(synthetic or train-only smoke tests excepted) starts before the v1 dev_v5 selection … is registered". It does not
bind a comparator member. K-2 already fixed what M2 describes: the comparator script takes the fit scheme as an
argument and writes it into every run record and registry row; the value passed is the scheme of the latest
registered v1 selection at the time the first comparator job starts, named with that selection's row id; and the
finalize step refuses to seal, select or report any comparator family whose scheme differs from the arms' value
fixed under R-19. If the values differ, every comparator family is refitted in full under the arms' value before
the first validation number of any arm.

### (b) The v1 selection row

Answered on 2026-11-12 and restated here for the record. The registry holds **no** v1 selection row, so no member
fit may start until one exists. M2 registers exactly one, after `final_selection_dev_v5.json` is final — that is
after chain7, and after chain8 if chain8 changes the choice — under workstream **`M2-orbit`** exactly, experiment
`orbit_arch_v2/v1_selection`, carrying the §6 rule text, the candidate sha256 and `fit_scheme = "base"`, written
once and never superseded by an edit. A dry-run row is not a selection row. M2 sends the lead that row id before
the first member fit.

### (c) Families other than the single-target GBM fitted only for claim targets

**No objection**, with one condition. The seven claim targets are the four base targets plus TP, TN and DOC, and a
comparator exists in order to be beaten on a claim target, so fitting the other families only there wastes nothing
and hides nothing. The condition: **no claim target may end without every family that the stamped text requires
for it.** R-14a is the test — "**R-14a [REF-ORDER].** The comparator families of §3.5 and §2.5 are fitted on
dev_v5m and their validation rows registered before, or in the same batch as, the first validation number of the
arm they face." — so before the first validation number of any arm M2 lists, per claim target, which families were
fitted and which §3.5 or §2.5 row each one answers, and the lead checks that list against the stamped set. A
family absent for a claim target is a gap to report, never a saving.

### (d) MDN_B missing inputs filled with the fit-row column median

**No objection**, with two conditions, because this is an implementation choice that no stamped text fixes. The
median is computed on the **fit cell only** — never on a validation, test or reserved row — and it is registered
with the comparator's run record so that the imputation is reproducible from the record alone. And the same rule
is applied identically to every member of the family and to every arm that faces it; a comparator must not be
handicapped by an imputation the arm does not suffer.

### (e) Stacking: the inner-best member refitted on the whole fit cell, out-of-fold stacking features

**No objection; it is what R-11 says.** The stamped text is "**R-11 [CMP-2].** The trophic-chain OLS is fitted on
out-of-fold predictions (the 5 role-block-grouped folds of §3.5)", and five role-block-grouped folds is exactly
M2's reading. Refitting the selected member on the whole fit cell is consistent with R-14, under which the
selected GBM member is a 9-seed bag. Condition: the stacking features of the fit cell are out-of-fold **without
exception** — a stack whose inputs saw their own training rows is not a stack — and the fold assignment is the one
§3.5 fixes, not a fresh one.

### (f) Base targets scored on dev_v5 rows; new targets on every quantified dev_v5m row

**No objection**, and the asymmetry is right rather than merely permitted. Fitting on dev_v5m while scoring the
base targets on dev_v5 rows gives the comparators every training row available and keeps the base-target
comparison on the rows v1 was measured on, so an arch-v2 number is comparable with a v1 number. New targets have
no v1 rows to be comparable with, so they are scored on every dev_v5m row with a quantified value.

The Track N selection cell is the stamped count rule, quoted here so nobody has to re-derive it: "**Selection cell
for the comparators of a new target:** `valxval_lake` if it holds ≥ 200 quantified rows in ≥ 20 role blocks of
that target; otherwise `valxany_lake`. (Validation rows are not protected; this is a count rule.)" M2's "200-row /
20-block rule" is that rule. Condition: the counts that decide the cell are computed and registered **before** any
score on either cell, so the cell cannot be chosen after a number is seen.

### (g) The small-lake flag and the NTU class

**No objection; both are verified against the texts and the code.** The small-lake flag is the stamped definition
— "In-lake rows with HydroLAKES `Lake_area` < 1 km² (the protocol §11.4 definition)" — and the frozen protocol
§11.4 carries the same threshold, `Lake_area` < 1 km². The NTU class comes from `turbidity_unit_class`, and the
lead has confirmed in the code that the script does refuse rather than guess when the column is absent:
`scripts/train/orbitv2_comparators.py` ends `ntu_class()` with `raise SystemExit("no turbidity unit class for the
rows: the NTU-class endpoint cannot be formed (R-18)")`. That refusal stays; it is not softened to a default, a
warning or an inferred class.

### (h) A claim target with no quantified row in its selection cell is recorded as skipped

**No objection**, with the condition that makes it safe. A target is recorded as skipped **only** on a count
decided before any score of that target, the count and the cell are registered, and every write-up lists the
skipped targets beside the scored ones with their row counts. "Skipped" is a statement about data availability and
must never become a way for a target that scored badly to leave the table. If a target is skipped after any score
of it exists, that is a deviation and it comes to the lead.

### (i) The member is the unit of resumption

**No objection; it is clarification 01 §K-3 as written** ("Each job is resumable per member"). A member
interrupted by a time limit resumes with the same seed and configuration, and a resumed member's record names both
parts.

## 2. The loader review

The independent leakage review of `sentinel/models/orbit_v2/targets.py`, `context.py`, `devm.py` and
`scripts/data/orbitv2_build_dev_v5m.py` returned **`pass_with_lead_rulings`** with no blocking finding. It found
no path by which a protected label value, prediction or chip can reach a fit, a selection, a normaliser, a context
or a dev_v5m artefact at the reviewed hashes, and it confirmed that **no dev_v5 row is voided**: the 1,762
`orbit_val_dev_v5` rows and the two power tables were written through the v1 pipeline loader, and none of the six
reviewed files is on that path. The six files hashed identically at the start and the end of the review. Three
findings need a lead decision.

### L-01 — the value-reading build needs a code gate, and "once" means once in total

The finding: nothing in the builder ties `--mode build` to the R-21 review. A smoke build (`--limit`,
`--no-added`, `--sets`, or `--base-version dev_v4` with any `--out`) and a full build to a non-default `--out`
both read the real new-target values of train- **and val-role** sites before any review pass is recorded, and the
"(once)" is enforced only for the default cache folder. The stamped texts release keys-only builds and train-only
or synthetic smoke tests before the review, and then the value-reading build once. A value-reading smoke build of
real val-role values is in neither list.

- **Ruling.** The builder **refuses any value-reading build, in any mode and to any `--out`**, unless a
  lead-written registry row exists that carries the sha256 of the six reviewed files and those hashes match on
  disk at the moment of the run. Keys-only builds and synthetic or train-only smoke tests stay released.
- **"Once" is once in total, not once per folder.** The count is kept against the build, not the output directory,
  so a second value-reading build to a different `--out` is refused exactly as a second build to the default
  folder would be.
- A `--limit`, `--no-added`, `--sets` or `--base-version` run that reads a real value is a value-reading build for
  this rule whatever it is called. If M2 wants a cheap dry pass, it is keys-only or it is synthetic.
- Each refusal gets a test. The lead writes the gate row when M2 sends the six hashes and says the gate and its
  tests are in place.

### L-03 — the context-store pin is a dev_v5m artefact, and must not carry protected chip ids

The finding: the context-store pin lists every chip id and shard of both stores, including the chip ids of
protected rows. It holds no coordinate, date or value, but it sits outside the audited cache folder, it is written
before the build completes and it survives a failed build. R-21 says no protected row or chip id is in any dev_v5m
artefact.

**Ruling: it is a dev_v5m artefact, and R-21 is applied to it literally.** The lead considered reading R-21 as
covering only label values and row-level content, on the ground that an id-only integrity index leaks nothing a
reader could use. That reading is refused, because R-21 names chip ids explicitly and the project does not narrow
a stamped prohibition to make an implementation convenient. So:

- The pin **does not contain the chip id of any protected row.** It may hold the non-protected ids in full, and
  for the protected part a count and a sha256 of the withheld id list, which preserves the pin's integrity purpose
  — fixing what the store contained — without holding the ids themselves.
- The pin is covered by the artefact audit wherever it lives; if that means moving it inside the audited folder,
  move it.
- It is written **only when the build completes**, and a failed build removes it.
- It is never an input to a fit, a selection, a normaliser or a published table.

### L-04 — the real-cache audit must bite, not log

M2 has already strengthened the real-cache test (it now re-derives the protected row and chip key sets with the
builder's own functions, refuses a set under 100 entries and calls `audit_artefacts` on the written cache; suite
37 passed, 1 skipped until the cache exists). That fix is **accepted**. The reviewer's remaining sub-points are
ruled as follows, and all of them are changes inside `devm.py`, which M2 may now make because the review has
returned:

- **The audit's result raises; it does not only log.** A failed audit stops the build. Its outcome, with the set
  sizes it compared, is also written into `info.json`, so a later reader can see that it ran and what it checked.
- **An empty key set is a failure, not a pass.** `audit_artefacts` refuses to pass on an empty or implausibly
  small set, and `--no-added` must not leave the WQP protected keys out of the set — either it includes them or it
  is not a value-reading build.
- **The comparison covers more than row ids.** Site-dates, `row_src_id` and `item_id` as well as row ids and
  `store:chip`; categorical columns are not skipped; and JSON is parsed rather than tokenised with a regular
  expression.
- M2 sends the lead the new sha256 of every file it changes, and the lead records them with the L-01 gate row.

## 3. What this file does not do

- It releases no arm and no build. The dev_v5m value-reading build waits for the L-01 gate row; A0 and A1 wait for
  R-19; member fitting waits for the v1 selection row of (b).
- It changes no threshold, gate, hypothesis, comparator list, family or MDE rule.
- Nothing here lowers a bar: (c), (h) and L-01 add conditions, and L-03 is ruled against the lead's own first
  reading in order to keep R-21 literal.
- The id of this file's registry row is recorded in the campaign decisions file.
