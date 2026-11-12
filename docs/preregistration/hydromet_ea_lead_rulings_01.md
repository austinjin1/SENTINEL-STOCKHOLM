# SENTINEL-Hydro, England track (T-E) — lead rulings 01: the four open items

**Written by the lead:** Thu 12 Nov 2026 3:50 AM EST.

**Status.** Read-only (0444). These are the four items the England protocol leaves "for the lead to confirm with
the stamp". They are ruled **now**, deliberately early: the EA forcing pull is roughly a week from finishing, no
England reading has been QC-summarised, aggregated, fitted or scored, and there are **0 registry rows of any
`M6EA` experiment**. Ruling them while the data cannot be seen is the whole value of ruling them at all.

**This file releases nothing.** Track T-E stays on hold. The stamped T-E entry, the one split-writer run, the four
metadata tables set read-only and M1's draw all still come, and this file is cited by that entry rather than
replacing it.

## 0. Files read, with their sha256 at writing

| File | sha256 |
|---|---|
| `docs/preregistration/hydromet_ea_protocol.md` | `23e88d7906d2bbc14f1ed68b6e43bf498af39dcc9cd4800fbd048263c19339eb` |
| `docs/preregistration/hydromet_arch_v2_amendment.md` | `a65e6eb578f5bebe001dada100cd8ea49f2383b80987cd3927014f759696e656` |

## E-1 — how gate G-D1b reads a validation cell below the power minimum

The protocol states the question plainly: "Neither is a claim cell; how the go/no-go gate G-D1b reads a cell below
the minimum is the lead's ruling, to be written in the stamped T-E entry." Both validation cells are below the
minimum on metadata. The zero-shot go/no-go cell has enough groups (20 and 18) but G_eff ≈ **6.53** for
temperature and **6.18** for DO against a minimum of 8, because the stations open in the EA-val block are
concentrated; the fine-tuned cell is at G_eff ≈ 3.1 and was already declared low-information.

**Ruling.** A cell below the power minimum cannot carry a confirmatory decision, and a gate decided on it would be
decided by noise. But a gate that simply vanishes when power is short is a bar that quietly disappears when it is
least convenient, so G-D1b is not dropped either. It is read as a **direction-only** gate:

- The zero-shot arm proceeds past G-D1b only if its **point estimate** beats the comparator on the gate's
  designated endpoints. The interval is computed and reported and **carries no weight** in the decision.
- The gate can only **block**. It never licenses a claim, never contributes to a label, and no write-up may cite
  passing it as evidence of anything.
- Wherever the gate's outcome appears, the cell's G_eff (6.53 / 6.18), the minimum of 8 and the words "below the
  power minimum; direction only" appear with it. A reader must not be able to mistake this for a powered test.
- **The fine-tuned go/no-go cell at G_eff ≈ 3.1 decides nothing at all**, not even direction. It is descriptive.
  Whether the fine-tuned arm proceeds is the lead's decision, taken on the zero-shot result and on the realised
  power check inside the look, and recorded in writing when taken.
- The minimum of 8 is **not** lowered, here or anywhere. It continues to govern every claim cell, and the test
  cell's realised check inside the look still decides whether the test cell itself is confirmatory — its metadata
  margin (G_eff 11-12 against 8) is small and the realised figure, not the metadata figure, is what counts.

## E-2 — the role tie-break for an ineligible station between groups

The protocol's proposed rule, quoted: "Tie-break (lever engineer's reading of the ruling, **for the lead to
confirm with the stamp**): if the flow-connected eligible stations lie in groups of different roles (possible only
at a confluence below two groups), the most closed role is taken — test before val before train. It applies to
**0** stations of this catalogue (no ineligible station is flow-connected to more than one group)."

**Ruling: confirmed as written.** Taking the most closed role — test before val before train — is the conservative
direction: it closes more data to the project rather than less, which is the right error to make, and it cannot be
used to recruit a station into training. That it applies to **0** stations of this catalogue is a reason to fix it
now rather than a reason to leave it open: a rule settled while it affects nothing cannot be argued about later
when it affects something.

- If a future catalogue build makes the tie-break bite, the affected count is registered and the lead is told
  **before any fit on that build**. The rule does not change at that point; the disclosure is what changes.
- Unchanged and restated, because it is the stronger protection: ineligible stations never supply M6 rows in any
  role, for fitting, selection, scoring or group merging — M6 rows come only from `station_role`. The tie-break
  decides a *label on a closed station*, not whether a station may be used.

## E-3 — the contract on M1's split file

The protocol's rule, quoted: "Contract checked on M1's file (M1 owns its draw rule): it carries `core_keys`
(including `hydromet_ea_split_sha256` and `m1_test_groups`) and `sha256` = sha256 of the canonical JSON of those
keys; its groups are distinct M6 train/val-role groups, at most 20 % of the 27 non-test groups (≤ 5); the list may
be empty."

**Ruling: confirmed, with three conditions.** The division is right — M1 owns its draw rule and M6 owns the
contract check — and it is the division that keeps either workstream from quietly reaching into the other's
reasoning.

- **M6 reads the contract fields and nothing else.** It does not read, infer or report M1's draw rule, its
  reasoning or any station-level detail beyond the group list the contract carries.
- **The check is a hard failure, never a warning.** `ea_data.load_ea` already refuses unless both split files
  exist and verify; a contract violation refuses the load rather than logging and continuing.
- **An empty `m1_test_groups` list is valid and must not be read as a missing file.** M1 is entitled to draw
  nothing, and a loader that treated the empty case as an error would push M1 toward drawing something it did not
  want.

One addition the lead makes, because it closes a gap the contract leaves: `hydromet_ea_split_sha256` is already in
`core_keys`, and that is what ties M1's draw to **one specific M6 split**. State in the T-E entry that if the M6
split is ever rewritten, M1's file becomes **invalid** rather than silently applying to a different split, and
that M1 then draws again. M1's file must exist and verify before any England fit of any workstream, and its sha256
is recorded in the T-E entry.

## E-4 — the reach-distance rule

The protocol's proposed rule, quoted: "**Reach-distance rule (PROPOSED 2026-11-10 14:31 EST; metadata only,
written before any T-E fit and before any consumer loaded the US common schema):** a location enters the common
schema only if its nearest RiverATLAS reach lies within 1 km" — the EA eligibility rule of §4 applied to US
locations as well, because RiverATLAS holds only reaches above 10 km² upland area or 0.1 m³/s, so a small-stream
location farther away would be given another river's attributes.

**Ruling: approved.** It is a data-quality rule, not a selection rule: a location more than 1 km from any reach
would receive attributes of a river it is not on, and feeding a model confidently wrong statics is worse than
feeding it fewer rows. Applying the same threshold in both domains is the point of a common schema, and it was
written before any T-E fit and before any consumer loaded the US common schema, which is what makes it a
specification rather than a response to a result.

- **It is symmetric or it is nothing.** The same 1 km threshold applies to US and EA locations, computed the same
  way from the nearest reach. A domain-specific threshold would be a different rule and is not approved.
- **The drop counts are disclosed in every T-E write-up**, not only registered, because they change the training
  set: 1,625 of 1,712 train-role and 279 of 300 val-role US locations are kept, with 2 having no reach within 5 km
  and 106 lying 1-5 km away; 429 of 445 new USGS lever sites and 6,483 of 7,609 WQP stations. A reader comparing a
  T-E figure with a US figure must be able to see that the row sets differ and by how much.
- The counts are snap distances only — metadata, no reading — and the subset file carries **no test-role and no
  M1-reserved location**, which the lead re-states here as a condition rather than an observation.
- `load_us_common(max_snap_m=1000)` is the default and is not overridden per run. A run that needed another
  threshold would be a new configuration and would come to the lead first.

## What this file does not do

- It releases no England reading, no fit, no score and no look. No England value may be read, QC-summarised,
  aggregated, fitted or scored before the stamped T-E entry.
- It lowers no bar: E-1 keeps a gate that could have been dropped and refuses to weaken the minimum of 8, E-2
  takes the more closing of two readings, E-3 adds three conditions, and E-4 removes rows rather than adding them.
- It does not run the split writer. That is one lead-run step, checked against the expected core sha256
  `1395957e471284ff09dce3e26de576b50369a08c572e5a60afe60ad3419b0246`, and it has not happened.
- The id of this file's registry row is recorded in the campaign decisions file, and the stamped T-E entry cites
  this file by name and sha256.
