# M2 SENTINEL-Orbit, round 3: lead rulings 02 (2026-12-08)

**Context.** Four questions were put to the lead on 2026-12-08, before any Atlas fit and before any look:
- the reviewer's W-3 (`docs/preregistration/reviews/orbit_v1_rereview_20261207.md` §5);
- three questions from the workstream on the stamped amendment (`orbit_round3_amendment.md`, stamp row `50b4ded1e96d`).

Each ruling is decided from the stamped texts. None of them depends on a result.

## O10. W-3: `load_wqp_v2` merges identical values only

Part 2 E9 says that v2 "de-duplicates same-day duplicate stations".

**What counts as a duplicate.** A duplicate is a second copy of the same measurement. Two samples taken on the same date within 100 m whose values differ are two measurements, so v2 keeps both.

**The rule.** The rule implemented under W-2 stands:
- a sample is one station, one day, one characteristic and one unit;
- a sample is dropped only when another station within 100 m has an identical sample;
- of a set of identical samples, the one with the smallest station id is kept;
- whole samples are kept or dropped.

**Reasons.**
- No label value is created that nobody measured. A median of two different values would create one.
- No clustering rule is needed. Single-linkage within 100 m can chain stations over long distances.
- Dependence between nearby distinct samples belongs to the resampling unit of the cluster bootstrap.

**Required record.** Before any fit, record these counts in the dev_v6a keys record:
- per consumer, the number of same-date pairs within 100 m with the same characteristic and unit whose values differ;
- how many of those pairs straddle two resampling units.

If any pair straddles two units in a test cell, the look's report states the count.

## O11. "NTU-class" means the protocol's turbidity class

**What the stamped texts say.**
- The frozen protocol (v0.3, turbidity unit rule) defines the modelled and scored target `turbidity` as the NTU family (NTU, NTRU) plus AquaCorr-unspecified values. FNU goes to `turbidity_fnu`, and mixed sample-dates are excluded.
- The amendment's AquaCorr unit list (§4.3) accepts "turbidity NTU-class".
- AquaCorr states no unit for turbidity (protocol §2.1).

So only the protocol's definition makes that list coherent. A strict NTU-only reading would fail every AquaCorr turbidity row by construction, and the list does not intend that.

**The class.** The class comes from `turbidity_unit_class`, and the R-18 refusal stays (arch_v2 rulings 02 (g)).

**K4.** A train-role AquaCorr turbidity row fails the unit and range audit if either holds:
- its class is FNU, mixed or anything else outside {NTU family, unspecified};
- its value is outside protocol §2.1's range.

K4 then applies as stamped: if more than 2 % of rows fail, turbidity is dropped from Atlas's training before any fit. The audit is counts only, and it is registered before the first fit.

**Disclosure.** Turbidity results carry the protocol's documented limitation: AquaCorr training rows have no stated unit.

This is a reading of the stamped definitions, made before any fit. It is not a relaxation of K4.

## O12. USGS relative spectral response tables

Amendment §2.3 and its inputs list already require the USGS relative spectral response tables for L5 TM, L7 ETM+ and L8 / L9 OLI.

**What to do.**
- Download them from the official USGS source.
- Write a manifest with the URL, the retrieval date and the sha256 of each file.
- Set the files and the manifest to 0444.
- Pin them in the next code-pin entry.

**Until they are pinned,** Atlas keeps refusing L5 and L7 rows.

**If the USGS source cannot be reached,** report it. No third-party copy is used without a lead ruling.

## O13. (A-d) is the stamped design: view A off at inference, like-for-like

**The stamped design.**
- The amendment's §8 table defines (A-d) as "view A off at inference".
- §8 fixes every ablation at 1 seed unit of 3 inits.

So running (A-d) on the main model's seed-unit-0 networks at prediction time is the stamped design.

**Conditions.**
- **Like-for-like.** The contrast is Atlas's own unit-0 networks with view A against the same networks with view A off, on the same rows. It is never the full Atlas ensemble against the unit-0 ablation.
- **"Off" means the missing-view path.** It is the path Atlas takes for a row that has no view A, the path trained on the dev rows without one. It is never a fill value the networks did not see in training.
- **The SceneRef gate** reads this same contrast.
- **Claim wording:** "(A-d) removes view A at inference from networks trained with it. It measures Atlas's reliance on view A, not the value of a model trained without it."
