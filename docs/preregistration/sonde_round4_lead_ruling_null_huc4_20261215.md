# M1 SENTINEL-Sonde, round 4: lead ruling on the null-HUC4 site, and the §2.6 thresholds (2026-12-15)

**The intersection the lead ordered before the re-bind found a second defect that would have consumed the single
authorised run.** That is the whole justification for the ordering, and it is recorded first.

## 1. The defect, verified by the lead from the pinned list

`aggregate()` groups by `sites[s]["huc"][:4]`. Measured over all 729 pinned sites:

| | |
|---|---|
| sites with `huc is None` | **exactly 1** |
| its `state` | **British Columbia** |
| its `class` / `tz` / declared variables | stream / PST / **2** |
| sites with a `huc` shorter than 4 characters | **0** |
| distinct HUC4 units over the 728 sites that have a `huc` | 122 |

**And it has an hourly file**, so it is not screened out by the hourly-absence path. `huc[:4]` on `None` raises
`TypeError: 'NoneType' object is not subscriptable`, **after `count_block` writes its ledger line**, and the driver
catches only `CountsRefused`.

1. **So the authorised run would have been spent and then lost.** No site ID would have leaked — the `TypeError`
   text carries none — but the count would be gone and a second authorisation would have been needed to recover
   from a crash, which is the worst way to consume a single-look budget.
2. **It was found because the intersection was ordered before the re-bind.** Had the lead re-bound the expectation
   and let the run proceed, the guard would have passed its expectation check and died four steps later. **An
   ordering constraint imposed for one reason caught a different defect**, which is the argument for sequencing
   rather than parallelising a single-look route.
3. **This is not a data error.** HUC4 is the United States Hydrologic Unit Code system. A British Columbia stream
   has no HUC4 **by construction** — the value is not missing, it is inapplicable. That distinction decides the
   ruling.

## 2. RULING: the null-HUC4 site is EXCLUDED from G's population, with disclosure

4. **G is a statistic over HUC4 units. A site outside the coding system is outside the population, not missing from
   it.** It is excluded from G and from every G-derived quantity.
5. **The alternative — assigning it a unit — is refused, on two grounds.** A synthetic single-site unit behaves
   differently from every other unit under cluster resampling, so it would not be the same kind of object the
   statistic counts; and attaching it to a neighbouring US unit is **geographically false** and would put a
   Canadian stream inside a US hydrologic unit for the convenience of a `[:4]` slice. Neither is acceptable in a
   pre-registered population.
6. **It is conservative, which is why it can be ruled now.** The exclusion removes one site's data; it cannot
   manufacture a claim, only make one marginally harder. And the fact is structural and knowable before any count —
   it is a property of the coding system and the site's location, not of any result — so ruling it at this moment is
   not outcome-informed.
7. **Disclosure is mandatory and specific.** Wherever G's population is stated, the entry records: **one pinned
   site, in British Columbia, carrying an hourly file and two declared variables, excluded from G for having no
   HUC4 assignment.** The block remains 729 sites; **G's site population becomes 728.** The site's data is not used
   in any G-based statistic, and the exclusion is not described as a missing value.
8. **A provenance question is raised and not resolved here:** a block keyed on US HUC4 units contains one Canadian
   site, which is a question about how the site list was constructed rather than about this round. It is recorded
   for the round-4 record, does not block, and is not to be fixed by editing the pinned list — which is 0444 and
   pinned inside `reserved.py` at `6200a77cbdb0bb79…`.

## 3. RULING on `check_huc4_assignable`: it stays, with its predicate changed

M1 added the pre-flight refusal unruled and flagged it as such, asking that it be examined rather than inherited.
**That was the right way to introduce it.**

9. **It stays.** It refuses **before the ledger write**, converting "crash after spending the authorisation" into
   "refuse without spending it" — the same fail-closed direction as the B1 boundary, and the property that makes a
   single-look route survivable.
10. **But its predicate changes, because after this ruling a null HUC4 is an expected condition rather than a
    surprise.** It must refuse on an **undeclared** null-HUC4 site, not on any null-HUC4 site. The excluded site is
    **declared** — recorded in the entry and in the authorisation record by count — and the pre-flight refuses if
    the number of null-HUC4 sites it finds differs from the declared number, or if any site it finds is not the
    declared one. **Declare the known exclusion; guard against an undeclared one.**
11. **That is the same shape as the expectation ruling**, and deliberately so: a count compared against a figure
    recorded in advance, refusing on inequality in either direction. A guard that refuses on a condition the
    specification now expects would simply block the route forever; a guard that refuses on a *change* in that
    condition is doing work.

## 4. §2.6's thresholds: measured, and none needs moving

The lead required this before any re-bind and will not take it on description. M1's measurement:

| | HUC4 units |
|---|---|
| primary, nominal | 114 |
| primary, **reachable** | **110** |
| unreachable | 4 |

12. **All three thresholds — T 34, SC 36, DO 53 — remain attainable with wide margin.** The ceiling falls from 114
    to 110 and the largest threshold is 53. **No threshold is anywhere near an unreachable population and none
    moves.** The specification question the lead refused to assume is now answered with numbers.
13. **The intersection is accepted as registered** (row `1cd1acee4f60`, `sonde_r4/hourly_absent`, aggregates only,
    no site ID): denominator **729**, **64** hourly-absent, of which **5** are also hard-tier excluded, **59** are in
    the 644-site primary population and likewise all 59 in the 598-site S1b population, and **0** in the 46-site
    legacy set — leaving primary reachable **585 of 644** and S1b reachable **539 of 598**.
14. **G's value is unaffected, as previously reasoned and now confirmed**: a site with no hourly file contributes no
    scorable +72 h rows and fails the ≥30-row threshold automatically.

## 5. Process

15. **The re-bind is accepted as implemented.** `expected_hourly()` reads `manifest.json`'s `n_files["hourly"]` at
    run time, returns **665** against the real block, is not `len(sites)`, and **665 appears nowhere as a literal in
    executable code — asserted by walking the AST**, because M1's first version searched the file text and failed on
    its own docstring. That is the third time tonight a text search over a file was satisfied or defeated by a
    comment, and the third time the remedy was an AST walk.
16. **The new tests pin the right properties**, including the decisive one: that a genuine shortfall is still
    refused when the manifest records more than the sweep finds; and that an absent, malformed, zero, boolean or
    over-large `n_files` has **no authority** and refuses. Tests 65 → 76, all passing.
17. **M1's correction of its own correction is accepted**: the manifest's tamper-evidence is the snapshot's
    before-and-after hash, whose value is `196af5a6331c7976e2f11381b0d7529dd37894981849bb3520ebe4a8cbf878c9`,
    matching the lead's figure. It had the protection right and the mechanism wrong, and said so.
18. **The lead re-stamps at `module_sha256 2d73a558c0ca…`**, superseding `8ca16309…`, and **writes the replacement
    authorisation record**, with `authorised_runs` back to 1 — nothing was consumed, because both refusals landed
    before the ledger write.
19. **The fourth review is narrow and now covers two things**: that the expectation's provenance is the manifest
    rather than an observation and that a genuine shortfall still refuses; and that `check_huc4_assignable` refuses
    on an undeclared null-HUC4 site while permitting the declared one.

## Lesson

**An ordering constraint imposed for one reason caught a different defect.** The intersection was required because
the lead would not re-bind an expectation while the population it implied was unknown — and computing it surfaced a
`TypeError` four steps downstream that would have spent the single authorised run and returned nothing. On a
single-look route, **the argument for doing things in order is not tidiness; it is that each step is a chance to
find the next failure before it costs something irreplaceable.**
