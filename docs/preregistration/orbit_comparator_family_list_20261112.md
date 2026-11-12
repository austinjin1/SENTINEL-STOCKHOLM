# M2 SENTINEL-Orbit — comparator families per claim target (lead rulings 02, condition (c))

**Written by M2:** Thu 12 Nov 2026 3:40 AM EST. **Status:** record, not a pre-registration change. It adds no
family, drops none and changes no threshold; it states which family is fitted for which claim target and which
stamped row each one answers, as ruling 02 §1(c) requires **before the first validation number of any arm**
(R-14a [REF-ORDER]). Sources: `orbit_arch_v2_amendment.md` (sha256 `5001373d…df8a`) §2.5, §2.6, §3.5, §6.2, §6.3,
§6.4; `orbit_arch_v2_lead_rulings.md` (`0a554541…1761`) R-10, R-11, R-13, R-14a, R-14b; clarification 01
(`34f85b83…9761`) K-1, K-2; rulings 02 (`61a3e4cb…e097`). Code: `sentinel/models/orbit_v2/comparators.py`,
`scripts/train/orbitv2_comparators.py`, `sentinel/models/orbit_v2/claims.py`.

## 1. The seven claim targets and the families fitted for each

| Claim target | Families fitted on dev_v5m | Claim comparators at the look |
|---|---|---|
| chl-a | MDN_B, GBM, location kNN, season + location GBM, MDN_B + GBM average | MDN_B, GBM, kNN, MDN_B + GBM (4) |
| Secchi | same five | same four |
| TSS | same five | same four |
| turbidity (NTU class) | same five | same four |
| TP | the five above **+ trophic-chain OLS** | MDN_B, GBM, kNN, season + location GBM, trophic OLS, MDN_B + GBM (6) |
| TN | same six | same six |
| DOC | same six | same six |

Every family is fitted twice, once under each censoring variant of **R-14b** (`dl_sqrt2`, `quantified`), on the
identical fit cell, rows, labels and data version as the arm it faces (§3.5, first line).

## 2. Which stamped row each family answers

| Family | Row it answers | Members enumerated (per target, per censoring variant) |
|---|---|---|
| **MDN_B** | §3.5 "MDN_B family = {7-band, 12-band, 12-band + context median + ring} × {5k, 10k, 20k iterations} × {linear, log input} × {single-target; joint multi-target head}"; parity "10 initialisations per member, as published (≥ 9)" and "both read-outs are family members" | 36 members × 10 initialisations, each scored under both read-outs (published top-component median; candidate averaged-mixture median) = 72 read-out variants |
| **GBM** | §3.5 "GBM family = the existing 16-configuration grid × {v1 features; v1 features + ring + context summaries} × {single-target; multi-target by stacking}", plus **R-13**'s per-context-date feature set; parity "each grid member is fitted as a 3-seed bag; the validation-selected member is extended to a 9-seed bag (3 × 3)" | 96 members (16 × 3 feature sets × 2 modes), 3-seed bags; selected member refitted as a 9-seed bag |
| **location kNN** | §3.5 "Location kNN: unchanged"; §2.5 item 3 "location kNN (k from {4, 8, 16, 32})" | 4 members, deterministic |
| **season + location GBM** | §2.5 item 4 "the season + location GBM (no imagery)"; §3.5 parity "every GBM, including season + location" | 16 grid members, 3-seed bags; selected member extended to 9 seeds |
| **trophic-chain OLS** | §2.5 item 5 (OLS of the log target on the validation-selected MDN_B's predicted log chl-a and log Secchi, same form for all three targets); **R-11** "fitted on out-of-fold predictions (the 5 role-block-grouped folds of §3.5)" | the chain variants of the two inputs × both censoring variants; deterministic given its inputs |
| **MDN_B + GBM average** | **R-10** (equal-weight log10 average of the two selected members is an additional **claim** comparator; §6.4 had listed it as descriptive and the ruling supersedes that) | derived from the two selected members, deterministic |

Parity count (§3.5 "Each family has at least as many validation-scored members as the arms it faces (4)"):
36, 96, 4, 16 and the chain variants — met by every family.

## 3. Deliberate absences, with the row that puts them there

- **No season + location GBM or trophic-chain OLS in the base-target claim sets.** §6.2 names exactly three claim
  comparators for H1-S (MDN_B member, GBM member, location kNN) and §6.3 gives H2-S the same intersection–union
  form; §2.5 attaches the season + location GBM and the trophic chain to the new targets. R-10 adds the average as
  a fourth. So the base-target claim set is four and the Track N set is six (`claims.BASE_COMPARATORS`,
  `claims.TRACK_N_COMPARATORS`). The season + location GBM is nevertheless **fitted** for the base targets and
  reported without a claim role.
- **The single-target GBM is fitted for every target, claim or not** (FNU, SSC, aCDOM(440) included), because
  §3.5's "multi-target by stacking" needs the out-of-fold single-target predictions of every other target as
  features. No other family is fitted for a non-claim target.
- **Index algorithms, the global median and MDN-GLORIA / MDN-official are not Test-S claim comparators.** §6.2 and
  §2.5 do not list them. **Lead decision 03:44 EST 2026-11-12: they are added to the §6.4 descriptive block**, so
  that the comparison with the published index retrievals and the published MDN is reported on unseen lakes and not
  only on development data. They remain outside every claim set and every Holm family — see §5 below.
- **FNU, SSC and aCDOM(440)** are descriptive by §6.4 and have no comparator family of their own beyond the
  single-target GBM above.
- **A target that §2.6's MDE rule declares descriptive leaves the Track N family but keeps its comparators**, so
  this list stays complete whatever the MDE outcome.

## 4. Conditions carried from rulings 02 that this list depends on

- **(c)** this file goes to the lead before the first validation number of any arm; a family absent for a claim
  target is a gap to report, not a saving. **No gap is reported: every claim target has every family its stamped
  rows require.**
- **(d)** the MDN_B imputation median is computed on the fit cell only, registered with the comparator run record,
  and applied identically to every member and every arm.
- **(e)** the stacking features are out-of-fold without exception, on §3.5's five role-block-grouped folds.
- **(f)** the Track N selection cell follows §2.5's count rule (`valxval_lake` if ≥ 200 quantified rows in ≥ 20 role
  blocks of that target, else `valxany_lake`); the counts are registered **before** any score on either cell.
- **(h)** a claim target is recorded as skipped only on a count decided before any score of it, with the count and
  cell registered and the skipped targets listed beside the scored ones.
- **K-2** every comparator run record and registry row carries `fit_scheme = "base"`, the scheme of the registered
  v1 selection row `6e7d3d36dcd6`.

## 5. The §6.4 descriptive block (lead decision 03:44 EST 2026-11-12, implemented before any fit)

Four descriptive comparators are fitted on dev_v5m and reported at the look: **the index algorithms (`index_opt`,
v1's "-opt" form, index and degree chosen on the inner rows), the global median, MDN-GLORIA (the published MDN
form trained on GLORIA train-role rows ≤ 2021) and MDN-official (the released MSI weights)**. Conditions of the
decision, all enforced in code:

- **Descriptive in every table and in words.** Their rows carry `block = "descriptive (amendment §6.4; not a claim
  comparator, never in a Holm family)"`, `claim_comparator = False` and `in_holm_family = False`
  (`claims.descriptive_comparators`), they are written to `scores/descriptive_comparators.csv`, their registry rows
  carry the same note and `extra.block = "descriptive"`, and the look's `summary.json` repeats the rule.
- **Never a claim comparator and never in a family.** Their sealed columns use the prefix `cmpd:` instead of the
  claim prefix `cmp:`, so no claim path can read one; `claims.FAMILIES` is unchanged; `claims.py` refuses to import
  if a descriptive name ever appears in `BASE_COMPARATORS` or `TRACK_N_COMPARATORS`, and the look refuses a freeze
  whose `sealed_models["descriptive"]` differs from the comparator bundle's descriptive set.
- **Which target each one is defined for** (`comparators.descriptive_for`): index algorithms and MDN-GLORIA for the
  four base targets (v1's `INDEX_DEFS` and the GLORIA tables carry those four), MDN-official for chl-a and TSS (the
  released network's heads), the global median for every claim target. A target without a form gets no column, not
  a guessed one.
- **Rows and parity.** Fitted on the same fit cell as everything else, on quantified fit rows only (R-14b's two
  censoring variants bind the claim families). MDN-GLORIA is trained on GLORIA, as in v1, and reads no dev_v5m
  label; its record names the GLORIA source and the fitted-row count. MDN-official is not fitted at all.
- **Stage.** `scripts/train/orbitv2_comparators.py --stage desc`, resumable per member like every other family; the
  smoke path fits only the two members that need no external file (`DESC_LOCAL`).
