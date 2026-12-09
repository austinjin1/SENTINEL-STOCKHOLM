# M5 SENTINEL-Biota, round 3: clarification A1d, test-period method codes and the test-key rule (2026-12-08)

**Clarifies:** A1 (`ecbe4739dc25`), A1a (`68fd30fde4a7`), A1b (`ddb51fd0e9c0`) and A1c (`f77356df1b7f`).

**Sources:**
- M5's staged codes-file entry `method_codes_g4_20261208`, written 17:38, not yet registered.
- The reviewer's check of that entry.

The three codes below occur only in the 2024 test-period biology. They were found by counting method codes, which reads code columns only; no label was read.

## Test-period method codes (decided under A1b: the sampling protocol decides)

| Code | SANDRE title (as quoted by the reviewer) | Operations | Ruling |
|---|---|---|---|
| 1458 | XP T90-337 (2019) sampling + NF T90-388 laboratory step | 6 | **ELIGIBLE**, token `fr:1458`: its sampling standard is that of 1221 |
| 1021 | NF T90-393 (2016), oligochaetes in sediments | 2 | **INELIGIBLE**: a single-group sediment method, not the community stream sampling that §3 names |
| 1500 | "Indicateur I2M2 cours d'eau profonds (I2M2_CEP) – méthode classique" (2023), no NF/XP reference | 1 | **ELIGIBLE**, token `fr:1500`: see below |

**Why 1500 is eligible.**
- Its record names an index, not a sampling protocol.
- Under A1, a sampling protocol that is not stated stays eligible, as for 206 under A1c.
- Nothing in the record names a lake or trial protocol.

With these, all 24 support/method pairs in the codes-file entry are ruled.

## The test-key rule

The re-derived split keeps a test key only if it is a §3 operation under `ffrance.operations`' rules:
- count records;
- the qualification rule;
- at least 3 harmonised taxa;
- an eligible method code.

Of the 10,725 test keys in the stamped split, 192 have no count record:
- 146 have no taxon record at all;
- 46 have only non-count records, and 44 of those are lake operations (IML, code 1497).

These keys are not operations under the protocol. The rule is decided from record types and codes only.

## Power

The stamped rule (addendum_14; deviations_02 L24) is unchanged:
- MDE = 4.233 × SE × √(2,149 / n);
- a cell is confirmatory if n ≥ 650 and MDE ≤ 0.02.

The re-derived power file applies it mechanically to the re-derived split, and the reviewer recomputes it.
- **F-T nitrate-N.** M5's draft count is 3,199 labelled test clusters, which gives MDE 0.0203 > 0.02. If the re-derived file confirms this, the cell is **descriptive** by the stamped rule, with no discretion.
- **The confirmatory set** then has 5 cells:
  - F-A nitrate-N and ammonium-N;
  - F-Z nitrate-N and ammonium-N;
  - F-T ammonium-N.
- **Family size.** The realised family size follows from the stamped rule and is recorded in the power file (review item C5).

## Fixes to the staged entry before registration

- The `fetched_utc` value for 1021, 1458 and 1500 is "200", an HTTP status. It must be the UTC fetch time.
- The SANDRE record files cited in `source.file` are pinned in addendum_17.
- The entry states its count unit: distinct support/station/date/code. The reviewer's counts use sampling events, which differ by 0.1–9.6 % for 7 pairs. No decision depends on a count.
