# M2 SENTINEL-Orbit — dev_v5m gate-review fixes (lead rulings 03, G-01 to G-07) and their measurements

**Written by M2:** Thu 12 Nov 2026 5:42 AM EST. **Status:** record of code changes and measurements, not a
pre-registration change. It adds no family, changes no threshold, hypothesis or gate, and releases nothing: the
value-reading dev_v5m build still waits for a lead gate row, which comes only after the scoped re-review passes.
Governing file: **`docs/preregistration/orbit_arch_v2_gate_lead_rulings.md`**, sha256
`05c76481f715e670e768f6cd8e34f3817b62792200d308b02d0ce6c1120cc8e6`, 0444, registry row `d5fbb6d0fb5c`
(it wins byte for byte). An earlier draft of this record cited a non-existent `…lead_rulings_03.md`; that
dangling citation is corrected here and in the builder docstring and the build row (O-4).

## 1. The measurements the re-review should see (keys only; no protected value was read; nothing was written)

**G-01, scene sharing between development rows and protected key rows** (dev_v5 base table, 54,733 rows, against
40,125 protected key rows: 32,351 WQP point-dates and 7,774 AquaCorr matchups):

| Figure | Value |
|---|---|
| development rows sharing an `item_id` with a protected key row | **10,266 of 54,733 (18.8 %)** |
| distinct scenes shared | **2,449** |
| scenes named by protected key rows in total | 11,874 |
| **(site_id, item_id) pairs shared** | **0** (0 distinct) |

The pair count is the one the lead asked to be measured rather than assumed: the same site on the same scene is the
same site-date, which the audited site-date set forbids, and the measurement agrees — **0**.

**The sentence that goes in every write-up reporting a dev_v5m number** (also written into `info.json` under
`shared_scene_disclosure`): *Imagery scenes are shared between roles because one Sentinel-2 acquisition covers sites
of every role. 10,266 of 54,733 development rows (2,449 distinct scenes) share a scene id with a protected key row;
0 (site_id, item_id) pairs are shared. No protected row id, chip id, source id or site-date appears in any dev_v5m
artefact. Whether shared pixels for different sites are input leakage is a separate, pre-registered question
governed by the site-level split rule; this identifier audit does not settle it.*

**G-02(d), pin construction re-run under the fail-closed rule** (both store indexes, shard hashes stubbed for the
count check; the classification sets are the real ones):

| Figure | Value |
|---|---|
| index chips | **307,748** (AquaCorr 117,005, WQP 190,743) |
| kept in the pin | **217,122** |
| withheld | **90,626** (AquaCorr 22,271, WQP 68,355) |
| of which protected | **90,626** |
| of which unclassified | **0** |
| chips with an unreadable ISO 8601 sensing time | **0** in both stores |
| sha256 of the withheld id list | `5bcf305b36fcdf260e1eabf327c3fdc0a82d4a2b426f00c36eabeb94c87f2778` |

**This differs from the review's count and the difference is the fix, not a disagreement about the data.** The
review measured 11 chips (and the lead quoted 93 of 307,748) unclassifiable under the parse as it then stood. With
`format="ISO8601"` those timestamps parse: the store indexes carry fractional seconds in more than one width
(`9999-99-99A99:99:99.999A` and `…999999A` both occur in the dev table), which a fixed-format parse rejects and an
ISO 8601 parse accepts. So after the fix **nothing is withheld for unparseability**; everything withheld is
withheld because it is a protected chip. The fail-closed path is still in place and tested — it is simply not
exercised by today's index.

## 2. What changed in code

| Ruling | Change |
|---|---|
| **G-01** | `item_id` removed from the sets `devm.audit_artefacts` raises on (the parameter is gone; the result records `item_id_audited: False`). New `devm.shared_scene_disclosure` measures the figures of §1 and the (site_id, item_id) pairs; the builder writes them to `info.json` under `shared_scene_disclosure` and logs the sentence. The four row-level sets (row ids, chip ids, `row_src_id`, site-dates) keep raising, minimum-size guard included. |
| **G-02** | `devm.sensing_date` parses ISO 8601 with no coercion and raises naming a count and masked string **shapes**, never a value; the builder's AquaCorr parse likewise. `devm.store_candidates` classifies with `sensing_date_classified` and drops unreadable chips; `context.build_pin` keeps only chips positively classified as non-protected and records `n_protected` / `n_unclassified` / `unclassified_fraction`. **Tripwire:** `context.MAX_UNCLASSIFIED_FRACTION = 0.01`, a declared constant with its reason — a withheld chip is caution, a withheld slice of the store is a defect pretending to be caution. |
| **G-02 asymmetry** | Documented in `devm.sensing_date`, `context.build_pin` and the builder docstring: a development row that cannot be classified **raises**, because it is going into the table and would otherwise be admitted with unknown status; an index chip is **withheld**, because a candidate we are free not to use costs nothing to exclude. Verified: **0 of 54,733** dev_v5 rows have an unparseable sensing time, so the row-level raise cannot block the build on today's data. |
| **G-04** | `claim_value_reading_build` performs gate check → zero-unreleased-build-rows assertion → hash recompute and compare → row append, inside one exclusive `flock` on `$RUNS/orbit/.dev_v5m_build.lock`. |
| **G-05** | The ordering guard runs `main()` through a stub harness and asserts the **recorded call order** `["register", "join_targets"]`. Mutant demonstrated: moving the claim after `join_targets` yields `['join_targets', 'register']` and fails the test; the builder was restored byte-identically (`0068e21987ac899f…` before and after). |
| **G-06** | The R-25 size refusal moved inside the `try`, so a cache over the limit is removed with its pin. |
| **G-07** | "Once" is now "no build row that a lead retry row has not released": a retry row is `orbit_arch_v2/dev_v5m_build_retry` with `extra.written_by = "lead"` and `extra.failed_build_row`, and the new gate row must cite every released row in `extra.releases_build_rows` (a bare `supersedes` is ignored). `MAX_BUILDS = 3` (the build plus two retries); the third failure ends the dev_v5m route for this round. The build record carries `builds_spent`, so the reported figure is builds spent, not builds succeeded. |

## 3. Known limits of the identifier audit (recorded, not widened)

A bare chip id with no store prefix in a free-text column, and an id that appears only as a substring of a longer
cell, both escape the matcher. Nothing in this code writes either form, and widening the matcher to substrings
would raise on ordinary text. Recorded in the builder docstring as well.

## 4. Tests

Measured counts, not claimed ones: `tests/test_orbit_v2_builder.py` **21 passed**,
`tests/test_orbit_v2_devm.py` **42 passed, 1 skipped** (the real-cache test, until the cache exists),
`tests/test_orbit_v2_context.py` **25 passed**, plus the rest of the v2 suite and `tests/test_platform.py`.
(The first draft said 18 and 39, the second 20 and 41; the figures above are what the run prints after the N-11
and M25 tests were added. A claimed count that does not match the measured one erodes the counts that matter.) Each refusal of G-01, G-02, G-04, G-06 and G-07
has a test, and the G-05 guard was verified by mutant.

## 4a. The five confirmation-pass fixes (O-1 to O-5) and the two notes

| Item | Change |
|---|---|
| **O-1** | The AquaCorr parse in the builder now goes through `DM.sensing_date`, so there is one parse with one error path. Previously it used `format="ISO8601"` directly, and pandas' own `ValueError` would have printed the raw timestamp of a protected AquaCorr key row — a protected value in an error message. It fires on no data today, which is why it would have survived unnoticed. |
| **O-2** | The build lock moved from `RUNS_ROOT/orbit/` to **beside the registry it protects**: `build_lock_path(registry_path)` = the registry's directory. A lock whose location `SENTINEL_RUNS` can move is not a lock on the registry; the concurrency test now runs its two processes with **different** `SENTINEL_RUNS` and still gets exactly one build row. |
| **O-3** | The builder test file defined the ordering test **twice under one name**, so the first body — the only assertions on the build row's `extra` fields — was never collected. Renamed to `test_the_build_row_carries_the_gate_the_hashes_and_the_builds_spent`; both bodies now run. Every other v2 test file was scanned for duplicate names: none. |
| **O-4** | The dangling `orbit_arch_v2_lead_rulings_03.md` citation is replaced by `orbit_arch_v2_gate_lead_rulings.md` with its sha256 and registry row, in the builder docstring, in the build row's `extra.rulings`, and here. The test asserts every cited rulings file exists on disk. |
| **O-5** | The build row carries **`builds_spent`** (this build included), the figure G-07 names, beside `builds_spent_before` and `max_builds`. |
| **M13** | A deterministic companion to the race test: a holder takes the lock, appends a build row and releases; the claim provably cannot enter meanwhile and then refuses because the row is there. The timing-dependent two-process test is kept as well. |
| **RN-03** | The `main()` harness redirected only `RUNS_ROOT`, so three tests reached `claim_value_reading_build` with `registry_path=None` and flocked the **production** lock, leaving a stray `results/.dev_v5m_build.lock`. The fixture now redirects `paths.REGISTRY_PATH` as well, a test asserts the production lock is never created, and the stray file was deleted. |
| **N-11** | The O-1 site had no guard: reverting the parse to raw pandas passed the suite. `test_a_protected_timestamp_never_reaches_an_error_message` plants an unparseable AquaCorr sensing time through the real `aquacorr_protected_keys` path and asserts a `DevmError` naming a count and the masked shape, with the planted value absent from the message. Verified by mutant: with the parse reverted the test fails and pandas prints `Time data 2020-13-45 SITE-PROTECTED-7 is not ISO8601 format` — the raw protected timestamp in the error, which is exactly what O-1 removes. The builder was restored byte-identically (`ca71ae9285a39bad…` before and after). |
| **M25** | `store_candidates` now has a test for the fail-closed path today's data never exercises: a chip with an unreadable sensing time is not a candidate, the per-store count lands on the frame for the pin to withhold, and both log lines are asserted. |

## 5. File hashes at writing (the six reviewed files and the three test files)

| File | sha256 |
|---|---|
| `sentinel/models/orbit_v2/targets.py` | `99495fa790a193cef5957a52f00ec7d667ee235abfe3a054bcc79ec59cbe6ed9` (unchanged) |
| `sentinel/models/orbit_v2/context.py` | `c4ebf0ff2d12b7bd443cc1966bb4ceb7492eb110b638a8dc0d96627c22f41d82` |
| `sentinel/models/orbit_v2/devm.py` | `d2b11a5aee92b2ee0280ab035dfa429ee93ec90912ad78252906f9c5ae5aed69` (unchanged by O-1 to O-5) |
| `sentinel/models/orbit_v2/stamp.py` | `370ea2667169738630c140ac26b8ea13b8fb9294f3b2771779f9dc0563a436db` (unchanged) |
| `sentinel/models/orbit_v2/m7keys.py` | `99c94712083e04e53c0fdbb72111d643dd86579b723bd4c7c6f4b7d55e490157` (unchanged) |
| `scripts/data/orbitv2_build_dev_v5m.py` | `ca71ae9285a39bad0c3fc5572e2f3c4c087f7e2392b0c26705d484a0633a8275` (O-1, O-2, O-4, O-5) |
| `tests/test_orbit_v2_devm.py` | `80a5a0244ddd379b5a6f437d6b8a6886fdd94bc63f05dc8f5915f4142948f8e7` (M25) |
| `tests/test_orbit_v2_context.py` | `0d4bb4d3a749f148964389e80a017141981ae966103ef233e072ec17c975fbd3` |
| `tests/test_orbit_v2_builder.py` | `d93a4a045e31a139932f802d0ebacbb559024c026a157fd396a68dbafd6a6948` (O-3, O-5, M13) |

The lead recomputes these when writing the gate row; the measurement script is
`…/scratchpad/m2v2/g01_g02_measure.py` and reads keys only.
