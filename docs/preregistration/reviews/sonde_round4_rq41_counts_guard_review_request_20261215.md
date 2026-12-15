# M1 SENTINEL-Sonde, round 4: RQ4-1 counts-only guard — staged for independent review

**Status: STAGED, NOT REVIEWED, NOT STAMPED, NOT AUTHORISED. It has never been run against the real tier.**

Entry: round-4 amendment §10 **step 0** — "The exact-G counts script and its counts row (§2). It comes before any
round-4 fit." Written 2026-12-15 by M1 (AI-assisted). Staged at mode 0664 for the reviewer; M1 has stamped nothing.

This document is the review brief. It states what to review, the evidence M1 has, and — more usefully — the places M1
believes a reviewer should push hardest, including the one check this guard does **not** discharge.

---

## 1. Why this is the critical path tonight

All ten GPUs on the host are idle and round 4 has spent 0.1 GPU-h. M1 was asked to start fold-2/3 development fits
immediately on the grounds that development work needs no stamp. M1 did not start them and raised the conflict
instead, because the blocker is not the stamp gate:

- ruling 01, B1: "the exact-G counts row (**registered before any fit**)";
- amendment §2, line 83: "registered as a counts row **before any round-4 fit** (ruling 01, B1)";
- amendment §2: "**No round-4 fit starts before the counts row exists.**";
- amendment §10, step 0, line 563: "It comes before any round-4 fit."

That is an ordering gate on fits, not a review gate on code. The lead confirmed on 2026-12-15 that the gate stands and
**refused** a carve-out that would have put fits on the idle cards, on the ground that §2 exists precisely so that G
cannot be defined after its counts are visible, and that schedule pressure is an argument against narrowing it rather
than for it.

So the counts row is what unblocks every GPU line A1–A8, and this guard is what produces the counts row. **No round-4
fit has started. GPU-h spent on this work: 0. No GPU lock was taken.**

---

## 2. What is under review

| File | mode | size | sha256 |
|---|---|---|---|
| `sentinel/data/newsite_counts.py` | 0664 | 16078 | `ec7c275a252e42f6fe99a8cdf8784ed7a94eec463489f95d0a389525fc16e4ed` |
| `scripts/data/sonde_r4_newsite_counts.py` | 0664 | 5215 | `d70defb32598e7f4c3749c19204d90e7ab840109b0351f94dd972b03962028ad` |
| `tests/test_sonde_r4_newsite_counts.py` | 0664 | 21170 | `51197b5868c97d4f62f1fa2213ea0db4fd2de053d3c3a17797f4bbc954ad6f69` |

Code-pin entry: `docs/preregistration/sonde_round4_code_pins_v5.json` (0444) — see §7 for its sha256 and registry row.

`sentinel/data/newsite_counts.py` holds the guard and the one entry point `count_block`.
`scripts/data/sonde_r4_newsite_counts.py` is the driver that registers the single aggregates-only row.
Neither touches `newsite_guard._enforce` or `lock_newsites.unlock_in_process`; the scorer's unlock path is neither
used nor changed.

---

## 3. The specification it must meet

Amendment §2, refusals 1–8, plus the lead's ruling on the counts-guard spec defects F1–F4 (row `13a381d9c627`) and its
erratum (`ed19854a69e4`). G is fixed, before any count was computed, as **HUC4 units with at least 30 scorable +72 h
rows**, Approved values only.

---

## 4. Evidence

**Tests: 37 of 37 pass in the repo tree** — 23 test functions, 37 parametrized cases, `pytest` exit code 0, 0 FAILED
and 0 ERROR. Denominator 37 collected. Re-run after the only post-pin edit (a status line in the driver docstring).

Mapping, refusal → test:

| §2 item | Test |
|---|---|
| 1 projection allow-list | `test_item1_projection_outside_the_allow_list_is_refused` (6 cases, incl. `None` and empty), `test_item1_allow_list_accepts_exactly_the_counts_columns`, `test_item1_the_reader_refuses_before_any_io`, `test_item1_every_parquet_read_carries_an_allow_listed_projection` |
| 2 hourly tier only | `test_item2_every_tier_but_hourly_is_refused` (`dv`, `daily_iv`) |
| 3 no footer/metadata/statistics | `test_item3_no_footer_metadata_or_statistics_api_in_the_module` (AST scan), `test_item3_runs_with_every_footer_api_disabled` (`ParquetFile`, `read_metadata`, `read_schema`, `ParquetDataset` all patched to raise) |
| 4 no per-hour return/cache/write | `test_item4_returns_integers_and_dates_only_and_writes_nothing_else` |
| 5 pinned sites only, no listing | `test_item5_unpinned_sites_and_a_changed_list_are_refused`, `test_item5_no_tier_directory_is_ever_listed` |
| 6 lead authorisation + run count | `test_item6_authorisation_record_and_run_count` |
| 7 no open look claim | `test_item7_an_open_look_claim_refuses_the_run` |
| 8 content/stat snapshot | `test_item8_one_file_open_at_a_time_and_everything_relocked`, `test_item8_a_crash_mid_read_relocks_and_a_straggler_is_relocked_first`, `test_item8_a_change_to_any_tier_during_the_run_is_refused` |
| F1 vacuity | `test_f1_an_empty_or_short_snapshot_is_refused`, `test_f1_a_file_vanishing_mid_run_is_refused_not_counted_as_absent`, `test_f1_a_file_that_vanishes_only_during_the_loop_is_refused_not_skipped` |
| F3 narrowed `ArrowInvalid` | `test_f3_only_the_missing_field_arrow_invalid_is_swallowed`, `test_f3_a_corrupt_file_fails_the_run_rather_than_reporting_zero_counts` |
| F4 bound G definition | `test_f4_the_bound_g_definition_is_rows_ge30_and_the_others_are_descriptive` |
| parity / no site ID | `test_counts_equal_the_stamped_hourly_path_on_the_mean_column`, `test_the_counts_row_aggregates_hold_no_site_id` |

**Mutation testing: 20 of 20 mutants KILLED**, baseline 0 failures, harness restored the file (`{"restored": true}`).
Run in a **scratch copy only**, at `/shared/data03/bcheng/m1_scratch_guard_20261215/`, log `mut_counts5.log`. The
scratch tree was not chmodded writable before kills were counted. Every test runs on synthetic blocks in `tmp_path`
and a fixture asserts the real tier is never touched.

Two mutants earned their tests by surviving first and are disclosed as such: **M16** (whole-file read — killed only
after a projection-spy test was added) and **M20** (read count not compared — killed only after a
vanish-during-the-loop test was added).

**Harness fault, M1's own, disclosed:** a `name.startswith("M17")` skip clause left over from the BioAssess harness
silently skipped a new F3 mutant. A skipped mutant reports neither KILLED nor SURVIVED, so it would have inflated the
kill rate by omission. It was found by listing the verdicts, the mutant was renamed M21, and the dead placeholder and
the clause were removed. The 20/20 above is after that fix.

---

## 5. What this guard does NOT discharge — read this before anything else

Refusal 8's check is a **by-name `os.stat` snapshot** (mode, size, `mtime_ns`) of every pinned-site file across all
three tiers, plus the sha256 of the two readable files, taken before and after and required to match.

**It is not a content hash, and it is disclosed as such in the module, in the amendment and in the counts row.** It
detects a change of mode, size or mtime. It would **not** detect a content change that preserved all three. It is
adequate against the threat it guards — modification by this run — and inadequate against a deliberate forgery.
**Authoritative content verification stays with the look's own scorer, under its claim.** This check does not replace
it, and a reviewer should not read a passing snapshot as a verified block.

Why the stamped pin cannot be re-verified here: `newsite_guard.content_sha256` enumerates each tier's `sites/`
directory and reads every file end to end, which refusals 2, 1 and 5 forbid. Worse, `glob` on a 0300 directory
**returns nothing without raising**, so a literal implementation would hash an empty list and report success. That
vacuity trap is closed by assertion, not by hope: the expected file list is derived from the sha-pinned site list, and
a snapshot whose observed hourly-file count is zero, or differs from the first snapshot's, is refused
(`test_f1_an_empty_or_short_snapshot_is_refused`).

Refusal 3 is likewise specified against **what the code may hold**, not against what pyarrow does internally:
`read_table` must parse the footer to locate column chunks, and that is unavoidable for any parquet reader. The
enforceable claim is that the module "creates, returns or logs no footer, metadata, schema or statistics object".

---

## 6. Where M1 asks the reviewer to push hardest

1. **The ledger is written before the first read.** `count_block` appends the run record to the ledger *before* it
   opens any file, so a crash — or any later refusal — consumes one of the authorised runs. That is deliberate (a run
   that died must not be re-runnable silently), but it means a single avoidable error costs a re-authorisation.
   Reviewer should decide whether that is the behaviour the lead wants, and whether refusals that occur *before* the
   first read ought to be ordered ahead of the ledger write. M1 did not change this unilaterally.
2. **`_local_hours` raises `KeyError` on an unknown tz.** Verified: `TZ_OFFSET_H` covers every `tz` in the sha-pinned
   list — EST 293, CST 193, PST 193, MST 45, AKST 3, AST 2 = **729 of 729**, none absent. So this cannot fire today.
   But it is a bare `KeyError` inside the try, after the ledger write, so if the list ever changed it would burn the
   authorisation with an unhelpful traceback. A `CountsRefused` raised during validation, before the ledger write,
   would be better.
3. **The `_SITE` regex `\d{8,15}` is checked after list membership**, so it is redundant today. Confirm it is not
   load-bearing anywhere.
4. **Parity test scope.** `test_counts_equal_the_stamped_hourly_path_on_the_mean_column` compares against the stamped
   hourly path on the `_mean` column. The guard never reads `_mean` in production — it reads `_n` and `_prov`. The
   reviewer should confirm the parity argument genuinely transfers, since this is the only evidence that the counting
   logic matches the stamped scorer.
5. **`site_var_counts` window logic** (`ref_end = a // 24 + WINDOW_DAYS`, the +42-day gap, the `tgt < T` truncation)
   is pure and testable. It is the part that decides G. M1 recommends it be re-derived independently from the
   design-B definition rather than read for agreement with the code.

---

## 7. Verification the reviewer can run

All read-only. None acquires a GPU; none touches the locked tier.

```
sha256sum sentinel/data/newsite_counts.py scripts/data/sonde_r4_newsite_counts.py \
          tests/test_sonde_r4_newsite_counts.py
OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= nice -n 15 python -B -m pytest \
          tests/test_sonde_r4_newsite_counts.py -p no:randomly -q
```

---

## 8. Pin entry v5 — registered

| | |
|---|---|
| entry | `docs/preregistration/sonde_round4_code_pins_v5.json`, mode 0444, 14,656 bytes |
| entry sha256 | `54ff8e80adc517eaba45ba6d30788ea94be6d98e93f92332784f35be5223b713` |
| registry row | `1b8e090db2fb` (`sonde_r4/code_pins`, `model=code_pins_v5`, `metric=n_pins`, `value=75`) |
| supersedes | `a8a97fa77505` (v4, 71 pins) |
| status | `pre_review (P3-1, development only)`, `extra.pre_review = true` |

**Delta v4 → v5, proven with the project's own functions** (`sentinel.models.sonde_r4.pins`), not asserted:

- 71 → 75 pins. **4 keys added, 0 removed, and 0 of the 71 shared keys changed sha.**
- added: `sentinel/data/newsite_counts.py`, `scripts/data/sonde_r4_newsite_counts.py`,
  `tests/test_sonde_r4_newsite_counts.py`, and `sentinel/data/newsite_guard.py` — the last entering the pinned set
  because it is newly on the import closure (`newsite_counts` imports it); it is unchanged from its stamped content.
- all three staged files are pinned at exactly their on-disk sha256.
- `pins.verify_entry(v5)` passes and returns row `1b8e090db2fb`.
- the amendment's own pin is unchanged at `f209b936e95622ba3619557a255fe7b76fa0e7c4f99add328f99b00dadca961e`, the
  stamped revision-4 sha.

So v5 adds the guard and touches nothing else. A reviewer can confirm the whole delta is additive from the two JSON
files alone.

---

## 9. Open items carried alongside, not part of this entry

- **C1/C3 re-pin follow-ups** — outstanding, tracked separately.
- **Local standard time on the LOOK route.** `sonde_r3.hx_data.utc_offsets` (line 111) falls back to **−6.0 h** via
  `sreg.get(f"USGS-{s}", -6.0)`, repeated at lines 142, 220 and 257. Measured against the pinned list (denominator
  **729** sites): **422** are present in `processed/sites/sites.parquet` (6,516 rows) and **all 422 agree with the
  list `tz` exactly, 0 mismatches**; **307 are absent** and take the −6.0 h fallback. Of those 307, **228 would be
  placed at the wrong local hour** — AST 2 (+2 h), EST 82 (+1 h), MST 7 (−1 h), PST 137 (−2 h) — while the 79 absent
  CST sites coincide with −6.0 and are unaffected. So **228 of 729**, not "every new site", as M1 previously reported
  it; the correction is M1's. This is a defect of the M1-H3 look route, **not** of this guard, which has no fallback.
  It belongs with the M1-H3 + M1-N look route (§10 step 7), to be pinned, reviewed and stamped **before G-1**.

---

## 10. Declaration

M1 has stamped nothing and written no FREEZE. The three files are staged at 0664. The guard has not been run against
the real tier, no authorisation record exists, no counts row exists, and no round-4 fit has started.

TabPFN: none in any M1 round-4 code or in this entry. It is present elsewhere in the repo — `pyproject.toml`
(`tabpfn==2.2.1`), the live pip-freeze, and M4/M5 ChemTox and BioAssess records — all outside M1 and pre-existing.
Reported for completeness, not as an M1 finding.
