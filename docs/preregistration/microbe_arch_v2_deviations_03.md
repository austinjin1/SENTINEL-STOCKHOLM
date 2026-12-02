# M3 architecture round v2 — deviations file 03: the pre-look registry rows of track H3 (file 02 §5.3–§5.4)

**Date:** 2026-11-14 (written 08:4x UTC, after the lead's stamp of file 02, registry row `3df99e7999f8`,
2026-11-14T07:43:35Z)
**Author:** M3 (SENTINEL-Microbe)
**Status:** proposed. Not in force until the lead stamps it with a registry row of experiment
`microbe/prereg_snapshot` whose `extra.sha256` maps `docs/preregistration/microbe_arch_v2_deviations_03.md` to this
file's sha256 and whose `extra.written_by` is "lead" (rulings L3, D11). Once stamped it is never edited; a correction
is file 04.

**Releases:** (none)

This file releases no key of the stamp guard. It fixes one design choice that file 02 left to the guard code: the
names and shape of the registry rows written before the EA look. File 02 is stamped and is not edited (its Status
section: "Once stamped the file is never edited; a correction is file 03"); this is that file.

## 1. Why this file exists

The second independent review of the M3E single-look guard (`sentinel/models/microbe/testlook_ea.py`; lead
verdict of 2026-11-14, log E43) found that the metric names the guard exempts from its "the look was used" check
appeared in no governing document, so that "any other §5.3 metric under a recognised name kills the claim
permanently". The lead ruled the names must be fixed in a governing text. M3 first added them to file 02 §5.3;
that file was already stamped, the edit closed the `EA` release (the guard compares the current hash with the
pinned one), and the lead ruled the edit reverted (log E44) and the content placed here. Nothing below changes a
hypothesis, a family, a Holm denominator, the cap of 8, a split, a scorer, the power rule of file 02 §0 or the order
of operations of file 02 §5.

## 2. The rule

### 2.1 The pre-look rows
Registry rows written in file 02 §5.3 (the ids freeze) and §5.4 (the label download and the I-08 count-only
script) — all label-free, all before the look — carry:

- `workstream` **`M3-microbe`**;
- `experiment` **`microbe_ea_test`**;
- `split` beginning **`ea_england/`**;
- and **only** these metrics:
  - **`ids_frozen`** — the ids file's sha256 and its counts (ids passing read processing, per letter group and in
    total);
  - **`power_bounded`** — the label-free ICC bound and the resulting MDE(Δρ) per determinand (file 02 §0, §5.3);
  - **`label_pinned`** — the label file's byte size, md5 and sha256 at download (file 02 §5.4; OQ7);
  - **`counts_only`** — the counts emitted by the I-08 count-only script (number of linked ids; per determinand,
    the number of non-empty cells per letter group).

No value derived from a label is written before the look. A `counts_only` row carries counts and nothing else.

### 2.2 How the guard reads them
The single-look guard treats exactly these four metric names, plus `retracted` (§2.3), as **pre-look rows**: they
neither mean "the look was used" nor count as scoring rows, so they do not block the claim and do not close the
scoring window. Every other row the guard recognises — any row with `experiment` `M3E/test` or `microbe_ea_test`, or
a `split` beginning `M3E/` or `ea_england`, whatever its workstream field says — is either a "used" row
(`look_claimed`, `predictions_sealed`, `look_aborted`) or a scoring row, and blocks the claim or closes the window
respectively.

### 2.3 Retraction of a row written in error
A pre-look row written with a wrong metric name, or any row of §2.1 written in error, is **retracted by a
lead-written row** with metric **`retracted`** whose `supersedes` field names the erroneous row's id. The guard
drops every row that a later recognised row supersedes, and the retraction row itself is a pre-look row. A
superseding row is judged by its own metric: a scoring row that supersedes another scoring row is still a scoring
row and still closes the window; a retraction never reopens scoring. Only the lead writes `retracted` rows; the
registry is append-only and the erroneous row stands as written.

### 2.4 What the guard cannot see (stated, not guaranteed)
A row under another `workstream` than `M3-microbe`, a row under an unlisted experiment whose split does not begin
`M3E/` or `ea_england`, and a scoring result logged under one of the names in §2.1–§2.3 are invisible to the guard.
The driver `scripts/eval/microbe_ea_final.py` (not yet written) must log every scoring row with workstream
`M3-microbe`, experiment `M3E/test`, a split beginning `M3E/`, and a metric outside §2.1–§2.3; its review checks
this. Rows the lead writes about the look use the same workstream field.

## 3. Correspondence with the code
`testlook_ea.py` constants: `USED_METRICS = ("look_claimed", "predictions_sealed", "look_aborted")`;
`PRE_LOOK_METRICS = ("ids_frozen", "power_bounded", "label_pinned", "counts_only", "retracted")`;
`TEST_EXPERIMENTS = ("M3E/test", "microbe_ea_test")`; `SPLIT_PREFIXES = ("M3E/", "ea_england")`; `test_rows()` drops
superseded rows. Tests: `test_claim_is_exclusive_and_refuses_used_rows_but_not_setup_rows`,
`test_a_stray_pre_look_row_is_recoverable_by_a_superseding_retraction`,
`test_any_scoring_row_under_any_recognised_name_closes_the_window` in `tests/test_microbe_ea_testlook.py`. A change
to any of these constants is a change to this file's rule and needs file 04.
