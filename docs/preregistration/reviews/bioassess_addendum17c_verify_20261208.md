# Independent verification: M5 SENTINEL-Biota round 3, code-pin entry addendum_17c

**Date:** 2026-12-08, 18:36–18:38 EST (times from `date`).

**Reviewer:** the independent reviewer of `bioassess_addenda10_15_review_20261208.md` and
`bioassess_addenda17_17b_recheck_20261208.md`.
- Read-only: only this file was written.
- Tests and mutations ran in a scratch copy (`tree17c`) under the CPU rule.

**Entry:**
- sha256 `349730dc7265…`; row `b4a616a4ecde` (23:35:55Z); 233 files.
- `extra.files` equals the table, the code pin equals the entry's hash, `pre_review` is true, and every pin matches.
- It is addendum_17b plus **new files only**, so the French run under addendum_17b keeps its pin:
  - `scripts/eval/bioassess_r3_memlm_dia_probe.py`;
  - its registrar and its test;
  - the addendum_17b document.
- No file changed and none was removed.

## Verdict: **PASS**

**The probe is cost-only, for the lead's B7 ruling.**
- **Rows (lead rulings §2.3):**
  - `dia`: every labelled pool row with a diatom sample, diatom-only rows included;
  - `2a`: the rows that have both assemblages.
- **Features:** per modality, as `bioassess_f_memlm_fdev.prepare` builds them.
  - The D-4 form of the shares of the whole sample count, over the modality's taxa in ≥ 10 labelled training rows.
  - Two count descriptors.
- **Gates:** the fit guard holds, the design must be built from the codes file in force, and G4 is required (through
  `load_design`).
- **Run and records:** it runs one unit of the authors' runner, then writes one ledger entry and one registry row. The
  row's metric is `six_thread_job_hours_one_unit`, a cost, not a score.

**Test.**
- `test_bioassess_r3_a17c.py`: 1 passed.
- Two mutations were both caught:
  - `dia` without the diatom-only rows;
  - the count descriptors dropped.

**Info.** "No prediction stored" holds for `pred/`: nothing reaches a table. However, the authors' runner still writes its
unit output, with predictions for the cell's scored rows, under `fdev_r3/memlm_dia_probe/…`. The output is unscored, and
it belongs to a comparator, not the candidate, so B2 is not affected.
