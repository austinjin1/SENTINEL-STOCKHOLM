# M5 SENTINEL-Biota, round 3: two registry rows written by a test (2026-12-09)

**Source.** The addendum_18 re-check, `reviews/bioassess_addendum18_recheck_20261208.md`, finding R18-1.

**The rows.**
- `6e47c0fede64` and `cfbaca1789d8`, experiment `bioassess_f/fdev_r3/memlm/memlm/d4`, target `ph__pm30d`.
- Values: −0.0993 and 1.0.
- Code pin: all `f`.

**Origin.** M5's repository test run at 19:26:25 EST appended them. The test `test_bioassess_f_memlm_fdev.py::test_choose_form_takes_the_stronger_form_by_its_own_score` calls `choose-form` without patching `log_result`, and addendum_18 made `choose-form` register its D-4 rows.

**Disposition.**
- Both rows are **test artefacts, not results**. Each is superseded by a lead row that cites this note, so current-only views drop them.
- No gate read them, and the real D-4 choice has not run.
- M5 patches `log_result` in that test before any further repository test run. M5 also adds a guard: a registry write whose code pin is all `f` is refused outside a test sandbox.
