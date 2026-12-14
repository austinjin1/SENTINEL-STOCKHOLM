# M2 SENTINEL-Orbit: provenance note for `scripts/train/orbitv2_units.py` (2026-12-09)

**Under:** lead rulings 07, O28 (row `22141bfb0b65`).

**The facts**, verified by the independent reviewer in `reviews/orbit_v2_units_provenance_verify_20261209.md`:
- The arch-v2 stamp map (`51a841e48437`) records `orbitv2_units.py` at `89dce201…`. That version is not recoverable: it is absent from all 4,478 git objects (unreachable ones included), from 123 copies on disk and from every archive of the window. The stamp row itself notes that the git commit was deferred.
- The file in force, `113e7d1c…`, was last written 2026-11-10 20:27 EST, 88 minutes after the stamp. Its inode change time shows it has not changed since. It computed rows `77cd2faf8442` (the A1 kill criterion) and `156efb5319a9` (v2 = A0).
- The reviewer verified that `113e7d1c…` implements the stamped text:
  - **§3.6:** the candidate set, the 0.05-point tie and the tie order A0, c3, c2, c1;
  - **§3.7 / R-18a:** the lowest-chl-a A1 configuration must beat the FROZEN v1 reference by at least 2 points on both chl-a and Secchi, on common `valxval_lake` rows;
  - **R-22:** mechanical rules on validation scores only, with no look file or protected row read.
  - All 404 rows lie in dev_v5m development cells.

**The ruling.** `113e7d1c…` is the version in force, as `bd1c9ba3…` is for `units.py` (note `64d95f656935`). Rows `77cd2faf8442` and `156efb5319a9` stand.

**Disclosure.** Both rows were computed after the v1 looks were scored. R-22 permits this: registered code, no discretion, no look result used. The M2S record states it.

**No change to these files before M2S/test.** Before any M2S run that uses `orbitv2_units.py` or `units.py`, M2 checks both hashes from command output.
