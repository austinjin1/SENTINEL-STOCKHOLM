# M2 SENTINEL-Orbit: lead note on the provenance of `sentinel/models/orbit_v2/units.py` (2026-12-08)

**What was found.** The independent review `docs/preregistration/reviews/orbit_atlas_selection_k2_review_20261208.md` found the following, and the lead confirmed each point on disk.
- The lead's arch-v2 stamp (row `51a841e48437`, 2026-11-10T23:59:11Z) pins `units.py` at sha256 `032ca5325b59…`.
- The file on disk is `bd1c9ba332b77f12…`, modified 2026-11-10 20:31:11 EST. That is about 92 minutes after the stamp.
- The committed version (git `0dfd3d2`, 2026-11-12) is the edited one. No copy of the stamped bytes survives in git or on disk.
- So the current functions cannot be shown byte-identical to the stamped ones.

**What the review verified.** The current `units.py` functions (`score`, `paired`, `kill_criterion`, `kill_stricter`, `units_all_better`) implement amendment §3.7, R-17 and R-18a as written.

## Ruling

- **The version in force.** `bd1c9ba332b77f12…` is the `units.py` in force for Atlas's §2.3 kill and K2, on the reviewer's verification.
- **The pin.** The O23 pin (review item R-2) records its sha256, and the selection script checks it before reading anything.
- **The disclosure.** Every Orbit round-2 or round-3 result computed with `units.py` after 2026-11-10 20:31 EST used this version, not the stamped bytes. The registered rows stand. Any write-up that cites them carries this disclosure.
- **The lesson.** Stamped files are now set read-only before stamping, which the stamp tool enforces since round 3. An edit like this one can no longer go unseen.
