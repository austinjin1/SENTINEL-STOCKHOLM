# Shared-code freeze for M2's v1 look (lead, 2026-12-07)

**What is frozen.** The regenerated M2 v1 freeze candidate (`orbit_freeze_candidate.json` `23d9d5c4…`; scoring code
`8d253294…`, recomputed by the lead) now hashes its look's **full runtime import closure** (part 2, E2). That closure
includes these 25 shared files, which no workstream owns. They are **0444 from 2026-12-07** until `M2/test` and
`M2U/test` are sealed:

| Area | Files |
|---|---|
| Package roots | `sentinel/__init__.py`, `sentinel/events/__init__.py`, `sentinel/models/__init__.py` |
| `sentinel/core` | `__init__.py`, `gpu.py`, `manifest.py`, `paths.py`, `registry.py` |
| `sentinel/data` | `__init__.py`, `chips.py`, `matchups.py`, `sonde_splits.py` |
| `sentinel/data/sources` | `__init__.py`, `hydrolakes.py`, `stac.py` |
| `sentinel/eval` | `__init__.py`, `bootstrap.py`, `early_warning.py`, `events.py`, `ew_scoring.py`, `hazards.py`, `metrics.py`, `splits.py` |
| `sentinel/models/sonde` | `__init__.py`, `guard.py` |

**Why.** A change to any of them before the seal would refuse or void M2's look.

**The rule until the seal.** No edit to any of these files, by any workstream or by the lead. A needed change waits,
or goes into a **new** module. Changes that are deferred until after the seal:
- the W8 sign-enforcement fix for `holm_reject`;
- the `hazards.py` and W4 `snapshot_code()` items;
- any registry change.

**After the seal.** The lead lifts the freeze with a dated record.
