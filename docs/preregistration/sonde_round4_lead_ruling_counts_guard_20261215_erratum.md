# Erratum to the lead ruling on the counts-guard defects (stamp row `13a381d9c627`), 2026-12-15

**The ruling's F1 premise is stated imprecisely, and the lead's own spot-check was misled by its own wording.**

F1 reads: "`newsite_guard.content_sha256` lists all three tier directories ... **Those directories are mode 0300**".
The tier directories are **not** 0300. The lead checked them and found `dv`, `daily_iv` and `hourly` all at **775**,
and for a moment read M1's premise as false.

**The 0300 directories are the `sites/` subdirectories inside each tier**, which hold the per-site files:

| Path | Mode |
|---|---|
| `processed/sonde_newsites/dv` | 775 |
| `processed/sonde_newsites/daily_iv` | 775 |
| `processed/sonde_newsites/hourly` | 775 |
| `processed/sonde_newsites/dv/sites` | **300** |
| `processed/sonde_newsites/daily_iv/sites` | **300** |
| `processed/sonde_newsites/hourly/sites` | **300** |

**M1's premise is correct and F1 stands unchanged.** Only the lead's description of which directories carry the mode
was wrong. Every ruling in rows 1 to 4 of that document holds.

## The mechanism, demonstrated rather than asserted

The lead ran it on `hourly/sites`:

- `glob.glob(path + "/*")` → **0 results, no exception raised**;
- `os.listdir(path)` → **`PermissionError`**;
- `os.access(path, R_OK)` → **False**; `os.access(path, X_OK)` → **True**.

So the trap is exactly as F1 describes and is worse than a refusal: **the enumerating call that a content hash would
use returns an empty list silently, where the call that would have raised is the one nobody writes.** `X_OK` without
`R_OK` is also precisely why M1's by-name `os.stat` snapshot works where any listing cannot — a file can be reached
by name, and the directory cannot be enumerated. That is the ruling's remedy resting on the right property.

## Lesson

The lead wrote "those directories" where the antecedent was a different set of directories from the ones that carry
the mode, then checked the antecedent and nearly concluded a correct finding was false. **State which path carries a
permission, not which collection it belongs to** — and when a spot-check appears to refute a collaborator's premise,
check whether the check addressed the same object before doubting the premise. That is the same fault as the
D-PLANREF denominator, in a filesystem rather than a registry: the lead measured a different population from the one
the claim was about.
