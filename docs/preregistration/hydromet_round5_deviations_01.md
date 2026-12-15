# M6 SENTINEL-Hydro, round 5: deviations entry 01 — freeze-glob membership (2026-12-15)

**Written** 2026-12-15 by the M6 workstream agent (AI-assisted), under lead determination **`7fddec3997e3`**
(assert non-membership against every freeze glob before creating any file) and lead ruling 01 (row `3c3be2d39ad5`).

Two items. **D-1 is mine and is remediated. D-2 is pre-existing, is not round 5's doing, and needs a lead
determination.**

---

## D-1. Four round-5 development scripts were created inside M6's own freeze glob. Moved; hash restored

**What happened.** D1–D4 were written as `scripts/eval/hydromet_r5_{headroom,confounds,attr_screen,d4_controls}.py`.
`sentinel/models/hydromet/guard.py` declares

```
FROZEN_GLOBS = ("sentinel/models/hydromet/*.py", "configs/hydromet/*.yaml", "scripts/train/hydromet_*.py",
                "scripts/eval/hydromet_*.py", "docs/preregistration/hydromet_protocol.md")
```

with the comment "Globs are expanded at hash time, so an added file also changes the hash." **All four files matched
`scripts/eval/hydromet_*.py`.** This is M3's incident of the same night, in M6, and with the same root cause: the
paths were chosen without checking them against the glob tuple at all.

**Measurement, before and after** (`sentinel.hydromet_sota.r5.freeze_globs.scoring_hashes()`):

| | `hydromet.guard.scoring_code_sha256()` | frozen file count |
|---|---|---|
| With the four files in `scripts/eval/` | `61a360336fd869771574dca19675419d2fb366806f3c8ae5ae8f9a923f51d96b` | 98 |
| **After moving them to `scripts/eval/hydromet_r5/`** | `c65abc5129809aaacfb745a585a8ae20f3af88ebcfafe28418fe123abb2aab5e` | 94 |

The second value is exactly the hash computed independently beforehand with the four files excluded, so **round 5's
contribution to the drift is fully reverted.**

**Of the eleven reachable `scoring_code_sha256()` functions, exactly one moved** — `hydromet.guard`. The other ten
(Orbit v1/v2/v3, Microbe, Microbe-EA, Lite, BioAssess F and X, TroutRefuge, TapRisk) are byte-identical before and
after, so no other workstream's freeze was touched at any point.

**The move preserves provenance.** All four sha256s are unchanged by it:

| File (now under `scripts/eval/hydromet_r5/`) | sha256 |
|---|---|
| `headroom.py` | `95c53fbafcd69dea61890484e01ed5c9f734e12c561658c6cc116eb135fd6220` |
| `confounds.py` | `1af45cf4ef2bee7b9e81488d11eecf0c6ba36bd3dc4d3596527aa23c38a4e46c` |
| `attr_screen.py` | `70cc8594cf1d1c0fd4e2eb397101971114337c6b1dce3fdd1aefd6e761353a20` |
| `d4_controls.py` | `ae01fc3b6c08aec01d64dabd91db41d6b67444a34a289aefd52e7599303c2674` |

So code-pin entries v1 and v2, which list these files at their **old** paths with these **same** sha256s, still
identify the exact bytes that produced the D1–D4 records; only the path has changed. Consequence to note plainly:
`verify_entry()` on v1 or v2 now fails on a missing path. Both are superseded by v3, which lists the new paths, and
neither is used again. The England schema lock was produced under v1 and is unaffected — it is 0444, registered
(row `036e8c2c29ed`), and is never rewritten.

**One stale reference, left deliberately.** `scripts/data/hydromet_r5_ea_schema_lock.py` loads
`scripts/eval/hydromet_r5_attr_screen.py` by path to read its `EXTRA` column list. That path no longer exists. The
script is pinned in v1, has run once, and writes a lock that is never overwritten, so it is **not edited** — editing a
pinned script that a completed run used is the larger sin. The bytes it loaded are identified by sha256
`70cc8594…` above, so the lock's provenance remains checkable. A future re-derivation must use the new path.

**Remediation and the guard.** `sentinel/hydromet_sota/r5/freeze_globs.py` discovers **every** glob tuple of **every**
workstream (11 sources, 54 globs) by reading the attribute off each module rather than copying a list, and
`assert_outside_every_freeze()` tests each candidate path against each glob individually.
`tests/test_hydromet_r5_freeze_isolation.py` (12 tests, all passing) asserts the property for every round-5 file and
carries positive controls — including **M3's actual incident path** `scripts/train/microbe_r4_dev.py`, which the
matcher must catch — plus a negative control proving that `*` does not cross a separator, which is the only reason
the subdirectory remedy works at all.

---

## D-2. **Pre-existing: the v1 freeze's `scoring_code_sha256()` has not reproduced since round 3. For the lead**

**This is not round 5's doing and round 5 has not remedied it.** It was found while measuring D-1 and is reported
because it is M6's own freeze.

`docs/preregistration/FREEZE_hydromet.json` (status `FROZEN`, created 2026-11-09, carries a spent `test_look`)
records `scoring_code_sha256` `5bd7d3292a29aa9beb46cd1da5e480ca58b3856eeb909dd7fd43b0e3561fd60b` over
**46** `frozen_files`. The handoff is explicit that this must not move: *"Do NOT edit the 46 frozen files (track R
must share the code hash `5bd7d329…`)"* and *"`configs/hydromet/*`, `scripts/*/hydromet_*.py` — the frozen code hash
must stay `5bd7d329…` for the track-R freeze"* (`docs/handoff/M6-hydromet.md`).

**Operationally, re-verification is blocked right now:**

```
load_freeze(check_code=True)  ->  ProtectedDataError: scoring code changed since the freeze
```

**But the look is NOT unprovable, and the distinction is the whole of this item.** Hashing the freeze's own
enumerated `frozen_files` list, in the same manner, reproduces the recorded hash **exactly**:

| Computation | Result |
|---|---|
| Hash over **only the 46 enumerated** frozen files | `5bd7d329…fd60b` — **reproduces** |
| `scoring_code_sha256()`, which **re-expands** the globs over 94 files | `c65abc51…` — does not |

**Diff against the freeze's enumeration: 48 added, 0 modified, 0 missing.** Every one of the original 46 is present
and byte-identical. The 48 additions are all round-3 and round-4 development scripts that matched the globs:

| Added | Count |
|---|---|
| `scripts/eval/hydromet_r3_*.py` | 29 |
| `scripts/train/hydromet_r3_*.py` | 11 |
| `scripts/eval/hydromet_r4_*.py` | 4 |
| `scripts/train/hydromet_r4_*.py` | 4 |

**So no scored prediction is in question.** The drift is purely additive: the code that produced the v1 test look is
bit-identical to the code the look names, and that can be demonstrated from the freeze's own record. What has been
lost is only the ability to demonstrate it with a bare `scoring_code_sha256()` call, because that call re-expands a
glob over a directory the project has kept adding development scripts to for two rounds.

**Round 5 has deliberately NOT remedied it.** Moving the 48 files would break round-4 code-pin entries v1–v10 (0444)
and the round-4 dev log and closing record, which cite them by path; that is a cross-round change and the lead's call,
not a workstream's. **Options for the determination**, stated neutrally:

1. **Pin the enumeration rather than the glob** for verification — have `load_freeze(check_code=True)` compare against
   the hash of the freeze's recorded `frozen_files`, which reproduces today. Narrowest change; makes the guarantee
   match what the freeze actually records; does not touch any round-3/4 path.
2. **Narrow the globs** to exclude per-round development scripts (for example `scripts/eval/hydromet_r[0-9]_*.py`),
   and re-record the freeze hash under a stamped erratum. Changes a frozen quantity, so it needs the erratum.
3. **Move the 48 files** into per-round subdirectories as round 5 did, and re-record. Most invasive; breaks the
   round-4 pins.
4. **Record the drift as known and accepted**, with re-verification performed via the enumeration by hand.

M6's recommendation is **(1)**, because it is the only option that changes no frozen number and no existing path, and
because the measurement above shows the enumeration is already sufficient.

### D-2 RULED (2026-12-15, erratum row `e8c2c99778e4`): verify against the enumeration

**Option (1) is adopted, cross-workstream.** A freeze is verified against its recorded `frozen_files` enumeration; a
glob is a convenience for *building* that list, and re-expanding it at verification time asks a changing source tree
what the frozen set was. **Divergence between the enumeration and a fresh expansion is reported as a finding, not
raised as a failure.** Moving the 48 files is refused, and the glob comment in `guard.py` stays as written: it is true
of hashing, and it is the warning that makes the hazard visible.

**A consequence the ruling did not anticipate, measured and reported here.** The fix cannot be applied where the
defect is. `sentinel/models/hydromet/guard.py` is **itself one of the 46 files the freeze enumerates**, so editing it
changes the bytes of an enumerated file and the enumeration stops reproducing `5bd7d329…` — destroying the only proof
that currently works. This is not peculiar to M6. Measured 2026-12-15, **every** workstream's verifier sits inside its
own freeze globs:

| Verifier | Inside its own globs |
|---|---|
| `sentinel/models/hydromet/guard.py` | yes (`sentinel/models/hydromet/*.py`) |
| `sentinel/models/orbit/guard.py` | yes |
| `sentinel/models/lite/guard.py` | yes |
| `sentinel/models/microbe/testlook.py` | yes |
| `sentinel/models/microbe/testlook_ea.py` | yes |
| `sentinel/models/orbit_v2/looks.py` | yes |
| `sentinel/models/orbit_v3/looks_l.py` | yes |

**So no workstream can implement this ruling in place**, and a workstream that tries will silently break its own
freeze while believing it is repairing the verification. The verifier must live outside every frozen set.

**M6's implementation**, written workstream-agnostically so the others need not each write their own:
`sentinel/hydromet_sota/r5/freeze_verify.py` (outside all 54 globs) with
`tests/test_hydromet_r5_freeze_verify.py` (8 tests). `verify_by_enumeration()` recomputes the hash over the freeze's
own list; `expansion_divergence()` reports the glob delta as a finding; `report()` returns both and keeps them apart.
Positive controls prove verification *can* fail — a modified enumerated file fails, a deleted one fails and is named —
and a negative control proves an added file does **not** disturb it, which is the behaviour the ruling requires.

Live result for M6:

```
verdict: VERIFIED by enumeration; glob expansion diverges (finding only)
  verification: 46 enumerated, recomputed 5bd7d329...fd60b == recorded, 0 missing
  divergence:   46 recorded -> 94 expanded now, 48 added, 0 gone  [finding, not failure]
```

`guard.py` is **not** edited, so the enumeration continues to reproduce. A further note for whichever option is
chosen: the same additive-drift risk applies to every workstream whose globs cover a shared scripts directory, and
the matcher in `freeze_globs.py` will enumerate those for whoever wants to check.

---

## D-3. Round-5 D1–D4 ran in the WRONG conda environment, and that corrects my TabPFN report

**The environment.** `docs/platform.md`, `docs/CONTRIBUTING_V2.md` and `README.md` all name
`/home/bcheng/miniconda3/envs/sentinel2/bin/python` (3.11, torch 2.7.1+cu118) as the project environment. **D1–D4
and the England schema read all ran under `base`** (python 3.13.2), which I never checked. It was found when the
R5-S arm failed with `ModuleNotFoundError: No module named 'lightgbm'`: `base` has numpy, torch and pyarrow but no
LightGBM, so the GBM path cannot run there at all.

**Does it invalidate D1–D4?** No, and this is measured rather than asserted: D1 reproduced all nine registered K2
J_T values to 1e-9, and D4 reproduced D3's `base40` and `expanded` figures to all 16 significant figures. Those are
exactly the checks that would have caught a numerics difference between environments. The D1–D4 records stand. All
round-5 work from the R5-S arm onward runs under `sentinel2`.

**The correction this forces to M6's TabPFN report.** M6 told the lead that the `tabpfn` package "is **not
installed**, which is the only reason those paths cannot run today". **That was measured in `base` and is wrong for
the project environment.** Measured across all 13 conda environments, 2026-12-15:

| Environment | `tabpfn` |
|---|---|
| `base` (where M6 wrongly measured) | absent |
| **`sentinel2`** (the project env) | **files PRESENT**; `import tabpfn` raises `ImportError: cannot import name '_is_pandas_df' from 'sklearn.utils.validation'` |
| **`sentinel2-live`** | same: present, import raises |
| **`tabpfn_r3`** | **present and importing cleanly: tabpfn 10.2.0** |
| the other nine | absent |

Three things follow, and the first is the one that changes the risk.

1. **In the project environment the quarantine does not rest on absence.** The package is installed; `import tabpfn`
   fails only because `sentinel2`'s scikit-learn is newer than the version that build expects — `pyproject.toml`
   itself notes tabpfn is installed `--no-deps` against a `scikit-learn<1.7` requirement. So the quarantined call
   paths are held shut by an **accidental dependency incompatibility**, which an sklearn pin change would undo
   silently. That is a materially weaker guarantee than the one M6 reported.
2. **`tabpfn_r3` has a working tabpfn 10.2.0.** `requirements-v2.txt` pinned `tabpfn==2.2.1` with the explicit note
   "v2.5+ is non-commercial — do not use". A v10 install is far past that line, so this is a **licensing** matter as
   well as a ruling matter, and it sits outside the repository where no code scan would ever find it.
3. **Removing the dependency declarations does not uninstall anything.** Tonight's removal from `pyproject.toml` and
   `requirements-v2.txt` stops a *future* `pip install` re-arming the paths; it does nothing about the three
   environments that already have the package.

**The guard test is corrected accordingly.** `tests/test_no_tabpfn_repo_wide.py` reported "tabpfn importable in this
environment: False", which was true of the interpreter running pytest and misleading about the project. It now
reports, for every discoverable environment, whether the files are present and whether the import succeeds, and it
keeps those two facts apart — presence is the quarantine's real surface, importability is only today's accident.

**Not remediated here, and for the lead:** whether tabpfn should be uninstalled from `sentinel2`, `sentinel2-live`
and `tabpfn_r3`. That is an environment change affecting M3, M4, M5 and M7, not an M6 decision.

## Records

| Item | Location |
|---|---|
| This entry | `docs/preregistration/hydromet_round5_deviations_01.md`, 0664 |
| Glob checker | `sentinel/hydromet_sota/r5/freeze_globs.py` |
| Guard test | `tests/test_hydromet_r5_freeze_isolation.py` (12 tests) |
| Lead determination | row `7fddec3997e3` |
| Lead ruling 01 | `docs/preregistration/hydromet_round5_lead_ruling_01_20261215.md`, row `3c3be2d39ad5` |
