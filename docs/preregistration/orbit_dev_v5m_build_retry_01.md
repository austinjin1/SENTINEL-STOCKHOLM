# SENTINEL-Orbit (M2) — G-07 retry ruling 01: the dev_v5m build spent on 2026-11-12

Written by the campaign lead, 2026-11-13 00:31 EST (time from `date` in the same command). Issued under **G-07**
of `docs/preregistration/orbit_arch_v2_gate_lead_rulings.md` (sha256
`05c76481f715e670e768f6cd8e34f3817b62792200d308b02d0ce6c1120cc8e6`, 0444), which requires that recovery from a
failure after the build row is appended be authorised by a lead-written 0444 ruling naming the failed build row,
the failure and the fix, together with a new lead gate row citing both. This is that ruling. It does **not**
itself open a build: the new gate row follows the fix and the lead's verification of it.


## 1. The spent build

Build row **`f6557d5037b4`**, registered 2026-11-12 at 17:30:40 under gate row **`1cf72ffc94ad`**, before the
first value read, as the design requires. The run died at 17:40:52. **Builds spent: 1 of 3.** That is the figure
that gets reported — builds spent, not builds succeeded — and it appears in the data section of any write-up that
reports a dev_v5m number.


State on disk, verified by the lead: **no `dev_v5m` cache exists**, no pin was written, and no partial artefact
remains. `DM.write` runs every check before the first file, so the failure occurred before anything was written;
the pin had been prepared in memory only, which is the L-03 behaviour working as designed. The build read
development values only — protected rows were removed by keys long before — and the failure is in a geometry
check, not in a data path. **No protected row entered anything.**


## 2. The failure, verified by the lead in the code rather than taken from the report

`devm.check_context` enforces the 100 m centring rule for non-lake context chips by calling `CX._dist_m(lon_rows,
lat_rows, lon_chips, lat_chips)` with **vector** row coordinates — 23,931 of them on this build. But
`context._dist_m` treats its first pair as a **single origin**: its body is `T._unit_xyz(lon, lat) -
T._unit_xyz([lon0], [lat0])`, and wrapping an array in a list makes `np.asarray([arr])` two-dimensional, so
`_unit_xyz` column-stacks three (1, 23931) arrays into **(1, 71793)** against the chips' **(71793, 3)**. Hence
`ValueError: operands could not be broadcast together with shapes (23931,3) (1,71793)`.


The generator of this file reproduced both shapes from the live `_unit_xyz` before writing, so this ruling does
not rest on the traceback alone. It also asserted that `_dist_m` is still in its defective form on disk — a ruling
must not describe a defect that has already been quietly fixed.


**Why no test caught it.** The expression is correct whenever exactly one non-lake (row, chip) pair exists, which
is precisely what the synthetic fixture contains. Every caller other than `check_context` passes a scalar origin,
so the vectorised path had never been exercised with more than one element until the first real build. This is the
**third instance today** of one class: *a one-element fixture proves nothing about a vectorised expression.* The
others were an ordering test defined twice under one name so its assertions never ran, and a parse whose error
path printed a protected value and which no test guarded.


## 3. The fix, approved

In `context._dist_m`, apply `np.atleast_1d` to **both** pairs: `T._unit_xyz(np.atleast_1d(lon),
np.atleast_1d(lat)) - T._unit_xyz(np.atleast_1d(lon0), np.atleast_1d(lat0))`. The lead verified both branches
numerically before approving: a scalar origin still yields (N, 3) − (1, 3), which broadcasts exactly as before, so
**every existing caller is behaviourally identical**; and a vector origin yields (N, 3) − (N, 3), which is the
pairwise comparison `check_context` intends, since `r[nl]` and `c[nl]` are aligned index arrays and each non-lake
row is to be checked against its own context chip.


The fix goes in `_dist_m`, not in `check_context`, because that is where the asymmetry lives: a helper named for a
distance between coordinate sets should not silently require one of them to be a single point.


**Conditions, all binding:**

(a) **The missing test is required, not optional:** `check_context` exercised with **many** non-lake rows, which
fails on the unfixed code and passes after. Demonstrate both and quote the output. A fix to a defect that a one-
element fixture hid is worthless without a many-element test.

(b) A second test asserting that a **scalar-origin** call is unchanged — same values, not merely the same shape —
so the claim that existing callers are unaffected is guarded rather than asserted.

(c) No other change rides along. `_dist_m` and its test are the whole diff; if anything else needs touching, it
comes back to the lead first.

(d) The lead reads the diff and re-verifies the six reviewed hashes before the new gate row, as with the first
gate row.


## 4. What this ruling releases, and what it does not

It authorises **one** retry of the dev_v5m build, after the fix and after the lead's new gate row, which will cite
this ruling and name `f6557d5037b4` in its `releases_build_rows`. It releases nothing else: no comparator member
fitted on real rows, no claim, no look, no freeze.

Under G-07 the cap is **two retries in total**, so one remains after this. A third failure ends the dev_v5m route
for this round. The build row, once appended, is never deleted or edited; `f6557d5037b4` stands in the registry as
a spent build and is cited in the retry gate row.


## 5. A correction the workstream made against itself, recorded because it is right

The workstream ran a free keys-mode pre-flight before spending the build and described it as covering "almost the
whole path". It could not have caught this failure: `check_context` runs inside `DM.write`, which keys mode never
reaches. The pre-flight was still the right decision — it cost nothing, it validated a long stretch of the real
path on real data, and it would have caught a whole class of failure — but the protection claimed for it was
thinner than the words suggested, and the workstream said so before the lead could. The pre-flight stays in the
procedure with that correction attached.


## 6. Hashes at the time of this ruling

| file | sha256 (pre-fix) |
|---|---|
| `sentinel/models/orbit_v2/context.py` | `c4ebf0ff2d12b7bd443cc1966bb4ceb7492eb110b638a8dc0d96627c22f41d82` |
| `sentinel/models/orbit_v2/devm.py` | `d2b11a5aee92b2ee0280ab035dfa429ee93ec90912ad78252906f9c5ae5aed69` |
| `sentinel/models/orbit_v2/targets.py` | `99495fa790a193cef5957a52f00ec7d667ee235abfe3a054bcc79ec59cbe6ed9` |

Registry at the time of writing, scanned on the parsed `experiment` field over 85907 rows: exactly one
`orbit_arch_v2/dev_v5m_build` row (`f6557d5037b4`), exactly one `orbit_arch_v2/dev_v5m_build_gate` row
(`1cf72ffc94ad`), and zero `orbit_arch_v2/dev_v5m_build_retry` rows.

