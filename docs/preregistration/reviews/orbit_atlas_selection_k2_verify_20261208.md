# SENTINEL-Orbit round 3: verification of the R-1 to R-3 fixes to the Atlas §2.3 / K2 script (O23)

**Reviewer:** independent reviewer (AI-assisted).
**Opened:** 2026-12-08, 17:13 EST. **Completed:** 2026-12-08, 17:33 EST. Both times are from `date`.

**Verifies:** the fixes required by `docs/preregistration/reviews/orbit_atlas_selection_k2_review_20261208.md` (R-1 to R-3; L-1 to L-3), together with the lead's units.py ruling (`orbit_units_py_provenance_note_20261208.md`, row `64d95f656935`).

**Under verification.** The verdict applies to exactly these bytes:

| File | sha256 |
|---|---|
| `scripts/adhoc/orbit/orbit_r3_atlas_selection.py` | `326b56655e4f6e85795ea83194c52fa8c9d08a8c81bc31c623afeaf0e0afeb90` |
| `tests/test_orbit_r3_atlas_selection.py` (23 tests) | `6117a646df8d48dc9ab64e2732f9c7069164980ed41aa7ac5cec9e8f098fd3b7` |
| `scripts/adhoc/orbit/orbit_r3_atlas_selection_pin.py` | `18bc27e79b82713450f9bf43f5fb514725ac73632a76e395237b061ee828987b` |
| `sentinel/models/orbit_v2/units.py` (in force by ruling `64d95f656935`) | `bd1c9ba332b77f12747515a20cd175b3f5a0a223c11fa01b5cefa0acfb99cb8d` |

**State at 17:32 EST.** No row of `orbit_round3/atlas_selection` or `orbit_round3/atlas_selection_pin` exists. Nothing has run on real data.

**What I did not do.** I read no validation value, no Atlas or comparator prediction file, and nothing under `test_looks/`. I wrote no registry row.

**What I did.** Every check below ran in the scratchpad under an audit hook that refuses writes outside it.
- The script's own runs used a sandbox:
  - a scratch registry;
  - an empty runs root;
  - a data root holding only the 6 SRF and RSR files that the code map hashes.
- So no validation or test file was reachable.
- 4 threads, nice 15, one run at a time.

## Verdict: PASS. Ready to pin.

| Check (coordinator) | Result |
|---|---|
| The six surviving mutations now die | **PASS.** All 6 are killed by the new tests, and so are the optional S17 and S18. |
| The code map covers every file actually imported at run time | **PASS.** One dynamically loaded helper is outside the map; it cannot hide a change (I-1). |
| The control row precedes the first read, in both stages | **PASS** |
| The pin writer refuses once any run row exists | **PASS** |

**The diff since the review.** I checked it in full. It is limited to:
- R-2, R-3, L-1, L-2 and L-3 in the script;
- the code map and the provenance-note row in the pin writer;
- the new tests.

No rule, cell or selection logic changed.

**Low items.** Four wiring mutations of the new code survive the tests (L-1 below). The pinned bytes are correct on each of them, so none of this blocks the pin.

## 1. R-1: the six survivors

- **Baseline:** 23/23 new tests and 20/20 stamped `test_orbit_v2_units.py` tests pass.
- **Method:** the same scripted mutations as in the review, against the new test file.

| Mutation | Review | Now killed by |
|---|---|---|
| S8 K2: the last target decides | survived | `test_k2_one_endpoint_failing_fails_whichever_it_is` |
| S10 K2: `≤` instead of `<` | survived | `test_k2_a_tie_is_not_a_win` |
| S12 kill decided on chl-a only | survived | `test_kill_needs_both_endpoints_one_gaining_is_not_enough[chla]` |
| S13 kill threshold 1.0 | survived | `test_kill_threshold_is_two_points_inclusive[18.01-False]` |
| S13b kill threshold 3.0 | survived | `…[18.0-True]`, `…[17.5-True]` |
| S13c kill `> 2.0` | survived | `…[18.0-True]` |
| S17 smoke or non-selectable network allowed | survived | `test_a_smoke_or_non_selectable_network_is_refused[…]` (both cases) |
| S18 wrong v1 column | survived | `test_v1_predictions_read_the_sentinel_column` |

**Regression check.** Every other mutation from the review is still killed:
- S1–S7, the cell filter;
- S8b, S9, S10b, S11 and S14–S16;
- S19–S23.

The units-level mutations U1–U6 are now killed by the **new** tests as well as by the stamped tests.

## 2. R-2: the code map

### What the code does

**Pin writer.**
- It records `code_sha256` = `codepin.pin_map((script,))`: the script's static import closure plus codepin's fixed data files.
- That is 59 entries, with `units.py` = `bd1c9ba3…`.
- It also records the provenance note (row `64d95f656935`).

**Script.**
- `require_code_map` (l.460–471) runs right after `require_pin` (l.490–491).
- It recomputes the map and compares it with the pin's over the **union** of keys (l.468).
- So a changed sha, a missing file and an extra file are all refused.

### Coverage

**Static.** My own AST closure (module- and function-level imports, relative imports, package `__init__`s, written without the project's closure tool) gives 51 Python files.
- Every one of them is in the pin's map.
- The other 8 map entries are data files:
  - `orbit_round3_srf_landsat.json`;
  - `orbit_testL_ids_20261207.txt` (keys only);
  - the GLORIA SRF table;
  - the USGS RSR manifest and its 4 tables.

**At run time.** Both stages were run under an audit `exec` hook in the sandbox, up to their first data read.
- 44 repository Python files executed.
- All but one are in the map: `scripts/eval/orbit_look_closure.py` (I-1).

**Dynamic imports in deeper code.** I grepped the whole closure for `importlib`, `spec_from_file_location`, `__import__`, `exec(`, `pickle`, `torch.load` and `allow_pickle`. Only three hits are dynamic, and none brings a repository module into the scored path:
- `guard`'s `find_spec` looks up third-party distributions.
- `orbit_v2/train.run_epochs_ema`'s `torch.load` is training resume, which this script never calls.
- `codepin`'s load of the closure tool is I-1.

### Enforcement on the real script

In the sandbox, a pin whose map differed from disk was refused in **both** stages, before the control row and before any read. Zero control rows were written in each case. The three cases tested:
- `units.py` sha changed;
- `orbit_v3/srf.py` missing from the map;
- an extra file in the map.

## 3. R-3: control row first, every run registered

**What the code does.**
- `main` makes these calls, in this order:
  1. the script's own sha;
  2. `require_pin` (l.490);
  3. `require_code_map` (l.491);
  4. `start_run` (l.492), which writes one `run_started` row with the stage, script sha, pin row and code map.
- Only then does either stage import its loaders, check the round-3 stamp and read anything.
- `--register` is gone. Both stages register unconditionally (l.525, l.574).

**The sandbox run.** Real script, valid pin, stamp rows copied from the registry, empty data and runs roots. In each stage exactly one `run_started` row was written. The only files opened before it were:
- the registry, for the pin lookup;
- the 59 code-map files.

| Stage | First reads after the control row | Where it stopped |
|---|---|---|
| kill | the round-3 stamp documents, `FREEZE_orbit.json`, the candidate, then the dev_v5 data manifest | the manifest is missing, so it stopped there |
| k2 | the stamp documents, then `orbit/cache/dev_v5/table.parquet` | stopped there |

## 4. The pin writer refuses once a run exists

Run in a dry-run sandbox against a scratch registry:

| Registry contents | Result |
|---|---|
| a `run_started` row | refused: "orbit_round3/atlas_selection already has rows ['r1']: the pin must precede any run" |
| a result row (`k2_passed`) | refused the same way |
| only a previous pin row | builds the record: script `326b5665…`, 59 code files, `units.py` `bd1c9ba3…`, rulings rows `16fcea711795`, `e6d6953279ed`, `64d95f656935`; nothing written |

## 5. L-1 to L-3

**L-1. The v1 reference is checked.** `check_v1_reference` (l.150) asserts three things:
- the FREEZE names the 5 networks of row `903323f1393c`'s argv;
- there is no blend;
- `val_row_preds.parquet` has sha256 `3f39332e…`. This equals the file on disk, dated 2026-11-12 10:58, the time of the compare run.

**L-2.** K2 refuses if any labelled row of the cell lacks a unit or comparator prediction (l.289).

**L-3.** These are recorded:
- the sha256 of the 9 networks' prediction files;
- the sha256 of every used member file (both halves of a per-sensor composite);
- each 9-seed bag's prediction hash.

**Tests.** L-1's sha check and L-2 are killed under mutation (L1b, L2a).

## Low and Info

**L-1 (Low). Four wiring mutations of the new code survive the 23 tests.**

| Mutation | Why it survives |
|---|---|
| R2a: `main` skips `require_code_map` | the control-row test stubs that function |
| R2b: the map is compared on shared keys only | the test changes a value, never the key set |
| R3b: the kill stage skips registration | no test drives `main` to the end |
| L1a: `main` skips `check_v1_reference` | the control-row test stubs it |

- The pinned bytes are correct on all four:
  - l.491;
  - l.468, where the union semantics were shown on the real script in §2;
  - l.525;
  - l.506.
- After the pin, any edit needs a new pin and review anyway. Add these tests in any later version.

**I-1. `orbit_look_closure.py` is outside the map.**
- `codepin` loads `scripts/eval/orbit_look_closure.py` with `spec_from_file_location` to list the closure. It executes at run time but is not in the map.
- It cannot hide a change to a mapped file:
  - it returns file *names* only;
  - `codepin` computes the hashes itself;
  - the comparison is over the union of keys.
- A modified tool can therefore only cause a refusal.
- It is also one of the 58 frozen v1 files.
- Adding it to the map would be tidy; it is not needed.

**I-2. Reads before the control row.**
- Before the control row, a run reads only:
  - its own file;
  - the registry;
  - the 59 mapped files, hashed.
- Among those is the Test-L id list (keys only), which every round-3 code pin hashes.
- No label or prediction value is read before the row.

**I-3. Third-party packages are not in the code map.**
- K2's 9-seed GBM refit depends on them.
- Recording `guard.verify_environment`-style versions in the run's extra would make a re-run fully reproducible.
- This is optional.

## Evidence

All of it is in the reviewer's scratchpad: `/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/atlas/`.

| What | Files |
|---|---|
| Snapshot of the verified files | `snap2/` |
| Baseline | `baseline2.log` |
| Mutations | `mutate_atlas.py`, `mutation_results2.txt` |
| Independent closure | `closure_ast.py`, `closure_new.json` |
| The pin's map, recomputed | `pinmap_now.json` |
| Run-time imports and ordering | `runtime_check.py`, `runtime_check_out.json` |
| Code-map enforcement | `codemap_enforce.py` |
| Pin writer | `pinwriter_check.py` |
