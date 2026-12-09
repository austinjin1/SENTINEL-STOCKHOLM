# SENTINEL-Orbit round 3: verification of the O23 re-pin fix (assemble_atlas configuration check)

**Reviewer:** independent reviewer (AI-assisted).
**Opened:** 2026-12-08, 17:36 EST. **Completed:** 2026-12-08, 17:44 EST. Both times are from `date`.

**Authority:** lead note `docs/preregistration/orbit_round3_lead_note_o23_repin_20261208.md`, sha `42344268a40e…`, stamp row `046b9ae75b13`, written by the lead. It authorises one re-pin after the fix, on this verification.

**Under verification.** The verdict applies to exactly these bytes:

| File | sha256 | Replaces |
|---|---|---|
| `scripts/adhoc/orbit/orbit_r3_atlas_selection.py` | `dbfc0289ec722467d19700174472c79420713f40d705adbb1e7cdcceddd99ee3` | `326b5665…` |
| `tests/test_orbit_r3_atlas_selection.py` (26 tests) | `ccc86b26361459bc72cc7eef81a1b9d6e0a01ecc2f5ab5d58c9edc575c2c44a6` | `6117a646…` |
| `scripts/adhoc/orbit/orbit_r3_atlas_selection_pin.py` | `0385386798aa1168b4ca4b0a5fb8209d80f4aba0e5ac4d508f5f63ffe3994429` | `18bc27e7…` |

**Registry at 17:43 EST.**
- One pin row: `396e36480175` (22:34:04Z), for script `326b5665…`, citing `orbit_atlas_selection_k2_verify_20261208.md`.
- One run row: control row `96b17f3eec12` (22:34:38Z), stage kill.
- No result row. No output directory (`sentinel_runs/orbit/v3/` holds only `atlas/` and `comparators/`).

**How I checked.**
- I diffed against my own snapshots of the pinned bytes. M2's patch `diff_o23_assemble_fix_20261208.patch` (`ba9107bb…`) covers the same three files.
- Tests and mutations ran in a scratch copy of the repo, with an empty data root.
- The pin writer ran in dry-run against a scratch registry, under an audit hook that refuses writes outside the scratchpad.
- I read no validation value, no Atlas or comparator prediction file, and nothing under `test_looks/`.
- To list the classes that `torch.load` would import, I read only the pickle opcodes of the 9 Atlas `model.pt` files (module and class names). I did not unpickle them or read any values.

## Verdict: PASS. The re-pin may proceed.

| Check | Result |
|---|---|
| `assemble_atlas` implements exactly (i), (ii) and (iii) | **PASS** |
| Nothing else in the script changed | **PASS.** The only other change is the import closure, which grows by 4 files. |
| The pin writer's `--lead-note` | **PASS.** Two Low items. |
| The refused run read no label or validation value | **PASS**, confirmed from the code path |

## 1. The fix

### The cause

The cause is confirmed in the code.
- `scripts/train/orbitv3_atlas.py` l.71 runs `cfg.update({"unit": a.unit, "init": a.init})`.
- l.137 then writes `config_hash = AT.ARM.config_hash(cfg)`, which is the sha256 of the sorted JSON.
- So the 9 `network.json` hashes differ by construction.
- `AT.ARM` is `sentinel.models.orbit_v2.arm`, the same `config_hash` the fix imports.

### The diff from `326b5665`

There are exactly three hunks, all in `assemble_atlas` and its constants:
- `config_hash` is removed from `SAME`, and `NET_KEYS = ("unit", "init")` is added.
- The docstring changes.
- `assemble_atlas` imports `torch` and `orbit_v2.arm`, and loads each network's `model.pt` `["config"]`. That is the `cfg` that `save_network` stored (`atlas_train.py` l.190–194), the same dict the hash was computed on.

How the code maps onto the note:

| Note | Code |
|---|---|
| (i) the saved configuration, with its own unit and init, reproduces the recorded `config_hash` | `V2ARM.config_hash({**cfg, "unit": u, "init": i}) != meta["config_hash"]` raises |
| (ii) without unit and init, the configuration is identical across the 9 | `config_hash` of `cfg` minus `NET_KEYS` is compared with the first network's; any difference raises |
| (iii) a test refuses two networks that differ in any other key | `test_a_configuration_differing_in_any_other_key_is_refused`: u2i1 differs in one nested key and keeps a self-consistent hash, so only (ii) can refuse it |

- Every other check in `assemble_atlas` is unchanged: DONE, variant, unit, init and seed, smoke and selectable, targets, data build, prediction rows, key set, and alignment.
- Nothing outside `assemble_atlas` changed in the script.

### Tests

- **Baseline:** 26/26 new tests and 20/20 stamped `units.py` tests pass.
- **Mutations of the fix, all killed:**

| Mutation | Killed by |
|---|---|
| F1: (i) removed | the (i) test |
| F2: (ii) removed | the (iii) test |
| F3: (ii) also ignores another key (`v1`) | the (iii) test |
| F4: the original bug, `config_hash` back in `SAME` | the new "9 distinct hashes are one configuration" test, and 12 others |
| F5: (i) hashed with unit 0 and init 0 | 12 tests |

- The six earlier survivors (S8, S10, S12, S13, S13b, S13c) and S15–S17 are still killed. `_networks` now writes a `model.pt` per network, mirroring `orbitv3_atlas.py`.

### Import closure and code map

**The closure.** The fix imports `orbit_v2.arm`, so the static closure grows by 4 files:
- `sentinel/models/orbit_v2/arm.py` `542fcea5…`;
- `sentinel/models/orbit_v2/lakeset.py`;
- `sentinel/models/orbit/ssl.py`;
- `sentinel/core/seed.py`.

**The re-pin's code map.**
- It will hold 63 entries, against 59 before.
- No entry is removed, and no sha other than the script's changed.
- `units.py` is still `bd1c9ba3…`.
- My independent AST closure of the new script is contained in it.

**What `torch.load` would import.** Across all 9 `model.pt` files, the pickle references only:
- `collections.OrderedDict`;
- `torch.FloatStorage`;
- `torch._utils._rebuild_tensor_v2`.

`weights_only=False` therefore imports no repository module, and run-time coverage is unchanged.

## 2. The pin writer's `--lead-note`

**Code.**
- With run rows present and no `--lead-note`, it refuses, as before.
- A `--lead-note` path that does not exist is refused.
- With a note given, it records:
  - `lead_note: {path, sha256}`;
  - `run_rows_before_this_pin`, the ids of every `orbit_round3/atlas_selection` row.
- The new pin row supersedes the last pin, `prev[-1]`.

**Dry-run sandbox.** The scratch registry mirrored the real state: pin `396e36480175` and control row `96b17f3eec12`.

| Case | Result |
|---|---|
| run row, no note | refused: "…already has rows ['96b17f3eec12']: the pin must precede any run (a re-pin needs a lead note, --lead-note)" |
| run row, the lead note | builds the record: script `dbfc0289…`, 63 code files, `lead_note.sha256` = `42344268a40e…`, `run_rows_before_this_pin` = `['96b17f3eec12']`, previous pin `396e36480175`; nothing written |
| run row, a missing note file | refused |
| no run row, no note | builds the record, as a first pin |

**L-1 (Low). The note is not authenticated.**
- `--lead-note` accepts **any** existing file. My verify file was accepted as a "lead note".
- It does not check the file against a lead row of `orbit/prereg_snapshot`.
- It does not stop a second re-pin with the same note.
- The record names the file and its sha, so misuse would be visible.
- For this re-pin the note is genuine: row `046b9ae75b13`, written by the lead, maps it to `42344268a40e…`, which matches disk.
- A later version should do two things:
  - require the note's sha to equal a `written_by: lead` stamp row;
  - refuse a pin that cites a note another pin already cites.

## 3. The refused run read no label or validation value

**The pinned code path (`326b5665`, `main` for stage kill), in order:**
1. `require_pin`: reads the registry.
2. `require_code_map`: hashes the 59 mapped files.
3. `start_run`: writes control row `96b17f3eec12`.
4. `ST3.require_round3_stamp`: stamp documents and the registry.
5. `guard.load_freeze`:
   - the FREEZE, the candidate and the split;
   - the dev_v5 manifest, whose files are **byte-hashed** and not parsed;
   - the frozen-code hash and the track file.
6. `check_v1_reference`: the FREEZE's network names and blend, and the **sha256** of `val_row_preds.parquet`. The file is hashed and never parsed.
7. `assemble_atlas`: this is where the run refused.

M2's account matches this order.

**Inside the pinned `assemble_atlas`, per network in order u0i0, u0i1, …:**
1. the DONE file;
2. `network.json`;
3. the variant, unit, init and seed check, and the smoke and selectable check;
4. `np.load(preds.npz)`: `targets`, `kind`, `key` and the mixture arrays `w`, `mu`, `sg`;
5. only then the `SAME` comparison.

**So the run stopped like this:**
- u0i0 set the reference.
- At u0i1, `config_hash` differed and it raised.
- It had therefore read `network.json` and Atlas's own `preds.npz` for **u0i0 and u0i1** only.
- These are predictions. `orbitv3_atlas.py` saves no label in `preds.npz`: its `ys` are a NaN placeholder.

**What was not reached:**
- `PL.load_dev`, which reads the labels;
- `v1_predictions`, which reads v1's values;
- `kill_stage`, which computes the scores;
- every `print`, `run_dir` and `log_result` call.

**What the evidence shows.**
- The only `orbit_round3/atlas_selection` row is the control row.
- No `selection_*` output directory exists.
- The refusal message names a path and a key, and no number.
- **Conclusion:** no label was read, no validation score was computed, and nothing numeric was shown.

## Low and Info

**L-1.** The lead note is not authenticated (§2).

**L-2.** `torch.load(..., weights_only=False)` is not needed.
- All 9 checkpoints use only allowlisted classes, so `weights_only=True` would load them.
- It would also forbid a tampered checkpoint from running code at load.
- The checkpoint also carries the fit-cell `y_mean` / `y_std`. These are training-label standardisation constants, not validation values, and only `["config"]` is used.

**I-1. On the lead note's "no other change".**
- The selection script changes only in `assemble_atlas`.
- The pin writer's `--lead-note` is the mechanism the note itself requires ("M2 re-pins, citing this note"). The old writer refuses any pin after a run.
- The test changes are the note's item (iii), plus the `model.pt` fixture.

**I-2. After the re-pin.**
- The old pin `396e36480175` stays valid only for the old bytes `326b5665…`, which are no longer on disk.
- The new script needs the new pin, because `require_pin` matches its own sha.
- Control row `96b17f3eec12` stays in the record as the refused attempt.
- The fresh run writes its own control row.

## Evidence

All of it is in the reviewer's scratchpad: `/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/atlas/`.

| What | Files |
|---|---|
| Snapshots | `snap2/` (pinned), `snap3/` (fix) |
| Baseline | `baseline3.log` |
| Mutations | `mutate_atlas.py` (F1–F5), `mutation_results3.txt` |
| Closure and code map | `closure_v3.json`, `pinmap_v3.json` |
| Pin writer | `pinwriter_check2.py` |
