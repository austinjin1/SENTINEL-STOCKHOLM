# SENTINEL-Orbit: verification of the v2 arm base blocks, code pin and queue (before the first v2 network)

**Reviewer:** independent reviewer (AI-assisted).
**Opened:** 2026-12-08, 17:53 EST. **Completed:** 2026-12-08, 18:01 EST. Both times are from `date`.

**Under verification.** The verdict applies to exactly these bytes:

| File | sha256 |
|---|---|
| `configs/orbit_v2/a0.yaml` | `0acd6e7ccea8158c296ddb9c062d94a1dc24f45b97086c0fe82cd6a65b332f7a` |
| `configs/orbit_v2/a1_c1.yaml` | `9fa65fb22cb2a7faecb0ff7615796f3f6ba79d486b719d0ad8942cd54451f1eb` |
| `configs/orbit_v2/a1_c2.yaml` | `7c0c129b76f244be5a8aeb90637f4f5f9b0b4f939375af7c4188741db1963e9f` |
| `configs/orbit_v2/a1_c3.yaml` | `afce76e417a2d79d439d8d8e3b321a04e121ecf29ec86898e5bff4414aadb9d5` |
| `scripts/train/orbitv2_arm_queue.py` | `e79f0d16bd86f28f2f58442e74d3e450effef1eef44edafdfe9f7be680f2255f` |
| `scripts/adhoc/orbit/orbit_r3_code_pin.py` | `62ea4a56350046261d526507b9932fe9c2e38b79c59cd0282fc04f028eaf2edb` |
| `scripts/train/orbitv2_arm.py` (unchanged, pinned) | `84da707881f314153ef36687f21545da0d802f9ded614e0fa86644a2d4aa5035` |

**The code pin:** row `e96cd6320937` (22:54:45Z), 76 files. It supersedes `25de586cecbc`.

**State.** Nothing is launched: there is no `orbitv2_arm.py` process, and `sentinel_runs/orbit/v2/` holds only `comparators/` and `pretrain/`.

**What I did not do.** I read no validation value and no network file. I wrote no registry row.

## Verdict: PASS on all five checks. One fix is required before launch (R-1).

| Check | Result |
|---|---|
| (1) Each base block equals `atlas.yaml`'s, and nothing else in the arm files changed | **PASS** |
| (2) `ARM.check_selection` (R-19 / R-02) accepts the block, and a real run refuses while any field is empty | **PASS**. An empty `set` is not refused (L-1). |
| (3) The queue copy is outside the frozen globs, with claim files, exit-75 resume, ≤ 2 h segments, 4 threads, GPUs 0, 1, 3–7 and never 2, and order a0, c3, c2, c1 | **PASS** |
| (4) The pin covers the arm files and the queues, and the pin logic is otherwise unchanged | **PASS** on coverage. Nothing enforces the pin at run time (R-1). |
| (5) Training reads dev_v5m only: no validation label and no test row | **PASS** |

## (1) The base blocks

**Against `92e528c`.** In each of the four files, exactly the 6 `null` / `[]` base lines are replaced by the 7-line block. Including `base:`, that is "7 lines became 8".
- `config_file: configs/orbit/satwq.yaml`.
- `config_sha256: 3d1bda14…`.
- `set:` the eight overrides:
  - `ssl.enabled=true`, `ssl.mask_frac=0.3`, `ssl.max_pixels=2000000`;
  - `pretrain.enabled=false`, `pretrain.aug.p_rgbn=0`, `pretrain.aug.p_band_drop=0`;
  - `finetune.aug.p_rgbn=0`, `finetune.aug.p_band_drop=0`.
- `fit_scheme: base`.
- `selection_registry_row: cd8afa764afb`.
- `candidate_sha256: 3a7eab0b…`.

No other line changed. M2's backups in `prefix_backup/arm_files_pre_base/` are byte-identical to `92e528c`.

**Against `atlas.yaml`.** From `base:` to the end of file, the bytes of each arm file equal `configs/orbit_v3/atlas.yaml`'s: 474 bytes, 8 lines, all four identical.

**The block reproduces the selected configuration.**
- The resolved v1 part (`satwq.yaml` plus the overrides) was compared key by key with the configuration recorded in `configs_tried.jsonl` for `satwq_v5_noaug_ssl3_s0`, both the "started" and the "completed" record.
- That run is the network of selection row `cd8afa764afb`, `selected = satwq_v5_noaug_ssl3`.
- Every hyperparameter is equal.
- The only differing keys are run bookkeeping that the v1 run script adds: `config_file`, `fit_scheme`, `seed`, `smoke`, `version`.

## (2) The R-19 / R-02 gate

**What was run:** `ARM.resolve_config` in real mode, on each of the four files.

**It resolves all four.**
- budget 105;
- fit scheme `base`;
- SSL on;
- GLORIA pretraining off;
- each arm-file sha as above.

**`check_selection` accepts row `cd8afa764afb`.**
- The row is in `orbit_arch_v2/v1_selection`.
- No row supersedes it.
- Its fit scheme is `base`.
- `candidate_sha256` equals the candidate on disk.

**Refusal.**
- Scratch copies of `a0.yaml` with any one of `config_file`, `config_sha256`, `fit_scheme`, `selection_registry_row` or `candidate_sha256` set to null are each refused: "base.[…] not set".
- `budget_minutes: 116` is refused: "budget_minutes <= 115".

**L-1 (Low). `set` is not required, and the gate never compares it with the selection.**
- A copy whose `set` was emptied is accepted, and it would train with SSL off.
- The current block is right: it matches `atlas.yaml` and the selected run's configuration.
- It is pinned, so any edit changes the arm-file sha.
- A later version could bind the resolved configuration to the selected run's recorded configuration.

## (3) The queue

**Frozen set.**
- `orbitv2_arm_queue.py` does not match `scripts/train/orbit_*.py`.
- `guard.frozen_files()` is still 58 files, and `scoring_code_sha256` is still `82dc0aca…`.

**Diff against `orbitv3_atlas_queue.py`.** The only changes are:
- the run root, `orbit/v2`;
- the job list;
- the command, `orbitv2_arm.py --config configs/orbit_v2/<arm>.yaml --unit u --init i`;
- `--only` restricted to the 4 arms;
- the refusal of GPU 2.

**Exercised in-process with a fake subprocess. Nothing was launched, and the runs root was the scratchpad.**

| Behaviour | Result |
|---|---|
| exit 75, 75, then 0 | 3 segments, then DONE |
| exit 1 | stops after 1 segment |
| a live claim pid | waits (3 polls) and launches nothing until the holder exits, then runs once |
| a DONE job | never relaunched |
| `--gpus 0,1,2` and `--gpus 2` | refused: "GPU 2 is another user's card" |
| `--gpus 0,1,3,4,5,6,7` | accepted |
| child environment | OMP, MKL, OpenBLAS and NumExpr threads all 4; `SENTINEL_GPUS` = the given list |
| job order | the 9 a0 networks, then a1_c3, a1_c2, a1_c1, submitted in that order to a FIFO pool |

**GPU 2 is excluded twice over.**
- The lock helper's cap file (`sentinel_runs/.gpu_locks/ALLOWED`) is `0,1,3,4,5,6,7,8,9`, and `SENTINEL_GPUS` can only narrow it.
- So `0, 2,7`, which slips past the queue's string check, still yields `[0, 7]`.
- Without `--gpus`, the cap allows 8 and 9 too. The 0, 1, 3–7 restriction comes from the launch command, which passes `--gpus 0,1,3,4,5,6,7`.

**Segments.**
- `budget_minutes: 105` is set in all four arm files, and `resolve_config` refuses more than 115.
- `orbitv2_arm.py` exits 75 after writing a checkpoint when the budget runs out.
- The arm script itself uses `torch.set_num_threads(2)`, within §3.1's limit of 6 CPU threads per job.

**Info.** The claim is written after `Popen` and not with O_EXCL. Two queues started at the same instant could both launch a job; a restarted queue is safe. The Atlas queue, already in use, has the same design.

## (4) The code pin

**Pin script.**
- Against `orbit_r3_code_pin.py.pre_queues`, which equals the HEAD version, the only change is:
  - `QUEUES` = the two queue scripts;
  - the map is updated with their sha256;
  - `per_entry["queues"]` is added.
- `codepin.py` is unchanged.
- `require_code_pin` accepts a pin whose map is a superset of an entry's closure. So the extra queue keys change nothing for the Atlas and comparator checks.

**Row `e96cd6320937`.**
- `pre_review` is true.
- I recomputed the map now (`pin_map(ALL_ENTRIES)` plus the queues): it is identical to the row's 76 entries, with no differences.
- Against `25de586cecbc`:
  - **added:** exactly `orbitv3_atlas_queue.py` (`66a89817…`) and `orbitv2_arm_queue.py` (`e79f0d16…`);
  - **changed:** exactly the four arm files;
  - **removed:** nothing.
- It contains the whole 51-file closure of `orbitv2_arm.py`, including `arm.py` `542fcea5…` and `train.py` `05dcde68…`, plus `satwq.yaml`.
- `require_code_pin(ARM_ENTRY)` would return this row.

**R-1 (required before launch). Nothing checks the pin when a v2 network trains.**
- `orbitv3_atlas.py` (l.69) and `orbitv3_comparators.py` (l.76) call `CP.require_code_pin(...)` before every fit. `orbitv2_arm.py` and `orbit_v2/*.py` never do.
- So if `arm.py`, `train.py`, a loader or an arm file changed during the multi-day queue, later segments would train on the new code with no refusal and no new pin. P3-1's rule is "a file changed after the pin needs a new pin row before the next fit".
- `train.py` has already changed once today (`orbit_v2_train.py.pre_resume_fix`).
- **The fix:**
  - add `CP.require_code_pin(CP.ARM_ENTRY, what=f"arm {arm} u{u}i{i}")` to `orbitv2_arm.py`, for real runs, next to `ST.require_stamp`, so every segment checks;
  - then re-pin.
- Without it, the pin is a record, not a guard.

## (5) What training reads

**Data.** `orbitv2_arm.py` (unchanged since 2026-11-10, pinned) loads only these, and nothing else:
- `D.load_dev("dev_v5")`, whose `guard.check_rows` refuses any protected row and re-derives the split columns;
- `DM.load(...)`, the dev_v5m cache with its own guards.

`gloria_rows()` is read only if `pretrain.enabled`, which is false in the selected configuration.

**Cells (protocol §2.2, arch-v2 §3.1).**
- `fit_and_inner("base")` gives:
  - **fit:** train role × train years (≤ 2021), minus the inner blocks and buffer rows;
  - **inner:** the early-stopping rows, which are inner blocks × train years (train role).
- `ARM.train_network` touches no row outside the fit and inner cells, and normalisation uses fit-cell rows.
- The stamped early stopping is on the train-role inner cell, so no validation label is used at all.

**Outputs.** Mixtures are written for development rows outside the fit cell. These are predictions only: the script computes no validation number, which belongs to the unit script. No test row exists in either cache.

## Evidence

All of it is in the reviewer's scratchpad: `/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/atlas/`.

| What | Files |
|---|---|
| Queue exercise | `queue_check.py` |
| Refusal copies of the arm file | `armcheck/` |

The other checks were run inline: the base-block byte comparison, the pin recomputation, the `configs_tried` comparison, and the lock-helper cap.
