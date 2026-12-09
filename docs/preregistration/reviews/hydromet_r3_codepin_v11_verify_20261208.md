# M6 SENTINEL-Hydro round 3: code-pin v11 verification, the K2 input manifest (2026-12-08)

**Reviewer.** Independent and read-only (P3-1).
- I edited nothing except this file, wrote no registry row and fit nothing.
- Every Python run followed the CPU rule: 4 threads, `nice -n 15`, one job at a time.

**Timing.** Every time, hash and count below is copied from command output: `date`, `ls`, `stat`, `sha256sum`, registry timestamps or script output. This file was written after `date` returned **19:00:01 EST**.

**Method.** Under P3-1, I pre-read M6's candidate files while they were being written (18:49:41–18:55:58). Then I confirmed that v11 pins exactly the versions I read.

## Verdict: PASS

The waiter may start once the lead stamps v11. Three notes follow, all low or procedural:
- **F-1.** Three running-selection guards cannot see selection v2. The effect fails closed.
- **N-2.** There is no pinned way to replace a flagged manifest.
- **N-3.** K2 must be launched only by `k2_waiter_v3` / `k2_guarded`. The unpinned old waiters are still executable.

| Item | Result |
|---|---|
| Entry: v10 plus exactly 9 files, nothing changed | **PASS** |
| M3 ruling: all 54 inputs; sha256; trace rows and their entries; mtime against row time with a 60 s window; flags for late, mismatch, absent-recorded and untraced files | **PASS** |
| Note 1: fail closed on the 18 recorded hashes | **PASS** |
| Note 2: one current clean manifest row under K2's entry, with an intact record; byte-equal inputs; the guarded K2 re-checks after the scorer | **PASS** |
| Note 3: selection v2 writes only under `--register`, refuses if an output exists, and writes nothing on a dry run. No selection has run | **PASS** |
| Tests: they pass on v11 and fail on v10 | **PASS** |
| The old k2_ready path can no longer launch K2 | **PASS** for what runs now; see N-3 |

## 1. The entry

- **File** `docs/preregistration/hydromet_round3_code_pins_v11.json`:
  - mode 444, `stat` time 18:55:40.228;
  - sha256 `4020a8bbcc47be9ffa9cf46379cc5c0f4c788dd3274c20823034b6543eb55837`.
- **Row `b8caf5ff09c0`** (23:55:40 UTC):
  - value 197, current, `pre_review` true;
  - supersedes `1eed60329efc` (v10);
  - `entry_sha256` equals the file, and `previous_entry_sha256` is v10's `18ff2700…`.
- **Files** (checked 18:56:11): 197 files, none differing from disk. v10 → v11: 0 changed, 0 removed, 9 added.

| Added file | Pinned sha256 (first 16) | Equals what I read |
|---|---|---|
| `sentinel/hydromet_sota/r3/k2_manifest.py` | `eb876c39b8ed44bf` | yes (18:54:56) |
| `scripts/eval/hydromet_r3_k2_manifest.py` | `88b36766dc357ae2` | yes |
| `scripts/eval/hydromet_r3_k2_ready_v2.py` | `676e136831c84af3` | yes |
| `scripts/eval/hydromet_r3_k2_guarded.py` | `cb0b0a3644dc4bef` | yes |
| `scripts/eval/hydromet_r3_gbm_select_v2.py` | `297c8e063db48461` | yes (18:55:58) |
| `tests/test_hydromet_r3_k2_manifest.py` | `a13a05d3ee6efc19` | yes |
| `docs/preregistration/hydromet_round3_lead_ruling_m3_k2_manifest_20261208.md` | `f23709a9b2d5016a` | yes (18:49:41) |
| `$RUNS/hydromet/round3/launch/k2_waiter_v3.sh` | `5f323d550734ef63` | read at 18:57:01 |
| `$RUNS/hydromet/round3/launch/cpu_queue_worker_v4.sh` | `8eb39c5dabb91860` | diffed against v3 at 18:57:01 |

**Closures** (18:57:26):
- The fit-path and AST closures gain exactly `r3/k2_manifest.py`; the runtime closure is unchanged.
- Every closure file is pinned.
- The five new scripts and the test are listed as not in the closure.

**Registration script** `scripts/data/hydromet_r3_code_pins_v11.py`:
- sha256 `5e326ca69bcd346636a49bca4e233c0dc11dae75f4cbf8b150c28bdd95497c38`. It is not pinned, as with v10, and its sha256 is in the entry body and the row.
- Its refusals (read 18:58:58) have the same structure as v10's, which I exercised with mutants: the entry exists; the latest row is not `--supersedes`; a previous file is lost or changed; anything other than exactly the 9 files is added.

## 2. The M3 ruling

**The inputs.** The manifest's `MODELS` × `FOLDS` are the 54 files K2 reads (18:59:52–19:00:00):
- K2's `MODELS` = `[c1_B, free_head_B] + [g1c, g2c, g1c_ta, pc, pcq] + [rtd_fixed, rtd_published]`, which is the manifest's nine, in the same order.
- K2's folds come from the config's `loro_dev.regions`, which equal the manifest's six.

**Recorded per file** (`build`):
- sha256, size and mtime;
- the trace rows:
  - for the six non-GBM models, the current `es_J_T` row `<model>.<fold>_s0`;
  - for the GBMs, the variant's current `<variant>.select.<target>` rows;
- their `code_pin_entry_row`s;
- the mtime minus the earliest trace row's time.

**Flags.**
- `late`: mtime later than the trace row time plus `WRITE_WINDOW_S` = 60 s.
- `recorded_mismatch`.
- `recorded_absent`.
- `untraced`: no trace row, a trace row without an entry, or not exactly one row for a non-GBM model.
- `missing`.
- `all_ok` requires every list to be empty and all 54 files present.

**Timestamps.** Row times are parsed timezone-aware (`fromisoformat` on `+00:00` stamps), so there is no EST/UTC offset. Registry stamps are whole seconds, so a file can appear up to about 1 s after its row; the 60 s window covers that.

**Write order.** Every runner writes its predictions before it logs the row. The pinned `gbm_select` writes `selection.json`, then the six `pred_scored.npz`, then the select rows (lines 69, 75, 83), so the earliest select row follows every GBM file.

**Preview on today's inputs.** The pinned `build()` over the 36 inputs that exist now, the six non-GBM models (18:57:59–18:58:15):
- 0 missing, 0 late, 0 mismatched, 0 absent, 0 untraced; `all_ok` true.
- All 18 recorded hashes match.
- mtime minus row time is −19.5 s to +0.22 s.
- Trace entries:

| Model | Entries |
|---|---|
| C1-B, free head B | `52df55ada722` (v6) |
| Pc | `84f68781cb23` (v2), `b559eb4b3a44` (v3) |
| Pc-Q | `b8906e315273` (v8) |
| R-TDc fixed | `b559eb4b3a44` (v3), `2e58e7d02ebc` (v4) |
| R-TDc published | `2e58e7d02ebc` (v4), `e66736aaf84b` (v5), `52df55ada722` (v6) |

The 18 GBM inputs do not exist yet.

**Registration** (the CLI):
- It refuses unless the entry verifies and pins the CLI and the module, all 54 inputs exist, and no selection is running (see F-1).
- With `--register` it writes `gates/k2_input_manifest.json` once, plus a row whose value is the problem count, with `all_ok`, the flag lists, `record_sha256` and the entry.
- A flagged manifest is therefore recorded, and blocks K2 through the gate.

## 3. My three notes

**Note 1: fail closed.**
- `RECORDED_MODELS` = c1_B, free_head_B, pcq. A file of those arms whose counted-rows record lacks its sha256 is flagged `recorded_absent`, which blocks `all_ok`.
- Test: `test_fail_closed_when_a_recorded_hash_is_absent`.
- On today's inputs all 18 hashes are present and equal (§2).

**Note 2: the gate.** `gate_problems` reports a problem for each of the following:
- not exactly one current `hydromet_round3/k2_input_manifest` row;
- value ≠ 0, or `all_ok` not true;
- a row entry other than the one K2 verifies;
- a record that is missing or differs from its recorded sha256;
- any of the 54 inputs differing from the manifest (`verify`: realpath and sha256, or a missing or unlisted file).

How it is wired:
- `k2_ready_v2` runs the pinned `k2_ready` unchanged and adds this gate as condition 8, with exit 0 only if both pass.
- `k2_guarded`:
  - pins itself, the module and K2;
  - refuses before the scorer on any gate problem;
  - runs the pinned scorer in-process;
  - re-verifies all 54 inputs afterwards, exiting 3 on any change.

Tests: the gate test (count, entry, value, a differing input, a tampered record) and the superseded-row test.

Read-only run of `k2_ready_v2` (18:58:24–18:58:58): exit 1.
- Condition 1: "entry row b8caf5ff09c0, stamp None". v11 verifies; only the lead's stamp is missing.
- Conditions 2–4 and 7: OK.
- Conditions 5–6: NO, for the 18 GBM inputs.
- Condition 8: "0 current manifest rows (exactly 1 required)".

**Note 3: selection v2.** The diff against the pinned v1 (18:55:58) is confined to:
- a refusal if `selection.json` or any fold's `pred_scored.npz` exists, placed before the data load;
- a dry run that prints the selection and returns before any write;
- the docstring.

The selection logic is v1's, unchanged. Test: `test_gbm_select_v2_…` checks the source order, and that v1 writes outside `--register`.

**No selection has run** (18:57:04):
- 0 `selection.json` files under `round3`, and 0 GBM `pred_scored.npz`.
- The three `select` lines (queue lines 12–14) were removed at 18:52:27 and re-queued for worker v4.
- Workers w1–w3 run `cpu_queue_worker_v4.sh`, started 18:55:52; no v3 worker is running. v4's only change from v3 is that `select` lines run `gbm_select_v2 --register`.

## 4. Tests

Run under the CPU rule, 18:57:39–18:57:41: **10 of 10 pass.** That is nine functions, one of them parametrised twice.

**They fail on v10.**
- v10 does not pin `r3/k2_manifest.py`, so the test module fails at import and all 10 fail.
- The selection test also reads `gbm_select_v2.py`, which v10 lacks.

**They fail when the checks are absent.** I ran a v10-like mutant (my plugin `mutant_v10_like.py`, in memory only), in which `build` never flags and `verify` and `gate_problems` accept everything.
- **7 of 10 fail:** the changed-input, flags, gate, untraced (×2), fail-closed and superseded-row tests.
- The 3 that pass do not depend on the checks: the clean tree, the two record layouts, and the selection-v2 source test.

## 5. Findings

**F-1 (low; effect fails closed): three running-selection guards cannot see selection v2.**

| Guard | Check |
|---|---|
| CLI, line 55 | `_running("hydromet_r3_gbm_select.py")` (substring) |
| `k2_waiter_v3.sh` | `pgrep -f "hydromet_r3_gbm_select.py"` (regex) |
| Pinned `k2_ready.py`, line 108 | the same substring check |

None matches `…gbm_select_v2.py`, which is now the only selection path. On a v2 command line the substring test gives False (18:55:47) and the regex 0 matches (18:57:26).

Effect, which fails closed:
- K2 cannot start mid-selection, because condition 5 needs `selection.json` and every select row, and those rows are a selection's last step.
- A manifest built in the instant between a selection's last file write and its row logging would mark those GBM files `untraced`. The waiter would then stop with rc 4 and report to the lead.
- The window is a fraction of a second against a 300 s poll.

**Fix in v12:** match `hydromet_r3_gbm_select` (both versions). **Mitigation now, optional:** start the waiter after the three selections have registered.

**N-2 (low): no pinned way to replace a flagged manifest.** The CLI writes `gates/k2_input_manifest.json` once and refuses if it exists. Replacing a flagged manifest would need the row superseded and the file moved by hand, which is an unrecorded step. If that happens, a supersede path belongs in a later entry.

**N-3 (procedural): K2 only through `k2_guarded`.**
- `k2_waiter_v2` was stopped at 18:48:16, before K2 (launch log), and no waiter is running (18:59:21).
- `k2_waiter_v3` is the only pinned launcher, and it reaches K2 only through `k2_ready_v2` and `k2_guarded`.
- But `launch/k2_waiter.sh` and `launch/k2_waiter_v2.sh` remain:
  - executable (mode 775) and unpinned;
  - they call `scripts/eval/hydromet_r3_k2.py --register` directly, as does any manual run of the pinned scorer, which has no manifest check.

The stamp should name `k2_waiter_v3` / `k2_guarded` as the only way K2 runs. The old waiters should be disabled; they are unpinned, so `chmod -x` or archiving them changes no pin.
