# M6 SENTINEL-Hydro round 3: code-pin v10 quick verification (2026-12-08)

**Reviewer.** Independent and read-only (P3-1).
- I edited nothing except this file, wrote no registry row and fit nothing.
- Every Python run followed the CPU rule: 4 threads, `nice -n 15`, one job at a time.

**Timing.** Every time, hash and count below is copied from command output: `date`, `ls`, `stat`, `sha256sum`, registry timestamps or script output. This file was written after `date` returned **18:48:52 EST**.

## Verdict: PASS

| Check | Result |
|---|---|
| The 187 v9 files are unchanged, and the only addition is `rows_counted_v3.py` at `ce613904…` | **PASS** |
| The unpinned registration script's refusals work as claimed | **PASS**. All six refusals fire, and the control reproduces v10 |
| k2_ready accepts v10 once it is stamped | **PASS**. Only the stamp is missing; it was simulated in memory |

## 1. The entry

- **File** `docs/preregistration/hydromet_round3_code_pins_v10.json`:
  - mode 444, `stat` time 18:44:24.623;
  - sha256 `18ff2700c7e78e61506369892bbea522f0b7956633a56bef1c273adc575a4b82`.
- **Row `1eed60329efc`** (23:44:24 UTC), checked 18:44:48:
  - value 188, current, `pre_review` true;
  - supersedes `569174653ad8` (v9);
  - `entry_sha256` equals the file, and `previous_entry_sha256` is v9's `12d8c788…`.
- **Files** (18:44:48):
  - 188 files, none differing from disk.
  - v9 → v10: 0 changed, 0 removed.
  - 1 added: `scripts/eval/hydromet_r3_rows_counted_v3.py` at `ce613904101003b29130033bbea31bb825efdaaa3b25ae8d567f976921796ee7`.
  - That sha256 is the one in row `7f93856f7d8e` and its record (checked 18:28:02), and the one on disk now.
- **Other fields** (18:44:48 and 18:48:50):
  - The import closures (`fit_path_import_closure`, runtime and AST) and `errata` are identical to v9's.
  - `not_in_closure_but_listed` gains exactly the v3 script.
  - `pending_not_in_this_entry` gains one item: "full-pool runners, C-2 fix (installed() nesting): v11".
  - The rest is entry metadata: name, authority, reason, supersedes, previous sha256 and time.
- **Registration script** `scripts/data/hydromet_r3_code_pins_v10.py` (`stat` 18:43:37):
  - sha256 `bc5efd02c08048c9a9f96fec3d9bd8adaf1da1f91b7760edad644df9b0e99ed1` on disk (18:44:48).
  - That value appears in the entry body (`registration_script_sha256`) and in the row's `extra`.
  - It is deliberately not pinned, per the lead's "nothing else". It cannot re-register v10, because its first refusal is that the entry file exists (see §2).

## 2. The registration script's refusals

I read the script in full at 18:45:13. It refuses in five ways:
1. The entry file exists.
2. The latest entry does not verify, or its row is not `--supersedes`.
3. v3 is not at `ce613904…`.
4. A previous-entry file is lost or changed.
5. The entry would add anything other than v3.

A dry run returns before any write.

**Method.** I ran the script in-process with my harness `v10_builder_refusals.py` (in the scratchpad), dry runs only, finishing at 18:48:31.
- The registration-time state is restored in memory: the v10 file is hidden from `Path.exists`, and v9 is served as the latest current entry. The harness re-verified v9's 187 files against disk: 0 differ.
- Writes are trapped: `Path.write_text`, `os.chmod` and `log_result` raise if called.
- Each mutant changes one thing in the loaded frozen helper modules or in `argv`.

| Case | Result |
|---|---|
| Control (registration-time state) | Returned 0: 188 files, added `[rows_counted_v3.py]`, previous row `569174653ad8`, registration sha256 `bc5efd02…`, "dry run: nothing written" |
| Entry file exists (the state now) | REFUSED: "…v10.json exists: an entry is never rewritten" |
| `--supersedes b8906e315273` | REFUSED: "the latest entry's row is 569174653ad8, not --supersedes b8906e315273" |
| v3 not at `ce613904…` | REFUSED: "…rows_counted_v3.py is not at sha256 ce613904…: refusing" |
| A v9 file changed (`r3/a2s.py`) | REFUSED: "files of the previous entry missing [] or changed ['sentinel/hydromet_sota/r3/a2s.py']" |
| A v9 file lost (the c1b-stable ruling) | REFUSED: "files of the previous entry missing ['…lead_ruling_c1b_stable_20261208.md'] or changed []" |
| An extra file added (the script itself) | REFUSED: "v10 must add exactly …rows_counted_v3.py; it would add ['scripts/data/hydromet_r3_code_pins_v10.py', '…rows_counted_v3.py']" |

**Nothing was written.**
- After the run (18:48:31), v10's `ls` time was still 18:44:24.623.
- No entry v11–v19 exists.
- No registry row mentions the simulation or the dry runs (18:48:50).

## 3. k2_ready (pinned `7a3bb9ac…`, unchanged)

**Before v10 (18:43:49).** Conditions 1–4 and 7 were OK, with condition 1 reading "entry row 569174653ad8, stamp 770aecdb62b7". Conditions 5 (GBM selections) and 6 (18 inputs missing) were NO.

**After v10 was registered (18:46:11).** Condition 1 is NO: "entry row 1eed60329efc, stamp None".
- `latest_entry()` sorts by the integer version (`ENTRY_RE` = `_v(\d+)\.json$`), so v10 is selected.
- v10 verifies, and its row is registered and current. Only the lead's stamp is missing.
- Conditions 2–4 and 7 are still OK. Conditions 5–6 are unchanged and unrelated to v10.

**Once stamped (in-memory simulation, 18:46:25–18:47:23).** I ran the pinned `k2_ready.main()` with one synthetic row added to what `read_registry` returns. Nothing was written; 0 registry rows mention it (18:47:28).

| Synthetic row | Condition 1 |
|---|---|
| Lead row whose `sha256` maps the v10 path to `18ff2700…` | **OK**: "entry row 1eed60329efc, stamp SIMULATED00" |
| Control: lead row with a wrong sha256 | NO: stamp None |
| Control: correct sha256, but not written by the lead | NO: stamp None |

So k2_ready accepts v10 as soon as the lead stamps it. The overall exit stays 1 until the GBM selections and inputs (conditions 5–6) exist.

**Context for v11, not a v10 finding.** k2_ready's condition 6 checks only that `pred_scored.npz` exists. This is the gap the second reviewer's M3 targets; the lead ruled on it at row `4e18950ca118`.
