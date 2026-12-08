#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M6 round-3 code-pin entries from v7 on (P3-1). The frozen ``scripts/data/hydromet_r3_code_pins.py`` cannot change: it
has been pinned since v2, and no pinned file may change after v6. This script loads its lists and helpers and adds
the files written after v6.

    python -B scripts/data/hydromet_r3_code_pins_v7.py --version 7 --supersedes 52df55ada722 --reason "..."   # dry run
    python -B scripts/data/hydromet_r3_code_pins_v7.py --version 7 --supersedes 52df55ada722 --reason "..." --register

Unlike the frozen script, a dry run writes nothing. It prints the files the entry adds to the entry it supersedes, and
it refuses if any file of that entry has changed or is missing: the new entry is the old one plus additions.
``--register`` writes ``docs/preregistration/hydromet_round3_code_pins_v<N>.json`` (0444, never overwritten) and logs
its registry row with ``extra.pre_review = true``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import os
import sys

FROZEN = "scripts/data/hydromet_r3_code_pins.py"
ADDED_CODE = [
    "sentinel/hydromet_sota/r3/gbm_c_ta.py",                 # G1c-Ta's hour-resolved members (option (A))
    "scripts/train/hydromet_r3_loro_gbm_ta.py",              # its wrapper around the pinned GBM runner
    "tests/test_hydromet_r3_gbm_c_ta.py",
    "scripts/eval/hydromet_r3_qhat_provenance_check.py",     # condition C1 (row 01ab280d2773), written after v6
    "scripts/eval/hydromet_r3_rows_counted.py",              # the counted-rows status rows (row b6b9332f5209)
    "scripts/data/hydromet_r3_code_pins_v7.py",
]
ADDED_RECORDS = [
    "docs/preregistration/hydromet_round3_deviations_04.md", "docs/preregistration/hydromet_round3_deviations_05.md",
    "docs/preregistration/hydromet_round3_deviations_06.md",
    "docs/preregistration/reviews/hydromet_r3_codepin_v6_recheck_20261208.md",
]
ADDED_RUNS = ["$RUNS/hydromet/round3/launch/cpu_queue_worker.sh", "$RUNS/hydromet/round3/launch/cpu_queue_worker_v2.sh",
              "$RUNS/hydromet/round3/launch/cpu_extra_g2c_reverse.sh", "$RUNS/hydromet/round3/launch/g1c_ta_smoke_slot1.sh"]
ADDED_FIT_PATH = ["sentinel.hydromet_sota.r3.gbm_c_ta"]
FOR_THE_REVIEWER = [
    "v7: sentinel/hydromet_sota/r3/gbm_c_ta.py (InstGBMTa: the frozen InstGBM with srad in the hour interaction rebuilt "
    "as f_solar_cloud_ratio x f_solar_clearsky_wm2; installed only for G1c-Ta) and tests/test_hydromet_r3_gbm_c_ta.py",
    "v7: scripts/train/hydromet_r3_loro_gbm_ta.py (wrapper: verifies the entry, installs InstGBMTa, runs the pinned "
    "scripts/train/hydromet_r3_loro_gbm.py unchanged with --variant g1c_ta)",
    "v7: scripts/eval/hydromet_r3_rows_counted.py (status rows naming the pre-review rows that count)",
    "v7: $RUNS launch/cpu_queue_worker.sh (claim-based CPU queue for the GBM folds under the lead CPU rule; a variant's "
    "selection runs once all six folds hold nine candidates), cpu_queue_worker_v2.sh (the same with the extra slot's start "
    "threshold as an argument: the third slot starts below load 55), cpu_extra_g2c_reverse.sh (the extra G2c job the "
    "queue replaced) and g1c_ta_smoke_slot1.sh (the one-off that ran the G1c-Ta wrapper's real-data smoke)",
]


def _frozen(repo):
    spec = importlib.util.spec_from_file_location("hydromet_r3_code_pins_frozen", repo / FROZEN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", type=int, required=True)
    ap.add_argument("--supersedes", required=True, help="registry id of the entry row this entry replaces")
    ap.add_argument("--reason", required=True, help="why the earlier entry is replaced")
    ap.add_argument("--register", action="store_true")
    a = ap.parse_args()
    from sentinel.core import paths
    from sentinel.core.registry import log_result
    from sentinel.hydromet_sota.r3 import pins as PINS

    repo = paths.REPO_ROOT
    out = repo / "docs" / "preregistration" / f"hydromet_round3_code_pins_v{a.version}.json"
    if out.exists():
        raise SystemExit(f"{out} exists: an entry is never rewritten; use --version {a.version + 1}")
    prev_path = PINS.latest_entry()
    prev_sha, prev, prev_row = PINS.verify_entry(prev_path)        # every file of the previous entry is unchanged
    if prev_row != a.supersedes:
        raise SystemExit(f"the latest entry's row is {prev_row}, not --supersedes {a.supersedes}")
    F = _frozen(repo)
    F.FIT_PATH_MODULES = list(F.FIT_PATH_MODULES) + ADDED_FIT_PATH
    code = list(dict.fromkeys(list(F.CODE) + ADDED_CODE))
    runtime = F.import_closure(repo)
    static = F.ast_closure(repo, [c for c in code if c.endswith(".py")])
    closure = sorted(set(runtime) | set(static))
    files = {}
    for rel in sorted(set(code) | set(closure)) + list(dict.fromkeys(list(F.RECORDS) + ADDED_RECORDS)):
        files[rel] = F._sha(repo / rel)
    for rel in F.DATA:
        files[rel] = F._sha(paths.DATA_ROOT / rel[len("$DATA/"):])
    for rel in list(dict.fromkeys(list(F.RUNS) + ADDED_RUNS)):
        files[rel] = F._sha(paths.RUNS_ROOT / rel[len("$RUNS/"):])
    lost = sorted(k for k in prev["files"] if k not in files)
    changed = sorted(k for k in prev["files"] if k in files and files[k] != prev["files"][k])
    if lost or changed:
        raise SystemExit(f"files of the previous entry missing {lost} or changed {changed}: v{a.version} must add only")
    added = sorted(set(files) - set(prev["files"]))
    summary = {"entry": str(out), "previous_entry": str(prev_path), "previous_sha256": prev_sha,
               "previous_row": prev_row, "n_files": len(files), "added": added}
    print(json.dumps(summary, indent=1))
    if not a.register:
        print("dry run: nothing written")
        return 0
    pending = {**F.PENDING, "G1c-Ta": "its six folds run under this entry (scripts/train/hydromet_r3_loro_gbm_ta.py)"}
    body = {"entry": f"M6 round-3 code-pin entry v{a.version}", "workstream": "M6-hydromet",
            "written": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "authority": "hydromet_round3_lead_rulings.md H6; LEAD_RULINGS_ROUND3_20261207_part3.md P3-1",
            "pre_review": True, "supersedes_row": a.supersedes, "supersede_reason": a.reason,
            "previous_entry_sha256": prev_sha, "added_to_previous_entry": added,
            "files": files, "fit_path_import_closure": closure, "closure_runtime": runtime, "closure_ast": static,
            "not_in_closure_but_listed": sorted(set(code) - set(closure)), "errata": F.ERRATA,
            "pending_not_in_this_entry": pending, "for_the_reviewer": FOR_THE_REVIEWER,
            "registration_script": "scripts/data/hydromet_r3_code_pins_v7.py (the frozen " + FROZEN + " cannot change)"}
    out.write_text(json.dumps(body, indent=1))
    os.chmod(out, 0o444)
    entry_sha = F._sha(out)
    print(json.dumps({"entry": str(out), "sha256": entry_sha, "n_files": len(files)}, indent=1))
    row = log_result(workstream="M6-hydromet", experiment="hydromet_round3/code_pins", model=f"code_pin_entry_v{a.version}",
                     metric="n_files", value=float(len(files)), split="code-pin record (no data read)",
                     artifacts=[str(out)], supersedes=a.supersedes,
                     notes=f"P3-1 step 1: registered before the first development fit under it; supersedes "
                           f"{a.supersedes}: {a.reason}",
                     extra={"pre_review": True, "entry_sha256": entry_sha, "pending": pending,
                            "previous_entry_sha256": prev_sha, "n_added": len(added)})
    print("registered", row["id"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
