#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M6 round-3 code-pin entry v8 (P3-1): v7 plus the stabilised Pc-Q re-run and the fixes from the second v7 review
(lead rulings 2026-12-08; deviations entry 08). The frozen ``scripts/data/hydromet_r3_code_pins.py`` and the pinned
``scripts/data/hydromet_r3_code_pins_v7.py`` cannot change. This script loads their lists and helpers and adds the
files below.

    python -B scripts/data/hydromet_r3_code_pins_v8.py --supersedes <v7 row> --reason "..."             # dry run
    python -B scripts/data/hydromet_r3_code_pins_v8.py --supersedes <v7 row> --reason "..." --register

As in v7:
- a dry run writes nothing;
- the script refuses if any file of the entry it supersedes has changed or is missing;
- ``--register`` writes ``docs/preregistration/hydromet_round3_code_pins_v8.json`` (0444, never overwritten) and logs
  its registry row with ``extra.pre_review = true``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import os
import sys

VERSION = 8
FROZEN = "scripts/data/hydromet_r3_code_pins.py"
V7 = "scripts/data/hydromet_r3_code_pins_v7.py"
ADDED_CODE = [
    "sentinel/hydromet_sota/r3/a2sq_stable.py",               # Pc-Q's stable integration (the lead's ruling)
    "scripts/train/hydromet_r3_loro_pcq_stable.py",           # its wrapper around the pinned Pc-Q runner
    "tests/test_hydromet_r3_a2sq_stable.py",                  # tests (a) (b) (c) on synthetic arrays
    "scripts/eval/hydromet_r3_pcq_stability_check.py",        # tests (a) (b) (c) on the R1-R6 inputs
    "scripts/eval/hydromet_r3_supersede_pcq.py",              # supersedes the frozen Pc-Q run and its status row
    "scripts/eval/hydromet_r3_rows_counted_v2.py",            # re-marks Pc-Q; Q-hat check fixed (second v7 review)
    "scripts/eval/hydromet_r3_k2_ready.py",                   # K2 needs the lead's stamps (F2, second v7 review)
    "scripts/eval/hydromet_r3_cand_validate.py",              # candidate-file validation for the queue (low finding)
    "scripts/eval/hydromet_r3_srad_clip_share.py",            # G1c-Ta clip share (low finding)
    "scripts/data/hydromet_r3_code_pins_v8.py",
]
ADDED_RECORDS = [
    "docs/preregistration/hydromet_round3_deviations_07.md",
    "docs/preregistration/reviews/hydromet_r3_codepin_v7_verify_20261208.md",
    "docs/preregistration/reviews/hydromet_r3_codepin_v7_verify_20261208_second.md",
    "docs/preregistration/hydromet_r3_codepin_v7_stamp_erratum_20261208.md",
]
ADDED_RUNS = ["$RUNS/hydromet/round3/launch/cpu_queue_worker_v3.sh", "$RUNS/hydromet/round3/launch/k2_waiter.sh",
              "$RUNS/hydromet/round3/launch/k2_waiter_v2.sh", "$RUNS/hydromet/round3/launch/pcq_stable_launch.sh"]
ADDED_FIT_PATH = ["sentinel.hydromet_sota.r3.a2sq_stable"]
FOR_THE_REVIEWER = [
    "v8: sentinel/hydromet_sota/r3/a2sq_stable.py: the frozen explicit Air2StreamQ step where k = a3*theta^-a4 <= 2, "
    "the exact step E + (Tw - E)*exp(-k) above; installed only in the Pc-Q re-run's process (calibration and "
    "prediction); diagnostics (a) (b) (c) per numpy call",
    "v8: scripts/train/hydromet_r3_loro_pcq_stable.py (wrapper: verifies the entry, refuses a fold still holding the "
    "frozen run, installs the stable integrator, writes integrator.json and stability_diag.json per fold, runs the "
    "pinned scripts/train/hydromet_r3_loro_pcq.py unchanged) and tests/test_hydromet_r3_a2sq_stable.py",
    "v8: scripts/eval/hydromet_r3_pcq_stability_check.py ((a) (b) (c) on R1-R6), hydromet_r3_supersede_pcq.py, "
    "hydromet_r3_rows_counted_v2.py",
    "v8: scripts/eval/hydromet_r3_k2_ready.py and $RUNS launch/k2_waiter_v2.sh (K2 runs only with the lead's stamps of "
    "the entries it and its inputs were made under; F2 of the second v7 review)",
    "v8: $RUNS launch/cpu_queue_worker_v3.sh (stop rule strictly above load 80; inherited runners watched; candidate "
    "validation via scripts/eval/hydromet_r3_cand_validate.py; cmd lines) and pcq_stable_launch.sh (GPUs 6-9)",
]


def _load(repo, rel, name):
    spec = importlib.util.spec_from_file_location(name, repo / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--supersedes", required=True, help="registry id of the entry row this entry replaces")
    ap.add_argument("--reason", required=True)
    ap.add_argument("--register", action="store_true")
    a = ap.parse_args()
    from sentinel.core import paths
    from sentinel.core.registry import log_result
    from sentinel.hydromet_sota.r3 import pins as PINS

    repo = paths.REPO_ROOT
    out = repo / "docs" / "preregistration" / f"hydromet_round3_code_pins_v{VERSION}.json"
    if out.exists():
        raise SystemExit(f"{out} exists: an entry is never rewritten")
    prev_path = PINS.latest_entry()
    prev_sha, prev, prev_row = PINS.verify_entry(prev_path)
    if prev_row != a.supersedes:
        raise SystemExit(f"the latest entry's row is {prev_row}, not --supersedes {a.supersedes}")
    F = _load(repo, FROZEN, "hydromet_r3_code_pins_frozen")
    S7 = _load(repo, V7, "hydromet_r3_code_pins_v7_frozen")
    F.FIT_PATH_MODULES = list(dict.fromkeys(list(F.FIT_PATH_MODULES) + S7.ADDED_FIT_PATH + ADDED_FIT_PATH))
    code = list(dict.fromkeys(list(F.CODE) + S7.ADDED_CODE + ADDED_CODE))
    records = list(dict.fromkeys(list(F.RECORDS) + S7.ADDED_RECORDS + ADDED_RECORDS))
    runs = list(dict.fromkeys(list(F.RUNS) + S7.ADDED_RUNS + ADDED_RUNS))
    runtime = F.import_closure(repo)
    static = F.ast_closure(repo, [c for c in code if c.endswith(".py")])
    closure = sorted(set(runtime) | set(static))
    files = {}
    for rel in sorted(set(code) | set(closure)) + records:
        files[rel] = F._sha(repo / rel)
    for rel in F.DATA:
        files[rel] = F._sha(paths.DATA_ROOT / rel[len("$DATA/"):])
    for rel in runs:
        files[rel] = F._sha(paths.RUNS_ROOT / rel[len("$RUNS/"):])
    lost = sorted(k for k in prev["files"] if k not in files)
    changed = sorted(k for k in prev["files"] if k in files and files[k] != prev["files"][k])
    if lost or changed:
        raise SystemExit(f"files of the previous entry missing {lost} or changed {changed}: v{VERSION} must add only")
    added = sorted(set(files) - set(prev["files"]))
    print(json.dumps({"entry": str(out), "previous_entry": str(prev_path), "previous_sha256": prev_sha,
                      "previous_row": prev_row, "n_files": len(files), "added": added}, indent=1))
    if not a.register:
        print("dry run: nothing written")
        return 0
    pending = {**F.PENDING, "Pc-Q": "re-run under this entry with the stable integration "
                                    "(scripts/train/hydromet_r3_loro_pcq_stable.py), then the stability check"}
    body = {"entry": f"M6 round-3 code-pin entry v{VERSION}", "workstream": "M6-hydromet",
            "written": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "authority": "hydromet_round3_lead_rulings.md H6; LEAD_RULINGS_ROUND3_20261207_part3.md P3-1; lead rulings "
                         "2026-12-08 (Pc-Q stable integration; F2 and the lows of the second v7 review)",
            "pre_review": True, "supersedes_row": a.supersedes, "supersede_reason": a.reason,
            "previous_entry_sha256": prev_sha, "added_to_previous_entry": added,
            "files": files, "fit_path_import_closure": closure, "closure_runtime": runtime, "closure_ast": static,
            "not_in_closure_but_listed": sorted(set(code) - set(closure)), "errata": F.ERRATA,
            "pending_not_in_this_entry": pending, "for_the_reviewer": FOR_THE_REVIEWER,
            "registration_script": f"scripts/data/hydromet_r3_code_pins_v{VERSION}.py"}
    out.write_text(json.dumps(body, indent=1))
    os.chmod(out, 0o444)
    entry_sha = F._sha(out)
    print(json.dumps({"entry": str(out), "sha256": entry_sha, "n_files": len(files)}, indent=1))
    row = log_result(workstream="M6-hydromet", experiment="hydromet_round3/code_pins", model=f"code_pin_entry_v{VERSION}",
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
