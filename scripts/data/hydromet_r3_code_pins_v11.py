#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M6 round-3 code-pin entry v11 (P3-1): v10 plus K2's input manifest (lead ruling M3, row 4e18950ca118,
2026-12-08) with the reviewer's three notes folded in, and nothing else. The additions are listed in ``ADDED``.

    python -B scripts/data/hydromet_r3_code_pins_v11.py --supersedes 1eed60329efc --reason "..."             # dry run
    python -B scripts/data/hydromet_r3_code_pins_v11.py --supersedes 1eed60329efc --reason "..." --register

**What it does.** It loads the frozen and pinned registration scripts (v1, v7, v8, v9) and v10's addition for their
lists and helpers, adds ``ADDED``, and refuses unless every v10 file is unchanged and the entry adds exactly ``ADDED``.

**It does not pin itself,** as for v10. Its own sha256 is recorded in the entry body and in the row instead. A dry
run writes nothing.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

VERSION = 11
V10_ADDED = "scripts/eval/hydromet_r3_rows_counted_v3.py"
ADDED_CODE = [
    "sentinel/hydromet_sota/r3/k2_manifest.py", "scripts/eval/hydromet_r3_k2_manifest.py",
    "scripts/eval/hydromet_r3_k2_ready_v2.py", "scripts/eval/hydromet_r3_k2_guarded.py",
    "scripts/eval/hydromet_r3_gbm_select_v2.py", "tests/test_hydromet_r3_k2_manifest.py",
]
ADDED_RECORDS = ["docs/preregistration/hydromet_round3_lead_ruling_m3_k2_manifest_20261208.md"]
ADDED_RUNS = ["$RUNS/hydromet/round3/launch/k2_waiter_v3.sh", "$RUNS/hydromet/round3/launch/cpu_queue_worker_v4.sh"]
ADDED = sorted(ADDED_CODE + ADDED_RECORDS + ADDED_RUNS)
SCRIPTS = {"F": "scripts/data/hydromet_r3_code_pins.py", "S7": "scripts/data/hydromet_r3_code_pins_v7.py",
           "S8": "scripts/data/hydromet_r3_code_pins_v8.py", "S9": "scripts/data/hydromet_r3_code_pins_v9.py"}


def _load(repo, rel, name):
    spec = importlib.util.spec_from_file_location(name, repo / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--supersedes", required=True)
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
    m = {k: _load(repo, v, f"hydromet_r3_code_pins_{k}_frozen") for k, v in SCRIPTS.items()}
    F = m["F"]
    adds = [m[k] for k in ("S7", "S8", "S9")]
    F.FIT_PATH_MODULES = list(dict.fromkeys(list(F.FIT_PATH_MODULES) + [x for s in adds for x in s.ADDED_FIT_PATH]))
    code = list(dict.fromkeys(list(F.CODE) + [x for s in adds for x in s.ADDED_CODE] + [V10_ADDED] + ADDED_CODE))
    records = list(dict.fromkeys(list(F.RECORDS) + [x for s in adds for x in s.ADDED_RECORDS] + ADDED_RECORDS))
    runs = list(dict.fromkeys(list(F.RUNS) + [x for s in adds for x in s.ADDED_RUNS] + ADDED_RUNS))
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
        raise SystemExit(f"files of the previous entry missing {lost} or changed {changed}")
    added = sorted(set(files) - set(prev["files"]))
    if added != ADDED:
        raise SystemExit(f"v{VERSION} must add exactly {ADDED}; it would add {added}")
    me = hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()
    print(json.dumps({"entry": str(out), "previous_entry": str(prev_path), "previous_sha256": prev_sha,
                      "previous_row": prev_row, "n_files": len(files), "added": added,
                      "registration_script_sha256": me}, indent=1))
    if not a.register:
        print("dry run: nothing written")
        return 0
    body = {"entry": f"M6 round-3 code-pin entry v{VERSION}", "workstream": "M6-hydromet",
            "written": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "authority": "P3-1; lead ruling M3 (4e18950ca118), 2026-12-08: K2 input manifest, with the reviewer's three "
                         "notes (fail closed on absent recorded hashes; check the manifest row; selection v2)",
            "pre_review": True, "supersedes_row": a.supersedes, "supersede_reason": a.reason,
            "previous_entry_sha256": prev_sha, "added_to_previous_entry": added,
            "files": files, "fit_path_import_closure": closure, "closure_runtime": runtime, "closure_ast": static,
            "not_in_closure_but_listed": sorted(set(code) - set(closure)), "errata": F.ERRATA,
            "pending_not_in_this_entry": {**F.PENDING, "full-pool runners, C-2 fix (installed() nesting), E-1 guard": "v12"},
            "for_the_reviewer": [f"v11: {x}" for x in ADDED],
            "registration_script": "scripts/data/hydromet_r3_code_pins_v11.py (not pinned here, as v10; its sha256 "
                                   "below)", "registration_script_sha256": me}
    out.write_text(json.dumps(body, indent=1))
    os.chmod(out, 0o444)
    entry_sha = F._sha(out)
    print(json.dumps({"entry": str(out), "sha256": entry_sha, "n_files": len(files)}, indent=1))
    row = log_result(workstream="M6-hydromet", experiment="hydromet_round3/code_pins", model=f"code_pin_entry_v{VERSION}",
                     metric="n_files", value=float(len(files)), split="code-pin record (no data read)",
                     artifacts=[str(out)], supersedes=a.supersedes,
                     notes=f"P3-1: v10 plus the K2 input manifest (ruling M3); supersedes {a.supersedes}: {a.reason}",
                     extra={"pre_review": True, "entry_sha256": entry_sha, "previous_entry_sha256": prev_sha,
                            "n_added": len(added), "added": added, "registration_script_sha256": me})
    print("registered", row["id"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
