#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M6 round-3 code-pin entry v10 (P3-1): v9 plus ``scripts/eval/hydromet_r3_rows_counted_v3.py`` at sha256
``ce613904…``, and NOTHING else. This is the lead's ruling of 2026-12-08 on finding C-1 of the v8 post-run + v9
verify: the re-mark row ``7f93856f7d8e`` counts once v3 is pinned in an entry before K2.

    python -B scripts/data/hydromet_r3_code_pins_v10.py --supersedes 569174653ad8 --reason "..."             # dry run
    python -B scripts/data/hydromet_r3_code_pins_v10.py --supersedes 569174653ad8 --reason "..." --register

**What it does.** It loads the frozen and pinned registration scripts (v1, v7, v8, v9) for their lists and helpers,
adds the one file, and refuses unless all of these hold:
- the file has sha256 ``ce613904…``;
- every v9 file is unchanged;
- the entry adds exactly that one file.

**It does not pin itself:** "NOTHING else" (lead). Its own sha256 is recorded in the entry body and in the row
instead. A dry run writes nothing.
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

VERSION = 10
ONLY = "scripts/eval/hydromet_r3_rows_counted_v3.py"
ONLY_SHA = "ce613904101003b29130033bbea31bb825efdaaa3b25ae8d567f976921796ee7"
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
    code = list(dict.fromkeys(list(F.CODE) + [x for s in adds for x in s.ADDED_CODE] + [ONLY]))
    records = list(dict.fromkeys(list(F.RECORDS) + [x for s in adds for x in s.ADDED_RECORDS]))
    runs = list(dict.fromkeys(list(F.RUNS) + [x for s in adds for x in s.ADDED_RUNS]))
    if F._sha(repo / ONLY) != ONLY_SHA:
        raise SystemExit(f"{ONLY} is not at sha256 {ONLY_SHA}: refusing (the lead: do not change v3 before v10)")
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
    if added != [ONLY]:
        raise SystemExit(f"v{VERSION} must add exactly {ONLY}; it would add {added}")
    me = hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()
    print(json.dumps({"entry": str(out), "previous_entry": str(prev_path), "previous_sha256": prev_sha,
                      "previous_row": prev_row, "n_files": len(files), "added": added,
                      "registration_script_sha256": me}, indent=1))
    if not a.register:
        print("dry run: nothing written")
        return 0
    body = {"entry": f"M6 round-3 code-pin entry v{VERSION}", "workstream": "M6-hydromet",
            "written": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "authority": "P3-1; lead ruling 2026-12-08 on finding C-1 of the v8 post-run + v9 verify: v9 plus "
                         "rows_counted_v3.py and nothing else, before K2",
            "pre_review": True, "supersedes_row": a.supersedes, "supersede_reason": a.reason,
            "previous_entry_sha256": prev_sha, "added_to_previous_entry": added,
            "files": files, "fit_path_import_closure": closure, "closure_runtime": runtime, "closure_ast": static,
            "not_in_closure_but_listed": sorted(set(code) - set(closure)), "errata": F.ERRATA,
            "pending_not_in_this_entry": {**F.PENDING, "full-pool runners, C-2 fix (installed() nesting)": "v11"},
            "for_the_reviewer": [f"v10: only {ONLY} (sha256 {ONLY_SHA}), unchanged since its row 7f93856f7d8e"],
            "registration_script": "scripts/data/hydromet_r3_code_pins_v10.py (not pinned here: the lead's 'NOTHING "
                                   "else'; its sha256 below)", "registration_script_sha256": me}
    out.write_text(json.dumps(body, indent=1))
    os.chmod(out, 0o444)
    entry_sha = F._sha(out)
    print(json.dumps({"entry": str(out), "sha256": entry_sha, "n_files": len(files)}, indent=1))
    row = log_result(workstream="M6-hydromet", experiment="hydromet_round3/code_pins", model=f"code_pin_entry_v{VERSION}",
                     metric="n_files", value=float(len(files)), split="code-pin record (no data read)",
                     artifacts=[str(out)], supersedes=a.supersedes,
                     notes=f"P3-1: v9 plus rows_counted_v3.py only (C-1), before K2; supersedes {a.supersedes}: {a.reason}",
                     extra={"pre_review": True, "entry_sha256": entry_sha, "previous_entry_sha256": prev_sha,
                            "n_added": len(added), "added": added, "registration_script_sha256": me})
    print("registered", row["id"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
