#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M6 round-3 code-pin entry v9 (P3-1): v8 plus C1-B's stable integration (lead ruling, row d701cd1a5fce,
2026-12-08; deviations entry 08). The frozen ``scripts/data/hydromet_r3_code_pins.py`` and the pinned v7 and v8
registration scripts cannot change. This script loads their lists and helpers and adds the files below.

    python -B scripts/data/hydromet_r3_code_pins_v9.py --supersedes <v8 row> --reason "..."             # dry run
    python -B scripts/data/hydromet_r3_code_pins_v9.py --supersedes <v8 row> --reason "..." --register

As in v7:
- a dry run writes nothing;
- the script refuses if any file of the entry it supersedes has changed or is missing;
- ``--register`` writes ``docs/preregistration/hydromet_round3_code_pins_v9.json`` (0444, never overwritten) and logs
  its registry row with ``extra.pre_review = true``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import os
import sys

VERSION = 9
FROZEN = "scripts/data/hydromet_r3_code_pins.py"
V7 = "scripts/data/hydromet_r3_code_pins_v7.py"
V8 = "scripts/data/hydromet_r3_code_pins_v8.py"
ADDED_CODE = [
    "sentinel/hydromet_sota/r3/a2s_stable_c1.py",             # C1-B's stable step: graph-safe torch form, eager and graphed
    "tests/test_hydromet_r3_a2s_stable_c1.py",                # incl. the range test down to theta = 1e-3 (ruling test 2)
    "scripts/eval/hydromet_r3_c1b_stable_repredict.py",       # ruling test 1: bitwise LORO-dev re-prediction; k measured
    "scripts/eval/hydromet_r3_fast_stable_equivalence.py",    # ruling test 3: CUDA graph = eager on two batches; speed
    "scripts/data/hydromet_r3_code_pins_v9.py",
]
ADDED_RECORDS = [
    "docs/preregistration/hydromet_round3_lead_ruling_c1b_stable_20261208.md",
]
ADDED_RUNS: list = []
ADDED_FIT_PATH = ["sentinel.hydromet_sota.r3.a2s_stable_c1"]
FOR_THE_REVIEWER = [
    "v9: sentinel/hydromet_sota/r3/a2s_stable_c1.py: the v8 rule (frozen step where k = a3*theta^-a4 <= 2, exact step "
    "E + (Tw - E)*exp(-k) above) in a graph-safe torch form (both steps every day, torch.where picks); installed() "
    "replaces r3.a2s.air2stream_q_simulate (DeltaA2S) eager or CUDA-graphed; FreeHead calls no integrator",
    "v9: tests/test_hydromet_r3_a2s_stable_c1.py (bitwise equal to v8's rule and to the frozen code on the stable "
    "prefix; theta down to 1e-3 with a4 = 1.22 in range while the frozen step fails; DeltaA2S unchanged where k <= 2)",
    "v9: scripts/eval/hydromet_r3_c1b_stable_repredict.py (all six folds re-predicted, bitwise against the registered "
    "pred_scored.npz / pred_es.npz, with a frozen-step control; k measured on every integrated cell)",
    "v9: scripts/eval/hydromet_r3_fast_stable_equivalence.py (R-A procedure for the stable step; batch 2 exercises "
    "k > 2 in the replay; seconds per step recorded)",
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
    S8 = _load(repo, V8, "hydromet_r3_code_pins_v8_frozen")
    F.FIT_PATH_MODULES = list(dict.fromkeys(list(F.FIT_PATH_MODULES) + S7.ADDED_FIT_PATH + S8.ADDED_FIT_PATH
                                            + ADDED_FIT_PATH))
    code = list(dict.fromkeys(list(F.CODE) + S7.ADDED_CODE + S8.ADDED_CODE + ADDED_CODE))
    records = list(dict.fromkeys(list(F.RECORDS) + S7.ADDED_RECORDS + S8.ADDED_RECORDS + ADDED_RECORDS))
    runs = list(dict.fromkeys(list(F.RUNS) + S7.ADDED_RUNS + S8.ADDED_RUNS + ADDED_RUNS))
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
    pending = {**F.PENDING, "C1-B stable step": "proofs 1 and 3 run under this entry "
                                                "(c1b_stable_repredict, fast_stable_equivalence)",
               "England k > 2 counts (optional)": "not run: England theta needs England Q-hat, which comes with the "
                                                  "full-pool fits after K2"}
    body = {"entry": f"M6 round-3 code-pin entry v{VERSION}", "workstream": "M6-hydromet",
            "written": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "authority": "hydromet_round3_lead_rulings.md H6; LEAD_RULINGS_ROUND3_20261207_part3.md P3-1; lead ruling "
                         "d701cd1a5fce 2026-12-08 (C1-B and C2 adopt the stable integration)",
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
