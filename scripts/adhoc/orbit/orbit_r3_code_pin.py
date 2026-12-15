#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Write the P3-1 pre-review code-pin row of round 3 (sentinel/models/orbit_v3/codepin.py) from this file.

The row pins every file that the round-3 development-fit entry scripts import (static closure), together with their
configurations and data files. It sets ``extra.pre_review = true``, and the code review runs in parallel. A pin is
superseded by the next pin; each fit checks the newest one that covers it.

    python -B scripts/adhoc/orbit/orbit_r3_code_pin.py [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from sentinel.core.registry import log_result, read_registry  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402
from sentinel.models.orbit_v3 import codepin as CP  # noqa: E402


QUEUES = ("scripts/train/orbitv3_atlas_queue.py", "scripts/train/orbitv2_arm_queue.py")
# Test-L preparation (lead rulings O40, O41 Q2, O43, O44; lead 2026-12-14): each pin covers only reviewed code, so the
# entry sets are pinned separately, each after its own review PASS
SETS = {"round3": tuple(CP.ALL_ENTRIES),
        "d3": ("scripts/train/orbitv3_d3rf.py", "scripts/data/orbitv3_aquacorr_landsat_nontest.py"),
        "m2l_comparators": ("scripts/adhoc/orbit/orbit_r3_m2l_comparators.py",),
        "m2l_o44": ("scripts/adhoc/orbit/orbit_r3_m2l_o44.py", "scripts/adhoc/orbit/orbit_r3_m2l_comparators.py"),
        "m2l_power": ("scripts/adhoc/orbit/orbit_r3_m2l_power.py", "scripts/adhoc/orbit/orbit_r3_m2l_comparators.py", "scripts/adhoc/orbit/orbit_r3_atlas_selection.py")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--set", choices=sorted(SETS), default="round3", help="which reviewed entry set to pin")
    a = ap.parse_args()
    ENTRIES = SETS[a.set]
    m = CP.pin_map(ENTRIES)
    # the job queues that launch the fits (lead 2026-12-08: the pin covers the v2 queue copy too); they import nothing
    # of the repository, so they are listed here rather than reached by an entry's import closure
    if a.set == "round3":
        m.update({q: CP._sha(CP.paths.REPO_ROOT / q) for q in QUEUES})
    per_entry = {e: CP.files_for((e,)) for e in ENTRIES}
    if a.set == "round3":
        per_entry["queues"] = list(QUEUES)
    prev = [r["id"] for r in read_registry() if r.get("experiment") == CP.EXPERIMENT]
    print(json.dumps({"set": a.set, "n_files": len(m), "entries": list(ENTRIES), "previous_pins": prev}, indent=1))
    if a.dry_run:
        for k, v in sorted(m.items()):
            print(v[:12], k)
        return 0
    with TrainingRun("M2-orbit", "orbit_round3/code_pin", config={"set": a.set, "entries": list(ENTRIES)},
                     plan_ref="LEAD_RULINGS_ROUND3_20261207_part3.md P3-1; orbit_round3_lead_rulings.md O7") as run:
        r = log_result(workstream="M2-orbit", experiment=CP.EXPERIMENT, model="round3_dev_fits", metric=CP.METRIC,
                       value=float(len(m)), n=len(m), split="code (no data row read)",
                       supersedes=prev[-1] if prev else None,
                       notes="P3-1 pre-review code pin: sha256 of every file the round-3 development fits import "
                             "(static closure of the entry scripts) plus their configurations and data files. The "
                             "code review runs in parallel; a changed file needs a new pin before the next fit.",
                       extra={"pre_review": True, "sha256": m, "entries": list(ENTRIES), "set": a.set,
                              "files_by_entry": per_entry})
        run.metric("n_files", len(m))
        print(json.dumps({"code_pin_row": r["id"], "n_files": len(m)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
