#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""O32 (lead rulings 08, row b94009b10d5d): register a pin row of the static import closure of
scripts/train/orbitv2_comparators.py (47 files) plus the 4 arm configs, by sha256. Registering changes no file. The lead
runs an external hash check against this row immediately before select and before finalize.

    python -B scripts/adhoc/orbit/orbit_r3_cmp_pin.py [--dry-run]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from sentinel.core.registry import log_result, read_registry  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402
from sentinel.models.orbit_v3 import codepin as CP  # noqa: E402

ENTRY = "scripts/train/orbitv2_comparators.py"
ARM_CONFIGS = tuple(f"configs/orbit_v2/{a}.yaml" for a in ("a0", "a1_c1", "a1_c2", "a1_c3"))
EXPERIMENT = "orbit_round3/cmp_code_pin"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    closure = sorted(set(CP._closure_tool().static_closure((ENTRY,))))
    if len(closure) != 47:
        raise SystemExit(f"closure has {len(closure)} files, rulings 08 O32 names 47")
    files = closure + list(ARM_CONFIGS)
    m = {f: hashlib.sha256((REPO / f).read_bytes()).hexdigest() for f in files}
    prev = [r["id"] for r in read_registry() if r.get("experiment") == EXPERIMENT]
    print(json.dumps({"n_closure": len(closure), "n_files": len(m), "previous": prev}, indent=1))
    for k in sorted(m):
        print(m[k][:16], k)
    if a.dry_run:
        return 0
    with TrainingRun("M2-orbit", EXPERIMENT, config={"entry": ENTRY}, plan_ref="orbit_round3_lead_rulings_08.md O32") as run:
        r = log_result(workstream="M2-orbit", experiment=EXPERIMENT, model="orbitv2_comparators", metric="n_files_pinned",
                       value=float(len(m)), n=len(m), split="code (no data row read)", supersedes=prev[-1] if prev else None,
                       notes="O32: sha256 of orbitv2_comparators.py's 47-file static import closure plus the 4 arm configs; "
                             "the lead's external hash check runs against this row before select and before finalize",
                       extra={"sha256": m, "entry": ENTRY, "n_closure": len(closure), "arm_configs": list(ARM_CONFIGS),
                              "rulings_row": "b94009b10d5d"})
        run.metric("n_files", len(m))
        print(json.dumps({"pin_row": r["id"], "timestamp": r["timestamp"], "n_files": len(m)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
