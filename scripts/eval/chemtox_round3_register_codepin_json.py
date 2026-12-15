#!/usr/bin/env python
"""Register a code-pin entry from a JSON file list (P3-1 step 1; review F7/F11).

The list lives in ``docs/preregistration/chemtox_round3_addendum_<NN>_files.json``, so registering
a pin never edits a pinned script again — the defect disclosed for addendum 02 and ruled on by the
lead. Re-hashes every listed file and refuses to register on any mismatch.

    python -B scripts/eval/chemtox_round3_register_codepin_json.py --addendum 03
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sentinel.core import registry
from sentinel.core.runlog import TrainingRun

REPO = Path("/home/bcheng/STOCKHOLM/SENTINEL-STOCKHOLM")
DATA = Path("/home/bcheng/STOCKHOLM/sentinel_data")

def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--addendum", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    lp = REPO / f"docs/preregistration/chemtox_round3_addendum_{a.addendum}_files.json"
    spec = json.loads(lp.read_text())
    files, drift = {}, []
    for rel, want in spec["files"].items():
        p = (DATA / rel[len("$DATA/"):]) if rel.startswith("$DATA/") else (REPO / rel)
        if not p.is_file():
            drift.append((rel, "MISSING")); continue
        got = sha(p)
        files[rel] = got
        if got != want:
            drift.append((rel, f"{got[:12]} != listed {want[:12]}"))
    if drift:
        raise SystemExit(f"refusing to register, {len(drift)} file(s) drifted: {drift[:6]}")
    entry = {"addendum": a.addendum, "files": files, "n_files": len(files)}
    entry_sha = hashlib.sha256(
        json.dumps(entry, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if a.dry_run:
        print(json.dumps({"entry_sha256": entry_sha, "n_files": len(files)}, indent=1)); return 0
    with TrainingRun(workstream="chemtox", experiment="chemtox_round3_codepin",
                     config={"addendum": a.addendum, "n_files": len(files),
                             "file_list": str(lp.relative_to(REPO))},
                     plan_ref="docs/plans/round3/LEAD_RULINGS_ROUND3_20261207_part3.md#P3-1") as run:
        row = registry.log_result(
            workstream="chemtox", experiment="chemtox/prereg_snapshot",
            model=f"chemtox_round3_addendum_{a.addendum}", metric="codepin_entry",
            value=float(len(files)), split="prereg", n=len(files),
            notes=("P3-1 step 1: round-3 code-pin entry, PRE-REVIEW, file list in JSON (F7/F11). "
                   "Development fits run under it; nothing is final until the review passes and "
                   "the lead stamps it."),
            extra={"pre_review": True, "written_by": "workstream", "addendum": a.addendum,
                   "codepin_sha256": entry_sha, "file_list": str(lp.relative_to(REPO)),
                   "file_list_sha256": sha(lp), "files": files,
                   "awaiting": ["independent review", "lead stamp"]})
        run.note(f"code-pin {entry_sha[:16]} over {len(files)} files; row {row['id']}")
        run.metric("codepin_files", float(len(files)))
    print(json.dumps({"row_id": row["id"], "codepin_sha256": entry_sha,
                      "n_files": len(files)}, indent=1))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
