#!/usr/bin/env python
"""Register the M4 round-3 **code-pin entry** (ruling P3-1 step 1), pre-review.

P3-1 replaces the S5 pre-fit gate: the workstream registers the code-pin entry — the file list with
the sha256 of every round-3 code and data file a fit uses — **from a script file**, with
``extra.pre_review = true``, and development fits may then start at once. Every development row
written before the review passes carries ``extra.pre_review = true`` and the sha256 of this entry.

    python -B scripts/eval/chemtox_round3_register_codepin.py --addendum 01

It re-hashes every file listed below, refuses to register if any is missing, and records the hashes
in the row so the entry is self-contained. It writes exactly one registry row and fits nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sentinel.core import registry                                      # noqa: E402
from sentinel.core.runlog import TrainingRun                            # noqa: E402

REPO = Path("/home/bcheng/STOCKHOLM/SENTINEL-STOCKHOLM")
DATA = Path("/home/bcheng/STOCKHOLM/sentinel_data")

CODE = [
    "sentinel/models/chemtox/arch_v3_aux.py",
    "sentinel/models/chemtox/arch_v3.py",
    "sentinel/models/chemtox/arch_v3_mmoe.py",
    "sentinel/models/chemtox/round3.py",
    "scripts/train/chemtox_arch_v3_rerun.py",
    "scripts/train/chemtox_arch_v3_mmoe.py",
    "scripts/eval/chemtox_round3_build_blocks.py",
    "scripts/eval/chemtox_arch_v2_build_protected_labels.py",
    "scripts/eval/chemtox_round3_register_codepin.py",
    "tests/test_chemtox_arch_v3_foldleak.py",
    # addendum 02
    "sentinel/models/chemtox/ladder_data.py",
    "sentinel/models/chemtox/ladder.py",
    "sentinel/models/chemtox/trident2_reimpl.py",
    "scripts/train/chemtox_round3_p1.py",
    "tests/test_chemtox_ladder.py",
]
GOVERNANCE = [
    "docs/preregistration/chemtox_round3_addendum_01.md",
    "docs/preregistration/chemtox_round3_addendum_02.md",
    "docs/preregistration/chemtox_round3_amendment.md",
    "docs/preregistration/chemtox_round3_lead_rulings.md",
    "docs/preregistration/chemtox_arch_v2_pins.json",
    "docs/preregistration/chemtox_arch_v2_lead_rulings.md",
    "docs/records/chemtox_c2_deviation_2026-12-07.md",
]
DATA_FILES = [
    "processed/chemtox_round3/BLOCKS.json",
    "processed/chemtox_round3/chemtox_round3_T7_balanced.parquet",
    "processed/chemtox_round3/chemtox_round3_T7_natural.parquet",
    "processed/chemtox_round3/chemtox_round3_T8_balanced.parquet",
    "processed/chemtox_round3/chemtox_round3_T8_natural.parquet",
    "processed/ecotox/ecotox_aquatic.parquet",
    "processed/chemtox_arch_v2/chemtox_t1t6_split_v2.parquet",
]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--addendum", default="01")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    files: dict[str, str] = {}
    missing: list[str] = []
    for rel in CODE + GOVERNANCE:
        p = REPO / rel
        (files.__setitem__(rel, sha(p)) if p.is_file() else missing.append(rel))
    for rel in DATA_FILES:
        p = DATA / rel
        (files.__setitem__(f"$DATA/{rel}", sha(p)) if p.is_file() else missing.append(rel))
    if missing:
        raise SystemExit(f"refusing to register: missing files {missing}")

    entry = {"addendum": args.addendum, "files": files, "n_files": len(files)}
    entry_sha = hashlib.sha256(
        json.dumps(entry, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    if args.dry_run:
        print(json.dumps({"entry_sha256": entry_sha, **entry}, indent=1))
        return 0

    with TrainingRun(workstream="chemtox", experiment="chemtox_round3_codepin",
                     config={"addendum": args.addendum, "n_files": len(files)},
                     plan_ref="docs/plans/round3/LEAD_RULINGS_ROUND3_20261207_part3.md#P3-1") as run:
        row = registry.log_result(
            workstream="chemtox", experiment="chemtox/prereg_snapshot",
            model="chemtox_round3_addendum_01", metric="codepin_entry",
            value=float(len(files)), split="prereg", n=len(files),
            notes=("P3-1 step 1: the round-3 code-pin entry, registered PRE-REVIEW. Development "
                   "fits run under it immediately; nothing is final until the independent review "
                   "passes and the lead stamps it (no final selection, no seeds-for-the-look, no "
                   "FREEZE, no test look). Amendment e37a1d32..., rulings 433ca0fb..."),
            extra={"pre_review": True, "written_by": "workstream",
                   "codepin_sha256": entry_sha, "addendum": args.addendum,
                   "files": files,
                   "awaiting": ["independent review (P3-1 step 4)", "lead stamp (P3-1 step 5)"],
                   "not_pinned_yet": ["new MMoE runner with a fair epoch budget",
                                      "CPU published arms", "ecotox_aquatic_v2 builder + "
                                      "sensitivity", "D3 loader", "P2 XSL head"]})
        run.note(f"code-pin entry {entry_sha[:16]} over {len(files)} files; row {row['id']}")
        run.metric("codepin_files", float(len(files)))
    print(json.dumps({"row_id": row["id"], "codepin_sha256": entry_sha,
                      "n_files": len(files)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
