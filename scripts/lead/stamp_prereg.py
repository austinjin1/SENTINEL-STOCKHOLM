"""Lead stamp of a pre-registration document (round 3 onward).

Writes ONE registry row, `<workstream>/prereg_snapshot`, recording the sha256 of every stamped file. It refuses to
write the row when any of the following holds:

* a stamped file is missing or still writable (it must already be chmod 0444);
* an ``--expect`` sha256 prefix does not match the file on disk;
* ``--written-by lead`` is absent.

Without ``--register`` it is a dry run: it prints the row and writes nothing.

Example:
    python -B scripts/lead/stamp_prereg.py --workstream chemtox --metric round3_amendment_stamp \\
        --file docs/preregistration/chemtox_round3_amendment.md --expect e37a1d32d7a93b7d \\
        --file docs/preregistration/chemtox_round3_lead_rulings.md \\
        --notes "Lead stamp of ..." --written-by lead --register
"""
from __future__ import annotations

import argparse
import json
import os
import stat
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from sentinel.core.registry import file_sha256, log_result  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workstream", required=True, help="registry workstream key, e.g. chemtox")
    ap.add_argument("--experiment", default=None,
                    help="registry experiment; default '<workstream>/prereg_snapshot'. Some guards (e.g. "
                         "sentinel/models/microbe/stamp.py) look for a fixed experiment such as microbe/prereg_snapshot")
    ap.add_argument("--metric", required=True, help="e.g. round3_amendment_stamp")
    ap.add_argument("--file", action="append", required=True, help="a stamped file (repeatable), repo-relative")
    ap.add_argument("--expect", action="append", default=[],
                    help="expected sha256 prefix, one per --file in order; '-' to skip a file")
    ap.add_argument("--notes", required=True)
    ap.add_argument("--supersedes", default=None, help="registry id this row supersedes (append-only correction)")
    ap.add_argument("--written-by", required=True)
    ap.add_argument("--register", action="store_true")
    a = ap.parse_args(argv)

    if a.written_by != "lead":
        ap.error("--written-by must be 'lead': only the lead stamps")
    expects = a.expect + ["-"] * (len(a.file) - len(a.expect))
    pins: dict[str, str] = {}
    for rel, exp in zip(a.file, expects):
        p = REPO / rel
        if not p.is_file():
            raise SystemExit(f"REFUSED: missing {rel}")
        if os.stat(p).st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH):
            raise SystemExit(f"REFUSED: {rel} is writable; chmod 0444 it before stamping")
        sha = file_sha256(p)
        if exp != "-" and not sha.startswith(exp):
            raise SystemExit(f"REFUSED: {rel} sha256 {sha[:16]} does not start with expected {exp}")
        pins[rel] = sha

    experiment = a.experiment or f"{a.workstream}/prereg_snapshot"
    # extra.sha256 maps every stamped repo-relative path to its sha256: the form workstream stamp guards read
    row = dict(workstream=a.workstream, experiment=experiment, model="prereg_snapshot",
               metric=a.metric, value=float(len(pins)), split="prereg", config=pins, artifacts=list(pins),
               supersedes=a.supersedes,
               notes=a.notes, extra={"written_by": "lead", "sha256": dict(pins),
                                     "stamp_script": "scripts/lead/stamp_prereg.py"})
    if not a.register:
        print(json.dumps(row, indent=2))
        print("dry run: nothing written (pass --register to write)")
        return 0
    entry = log_result(**row)
    print(f"stamp row {entry['id']} written: {experiment} {a.metric}, {len(pins)} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
