#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Write a code-pin row out as a record file the lead can stamp (lead request of 2026-12-08: the NEON pins are
stamped together with their reviews).

**What it writes.** A byte-for-byte JSON copy of the registry row (the same `id`, `timestamp`, `experiment`, files
and sha256s, data pins), plus the review files named on the command line with their sha256. It is written with
an exclusive create, then set to 0444.

**What it reads.** Only `results/registry.jsonl`. It changes no pinned file.

    PYTHONPATH=. python -B scripts/eval/microbe_pin_record.py --row fdc37cc47896 \\
        --review docs/preregistration/reviews/microbe_neon_y1_verify_20261208.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from sentinel.core import paths  # noqa: E402

OUT = REPO / "docs" / "preregistration" / "microbe_code_pins"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--row", required=True)
    ap.add_argument("--review", action="append", default=[])
    a = ap.parse_args(argv)
    row = None
    with open(paths.REGISTRY_PATH) as fh:
        for raw in fh:
            if f'"id": "{a.row}' in raw:
                r = json.loads(raw)
                if r.get("id") == a.row:
                    row = r
    if row is None or not str(row.get("experiment", "")).startswith("microbe_round3/code_pin"):
        raise SystemExit(f"{a.row} is not a microbe_round3 code-pin row")
    reviews = {p: hashlib.sha256((REPO / p).read_bytes()).hexdigest() for p in a.review}
    rec = {"registry_row": row, "reviews": reviews,
           "note": "copy of the registry row, written by scripts/eval/microbe_pin_record.py for the lead's stamp"}
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{row['experiment'].split('/')[-1]}_{a.row}.json"
    fd = os.open(f, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    with os.fdopen(fd, "w") as fh:
        fh.write(json.dumps(rec, indent=1, sort_keys=True))
    os.chmod(f, 0o444)
    print(f.relative_to(REPO), hashlib.sha256(f.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    sys.exit(main())
