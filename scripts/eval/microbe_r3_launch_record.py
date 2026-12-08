#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Before DG-A starts: one registry row recording the sha256 of its launcher and of its D4-3 checkpoint script (lead
instruction of 2026-12-08, R7).

**Why a row rather than the code pin.** Neither script goes into the R3-A code pin `1d912b75f92b`, because that
would change the pin that the PASS re-check names. Both scripts are launch and reporting tools: they fit nothing.

The row also records:
- the PASS review the launcher passes to the driver, with its sha256;
- the code-pin row that review names.

Experiment `microbe_round3/r3a_dga_launch`, split `neon_dev/r3a`.

    PYTHONPATH=. python -B scripts/eval/microbe_r3_launch_record.py --review <review.md>
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from sentinel.core import paths  # noqa: E402

PIN = "1d912b75f92b"


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(argv=None) -> int:
    from sentinel.core.registry import log_result

    ap = argparse.ArgumentParser()
    ap.add_argument("--review", required=True)
    a = ap.parse_args(argv)
    files = {"sentinel_runs/microbe/round3/r3a_dga_slot.sh": paths.RUNS_ROOT / "microbe" / "round3" / "r3a_dga_slot.sh",
             "scripts/eval/microbe_r3_reproject.py": REPO / "scripts" / "eval" / "microbe_r3_reproject.py"}
    review = REPO / a.review
    if PIN not in review.read_text():
        raise SystemExit(f"{review.name} does not name the R3-A code pin {PIN}")
    extra = {"files": {k: sha(p) for k, p in files.items()},
             "review": {"path": a.review, "sha256": sha(review)}, "code_pin_row": PIN,
             "rule": "lead instruction 2026-12-08 (R7): record, do not pin into 1d912b75f92b"}
    row = log_result(workstream="M3-microbe", experiment="microbe_round3/r3a_dga_launch", model="r3a_seqshare_x",
                     metric="n_files", value=float(len(files)), split="neon_dev/r3a", extra=extra,
                     notes="DG-A launcher and checkpoint script, recorded before DG-A starts")
    print(row["id"], extra)
    return 0


if __name__ == "__main__":
    sys.exit(main())
