#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Register the M5-F round-3 code-pin entry **addendum_16**, pre-review (rulings part 3, P3-1). It is addendum_15 plus:
- the fix of `fdesign.build_dev`: the UK-only targets (TON, alkalinity) have no French label rule and stay missing on
  French rows (the post-G4 run of 2026-12-08 stopped at the labelled design);
- `bioassess_r3_postg4_16.sh`, the post-G4 launcher that replaces `_14` (chemistry recorded, so skipped; no MEMLM lane
  of its own; x2 resumes after the references);
- `bioassess_r3_memlm_lanes_16.sh`, MEMLM as a work-item queue in two lanes (M1 from the end of the prep, M2 once w1
  is done).

    python -B scripts/eval/bioassess_r3_register_codepin_16.py table
    python -B scripts/eval/bioassess_r3_register_codepin_16.py register [--dry-run]
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("bioassess_r3_register_codepin_15",
                                               Path(__file__).with_name("bioassess_r3_register_codepin_15.py"))
_R15 = importlib.util.module_from_spec(_spec)
sys.modules["bioassess_r3_register_codepin_15"] = _R15
_spec.loader.exec_module(_R15)
R = _R15.R

R.ENTRIES = R.ENTRIES + ("scripts/eval/bioassess_r3_register_codepin_16.py",)
R.EXTRA_CODE = R.EXTRA_CODE + ("scripts/eval/bioassess_r3_register_codepin_15.py",
                               "scripts/eval/bioassess_r3_postg4_16.sh", "scripts/eval/bioassess_r3_memlm_lanes_16.sh")
R.TESTS = R.TESTS + ("tests/test_bioassess_r3_a16.py",)
R.GOVERNANCE = R.GOVERNANCE + ("docs/preregistration/bioassess_round3_addendum_15.md",)

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["table", "register"])
    ap.add_argument("--entry", default="docs/preregistration/bioassess_round3_addendum_16.md")
    ap.add_argument("--model", default="bioassess_round3_addendum_16")
    ap.add_argument("--not-pinned", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sys.exit({"table": R.cmd_table, "register": R.cmd_register}[args.cmd](args))
