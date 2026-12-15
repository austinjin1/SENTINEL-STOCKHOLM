#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Register the M5-F round-3 code-pin entry **addendum_22**, pre-review (rulings part 3, P3-1): the replicate seeds 1
and 2 of the confirmatory candidates and their B1 members (protocol §9.3, §7), and the look's per-seed input manifest.
It builds on addendum_21a.

    python -B scripts/eval/bioassess_r3_register_codepin_22.py table
    python -B scripts/eval/bioassess_r3_register_codepin_22.py register [--dry-run]
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("bioassess_r3_register_codepin_21a",
                                               Path(__file__).with_name("bioassess_r3_register_codepin_21a.py"))
_P = importlib.util.module_from_spec(_spec)
sys.modules["bioassess_r3_register_codepin_21a"] = _P
_spec.loader.exec_module(_P)
R = _P.R

R.ENTRIES = R.ENTRIES + ("scripts/eval/bioassess_r3_register_codepin_22.py",)
R.EXTRA_CODE = R.EXTRA_CODE + ("scripts/eval/bioassess_r3_register_codepin_21a.py",)
R.TESTS = R.TESTS + ("tests/test_bioassess_r3_a22.py",)
R.GOVERNANCE = R.GOVERNANCE + ("docs/preregistration/bioassess_round3_addendum_21a.md",)

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["table", "register"])
    ap.add_argument("--entry", default="docs/preregistration/bioassess_round3_addendum_22.md")
    ap.add_argument("--model", default="bioassess_round3_addendum_22")
    ap.add_argument("--not-pinned", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sys.exit({"table": R.cmd_table, "register": R.cmd_register}[args.cmd](args))
