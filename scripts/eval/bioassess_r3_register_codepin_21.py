#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Register the M5-F round-3 code-pin entry **addendum_21**, pre-review (rulings part 3, P3-1): the review's
look-blocking findings C1–C5 (review of addenda 10–15) and the look-stage per-target strongest published comparator.
It builds on addendum_20a (row ac79ba25e7ba, stamped f5ffdf727d63).

    python -B scripts/eval/bioassess_r3_register_codepin_21.py table
    python -B scripts/eval/bioassess_r3_register_codepin_21.py register [--dry-run]
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("bioassess_r3_register_codepin_20a",
                                               Path(__file__).with_name("bioassess_r3_register_codepin_20a.py"))
_R20A = importlib.util.module_from_spec(_spec)
sys.modules["bioassess_r3_register_codepin_20a"] = _R20A
_spec.loader.exec_module(_R20A)
R = _R20A.R

R.ENTRIES = R.ENTRIES + ("scripts/eval/bioassess_r3_register_codepin_21.py",)
R.EXTRA_CODE = R.EXTRA_CODE + ("scripts/eval/bioassess_r3_register_codepin_20a.py",)
R.TESTS = R.TESTS + ("tests/test_bioassess_r3_a21.py",)
R.GOVERNANCE = R.GOVERNANCE + ("docs/preregistration/bioassess_round3_addendum_20a.md",
                               "docs/preregistration/bioassess_round3_deviations_02.md")

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["table", "register"])
    ap.add_argument("--entry", default="docs/preregistration/bioassess_round3_addendum_21.md")
    ap.add_argument("--model", default="bioassess_round3_addendum_21")
    ap.add_argument("--not-pinned", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sys.exit({"table": R.cmd_table, "register": R.cmd_register}[args.cmd](args))
