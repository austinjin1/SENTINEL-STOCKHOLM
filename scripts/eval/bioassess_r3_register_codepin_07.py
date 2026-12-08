#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Register the M5-F round-3 code-pin entry **addendum_07**, pre-review (rulings part 3, P3-1). It is addendum_06 plus
the fixes of the re-check of addenda 02–06 (R1–R8), the budget unit, the R12 disclosure and the `ma` logging change.
It reuses the earlier registrars (unchanged) with extended lists.

    python -B scripts/eval/bioassess_r3_register_codepin_07.py table
    python -B scripts/eval/bioassess_r3_register_codepin_07.py register [--dry-run]
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("bioassess_r3_register_codepin_06",
                                               Path(__file__).with_name("bioassess_r3_register_codepin_06.py"))
_R6 = importlib.util.module_from_spec(_spec)
sys.modules["bioassess_r3_register_codepin_06"] = _R6
_spec.loader.exec_module(_R6)
R = _R6.R

R.ENTRIES = R.ENTRIES + ("scripts/eval/bioassess_r3_register_codepin_07.py",)
R.EXTRA_CODE = R.EXTRA_CODE + ("scripts/eval/bioassess_r3_register_codepin_06.py",)
R.GOVERNANCE = R.GOVERNANCE + ("docs/preregistration/bioassess_round3_addendum_06.md",
                               "docs/preregistration/reviews/bioassess_addenda02_06_recheck_20261208.md")

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["table", "register"])
    ap.add_argument("--entry", default="docs/preregistration/bioassess_round3_addendum_07.md")
    ap.add_argument("--model", default="bioassess_round3_addendum_07")
    ap.add_argument("--not-pinned", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sys.exit({"table": R.cmd_table, "register": R.cmd_register}[args.cmd](args))
