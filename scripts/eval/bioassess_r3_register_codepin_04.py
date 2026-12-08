#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Register the M5-F round-3 code-pin entry **addendum_04**, pre-review (rulings part 3, P3-1). It is addendum_03 plus
the MEMLMc probe's CPU-time measurement. It reuses the addendum_01–03 registrars (unchanged) with extended lists.

    python -B scripts/eval/bioassess_r3_register_codepin_04.py table
    python -B scripts/eval/bioassess_r3_register_codepin_04.py register [--dry-run]
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("bioassess_r3_register_codepin_03",
                                               Path(__file__).with_name("bioassess_r3_register_codepin_03.py"))
_R3 = importlib.util.module_from_spec(_spec)
sys.modules["bioassess_r3_register_codepin_03"] = _R3
_spec.loader.exec_module(_R3)
R = _R3.R

R.ENTRIES = R.ENTRIES + ("scripts/eval/bioassess_r3_register_codepin_04.py",)
R.EXTRA_CODE = R.EXTRA_CODE + ("scripts/eval/bioassess_r3_register_codepin_03.py",)
R.GOVERNANCE = R.GOVERNANCE + ("docs/preregistration/bioassess_round3_addendum_03.md",)

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["table", "register"])
    ap.add_argument("--entry", default="docs/preregistration/bioassess_round3_addendum_04.md")
    ap.add_argument("--model", default="bioassess_round3_addendum_04")
    ap.add_argument("--not-pinned", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sys.exit({"table": R.cmd_table, "register": R.cmd_register}[args.cmd](args))
