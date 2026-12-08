#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Register the M5-F round-3 code-pin entry **addendum_05**, pre-review (rulings part 3, P3-1). It is addendum_04 plus
the lead's rulings of 2026-12-08 on MEMLM / MEMLMc scope (comparator table) and F8 (TabPFN may be the swap partner).
It reuses the addendum_01–04 registrars (unchanged) with extended lists.

    python -B scripts/eval/bioassess_r3_register_codepin_05.py table
    python -B scripts/eval/bioassess_r3_register_codepin_05.py register [--dry-run]
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("bioassess_r3_register_codepin_04",
                                               Path(__file__).with_name("bioassess_r3_register_codepin_04.py"))
_R4 = importlib.util.module_from_spec(_spec)
sys.modules["bioassess_r3_register_codepin_04"] = _R4
_spec.loader.exec_module(_R4)
R = _R4.R

R.ENTRIES = R.ENTRIES + ("scripts/eval/bioassess_r3_register_codepin_05.py",)
R.EXTRA_CODE = R.EXTRA_CODE + ("scripts/eval/bioassess_r3_register_codepin_04.py",)
R.GOVERNANCE = R.GOVERNANCE + ("docs/preregistration/bioassess_round3_addendum_04.md",)

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["table", "register"])
    ap.add_argument("--entry", default="docs/preregistration/bioassess_round3_addendum_05.md")
    ap.add_argument("--model", default="bioassess_round3_addendum_05")
    ap.add_argument("--not-pinned", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sys.exit({"table": R.cmd_table, "register": R.cmd_register}[args.cmd](args))
