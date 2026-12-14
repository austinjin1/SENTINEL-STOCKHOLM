#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Register the M5-F round-3 code-pin entry **addendum_19a**, pre-review (rulings part 3, P3-1): addendum_19 plus NEW
FILES ONLY, so every run under addendum_19 keeps its pin. Launcher only (lead, 2026-12-09): the tuned-GBM references
run one target per pass (`bioassess_r3_tuned_units_19a.sh`), and the CPU part of the post-G4 run drops them
(`bioassess_r3_postg4_cpu_19a.sh`). No model, grid, inner CV, seed or feature changes.

    python -B scripts/eval/bioassess_r3_register_codepin_19a.py table
    python -B scripts/eval/bioassess_r3_register_codepin_19a.py register [--dry-run]
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("bioassess_r3_register_codepin_19",
                                               Path(__file__).with_name("bioassess_r3_register_codepin_19.py"))
_R19 = importlib.util.module_from_spec(_spec)
sys.modules["bioassess_r3_register_codepin_19"] = _R19
_spec.loader.exec_module(_R19)
R = _R19.R

R.ENTRIES = R.ENTRIES + ("scripts/eval/bioassess_r3_register_codepin_19a.py",)
R.EXTRA_CODE = R.EXTRA_CODE + ("scripts/eval/bioassess_r3_register_codepin_19.py",
                               "scripts/eval/bioassess_r3_tuned_units_19a.sh", "scripts/eval/bioassess_r3_postg4_cpu_19a.sh")
R.TESTS = R.TESTS + ("tests/test_bioassess_r3_a19a.py",)
R.GOVERNANCE = R.GOVERNANCE + ("docs/preregistration/bioassess_round3_addendum_19.md",)

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["table", "register"])
    ap.add_argument("--entry", default="docs/preregistration/bioassess_round3_addendum_19a.md")
    ap.add_argument("--model", default="bioassess_round3_addendum_19a")
    ap.add_argument("--not-pinned", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sys.exit({"table": R.cmd_table, "register": R.cmd_register}[args.cmd](args))
