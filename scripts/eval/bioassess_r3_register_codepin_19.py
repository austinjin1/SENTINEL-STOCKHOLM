#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Register the M5-F round-3 code-pin entry **addendum_19**, pre-review (rulings part 3, P3-1): addendum_18a plus NEW
FILES ONLY, so every run under addendum_18a keeps its pin. Scheduling only (lead, 2026-12-08): the per-unit MEMLM
launcher with up to 6 lanes (`bioassess_r3_memlm_units_19.sh`), the CPU part of the post-G4 run under M5's budget
(`bioassess_r3_postg4_cpu_19.sh`), and the CPU rules both source (`bioassess_r3_cpu_rules_19.sh`). No model code,
input, form or variant of MEMLM changes.

    python -B scripts/eval/bioassess_r3_register_codepin_19.py table
    python -B scripts/eval/bioassess_r3_register_codepin_19.py register [--dry-run]
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("bioassess_r3_register_codepin_18a",
                                               Path(__file__).with_name("bioassess_r3_register_codepin_18a.py"))
_R18A = importlib.util.module_from_spec(_spec)
sys.modules["bioassess_r3_register_codepin_18a"] = _R18A
_spec.loader.exec_module(_R18A)
R = _R18A.R

R.ENTRIES = R.ENTRIES + ("scripts/eval/bioassess_r3_register_codepin_19.py",)
R.EXTRA_CODE = R.EXTRA_CODE + ("scripts/eval/bioassess_r3_register_codepin_18a.py",
                               "scripts/eval/bioassess_r3_cpu_rules_19.sh", "scripts/eval/bioassess_r3_memlm_units_19.sh",
                               "scripts/eval/bioassess_r3_postg4_cpu_19.sh")
R.TESTS = R.TESTS + ("tests/test_bioassess_r3_a19.py",)
R.GOVERNANCE = R.GOVERNANCE + ("docs/preregistration/bioassess_round3_addendum_18a.md",)

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["table", "register"])
    ap.add_argument("--entry", default="docs/preregistration/bioassess_round3_addendum_19.md")
    ap.add_argument("--model", default="bioassess_round3_addendum_19")
    ap.add_argument("--not-pinned", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sys.exit({"table": R.cmd_table, "register": R.cmd_register}[args.cmd](args))
