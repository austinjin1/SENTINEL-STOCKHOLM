#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Register the M5-F round-3 code-pin entry **addendum_17c**, pre-review (rulings part 3, P3-1). It is addendum_17b
plus NEW FILES ONLY, so the French run under addendum_17b keeps its pin: the cost probe of MEMLM's two diatom variants
(review item B7). The lead asked for a measured cost before ruling on them. The probe times one unit of the authors'
code and stores no prediction.

    python -B scripts/eval/bioassess_r3_register_codepin_17c.py table
    python -B scripts/eval/bioassess_r3_register_codepin_17c.py register [--dry-run]
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("bioassess_r3_register_codepin_17b",
                                               Path(__file__).with_name("bioassess_r3_register_codepin_17b.py"))
_R17B = importlib.util.module_from_spec(_spec)
sys.modules["bioassess_r3_register_codepin_17b"] = _R17B
_spec.loader.exec_module(_R17B)
R = _R17B.R

R.ENTRIES = R.ENTRIES + ("scripts/eval/bioassess_r3_register_codepin_17c.py",
                         "scripts/eval/bioassess_r3_memlm_dia_probe.py")
R.EXTRA_CODE = R.EXTRA_CODE + ("scripts/eval/bioassess_r3_register_codepin_17b.py",)
R.TESTS = R.TESTS + ("tests/test_bioassess_r3_a17c.py",)
R.GOVERNANCE = R.GOVERNANCE + ("docs/preregistration/bioassess_round3_addendum_17b.md",)

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["table", "register"])
    ap.add_argument("--entry", default="docs/preregistration/bioassess_round3_addendum_17c.md")
    ap.add_argument("--model", default="bioassess_round3_addendum_17c")
    ap.add_argument("--not-pinned", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sys.exit({"table": R.cmd_table, "register": R.cmd_register}[args.cmd](args))
