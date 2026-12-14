#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Register the M5-F round-3 code-pin entry **addendum_20a**, pre-review (rulings part 3, P3-1): the UK design's
b2_lgbm_zs (#8's tuned member, formerly the UK worker w1) one area per pass in the member lanes, and the MEMLM lanes'
log prefix. New files only; the runners are unchanged. It builds on addendum_20 (row d5ab966a4e74).

    python -B scripts/eval/bioassess_r3_register_codepin_20a.py table
    python -B scripts/eval/bioassess_r3_register_codepin_20a.py register [--dry-run]
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("bioassess_r3_register_codepin_20",
                                               Path(__file__).with_name("bioassess_r3_register_codepin_20.py"))
_R20 = importlib.util.module_from_spec(_spec)
sys.modules["bioassess_r3_register_codepin_20"] = _R20
_spec.loader.exec_module(_R20)
R = _R20.R

R.ENTRIES = R.ENTRIES + ("scripts/eval/bioassess_r3_register_codepin_20a.py",)
R.EXTRA_CODE = R.EXTRA_CODE + ("scripts/eval/bioassess_r3_register_codepin_20.py",
                               "scripts/eval/bioassess_r3_member_units_20b.sh",
                               "scripts/eval/bioassess_r3_memlm_units_20b.sh")
R.TESTS = R.TESTS + ("tests/test_bioassess_r3_a20a.py",)
R.GOVERNANCE = R.GOVERNANCE + ("docs/preregistration/bioassess_round3_addendum_20.md",)

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["table", "register"])
    ap.add_argument("--entry", default="docs/preregistration/bioassess_round3_addendum_20a.md")
    ap.add_argument("--model", default="bioassess_round3_addendum_20a")
    ap.add_argument("--not-pinned", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sys.exit({"table": R.cmd_table, "register": R.cmd_register}[args.cmd](args))
