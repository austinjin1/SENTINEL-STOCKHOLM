#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Register the M5-F round-3 code-pin entry **addendum_06**, pre-review (rulings part 3, P3-1). It is addendum_05 plus:
* the UK-design BioSet-MA fits (#7, #10), opened by the lead's ruling of 2026-12-08;
* the French design builder and the label builder (written, tested on synthetic data, not yet used by any fit).

It reuses the earlier registrars (unchanged) with extended lists.

    python -B scripts/eval/bioassess_r3_register_codepin_06.py table
    python -B scripts/eval/bioassess_r3_register_codepin_06.py register [--dry-run]
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("bioassess_r3_register_codepin_05",
                                               Path(__file__).with_name("bioassess_r3_register_codepin_05.py"))
_R5 = importlib.util.module_from_spec(_spec)
sys.modules["bioassess_r3_register_codepin_05"] = _R5
_spec.loader.exec_module(_R5)
R = _R5.R

R.ENTRIES = R.ENTRIES + ("scripts/eval/bioassess_r3_register_codepin_06.py", "sentinel/models/bioassess/ffrance.py",
                         "sentinel/models/bioassess/flabels.py")
R.EXTRA_CODE = R.EXTRA_CODE + ("scripts/eval/bioassess_r3_register_codepin_05.py",
                               "scripts/eval/bioassess_r3_ma_loop.sh")
R.TESTS = R.TESTS + ("tests/test_bioassess_f_france.py", "tests/test_bioassess_f_labels.py")
R.GOVERNANCE = R.GOVERNANCE + ("docs/preregistration/bioassess_round3_addendum_05.md",)

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["table", "register"])
    ap.add_argument("--entry", default="docs/preregistration/bioassess_round3_addendum_06.md")
    ap.add_argument("--model", default="bioassess_round3_addendum_06")
    ap.add_argument("--not-pinned", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sys.exit({"table": R.cmd_table, "register": R.cmd_register}[args.cmd](args))
