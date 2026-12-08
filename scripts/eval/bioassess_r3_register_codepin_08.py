#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Register the M5-F round-3 code-pin entry **addendum_08**, pre-review (rulings part 3, P3-1). It is addendum_07 plus
the four items of the addendum_07 re-check: R2 at 600 tied rows, an R1 negative test, CPU time in the TabPFN worker,
and the comparator-development ledger (G10). It reuses the earlier registrars (unchanged) with extended lists.

    python -B scripts/eval/bioassess_r3_register_codepin_08.py table
    python -B scripts/eval/bioassess_r3_register_codepin_08.py register [--dry-run]
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("bioassess_r3_register_codepin_07",
                                               Path(__file__).with_name("bioassess_r3_register_codepin_07.py"))
_R7 = importlib.util.module_from_spec(_spec)
sys.modules["bioassess_r3_register_codepin_07"] = _R7
_spec.loader.exec_module(_R7)
R = _R7.R

R.ENTRIES = R.ENTRIES + ("scripts/eval/bioassess_r3_register_codepin_08.py", "sentinel/models/bioassess/fledger.py",
                         "scripts/eval/bioassess_r3_ledger.py")
R.EXTRA_CODE = R.EXTRA_CODE + ("scripts/eval/bioassess_r3_register_codepin_07.py",)
R.TESTS = R.TESTS + ("tests/test_bioassess_f_ledger.py",)
R.GOVERNANCE = R.GOVERNANCE + ("docs/preregistration/bioassess_round3_addendum_07.md",
                               "docs/preregistration/reviews/bioassess_addendum07_recheck_20261208.md")

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["table", "register"])
    ap.add_argument("--entry", default="docs/preregistration/bioassess_round3_addendum_08.md")
    ap.add_argument("--model", default="bioassess_round3_addendum_08")
    ap.add_argument("--not-pinned", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sys.exit({"table": R.cmd_table, "register": R.cmd_register}[args.cmd](args))
