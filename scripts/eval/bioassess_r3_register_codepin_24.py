#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Register the M5-F round-3 code-pin entry **addendum_24**, pre-review (rulings part 3, P3-1): the lead's novelty
pass of 2026-12-15 (row 5aca0a17e7da) and its ruling on the signature clause under T-1 (row 123a88bd5ed9). Wording
only. It builds on addendum_23 and RE-PINS `scripts/eval/bioassess_f_final.py`.

    python -B scripts/eval/bioassess_r3_register_codepin_24.py table
    python -B scripts/eval/bioassess_r3_register_codepin_24.py register [--dry-run]
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("bioassess_r3_register_codepin_23",
                                               Path(__file__).with_name("bioassess_r3_register_codepin_23.py"))
_P = importlib.util.module_from_spec(_spec)
sys.modules["bioassess_r3_register_codepin_23"] = _P
_spec.loader.exec_module(_P)
R = _P.R

R.ENTRIES = R.ENTRIES + ("scripts/eval/bioassess_r3_register_codepin_24.py",)
R.EXTRA_CODE = R.EXTRA_CODE + ("scripts/eval/bioassess_r3_register_codepin_23.py",)
R.TESTS = R.TESTS + ("tests/test_bioassess_r3_a24.py",)
R.GOVERNANCE = R.GOVERNANCE + ("docs/preregistration/bioassess_round3_addendum_23.md",
                               "docs/preregistration/bioassess_round3_lead_ruling_signature_clause_20261215.md",
                               # Stamped after a23 registered, so it cannot be inherited: it is the authority for the
                               # one permission this entry grants (the two T-2 exempt fields), stamp row 1eab9fdf3377.
                               "docs/preregistration/bioassess_round3_lead_ruling_signature_clause_20261215_erratum.md",
                               "docs/novelty_checks/bioassess_round3_lead_pass_20261215.md")

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["table", "register"])
    ap.add_argument("--entry", default="docs/preregistration/bioassess_round3_addendum_24.md")
    ap.add_argument("--model", default="bioassess_round3_addendum_24")
    ap.add_argument("--not-pinned", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sys.exit({"table": R.cmd_table, "register": R.cmd_register}[args.cmd](args))
