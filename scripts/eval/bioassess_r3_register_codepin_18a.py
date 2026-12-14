#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Register the M5-F round-3 code-pin entry **addendum_18a**, pre-review (rulings part 3, P3-1): addendum_18 plus the
two conditions of the reviewer's re-check of addendum_18. (1) An "@nrsa" member of F-Z's strongest baseline ensemble is
refitted out of fold on UK + NRSA, the pool of its stored predictions. (2) R18-1: the tests' all-f code pin is refused
outside a test sandbox, so no test writes into the real registry. It cites the lead's confirmations B13 (row
`4d664e2ba7ab`) and B13a (row `5643a442022a`), which change no code.

    python -B scripts/eval/bioassess_r3_register_codepin_18a.py table
    python -B scripts/eval/bioassess_r3_register_codepin_18a.py register [--dry-run]
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("bioassess_r3_register_codepin_18",
                                               Path(__file__).with_name("bioassess_r3_register_codepin_18.py"))
_R18 = importlib.util.module_from_spec(_spec)
sys.modules["bioassess_r3_register_codepin_18"] = _R18
_spec.loader.exec_module(_R18)
R = _R18.R

R.ENTRIES = R.ENTRIES + ("scripts/eval/bioassess_r3_register_codepin_18a.py",)
R.EXTRA_CODE = R.EXTRA_CODE + ("scripts/eval/bioassess_r3_register_codepin_18.py",)
R.TESTS = R.TESTS + ("tests/test_bioassess_r3_a18a.py",)
R.GOVERNANCE = R.GOVERNANCE + ("docs/preregistration/bioassess_round3_addendum_18.md",
                               "docs/preregistration/bioassess_round3_lead_ruling_b13_20261208.md",
                               "docs/preregistration/bioassess_round3_lead_ruling_b13a_20261208.md",
                               "docs/preregistration/reviews/bioassess_addendum18_recheck_20261208.md",
                               "docs/preregistration/bioassess_round3_lead_note_test_artefact_rows_20261209.md")

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["table", "register"])
    ap.add_argument("--entry", default="docs/preregistration/bioassess_round3_addendum_18a.md")
    ap.add_argument("--model", default="bioassess_round3_addendum_18a")
    ap.add_argument("--not-pinned", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sys.exit({"table": R.cmd_table, "register": R.cmd_register}[args.cmd](args))
