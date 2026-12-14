#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Register the M5-F round-3 code-pin entry **addendum_18**, pre-review (rulings part 3, P3-1): stage B of the review
fix order, before any candidate number. It holds the fixes of review items B1-B12
(`docs/preregistration/reviews/bioassess_addenda10_15_review_20261208.md`, with the lead's B6 ruling), the tests the
reviewer asked for in the re-check of addendum_17 (S1, S2), and MEMLM's diatom variants under lead ruling B7 (row
`3e6181336374`) and its clarification B7a (row `0ac9b177fc94`). It changes the French runner, the MEMLM runner and the
UK runner, so every loop under an earlier entry switches over at its pass boundary (`bioassess_r3_postg4_18.sh`,
`bioassess_r3_memlm_lanes_18.sh`).

    python -B scripts/eval/bioassess_r3_register_codepin_18.py table
    python -B scripts/eval/bioassess_r3_register_codepin_18.py register [--dry-run]
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("bioassess_r3_register_codepin_17c",
                                               Path(__file__).with_name("bioassess_r3_register_codepin_17c.py"))
_R17C = importlib.util.module_from_spec(_spec)
sys.modules["bioassess_r3_register_codepin_17c"] = _R17C
_spec.loader.exec_module(_R17C)
R = _R17C.R

R.ENTRIES = R.ENTRIES + ("scripts/eval/bioassess_r3_register_codepin_18.py",)
R.EXTRA_CODE = R.EXTRA_CODE + ("scripts/eval/bioassess_r3_register_codepin_17c.py",
                               "scripts/eval/bioassess_r3_postg4_18.sh", "scripts/eval/bioassess_r3_memlm_lanes_18.sh")
R.TESTS = R.TESTS + ("tests/test_bioassess_r3_a18.py",)
R.GOVERNANCE = R.GOVERNANCE + ("docs/preregistration/bioassess_round3_addendum_17c.md",
                               "docs/preregistration/bioassess_round3_lead_ruling_b7_memlm_diatom_20261208.md",
                               "docs/preregistration/bioassess_round3_lead_ruling_b7a_memlm_diatom_form_20261208.md",
                               "docs/preregistration/bioassess_round3_lead_ruling_methodcodes_20261208_erratum.md")

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["table", "register"])
    ap.add_argument("--entry", default="docs/preregistration/bioassess_round3_addendum_18.md")
    ap.add_argument("--model", default="bioassess_round3_addendum_18")
    ap.add_argument("--not-pinned", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sys.exit({"table": R.cmd_table, "register": R.cmd_register}[args.cmd](args))
