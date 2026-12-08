#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Register the M5-F round-3 code-pin entry **addendum_03**, pre-review (rulings part 3, P3-1). It carries the fixes the
lead ruled on the independent review of addenda 01–02 (2026-12-08) and the code of deviation 01 (stamped).

It reuses the addendum_01 / 02 registrars (unchanged) with extended file lists. The import closure now resolves
relative imports (review F3), so the pinned set grows by the files the old closure missed. Usage:

    python -B scripts/eval/bioassess_r3_register_codepin_03.py table
    python -B scripts/eval/bioassess_r3_register_codepin_03.py register [--dry-run]
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("bioassess_r3_register_codepin_02",
                                               Path(__file__).with_name("bioassess_r3_register_codepin_02.py"))
_R2 = importlib.util.module_from_spec(_spec)
sys.modules["bioassess_r3_register_codepin_02"] = _R2
_spec.loader.exec_module(_R2)
R = _R2.R

R.ENTRIES = R.ENTRIES + ("scripts/eval/bioassess_f_g4.py", "scripts/eval/bioassess_f_taxa_match.py",
                         "scripts/eval/bioassess_f_taxa_bprime.py", "sentinel/models/bioassess/ftaxa.py",
                         "scripts/eval/bioassess_r3_register_codepin_03.py")
R.EXTRA_CODE = R.EXTRA_CODE + ("scripts/eval/bioassess_r3_register_codepin_02.py",
                               "scripts/eval/bioassess_r3_cpu_queue.sh")
R.TESTS = R.TESTS + ("tests/test_bioassess_f_taxa.py", "tests/test_bioassess_f_g4.py")
R.GOVERNANCE = R.GOVERNANCE + ("docs/preregistration/bioassess_round3_addendum_02.md",
                               "docs/preregistration/bioassess_round3_deviations_01.md",
                               "docs/preregistration/reviews/bioassess_addendum01_review_20261207.md")

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["table", "register"])
    ap.add_argument("--entry", default="docs/preregistration/bioassess_round3_addendum_03.md")
    ap.add_argument("--model", default="bioassess_round3_addendum_03")
    ap.add_argument("--not-pinned", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sys.exit({"table": R.cmd_table, "register": R.cmd_register}[args.cmd](args))
