#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Register the M5-F round-3 code-pin entry **addendum_12**, pre-review (rulings part 3, P3-1). It is addendum_11 plus
new files only: the MEMLM / MEMLMc wrapper for the French design, the §9.1 chunk plan, the G4-gated chemistry
extraction and the post-G4 launcher. No file pinned by addendum_11 changes, so jobs running under addendum_11 stay
valid. It reuses the earlier registrars (unchanged) with extended lists.

    python -B scripts/eval/bioassess_r3_register_codepin_12.py table
    python -B scripts/eval/bioassess_r3_register_codepin_12.py register [--dry-run]
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("bioassess_r3_register_codepin_11",
                                               Path(__file__).with_name("bioassess_r3_register_codepin_11.py"))
_R11 = importlib.util.module_from_spec(_spec)
sys.modules["bioassess_r3_register_codepin_11"] = _R11
_spec.loader.exec_module(_R11)
R = _R11.R

R.ENTRIES = R.ENTRIES + ("scripts/eval/bioassess_r3_register_codepin_12.py", "scripts/eval/bioassess_f_memlm_fdev.py",
                         "scripts/eval/bioassess_f_chunk_plan.py", "scripts/data/bioassess_f_extract_chemistry.py")
R.EXTRA_CODE = R.EXTRA_CODE + ("scripts/eval/bioassess_r3_register_codepin_11.py",
                               "scripts/eval/bioassess_r3_postg4.sh")
R.TESTS = R.TESTS + ("tests/test_bioassess_f_memlm_fdev.py",)
R.GOVERNANCE = R.GOVERNANCE + ("docs/preregistration/bioassess_round3_addendum_11.md",)
R.DATA = R.DATA + ("$RUNS/bioassess/round3/memlm_authors/run_memlm_authors.py",
                   "$RUNS/bioassess/round3/memlm_authors/runner_edits.json")

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["table", "register"])
    ap.add_argument("--entry", default="docs/preregistration/bioassess_round3_addendum_12.md")
    ap.add_argument("--model", default="bioassess_round3_addendum_12")
    ap.add_argument("--not-pinned", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sys.exit({"table": R.cmd_table, "register": R.cmd_register}[args.cmd](args))
