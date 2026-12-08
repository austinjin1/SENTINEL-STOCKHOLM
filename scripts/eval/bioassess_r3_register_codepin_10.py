#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Register the M5-F round-3 code-pin entry **addendum_10**, pre-review (rulings part 3, P3-1). It is addendum_09 plus:
- the TabPFN-2.5 / 3.5 cancellation line (lead ruling of 2026-12-08, T-3);
- the UK candidate scoring path behind G4, G5 and the cost rows;
- the French development design and its runner.

It reuses the earlier registrars (unchanged) with extended lists.

    python -B scripts/eval/bioassess_r3_register_codepin_10.py table
    python -B scripts/eval/bioassess_r3_register_codepin_10.py register [--dry-run]
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("bioassess_r3_register_codepin_09",
                                               Path(__file__).with_name("bioassess_r3_register_codepin_09.py"))
_R9 = importlib.util.module_from_spec(_spec)
sys.modules["bioassess_r3_register_codepin_09"] = _R9
_spec.loader.exec_module(_R9)
R = _R9.R

R.ENTRIES = R.ENTRIES + ("scripts/eval/bioassess_r3_register_codepin_10.py", "scripts/eval/bioassess_f_fdev.py",
                         "scripts/data/bioassess_f_extract_inputs.py")
R.EXTRA_CODE = R.EXTRA_CODE + ("scripts/eval/bioassess_r3_register_codepin_09.py",
                               "scripts/eval/bioassess_r3_fdev_loop.sh", "scripts/eval/bioassess_r3_fma_loop.sh",
                               "scripts/eval/bioassess_r3_cpu_queue_10.sh", "scripts/eval/bioassess_r3_gpu_queue_10.sh")
R.TESTS = R.TESTS + ("tests/test_bioassess_f_fdev_runner.py",)
R.GOVERNANCE = R.GOVERNANCE + ("docs/preregistration/bioassess_round3_addendum_09.md",
                               "docs/preregistration/bioassess_round3_lead_ruling_tabpfn_20261208.md")
R.NOTES = ("Rulings part 3, P3-1 step 1: M5-F round-3 code-pin entry, registered PRE-REVIEW. Non-TabPFN comparator "
           "development and BioSet-MA development fits run under it at once; no fit prints a validation number. "
           "Nothing is final until the independent review passes and the lead stamps it: no final selection, no "
           "seeds-for-the-look, no FREEZE, no test look. Lead ruling of 2026-12-08 (row 3ab7fb64373e): TabPFN-2.5 / "
           "3.5 are cancelled and the §6.1 wait is lifted; a candidate validation number needs G4, every required "
           "reference stored (G5; TabPFN v2 kept until the lead rules on its deferred units) and the MEMLM / MEMLMc "
           "cost rows. Round-3 stamp row d4b69570d340.")

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["table", "register"])
    ap.add_argument("--entry", default="docs/preregistration/bioassess_round3_addendum_10.md")
    ap.add_argument("--model", default="bioassess_round3_addendum_10")
    ap.add_argument("--not-pinned", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sys.exit({"table": R.cmd_table, "register": R.cmd_register}[args.cmd](args))
