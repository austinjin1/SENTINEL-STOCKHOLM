#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Register the M5-F round-3 code-pin entry **addendum_11**, pre-review (rulings part 3, P3-1). It is addendum_10 plus
the remaining French comparator families: the delivered-index regressions, multi-output RF, bio.infer, the assemblage
variants, the item-7 ensembles, the region-offset model, and the development decisions. It reuses the earlier
registrars (unchanged) with extended lists.

    python -B scripts/eval/bioassess_r3_register_codepin_11.py table
    python -B scripts/eval/bioassess_r3_register_codepin_11.py register [--dry-run]
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("bioassess_r3_register_codepin_10",
                                               Path(__file__).with_name("bioassess_r3_register_codepin_10.py"))
_R10 = importlib.util.module_from_spec(_spec)
sys.modules["bioassess_r3_register_codepin_10"] = _R10
_spec.loader.exec_module(_R10)
R = _R10.R

R.ENTRIES = R.ENTRIES + ("scripts/eval/bioassess_r3_register_codepin_11.py",)
R.EXTRA_CODE = R.EXTRA_CODE + ("scripts/eval/bioassess_r3_register_codepin_10.py",
                               "scripts/eval/bioassess_r3_cpu_queue_11.sh", "scripts/eval/bioassess_x_bioinfer.R")
R.TESTS = R.TESTS + ("tests/test_bioassess_f_fdev_a11.py",)
R.GOVERNANCE = R.GOVERNANCE + ("docs/preregistration/bioassess_round3_addendum_10.md",)

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["table", "register"])
    ap.add_argument("--entry", default="docs/preregistration/bioassess_round3_addendum_11.md")
    ap.add_argument("--model", default="bioassess_round3_addendum_11")
    ap.add_argument("--not-pinned", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sys.exit({"table": R.cmd_table, "register": R.cmd_register}[args.cmd](args))
