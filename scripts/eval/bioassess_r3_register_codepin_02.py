#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Register the M5-F round-3 code-pin entry **addendum_02**, pre-review (rulings part 3, P3-1 step 1).

addendum_02 is **additive**:
* it pins every file of addendum_01 at its unchanged hash (so the UK comparator workers keep running under
  addendum_01);
* it adds the TabPFN-2.5 / 3.5 comparator plumbing and the MEMLMc cost probe.

It reuses the addendum_01 registrar `bioassess_r3_register_codepin.py` (unchanged, still pinned) with extended file
lists, so both entries are checked by the same code (`ftrack.assert_codepin`). Usage:

    python -B scripts/eval/bioassess_r3_register_codepin_02.py table
    python -B scripts/eval/bioassess_r3_register_codepin_02.py register [--dry-run]
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("bioassess_r3_register_codepin",
                                               Path(__file__).with_name("bioassess_r3_register_codepin.py"))
R = importlib.util.module_from_spec(_spec)
sys.modules["bioassess_r3_register_codepin"] = R
_spec.loader.exec_module(R)

R.ENTRIES = R.ENTRIES + ("scripts/eval/bioassess_r3_tabpfn_next.py", "scripts/eval/bioassess_r3_memlmc_probe.py",
                         "scripts/eval/bioassess_r3_register_codepin_02.py", "sentinel/models/bioassess/fnext.py")
R.EXTRA_CODE = R.EXTRA_CODE + ("scripts/eval/bioassess_r3_tabpfn_next_worker.py",
                               "scripts/eval/bioassess_r3_memlm_probe.py",
                               "scripts/eval/bioassess_r3_register_codepin.py")
R.TESTS = R.TESTS + ("tests/test_bioassess_r3_next.py",)
R.GOVERNANCE = R.GOVERNANCE + ("docs/preregistration/bioassess_round3_addendum_01.md",)
R.DATA = R.DATA + ("$RUNS/bioassess/round3/memlmc_authors/run_memlmc_authors.py",
                   "$RUNS/bioassess/round3/memlmc_authors/runner_edits.json",
                   "$DATA/raw/memlm_zenodo_13138593/MEMLM-v1.0.0.zip")

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["table", "register"])
    ap.add_argument("--entry", default="docs/preregistration/bioassess_round3_addendum_02.md")
    ap.add_argument("--model", default="bioassess_round3_addendum_02")
    ap.add_argument("--not-pinned", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sys.exit({"table": R.cmd_table, "register": R.cmd_register}[args.cmd](args))
