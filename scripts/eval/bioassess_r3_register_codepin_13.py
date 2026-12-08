#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Register the M5-F round-3 code-pin entry **addendum_13**, pre-review (rulings part 3, P3-1). It is addendum_12 plus:
- no TabPFN anywhere (lead ruling e84863dd805e) and its safeguard;
- the comparator-variant protocol, with "+aux", "+dionly", the tuned-GBM proxy rule and the F-Z UK + NRSA pool;
- the F-Z kill rule in the UK table;
- the French MEMLM / MEMLMc comparator-table line;
- the two-lane CPU queue and the post-G4 launcher.

It reuses the earlier registrars (unchanged) with extended lists.

    python -B scripts/eval/bioassess_r3_register_codepin_13.py table
    python -B scripts/eval/bioassess_r3_register_codepin_13.py register [--dry-run]
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("bioassess_r3_register_codepin_12",
                                               Path(__file__).with_name("bioassess_r3_register_codepin_12.py"))
_R12 = importlib.util.module_from_spec(_spec)
sys.modules["bioassess_r3_register_codepin_12"] = _R12
_spec.loader.exec_module(_R12)
R = _R12.R

R.ENTRIES = R.ENTRIES + ("scripts/eval/bioassess_r3_register_codepin_13.py",)
R.EXTRA_CODE = R.EXTRA_CODE + ("scripts/eval/bioassess_r3_register_codepin_12.py",
                               "scripts/eval/bioassess_r3_cpu_queue_13.sh", "scripts/eval/bioassess_r3_postg4_13.sh")
R.TESTS = R.TESTS + ("tests/test_bioassess_f_variants.py",)
R.GOVERNANCE = R.GOVERNANCE + ("docs/preregistration/bioassess_round3_addendum_12.md",
                               "docs/plans/round3/LEAD_RULING_NO_TABPFN_20261208.md")
R.DATA = R.DATA + tuple(f"$DATA/processed/nars_streams/{f}.parquet"            # the F-Z UK + NRSA pool option
                        for f in ("visits", "chemistry_wide", "chemistry_long", "benthic_counts")) + \
    ("$DATA/processed/taxonomy_harmonised/taxon_map.parquet",)

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["table", "register"])
    ap.add_argument("--entry", default="docs/preregistration/bioassess_round3_addendum_13.md")
    ap.add_argument("--model", default="bioassess_round3_addendum_13")
    ap.add_argument("--not-pinned", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sys.exit({"table": R.cmd_table, "register": R.cmd_register}[args.cmd](args))
