#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Register the M5-F round-3 code-pin entry **addendum_14**, pre-review (rulings part 3, P3-1). It is addendum_13 plus
the lead's rulings of 2026-12-08:
- TabPFN, revision 1 (row 646092e919b2): the safeguard withdrawn, the N-3 label sentence, N-2 applied to the G4 power
  anchors (deviation entry 02);
- the final MEMLM / MEMLMc cost ruling (row 16cb265461d0): MEMLMc not compared, MEMLM on every confirmatory cell, the
  UK worker x2 up to 3 h per CPU process;
- the G3 outcome;
- the dated entry of the optional ablation `ma_zs_flat`;
- the three-worker CPU queue with the GPU ablation lane, and the post-G4 launcher with the MEMLM lane.

It reuses the earlier registrars (unchanged) with extended lists.

    python -B scripts/eval/bioassess_r3_register_codepin_14.py table
    python -B scripts/eval/bioassess_r3_register_codepin_14.py register [--dry-run]
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("bioassess_r3_register_codepin_13",
                                               Path(__file__).with_name("bioassess_r3_register_codepin_13.py"))
_R13 = importlib.util.module_from_spec(_spec)
sys.modules["bioassess_r3_register_codepin_13"] = _R13
_spec.loader.exec_module(_R13)
R = _R13.R

R.ENTRIES = R.ENTRIES + ("scripts/eval/bioassess_r3_register_codepin_14.py",)
R.EXTRA_CODE = R.EXTRA_CODE + ("scripts/eval/bioassess_r3_register_codepin_13.py",
                               "scripts/eval/bioassess_r3_cpu_queue_14.sh", "scripts/eval/bioassess_r3_postg4_14.sh",
                               "scripts/eval/bioassess_r3_ma_ablation_loop.sh")
R.TESTS = R.TESTS + ("tests/test_bioassess_r3_a14.py",)
R.GOVERNANCE = R.GOVERNANCE + ("docs/preregistration/bioassess_round3_addendum_13.md",
                               "docs/plans/round3/LEAD_RULING_NO_TABPFN_20261208_rev1.md",
                               "docs/preregistration/bioassess_round3_lead_ruling_memlmc_20261208.md",
                               "docs/preregistration/bioassess_round3_deviations_02.md")
R.DATA = R.DATA + ("$RUNS/bioassess/round3/g3/g3_counts.json",)                  # the G3 outcome
R.NOTES = ("Rulings part 3, P3-1 step 1: M5-F round-3 code-pin entry, registered PRE-REVIEW. Comparator development "
           "and BioSet-MA development fits run under it; no fit prints a validation number (B2). Nothing is final "
           "until the independent review passes and the lead stamps it: no final selection, no seeds-for-the-look, "
           "no FREEZE, no test look. No TabPFN anywhere (rows e84863dd805e, 646092e919b2; the safeguard withdrawn). "
           "MEMLMc not compared, reason: cost; MEMLM on every confirmatory cell (row 16cb265461d0). A candidate "
           "validation number needs the lead's G4 row (power file of this entry's anchors), every required reference "
           "stored (G5) and the cost rows. Round-3 stamp row d4b69570d340.")

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["table", "register"])
    ap.add_argument("--entry", default="docs/preregistration/bioassess_round3_addendum_14.md")
    ap.add_argument("--model", default="bioassess_round3_addendum_14")
    ap.add_argument("--not-pinned", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sys.exit({"table": R.cmd_table, "register": R.cmd_register}[args.cmd](args))
