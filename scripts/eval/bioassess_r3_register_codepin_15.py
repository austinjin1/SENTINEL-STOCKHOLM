#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Register the M5-F round-3 code-pin entry **addendum_15**, pre-review (rulings part 3, P3-1). It is addendum_14 plus
NEW FILES ONLY, so every addendum_14 pin stays valid for the jobs running under it:
- `bioassess_r3_memlm_lanes_15.sh`: MEMLM in two CPU lanes once w1 is done (lead ruling of 2026-12-08);
- `bioassess_r3_ablation_15.sh` and `bioassess_r3_ma_ablation_loop_15.sh`: the `ma_zs_flat` launch behind a Pc-Q /
  free-card gate (held until cards are idle beyond the post-G4 French lanes);
- the G4 materials the lead stamped (row 71ea17f96594), pinned as governance.

    python -B scripts/eval/bioassess_r3_register_codepin_15.py table
    python -B scripts/eval/bioassess_r3_register_codepin_15.py register [--dry-run]
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("bioassess_r3_register_codepin_14",
                                               Path(__file__).with_name("bioassess_r3_register_codepin_14.py"))
_R14 = importlib.util.module_from_spec(_spec)
sys.modules["bioassess_r3_register_codepin_14"] = _R14
_spec.loader.exec_module(_R14)
R = _R14.R

R.ENTRIES = R.ENTRIES + ("scripts/eval/bioassess_r3_register_codepin_15.py",)
R.EXTRA_CODE = R.EXTRA_CODE + ("scripts/eval/bioassess_r3_register_codepin_14.py",
                               "scripts/eval/bioassess_r3_memlm_lanes_15.sh", "scripts/eval/bioassess_r3_ablation_15.sh",
                               "scripts/eval/bioassess_r3_ma_ablation_loop_15.sh")
R.TESTS = R.TESTS + ("tests/test_bioassess_r3_a15.py",)
R.GOVERNANCE = R.GOVERNANCE + ("docs/preregistration/bioassess_round3_addendum_14.md",
                               "docs/preregistration/bioassess_f_split.json", "docs/preregistration/power_f_v1.json",
                               "docs/preregistration/bioassess_f_codes.json")

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["table", "register"])
    ap.add_argument("--entry", default="docs/preregistration/bioassess_round3_addendum_15.md")
    ap.add_argument("--model", default="bioassess_round3_addendum_15")
    ap.add_argument("--not-pinned", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sys.exit({"table": R.cmd_table, "register": R.cmd_register}[args.cmd](args))
