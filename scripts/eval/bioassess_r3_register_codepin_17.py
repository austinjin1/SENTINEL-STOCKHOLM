#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Register the M5-F round-3 code-pin entry **addendum_17**, pre-review (rulings part 3, P3-1): the fixes of review
items A1-A7 (`docs/preregistration/reviews/bioassess_addenda10_15_review_20261208.md`) under the lead's rulings A1-A1d
(eligible method codes; the test-key rule), with B4's lock and D1, D2, D4 and D5 folded in. It pins the reused F-Z
checkpoints, `sentinel/core/gpu.py` and the SANDRE method records the codes entry cites (A7). The rebuilt inputs
design, G3 counts, split and power file are pinned by addendum_17b, after the rebuild runs under this entry.

    python -B scripts/eval/bioassess_r3_register_codepin_17.py table
    python -B scripts/eval/bioassess_r3_register_codepin_17.py register [--dry-run]
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("bioassess_r3_register_codepin_16",
                                               Path(__file__).with_name("bioassess_r3_register_codepin_16.py"))
_R16 = importlib.util.module_from_spec(_spec)
sys.modules["bioassess_r3_register_codepin_16"] = _R16
_spec.loader.exec_module(_R16)
R = _R16.R

_CODES = Path(__file__).resolve().parents[2] / "docs" / "preregistration" / "bioassess_f_codes.json"
_SANDRE = sorted({f"$RUNS/bioassess/f_track/reference_docs/{p['source']['file']}"
                  for p in json.loads(_CODES.read_text())["method_codes_g4_20261208"]["pairs"]})
_CKPT = tuple(f"$RUNS/bioassess/f_track/fdev_r3/ckpt/F-Z/{m}/seed0/{f}" for m in ("ma_zs", "ma_zs_inv")
              for f in ("all.pt", "all.pt.f_train_ids.json", "all.json"))

R.ENTRIES = R.ENTRIES + ("scripts/eval/bioassess_r3_register_codepin_17.py",)
R.EXTRA_CODE = R.EXTRA_CODE + ("scripts/eval/bioassess_r3_register_codepin_16.py",
                               "scripts/eval/bioassess_r3_rebuild_17.sh", "scripts/eval/bioassess_r3_postg4_17.sh",
                               "scripts/eval/bioassess_r3_memlm_lanes_17.sh", "sentinel/core/gpu.py")
R.TESTS = R.TESTS + ("tests/test_bioassess_r3_a17.py", "tests/test_bioassess_f_france.py")
R.GOVERNANCE = R.GOVERNANCE + ("docs/preregistration/bioassess_round3_addendum_16.md",
                               "docs/preregistration/reviews/bioassess_addenda10_15_review_20261208.md",
                               "docs/preregistration/bioassess_round3_lead_ruling_methodcodes_20261208.md",
                               "docs/preregistration/bioassess_round3_lead_ruling_methodcodes_20261208a.md",
                               "docs/preregistration/bioassess_round3_lead_ruling_methodcodes_20261208b.md",
                               "docs/preregistration/bioassess_round3_lead_ruling_methodcodes_20261208c.md",
                               "docs/preregistration/bioassess_round3_lead_ruling_methodcodes_20261208d.md")
R.DATA = R.DATA + _CKPT + tuple(_SANDRE)

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["table", "register"])
    ap.add_argument("--entry", default="docs/preregistration/bioassess_round3_addendum_17.md")
    ap.add_argument("--model", default="bioassess_round3_addendum_17")
    ap.add_argument("--not-pinned", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sys.exit({"table": R.cmd_table, "register": R.cmd_register}[args.cmd](args))
