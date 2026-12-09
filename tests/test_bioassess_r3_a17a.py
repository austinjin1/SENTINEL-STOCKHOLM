# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Addendum_17a: the pin leaves out the three files the A1 rebuild rewrites (G3 counts, split, power), and the rebuild's
G3-to-power launcher runs under it without rerunning the inputs design. Static checks only."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "scripts/eval"
REBUILT = ("$RUNS/bioassess/round3/g3/g3_counts.json", "docs/preregistration/bioassess_f_split.json",
           "docs/preregistration/power_f_v1.json")


def _reg(name: str):
    spec = importlib.util.spec_from_file_location(name, EV / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m.R


def test_a17a_leaves_the_rebuilt_files_out_of_the_pin():
    R = _reg("bioassess_r3_register_codepin_17a")
    keys = set(R.ENTRIES + R.EXTRA_CODE + R.TESTS + R.GOVERNANCE + R.DATA)
    assert not (set(REBUILT) & keys)
    assert "scripts/eval/bioassess_r3_rebuild_17a.sh" in R.EXTRA_CODE
    assert "docs/preregistration/bioassess_f_codes.json" in keys and "sentinel/core/gpu.py" in keys


def test_a17a_rebuild_runs_g3_split_power_only():
    s = (EV / "bioassess_r3_rebuild_17a.sh").read_text()
    assert subprocess.run(["bash", "-n", str(EV / "bioassess_r3_rebuild_17a.sh")]).returncode == 0
    assert "design --form inputs --codepin-sha" not in s and '"codes_sha256"' in s
    assert s.index("bioassess_f_g3.py") < s.index("g4.py split") < s.index("g4.py power")
