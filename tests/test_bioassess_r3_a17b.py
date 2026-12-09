# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Addendum_17b: the outputs of the A1 rebuild are pinned and consistent with each other. Reads the pinned JSON files
only (counts; no label)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = Path("/home/bcheng/STOCKHOLM/sentinel_runs")


def test_a17b_pins_the_rebuilt_files():
    spec = importlib.util.spec_from_file_location("bioassess_r3_register_codepin_17b",
                                                  ROOT / "scripts/eval/bioassess_r3_register_codepin_17b.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["bioassess_r3_register_codepin_17b"] = m
    spec.loader.exec_module(m)
    keys = set(m.R.GOVERNANCE + m.R.DATA)
    for k in ("$RUNS/bioassess/f_track/fdev_r3/design_inputs.pkl", "$RUNS/bioassess/round3/g3/g3_counts.json",
              "docs/preregistration/bioassess_f_split.json", "docs/preregistration/power_f_v1.json"):
        assert k in keys


def test_a17b_rebuilt_files_agree():
    from sentinel.core.registry import file_sha256
    from sentinel.models.bioassess import ftrack as F

    rep = json.loads((RUNS / "bioassess/f_track/fdev_r3/design_inputs.json").read_text())
    assert rep["info"]["codes_sha256"] == F.codes_sha256()            # the inputs design's provenance
    sp = json.loads((ROOT / "docs/preregistration/bioassess_f_split.json").read_text())
    pw = json.loads((ROOT / "docs/preregistration/power_f_v1.json").read_text())
    g3f = RUNS / "bioassess/round3/g3/g3_counts.json"
    assert sp["inputs"]["g3_counts_sha256"] == file_sha256(g3f) and pw["split_sha256"] == file_sha256(
        ROOT / "docs/preregistration/bioassess_f_split.json")
    assert pw["family_size_m"] == 2 * pw["n_confirmatory_cells"]
    assert "test_key_rule" in json.loads(g3f.read_text())
