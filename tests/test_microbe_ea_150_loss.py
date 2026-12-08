# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The label-free 150-bp view loss of the England stream (scripts/data/microbe_ea_150_loss.py; ruling EA-3, E10)."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ea_150_loss", REPO / "scripts/data/microbe_ea_150_loss.py")
L150 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(L150)


def test_loss_is_the_share_of_passing_reads_in_dropped_singleton_windows():
    st = pd.DataFrame({"run": ["a", "b", "c"], "pass": [100, 0, 50], "retained_reads": [90, 0, 50]})
    out = L150.losses(st)
    assert out.iloc[0] == 0.1 and np.isnan(out.iloc[1]) and out.iloc[2] == 0.0
