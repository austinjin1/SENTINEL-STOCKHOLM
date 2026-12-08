# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""R1 of the focused re-review (§2.1): W-5. load_wqp_v2 reads only DEFAULT_COLUMNS plus the de-duplication columns
by default, and every column with columns="all". Fails on the pre-fix copy (which read every column)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sentinel.data import wqp_v2 as W  # noqa: E402


def test_default_columns_and_all(tmp_path):
    root = tmp_path / "wqp_discrete"
    (root / "variable=chla").mkdir(parents=True)
    row = {"result_id": "r1", "site_id": "ORG1-A", "lat": 45.0, "lon": -93.0, "activity_start_date": "2020-07-01",
           "characteristic": "Chlorophyll a", "unit": "ug/L", "value": 5.0, "censored": False,
           "detection_limit": float("nan"), "result_comment": "free text", "value_original": "5", "qualifier": "x"}
    pd.DataFrame([row]).to_parquet(root / "variable=chla" / "data.parquet", index=False)
    out = W.load_wqp_v2(variables=["chla"], root=root, dedupe=False).results
    allowed = set(W.DEFAULT_COLUMNS) | set(W.DEDUPE_COLS) | {"activity_start_date", "censored", "detection_limit",
                                                              "result_id", "variable", "date"}
    assert set(out.columns) <= allowed
    assert not {"result_comment", "value_original", "qualifier"} & set(out.columns)
    full = W.load_wqp_v2(variables=["chla"], root=root, dedupe=False, columns="all").results
    assert {"result_comment", "value_original", "qualifier"} <= set(full.columns)
