# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""England label handling for the scorer (sentinel/models/microbe_ea/labels.py). SYNTHETIC files only."""

import numpy as np
import pandas as pd
import pytest

from sentinel.models.microbe_ea import labels as L


def _csv(tmp_path, rows):
    f = tmp_path / "water_chem.csv"
    pd.DataFrame(rows, columns=["", "TN_oxidised", "pH", "Nitrate_N"]).to_csv(f, index=False)
    return f


def test_transforms_follow_the_neon_heads():
    v = L.transform(["2.5", "0.0001", "NA", ""], "log_no3")
    assert v.iloc[0] == pytest.approx(np.log10(2.5)) and v.iloc[1] == pytest.approx(np.log10(0.001))
    assert v.iloc[2:].isna().all()
    assert L.transform(["7.2"], "ph").iloc[0] == 7.2
    assert L.transform(["0.5"], "log_no3:nitrate").iloc[0] == pytest.approx(np.log10(0.5))
    with pytest.raises(KeyError):
        L.transform(["1"], "unknown_head")


def test_join_is_by_id_not_row_order_and_duplicates_are_left_out(tmp_path):
    f = _csv(tmp_path, [["B2_2022", "1.0", "7.0", "0.9"], ["A1_2021", "2.0", "8.0", "1.9"],
                        ["C3_2023", "3.0", "6.0", "2.9"], ["C3_2023", "4.0", "6.5", "3.9"]])
    tab, rep = L.read_labels(f)
    assert rep["n_ids_duplicated"] == 2 and list(tab.index) == ["B2_2022", "A1_2021"]
    samples = pd.DataFrame({"sample_id": ["ERR1", "ERR2", "ERR3", "ERR4"],
                            "sample_title": ["A1_2021", "B2_2022", "C3_2023", "Z9_2021"]})
    linked, lr = L.link(tab, samples, ["ERR2", "ERR1", "ERR3", "ERR4"], "sample_title")
    assert linked.loc["ERR1", "TN_oxidised"] == "2.0" and linked.loc["ERR2", "TN_oxidised"] == "1.0"
    assert linked.loc[["ERR3", "ERR4"]].isna().all().all() and lr["n_linked"] == 2
    H, n = L.heads_table(linked, {"log_no3": "TN_oxidised", "ph": "pH"})
    assert H.loc["ERR1", "ph"] == 8.0 and n == {"log_no3": 2, "ph": 2}


def test_runs_sharing_a_title_are_not_linked(tmp_path):
    f = _csv(tmp_path, [["A1_2021", "1.0", "7.0", "0.9"]])
    tab, _ = L.read_labels(f)
    samples = pd.DataFrame({"sample_id": ["ERR1", "ERR2"], "sample_title": ["A1_2021", "A1_2021"]})
    linked, lr = L.link(tab, samples, ["ERR1", "ERR2"], "sample_title")
    assert lr["n_linked"] == 0 and linked.isna().all().all()
