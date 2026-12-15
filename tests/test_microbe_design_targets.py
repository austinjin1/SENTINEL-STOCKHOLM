# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Pre-freeze review E87-a (recommended): ``design.add_targets`` checked against the protocol §3 table
(docs/preregistration/microbe_protocol.md, "## 3. Targets"), with the floors written out here independently."""

import numpy as np
import pandas as pd

from sentinel.models.microbe.design import TARGETS, add_targets

# protocol §3, verbatim: unit, transform and floor
PROTOCOL_3 = {"log_tn": ("log10", 0.005), "log_tp": ("log10", 0.0005), "log_doc": ("log10", 0.05),
              "log_no3": ("log10", 0.001), "log_sc": ("log10", 1.0), "log_turb": ("log10", 0.1),
              "do": ("identity", None), "log_chla": ("log10", 0.05)}


def test_the_targets_are_the_protocol_section_3_table():
    assert {t: (how, floor) for t, (_, how, floor) in TARGETS.items()} == PROTOCOL_3


def test_add_targets_floors_logs_and_passes_missing_values():
    raw = {TARGETS[t][0]: [10.0, 0.0, -1.0, np.nan, 1e-9] for t in TARGETS}
    out = add_targets(pd.DataFrame(raw))
    for t, (how, floor) in PROTOCOL_3.items():
        v = out[t].to_numpy(float)
        if how == "identity":
            assert np.array_equal(v[:3], [10.0, 0.0, -1.0]) and np.isnan(v[3]) and v[4] == 1e-9
        else:
            assert v[0] == 1.0                                              # log10(10)
            assert v[1] == v[2] == v[4] == np.log10(floor)                  # at or below the floor: the floor
            assert np.isnan(v[3])                                           # missing stays missing


def test_a_missing_raw_column_gives_a_missing_target():
    out = add_targets(pd.DataFrame({"x": [1.0, 2.0]}))
    assert all(out[t].isna().all() for t in TARGETS)
