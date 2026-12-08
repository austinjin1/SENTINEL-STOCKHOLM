# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M5-F French label construction (`flabels`, protocol §6.3 rules 1–11). Synthetic analyses only."""
from __future__ import annotations

import numpy as np
import pandas as pd

from sentinel.models.bioassess import fdata as FD
from sentinel.models.bioassess import flabels as FL


def _a(station, date, p, unit, res, remark="1", frac="23", qual="1", time="10:00:00", insitu="2", support="3"):
    return {"code_station": station, "date_prelevement": f"{date}T00:00:00Z", "heure_prelevement": time,
            "code_parametre": p, "resultat": str(res), "code_unite": unit, "code_fraction": frac,
            "code_support": support, "code_remarque": remark, "code_insitu": insitu, "code_qualification": qual,
            "code_statut": "1"}


def test_rules_units_windows_and_bounds():
    rows = [_a("C1", "2016-05-10", "1302", "264", 7.5), _a("C1", "2016-05-20", "1302", "264", 8.5),
            _a("C1", "2016-05-20", "1302", "264", 8.5),                                     # exact duplicate (rule 7)
            _a("C1", "2016-05-25", "1302", "264", 12.0, time="11:00:00"),                    # enters the median
            _a("C1", "2016-05-12", "1340", "173", 10.0),                                     # NO3 -> N
            _a("C1", "2016-05-12", "1340", "168", 2.0, time="12:00:00"),                     # already N
            _a("C1", "2016-05-12", "1340", "999", 50.0, time="13:00:00"),                    # unknown unit: rule 2
            _a("C1", "2016-05-12", "1335", "169", 0.5, remark="2"),                          # censored: enters
            _a("C1", "2016-05-12", "1335", "169", 0.4, qual="2", time="14:00:00"),           # incorrect: rule 3
            _a("C1", "2016-05-12", "1335", "169", "", time="15:00:00"),                      # empty: rule 5
            _a("C9", "2016-05-12", "1302", "264", 7.0)]                                       # unpaired station
    A, drop = FL.clean_analyses([pd.DataFrame(rows)], stations={"C1"})
    assert drop["rule7_exact_duplicates"] == 1 and drop["rule2_parameter_fraction_unit"] == 1
    assert drop["rule3_qualification"] == 1 and drop["rule5_remark_or_empty"] == 1
    no3 = sorted(A.loc[A["parameter"] == "1340", "value"])
    np.testing.assert_allclose(no3, [2.0, 10.0 * FD.FR_FACTORS["no3_to_n"]])
    ops = pd.DataFrame({"station": ["C1"], "date": ["2016-05-15"]}, index=["fr:S1:2016-05-15:13"])
    Y = FL.window_labels(ops, A)
    r = Y.iloc[0]
    assert r["ph__pm30d"] == np.median([7.5, 8.5, 12.0]) and r["ph__pm30d__n_obs"] == 3
    np.testing.assert_allclose(r["log10_no3n_mg_l__pm30d"], np.log10(np.median(no3)))
    assert r["log10_nh4n_mg_l__pm30d__censored_share"] == 1.0
    assert np.isnan(r["ph__p365"])                                   # prior-365-day mean needs 6 analyses


def test_prior365_needs_six_observations_and_plausibility_and_truncation():
    rows = [_a("C1", f"2016-0{m}-01", "1302", "264", 7.0 + 0.1 * m) for m in range(1, 7)]
    rows += [_a("C1", "2016-06-15", "1302", "264", 12.5)]                       # pH 12.5 alone: rule 9 on pm30d
    rows += [_a("C1", "2022-01-02", "1302", "264", 7.0)]                         # after the unlocked end
    A, _ = FL.clean_analyses([pd.DataFrame(rows)], stations={"C1"})
    ops = pd.DataFrame({"station": ["C1", "C1"], "date": ["2016-06-30", "2021-12-31"]}, index=["a", "b"])
    Y = FL.window_labels(ops, A)
    np.testing.assert_allclose(Y.loc["a", "ph__p365"], np.mean([7.0 + 0.1 * m for m in range(1, 7)] + [12.5]))
    np.testing.assert_allclose(Y.loc["a", "ph__pm30d"], np.median([7.6, 12.5]))    # 2016-06-01 and 06-15
    assert Y.loc["b", "ph__pm30d__n_obs"] == 0                                    # 2022 analysis truncated
    only = FL.window_labels(pd.DataFrame({"station": ["C1"], "date": ["2016-06-16"]}, index=["c"]),
                            A[A["value"] > 12])
    assert np.isnan(only.loc["c", "ph__pm30d"])                                   # 12.5 > 11: missing (rule 9)
