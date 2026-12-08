# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""G1c / G2c / G1c-Ta candidates and their pooled LORO-dev selection (``sentinel.hydromet_sota.r3.gbm_c``)."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")

from sentinel.hydromet_sota.gso_mt import data as VD  # noqa: E402
from sentinel.hydromet_sota.r3 import gbm_c as GC  # noqa: E402
from sentinel.models.hydromet.features import FeatureSet  # noqa: E402


def test_candidates_cover_the_row_caps_and_the_round2_grid():
    caps = {c[1] for c in GC.CANDIDATES}
    assert caps == {1000, 3000, None}                                  # {1000, 3000, all}, tuned
    assert GC.GRID3[:3] == ((3000, 0.5), (3000, 0.25), (1000, 0.5))          # the round-2 grid, first
    assert set(GC.GRID3) == {(c, s) for c in (1000, 3000, None) for s in (0.5, 0.25)}   # ruling (a): full product
    assert len(GC.CANDIDATES) == 9
    assert len({GC.cand_name(c) for c in GC.CANDIDATES}) == len(GC.CANDIDATES)
    f = GC.fixed_of(("derived", None, 0.5))
    assert f["selected"]["temp_c_mean"] == ["derived", None, 0.5] and set(f["selected"]) == set(VD.PRIMARY)
    assert GC.fixed_of(("direct", 1000, None))["selected_inst"] == {}


def test_ta_restriction_keeps_only_air_temperature_features_and_solar():
    names = ["f_tmean_c_m7", "f_tmax_c_m3", "f_tmin_c_m1", "f_precip_mm_s7", "f_api_k090", "f_swe_proxy_mm",
             "f_tmean_anom_m30_m365", "f_dosat_air_m7", "f_solar_cloud_ratio", "f_pet_mm_s30"]
    fs = FeatureSet(np.zeros((2, 3, len(names)), "float32"), names, pd.DataFrame({"a": [1.0, 2.0]}),
                    pd.DataFrame(np.zeros((3, 4))), 0)
    out = GC.restrict_ta(fs)
    assert out.dyn_names == ["f_tmean_c_m7", "f_tmax_c_m3", "f_tmin_c_m1", "f_tmean_anom_m30_m365", "f_dosat_air_m7",
                             "f_solar_cloud_ratio"]
    assert out.dyn.shape == (2, 3, 6) and list(out.static.columns) == ["a"]


def test_selection_is_pooled_per_target_on_common_cells_with_the_earlier_candidate_on_ties():
    rs = np.random.default_rng(0)
    folds = {}
    for f in ("R1", "R2"):
        obs = {t: rs.normal(10, 3, (3, 100)) for t in GC.TARGETS}
        good = {k: obs[t] + rs.normal(0, 0.5, (3, 100)) for t, (_, k) in GC.TARGETS.items()}
        bad = {k: obs[t] + rs.normal(0, 2.0, (3, 100)) for t, (_, k) in GC.TARGETS.items()}
        bad["d7"] = good["d7"].copy()                                  # a tie on temp_c_7dadm
        folds[f] = {"obs": obs, "cands": {"derived_3000_0.5": bad, "direct_1000": good}}
    sel = GC.select(folds)
    assert sel["temp_c_mean"]["selected"] == "direct_1000"
    assert sel["temp_c_7dadm"]["selected"] == "derived_3000_0.5"       # tie -> the earlier candidate
    assert sel["do_mgl_min"]["n_cells"] == 600
