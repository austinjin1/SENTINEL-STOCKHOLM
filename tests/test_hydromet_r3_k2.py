# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The K2 scorer (``sentinel.hydromet_sota.r3.k2``; review F4): common-cell intersection, the 60-day rule after it,
six-fold pooling and the strict decision."""

import numpy as np

from sentinel.hydromet_sota.r3 import k2 as K


def _fold(rs, n=4, T=200, gap_model_b=False):
    obs = {"temp_c_mean": rs.normal(15, 5, (n, T)), "temp_c_7dadm": rs.normal(18, 5, (n, T))}
    obs["temp_c_mean"][:, :20] = np.nan
    a = {"tw": obs["temp_c_mean"] + rs.normal(0, 1, (n, T)), "d7": obs["temp_c_7dadm"] + rs.normal(0, 1, (n, T))}
    b = {"tw": obs["temp_c_mean"] + rs.normal(0, 2, (n, T)), "d7": obs["temp_c_7dadm"] + rs.normal(0, 2, (n, T))}
    if gap_model_b:
        b["tw"][0, :150] = np.nan          # site 0: 30 cells left after the intersection -> leaves the endpoint
    return {"obs": obs, "preds": {"a": a, "b": b}}


def test_intersection_and_60_day_rule_after_it():
    rs = np.random.default_rng(0)
    d = _fold(rs, gap_model_b=True)
    m = K.common_masks(d["obs"], d["preds"])
    assert not m["temp_c_mean"][0].any()                       # site 0 has < 60 common cells for temp_c_mean
    assert m["temp_c_mean"][1].sum() == 180                    # 200 days minus 20 unobserved
    assert m["temp_c_7dadm"][0].sum() == 200                   # the other endpoint keeps site 0
    for key in ("tw",):
        assert np.isfinite(d["preds"]["a"][key][m["temp_c_mean"]]).all()


def test_pooled_jt_uses_the_same_cells_and_variance_for_every_model():
    rs = np.random.default_rng(1)
    folds = {f"R{k}": _fold(rs, gap_model_b=(k == 1)) for k in range(1, 7)}
    out = K.pooled_jt(folds)
    assert out["J_T"]["a"] < out["J_T"]["b"]
    # by hand for model a, endpoint temp_c_mean
    obs, err = [], []
    for d in folds.values():
        mk = K.common_masks(d["obs"], d["preds"])["temp_c_mean"]
        obs.append(d["obs"]["temp_c_mean"][mk])
        err.append((d["preds"]["a"]["tw"][mk] - d["obs"]["temp_c_mean"][mk]) ** 2)
    ref = np.mean(np.concatenate(err)) / np.var(np.concatenate(obs))
    assert abs(out["by_endpoint"]["a"]["temp_c_mean"] - ref) < 1e-12
    assert out["n_cells"]["temp_c_mean"] == sum(len(o) for o in obs)


def test_decision_is_strict_and_uses_the_better_rtd_form():
    jt = {"c1": 0.10, "g1c": 0.10, "pc": 0.2, "rtd_fixed": 0.09, "rtd_published": 0.3, "fh": 0.5}
    d = K.decide(jt, "c1", ["g1c", "pc"], ["rtd_fixed", "rtd_published"], "fh")
    assert d["better_rtd_form"] == "rtd_fixed" and d["beaten_by"] == ["rtd_fixed"] and d["outcome"] == "STOP"
    jt["rtd_fixed"] = 0.10                                     # a tie passes (<=), no tolerance otherwise
    assert K.decide(jt, "c1", ["g1c", "pc"], ["rtd_fixed", "rtd_published"], "fh")["outcome"] == "PASS"
