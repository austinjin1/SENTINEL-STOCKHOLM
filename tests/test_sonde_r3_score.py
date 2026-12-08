# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Tests of the M1-H3 scorer (sentinel/models/sonde_r3/score_h3.py)."""

import numpy as np

from sentinel.models.sonde_r3 import score_h3 as S


def test_crps_zero_for_point_mass_and_nan_rules():
    y = np.array([1.0, 2.0, np.nan])
    q = np.tile(y[:, None], (1, 19))
    q[2] = 0.0
    c = S.crps_q19(y, q)
    assert c[0] == 0 and c[1] == 0 and np.isnan(c[2])
    q2 = np.zeros((1, 19)); q2[0, 3] = np.nan
    assert np.isnan(S.crps_q19(np.array([0.0]), q2)[0])


def test_crps_matches_definition():
    rng = np.random.default_rng(0)
    q = np.sort(rng.normal(size=(5, 19)), axis=1)
    y = rng.normal(size=5)
    d = y[:, None] - q
    want = 2 * np.mean(np.maximum(S.TAUS * d, (S.TAUS - 1) * d), axis=1)
    assert np.allclose(S.crps_q19(y, q[:, ::-1]), want)          # unsorted input is sorted first


def _table(n_units=40, sites_per_unit=3, rows=40, ratio=0.9, seed=1):
    rng = np.random.default_rng(seed)
    site, unit, cc, cr = [], {}, [], []
    for u in range(n_units):
        for k in range(sites_per_unit):
            s = f"u{u}s{k}"
            unit[s] = f"H{u:03d}"
            r = rng.uniform(0.5, 1.5, rows)
            site += [s] * rows
            cr.append(r)
            cc.append(r * ratio)
    return S.site_table(np.array(site), unit, np.concatenate(cc), np.concatenate(cr))


def test_site_table_min_rows_and_common_rows():
    site = np.array(["a"] * 31 + ["b"] * 29)
    c = np.ones(60); r = np.ones(60) * 2
    c[0] = np.nan                                            # dropped from both
    t = S.site_table(site, {"a": "U1", "b": "U2"}, c, r)
    assert list(t.site) == ["a"] and t.n[0] == 30


def test_bootstrap_uniform_gain():
    t = _table(ratio=0.9)
    out = S.cluster_bootstrap(t, B=500, seed=3)
    assert abs(out["point"] - 0.1) < 1e-9 and out["ci95"][0] > 0.09 and out["p_one_sided"] < 0.01
    assert out["pooled_point"] > 0 and out["n_units"] == 40


def test_bootstrap_no_gain_includes_zero():
    t = _table(ratio=1.0)
    sign = np.where(np.arange(t.site.size) % 2 == 0, 1.0, -1.0)    # half the sites +2 %, half -2 %: median 0
    t.sum_c = t.sum_r * (1 + 0.02 * sign)
    out = S.cluster_bootstrap(t, B=500, seed=3)
    assert out["ci95"][0] < 0 < out["ci95"][1] and out["p_one_sided"] > 0.05


def test_holm_step_down():
    assert S.holm({"a": 0.001, "b": 0.01, "c": 0.02}) == {"a": True, "b": True, "c": True}
    assert S.holm({"a": 0.001, "b": 0.02, "c": 0.02}) == {"a": True, "b": False, "c": False}
    assert S.holm({"a": 0.009, "b": 0.001}) == {"b": True, "a": True}


def test_decide_needs_every_condition():
    good = {"ci95": [0.01, 0.03], "p_one_sided": 0.001, "pooled_point": 0.02}
    bad_bound = {"ci95": [-0.001, 0.03], "p_one_sided": 0.001, "pooled_point": 0.02}
    bad_sign = {"ci95": [0.01, 0.03], "p_one_sided": 0.001, "pooled_point": -0.001}
    out = S.decide({"T": [good, good], "SC": [good, bad_bound], "DO": [good, bad_sign]}, ["T", "SC", "DO"])
    assert out["T"]["label"] and not out["SC"]["label"] and not out["DO"]["label"]
    out2 = S.decide({"T": [good], "DO": [good]}, ["T"])
    assert out2["T"]["label"] and not out2["DO"]["label"]          # DO descriptive: never a label
