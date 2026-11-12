# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""D7 ecoregion-transfer track: metric, bootstrap and held-out-fit guards (no project data, no fits)."""

import numpy as np
import pandas as pd
import pytest

from sentinel.eval import bootstrap as B
from sentinel.models.downstream import common as C
from sentinel.models.downstream import troutrefuge_transfer as TX


def test_within_eco_auroc_is_the_pair_weighted_mean_of_block_aurocs():
    rs = np.random.default_rng(0)
    y = np.concatenate([[1] * 4 + [0] * 6, [1] * 3 + [0] * 3])
    s = rs.normal(size=len(y))
    eco = np.array(["A"] * 10 + ["B"] * 6)
    a_a = C.fast_auroc(y[eco == "A"], s[eco == "A"])
    a_b = C.fast_auroc(y[eco == "B"], s[eco == "B"])
    w_a, w_b = 4 * 6, 3 * 3
    assert TX.within_eco_auroc(y, s, eco) == pytest.approx((w_a * a_a + w_b * a_b) / (w_a + w_b))


def test_within_eco_auroc_equals_pooled_when_there_is_one_block():
    rs = np.random.default_rng(1)
    y = np.array([1, 0, 1, 0, 1, 0, 0, 1.0])
    s = rs.normal(size=8)
    eco = np.array(["X"] * 8)
    assert TX.within_eco_auroc(y, s, eco) == pytest.approx(TX.pooled_auroc(y, s))


def test_within_eco_auroc_ignores_between_block_ordering():
    """A constant shift of one block's scores cannot move the primary metric, but moves the pooled one."""
    y = np.array([1, 0, 1, 0, 1, 0, 1, 0.0])
    s = np.array([0.6, 0.4, 0.7, 0.3, 0.6, 0.4, 0.7, 0.3])
    eco = np.array(["A"] * 4 + ["B"] * 4)
    shifted = s.copy()
    shifted[eco == "B"] += 10.0
    assert TX.within_eco_auroc(y, s, eco) == pytest.approx(TX.within_eco_auroc(y, shifted, eco))
    assert TX.pooled_auroc(y, s) != pytest.approx(TX.pooled_auroc(y, shifted))


def test_single_class_blocks_carry_no_pairs_and_do_not_shift_the_metric():
    y = np.array([1, 0, 1, 0, 0, 0.0])
    s = np.array([0.9, 0.1, 0.8, 0.2, 0.5, 0.6])
    eco = np.array(["A", "A", "A", "A", "Z", "Z"])          # Z has no positive
    assert TX.within_eco_auroc(y, s, eco) == pytest.approx(C.fast_auroc(y[eco == "A"], s[eco == "A"]))
    counts = TX.eco_pair_counts(y, eco)
    assert counts["by_eco"]["Z"]["pairs"] == 0
    assert counts["within_eco_pairs"] == 2 * 2
    assert counts["pooled_pairs"] == 2 * 4
    assert counts["within_share_of_pooled"] == pytest.approx(0.5)


def test_all_single_class_blocks_give_nan():
    y = np.array([1.0, 1, 0, 0])
    s = np.array([0.1, 0.2, 0.3, 0.4])
    assert np.isnan(TX.within_eco_auroc(y, s, np.array(["A", "A", "B", "B"])))


def test_group_index_matches_the_shared_bootstrap_helper():
    g = np.array(["0101", "0203", "0101", "1807", "0203", "0101"])
    mine = TX._group_index(g, len(g))
    theirs = B._group_index(g, len(g))
    assert len(mine) == len(theirs)
    for a, b in zip(mine, theirs):
        assert np.array_equal(a, b)


def test_paired_bootstrap_reproduces_the_shared_one_for_the_pooled_metric():
    """Same grouping, same RNG draw order, same percentile rule: for pooled AUROC the two must agree exactly."""
    rs = np.random.default_rng(7)
    n = 220
    y = (rs.random(n) < 0.3).astype(float)
    a = y * 0.6 + rs.random(n)
    b = y * 0.3 + rs.random(n)
    eco = rs.choice(list("ABC"), n)
    g = rs.choice([f"{i:04d}" for i in range(23)], n)
    mine = TX.paired_cluster_bootstrap(lambda yy, ss, ee: C.fast_auroc(yy, ss), y, a, b, eco, g,
                                       n_boot=300, alpha=0.05, seed=3)
    theirs = B.paired_bootstrap(C.fast_auroc, y, a, b, groups=g, n_boot=300, alpha=0.05, seed=3)
    for k in ("diff", "ci_low", "ci_high", "p_value"):
        assert mine[k] == pytest.approx(theirs[k]), k
    assert mine["n_groups"] == theirs["n_groups"]


def test_paired_bootstrap_uses_the_two_point_five_percent_level_by_default():
    rs = np.random.default_rng(11)
    n = 200
    y = (rs.random(n) < 0.35).astype(float)
    a = y * 0.5 + rs.random(n)
    b = rs.random(n)
    eco = rs.choice(list("AB"), n)
    g = rs.choice([f"{i:04d}" for i in range(17)], n)
    kw = dict(n_boot=400, seed=5)
    d025 = TX.paired_cluster_bootstrap(TX.within_eco_auroc, y, a, b, eco, g, **kw)
    d05 = TX.paired_cluster_bootstrap(TX.within_eco_auroc, y, a, b, eco, g, alpha=0.05, **kw)
    assert TX.ALPHA == 0.025 and d025["alpha"] == 0.025
    assert d025["ci_low"] <= d05["ci_low"] and d025["ci_high"] >= d05["ci_high"]   # 97.5 % is the wider interval


def test_paired_bootstrap_drops_rows_pairwise_when_a_comparator_is_missing():
    rs = np.random.default_rng(13)
    n = 120
    y = (rs.random(n) < 0.4).astype(float)
    a = y * 0.5 + rs.random(n)
    b = y * 0.2 + rs.random(n)
    eco = rs.choice(list("AB"), n)
    g = rs.choice([f"{i:04d}" for i in range(11)], n)
    b_missing = b.copy()
    b_missing[:20] = np.nan
    d = TX.paired_cluster_bootstrap(TX.within_eco_auroc, y, a, b_missing, eco, g, n_boot=100)
    assert d["n"] == n - 20
    full = TX.paired_cluster_bootstrap(TX.within_eco_auroc, y[20:], a[20:], b[20:], eco[20:], g[20:], n_boot=100)
    assert d["diff"] == pytest.approx(full["diff"])


def _toy_units():
    """Two ecoregions, train and val cycles, one location cluster that sits inside a held-out ecoregion."""
    rows = []
    for i in range(12):
        rows.append({"visit_id": f"t{i}", "role": "train", "ag_eco9": "AAA" if i < 6 else "BBB",
                     "location_id": f"L{i}", "huc4": f"{1000 + i}", "y_cold": float(i % 2)})
    for i in range(6):
        rows.append({"visit_id": f"v{i}", "role": "val", "ag_eco9": "AAA" if i < 3 else "BBB",
                     "location_id": f"M{i}", "huc4": f"{2000 + i}", "y_cold": float(i % 2)})
    rows.append({"visit_id": "t_shared", "role": "train", "ag_eco9": "BBB", "location_id": "M0",
                 "huc4": "3000", "y_cold": 1.0})      # shares a location cluster with a val row of AAA
    return pd.DataFrame(rows)


def test_fit_rows_exclude_the_held_out_ecoregion_and_any_shared_location(monkeypatch):
    u = _toy_units()
    seen = {}

    def fake_fit_predict(kind, Xtr, ytr, Xev, params, seed=0):
        seen.setdefault(kind, []).append((list(Xtr.index), len(Xev)))
        return np.linspace(0.1, 0.9, len(Xev))

    monkeypatch.setattr(TX, "ECOS", ("AAA", "BBB"))
    monkeypatch.setattr(TX.TM, "_fit_predict", fake_fit_predict)
    monkeypatch.setattr(TX.TM, "SEEDS", (0,))
    monkeypatch.setattr(TX, "airwater_fit_predict", lambda fit, ev, a, b: (np.zeros(len(ev)), (0.0, 1.0, len(fit))))
    monkeypatch.setattr(TX.BI, "knn_rate", lambda tr, ot, k=15, y="y_cold": np.zeros(len(ot)))
    monkeypatch.setattr(TX.TT, "assert_no_modelled_temperature", lambda cols: None)
    u = u.assign(mast_c=1.0, msst_c=2.0)
    n = len(u)
    blocks = {"geo": pd.DataFrame({"lat": np.arange(n, dtype=float)}),
              "streamcat": pd.DataFrame({"tmax9120ws": np.arange(n, dtype=float)}),
              "wx": pd.DataFrame({"wx_jja_tmax_3y": np.arange(n, dtype=float)})}
    sel = {k: {} for k in ("gbm_challenger", "rf_occupancy_incumbent", "feature_matched_rf", "logistic_challenger")}
    pred, diag = TX.transfer_predictions(u, blocks, sel)
    # every validation row scored exactly once, by a model that held out its own ecoregion
    assert sorted(pred["visit_id"]) == [f"v{i}" for i in range(6)]
    assert (pred["held_out_eco"] == pred["ag_eco9"]).all()
    # the training row sharing location M0 with a val row of AAA is dropped from the AAA fit
    assert diag["AAA"]["fit_rows_dropped_for_location_overlap"] == 1
    assert diag["AAA"]["fit_n"] == 6 and diag["BBB"]["fit_n"] == 6
    assert diag["AAA"]["eval_n"] == 3 and diag["BBB"]["eval_n"] == 3


def test_transfer_predictions_refuses_a_leaking_fit(monkeypatch):
    """If the held-out mask is wrong, the assertions must stop the run rather than score a seen ecoregion."""
    u = _toy_units().assign(mast_c=1.0, msst_c=2.0)
    monkeypatch.setattr(TX, "ECOS", ("AAA",))
    monkeypatch.setattr(TX.TT, "assert_no_modelled_temperature", lambda cols: None)
    # defeat only the location-overlap filter (its argument is the set of locations inside the held-out block)
    real_isin = pd.Series.isin
    monkeypatch.setattr(pd.Series, "isin",
                        lambda self, other: (pd.Series(np.zeros(len(self), bool), index=self.index)
                                             if isinstance(other, set) else real_isin(self, other)))
    n = len(u)
    blocks = {"geo": pd.DataFrame({"lat": np.arange(n, dtype=float)}),
              "streamcat": pd.DataFrame({"tmax9120ws": np.arange(n, dtype=float)}),
              "wx": pd.DataFrame({"wx_jja_tmax_3y": np.arange(n, dtype=float)})}
    sel = {k: {} for k in ("gbm_challenger", "rf_occupancy_incumbent", "feature_matched_rf", "logistic_challenger")}
    with pytest.raises(AssertionError):
        TX.transfer_predictions(u, blocks, sel)


def test_comparator_family_is_the_pre_registered_six():
    assert TX.COMPARATORS == ("rf_occupancy_incumbent", "mast_rule", "msst_rule", "airwater_rule",
                              "feature_matched_rf", "strongest_simple")
    assert TX.SIMPLE_CANDIDATES == ("location_knn", "logistic_geo")      # no ecoregion rate, no prevalence


def test_modelled_temperature_can_never_be_a_transfer_feature():
    with pytest.raises(AssertionError):
        TX.TT.assert_no_modelled_temperature(["lat", "msst2014"])


def test_airwater_refit_matches_the_phase1_rule_and_writes_no_configuration(monkeypatch):
    """Same OLS as troutrefuge_models.airwater_rule; the fold re-fits must not grow the 36-of-40 log."""
    from sentinel.models.downstream import troutrefuge_models as TM

    rs = np.random.default_rng(4)
    n = 40
    fit = pd.DataFrame({"date": pd.to_datetime(["2013-07-15"] * n), "temp_field_degc": 10 + rs.normal(size=n)})
    sc_fit = pd.DataFrame({"tmax9120ws": 20 + rs.normal(size=n)})
    ev = pd.DataFrame({"date": pd.to_datetime(["2018-08-01"] * 5)})
    sc_ev = pd.DataFrame({"tmax9120ws": np.linspace(18, 26, 5)})
    logged = []
    monkeypatch.setattr(C, "log_config_tried", lambda *a, **k: logged.append(a))
    mine, fit_mine = TX.airwater_fit_predict(fit, ev, sc_fit, sc_ev)
    assert logged == []                      # the fold re-fit logs no configuration
    theirs, fit_theirs = TM.airwater_rule(fit, ev, sc_fit, sc_ev)
    assert len(logged) == 1                  # the phase-1 rule does log one, which is why it is not reused here
    assert np.allclose(mine, theirs) and fit_mine == fit_theirs


def test_the_event_refuses_to_run_twice(monkeypatch):
    monkeypatch.setattr(TX, "transfer_registry_rows", lambda: 7)
    with pytest.raises(RuntimeError, match="runs once"):
        TX.validation_event({}, "deadbeef")


# --------------------------------------------------------------------------- test-path determinism
def test_single_threaded_forest_prediction_matches_the_shared_entry_point_and_repeats_exactly():
    """D4 lesson: a threaded forest sums its trees in arrival order. The sealed predictions must be reproducible."""
    from sentinel.models.downstream import biointegrity as BI
    from sentinel.models.downstream import troutrefuge_test as TE

    rs = np.random.default_rng(0)
    n, k = 400, 10
    Xtr = pd.DataFrame(rs.normal(size=(n, k)), columns=[f"f{i}" for i in range(k)])
    y = (Xtr["f0"] + rs.normal(scale=0.5, size=n) > 0).astype(float).to_numpy()
    Xev = pd.DataFrame(np.repeat(rs.normal(size=(40, k)), 5, axis=0), columns=Xtr.columns)
    params = {"max_features": "sqrt", "min_samples_leaf": 1}
    a = TE.fit_predict_deterministic("rf", Xtr, y, Xev, params, seed=0)
    b = TE.fit_predict_deterministic("rf", Xtr, y, Xev, params, seed=0)
    assert a.tobytes() == b.tobytes()                      # bit-identical across repeat calls
    shared = BI.fit_predict("rf", Xtr, y, Xev, seed=0, params=params)[1]
    assert np.allclose(a, shared, atol=1e-12)              # same model, same fit, only the summation order is fixed
    assert TE.fit_predict_deterministic("gbm", Xtr, y, Xev, {"num_leaves": 7}, seed=1).tobytes() == \
        TE.fit_predict_deterministic("gbm", Xtr, y, Xev, {"num_leaves": 7}, seed=1).tobytes()


def test_test_path_alpha_and_simple_baselines_are_the_pre_registered_ones():
    from sentinel.models.downstream import troutrefuge_test as TE

    assert TE.ALPHA == 0.025                               # Bonferroni over the two tracks (lead ruling 2)
    assert TE.MAIN_SIMPLE == "location_knn"                # fixed by the phase-1 validation result (protocol §8)
    assert TE.TRANSFER_SIMPLE == "logistic_geo"            # fixed by the validation transfer event, lead-confirmed
